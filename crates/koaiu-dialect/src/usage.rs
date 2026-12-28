//! Token counts of a native reply, without a conversion.
//!
//! [`Usage`] reads replies and stream events that you already parsed. It
//! keeps what the provider reported apart from what follows from it:
//!
//! - [`Usage::count`] is the evidence. A counter can be missing, reported,
//!   also as zero, or invalid.
//! - [`Usage::is_final`] says whether they were reported at the end of the
//!   reply. It says nothing about whether they are complete or right.
//! - [`Usage::tokens`] adds the counts up, or names the one that prevents it.
//!
//! Whether to trust or charge any of it is up to you.
//!
//! ```
//! use koaiu_dialect::{Dialect, usage::{Count, Counter, Usage}};
//! use serde_json::json;
//!
//! let mut usage = Usage::new(Dialect::AnthropicMessages);
//! usage.observe(&json!({"type":"message_start","message":{"usage":{
//!     "input_tokens":12,"cache_read_input_tokens":100,"output_tokens":1}}}));
//! // The stream could end here. The counts are real, but not the last ones.
//! assert_eq!(usage.tokens().unwrap().output(), 1);
//! assert!(!usage.is_final());
//!
//! usage.observe(&json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},
//!     "usage":{"output_tokens":20}}));
//! assert!(usage.is_final());
//! // Every format has the same meaning here. The input includes the cache.
//! assert_eq!(usage.count(Counter::Input), Count::Reported(112));
//! assert_eq!(usage.count(Counter::CacheWrite), Count::Missing);
//! let tokens = usage.tokens().unwrap();
//! assert_eq!((tokens.input().uncached(), tokens.output()), (12, 20));
//! ```

use std::fmt;

pub use koaiu_protocol::{CacheWriteTiers, InputTokens, TokenUsage};
use serde_json::Value;

use crate::{
    Dialect,
    dialects::{
        anthropic::WireUsage,
        gemini::{UsageCounters, UsageEvidence, is_finish_reason},
    },
    ir::IrUsage,
    terminal::Terminal,
};

/// One count of a reply, always in tokens. It means the same for every
/// format, so some values are sums of what the provider wrote.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum Counter {
    /// All input, including both cache buckets. Messages reports it without
    /// them, and GenerateContent reports the prompts of tools apart.
    Input,
    /// The part of the input that came from the cache.
    CacheRead,
    /// The part of the input that was written to the cache. If only the
    /// lifetimes below are reported, it is their sum.
    CacheWrite,
    /// The part of the cache writes that is kept for five minutes. Messages
    /// has this one and the next. Not in [`Usage::tokens`].
    CacheWrite5m,
    /// The part that is kept for an hour. Not in [`Usage::tokens`].
    CacheWrite1h,
    /// The part that is kept for 30 minutes. Chat Completions and Responses
    /// have this one and the next.
    CacheWrite30m,
    /// The part that is kept for twelve hours.
    CacheWrite12h,
    /// Tokens of images in the input. This is never the number of pictures,
    /// and neither are the other two image counts.
    InputImages,
    /// Tokens of images in the cache reads.
    CachedImages,
    /// Tokens of audio in the input. Not in [`Usage::tokens`].
    InputAudio,
    /// All output, including reasoning. GenerateContent reports that apart.
    Output,
    /// The part of the output that is reasoning.
    Reasoning,
    /// Tokens of images in the output. How many pictures the reply has is
    /// only visible in its content.
    OutputImages,
    /// Tokens of audio in the output. Not in [`Usage::tokens`].
    OutputAudio,
    /// The provider's own total. Messages has none.
    Total,
}

impl Counter {
    const ALL: [Self; 15] = [
        Self::Input,
        Self::CacheRead,
        Self::CacheWrite,
        Self::CacheWrite5m,
        Self::CacheWrite1h,
        Self::CacheWrite30m,
        Self::CacheWrite12h,
        Self::InputImages,
        Self::CachedImages,
        Self::InputAudio,
        Self::Output,
        Self::Reasoning,
        Self::OutputImages,
        Self::OutputAudio,
        Self::Total,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::CacheRead => "cache read",
            Self::CacheWrite => "cache write",
            Self::CacheWrite5m => "5m cache write",
            Self::CacheWrite1h => "1h cache write",
            Self::CacheWrite30m => "30m cache write",
            Self::CacheWrite12h => "12h cache write",
            Self::InputImages => "input image",
            Self::CachedImages => "cached image",
            Self::InputAudio => "input audio",
            Self::Output => "output",
            Self::Reasoning => "reasoning",
            Self::OutputImages => "output image",
            Self::OutputAudio => "output audio",
            Self::Total => "total",
        }
    }
}

impl fmt::Display for Counter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

/// What the provider said about one [`Counter`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Count {
    /// Nothing, or `null`. This is not zero.
    #[default]
    Missing,
    /// A number, also an explicit zero.
    Reported(u64),
    /// Something that is not a count, such as a text, a fraction or a
    /// negative number.
    Invalid,
}

impl Count {
    #[must_use]
    pub const fn reported(self) -> Option<u64> {
        match self {
            Self::Reported(count) => Some(count),
            Self::Missing | Self::Invalid => None,
        }
    }

    /// Add two parts of one count. One that is missing adds nothing.
    fn plus(self, other: Self) -> Self {
        match (self, other) {
            (Self::Invalid, _) | (_, Self::Invalid) => Self::Invalid,
            (Self::Missing, count) | (count, Self::Missing) => count,
            (Self::Reported(a), Self::Reported(b)) => a.checked_add(b).into(),
        }
    }
}

/// Counts beyond the range of `i64` are garbage. Two valid ones always add up.
impl From<Option<u64>> for Count {
    fn from(number: Option<u64>) -> Self {
        number
            .filter(|number| i64::try_from(*number).is_ok())
            .map_or(Self::Invalid, Self::Reported)
    }
}

/// Why [`Usage::tokens`] has no answer. The counts stay available.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum UsageError {
    /// The provider did not report a count that the others need.
    #[error("the reply does not report its {0} tokens")]
    Missing(Counter),
    #[error("the reply reports {0} tokens that are not a count")]
    Invalid(Counter),
    /// A part is larger than its whole. For [`Counter::Total`], the provider
    /// counts something that the other counts do not show, or the reverse.
    /// Some services count reasoning next to the output, for example.
    #[error("the reported {0} tokens contradict the other counts")]
    Contradictory(Counter),
}

/// The token counts of one reply, as far as the provider reported them.
///
/// Create one per reply and pass each parsed event to [`Self::observe`], or
/// a whole reply to [`Self::read`]. Only numbers are kept, and `Debug` shows
/// only these.
///
/// Providers repeat their counts while a reply grows. Each report replaces
/// the counts it contains and keeps the others, so nothing is added twice.
///
/// Reads Chat Completions, Responses, Messages and GenerateContent. For any
/// other format every counter stays [`Count::Missing`].
#[derive(Clone)]
pub struct Usage {
    upstream: Dialect,
    readings: Readings,
    messages: WireUsage,
    /// GenerateContent counts the prompts of tools outside of the prompt.
    tool_prompt: Reading,
    google_output: UsageEvidence,
    end: End,
    is_final: bool,
}

impl Usage {
    /// Start with no counts, for a reply in the format of `upstream`.
    #[must_use]
    pub fn new(upstream: Dialect) -> Self {
        Self {
            upstream,
            readings: Readings::default(),
            messages: WireUsage::default(),
            tool_prompt: Reading::default(),
            google_output: UsageEvidence::default(),
            end: End::default(),
            is_final: false,
        }
    }

    /// Read a whole reply that you already parsed.
    #[must_use]
    pub fn read(upstream: Dialect, reply: &Value) -> Self {
        let mut usage = Self::new(upstream);
        usage.observe(reply);
        usage
    }

    /// Read the next event of a stream, in order. Pass every event, also the
    /// ones without counts, because they say where the reply ends.
    pub fn observe(&mut self, event: &Value) {
        self.end.observe(self.upstream, event);
        self.is_final &= self.end.is_reached;
        let is_measured = match self.upstream {
            Dialect::OpenAiChatCompletions => self.observe_fields(CHAT, event.get("usage")),
            Dialect::OpenAiResponses => {
                let response = event.get("response").unwrap_or(event);
                self.observe_fields(RESPONSES, response.get("usage"))
            }
            Dialect::AnthropicMessages => {
                let usage = event.pointer("/message/usage");
                let usage = usage.or_else(|| event.get("usage"));
                if let Some(usage) = usage {
                    self.messages.observe(usage);
                }
                self.observe_fields(MESSAGES, usage)
            }
            Dialect::GeminiGenerateContent => self.observe_google(event),
            _ => false,
        };
        if is_measured {
            self.is_final = self.end.is_reached;
        }
    }

    /// Returns whether the report has an output count.
    fn observe_fields(&mut self, fields: Fields, usage: Option<&Value>) -> bool {
        let Some(usage) = usage.filter(|usage| !usage.is_null()) else {
            return false;
        };
        if !usage.is_object() {
            self.readings.reject();
            return false;
        }
        self.readings.observe(fields, usage)
    }

    /// Returns whether the report has a count that can stand for the output.
    /// This format leaves out counts of zero.
    fn observe_google(&mut self, event: &Value) -> bool {
        let response = event.get("response").unwrap_or(event);
        self.google_output.observe_output(response, false);
        let usage = [response, event].into_iter().find_map(|value| {
            let usage = value.get("usageMetadata");
            let usage = usage.or_else(|| value.get("usage_metadata"));
            usage.filter(|usage| !usage.is_null())
        });
        let Some(usage) = usage else {
            return false;
        };
        if !usage.is_object() {
            self.readings.reject();
            return false;
        }
        let [prompt, cached, candidates, thoughts, tool, total] =
            UsageCounters::fields(usage).map(|(native, alias)| {
                // An invalid alias makes the native field doubtful too.
                let present = [native, alias].into_iter().flatten();
                let mut present = present.filter(|value| !value.is_null());
                let first = present.next()?;
                let is_valid = present.all(|other| UsageCounters::count(other).is_some());
                Some(UsageCounters::count(first).filter(|_| is_valid))
            });
        let is_measured = [prompt, candidates, thoughts, tool]
            .iter()
            .any(Option::is_some);
        let readings = &mut self.readings;
        if is_measured {
            // An older total does not cover what changed since.
            readings.set(Counter::Total, Reading::default());
        }
        self.tool_prompt.replace(tool);
        for (counter, count) in [
            (Counter::Input, prompt),
            (Counter::CacheRead, cached),
            (Counter::Output, candidates),
            (Counter::Reasoning, thoughts),
            (Counter::Total, total),
        ] {
            readings.replace(counter, count);
        }
        for (modality, lists) in GOOGLE_DETAILS {
            for (counter, names) in *lists {
                let lists = names.iter().filter_map(|[native, alias]| {
                    let list = usage.get(*native);
                    list.or_else(|| usage.get(*alias))
                });
                readings.replace(*counter, count_modality(modality, lists));
            }
        }
        is_measured
    }

    /// What the provider said about one counter so far.
    #[must_use]
    pub fn count(&self, counter: Counter) -> Count {
        let own = self.readings.count(counter);
        match (self.upstream, counter) {
            (Dialect::AnthropicMessages, _) => self.messages_count(counter, own),
            (Dialect::GeminiGenerateContent, Counter::Input) if own != Count::Missing => {
                own.plus(self.tool_prompt.count())
            }
            (Dialect::GeminiGenerateContent, Counter::Output) => {
                own.plus(self.readings.count(Counter::Reasoning))
            }
            (_, Counter::CacheWrite) if own == Count::Missing => {
                let lifetimes = [Counter::CacheWrite30m, Counter::CacheWrite12h];
                match lifetimes.map(|lifetime| self.readings.count(lifetime)) {
                    // One of them alone says nothing about the other.
                    [Count::Missing, _] | [_, Count::Missing] => own,
                    [a, b] => a.plus(b),
                }
            }
            _ => own,
        }
    }

    /// Compatible services report the input of Messages in several ways,
    /// which [`WireUsage`] turns into the native one.
    fn messages_count(&self, counter: Counter, own: Count) -> Count {
        let is_reported = |counter| self.readings.count(counter).reported().is_some();
        match (counter, own) {
            (Counter::CacheRead, Count::Reported(_)) => Some(self.messages.cache_read()).into(),
            (Counter::CacheWrite, Count::Reported(_)) => {
                Some(self.messages.cache_creation()).into()
            }
            (Counter::CacheWrite, Count::Missing)
                if is_reported(Counter::CacheWrite5m) || is_reported(Counter::CacheWrite1h) =>
            {
                Some(self.messages.cache_creation()).into()
            }
            (Counter::Input, Count::Reported(_)) => {
                let uncached = Count::from(Some(self.messages.uncached_input()));
                uncached
                    .plus(self.count(Counter::CacheRead))
                    .plus(self.count(Counter::CacheWrite))
            }
            _ => own,
        }
    }

    /// Whether the counts were reported at the end of the reply or after it.
    ///
    /// Before that, they describe only a part, or are a placeholder. They
    /// stay partial if the connection breaks or if the end of the reply has
    /// no counts. A reply that failed can still have final counts. How it
    /// ended is a separate question, which [`Terminal`] answers.
    ///
    /// This is only about the time of the report. Final counts can still be
    /// missing, invalid or wrong. [`Self::count`] shows the evidence, and
    /// [`Self::tokens`] fails if the counts do not add up.
    #[must_use]
    pub const fn is_final(&self) -> bool {
        self.is_final
    }

    /// Add the counts up, with each token in one bucket.
    ///
    /// Works for partial counts too, so look at [`Self::is_final`] as well.
    /// Needs the input and the output. Fails if a count is invalid or if two
    /// of them, or the provider's total, contradict each other. A missing
    /// cache count stands for no use of the cache. Missing reasoning and
    /// image counts stay unknown.
    ///
    /// GenerateContent leaves out counts of zero. There, a missing output
    /// means zero if the total confirms it, or if the reply ended without any
    /// output.
    pub fn tokens(&self) -> Result<TokenUsage, UsageError> {
        use Counter as C;
        use UsageError::{Contradictory, Invalid, Missing};

        let known = |counter| match self.count(counter) {
            Count::Missing => Ok(None),
            Count::Reported(count) => Ok(Some(count)),
            Count::Invalid => Err(Invalid(counter)),
        };
        let part = |counter, whole: u64| match known(counter)? {
            Some(count) if count > whole => Err(Contradictory(counter)),
            count => Ok(count),
        };
        let input = known(C::Input)?.ok_or(Missing(C::Input))?;
        let total = known(C::Total)?;
        let output = match known(C::Output)? {
            Some(output) => output,
            None if self.is_zero_left_out(input, total) => 0,
            None => return Err(Missing(C::Output)),
        };

        let read = part(C::CacheRead, input)?;
        let uncached = input - read.unwrap_or(0);
        let write = part(C::CacheWrite, uncached)?;
        let uncached = uncached - write.unwrap_or(0);
        let mut lifetimes = 0;
        for lifetime in [
            C::CacheWrite5m,
            C::CacheWrite1h,
            C::CacheWrite30m,
            C::CacheWrite12h,
        ] {
            if let Some(count) = known(lifetime)? {
                let write = write.ok_or(Missing(C::CacheWrite))?;
                lifetimes += u128::from(count);
                if lifetimes > u128::from(write) {
                    return Err(Contradictory(C::CacheWrite));
                }
            }
        }

        let images = part(C::InputImages, input)?;
        let cached_images = part(C::CachedImages, read.unwrap_or(0))?;
        let uncached_images = match (images, cached_images) {
            (Some(all), Some(cached)) => {
                let rest = all.checked_sub(cached).filter(|rest| *rest <= uncached);
                Some(rest.ok_or(Contradictory(C::InputImages))?)
            }
            (Some(all), None) if read.unwrap_or(0) == 0 => Some(all.min(uncached)),
            // It is not known how many of the images came from the cache.
            _ => None,
        };
        let reasoning = part(C::Reasoning, output)?;
        let output_images = part(C::OutputImages, output)?;

        let input = InputTokens::from_inclusive(input, read.unwrap_or(0), write.unwrap_or(0));
        let tokens = TokenUsage::new(input, output).ok_or(Contradictory(C::Total))?;
        if total.is_some_and(|total| total != tokens.total()) {
            return Err(Contradictory(C::Total));
        }
        let writes = CacheWriteTiers {
            reported_total: self.readings.count(C::CacheWrite).reported(),
            invalid_total: false,
            ttl_30m_tokens: known(C::CacheWrite30m)?,
            ttl_12h_tokens: known(C::CacheWrite12h)?,
        };
        let has_lifetime = writes.ttl_30m_tokens.is_some() || writes.ttl_12h_tokens.is_some();
        Ok(tokens
            .with_reasoning(reasoning)
            .with_input_images(uncached_images, cached_images)
            .with_output_images(output_images)
            .with_cache_writes(has_lifetime.then_some(writes)))
    }

    fn is_zero_left_out(&self, input: u64, total: Option<u64>) -> bool {
        self.upstream == Dialect::GeminiGenerateContent
            && match total {
                Some(total) => total == input,
                None => self.end.is_reached && self.google_output.empty_response(),
            }
    }
}

impl fmt::Debug for Usage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        struct Counts<'a>(&'a Usage);
        impl fmt::Debug for Counts<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                let counts = Counter::ALL.map(|counter| (counter, self.0.count(counter)));
                let known = counts.iter().filter(|(_, count)| *count != Count::Missing);
                f.debug_map().entries(known.copied()).finish()
            }
        }
        f.debug_struct("Usage")
            .field("upstream", &self.upstream)
            .field("counts", &Counts(self))
            .field("is_final", &self.is_final)
            .finish()
    }
}

/// Which counter a format has in which fields. Of several fields, the first
/// valid one counts.
type Fields = &'static [(Counter, &'static [&'static str])];

pub(crate) const CHAT: Fields = &[
    (Counter::Input, &["/prompt_tokens"]),
    (Counter::Output, &["/completion_tokens"]),
    (Counter::Total, &["/total_tokens"]),
    (
        Counter::CacheRead,
        &[
            "/prompt_tokens_details/cached_tokens",
            "/prompt_cache_hit_tokens",
        ],
    ),
    (
        Counter::CacheWrite,
        &[
            "/prompt_tokens_details/cache_write_tokens",
            "/prompt_tokens_details/cache_creation_tokens",
        ],
    ),
    (
        Counter::CacheWrite30m,
        &["/prompt_tokens_details/cache_write_tokens_details/ttl_30m_tokens"],
    ),
    (
        Counter::CacheWrite12h,
        &["/prompt_tokens_details/cache_write_tokens_details/ttl_12h_tokens"],
    ),
    (
        Counter::InputImages,
        &["/prompt_tokens_details/image_tokens"],
    ),
    (
        Counter::InputAudio,
        &["/prompt_tokens_details/audio_tokens"],
    ),
    (
        Counter::Reasoning,
        &["/completion_tokens_details/reasoning_tokens"],
    ),
    (
        Counter::OutputImages,
        &["/completion_tokens_details/image_tokens"],
    ),
    (
        Counter::OutputAudio,
        &["/completion_tokens_details/audio_tokens"],
    ),
];

pub(crate) const RESPONSES: Fields = &[
    (Counter::Input, &["/input_tokens"]),
    (Counter::Output, &["/output_tokens"]),
    (Counter::Total, &["/total_tokens"]),
    (Counter::CacheRead, &["/input_tokens_details/cached_tokens"]),
    (
        Counter::CacheWrite,
        &[
            "/input_tokens_details/cache_write_tokens",
            "/cache_creation_input_tokens",
        ],
    ),
    (
        Counter::CacheWrite5m,
        &["/cache_creation/ephemeral_5m_input_tokens"],
    ),
    (
        Counter::CacheWrite1h,
        &["/cache_creation/ephemeral_1h_input_tokens"],
    ),
    (
        Counter::CacheWrite30m,
        &["/input_tokens_details/cache_write_tokens_details/ttl_30m_tokens"],
    ),
    (
        Counter::CacheWrite12h,
        &["/input_tokens_details/cache_write_tokens_details/ttl_12h_tokens"],
    ),
    (
        Counter::InputImages,
        &["/input_tokens_details/image_tokens"],
    ),
    (Counter::InputAudio, &["/input_tokens_details/audio_tokens"]),
    (
        Counter::Reasoning,
        &["/output_tokens_details/reasoning_tokens"],
    ),
    (
        Counter::OutputImages,
        &["/output_tokens_details/image_tokens"],
    ),
    (
        Counter::OutputAudio,
        &["/output_tokens_details/audio_tokens"],
    ),
];

/// Which counters a Messages reply reports. [`WireUsage`] has their values.
const MESSAGES: Fields = &[
    (
        Counter::Input,
        &[
            "/input_tokens",
            "/prompt_tokens",
            "/prompt_cache_miss_tokens",
        ],
    ),
    (Counter::Output, &["/output_tokens"]),
    (
        Counter::CacheRead,
        &[
            "/cache_read_input_tokens",
            "/cached_tokens",
            "/prompt_tokens_details/cached_tokens",
            "/prompt_cache_hit_tokens",
        ],
    ),
    (Counter::CacheWrite, &["/cache_creation_input_tokens"]),
    (
        Counter::CacheWrite5m,
        &["/cache_creation/ephemeral_5m_input_tokens"],
    ),
    (
        Counter::CacheWrite1h,
        &["/cache_creation/ephemeral_1h_input_tokens"],
    ),
];

/// The native and the other spelling of each list that a counter adds up.
type Details = &'static [(Counter, &'static [[&'static str; 2]])];

/// GenerateContent lists the kinds of content of each count.
const GOOGLE_DETAILS: &[(&str, Details)] = &[
    (
        "IMAGE",
        &[
            (Counter::InputImages, GOOGLE_INPUT_DETAILS),
            (
                Counter::CachedImages,
                &[["cacheTokensDetails", "cache_tokens_details"]],
            ),
            (Counter::OutputImages, GOOGLE_OUTPUT_DETAILS),
        ],
    ),
    (
        "AUDIO",
        &[
            (Counter::InputAudio, GOOGLE_INPUT_DETAILS),
            (Counter::OutputAudio, GOOGLE_OUTPUT_DETAILS),
        ],
    ),
];
const GOOGLE_INPUT_DETAILS: &[[&str; 2]] = &[
    ["promptTokensDetails", "prompt_tokens_details"],
    [
        "toolUsePromptTokensDetails",
        "tool_use_prompt_tokens_details",
    ],
];
const GOOGLE_OUTPUT_DETAILS: &[[&str; 2]] =
    &[["candidatesTokensDetails", "candidates_tokens_details"]];

/// The sum of one kind of content. `None` if no list names it, and
/// `Some(None)` if one names it without a valid count.
fn count_modality<'a>(
    modality: &str,
    lists: impl Iterator<Item = &'a Value>,
) -> Option<Option<u64>> {
    let entries = lists.filter_map(Value::as_array).flatten();
    let entries = entries.filter(|entry| {
        let kind = entry.get("modality").and_then(Value::as_str);
        kind == Some(modality)
    });
    let counts = entries.map(|entry| {
        let count = entry.get("tokenCount").or_else(|| entry.get("token_count"));
        // An entry without a count stands for zero.
        count.map_or(Some(0), UsageCounters::count)
    });
    counts.reduce(|sum, count| sum?.checked_add(count?))
}

/// The latest number of one counter. An invalid report does not erase it,
/// because a conversion still passes it on.
#[derive(Clone, Copy, Debug, Default)]
struct Reading {
    number: Option<u64>,
    is_invalid: bool,
}

impl Reading {
    /// `None` leaves the count as it is, and `Some(None)` is invalid.
    fn replace(&mut self, report: Option<Option<u64>>) {
        if let Some(number) = report {
            self.number = number.or(self.number);
            self.is_invalid = number.is_none();
        }
    }

    fn count(self) -> Count {
        match self {
            Self {
                is_invalid: true, ..
            } => Count::Invalid,
            Self { number: None, .. } => Count::Missing,
            Self { number, .. } => number.into(),
        }
    }
}

/// The latest report of each counter. Shared with the conversions of Chat and
/// Responses, so that each field name is known in one place.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Readings([Reading; Counter::ALL.len()]);

impl Readings {
    fn get(&self, counter: Counter) -> Reading {
        self.0[counter as usize]
    }

    fn set(&mut self, counter: Counter, reading: Reading) {
        self.0[counter as usize] = reading;
    }

    fn replace(&mut self, counter: Counter, report: Option<Option<u64>>) {
        self.0[counter as usize].replace(report);
    }

    fn count(&self, counter: Counter) -> Count {
        self.get(counter).count()
    }

    /// The report exists, but it is not an object with counts.
    fn reject(&mut self) {
        for counter in [Counter::Input, Counter::Output] {
            self.replace(counter, Some(None));
        }
    }

    /// Returns whether the report has a valid output count.
    pub(crate) fn observe(&mut self, fields: Fields, usage: &Value) -> bool {
        let find = |paths: &[&str]| {
            let present = paths.iter().filter_map(|path| usage.pointer(path));
            let mut present = present.filter(|value| !value.is_null());
            let first = present.next()?.as_u64();
            Some(first.or_else(|| present.find_map(Value::as_u64)))
        };
        let has = |counter| {
            let mut own = fields.iter().filter(|(field, _)| *field == counter);
            own.any(|(_, paths)| find(paths).flatten().is_some())
        };
        let has_output = has(Counter::Output);
        if has_output || has(Counter::Input) {
            // An older total does not cover what changed since.
            self.set(Counter::Total, Reading::default());
        }
        for (counter, paths) in fields {
            self.replace(*counter, find(paths));
        }
        has_output
    }

    /// The latest valid number, for a conversion.
    pub(crate) fn number(&self, counter: Counter) -> Option<u64> {
        self.get(counter).number
    }

    /// The counts that the conversions of Chat and Responses have in common.
    /// `None` without an input and an output count.
    pub(crate) fn to_ir(self) -> Option<IrUsage> {
        let (input_tokens, output_tokens) = self
            .number(Counter::Input)
            .zip(self.number(Counter::Output))?;
        // An older number must not stand in for an invalid cache write.
        let latest = |counter| {
            let reading = self.get(counter);
            reading.number.filter(|_| !reading.is_invalid)
        };
        let writes = CacheWriteTiers {
            reported_total: latest(Counter::CacheWrite),
            invalid_total: self.get(Counter::CacheWrite).is_invalid,
            ttl_30m_tokens: latest(Counter::CacheWrite30m),
            ttl_12h_tokens: latest(Counter::CacheWrite12h),
        };
        let written = writes.reported_total.or_else(|| writes.lifetime_total());
        Some(IrUsage {
            input_tokens,
            output_tokens,
            cache_read_tokens: self.number(Counter::CacheRead),
            cache_creation_tokens: written.filter(|_| !writes.invalid_total),
            cache_creation_5m_tokens: self.number(Counter::CacheWrite5m).unwrap_or(0),
            cache_creation_1h_tokens: self.number(Counter::CacheWrite1h).unwrap_or(0),
            cache_write_tiers: (writes != CacheWriteTiers::default()).then_some(writes),
            reasoning_tokens: self.number(Counter::Reasoning),
            input_image_tokens: self.number(Counter::InputImages),
            output_image_tokens: self.number(Counter::OutputImages),
            audio_input_tokens: self.number(Counter::InputAudio),
            audio_output_tokens: self.number(Counter::OutputAudio),
            ..IrUsage::default()
        })
    }
}

/// Where a reply ends. One event can finish one of several choices only.
#[derive(Clone, Copy, Debug, Default)]
struct End {
    is_reached: bool,
    has_failed: bool,
    /// One bit for each index of a choice or candidate.
    seen: u128,
    finished: u128,
    /// An index is too large to remember, so the end stays unknown.
    is_untracked: bool,
}

impl End {
    fn observe(&mut self, upstream: Dialect, event: &Value) {
        if self.has_failed {
            return;
        }
        let terminal = Terminal::read(upstream, event);
        self.has_failed = matches!(terminal, Some(Terminal::Failed(_)));
        let choices = match upstream {
            Dialect::OpenAiChatCompletions => event.get("choices"),
            Dialect::GeminiGenerateContent => {
                let response = event.get("response").unwrap_or(event);
                response.get("candidates")
            }
            _ => None,
        };
        let choices = choices.and_then(Value::as_array);
        let Some(choices) = choices.filter(|choices| !choices.is_empty() && !self.has_failed)
        else {
            self.is_reached |= terminal.is_some();
            return;
        };
        for choice in choices {
            let index = choice.get("index").and_then(Value::as_u64).unwrap_or(0);
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            let Some(bit) = 1u128.checked_shl(index) else {
                self.is_untracked = true;
                continue;
            };
            self.seen |= bit;
            let reason = if upstream == Dialect::OpenAiChatCompletions {
                let reason = choice.get("finish_reason").and_then(Value::as_str);
                reason.filter(|reason| !reason.is_empty())
            } else {
                let reason = choice.get("finishReason").and_then(Value::as_str);
                reason.filter(|reason| is_finish_reason(reason))
            };
            if reason.is_some() {
                self.finished |= bit;
            }
        }
        self.is_reached = !self.is_untracked && self.seen == self.finished;
    }
}
