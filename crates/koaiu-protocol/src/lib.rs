#![forbid(unsafe_code)]

//! Shared wire identifiers, reasoning limits and token counters.
//!
//! An omitted effort is distinct from an explicit request to disable reasoning.
//! Unknown spellings are rejected.
//!
//! ```
//! use koaiu_protocol::ReasoningEffort;
//! assert_eq!(ReasoningEffort::from_request_str("extra-high"), Some(ReasoningEffort::Xhigh));
//! assert_eq!(ReasoningEffort::from_request_str("none"), Some(ReasoningEffort::None));
//! assert_eq!(ReasoningEffort::from_request_str("unknown"), None);
//! ```

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// Maximum serialized size of opaque provider reasoning replay material per response.
pub const MAX_OPAQUE_REASONING_BYTES: usize = 256 * 1024;

/// Maximum number of distinct opaque provider reasoning materials per response.
pub const MAX_OPAQUE_REASONING_MATERIALS: usize = 64;

/// Maximum replayed opaque reasoning across one request's conversation history.
///
/// A long history can contain a distinct provider signature for each
/// reasoning turn or tool call. Bound their combined size across turns.
pub const MAX_REPLAY_OPAQUE_REASONING_BYTES: usize = 16 * 1024 * 1024;

/// Maximum distinct opaque reasoning materials replayed across one request.
pub const MAX_REPLAY_OPAQUE_REASONING_MATERIALS: usize = 4096;

/// Wire-format dialect identifier.
///
/// [`Dialect::as_str`], `Display`, `FromStr` and Serde all use the same name,
/// so a value from a configuration file or a log line can be read back.
///
/// ```
/// use koaiu_protocol::Dialect;
///
/// let dialect: Dialect = "openai_responses".parse().unwrap();
/// assert_eq!(dialect, Dialect::OpenAiResponses);
/// assert_eq!(dialect.to_string(), "openai_responses");
/// assert!("responses".parse::<Dialect>().is_err());
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Dialect {
    /// Anthropic Messages.
    AnthropicMessages,
    /// OpenAI Responses, including Codex Responses.
    #[serde(rename = "openai_responses")]
    OpenAiResponses,
    /// OpenAI Chat Completions.
    #[serde(rename = "openai_chat_completions")]
    OpenAiChatCompletions,
    /// Google Generative Language `generateContent` / `streamGenerateContent`.
    GeminiGenerateContent,
    /// OpenAI structured Decisions API.
    #[serde(rename = "openai_decisions")]
    OpenAiDecisions,
    /// System One structured Decisions API.
    SystemOne,
    /// Native Seedance durable media task JSON.
    SeedanceTasks,
    /// Text-to-speech synthesis.
    AudioSpeech,
    /// Speech-to-text transcription and translation.
    AudioTranscription,
    /// Realtime audio WebSocket sessions.
    AudioRealtime,
    /// Standalone web search, page retrieval and text extraction.
    WebSearch,
}

impl Dialect {
    /// Every dialect, for reading names back.
    const ALL: [Self; 11] = [
        Self::AnthropicMessages,
        Self::OpenAiResponses,
        Self::OpenAiChatCompletions,
        Self::GeminiGenerateContent,
        Self::OpenAiDecisions,
        Self::SystemOne,
        Self::SeedanceTasks,
        Self::AudioSpeech,
        Self::AudioTranscription,
        Self::AudioRealtime,
        Self::WebSearch,
    ];

    /// The stable name of this dialect.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnthropicMessages => "anthropic_messages",
            Self::OpenAiResponses => "openai_responses",
            Self::OpenAiChatCompletions => "openai_chat_completions",
            Self::GeminiGenerateContent => "gemini_generate_content",
            Self::OpenAiDecisions => "openai_decisions",
            Self::SystemOne => "system_one",
            Self::SeedanceTasks => "seedance_tasks",
            Self::AudioSpeech => "audio_speech",
            Self::AudioTranscription => "audio_transcription",
            Self::AudioRealtime => "audio_realtime",
            Self::WebSearch => "web_search",
        }
    }
}

impl fmt::Display for Dialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

impl FromStr for Dialect {
    type Err = UnknownDialect;

    /// Read the exact name from [`Dialect::as_str`].
    fn from_str(name: &str) -> Result<Self, UnknownDialect> {
        let mut all = Self::ALL.into_iter();
        all.find(|dialect| dialect.as_str() == name)
            .ok_or(UnknownDialect(()))
    }
}

/// The error for a name that is not a [`Dialect`]. Its message lists the
/// known names and does not repeat the input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnknownDialect(());

impl fmt::Display for UnknownDialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unknown dialect, expected one of ")?;
        for (index, dialect) in Dialect::ALL.into_iter().enumerate() {
            let separator = if index == 0 { "" } else { ", " };
            write!(f, "{separator}{dialect}")?;
        }
        Ok(())
    }
}

impl std::error::Error for UnknownDialect {}

/// Explicit reasoning effort accepted on supported generation requests.
/// Providers add levels, so match with a wildcard.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ReasoningEffort {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    #[must_use]
    pub fn from_request_str(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        if let Some(value) = Self::canonical(raw) {
            return Some(value);
        }
        let mut compact = [0; 9];
        let mut len = 0;
        for byte in raw.bytes().filter(|b| !matches!(b, b'-' | b'_' | b' ')) {
            *compact.get_mut(len)? = byte.to_ascii_lowercase();
            len += 1;
        }
        Self::canonical(std::str::from_utf8(&compact[..len]).ok()?)
    }

    fn canonical(raw: &str) -> Option<Self> {
        match raw {
            "none" => Some(Self::None),
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "extrahigh" => Some(Self::Xhigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Minimal => 1,
            Self::Low => 2,
            Self::Medium => 3,
            Self::High => 4,
            Self::Xhigh => 5,
            Self::Max => 6,
        }
    }
}

/// Provider-observed tiered cache writes by retention lifetime. Missing counters
/// are distinct from a reported zero even when their sum is zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct CacheWriteTiers {
    /// Original aggregate, when observed separately from the two lifetime counters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reported_total: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub invalid_total: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl_30m_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl_12h_tokens: Option<u64>,
}

impl CacheWriteTiers {
    #[must_use]
    pub fn lifetime_total(self) -> Option<u64> {
        self.ttl_30m_tokens?.checked_add(self.ttl_12h_tokens?)
    }

    #[must_use]
    pub fn complete(self, total: u64) -> bool {
        !self.invalid_total
            && self.reported_total.is_none_or(|reported| reported == total)
            && self.lifetime_total() == Some(total)
    }
}

/// Disjoint input counters. The aggregate on some wires includes both cache buckets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InputTokens {
    uncached: u64,
    read: u64,
    written: u64,
}

impl InputTokens {
    /// Split an inclusive count, giving reads priority over writes on overlap.
    #[must_use]
    pub fn from_inclusive(total: u64, read: u64, written: u64) -> Self {
        let read = read.min(total);
        let remaining = total - read;
        let written = written.min(remaining);
        Self {
            uncached: remaining - written,
            read,
            written,
        }
    }

    /// Reject buckets whose sum cannot be represented.
    #[must_use]
    pub fn from_buckets(uncached: u64, read: u64, written: u64) -> Option<Self> {
        uncached.checked_add(read)?.checked_add(written)?;
        Some(Self {
            uncached,
            read,
            written,
        })
    }

    #[must_use]
    pub const fn uncached(self) -> u64 {
        self.uncached
    }

    #[must_use]
    pub const fn cache_read(self) -> u64 {
        self.read
    }

    #[must_use]
    pub const fn cache_creation(self) -> u64 {
        self.written
    }

    #[must_use]
    pub const fn total(self) -> u64 {
        self.uncached + self.read + self.written
    }
}

/// Complete token counts. No default is provided because absence of a reading
/// differs from a measured zero. Subsets never increase their parent total.
///
/// ```
/// use koaiu_protocol::{InputTokens, TokenUsage};
/// let input = InputTokens::from_inclusive(1000, 250, 150);
/// let usage = TokenUsage::new(input, 80).unwrap().with_reasoning(Some(30));
/// assert_eq!(usage.input().uncached(), 600);
/// assert_eq!(usage.total(), 1080);
/// assert_eq!(usage.reasoning(), Some(30));
/// assert_eq!(usage.input_images(), None);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use]
pub struct TokenUsage {
    input: InputTokens,
    output: u64,
    reasoning: Option<u64>,
    input_images: Option<u64>,
    cached_images: Option<u64>,
    output_images: Option<u64>,
    writes: Option<CacheWriteTiers>,
}

impl TokenUsage {
    /// Reject totals outside the range of an unsigned token count.
    #[must_use]
    pub fn new(input: InputTokens, output: u64) -> Option<Self> {
        input.total().checked_add(output)?;
        Some(Self {
            input,
            output,
            reasoning: None,
            input_images: None,
            cached_images: None,
            output_images: None,
            writes: None,
        })
    }

    pub fn with_reasoning(mut self, count: Option<u64>) -> Self {
        self.reasoning = count.map(|n| n.min(self.output));
        self
    }

    pub fn with_input_images(mut self, uncached: Option<u64>, cached: Option<u64>) -> Self {
        self.input_images = uncached.map(|n| n.min(self.input.uncached()));
        self.cached_images = cached.map(|n| n.min(self.input.cache_read()));
        self
    }

    /// Tokens of generated images, as a part of the output.
    pub fn with_output_images(mut self, count: Option<u64>) -> Self {
        self.output_images = count.map(|n| n.min(self.output));
        self
    }

    /// Preserve the original report, including contradictory or invalid totals.
    pub fn with_cache_writes(mut self, writes: Option<CacheWriteTiers>) -> Self {
        self.writes = writes;
        self
    }

    #[must_use]
    pub const fn input(self) -> InputTokens {
        self.input
    }

    #[must_use]
    pub const fn output(self) -> u64 {
        self.output
    }

    #[must_use]
    pub const fn total(self) -> u64 {
        self.input.total() + self.output
    }

    #[must_use]
    pub const fn reasoning(self) -> Option<u64> {
        self.reasoning
    }

    /// Tokens of images outside the cache buckets. This is never the number
    /// of pictures, and neither are the other two image counts.
    #[must_use]
    pub const fn input_images(self) -> Option<u64> {
        self.input_images
    }

    /// Tokens of images among the cache reads.
    #[must_use]
    pub const fn cached_images(self) -> Option<u64> {
        self.cached_images
    }

    /// Tokens of generated images.
    #[must_use]
    pub const fn output_images(self) -> Option<u64> {
        self.output_images
    }

    #[must_use]
    pub const fn cache_writes(self) -> Option<CacheWriteTiers> {
        self.writes
    }
}

/// Native search protocol and whether its controls can cross protocols.
/// Chat can originate a portable search, but cannot host one translated
/// from another protocol.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SearchPortability {
    pub native_dialect: Dialect,
    pub portable: bool,
}

impl SearchPortability {
    #[must_use]
    pub const fn allows_dialect(self, dialect: Dialect) -> bool {
        matches!(
            (self.native_dialect, dialect),
            (Dialect::AnthropicMessages, Dialect::AnthropicMessages)
                | (Dialect::OpenAiResponses, Dialect::OpenAiResponses)
                | (
                    Dialect::GeminiGenerateContent,
                    Dialect::GeminiGenerateContent
                )
                | (
                    Dialect::OpenAiChatCompletions,
                    Dialect::OpenAiChatCompletions
                )
        ) || (self.portable
            && matches!(
                dialect,
                Dialect::AnthropicMessages
                    | Dialect::OpenAiResponses
                    | Dialect::GeminiGenerateContent
            ))
    }
}
