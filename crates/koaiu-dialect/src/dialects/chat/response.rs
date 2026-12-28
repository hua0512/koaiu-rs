use serde_json::{Map, Value, json};

use crate::{
    DialectError, Result,
    dialects::responses,
    ir::{IrStopReason, IrUsage, RestoredResponsesTool, ReturnContext},
};

/// Normalize Chat-compatible providers before either response path projects a terminal.
pub(crate) fn finish_reason(reason: &str) -> IrStopReason {
    match reason {
        "" | "stop" | "end" | "eos" | "end_turn" | "stop_sequence" | "completed" | "complete" => {
            IrStopReason::EndTurn
        }
        "length" | "max_tokens" | "max_output_tokens" | "model_length" => IrStopReason::MaxTokens,
        "content_filter" | "safety" | "refusal" | "blocklist" | "prohibited_content" | "spii" => {
            IrStopReason::ContentFilter
        }
        "tool_calls" | "function_call" | "tool_use" => IrStopReason::ToolUse,
        _ => IrStopReason::Failed,
    }
}

pub(super) fn reconcile_finish(reason: IrStopReason, has_tools: bool) -> IrStopReason {
    if has_tools && reason == IrStopReason::EndTurn {
        IrStopReason::ToolUse
    } else {
        reason
    }
}

pub(crate) fn unknown_finish_error() -> Value {
    // Unknown extensions can carry sensitive content.
    json!({"code":"unknown_finish_reason","message":"unrecognized upstream finish reason"})
}

pub(super) fn validate_arguments(
    context: &ReturnContext,
    name: &str,
    arguments: &str,
) -> Result<()> {
    if !arguments.trim().is_empty()
        && !matches!(
            context.restored_tool(name),
            Some(RestoredResponsesTool::Custom { .. } | RestoredResponsesTool::ToolSearch)
        )
        && serde_json::from_str::<Value>(arguments).is_err()
    {
        return Err(DialectError::UnexpectedShape(
            "tool call arguments are invalid JSON",
        ));
    }
    Ok(())
}

#[derive(Debug, Default)]
pub(super) struct ChatUsage {
    input: Option<u64>,
    output: Option<u64>,
    total: Option<u64>,
    cached: Option<u64>,
    written: Option<u64>,
    invalid_written: bool,
    reasoning: Option<u64>,
    audio_in: Option<u64>,
    audio_out: Option<u64>,
    writes: Option<koaiu_protocol::CacheWriteTiers>,
}

impl ChatUsage {
    pub(super) fn observe(&mut self, usage: &Value) {
        let counter = |path: &str| usage.pointer(path).and_then(Value::as_u64);
        let input = counter("/prompt_tokens");
        let output = counter("/completion_tokens");
        if input.is_some() || output.is_some() {
            self.total = None;
        }
        self.input = input.or(self.input);
        self.output = output.or(self.output);
        self.total = counter("/total_tokens").or(self.total);
        self.cached = counter("/prompt_tokens_details/cached_tokens")
            .or_else(|| counter("/prompt_cache_hit_tokens"))
            .or(self.cached);
        self.audio_in = counter("/prompt_tokens_details/audio_tokens").or(self.audio_in);
        self.audio_out = counter("/completion_tokens_details/audio_tokens").or(self.audio_out);
        if let Some(count) = usage
            .pointer("/prompt_tokens_details/cache_write_tokens")
            .or_else(|| usage.pointer("/prompt_tokens_details/cache_creation_tokens"))
        {
            self.written = count.as_u64();
            self.invalid_written = self.written.is_none();
        }
        self.reasoning = counter("/completion_tokens_details/reasoning_tokens").or(self.reasoning);
        if let Some(details) = usage.pointer("/prompt_tokens_details/cache_write_tokens_details") {
            responses::observe_cache_write_tiers(self.writes.get_or_insert_default(), details);
        }
    }

    pub(super) fn into_ir(mut self) -> Option<IrUsage> {
        let (input_tokens, output_tokens) = self.input.zip(self.output)?;
        if let Some(writes) = self.writes.as_mut() {
            writes.reported_total = self.written;
            writes.invalid_total = self.invalid_written;
        } else if self.invalid_written {
            self.writes = Some(koaiu_protocol::CacheWriteTiers {
                reported_total: None,
                invalid_total: true,
                ..koaiu_protocol::CacheWriteTiers::default()
            });
        }
        let cache_creation_tokens = (!self.invalid_written)
            .then(|| {
                self.written.or_else(|| {
                    self.writes
                        .and_then(koaiu_protocol::CacheWriteTiers::lifetime_total)
                })
            })
            .flatten();
        Some(IrUsage {
            input_tokens,
            output_tokens,
            total_tokens: self
                .total
                .or_else(|| input_tokens.checked_add(output_tokens)),
            cache_read_tokens: self.cached.map(|c| c.min(input_tokens)),
            cache_creation_tokens,
            cache_creation_5m_tokens: 0,
            cache_creation_1h_tokens: 0,
            cache_write_tiers: self.writes,
            reasoning_tokens: self.reasoning,
            input_image_tokens: None,
            output_image_tokens: None,
            audio_input_tokens: self.audio_in,
            audio_output_tokens: self.audio_out,
            tool_use_prompt_tokens: None,
            web_search_requests: None,
            web_fetch_requests: None,
        })
    }
}

/// Project a Chat choice's failure into a bounded Responses error object.
#[must_use]
pub(crate) fn chat_choice_error(choice: &Value) -> Option<Value> {
    let error = choice.get("error").filter(|error| !error.is_null());
    if error.is_none() && choice.get("finish_reason").and_then(Value::as_str) != Some("error") {
        return None;
    }
    let mut projected = Map::new();
    for (field, limit) in [("code", 128), ("type", 128), ("message", 4096)] {
        if let Some(value) = error
            .and_then(|error| error.get(field))
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
        {
            let mut end = value.len().min(limit);
            while !value.is_char_boundary(end) {
                end -= 1;
            }
            projected.insert(field.to_owned(), Value::String(value[..end].to_owned()));
        }
    }
    let fallback_code = projected
        .get("type")
        .cloned()
        .unwrap_or_else(|| json!("upstream_error"));
    projected.entry("code".to_owned()).or_insert(fallback_code);
    projected.entry("message".to_owned()).or_insert_with(|| {
        let message = error
            .and_then(Value::as_str)
            .unwrap_or("upstream response failed");
        let mut end = message.len().min(4096);
        while !message.is_char_boundary(end) {
            end -= 1;
        }
        json!(&message[..end])
    });
    Some(Value::Object(projected))
}

/// Whether a response or stream frame reports an unsuccessful end, either
/// directly or through one of its choices.
pub(crate) fn reports_failure(value: &Value) -> bool {
    chat_choice_error(value).is_some()
        || value
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .any(|choice| {
                chat_choice_error(choice).is_some()
                    || choice
                        .get("finish_reason")
                        .and_then(Value::as_str)
                        .is_some_and(|reason| finish_reason(reason) == IrStopReason::Failed)
            })
}

const MAX_PENDING_WHITESPACE_BYTES: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ThinkTag {
    Think,
    Thinking,
    Thought,
}

impl ThinkTag {
    const ALL: [Self; 3] = [Self::Think, Self::Thinking, Self::Thought];

    const fn open(self) -> &'static [u8] {
        match self {
            Self::Think => b"<think>",
            Self::Thinking => b"<thinking>",
            Self::Thought => b"<thought>",
        }
    }

    const fn close(self) -> &'static [u8] {
        match self {
            Self::Think => b"</think>",
            Self::Thinking => b"</thinking>",
            Self::Thought => b"</thought>",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ThinkTagPhase {
    #[default]
    Pending,
    Inside(ThinkTag),
    TrimAfterClose,
    Passthrough,
}

/// O(1) Markdown code-context tracker used while scanning inside a leading
/// think tag so closing tags inside inline code or fenced blocks stay in
/// reasoning.
#[derive(Clone, Copy, Debug)]
struct MarkdownCodeState {
    at_line_start: bool,
    prev_newline: bool,
    fence_char: u8,
    fence_len: u8,
    inline_ticks: u8,
}

impl Default for MarkdownCodeState {
    fn default() -> Self {
        Self {
            at_line_start: true,
            prev_newline: false,
            fence_char: 0,
            fence_len: 0,
            inline_ticks: 0,
        }
    }
}

impl MarkdownCodeState {
    const fn in_code(&self) -> bool {
        self.fence_char != 0 || self.inline_ticks != 0
    }

    /// Consumes a prefix of `bytes` and returns the number of bytes consumed
    /// (always at least 1 when `bytes` is non-empty, always on an ASCII boundary
    /// when a delimiter is seen).
    fn advance_one(&mut self, bytes: &[u8]) -> usize {
        let b = bytes[0];
        if b == b'\n' {
            self.at_line_start = true;
            // Inline code spans do not cross blank lines (even split across chunks).
            if self.prev_newline && self.inline_ticks != 0 {
                self.inline_ticks = 0;
            }
            self.prev_newline = true;
            return 1;
        }
        if b == b'\r' {
            return 1;
        }
        self.prev_newline = false;

        if self.at_line_start && self.inline_ticks == 0 {
            if b == b' ' || b == b'\t' {
                return 1;
            }
            if b == b'`' || b == b'~' {
                let run = bytes.iter().take_while(|&&ch| ch == b).count();
                if run >= 3 {
                    let run_u8 = run.min(u8::MAX as usize) as u8;
                    if self.fence_char == 0 {
                        self.fence_char = b;
                        self.fence_len = run_u8;
                        self.at_line_start = false;
                        return run;
                    }
                    if self.fence_char == b && run_u8 >= self.fence_len {
                        let tail = &bytes[run..];
                        let rest_blank = tail
                            .iter()
                            .take_while(|&&ch| ch != b'\n')
                            .all(|&ch| matches!(ch, b' ' | b'\t' | b'\r'));
                        if rest_blank {
                            self.fence_char = 0;
                            self.fence_len = 0;
                            self.at_line_start = false;
                            return run;
                        }
                    }
                }
            }
            self.at_line_start = false;
        }

        if self.fence_char == 0 && b == b'`' {
            let run = bytes.iter().take_while(|&&ch| ch == b'`').count();
            let run_u8 = run.min(u8::MAX as usize) as u8;
            if self.inline_ticks == 0 {
                self.inline_ticks = run_u8;
            } else if self.inline_ticks == run_u8 {
                self.inline_ticks = 0;
            }
            return run;
        }

        1
    }
}

/// Output fragments emitted by [`ThinkTagSplitter::push`] or [`ThinkTagSplitter::finish`].
#[derive(Debug, Default, Eq, PartialEq)]
pub(crate) struct SplitFragments {
    pub(crate) reasoning: String,
    pub(crate) text: String,
}

/// Stateful extractor for a leading `<think>`, `<thinking>`, or `<thought>` block
/// in Chat Completions `content`.
///
/// Once disabled (by an explicit reasoning field) or transitioned past the opening
/// prefix, subsequent chunks take the single-branch `Passthrough` fast path with
/// zero allocation.
#[derive(Debug, Default)]
pub(crate) struct ThinkTagSplitter {
    phase: ThinkTagPhase,
    buf: String,
    code: MarkdownCodeState,
}

impl ThinkTagSplitter {
    #[must_use]
    pub(crate) const fn is_passthrough(&self) -> bool {
        matches!(self.phase, ThinkTagPhase::Passthrough)
    }

    pub(crate) fn disable(&mut self) {
        self.phase = ThinkTagPhase::Passthrough;
        self.buf.clear();
    }

    /// Processes one incoming content chunk and splits any leading think block
    /// into `reasoning` and trailing visible `text`.
    pub(crate) fn push(&mut self, chunk: &str) -> SplitFragments {
        let mut out = SplitFragments::default();
        if chunk.is_empty() {
            return out;
        }
        let mut rest = chunk;
        loop {
            match self.phase {
                ThinkTagPhase::Passthrough => {
                    out.text.push_str(rest);
                    break;
                }
                ThinkTagPhase::TrimAfterClose => {
                    let trimmed = rest.trim_start_matches(|c: char| c.is_ascii_whitespace());
                    if trimmed.is_empty() {
                        break;
                    }
                    self.phase = ThinkTagPhase::Passthrough;
                    rest = trimmed;
                }
                ThinkTagPhase::Pending => {
                    if self.buf.is_empty() {
                        let trimmed = rest.trim_start_matches(|c: char| c.is_ascii_whitespace());
                        if trimmed.is_empty() {
                            if rest.len() > MAX_PENDING_WHITESPACE_BYTES {
                                self.phase = ThinkTagPhase::Passthrough;
                                out.text.push_str(rest);
                            } else {
                                self.buf.push_str(rest);
                            }
                            break;
                        }
                        if !trimmed.starts_with('<') {
                            self.phase = ThinkTagPhase::Passthrough;
                            out.text.push_str(rest);
                            break;
                        }
                    }
                    self.buf.push_str(rest);
                    let ws_len = self.buf.len()
                        - self
                            .buf
                            .trim_start_matches(|c: char| c.is_ascii_whitespace())
                            .len();
                    let candidate = &self.buf.as_bytes()[ws_len..];
                    if candidate.is_empty() {
                        if self.buf.len() > MAX_PENDING_WHITESPACE_BYTES {
                            self.phase = ThinkTagPhase::Passthrough;
                            out.text.push_str(&self.buf);
                            self.buf.clear();
                        }
                        break;
                    }
                    if let Some((tag, open_len)) = match_open_tag(candidate) {
                        let tail_start = ws_len + open_len;
                        let tail = self.buf[tail_start..].to_owned();
                        self.buf.clear();
                        self.code = MarkdownCodeState::default();
                        self.phase = ThinkTagPhase::Inside(tag);
                        if tail.is_empty() {
                            break;
                        }
                        self.push_inside(tag, &tail, &mut out);
                        break;
                    }
                    if is_open_tag_prefix(candidate) {
                        break;
                    }
                    self.phase = ThinkTagPhase::Passthrough;
                    out.text.push_str(&self.buf);
                    self.buf.clear();
                    break;
                }
                ThinkTagPhase::Inside(tag) => {
                    self.push_inside(tag, rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    pub(crate) fn finish(&mut self) -> SplitFragments {
        let mut out = SplitFragments::default();
        if self.buf.is_empty() {
            return out;
        }
        match self.phase {
            ThinkTagPhase::Pending => {
                out.text.push_str(&self.buf);
                self.buf.clear();
                self.phase = ThinkTagPhase::Passthrough;
            }
            ThinkTagPhase::Inside(_) => {
                out.reasoning.push_str(&self.buf);
                self.buf.clear();
            }
            ThinkTagPhase::TrimAfterClose | ThinkTagPhase::Passthrough => {
                self.buf.clear();
            }
        }
        out
    }

    fn push_inside(&mut self, tag: ThinkTag, chunk: &str, out: &mut SplitFragments) {
        let close = tag.close();
        // Fast path: no buffered partial close tag, not in Markdown code, and no
        // `<`, `` ` ``, or `~` in the chunk (SIMD-accelerated scan).
        if self.buf.is_empty()
            && !self.code.in_code()
            && memchr::memchr3(b'<', b'`', b'~', chunk.as_bytes()).is_none()
        {
            if let Some(last_nl) = memchr::memrchr(b'\n', chunk.as_bytes()) {
                let tail = &chunk.as_bytes()[last_nl + 1..];
                self.code.at_line_start = tail.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r'));
            } else if self.code.at_line_start {
                self.code.at_line_start = chunk
                    .as_bytes()
                    .iter()
                    .all(|&b| matches!(b, b' ' | b'\t' | b'\r'));
            }
            self.code.prev_newline = chunk.as_bytes().last() == Some(&b'\n');
            out.reasoning.push_str(chunk);
            return;
        }

        let owned;
        let data: &str = if self.buf.is_empty() {
            chunk
        } else {
            self.buf.push_str(chunk);
            owned = std::mem::take(&mut self.buf);
            &owned
        };
        let bytes = data.as_bytes();
        let mut i = 0usize;

        while i < bytes.len() {
            if !self.code.in_code() && bytes[i] == b'<' {
                let remaining = &bytes[i..];
                if remaining.len() >= close.len() {
                    if remaining[..close.len()].eq_ignore_ascii_case(close) {
                        out.reasoning.push_str(&data[..i]);
                        let after = &data[i + close.len()..];
                        self.phase = ThinkTagPhase::TrimAfterClose;
                        let trimmed = after.trim_start_matches(|c: char| c.is_ascii_whitespace());
                        if !trimmed.is_empty() {
                            self.phase = ThinkTagPhase::Passthrough;
                            out.text.push_str(trimmed);
                        }
                        return;
                    }
                } else if close[..remaining.len()].eq_ignore_ascii_case(remaining) {
                    // Partial closing tag at chunk end: hold only the tail for the next chunk.
                    out.reasoning.push_str(&data[..i]);
                    self.buf.push_str(&data[i..]);
                    return;
                }
            }

            let b = bytes[i];
            // Hold short trailing backtick/tilde runs that touch a chunk boundary so
            // fences or multi-tick inline spans split across SSE deltas are seen whole.
            if (b == b'`' || (self.code.at_line_start && b == b'~'))
                && bytes[i..].len() < 16
                && bytes[i..].iter().all(|&ch| ch == b)
            {
                out.reasoning.push_str(&data[..i]);
                self.buf.push_str(&data[i..]);
                return;
            }

            if matches!(b, b'\n' | b'\r' | b' ' | b'\t' | b'`' | b'~') {
                i += self.code.advance_one(&bytes[i..]);
            } else {
                self.code.at_line_start = false;
                self.code.prev_newline = false;
                i += 1;
                let next_special = if self.code.in_code() {
                    memchr::memchr3(b'`', b'~', b'\n', &bytes[i..])
                } else {
                    memchr::memchr3(b'<', b'`', b'\n', &bytes[i..])
                };
                if let Some(offset) = next_special {
                    i += offset;
                } else {
                    i = bytes.len();
                }
            }
        }

        out.reasoning.push_str(data);
    }
}

fn match_open_tag(candidate: &[u8]) -> Option<(ThinkTag, usize)> {
    for tag in ThinkTag::ALL {
        let open = tag.open();
        if candidate.len() >= open.len() && candidate[..open.len()].eq_ignore_ascii_case(open) {
            return Some((tag, open.len()));
        }
    }
    None
}

fn is_open_tag_prefix(candidate: &[u8]) -> bool {
    ThinkTag::ALL.iter().any(|tag| {
        let open = tag.open();
        candidate.len() < open.len() && open[..candidate.len()].eq_ignore_ascii_case(candidate)
    })
}

/// Splits a complete Chat Completions message string into optional leading
/// `<think>`/`<thinking>`/`<thought>` reasoning and remaining visible text.
///
/// Zero-allocation fast path when `content` does not start with `<`.
#[must_use]
pub(crate) fn split_leading_think_tag(content: &str) -> (Option<String>, String) {
    let trimmed = content.trim_start_matches(|c: char| c.is_ascii_whitespace());
    if !trimmed.starts_with('<') {
        return (None, content.to_owned());
    }
    let mut splitter = ThinkTagSplitter::default();
    let mut parts = splitter.push(content);
    let tail = splitter.finish();
    parts.reasoning.push_str(&tail.reasoning);
    parts.text.push_str(&tail.text);
    let reasoning = (!parts.reasoning.is_empty()).then_some(parts.reasoning);
    (reasoning, parts.text)
}
