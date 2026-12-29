//! Anthropic Messages envelopes and content blocks.
//!
//! Unknown block shapes and additional envelope fields are preserved when
//! deserializing and serializing these types.

use crate::ir::{IrStopReason, IrUsage};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::dialects::null_as_default;

/// An Anthropic Messages request body (`POST /v1/messages`).
#[derive(Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Request {
    /// Empty when the client omits it. Conversion then needs an override.
    #[serde(default)]
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<System>,
    pub max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tools: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    /// Every field not modeled above, preserved for round-trip.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The `system` field: a bare string or an array of content blocks.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub(crate) enum System {
    Text(String),
    Blocks(Vec<Value>),
}

/// One conversation turn.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Message {
    pub role: String,
    pub content: Content,
}

/// Message content: a bare string or an array of blocks.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub(crate) enum Content {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

impl Content {
    /// Consume the content into a block list without cloning existing blocks,
    /// promoting the bare-string form to a single text block.
    #[must_use]
    pub(crate) fn into_blocks(self) -> Vec<ContentBlock> {
        match self {
            Content::Text(s) => vec![ContentBlock::text(s)],
            Content::Blocks(blocks) => blocks,
        }
    }
}

/// A content block. Known types are typed; unknown types round-trip as
/// raw JSON via [`ContentBlock::Unknown`].
///
/// `Unknown` MUST be the last variant: serde tries the untagged
/// variants top-to-bottom, so the typed `Known(..)` forms get first
/// refusal and only genuinely unmodeled blocks fall through.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub(crate) enum ContentBlock {
    Known(KnownBlock),
    Unknown(Value),
}

/// The content-block types the converters translate.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum KnownBlock {
    Text {
        text: String,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    Thinking {
        thinking: String,
        #[serde(serialize_with = "serialize_thinking_signature")]
        signature: Option<String>,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: Value,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
}

// Untagged decoding can fall back to Unknown for a malformed known block.
// Validate calls before either a history or a reply can omit them. A call of
// the type for unfinished ones becomes one with that mark.
pub(super) fn check_tool_blocks(blocks: &mut [ContentBlock]) -> crate::Result<()> {
    let mut ids = std::collections::HashSet::new();
    for block in blocks {
        if let ContentBlock::Unknown(raw) = block
            && is_unfinished_call(raw)
        {
            let mut call = std::mem::take(raw);
            call["type"] = "tool_use".into();
            call["incomplete"] = true.into();
            let call = serde_json::from_value(call);
            *block = call.map_err(|_| crate::DialectError::UnexpectedShape("anthropic tool"))?;
        }
        match block {
            ContentBlock::Known(KnownBlock::ToolUse {
                id, name, input, ..
            }) => {
                if id.trim().is_empty() || name.trim().is_empty() || !ids.insert(id.as_str()) {
                    return Err(crate::DialectError::UnexpectedShape(
                        "anthropic tool identity",
                    ));
                }
                if input.is_null() {
                    *input = Value::Object(Map::new());
                } else if !input.is_object() {
                    return Err(crate::DialectError::UnexpectedShape("anthropic tool input"));
                }
            }
            ContentBlock::Unknown(raw)
                if raw.get("type").and_then(Value::as_str) == Some("tool_use") =>
            {
                return Err(crate::DialectError::UnexpectedShape(
                    "anthropic tool identity",
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

/// The type that a provider can give a call which it did not finish.
const INCOMPLETE_TOOL_USE: &str = "incomplete_tool_use";

/// Whether a block of that type shows which call it is. Without this it stays
/// an unknown block.
pub(super) fn is_unfinished_call(block: &Value) -> bool {
    let has_text = |key: &str| {
        let text = block[key].as_str();
        text.is_some_and(|text| !text.trim().is_empty())
    };
    let input = &block["input"];
    block["type"] == INCOMPLETE_TOOL_USE
        && has_text("id")
        && has_text("name")
        && (input.is_null() || input.is_object())
}

/// Whether the client runs the tool of a block with this type, and not the
/// provider.
pub(crate) fn is_client_call(kind: &str) -> bool {
    matches!(kind, "tool_use" | INCOMPLETE_TOOL_USE)
}

/// Whether a block says of itself that it is unfinished. This counts for any
/// input, also if it is complete JSON, and for any stop reason.
pub(crate) fn says_unfinished(block: &Map<String, Value>) -> bool {
    block.get("incomplete") == Some(&Value::Bool(true))
        || block.get("type").and_then(Value::as_str) == Some(INCOMPLETE_TOOL_USE)
}

/// Whether the event that opens or closes a block says this about it, with a
/// field of its own or in the block that it contains.
pub(crate) fn event_says_unfinished(event: &Map<String, Value>) -> bool {
    let block = event.get("content_block").and_then(Value::as_object);
    event.get("incomplete") == Some(&Value::Bool(true)) || block.is_some_and(says_unfinished)
}

/// How a Messages reply ended. `stop_details` can explain the reason but do
/// not change it. A reason that is not known here ends the turn, because it
/// does not say that something is missing.
pub(crate) fn stop_reason(reason: &str) -> IrStopReason {
    match reason {
        "refusal" => IrStopReason::ContentFilter,
        // The last two are no token limits. No other format has a name for
        // them, but the reply is also shorter than the model intended.
        "max_tokens"
        | "model_context_window_exceeded"
        | "schema_enforcement_failed"
        | "server_timeout" => IrStopReason::MaxTokens,
        "tool_use" => IrStopReason::ToolUse,
        "pause_turn" => IrStopReason::PauseTurn,
        "compaction" => IrStopReason::Compaction,
        _ => IrStopReason::EndTurn,
    }
}

fn serialize_thinking_signature<S>(
    signature: &Option<String>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_str(signature.as_deref().unwrap_or_default())
}

pub(crate) fn error_type_for_code(code: &str) -> &'static str {
    let code = code.to_ascii_lowercase();
    if code.contains("rate_limit") {
        "rate_limit_error"
    } else if code.contains("billing") || code.contains("insufficient_quota") {
        "billing_error"
    } else if code.contains("not_found") {
        "not_found_error"
    } else if code.contains("too_large") {
        "request_too_large"
    } else if code.contains("auth") || code.contains("unauthorized") {
        "authentication_error"
    } else if code.contains("permission") || code.contains("forbidden") {
        "permission_error"
    } else if code.contains("invalid") || code.contains("request") {
        "invalid_request_error"
    } else if code.contains("overload") {
        "overloaded_error"
    } else {
        "api_error"
    }
}

pub(crate) fn responses_error_type(value: &Value, code: &str) -> &'static str {
    if crate::dialects::responses::terminal::is_statusless_request_error(value) {
        "invalid_request_error"
    } else {
        error_type_for_code(code)
    }
}

impl ContentBlock {
    /// Convenience constructor for a plain text block.
    #[must_use]
    pub(crate) fn text(text: impl Into<String>) -> Self {
        ContentBlock::Known(KnownBlock::Text {
            text: text.into(),
            extra: Map::new(),
        })
    }
}

/// A non-streaming Anthropic response body.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Response {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub role: String,
    pub model: String,
    pub content: Vec<ContentBlock>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default)]
    pub stop_sequence: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Counts of tool invocations reported by the provider.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct ServerToolUsage {
    #[serde(default, skip_serializing_if = "is_zero")]
    pub web_search_requests: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub web_fetch_requests: u64,
}

/// Breakdown of cache-creation input tokens by ephemeral cache TTL tier.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct CacheCreationUsage {
    #[serde(default, skip_serializing_if = "is_zero")]
    pub ephemeral_5m_input_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub ephemeral_1h_input_tokens: u64,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Usage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_creation_input_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_read_input_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation: Option<CacheCreationUsage>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_server_tool_usage"
    )]
    pub server_tool_use: Option<ServerToolUsage>,
}

fn deserialize_server_tool_usage<'de, D>(
    deserializer: D,
) -> Result<Option<ServerToolUsage>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let usage = Option::<Value>::deserialize(deserializer)?;
    let Some(usage) = usage.as_ref() else {
        return Ok(None);
    };
    let web_search_requests = usage.get("web_search_requests").and_then(Value::as_u64);
    let web_fetch_requests = usage.get("web_fetch_requests").and_then(Value::as_u64);
    if web_search_requests.is_none() && web_fetch_requests.is_none() {
        return Ok(None);
    }
    Ok(Some(ServerToolUsage {
        web_search_requests: web_search_requests.unwrap_or(0),
        web_fetch_requests: web_fetch_requests.unwrap_or(0),
    }))
}

/// Cumulative Anthropic wire evidence. Compatible providers can report an inclusive
/// prompt total, while native input counts exclude reads and writes.
#[derive(Clone, Copy, Debug, Default)]
pub struct WireUsage {
    pub(crate) totals: Usage,
    cache_creation_5m: u64,
    cache_creation_1h: u64,
    reported_creation: Option<u64>,
    reported_read: u64,
    inclusive_prompt: Option<u64>,
}

impl WireUsage {
    // Metadata alone is not a measurement. An explicit zero is.
    pub(crate) fn observe_counts(observed: &mut Option<Self>, usage: &Value) {
        if usage.as_object().is_some_and(|fields| {
            fields.iter().any(|(key, value)| match key.as_str() {
                "input_tokens"
                | "output_tokens"
                | "cache_read_input_tokens"
                | "cache_creation_input_tokens"
                | "prompt_tokens"
                | "prompt_cache_hit_tokens"
                | "prompt_cache_miss_tokens"
                | "cached_tokens" => value.is_u64(),
                "cache_creation" => ["ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"]
                    .iter()
                    .any(|k| value.get(*k).is_some_and(Value::is_u64)),
                "server_tool_use" => ["web_search_requests", "web_fetch_requests"]
                    .iter()
                    .any(|k| value.get(*k).is_some_and(Value::is_u64)),
                "prompt_tokens_details" => value.get("cached_tokens").is_some_and(Value::is_u64),
                _ => false,
            })
        }) {
            observed.get_or_insert_default().observe(usage);
        }
    }

    pub(crate) fn snapshot(self) -> IrUsage {
        let totals = self.totals;
        let (tier_5m, tier_1h) = self.creation_tiers();
        let input_total = totals
            .input_tokens
            .saturating_add(totals.cache_read_input_tokens)
            .saturating_add(totals.cache_creation_input_tokens);
        IrUsage {
            input_tokens: input_total,
            output_tokens: totals.output_tokens,
            total_tokens: Some(input_total.saturating_add(totals.output_tokens)),
            cache_read_tokens: (totals.cache_read_input_tokens > 0)
                .then_some(totals.cache_read_input_tokens),
            cache_creation_tokens: (totals.cache_creation_input_tokens > 0)
                .then_some(totals.cache_creation_input_tokens),
            cache_creation_5m_tokens: tier_5m,
            cache_creation_1h_tokens: tier_1h,
            cache_write_tiers: None,
            reasoning_tokens: None,
            input_image_tokens: None,
            output_image_tokens: None,
            audio_input_tokens: None,
            audio_output_tokens: None,
            tool_use_prompt_tokens: None,
            web_search_requests: totals.server_tool_use.and_then(|s| {
                (s.web_search_requests > 0 || s.web_fetch_requests == 0)
                    .then_some(s.web_search_requests)
            }),
            web_fetch_requests: totals
                .server_tool_use
                .and_then(|s| (s.web_fetch_requests > 0).then_some(s.web_fetch_requests)),
        }
    }

    /// Input tokens outside both cache buckets.
    #[must_use]
    pub fn uncached_input(&self) -> u64 {
        self.totals.input_tokens
    }

    /// Input tokens restored from cache.
    #[must_use]
    pub fn cache_read(&self) -> u64 {
        self.totals.cache_read_input_tokens
    }

    /// Input tokens written to cache across all lifetimes.
    #[must_use]
    pub fn cache_creation(&self) -> u64 {
        self.totals.cache_creation_input_tokens
    }

    /// Cumulative output including any reasoning tokens.
    #[must_use]
    pub fn output_tokens(&self) -> u64 {
        self.totals.output_tokens
    }

    /// Five-minute and one-hour creation counts bounded by the aggregate, in that order.
    #[must_use]
    pub fn creation_tiers(&self) -> (u64, u64) {
        let parent = self.totals.cache_creation_input_tokens;
        let short = self.cache_creation_5m.min(parent);
        (short, self.cache_creation_1h.min(parent - short))
    }

    /// Merge only counters present in this snapshot. A reported write total remains
    /// authoritative when later deltas add detail about its component lifetimes.
    pub fn observe(&mut self, usage: &Value) {
        let number = |key: &str| usage.get(key).and_then(Value::as_u64);
        if let Some(count) = usage
            .pointer("/server_tool_use/web_search_requests")
            .and_then(Value::as_u64)
        {
            self.totals
                .server_tool_use
                .get_or_insert_with(ServerToolUsage::default)
                .web_search_requests = count;
        }
        if let Some(count) = usage
            .pointer("/server_tool_use/web_fetch_requests")
            .and_then(Value::as_u64)
        {
            self.totals
                .server_tool_use
                .get_or_insert_with(ServerToolUsage::default)
                .web_fetch_requests = count;
        }
        if let Some(output) = number("output_tokens") {
            self.totals.output_tokens = output;
        }
        if let Some(tiers) = usage.get("cache_creation") {
            if let Some(count) = tiers
                .get("ephemeral_5m_input_tokens")
                .and_then(Value::as_u64)
            {
                self.cache_creation_5m = count;
            }
            if let Some(count) = tiers
                .get("ephemeral_1h_input_tokens")
                .and_then(Value::as_u64)
            {
                self.cache_creation_1h = count;
            }
        }
        let compatible = number("prompt_tokens").is_some_and(|value| value > 0)
            || number("prompt_cache_hit_tokens").is_some()
            || number("prompt_cache_miss_tokens").is_some()
            || self.inclusive_prompt.is_some();
        if let Some(count) = number("cache_creation_input_tokens") {
            // Compatible providers can fill the native aggregate with zero while
            // supplying their actual prompt split. Native Messages zero is authoritative.
            self.reported_creation =
                if count == 0 && compatible && usage.get("cache_creation").is_some() {
                    None
                } else {
                    Some(count)
                };
        }
        self.totals.cache_creation_input_tokens = self.reported_creation.unwrap_or_else(|| {
            self.cache_creation_5m
                .saturating_add(self.cache_creation_1h)
        });
        let cache_hit = number("prompt_cache_hit_tokens");
        let cache_miss = number("prompt_cache_miss_tokens");
        let compatible_read = number("cached_tokens")
            .or_else(|| {
                usage
                    .pointer("/prompt_tokens_details/cached_tokens")
                    .and_then(Value::as_u64)
            })
            .or(cache_hit);
        let read = number("cache_read_input_tokens");
        if let Some(count) = if compatible && read == Some(0) {
            compatible_read.or(read)
        } else {
            read.or(compatible_read)
        } {
            self.reported_read = count;
        }
        // Some compatible responses include prompt_tokens=0 as a placeholder
        // alongside their native nonzero input counter.
        if let Some(total) = number("prompt_tokens")
            .filter(|total| *total != 0 || number("input_tokens").unwrap_or(0) == 0)
        {
            self.inclusive_prompt = Some(total);
        } else if let (Some(hit), Some(miss)) = (cache_hit, cache_miss) {
            self.inclusive_prompt = Some(hit.saturating_add(miss));
        }
        self.totals.cache_read_input_tokens = self.reported_read;
        if let Some(total) = self.inclusive_prompt {
            let input = koaiu_protocol::InputTokens::from_inclusive(
                total,
                self.reported_read,
                self.totals.cache_creation_input_tokens,
            );
            self.totals.input_tokens = input.uncached();
            self.totals.cache_read_input_tokens = input.cache_read();
            self.totals.cache_creation_input_tokens = input.cache_creation();
        } else if let Some(input) = number("input_tokens").or(cache_miss) {
            self.totals.input_tokens = input;
        }
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// Remove leading Claude attribution line(s), retaining the following task text.
#[must_use]
pub fn strip_billing_attribution(text: &str) -> &str {
    let mut cursor = text;
    let mut stripped_any = false;
    loop {
        let trimmed = cursor.trim_start_matches([' ', '\t', '\r', '\n']);
        let (line, rest) = split_leading_line(trimmed);
        if !is_valid_billing_attribution_line(line) {
            break;
        }
        cursor = rest;
        stripped_any = true;
    }
    if stripped_any { cursor } else { text }
}

fn split_leading_line(text: &str) -> (&str, &str) {
    let Some(end) = text.find(['\r', '\n']) else {
        return (text, "");
    };
    let line = &text[..end];
    let rest = &text[end + 1..];
    let rest = if text.as_bytes()[end] == b'\r' {
        rest.strip_prefix('\n').unwrap_or(rest)
    } else {
        rest
    };
    (line, rest)
}

fn is_valid_billing_attribution_line(line: &str) -> bool {
    let Some(payload) = line
        .strip_prefix("x-anthropic-billing-header:")
        .map(|payload| payload.trim_start_matches([' ', '\t']))
    else {
        return false;
    };
    let mut saw_recognized_field = false;
    for raw_field in payload.split(';') {
        let field = raw_field.trim_matches([' ', '\t']);
        if field.is_empty() {
            continue;
        }
        let Some((raw_key, raw_value)) = field.split_once('=') else {
            return false;
        };
        let key = raw_key.trim_matches([' ', '\t']);
        let value = raw_value.trim_matches([' ', '\t']);
        if key.is_empty()
            || !key
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
            || value.is_empty()
            || value.bytes().any(|byte| byte.is_ascii_whitespace())
        {
            return false;
        }
        if key == "cc_version" {
            if !is_valid_cc_version(value) {
                return false;
            }
            saw_recognized_field = true;
        } else if key == "cch" {
            if !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return false;
            }
            saw_recognized_field = true;
        } else if key.starts_with("cc_") && key.len() > 3 {
            saw_recognized_field = true;
        }
    }
    saw_recognized_field
}

fn is_valid_cc_version(version: &str) -> bool {
    if version.len() > 128 {
        return false;
    }
    let numeric =
        |field: &str| !field.is_empty() && field.bytes().all(|byte| byte.is_ascii_digit());
    let mut fields = version.split('.');
    match (
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
    ) {
        (Some(major), None, None, None, None) => numeric(major),
        (Some(major), Some(minor), Some(patch), fingerprint, None) => {
            numeric(major)
                && numeric(minor)
                && numeric(patch)
                && fingerprint.is_none_or(|fingerprint| {
                    fingerprint.len() == 3
                        && fingerprint.bytes().all(|byte| byte.is_ascii_hexdigit())
                })
        }
        _ => false,
    }
}

redacted_debug!(
    Request,
    System,
    Message,
    Content,
    ContentBlock,
    KnownBlock,
    Response
);
