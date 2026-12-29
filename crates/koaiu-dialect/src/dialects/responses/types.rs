//! OpenAI Responses API types (`POST /v1/responses`).
//!
//! Like the Anthropic types, envelopes are typed for stable fields and flatten
//! the rest into `extra`; input/output items use an untagged
//! known-or-raw-`Value` enum so unmodeled item types round-trip.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;

use crate::{dialects::null_as_default, tools::arguments::INCOMPLETE};

/// A Responses request body.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Request {
    /// Empty when the client omits it. Conversion then needs an override.
    #[serde(default)]
    pub model: String,
    /// `input` is a bare string or an array of input items (omitted when
    /// `prompt` template or `previous_response_id` supplies the turn).
    #[serde(default)]
    pub input: Input,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Reasoning>,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tools: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Server-side conversation persistence toggle. When `false`, the
    /// client resends full context each turn.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    /// Server-side conversation chaining handle.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Keep only the string-valued entries of a metadata map. Anthropic and
/// Chat accept arbitrary metadata values, while the Responses wire
/// requires a `map<string, string>`; the pivot must not carry a shape a
/// downstream Responses provider rejects.
#[must_use]
pub(crate) fn normalize_metadata(metadata: Value) -> Option<Value> {
    let Value::Object(entries) = metadata else {
        return None;
    };
    let normalized: Map<String, Value> = entries
        .into_iter()
        .filter(|(_, value)| value.is_string())
        .collect();
    (!normalized.is_empty()).then_some(Value::Object(normalized))
}

/// The `input` field: a bare string or an array of input items.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub(crate) enum Input {
    Text(String),
    Items(Vec<Item>),
}

impl Default for Input {
    fn default() -> Self {
        Self::Items(Vec::new())
    }
}

/// Reasoning controls (`reasoning.effort`, summary, encrypted content).
#[derive(Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Reasoning {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encrypted_content: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Canonical structural classification of an OpenAI Responses `input[]` item.
///
/// Distinguish tool and media items from text, references and opaque data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResponsesInputItemKind {
    /// Standard message (`type: "message"` or omitted/null `type` on an object).
    Message,
    /// Standalone content block placed directly in `input[]`
    /// (`input_text`, `text`, `input_image`, `image_url`, `input_audio`,
    /// `audio_url`, `input_file`, `file`).
    ContentPart,
    /// Delegated subagent task message (`agent_message`).
    AgentMessage,
    /// Client-owned tool call (`function_call`, `custom_tool_call`).
    ToolCall,
    /// Client-owned tool result (`function_call_output`, `custom_tool_call_output`).
    ToolOutput,
    /// Deferred tool-search invocation (`tool_search_call`).
    ToolSearchCall,
    /// Deferred tool-search discovery result (`tool_search_output`).
    ToolSearchOutput,
    /// Request-scoped tool declaration bootstrap (`additional_tools`).
    AdditionalTools,
    /// Ordered reasoning/text/tools configuration override (`configuration_update`).
    ConfigurationUpdate,
    /// Persistent-reasoning clock invocation (`clock_call`).
    ClockCall,
    /// Persistent-reasoning clock result (`clock_call_output`).
    ClockCallOutput,
    /// Persistent-reasoning deadline marker (`reasoning_deadline`).
    ReasoningDeadline,
    /// Persistent-reasoning current-time reminder (`current_time_reminder`).
    CurrentTimeReminder,
    /// Model reasoning item (`reasoning`).
    Reasoning,
    /// Historical web-search tool call (`web_search_call`).
    WebSearchCall,
    /// Server-resolved item reference (`item_reference`) whose token size is opaque.
    ItemReference,
    /// Opaque server compaction item (`compaction`, `compaction_summary`, `compaction_trigger`, `context_compaction`).
    Compaction,
    /// Any unrecognized `input[].type` string, non-string `type`, or non-object item.
    Unknown,
}

impl ResponsesInputItemKind {
    #[must_use]
    pub fn classify(item: &Value) -> Self {
        let Some(object) = item.as_object() else {
            return Self::Unknown;
        };
        match object.get("type") {
            None | Some(Value::Null) => Self::Message,
            Some(Value::String(kind)) => Self::from_type_str(kind),
            Some(_) => Self::Unknown,
        }
    }

    #[must_use]
    pub fn from_type_str(kind: &str) -> Self {
        match kind {
            "message" => Self::Message,
            "input_text" | "text" | "input_image" | "image_url" | "input_audio" | "audio_url"
            | "input_file" | "file" => Self::ContentPart,
            "agent_message" => Self::AgentMessage,
            "function_call" | "custom_tool_call" => Self::ToolCall,
            "function_call_output" | "custom_tool_call_output" => Self::ToolOutput,
            "tool_search_call" => Self::ToolSearchCall,
            "tool_search_output" => Self::ToolSearchOutput,
            "additional_tools" => Self::AdditionalTools,
            "configuration_update" => Self::ConfigurationUpdate,
            "clock_call" => Self::ClockCall,
            "clock_call_output" => Self::ClockCallOutput,
            "reasoning_deadline" => Self::ReasoningDeadline,
            "current_time_reminder" => Self::CurrentTimeReminder,
            "reasoning" => Self::Reasoning,
            "web_search_call" => Self::WebSearchCall,
            "item_reference" => Self::ItemReference,
            "compaction" | "compaction_summary" | "compaction_trigger" | "context_compaction" => {
                Self::Compaction
            }
            _ => Self::Unknown,
        }
    }
}

/// An input or output item. Known shapes are typed; anything else
/// round-trips as raw JSON.
///
/// Deserialization recognizes known fields before preserving unknown shapes.
#[derive(Clone, Serialize, PartialEq)]
#[serde(untagged)]
pub(crate) enum Item {
    Known(KnownItem),
    Unknown(Value),
}

impl Item {
    /// Known reasoning carriers are decoded by the reasoning codec. Other
    /// items have no portable slot for encrypted state or tool arguments.
    pub(crate) fn unmapped_replay(&self) -> Option<&'static str> {
        match self {
            Self::Known(KnownItem::Reasoning {
                encrypted_content,
                extra,
                ..
            }) => unmapped_replay(extra, true, encrypted_content.as_deref()),
            Self::Known(
                KnownItem::Message { extra, .. }
                | KnownItem::FunctionCall { extra, .. }
                | KnownItem::FunctionCallOutput { extra, .. },
            ) => unmapped_replay(extra, false, None),
            Self::Unknown(raw) => raw_unmapped_replay(raw),
        }
    }
}

pub(super) fn raw_unmapped_replay(raw: &Value) -> Option<&'static str> {
    let fields = raw.as_object()?;
    let reasoning = fields.get("type").and_then(Value::as_str) == Some("reasoning");
    unmapped_replay(fields, reasoning, None)
}

fn unmapped_replay(
    fields: &Map<String, Value>,
    reasoning: bool,
    carrier: Option<&str>,
) -> Option<&'static str> {
    if fields.is_empty() {
        return None;
    }
    if fields
        .get("encrypted_function_args")
        .is_some_and(crate::ir::value_nonempty)
    {
        return Some("encrypted_function_args");
    }
    let encrypted = carrier.is_some_and(|s| !s.is_empty())
        || fields
            .get("encrypted_content")
            .is_some_and(crate::ir::value_nonempty);
    if !reasoning && encrypted {
        return Some("encrypted_content");
    }
    if (!reasoning || encrypted)
        && fields
            .get("reasoning_details")
            .is_some_and(crate::ir::value_nonempty)
    {
        return Some("reasoning_details");
    }
    None
}

impl<'de> Deserialize<'de> for Item {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Clone, Copy)]
        enum KnownItemTag {
            EasyMessage,
            Message,
            FunctionCall,
            FunctionCallOutput,
            Reasoning,
            Unknown,
        }

        let value = Value::deserialize(deserializer)?;
        let Value::Object(mut object) = value else {
            return Ok(Self::Unknown(value));
        };

        // Responses easy input messages omit the tag. Validate every known
        // shape before moving owned fields out of `object` so malformed or
        // unmodeled items fall back to `Self::Unknown` untouched without cloning.
        let tag = match object.get("type") {
            None if object
                .get("role")
                .and_then(Value::as_str)
                .is_some_and(|role| {
                    matches!(role, "user" | "assistant" | "system" | "developer")
                })
                && object
                    .get("content")
                    .is_some_and(|content| content.is_string() || content.is_array()) =>
            {
                KnownItemTag::EasyMessage
            }
            Some(Value::String(kind)) => match kind.as_str() {
                "message"
                    if object.get("role").is_some_and(Value::is_string)
                        && object
                            .get("content")
                            .is_some_and(|content| content.is_string() || content.is_array()) =>
                {
                    KnownItemTag::Message
                }
                "function_call"
                    if object.get("call_id").is_some_and(Value::is_string)
                        && object.get("name").is_some_and(Value::is_string)
                        && object.get("arguments").is_some_and(Value::is_string) =>
                {
                    KnownItemTag::FunctionCall
                }
                "function_call_output"
                    if object.get("call_id").is_some_and(Value::is_string)
                        && object.contains_key("output") =>
                {
                    KnownItemTag::FunctionCallOutput
                }
                "reasoning"
                    if object
                        .get("encrypted_content")
                        .is_none_or(|value| value.is_null() || value.is_string()) =>
                {
                    KnownItemTag::Reasoning
                }
                _ => KnownItemTag::Unknown,
            },
            _ => KnownItemTag::Unknown,
        };

        match tag {
            KnownItemTag::EasyMessage | KnownItemTag::Message => {
                if matches!(tag, KnownItemTag::Message) {
                    object.shift_remove("type");
                }
                let Some(Value::String(role)) = object.shift_remove("role") else {
                    unreachable!();
                };
                let content = match object.shift_remove("content") {
                    Some(Value::String(text)) => MessageContent::Text(text),
                    Some(Value::Array(parts)) => MessageContent::Parts(parts),
                    _ => unreachable!(),
                };
                Ok(Self::Known(KnownItem::Message {
                    role,
                    content,
                    extra: object,
                }))
            }
            KnownItemTag::FunctionCall => {
                object.shift_remove("type");
                let Some(Value::String(call_id)) = object.shift_remove("call_id") else {
                    unreachable!();
                };
                let Some(Value::String(name)) = object.shift_remove("name") else {
                    unreachable!();
                };
                let Some(Value::String(arguments)) = object.shift_remove("arguments") else {
                    unreachable!();
                };
                Ok(Self::Known(KnownItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                    extra: object,
                }))
            }
            KnownItemTag::FunctionCallOutput => {
                object.shift_remove("type");
                let Some(Value::String(call_id)) = object.shift_remove("call_id") else {
                    unreachable!();
                };
                let Some(output) = object.shift_remove("output") else {
                    unreachable!();
                };
                Ok(Self::Known(KnownItem::FunctionCallOutput {
                    call_id,
                    output,
                    extra: object,
                }))
            }
            KnownItemTag::Reasoning => {
                object.shift_remove("type");
                let summary = object
                    .shift_remove("summary")
                    .filter(|value| !value.is_null());
                let encrypted_content = match object.shift_remove("encrypted_content") {
                    Some(Value::String(text)) => Some(text),
                    _ => None,
                };
                Ok(Self::Known(KnownItem::Reasoning {
                    summary,
                    encrypted_content,
                    extra: object,
                }))
            }
            KnownItemTag::Unknown => Ok(Self::Unknown(Value::Object(object))),
        }
    }
}

/// The item types the converters translate.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum KnownItem {
    /// A role-tagged message carrying content parts.
    Message {
        role: String,
        content: MessageContent,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    /// A model-emitted function/tool call.
    FunctionCall {
        call_id: String,
        name: String,
        /// JSON-encoded argument string (per the Responses wire shape).
        arguments: String,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    /// The client returning a tool result.
    FunctionCallOutput {
        call_id: String,
        output: Value,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    /// A reasoning item (summary parts / encrypted content).
    Reasoning {
        #[serde(skip_serializing_if = "Option::is_none")]
        summary: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
}

/// Message item content: a bare string or an array of content parts.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub(crate) enum MessageContent {
    Text(String),
    Parts(Vec<Value>),
}

/// A non-streaming Responses response body.
#[derive(Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Response {
    pub id: String,
    pub object: String,
    pub model: String,
    pub status: String,
    pub output: Vec<Item>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Responses usage shape (`input_tokens` / `output_tokens`, with
/// nested details for cached + reasoning tokens).
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct Usage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens_details: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<Value>,
}

/// Observe OpenAI cache-write lifetime counters from a `cache_write_tokens_details` JSON value.
///
/// An update can omit either lifetime and can explicitly reset a count to zero.
pub fn observe_cache_write_tiers(writes: &mut koaiu_protocol::CacheWriteTiers, details: &Value) {
    if !details.is_object() {
        writes.ttl_30m_tokens = None;
        writes.ttl_12h_tokens = None;
        return;
    }
    if let Some(count) = details.get("ttl_30m_tokens") {
        writes.ttl_30m_tokens = count.as_u64();
    }
    if let Some(count) = details.get("ttl_12h_tokens") {
        writes.ttl_12h_tokens = count.as_u64();
    }
}

/// Inline context observed across all tool outputs in one Responses request.
/// Named standalone inputs do not require a tool call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ToolOutputContinuationValidation {
    /// At least one output requires a matching call.
    pub has_tool_output: bool,
    /// Every supplied non-empty call ID is present on a call in the input. A
    /// call with the status `incomplete` never ran, so an output for it does
    /// not count as matched, not even if an older call had the same ID. This
    /// does not imply that every output supplied an ID.
    pub has_tool_call_context_for_all_call_ids: bool,
    /// At least one output omits its call ID or gives an empty one.
    pub has_tool_output_missing_call_id: bool,
}

/// A Responses tool output could not be matched to a prior call.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ToolOutputContinuationError {
    #[error(
        "tool output items require call_id when previous_response_id and inline tool-call context are absent"
    )]
    MissingCallId,
    #[error(
        "tool output items require matching tool-call context or a resolvable previous_response_id"
    )]
    MissingToolCallContext,
}

impl ToolOutputContinuationError {
    #[must_use]
    pub fn reason(&self) -> &'static str {
        match self {
            Self::MissingCallId => "tool_output_missing_call_id",
            Self::MissingToolCallContext => "tool_output_missing_tool_call_context",
        }
    }
}

impl ToolOutputContinuationValidation {
    /// Check all outputs after resolving any previous response into inline history.
    /// An item reference alone cannot supply call context.
    pub fn validate_inline(self) -> Result<(), ToolOutputContinuationError> {
        if self.has_tool_output_missing_call_id {
            return Err(ToolOutputContinuationError::MissingCallId);
        }
        if self.has_tool_output && !self.has_tool_call_context_for_all_call_ids {
            return Err(ToolOutputContinuationError::MissingToolCallContext);
        }
        Ok(())
    }
}

/// Scan the Responses `input` array for tool-output continuation signals.
#[must_use]
pub fn analyze_tool_output_continuation(value: &Value) -> ToolOutputContinuationValidation {
    let mut result = ToolOutputContinuationValidation::default();
    let Some(items) = value.get("input").and_then(Value::as_array) else {
        return result;
    };

    let mut call_ids = HashSet::new();
    let mut context_call_ids = HashSet::new();
    // IDs whose latest call so far is unfinished.
    let mut unfinished_call_ids = HashSet::new();
    let mut answers_unfinished_call = false;

    for item in items {
        let Some(item) = item.as_object() else {
            continue;
        };
        let item_type = item
            .get("type")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default();
        if is_tool_call_context_item_type(item_type) {
            if let Some(call_id) = non_empty_string(item.get("call_id")) {
                if says_incomplete(item) {
                    unfinished_call_ids.insert(call_id);
                } else {
                    unfinished_call_ids.remove(call_id);
                    context_call_ids.insert(call_id);
                }
            }
            continue;
        }
        if is_tool_call_output_item_type(item_type) {
            if named_standalone_fields(item) {
                continue;
            }
            result.has_tool_output = true;
            let Some(call_id) = non_empty_string(item.get("call_id")) else {
                result.has_tool_output_missing_call_id = true;
                continue;
            };
            answers_unfinished_call |= unfinished_call_ids.contains(call_id);
            call_ids.insert(call_id);
        }
    }

    result.has_tool_call_context_for_all_call_ids =
        !call_ids.is_empty() && !answers_unfinished_call && call_ids.is_subset(&context_call_ids);
    result
}

/// Whether an item says of itself that it is unfinished. Without a status, or
/// with another one, only the reply that it came with can tell.
pub(super) fn says_incomplete(item: &Map<String, Value>) -> bool {
    item.get("status").and_then(Value::as_str) == Some(INCOMPLETE)
}

/// The ID of a call that the client has to answer.
pub(super) fn client_call_id(item: &Value) -> Option<&str> {
    let kind = item.get("type").and_then(Value::as_str)?.trim();
    let id = || non_empty_string(item.get("call_id"));
    is_tool_call_context_item_type(kind).then(id).flatten()
}

/// Whether the client would have to answer this call, but the provider says
/// that it never finished it.
pub(crate) fn is_marked_call(item: &Map<String, Value>) -> bool {
    let kind = item.get("type").and_then(Value::as_str).map(str::trim);
    kind.is_some_and(is_tool_call_context_item_type) && says_incomplete(item)
}

pub(super) fn is_tool_call_context_item_type(item_type: &str) -> bool {
    matches!(
        item_type,
        "tool_call"
            | "function_call"
            | "local_shell_call"
            | "shell_call"
            | "apply_patch_call"
            | "computer_call"
            | "tool_search_call"
            | "custom_tool_call"
            | "mcp_tool_call"
            | "mcp_approval_request"
    )
}

fn is_tool_call_output_item_type(item_type: &str) -> bool {
    matches!(
        item_type,
        "function_call_output"
            | "local_shell_call_output"
            | "shell_call_output"
            | "apply_patch_call_output"
            | "computer_call_output"
            | "tool_search_output"
            | "custom_tool_call_output"
            | "mcp_tool_call_output"
            | "mcp_approval_response"
    )
}

fn non_empty_string(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Identifies an input whose validation is deferred until the provider is selected.
/// Native Codex preserves it; other targets must lower a verified bootstrap or reject it.
#[must_use]
pub fn is_named_standalone_input(item: &Value) -> bool {
    item.as_object().is_some_and(named_standalone_fields)
}

fn named_standalone_fields(item: &Map<String, Value>) -> bool {
    item.get("type").and_then(Value::as_str) == Some("function_call_output")
        && item
            .get("call_id")
            .is_none_or(|id| id.is_null() || id.as_str().is_some_and(|id| id.trim().is_empty()))
        && non_empty_string(item.get("name")).is_some()
        && item.get("output").is_some()
}

/// Lower verified Codex envelopes for a target without native standalone-input support.
/// Unknown named forms fail instead of being forwarded as orphan tool results.
pub fn lower_standalone_inputs_for_translation(value: &mut Value) -> crate::error::Result<bool> {
    let Some(input) = value.get_mut("input") else {
        return Ok(false);
    };
    if input.is_object() {
        if let Some(output) = standalone_bootstrap_text(input)? {
            *input = serde_json::json!([{"type":"message","role":"user","content":output}]);
            return Ok(true);
        }
        return Ok(false);
    }
    let Some(items) = input.as_array_mut() else {
        return Ok(false);
    };
    let mut changed = false;
    for item in items {
        if let Some(output) = standalone_bootstrap_text(item)? {
            *item = serde_json::json!({"type":"message","role":"user","content":output});
            changed = true;
        }
    }
    Ok(changed)
}

/// Lower a single verified externally supplied Codex envelope in place for
/// typed non-Responses targets without cloning unrelated items.
pub(crate) fn lower_bootstrap_item(item: &mut Item) -> crate::error::Result<()> {
    let output = match item {
        Item::Unknown(value) => standalone_bootstrap_text(value)?.map(str::to_owned),
        Item::Known(KnownItem::FunctionCallOutput { call_id, .. }) if call_id.trim().is_empty() => {
            let Ok(value) = serde_json::to_value(&*item) else {
                return Ok(());
            };
            standalone_bootstrap_text(&value)?.map(str::to_owned)
        }
        _ => return Ok(()),
    };
    if let Some(output) = output {
        *item = Item::Known(KnownItem::Message {
            role: "user".to_owned(),
            content: MessageContent::Text(output),
            extra: Map::new(),
        });
    }
    Ok(())
}

/// Extracts the delegated task text from a supported Responses agent message.
pub fn agent_message_text(object: &Map<String, Value>) -> crate::error::Result<String> {
    use crate::error::DialectError;
    match object.get("content") {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let field = match part.get("type").and_then(Value::as_str) {
                    Some("input_text" | "text") => "text",
                    // Custom-provider agent messages carry their task text in this field.
                    Some("encrypted_content") => "encrypted_content",
                    _ => {
                        return Err(DialectError::UnexpectedShape(
                            "agent_message contains unsupported content",
                        ));
                    }
                };
                let fragment = part.get(field).and_then(Value::as_str).ok_or(
                    DialectError::UnexpectedShape("agent_message content must be text"),
                )?;
                text.push_str(fragment);
            }
            Ok(text)
        }
        None | Some(Value::Null) => Ok(String::new()),
        _ => Err(DialectError::UnexpectedShape(
            "agent_message content must be text or text parts",
        )),
    }
}

pub(crate) fn visible_reasoning_parts(content: Option<&Value>) -> impl Iterator<Item = &str> {
    content
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("reasoning_text"))
        .filter_map(|part| part.get("text")?.as_str())
        .filter(|text| !text.is_empty())
}

fn standalone_bootstrap_text(raw: &Value) -> crate::error::Result<Option<&str>> {
    if !is_named_standalone_input(raw) {
        return Ok(None);
    }
    let output = raw.get("output").and_then(Value::as_str).ok_or(
        crate::error::DialectError::UnexpectedShape("standalone bootstrap output must be text"),
    )?;
    let namespace = raw
        .get("namespace")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let name = raw.get("name").and_then(Value::as_str).unwrap_or_default();
    let recognized = match (namespace, name) {
        ("codex_app" | "codex_tui", "create_thread" | "send_message_to_thread") => {
            xml_bootstrap_fields(output, "codex_delegation", &["source_thread_id", "input"])
                .is_some()
        }
        ("codex_app", "automation_update") => {
            valid_heartbeat_bootstrap(output) || valid_scheduled_bootstrap(output)
        }
        ("agent", "browser_info" | "goal_objective" | "untrusted_context") => {
            !output.trim().is_empty()
        }
        ("agent", "codex_apps_open_page") => valid_page_snapshot(output),
        ("agent", name) => name
            .strip_prefix("codex_apps_selected_page_part_")
            .and_then(|part| part.split_once("_of_"))
            .and_then(|(part, total)| {
                Some((part.parse::<usize>().ok()?, total.parse::<usize>().ok()?))
            })
            .is_some_and(|(part, total)| {
                part > 0
                    && part <= total
                    && name == format!("codex_apps_selected_page_part_{part}_of_{total}")
                    && output.split_once('\n').is_some_and(|(header, snapshot)| {
                        header.trim_end_matches('\r')
                            == format!("Companion Page snapshot part {part} of {total}:")
                            && !snapshot.trim().is_empty()
                            && (total > 1 || valid_page_snapshot(snapshot))
                    })
            }),
        _ => false,
    };
    if recognized {
        Ok(Some(output))
    } else {
        Err(crate::error::DialectError::UnexpectedShape(
            "named standalone input has no supported translation",
        ))
    }
}

fn valid_page_snapshot(text: &str) -> bool {
    #[derive(serde::Deserialize)]
    struct PageSnapshot {
        page_id: Value,
    }
    serde_json::from_str::<PageSnapshot>(text).is_ok_and(|snapshot| {
        snapshot.page_id.is_null()
            || snapshot
                .page_id
                .as_str()
                .is_some_and(|id| !id.trim().is_empty())
    })
}

fn xml_bootstrap_fields(value: &str, root: &str, fields: &[&str]) -> Option<Vec<String>> {
    let document = roxmltree::Document::parse(value).ok()?;
    if document.descendants().any(|node| {
        node.is_comment()
            || node.is_pi()
            || (node.is_element()
                && (node.attributes().next().is_some()
                    || node.tag_name().namespace().is_some()
                    || node.namespaces().next().is_some()))
    }) {
        return None;
    }
    let element = document.root_element();
    if element.tag_name().name() != root {
        return None;
    }
    let mut result = vec![None; fields.len()];
    for child in element.children() {
        if child.is_text() {
            if !child.text()?.trim().is_empty() {
                return None;
            }
            continue;
        }
        if !child.is_element() || child.children().any(|node| !node.is_text()) {
            return None;
        }
        let index = fields
            .iter()
            .position(|field| *field == child.tag_name().name())?;
        let text: String = child.children().filter_map(|node| node.text()).collect();
        if text.trim().is_empty() || result[index].replace(text).is_some() {
            return None;
        }
    }
    result.into_iter().collect()
}

/// Validates `<heartbeat>` bootstrap envelopes via exact tag boundaries so
/// unescaped `&` and `<` inside `<instructions>` do not trigger XML parse errors,
/// while still rejecting attributes, comments, unknown/duplicate tags, and
/// malformed identifiers or timestamps.
fn valid_heartbeat_bootstrap(value: &str) -> bool {
    let Some(mut rest) = value
        .trim()
        .strip_prefix("<heartbeat>")
        .and_then(|inner| inner.strip_suffix("</heartbeat>"))
    else {
        return false;
    };
    let mut automation_id: Option<&str> = None;
    let mut current_time_iso: Option<&str> = None;
    let mut instructions: Option<&str> = None;

    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let (slot, close, allow_raw_lt) = if let Some(after) = rest.strip_prefix("<automation_id>")
        {
            rest = after;
            (&mut automation_id, "</automation_id>", false)
        } else if let Some(after) = rest.strip_prefix("<current_time_iso>") {
            rest = after;
            (&mut current_time_iso, "</current_time_iso>", false)
        } else if let Some(after) = rest.strip_prefix("<instructions>") {
            rest = after;
            (&mut instructions, "</instructions>", true)
        } else {
            return false;
        };
        let Some((content, after_close)) = rest.split_once(close) else {
            return false;
        };
        if content.trim().is_empty() || (!allow_raw_lt && content.contains('<')) {
            return false;
        }
        if slot.replace(content).is_some() {
            return false;
        }
        rest = after_close;
    }

    match (automation_id, current_time_iso, instructions) {
        (Some(id), None, None) => valid_automation_id(id),
        (Some(id), Some(ts), Some(_)) => {
            valid_automation_id(id) && ts.parse::<jiff::Timestamp>().is_ok()
        }
        _ => false,
    }
}

fn valid_automation_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && !matches!(value, "." | "..")
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn valid_scheduled_bootstrap(value: &str) -> bool {
    let normalized = value.replace("\r\n", "\n");
    if normalized.contains('\r') {
        return false;
    }
    let mut lines = normalized.split('\n');
    let header = |line: Option<&str>, prefix: &str| -> Option<String> {
        let value = line?.strip_prefix(prefix)?;
        (!value.is_empty() && value.trim() == value).then(|| value.to_owned())
    };
    if header(lines.next(), "Automation: ").is_none() {
        return false;
    }
    let Some(id) = header(lines.next(), "Automation ID: ") else {
        return false;
    };
    // Match the literal client header. No environment lookup or file access.
    let Some(memory) = lines
        .next()
        .and_then(|line| line.strip_prefix("Automation memory: "))
    else {
        return false;
    };
    if !valid_automation_id(&id)
        || !memory
            .split('/')
            .eq(["$CODEX_HOME", "automations", id.as_str(), "memory.md"])
    {
        return false;
    }
    let Some(last_run) = header(lines.next(), "Last run: ") else {
        return false;
    };
    if last_run != "never" {
        let Some((timestamp, epoch)) = last_run
            .strip_suffix(')')
            .and_then(|text| text.rsplit_once(" ("))
        else {
            return false;
        };
        let Ok(timestamp) = timestamp.parse::<jiff::Timestamp>() else {
            return false;
        };
        if epoch.parse::<i64>().ok() != Some(timestamp.as_millisecond()) {
            return false;
        }
    }
    lines.next() == Some("") && lines.any(|line| !line.trim().is_empty())
}

redacted_debug!(
    Request,
    Input,
    Reasoning,
    Item,
    KnownItem,
    MessageContent,
    Response,
    Usage
);
