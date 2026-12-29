//! Protocol-neutral, strongly typed intermediate representation (IR) for
//! cross-dialect request and non-streaming response translation.
//!
//! All IR types are pure in-memory Rust structures (`pub(crate)`) with no
//! wire serialization; equal-dialect paths bypass the IR completely.

pub(crate) mod controls;
pub(crate) mod facts;
pub(crate) mod joined_text;
pub(crate) mod reply;
pub(crate) mod return_context;
pub(crate) mod stream;
pub(crate) mod tool_catalog;
pub(crate) mod tool_history;
pub(crate) mod validate;

use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::Dialect;

pub(crate) use return_context::{
    ARGUMENT_WRAPPER_PROPERTY, CUSTOM_TOOL_INPUT_SCHEMA, TOOL_SEARCH_PROXY_NAME,
    TOOL_SEARCH_PROXY_SCHEMA, flatten_namespace_tool_name, restored_tool_output_item,
    sanitize_anthropic_tool_id, sanitize_chat_tool_id,
};
pub(crate) use return_context::{CallIds, RestoredResponsesTool, ReturnContext};

/// Prefix used to encode `is_error == true` tool results on wire protocols
/// that lack a native boolean error flag (OpenAI Responses, Chat, Gemini).
pub(crate) const TOOL_ERROR_PREFIX: &str = "[tool error] ";

/// Returns `true` when a JSON value is non-null and non-empty (non-empty
/// string, array, or object, or any boolean/number).
pub(crate) fn value_nonempty(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
        _ => true,
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ReasoningLoss {
    Reject,
    UnusableSignatures,
    ForeignReplay,
}

/// Settings for [`crate::DialectPair::request_with_options`].
///
/// Defaults preserve the request model and stream flag. Cross conversions
/// reject tool schemas and opaque reasoning that cannot be represented.
/// Overrides apply only to cross conversions. Native requests retain their
/// bytes except when replay fields need restoration.
#[derive(Clone, Eq, PartialEq)]
pub struct RequestOptions {
    pub(crate) native_gemini_tool_media: bool,
    pub(crate) emulate_stop_sequences: bool,
    pub(crate) mark_unanswered_calls: bool,
    pub(crate) model_override: Option<String>,
    pub(crate) stream_override: Option<bool>,
    pub(crate) auto_anthropic_cache_control: bool,
    pub(crate) model_facts: facts::ModelFacts,
    reasoning_loss: ReasoningLoss,
    pub(crate) permissive_tool_schema: bool,
    pub(crate) resolved_gemini_signatures: HashMap<String, String>,
    pub(crate) reasoning_text_limit: usize,
}

impl Default for RequestOptions {
    fn default() -> Self {
        Self {
            native_gemini_tool_media: true,
            emulate_stop_sequences: false,
            mark_unanswered_calls: false,
            model_override: None,
            stream_override: None,
            auto_anthropic_cache_control: false,
            model_facts: facts::ModelFacts::default(),
            reasoning_loss: ReasoningLoss::Reject,
            permissive_tool_schema: false,
            resolved_gemini_signatures: HashMap::new(),
            reasoning_text_limit: crate::reasoning::DEFAULT_TEXT_LIMIT,
        }
    }
}

impl RequestOptions {
    /// Select the destination model. Also supplies a model carried in the
    /// GenerateContent URL. An empty or whitespace-only name is ignored.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model_override = Some(model.into());
        self
    }

    /// State what you know about the upstream model and its name does not
    /// tell, for example behind an alias.
    #[must_use]
    pub fn with_model_facts(mut self, facts: facts::ModelFacts) -> Self {
        self.model_facts = facts;
        self
    }

    /// Set streaming mode when it is carried outside the request body.
    #[must_use]
    pub fn with_streaming(mut self, stream: bool) -> Self {
        self.stream_override = Some(stream);
        self
    }

    /// Specify whether the destination accepts nested media in Gemini
    /// `functionResponse.parts`. Native Gemini 3+ support is assumed by default.
    #[must_use]
    pub fn with_native_gemini_tool_media(mut self, enabled: bool) -> Self {
        self.native_gemini_tool_media = enabled;
        self
    }

    /// Enforce unsupported stop sequences during response translation.
    /// This does not cancel generation or reduce the reported usage.
    #[must_use]
    pub fn emulate_stop_sequences(mut self) -> Self {
        self.emulate_stop_sequences = true;
        self
    }

    /// Keep tool calls that have no result in the history, and answer each
    /// with an error result. This applies only to requests that are converted
    /// to Messages.
    ///
    /// Messages requires a result for every call, so by default a call without
    /// one is left out. The error has a fixed text. It says that the result is
    /// missing and that it is not known whether the tool ran. The tool can
    /// already have done its work, so this is no sign that it is safe to run
    /// it again.
    /// [`RequestTranslation::repairs`](crate::RequestTranslation::repairs)
    /// counts these calls.
    ///
    /// ```
    /// use koaiu_dialect::{
    ///     Dialect, DialectPair, RequestOptions, diagnostics::{Omission, Repair},
    /// };
    /// use serde_json::json;
    ///
    /// let pair = DialectPair {
    ///     client: Dialect::OpenAiResponses,
    ///     upstream: Dialect::AnthropicMessages,
    /// };
    /// // The user went on before the tool answered.
    /// let body = json!({"model":"m","input":[
    ///     {"type":"function_call","call_id":"c1","name":"clock","arguments":"{}"},
    ///     {"role":"user","content":"Never mind."}]});
    ///
    /// let sent = pair.request(body.clone())?;
    /// assert_eq!(sent.omissions(), Some(&[Omission::UnansweredCalls(1)][..]));
    ///
    /// let options = RequestOptions::default().mark_unanswered_calls();
    /// let sent = pair.request_with_options(body, &options)?;
    /// assert_eq!(sent.omissions(), Some(&[][..]));
    /// assert_eq!(sent.repairs(), Some(&[Repair::MarkedCalls(1)][..]));
    /// # Ok::<(), koaiu_dialect::DialectError>(())
    /// ```
    #[must_use]
    pub fn mark_unanswered_calls(mut self) -> Self {
        self.mark_unanswered_calls = true;
        self
    }

    /// Insert ephemeral Anthropic cache breakpoints if none were supplied.
    #[must_use]
    pub fn auto_anthropic_cache_control(mut self) -> Self {
        self.auto_anthropic_cache_control = true;
        self
    }

    /// Permit omission of native encrypted Responses history and function
    /// arguments, Messages signatures and unusable Chat signatures. Keep visible
    /// summaries where representable. Malformed replay envelopes still fail.
    /// This does not authorize removal of a recognized foreign replay envelope.
    #[must_use]
    pub fn omit_unusable_signatures(mut self) -> Self {
        if self.reasoning_loss == ReasoningLoss::Reject {
            self.reasoning_loss = ReasoningLoss::UnusableSignatures;
        }
        self
    }

    /// Permit loss of opaque reasoning that cannot cross this protocol pair.
    /// Includes [Self::omit_unusable_signatures] and recognized foreign replay
    /// envelopes. Never use this as a substitute for checking the signer.
    #[must_use]
    pub fn strip_foreign_reasoning(mut self) -> Self {
        self.reasoning_loss = ReasoningLoss::ForeignReplay;
        self
    }

    pub(crate) fn may_omit_signatures(&self) -> bool {
        self.reasoning_loss != ReasoningLoss::Reject
    }

    pub(crate) fn strips_foreign_replay(&self) -> bool {
        self.reasoning_loss == ReasoningLoss::ForeignReplay
    }

    /// Permit removal of nonessential JSON Schema constraints on strict targets.
    #[must_use]
    pub fn permissive_tool_schema(mut self) -> Self {
        self.permissive_tool_schema = true;
        self
    }

    /// Resolve compact `__tsk16__` Chat references with a caller-verified map.
    /// Only include signatures authenticated for the intended issuer.
    #[must_use]
    pub fn with_resolved_gemini_signatures(mut self, signatures: HashMap<String, String>) -> Self {
        self.resolved_gemini_signatures = signatures;
        self
    }

    /// Tighten the per-envelope reasoning text budget in bytes (default and
    /// maximum 512 KiB). Opaque material limits apply independently.
    #[must_use]
    pub fn with_reasoning_text_limit(mut self, bytes: usize) -> Self {
        self.reasoning_text_limit = bytes.min(crate::reasoning::DEFAULT_TEXT_LIMIT);
        self
    }
}

/// Canonical protocol-neutral request representation.
#[derive(Clone, Debug)]
pub(crate) struct IrRequest {
    pub source: Dialect,
    pub model: String,
    /// Top-level system prompt blocks (`Anthropic.system` or `Responses.instructions`).
    /// In-band `system`/`developer` turns live in [`Self::items`] so turn-ordered
    /// targets (`Responses`, `Chat`) preserve their exact position.
    pub system: Vec<IrSystemBlock>,
    /// Conversation items in chronological order.
    pub items: Vec<IrInputItem>,
    /// Fully materialized tool declarations (prior to `AllowedTools` pruning).
    pub tools: Vec<IrTool>,
    pub tool_choice: Option<IrToolChoice>,
    pub thinking: Option<IrThinkingRequest>,
    pub sampling: IrSampling,
    pub openai_controls: IrOpenAiControls,
    pub output_format: Option<IrOutputFormat>,
    pub metadata: Option<Value>,
    pub top_level_cache_control: Option<Value>,
    pub stream: Option<bool>,
    pub extra_controls: IrExtraControls,
    pub web_search: Option<IrWebSearch>,
    /// Controls set by the client, listed before any of them are adapted.
    pub requested: controls::RequestedControls,
    /// Calls and results that the decoder could not read.
    pub tool_history: tool_history::ToolHistory,
}

/// Present only when the decoded request declared at least one web search tool.
#[derive(Clone, Debug)]
pub(crate) struct IrWebSearch {
    pub raw_tools: Vec<Value>,
    pub raw_tool_choice: Option<Value>,
}

#[derive(Clone, Debug)]
pub(crate) struct IrSystemBlock {
    pub text: String,
    pub cache_control: Option<Value>,
    /// True when the source block was empty but must remain because a sibling
    /// block in the same system list carries `cache_control`.
    pub preserve_empty: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct IrOpenAiControls {
    /// Carry an explicit `store: false` across formats. Never opt into persistence.
    pub disable_storage: bool,
    pub user: Option<String>,
    pub prompt_cache_key: Option<String>,
    pub prompt_cache_retention: Option<String>,
    /// Bidirectional `text.verbosity <-> verbosity` between Responses and Chat.
    pub verbosity: Option<String>,
    pub top_logprobs: Option<u64>,
    /// Chat sets this when `logprobs: true` or `top_logprobs > 0`; Responses sets
    /// it when `include` contains `"message.output_text.logprobs"`.
    pub include_output_logprobs: bool,
    /// Chat `stream_options.include_usage` preference when explicitly set.
    pub include_usage: Option<bool>,
    /// OpenAI/compatible extension fields preserved across `Responses <-> Chat`
    /// after applying the target dialect's denylist.
    pub passthrough_extra: Map<String, Value>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct IrExtraControls {
    pub conversation: bool,
    pub mcp_servers: bool,
    pub container: bool,
    pub prompt_template: bool,
    /// Deferred decode-time diagnostic that depends on the target dialect
    /// (for example, malformed Anthropic `tool_addition` / `tool_definition`).
    pub deferred_rejection: Option<(String, crate::diagnostics::ConversionCode)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum IrRole {
    User,
    Assistant,
    System,
    Developer,
    /// Output of a tool in a message, without the ID of a call.
    Tool,
    /// Unrecognized role preserved for target-level rejection (e.g. Gemini).
    Other,
}

#[derive(Clone, Debug)]
pub(crate) enum IrInputItem {
    Message {
        role: IrRole,
        parts: Vec<IrContentPart>,
        /// True when empty/whitespace text parts should be preserved for
        /// Anthropic cache breakpoint boundaries.
        preserve_empty_text: bool,
        /// True when the original message content was a bare string rather
        /// than a structured part array (preserves Responses `Input::Text` /
        /// `MessageContent::Text` ergonomics where applicable).
        was_plain_text: bool,
        source_path: String,
    },
    Reasoning(IrReasoningItem),
    ToolCall(IrToolCall),
    ToolResult(IrToolResult),
    NativeHistory {
        kind: IrNativeHistoryKind,
        source_path: String,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum IrNativeHistoryKind {
    ItemReference,
    WebSearchCall,
    Compaction,
    CompactionBlock,
    McpToolUse,
    McpToolResult,
    ContainerUpload,
    ServerToolUse,
    WebSearchToolResult,
    RedactedThinking,
    UnsupportedResponsesItem,
}

#[derive(Clone, Debug)]
pub(crate) struct IrReasoningItem {
    pub summary: Option<String>,
    pub replay: Option<IrReasoningReplay>,
    pub replay_issue: Option<ReplayIssue>,
    /// Path of the replay carrier when present (for cross-dialect mismatch
    /// diagnostics).
    pub replay_path: Option<String>,
    pub source_path: String,
}

/// Identify a field without retaining an unusable signature or encrypted blob.
#[derive(Clone, Debug)]
pub(crate) enum ReplayIssue {
    Invalid(&'static str),
    Native(&'static str),
}

impl IrReasoningItem {
    /// Messages and Responses can carry either an encoded replay envelope
    /// or an opaque value native to the source. Only encoded envelopes
    /// compete with a separate reasoning_details field.
    pub(crate) fn from_history(
        source_path: String,
        summary: Option<String>,
        field: &'static str,
        carrier: Option<&str>,
        details: Option<Value>,
    ) -> Self {
        use crate::reasoning::{decode_gemini_signature, decode_replay};
        let decoded = carrier.map(|value| {
            if let Some(details) = decode_replay(value)? {
                Ok(Some(IrReasoningReplay::ChatDetails(details)))
            } else {
                decode_gemini_signature(value)
                    .map(|sig| sig.map(IrReasoningReplay::GeminiSignature))
            }
        });
        let (replay, replay_path, replay_issue) = match decoded {
            Some(Err(_)) => (None, None, Some(ReplayIssue::Invalid(field))),
            Some(Ok(Some(_))) if details.is_some() => {
                (None, None, Some(ReplayIssue::Invalid("reasoning_details")))
            }
            Some(Ok(Some(replay))) => (Some(replay), Some(format!("{source_path}/{field}")), None),
            Some(Ok(None)) | None => (
                details.map(IrReasoningReplay::ChatDetails),
                None,
                carrier.map(|_| ReplayIssue::Native(field)),
            ),
        };
        let replay_path = replay_path.or_else(|| {
            replay
                .as_ref()
                .map(|_| format!("{source_path}/reasoning_details"))
        });
        Self {
            summary,
            replay,
            replay_issue,
            replay_path,
            source_path,
        }
    }
}

/// Unified provider-bound reasoning replay material.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum IrReasoningReplay {
    AnthropicSignature(String),
    GeminiSignature(String),
    ChatDetails(Value),
    ResponsesEncrypted(String),
}

/// Tool signature decoded from a recognized wire format. The caller verifies its origin.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum IrCallSignature {
    /// Unwrapped from `koaiu-gemini-v1:` or received natively from Gemini.
    Gemini(String),
    /// Non-empty raw or malformed signature from a non-Gemini request; must be
    /// rejected as `UnresolvedHistory`.
    InvalidCarrier { source_path: String },
}

#[derive(Clone, Debug)]
pub(crate) enum IrContentPart {
    Text {
        text: String,
        cache_control: Option<Value>,
    },
    Media(IrMedia),
    Unsupported {
        source_path: String,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct IrMedia {
    pub kind: IrMediaKind,
    pub source: IrMediaSource,
    pub cache_control: Option<Value>,
    pub source_path: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum IrMediaKind {
    Image { detail: Option<String> },
    Document { filename: Option<String> },
    Audio { format: Option<String> },
    Video,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum IrMediaSource {
    InlineBase64 {
        media_type: String,
        data: String,
    },
    RemoteUrl {
        url: String,
    },
    ProviderFileId {
        file_id: String,
    },
    /// Malformed or incomplete media reference preserved so target validators
    /// fail closed rather than silently dropping attachments.
    Invalid {
        raw: Option<Map<String, Value>>,
    },
}

impl IrMediaSource {
    /// Construct an inline base64 media source, normalizing URL-safe (`-`, `_`)
    /// and unpadded payloads into standard padded RFC 4648 base64 in place.
    pub(crate) fn inline_base64(media_type: String, mut data: String) -> Self {
        normalize_inline_base64_in_place(&mut data);
        Self::InlineBase64 { media_type, data }
    }
}

/// Normalize URL-safe (`-`, `_`) or unpadded base64 payloads into standard
/// padded RFC 4648 base64 (`+`, `/`, `=`) in place.
///
/// Already-standard padded payloads take a single SIMD scan (`memchr2`) and
/// return without allocating or mutating. Mixed-alphabet or malformed payloads
/// are left untouched so downstream validation or upstreams reject them.
pub(crate) fn normalize_inline_base64_in_place(data: &mut String) {
    let bytes = data.as_bytes();
    if bytes.is_empty() {
        return;
    }
    let has_url_safe = memchr::memchr2(b'-', b'_', bytes).is_some();
    let needs_padding = (bytes.len() & 3) != 0;
    if !has_url_safe && !needs_padding {
        return;
    }

    let pad_count = bytes.iter().rev().take_while(|&&byte| byte == b'=').count();
    if pad_count > 2 || (pad_count > 0 && needs_padding) {
        return;
    }
    let body_len = bytes.len() - pad_count;
    if body_len == 0 || (body_len & 3) == 1 {
        return;
    }

    let body = &bytes[..body_len];
    let valid_body = if has_url_safe {
        body.iter()
            .all(|&byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
    } else {
        body.iter()
            .all(|&byte| byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'/')
    };
    if !valid_body {
        return;
    }

    if has_url_safe {
        let mut raw = std::mem::take(data).into_bytes();
        for byte in &mut raw[..body_len] {
            match *byte {
                b'-' => *byte = b'+',
                b'_' => *byte = b'/',
                _ => {}
            }
        }
        if needs_padding {
            raw.resize(raw.len() + (4 - (body_len & 3)), b'=');
        }
        *data = String::from_utf8(raw).expect("validated ASCII base64 bytes");
    } else if needs_padding {
        data.push_str(&"=="[..(4 - (body_len & 3))]);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum IrToolCallKind {
    Function,
    Custom,
    ToolSearch,
}

#[derive(Clone, Debug)]
pub(crate) enum IrToolArguments {
    JsonString(String),
    JsonValue(Value),
    RawText(String),
}

impl IrToolArguments {
    /// The object for a format that needs one, after
    /// [`tool_history::ToolHistory::settle`].
    pub(crate) fn into_object(self) -> crate::Result<Value> {
        match self {
            Self::JsonString(text) => crate::tools::arguments::completed_object(&text),
            Self::JsonValue(value) => Ok(value),
            Self::RawText(text) => Ok(serde_json::json!({ "input": text })),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct IrToolCall {
    pub call_id: String,
    pub name: String,
    pub namespace: Option<String>,
    pub kind: IrToolCallKind,
    pub arguments: IrToolArguments,
    /// The history says that the model never finished this call. No other
    /// history can say so, and no result belongs to it.
    pub is_unfinished: bool,
    pub execution_is_client: bool,
    pub thought_signature: Option<IrCallSignature>,
    pub thought_signature_path: Option<String>,
    pub cache_control: Option<Value>,
    pub source_path: String,
}

#[derive(Clone, Debug)]
pub(crate) struct IrToolResult {
    pub call_id: String,
    pub kind: IrToolCallKind,
    pub execution_is_client: bool,
    pub is_error: bool,
    pub content: IrToolResultContent,
    pub cache_control: Option<Value>,
    pub source_path: String,
}

#[derive(Clone, Debug)]
pub(crate) enum IrToolResultContent {
    Text {
        text: String,
        /// Anthropic represents absent/empty `tool_result.content` as `"(empty)"`
        /// on OpenAI/Gemini targets.
        empty_placeholder: bool,
    },
    Parts {
        parts: Vec<IrContentPart>,
        /// Original raw JSON array retained for `tool_output_media` extraction
        /// when targeting Chat Completions.
        raw_parts: Option<Vec<Value>>,
        empty_placeholder: bool,
    },
    RawJson(Value),
}

#[derive(Clone, Debug)]
pub(crate) struct IrTool {
    pub kind: IrToolKind,
    pub cache_control: Option<Value>,
    pub has_server_callers: bool,
    pub invalid_strict: bool,
    pub source_path: String,
}

#[derive(Clone, Debug)]
pub(crate) enum IrToolKind {
    Function {
        name: String,
        namespace: Option<String>,
        description: Option<String>,
        parameters: Option<Value>,
        strict: Option<bool>,
    },
    Custom {
        name: String,
        description: Option<String>,
        format: IrCustomToolFormat,
        strict: Option<bool>,
    },
    ToolSearch {
        execution_is_client: bool,
    },
    WebSearch {
        raw: Value,
    },
    Unsupported {
        invalid_shape: bool,
        invalid_field: Option<&'static str>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum IrCustomToolFormat {
    None,
    Text,
    Grammar { syntax: String, definition: String },
    Unsupported,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum IrAllowedToolsMode {
    Auto,
    Required,
}

#[derive(Clone, Debug)]
pub(crate) struct IrToolSelector {
    pub kind: IrToolCallKind,
    pub name: String,
    pub namespace: Option<String>,
    pub source_path: String,
}

#[derive(Clone, Debug)]
pub(crate) enum IrToolChoice {
    Auto,
    None,
    Required,
    Specific(IrToolSelector),
    AllowedTools {
        mode: IrAllowedToolsMode,
        selectors: Vec<IrToolSelector>,
    },
    WebSearch,
    Invalid {
        source_path: String,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum IrThinkingMode {
    Disabled,
    Adaptive {
        effort: Option<String>,
    },
    BetweenTools {
        effort: Option<String>,
    },
    EnabledDynamic,
    Effort(String),
    Budget {
        budget_tokens: i64,
        effort_hint: Option<String>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct IrThinkingRequest {
    pub mode: IrThinkingMode,
    /// True when the caller explicitly requested readable thinking summaries
    /// (such as Responses `reasoning.summary` or Anthropic `thinking.display: "summarized"`).
    pub summary_requested: bool,
    /// Optional wire-specific summary/display mode (`"auto"`, `"concise"`,
    /// `"detailed"`, `"summarized"`, `"omitted"`).
    pub display: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct IrSampling {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub stop_sequences: Option<Vec<String>>,
    pub parallel_tool_calls: Option<bool>,
    pub max_tool_calls: Option<u64>,
    pub candidate_count: Option<u32>,
    pub service_tier: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) enum IrOutputFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: Option<String>,
        schema: Value,
        strict: Option<bool>,
        extra: Map<String, Value>,
    },
    /// Unrecognized or malformed format retained for target validation.
    Invalid {
        source_path: String,
        code: crate::diagnostics::ConversionCode,
    },
}

// ---------------------------------------------------------------------------
// Response IR
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct IrAnnotation {
    pub raw: Value,
}

#[derive(Clone, Debug)]
pub(crate) struct IrResponse {
    pub id: String,
    pub model: String,
    pub created_at: Option<u64>,
    pub outputs: Vec<IrOutputItem>,
    pub stop_reason: IrStopReason,
    pub stop_sequence: Option<String>,
    pub usage: Option<IrUsage>,
    pub service_tier: Option<String>,
    pub error: Option<IrTerminalError>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum IrStopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    ContentFilter,
    PauseTurn,
    Compaction,
    Failed,
}

impl IrStopReason {
    /// Whether the reply can end in the middle of a tool call.
    pub(crate) fn stops_early(self) -> bool {
        matches!(self, Self::MaxTokens | Self::ContentFilter | Self::Failed)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct IrTerminalError {
    pub code: String,
    pub error_type: Option<String>,
    pub message: String,
    pub statusless_request_error: bool,
    pub raw_error: Option<Value>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct IrWebSearchHit {
    pub title: String,
    pub url: String,
    pub page_age: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) enum IrOutputItem {
    Message {
        parts: Vec<IrOutputPart>,
        /// The provider says that this text breaks off.
        is_unfinished: bool,
    },
    Reasoning {
        summary: Option<String>,
        replay: Option<IrReasoningReplay>,
    },
    ToolCall(IrOutputToolCall),
    WebSearch {
        id: Option<String>,
        query: Option<String>,
        hits: Vec<IrWebSearchHit>,
        /// There is no result, because of an error or because the reply ended.
        failed: bool,
        rendered_text: Option<String>,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum IrOutputPart {
    Text {
        text: String,
        annotations: Vec<IrAnnotation>,
        logprobs: Option<Vec<Value>>,
    },
    Refusal(String),
}

#[derive(Clone, Debug)]
pub(crate) struct IrOutputToolCall {
    pub item_id: Option<String>,
    pub call_id: String,
    pub name: String,
    pub arguments: String,
    pub thought_signature: Option<IrCallSignature>,
    pub status: Option<String>,
}

/// Protocol-neutral token usage with inclusive `input_tokens` (includes cache
/// reads and cache writes) and inclusive `output_tokens` (includes reasoning).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct IrUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: Option<u64>,
    /// Distinguishes omitted/Anthropic-zero (`None`) from explicit zero (`Some(0)`).
    pub cache_read_tokens: Option<u64>,
    pub cache_creation_tokens: Option<u64>,
    pub cache_creation_5m_tokens: u64,
    pub cache_creation_1h_tokens: u64,
    pub cache_write_tiers: Option<koaiu_protocol::CacheWriteTiers>,
    pub reasoning_tokens: Option<u64>,
    pub input_image_tokens: Option<u64>,
    pub output_image_tokens: Option<u64>,
    pub audio_input_tokens: Option<u64>,
    pub audio_output_tokens: Option<u64>,
    pub tool_use_prompt_tokens: Option<u64>,
    pub web_search_requests: Option<u64>,
    pub web_fetch_requests: Option<u64>,
}

impl IrUsage {
    /// Preserve the source cache fields separately for re-encoding.
    pub(crate) fn uncached_input(&self) -> u64 {
        koaiu_protocol::InputTokens::from_inclusive(
            self.input_tokens,
            self.cache_read_tokens.unwrap_or(0),
            self.cache_creation_tokens.unwrap_or(0),
        )
        .uncached()
    }
}

redacted_debug!(RequestOptions);
