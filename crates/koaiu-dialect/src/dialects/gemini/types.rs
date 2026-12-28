//! Google Generative Language (`generateContent`) wire types.
//!
//! Field names follow the public
//! API's camelCase JSON; unmodeled fields round-trip through `extra`
//! maps the same way [`crate::dialects::anthropic`] and [`crate::dialects::responses`]
//! preserve envelope additions.
//!
//! Covers the public generateContent and streamGenerateContent shapes.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::dialects::null_as_default;

/// Completion evidence for every candidate requested from Google.
/// Usage counters and transport EOF do not establish source completion.
#[derive(Clone, Debug)]
pub struct ResponseCompletion {
    expected_candidates: u64,
    finished_candidates: BTreeSet<u64>,
    sole_candidate_finished: bool,
    invalid_candidates: bool,
    response_terminal: bool,
}

impl ResponseCompletion {
    #[must_use]
    pub fn new(expected_candidates: u64) -> Self {
        Self {
            expected_candidates: expected_candidates.max(1),
            finished_candidates: BTreeSet::new(),
            sole_candidate_finished: false,
            invalid_candidates: false,
            response_terminal: false,
        }
    }

    pub fn observe(&mut self, value: &Value) {
        let value = value.get("response").unwrap_or(value);
        self.observe_response_terminal(value.get("error"), value.get("promptFeedback"));
        if let Some(candidates) = value.get("candidates").and_then(Value::as_array) {
            let single = self.expected_candidates == 1;
            self.observe_candidates(candidates.iter().map(|candidate| {
                let index = match candidate.get("index") {
                    None if single => Some(0),
                    Some(index) => index.as_u64(),
                    None => None,
                };
                (index, candidate.get("finishReason").and_then(Value::as_str))
            }));
        }
    }

    pub(crate) fn observe_response(&mut self, response: &Response) {
        self.observe_response_terminal(
            response.extra.get("error"),
            response.extra.get("promptFeedback"),
        );
        self.observe_candidates(response.candidates.iter().map(|candidate| {
            (
                Some(u64::from(candidate.index)),
                Some(candidate.finish_reason.as_str()),
            )
        }));
    }

    fn observe_response_terminal(&mut self, error: Option<&Value>, feedback: Option<&Value>) {
        self.response_terminal |= error.is_some_and(Value::is_object)
            || feedback
                .and_then(|feedback| feedback.get("blockReason"))
                .and_then(Value::as_str)
                .is_some_and(is_prompt_block_reason);
    }

    fn observe_candidates<'a>(
        &mut self,
        candidates: impl ExactSizeIterator<Item = (Option<u64>, Option<&'a str>)>,
    ) {
        // A single-candidate stream never needs a heap allocation for indices.
        if self.expected_candidates == 1 && candidates.len() > 1 {
            self.invalid_candidates = true;
            return;
        }
        let mut frame_indices = BTreeSet::new();
        for (index, finish) in candidates {
            let Some(index) = index.filter(|index| *index < self.expected_candidates) else {
                self.invalid_candidates = true;
                return;
            };
            let finished = finish.is_some_and(is_finish_reason);
            if self.expected_candidates == 1 {
                self.sole_candidate_finished |= finished;
                return;
            }
            if !frame_indices.insert(index) {
                self.invalid_candidates = true;
                return;
            }
            if finished {
                self.finished_candidates.insert(index);
            }
        }
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.response_terminal
            || (!self.invalid_candidates
                && (self.sole_candidate_finished
                    || self.finished_candidates.len() as u64 == self.expected_candidates))
    }
}

pub(crate) fn is_finish_reason(reason: &str) -> bool {
    !reason.trim().is_empty() && reason != "FINISH_REASON_UNSPECIFIED"
}

pub(crate) fn is_prompt_block_reason(reason: &str) -> bool {
    !reason.trim().is_empty() && reason != "BLOCK_REASON_UNSPECIFIED"
}

pub(crate) fn validate_translated_candidates(
    candidates: &[Candidate],
    target: koaiu_protocol::Dialect,
) -> crate::Result<()> {
    if candidates.len() > 1
        || candidates
            .first()
            .is_some_and(|candidate| candidate.index != 0)
    {
        return Err(crate::diagnostics::ConversionDiagnostic::rejected(
            koaiu_protocol::Dialect::GeminiGenerateContent,
            target,
            "/candidates",
            crate::diagnostics::ConversionCode::UnsupportedContent,
        )
        .into());
    }
    Ok(())
}

pub(crate) fn missing_terminal_error(target: koaiu_protocol::Dialect) -> crate::DialectError {
    crate::diagnostics::ConversionDiagnostic::rejected(
        koaiu_protocol::Dialect::GeminiGenerateContent,
        target,
        "/candidates/0/finishReason",
        crate::diagnostics::ConversionCode::StreamTerminalMissing,
    )
    .into()
}

/// Whether one complete response or stream frame finishes its sole candidate.
#[must_use]
pub(crate) fn response_has_terminal(value: &Value) -> bool {
    let mut completion = ResponseCompletion::new(1);
    completion.observe(value);
    completion.is_complete()
}

/// `generateContent` / `streamGenerateContent` request body.
///
/// The model identifier is part of the URL path
/// (`/v1beta/models/{model}:generateContent`).
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Request {
    pub contents: Vec<Content>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<Content>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<GenerationConfig>,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tools: Vec<ToolDeclaration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_config: Option<ToolConfig>,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub safety_settings: Vec<SafetySetting>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One conversation turn. `role` is `"user"` or `"model"`.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct Content {
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub role: String,
    #[serde(default, deserialize_with = "null_as_default")]
    pub parts: Vec<Part>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One content part. Exactly one payload field is populated per part on
/// the wire; the struct keeps them all optional so unknown combinations
/// deserialize instead of failing.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Part {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Marks a reasoning ("thought") part when `true`.
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub thought: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inline_data: Option<InlineData>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_data: Option<FileData>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<FunctionCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_response: Option<FunctionResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_response: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executable_code: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code_execution_result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_resolution: Option<Value>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Base64 inline media payload.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct InlineData {
    pub mime_type: String,
    pub data: String,
}

/// Provider-fetched media reference. `fileUri` may be an `http(s)` URI,
/// `gs://` URI, YouTube URL, or Gemini Files API URI; `mimeType` is optional
/// for YouTube and Files API references.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct FileData {
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub mime_type: String,
    pub file_uri: String,
}

/// Model-emitted tool invocation.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct FunctionCall {
    #[serde(default, deserialize_with = "null_as_default")]
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args: Option<Value>,
    #[serde(
        default,
        rename = "partialArgs",
        skip_serializing_if = "Option::is_none"
    )]
    pub partial_args: Option<Value>,
    #[serde(
        default,
        rename = "willContinue",
        deserialize_with = "null_as_default",
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub will_continue: bool,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub id: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Caller-supplied tool result.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct FunctionResponse {
    pub name: String,
    pub response: Value,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub parts: Vec<Part>,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub will_continue: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduling: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// `generationConfig` request block.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_config: Option<ThinkingConfig>,
    /// `application/json` makes the model emit JSON instead of prose,
    /// optionally constrained by [`Self::response_json_schema`] or
    /// [`Self::response_schema`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_mime_type: Option<String>,
    /// Legacy OpenAPI-subset schema Gemini enforces on emitted JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_schema: Option<Value>,
    /// Full JSON Schema (Draft 2020-12) Gemini enforces on emitted JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_json_schema: Option<Value>,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub stop_sequences: Vec<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Reasoning configuration inside `generationConfig`.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ThinkingConfig {
    #[serde(default, deserialize_with = "null_as_default")]
    pub include_thoughts: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<String>,
}

/// Google permits this sentinel for replayed function calls produced without a signature.
pub const SKIP_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

/// One `tools` array entry.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ToolDeclaration {
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub function_declarations: Vec<FunctionDeclaration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub google_search: Option<GoogleSearch>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Gemini's built-in Google Search tool.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct GoogleSearch {
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One declared function tool.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct FunctionDeclaration {
    pub name: String,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters_json_schema: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// `toolConfig` request block.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ToolConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_calling_config: Option<FunctionCallingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_server_side_tool_invocations: Option<bool>,
}

/// Function-calling mode (`AUTO`, `ANY`, `NONE`, `VALIDATED`), plus the
/// optional allow-list that scopes `ANY` to specific declarations.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct FunctionCallingConfig {
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub mode: String,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub allowed_function_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_function_call_arguments: Option<bool>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One `safetySettings` entry.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct SafetySetting {
    pub category: String,
    pub threshold: String,
}

/// Buffered `generateContent` response body. The stream decoder consumes the
/// same envelope with sparse usage counters across multiple chunks.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Response {
    #[serde(default, deserialize_with = "null_as_default")]
    pub candidates: Vec<Candidate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage_metadata: Option<UsageMetadata>,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub response_id: String,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub model_version: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One response candidate, identified by its zero-based request index.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Candidate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Content>,
    /// `STOP`, `MAX_TOKENS`, `SAFETY`, `RECITATION`, `MALFORMED_FUNCTION_CALL`, …
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub finish_reason: String,
    #[serde(default, deserialize_with = "null_as_default")]
    pub index: u32,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Modality-split token detail inside [`UsageMetadata`].
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct TokenDetail {
    #[serde(default)]
    pub modality: String,
    #[serde(default)]
    pub token_count: u64,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// Both spellings occur on relay streams. The native field takes precedence.
#[must_use]
pub fn usage_metadata(value: &Value) -> Option<&Value> {
    value
        .get("usageMetadata")
        .or_else(|| value.get("usage_metadata"))
        .filter(|u| u.is_object())
}

/// A single usage snapshot. Proto3 omission retains the previous value while a
/// reported zero replaces it. Shadowed aliases must also contain valid counts.
#[derive(Clone, Copy, Debug, Default)]
pub struct UsageCounters {
    pub prompt: Option<u64>,
    pub cached: Option<u64>,
    pub candidates: Option<u64>,
    pub thoughts: Option<u64>,
    pub tool_use_prompt: Option<u64>,
    pub total: Option<u64>,
}

impl UsageCounters {
    /// Read Google counters as nonnegative int32 values, rejecting invalid aliases.
    #[must_use]
    pub fn from_metadata(usage: &Value) -> Option<Self> {
        Self::read(usage, |native, alias| {
            // Reject invalid aliases even if the native field takes precedence.
            if let Some(alias) = alias
                && native.is_some()
            {
                Self::count(alias)?;
            }
            match native.or(alias) {
                None => Some(None),
                Some(value) => Self::count(value).map(Some),
            }
        })
    }

    pub(crate) fn for_translation(usage: &Value, native_metadata: bool) -> Option<Self> {
        Self::read(usage, |native, alias| match native.or(alias) {
            None => Some(None),
            Some(Value::Null) if !native_metadata || native.is_none() => Some(None),
            Some(value) => value.as_u64().map(Some),
        })
    }

    fn read(
        usage: &Value,
        parse: impl Fn(Option<&Value>, Option<&Value>) -> Option<Option<u64>>,
    ) -> Option<Self> {
        let fields = Self::fields(usage).map(|(native, alias)| parse(native, alias));
        let [prompt, cached, candidates, thoughts, tool_use_prompt, total] = fields;
        Some(Self {
            prompt: prompt?,
            cached: cached?,
            candidates: candidates?,
            thoughts: thoughts?,
            tool_use_prompt: tool_use_prompt?,
            total: total?,
        })
    }

    /// The native field and the alias of each counter, in the order of `Self`.
    pub(crate) fn fields(usage: &Value) -> [(Option<&Value>, Option<&Value>); 6] {
        [
            ("promptTokenCount", "prompt_token_count"),
            ("cachedContentTokenCount", "cached_content_token_count"),
            ("candidatesTokenCount", "candidates_token_count"),
            ("thoughtsTokenCount", "thoughts_token_count"),
            ("toolUsePromptTokenCount", "tool_use_prompt_token_count"),
            ("totalTokenCount", "total_token_count"),
        ]
        .map(|(native, alias)| (usage.get(native), usage.get(alias)))
    }

    /// Google counts are nonnegative int32 values.
    pub(crate) fn count(value: &Value) -> Option<u64> {
        value.as_u64().filter(|count| *count <= i32::MAX as u64)
    }

    /// Whether a prompt, candidate, thought or tool prompt count is present,
    /// including an explicit zero. A cached count or total alone is insufficient.
    #[must_use]
    pub fn has_token_counts(&self) -> bool {
        self.prompt.is_some()
            || self.candidates.is_some()
            || self.thoughts.is_some()
            || self.tool_use_prompt.is_some()
    }

    fn has_output_evidence(&self) -> bool {
        self.candidates.is_some()
            || self.thoughts.is_some()
            || self.tool_use_prompt.is_some()
            || self.total.is_some()
    }
}

/// Evidence accumulated across sparse Google usage frames. Invalid counters
/// stay invalid through the end of the stream, even after a valid trailer.
#[derive(Clone, Copy, Debug, Default)]
pub struct UsageEvidence {
    prompt: Option<u64>,
    output_counter_seen: bool,
    invalid: bool,
    visible_output: bool,
    exceptional_terminal: bool,
    nonempty: bool,
}

impl UsageEvidence {
    #[must_use]
    pub fn observe(&mut self, usage: &Value) -> Option<UsageCounters> {
        let Some(mut counters) = UsageCounters::from_metadata(usage) else {
            self.invalid = true;
            return None;
        };
        // A cache-only frame can correct an existing prompt split but
        // cannot establish one before the first prompt count.
        if self.prompt.is_none() && !counters.has_token_counts() {
            counters.cached = None;
        }
        self.prompt = counters.prompt.or(self.prompt);
        if counters
            .cached
            .is_some_and(|cached| self.prompt.is_none_or(|prompt| cached > prompt))
        {
            self.invalid = true;
            return None;
        }
        if counters.has_token_counts() {
            self.output_counter_seen |= counters.has_output_evidence();
        }
        Some(counters)
    }

    /// A frame can carry visible parts or a terminal reason without usage.
    pub fn observe_output(&mut self, frame: &Value, exceptional_terminal: bool) {
        self.exceptional_terminal |= exceptional_terminal;
        if self.nonempty && self.visible_output {
            return;
        }
        for candidate in frame
            .get("candidates")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            self.nonempty |=
                candidate.get("finishReason").and_then(Value::as_str) == Some("MAX_TOKENS");
            for part in candidate
                .pointer("/content/parts")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let output = part
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty())
                    || part.get("functionCall").is_some_and(Value::is_object)
                    || part
                        .pointer("/inlineData/data")
                        .and_then(Value::as_str)
                        .is_some_and(|data| !data.is_empty());
                self.nonempty |= output;
                self.visible_output |= part.get("thought").and_then(Value::as_bool) != Some(true)
                    && (output || part.get("executableCode").is_some_and(Value::is_object));
                if self.nonempty && self.visible_output {
                    return;
                }
            }
        }
    }

    /// Records streamed text/thought output observed without building a JSON DOM.
    pub(crate) fn observe_text_output(&mut self, saw_visible: bool, saw_thought: bool) {
        if saw_visible || saw_thought {
            self.nonempty = true;
        }
        if saw_visible {
            self.visible_output = true;
        }
    }

    #[must_use]
    pub fn empty_response(&self) -> bool {
        !self.nonempty
    }

    #[must_use]
    pub fn prompt_tokens(&self) -> u64 {
        self.prompt.unwrap_or(0)
    }

    /// Proto3 may omit a zero output count on blocked or thinking-only turns.
    /// A visible STOP with only prompt tokens must wait for output evidence.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.prompt.is_some()
            && !self.invalid
            && (self.output_counter_seen || !self.visible_output || self.exceptional_terminal)
    }

    pub(crate) fn observe_drain(&mut self, frame: &Value, terminal: bool) -> bool {
        let response = frame.get("response").unwrap_or(frame);
        if let Some(usage) = usage_metadata(response).or_else(|| usage_metadata(frame)) {
            let _ = self.observe(usage);
        }
        self.observe_output(
            response,
            terminal
                && (response.get("error").is_some_and(Value::is_object)
                    || exceptional_finish_reason(response).is_some()),
        );
        self.is_complete()
    }
}

/// Generation outcomes that can omit output counters even after partial output.
#[must_use]
pub fn exceptional_finish_reason(value: &Value) -> Option<&str> {
    let block = value
        .pointer("/promptFeedback/blockReason")
        .and_then(Value::as_str)
        .filter(|reason| is_prompt_block_reason(reason));
    let finish = value
        .get("candidates")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|candidate| candidate.get("finishReason").and_then(Value::as_str))
        .filter(|reason| {
            matches!(
                *reason,
                "SAFETY"
                    | "RECITATION"
                    | "LANGUAGE"
                    | "BLOCKLIST"
                    | "PROHIBITED_CONTENT"
                    | "SPII"
                    | "IMAGE_SAFETY"
                    | "IMAGE_PROHIBITED_CONTENT"
                    | "IMAGE_RECITATION"
                    | "MALFORMED_FUNCTION_CALL"
                    | "MALFORMED_RESPONSE"
            )
        })
        .max_by_key(|reason| matches!(*reason, "MALFORMED_FUNCTION_CALL" | "MALFORMED_RESPONSE"));
    block.or(finish)
}

/// `usageMetadata` response block.
///
/// Prompt counts include cached content. Tool prompts add to the input
/// and thoughts add to the output outside the candidate total.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct UsageMetadata {
    #[serde(default)]
    pub prompt_token_count: u64,
    #[serde(default)]
    pub candidates_token_count: u64,
    #[serde(default)]
    pub cached_content_token_count: u64,
    #[serde(default)]
    pub total_token_count: u64,
    #[serde(default)]
    pub thoughts_token_count: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub tool_use_prompt_token_count: u64,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub prompt_tokens_details: Vec<TokenDetail>,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub candidates_tokens_details: Vec<TokenDetail>,
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tool_use_prompt_tokens_details: Vec<TokenDetail>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Project a Gemini usageMetadata object into the Responses usage shape.
/// Counts include cached and tool prompt tokens in input, and thoughts in
/// output. Reasoning and image subsets are reported in the detail fields.
/// Absent counters default to zero in this display projection. Use
/// [UsageCounters] to distinguish missing counters from explicit zeroes.
pub fn usage_gemini_to_responses(usage: &Value) -> crate::Result<Value> {
    let usage = UsageMetadata::deserialize(usage)
        .map_err(|_| crate::DialectError::UnexpectedShape("Gemini usage metadata"))?;
    let counts = super::codec::decode_gemini_usage(&usage, false);
    serde_json::to_value(crate::dialects::responses::Usage {
        input_tokens: counts.input_tokens,
        output_tokens: counts.output_tokens,
        cache_creation_input_tokens: None,
        cache_creation: None,
        input_tokens_details: Some(serde_json::json!({
            "cached_tokens": counts.cache_read_tokens,
            "image_tokens": counts.input_image_tokens,
        })),
        output_tokens_details: Some(serde_json::json!({
            "reasoning_tokens": counts.reasoning_tokens,
            "image_tokens": counts.output_image_tokens,
        })),
    })
    .map_err(|_| crate::DialectError::Serialize)
}

/// Validate a Gemini response part before cross-dialect lowering.
pub(crate) fn validate_translated_part(
    part: &Part,
    part_index: usize,
    target: koaiu_protocol::Dialect,
) -> crate::Result<()> {
    validate_translated_part_inner(part, part_index, false, target)
}

/// Streaming variant that admits Gemini 3+ `partialArgs` / `willContinue`
/// function-call chunks for stateful assembly while rejecting malformed shapes.
pub(crate) fn validate_streaming_translated_part(
    part: &Part,
    part_index: usize,
    target: koaiu_protocol::Dialect,
) -> crate::Result<()> {
    validate_translated_part_inner(part, part_index, true, target)
}

fn validate_translated_part_inner(
    part: &Part,
    part_index: usize,
    allow_partial_args: bool,
    target: koaiu_protocol::Dialect,
) -> crate::Result<()> {
    if part.function_call.as_ref().is_some_and(|call| {
        if allow_partial_args {
            call.args.as_ref().is_some_and(|args| !args.is_object())
                || (call.args.is_some() && (call.partial_args.is_some() || call.will_continue))
                || call
                    .partial_args
                    .as_ref()
                    .is_some_and(|partial| !partial.is_array())
        } else {
            call.partial_args.is_some()
                || call.will_continue
                || call.args.as_ref().is_some_and(|args| !args.is_object())
        }
    }) {
        return Err(crate::diagnostics::ConversionDiagnostic::rejected(
            koaiu_protocol::Dialect::GeminiGenerateContent,
            target,
            format!("/candidates/0/content/parts/{part_index}/functionCall"),
            crate::diagnostics::ConversionCode::UnsupportedContent,
        )
        .into());
    }
    if !part.thought
        && part.function_call.is_none()
        && part.text.is_none()
        && part
            .thought_signature
            .as_deref()
            .is_some_and(|signature| !signature.is_empty())
    {
        return Err(crate::diagnostics::ConversionDiagnostic::rejected(
            koaiu_protocol::Dialect::GeminiGenerateContent,
            target,
            format!("/candidates/0/content/parts/{part_index}/thoughtSignature"),
            crate::diagnostics::ConversionCode::UnsupportedContent,
        )
        .into());
    }
    Ok(())
}

redacted_debug!(
    Request,
    Content,
    Part,
    InlineData,
    FileData,
    FunctionCall,
    FunctionResponse,
    GenerationConfig,
    ThinkingConfig,
    ToolDeclaration,
    GoogleSearch,
    FunctionDeclaration,
    ToolConfig,
    FunctionCallingConfig,
    SafetySetting,
    Response,
    Candidate,
    TokenDetail,
    UsageMetadata
);
