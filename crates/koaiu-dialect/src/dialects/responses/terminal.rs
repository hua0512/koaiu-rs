//! Typed terminal-state extraction for OpenAI Responses payloads.

use serde_json::Value;

const MAX_CODE_CHARS: usize = 128;
const MAX_MESSAGE_CHARS: usize = 1024;

const RESPONSE_CANCELLED_CODE: &str = "response_cancelled";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResponsesTerminalKind {
    Completed,
    Incomplete,
    Failed,
    Cancelled,
    /// An error outside of a response, or in one without a known status.
    Error,
}

impl ResponsesTerminalKind {
    /// How a whole reply or one event ends the reply, or `None` if it does
    /// not. `name` is the SSE event name, which can replace the type.
    ///
    /// The type and the status can contradict each other. A failure in either
    /// one wins. Otherwise a status must be `completed` or `incomplete`, and
    /// the type must be one that ends a reply, so neither can turn a reply
    /// that is still running into a finished one. Some services leave out the
    /// status. Then the type decides, unless the details have a reason why
    /// the reply is incomplete. An error object in the response is only a
    /// detail if the type or the status already says how the reply stands.
    #[must_use]
    pub(crate) fn read(name: Option<&str>, value: &Value) -> Option<Self> {
        let response = value.get("response").unwrap_or(value);
        let kind = value.get("type").and_then(Value::as_str).map(str::trim);
        let name = name.map(str::trim);
        // A status that is not a text is an unknown one.
        let status = response.get("status").filter(|status| !status.is_null());
        let status = status.map(|status| status.as_str().unwrap_or_default().trim());

        let events = [kind, name].into_iter().flatten();
        let events = events.filter_map(|event| event.strip_prefix("response."));
        for state in status.into_iter().chain(events) {
            match state {
                "failed" => return Some(Self::Failed),
                "cancelled" | "canceled" => return Some(Self::Cancelled),
                _ => {}
            }
        }
        let has_error = |value: &Value| value.get("error").is_some_and(|error| !error.is_null());
        // Without a status, the event says as much as one. Only the old
        // `response.done` does not say how the reply ended.
        let event = kind.or(name);
        let state = status.or_else(|| event?.strip_prefix("response."));
        let is_known = matches!(
            state,
            Some("completed" | "incomplete" | "in_progress" | "queued")
        );
        let is_vague = status.is_some() || matches!(event, None | Some("response.done"));
        if [kind, name].contains(&Some("error"))
            || !is_known && (has_error(value) || is_vague && has_error(response))
        {
            return Some(Self::Error);
        }
        if !value.is_object() {
            return None;
        }

        let reason = response.pointer("/incomplete_details/reason");
        let has_reason = reason
            .and_then(Value::as_str)
            .is_some_and(|reason| !reason.trim().is_empty());
        match (event, status) {
            (Some("response.completed" | "response.done"), None) if has_reason => {
                Some(Self::Incomplete)
            }
            (Some("response.completed" | "response.done"), None | Some("completed"))
            | (None, Some("completed")) => Some(Self::Completed),
            (Some("response.incomplete"), None | Some("completed" | "incomplete"))
            | (None | Some("response.completed" | "response.done"), Some("incomplete")) => {
                Some(Self::Incomplete)
            }
            _ => None,
        }
    }

    #[must_use]
    pub(crate) const fn is_failure(self) -> bool {
        matches!(self, Self::Failed | Self::Cancelled | Self::Error)
    }
}

/// Terminal evidence from a Responses payload. The code and message can
/// contain sensitive provider input. Limits count Unicode scalar values.
#[must_use]
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct ResponsesTerminal {
    pub kind: ResponsesTerminalKind,
    /// An error-envelope HTTP status, independent of the Response's string status.
    pub http_status: Option<u16>,
    /// A trimmed provider code of at most 128 scalars.
    pub code: String,
    /// A message of at most 1,024 Unicode scalar values.
    pub message: String,
}

/// Describe the failure in a parsed event or body, by the rules of
/// [`ResponsesTerminalKind::read`].
#[must_use]
pub(crate) fn responses_failure(name: Option<&str>, value: &Value) -> Option<ResponsesTerminal> {
    let kind = ResponsesTerminalKind::read(name, value).filter(|kind| kind.is_failure())?;
    if kind == ResponsesTerminalKind::Cancelled {
        return Some(ResponsesTerminal {
            kind,
            http_status: None,
            code: RESPONSE_CANCELLED_CODE.to_owned(),
            message: "upstream response was cancelled".to_owned(),
        });
    }
    let (code, message) = terminal_code_and_message(value);
    Some(ResponsesTerminal {
        kind,
        http_status: responses_error_http_status(value),
        code,
        message,
    })
}

/// Classifies accepted completions that produced no usable output or a refusal.
/// `emitted_output` covers output already delivered before the terminal object.
#[must_use]
pub(crate) fn classify_responses_completion(
    value: &Value,
    emitted_output: bool,
) -> Option<ResponsesTerminal> {
    if ResponsesTerminalKind::read(None, value) != Some(ResponsesTerminalKind::Completed) {
        return None;
    }
    match ResponsesOutput::read(value) {
        ResponsesOutput::Refused => Some(ResponsesTerminal {
            kind: ResponsesTerminalKind::Incomplete,
            http_status: None,
            code: "response_incomplete:content_filter".to_owned(),
            message: "upstream response was refused".to_owned(),
        }),
        ResponsesOutput::Empty if !emitted_output => Some(ResponsesTerminal {
            kind: ResponsesTerminalKind::Failed,
            http_status: None,
            code: "empty_response".to_owned(),
            message: "upstream response completed without usable output".to_owned(),
        }),
        _ => None,
    }
}

/// What the `output` of a whole Responses reply or terminal event holds.
///
/// A provider can complete a reply that has a refusal or nothing at all in
/// it. `Empty` is only a problem if no output was streamed before. A stream
/// can leave the output of its terminal event empty.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResponsesOutput {
    /// Visible text, a tool call or another item besides reasoning.
    Usable,
    Refused,
    /// No items, only reasoning or only blank text.
    Empty,
}

impl ResponsesOutput {
    #[must_use]
    pub fn read(value: &Value) -> Self {
        let response = value.get("response").unwrap_or(value);
        let items = response.get("output").and_then(Value::as_array);
        let items = items.map(Vec::as_slice).unwrap_or_default();
        let is_refusal = |part: &Value| part.get("type").and_then(Value::as_str) == Some("refusal");
        let has_refusal = |item: &Value| {
            let parts = item.get("content").and_then(Value::as_array);
            parts.is_some_and(|parts| parts.iter().any(is_refusal))
        };
        if items.iter().any(has_refusal) {
            Self::Refused
        } else if items.iter().any(responses_item_has_output) {
            Self::Usable
        } else {
            Self::Empty
        }
    }
}

/// Whether one finished output item is more than reasoning or blank text.
#[must_use]
pub fn responses_item_has_output(item: &Value) -> bool {
    match item.get("type").and_then(Value::as_str) {
        Some("message") => item.get("content").is_some_and(content_has_output),
        // Reasoning-only output without visible assistant text or tool calls
        // does not satisfy post-commit completion output checks.
        Some("reasoning") => false,
        Some(_) => true,
        None => false,
    }
}

fn content_has_output(content: &Value) -> bool {
    match content {
        Value::String(text) => !text.trim().is_empty(),
        Value::Array(parts) => parts.iter().any(content_has_output),
        Value::Object(_) => ["text", "refusal"].iter().any(|field| {
            content
                .get(*field)
                .and_then(Value::as_str)
                .is_some_and(|text| !text.trim().is_empty())
        }),
        _ => false,
    }
}

/// Preserves usage/output while making accepted empty or refused completion explicit.
#[must_use]
pub(crate) fn normalize_responses_completion(value: &mut Value, emitted_output: bool) -> bool {
    let Some(terminal) = classify_responses_completion(value, emitted_output) else {
        return false;
    };
    let event = value.get("type").is_some();
    let response = if value.get("response").is_some() {
        &mut value["response"]
    } else {
        &mut *value
    };
    let Some(response) = response.as_object_mut() else {
        return false;
    };
    let status = if terminal.kind == ResponsesTerminalKind::Incomplete {
        response.insert(
            "incomplete_details".to_owned(),
            serde_json::json!({"reason":"content_filter"}),
        );
        "incomplete"
    } else {
        response.insert(
            "error".to_owned(),
            serde_json::json!({"code":terminal.code,"message":terminal.message}),
        );
        "failed"
    };
    response.insert("status".to_owned(), status.into());
    if event {
        value["type"] = format!("response.{status}").into();
    }
    true
}

#[must_use]
fn responses_error_http_status(value: &Value) -> Option<u16> {
    let nested = [
        "/response/error/status_code",
        "/response/error/status",
        "/error/status_code",
        "/error/status",
    ];
    let flat = value.get("type").and_then(Value::as_str) == Some("error");
    nested
        .into_iter()
        .chain(
            flat.then_some(["/status_code", "/status"])
                .into_iter()
                .flatten(),
        )
        .filter_map(|path| value.pointer(path).and_then(Value::as_u64))
        .find(|status| (400..=599).contains(status))
        .map(|status| status as u16)
}

/// Returns the structured error fields from a bare error, event, `detail`, or Response object.
#[must_use]
pub(crate) fn responses_error_object(value: &Value) -> Option<&serde_json::Map<String, Value>> {
    value
        .get("error")
        .and_then(Value::as_object)
        .or_else(|| value.pointer("/response/error").and_then(Value::as_object))
        .or_else(|| value.pointer("/detail/error").and_then(Value::as_object))
        .or_else(|| value.get("detail").and_then(Value::as_object))
        .or_else(|| value.as_object())
}

/// Borrow a nonempty provider error code. Provider strings are untrusted.
#[must_use]
pub(crate) fn responses_error_code(value: &Value) -> Option<&str> {
    [
        value.pointer("/error/code"),
        value.pointer("/response/error/code"),
        value.pointer("/detail/error/code"),
        value.pointer("/detail/code"),
        value.get("code"),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .map(str::trim)
    .find(|code| !code.is_empty())
}

/// Extracts a human-readable error message from OpenAI `error` envelopes and
/// FastAPI/ChatGPT `detail` payloads (`{"detail": "..."}`, object `detail`, or
/// validation-error arrays).
#[must_use]
pub(crate) fn responses_error_message(value: &Value) -> Option<&str> {
    fn trimmed(candidate: Option<&Value>) -> Option<&str> {
        candidate
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
    }
    if let Some(message) =
        responses_error_object(value).and_then(|error| trimmed(error.get("message")))
    {
        return Some(message);
    }
    match value.get("detail")? {
        Value::String(text) => {
            let trimmed = text.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        }
        Value::Object(detail) => trimmed(detail.get("message"))
            .or_else(|| trimmed(detail.get("error")))
            .or_else(|| trimmed(detail.get("error").and_then(|error| error.get("message")))),
        Value::Array(items) => items.iter().find_map(|item| {
            trimmed(item.get("msg"))
                .or_else(|| trimmed(item.get("message")))
                .or_else(|| trimmed(Some(item)))
        }),
        _ => None,
    }
}

/// Recognize key, project and organization spend limits.
#[must_use]
pub(crate) fn is_openai_spend_limit_code(code: &str) -> bool {
    let code = code.trim();
    code.eq_ignore_ascii_case("api_key_spend_limit_exceeded")
        || code.eq_ignore_ascii_case("project_spend_limit_exceeded")
        || code.eq_ignore_ascii_case("organization_spend_limit_exceeded")
}

/// Recognize a rate limit scoped to an individual tool call.
#[must_use]
pub(crate) fn is_openai_tool_rate_limit_code(code: &str) -> bool {
    code.trim().eq_ignore_ascii_case("tool_rate_limit_exceeded")
}

/// Recognize OpenAI rejection codes for request settings, audio and access controls.
#[must_use]
pub(crate) fn is_openai_request_rejection_code(code: &str) -> bool {
    matches!(
        code.trim().to_ascii_lowercase().as_str(),
        "access_program_not_enabled"
            | "invalid_access_program"
            | "unsupported_access_program"
            | "inference_hook_denied"
            | "budget_reached"
            | "audio_too_large"
            | "audio_too_short"
            | "invalid_audio"
            | "invalid_audio_data"
            | "invalid_audio_format"
            | "missing_audio_sample_rate"
    )
}

/// Identify invalid requests even when an SSE terminal omits its error type.
#[must_use]
pub(crate) fn is_openai_deterministic_client_code(code: &str) -> bool {
    matches!(
        code.trim().to_ascii_lowercase().as_str(),
        "invalid_request"
            | "bad_request_error"
            | "invalid_argument"
            | "invalid_value"
            | "invalid_type"
            | "invalid_prompt"
            | "invalid_json_schema"
            | "invalid_image"
            | "invalid_image_format"
            | "invalid_image_url"
            | "invalid_base64_image"
            | "invalid_file"
            | "missing_required_parameter"
            | "unknown_parameter"
            | "unsupported_value"
            | "unsupported_parameter"
            | "context_length_exceeded"
            | "context_too_large"
            | "string_above_max_length"
            | "integer_below_min_value"
            | "array_above_max_length"
    )
}

/// Recognize structured request errors in events without an HTTP status.
#[must_use]
pub(crate) fn is_statusless_request_error(value: &Value) -> bool {
    let Some(error) = responses_error_object(value) else {
        return false;
    };
    if responses_error_http_status(value).is_some() {
        return false;
    }
    let field = |name| {
        error
            .get(name)
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default()
    };
    let code = responses_error_code(value).unwrap_or_default();
    if is_openai_request_rejection_code(code) {
        return true;
    }
    let err_type = field("type");
    if is_openai_deterministic_client_code(code) {
        return !is_safety_trigger_code(code)
            && classify_openai_transient_capacity(value).is_none();
    }
    if !(code.eq_ignore_ascii_case("invalid_request_error")
        || err_type.eq_ignore_ascii_case("invalid_request_error")
        || err_type.eq_ignore_ascii_case("bad_request_error"))
    {
        return false;
    }
    let normalized_code = code.to_ascii_lowercase();
    !is_safety_trigger_code(code)
        && !is_safety_trigger_code(&normalized_code)
        && !matches!(
            normalized_code.as_str(),
            "invalid_encrypted_content"
                | "thinking_signature_invalid"
                | "previous_response_not_found"
                | "websocket_connection_limit_reached"
                | "model_not_found"
                | "unknown_model"
                | "invalid_api_key"
                | "authentication_error"
                | "token_revoked"
                | "token_invalidated"
                | "token_expired"
                | "token_invalid"
                | "refresh_token_invalidated"
                | "access_token_expired"
                | "unauthorized"
                | "verification_required"
                | "identity_verification_required"
                | "account_banned"
                | "account_deactivated"
                | "account_disabled"
                | "account_suspended"
                | "user_deactivated"
                | "organization_disabled"
                | "organization_deactivated"
                | "deactivated_workspace"
                | "workspace_deactivated"
                | "invalid_workspace_selected"
                | "codex_workspace_access_denied"
                | "model_not_in_accessible_catalog"
                | "permission_error"
                | "permission_denied"
                | "insufficient_permissions"
                | "insufficient_balance"
                | "insufficient_credits"
                | "insufficient_quota"
                | "quota_exhausted"
                | "quota_exceeded"
                | "payment_required"
                | "workspace_owner_credits_depleted"
                | "workspace_member_credits_depleted"
                | "flex_unavailable"
                | "turn_rate_limit_exceeded"
                | "tool_rate_limit_exceeded"
                | "rate_limit"
                | "rate_limit_error"
                | "rate_limit_exceeded"
                | "rate_limit_reached"
                | "usage_limit_reached"
                | "workspace_owner_usage_limit_reached"
                | "workspace_member_usage_limit_reached"
                | "organization_usage_limit_exceeded"
                | "api_key_spend_limit_exceeded"
                | "project_spend_limit_exceeded"
                | "organization_spend_limit_exceeded"
                | "server_error"
                | "internal_server_error"
                | "service_unavailable"
        )
        && !normalized_code.starts_with("billing_limit")
        && classify_openai_transient_capacity(value).is_none()
}

/// Return a recognized overload code or a fixed label for an overload message.
#[must_use]
pub(crate) fn classify_openai_transient_capacity(body: &serde_json::Value) -> Option<String> {
    let code = responses_error_code(body).map(str::to_ascii_lowercase);
    if let Some(code) = code
        && matches!(
            code.as_str(),
            "server_is_overloaded" | "slow_down" | "policy_capacity_unavailable"
        )
    {
        return Some(code);
    }

    [
        body.pointer("/error/message"),
        body.pointer("/response/error/message"),
        body.get("message"),
    ]
    .into_iter()
    .flatten()
    .filter_map(serde_json::Value::as_str)
    .any(is_openai_capacity_shed_message)
    .then(|| "message_only_overloaded".to_owned())
}

/// Match the overload messages used in OpenAI error envelopes.
#[must_use]
pub(crate) fn is_openai_capacity_shed_message(message: &str) -> bool {
    let message = message.trim().to_ascii_lowercase();
    message.contains("server is overloaded")
        || message.contains("servers are overloaded")
        || message.contains("servers are currently overloaded")
}

/// Recognized content-policy outcomes; arbitrary provider error text is excluded.
#[must_use]
pub(crate) fn is_safety_trigger_code(code: &str) -> bool {
    let code = code.trim();
    let code = code.strip_prefix("response_incomplete:").unwrap_or(code);
    [
        "cyber_policy",
        "content_policy",
        "content_policy_violation",
        "content_filter",
        "new_sensitive",
        "misalignment_policy_violation",
        "bio_policy",
        "daybreak_red_strong_session_required",
        "safety",
        "recitation",
        "blocklist",
        "prohibited_content",
        "spii",
        "image_safety",
        "image_prohibited_content",
        "image_recitation",
    ]
    .iter()
    .any(|known| code.eq_ignore_ascii_case(known))
}

fn terminal_code_and_message(value: &Value) -> (String, String) {
    let error = responses_error_object(value);
    let code = responses_error_code(value)
        .or_else(|| {
            error?.get("type")?.as_str().map(str::trim).filter(|kind| {
                !kind.is_empty() && *kind != "error" && !kind.starts_with("response.")
            })
        })
        .unwrap_or("response_failed");
    let code = bounded_trim(code, MAX_CODE_CHARS);
    let code = if code.eq_ignore_ascii_case("cyber_policy") {
        "cyber_policy".to_owned()
    } else {
        code
    };
    let message = error
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("upstream response failed");
    let message = bounded_trim(message, MAX_MESSAGE_CHARS);
    let message = if message.is_empty() {
        "upstream response failed".to_owned()
    } else {
        message
    };
    (code, message)
}

fn bounded_trim(value: &str, max_chars: usize) -> String {
    value.trim().chars().take(max_chars).collect()
}

redacted_debug!(ResponsesTerminal);
