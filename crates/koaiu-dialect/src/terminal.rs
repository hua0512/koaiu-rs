//! What an upstream says about the end of a reply.
//!
//! [`Failure`] reads an error once and states what kind it is. [`Terminal`]
//! reads the end of a native event or whole reply. Neither decides whether to
//! retry, which account to use or how long to wait.
//!
//! ```
//! use koaiu_dialect::{
//!     Dialect,
//!     terminal::{Failure, FailureKind},
//! };
//!
//! let body = br#"{"error":{"code":"insufficient_quota","message":"add credit"}}"#;
//! let failure = Failure::from_http(Dialect::OpenAiResponses, 429, body);
//! // The status alone would look like an ordinary rate limit.
//! assert_eq!(failure.kind, FailureKind::Billing);
//! assert_eq!(failure.code.as_deref(), Some("insufficient_quota"));
//! ```

use bytes::Bytes;
use serde_json::{Map, Value, json};

use crate::{
    Dialect,
    dialects::{
        anthropic::error_type_for_code,
        chat::{self, chat_choice_error},
        gemini::{
            self, codec::gemini_failed_finish_message, codec::gemini_finish_reason_to_status,
        },
        responses::terminal::{
            ResponsesTerminalKind, classify_openai_transient_capacity, classify_responses_terminal,
            is_openai_deterministic_client_code, is_openai_request_rejection_code,
            is_openai_spend_limit_code, is_openai_tool_rate_limit_code, is_safety_trigger_code,
            is_statusless_request_error, responses_error_message, responses_error_object,
        },
    },
    error::DialectError,
    ir::{IrStopReason, IrTerminalError},
    translate::ReplyError,
};

const MAX_NAME_BYTES: usize = 128;
const MAX_MESSAGE_BYTES: usize = 4096;

/// The kind of a failure, from the most specific evidence the upstream gave.
/// A code that names the cause wins over an HTTP status that many causes
/// share. For example, exhausted credit often arrives as a 429.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum FailureKind {
    /// The request is wrong. Sending it again unchanged fails again.
    InvalidRequest,
    /// A signature or encrypted history was rejected. See
    /// [`RequestReplay`](crate::reasoning::RequestReplay) to remove it.
    UnusableReplay,
    /// A content policy stopped the request or the reply.
    ContentPolicy,
    Authentication,
    /// No credit is left, or a spend limit was reached.
    Billing,
    Permission,
    NotFound,
    Conflict,
    TooLarge,
    RateLimit,
    /// A rate limit for one tool. Other requests are not affected.
    ToolRateLimit,
    Timeout,
    /// The upstream has no capacity at the moment.
    Overloaded,
    Cancelled,
    /// The upstream failed, or did not say why.
    Internal,
}

impl FailureKind {
    /// Recognize a provider's error code or type on its own. `None` means that
    /// this version does not know the name.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        let code = code.trim().to_ascii_lowercase();
        if is_openai_spend_limit_code(&code) || code.starts_with("billing_limit") {
            return Some(Self::Billing);
        }
        if is_openai_tool_rate_limit_code(&code) {
            return Some(Self::ToolRateLimit);
        }
        if is_safety_trigger_code(&code) {
            return Some(Self::ContentPolicy);
        }
        // Names that the general rule below would miss or misread.
        Some(match code.as_str() {
            "" | "error" => return None,
            "invalid_encrypted_content"
            | "thinking_signature_invalid"
            | "missing_thought_signature" => Self::UnusableReplay,
            "insufficient_balance" | "insufficient_credits" | "payment_required" => Self::Billing,
            "invalid_api_key"
            | "token_revoked"
            | "token_invalidated"
            | "token_expired"
            | "token_invalid"
            | "access_token_expired" => Self::Authentication,
            "account_banned"
            | "account_deactivated"
            | "account_disabled"
            | "account_suspended"
            | "user_deactivated"
            | "organization_disabled"
            | "organization_deactivated"
            | "deactivated_workspace"
            | "workspace_deactivated" => Self::Permission,
            "resource_exhausted" => Self::RateLimit,
            "server_is_overloaded"
            | "slow_down"
            | "policy_capacity_unavailable"
            | "unavailable"
            | "service_unavailable"
            | "service_unavailable_error" => Self::Overloaded,
            "deadline_exceeded" | "timeout_error" => Self::Timeout,
            "aborted" | "conflict_error" => Self::Conflict,
            "cancelled" | "canceled" | "response_cancelled" => Self::Cancelled,
            "api_error" | "server_error" | "internal_server_error" | "internal" => Self::Internal,
            code if is_openai_request_rejection_code(code)
                || is_openai_deterministic_client_code(code) =>
            {
                Self::InvalidRequest
            }
            code => match error_type_for_code(code) {
                "rate_limit_error" => Self::RateLimit,
                "billing_error" => Self::Billing,
                "not_found_error" => Self::NotFound,
                "request_too_large" => Self::TooLarge,
                "authentication_error" => Self::Authentication,
                "permission_error" => Self::Permission,
                "invalid_request_error" => Self::InvalidRequest,
                "overloaded_error" => Self::Overloaded,
                _ => return None,
            },
        })
    }

    const fn from_status(status: u16) -> Self {
        match status {
            401 => Self::Authentication,
            402 => Self::Billing,
            403 => Self::Permission,
            404 => Self::NotFound,
            408 | 504 => Self::Timeout,
            409 => Self::Conflict,
            413 => Self::TooLarge,
            429 => Self::RateLimit,
            499 => Self::Cancelled,
            503 | 529 => Self::Overloaded,
            400..=498 => Self::InvalidRequest,
            _ => Self::Internal,
        }
    }

    /// Causes that no HTTP status names.
    const fn is_specific(self) -> bool {
        matches!(
            self,
            Self::UnusableReplay
                | Self::ContentPolicy
                | Self::Billing
                | Self::ToolRateLimit
                | Self::Cancelled
        )
    }

    /// A status for a failure that arrived without one.
    const fn http_status(self) -> u16 {
        match self {
            Self::InvalidRequest | Self::UnusableReplay | Self::ContentPolicy => 400,
            Self::Authentication => 401,
            Self::Billing => 402,
            Self::Permission => 403,
            Self::NotFound => 404,
            Self::Conflict => 409,
            Self::TooLarge => 413,
            Self::RateLimit | Self::ToolRateLimit => 429,
            Self::Timeout => 504,
            Self::Overloaded => 503,
            Self::Cancelled | Self::Internal => 500,
        }
    }

    const fn anthropic_type(self) -> &'static str {
        match self {
            Self::InvalidRequest | Self::UnusableReplay | Self::ContentPolicy => {
                "invalid_request_error"
            }
            Self::Authentication => "authentication_error",
            Self::Billing => "billing_error",
            Self::Permission => "permission_error",
            Self::NotFound => "not_found_error",
            Self::Conflict => "conflict_error",
            Self::TooLarge => "request_too_large",
            Self::RateLimit | Self::ToolRateLimit => "rate_limit_error",
            Self::Timeout => "timeout_error",
            Self::Overloaded => "overloaded_error",
            Self::Cancelled | Self::Internal => "api_error",
        }
    }

    const fn openai_type(self) -> &'static str {
        match self {
            Self::InvalidRequest
            | Self::UnusableReplay
            | Self::ContentPolicy
            | Self::Authentication
            | Self::Permission
            | Self::NotFound
            | Self::Conflict
            | Self::TooLarge => "invalid_request_error",
            Self::Billing => "insufficient_quota",
            Self::RateLimit | Self::ToolRateLimit => "rate_limit_error",
            Self::Overloaded => "service_unavailable_error",
            Self::Timeout | Self::Cancelled | Self::Internal => "server_error",
        }
    }

    const fn google_status(self) -> &'static str {
        match self {
            Self::InvalidRequest | Self::UnusableReplay | Self::ContentPolicy | Self::TooLarge => {
                "INVALID_ARGUMENT"
            }
            Self::Authentication => "UNAUTHENTICATED",
            Self::Billing | Self::RateLimit | Self::ToolRateLimit => "RESOURCE_EXHAUSTED",
            Self::Permission => "PERMISSION_DENIED",
            Self::NotFound => "NOT_FOUND",
            Self::Conflict => "ABORTED",
            Self::Timeout => "DEADLINE_EXCEEDED",
            Self::Overloaded => "UNAVAILABLE",
            Self::Cancelled => "CANCELLED",
            Self::Internal => "INTERNAL",
        }
    }
}

/// Why a client gets no answer, and the way to tell it.
///
/// Usually an upstream reported it, in an HTTP reply or inside a reply that
/// began successfully. The texts then come from the provider and can contain
/// parts of the request. `Debug` does not show them.
///
/// | What happened | Constructor |
/// | --- | --- |
/// | The client's request cannot be converted | [`Failure::from_request_error`] |
/// | The upstream answered with an error status | [`Failure::from_http`] |
/// | A whole reply failed, ended early or cannot be converted | `Failure::from` a [`ReplyError`], also with `?` |
/// | The host has its own reason | [`Failure::new`] |
#[derive(Clone, Eq, PartialEq)]
#[non_exhaustive]
pub struct Failure {
    pub kind: FailureKind,
    /// The HTTP status of the reply. For a failure inside a successful reply,
    /// the status that the error object states, if any. [`Self::http_status`]
    /// fills the gap.
    pub status: Option<u16>,
    /// The provider's own name for this failure, up to 128 bytes. Messages
    /// has it in `type`, GenerateContent in `status` and the others in `code`.
    pub code: Option<String>,
    /// The broader `type` of a Chat or Responses error, up to 128 bytes.
    pub error_type: Option<String>,
    /// Up to 4 KiB.
    pub message: Option<String>,
    param: Option<String>,
}

impl std::fmt::Debug for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Failure")
            .field("kind", &self.kind)
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
}

/// What to tell the client if there is no whole reply. The provider's own
/// failure stays as it is. For anything else the upstream is at fault, which
/// is a status of 502.
///
/// There is no such conversion for [`DialectError`], because the client is to
/// blame for one from a request, but not for one from a reply. See
/// [`Failure::from_request_error`].
impl From<ReplyError> for Failure {
    fn from(error: ReplyError) -> Self {
        match error {
            ReplyError::Failed { failure, .. } => *failure,
            error => Self {
                status: Some(502),
                ..Self::new(FailureKind::Internal, error.to_string())
            },
        }
    }
}

impl Failure {
    /// A failure that the host itself decides on, such as a timeout or a
    /// client without access. The client reads the message.
    ///
    /// The status follows from `kind`. Set [`Self::status`] for another one.
    ///
    /// ```
    /// use koaiu_dialect::{Dialect, terminal::{Failure, FailureKind}};
    ///
    /// let failure = Failure::new(FailureKind::Timeout, "The upstream did not answer in time.");
    /// assert_eq!(failure.http_status(), 504);
    /// let body = failure.to_body(Dialect::AnthropicMessages);
    /// let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    /// assert_eq!(body["error"]["type"], "timeout_error");
    /// ```
    #[must_use]
    pub fn new(kind: FailureKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            status: None,
            code: None,
            error_type: None,
            message: Some(message.into()),
            param: None,
        }
    }

    /// The refusal of a request that [`DialectPair`](crate::DialectPair) could
    /// not convert. The client has to change it. If one field caused it, the
    /// message names that field, and an OpenAI client also gets it in `param`.
    /// For your own log use [`DialectError::diagnostic`], which has the formats.
    ///
    /// ```
    /// use bytes::Bytes;
    /// use koaiu_dialect::{Dialect, DialectPair, terminal::Failure};
    ///
    /// let pair = DialectPair {
    ///     client: Dialect::OpenAiChatCompletions,
    ///     upstream: Dialect::AnthropicMessages,
    /// };
    /// let body = Bytes::from_static(br#"{"messages":[{"role":"user","content":"hi"}]}"#);
    /// let failure = Failure::from_request_error(&pair.request(&body).unwrap_err());
    /// assert_eq!(failure.http_status(), 400);
    /// let body: serde_json::Value =
    ///     serde_json::from_slice(&failure.to_body(pair.client)).unwrap();
    /// assert_eq!(body["error"]["type"], "invalid_request_error");
    /// assert_eq!(body["error"]["param"], "/model");
    /// assert_eq!(body["error"]["message"], "/model: the value is missing or invalid");
    /// ```
    #[must_use]
    pub fn from_request_error(error: &DialectError) -> Self {
        let kind = match error {
            DialectError::ReasoningLimit { .. } => FailureKind::TooLarge,
            DialectError::Serialize => FailureKind::Internal,
            _ => FailureKind::InvalidRequest,
        };
        // The client does not have to learn which upstream was chosen.
        let message = match error {
            DialectError::SemanticLoss(at) => format!("{}: {}", at.path, at.code.reason()),
            DialectError::UnsupportedTool { .. } => "a requested tool is not supported".to_owned(),
            error => error.to_string(),
        };
        let mut failure = Self::new(kind, message);
        if let DialectError::SemanticLoss(at) = error {
            failure.code = Some(at.code.as_str().to_owned());
            failure.param = Some(at.path.clone());
        }
        failure
    }

    /// Read an unsuccessful HTTP reply. Works for any body, because proxies
    /// can replace it with HTML or nothing. A status that is not an error is
    /// ignored, because some providers send errors with a 200.
    #[must_use]
    pub fn from_http(upstream: Dialect, status: u16, body: &[u8]) -> Self {
        let parsed: Value = serde_json::from_slice(body).unwrap_or_default();
        // A GenerateContent stream without SSE framing wraps its error in an array.
        let value = parsed.get(0).unwrap_or(&parsed);
        Self::read(upstream, Some(status), value)
    }

    /// The status to answer with: the upstream's own, or one that fits `kind`.
    #[must_use]
    pub fn http_status(&self) -> u16 {
        self.status.unwrap_or(self.kind.http_status())
    }

    /// Read a native event or whole reply that [`reports_failure`].
    pub(crate) fn reported(upstream: Dialect, value: &Value) -> Self {
        let value = match upstream {
            Dialect::GeminiGenerateContent => value.get("response").unwrap_or(value),
            _ => value,
        };
        let has_error = value.get("error").is_some_and(|error| !error.is_null());
        if !has_error {
            let finish = value
                .get("candidates")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|candidate| candidate.get("finishReason")?.as_str())
                .find(|reason| gemini_finish_reason_to_status(reason).0 == "failed");
            if let Some(reason) = finish {
                let message = gemini_failed_finish_message(reason);
                let error = json!({"error": {"status": reason, "message": message}});
                return Self::read(upstream, None, &error);
            }
            if let Some(choices) = value.get("choices").and_then(Value::as_array) {
                let error = choices
                    .iter()
                    .find_map(chat_choice_error)
                    .unwrap_or_else(chat::unknown_finish_error);
                return Self::read(upstream, None, &json!({ "error": error }));
            }
        }
        let is_cancelled = upstream == Dialect::OpenAiResponses
            && classify_responses_terminal(value)
                .is_some_and(|end| end.kind == ResponsesTerminalKind::Cancelled);
        let mut failure = Self::read(upstream, None, value);
        if is_cancelled {
            failure.kind = FailureKind::Cancelled;
        }
        failure
    }

    /// Read a failure that a decoder found.
    pub(crate) fn decoded(upstream: Dialect, error: &IrTerminalError) -> Self {
        let mut object = match &error.raw_error {
            Some(Value::Object(raw)) => raw.clone(),
            _ => Map::new(),
        };
        for (name, value) in [
            ("type", error.error_type.as_deref()),
            // GenerateContent names its errors in `status`.
            ("status", Some(error.code.as_str())),
            ("code", Some(error.code.as_str())),
            ("message", Some(error.message.as_str())),
        ] {
            if let Some(value) = value.filter(|value| !value.is_empty()) {
                object.insert(name.to_owned(), value.into());
            }
        }
        Self::read(upstream, None, &json!({ "error": object }))
    }

    fn read(upstream: Dialect, status: Option<u16>, value: &Value) -> Self {
        let object = responses_error_object(value);
        let field = |name: &str| {
            object
                .and_then(|error| error.get(name))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(|text| bounded(text, MAX_NAME_BYTES))
        };
        let error_type = field("type").filter(|name| {
            // An event and an envelope have a type of their own.
            !matches!(*name, "error" | "message") && !name.starts_with("response.")
        });
        let code = match upstream {
            Dialect::AnthropicMessages => error_type,
            Dialect::GeminiGenerateContent => field("status"),
            _ => field("code"),
        };
        let is_error = |status: &u16| matches!(status, 400..=599);
        let status = status.filter(is_error).or_else(|| {
            // GenerateContent repeats its HTTP status inside the error.
            ["code", "status_code", "status"]
                .iter()
                .filter_map(|name| u16::try_from(object?.get(*name)?.as_u64()?).ok())
                .find(is_error)
        });
        let message = responses_error_message(value)
            .or_else(|| value.get("error").and_then(Value::as_str).map(str::trim))
            .filter(|message| !message.is_empty())
            .map(|message| bounded(message, MAX_MESSAGE_BYTES).to_owned());
        let owned = |text: Option<&str>| text.map(str::to_owned);
        Self {
            kind: classify(
                upstream,
                status,
                [code, error_type],
                message.as_deref(),
                value,
            ),
            status,
            code: owned(code),
            error_type: owned(error_type).filter(|_| is_openai(upstream)),
            message,
            param: owned(field("param")).filter(|_| is_openai(upstream)),
        }
    }

    /// The error body in the client's format. Send it with
    /// [`Self::http_status`]. Empty for a format that takes no part in
    /// conversion, because this crate does not know its errors.
    #[must_use]
    pub fn to_body(&self, client: Dialect) -> Bytes {
        // The names of an envelope belong to its status, except for a cause
        // that clients are known to look for.
        let kind = match (self.status, self.kind) {
            (Some(500..), FailureKind::Timeout | FailureKind::Overloaded)
            | (_, FailureKind::Billing)
            | (None, _) => self.kind,
            (Some(status), _) => FailureKind::from_status(status),
        };
        let status = self.http_status();
        let message = self.message.clone().unwrap_or_else(|| match self.status {
            Some(status) => {
                format!("The upstream returned HTTP {status} without an error message.")
            }
            None => "The upstream reported a failure without a message.".to_owned(),
        });
        let body = match client {
            Dialect::OpenAiChatCompletions | Dialect::OpenAiResponses => {
                let own_type = self.error_type.as_deref();
                json!({"error": {
                    "message": message,
                    "type": own_type.unwrap_or(kind.openai_type()),
                    "param": self.param,
                    "code": self.code,
                }})
            }
            Dialect::AnthropicMessages => json!({
                "type": "error",
                "error": {"type": kind.anthropic_type(), "message": message},
            }),
            Dialect::GeminiGenerateContent => json!({"error": {
                "code": status,
                "message": message,
                "status": kind.google_status(),
            }}),
            _ => return Bytes::new(),
        };
        Bytes::from(body.to_string())
    }
}

fn is_openai(dialect: Dialect) -> bool {
    matches!(
        dialect,
        Dialect::OpenAiChatCompletions | Dialect::OpenAiResponses
    )
}

fn classify(
    upstream: Dialect,
    status: Option<u16>,
    names: [Option<&str>; 2],
    message: Option<&str>,
    value: &Value,
) -> FailureKind {
    let mut kinds = names
        .into_iter()
        .flatten()
        .filter_map(FailureKind::from_code);
    if let Some(kind) = kinds.clone().find(|kind| kind.is_specific()) {
        return kind;
    }
    if upstream == Dialect::GeminiGenerateContent
        && message.is_some_and(is_gemini_signature_refusal)
    {
        return FailureKind::UnusableReplay;
    }
    // Capacity errors share their statuses with other causes.
    if matches!(status, None | Some(429 | 500..))
        && classify_openai_transient_capacity(value).is_some()
    {
        return FailureKind::Overloaded;
    }
    match status {
        Some(500..) if kinds.clone().any(|kind| kind == FailureKind::Timeout) => {
            FailureKind::Timeout
        }
        Some(500..) if kinds.any(|kind| kind == FailureKind::Overloaded) => FailureKind::Overloaded,
        Some(status) => FailureKind::from_status(status),
        None => kinds
            .find(|kind| *kind != FailureKind::Internal)
            .unwrap_or_else(|| {
                if is_statusless_request_error(value) {
                    FailureKind::InvalidRequest
                } else {
                    FailureKind::Internal
                }
            }),
    }
}

/// GenerateContent has no code for this case.
fn is_gemini_signature_refusal(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    message.contains("invalid thought signature") || message.contains("corrupted thought signature")
}

fn bounded(text: &str, max_bytes: usize) -> &str {
    &text[..text.floor_char_boundary(max_bytes)]
}

/// How a native event or whole reply says that the reply ended.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Terminal {
    /// The model finished, called tools or paused its turn.
    Completed,
    /// The reply is valid but shorter than the model intended.
    Incomplete {
        /// The provider's own reason, up to 128 bytes.
        reason: String,
        /// A content policy ended the reply. Otherwise a token limit did, or
        /// a cause that only the provider knows.
        filtered: bool,
    },
    Failed(Failure),
}

impl Terminal {
    /// Read one event of a stream or one whole reply in the upstream's own
    /// format. `None` means that this value does not end the reply.
    ///
    /// The result states why a reply ends, not that all of it arrived. A
    /// Messages stream still sends `message_stop`, Chat can send usage and
    /// `[DONE]`, and GenerateContent can send more counts. With several
    /// choices or candidates in one value, a failure wins over an incomplete
    /// one, and that wins over a completed one. To track the completion of
    /// several candidates, use
    /// [`ResponseCompletion`](crate::dialects::gemini::ResponseCompletion).
    ///
    /// ```
    /// use koaiu_dialect::{Dialect, terminal::Terminal};
    /// use serde_json::json;
    ///
    /// let event = json!({"type":"message_delta","delta":{"stop_reason":"max_tokens"}});
    /// let end = Terminal::read(Dialect::AnthropicMessages, &event);
    /// assert!(matches!(end, Some(Terminal::Incomplete { filtered: false, .. })));
    ///
    /// let event = json!({"type":"content_block_stop","index":0});
    /// assert_eq!(Terminal::read(Dialect::AnthropicMessages, &event), None);
    /// ```
    #[must_use]
    pub fn read(upstream: Dialect, value: &Value) -> Option<Self> {
        if reports_failure(upstream, None, value) {
            return Some(Self::Failed(Failure::reported(upstream, value)));
        }
        let text = |value: &Value| value.as_str().map(str::to_owned);
        match upstream {
            Dialect::AnthropicMessages => {
                let reason = value
                    .pointer("/delta/stop_reason")
                    .or_else(|| value.get("stop_reason"))
                    .and_then(text)
                    .filter(|reason| !reason.is_empty())?;
                let stop = match reason.as_str() {
                    "refusal" => IrStopReason::ContentFilter,
                    "max_tokens"
                    | "model_context_window_exceeded"
                    | "schema_enforcement_failed" => IrStopReason::MaxTokens,
                    _ => IrStopReason::EndTurn,
                };
                Some(Self::stopped(stop, &reason))
            }
            Dialect::OpenAiResponses => {
                let response = value.get("response").unwrap_or(value);
                let status = response.get("status").and_then(Value::as_str);
                let kind = value.get("type").and_then(Value::as_str);
                match (kind, status) {
                    (Some("response.incomplete"), _) | (_, Some("incomplete")) => {
                        let reason = response.pointer("/incomplete_details/reason");
                        let reason = reason.and_then(Value::as_str).unwrap_or("unknown");
                        let stop = if reason == "content_filter" {
                            IrStopReason::ContentFilter
                        } else {
                            IrStopReason::MaxTokens
                        };
                        Some(Self::stopped(stop, reason))
                    }
                    (Some("response.completed" | "response.done"), _) => Some(Self::Completed),
                    // An output item has a status of its own.
                    (None, Some("completed")) => Some(Self::Completed),
                    _ => None,
                }
            }
            Dialect::OpenAiChatCompletions => {
                Self::worst(value.get("choices"), "finish_reason", |reason| {
                    Some(chat::finish_reason(reason))
                })
            }
            Dialect::GeminiGenerateContent => {
                let value = value.get("response").unwrap_or(value);
                let block = value.pointer("/promptFeedback/blockReason");
                let block = block.and_then(Value::as_str);
                if let Some(reason) = block.filter(|reason| gemini::is_prompt_block_reason(reason))
                {
                    return Some(Self::stopped(IrStopReason::ContentFilter, reason));
                }
                Self::worst(value.get("candidates"), "finishReason", |reason| {
                    let status = gemini_finish_reason_to_status(reason);
                    gemini::is_finish_reason(reason).then_some(match status {
                        (_, Some("content_filter")) => IrStopReason::ContentFilter,
                        ("incomplete", _) => IrStopReason::MaxTokens,
                        _ => IrStopReason::EndTurn,
                    })
                })
            }
            _ => None,
        }
    }

    fn stopped(stop: IrStopReason, reason: &str) -> Self {
        if !stop.stops_early() {
            return Self::Completed;
        }
        Self::Incomplete {
            reason: bounded(reason, MAX_NAME_BYTES).to_owned(),
            filtered: stop == IrStopReason::ContentFilter,
        }
    }

    fn worst(
        entries: Option<&Value>,
        field: &str,
        stop: impl Fn(&str) -> Option<IrStopReason>,
    ) -> Option<Self> {
        let entries = entries.and_then(Value::as_array)?;
        let reasons = entries
            .iter()
            .filter_map(|entry| entry.get(field)?.as_str());
        let ends = reasons
            .filter(|reason| !reason.is_empty())
            .filter_map(|reason| Some(Self::stopped(stop(reason)?, reason)));
        ends.max_by_key(|end| *end != Self::Completed)
    }
}

/// Recognize the failures that the matching stream decoder also reports.
/// `name` is the SSE event name, which can replace the type in the data.
pub(crate) fn reports_failure(upstream: Dialect, name: Option<&str>, data: &Value) -> bool {
    match upstream {
        Dialect::AnthropicMessages => name == Some("error") || data["type"] == "error",
        Dialect::OpenAiResponses => classify_responses_terminal(data)
            .is_some_and(|end| end.kind != ResponsesTerminalKind::Incomplete),
        Dialect::OpenAiChatCompletions => chat::reports_failure(data),
        Dialect::GeminiGenerateContent => gemini::reports_failure(data),
        _ => false,
    }
}
