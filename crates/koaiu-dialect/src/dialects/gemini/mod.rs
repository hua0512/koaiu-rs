//! Google Gemini GenerateContent wire types, thinking helpers, grounding
//! citations, and IR codec/stream.

pub(crate) mod codec;
pub(crate) mod grounding;
mod partial_call;
pub(crate) mod stream;
mod thinking;
mod types;

pub(crate) use partial_call::{PartialFunctionCall, incomplete_partial_call_error};
pub(crate) use thinking::thinking_config_from_intent;
pub use thinking::{compatibility_thinking_effort, fixed_thinking_effort, mapped_thinking_effort};
pub(crate) use types::{
    Candidate, Content, FileData, FunctionCall, FunctionCallingConfig, FunctionDeclaration,
    FunctionResponse, GenerationConfig, GoogleSearch, InlineData, Part, Request, Response,
    ThinkingConfig, TokenDetail, ToolConfig, ToolDeclaration, UsageMetadata, is_finish_reason,
    is_prompt_block_reason, missing_terminal_error, response_has_terminal,
    validate_streaming_translated_part, validate_translated_candidates, validate_translated_part,
};
pub use types::{
    ResponseCompletion, SKIP_THOUGHT_SIGNATURE, UsageCounters, UsageEvidence,
    exceptional_finish_reason, usage_gemini_to_responses, usage_metadata,
};

/// Whether a response or stream frame reports an unsuccessful end.
pub(crate) fn reports_failure(value: &serde_json::Value) -> bool {
    let value = value.get("response").unwrap_or(value);
    value.get("error").is_some_and(|error| !error.is_null())
        || value
            .get("candidates")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|candidate| candidate.get("finishReason")?.as_str())
            .any(|reason| codec::gemini_finish_reason_to_status(reason).0 == "failed")
}

/// Return the first Gemini control requiring native execution.
pub(crate) fn native_control(
    cache: Option<&serde_json::Value>,
    has_safety_settings: bool,
    mode: Option<&str>,
) -> Option<(&'static str, crate::diagnostics::ConversionCode)> {
    use crate::diagnostics::ConversionCode;
    if cache.is_some_and(|v| !v.is_null()) {
        Some(("/cachedContent", ConversionCode::UnresolvedHistory))
    } else if has_safety_settings {
        Some(("/safetySettings", ConversionCode::UnsupportedControl))
    } else if mode.is_some_and(|mode| mode.trim().eq_ignore_ascii_case("VALIDATED")) {
        Some((
            "/toolConfig/functionCallingConfig/mode",
            ConversionCode::UnsupportedToolSelection,
        ))
    } else {
        None
    }
}

/// Generates a process-unique fallback response ID when a Gemini upstream omits
/// `responseId`. This keeps unrelated replies distinct.
pub(crate) fn next_fallback_response_id() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher as _, Hasher as _};
    use std::sync::LazyLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    static PROCESS_SEED: LazyLock<u64> = LazyLock::new(|| {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.finish()
    });
    static NEXT_SEQ: AtomicU64 = AtomicU64::new(1);

    let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("resp_gemini_{:016x}_{seq:x}", *PROCESS_SEED)
}
