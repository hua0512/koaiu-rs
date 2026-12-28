//! Google Gemini `thinkingConfig` compatibility and fixed-effort mapping.

use serde::Deserialize;
use serde_json::Value;

use super::ThinkingConfig;

/// Scalar projection avoids allocating conversation history to recover compatibility intent.
#[derive(Default, Deserialize)]
pub(crate) struct GeminiThinkingRequest {
    #[serde(default)]
    pub model: String,
    pub reasoning: Option<GeminiReasoningEffort>,
    pub reasoning_effort: Option<String>,
    pub output_config: Option<GeminiReasoningEffort>,
    pub thinking: Option<GeminiThinkingIntent>,
}

#[derive(Deserialize)]
pub(crate) struct GeminiReasoningEffort {
    pub effort: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct GeminiThinkingIntent {
    #[serde(rename = "type")]
    kind: Option<String>,
    budget_tokens: Option<i64>,
    effort: Option<String>,
}

impl ThinkingConfig {
    /// Fixed effort proven by this wire `thinkingConfig`; dynamic budgets stay unspecified.
    #[must_use]
    fn fixed_effort(&self) -> Option<koaiu_protocol::ReasoningEffort> {
        fixed_thinking_effort(
            self.thinking_level.as_deref(),
            self.thinking_budget.map(i64::from),
        )
    }
}

/// Return the fixed effort encoded for the selected generateContent model.
/// Dynamic or unspecified effort produces None.
/// Deserializing the scalar projection from a borrowed value skips conversation history.
pub fn compatibility_thinking_effort(
    model: &str,
    request: &Value,
) -> crate::Result<Option<koaiu_protocol::ReasoningEffort>> {
    let mut source = GeminiThinkingRequest::deserialize(request)
        .map_err(|_| crate::DialectError::InvalidJson("request"))?;
    source.model = model.to_owned();
    Ok(thinking_config_for_request(&source)?.and_then(|config| config.fixed_effort()))
}

/// Map an explicit compatibility effort to the fixed effort encoded for Gemini
/// without allocating intermediate JSON.
pub fn mapped_thinking_effort(
    model: &str,
    effort: koaiu_protocol::ReasoningEffort,
) -> crate::Result<Option<koaiu_protocol::ReasoningEffort>> {
    Ok(
        thinking_config_from_intent(model, Some(effort.as_str()), None, false, false)?
            .and_then(|config| config.fixed_effort()),
    )
}

/// Fixed effort proven by Gemini wire fields; dynamic budgets leave effort unspecified.
#[must_use]
pub fn fixed_thinking_effort(
    level: Option<&str>,
    budget: Option<i64>,
) -> Option<koaiu_protocol::ReasoningEffort> {
    use koaiu_protocol::ReasoningEffort;
    if let Some(level) = level {
        return ReasoningEffort::from_request_str(level);
    }
    budget
        .and_then(koaiu_models::google::thinking_budget_effort)
        .and_then(ReasoningEffort::from_request_str)
}

/// Translate compatibility reasoning only for pinned generateContent contracts.
/// Model IDs that encode their own depth require no separate configuration.
pub(crate) fn thinking_config_for_request(
    source: &GeminiThinkingRequest,
) -> crate::Result<Option<ThinkingConfig>> {
    let thinking = source.thinking.as_ref();
    let thinking_type = thinking.and_then(|value| value.kind.as_deref());
    let effort = if thinking_type == Some("disabled") {
        Some("none")
    } else {
        source
            .reasoning
            .as_ref()
            .and_then(|value| value.effort.as_deref())
            .or(source.reasoning_effort.as_deref())
            .or_else(|| {
                source
                    .output_config
                    .as_ref()
                    .and_then(|value| value.effort.as_deref())
            })
            .or_else(|| thinking.and_then(|value| value.effort.as_deref()))
    };
    let budget = thinking
        .filter(|_| thinking_type == Some("enabled"))
        .and_then(|value| value.budget_tokens);
    let adaptive = thinking_type == Some("adaptive");
    let enabled = thinking_type == Some("enabled");
    thinking_config_from_intent(&source.model, effort, budget, adaptive, enabled)
}

/// Resolve typed thinking intent against the pinned generateContent contract for `model`.
pub(crate) fn thinking_config_from_intent(
    model: &str,
    effort: Option<&str>,
    budget: Option<i64>,
    adaptive: bool,
    enabled: bool,
) -> crate::Result<Option<ThinkingConfig>> {
    let model = koaiu_models::google::strip_models_prefix(model);
    if budget.is_some_and(|budget| budget < 0) {
        return Err(crate::DialectError::UnexpectedShape(
            "thinking budget must be nonnegative",
        ));
    }
    if effort.is_none() && budget.is_none() && !adaptive && !enabled {
        return Ok(None);
    }
    let invalid = || {
        crate::DialectError::UnexpectedShape(
            "model does not support the requested thinking configuration",
        )
    };
    if koaiu_models::google::parse_antigravity_gemini_model(model)
        .ok()
        .flatten()
        .is_some_and(|spec| spec.is_tier_encoded() && spec.resolve_target(None, false).is_ok())
    {
        return Ok(Some(ThinkingConfig {
            include_thoughts: !effort.is_some_and(|effort| effort.eq_ignore_ascii_case("none")),
            ..ThinkingConfig::default()
        }));
    }
    let mode = koaiu_models::google::thinking_mode(model).ok_or_else(invalid)?;
    let resolved = mode.resolve(effort, budget).ok_or_else(invalid)?;
    let thinking_budget = resolved
        .thinking_budget
        .map(|budget| i32::try_from(budget).map_err(|_| invalid()))
        .transpose()?;
    Ok(Some(ThinkingConfig {
        include_thoughts: resolved.include_thoughts,
        thinking_budget,
        thinking_level: resolved.thinking_level.map(str::to_owned),
    }))
}
