//! Anthropic Messages wire constraints and thinking-block compatibility.

pub(crate) const ANSWER_RESERVE: u64 = 1024;

/// Fit a manual budget beneath the caller's ceiling and leave room for a
/// visible answer. Return None when the minimum budget would consume that room.
#[must_use]
pub fn manual_thinking_budget(requested: u64, max_tokens: u64) -> Option<u64> {
    const MIN_BUDGET: u64 = 1024;
    let available = max_tokens.saturating_sub(ANSWER_RESERVE);
    if available < MIN_BUDGET {
        return None;
    }
    Some(requested.clamp(MIN_BUDGET, available))
}

/// Upstream contract for historical Anthropic `thinking` blocks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ThinkingProtocol {
    /// Unknown protocol family. Preserve caller thinking blocks.
    Unknown,
    /// Anthropic official semantics: unsigned or mutated historical thinking
    /// blocks can produce signature errors, so repair filters may run.
    AnthropicStrict,
    /// Third-party compatible semantics: historical thinking blocks must be
    /// sent back unchanged, so repair filters must not mutate them.
    PassbackRequired,
}

/// Top-level `thinking.type` rewrite required by an upstream protocol family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThinkingTypeNormalization {
    /// Rewrite `thinking.type: "enabled"` to `"adaptive"`.
    EnabledToAdaptive,
}

/// A selected Claude model rejects an explicitly supplied request option.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct ClaudeModelContractError(&'static str);

/// Remove sampling controls the selected Claude model rejects.
///
/// - Claude 5.5/5.2 profiles accept `temperature` 1 or `top_p` 0.99 (never
///   both) and no `top_k`.
/// - Earlier Claude models (3.7 / 4 / 4.5 / 4.6) reject `top_k`,
///   `temperature != 1.0`, and `top_p` outside `0.95..=1.0` whenever
///   `thinking` (`enabled` / `adaptive`) is active; Claude 4.x models also
///   reject specifying both `temperature` and `top_p` together.
///
/// Returns whether the body changed.
#[must_use]
pub fn repair_claude_sampling(model: &str, request: &mut serde_json::Value) -> bool {
    let Some(object) = request.as_object_mut() else {
        return false;
    };
    let resolved = koaiu_models::anthropic::resolve_alias(model);
    if let Some(profile) = koaiu_models::anthropic::profile(resolved) {
        let mut changed = false;
        // Strip explicit JSON null option fields that SDKs/bridges serialize for
        // omitted controls so downstream validation and upstream decoders treat
        // them identically to omission.
        if object
            .get("thinking")
            .is_some_and(serde_json::Value::is_null)
        {
            object.remove("thinking");
            changed = true;
        } else if let Some(thinking) = object
            .get_mut("thinking")
            .and_then(serde_json::Value::as_object_mut)
        {
            if thinking
                .get("budget_tokens")
                .is_some_and(serde_json::Value::is_null)
            {
                thinking.remove("budget_tokens");
                changed = true;
            }
            if matches!(
                thinking.get("type").and_then(serde_json::Value::as_str),
                Some("disabled" | "between_tools")
            ) {
                let before = thinking.len();
                thinking.retain(|key, value| key == "type" || !value.is_null());
                changed |= thinking.len() != before;
            }
        }
        if object
            .get("output_config")
            .is_some_and(serde_json::Value::is_null)
        {
            object.remove("output_config");
            changed = true;
        } else if let Some(output_config) = object
            .get_mut("output_config")
            .and_then(serde_json::Value::as_object_mut)
            && output_config
                .get("effort")
                .is_some_and(serde_json::Value::is_null)
        {
            output_config.remove("effort");
            changed = true;
        }
        if profile.sampling == koaiu_models::anthropic::ClaudeSamplingContract::NoSamplingControls {
            changed |= object.remove("top_k").is_some();
            changed |= object.remove("temperature").is_some();
            changed |= object.remove("top_p").is_some();
            return changed;
        }
        changed |= object.remove("top_k").is_some();
        if object
            .get("temperature")
            .is_some_and(|value| value.as_f64() != Some(1.0))
        {
            object.remove("temperature");
            changed = true;
        }
        if object
            .get("top_p")
            .is_some_and(|value| value.as_f64() != Some(0.99))
        {
            object.remove("top_p");
            changed = true;
        }
        if object.contains_key("temperature") && object.contains_key("top_p") {
            // When both are present, retain the documented top_p default.
            object.remove("temperature");
            changed = true;
        }
        return changed;
    }

    if !is_claude_family_model(resolved) {
        return false;
    }
    let thinking_active = object
        .get("thinking")
        .and_then(|value| value.get("type"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|kind| matches!(kind, "enabled" | "adaptive"));
    let mut changed = false;
    if thinking_active {
        changed |= object.remove("top_k").is_some();
        if object
            .get("temperature")
            .is_some_and(|value| value.as_f64() != Some(1.0))
        {
            object.remove("temperature");
            changed = true;
        }
        if object
            .get("top_p")
            .is_some_and(|value| value.as_f64().is_none_or(|p| !(0.95..=1.0).contains(&p)))
        {
            object.remove("top_p");
            changed = true;
        }
    }
    if is_claude4_family_model(model)
        && object.contains_key("temperature")
        && object.contains_key("top_p")
    {
        if thinking_active {
            object.remove("temperature");
        } else {
            object.remove("top_p");
        }
        changed = true;
    }
    changed
}

fn is_claude_family_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    let tail = lower.rsplit('/').next().unwrap_or(lower.as_str());
    tail.starts_with("claude-") || lower.contains("anthropic.claude-")
}

fn is_claude4_family_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    let tail = lower
        .split_once("anthropic.")
        .map_or(lower.as_str(), |(_, rest)| rest);
    tail.starts_with("claude-sonnet-4")
        || tail.starts_with("claude-opus-4")
        || tail.starts_with("claude-haiku-4")
        || tail.starts_with("claude-4-")
}

/// Validate provided Claude model options without changing signed history.
///
/// The selected model is authoritative even when Bedrock removes `body.model`.
/// Count Tokens can omit generation fields; only supplied fields are checked.
pub fn validate_claude_model_request(
    model: &str,
    request: &serde_json::Value,
) -> Result<(), ClaudeModelContractError> {
    let error = ClaudeModelContractError;
    let resolved_alias = koaiu_models::anthropic::resolve_alias(model);
    let is_claude = koaiu_models::anthropic::profile(resolved_alias).is_some()
        || koaiu_models::anthropic::canonical_model(resolved_alias).is_some()
        || is_claude_family_model(resolved_alias);
    if is_claude
        && request
            .get("speed")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|speed| speed.trim().eq_ignore_ascii_case("fast"))
    {
        return Err(error(
            "Anthropic Fast mode requires a separate funded speed tariff",
        ));
    }
    let Some(profile) = koaiu_models::anthropic::profile(resolved_alias) else {
        return Ok(());
    };
    if profile.enforces_fast_mode_and_output_cap
        && request
            .get("max_tokens")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|output| output > profile.max_output_tokens)
    {
        return Err(error(
            "max_tokens exceeds the selected Claude model's 128000-token output limit",
        ));
    }
    let temperature = request.get("temperature").filter(|value| !value.is_null());
    let top_p = request.get("top_p").filter(|value| !value.is_null());
    let top_k = request.get("top_k").filter(|value| !value.is_null());
    match profile.sampling {
        koaiu_models::anthropic::ClaudeSamplingContract::NoSamplingControls => {
            if temperature.is_some() || top_p.is_some() || top_k.is_some() {
                return Err(error(
                    "this Claude model does not support temperature, top_p, or top_k",
                ));
            }
        }
        koaiu_models::anthropic::ClaudeSamplingContract::FixedTemperatureOrTopP => {
            if temperature.is_some() && top_p.is_some() {
                return Err(error(
                    "this Claude model accepts either temperature or top_p, not both",
                ));
            }
            if temperature.is_some_and(|value| value.as_f64() != Some(1.0)) {
                return Err(error("this Claude model temperature must be omitted or 1"));
            }
            if top_p.is_some_and(|value| value.as_f64() != Some(0.99)) {
                return Err(error("this Claude model top_p must be omitted or 0.99"));
            }
            if top_k.is_some() {
                return Err(error("this Claude model does not support top_k"));
            }
        }
    }
    let effort = request
        .get("output_config")
        .and_then(|value| value.get("effort"))
        .filter(|value| !value.is_null());
    if effort.is_some_and(|value| {
        value
            .as_str()
            .is_none_or(|effort| !profile.effort_levels.contains(&effort))
    }) {
        return Err(error(
            "this Claude model effort must be low, medium, high, xhigh, or max",
        ));
    }
    let effort = effort
        .and_then(serde_json::Value::as_str)
        .unwrap_or(profile.default_effort);
    if let Some(thinking) = request.get("thinking").filter(|value| !value.is_null()) {
        let kind = thinking.get("type").and_then(serde_json::Value::as_str);
        match (kind, profile.thinking_off_mode) {
            (Some("adaptive"), _) => {
                if thinking
                    .get("budget_tokens")
                    .is_some_and(|value| !value.is_null())
                {
                    return Err(error(
                        "this Claude model uses adaptive thinking without budget_tokens",
                    ));
                }
            }
            (
                Some("disabled"),
                koaiu_models::anthropic::ClaudeThinkingOffMode::Disabled { cap_effort_to_high },
            ) => {
                if cap_effort_to_high && matches!(effort, "xhigh" | "max") {
                    return Err(error(
                        "this Claude model disabled thinking requires high effort or below",
                    ));
                }
                if thinking
                    .as_object()
                    .is_some_and(|object| object.iter().any(|(k, v)| k != "type" && !v.is_null()))
                {
                    return Err(error(
                        "this Claude model disabled thinking accepts only the type field",
                    ));
                }
            }
            (
                Some("between_tools"),
                koaiu_models::anthropic::ClaudeThinkingOffMode::BetweenTools,
            ) => {
                if matches!(effort, "xhigh" | "max") {
                    return Err(error(
                        "this Claude model between_tools requires high effort or below",
                    ));
                }
                if thinking
                    .as_object()
                    .is_some_and(|object| object.iter().any(|(k, v)| k != "type" && !v.is_null()))
                {
                    return Err(error(
                        "this Claude model between_tools accepts only the type field",
                    ));
                }
            }
            _ => {
                return Err(error(
                    "the selected Claude model does not support this thinking mode",
                ));
            }
        }
    }
    if !profile.supports_forced_tool_choice
        && request
            .get("tool_choice")
            .and_then(|value| value.get("type"))
            .and_then(serde_json::Value::as_str)
            .is_some_and(|kind| matches!(kind, "any" | "tool"))
    {
        return Err(error("this Claude model requires auto or none tool_choice"));
    }
    Ok(())
}

/// Classify historical thinking blocks for the target model ID, including
/// region-prefixed Anthropic IDs. Preserve historical blocks on an unknown model.
#[must_use]
pub fn resolve_thinking_protocol(model_id: &str) -> ThinkingProtocol {
    let model_id = koaiu_models::anthropic::profile(model_id)
        .map_or(model_id, |profile| profile.canonical_model);
    let id = koaiu_models::canonicalize_ingress_model(model_id)
        .unwrap_or(model_id)
        .to_ascii_lowercase();
    if id.is_empty() {
        return ThinkingProtocol::Unknown;
    }

    if is_passback_required_model(&id) {
        return ThinkingProtocol::PassbackRequired;
    }
    if is_anthropic_strict_model(&id) {
        return ThinkingProtocol::AnthropicStrict;
    }
    ThinkingProtocol::Unknown
}

/// Return the top-level `thinking.type` normalization for an upstream model.
///
/// MiniMax M-series Anthropic-compatible endpoints require `adaptive` or
/// `disabled`; clients using Anthropic semantics commonly send `enabled`.
#[must_use]
pub fn thinking_type_normalization(model_id: &str) -> Option<ThinkingTypeNormalization> {
    let id = model_id.trim().to_ascii_lowercase();
    if id.starts_with("minimax-m") {
        Some(ThinkingTypeNormalization::EnabledToAdaptive)
    } else {
        None
    }
}

/// Whether an already-parsed OpenAI-compatible body enables provider thinking.
#[must_use]
pub fn openai_value_has_thinking_enabled(value: &serde_json::Value) -> bool {
    value
        .get("thinking")
        .and_then(|thinking| thinking.get("type"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|kind| {
            matches!(
                kind.trim().to_ascii_lowercase().as_str(),
                "enabled" | "adaptive"
            )
        })
}

fn is_passback_required_model(id: &str) -> bool {
    koaiu_models::kimi::canonical_k3(id).is_some()
        || koaiu_models::deepseek::is_deepseek_model(id)
        || id.starts_with("kimi-")
        || id.starts_with("moonshot-")
        || koaiu_models::zhipu::is_glm_model(id)
        || id.starts_with("minimax-m")
        || is_qwen_thinking_model(id)
}

fn is_qwen_thinking_model(id: &str) -> bool {
    (id.starts_with("qwen-")
        || id.starts_with("qwen2-")
        || id.starts_with("qwen3-")
        || id.starts_with("qwen4-"))
        && id.contains("-thinking")
}

fn is_anthropic_strict_model(id: &str) -> bool {
    id.starts_with("claude-")
        || id.starts_with("opus-")
        || id.starts_with("sonnet-")
        || id.starts_with("haiku-")
        || id.starts_with("anthropic.claude-")
        || id.contains(".anthropic.claude-")
}
