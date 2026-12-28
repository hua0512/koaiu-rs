//! Zhipu GLM model identification and reasoning-effort normalization.

use crate::{Capabilities, EffortFit, EffortLevels, ingress::final_model_segment};

/// Whether the final model segment addresses a Zhipu GLM model (`glm-*`).
#[must_use]
pub fn is_glm_model(model: &str) -> bool {
    final_model_segment(model)
        .and_then(|segment| segment.get(..4))
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("glm-"))
}

/// Whether the final model segment addresses a Zhipu three-tier forced-thinking
/// model (`glm-5.3`, `glm-5.3-*`, `glm-5.4`, `glm-5.4-*`) that supports native
/// `low` / `high` / `max` reasoning effort.
#[must_use]
pub fn is_three_tier_forced_thinking(model: &str) -> bool {
    final_model_segment(model).is_some_and(|segment| {
        segment.eq_ignore_ascii_case("glm-5.3")
            || segment.eq_ignore_ascii_case("glm-5.4")
            || segment.get(..8).is_some_and(|prefix| {
                prefix.eq_ignore_ascii_case("glm-5.3-") || prefix.eq_ignore_ascii_case("glm-5.4-")
            })
    })
}

/// Whether the final model segment addresses a GLM-5.3-Flash variant
/// (`glm-5.3-flash`, `glm-5.3-flashx`, etc.).
#[must_use]
pub fn is_glm53_flash(model: &str) -> bool {
    final_model_segment(model)
        .and_then(|segment| segment.get(..13))
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("glm-5.3-flash"))
}

/// Three-tier models that Zhipu itself offers. Others have fine-tunes with
/// names like `glm-5.3-abliterated`.
const THREE_TIER_MODELS: &[&str] = &[
    "glm-5.3",
    "glm-5.3-flash",
    "glm-5.3-flashx",
    "glm-5.3-flashx-legal",
    "glm-5.4",
];

fn is_published_three_tier(model: &str) -> bool {
    final_model_segment(model).is_some_and(|segment| {
        THREE_TIER_MODELS
            .iter()
            .any(|known| known.eq_ignore_ascii_case(segment))
    })
}

pub(crate) fn facts(model: &str) -> Option<Capabilities> {
    is_published_three_tier(model).then(|| Capabilities {
        reasoning_efforts: Some(EffortLevels::known(&["low", "high", "max"])),
        ..Capabilities::default()
    })
}

/// All levels are known only for the published three-tier models. The others
/// share the substitutions of their family.
pub(crate) fn effort(model: &str, label: &str) -> Option<EffortFit> {
    if !is_glm_model(model) {
        return None;
    }
    let three_tier = is_three_tier_forced_thinking(model);
    let listed = is_published_three_tier(model);
    let level = match label {
        "disabled" | "off" | "none" | "minimal" | "low" if three_tier => "low",
        "low" | "medium" | "high" => "high",
        "ultra" if three_tier => "max",
        "xhigh" | "max" | "ultracode" => "max",
        _ if listed => return Some(EffortFit::Unsupported),
        _ => return Some(EffortFit::Unknown),
    };
    Some(EffortFit::from_rule(label, level, listed))
}
