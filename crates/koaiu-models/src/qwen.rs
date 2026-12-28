//! Published facts about Qwen models at Alibaba Model Studio.
//!
//! The levels are about its Chat Completions endpoint:
//! <https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions/>.
//! They say nothing about its other endpoints. The limits come from the pages
//! of the models:
//!
//! - <https://www.alibabacloud.com/help/en/model-studio/qwen4-max>
//! - <https://www.alibabacloud.com/help/en/model-studio/qwen3-8-max>
//! - <https://www.alibabacloud.com/help/en/model-studio/qwen3-8-flash>

use crate::{Capabilities, EffortFit, EffortLevels};

/// What Alibaba documents about the levels of a model in Chat Completions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct QwenChatProfile {
    pub canonical_model: &'static str,
    /// The levels that differ from each other. Chat Completions also takes the
    /// other usual names and replaces them. `none` turns thinking off.
    pub effort_levels: &'static [&'static str],
    /// The level of a request that names none.
    pub default_effort: &'static str,
}

const fn qwen4(canonical_model: &'static str) -> QwenChatProfile {
    QwenChatProfile {
        canonical_model,
        effort_levels: &["none", "low", "high", "xhigh"],
        default_effort: "high",
    }
}

const fn qwen3(canonical_model: &'static str) -> QwenChatProfile {
    QwenChatProfile {
        canonical_model,
        effort_levels: &["none", "low", "medium", "xhigh"],
        default_effort: "xhigh",
    }
}

const QWEN_CATALOG: &[QwenChatProfile] = &[
    qwen4("qwen4-max"),
    qwen4("qwen4-35b-a3b"),
    qwen3("qwen3.8-max"),
    qwen3("qwen3.8-max-0902"),
    qwen3("qwen3.8-flash"),
    // The table of levels has `none` for this model too, but
    // https://www.alibabacloud.com/help/en/model-studio/deep-thinking says that
    // it always thinks. So nothing is claimed about `none`.
    QwenChatProfile {
        effort_levels: &["low", "medium", "xhigh"],
        ..qwen3("qwen3.8-2.4t-a95b")
    },
    qwen3("qwen3.8-27b"),
    qwen3("qwen3.6-flash"),
];

/// The profile of a documented model ID. Only case is ignored.
#[must_use]
pub fn chat_profile(model: &str) -> Option<QwenChatProfile> {
    QWEN_CATALOG
        .iter()
        .copied()
        .find(|profile| profile.canonical_model.eq_ignore_ascii_case(model.trim()))
}

/// The token limits with thinking on or off. `None` if Alibaba's page of the
/// model is not covered here.
///
/// [`ResolvedModel`](crate::ResolvedModel) does not know the mode, so it has the
/// smaller value of each. If you know the mode, state it:
///
/// ```
/// use koaiu_models::{ModelQuery, qwen};
///
/// let model = ModelQuery { provider: "alibaba", id: "qwen4-max" }.resolve();
/// assert_eq!(model.max_output_tokens().unwrap().value, 131_072);
/// let thinking = model.with_local(qwen::limits("qwen4-max", true).unwrap());
/// assert_eq!(thinking.max_output_tokens().unwrap().value, 262_144);
/// assert_eq!(thinking.prompt_limit().unwrap().value, 983_616);
/// ```
#[must_use]
pub fn limits(model: &str, thinking: bool) -> Option<Capabilities> {
    let model = model.trim();
    let is = |id: &str| id.eq_ignore_ascii_case(model);
    let output = if is("qwen4-max") && thinking {
        262_144
    } else if ["qwen4-max", "qwen3.8-max", "qwen3.8-flash"]
        .into_iter()
        .any(is)
    {
        131_072
    } else {
        return None;
    };
    let input = if thinking { 983_616 } else { 991_808 };
    Some(Capabilities::limits(
        Some(1_000_000),
        Some(input),
        Some(output),
    ))
}

pub(crate) fn facts(model: &str) -> Option<Capabilities> {
    let profile = chat_profile(model)?;
    let [on, off] = [true, false].map(|thinking| limits(model, thinking).unwrap_or_default());
    Some(Capabilities {
        max_input_tokens: on.max_input_tokens.min(off.max_input_tokens),
        max_output_tokens: on.max_output_tokens.min(off.max_output_tokens),
        reasoning: Some(true),
        reasoning_efforts: Some(EffortLevels::known(profile.effort_levels)),
        ..on
    })
}

pub(crate) fn effort(model: &str, label: &str) -> Option<EffortFit> {
    let profile = chat_profile(model)?;
    if profile.effort_levels.contains(&label) {
        return Some(EffortFit::from_levels(label, profile.effort_levels));
    }
    // The nearest level, as the endpoint itself replaces it.
    Some(match label {
        "none" => EffortFit::Unknown,
        "minimal" => EffortFit::Substituted("low"),
        "medium" => EffortFit::Substituted("high"),
        "high" | "max" => EffortFit::Substituted("xhigh"),
        _ => EffortFit::Unsupported,
    })
}
