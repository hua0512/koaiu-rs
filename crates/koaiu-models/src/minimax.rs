//! Published profiles of MiniMax models.
//!
//! They are about the MiniMax API itself:
//!
//! - <https://platform.minimax.io/docs/guides/text-generation>
//! - <https://platform.minimax.io/docs/api-reference/text-openai-api>

use crate::{Capabilities, EffortFit, EffortLevels};

/// What MiniMax documents about a model of its API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MiniMaxModelProfile {
    pub canonical_model: &'static str,
    pub context_window: u64,
    /// Whether a request can turn thinking on and off. This is a setting of its
    /// own and not a level.
    pub thinking_toggle: bool,
    /// Empty if the model takes no level.
    pub effort_levels: &'static [&'static str],
    /// The level of a request that names none.
    pub default_effort: Option<&'static str>,
}

/// These models always think, and `none` is not a valid level.
const fn thinking(canonical_model: &'static str) -> MiniMaxModelProfile {
    MiniMaxModelProfile {
        canonical_model,
        context_window: 1_000_000,
        thinking_toggle: false,
        effort_levels: &["low", "medium", "high", "xhigh", "max"],
        default_effort: Some("max"),
    }
}

const MINIMAX_CATALOG: &[MiniMaxModelProfile] = &[
    thinking("MiniMax-M4"),
    thinking("MiniMax-M4-Highspeed"),
    thinking("MiniMax-M3.1-Flash"),
    // Chat Completions ignores a level.
    MiniMaxModelProfile {
        canonical_model: "MiniMax-M3",
        context_window: 1_000_000,
        thinking_toggle: true,
        effort_levels: &[],
        default_effort: None,
    },
];

/// The profile of a documented model ID. Only case is ignored.
#[must_use]
pub fn profile(model: &str) -> Option<MiniMaxModelProfile> {
    MINIMAX_CATALOG
        .iter()
        .copied()
        .find(|profile| profile.canonical_model.eq_ignore_ascii_case(model.trim()))
}

pub(crate) fn facts(model: &str) -> Option<Capabilities> {
    let profile = profile(model)?;
    Some(Capabilities {
        reasoning: Some(true),
        reasoning_efforts: Some(EffortLevels::known(profile.effort_levels)),
        ..Capabilities::limits(Some(profile.context_window), None, None)
    })
}

pub(crate) fn effort(model: &str, label: &str) -> Option<EffortFit> {
    Some(EffortFit::from_levels(label, profile(model)?.effort_levels))
}
