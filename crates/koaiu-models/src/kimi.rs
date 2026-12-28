//! Kimi model identities and published profiles.
//!
//! The profiles are about the Kimi API itself:
//!
//! - <https://www.kimi.com/en/help/kimi-api/api-model-selection> for `kimi-k3`,
//!   `kimi-k3.1-pro` and `kimi-k3.1-pro-highspeed`
//! - <https://www.kimi.com/resources/kimi-k3-pricing> for the context window of
//!   `kimi-k3`
//! - <https://platform.kimi.com/docs/guide/kimi-k3-2-flash-quickstart> for
//!   `kimi-k3.2-flash`
//!
//! Kimi Code is another service with names such as `k3.2-flash` and with other
//! levels, see <https://www.kimi.com/en/help/kimi-code/models>. Alibaba offers
//! `kimi-k3.1-pro` and `kimi/kimi-k3.1-pro` with other levels too.

use crate::{Capabilities, EffortFit, EffortLevels, Modalities, ingress::final_model_segment};

/// Canonical Kimi K3 model identity.
pub const KIMI_K3_MODEL: &str = "kimi-k3";

/// What Kimi documents about a model of its API. These models always think.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct KimiModelProfile {
    pub canonical_model: &'static str,
    /// Only set if Kimi states the number of tokens. The others have "1M".
    pub context_window: Option<u64>,
    pub input_modalities: &'static [&'static str],
    pub effort_levels: &'static [&'static str],
    /// The level of a request that names none.
    pub default_effort: &'static str,
}

const fn model(
    canonical_model: &'static str,
    context_window: Option<u64>,
    effort_levels: &'static [&'static str],
) -> KimiModelProfile {
    KimiModelProfile {
        canonical_model,
        context_window,
        input_modalities: &["text", "image", "video"],
        effort_levels,
        default_effort: "max",
    }
}

const KIMI_CATALOG: &[KimiModelProfile] = &[
    model(KIMI_K3_MODEL, Some(1_048_576), &["low", "high", "max"]),
    model("kimi-k3.1-pro", None, &["low", "high", "max"]),
    model("kimi-k3.1-pro-highspeed", None, &["low", "high", "max"]),
    model(
        "kimi-k3.2-flash",
        None,
        &["low", "medium", "high", "xhigh", "max"],
    ),
];

/// The profile of a documented model ID. Only case is ignored.
#[must_use]
pub fn profile(model: &str) -> Option<KimiModelProfile> {
    KIMI_CATALOG
        .iter()
        .copied()
        .find(|profile| profile.canonical_model.eq_ignore_ascii_case(model.trim()))
}

/// Returns the canonical Kimi K3 identity for `kimi-k3` and the Kimi Code name
/// `k3`. Provider-qualified paths are matched by their final segment. Similar
/// names such as `kimi-k30` do not match, and neither does `k3-256k`, which has
/// a smaller context window. Use [`is_k3_model`] for the family.
#[must_use]
pub fn canonical_k3(model: &str) -> Option<&'static str> {
    is_segment(model, &[KIMI_K3_MODEL, "k3"]).then_some(KIMI_K3_MODEL)
}

/// Whether the final model segment is one of the names of Kimi K3, whatever its
/// limits are: `kimi-k3`, `k3` or `k3-256k`.
#[must_use]
pub fn is_k3_model(model: &str) -> bool {
    is_segment(model, &[KIMI_K3_MODEL, "k3", "k3-256k"])
}

fn is_segment(model: &str, names: &[&str]) -> bool {
    final_model_segment(model)
        .is_some_and(|segment| names.iter().any(|name| segment.eq_ignore_ascii_case(name)))
}

pub(crate) fn facts(model: &str) -> Option<Capabilities> {
    let profile = profile(model)?;
    Some(Capabilities {
        input: Modalities::from_names(profile.input_modalities),
        reasoning: Some(true),
        reasoning_efforts: Some(EffortLevels::known(profile.effort_levels)),
        ..Capabilities::limits(profile.context_window, None, None)
    })
}

pub(crate) fn effort(model: &str, label: &str) -> Option<EffortFit> {
    Some(EffortFit::from_levels(label, profile(model)?.effort_levels))
}
