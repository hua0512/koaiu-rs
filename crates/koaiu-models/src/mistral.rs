//! Mistral AI model catalog, published profiles, and reasoning-effort clamping.

use crate::{Capabilities, EffortFit, EffortLevels, ingress::final_model_segment};

const TEXT_AND_IMAGE_MODALITIES: &[&str] = &["text", "image"];

/// Supported reasoning-effort ladder and clamping contract for a Mistral model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MistralEffortPolicy {
    /// Mandatory three-tier reasoning (`low` / `high` / `max`; Mistral 5 / NemoChonk).
    LowHighMax,
    /// Mandatory three-tier reasoning (`low` / `medium` / `high`; Mistral Large 4).
    LowMediumHigh,
    /// Optional binary reasoning (`none` / `high`; Mistral Small 4 / Medium 3.5).
    NoneOrHigh,
}

impl MistralEffortPolicy {
    #[must_use]
    const fn effort_levels(self) -> &'static [&'static str] {
        match self {
            Self::LowHighMax => &["low", "high", "max"],
            Self::LowMediumHigh => &["low", "medium", "high"],
            Self::NoneOrHigh => &["none", "high"],
        }
    }

    #[must_use]
    const fn default_effort(self) -> Option<&'static str> {
        match self {
            Self::LowHighMax | Self::LowMediumHigh => Some("high"),
            Self::NoneOrHigh => None,
        }
    }

    #[must_use]
    const fn reasoning_mandatory(self) -> bool {
        !matches!(self, Self::NoneOrHigh)
    }

    #[must_use]
    const fn supports_max_effort(self) -> bool {
        matches!(self, Self::LowHighMax)
    }

    /// Returns `Some(clamped)` only when `raw` is not accepted verbatim by this policy.
    #[must_use]
    fn clamp(self, raw: &str) -> Option<&'static str> {
        let effort = raw.trim();
        match self {
            Self::LowHighMax => {
                if effort.eq_ignore_ascii_case("none") || effort.eq_ignore_ascii_case("minimal") {
                    Some("low")
                } else if effort.eq_ignore_ascii_case("medium") {
                    Some("high")
                } else if effort.eq_ignore_ascii_case("xhigh") {
                    Some("max")
                } else {
                    None
                }
            }
            Self::LowMediumHigh => {
                if effort.eq_ignore_ascii_case("none") || effort.eq_ignore_ascii_case("minimal") {
                    Some("low")
                } else if effort.eq_ignore_ascii_case("xhigh") || effort.eq_ignore_ascii_case("max")
                {
                    Some("high")
                } else {
                    None
                }
            }
            Self::NoneOrHigh => {
                if effort.eq_ignore_ascii_case("minimal")
                    || effort.eq_ignore_ascii_case("low")
                    || effort.eq_ignore_ascii_case("medium")
                    || effort.eq_ignore_ascii_case("xhigh")
                    || effort.eq_ignore_ascii_case("max")
                {
                    Some("high")
                } else {
                    None
                }
            }
        }
    }
}

/// Published first-party Mistral model metadata and reasoning contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MistralModelProfile {
    pub canonical_model: &'static str,
    pub display_name: &'static str,
    pub reference_aliases: &'static [&'static str],
    pub family_prefixes: &'static [&'static str],
    pub context_window: u64,
    pub max_output_tokens: u64,
    pub input_modalities: &'static [&'static str],
    effort_policy: MistralEffortPolicy,
    pub supports_tools: bool,
}

impl MistralModelProfile {
    #[must_use]
    pub const fn effort_levels(&self) -> &'static [&'static str] {
        self.effort_policy.effort_levels()
    }

    #[must_use]
    pub const fn default_effort(&self) -> Option<&'static str> {
        self.effort_policy.default_effort()
    }

    #[must_use]
    pub const fn reasoning_mandatory(&self) -> bool {
        self.effort_policy.reasoning_mandatory()
    }

    fn matches_exact(&self, segment: &str) -> bool {
        segment.eq_ignore_ascii_case(self.canonical_model)
            || self
                .reference_aliases
                .iter()
                .any(|alias| segment.eq_ignore_ascii_case(alias))
    }

    fn matches_family(&self, base: &str) -> bool {
        self.family_prefixes
            .iter()
            .any(|prefix| matches_prefix_boundary(base, prefix))
    }
}

const MISTRAL_CATALOG: &[MistralModelProfile] = &[
    MistralModelProfile {
        canonical_model: "mistral-5-flash",
        display_name: "Mistral 5 Flash",
        reference_aliases: &[
            "mistral-5-0-flash",
            "mistral-5-flash-20261217",
            "nemochonk-flash-422b-a24b-preview",
        ],
        family_prefixes: &["mistral-5-flash", "mistral-5-0-flash", "nemochonk-flash"],
        context_window: 1_048_576,
        max_output_tokens: 262_144,
        input_modalities: TEXT_AND_IMAGE_MODALITIES,
        effort_policy: MistralEffortPolicy::LowHighMax,
        supports_tools: true,
    },
    MistralModelProfile {
        canonical_model: "mistral-5-nano",
        display_name: "Mistral 5 Nano",
        reference_aliases: &[
            "mistral-5-0-nano",
            "mistral-5-nano-20261217",
            "nemochonk-nano-95b-a7b-preview",
        ],
        family_prefixes: &["mistral-5-nano", "mistral-5-0-nano", "nemochonk-nano"],
        context_window: 1_048_576,
        max_output_tokens: 262_144,
        input_modalities: TEXT_AND_IMAGE_MODALITIES,
        effort_policy: MistralEffortPolicy::LowHighMax,
        supports_tools: true,
    },
    MistralModelProfile {
        canonical_model: "mistral-large-4",
        display_name: "Mistral Large 4",
        reference_aliases: &[
            "mistral-large-4-0",
            "mistral-large-4-0-20261006",
            "mistral-large-4-1t-a52b",
        ],
        family_prefixes: &["mistral-large-4"],
        context_window: 1_048_576,
        max_output_tokens: 262_144,
        input_modalities: TEXT_AND_IMAGE_MODALITIES,
        effort_policy: MistralEffortPolicy::LowMediumHigh,
        supports_tools: true,
    },
];

/// Effort-clamping policies for older Mistral models whose token bounds stay
/// sourced from discovery and the vendored capability snapshot.
const LEGACY_EFFORT_POLICIES: &[(&str, MistralEffortPolicy)] = &[
    ("mistral-small-2603", MistralEffortPolicy::NoneOrHigh),
    ("mistral-medium-3-5", MistralEffortPolicy::NoneOrHigh),
    ("mistral-medium-3.5", MistralEffortPolicy::NoneOrHigh),
];

fn matches_prefix_boundary(haystack: &str, prefix: &str) -> bool {
    haystack
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
        && haystack
            .as_bytes()
            .get(prefix.len())
            .is_none_or(|&next| matches!(next, b'-' | b'.' | b'_'))
}

fn base_segment(model: &str) -> Option<&str> {
    let segment = final_model_segment(model)?;
    let base = segment.split([':', '@']).next().unwrap_or(segment);
    (!base.is_empty()).then_some(base)
}

/// Published Mistral model profile matching canonical IDs, known aliases, and family prefixes.
#[must_use]
pub fn profile(model: &str) -> Option<MistralModelProfile> {
    let base = base_segment(model)?;
    MISTRAL_CATALOG
        .iter()
        .copied()
        .find(|entry| entry.matches_family(base))
}

/// Exact canonical reference model ID for known Mistral models and aliases.
///
/// Regional (`@eu`) and modifier (`:batch`) suffixes indicate distinct variants
/// and are excluded from exact matching.
#[must_use]
pub fn canonical_reference_model(model: &str) -> Option<&'static str> {
    let segment = final_model_segment(model)?;
    if segment.contains([':', '@']) {
        return None;
    }
    MISTRAL_CATALOG
        .iter()
        .find(|entry| entry.matches_exact(segment))
        .map(|entry| entry.canonical_model)
}

/// Whether `model` accepts the native `"max"` reasoning effort tier on OpenAI dialects.
#[must_use]
pub(crate) fn supports_max_effort(model: &str) -> bool {
    profile(model).is_some_and(|entry| entry.effort_policy.supports_max_effort())
}

fn effort_policy(model: &str) -> Option<MistralEffortPolicy> {
    let base = base_segment(model)?;
    MISTRAL_CATALOG
        .iter()
        .find(|entry| entry.matches_family(base))
        .map(|entry| entry.effort_policy)
        .or_else(|| {
            LEGACY_EFFORT_POLICIES.iter().find_map(|&(prefix, policy)| {
                matches_prefix_boundary(base, prefix).then_some(policy)
            })
        })
}

pub(crate) fn facts(model: &str) -> Option<Capabilities> {
    let (entry, policy) = (profile(model), effort_policy(model));
    if entry.is_none() && policy.is_none() {
        return None;
    }
    Some(Capabilities {
        reasoning_efforts: policy.map(|policy| EffortLevels::known(policy.effort_levels())),
        ..Capabilities::limits(
            entry.map(|entry| entry.context_window),
            None,
            entry.map(|entry| entry.max_output_tokens),
        )
    })
}

pub(crate) fn effort(model: &str, label: &str) -> Option<EffortFit> {
    let policy = effort_policy(model)?;
    Some(match policy.clamp(label) {
        Some(level) => EffortFit::Substituted(level),
        None => EffortFit::from_levels(label, policy.effort_levels()),
    })
}
