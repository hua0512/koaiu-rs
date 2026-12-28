//! DeepSeek model catalog, family identification, and published profiles.

use crate::{Capabilities, EffortFit, EffortLevels, Modalities, ingress::final_model_segment};

const DEEPSEEK_EFFORT_LEVELS: &[&str] = &["low", "high", "max"];
const TEXT_ONLY_MODALITIES: &[&str] = &["text"];
const TEXT_AND_IMAGE_MODALITIES: &[&str] = &["text", "image"];

/// Published first-party DeepSeek model metadata and input capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepSeekModelProfile {
    pub canonical_model: &'static str,
    pub display_name: &'static str,
    pub reference_aliases: &'static [&'static str],
    pub context_window: u64,
    pub input_modalities: &'static [&'static str],
    pub effort_levels: &'static [&'static str],
    pub supports_responses_images: bool,
}

const DEEPSEEK_CATALOG: &[DeepSeekModelProfile] = &[
    DeepSeekModelProfile {
        canonical_model: "deepseek-flash",
        display_name: "DeepSeek V4.1 Flash",
        reference_aliases: &[
            "deepseek-v4-flash",
            "deepseek-v4-flash-vision-exp",
            "deepseek-v4.1-flash-1017",
        ],
        context_window: 1_000_000,
        input_modalities: TEXT_AND_IMAGE_MODALITIES,
        effort_levels: DEEPSEEK_EFFORT_LEVELS,
        supports_responses_images: true,
    },
    DeepSeekModelProfile {
        canonical_model: "deepseek-v4-pro",
        display_name: "DeepSeek V4 Pro",
        reference_aliases: &["deepseek-v4-pro-0813"],
        context_window: 1_000_000,
        input_modalities: TEXT_ONLY_MODALITIES,
        effort_levels: DEEPSEEK_EFFORT_LEVELS,
        supports_responses_images: false,
    },
];

/// Exact published DeepSeek model profile.
#[must_use]
pub fn profile(model: &str) -> Option<DeepSeekModelProfile> {
    DEEPSEEK_CATALOG
        .iter()
        .copied()
        .find(|profile| profile.canonical_model == model)
}

/// Whether the final model segment addresses a DeepSeek model (`deepseek-*`).
#[must_use]
pub fn is_deepseek_model(model: &str) -> bool {
    final_model_segment(model)
        .and_then(|segment| segment.get(.."deepseek-".len()))
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("deepseek-"))
}

/// Verified serving names that map to an official DeepSeek reference model.
#[must_use]
pub fn canonical_reference_model(model: &str) -> Option<&'static str> {
    let basename = final_model_segment(model)?;
    DEEPSEEK_CATALOG.iter().find_map(|profile| {
        (basename.eq_ignore_ascii_case(profile.canonical_model)
            || profile
                .reference_aliases
                .iter()
                .any(|alias| basename.eq_ignore_ascii_case(alias)))
        .then_some(profile.canonical_model)
    })
}

pub(crate) fn facts(model: &str) -> Option<Capabilities> {
    let profile = profile(canonical_reference_model(model)?)?;
    Some(Capabilities {
        input: Modalities::from_names(profile.input_modalities),
        reasoning_efforts: Some(EffortLevels::known(profile.effort_levels)),
        ..Capabilities::limits(Some(profile.context_window), None, None)
    })
}

pub(crate) fn effort(model: &str, label: &str) -> Option<EffortFit> {
    let profile = profile(canonical_reference_model(model)?)?;
    Some(EffortFit::from_levels(label, profile.effort_levels))
}
