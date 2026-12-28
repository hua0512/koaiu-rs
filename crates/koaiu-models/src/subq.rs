//! SubQ (Subquadratic) model catalog, aliases, profiles, and effort normalization.

use crate::{Capabilities, EffortFit, EffortLevels, ingress::final_model_segment};

const SAVANT_EFFORT_LEVELS: &[&str] = &["low", "high", "max"];
const TEXT_AND_IMAGE_MODALITIES: &[&str] = &["text", "image"];

/// Serving surface class for a SubQ model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubqModelKind {
    /// Text-generation model served over Chat Completions and Responses (`subq-savant-*`).
    Text,
    /// Structured decision model served over System One (`subq-snap-*`).
    Decision,
}

/// Published first-party SubQ model metadata and API contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubqModelProfile {
    pub canonical_model: &'static str,
    pub latest_alias: &'static str,
    pub display_name: &'static str,
    pub kind: SubqModelKind,
    pub context_window: u64,
    pub max_output_tokens: u64,
    pub input_modalities: &'static [&'static str],
    pub effort_levels: &'static [&'static str],
    pub fixed_temperature_one: bool,
    pub reasoning_always_on: bool,
    pub supports_forced_tool_choice: bool,
    pub max_images: usize,
    pub max_questions: usize,
    pub max_choice_options: usize,
}

const fn snap_profile(
    canonical_model: &'static str,
    latest_alias: &'static str,
    display_name: &'static str,
) -> SubqModelProfile {
    SubqModelProfile {
        canonical_model,
        latest_alias,
        display_name,
        kind: SubqModelKind::Decision,
        context_window: 393_216,
        max_output_tokens: 0,
        input_modalities: TEXT_AND_IMAGE_MODALITIES,
        effort_levels: &[],
        fixed_temperature_one: false,
        reasoning_always_on: false,
        supports_forced_tool_choice: false,
        max_images: 16,
        max_questions: 256,
        max_choice_options: 2_500,
    }
}

const SUBQ_CATALOG: &[SubqModelProfile] = &[
    SubqModelProfile {
        canonical_model: "subq-savant-1.4",
        latest_alias: "subq-savant-latest",
        display_name: "SubQ Savant 1.4",
        kind: SubqModelKind::Text,
        context_window: 4_000_000,
        max_output_tokens: 128_000,
        input_modalities: TEXT_AND_IMAGE_MODALITIES,
        effort_levels: SAVANT_EFFORT_LEVELS,
        fixed_temperature_one: true,
        reasoning_always_on: true,
        supports_forced_tool_choice: false,
        max_images: 0,
        max_questions: 0,
        max_choice_options: 0,
    },
    snap_profile("subq-snap-1.3", "subq-snap-latest", "SubQ Snap 1.3"),
    snap_profile("subq-snap-1.2", "", "SubQ Snap 1.2"),
    snap_profile("subq-snap-1.1", "", "SubQ Snap 1.1"),
    snap_profile("subq-snap-preview", "", "SubQ Snap Preview"),
];

/// Exact published SubQ model profile (matching canonical ID or `-latest` alias).
#[must_use]
pub fn profile(model: &str) -> Option<SubqModelProfile> {
    let segment = final_model_segment(model)?;
    SUBQ_CATALOG.iter().copied().find(|entry| {
        entry.canonical_model.eq_ignore_ascii_case(segment)
            || (!entry.latest_alias.is_empty() && entry.latest_alias.eq_ignore_ascii_case(segment))
    })
}

/// Whether the final model segment addresses a SubQ model (`subq-*`).
#[must_use]
pub fn is_subq_model(model: &str) -> bool {
    final_model_segment(model)
        .and_then(|segment| segment.get(.."subq-".len()))
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("subq-"))
}

/// Whether `model` addresses a SubQ Snap decision model (`subq-snap-*`).
#[must_use]
pub fn is_decision_model(model: &str) -> bool {
    if let Some(entry) = profile(model) {
        return entry.kind == SubqModelKind::Decision;
    }
    final_model_segment(model)
        .and_then(|segment| segment.get(.."subq-snap-".len()))
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("subq-snap-"))
}

/// Whether `model` addresses a SubQ Savant text-generation model (`subq-savant-*`).
#[must_use]
pub fn is_savant_model(model: &str) -> bool {
    if let Some(entry) = profile(model) {
        return entry.kind == SubqModelKind::Text;
    }
    final_model_segment(model)
        .and_then(|segment| segment.get(.."subq-savant-".len()))
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("subq-savant-"))
}

/// Maps a known SubQ alias or canonical model name to its canonical reference model ID.
#[must_use]
pub(crate) fn canonical_reference_model(model: &str) -> Option<&'static str> {
    profile(model).map(|entry| entry.canonical_model)
}

pub(crate) fn facts(model: &str) -> Option<Capabilities> {
    let entry = profile(model)?;
    Some(Capabilities {
        reasoning_efforts: is_savant_model(model)
            .then(|| EffortLevels::known(SAVANT_EFFORT_LEVELS)),
        ..Capabilities::limits(
            Some(entry.context_window),
            None,
            Some(entry.max_output_tokens),
        )
    })
}

/// Savant has three levels, always reasons and rejects `none`.
pub(crate) fn effort(model: &str, label: &str) -> Option<EffortFit> {
    if !is_savant_model(model) {
        return None;
    }
    let level = match label {
        "minimal" | "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" => "max",
        _ => return Some(EffortFit::Unsupported),
    };
    Some(EffortFit::from_rule(label, level, profile(model).is_some()))
}
