//! Meta Model API (Muse & SAM) model catalog, profiles, and effort normalization.

use crate::ingress::final_model_segment;

const FULL_EFFORT_LEVELS: &[&str] = &["minimal", "low", "medium", "high", "xhigh", "max"];
const XHIGH_EFFORT_LEVELS: &[&str] = &["minimal", "low", "medium", "high", "xhigh"];
const ANTHROPIC_FULL_EFFORT_LEVELS: &[&str] = &["low", "medium", "high", "xhigh", "max"];
const ANTHROPIC_XHIGH_EFFORT_LEVELS: &[&str] = &["low", "medium", "high", "xhigh"];
const MULTIMODAL_ALL_INPUTS: &[&str] = &["text", "image", "audio", "video"];
const MULTIMODAL_NO_AUDIO_INPUTS: &[&str] = &["text", "image", "video"];
const TEXT_AND_IMAGE_INPUTS: &[&str] = &["text", "image"];
const AUDIO_ONLY_INPUTS: &[&str] = &["audio"];
const TEXT_ONLY_OUTPUTS: &[&str] = &["text"];
const IMAGE_ONLY_OUTPUTS: &[&str] = &["image"];

/// Serving surface class for a Meta Model API (`api.meta.ai`) model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetaModelKind {
    /// Multimodal reasoning model (`muse-wonder-*`, `muse-spark-*`, `muse-ember-*`).
    ReasoningText,
    /// Agentic image generation and editing model (`muse-image-*`).
    Image,
    /// Batch and realtime speech-to-text transcription model (`muse-voice-transcribe-*`).
    AudioTranscription,
    /// Segment Anything vision segmentation model (`sam-3.1`) over Responses.
    VisionSegmentation,
}

/// Published first-party Meta Model API model metadata and wire contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaModelProfile {
    pub canonical_model: &'static str,
    pub alias: &'static str,
    pub display_name: &'static str,
    pub kind: MetaModelKind,
    pub context_window: u64,
    pub max_output_tokens: u64,
    pub input_modalities: &'static [&'static str],
    pub output_modalities: &'static [&'static str],
    pub effort_levels: &'static [&'static str],
    pub anthropic_effort_levels: &'static [&'static str],
    pub default_effort: Option<&'static str>,
    pub reasoning_always_on: bool,
    pub supports_max_effort: bool,
    pub is_contributor: bool,
    pub supports_tools: bool,
}

/// Canonical models in the Meta Model API.
const META_CATALOG: &[MetaModelProfile] = &[
    MetaModelProfile {
        canonical_model: "muse-wonder-1.0",
        alias: "",
        display_name: "Muse Wonder 1.0",
        kind: MetaModelKind::ReasoningText,
        context_window: 1_048_576,
        max_output_tokens: 131_072,
        input_modalities: MULTIMODAL_ALL_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: FULL_EFFORT_LEVELS,
        anthropic_effort_levels: ANTHROPIC_FULL_EFFORT_LEVELS,
        default_effort: Some("max"),
        reasoning_always_on: true,
        supports_max_effort: true,
        is_contributor: false,
        supports_tools: true,
    },
    MetaModelProfile {
        canonical_model: "muse-spark-1.3",
        alias: "",
        display_name: "Muse Spark 1.3",
        kind: MetaModelKind::ReasoningText,
        context_window: 1_048_576,
        max_output_tokens: 131_072,
        input_modalities: MULTIMODAL_NO_AUDIO_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: FULL_EFFORT_LEVELS,
        anthropic_effort_levels: ANTHROPIC_FULL_EFFORT_LEVELS,
        default_effort: Some("high"),
        reasoning_always_on: true,
        supports_max_effort: true,
        is_contributor: false,
        supports_tools: true,
    },
    MetaModelProfile {
        canonical_model: "muse-spark-1.3-contributor",
        alias: "",
        display_name: "Muse Spark 1.3 Contributor",
        kind: MetaModelKind::ReasoningText,
        context_window: 1_048_576,
        max_output_tokens: 131_072,
        input_modalities: MULTIMODAL_NO_AUDIO_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: XHIGH_EFFORT_LEVELS,
        anthropic_effort_levels: ANTHROPIC_XHIGH_EFFORT_LEVELS,
        default_effort: Some("high"),
        reasoning_always_on: true,
        supports_max_effort: false,
        is_contributor: true,
        supports_tools: true,
    },
    MetaModelProfile {
        canonical_model: "muse-spark-1.2",
        alias: "",
        display_name: "Muse Spark 1.2",
        kind: MetaModelKind::ReasoningText,
        context_window: 1_048_576,
        max_output_tokens: 131_072,
        input_modalities: MULTIMODAL_ALL_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: XHIGH_EFFORT_LEVELS,
        anthropic_effort_levels: ANTHROPIC_XHIGH_EFFORT_LEVELS,
        default_effort: Some("high"),
        reasoning_always_on: true,
        supports_max_effort: false,
        is_contributor: false,
        supports_tools: true,
    },
    MetaModelProfile {
        canonical_model: "muse-spark-1.2-contributor",
        alias: "",
        display_name: "Muse Spark 1.2 Contributor",
        kind: MetaModelKind::ReasoningText,
        context_window: 1_048_576,
        max_output_tokens: 131_072,
        input_modalities: MULTIMODAL_ALL_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: XHIGH_EFFORT_LEVELS,
        anthropic_effort_levels: ANTHROPIC_XHIGH_EFFORT_LEVELS,
        default_effort: Some("high"),
        reasoning_always_on: true,
        supports_max_effort: false,
        is_contributor: true,
        supports_tools: true,
    },
    MetaModelProfile {
        canonical_model: "muse-spark-1.1",
        alias: "",
        display_name: "Muse Spark 1.1",
        kind: MetaModelKind::ReasoningText,
        context_window: 1_048_576,
        max_output_tokens: 131_072,
        input_modalities: MULTIMODAL_ALL_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: XHIGH_EFFORT_LEVELS,
        anthropic_effort_levels: ANTHROPIC_XHIGH_EFFORT_LEVELS,
        default_effort: Some("high"),
        reasoning_always_on: true,
        supports_max_effort: false,
        is_contributor: false,
        supports_tools: true,
    },
    MetaModelProfile {
        canonical_model: "muse-ember-1.1",
        alias: "",
        display_name: "Muse Ember 1.1",
        kind: MetaModelKind::ReasoningText,
        context_window: 1_048_576,
        max_output_tokens: 524_288,
        input_modalities: MULTIMODAL_ALL_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: FULL_EFFORT_LEVELS,
        anthropic_effort_levels: ANTHROPIC_FULL_EFFORT_LEVELS,
        default_effort: Some("max"),
        reasoning_always_on: true,
        supports_max_effort: true,
        is_contributor: false,
        supports_tools: true,
    },
    MetaModelProfile {
        canonical_model: "muse-ember-1.0",
        alias: "",
        display_name: "Muse Ember 1.0",
        kind: MetaModelKind::ReasoningText,
        context_window: 1_048_576,
        max_output_tokens: 524_288,
        input_modalities: MULTIMODAL_ALL_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: FULL_EFFORT_LEVELS,
        anthropic_effort_levels: ANTHROPIC_FULL_EFFORT_LEVELS,
        default_effort: Some("max"),
        reasoning_always_on: true,
        supports_max_effort: true,
        is_contributor: false,
        supports_tools: true,
    },
    MetaModelProfile {
        canonical_model: "muse-image-1.0",
        alias: "",
        display_name: "Muse Image 1.0",
        kind: MetaModelKind::Image,
        context_window: 0,
        max_output_tokens: 0,
        input_modalities: TEXT_AND_IMAGE_INPUTS,
        output_modalities: IMAGE_ONLY_OUTPUTS,
        effort_levels: &[],
        anthropic_effort_levels: &[],
        default_effort: None,
        reasoning_always_on: false,
        supports_max_effort: false,
        is_contributor: false,
        supports_tools: false,
    },
    MetaModelProfile {
        canonical_model: "muse-voice-transcribe-1.0",
        alias: "",
        display_name: "Muse Voice Transcribe 1.0",
        kind: MetaModelKind::AudioTranscription,
        context_window: 0,
        max_output_tokens: 0,
        input_modalities: AUDIO_ONLY_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: &[],
        anthropic_effort_levels: &[],
        default_effort: None,
        reasoning_always_on: false,
        supports_max_effort: false,
        is_contributor: false,
        supports_tools: false,
    },
    MetaModelProfile {
        canonical_model: "sam-3.1",
        alias: "sam-3-1",
        display_name: "SAM 3.1",
        kind: MetaModelKind::VisionSegmentation,
        context_window: 1_048_576,
        max_output_tokens: 131_072,
        input_modalities: MULTIMODAL_NO_AUDIO_INPUTS,
        output_modalities: TEXT_ONLY_OUTPUTS,
        effort_levels: &[],
        anthropic_effort_levels: &[],
        default_effort: None,
        reasoning_always_on: false,
        supports_max_effort: false,
        is_contributor: false,
        supports_tools: false,
    },
];

/// Exact published Meta Model API profile (matching canonical ID or known alias).
#[must_use]
pub fn profile(model: &str) -> Option<MetaModelProfile> {
    let segment = final_model_segment(model)?;
    META_CATALOG.iter().copied().find(|entry| {
        entry.canonical_model.eq_ignore_ascii_case(segment)
            || (!entry.alias.is_empty() && entry.alias.eq_ignore_ascii_case(segment))
    })
}

/// Whether `model` addresses a hosted Meta Model API model (`muse-*` or `sam-*`).
#[must_use]
pub fn is_meta_model(model: &str) -> bool {
    if profile(model).is_some() {
        return true;
    }
    let Some(segment) = final_model_segment(model) else {
        return false;
    };
    let lower = crate::ingress::lowercase(segment);
    lower.starts_with("muse-") || lower.starts_with("sam-")
}

/// Whether `model` addresses a Meta Muse reasoning text model (`muse-wonder-*`, `muse-spark-*`, `muse-ember-*`).
#[must_use]
pub fn is_reasoning_text_model(model: &str) -> bool {
    if let Some(entry) = profile(model) {
        return entry.kind == MetaModelKind::ReasoningText;
    }
    let Some(segment) = final_model_segment(model) else {
        return false;
    };
    let lower = crate::ingress::lowercase(segment);
    lower.starts_with("muse-wonder")
        || lower.starts_with("muse-spark")
        || lower.starts_with("muse-ember")
}

/// Whether `model` addresses a Meta Muse image generation/editing model (`muse-image-*`).
#[must_use]
pub fn is_image_model(model: &str) -> bool {
    if let Some(entry) = profile(model) {
        return entry.kind == MetaModelKind::Image;
    }
    final_model_segment(model).is_some_and(|segment| {
        segment
            .get(.."muse-image".len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("muse-image"))
    })
}

/// Canonical Meta Muse image model ID when `model` is supported for image operations.
#[must_use]
pub fn canonical_image_model(model: &str) -> Option<&'static str> {
    profile(model)
        .filter(|entry| entry.kind == MetaModelKind::Image)
        .map(|entry| entry.canonical_model)
}

/// Whether `model` addresses Meta Muse Voice Transcribe (`muse-voice-transcribe-*`).
#[must_use]
pub fn is_stt_model(model: &str) -> bool {
    if let Some(entry) = profile(model) {
        return entry.kind == MetaModelKind::AudioTranscription;
    }
    final_model_segment(model).is_some_and(|segment| {
        segment
            .get(.."muse-voice-transcribe".len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("muse-voice-transcribe"))
    })
}

/// Whether `model` addresses Meta Segment Anything (`sam-3.1` / `sam-3-1`).
#[must_use]
pub fn is_sam_model(model: &str) -> bool {
    if let Some(entry) = profile(model) {
        return entry.kind == MetaModelKind::VisionSegmentation;
    }
    final_model_segment(model).is_some_and(|segment| {
        segment
            .get(.."sam-3".len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("sam-3"))
    })
}

/// Whether `model` is a discounted Meta Contributor tier SKU (`*-contributor*`).
#[must_use]
pub fn is_contributor_model(model: &str) -> bool {
    if let Some(entry) = profile(model) {
        return entry.is_contributor;
    }
    final_model_segment(model).is_some_and(|segment| {
        let lower = crate::ingress::lowercase(segment);
        lower.starts_with("muse-")
            && (lower.ends_with("-contributor") || lower.contains("-contributor-"))
    })
}

/// Canonical reference model ID for known Meta models.
#[must_use]
pub fn canonical_reference_model(model: &str) -> Option<&'static str> {
    profile(model).map(|entry| entry.canonical_model)
}

/// Documented context window for known Meta text/vision models.
#[must_use]
pub fn context_window(model: &str) -> Option<u64> {
    profile(model)
        .filter(|entry| entry.context_window > 0)
        .map(|entry| entry.context_window)
}

/// Documented maximum output tokens for known Meta text/vision models.
#[must_use]
pub fn max_output_tokens(model: &str) -> Option<u64> {
    profile(model)
        .filter(|entry| entry.max_output_tokens > 0)
        .map(|entry| entry.max_output_tokens)
}

/// Normalizes an OpenAI-style reasoning-effort string (`minimal`..`max`) for `model`.
///
/// Models without `max` effort support (`muse-spark-1.1`, `muse-spark-1.2`,
/// `muse-spark-1.2-contributor`, `muse-spark-1.3-contributor`) clamp `"max"` to `"xhigh"`.
/// Returns `None` for `"none"` (rejected by Meta reasoning models) or unrecognized values.
#[must_use]
pub fn normalize_reasoning_effort(raw: &str, model: &str) -> Option<&'static str> {
    let supports_max = profile(model).map_or_else(
        || !is_contributor_model(model),
        |entry| entry.supports_max_effort,
    );
    match crate::ingress::lowercase(raw.trim()).as_ref() {
        "minimal" => Some("minimal"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "extrahigh" | "extra-high" | "extra_high" => Some("xhigh"),
        "max" => Some(if supports_max { "max" } else { "xhigh" }),
        _ => None,
    }
}

/// Normalizes an Anthropic `output_config.effort` string (`low`..`max`) for `model`.
///
/// Meta's `/v1/messages` endpoint rejects `"minimal"` (mapped to `"low"`) and rejects
/// `"max"` on models that cap at `"xhigh"`.
#[must_use]
pub fn normalize_anthropic_effort(raw: &str, model: &str) -> Option<&'static str> {
    match normalize_reasoning_effort(raw, model)? {
        "minimal" => Some("low"),
        other => Some(other),
    }
}
