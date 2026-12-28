//! xAI Grok model catalog, aliases, modalities, and wire contracts.

use crate::{Capabilities, EffortFit, EffortLevels, image::ImageAction};

/// Fast-tier Grok identifiers including provider-qualified spellings.
pub const FAST_REFERENCE_MODELS: [&str; 4] = [
    "grok-4.7-fast",
    "grok-4.7-build-fast",
    "xai/grok-4.7-fast",
    "xai/grok-4.7-build-fast",
];

/// Whether `model` is a fast-tier Grok identifier.
#[must_use]
pub fn is_fast_reference_model(model: &str) -> bool {
    FAST_REFERENCE_MODELS.contains(&model)
}

/// Primary modality served by a canonical Grok model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrokModality {
    Text,
    Image { supports_generate: bool },
    Video,
}

/// Wire normalization facts for a canonical Grok model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrokModelProfile {
    pub canonical_model: &'static str,
    pub modality: GrokModality,
    pub rejects_reasoning: bool,
    pub clamps_high_reasoning_effort: bool,
    pub strips_stop_parameter: bool,
    pub strips_logprobs: bool,
    pub supports_xhigh_reasoning_effort: bool,
}

#[derive(Clone, Copy)]
struct GrokModelEntry {
    profile: GrokModelProfile,
    aliases: &'static [&'static str],
}

impl GrokModelEntry {
    const fn text(id: &'static str, aliases: &'static [&'static str]) -> Self {
        Self {
            profile: GrokModelProfile {
                canonical_model: id,
                modality: GrokModality::Text,
                rejects_reasoning: false,
                clamps_high_reasoning_effort: false,
                strips_stop_parameter: false,
                strips_logprobs: false,
                supports_xhigh_reasoning_effort: false,
            },
            aliases,
        }
    }

    const fn image(
        id: &'static str,
        aliases: &'static [&'static str],
        supports_generate: bool,
    ) -> Self {
        Self {
            profile: GrokModelProfile {
                canonical_model: id,
                modality: GrokModality::Image { supports_generate },
                rejects_reasoning: false,
                clamps_high_reasoning_effort: false,
                strips_stop_parameter: false,
                strips_logprobs: false,
                supports_xhigh_reasoning_effort: false,
            },
            aliases,
        }
    }

    const fn video(id: &'static str) -> Self {
        Self {
            profile: GrokModelProfile {
                canonical_model: id,
                modality: GrokModality::Video,
                rejects_reasoning: false,
                clamps_high_reasoning_effort: false,
                strips_stop_parameter: false,
                strips_logprobs: false,
                supports_xhigh_reasoning_effort: false,
            },
            aliases: &[],
        }
    }

    const fn rejects_reasoning(mut self) -> Self {
        self.profile.rejects_reasoning = true;
        self
    }

    const fn clamps_high_effort(mut self) -> Self {
        self.profile.clamps_high_reasoning_effort = true;
        self
    }

    const fn strips_stop(mut self) -> Self {
        self.profile.strips_stop_parameter = true;
        self
    }

    const fn strips_logprobs(mut self) -> Self {
        self.profile.strips_logprobs = true;
        self
    }

    const fn supports_xhigh_effort(mut self) -> Self {
        self.profile.supports_xhigh_reasoning_effort = true;
        self
    }

    fn matches_name(&self, name: &str) -> bool {
        self.profile.canonical_model.eq_ignore_ascii_case(name)
            || self
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(name))
    }
}

const GROK_CATALOG: &[GrokModelEntry] = &[
    GrokModelEntry::text("grok-4.7", &["grok-4.7-latest"])
        .strips_stop()
        .strips_logprobs()
        .supports_xhigh_effort(),
    GrokModelEntry::text("grok-4.7-fast", &["grok-4.7-build-fast"])
        .strips_stop()
        .strips_logprobs()
        .supports_xhigh_effort(),
    GrokModelEntry::text("grok-4.6", &["grok-4.6-latest"])
        .strips_stop()
        .strips_logprobs()
        .supports_xhigh_effort(),
    GrokModelEntry::text(
        "grok-4.5",
        &[
            "grok",
            "grok-latest",
            "grok-4.5-latest",
            "grok-build-latest",
        ],
    )
    .clamps_high_effort()
    .strips_stop()
    .strips_logprobs(),
    GrokModelEntry::text("grok-4.3", &[])
        .strips_logprobs()
        .supports_xhigh_effort(),
    GrokModelEntry::text("grok-build-0.1", &["grok-build"]),
    GrokModelEntry::text("grok-composer-2.5-fast", &["grok-composer", "composer-2.5"])
        .rejects_reasoning(),
    GrokModelEntry::text("grok-4.20-0309-reasoning", &["grok-4.20-reasoning"]).strips_logprobs(),
    GrokModelEntry::text("grok-4.20-0309-non-reasoning", &["grok-4.20-non-reasoning"])
        .rejects_reasoning()
        .strips_logprobs(),
    GrokModelEntry::text("grok-4.20-multi-agent-0309", &[])
        .strips_logprobs()
        .supports_xhigh_effort(),
    GrokModelEntry::image("grok-imagine-image", &[], true),
    GrokModelEntry::image("grok-imagine-image-quality", &["grok-imagine"], true),
    GrokModelEntry::image("grok-imagine-image-2.0", &[], true),
    GrokModelEntry::image("grok-imagine-edit", &[], false),
    GrokModelEntry::video("grok-imagine-video"),
    GrokModelEntry::video("grok-imagine-video-1.5"),
    GrokModelEntry::video("grok-imagine-video-1.5-lite"),
];

fn strip_prefix_ignore_ascii_case<'a>(value: &'a str, prefix: &str) -> Option<&'a str> {
    value
        .get(..prefix.len())
        .filter(|head| head.eq_ignore_ascii_case(prefix))
        .map(|_| &value[prefix.len()..])
}

fn strip_suffix_ignore_ascii_case<'a>(value: &'a str, suffix: &str) -> Option<&'a str> {
    let split = value.len().checked_sub(suffix.len())?;
    value
        .get(split..)
        .filter(|tail| tail.eq_ignore_ascii_case(suffix))
        .map(|_| &value[..split])
}

fn is_context_window_suffix(suffix: &str) -> bool {
    let digits = suffix.strip_suffix(['k', 'K', 'm', 'M']).unwrap_or(suffix);
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

fn starts_with_numbered_grok(value: &str) -> bool {
    strip_prefix_ignore_ascii_case(value, "grok-")
        .and_then(|rest| rest.as_bytes().first())
        .is_some_and(u8::is_ascii_digit)
}

/// Normalizes a caller-supplied Grok model identifier for catalog lookup.
///
/// Strips leading xAI/Grok provider prefixes (`xai/`, `x-ai/`, `grok/`),
/// trailing `@<digits>[kKmM]?` context-window selectors, and trailing `-build`
/// suffixes on numbered Grok models (preserving `grok-build-0.1`, `grok-build`,
/// and `grok-4.7-build-fast`).
#[must_use]
fn canonical_serving_model(model: &str) -> &str {
    let mut normalized = model.trim();
    while let Some(rest) = ["xai/", "x-ai/", "grok/"]
        .into_iter()
        .find_map(|prefix| strip_prefix_ignore_ascii_case(normalized, prefix))
    {
        normalized = rest.trim_start();
    }
    if let Some((head, suffix)) = normalized.rsplit_once('@')
        && !head.is_empty()
        && is_context_window_suffix(suffix)
    {
        normalized = head;
    }
    if let Some(stem) = strip_suffix_ignore_ascii_case(normalized, "-build")
        && starts_with_numbered_grok(stem)
    {
        normalized = stem;
    }
    normalized
}

fn find_entry(model: &str) -> Option<&'static GrokModelEntry> {
    let normalized = canonical_serving_model(model);
    GROK_CATALOG
        .iter()
        .find(|entry| entry.matches_name(normalized))
}

#[must_use]
pub fn canonical_model(model: &str) -> Option<&'static str> {
    find_entry(model).map(|entry| entry.profile.canonical_model)
}

/// Resolves wire normalization facts for a Grok model ID or alias after
/// stripping xAI/Grok prefixes, context-window suffixes, and `-build` tags.
#[must_use]
pub fn profile(model: &str) -> Option<GrokModelProfile> {
    find_entry(model).map(|entry| entry.profile)
}

/// Whether a model name is attempting to address the Grok catalog.
#[must_use]
pub fn is_grok_model(model: &str) -> bool {
    let normalized = canonical_serving_model(model);
    normalized.eq_ignore_ascii_case("composer-2.5")
        || normalized
            .get(..4)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("grok"))
}

#[must_use]
pub fn canonical_image_model(model: &str, action: ImageAction) -> Option<&'static str> {
    let entry = find_entry(model)?;
    let GrokModality::Image { supports_generate } = entry.profile.modality else {
        return None;
    };
    let supported = match action {
        ImageAction::Generate => supports_generate,
        ImageAction::Edit => true,
    };
    supported.then_some(entry.profile.canonical_model)
}

#[must_use]
pub fn is_image_model(model: &str) -> bool {
    find_entry(model)
        .is_some_and(|entry| matches!(entry.profile.modality, GrokModality::Image { .. }))
}

/// Exact canonical Grok Images SKUs with a verified native image-generation count contract.
#[must_use]
pub fn is_verified_generate_image_model(model: &str) -> bool {
    GROK_CATALOG.iter().any(|entry| {
        entry.profile.canonical_model == model
            && matches!(
                entry.profile.modality,
                GrokModality::Image {
                    supports_generate: true
                }
            )
    })
}

/// Exact canonical Grok Images SKUs with a verified native image-edit count contract.
#[must_use]
pub fn is_verified_edit_image_model(model: &str) -> bool {
    GROK_CATALOG.iter().any(|entry| {
        entry.profile.canonical_model == model
            && matches!(entry.profile.modality, GrokModality::Image { .. })
    })
}

#[must_use]
pub fn is_video_model(model: &str) -> bool {
    find_entry(model).is_some_and(|entry| entry.profile.modality == GrokModality::Video)
}

pub(crate) fn facts(model: &str) -> Option<Capabilities> {
    let profile = profile(model)?;
    let levels: &[&str] = if profile.rejects_reasoning || profile.modality != GrokModality::Text {
        &[]
    } else if profile.supports_xhigh_reasoning_effort {
        &["low", "medium", "high", "xhigh"]
    } else {
        &["low", "medium", "high"]
    };
    Some(Capabilities {
        reasoning_efforts: Some(EffortLevels::known(levels)),
        ..Capabilities::default()
    })
}

/// Grok rejects `minimal` and `max`. Whether a model takes `xhigh` is only
/// known from its profile.
pub(crate) fn effort(model: &str, label: &str) -> Option<EffortFit> {
    let profile = profile(model);
    if profile.is_none() && !is_grok_model(model) {
        return None;
    }
    if profile.is_some_and(|p| p.rejects_reasoning || p.modality != GrokModality::Text) {
        return Some(EffortFit::Unsupported);
    }
    let level = match label {
        "minimal" | "low" => "low",
        "medium" => "medium",
        "high" | "max" | "ultra" => "high",
        "xhigh" if profile.is_some_and(|p| !p.supports_xhigh_reasoning_effort) => "high",
        "xhigh" => "xhigh",
        _ => return Some(EffortFit::Unknown),
    };
    Some(EffortFit::from_rule(label, level, profile.is_some()))
}
