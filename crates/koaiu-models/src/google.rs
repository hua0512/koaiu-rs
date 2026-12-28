//! Google Gemini and Antigravity model catalogs, thinking contracts, and limits.

use crate::{Capabilities, EffortFit, EffortLevels};

const STANDARD_1M_LIMITS: GeminiModelLimits = GeminiModelLimits {
    input_tokens: 1_048_576,
    output_tokens: 65_536,
    combined_tokens: None,
};

const SHARED_1M_LIMITS: GeminiModelLimits = GeminiModelLimits {
    input_tokens: 1_048_576,
    output_tokens: 65_536,
    combined_tokens: Some(1_048_576),
};

const LEVELS_LOW_HIGH: &[&str] = &["low", "high"];
const LEVELS_LOW_MEDIUM_HIGH: &[&str] = &["low", "medium", "high"];
const LEVELS_MINIMAL_TO_HIGH: &[&str] = &["minimal", "low", "medium", "high"];
const LEVELS_LOW_TO_XHIGH: &[&str] = &["low", "medium", "high", "xhigh"];
const LEVELS_MINIMAL_TO_XHIGH: &[&str] = &["minimal", "low", "medium", "high", "xhigh"];

const BUDGET_25_PRO: GeminiThinkingMode = GeminiThinkingMode::Budget {
    min: 128,
    max: 32_768,
    allow_zero: false,
};
const BUDGET_25_FLASH: GeminiThinkingMode = GeminiThinkingMode::Budget {
    min: 0,
    max: 24_576,
    allow_zero: true,
};
const BUDGET_25_FLASH_LITE: GeminiThinkingMode = GeminiThinkingMode::Budget {
    min: 512,
    max: 24_576,
    allow_zero: true,
};

/// Documented provider token ceilings for a native Gemini SKU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeminiModelLimits {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub combined_tokens: Option<u64>,
}

/// Wire thinking contract supported by a pinned Gemini model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeminiThinkingMode {
    /// Explicit token budget (`thinkingBudget`); `allow_zero` permits `0` (`none`).
    Budget {
        min: i64,
        max: i64,
        allow_zero: bool,
    },
    /// Discrete `thinkingLevel` labels accepted by the model.
    Levels(&'static [&'static str]),
}

/// Resolved Gemini `thinkingConfig` fields produced from compatibility intent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedGeminiThinking {
    pub include_thoughts: bool,
    pub thinking_budget: Option<i64>,
    pub thinking_level: Option<&'static str>,
}

impl GeminiThinkingMode {
    /// Resolves a compatibility effort label and/or nonnegative token budget
    /// against this model's wire thinking contract.
    #[must_use]
    pub fn resolve(
        self,
        effort: Option<&str>,
        budget: Option<i64>,
    ) -> Option<ResolvedGeminiThinking> {
        match self {
            Self::Budget {
                min,
                max,
                allow_zero,
            } => {
                let requested = match effort {
                    Some(effort) if effort.eq_ignore_ascii_case("none") => 0,
                    Some(effort) if effort.eq_ignore_ascii_case("minimal") => {
                        if allow_zero {
                            0
                        } else {
                            min
                        }
                    }
                    Some(effort) if effort.eq_ignore_ascii_case("low") => 1_024,
                    Some(effort) if effort.eq_ignore_ascii_case("medium") => 4_096,
                    Some(effort) if effort.eq_ignore_ascii_case("high") => 10_240,
                    Some(effort)
                        if effort.eq_ignore_ascii_case("xhigh")
                            || effort.eq_ignore_ascii_case("max") =>
                    {
                        max
                    }
                    Some(_) => return None,
                    None => budget.unwrap_or(-1),
                };
                if requested != -1
                    && ((requested != 0 && requested < min)
                        || requested > max
                        || (requested == 0 && !allow_zero))
                {
                    return None;
                }
                Some(ResolvedGeminiThinking {
                    include_thoughts: requested != 0,
                    thinking_budget: Some(requested),
                    thinking_level: None,
                })
            }
            Self::Levels(levels) => {
                let requested = effort.or_else(|| budget.and_then(thinking_budget_effort));
                let thinking_level = match requested {
                    Some(requested) => Some(
                        levels
                            .iter()
                            .copied()
                            .find(|allowed| allowed.eq_ignore_ascii_case(requested))?,
                    ),
                    None => None,
                };
                Some(ResolvedGeminiThinking {
                    include_thoughts: true,
                    thinking_budget: None,
                    thinking_level,
                })
            }
        }
    }
}

/// Vertex endpoint availability constraint for a publisher Gemini SKU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexRegionScope {
    /// Regional or global endpoints only; unavailable on `us`/`eu` multi-region endpoints.
    Default,
    /// Available on `us`/`eu` multi-region endpoints in addition to regional/global endpoints.
    MultiRegion,
    /// Available only on `global`, `us`, or `eu` endpoints.
    GlobalOrMultiRegionOnly,
}

/// Synchronous generation limits and thinking levels of published Gemini 4 text models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemini4Profile {
    pub display_name: &'static str,
    pub thinking_levels: &'static [&'static str],
    pub max_buffered_output_tokens: u64,
    pub context_window: u64,
    pub max_output_tokens: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemini4ValidationError {
    MaxOutputTokensExceeded,
    InvalidCandidateCount,
    ExplicitCacheUnsupported,
    UnsupportedThinkingConfig,
}

impl Gemini4ValidationError {
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::MaxOutputTokensExceeded => {
                "maxOutputTokens exceeds the selected Gemini model's foreground limit"
            }
            Self::InvalidCandidateCount => "the selected Gemini model requires one candidate",
            Self::ExplicitCacheUnsupported => {
                "the selected Gemini model supports implicit caching only"
            }
            Self::UnsupportedThinkingConfig => {
                "unsupported thinking configuration for the selected Gemini model"
            }
        }
    }
}

impl std::fmt::Display for Gemini4ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for Gemini4ValidationError {}

impl Gemini4Profile {
    /// Validates parsed foreground GenerateContent parameters against this model's limits.
    pub fn validate_foreground_limits(
        &self,
        max_output_tokens: Option<Option<u64>>,
        candidate_count: Option<Option<u64>>,
        has_cached_content: bool,
        has_thinking_budget: bool,
        thinking_level: Option<Option<&str>>,
        streaming: bool,
    ) -> Result<(), Gemini4ValidationError> {
        let cap = if streaming {
            self.max_output_tokens
        } else {
            self.max_buffered_output_tokens
        };
        if max_output_tokens.is_some_and(|n| n.is_none_or(|n| n == 0 || n > cap)) {
            return Err(Gemini4ValidationError::MaxOutputTokensExceeded);
        }
        if candidate_count.is_some_and(|n| n != Some(1)) {
            return Err(Gemini4ValidationError::InvalidCandidateCount);
        }
        if has_cached_content {
            return Err(Gemini4ValidationError::ExplicitCacheUnsupported);
        }
        if has_thinking_budget
            || thinking_level.is_some_and(|level| {
                level.is_none_or(|level| {
                    !self
                        .thinking_levels
                        .iter()
                        .any(|allowed| allowed.eq_ignore_ascii_case(level))
                })
            })
        {
            return Err(Gemini4ValidationError::UnsupportedThinkingConfig);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntigravityGeminiFamily {
    Flash,
    Pro,
    Argon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AntigravityGeminiSpec {
    pub base: &'static str,
    pub family: AntigravityGeminiFamily,
    pub supplied_variant: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AntigravityGeminiModelError {
    #[error("unsupported Antigravity Gemini variant")]
    UnsupportedVariant,
    #[error("the requested Antigravity model does not support this thinking effort")]
    UnsupportedThinkingEffort,
}

#[derive(Clone, Copy)]
struct Gemini4Foreground {
    display_name: &'static str,
    max_buffered_output_tokens: u64,
}

#[derive(Clone, Copy)]
struct GeminiModelEntry {
    id: &'static str,
    thinking: Option<GeminiThinkingMode>,
    limits: Option<GeminiModelLimits>,
    explicit_cache: bool,
    native_image: bool,
    decision: bool,
    live: bool,
    vertex_region: VertexRegionScope,
    antigravity_family: Option<AntigravityGeminiFamily>,
    gemini4: Option<Gemini4Foreground>,
}

impl GeminiModelEntry {
    const fn new(id: &'static str) -> Self {
        Self {
            id,
            thinking: None,
            limits: None,
            explicit_cache: false,
            native_image: false,
            decision: false,
            live: false,
            vertex_region: VertexRegionScope::Default,
            antigravity_family: None,
            gemini4: None,
        }
    }

    const fn levels(mut self, levels: &'static [&'static str]) -> Self {
        self.thinking = Some(GeminiThinkingMode::Levels(levels));
        self
    }

    const fn budget(mut self, mode: GeminiThinkingMode) -> Self {
        self.thinking = Some(mode);
        self
    }

    const fn limits(mut self, limits: GeminiModelLimits) -> Self {
        self.limits = Some(limits);
        self
    }

    const fn explicit_cache(mut self) -> Self {
        self.explicit_cache = true;
        self
    }

    const fn native_image(mut self) -> Self {
        self.native_image = true;
        self
    }

    const fn decision(mut self) -> Self {
        self.decision = true;
        self
    }

    const fn live(mut self) -> Self {
        self.live = true;
        self
    }

    const fn vertex_region(mut self, scope: VertexRegionScope) -> Self {
        self.vertex_region = scope;
        self
    }

    const fn antigravity(mut self, family: AntigravityGeminiFamily) -> Self {
        self.antigravity_family = Some(family);
        self
    }

    const fn gemini4(
        mut self,
        display_name: &'static str,
        max_buffered_output_tokens: u64,
    ) -> Self {
        self.limits = Some(SHARED_1M_LIMITS);
        self.gemini4 = Some(Gemini4Foreground {
            display_name,
            max_buffered_output_tokens,
        });
        self
    }
}

/// Canonical per-model facts for known Gemini SKUs across Developer API,
/// Vertex AI, and Antigravity.
const GEMINI_CATALOG: &[GeminiModelEntry] = &[
    // Gemini 4
    GeminiModelEntry::new("gemini-4-carbon")
        .levels(LEVELS_LOW_MEDIUM_HIGH)
        .gemini4("Gemini 4 Carbon", 32_768)
        .vertex_region(VertexRegionScope::GlobalOrMultiRegionOnly),
    GeminiModelEntry::new("gemini-4-hydrogen")
        .levels(LEVELS_LOW_TO_XHIGH)
        .gemini4("Gemini 4 Hydrogen", 65_536)
        .vertex_region(VertexRegionScope::GlobalOrMultiRegionOnly),
    GeminiModelEntry::new("gemini-4-argon")
        .levels(LEVELS_LOW_MEDIUM_HIGH)
        .gemini4("Gemini 4 Argon", 32_768)
        .vertex_region(VertexRegionScope::MultiRegion)
        .antigravity(AntigravityGeminiFamily::Argon),
    GeminiModelEntry::new("gemini-4-argon-cyber-permissive").levels(LEVELS_LOW_MEDIUM_HIGH),
    GeminiModelEntry::new("gemini-4-neon")
        .levels(LEVELS_LOW_TO_XHIGH)
        .limits(SHARED_1M_LIMITS)
        .vertex_region(VertexRegionScope::MultiRegion),
    GeminiModelEntry::new("gemini-helium")
        .levels(LEVELS_MINIMAL_TO_XHIGH)
        .limits(SHARED_1M_LIMITS)
        .vertex_region(VertexRegionScope::GlobalOrMultiRegionOnly),
    // Gemini 3.x text
    GeminiModelEntry::new("gemini-3.8-flash")
        .levels(LEVELS_LOW_MEDIUM_HIGH)
        .limits(STANDARD_1M_LIMITS)
        .vertex_region(VertexRegionScope::MultiRegion)
        .antigravity(AntigravityGeminiFamily::Flash),
    GeminiModelEntry::new("gemini-3.7-flash")
        .levels(LEVELS_LOW_MEDIUM_HIGH)
        .vertex_region(VertexRegionScope::MultiRegion)
        .antigravity(AntigravityGeminiFamily::Flash),
    GeminiModelEntry::new("gemini-3.6-flash")
        .levels(LEVELS_MINIMAL_TO_HIGH)
        .vertex_region(VertexRegionScope::MultiRegion)
        .antigravity(AntigravityGeminiFamily::Flash),
    GeminiModelEntry::new("gemini-3.5-flash")
        .levels(LEVELS_MINIMAL_TO_HIGH)
        .vertex_region(VertexRegionScope::MultiRegion),
    GeminiModelEntry::new("gemini-3.5-flash-lite")
        .levels(LEVELS_MINIMAL_TO_HIGH)
        .limits(STANDARD_1M_LIMITS)
        .vertex_region(VertexRegionScope::MultiRegion),
    GeminiModelEntry::new("gemini-3.1-pro")
        .levels(LEVELS_LOW_MEDIUM_HIGH)
        .antigravity(AntigravityGeminiFamily::Pro),
    GeminiModelEntry::new("gemini-3.1-pro-preview").levels(LEVELS_LOW_MEDIUM_HIGH),
    GeminiModelEntry::new("gemini-3.1-pro-preview-customtools").levels(LEVELS_LOW_MEDIUM_HIGH),
    GeminiModelEntry::new("gemini-3.1-flash-lite")
        .levels(LEVELS_MINIMAL_TO_HIGH)
        .vertex_region(VertexRegionScope::MultiRegion),
    GeminiModelEntry::new("gemini-3.1-flash-lite-preview").levels(LEVELS_MINIMAL_TO_HIGH),
    GeminiModelEntry::new("gemini-3-pro").antigravity(AntigravityGeminiFamily::Pro),
    GeminiModelEntry::new("gemini-3-pro-preview").levels(LEVELS_LOW_HIGH),
    GeminiModelEntry::new("gemini-3-flash").levels(LEVELS_MINIMAL_TO_HIGH),
    GeminiModelEntry::new("gemini-3-flash-preview").levels(LEVELS_MINIMAL_TO_HIGH),
    // Gemini 2.5 text
    GeminiModelEntry::new("gemini-2.5-pro")
        .budget(BUDGET_25_PRO)
        .limits(STANDARD_1M_LIMITS)
        .explicit_cache(),
    GeminiModelEntry::new("gemini-2.5-flash")
        .budget(BUDGET_25_FLASH)
        .limits(STANDARD_1M_LIMITS)
        .explicit_cache(),
    GeminiModelEntry::new("gemini-2.5-flash-lite")
        .budget(BUDGET_25_FLASH_LITE)
        .limits(STANDARD_1M_LIMITS)
        .explicit_cache(),
    // Native Gemini image models
    GeminiModelEntry::new("gemini-3.1-flash-image")
        .native_image()
        .vertex_region(VertexRegionScope::MultiRegion),
    GeminiModelEntry::new("gemini-3-pro-image").native_image(),
    // Native Gemini Decisions API models (`POST /v1beta/decisions` & Vertex AI)
    GeminiModelEntry::new("gemini-decision-1")
        .decision()
        .limits(GeminiModelLimits {
            input_tokens: 262_144,
            output_tokens: 0,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-decision-2")
        .decision()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 262_144,
            output_tokens: 0,
            combined_tokens: None,
        }),
    // Native Gemini Live bidirectional WebSocket (`BidiGenerateContent`) models
    GeminiModelEntry::new("gemini-4-live")
        .live()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 65_536,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-4-live-translate")
        .live()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 16_384,
            output_tokens: 32_768,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-3.8-live")
        .live()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 65_536,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-3.8-live-extended-thinking")
        .live()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 65_536,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-3.5-transcribe-live")
        .live()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 65_536,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-3.5-live-translate-preview")
        .live()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 16_384,
            output_tokens: 32_768,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-3.1-flash-live")
        .live()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 65_536,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-3.1-flash-live-preview")
        .live()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 65_536,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-transcribe-live-1")
        .live()
        .vertex_region(VertexRegionScope::MultiRegion)
        .limits(GeminiModelLimits {
            input_tokens: 32_768,
            output_tokens: 8_192,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-live-1")
        .live()
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 65_536,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-live-duplex-1")
        .live()
        .limits(GeminiModelLimits {
            input_tokens: 1_048_576,
            output_tokens: 65_536,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-live-2.5-flash-native-audio")
        .live()
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 8_192,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-live-2.5-flash-preview-native-audio")
        .live()
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 8_192,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-2.5-flash-native-audio-latest")
        .live()
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 8_192,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-2.5-flash-native-audio-preview-09-2025")
        .live()
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 8_192,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-2.5-flash-native-audio-preview-12-2025")
        .live()
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 8_192,
            combined_tokens: None,
        }),
    GeminiModelEntry::new("gemini-robotics-er-2-streaming-preview")
        .live()
        .limits(GeminiModelLimits {
            input_tokens: 131_072,
            output_tokens: 65_536,
            combined_tokens: None,
        }),
];

/// Older image models of which this module states only the kind. They have no
/// catalog entry, because an entry also answers for identity, regions and
/// image operations. `PROVENANCE.md` has the evidence.
const OTHER_NATIVE_IMAGE_IDS: &[&str] = &[
    "gemini-2.5-flash-image",
    "gemini-3-pro-image-preview",
    "gemini-3.1-flash-image-preview",
];

fn find_entry(model: &str) -> Option<&'static GeminiModelEntry> {
    GEMINI_CATALOG.iter().find(|entry| entry.id == model)
}

/// Strips a leading `models/` resource prefix from a Gemini model identifier.
#[must_use]
pub fn strip_models_prefix(model: &str) -> &str {
    model.strip_prefix("models/").unwrap_or(model)
}

/// Whether `model` names a Gemini GenerateContent model ID (bare or `models/`-prefixed),
/// as distinct from non-Gemini models served over Gemini/Antigravity wire (such as Claude).
#[must_use]
pub fn is_gemini_model(model: &str) -> bool {
    strip_models_prefix(model).starts_with("gemini-")
}

/// Whether `model` belongs to the Gemini 4 Argon family.
#[must_use]
pub fn is_gemini4_argon(model: &str) -> bool {
    model.starts_with("gemini-4-argon")
}

#[must_use]
pub fn gemini4_profile(model: &str) -> Option<Gemini4Profile> {
    let entry = find_entry(model)?;
    let foreground = entry.gemini4?;
    let limits = entry.limits?;
    let GeminiThinkingMode::Levels(thinking_levels) = entry.thinking? else {
        return None;
    };
    Some(Gemini4Profile {
        display_name: foreground.display_name,
        thinking_levels,
        max_buffered_output_tokens: foreground.max_buffered_output_tokens,
        context_window: limits.input_tokens,
        max_output_tokens: limits.output_tokens,
    })
}

/// Pinned thinking contract for `model`, including dated/preview Gemini 2.5 text snapshots.
#[must_use]
pub fn thinking_mode(model: &str) -> Option<GeminiThinkingMode> {
    let model = strip_models_prefix(model);
    if let Some(thinking) = find_entry(model).and_then(|entry| entry.thinking) {
        return Some(thinking);
    }
    if model.contains("-image") || model.contains("-tts") {
        return None;
    }
    if model.starts_with("gemini-2.5-pro-") {
        Some(BUDGET_25_PRO)
    } else if model.starts_with("gemini-2.5-flash-lite-") {
        Some(BUDGET_25_FLASH_LITE)
    } else if model.starts_with("gemini-2.5-flash-") {
        Some(BUDGET_25_FLASH)
    } else {
        None
    }
}

/// Maps a fixed nonnegative Gemini `thinkingBudget` to its canonical effort label.
/// Negative/dynamic budgets (such as `-1`) have no fixed effort band and return `None`.
#[must_use]
pub const fn thinking_budget_effort(budget: i64) -> Option<&'static str> {
    match budget {
        0 => Some("none"),
        1..=1024 => Some("low"),
        1025..=8192 => Some("medium"),
        8193.. => Some("high"),
        _ => None,
    }
}

/// Whether the catalog supports image operations with `model`.
pub(crate) fn supports_image_actions(model: &str) -> bool {
    find_entry(model).is_some_and(|entry| entry.native_image)
}

/// Whether `model` is the exact, bare ID of a Gemini model with native image
/// output. This includes the older `gemini-2.5-flash-image`,
/// `gemini-3-pro-image-preview` and `gemini-3.1-flash-image-preview`.
///
/// It says nothing about availability, prices, regions or text replies, nor
/// whether two IDs name the same model. For the names that this crate supports
/// in image operations, use
/// [`normalize_supported_image_model`](crate::normalize_supported_image_model).
#[must_use]
pub fn is_native_image_model(model: &str) -> bool {
    supports_image_actions(model) || OTHER_NATIVE_IMAGE_IDS.contains(&model)
}

/// Text and multimodal model identifiers in catalog order. Excludes
/// Decisions, Live and image generation.
pub fn text_models() -> impl Iterator<Item = &'static str> {
    GEMINI_CATALOG
        .iter()
        .filter(|entry| !entry.decision && !entry.live && !entry.native_image)
        .map(|entry| entry.id)
}

/// Strips a `models/` or full Vertex `.../models/` resource prefix from a Gemini model ID.
#[must_use]
pub fn bare_gemini_model_id(model: &str) -> &str {
    let trimmed = model.trim();
    trimmed
        .rsplit_once("/models/")
        .map(|(_, tail)| tail)
        .unwrap_or_else(|| strip_models_prefix(trimmed))
}

/// Whether `model` identifies a Gemini Decisions API model (`gemini-decision-1`,
/// `gemini-decision-2`, bare or resource-qualified).
#[must_use]
pub fn is_decision_model(model: &str) -> bool {
    let bare = bare_gemini_model_id(model);
    find_entry(bare).is_some_and(|entry| entry.decision)
}

/// Whether `model` identifies a Gemini Live bidirectional WebSocket
/// (`BidiGenerateContent`) model (bare or resource-qualified).
#[must_use]
pub fn is_live_model(model: &str) -> bool {
    let bare = bare_gemini_model_id(model);
    if find_entry(bare).is_some_and(|entry| entry.live) {
        return true;
    }
    let lower = crate::ingress::lowercase(bare);
    lower.starts_with("gemini-")
        && (lower.starts_with("gemini-live-")
            || lower.ends_with("-live")
            || lower.contains("-live-")
            || lower.contains("-native-audio"))
}

#[must_use]
pub fn supports_explicit_cache(model: &str) -> bool {
    find_entry(model).is_some_and(|entry| entry.explicit_cache)
}

/// Exact Gemini SKUs whose provider input and output limits are documented.
#[must_use]
pub fn model_token_limits(model: &str) -> Option<GeminiModelLimits> {
    find_entry(bare_gemini_model_id(model)).and_then(|entry| entry.limits)
}

fn strip_three_digit_revision(model: &str) -> &str {
    if let Some((head, tail)) = model.rsplit_once('-')
        && tail.len() == 3
        && tail.bytes().all(|b| b.is_ascii_digit())
    {
        return head;
    }
    model
}

/// Canonical model identifier when a caller passes a
/// resource-qualified Gemini name (`models/...`, `publishers/google/models/...`,
/// or `projects/.../locations/.../publishers/google/models/...`) or a 3-digit
/// publisher revision (`gemini-2.5-flash-lite-001`).
#[must_use]
pub fn canonical_model(model: &str) -> Option<&'static str> {
    let bare = bare_gemini_model_id(model);
    find_entry(bare)
        .or_else(|| find_entry(strip_three_digit_revision(bare)))
        .map(|entry| entry.id)
}

#[must_use]
pub fn vertex_region_scope(model: &str) -> VertexRegionScope {
    let bare = bare_gemini_model_id(model);
    if let Some(entry) = find_entry(bare).or_else(|| find_entry(strip_three_digit_revision(bare))) {
        return entry.vertex_region;
    }
    VertexRegionScope::Default
}

/// Effective public Google Developer API model on the given date.
#[must_use]
pub fn developer_replacement_on(model: &str, date: jiff::civil::Date) -> Option<&'static str> {
    if date < jiff::civil::Date::new(2026, 12, 1).expect("published alias cutover") {
        return None;
    }
    match model {
        "gemini-2.5-pro" => Some("gemini-3.8-flash"),
        "gemini-2.5-flash" => Some("gemini-3.5-flash-lite"),
        _ => None,
    }
}

const ANTIGRAVITY_GEMINI_TIER_SUFFIXES: &[&str] = &[
    "-minimal", "-low", "-medium", "-high", "-xhigh", "-max", "-tiered",
];

fn strip_models_prefix_ci(model: &str) -> &str {
    if model
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("models/"))
    {
        &model[7..]
    } else {
        model
    }
}

fn strip_suffix_ci<'a>(value: &'a str, suffix: &str) -> Option<&'a str> {
    let prefix_len = value.len().checked_sub(suffix.len())?;
    let tail = value.get(prefix_len..)?;
    tail.eq_ignore_ascii_case(suffix)
        .then_some(&value[..prefix_len])
}

fn strip_gemini_preview_ci(model: &str) -> &str {
    if !model
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("gemini-"))
    {
        return model;
    }
    strip_suffix_ci(model, "-preview")
        .filter(|base| base.len() > 7)
        .unwrap_or(model)
}

fn canonical_antigravity_sent_base(sent: &str) -> &str {
    if sent.eq_ignore_ascii_case("gemini-pro-agent") {
        return "gemini-3.1-pro";
    }
    for suffix in ANTIGRAVITY_GEMINI_TIER_SUFFIXES {
        if let Some(candidate) = strip_suffix_ci(sent, suffix)
            && let Some(entry) = GEMINI_CATALOG
                .iter()
                .find(|entry| entry.id.eq_ignore_ascii_case(candidate))
        {
            return strip_gemini_preview_ci(entry.id);
        }
    }
    strip_gemini_preview_ci(sent)
}

/// Whether an Antigravity `modelVersion` matches the requested model ID,
/// accounting for `models/` prefixes, `-preview` suffixes, `gemini-pro-agent`,
/// and thinking-tier suffixes on known Gemini catalog SKUs.
#[must_use]
pub fn antigravity_response_model_matches_sent(sent_model: &str, response_model: &str) -> bool {
    let sent = strip_models_prefix_ci(sent_model);
    let response = strip_models_prefix_ci(response_model);
    if sent.trim().is_empty() || response.trim().is_empty() {
        return false;
    }
    if sent.eq_ignore_ascii_case(response) {
        return true;
    }
    canonical_antigravity_sent_base(sent).eq_ignore_ascii_case(strip_gemini_preview_ci(response))
}

pub fn parse_antigravity_gemini_model(
    model: &str,
) -> Result<Option<AntigravityGeminiSpec>, AntigravityGeminiModelError> {
    let model = match strip_models_prefix(model) {
        "gemini-3-pro-preview" => "gemini-3-pro",
        "gemini-3.1-pro-preview" => "gemini-3.1-pro",
        other => other,
    };
    let (base, supplied_variant) = if model == "gemini-pro-agent" {
        ("gemini-3.1-pro", Some("high"))
    } else {
        [
            ("-low", "low"),
            ("-medium", "medium"),
            ("-high", "high"),
            ("-tiered", "tiered"),
        ]
        .into_iter()
        .find_map(|(suffix, variant)| model.strip_suffix(suffix).map(|base| (base, Some(variant))))
        .unwrap_or((model, None))
    };

    if let Some((base, family)) = GEMINI_CATALOG
        .iter()
        .filter_map(|entry| Some((entry.id, entry.antigravity_family?)))
        .find(|(known, _)| *known == base)
    {
        return Ok(Some(AntigravityGeminiSpec {
            base,
            family,
            supplied_variant,
        }));
    }
    if GEMINI_CATALOG.iter().any(|entry| {
        entry.antigravity_family.is_some()
            && model
                .strip_prefix(entry.id)
                .is_some_and(|suffix| suffix.starts_with('-'))
    }) {
        return Err(AntigravityGeminiModelError::UnsupportedVariant);
    }
    Ok(None)
}

impl AntigravityGeminiSpec {
    /// Whether the caller ID already pins an Antigravity tier suffix or alias
    /// (`-low`, `-medium`, `-high`, `-tiered`, or `gemini-pro-agent`).
    #[must_use]
    pub const fn is_tier_encoded(self) -> bool {
        self.supplied_variant.is_some()
    }

    /// Fixed effort encoded directly in a pinned variant ID (e.g. `gemini-pro-agent` → `"high"`).
    /// Returns `None` for bare base IDs and `-tiered` models.
    #[must_use]
    pub fn fixed_variant_effort(self) -> Option<&'static str> {
        self.supplied_variant.filter(|variant| *variant != "tiered")
    }

    /// Resolves the target model ID and effective effort from a caller-requested effort.
    pub fn resolve_target(
        self,
        requested_effort: Option<&str>,
        has_thinking_budget: bool,
    ) -> Result<(String, Option<&'static str>), AntigravityGeminiModelError> {
        let effort = requested_effort.unwrap_or_else(|| self.supplied_variant.unwrap_or("high"));
        let variant = if effort == "none" { "low" } else { effort };
        if !matches!(variant, "low" | "medium" | "high" | "tiered")
            || (self.family == AntigravityGeminiFamily::Pro && !matches!(variant, "low" | "high"))
            || (self.family == AntigravityGeminiFamily::Argon
                && (!matches!(effort, "low" | "medium" | "high") || has_thinking_budget))
            || self
                .supplied_variant
                .is_some_and(|supplied| supplied != "tiered" && supplied != variant)
        {
            return Err(AntigravityGeminiModelError::UnsupportedThinkingEffort);
        }
        let target = if self.base == "gemini-3.1-pro" && variant == "high" {
            "gemini-pro-agent".to_owned()
        } else {
            format!(
                "{}-{}",
                self.base,
                self.supplied_variant
                    .filter(|variant| *variant == "tiered")
                    .unwrap_or(variant)
            )
        };
        let effective_effort = match effort {
            "none" => Some("none"),
            "low" => Some("low"),
            "medium" => Some("medium"),
            "high" => Some("high"),
            "tiered" => None,
            _ => unreachable!("effort checked above"),
        };
        Ok((target, effective_effort))
    }
}

pub(crate) fn facts(model: &str) -> Option<Capabilities> {
    let model = bare_gemini_model_id(model);
    let thinking = thinking_mode(model);
    let limits = model_token_limits(model);
    if thinking.is_none() && limits.is_none() {
        return None;
    }
    Some(Capabilities {
        reasoning: thinking.map(|_| true),
        reasoning_efforts: match thinking {
            Some(GeminiThinkingMode::Levels(levels)) => Some(EffortLevels::known(levels)),
            _ => None,
        },
        ..Capabilities::limits(
            limits.and_then(|limits| limits.combined_tokens),
            limits.map(|limits| limits.input_tokens),
            limits.map(|limits| limits.output_tokens),
        )
    })
}

pub(crate) fn effort(model: &str, label: &str) -> Option<EffortFit> {
    match thinking_mode(bare_gemini_model_id(model))? {
        GeminiThinkingMode::Levels(levels) => Some(EffortFit::from_levels(label, levels)),
        GeminiThinkingMode::Budget { .. } => None,
    }
}
