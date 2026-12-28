//! Canonical ByteDance Seedance (video), Seedream (image), and Doubao model catalog.

use crate::ImageAction;
use crate::ingress::final_model_segment;

/// Normalized video resolution tier used by Seedance token-bound estimation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum SeedanceResolution {
    P480,
    P720,
    P1080,
}

impl SeedanceResolution {
    /// Conservative upper-bound pixel area (width × height) across all supported
    /// Ark aspect ratios for this resolution tier.
    #[must_use]
    const fn max_pixel_area(self) -> u64 {
        match self {
            // Covers 16:9 (864×480), 4:3, 1:1, 21:9, and portrait counterparts.
            Self::P480 => 460_800,
            // Covers 16:9 (1280×720), 4:3 (1112×834), 1:1 (960×960), etc.
            Self::P720 => 960_000,
            // Covers 16:9 (1920×1080), 4:3 (1664×1248), 1:1 (1440×1440), etc.
            Self::P1080 => 2_150_400,
        }
    }
}

/// Documented capabilities and token limits for one Seedance video model family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeedanceVideoProfile {
    pub canonical_model: &'static str,
    pub display_name: &'static str,
    pub max_duration_secs: u64,
    pub default_duration_secs: u64,
    pub min_frames: u64,
    pub max_frames: u64,
    pub fps: u64,
    pub max_resolution: SeedanceResolution,
    /// Documented maximum total duration (seconds) across reference video inputs.
    pub max_input_video_secs: Option<u64>,
    pub max_input_videos: usize,
    pub supports_draft: bool,
    pub supports_flex_tier: bool,
    pub supports_audio: bool,
    pub supports_video_input: bool,
}

/// Input parameters for [`SeedanceVideoProfile::estimate_max_completion_tokens`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SeedanceTokenEstimateRequest {
    pub resolution: Option<SeedanceResolution>,
    pub duration_secs: Option<i64>,
    pub frames: Option<i64>,
    pub draft: bool,
    pub is_draft_task_upgrade: bool,
    pub video_input_count: usize,
}

impl SeedanceVideoProfile {
    /// Computes a provably conservative upper bound on Ark's reported
    /// `usage.completion_tokens` using Ark's documented pixel-frame formula:
    /// `ceil((input_video_frames + output_frames) * W * H / 1024)` with a 15%
    /// safety margin covering aspect-ratio padding and `return_last_frame`.
    ///
    /// Returns `None` when the request uses an unsupported modality (such as
    /// `video_url` on a model without bounded video inputs) or out-of-range frames.
    #[must_use]
    pub fn estimate_max_completion_tokens(
        self,
        request: SeedanceTokenEstimateRequest,
    ) -> Option<u64> {
        let has_video_input = request.video_input_count > 0;
        if has_video_input
            && (!self.supports_video_input || request.video_input_count > self.max_input_videos)
        {
            return None;
        }
        if request.draft && !self.supports_draft {
            return None;
        }
        if request.is_draft_task_upgrade && !self.supports_draft {
            return None;
        }

        let effective_resolution = if request.draft {
            SeedanceResolution::P480
        } else {
            let requested = request.resolution.unwrap_or(self.max_resolution);
            if requested > self.max_resolution {
                return None;
            }
            requested
        };

        let output_frames = if let Some(frames) = request.frames {
            if request.duration_secs.is_some() {
                return None;
            }
            let frames = u64::try_from(frames).ok()?;
            if frames < self.min_frames || frames > self.max_frames {
                return None;
            }
            frames
        } else {
            let secs = match request.duration_secs {
                Some(-1) => self.max_duration_secs,
                Some(value) => {
                    let secs = u64::try_from(value).ok()?;
                    if secs == 0 || secs > self.max_duration_secs {
                        return None;
                    }
                    secs
                }
                None if request.is_draft_task_upgrade => self.max_duration_secs,
                None => self.default_duration_secs,
            };
            secs.checked_mul(self.fps)?
        };

        let input_frames = if has_video_input {
            self.max_input_video_secs?.checked_mul(self.fps)?
        } else {
            0
        };

        let output_pixel_frames = u128::from(output_frames)
            .checked_mul(u128::from(effective_resolution.max_pixel_area()))?;
        // Reference video inputs are metered at the input video's resolution, which can
        // reach `self.max_resolution` even when output is `480p` or `draft: true`.
        let input_pixel_frames = u128::from(input_frames)
            .checked_mul(u128::from(self.max_resolution.max_pixel_area()))?;
        let pixel_frames = output_pixel_frames.checked_add(input_pixel_frames)?;
        let base_tokens = pixel_frames.div_ceil(1024);
        // Apply a 15% safety margin for rounding, aspect-ratio variance, and last-frame outputs.
        let conservative = base_tokens.checked_mul(115)?.div_ceil(100);
        u64::try_from(conservative).ok()
    }
}

/// Verified capabilities and wire rules for one Seedream image model family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeedreamImageProfile {
    pub canonical_model: &'static str,
    pub display_name: &'static str,
    pub supports_edit: bool,
    pub max_reference_images: usize,
    /// Legacy SeedEdit 3.0 rejects JSON arrays for `image` and requires a single string.
    pub requires_single_image_string: bool,
    pub supports_sequential: bool,
    pub max_sequential_images: u64,
    pub supports_streaming: bool,
    pub supports_optimize_prompt: bool,
}

/// Static catalog entry for one ByteDance media model family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BytedanceMediaProfile {
    Video(SeedanceVideoProfile),
    Image(SeedreamImageProfile),
}

struct CatalogEntry {
    /// Explicit tier-qualified prefixes matching exact ID or `-<rest>` / `.<rest>` variants.
    prefixes: &'static [&'static str],
    /// Bare family-version prefixes without a tier suffix; match exact ID, `-<digit>...`
    /// date snapshots, or `-latest` so future higher-tier SKUs (e.g. `-ultra`, `-max`)
    /// cannot match limits from another tier.
    bare_snapshot_prefixes: &'static [&'static str],
    profile: BytedanceMediaProfile,
}

const SEEDANCE_2_5: SeedanceVideoProfile = SeedanceVideoProfile {
    canonical_model: "doubao-seedance-2-5",
    display_name: "Doubao Seedance 2.5",
    max_duration_secs: 30,
    default_duration_secs: 5,
    min_frames: 29,
    max_frames: 721,
    fps: 24,
    max_resolution: SeedanceResolution::P1080,
    max_input_video_secs: Some(15),
    max_input_videos: 3,
    supports_draft: true,
    supports_flex_tier: true,
    supports_audio: true,
    supports_video_input: true,
};

const SEEDANCE_2_0: SeedanceVideoProfile = SeedanceVideoProfile {
    canonical_model: "doubao-seedance-2-0",
    display_name: "Doubao Seedance 2.0",
    max_duration_secs: 15,
    default_duration_secs: 5,
    min_frames: 29,
    max_frames: 361,
    fps: 24,
    max_resolution: SeedanceResolution::P1080,
    max_input_video_secs: Some(15),
    max_input_videos: 3,
    supports_draft: false,
    supports_flex_tier: false,
    supports_audio: true,
    supports_video_input: true,
};

const SEEDANCE_1_5_PRO: SeedanceVideoProfile = SeedanceVideoProfile {
    canonical_model: "doubao-seedance-1-5-pro",
    display_name: "Doubao Seedance 1.5 Pro",
    max_duration_secs: 12,
    default_duration_secs: 5,
    min_frames: 29,
    max_frames: 289,
    fps: 24,
    max_resolution: SeedanceResolution::P1080,
    max_input_video_secs: None,
    max_input_videos: 0,
    supports_draft: true,
    supports_flex_tier: true,
    supports_audio: true,
    supports_video_input: false,
};

const SEEDANCE_1_0_PRO: SeedanceVideoProfile = SeedanceVideoProfile {
    canonical_model: "doubao-seedance-1-0-pro",
    display_name: "Doubao Seedance 1.0 Pro",
    max_duration_secs: 12,
    default_duration_secs: 5,
    min_frames: 29,
    max_frames: 289,
    fps: 24,
    max_resolution: SeedanceResolution::P1080,
    max_input_video_secs: None,
    max_input_videos: 0,
    supports_draft: false,
    supports_flex_tier: true,
    supports_audio: false,
    supports_video_input: false,
};

const SEEDANCE_1_0_LITE: SeedanceVideoProfile = SeedanceVideoProfile {
    canonical_model: "doubao-seedance-1-0-lite",
    display_name: "Doubao Seedance 1.0 Lite",
    max_duration_secs: 12,
    default_duration_secs: 5,
    min_frames: 29,
    max_frames: 289,
    fps: 24,
    max_resolution: SeedanceResolution::P1080,
    max_input_video_secs: None,
    max_input_videos: 0,
    supports_draft: false,
    supports_flex_tier: true,
    supports_audio: false,
    supports_video_input: false,
};

const SEEDREAM_5_0_PRO: SeedreamImageProfile = SeedreamImageProfile {
    canonical_model: "doubao-seedream-5-0-pro",
    display_name: "Doubao Seedream 5.0 Pro",
    supports_edit: true,
    max_reference_images: 10,
    requires_single_image_string: false,
    supports_sequential: false,
    max_sequential_images: 1,
    supports_streaming: false,
    supports_optimize_prompt: true,
};

const SEEDREAM_5_0_FLASH: SeedreamImageProfile = SeedreamImageProfile {
    canonical_model: "doubao-seedream-5-0-flash",
    display_name: "Doubao Seedream 5.0 Flash",
    supports_edit: true,
    max_reference_images: 10,
    requires_single_image_string: false,
    supports_sequential: false,
    max_sequential_images: 1,
    supports_streaming: false,
    supports_optimize_prompt: true,
};

const SEEDREAM_5_0_LITE: SeedreamImageProfile = SeedreamImageProfile {
    canonical_model: "doubao-seedream-5-0-lite",
    display_name: "Doubao Seedream 5.0 Lite",
    supports_edit: true,
    max_reference_images: 14,
    requires_single_image_string: false,
    supports_sequential: true,
    max_sequential_images: 15,
    supports_streaming: true,
    supports_optimize_prompt: true,
};

const SEEDREAM_4_5: SeedreamImageProfile = SeedreamImageProfile {
    canonical_model: "doubao-seedream-4-5",
    display_name: "Doubao Seedream 4.5",
    supports_edit: true,
    max_reference_images: 14,
    requires_single_image_string: false,
    supports_sequential: true,
    max_sequential_images: 15,
    supports_streaming: true,
    supports_optimize_prompt: true,
};

const SEEDREAM_4_0: SeedreamImageProfile = SeedreamImageProfile {
    canonical_model: "doubao-seedream-4-0",
    display_name: "Doubao Seedream 4.0",
    supports_edit: true,
    max_reference_images: 14,
    requires_single_image_string: false,
    supports_sequential: true,
    max_sequential_images: 15,
    supports_streaming: true,
    supports_optimize_prompt: true,
};

const SEEDREAM_3_0_T2I: SeedreamImageProfile = SeedreamImageProfile {
    canonical_model: "doubao-seedream-3-0-t2i",
    display_name: "Doubao Seedream 3.0",
    supports_edit: false,
    max_reference_images: 0,
    requires_single_image_string: false,
    supports_sequential: false,
    max_sequential_images: 1,
    supports_streaming: false,
    supports_optimize_prompt: false,
};

const SEEDEDIT_3_0_I2I: SeedreamImageProfile = SeedreamImageProfile {
    canonical_model: "doubao-seededit-3-0-i2i",
    display_name: "Doubao SeedEdit 3.0",
    supports_edit: true,
    max_reference_images: 1,
    requires_single_image_string: true,
    supports_sequential: false,
    max_sequential_images: 1,
    supports_streaming: false,
    supports_optimize_prompt: false,
};

/// Single source of truth for ByteDance Seedance video and Seedream image families.
/// Longer / more specific prefixes precede shorter ones.
const BYTEDANCE_CATALOG: &[CatalogEntry] = &[
    // Seedance video models
    CatalogEntry {
        prefixes: &[],
        bare_snapshot_prefixes: &[
            "doubao-seedance-2-5",
            "doubao-seedance-2.5",
            "dreamina-seedance-2-5",
            "dreamina-seedance-2.5",
            "seedance-2-5",
            "seedance-2.5",
        ],
        profile: BytedanceMediaProfile::Video(SEEDANCE_2_5),
    },
    CatalogEntry {
        prefixes: &[],
        bare_snapshot_prefixes: &[
            "doubao-seedance-2-0",
            "doubao-seedance-2.0",
            "dreamina-seedance-2-0",
            "dreamina-seedance-2.0",
            "seedance-2-0",
            "seedance-2.0",
        ],
        profile: BytedanceMediaProfile::Video(SEEDANCE_2_0),
    },
    CatalogEntry {
        prefixes: &[
            "doubao-seedance-1-5-pro",
            "doubao-seedance-1.5-pro",
            "seedance-1-5-pro",
            "seedance-1.5-pro",
        ],
        bare_snapshot_prefixes: &["doubao-seedance-1-5", "seedance-1-5"],
        profile: BytedanceMediaProfile::Video(SEEDANCE_1_5_PRO),
    },
    CatalogEntry {
        prefixes: &[
            "doubao-seedance-1-0-pro",
            "doubao-seedance-1.0-pro",
            "seedance-1-0-pro",
            "seedance-1.0-pro",
        ],
        bare_snapshot_prefixes: &[],
        profile: BytedanceMediaProfile::Video(SEEDANCE_1_0_PRO),
    },
    CatalogEntry {
        prefixes: &[
            "doubao-seedance-1-0-lite",
            "doubao-seedance-1.0-lite",
            "seedance-1-0-lite",
            "seedance-1.0-lite",
        ],
        bare_snapshot_prefixes: &[],
        profile: BytedanceMediaProfile::Video(SEEDANCE_1_0_LITE),
    },
    // Seedream image models
    CatalogEntry {
        prefixes: &[
            "doubao-seedream-5-0-pro",
            "doubao-seedream-5.0-pro",
            "seedream-5-0-pro",
            "seedream-5.0-pro",
        ],
        bare_snapshot_prefixes: &[],
        profile: BytedanceMediaProfile::Image(SEEDREAM_5_0_PRO),
    },
    CatalogEntry {
        prefixes: &[
            "doubao-seedream-5-0-flash",
            "doubao-seedream-5.0-flash",
            "seedream-5-0-flash",
            "seedream-5.0-flash",
        ],
        bare_snapshot_prefixes: &[],
        profile: BytedanceMediaProfile::Image(SEEDREAM_5_0_FLASH),
    },
    CatalogEntry {
        prefixes: &[
            "doubao-seedream-5-0-lite",
            "doubao-seedream-5.0-lite",
            "seedream-5-0-lite",
            "seedream-5.0-lite",
        ],
        bare_snapshot_prefixes: &[
            "doubao-seedream-5-0",
            "doubao-seedream-5.0",
            "seedream-5-0",
            "seedream-5.0",
        ],
        profile: BytedanceMediaProfile::Image(SEEDREAM_5_0_LITE),
    },
    CatalogEntry {
        prefixes: &[],
        bare_snapshot_prefixes: &[
            "doubao-seedream-4-5",
            "doubao-seedream-4.5",
            "seedream-4-5",
            "seedream-4.5",
        ],
        profile: BytedanceMediaProfile::Image(SEEDREAM_4_5),
    },
    CatalogEntry {
        prefixes: &[],
        bare_snapshot_prefixes: &[
            "doubao-seedream-4-0",
            "doubao-seedream-4.0",
            "seedream-4-0",
            "seedream-4.0",
        ],
        profile: BytedanceMediaProfile::Image(SEEDREAM_4_0),
    },
    CatalogEntry {
        prefixes: &[
            "doubao-seedream-3-0-t2i",
            "doubao-seedream-3.0-t2i",
            "seedream-3-0-t2i",
            "seedream-3.0-t2i",
        ],
        bare_snapshot_prefixes: &[
            "doubao-seedream-3-0",
            "doubao-seedream-3.0",
            "seedream-3-0",
            "seedream-3.0",
        ],
        profile: BytedanceMediaProfile::Image(SEEDREAM_3_0_T2I),
    },
    CatalogEntry {
        prefixes: &[
            "doubao-seededit-3-0",
            "doubao-seededit-3.0",
            "seededit-3-0",
            "seededit-3.0",
        ],
        bare_snapshot_prefixes: &[],
        profile: BytedanceMediaProfile::Image(SEEDEDIT_3_0_I2I),
    },
];

fn matches_versioned_prefix(segment: &str, prefix: &str) -> bool {
    segment == prefix
        || segment
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('-') || rest.starts_with('.'))
}

fn matches_date_or_latest_prefix(segment: &str, prefix: &str) -> bool {
    segment == prefix
        || segment
            .strip_prefix(prefix)
            .and_then(|rest| rest.strip_prefix('-'))
            .is_some_and(|suffix| {
                suffix == "latest" || suffix.as_bytes().first().is_some_and(u8::is_ascii_digit)
            })
}

fn normalized_segment(model: &str) -> Option<std::borrow::Cow<'_, str>> {
    final_model_segment(model).map(crate::ingress::lowercase)
}

/// Resolves the typed media profile for a known Seedance or Seedream model ID.
#[must_use]
fn media_profile(model: &str) -> Option<BytedanceMediaProfile> {
    let segment = normalized_segment(model)?;
    BYTEDANCE_CATALOG.iter().find_map(|entry| {
        (entry
            .prefixes
            .iter()
            .any(|prefix| matches_versioned_prefix(&segment, prefix))
            || entry
                .bare_snapshot_prefixes
                .iter()
                .any(|prefix| matches_date_or_latest_prefix(&segment, prefix)))
        .then_some(entry.profile)
    })
}

/// Resolves the typed video profile for a known Seedance model ID.
#[must_use]
pub fn seedance_profile(model: &str) -> Option<SeedanceVideoProfile> {
    match media_profile(model) {
        Some(BytedanceMediaProfile::Video(profile)) => Some(profile),
        _ => None,
    }
}

/// Resolves the typed image profile for a known Seedream / SeedEdit model ID.
#[must_use]
pub fn seedream_profile(model: &str) -> Option<SeedreamImageProfile> {
    match media_profile(model) {
        Some(BytedanceMediaProfile::Image(profile)) => Some(profile),
        _ => None,
    }
}

/// Whether `model` identifies a ByteDance Seedance video model.
#[must_use]
pub fn is_seedance_model(model: &str) -> bool {
    if seedance_profile(model).is_some() {
        return true;
    }
    normalized_segment(model).is_some_and(|segment| {
        segment.starts_with("doubao-seedance-")
            || segment.starts_with("dreamina-seedance-")
            || segment.starts_with("seedance-")
    })
}

/// Whether `model` identifies a ByteDance Seedream or SeedEdit image model.
#[must_use]
pub fn is_seedream_model(model: &str) -> bool {
    if seedream_profile(model).is_some() {
        return true;
    }
    normalized_segment(model).is_some_and(|segment| {
        segment.starts_with("doubao-seedream-")
            || segment.starts_with("seedream-")
            || segment.starts_with("doubao-seededit-")
            || segment.starts_with("seededit-")
    })
}

/// Whether `model` is a Volcengine Ark custom inference endpoint ID (`ep-*` / `ep-m-*`).
#[must_use]
pub fn is_ark_endpoint_id(model: &str) -> bool {
    let trimmed = model.trim();
    trimmed.strip_prefix("ep-").is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    })
}

/// Volcengine Ark beta decision model served on `POST /api/v1/systemone`
/// alongside regular Chat Completions and Responses.
pub const ARK_DECISION_MODEL: &str = "doubao-seed-2-1-lite-260915";

/// Whether `model` identifies the Volcengine Ark System One decision model.
#[must_use]
pub fn is_ark_decision_model(model: &str) -> bool {
    normalized_segment(model).is_some_and(|segment| segment == ARK_DECISION_MODEL)
}

/// Whether `model` identifies a ByteDance Doubao embedding model.
#[must_use]
pub fn is_doubao_embedding_model(model: &str) -> bool {
    normalized_segment(model).is_some_and(|segment| segment.starts_with("doubao-embedding"))
}

/// Whether `model` identifies a ByteDance Doubao text/multimodal chat model
/// (excluding Seedance video, Seedream image, and Doubao embedding SKUs).
#[must_use]
pub fn is_doubao_text_model(model: &str) -> bool {
    let Some(segment) = normalized_segment(model) else {
        return false;
    };
    !is_seedance_model(&segment)
        && !is_seedream_model(&segment)
        && !is_doubao_embedding_model(&segment)
        && (segment.starts_with("doubao-") || segment.starts_with("skylark-"))
}

/// Return the normalized Seedream or SeedEdit model ID for a supported
/// action. Lowercase identifiers borrow the trimmed input.
#[must_use]
pub fn canonical_image_model(
    model: &str,
    action: ImageAction,
) -> Option<std::borrow::Cow<'_, str>> {
    let trimmed = model.trim();
    if !is_seedream_model(trimmed) {
        return None;
    }
    if let Some(profile) = seedream_profile(trimmed)
        && action == ImageAction::Edit
        && !profile.supports_edit
    {
        return None;
    }
    Some(crate::ingress::lowercase(trimmed))
}

/// Whether a Seedream model supports native Ark SSE streaming (`stream: true`).
#[must_use]
pub fn seedream_supports_streaming(model: &str) -> bool {
    seedream_profile(model).is_some_and(|profile| profile.supports_streaming)
}

/// Returns the canonical model identifier for versioned Seedance / Seedream SKUs.
#[must_use]
pub fn canonical_model(model: &str) -> Option<&'static str> {
    match media_profile(model)? {
        BytedanceMediaProfile::Video(profile) => Some(profile.canonical_model),
        BytedanceMediaProfile::Image(profile) => Some(profile.canonical_model),
    }
}
