//! OpenAI and Codex model catalog, identities, profiles, and capabilities.

use crate::ingress::final_model_segment;

/// Guardian automatic subagent review model identifier on Codex surfaces.
pub const CODEX_GUARDIAN_REVIEW_MODEL: &str = "codex-auto-review";

/// Retired ChatGPT Codex subscription models. The OpenAI API has a separate lifecycle.
const RETIRED_CODEX_MODELS: &[&str] =
    &["gpt-5.3-codex-spark", "gpt-5.4", "gpt-5.4-mini", "gpt-5.5"];

const GPT6_EFFORT_WITH_NONE: &[&str] = &["none", "low", "medium", "high", "xhigh", "max"];
const GPT6_EFFORT_NO_NONE: &[&str] = &["low", "medium", "high", "xhigh", "max"];

/// Prompt-cache request normalization contract for a GPT-6 model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gpt6CachePolicy {
    /// Standard OpenAI cache controls.
    Standard,
    /// Astra cache control normalization (`gpt-6-astra`).
    Astra,
    /// Rejects `prompt_cache_retention` and validates `prompt_cache_options.ttl`.
    PromptCacheOptionsTtl,
}

/// Exact GPT-6 API facts. Context denotes the published upper bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gpt6Profile {
    pub canonical_model: &'static str,
    pub snapshot: Option<&'static str>,
    pub display_name: &'static str,
    pub default_effort: &'static str,
    pub effort_levels: &'static [&'static str],
    pub context_window: u64,
    pub max_input_tokens: Option<u64>,
    pub max_output_tokens: u64,
    pub supports_none_effort: bool,
    pub supports_chat_tools: bool,
    pub supports_ultrafast: bool,
    pub supports_flex: bool,
    pub supports_audio_input: bool,
    pub supports_persistent_reasoning: bool,
    pub supports_pro: bool,
    /// Model release as (major, minor), independent of snapshot dates.
    pub release: (u8, u8),
    pub codex_developer_prefix_cache: bool,
    pub cache_policy: Gpt6CachePolicy,
}

impl Gpt6Profile {
    const fn new(
        release: (u8, u8),
        canonical_model: &'static str,
        display_name: &'static str,
        supports_none_effort: bool,
        supports_chat_tools: bool,
        supports_ultrafast: bool,
    ) -> Self {
        Self {
            canonical_model,
            snapshot: None,
            display_name,
            default_effort: "medium",
            effort_levels: if supports_none_effort {
                GPT6_EFFORT_WITH_NONE
            } else {
                GPT6_EFFORT_NO_NONE
            },
            context_window: 1_050_000,
            max_input_tokens: None,
            max_output_tokens: 128_000,
            supports_none_effort,
            supports_chat_tools,
            supports_ultrafast,
            supports_flex: true,
            supports_audio_input: false,
            supports_persistent_reasoning: false,
            supports_pro: true,
            release,
            codex_developer_prefix_cache: false,
            cache_policy: Gpt6CachePolicy::Standard,
        }
    }

    const fn max_input_tokens(mut self, limit: u64) -> Self {
        self.max_input_tokens = Some(limit);
        self
    }

    const fn no_flex(mut self) -> Self {
        self.supports_flex = false;
        self
    }

    const fn cache_policy(mut self, policy: Gpt6CachePolicy) -> Self {
        self.cache_policy = policy;
        self
    }

    const fn developer_prefix_cache(mut self) -> Self {
        self.codex_developer_prefix_cache = true;
        self
    }
}

const GPT6_CATALOG: &[Gpt6Profile] = &[
    Gpt6Profile::new((6, 0), "gpt-6-astra", "GPT-6 Astra", false, false, true)
        .cache_policy(Gpt6CachePolicy::Astra),
    Gpt6Profile::new((6, 0), "gpt-6-sol", "GPT-6 Sol", true, true, false),
    Gpt6Profile::new((6, 0), "gpt-6-luna", "GPT-6 Luna", true, true, false),
    Gpt6Profile::new((6, 1), "gpt-6.1-sol", "GPT-6.1 Sol", false, false, true),
    Gpt6Profile::new((6, 1), "gpt-6.1-terra", "GPT-6.1 Terra", true, false, false)
        .cache_policy(Gpt6CachePolicy::PromptCacheOptionsTtl),
    Gpt6Profile::new((6, 2), "gpt-6.2-sol", "GPT-6.2 Sol", false, false, true)
        .max_input_tokens(922_000)
        .no_flex()
        .developer_prefix_cache()
        .cache_policy(Gpt6CachePolicy::PromptCacheOptionsTtl),
    Gpt6Profile::new((6, 2), "gpt-6.2-astra", "GPT-6.2 Astra", false, false, true)
        .max_input_tokens(922_000)
        .no_flex()
        .developer_prefix_cache()
        .cache_policy(Gpt6CachePolicy::PromptCacheOptionsTtl),
    Gpt6Profile {
        snapshot: Some("gpt-6.3-astra-2026-12-11"),
        supports_audio_input: true,
        supports_persistent_reasoning: true,
        supports_pro: false,
        ..Gpt6Profile::new(
            (6, 3),
            "gpt-6.3-astra",
            "GPT-6.3 Astra",
            false,
            false,
            false,
        )
        .max_input_tokens(922_000)
        .no_flex()
        .developer_prefix_cache()
        .cache_policy(Gpt6CachePolicy::PromptCacheOptionsTtl)
    },
];

#[derive(Clone, Copy)]
struct GptImageEntry {
    id: &'static str,
    is_26: bool,
    codex_direct: bool,
    verified_count_contract: bool,
}

const GPT_IMAGE_CATALOG: &[GptImageEntry] = &[
    GptImageEntry {
        id: "gpt-image-2.6-flare",
        is_26: true,
        codex_direct: true,
        verified_count_contract: true,
    },
    GptImageEntry {
        id: "gpt-image-2.6-sunburst",
        is_26: true,
        codex_direct: true,
        verified_count_contract: true,
    },
    GptImageEntry {
        id: "gpt-image-2.5-flare",
        is_26: false,
        codex_direct: true,
        verified_count_contract: false,
    },
    GptImageEntry {
        id: "gpt-image-2.5-sunburst",
        is_26: false,
        codex_direct: true,
        verified_count_contract: false,
    },
    GptImageEntry {
        id: "gpt-image-2.5-flare-2026-09-08",
        is_26: false,
        codex_direct: true,
        verified_count_contract: false,
    },
    GptImageEntry {
        id: "gpt-image-2.5-sunburst-2026-09-08",
        is_26: false,
        codex_direct: true,
        verified_count_contract: false,
    },
    GptImageEntry {
        id: "gpt-image-2",
        is_26: false,
        codex_direct: true,
        verified_count_contract: true,
    },
    GptImageEntry {
        id: "gpt-image-1.5",
        is_26: false,
        codex_direct: true,
        verified_count_contract: true,
    },
    GptImageEntry {
        id: "gpt-image-1",
        is_26: false,
        codex_direct: false,
        verified_count_contract: true,
    },
    GptImageEntry {
        id: "gpt-image-1-mini",
        is_26: false,
        codex_direct: false,
        verified_count_contract: true,
    },
];

fn find_image_entry(model: &str) -> Option<&'static GptImageEntry> {
    GPT_IMAGE_CATALOG.iter().find(|entry| entry.id == model)
}

/// Whether `model` is retired for ChatGPT Codex subscriptions.
#[must_use]
pub fn is_retired_codex_model(model: &str) -> bool {
    let trimmed = model.trim();
    RETIRED_CODEX_MODELS
        .iter()
        .any(|retired| trimmed.eq_ignore_ascii_case(retired))
}

/// Exact GPT-6 identities; provider qualification does not change the model.
#[must_use]
pub(crate) fn canonical_gpt6(model: &str) -> Option<&'static str> {
    gpt6_profile(model).map(|profile| profile.canonical_model)
}

/// Whether `model` accepts native audio input parts on Responses/Codex text turns.
#[must_use]
pub fn supports_audio_input(model: &str) -> bool {
    gpt6_profile(model).is_some_and(|p| p.supports_audio_input)
}

#[must_use]
fn strip_dated_snapshot_suffix(model: &str) -> Option<&str> {
    let bytes = model.as_bytes();
    if bytes.len() <= 11 {
        return None;
    }
    let split = bytes.len() - 11;
    let suffix = &bytes[split..];
    if suffix[0] != b'-'
        || suffix[5] != b'-'
        || suffix[8] != b'-'
        || !suffix[1..5].iter().all(u8::is_ascii_digit)
        || !suffix[6..8].iter().all(u8::is_ascii_digit)
        || !suffix[9..11].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let month = (suffix[6] - b'0') * 10 + (suffix[7] - b'0');
    let day = (suffix[9] - b'0') * 10 + (suffix[10] - b'0');
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    model.get(..split)
}

#[must_use]
pub fn gpt6_profile(model: &str) -> Option<Gpt6Profile> {
    let segment = final_model_segment(model)?;
    GPT6_CATALOG
        .iter()
        .copied()
        .find(|profile| {
            profile.canonical_model.eq_ignore_ascii_case(segment)
                || profile
                    .snapshot
                    .is_some_and(|id| id.eq_ignore_ascii_case(segment))
        })
        .or_else(|| {
            let base = strip_dated_snapshot_suffix(segment)?;
            GPT6_CATALOG
                .iter()
                .copied()
                .find(|profile| profile.canonical_model.eq_ignore_ascii_case(base))
        })
}

/// Returns the canonical GPT-5.6 variant for supported OpenAI/Codex aliases.
/// Bare and effort/date-suffixed GPT-5.6 names select Sol; explicit Sol,
/// Terra, and Luna names retain their variant even with a trailing suffix.
#[must_use]
pub(crate) fn canonical_gpt56(model: &str) -> Option<&'static str> {
    let segment = final_model_segment(model)?;
    if !segment.contains("5.6") {
        return None;
    }
    if !segment
        .bytes()
        .any(|byte| byte.is_ascii_uppercase() || byte == b'_' || byte.is_ascii_whitespace())
    {
        return canonical_normalized_gpt56(segment);
    }

    let mut normalized = String::with_capacity(segment.len());
    for (index, word) in segment.split_whitespace().enumerate() {
        if index > 0 {
            normalized.push('-');
        }
        normalized.extend(
            word.chars()
                .map(|character| match character.to_ascii_lowercase() {
                    '_' => '-',
                    character => character,
                }),
        );
    }
    canonical_normalized_gpt56(&normalized)
}

fn canonical_normalized_gpt56(model: &str) -> Option<&'static str> {
    let suffix = model
        .strip_prefix("gpt-5.6")
        .or_else(|| model.strip_prefix("gpt5.6"))?;
    if suffix.starts_with("-terra") {
        Some("gpt-5.6-terra")
    } else if suffix.starts_with("-luna") {
        Some("gpt-5.6-luna")
    } else if suffix.starts_with("-sol") || suffix.is_empty() {
        Some("gpt-5.6-sol")
    } else if let Some(suffix) = suffix.strip_prefix('-') {
        matches!(
            suffix,
            "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
        )
        .then_some("gpt-5.6-sol")
        .or_else(|| is_iso_date_suffix(suffix).then_some("gpt-5.6-sol"))
    } else {
        None
    }
}

fn is_iso_date_suffix(value: &str) -> bool {
    let mut parts = value.split('-');
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(year), Some(month), Some(day), None)
            if year.len() == 4
                && month.len() == 2
                && day.len() == 2
                && year.bytes().all(|byte| byte.is_ascii_digit())
                && month.bytes().all(|byte| byte.is_ascii_digit())
                && day.bytes().all(|byte| byte.is_ascii_digit())
    )
}

#[must_use]
pub fn is_gpt_image_26(model: &str) -> bool {
    find_image_entry(model).is_some_and(|entry| entry.is_26)
}

#[must_use]
pub fn is_gpt_image(model: &str) -> bool {
    find_image_entry(model).is_some()
}

/// Exact Codex Images models with a verified direct endpoint contract.
#[must_use]
pub fn is_codex_image(model: &str) -> bool {
    find_image_entry(model).is_some_and(|entry| entry.codex_direct)
}

/// Exact OpenAI Images API identifiers with a verified native image-count contract.
#[must_use]
pub fn has_verified_image_count_contract(model: &str) -> bool {
    find_image_entry(model).is_some_and(|entry| entry.verified_count_contract)
}

/// Input token ceiling enforced by the official OpenAI Embeddings endpoint.
#[must_use]
pub fn embedding_input_bound(model: &str, input_count: u64) -> Option<u64> {
    matches!(
        model,
        "text-embedding-3-small" | "text-embedding-3-large" | "text-embedding-ada-002"
    )
    .then(|| input_count.saturating_mul(8_192).min(300_000))
}

/// Exact first-party OpenAI speech SKUs served by `/v1/audio/speech`.
#[must_use]
pub fn is_tts_model(model: &str) -> bool {
    let lower = crate::ingress::lowercase(model.trim());
    matches!(lower.as_ref(), "tts-1" | "tts-1-hd" | "gpt-4o-mini-tts")
        || lower.starts_with("gpt-4o-mini-tts-")
}

/// Exact first-party OpenAI decision models served by `/v1/decisions`.
#[must_use]
pub fn is_decision_model(model: &str) -> bool {
    canonical_gpt6(model) == Some("gpt-6-luna")
}

/// Documented native context window (or input cap) for OpenAI text models.
///
/// Unknown model IDs and snapshots return `None`.
#[must_use]
pub fn context_window(model: &str) -> Option<u64> {
    let model = model.trim();
    if let Some(profile) = gpt6_profile(model) {
        return Some(profile.max_input_tokens.unwrap_or(profile.context_window));
    }
    const OPENAI_MODELS: &[(&str, Option<&str>, u64)] = &[
        ("gpt-5", Some("2025-08-07"), 400_000),
        ("gpt-5-mini", Some("2025-08-07"), 400_000),
        ("gpt-5-nano", Some("2025-08-07"), 400_000),
        ("gpt-5.1", Some("2025-11-13"), 400_000),
        ("gpt-5.2", Some("2025-12-11"), 400_000),
        ("gpt-5.4", Some("2026-03-05"), 1_050_000),
        ("gpt-5.4-mini", Some("2026-03-17"), 400_000),
        ("gpt-5.5", Some("2026-04-23"), 1_050_000),
        ("gpt-5.6", None, 1_050_000),
        ("gpt-5.6-sol", None, 1_050_000),
        ("gpt-5.6-terra", None, 1_050_000),
        ("gpt-5.6-luna", None, 1_050_000),
        ("gpt-4o", Some("2024-11-20"), 128_000),
        ("gpt-4o-mini", Some("2024-07-18"), 128_000),
        ("gpt-4.1", Some("2025-04-14"), 1_047_576),
        ("gpt-4.1-mini", Some("2025-04-14"), 1_047_576),
        ("gpt-4.1-nano", Some("2025-04-14"), 1_047_576),
        ("o1", Some("2024-12-17"), 200_000),
        ("o3", Some("2025-04-16"), 200_000),
        ("o3-mini", Some("2025-01-31"), 200_000),
        ("o4-mini", Some("2025-04-16"), 200_000),
    ];
    if let Some((_, _, bound)) = OPENAI_MODELS.iter().find(|(known, snapshot, _)| {
        model == *known
            || snapshot.is_some_and(|date| {
                model
                    .strip_prefix(known)
                    .is_some_and(|suffix| suffix.strip_prefix('-') == Some(date))
            })
    }) {
        return Some(*bound);
    }
    matches!(model, "gpt-4o-2024-08-06" | "gpt-4o-2024-05-13").then_some(128_000)
}
