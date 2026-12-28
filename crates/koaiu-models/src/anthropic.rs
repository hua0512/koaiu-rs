//! Anthropic Claude model catalog, aliases, profiles, and Vertex availability.

use std::borrow::Cow;

use crate::ingress::{canonicalize_ingress_model, final_model_segment};

/// Effort levels accepted by profiled Claude models (`output_config.effort`).
const PROFILED_EFFORT_LEVELS: &[&str] = &["low", "medium", "high", "xhigh", "max"];

/// Sampling-parameter contract enforced by a profiled Claude model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaudeSamplingContract {
    /// Rejects `temperature`, `top_p`, and `top_k` completely.
    NoSamplingControls,
    /// Accepts either `temperature == 1.0` or `top_p == 0.99` (never both) and no `top_k`.
    FixedTemperatureOrTopP,
}

/// Non-adaptive thinking mode accepted when the caller disables or narrows thinking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaudeThinkingOffMode {
    /// Thinking is always active; `disabled` and `between_tools` are rejected.
    AlwaysOn,
    /// Accepts `{"type": "disabled"}` (and caps effort to `high` or below when flagged).
    Disabled { cap_effort_to_high: bool },
    /// Accepts `{"type": "between_tools"}` (with effort capped to `high` or below).
    BetweenTools,
}

/// Vertex AI endpoint and `count-tokens` availability for a Claude base model ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaudeVertexAvailability {
    /// Unavailable on Vertex AI.
    Unavailable,
    /// Regional/global endpoints only; `count_tokens` marks `count-tokens` support.
    Regional { count_tokens: bool },
    /// Available on `us`/`eu` multi-region endpoints as well as regional/global endpoints,
    /// with `count-tokens` support.
    MultiRegion,
    /// Generation requires `global`, `us`, or `eu` endpoints; supports `count-tokens`.
    GlobalOrMultiRegionOnly,
}

impl ClaudeVertexAvailability {
    #[must_use]
    pub const fn supports_multi_region(self) -> bool {
        matches!(self, Self::MultiRegion | Self::GlobalOrMultiRegionOnly)
    }

    #[must_use]
    pub const fn supports_count_tokens(self) -> bool {
        matches!(
            self,
            Self::Regional { count_tokens: true }
                | Self::MultiRegion
                | Self::GlobalOrMultiRegionOnly
        )
    }
}

/// Published facts for a Claude model release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClaudeModelProfile {
    pub canonical_model: &'static str,
    pub display_name: &'static str,
    pub default_effort: &'static str,
    pub effort_levels: &'static [&'static str],
    pub context_window: u64,
    pub max_output_tokens: u64,
    pub sampling: ClaudeSamplingContract,
    pub thinking_off_mode: ClaudeThinkingOffMode,
    pub supports_forced_tool_choice: bool,
    pub enforces_fast_mode_and_output_cap: bool,
    /// Model release as (major, minor), independent of snapshot dates.
    pub release: (u8, u8),
    pub adaptive_thinking_survives_forced_tool_choice: bool,
}

#[derive(Clone, Copy)]
struct ClaudeModelEntry {
    id: &'static str,
    dot_alias: Option<&'static str>,
    context_window: Option<u64>,
    vertex: ClaudeVertexAvailability,
    profile: Option<ClaudeModelProfile>,
}

impl ClaudeModelEntry {
    const fn new(id: &'static str) -> Self {
        Self {
            id,
            dot_alias: None,
            context_window: None,
            vertex: ClaudeVertexAvailability::Regional {
                count_tokens: false,
            },
            profile: None,
        }
    }

    const fn context_200k(mut self) -> Self {
        self.context_window = Some(200_000);
        self
    }

    const fn context_1m(mut self) -> Self {
        self.context_window = Some(1_000_000);
        self
    }

    const fn vertex(mut self, availability: ClaudeVertexAvailability) -> Self {
        self.vertex = availability;
        self
    }

    const fn profiled(
        mut self,
        release: (u8, u8),
        dot_alias: &'static str,
        display_name: &'static str,
        default_effort: &'static str,
    ) -> Self {
        self.dot_alias = Some(dot_alias);
        self.context_window = Some(1_000_000);
        self.profile = Some(ClaudeModelProfile {
            canonical_model: self.id,
            display_name,
            default_effort,
            effort_levels: PROFILED_EFFORT_LEVELS,
            context_window: 1_000_000,
            max_output_tokens: 128_000,
            sampling: ClaudeSamplingContract::FixedTemperatureOrTopP,
            thinking_off_mode: ClaudeThinkingOffMode::AlwaysOn,
            supports_forced_tool_choice: false,
            enforces_fast_mode_and_output_cap: false,
            release,
            adaptive_thinking_survives_forced_tool_choice: false,
        });
        self
    }

    const fn no_sampling_controls(mut self) -> Self {
        if let Some(profile) = &mut self.profile {
            profile.sampling = ClaudeSamplingContract::NoSamplingControls;
        }
        self
    }

    const fn thinking_off(mut self, mode: ClaudeThinkingOffMode) -> Self {
        if let Some(profile) = &mut self.profile {
            profile.thinking_off_mode = mode;
        }
        self
    }

    const fn supports_forced_tool_choice(mut self) -> Self {
        if let Some(profile) = &mut self.profile {
            profile.supports_forced_tool_choice = true;
        }
        self
    }

    const fn enforces_fast_mode_and_output_cap(mut self) -> Self {
        if let Some(profile) = &mut self.profile {
            profile.enforces_fast_mode_and_output_cap = true;
        }
        self
    }

    const fn adaptive_thinking_survives_forced_tool_choice(mut self) -> Self {
        if let Some(profile) = &mut self.profile {
            profile.adaptive_thinking_survives_forced_tool_choice = true;
        }
        self
    }
}

/// Canonical per-model facts for published Claude models across first-party API,
/// Bedrock, and Vertex AI.
const CLAUDE_CATALOG: &[ClaudeModelEntry] = &[
    // Profiled Claude 5.x & 4.7 models
    ClaudeModelEntry::new("claude-fable-5-2")
        .profiled((5, 2), "claude-fable-5.2", "Claude Fable 5.2", "high")
        .enforces_fast_mode_and_output_cap()
        .vertex(ClaudeVertexAvailability::GlobalOrMultiRegionOnly),
    ClaudeModelEntry::new("claude-mythos-5-2")
        .profiled((5, 2), "claude-mythos-5.2", "Claude Mythos 5.2", "high")
        .enforces_fast_mode_and_output_cap()
        .vertex(ClaudeVertexAvailability::Unavailable),
    ClaudeModelEntry::new("claude-opus-5-6")
        .profiled((5, 6), "claude-opus-5.6", "Claude Opus 5.6", "medium")
        .enforces_fast_mode_and_output_cap()
        .vertex(ClaudeVertexAvailability::GlobalOrMultiRegionOnly),
    ClaudeModelEntry::new("claude-sonnet-5-6")
        .profiled((5, 6), "claude-sonnet-5.6", "Claude Sonnet 5.6", "medium")
        .enforces_fast_mode_and_output_cap()
        .vertex(ClaudeVertexAvailability::GlobalOrMultiRegionOnly),
    ClaudeModelEntry::new("claude-opus-5-5")
        .profiled((5, 5), "claude-opus-5.5", "Claude Opus 5.5", "medium")
        .vertex(ClaudeVertexAvailability::MultiRegion),
    ClaudeModelEntry::new("claude-sonnet-5-5")
        .profiled((5, 5), "claude-sonnet-5.5", "Claude Sonnet 5.5", "high")
        .thinking_off(ClaudeThinkingOffMode::BetweenTools)
        .vertex(ClaudeVertexAvailability::MultiRegion),
    ClaudeModelEntry::new("claude-haiku-5-5")
        .profiled((5, 5), "claude-haiku-5.5", "Claude Haiku 5.5", "medium")
        .thinking_off(ClaudeThinkingOffMode::Disabled {
            cap_effort_to_high: true,
        })
        .supports_forced_tool_choice()
        .vertex(ClaudeVertexAvailability::MultiRegion),
    ClaudeModelEntry::new("claude-opus-4-7")
        .profiled((4, 7), "claude-opus-4.7", "Claude Opus 4.7", "high")
        .no_sampling_controls()
        .thinking_off(ClaudeThinkingOffMode::Disabled {
            cap_effort_to_high: false,
        })
        .supports_forced_tool_choice()
        .adaptive_thinking_survives_forced_tool_choice()
        .vertex(ClaudeVertexAvailability::MultiRegion),
    // Non-profiled Claude 5.x, 4.x, and 3.x models
    ClaudeModelEntry::new("claude-fable-5")
        .context_1m()
        .vertex(ClaudeVertexAvailability::MultiRegion),
    ClaudeModelEntry::new("claude-fable-5-1")
        .context_1m()
        .vertex(ClaudeVertexAvailability::MultiRegion),
    ClaudeModelEntry::new("claude-mythos-5").context_1m(),
    ClaudeModelEntry::new("claude-mythos-5-1").context_1m(),
    ClaudeModelEntry::new("claude-opus-5")
        .context_1m()
        .vertex(ClaudeVertexAvailability::MultiRegion),
    ClaudeModelEntry::new("claude-sonnet-5")
        .context_1m()
        .vertex(ClaudeVertexAvailability::MultiRegion),
    ClaudeModelEntry::new("claude-opus-4-8")
        .context_1m()
        .vertex(ClaudeVertexAvailability::MultiRegion),
    ClaudeModelEntry::new("claude-opus-4-6")
        .context_1m()
        .vertex(ClaudeVertexAvailability::Regional { count_tokens: true }),
    ClaudeModelEntry::new("claude-opus-4-5")
        .context_200k()
        .vertex(ClaudeVertexAvailability::Regional { count_tokens: true }),
    ClaudeModelEntry::new("claude-opus-4-1").context_200k(),
    ClaudeModelEntry::new("claude-opus-4").context_200k(),
    ClaudeModelEntry::new("claude-sonnet-4-6")
        .context_1m()
        .vertex(ClaudeVertexAvailability::Regional { count_tokens: true }),
    ClaudeModelEntry::new("claude-sonnet-4-5")
        .context_1m()
        .vertex(ClaudeVertexAvailability::Regional { count_tokens: true }),
    ClaudeModelEntry::new("claude-sonnet-4").context_1m(),
    ClaudeModelEntry::new("claude-haiku-4-6")
        .context_200k()
        .vertex(ClaudeVertexAvailability::Regional { count_tokens: true }),
    ClaudeModelEntry::new("claude-haiku-4-5")
        .context_200k()
        .vertex(ClaudeVertexAvailability::Regional { count_tokens: true }),
    ClaudeModelEntry::new("claude-3-7-sonnet").context_200k(),
    ClaudeModelEntry::new("claude-3-5-sonnet").context_200k(),
    ClaudeModelEntry::new("claude-3-5-haiku")
        .context_200k()
        .vertex(ClaudeVertexAvailability::Regional { count_tokens: true }),
    ClaudeModelEntry::new("claude-3-opus").context_200k(),
    ClaudeModelEntry::new("claude-3-sonnet").context_200k(),
    ClaudeModelEntry::new("claude-3-haiku").context_200k(),
];

/// Resolves short-hand model aliases to canonical Anthropic model names.
///
/// Unknown model names are returned unchanged.
///
/// # Examples
///
/// ```
/// use koaiu_models::anthropic::resolve_alias;
///
/// assert_eq!(resolve_alias("opus"), "claude-opus-5-6");
/// assert_eq!(resolve_alias("sonnet"), "claude-sonnet-5-6");
/// assert_eq!(resolve_alias("custom-model"), "custom-model");
/// ```
#[must_use]
pub fn resolve_alias(model: &str) -> &str {
    match model {
        "fable" => "claude-fable-5-2",
        "opus" => "claude-opus-5-6",
        "sonnet" => "claude-sonnet-5-6",
        "haiku" => "claude-haiku-5-5",
        "claude-haiku-4-5" => "claude-haiku-4-5-20251001",
        other => other,
    }
}

/// Normalizes a Claude `output_config.effort` label against the native profile.
#[must_use]
pub fn normalize_output_effort(raw: &str) -> Option<&'static str> {
    let trimmed = raw.trim();
    PROFILED_EFFORT_LEVELS
        .iter()
        .copied()
        .find(|level| level.eq_ignore_ascii_case(trimmed))
}

fn strip_prefix_ignore_ascii_case<'a>(value: &'a str, prefix: &str) -> Option<&'a str> {
    let head = value.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        Some(&value[prefix.len()..])
    } else {
        None
    }
}

const BEDROCK_REGION_PREFIXES: &[&str] = &[
    "global.", "us.", "eu.", "apac.", "jp.", "au.", "ca.", "us-gov.",
];

fn is_eight_ascii_digits(value: &str) -> bool {
    value.len() == 8 && value.bytes().all(|byte| byte.is_ascii_digit())
}

fn strip_bedrock_version_suffix(value: &str) -> Option<&str> {
    let bytes = value.as_bytes();
    let colon = bytes.iter().rposition(|&byte| byte == b':')?;
    let minor = &value[colon + 1..];
    if minor.is_empty() || !minor.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let before_colon = &value[..colon];
    let dash = before_colon.rfind('-')?;
    let version = &before_colon[dash + 1..];
    let major = version
        .strip_prefix('v')
        .or_else(|| version.strip_prefix('V'))?;
    if dash == 0 || major.is_empty() || !major.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some(&before_colon[..dash])
}

fn strip_claude_version_suffix(value: &str) -> &str {
    let without_date = if let Some((head, tail)) = value.rsplit_once('@') {
        if !head.is_empty() && is_eight_ascii_digits(tail) {
            head
        } else {
            return value;
        }
    } else {
        let without_version = strip_bedrock_version_suffix(value).unwrap_or(value);
        if let Some((head, tail)) = without_version.rsplit_once('-')
            && !head.is_empty()
            && is_eight_ascii_digits(tail)
        {
            head
        } else {
            without_version
        }
    };
    if let Some((head, tail)) = without_date.rsplit_once('-')
        && !head.is_empty()
        && let Some(version) = tail.strip_prefix('v').or_else(|| tail.strip_prefix('V'))
        && !version.is_empty()
        && version.bytes().all(|byte| byte.is_ascii_digit())
    {
        return head;
    }
    without_date
}

/// Converts a dash-dated Anthropic model identifier (`claude-sonnet-4-5-20250929`)
/// into Vertex AI's publisher revision format (`claude-sonnet-4-5@20250929`).
///
/// Identifiers that already carry `@`, undated models (such as `claude-sonnet-4-6`),
/// and non-dated custom names are returned unchanged.
#[must_use]
pub fn vertex_publisher_model_id(model: &str) -> Cow<'_, str> {
    let trimmed = model.trim();
    if trimmed.contains('@') {
        return Cow::Borrowed(trimmed);
    }
    if let Some((head, tail)) = trimmed.rsplit_once('-')
        && !head.is_empty()
        && is_eight_ascii_digits(tail)
    {
        return Cow::Owned(format!("{head}@{tail}"));
    }
    Cow::Borrowed(trimmed)
}

fn strip_claude_surface_prefixes(model: &str) -> Option<&str> {
    let segment = final_model_segment(canonicalize_ingress_model(model)?)?;
    Some(
        BEDROCK_REGION_PREFIXES
            .iter()
            .find_map(|prefix| strip_prefix_ignore_ascii_case(segment, prefix))
            .and_then(|rest| strip_prefix_ignore_ascii_case(rest, "anthropic."))
            .or_else(|| strip_prefix_ignore_ascii_case(segment, "anthropic."))
            .unwrap_or(segment),
    )
}

fn find_catalog_entry(model: &str) -> Option<&'static ClaudeModelEntry> {
    let unprefixed = strip_claude_surface_prefixes(model)?;
    let base = strip_claude_version_suffix(unprefixed);
    let normalized_base = match base.to_ascii_lowercase().as_str() {
        "claude-sonnet-3-7" => "claude-3-7-sonnet",
        "claude-sonnet-3-5" => "claude-3-5-sonnet",
        "claude-haiku-3-5" => "claude-3-5-haiku",
        "claude-opus-3" => "claude-3-opus",
        "claude-sonnet-3" => "claude-3-sonnet",
        "claude-haiku-3" => "claude-3-haiku",
        _ => base,
    };
    CLAUDE_CATALOG.iter().find(|entry| {
        entry.id.eq_ignore_ascii_case(normalized_base)
            || entry
                .dot_alias
                .is_some_and(|alias| alias.eq_ignore_ascii_case(normalized_base))
            || entry
                .id
                .eq_ignore_ascii_case(&normalized_base.replace('.', "-"))
    })
}

fn find_profiled_entry(model: &str) -> Option<&'static ClaudeModelEntry> {
    find_catalog_entry(model).filter(|entry| entry.profile.is_some())
}

/// Published Claude identities with a local model profile, including verified aliases.
/// Recognizing a published Bedrock ID does not select or grant that surface.
#[must_use]
pub fn canonical_profiled_model(model: &str) -> Option<&'static str> {
    find_profiled_entry(model).map(|entry| entry.id)
}

/// Canonical model identifier across first-party, Bedrock,
/// and Vertex (`@YYYYMMDD` / resource-path) Claude model spellings.
#[must_use]
pub fn canonical_model(model: &str) -> Option<&'static str> {
    find_catalog_entry(model).map(|entry| entry.id)
}

/// Exact API profile for a recognized Claude model identifier.
#[must_use]
pub fn profile(model: &str) -> Option<ClaudeModelProfile> {
    find_profiled_entry(model).and_then(|entry| entry.profile)
}

/// Vertex AI endpoint and `count-tokens` availability for a Claude model ID
/// (accepts bare IDs, dot aliases, dated `-YYYYMMDD` / `@YYYYMMDD` snapshots,
/// and resource-prefixed paths).
#[must_use]
pub fn vertex_availability(model: &str) -> ClaudeVertexAvailability {
    find_catalog_entry(model).map_or(
        ClaudeVertexAvailability::Regional {
            count_tokens: false,
        },
        |entry| entry.vertex,
    )
}

/// Documented native context window for Claude models, including dated and
/// Bedrock-suffixed identities.
///
/// Native Claude context windows cap the complete prompt, including cache,
/// system instructions, images, documents, and function-tool definitions.
#[must_use]
pub fn context_window(model: &str) -> Option<u64> {
    find_catalog_entry(model).and_then(|entry| entry.context_window)
}
