//! Offline model capability facts from models.dev. Missing data is distinct
//! from a negative assertion or a known empty list.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

/// Input modality recorded by the capability catalog.
#[derive(Clone, Copy, Debug, Eq, PartialEq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogModality {
    Text,
    Image,
    Audio,
    Video,
}

impl CatalogModality {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "text" => Some(Self::Text),
            "image" => Some(Self::Image),
            "audio" => Some(Self::Audio),
            "video" => Some(Self::Video),
            _ => None,
        }
    }
}

pub(crate) fn canonical_effort(value: &str) -> Option<&'static str> {
    match value {
        "none" => Some("none"),
        "minimal" => Some("minimal"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" => Some("xhigh"),
        "max" => Some("max"),
        _ => None,
    }
}

/// Borrowed facts for one model. Missing fields return `None`.
#[derive(Debug, Eq, PartialEq)]
pub struct CatalogFacts {
    input: Option<Box<[CatalogModality]>>,
    tools: Option<bool>,
    structured_output: Option<bool>,
    reasoning: Option<bool>,
    context_window: Option<u64>,
    max_output_tokens: Option<u64>,
    reasoning_efforts: Option<Box<[&'static str]>>,
    provider_scoped: bool,
}

impl CatalogFacts {
    /// Whether the provider you asked about lists the model itself. If not,
    /// this is the global entry.
    #[must_use]
    pub fn is_provider_scoped(&self) -> bool {
        self.provider_scoped
    }

    /// Declared input modalities, including an explicitly empty list.
    #[must_use]
    pub fn input(&self) -> Option<&[CatalogModality]> {
        self.input.as_deref()
    }

    /// Whether the catalog declares support for tool calls.
    #[must_use]
    pub fn tools(&self) -> Option<bool> {
        self.tools
    }

    /// Whether structured output is supported.
    #[must_use]
    pub fn structured_output(&self) -> Option<bool> {
        self.structured_output
    }

    /// Whether the model supports reasoning.
    #[must_use]
    pub fn reasoning(&self) -> Option<bool> {
        self.reasoning
    }

    /// Maximum number of tokens in the context.
    #[must_use]
    pub fn context_window(&self) -> Option<u64> {
        self.context_window
    }

    /// Maximum number of generated tokens.
    #[must_use]
    pub fn max_output_tokens(&self) -> Option<u64> {
        self.max_output_tokens
    }

    /// Recognized reasoning levels in catalog order.
    #[must_use]
    pub fn reasoning_efforts(&self) -> Option<&[&'static str]> {
        self.reasoning_efforts.as_deref()
    }
}

struct Snapshot {
    models: HashMap<Box<str>, CatalogFacts>,
    providers: HashMap<Box<str>, HashMap<Box<str>, CatalogFacts>>,
}

#[derive(Deserialize)]
struct RawSnapshot<'a> {
    #[serde(default, borrow)]
    models: HashMap<Cow<'a, str>, RawFacts<'a>>,
    #[serde(default, borrow)]
    providers: HashMap<Cow<'a, str>, HashMap<Cow<'a, str>, RawFacts<'a>>>,
}

#[derive(Deserialize)]
struct RawFacts<'a> {
    #[serde(default, borrow)]
    input: Option<Vec<Cow<'a, str>>>,
    #[serde(default)]
    tools: Option<bool>,
    #[serde(default)]
    structured_output: Option<bool>,
    #[serde(default)]
    reasoning: Option<bool>,
    #[serde(default)]
    context: Option<u64>,
    #[serde(default)]
    output: Option<u64>,
    #[serde(default, borrow)]
    efforts: Option<Vec<Cow<'a, str>>>,
}

impl RawFacts<'_> {
    fn resolve(self, provider_scoped: bool) -> CatalogFacts {
        let input = self.input.map(|modalities| {
            let mut present = [false; 4];
            for value in modalities {
                if let Some(modality) = CatalogModality::parse(&value) {
                    present[modality as usize] = true;
                }
            }
            [
                CatalogModality::Text,
                CatalogModality::Image,
                CatalogModality::Audio,
                CatalogModality::Video,
            ]
            .into_iter()
            .filter(|modality| present[*modality as usize])
            .collect::<Vec<_>>()
            .into_boxed_slice()
        });
        let reasoning_efforts = self.efforts.map(|efforts| {
            let mut parsed = Vec::with_capacity(efforts.len());
            for effort in efforts {
                if let Some(canonical) = canonical_effort(&effort)
                    && !parsed.contains(&canonical)
                {
                    parsed.push(canonical);
                }
            }
            parsed.into_boxed_slice()
        });
        CatalogFacts {
            input,
            tools: self.tools,
            structured_output: self.structured_output,
            reasoning: self.reasoning,
            context_window: self
                .context
                .filter(|limit| (1..=100_000_000).contains(limit)),
            max_output_tokens: self
                .output
                .filter(|limit| (1..=100_000_000).contains(limit)),
            reasoning_efforts,
            provider_scoped,
        }
    }
}

fn resolve_map(
    raw: HashMap<Cow<'_, str>, RawFacts<'_>>,
    provider_scoped: bool,
) -> HashMap<Box<str>, CatalogFacts> {
    let mut resolved = HashMap::with_capacity(raw.len());
    for (id, facts) in raw {
        resolved.insert(
            id.into_owned().into_boxed_str(),
            facts.resolve(provider_scoped),
        );
    }
    resolved
}

fn snapshot() -> &'static Snapshot {
    static SNAPSHOT: OnceLock<Snapshot> = OnceLock::new();
    SNAPSHOT.get_or_init(|| {
        let raw: RawSnapshot<'static> =
            serde_json::from_str(include_str!("../data/models_dev_capabilities.json"))
                .expect("vendored models.dev capability snapshot");
        let models = resolve_map(raw.models, false);
        let mut providers = HashMap::with_capacity(raw.providers.len());
        for (provider, entries) in raw.providers {
            providers.insert(
                provider.into_owned().into_boxed_str(),
                resolve_map(entries, true),
            );
        }
        Snapshot { models, providers }
    })
}

/// Find the entry for `model`, preferring the one of `provider`.
///
/// Candidate order: exact id, lowercase, without the `[1m]` marker, the last
/// path segment, Bedrock region/vendor prefixes removed, snapshot/date suffixes
/// removed, then `-` between digits read as `.` (`deepseek-v4-1` matches
/// `deepseek-v4.1`).
pub(crate) fn lookup(provider: &str, model: &str) -> Option<&'static CatalogFacts> {
    if model.is_empty() {
        return None;
    }
    snapshot().lookup(provider, model)
}

impl Snapshot {
    fn lookup(&self, family: &str, trimmed: &str) -> Option<&CatalogFacts> {
        let scoped = provider_slug(family).and_then(|slug| self.providers.get(slug));
        let primary = scoped.unwrap_or(&self.models);
        if let Some(facts) = primary.get(trimmed) {
            return Some(facts);
        }

        // Even a late provider alias wins over a global exact match. Keep
        // the first global hit until all provider probes have missed.
        let mut fallback = scoped.and_then(|_| self.models.get(trimmed));
        let mut probe = |id: &str| {
            if id.is_empty() {
                return None;
            }
            let facts = primary.get(id);
            if facts.is_none() && scoped.is_some() && fallback.is_none() {
                fallback = self.models.get(id);
            }
            facts
        };
        let lowercase;
        let lower = if trimmed.bytes().any(|byte| byte.is_ascii_uppercase()) {
            lowercase = trimmed.to_ascii_lowercase();
            if let Some(hit) = probe(&lowercase) {
                return Some(hit);
            }
            lowercase.as_str()
        } else {
            trimmed
        };
        let base = lower
            .split_once(':')
            .map_or(lower, |(base, _)| base)
            .trim_end_matches("[1m]");
        if base != lower
            && let Some(hit) = probe(base)
        {
            return Some(hit);
        }
        let bare = base.rsplit('/').next().unwrap_or(base);
        if bare != base
            && let Some(hit) = probe(bare)
        {
            return Some(hit);
        }
        let unregioned = strip_bedrock_region_prefix(bare);
        if let Some(hit) = unregioned.and_then(&mut probe) {
            return Some(hit);
        }
        let vendor = strip_bedrock_vendor_prefix(unregioned.unwrap_or(bare));
        if let Some(hit) = vendor.and_then(&mut probe) {
            return Some(hit);
        }
        let mut version_alias = |id: &str| {
            let undated = strip_snapshot_suffix(id);
            if undated != id
                && let Some(hit) = probe(undated)
            {
                return Some(hit);
            }
            if let Cow::Owned(dot) = dot_versions(undated) {
                return probe(&dot);
            }
            None
        };
        vendor
            .and_then(&mut version_alias)
            .or_else(|| version_alias(bare))
            .or(fallback)
    }
}

fn eq_any_ignore_ascii_case(value: &str, targets: &[&str]) -> bool {
    targets
        .iter()
        .any(|target| value.eq_ignore_ascii_case(target))
}

fn provider_slug(family: &str) -> Option<&'static str> {
    let trimmed = family.trim();
    if trimmed.eq_ignore_ascii_case("anthropic") {
        Some("anthropic")
    } else if eq_any_ignore_ascii_case(
        trimmed,
        &["openai", "openai-codex", "codex", "azure-openai"],
    ) {
        Some("openai")
    } else if eq_any_ignore_ascii_case(trimmed, &["google", "gemini"]) {
        Some("google")
    } else if eq_any_ignore_ascii_case(trimmed, &["xai", "x-ai", "grok"]) {
        Some("xai")
    } else if trimmed.eq_ignore_ascii_case("deepseek") {
        Some("deepseek")
    } else if eq_any_ignore_ascii_case(trimmed, &["moonshotai", "moonshot", "kimi"]) {
        Some("moonshotai")
    } else if eq_any_ignore_ascii_case(trimmed, &["mistral", "mistral-vibe"]) {
        Some("mistral")
    } else if eq_any_ignore_ascii_case(trimmed, &["zhipu", "zhipuai", "zai", "glm"]) {
        Some("zhipuai")
    } else if trimmed.eq_ignore_ascii_case("minimax") {
        Some("minimax")
    } else if eq_any_ignore_ascii_case(trimmed, &["meta", "llama"]) {
        Some("meta")
    } else if eq_any_ignore_ascii_case(trimmed, &["qwen", "dashscope"]) {
        Some("qwen")
    } else if trimmed.eq_ignore_ascii_case("cohere") {
        Some("cohere")
    } else if trimmed.eq_ignore_ascii_case("subq") {
        Some("subq")
    } else if eq_any_ignore_ascii_case(
        trimmed,
        &["volcengine", "volcengine-ark", "doubao", "bytedance"],
    ) {
        Some("volcengine")
    } else {
        None
    }
}

const BEDROCK_VENDOR_PREFIXES: &[&str] =
    &["anthropic.", "amazon.", "meta.", "mistral.", "deepseek."];

fn strip_bedrock_vendor_prefix(model: &str) -> Option<&str> {
    BEDROCK_VENDOR_PREFIXES
        .iter()
        .find_map(|vendor| model.strip_prefix(vendor))
}

fn strip_bedrock_region_prefix(model: &str) -> Option<&str> {
    for region in [
        "global.", "us.", "eu.", "apac.", "jp.", "au.", "ca.", "us-gov.",
    ] {
        if let Some(rest) = model.strip_prefix(region)
            && strip_bedrock_vendor_prefix(rest).is_some()
        {
            return Some(rest);
        }
    }
    None
}

fn strip_snapshot_suffix(mut value: &str) -> &str {
    if let Some((head, tail)) = value.rsplit_once('@')
        && !head.is_empty()
        && is_snapshot(tail)
    {
        value = head;
    }
    if let Some((head, tail)) = value.rsplit_once("-v")
        && !head.is_empty()
        && !tail.is_empty()
        && tail.bytes().all(|byte| byte.is_ascii_digit())
    {
        value = head;
    }
    if let Some(stripped) = value.strip_suffix("-latest") {
        value = stripped;
    }
    if let Some((head, tail)) = value.rsplit_once('-')
        && !head.is_empty()
        && is_snapshot(tail)
    {
        value = head;
    }
    if value.len() > 11 {
        let split = value.len() - 11;
        let bytes = value.as_bytes();
        if bytes[split] == b'-'
            && bytes[split + 5] == b'-'
            && bytes[split + 8] == b'-'
            && bytes[split + 1..split + 5].iter().all(u8::is_ascii_digit)
            && bytes[split + 6..split + 8].iter().all(u8::is_ascii_digit)
            && bytes[split + 9..].iter().all(u8::is_ascii_digit)
        {
            value = &value[..split];
        }
    }
    value
}

fn is_snapshot(value: &str) -> bool {
    value.len() == 8 && value.bytes().all(|byte| byte.is_ascii_digit())
}

fn dot_versions(model: &str) -> Cow<'_, str> {
    let bytes = model.as_bytes();
    let has_digit_hyphen = bytes.windows(3).any(|window| {
        window[1] == b'-' && window[0].is_ascii_digit() && window[2].is_ascii_digit()
    });
    if !has_digit_hyphen {
        return Cow::Borrowed(model);
    }
    let mut output = String::with_capacity(model.len());
    for (index, ch) in model.char_indices() {
        if ch == '-'
            && index > 0
            && index + 1 < bytes.len()
            && bytes[index - 1].is_ascii_digit()
            && bytes[index + 1].is_ascii_digit()
        {
            output.push('.');
        } else {
            output.push(ch);
        }
    }
    Cow::Owned(output)
}
