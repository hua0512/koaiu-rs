//! Canonical model vendor slugs and inference helpers.
//!
//! A public model's `vendor` identifies the organization that created the model
//! (for example `anthropic`, `openai`, `google`, `xai`), distinct from the
//! supply channel or reseller that serves it (such as `bedrock`,
//! `vertex`, `openrouter`, or `azure`).

use crate::ingress::lowercase;
use std::borrow::Cow;

/// Errors returned when validating and normalizing a model vendor slug.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ModelVendorError {
    #[error("model vendor must not be blank")]
    Blank,
    #[error(
        "model vendor must be 1..=64 ASCII lowercase alphanumeric characters or hyphens, starting with an alphanumeric character"
    )]
    InvalidSlug,
    #[error("model vendor '{0}' is a supply channel, not a model vendor")]
    SupplyChannelNotAllowed(String),
}

const SUPPLY_CHANNEL_SLUGS: &[&str] = &[
    "antigravity",
    "bedrock",
    "aws-bedrock",
    "vertex",
    "vertex-ai",
    "google-vertex",
    "azure",
    "azure-openai",
    "github-copilot",
    "copilot",
    "cline",
    "opencode",
    "opencode-zen",
    "opencode-go",
    "command-code",
    "commandcode",
    "openrouter",
    "modelscope",
    "cloudflare",
    "cloudflare-workers-ai",
    "workers-ai",
    "ollama",
    "ollama-cloud",
    "mistral-vibe",
    "compatible",
    "openai-compatible",
    "claude-code",
    "codex",
    "openai-codex",
    "volcengine-ark",
    "byteplus",
    "byteplus-modelark",
];

/// Returns `true` if `slug` names a supply channel.
#[must_use]
fn is_supply_channel_slug(slug: &str) -> bool {
    let trimmed = slug.trim();
    SUPPLY_CHANNEL_SLUGS
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(trimmed))
}

/// Validate a model vendor slug. Returns a borrowed slice for normalized
/// input and recognized aliases or an owned lowercase spelling when needed.
/// Supply channels have a separate identity and are rejected.
pub fn normalize_model_vendor(raw: &str) -> Result<Cow<'_, str>, ModelVendorError> {
    let slug = raw.trim();
    if slug.is_empty() {
        return Err(ModelVendorError::Blank);
    }

    let bytes = slug.as_bytes();
    let is_alnum = |b: u8| b.is_ascii_alphabetic() || b.is_ascii_digit();
    if bytes.len() > 64
        || !is_alnum(bytes[0])
        || !bytes.iter().copied().all(|b| is_alnum(b) || b == b'-')
    {
        return Err(ModelVendorError::InvalidSlug);
    }

    if is_supply_channel_slug(slug) {
        return Err(ModelVendorError::SupplyChannelNotAllowed(
            slug.to_ascii_lowercase(),
        ));
    }

    let slug = lowercase(slug);
    let normalized = match slug.as_ref() {
        "gemini" => Cow::Borrowed("google"),
        "grok" => Cow::Borrowed("xai"),
        "kimi" => Cow::Borrowed("moonshot"),
        "seedance" | "seedream" | "volcengine" => Cow::Borrowed("bytedance"),
        "dashscope" => Cow::Borrowed("qwen"),
        "subquadratic" => Cow::Borrowed("subq"),
        _ => slug,
    };

    Ok(normalized)
}

/// Infers a canonical model vendor slug from a model identifier.
#[must_use]
pub fn infer_model_vendor(model_id: &str) -> &'static str {
    let trimmed = model_id.trim();
    let normalized = lowercase(trimmed);
    let normalized = normalized.as_ref();

    if let Some((org, _)) = normalized.split_once('/') {
        match org {
            "anthropic" => return "anthropic",
            "openai" => return "openai",
            "google" => return "google",
            "x-ai" | "xai" => return "xai",
            o if o.starts_with("deepseek") => return "deepseek",
            o if o.starts_with("moonshot") => return "moonshot",
            o if o.starts_with("zai") || o.starts_with("zhipu") || o == "thudm" => return "zhipu",
            "qwen" | "dashscope" => return "qwen",
            "mistralai" | "mistral" => return "mistral",
            "meta-llama" | "meta" | "meta-models" | "meta-contributor" => return "meta",
            "bytedance" | "volcengine" => return "bytedance",
            "minimax" => return "minimax",
            "cohere" => return "cohere",
            "black-forest-labs" => return "bfl",
            "breezeblue" | "breeze" => return "breezeblue",
            "elevenlabs" => return "elevenlabs",
            "keenable" => return "keenable",
            "tavily" => return "tavily",
            "exa" => return "exa",
            "subq" | "subquadratic" => return "subq",
            _ => {}
        }
    }

    let segment = normalized.rsplit('/').next().unwrap_or(normalized);

    if segment.starts_with("claude") {
        "anthropic"
    } else if [
        "gpt-",
        "gpt5",
        "o1",
        "o3",
        "o4",
        "chatgpt-",
        "text-embedding-3",
        "text-embedding-ada",
        "tts-1",
        "whisper-",
        "sora",
        "codex",
        "dall-e",
    ]
    .iter()
    .any(|prefix| segment.starts_with(prefix))
    {
        "openai"
    } else if ["gemini", "imagen", "veo", "gemma", "text-embedding-004"]
        .iter()
        .any(|prefix| segment.starts_with(prefix))
    {
        "google"
    } else if ["grok", "composer-"]
        .iter()
        .any(|prefix| segment.starts_with(prefix))
    {
        "xai"
    } else if segment.starts_with("deepseek") {
        "deepseek"
    } else if ["kimi", "moonshot"]
        .iter()
        .any(|prefix| segment.starts_with(prefix))
    {
        "moonshot"
    } else if ["glm", "cogview", "charglm"]
        .iter()
        .any(|prefix| segment.starts_with(prefix))
    {
        "zhipu"
    } else if ["qwen", "qwq", "wan", "cosyvoice", "paraformer", "fun-asr"]
        .iter()
        .any(|prefix| segment.starts_with(prefix))
    {
        "qwen"
    } else if [
        "mistral",
        "ministral",
        "mixtral",
        "codestral",
        "pixtral",
        "magistral",
        "devstral",
        "voxtral",
        "mathstral",
        "nemochonk",
        "open-mistral",
        "open-mixtral",
    ]
    .iter()
    .any(|prefix| segment.starts_with(prefix))
    {
        "mistral"
    } else if segment.starts_with("llama")
        || segment.starts_with("muse")
        || segment.starts_with("sam-")
    {
        "meta"
    } else if [
        "seedance", "seedream", "seededit", "dreamina", "doubao", "skylark", "seed-tts", "seed-icl",
    ]
    .iter()
    .any(|prefix| segment.starts_with(prefix))
    {
        "bytedance"
    } else if ["minimax", "speech-01", "speech-02", "speech-2."]
        .iter()
        .any(|prefix| segment.starts_with(prefix))
    {
        "minimax"
    } else if ["system-one", "typesafe", "jev"]
        .iter()
        .any(|prefix| segment == *prefix || segment.starts_with(&format!("{prefix}-")))
        || segment.starts_with("typesafe")
    {
        "typesafe"
    } else if segment.starts_with("subq-") || segment == "subq" {
        "subq"
    } else if ["command-r", "embed-"]
        .iter()
        .any(|prefix| segment.starts_with(prefix))
    {
        "cohere"
    } else if segment.starts_with("flux") {
        "bfl"
    } else if segment.starts_with("breeze-tts") {
        "breezeblue"
    } else if segment.starts_with("eleven_")
        || segment.starts_with("eleven-")
        || segment.starts_with("scribe_v")
    {
        "elevenlabs"
    } else if segment.starts_with("keenable-") || segment == "keenable" {
        "keenable"
    } else if segment.starts_with("tavily-") || segment == "tavily" {
        "tavily"
    } else if segment.starts_with("exa-") || segment == "exa" {
        "exa"
    } else {
        "custom"
    }
}

/// Whether a catalog `provider` namespace is the first-party vendor of `bare_model`.
#[must_use]
pub fn is_native_model_provider(provider: &str, bare_model: &str) -> bool {
    if bare_model.contains('/') {
        return false;
    }
    let vendor = infer_model_vendor(bare_model);
    vendor != "custom"
        && (provider == vendor
            || matches!(
                (provider, vendor),
                ("moonshotai", "moonshot") | ("x-ai", "xai") | ("zai", "zhipu")
            ))
}
