//! Which service is meant, and which model a service-specific name stands for.
//!
//! Only the structure of a name is used. A prefix, tag or date that is not
//! recognized stays part of the name, because it can stand for another model.

use std::borrow::Cow;

use crate::canonicalize_ingress_model;

/// A service that offers models, or a creator whose name is used as a prefix.
struct Service {
    /// The name in models.dev. Services with a name of their own there stay
    /// apart, such as `moonshotai-cn` and plans for coding tools.
    slug: &'static str,
    /// Set if the vendor runs this service for its own models.
    vendor: Option<&'static str>,
    /// Other names for the same service, also as a prefix. A channel such as
    /// Azure or Codex is not another name for the vendor. It has limits of its
    /// own.
    aliases: &'static [&'static str],
    /// Other prefixes for the vendor's models, for example at Hugging Face.
    prefixes: &'static [&'static str],
}

const fn own(
    slug: &'static str,
    vendor: &'static str,
    aliases: &'static [&'static str],
    prefixes: &'static [&'static str],
) -> Service {
    Service {
        slug,
        vendor: Some(vendor),
        aliases,
        prefixes,
    }
}

const fn channel(slug: &'static str, aliases: &'static [&'static str]) -> Service {
    Service {
        slug,
        vendor: None,
        aliases,
        prefixes: &[],
    }
}

/// Prefixes that are not here can mark a fine-tune or a customer's own model.
/// A channel is only listed if the catalog uses it in front of the usual names
/// of models from several vendors, or if it is a well-known cloud platform.
const SERVICES: &[Service] = &[
    own("anthropic", "anthropic", &[], &[]),
    own("openai", "openai", &[], &[]),
    own("google", "google", &["gemini", "google-ai-studio"], &[]),
    own("xai", "xai", &["x-ai", "grok"], &[]),
    own("deepseek", "deepseek", &[], &["deepseek-ai"]),
    own("moonshotai", "moonshot", &["moonshot", "kimi"], &[]),
    own("mistral", "mistral", &[], &["mistralai"]),
    own("zhipuai", "zhipu", &["zhipu", "glm"], &["zai-org"]),
    own("zai", "zhipu", &["z-ai"], &[]),
    own("minimax", "minimax", &[], &["minimaxai"]),
    own("meta", "meta", &["llama"], &["meta-llama"]),
    own("alibaba", "qwen", &["qwen", "dashscope"], &[]),
    own("cohere", "cohere", &[], &[]),
    own("subq", "subq", &["subquadratic"], &[]),
    own(
        "volcengine",
        "bytedance",
        &["volcengine-ark", "doubao", "bytedance"],
        &[],
    ),
    channel("amazon-bedrock", &["bedrock", "aws-bedrock", "aws-mantle"]),
    channel(
        "google-vertex",
        &["vertex", "vertex-ai", "vertex_ai", "vertex-openai"],
    ),
    channel("google-vertex-anthropic", &["vertex-anthropic"]),
    channel("azure", &["azure-openai", "azure-anthropic"]),
    channel("openrouter", &[]),
    channel(
        "cloudflare-workers-ai",
        &["cloudflare", "@cf", "workers-ai"],
    ),
    channel("auto", &[]),
    channel("canopywave", &[]),
    channel("cline-pass", &[]),
    channel("consensusprotocol", &[]),
    channel("deepinfra", &[]),
    channel("fireworks-ai", &["fireworks"]),
    channel("flexai", &[]),
    channel("infer", &[]),
    channel("inference.net", &[]),
    channel("morph", &[]),
    channel("novita-ai", &["novita"]),
    channel("runware", &[]),
    channel("scx-ai", &["scx-ai-gp"]),
    channel("togetherai", &["together-ai"]),
    channel("zenifra", &[]),
];

const BEDROCK_REGIONS: &[&str] = &[
    "global.", "us.", "eu.", "apac.", "jp.", "au.", "ca.", "in.", "us-gov.",
];

const BEDROCK_VENDORS: &[&str] = &[
    "anthropic.",
    "amazon.",
    "deepseek.",
    "google.",
    "meta.",
    "minimax.",
    "mistral.",
    "moonshot.",
    "moonshotai.",
    "nvidia.",
    "openai.",
    "qwen.",
    "writer.",
    "xai.",
    "zai.",
];

fn is(names: &[&str], name: &str) -> bool {
    names.iter().any(|known| known.eq_ignore_ascii_case(name))
}

fn service(name: &str) -> Option<&'static Service> {
    SERVICES
        .iter()
        .find(|service| service.slug.eq_ignore_ascii_case(name) || is(service.aliases, name))
}

#[cfg(test)]
pub(crate) fn is_channel(name: &str) -> bool {
    service(name).is_some_and(|service| service.vendor.is_none())
}

/// The models.dev name of a service, if it is known under another one.
pub(crate) fn service_slug(name: &str) -> Option<&'static str> {
    service(name).map(|service| service.slug)
}

/// Whether `vendor` offers its own models under this service name.
pub(crate) fn is_vendors_own(name: &str, vendor: &str) -> bool {
    service(name).is_some_and(|service| service.vendor == Some(vendor))
}

fn same_service(left: &str, right: &str) -> bool {
    left.eq_ignore_ascii_case(right)
        || service_slug(left).is_some_and(|slug| Some(slug) == service_slug(right))
}

/// `kimi/…` is not a prefix, because Alibaba uses it for an offering of its own:
/// `kimi/kimi-k3.1-pro` takes other levels there than `kimi-k3.1-pro`.
fn prefix_service(part: &str) -> Option<&'static Service> {
    if part.eq_ignore_ascii_case("kimi") {
        return None;
    }
    SERVICES.iter().find(|service| {
        service.slug.eq_ignore_ascii_case(part)
            || is(service.aliases, part)
            || is(service.prefixes, part)
    })
}

/// Whether a request goes to another service than the vendor's own. Without a
/// provider the name can tell it: `fireworks/glm-5.3` or `us.anthropic.claude-…`.
/// If that does not tell it either, the answer is no.
pub(crate) fn is_foreign(provider: &str, id: &str, vendor: &str) -> bool {
    let provider = provider.trim();
    if !provider.is_empty() {
        return !is_vendors_own(provider, vendor);
    }
    match id.split_once('/') {
        Some((prefix, _)) if prefix.eq_ignore_ascii_case("models") => vendor != "google",
        Some((prefix, _)) => {
            prefix_service(prefix).is_none_or(|service| service.vendor != Some(vendor))
        }
        None => id.ends_with("@default") || bedrock_model(id).is_some(),
    }
}

/// The readings of one model name at one service.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Name<'a> {
    /// As written, without context markers.
    pub(crate) id: &'a str,
    /// Without a prefix that repeats the service: `xai/grok-4.5` at `xai`.
    pub(crate) at_service: &'a str,
    /// The vendor's name of the model. `None` if the name has a prefix that
    /// nobody knows, so it can be any model.
    pub(crate) model: Option<&'a str>,
}

impl<'a> Name<'a> {
    pub(crate) fn new(provider: &str, id: &'a str) -> Self {
        let id = canonicalize_ingress_model(id).unwrap_or_default();
        let at_service = match id.split_once('/') {
            Some((prefix, name)) if !name.contains('/') && same_service(prefix, provider) => name,
            _ => id,
        };
        let model = without_path(provider, id).map(|name| {
            let name = bedrock_model(name).unwrap_or(name);
            name.strip_suffix("@default").unwrap_or(name)
        });
        Self {
            id,
            at_service,
            model: model.filter(|name| !name.is_empty()),
        }
    }

    /// Names under which the same model can be listed, the closest first. All
    /// of them drop something, so what they find is only an estimate.
    pub(crate) fn related(&self) -> impl Iterator<Item = &'a str> + use<'a> {
        let local = strip_bedrock_region(self.at_service).unwrap_or(self.at_service);
        let id = self.id;
        [Some(local), self.model]
            .into_iter()
            .flatten()
            .flat_map(|name| {
                let untagged = without_tag(name);
                [name, untagged, without_date(untagged)]
            })
            .filter(move |name| *name != id)
    }
}

/// The name without the path of a service or vendor. `None` if a part of the
/// path is not known.
fn without_path<'a>(provider: &str, id: &'a str) -> Option<&'a str> {
    let Some((path, name)) = id.rsplit_once('/') else {
        return Some(id);
    };
    let known = if let Some(owner) = path.strip_suffix("models") {
        // `models/…`, `…/publishers/google/models/…` and the models that
        // Fireworks itself offers. A customer's own models have other owners.
        let mut parts = owner.trim_end_matches('/').rsplit('/');
        let (last, kind) = (parts.next().unwrap_or_default(), parts.next());
        owner.is_empty()
            || kind == Some("publishers")
            || (kind == Some("accounts") && last == "fireworks")
    } else if path.starts_with("arn:aws") {
        // Other resources have opaque names.
        path.contains(":bedrock:")
            && (path.ends_with(":foundation-model") || path.ends_with(":inference-profile"))
    } else {
        path.split('/')
            .all(|part| same_service(part, provider.trim()) || prefix_service(part).is_some())
    };
    known.then_some(name.trim())
}

fn strip_any<'a>(name: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    prefixes.iter().find_map(|prefix| {
        let (head, rest) = name.split_at_checked(prefix.len())?;
        head.eq_ignore_ascii_case(prefix).then_some(rest)
    })
}

/// `anthropic.claude…` for `us.anthropic.claude…`.
fn strip_bedrock_region(name: &str) -> Option<&str> {
    strip_any(name, BEDROCK_REGIONS).filter(|rest| strip_any(rest, BEDROCK_VENDORS).is_some())
}

/// `claude-opus-4-6` for `us.anthropic.claude-opus-4-6-v1:0`.
fn bedrock_model(name: &str) -> Option<&str> {
    let name = strip_any(strip_bedrock_region(name).unwrap_or(name), BEDROCK_VENDORS)?;
    Some(strip_bedrock_version(name).unwrap_or(name))
}

/// Strips `-v1`, `-v1:0` and `-1:0`. A lone `-1` can belong to the name.
fn strip_bedrock_version(name: &str) -> Option<&str> {
    let (rest, minor) = match name.rsplit_once(':') {
        Some((rest, minor)) => (rest, Some(minor)),
        None => (name, None),
    };
    let (rest, major) = rest.rsplit_once('-')?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    let version = major.strip_prefix('v');
    (digits(version.unwrap_or(major))
        && minor.is_none_or(digits)
        && (version.is_some() || minor.is_some()))
    .then_some(rest)
}

/// Without a tag of the service, such as `:free`.
fn without_tag(name: &str) -> &str {
    let start = name.rfind('/').map_or(0, |slash| slash + 1);
    match name[start..].find(':') {
        Some(colon) if colon > 0 => &name[..start + colon],
        _ => name,
    }
}

/// Without the date of a snapshot: `-20250929`, `@20250929` or `-2025-09-29`.
pub(crate) fn without_date(name: &str) -> &str {
    let bytes = name.as_bytes();
    let date = |digits: &[u8]| {
        let two = |at: usize| (digits[at] - b'0') * 10 + digits[at + 1] - b'0';
        digits.iter().all(u8::is_ascii_digit)
            && digits.starts_with(b"20")
            && (1..=12).contains(&two(4))
            && (1..=31).contains(&two(6))
    };
    if let Some(split) = bytes.len().checked_sub(9)
        && split > 0
        && matches!(bytes[split], b'-' | b'@')
        && date(&bytes[split + 1..])
    {
        return &name[..split];
    }
    if let Some(split) = bytes.len().checked_sub(11)
        && split > 0
        && let [b'-', y1, y2, y3, y4, b'-', m1, m2, b'-', d1, d2] = bytes[split..]
        && date(&[y1, y2, y3, y4, m1, m2, d1, d2])
    {
        return &name[..split];
    }
    name
}

/// One spelling for names that differ in case or write `4-1` for `4.1`.
pub(crate) fn spelling(name: &str) -> Cow<'_, str> {
    let bytes = name.as_bytes();
    let is_version_dash = |index: usize| {
        bytes[index] == b'-'
            && index > 0
            && bytes[index - 1].is_ascii_digit()
            && bytes.get(index + 1).is_some_and(u8::is_ascii_digit)
    };
    if !(0..bytes.len()).any(|index| bytes[index].is_ascii_uppercase() || is_version_dash(index)) {
        return Cow::Borrowed(name);
    }
    let spelled = name.char_indices().map(|(index, character)| {
        if is_version_dash(index) {
            '.'
        } else {
            character.to_ascii_lowercase()
        }
    });
    Cow::Owned(spelled.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_prefixes_lead_to_the_model() {
        for (provider, id, model) in [
            ("", "kimi-k3", Some("kimi-k3")),
            ("openrouter", "moonshotai/kimi-k3", Some("kimi-k3")),
            ("", "openrouter/moonshotai/kimi-k3", Some("kimi-k3")),
            ("", "@cf/zai-org/glm-5.3", Some("glm-5.3")),
            ("", "models/gemini-2.5-pro", Some("gemini-2.5-pro")),
            ("moonshot", "kimi/kimi-k3", Some("kimi-k3")),
            ("alibaba", "kimi/kimi-k3", None),
            ("", "kimi/kimi-k3", None),
            (
                "vertex",
                "projects/p/locations/l/publishers/google/models/gemini-2.5-pro",
                Some("gemini-2.5-pro"),
            ),
            ("", "claude-opus-4-6@default", Some("claude-opus-4-6")),
            ("", "global.openai.gpt-6-sol", Some("gpt-6-sol")),
            (
                "bedrock",
                "us.anthropic.claude-opus-4-1-20250805-v1:0",
                Some("claude-opus-4-1-20250805"),
            ),
            ("", "openai.gpt-oss-120b-1:0", Some("gpt-oss-120b")),
            (
                "",
                "arn:aws:bedrock:us-east-1::foundation-model/deepseek.v3-v1:0",
                Some("v3"),
            ),
            ("", "accounts/fireworks/models/glm-5p3", Some("glm-5p3")),
            // The service named in the query is a known prefix too.
            ("house", "house/gpt-5.4", Some("gpt-5.4")),
            // These can be any model.
            ("", "house/gpt-5.4", None),
            ("", "openai/acme/gpt-5.4", None),
            ("", "accounts/acme/models/glm-5p3", None),
            ("", "projects/p/locations/l/models/gpt-5.4", None),
            (
                "",
                "arn:aws:bedrock:us-east-1:1:application-inference-profile/gpt-5.4",
                None,
            ),
            ("", "ft:gpt-4o-mini:acme::openai/x", None),
            ("", "openai/", None),
            ("", " [1m] ", None),
        ] {
            assert_eq!(Name::new(provider, id).model, model, "{provider} {id}");
        }
    }

    #[test]
    fn only_the_vendors_own_service_is_not_foreign() {
        for (provider, id, vendor, foreign) in [
            ("moonshotai", "kimi-k3", "moonshot", false),
            ("Kimi", "kimi-k3", "moonshot", false),
            ("zai", "glm-5.3", "zhipu", false),
            ("gemini", "gemini-4-argon", "google", false),
            ("", "kimi-k3", "moonshot", false),
            ("", "moonshotai/kimi-k3", "moonshot", false),
            ("", "models/gemini-4-argon", "google", false),
            // Regions, plans and resellers have names of their own.
            ("moonshotai-cn", "kimi-k3", "moonshot", true),
            ("kimi-code-plan-global", "k3", "moonshot", true),
            ("minimax-coding-plan", "MiniMax-M4", "minimax", true),
            ("alibaba", "kimi-k3", "moonshot", true),
            ("google-vertex", "gemini-4-argon", "google", true),
            ("weather", "kimi-k3", "moonshot", true),
            ("", "openrouter/moonshotai/kimi-k3", "moonshot", true),
            ("", "us.anthropic.claude-opus-4-7", "anthropic", true),
            ("", "claude-opus-4-7@default", "anthropic", true),
            (
                "",
                "publishers/google/models/gemini-4-argon",
                "google",
                true,
            ),
        ] {
            assert_eq!(is_foreign(provider, id, vendor), foreign, "{provider} {id}");
        }
        assert_eq!(service_slug("zai"), Some("zai"));
        assert_eq!(service_slug("vertex"), Some("google-vertex"));
        assert_eq!(
            service_slug("vertex-anthropic"),
            Some("google-vertex-anthropic")
        );
        assert_eq!(service_slug("moonshotai-cn"), None);
    }

    #[test]
    fn only_dates_versions_and_tags_are_dropped() {
        for (name, kept) in [
            ("claude-opus-4-1-20250805", "claude-opus-4-1"),
            ("claude-opus-4-1@20250805", "claude-opus-4-1"),
            ("gpt-5.4-2026-03-05", "gpt-5.4"),
            ("model-20251305", "model-20251305"),
            ("model-12345678", "model-12345678"),
            ("model-2026-13-05", "model-2026-13-05"),
            ("kimi-k2-0905", "kimi-k2-0905"),
            ("-20250805", "-20250805"),
            ("é-20250805", "é"),
        ] {
            assert_eq!(without_date(name), kept);
        }
        for (name, kept) in [
            ("a/b:free", "a/b"),
            ("a/b:peft:9", "a/b"),
            ("hf:a/b", "hf:a/b"),
            (":free", ":free"),
        ] {
            assert_eq!(without_tag(name), kept);
        }
        assert_eq!(bedrock_model("deepseek.v3.2"), Some("v3.2"));
        assert_eq!(bedrock_model("us.house.gpt-5"), None);
        assert_eq!(strip_bedrock_version("llama-3-1"), None);
        assert_eq!(spelling("GLM-4-5-Air"), "glm-4.5-air");
        assert!(matches!(spelling("glm-4.5-air"), Cow::Borrowed(_)));
    }
}
