//! What a host learns about a model, and how it hands facts to a conversion.
use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, ModelFacts, RequestOptions, RequestTranslation, diagnostics::Omission,
};
use koaiu_models::{
    Capabilities, EffortFit, EffortLevels, Fact, FactSource, ImageAction, ModelQuery,
    ResolvedModel, anthropic, canonical_model,
    google::{self, VertexRegionScope},
    is_image_only_model, kimi, minimax, normalize_supported_image_model, openai, qwen, xai, zhipu,
};
use serde_json::{Value, json};

const CHAT: Dialect = Dialect::OpenAiChatCompletions;
const RESPONSES: Dialect = Dialect::OpenAiResponses;
const MESSAGES: Dialect = Dialect::AnthropicMessages;
const GEMINI: Dialect = Dialect::GeminiGenerateContent;
const TEXT: [Dialect; 4] = [CHAT, RESPONSES, MESSAGES, GEMINI];

fn resolve<'a>(provider: &'a str, id: &'a str) -> ResolvedModel<'a> {
    ModelQuery { provider, id }.resolve()
}

fn value<T>(fact: Option<Fact<T>>) -> Option<T> {
    fact.map(|fact| fact.value)
}

fn sources(model: &ResolvedModel<'_>) -> Vec<(FactSource, Option<&'static str>)> {
    let entries = model.evidence();
    entries
        .map(|entry| (entry.source, entry.listed_as))
        .collect()
}

#[test]
fn spellings_find_the_entry_of_the_service() {
    for (provider, id, listed) in [
        ("anthropic", "claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("Anthropic", " CLAUDE-SONNET-5-5 ", "claude-sonnet-5-5"),
        ("anthropic", "claude-sonnet-5.5[1m]", "claude-sonnet-5-5"),
        (
            "anthropic",
            "anthropic/claude-sonnet-5-5 [1M]",
            "claude-sonnet-5-5",
        ),
        ("moonshotai", "Kimi-K3", "kimi-k3"),
        ("moonshot", "kimi/kimi-k3", "kimi-k3"),
        ("minimax", "minimax-m4", "MiniMax-M4"),
        ("x-ai", "grok-4-3", "grok-4.3"),
        ("zhipu", "GLM-5.3", "glm-5.3"),
    ] {
        let model = resolve(provider, id);
        assert!(
            sources(&model).contains(&(FactSource::Provider, Some(listed))),
            "{provider} {id}"
        );
        // Another service has no claim to that entry, even if the same vendor
        // runs it.
        for other in ["weather", "moonshotai-cn", "minimax-coding-plan", "zai"] {
            let elsewhere = resolve(other, id);
            assert!(
                elsewhere
                    .evidence()
                    .all(|e| e.source != FactSource::Provider),
                "{other} {id}"
            );
        }
    }
    for id in ["demo-anemometer", "", "  ", "[1m]"] {
        let unknown = resolve("weather", id);
        assert_eq!(unknown.evidence().count(), 0);
        assert_eq!(unknown.prompt_limit(), None);
        assert_eq!(unknown.effort("high"), EffortFit::Unknown);
    }
}

#[test]
fn the_same_model_is_known_at_every_channel() {
    use FactSource::{Catalog, Provider, Related, Vendor, VendorElsewhere};
    // Service, name there, source of the context window and its size.
    for (provider, id, source, window) in [
        ("openai", "gpt-6-sol", Vendor, 1_050_000),
        ("azure", "gpt-6-sol", Catalog, 1_050_000),
        ("openrouter", "openai/gpt-6-sol", Catalog, 1_050_000),
        ("bedrock", "global.openai.gpt-6-sol", Catalog, 1_050_000),
        ("vertex", "claude-opus-4-7@default", Catalog, 1_000_000),
        // The catalog does not have this name, or claims more than Anthropic.
        ("azure", "mistral-5-0-flash", VendorElsewhere, 1_048_576),
        ("moonshotai", "kimi-k3", Vendor, 1_048_576),
        // Kimi documents "1M" for this one, which is not a number of tokens.
        ("moonshotai", "kimi-k3.1-pro", Provider, 1_048_576),
        ("openrouter", "moonshotai/kimi-k3", Catalog, 1_048_576),
        ("bedrock", "global.moonshotai.kimi-k3", Catalog, 1_048_576),
        (
            "bedrock",
            "jp.moonshotai.kimi-k3",
            VendorElsewhere,
            1_048_576,
        ),
        ("bedrock", "jp.moonshotai.kimi-k2.6", Related, 262_144),
        (
            "fireworks",
            "accounts/fireworks/models/kimi-k3",
            Catalog,
            1_048_576,
        ),
        ("bedrock", "global.xai.grok-4.7", Catalog, 524_288),
        ("xai", "grok-4.7", Provider, 500_000),
    ] {
        let found = resolve(provider, id).context_window().unwrap();
        assert_eq!(
            (found.source, found.value),
            (source, window),
            "{provider} {id}"
        );
    }
    // The reply can be shorter at another service.
    let reply = |provider, id| value(resolve(provider, id).max_output_tokens());
    assert_eq!(reply("moonshotai", "kimi-k3"), Some(1_048_576));
    assert_eq!(reply("bedrock", "global.moonshotai.kimi-k3"), Some(128_000));
}

#[test]
fn similar_names_are_other_models() {
    for id in [
        "kimi-k30",
        "kimi-k3-mini",
        "k33",
        "minimax-m40",
        "qwen3.8-maxi",
        "deepseek-v4-pro-0814x",
        "grok-4.70",
        "gpt-6-solar",
        // Somebody's own model or deployment.
        "acme/kimi-k3",
        "acme/gpt-6-sol",
        "openai/acme/gpt-6-sol",
        "accounts/acme/models/kimi-k3",
        "projects/p/locations/l/endpoints/42",
        "arn:aws:bedrock:us-east-1:1:provisioned-model/kimi-k3",
        "ft:gpt-6-sol:acme::x1",
    ] {
        let model = resolve("", id);
        assert_eq!(value(model.context_window()), None, "{id}");
        assert!(sources(&model).is_empty(), "{id}");
        assert!(
            !matches!(model.effort("high"), EffortFit::Accepted(_)),
            "{id}"
        );
    }
    // A fine-tune has its own entry, and the vendor's list is not claimed for it.
    let tuned = resolve("", "glm-5.3-abliterated");
    assert_eq!(tuned.effort("high"), EffortFit::Listed("high"));
    assert_eq!(
        resolve("", "glm-5.3").effort("high"),
        EffortFit::Accepted("high")
    );
}

#[test]
fn missing_evidence_differs_from_a_negative_statement() {
    let reasoning = |id| value(resolve("xai", id).reasoning());
    assert_eq!(reasoning("grok-4.5"), Some(true));
    assert_eq!(reasoning("grok-imagine-image"), Some(false));
    assert_eq!(reasoning("grok-99"), None);
    // The entry exists and does not say which levels the model takes.
    let old = resolve("zhipuai", "glm-4.6");
    assert_eq!(value(old.reasoning()), Some(true));
    assert_eq!(old.reasoning_efforts(), None);
    // A model that does not reason has no levels, and the source says so.
    let image = resolve("moonshotai", "kimi-k2-0905");
    assert_eq!(value(image.reasoning()), Some(false));
    let levels = image.reasoning_efforts().unwrap();
    assert!(levels.value.is_empty() && !levels.source.is_verified());
    assert_eq!(image.effort("high"), EffortFit::Unlisted);
}

#[test]
fn context_input_and_output_stay_apart() {
    let sol = resolve("openai", "gpt-6.2-sol");
    assert_eq!(value(sol.context_window()), Some(1_050_000));
    assert_eq!(value(sol.max_input_tokens()), Some(922_000));
    assert_eq!(value(sol.prompt_limit()), Some(922_000));
    assert_eq!(value(sol.max_output_tokens()), Some(128_000));
    // Gemini documents limits for the input and the output instead.
    let flash = resolve("", "models/gemini-2.5-flash").native().facts();
    assert_eq!(flash.max_input_tokens, Some(1_048_576));
    assert_eq!(flash.max_output_tokens, Some(65_536));

    let native = |id| {
        let facts = resolve("", id).native().facts();
        (facts.context_window, facts.max_output_tokens)
    };
    for (id, limits) in [
        (
            "us.anthropic.claude-opus-4-1-20250805-v1:0",
            (Some(200_000), None),
        ),
        ("muse-ember-1.1", (Some(1_048_576), Some(524_288))),
        ("mistral-5-flash:batch", (Some(1_048_576), Some(262_144))),
        ("deepseek-ai/DeepSeek-V4-Pro-0813", (Some(1_000_000), None)),
        // The vendor documents no token limits for these.
        ("muse-image-1.0", (None, None)),
        ("subq-snap-1.3", (Some(393_216), None)),
        // A family name is not a limit.
        ("claude-opus-9", (None, None)),
        ("gpt-9", (None, None)),
        ("gemini-9-pro", (None, None)),
        ("muse-spark-9", (None, None)),
        ("subq-savant-9", (None, None)),
    ] {
        assert_eq!(native(id), limits, "{id}");
    }
    // Entries of the catalog that claim more than the vendor documents.
    for (provider, id, documented, source) in [
        ("subq", "subq-savant-1.4", 128_000, FactSource::Vendor),
        (
            "vertex",
            "google-vertex/gemini-4-argon",
            65_536,
            FactSource::VendorElsewhere,
        ),
        (
            "meta",
            "meta/muse-spark-1.3-contributor",
            131_072,
            FactSource::Vendor,
        ),
        ("alibaba", "qwen4-max", 131_072, FactSource::Vendor),
    ] {
        let model = resolve(provider, id);
        let limit = model.max_output_tokens().unwrap();
        assert_eq!((limit.value, limit.source), (documented, source));
        assert!(
            model
                .evidence()
                .any(|entry| entry.facts.max_output_tokens > Some(documented)),
            "{id}"
        );
    }
}

/// Levels that nothing confirms for the service.
#[test]
fn listed_levels_are_answered_and_marked() {
    use EffortFit::{Listed, Unlisted};
    for (provider, id, levels) in [
        // The vendor documents these for its own service.
        (
            "openrouter",
            "moonshotai/kimi-k3",
            &["low", "high", "max"][..],
        ),
        (
            "openrouter",
            "qwen/qwen3.8-max",
            &["low", "medium", "xhigh"],
        ),
        (
            "minimax-coding-plan",
            "MiniMax-M4",
            &["low", "medium", "high", "xhigh", "max"],
        ),
        // This crate has no rule for the names of a plan.
        (
            "kimi-code-plan-global",
            "k3",
            &["none", "low", "high", "max"],
        ),
        ("", "k3-256k", &["none", "low", "high", "max"]),
    ] {
        let model = resolve(provider, id);
        let listed = model.reasoning_efforts().unwrap();
        assert!(listed.value.iter().eq(levels.iter().copied()), "{id}");
        assert!(!listed.source.is_verified());
        for label in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
            let expected = if levels.contains(&label) {
                Listed(label)
            } else {
                Unlisted
            };
            assert_eq!(model.effort(label), expected, "{id} {label}");
            assert_eq!(model.effort(label).level(), None);
        }
    }
}

#[test]
fn published_rules_follow_each_model() {
    use EffortFit::{Accepted, Substituted, Unknown, Unsupported};
    for (id, label, expected) in [
        ("claude-opus-5-6", "MAX", Accepted("max")),
        ("claude-opus-5-6", "minimal", Unsupported),
        ("claude-opus-4-1", "high", Unknown),
        ("gpt-6-sol", "none", Accepted("none")),
        ("gpt-6-astra", "none", Unsupported),
        ("gpt-5.6-terra", "max", Accepted("max")),
        ("gpt-5.6-terra", "low", Unknown),
        ("xai/grok-4.7", "extra-high", Accepted("xhigh")),
        ("grok-4.5", "xhigh", Substituted("high")),
        ("grok-4.5", "minimal", Substituted("low")),
        ("grok-composer-2.5-fast", "low", Unsupported),
        ("glm-5.3-flash", "none", Substituted("low")),
        ("glm-5.3-flash", "medium", Substituted("high")),
        ("glm-4.6", "none", Unknown),
        ("glm-4.6", "low", Substituted("high")),
        ("muse-spark-1.3", "max", Accepted("max")),
        ("muse-spark-1.3-contributor", "max", Substituted("xhigh")),
        ("muse-spark-1.3", "none", Unsupported),
        ("mistral-large-4", "max", Substituted("high")),
        ("mistral-5-nano", "medium", Substituted("high")),
        ("mistral-small-2603", "none", Accepted("none")),
        // Direct Kimi and MiniMax API, and Alibaba's Chat Completions.
        ("kimi-k3", "high", Accepted("high")),
        ("kimi-k3.1-pro-highspeed", "medium", Unsupported),
        ("kimi-k3-1-pro", "none", Unsupported),
        ("kimi-k3.2-flash", "medium", Accepted("medium")),
        ("kimi-k3.2-pro", "high", Unknown),
        ("minimax-m4-highspeed", "xhigh", Accepted("xhigh")),
        ("MiniMax-M3.1-Flash", "none", Unsupported),
        ("MiniMax-M3", "high", Unsupported),
        ("MiniMax-M2.7", "high", Unknown),
        ("qwen4-max", "none", Accepted("none")),
        ("qwen4-max", "minimal", Substituted("low")),
        ("qwen4-35b-a3b", "medium", Substituted("high")),
        ("qwen4-35b-a3b", "max", Substituted("xhigh")),
        ("qwen3.8-flash", "medium", Accepted("medium")),
        ("qwen3-8-max-0902", "high", Substituted("xhigh")),
        ("qwen3.6-flash", "none", Accepted("none")),
        ("qwen3.8-2.4t-a95b", "none", Unknown),
        ("qwen3.8-max-0903", "high", Unknown),
        ("qwen4-max:free", "high", Unknown),
        ("subq-savant-1.4", "medium", Substituted("high")),
        ("subq-savant-1.4", "none", Unsupported),
        ("deepseek-v4-pro", "medium", Unsupported),
        ("deepseek-ai/DeepSeek-V4-Pro-0813", "max", Accepted("max")),
        ("bedrock/us.xai.grok-4.7", "xhigh", Accepted("xhigh")),
        ("azure/grok-4-3", "max", Substituted("high")),
        ("glm-5.3-air", "low", Unknown),
        ("glm-5.3-air", "medium", Substituted("high")),
        ("models/gemini-4-carbon", "high", Accepted("high")),
        ("models/gemini-4-carbon", "xhigh", Unsupported),
        // This model takes a token budget.
        ("gemini-2.5-pro", "high", Unknown),
        // Only the family is known. Its substitutions hold, its levels do not.
        ("grok-99", "high", Unknown),
        ("grok-99", "xhigh", Unknown),
        ("grok-99", "max", Substituted("high")),
        ("muse-spark-9", "max", Unknown),
        ("subq-savant-9", "minimal", Substituted("low")),
        ("glm-9", "max", Unknown),
    ] {
        let native = resolve("", id).native();
        assert_eq!(native.effort(label), expected, "{id} {label}");
    }
    let spark = resolve("meta", "muse-spark-1.3");
    assert_eq!(spark.effort("minimal"), Accepted("minimal"));
    assert_eq!(spark.messages_effort("minimal"), Substituted("low"));
    assert_eq!(spark.messages_effort("max"), Accepted("max"));
}

/// Kimi's own API and Alibaba offer different levels for the same model.
/// Alibaba documents low, medium, high and max for `kimi-k3.1-pro`, and only max
/// for `kimi/kimi-k3.1-pro`:
/// <https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions/>.
/// The included catalog does not have these statements.
#[test]
fn a_model_keeps_the_levels_of_each_service() {
    use EffortFit::{Accepted, Listed, Unknown, Unlisted, Unsupported};
    let at_kimi = resolve("moonshotai", "kimi-k3.1-pro");
    assert_eq!(at_kimi.effort("low"), Accepted("low"));
    assert_eq!(at_kimi.effort("medium"), Unsupported);

    // Kimi's documentation does not confirm or deny anything here.
    let at_alibaba = resolve("alibaba", "kimi-k3.1-pro");
    assert_eq!(at_alibaba.effort("low"), Listed("low"));
    assert_eq!(at_alibaba.effort("medium"), Unlisted);
    let other_offering = resolve("alibaba", "kimi/kimi-k3.1-pro");
    assert_eq!(value(other_offering.reasoning()), Some(true));
    assert_eq!(other_offering.reasoning_efforts(), None);
    assert_eq!(other_offering.effort("low"), Unknown);

    let documented = |labels: &[&str]| {
        let mut facts = Capabilities::default();
        facts.reasoning_efforts = EffortLevels::from_labels(labels);
        facts
    };
    let at_alibaba = at_alibaba.with_local(documented(&["low", "medium", "high", "max"]));
    assert_eq!(at_alibaba.effort("medium"), Accepted("medium"));
    let other_offering = other_offering.with_local(documented(&["max"]));
    assert_eq!(other_offering.effort("low"), Unsupported);
    let shared = EffortLevels::shared_by([&at_kimi, &at_alibaba, &other_offering]);
    assert!(shared.unwrap().iter().eq(["max"]));
}

#[test]
fn smaller_and_undecided_models_are_not_widened() {
    let window = |provider, id| value(resolve(provider, id).context_window());
    assert_eq!(window("", "k3-256k"), Some(262_144));
    assert_eq!(window("kimi-code-plan-global", "k3-256k"), Some(262_144));
    assert_eq!(canonical_model("k3-256k"), None);
    assert_eq!(canonical_model("k3"), Some("kimi-k3"));
    assert!(kimi::is_k3_model("k3-256k"));
    // "1M" is not a number of tokens, and a window is not a limit for a reply.
    let flash = resolve("moonshotai", "kimi-k3.2-flash").native().facts();
    assert_eq!(
        (flash.context_window, flash.max_output_tokens),
        (None, None)
    );
    assert_eq!(
        kimi::profile("kimi-k3.2-flash").unwrap().default_effort,
        "max"
    );
    assert_eq!(kimi::profile("k3.2-flash"), None);

    // A switch is not a level.
    let m3 = resolve("minimax", "MiniMax-M3");
    assert_eq!(value(m3.reasoning()), Some(true));
    assert!(m3.reasoning_efforts().unwrap().value.is_empty());
    let [m3, m4] = ["MiniMax-M3", "minimax-m4"].map(|id| minimax::profile(id).unwrap());
    assert!(m3.thinking_toggle && !m4.thinking_toggle);
    assert_eq!((m3.default_effort, m4.default_effort), (None, Some("max")));
}

#[test]
fn limits_of_qwen_depend_on_thinking() {
    let limits = |id, thinking| {
        let facts = qwen::limits(id, thinking)?;
        assert_eq!(facts.context_window, Some(1_000_000));
        Some((facts.max_input_tokens?, facts.max_output_tokens?))
    };
    assert_eq!(limits("qwen4-max", false), Some((991_808, 131_072)));
    assert_eq!(limits("qwen4-max", true), Some((983_616, 262_144)));
    for id in ["qwen3.8-max", "qwen3.8-flash"] {
        assert_eq!(limits(id, false), Some((991_808, 131_072)));
        assert_eq!(limits(id, true), Some((983_616, 131_072)));
    }
    assert_eq!(limits("qwen3.8-max-0902", true), None);

    // Without the mode only the smaller numbers are safe, although the catalog
    // lists the larger one.
    let model = resolve("alibaba", "qwen4-max");
    assert_eq!(value(model.prompt_limit()), Some(983_616));
    assert_eq!(value(model.max_output_tokens()), Some(131_072));
    let thinking = model.with_local(qwen::limits("qwen4-max", true).unwrap());
    assert_eq!(value(thinking.max_output_tokens()), Some(262_144));

    // The levels are documented for Chat Completions only.
    assert_eq!(model.effort("high"), EffortFit::Accepted("high"));
    assert_eq!(model.effort("medium"), EffortFit::Substituted("high"));
    assert_eq!(model.messages_effort("high"), EffortFit::Listed("high"));
    assert_eq!(model.messages_effort("medium"), EffortFit::Unknown);
    assert_eq!(model.native().messages_effort("high"), EffortFit::Unknown);
    assert_eq!(
        qwen::chat_profile("qwen4-max").unwrap().default_effort,
        "high"
    );
}

#[test]
fn exact_names_prefixes_and_aliases_keep_their_meaning() {
    let flare = openai::image_profile("gpt-image-2.6-flare").unwrap();
    assert_eq!((flare.release, flare.codex_direct), ((2, 6), true));
    assert!(!openai::image_profile("gpt-image-1").unwrap().codex_direct);
    assert_eq!(openai::image_profile("gpt-image-2.6-flare-x"), None);

    assert!(zhipu::is_glm53_flash("zai/glm-5.3-flashx-legal"));
    assert!(!zhipu::is_glm53_flash("glm-5.3"));
    assert!(xai::is_fast_reference_model("xai/grok-4.7-fast"));
    assert!(!xai::is_fast_reference_model("grok-4.7-fast-x"));

    // Published without a profile, so nothing is claimed about its levels.
    assert_eq!(
        anthropic::canonical_model("claude-opus-4.1"),
        Some("claude-opus-4-1")
    );
    assert!(anthropic::profile("claude-opus-4-1").is_none());
}

/// Two questions about the same names: what a model is, and which names image
/// operations accept.
#[test]
fn a_known_image_model_is_not_a_supported_one() {
    fn actions(id: &str) -> [Option<String>; 2] {
        [ImageAction::Generate, ImageAction::Edit]
            .map(|action| normalize_supported_image_model(id, action).map(String::from))
    }
    fn identity(id: &str) -> (Option<&'static str>, VertexRegionScope) {
        (google::canonical_model(id), google::vertex_region_scope(id))
    }

    for (id, scope) in [
        ("gemini-3-pro-image", VertexRegionScope::Default),
        ("gemini-3.1-flash-image", VertexRegionScope::MultiRegion),
    ] {
        assert!(google::is_native_image_model(id), "{id}");
        assert_eq!(actions(id), [Some(id.to_owned()), Some(id.to_owned())]);
        for name in [id, &format!("models/{id}"), &format!(" {id}-001 ")] {
            assert_eq!(identity(name), (Some(id), scope), "{name}");
        }
    }

    for id in [
        "gemini-2.5-flash-image",
        "gemini-3-pro-image-preview",
        "gemini-3.1-flash-image-preview",
    ] {
        assert!(google::is_native_image_model(id), "{id}");
        assert_eq!(actions(id), [None, None], "{id}");
        assert_eq!(actions(&id.to_uppercase()), [None, None], "{id}");
        assert!(!is_image_only_model(id), "{id}");

        // Nothing follows from the kind of model.
        assert_eq!(identity(id), (None, VertexRegionScope::Default), "{id}");
        assert_eq!(google::thinking_mode(id), None, "{id}");
        assert_eq!(google::model_token_limits(id), None, "{id}");
        assert!(!google::text_models().any(|text| text == id), "{id}");
        let model = resolve("google", id);
        assert!(
            sources(&model)
                .iter()
                .all(|(source, _)| *source != FactSource::Vendor)
        );

        // Only the bare ID counts, as for the two above.
        for name in [
            format!("models/{id}"),
            format!("google/{id}"),
            format!("{id}-001"),
            format!("{id}x"),
            format!(" {id}"),
            id.to_uppercase(),
        ] {
            assert!(!google::is_native_image_model(&name), "{name}");
        }
    }

    for id in [
        "",
        "gemini-2.5-flash",
        "gemini-2.5-flash-image-preview",
        "gemini-2.5-flash-preview-tts",
        "gemini-3-pro",
        "gemini-3-pro-preview",
        "gemini-3.1-flash",
        "gemini-3.1-flash-lite-image",
        "gpt-image-2.6-flare",
    ] {
        assert!(!google::is_native_image_model(id), "{id}");
    }
}

/// Thinking and sampling, as each client format spells them.
fn request(client: Dialect, model: &str, thinking: Option<&str>) -> Value {
    let mut body = match client {
        GEMINI => json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
            "generationConfig":{"temperature":0.5,"topK":3}}),
        RESPONSES => json!({"model":model,"input":"hi","temperature":0.5}),
        _ => json!({"model":model,"temperature":0.5,"messages":[{"role":"user","content":"hi"}]}),
    };
    match (client, thinking) {
        (MESSAGES, _) => {
            body["max_tokens"] = 9000.into();
            if let Some(effort) = thinking {
                body["thinking"] = match effort {
                    "none" => json!({"type":"disabled"}),
                    _ => json!({"type":"enabled","budget_tokens":4096}),
                };
            }
        }
        (_, None) => {}
        (GEMINI, Some(effort)) => {
            let budget = if effort == "none" { 0 } else { 4096 };
            body["generationConfig"]["thinkingConfig"] = json!({"thinkingBudget":budget});
        }
        (CHAT, Some(effort)) => body["reasoning_effort"] = effort.into(),
        (_, Some(effort)) => body["reasoning"] = json!({"effort":effort}),
    }
    body
}

fn send(
    client: Dialect,
    upstream: Dialect,
    body: Value,
    options: RequestOptions,
) -> Result<(RequestTranslation, Value), String> {
    let sent = DialectPair { client, upstream }
        .request_with_options(body, &options)
        .map_err(|error| error.to_string())?;
    let body = serde_json::from_slice(sent.body()).unwrap();
    Ok((sent, body))
}

/// A host that maps levels itself keeps `max` where the vendor documents it.
#[test]
fn the_highest_level_is_kept_where_the_vendor_documents_it() {
    for (model, expected) in [
        ("kimi-k3", "max"),
        ("moonshotai/kimi-k3.1-pro-highspeed", "max"),
        ("MiniMax-M4-Highspeed", "max"),
        ("minimax-m3.1-flash", "max"),
        // It takes no level, so nothing is claimed.
        ("MiniMax-M3", "xhigh"),
        ("qwen4-max", "xhigh"),
        ("demo-anemometer", "xhigh"),
    ] {
        let kept = koaiu_dialect::reasoning::translated_effort(MESSAGES, CHAT, model, "max");
        assert_eq!(kept, expected, "{model}");
    }
}

/// An alias that follows the rules of a model converts exactly like it, also
/// when those rules reject the request.
#[test]
fn an_alias_can_follow_the_rules_of_a_published_model() {
    let (mut same, mut rejected, mut changed) = (0, 0, 0);
    for known in [
        "claude-opus-5-6",
        "claude-haiku-5-5",
        "claude-opus-4-7",
        "claude-opus-4-1",
        "gpt-6-astra",
        "gpt-6-sol",
        "gemini-2.5-pro",
        "gemini-4-argon",
        "gemini-3-pro-preview",
    ] {
        for client in TEXT {
            for upstream in TEXT.into_iter().filter(|upstream| *upstream != client) {
                for thinking in [None, Some("none"), Some("low"), Some("high")] {
                    let body = request(client, "prod", thinking);
                    let run = |options: RequestOptions| {
                        send(client, upstream, body.clone(), options).map(|(sent, mut body)| {
                            assert!(["prod", known].contains(&sent.model().unwrap()));
                            if upstream != GEMINI {
                                assert_eq!(body["model"], sent.model().unwrap());
                                body["model"] = Value::Null;
                            }
                            (body, sent.omissions().unwrap().to_vec())
                        })
                    };
                    let options = RequestOptions::default();
                    let named = run(options.clone().with_model(known));
                    let facts = ModelFacts::default().rules_of(known);
                    let alias = run(options.clone().with_model("prod").with_model_facts(facts));
                    let context = format!("{known} {client:?} {upstream:?} {thinking:?}");
                    assert_eq!(alias, named, "{context}");
                    if named.is_ok() {
                        same += 1
                    } else {
                        rejected += 1
                    }
                    changed += usize::from(run(options.with_model("prod")) != named);
                }
            }
        }
    }
    // The comparison covers all three cases, not only equal defaults.
    assert!(
        same > 300 && rejected > 10 && changed > 60,
        "{same} {rejected} {changed}"
    );
}

#[test]
fn stated_facts_drop_optional_controls_and_report_them() {
    for client in TEXT {
        for upstream in TEXT.into_iter().filter(|upstream| *upstream != client) {
            let context = format!("{client:?} {upstream:?}");
            let options = |facts| {
                RequestOptions::default()
                    .with_model("prod")
                    .with_model_facts(facts)
            };
            let run = |thinking, facts| {
                let body = request(client, "prod", thinking);
                let (sent, body) = send(client, upstream, body, options(facts)).unwrap();
                (body.to_string(), sent.omissions().unwrap().to_vec())
            };
            let named = |omissions: &[Omission], part: &str| {
                omissions
                    .iter()
                    .any(|o| matches!(o, Omission::Control(path) if path.contains(part)))
            };
            let unknown = ModelFacts::default();
            let (plain, omissions) = run(None, unknown.clone());
            assert!(
                plain.contains("0.5") && !named(&omissions, "temperature"),
                "{context}"
            );
            // Unknown and true leave the request as it is.
            let accepted = unknown
                .clone()
                .sampling_controls(Some(true))
                .reasoning(Some(true));
            assert_eq!(run(None, accepted).0, plain, "{context}");

            let fixed = unknown.clone().sampling_controls(Some(false));
            let (body, omissions) = run(None, fixed);
            assert!(
                !body.contains("0.5") && named(&omissions, "temperature"),
                "{context}"
            );

            let plainest = unknown.clone().reasoning(Some(false));
            for thinking in ["none", "high"] {
                let (body, omissions) = run(Some(thinking), plainest.clone());
                assert_eq!(body, plain, "{context} {thinking}");
                let reported = ["reasoning", "thinking"]
                    .iter()
                    .any(|n| named(&omissions, n));
                // Switching off what the model does not have loses nothing.
                assert_eq!(reported, thinking == "high", "{context}");
            }
        }
    }
}

#[test]
fn facts_win_over_the_name_but_not_over_the_format() {
    let options = |facts| RequestOptions::default().with_model_facts(facts);
    let accepts = ModelFacts::default().sampling_controls(Some(true));
    // The published rules of both models exclude a temperature.
    for (upstream, model) in [(MESSAGES, "claude-opus-4-7"), (RESPONSES, "gpt-6-astra")] {
        let body = request(CHAT, model, None);
        let (sent, out) = send(CHAT, upstream, body.clone(), RequestOptions::default()).unwrap();
        assert!(out.get("temperature").is_none());
        assert_eq!(
            sent.omissions().unwrap(),
            [Omission::Control("/temperature")]
        );
        let (sent, out) = send(CHAT, upstream, body, options(accepts.clone())).unwrap();
        assert_eq!(out["temperature"], 0.5);
        assert!(sent.omissions().unwrap().is_empty());
    }
    // Messages itself excludes it while the model thinks.
    let body = request(CHAT, "claude-opus-4-7", Some("high"));
    let (_, out) = send(CHAT, MESSAGES, body, options(accepts)).unwrap();
    assert!(out.get("temperature").is_none());

    // Required meaning is rejected, not dropped.
    let always_on = ModelFacts::default().rules_of("claude-opus-5-6");
    let body = request(CHAT, "prod", Some("none"));
    assert!(send(CHAT, MESSAGES, body, options(always_on)).is_err());
}

#[test]
fn an_output_limit_only_fills_a_missing_one() {
    let run = |body: Value, limit| {
        let facts = ModelFacts::default().max_output_tokens(limit);
        let options = RequestOptions::default().with_model_facts(facts);
        send(CHAT, MESSAGES, body, options).unwrap().1
    };
    let mut body = request(CHAT, "claude-3-haiku", None);
    assert_eq!(run(body.clone(), None)["max_tokens"], 8192);
    assert_eq!(run(body.clone(), Some(0))["max_tokens"], 8192);
    assert_eq!(run(body.clone(), Some(4096))["max_tokens"], 4096);
    body["max_completion_tokens"] = 6000.into();
    assert_eq!(run(body, Some(4096))["max_tokens"], 6000);

    // A thinking budget has to fit under the limit that was filled in.
    let out = run(request(CHAT, "prod", Some("high")), Some(4096));
    assert_eq!(out["max_tokens"], 4096);
    assert!(out["thinking"]["budget_tokens"].as_u64().unwrap() < 4096);

    // Other formats have no required limit, so nothing is invented.
    let facts = ModelFacts::default().max_output_tokens(Some(4096));
    for upstream in [RESPONSES, GEMINI] {
        let options = RequestOptions::default().with_model_facts(facts.clone());
        let (_, out) = send(CHAT, upstream, request(CHAT, "prod", None), options).unwrap();
        assert!(!out.to_string().contains("4096"));
    }
    let same = Bytes::from(request(CHAT, "prod", None).to_string());
    let pair = DialectPair {
        client: CHAT,
        upstream: CHAT,
    };
    let options = RequestOptions::default().with_model_facts(facts);
    let sent = pair.request_with_options(&same, &options).unwrap();
    assert_eq!(sent.body().as_ptr(), same.as_ptr());
}
