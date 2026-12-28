//! What a host learns about a model, and how it hands facts to a conversion.
use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, ModelFacts, RequestOptions, RequestTranslation, diagnostics::Omission,
};
use koaiu_models::{EffortFit, ModelQuery, ResolvedModel, anthropic, openai, xai, zhipu};
use serde_json::{Value, json};

const CHAT: Dialect = Dialect::OpenAiChatCompletions;
const RESPONSES: Dialect = Dialect::OpenAiResponses;
const MESSAGES: Dialect = Dialect::AnthropicMessages;
const GEMINI: Dialect = Dialect::GeminiGenerateContent;
const TEXT: [Dialect; 4] = [CHAT, RESPONSES, MESSAGES, GEMINI];

fn resolve<'a>(provider: &'a str, id: &'a str) -> ResolvedModel<'a> {
    ModelQuery { provider, id }.resolve()
}

#[test]
fn provider_entries_win_over_global_ones() {
    let known = resolve("anthropic", "claude-sonnet-4-5");
    assert_eq!(known.catalog().unwrap().tools(), Some(true));
    for spelling in [
        " CLAUDE-SONNET-4-5 ",
        "claude-sonnet-4-5[1m]",
        "claude-sonnet-4-5 [1M]",
    ] {
        assert_eq!(resolve("Anthropic", spelling).catalog(), known.catalog());
    }
    // An alias at the provider still beats an exact global entry.
    for (provider, alias, model) in [
        ("moonshotai", "moonshot", "Kimi-K3"),
        ("x-ai", "xai", "grok-4-3"),
        ("zai", "zhipu", "GLM-5.3"),
    ] {
        let facts = resolve(provider, model).catalog().unwrap();
        assert!(facts.is_provider_scoped());
        assert_eq!(Some(facts), resolve(alias, model).catalog());
        let global = resolve("weather", model).catalog();
        assert!(global.is_none_or(|facts| !facts.is_provider_scoped()));
    }
    for id in ["demo-anemometer", "", "  ", "[1m]"] {
        let unknown = resolve("weather", id);
        assert!(unknown.catalog().is_none());
        assert_eq!(unknown.limits(), Default::default());
        assert_eq!(unknown.effort("high"), EffortFit::Unknown);
    }
}

#[test]
fn missing_evidence_differs_from_a_negative_statement() {
    let reasoning = |id| resolve("xai", id).catalog().map(|facts| facts.reasoning());
    assert_eq!(reasoning("grok-4.5"), Some(Some(true)));
    assert_eq!(reasoning("grok-imagine-image"), Some(Some(false)));
    assert_eq!(reasoning("grok-99"), None);
    // The entry exists and does not say which levels the model takes.
    let old = resolve("zhipuai", "glm-4.6").catalog().unwrap();
    assert_eq!(
        (old.reasoning(), old.reasoning_efforts()),
        (Some(true), None)
    );
}

#[test]
fn documented_limits_and_the_catalog_stay_apart() {
    let sol = resolve("openai", "gpt-6.2-sol");
    assert_eq!(sol.limits().input_tokens, Some(922_000));
    assert_eq!(sol.limits().output_tokens, Some(128_000));
    assert_eq!(sol.catalog().unwrap().context_window(), Some(1_050_000));

    let limits = |id| {
        let limits = resolve("", id).limits();
        (limits.input_tokens, limits.output_tokens)
    };
    assert_eq!(
        limits("us.anthropic.claude-opus-4-1-20250805-v1:0"),
        (Some(200_000), None)
    );
    assert_eq!(
        limits("models/gemini-2.5-pro"),
        (Some(1_048_576), Some(65_536))
    );
    assert_eq!(limits("muse-ember-1.1"), (Some(1_048_576), Some(524_288)));
    assert_eq!(
        limits("mistral-5-flash:batch"),
        (Some(1_048_576), Some(262_144))
    );
    // The vendor documents no token limits for these.
    assert_eq!(limits("muse-image-1.0"), (None, None));
    assert_eq!(limits("subq-snap-1.3"), (Some(393_216), None));
    // A family name is not a limit.
    for id in [
        "claude-opus-9",
        "gpt-9",
        "gemini-9-pro",
        "muse-spark-9",
        "subq-savant-9",
    ] {
        assert_eq!(limits(id), (None, None), "{id}");
    }
}

#[test]
fn effort_levels_follow_each_model() {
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
        ("subq-savant-1.4", "medium", Substituted("high")),
        ("subq-savant-1.4", "none", Unsupported),
        ("deepseek-v4-pro", "medium", Unsupported),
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
        assert_eq!(resolve("", id).effort(label), expected, "{id} {label}");
    }
    let spark = resolve("meta", "muse-spark-1.3");
    assert_eq!(spark.effort("minimal"), Accepted("minimal"));
    assert_eq!(spark.messages_effort("minimal"), Substituted("low"));
    assert_eq!(spark.messages_effort("max"), Accepted("max"));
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
