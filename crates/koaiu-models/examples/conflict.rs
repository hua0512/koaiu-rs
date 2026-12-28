//! Show why a value was chosen, and who says something else.

use koaiu_models::{
    Capabilities, EffortFit, EffortLevels, Fact, FactSource, ModelQuery, ResolvedModel,
};

/// One line for each source that states the field, in the order of precedence.
fn explain<T: std::fmt::Debug>(
    model: &ResolvedModel<'_>,
    chosen: Option<Fact<T>>,
    field: impl Fn(&Capabilities) -> Option<T>,
) -> Vec<String> {
    let chosen = chosen.map(|fact| fact.source);
    model
        .evidence()
        .filter_map(|evidence| {
            let value = field(&evidence.facts)?;
            let mark = if Some(evidence.source) == chosen {
                "->"
            } else {
                "  "
            };
            let name = evidence.listed_as.unwrap_or("documentation");
            Some(format!(
                "{mark} {:?}: {value:?}, from {name}",
                evidence.source
            ))
        })
        .collect()
}

fn main() {
    // The catalog lists a level that xAI documents as replaced.
    let grok = ModelQuery {
        provider: "xai",
        id: "grok-4.5",
    }
    .resolve();
    let lines = explain(&grok, grok.reasoning_efforts(), |facts| {
        facts.reasoning_efforts
    });
    println!("grok-4.5 levels\n{}", lines.join("\n"));
    assert_eq!(
        lines[0],
        r#"-> Vendor: {"low", "medium", "high"}, from documentation"#
    );
    assert_eq!(
        lines[1],
        r#"   Provider: {"low", "medium", "high", "xhigh"}, from grok-4.5"#
    );
    assert_eq!(grok.effort("xhigh"), EffortFit::Substituted("high"));

    // An entry can state far more than the vendor documents. The entry speaks
    // for the other service, and the vendor's limit still caps it.
    let argon = ModelQuery {
        provider: "",
        id: "google-vertex/gemini-4-argon",
    }
    .resolve();
    let lines = explain(&argon, argon.max_output_tokens(), |facts| {
        facts.max_output_tokens
    });
    println!("gemini-4-argon at Vertex, reply\n{}", lines.join("\n"));
    assert_eq!(
        lines[0],
        "   Catalog: 1048576, from google-vertex/gemini-4-argon"
    );
    assert_eq!(lines[1], "-> VendorElsewhere: 65536, from documentation");

    // The same model takes other levels at another service.
    let resolve = |provider, id| ModelQuery { provider, id }.resolve();
    let own = resolve("zhipuai", "glm-5.3");
    let fireworks = resolve("fireworks", "fireworks/glm-5.3");
    for model in [&own, &fireworks] {
        let lines = explain(model, model.reasoning_efforts(), |facts| {
            facts.reasoning_efforts
        });
        println!("glm-5.3 at {}\n{}", model.provider(), lines.join("\n"));
    }
    assert_eq!(own.effort("low"), EffortFit::Accepted("low"));
    assert_eq!(fireworks.effort("low"), EffortFit::Unlisted);
    // Zhipu documents `max` for its own service, and an entry that only has the
    // name of this one is no proof.
    assert_eq!(fireworks.effort("max"), EffortFit::Listed("max"));
    // The documentation alone gives the same answer for both.
    assert_eq!(fireworks.native().effort("low"), own.native().effort("low"));

    // Alibaba offers this model of Moonshot with one level more. The included
    // catalog does not know that, so nothing is confirmed until you state it.
    // https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions/
    let direct = resolve("moonshotai", "kimi-k3.1-pro");
    let hosted = resolve("alibaba", "kimi-k3.1-pro");
    assert_eq!(direct.effort("medium"), EffortFit::Unsupported);
    assert_eq!(hosted.effort("medium"), EffortFit::Unlisted);
    let mut documented = Capabilities::default();
    documented.reasoning_efforts = EffortLevels::from_labels(["low", "medium", "high", "max"]);
    let hosted = hosted.with_local(documented);
    assert_eq!(hosted.effort("medium"), EffortFit::Accepted("medium"));
    let lines = explain(&hosted, hosted.reasoning_efforts(), |facts| {
        facts.reasoning_efforts
    });
    println!("kimi-k3.1-pro at alibaba\n{}", lines.join("\n"));

    // You tested it yourself. Your statement wins and the others stay visible.
    let mut tested = Capabilities::default();
    tested.max_output_tokens = Some(100_000);
    let argon = argon.with_local(tested);
    let limit = argon.max_output_tokens().unwrap();
    assert_eq!((limit.value, limit.source), (100_000, FactSource::Local));
    assert_eq!(argon.evidence().count(), 3);
}
