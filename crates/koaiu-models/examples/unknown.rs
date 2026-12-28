//! Tell apart what is unknown, denied and empty, and add your own facts.

use koaiu_models::{Capabilities, EffortFit, EffortLevels, FactSource, ModelQuery, ResolvedModel};

fn tools(model: &ResolvedModel<'_>) -> &'static str {
    match model.tools().map(|tools| tools.value) {
        Some(true) => "send the tools",
        Some(false) => "answer without tools",
        None if model.evidence().next().is_none() => "ask the user, the model is not known",
        None => "ask the user, nobody states it",
    }
}

fn main() {
    let at = |provider, id| ModelQuery { provider, id }.resolve();
    assert_eq!(tools(&at("anthropic", "claude-opus-5-5")), "send the tools");
    assert_eq!(
        tools(&at("xai", "grok-imagine-image")),
        "answer without tools"
    );
    // The catalog has an entry that does not mention tools.
    let silent = at("", "qwen/qwen3-next-80b-a3b-thinking");
    assert_eq!(tools(&silent), "ask the user, nobody states it");
    assert_eq!(
        tools(&at("deepseek", "deepseek-v99")),
        "ask the user, the model is not known"
    );

    // Known to reason, but nobody lists its levels.
    let older = at("zhipuai", "glm-4.6");
    assert_eq!(older.reasoning().map(|fact| fact.value), Some(true));
    assert_eq!(older.reasoning_efforts(), None);
    assert_eq!(older.effort("none"), EffortFit::Unknown);
    // Known not to reason, so there is nothing to choose.
    let image = at("xai", "grok-imagine-image");
    assert!(image.reasoning_efforts().unwrap().value.is_empty());

    // A tag can change the model. What is known without it is an estimate that
    // never decides about a limit or a level.
    let tagged = at("openrouter", "moonshotai/kimi-k3:nitro");
    let window = tagged.context_window().unwrap();
    assert_eq!(
        (window.value, window.source),
        (1_048_576, FactSource::Related)
    );
    assert_eq!(tagged.prompt_limit(), None);
    assert_eq!(tagged.effort("high"), EffortFit::Unknown);
    // Nobody knows this owner, so the name after it proves nothing.
    assert_eq!(at("", "acme/kimi-k3").evidence().count(), 0);

    // A deployment name says nothing about the model. State it yourself, for
    // example from a configuration file, or pass on what the service reports.
    let config =
        r#"{"context_window": 200000, "tools": true, "reasoning_efforts": ["low", "high"]}"#;
    let stated: Capabilities = serde_json::from_str(config).unwrap();
    let deployment = at("azure", "team-chat-2");
    assert_eq!(tools(&deployment), "ask the user, the model is not known");
    let deployment = deployment.with_local(stated);
    assert_eq!(tools(&deployment), "send the tools");
    assert_eq!(deployment.effort("high"), EffortFit::Accepted("high"));
    assert_eq!(deployment.effort("max"), EffortFit::Unsupported);

    // Offer only levels that work wherever the request ends up.
    let kimi = at("moonshotai", "kimi-k3");
    let shared = EffortLevels::shared_by([&deployment, &kimi]).unwrap();
    assert!(shared.iter().eq(["low", "high"]));
    assert_eq!(EffortLevels::shared_by([&deployment, &kimi, &tagged]), None);
    println!("Levels for both targets: {shared:?}");
}
