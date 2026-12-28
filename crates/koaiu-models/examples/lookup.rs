//! The usual questions before a request goes out.

use koaiu_models::{EffortFit, Fact, ModelQuery, ResolvedModel};

/// The level to send. `None` leaves the setting out.
fn effort_to_send(model: &ResolvedModel<'_>, requested: &str) -> Option<&'static str> {
    match model.effort(requested) {
        EffortFit::Accepted(level) | EffortFit::Substituted(level) => Some(level),
        // Nothing confirms the level for this service. This host tries it.
        EffortFit::Listed(level) => Some(level),
        EffortFit::Unsupported | EffortFit::Unlisted | EffortFit::Unknown => None,
    }
}

/// Whether a prompt of this size can work. An unknown limit rejects nothing.
fn fits(model: &ResolvedModel<'_>, prompt_tokens: u64) -> bool {
    model
        .prompt_limit()
        .is_none_or(|limit| prompt_tokens <= limit.value)
}

fn show<T: std::fmt::Debug>(fact: Option<Fact<T>>) -> String {
    fact.map_or("unknown".into(), |fact| {
        format!("{:?} ({:?})", fact.value, fact.source)
    })
}

fn main() {
    let at = |provider, id| ModelQuery { provider, id }.resolve();
    let models = [
        at("openai", "gpt-6.2-sol"),
        at("moonshotai", "kimi-k3"),
        at("minimax", "minimax-m4"),
        at("openrouter", "qwen/qwen3.8-max"),
        at("bedrock", "us.anthropic.claude-opus-4-7"),
        at("example", "unlisted-demo"),
    ];
    for model in &models {
        println!("{} at {}", model.id(), model.provider());
        println!("  prompt  {}", show(model.prompt_limit()));
        println!("  reply   {}", show(model.max_output_tokens()));
        println!("  tools   {}", show(model.tools()));
        println!("  levels  {}", show(model.reasoning_efforts()));
    }
    let [sol, kimi, .., unlisted] = models;

    // The input limit is smaller than the context window.
    assert_eq!(sol.context_window().unwrap().value, 1_050_000);
    assert!(fits(&sol, 922_000) && !fits(&sol, 922_001));
    assert!(fits(&unlisted, 922_001));

    assert_eq!(effort_to_send(&sol, "extra-high"), Some("xhigh"));
    assert_eq!(effort_to_send(&kimi, "high"), Some("high"));
    assert_eq!(effort_to_send(&kimi, "medium"), None);
    assert_eq!(effort_to_send(&at("xai", "grok-4.5"), "max"), Some("high"));
    let qwen = at("alibaba", "qwen4-max");
    assert_eq!(effort_to_send(&qwen, "medium"), Some("high"));
}
