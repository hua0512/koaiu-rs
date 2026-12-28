use koaiu_models::{EffortFit, ModelQuery, ResolvedModel};

fn tool_support(model: &ResolvedModel<'_>) -> &'static str {
    match model.catalog().map(|facts| facts.tools()) {
        None => "unknown model",
        Some(None) => "unspecified",
        Some(Some(false)) => "disabled",
        Some(Some(true)) => "enabled",
    }
}

/// The largest prompt. This host trusts an entry of its own provider first,
/// then the vendor's documentation, then the global catalog.
fn prompt_limit(model: &ResolvedModel<'_>) -> Option<u64> {
    let listed = model.catalog().and_then(|facts| facts.context_window());
    let scoped = model
        .catalog()
        .is_some_and(|facts| facts.is_provider_scoped());
    let documented = model.limits().input_tokens;
    if scoped {
        listed.or(documented)
    } else {
        documented.or(listed)
    }
}

/// What to send for a requested level. `None` drops the setting.
fn effort_to_send(model: &ResolvedModel<'_>, requested: &'static str) -> Option<&'static str> {
    match model.effort(requested) {
        EffortFit::Accepted(level) | EffortFit::Substituted(level) => Some(level),
        EffortFit::Unsupported => None,
        EffortFit::Unknown => Some(requested),
    }
}

fn main() {
    let resolve = |provider, id| ModelQuery { provider, id }.resolve();

    let claude = resolve("anthropic", "claude-sonnet-4-5");
    assert_eq!(tool_support(&claude), "enabled");
    assert_eq!(
        tool_support(&resolve("example", "unlisted-demo")),
        "unknown model"
    );

    // The vendor documents a smaller input limit than its catalog lists.
    let sol = resolve("openai", "gpt-6.2-sol");
    assert_eq!(sol.limits().input_tokens, Some(922_000));
    assert_eq!(prompt_limit(&sol), Some(1_050_000));
    assert_eq!(
        prompt_limit(&resolve("example", "gpt-6.2-sol")),
        Some(922_000)
    );

    assert_eq!(
        effort_to_send(&resolve("xai", "grok-4.5"), "max"),
        Some("high")
    );
    assert_eq!(
        effort_to_send(&resolve("subq", "subq-savant-1.4"), "none"),
        None
    );
    assert_eq!(
        effort_to_send(&resolve("example", "unlisted-demo"), "max"),
        Some("max")
    );
}
