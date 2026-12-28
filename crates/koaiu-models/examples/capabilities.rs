use koaiu_models::capability_facts;

fn tool_support(provider: &str, model: &str) -> &'static str {
    match capability_facts(provider, model).map(|facts| facts.tools()) {
        None => "unknown model",
        Some(None) => "unspecified",
        Some(Some(false)) => "disabled",
        Some(Some(true)) => "enabled",
    }
}

fn main() {
    assert_eq!(tool_support("anthropic", "claude-sonnet-4-5"), "enabled");
    assert_eq!(tool_support("example", "unlisted-demo"), "unknown model");
}
