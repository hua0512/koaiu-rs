//! Client-owned tool discovery shared by request analysis and translation.

use serde_json::Value;

/// Reads a grammar that can accompany a free-form client tool as instructions.
#[must_use]
pub(crate) fn custom_grammar(tool: &Value) -> Option<(&str, &str)> {
    let format = tool.get("format")?.as_object()?;
    if format.get("type")?.as_str()? != "grammar"
        || format
            .keys()
            .any(|key| !matches!(key.as_str(), "type" | "syntax" | "definition"))
    {
        return None;
    }
    let syntax = format.get("syntax")?.as_str()?;
    let definition = format.get("definition")?.as_str()?;
    (!syntax.is_empty() && !definition.trim().is_empty()).then_some((syntax, definition))
}

/// Reads a tool definition announced directly or inside a tool-addition event.
#[must_use]
pub(crate) fn anthropic_definition(block: &Value) -> Option<&Value> {
    let definition = match block.get("type").and_then(Value::as_str)? {
        "tool_addition" => block
            .get("tool")
            .filter(|tool| tool["type"] == "tool_definition")?
            .get("definition")?,
        "tool_definition" => block.get("definition")?,
        _ => return None,
    };
    Some(definition)
}

/// Visits declarations carried by Messages history, including successful tool results.
pub(crate) fn anthropic_definitions(body: &Value) -> impl Iterator<Item = &Value> {
    body.get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|message| message.get("content").and_then(Value::as_array))
        .flatten()
        .flat_map(|block| {
            anthropic_definition(block).into_iter().chain(
                block
                    .get("content")
                    .filter(|_| block["type"] == "tool_result" && block["is_error"] != true)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(anthropic_definition),
            )
        })
}

/// Whether invoking a tool requires a provider-owned execution environment.
#[must_use]
pub(crate) fn has_server_callers(tool: &Value) -> bool {
    tool.get("allowed_callers")
        .filter(|value| !value.is_null())
        .is_some_and(|callers| {
            callers.as_array().is_none_or(|callers| {
                callers
                    .iter()
                    .any(|caller| caller.as_str() != Some("direct"))
            })
        })
}
