//! OpenAI Responses `additional_tools` and `tool_search_output` discovery
//! promotion helpers.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{
    DialectError, Result,
    dialects::responses::{self, Input},
    ir::flatten_namespace_tool_name,
};
/// Include request-scoped `additional_tools` declarations and completed
/// client `tool_search_output` discoveries in the effective tool set.
/// Validates the request shape without changing the caller's input.
pub fn effective_responses_tools(body: &Value) -> Result<Vec<Value>> {
    let req = responses::Request::deserialize(body)
        .map_err(|_| DialectError::InvalidJson("Responses request"))?;
    let mut tools = req.tools;
    let Input::Items(items) = &req.input else {
        return Ok(tools);
    };
    for item in items {
        let responses::Item::Unknown(value) = item else {
            continue;
        };
        if value.get("type").and_then(Value::as_str) != Some("additional_tools") {
            continue;
        }
        let additional =
            value
                .get("tools")
                .and_then(Value::as_array)
                .ok_or(DialectError::UnexpectedShape(
                    "additional_tools.tools must be an array",
                ))?;
        tools.extend(additional.iter().cloned());
    }
    promote_tool_search_discoveries(&mut tools, items)?;
    Ok(tools)
}

#[derive(Clone, Debug, PartialEq)]
struct EffectiveToolIdentity {
    tool_type: String,
    name: String,
    namespace: Option<String>,
    declaration: Value,
}

#[derive(Clone, Debug)]
struct RegisteredToolIdentity {
    identity: EffectiveToolIdentity,
    ambiguous: bool,
}

pub(super) fn promote_tool_search_discoveries(
    tools: &mut Vec<Value>,
    items: &[responses::Item],
) -> Result<()> {
    if !tools.iter().any(|tool| {
        tool.get("type")
            .and_then(Value::as_str)
            .is_some_and(|tool_type| tool_type.trim() == "tool_search")
    }) {
        return Ok(());
    }

    let mut known = BTreeMap::new();
    for tool in tools.iter() {
        register_existing_tool(&mut known, tool);
    }

    for item in items {
        let responses::Item::Unknown(Value::Object(output)) = item else {
            continue;
        };
        if output.get("type").and_then(Value::as_str) != Some("tool_search_output")
            || !completed_discovery(output)
        {
            continue;
        }
        // Non-client execution is rejected by `ir::validate`; skip discovery promotion.
        if output.get("execution").and_then(Value::as_str) != Some("client") {
            continue;
        }
        require_tool_search_call_id(output)?;
        let Some(discoveries) = output.get("tools") else {
            continue;
        };
        let discoveries = discoveries.as_array().ok_or(DialectError::UnexpectedShape(
            "completed tool_search_output.tools must be an array",
        ))?;

        for discovery in discoveries {
            let Some(object) = discovery.as_object() else {
                continue;
            };
            match object
                .get("type")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or_default()
            {
                tool_type @ ("function" | "custom") => {
                    let Some((key, declaration, identity)) =
                        direct_tool_candidate(object, tool_type, None)
                    else {
                        continue;
                    };
                    if admit_discovered_tool(&mut known, &key, identity)? {
                        tools.push(declaration);
                    }
                }
                "namespace" => {
                    promote_namespace(tools, object, &mut known)?;
                }
                _ => {}
            }
        }
    }

    Ok(())
}

fn completed_discovery(output: &Map<String, Value>) -> bool {
    match output.get("status") {
        None => true,
        Some(Value::String(status)) => status.trim() == "completed",
        Some(_) => false,
    }
}

fn register_existing_tool(known: &mut BTreeMap<String, RegisteredToolIdentity>, tool: &Value) {
    let Some(object) = tool.as_object() else {
        return;
    };
    match object
        .get("type")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
    {
        tool_type @ ("function" | "custom") => {
            if let Some((key, _, identity)) = direct_tool_candidate(object, tool_type, None) {
                register_tool_identity(known, key, identity);
            }
        }
        "namespace" => {
            let Some(namespace) = tool_name(object) else {
                return;
            };
            for child in namespace_children(object) {
                let Some(child) = child.as_object() else {
                    continue;
                };
                let Some(child_type) = child
                    .get("type")
                    .and_then(Value::as_str)
                    .filter(|kind| matches!(*kind, "function" | "custom"))
                else {
                    continue;
                };
                if let Some((key, _, identity)) =
                    direct_tool_candidate(child, child_type, Some(namespace))
                {
                    register_tool_identity(known, key, identity);
                }
            }
        }
        _ => {}
    }
}

fn register_tool_identity(
    known: &mut BTreeMap<String, RegisteredToolIdentity>,
    key: String,
    identity: EffectiveToolIdentity,
) {
    if let Some(previous) = known.get_mut(&key) {
        if previous.identity != identity {
            previous.ambiguous = true;
        }
        return;
    }
    known.insert(
        key,
        RegisteredToolIdentity {
            identity,
            ambiguous: false,
        },
    );
}

fn admit_discovered_tool(
    known: &mut BTreeMap<String, RegisteredToolIdentity>,
    key: &str,
    identity: EffectiveToolIdentity,
) -> Result<bool> {
    if let Some(previous) = known.get(key) {
        if !previous.ambiguous && previous.identity == identity {
            return Ok(false);
        }
        return Err(DialectError::UnexpectedShape(
            "discovered tool conflicts with an existing declaration",
        ));
    }
    known.insert(
        key.to_owned(),
        RegisteredToolIdentity {
            identity,
            ambiguous: false,
        },
    );
    Ok(true)
}

fn direct_tool_candidate(
    object: &Map<String, Value>,
    tool_type: &str,
    namespace: Option<&str>,
) -> Option<(String, Value, EffectiveToolIdentity)> {
    let name = tool_name(object)?.to_owned();
    let mut declaration = object.clone();
    declaration.insert("type".to_owned(), Value::String(tool_type.to_owned()));
    declaration.insert("name".to_owned(), Value::String(name.clone()));
    let key = namespace.map_or_else(
        || name.clone(),
        |namespace| flatten_namespace_tool_name(namespace, &name),
    );
    let declaration = Value::Object(declaration);
    let identity = EffectiveToolIdentity {
        tool_type: if namespace.is_some() {
            "namespace".to_owned()
        } else {
            tool_type.to_owned()
        },
        name,
        namespace: namespace.map(str::to_owned),
        declaration: declaration.clone(),
    };
    Some((key, declaration, identity))
}

fn promote_namespace(
    tools: &mut Vec<Value>,
    object: &Map<String, Value>,
    known: &mut BTreeMap<String, RegisteredToolIdentity>,
) -> Result<()> {
    let Some(namespace) = tool_name(object) else {
        return Ok(());
    };
    let mut promoted_children = Vec::new();
    for child in namespace_children(object) {
        let Some(child) = child.as_object() else {
            continue;
        };
        let Some(child_type) = child
            .get("type")
            .and_then(Value::as_str)
            .filter(|kind| matches!(*kind, "function" | "custom"))
        else {
            continue;
        };
        let Some((key, declaration, identity)) =
            direct_tool_candidate(child, child_type, Some(namespace))
        else {
            continue;
        };
        if admit_discovered_tool(known, &key, identity)? {
            promoted_children.push(declaration);
        }
    }
    if promoted_children.is_empty() {
        return Ok(());
    }

    if let Some(existing) = tools.iter_mut().find_map(|tool| {
        let candidate = tool.as_object_mut()?;
        (candidate.get("type").and_then(Value::as_str) == Some("namespace")
            && tool_name(candidate) == Some(namespace))
        .then_some(candidate)
    }) {
        let children_field = if existing.contains_key("tools") {
            "tools"
        } else if existing.contains_key("children") {
            "children"
        } else {
            "tools"
        };
        if let Some(value) = existing.get_mut(children_field) {
            let Some(children) = value.as_array_mut() else {
                return Err(DialectError::UnexpectedShape(
                    "namespace tool children must be an array",
                ));
            };
            children.extend(promoted_children);
        } else {
            existing.insert(children_field.to_owned(), Value::Array(promoted_children));
        }
        return Ok(());
    }

    let mut declaration = object.clone();
    declaration.insert("type".to_owned(), Value::String("namespace".to_owned()));
    declaration.insert("name".to_owned(), Value::String(namespace.to_owned()));
    declaration.insert("tools".to_owned(), Value::Array(promoted_children));
    declaration.remove("children");
    tools.push(Value::Object(declaration));
    Ok(())
}

pub(super) fn namespace_children(namespace: &Map<String, Value>) -> &[Value] {
    namespace
        .get("tools")
        .or_else(|| namespace.get("children"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
}

pub(super) fn tool_name(tool: &Map<String, Value>) -> Option<&str> {
    tool.get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
}

pub(super) fn normalized_tool_search_output(item: &Map<String, Value>) -> Result<Value> {
    require_tool_search_call_id(item)?;
    if let Some(output) = item.get("output") {
        return match output {
            Value::Null => Ok(Value::String(String::new())),
            output => Ok(output.clone()),
        };
    }
    let tools = item.get("tools").ok_or(DialectError::UnexpectedShape(
        "tool_search_output requires either output or tools before fallback lowering",
    ))?;
    serde_json::to_string(tools)
        .map(Value::String)
        .map_err(|_| DialectError::Serialize)
}

fn require_tool_search_call_id(item: &Map<String, Value>) -> Result<&str> {
    item.get("call_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|call_id| !call_id.is_empty())
        .ok_or(DialectError::UnexpectedShape(
            "tool_search_output requires a non-empty string call_id before fallback lowering",
        ))
}
