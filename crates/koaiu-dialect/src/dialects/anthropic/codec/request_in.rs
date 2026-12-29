//! Anthropic Messages request envelope, tools, and controls → Neutral IR decoder.

use std::collections::HashSet;

use serde_json::{Map, Value};

use crate::{
    Dialect, DialectError, Result,
    diagnostics::ConversionCode,
    dialects::anthropic::{self, ContentBlock, KnownBlock, System},
    ir::{
        IrExtraControls, IrOpenAiControls, IrOutputFormat, IrRequest, IrSampling, IrSystemBlock,
        IrThinkingMode, IrThinkingRequest, IrTool, IrToolCallKind, IrToolChoice, IrToolKind,
        IrToolSelector, IrWebSearch, tool_history::ToolHistory, value_nonempty as nonempty,
    },
};

use super::content_in::decode_messages;
pub(crate) fn decode_request(body: crate::translate::RequestInput<'_>) -> Result<IrRequest> {
    let mut req: anthropic::Request = body
        .decode()
        .map_err(|_| DialectError::InvalidJson("anthropic request"))?;
    let requested = crate::ir::controls::RequestedControls::from_anthropic(&req);

    let mut extra_controls = IrExtraControls {
        conversation: false,
        mcp_servers: req.extra.get("mcp_servers").is_some_and(nonempty),
        container: req.extra.get("container").is_some_and(nonempty),
        prompt_template: false,
        deferred_rejection: None,
    };

    let top_level_cache_control = req
        .extra
        .get("cache_control")
        .filter(|value| nonempty(value))
        .cloned();

    // Materialize client-discovered tools (drop DeferredToolPlaceholder, lift
    // unique `tool_addition` / `tool_definition` entries from history) while
    // preserving declared indices for error paths.
    materialize_tools(&mut req, &mut extra_controls);

    let web_search = req
        .tools
        .iter()
        .any(crate::web_search::is_search_tool)
        .then(|| IrWebSearch {
            raw_tools: req.tools.clone(),
            raw_tool_choice: req.tool_choice.clone(),
        });

    let mut tools = Vec::with_capacity(req.tools.len());
    for (index, tool) in req.tools.into_iter().enumerate() {
        tools.push(decode_anthropic_tool(tool, format!("/tools/{index}")));
    }

    let mut tool_history = ToolHistory::default();
    let system = req
        .system
        .map(|system| decode_system(system, &mut tool_history));
    let system = system.unwrap_or_default();

    let mut config_effort_override: Option<String> = None;
    let items = decode_messages(req.messages, &mut config_effort_override, &mut tool_history)?;

    let output_config = req.extra.get("output_config");
    let mut thinking = decode_thinking(req.thinking.as_ref(), output_config);
    if let Some(effort) = config_effort_override {
        let prev_summary = thinking.as_ref().is_some_and(|t| t.summary_requested);
        let prev_display = thinking.as_ref().and_then(|t| t.display.clone());
        thinking = Some(IrThinkingRequest {
            mode: IrThinkingMode::Effort(effort),
            summary_requested: prev_summary,
            display: prev_display,
        });
    }

    let disable_parallel = req
        .tool_choice
        .as_ref()
        .and_then(|choice| choice.get("disable_parallel_tool_use"))
        .and_then(Value::as_bool)
        == Some(true);
    let parallel_tool_calls = if disable_parallel {
        Some(false)
    } else {
        req.extra
            .get("parallel_tool_calls")
            .and_then(Value::as_bool)
    };

    let output_format = if let Some(fmt) = output_config
        .and_then(|config| config.get("format"))
        .filter(|value| !value.is_null())
    {
        Some(decode_anthropic_output_format(fmt, "/output_config/format"))
    } else {
        req.extra
            .get("output_format")
            .filter(|value| !value.is_null())
            .map(|fmt| decode_anthropic_output_format(fmt, "/output_format"))
    };

    let tool_choice = req.tool_choice.as_ref().map(decode_tool_choice);

    let sampling = IrSampling {
        presence_penalty: None,
        frequency_penalty: None,
        max_tokens: Some(req.max_tokens),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k.filter(|k| *k > 0),
        stop_sequences: req.stop_sequences.filter(|s| !s.is_empty()),
        parallel_tool_calls,
        max_tool_calls: None,
        candidate_count: None,
        service_tier: req
            .extra
            .get("service_tier")
            .and_then(Value::as_str)
            .map(str::to_owned),
    };

    Ok(IrRequest {
        source: Dialect::AnthropicMessages,
        model: req.model,
        system,
        items,
        tools,
        tool_choice,
        thinking,
        sampling,
        openai_controls: IrOpenAiControls::default(),
        output_format,
        metadata: req.metadata,
        top_level_cache_control,
        stream: req.stream,
        extra_controls,
        web_search,
        requested,
        tool_history,
    })
}

fn materialize_tools(req: &mut anthropic::Request, extra: &mut IrExtraControls) {
    req.tools
        .retain(|tool| tool["name"] != "DeferredToolPlaceholder");
    let mut names: HashSet<String> = req
        .tools
        .iter()
        .filter_map(|tool| tool.get("name").and_then(Value::as_str).map(str::to_owned))
        .collect();

    let mut add =
        |block: &Value, message_index: usize, block_index: usize, sub_index: Option<usize>| {
            if extra.deferred_rejection.is_some() {
                return;
            }
            if !matches!(
                block.get("type").and_then(Value::as_str),
                Some("tool_addition" | "tool_definition")
            ) {
                return;
            }
            let path = || match sub_index {
                Some(index) => {
                    format!("/messages/{message_index}/content/{block_index}/content/{index}")
                }
                None => format!("/messages/{message_index}/content/{block_index}"),
            };
            let Some(definition) = crate::tools::client::anthropic_definition(block) else {
                extra.deferred_rejection = Some((path(), ConversionCode::InvalidRequest));
                return;
            };
            if !crate::web_search::is_client_tool(definition) {
                extra.deferred_rejection = Some((path(), ConversionCode::UnsupportedTool));
                return;
            }
            let Some(name) = definition
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty())
            else {
                extra.deferred_rejection = Some((path(), ConversionCode::InvalidRequest));
                return;
            };
            if name != "DeferredToolPlaceholder" && names.insert(name.to_owned()) {
                req.tools.push(definition.clone());
            }
        };

    for (message_index, message) in req.messages.iter().enumerate() {
        let anthropic::Content::Blocks(blocks) = &message.content else {
            continue;
        };
        for (block_index, block) in blocks.iter().enumerate() {
            match block {
                ContentBlock::Unknown(value) => add(value, message_index, block_index, None),
                ContentBlock::Known(KnownBlock::ToolResult {
                    content: Some(Value::Array(content)),
                    is_error,
                    ..
                }) if *is_error != Some(true) => {
                    for (index, value) in content.iter().enumerate() {
                        add(value, message_index, block_index, Some(index));
                    }
                }
                _ => {}
            }
        }
    }
}

fn decode_anthropic_tool(tool: Value, path: String) -> IrTool {
    if !tool.is_object() {
        return IrTool {
            kind: IrToolKind::Unsupported {
                invalid_shape: true,
                invalid_field: None,
            },
            cache_control: None,
            has_server_callers: false,
            invalid_strict: false,
            source_path: path,
        };
    }

    if crate::web_search::is_search_tool(&tool) {
        let cache_control = tool
            .get("cache_control")
            .filter(|value| nonempty(value))
            .cloned();
        return IrTool {
            kind: IrToolKind::WebSearch { raw: tool },
            cache_control,
            has_server_callers: false,
            invalid_strict: false,
            source_path: path,
        };
    }

    let has_server_callers = crate::tools::client::has_server_callers(&tool);
    let Value::Object(mut object) = tool else {
        unreachable!();
    };
    let invalid_strict = object
        .get("strict")
        .is_some_and(|value| !value.is_null() && !value.is_boolean());

    if !matches!(
        object.get("type").and_then(Value::as_str),
        None | Some("custom")
    ) {
        return IrTool {
            kind: IrToolKind::Unsupported {
                invalid_shape: false,
                invalid_field: None,
            },
            cache_control: None,
            has_server_callers,
            invalid_strict,
            source_path: path,
        };
    }

    if !object
        .get("name")
        .and_then(Value::as_str)
        .is_some_and(|name| !name.trim().is_empty())
    {
        return IrTool {
            kind: IrToolKind::Unsupported {
                invalid_shape: true,
                invalid_field: Some("name"),
            },
            cache_control: None,
            has_server_callers,
            invalid_strict,
            source_path: path,
        };
    }
    let Some(Value::String(name)) = object.remove("name") else {
        unreachable!();
    };

    let cache_control = object.remove("cache_control").filter(nonempty);
    let description = match object.remove("description") {
        Some(Value::String(description)) => Some(description),
        _ => None,
    };
    let parameters = object.remove("input_schema");
    let strict = object.get("strict").and_then(Value::as_bool);

    IrTool {
        kind: IrToolKind::Function {
            name,
            namespace: None,
            description,
            parameters,
            strict,
        },
        cache_control,
        has_server_callers,
        invalid_strict,
        source_path: path,
    }
}

fn decode_system(system: System, history: &mut ToolHistory) -> Vec<IrSystemBlock> {
    match system {
        System::Text(text) => {
            let stripped = anthropic::strip_billing_attribution(&text);
            if stripped.is_empty() {
                Vec::new()
            } else {
                let text = if stripped.len() == text.len() {
                    text
                } else {
                    stripped.to_owned()
                };
                vec![IrSystemBlock {
                    text,
                    cache_control: None,
                    preserve_empty: false,
                }]
            }
        }
        System::Blocks(blocks) => {
            let is_text = |block: &&Value| block.get("text").is_some_and(Value::is_string);
            history.unsupported_content += blocks.len() - blocks.iter().filter(is_text).count();
            let preserve_text = blocks
                .iter()
                .any(|block| block.get("cache_control").is_some());
            blocks
                .into_iter()
                .filter_map(|block| {
                    let Value::Object(mut object) = block else {
                        return None;
                    };
                    let Some(Value::String(original)) = object.remove("text") else {
                        return None;
                    };
                    let stripped = anthropic::strip_billing_attribution(&original);
                    if stripped.is_empty() && (!preserve_text || !original.is_empty()) {
                        return None;
                    }
                    let text = if stripped.len() == original.len() {
                        original
                    } else {
                        stripped.to_owned()
                    };
                    let cache_control = object.remove("cache_control");
                    Some(IrSystemBlock {
                        text,
                        cache_control,
                        preserve_empty: preserve_text,
                    })
                })
                .collect()
        }
    }
}

fn decode_thinking(
    thinking: Option<&Value>,
    output_config: Option<&Value>,
) -> Option<IrThinkingRequest> {
    let thinking_type = thinking
        .and_then(|value| value.get("type"))
        .and_then(Value::as_str);
    let display = thinking
        .and_then(|value| value.get("display"))
        .and_then(Value::as_str)
        .filter(|d| !d.is_empty())
        .map(str::to_owned);
    let summary_requested = display.as_deref() == Some("summarized");
    if thinking_type == Some("disabled") {
        return Some(IrThinkingRequest {
            mode: IrThinkingMode::Disabled,
            summary_requested: false,
            display,
        });
    }
    let effort_hint = output_config
        .and_then(|config| config.get("effort"))
        .and_then(Value::as_str)
        .filter(|e| !e.is_empty())
        .or_else(|| {
            thinking
                .and_then(|value| value.get("effort"))
                .and_then(Value::as_str)
                .filter(|e| !e.is_empty())
        })
        .map(str::to_owned);

    match thinking_type {
        Some("adaptive") => Some(IrThinkingRequest {
            mode: IrThinkingMode::Adaptive {
                effort: effort_hint,
            },
            summary_requested,
            display,
        }),
        Some("between_tools") => Some(IrThinkingRequest {
            mode: IrThinkingMode::BetweenTools {
                effort: effort_hint,
            },
            summary_requested,
            display,
        }),
        Some("enabled") => {
            if let Some(budget_tokens) = thinking
                .and_then(|value| value.get("budget_tokens"))
                .and_then(Value::as_i64)
            {
                Some(IrThinkingRequest {
                    mode: IrThinkingMode::Budget {
                        budget_tokens,
                        effort_hint,
                    },
                    summary_requested,
                    display,
                })
            } else if let Some(effort) = effort_hint {
                Some(IrThinkingRequest {
                    mode: IrThinkingMode::Effort(effort),
                    summary_requested,
                    display,
                })
            } else {
                Some(IrThinkingRequest {
                    mode: IrThinkingMode::EnabledDynamic,
                    summary_requested,
                    display,
                })
            }
        }
        _ => effort_hint.map(|effort| IrThinkingRequest {
            mode: IrThinkingMode::Effort(effort),
            summary_requested,
            display,
        }),
    }
}

fn decode_anthropic_output_format(format: &Value, path: &str) -> IrOutputFormat {
    let Some(object) = format.as_object() else {
        return IrOutputFormat::Invalid {
            source_path: path.to_owned(),
            code: ConversionCode::UnsupportedControl,
        };
    };
    if object.get("type").and_then(Value::as_str) != Some("json_schema") {
        return IrOutputFormat::Invalid {
            source_path: path.to_owned(),
            code: ConversionCode::UnsupportedControl,
        };
    }
    let Some(schema) = object.get("schema").cloned() else {
        return IrOutputFormat::Invalid {
            source_path: format!("{path}/schema"),
            code: ConversionCode::InvalidRequest,
        };
    };
    IrOutputFormat::JsonSchema {
        name: Some("output".to_owned()),
        schema,
        strict: Some(true),
        extra: Map::new(),
    }
}

fn decode_tool_choice(choice: &Value) -> IrToolChoice {
    let Some(obj) = choice.as_object() else {
        return IrToolChoice::Invalid {
            source_path: "tool_choice".to_owned(),
        };
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("auto") => IrToolChoice::Auto,
        Some("any") => IrToolChoice::Required,
        Some("none") => IrToolChoice::None,
        Some("tool") => match obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.trim().is_empty())
        {
            Some(name) => IrToolChoice::Specific(IrToolSelector {
                kind: IrToolCallKind::Function,
                name: name.to_owned(),
                namespace: None,
                source_path: "tool_choice".to_owned(),
            }),
            None => IrToolChoice::Invalid {
                source_path: "tool_choice".to_owned(),
            },
        },
        _ => IrToolChoice::Invalid {
            source_path: "tool_choice".to_owned(),
        },
    }
}
