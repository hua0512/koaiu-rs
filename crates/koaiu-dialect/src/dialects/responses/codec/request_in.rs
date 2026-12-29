//! OpenAI Responses request envelope, tools, and controls → Neutral IR decoder.

use serde_json::{Map, Value};

use crate::{
    Dialect, DialectError, Result,
    diagnostics::ConversionCode,
    dialects::responses::{
        self, Input, Item, Reasoning, ResponsesReasoningUpdate,
        tool_search::{promote_tool_search_discoveries, tool_name},
    },
    ir::{
        IrContentPart, IrCustomToolFormat, IrExtraControls, IrInputItem, IrOpenAiControls,
        IrOutputFormat, IrRequest, IrRole, IrSampling, IrSystemBlock, IrThinkingMode,
        IrThinkingRequest, IrTool, IrToolCallKind, IrToolChoice, IrToolKind, IrToolSelector,
        IrWebSearch, TOOL_SEARCH_PROXY_NAME,
        tool_history::{ToolHistory, retransmissions},
        value_nonempty as nonempty,
    },
};

use super::{
    input_in::{decode_input_item, result_id},
    string_extra,
};
pub(crate) fn decode_request(
    body: crate::translate::RequestInput<'_>,
    options: &crate::ir::RequestOptions,
) -> Result<IrRequest> {
    let mut req: responses::Request = body
        .decode()
        .map_err(|_| DialectError::InvalidJson("responses request"))?;

    let mut extra_controls = IrExtraControls {
        conversation: req
            .extra
            .get("conversation")
            .is_some_and(|value| !value.is_null()),
        mcp_servers: false,
        container: false,
        prompt_template: req
            .extra
            .get("prompt")
            .is_some_and(|value| !value.is_null()),
        deferred_rejection: req.previous_response_id.as_ref().map(|_| {
            (
                "/previous_response_id".to_owned(),
                ConversionCode::UnresolvedHistory,
            )
        }),
    };

    // Apply Codex standalone bootstrap lowering item-by-item so malformed
    // standalone envelopes report their exact `/input/{index}` path.
    if let Input::Items(items) = &mut req.input {
        for (index, item) in items.iter_mut().enumerate() {
            if responses::lower_bootstrap_item(item).is_err()
                && extra_controls.deferred_rejection.is_none()
            {
                extra_controls.deferred_rejection =
                    Some((format!("/input/{index}"), ConversionCode::InvalidRequest));
            }
        }
    }

    // Apply ordered `configuration_update` reasoning overrides.
    if let Input::Items(items) = &req.input {
        let update = items
            .iter()
            .rev()
            .filter_map(|item| match item {
                Item::Unknown(value) => Some(ResponsesReasoningUpdate::from_item(value)),
                _ => None,
            })
            .find(|update| *update != ResponsesReasoningUpdate::Unchanged)
            .unwrap_or_default();
        if let Some(effort) = update
            .resolve(None)
            .map_err(|_| DialectError::UnexpectedShape("invalid reasoning update"))?
        {
            req.reasoning
                .get_or_insert(Reasoning {
                    effort: None,
                    summary: None,
                    encrypted_content: None,
                    extra: Map::new(),
                })
                .effort = Some(effort.as_str().to_owned());
        }
    }

    let requested = crate::ir::controls::RequestedControls::from_responses(&req);

    // Collect declared, `additional_tools`, and `tool_search_output` declarations
    // while retaining each entry's source path for semantic-loss error reporting.
    let mut raw_effective_tools = req.tools;
    let mut tool_paths: Vec<String> = (0..raw_effective_tools.len())
        .map(|index| format!("/tools/{index}"))
        .collect();
    if let Input::Items(items) = &req.input {
        for (index, item) in items.iter().enumerate() {
            if !options.may_omit_signatures()
                && extra_controls.deferred_rejection.is_none()
                && let Some(field) = item.unmapped_replay()
            {
                extra_controls.deferred_rejection = Some((
                    format!("/input/{index}/{field}"),
                    ConversionCode::UnresolvedHistory,
                ));
            }
            let Item::Unknown(value) = item else {
                continue;
            };
            if value.get("type").and_then(Value::as_str) != Some("additional_tools") {
                continue;
            }
            let Some(additional) = value.get("tools").and_then(Value::as_array) else {
                if extra_controls.deferred_rejection.is_none() {
                    extra_controls.deferred_rejection =
                        Some((format!("/input/{index}"), ConversionCode::InvalidRequest));
                }
                continue;
            };
            for (tool_idx, tool) in additional.iter().enumerate() {
                raw_effective_tools.push(tool.clone());
                tool_paths.push(format!("/input/{index}/tools/{tool_idx}"));
            }
        }
        let pre_discovery_len = raw_effective_tools.len();
        promote_tool_search_discoveries(&mut raw_effective_tools, items)?;
        for index in pre_discovery_len..raw_effective_tools.len() {
            tool_paths.push(format!("/tools/{index}"));
        }
    }

    let web_search = raw_effective_tools
        .iter()
        .any(crate::web_search::is_search_tool)
        .then(|| IrWebSearch {
            raw_tools: raw_effective_tools.clone(),
            raw_tool_choice: req.tool_choice.clone(),
        });

    let mut tools = Vec::with_capacity(raw_effective_tools.len());
    for (tool, path) in raw_effective_tools.into_iter().zip(tool_paths) {
        decode_responses_tool(tool, path, &mut tools);
    }

    let system = req
        .instructions
        .filter(|text| !text.trim().is_empty())
        .map(|text| IrSystemBlock {
            text,
            cache_control: None,
            preserve_empty: false,
        })
        .into_iter()
        .collect();

    let mut tool_history = ToolHistory::default();
    let items = match req.input {
        Input::Text(text) => vec![IrInputItem::Message {
            role: IrRole::User,
            parts: vec![IrContentPart::Text {
                text,
                cache_control: None,
            }],
            preserve_empty_text: false,
            was_plain_text: true,
            source_path: "/input".to_owned(),
        }],
        Input::Items(items) => {
            let results = items.iter().enumerate().filter_map(|(index, item)| {
                Some((move || format!("/input/{index}"), result_id(item)?, item))
            });
            tool_history.retransmitted = retransmissions(results);
            let mut decoded = Vec::with_capacity(items.len());
            for (index, item) in items.into_iter().enumerate() {
                let path = format!("/input/{index}");
                let is_search = matches!(&item, Item::Unknown(value)
                    if crate::web_search::is_portable_search_item(value));
                let Some(ir_item) = decode_input_item(item, path)? else {
                    continue;
                };
                // GenerateContent names its searches at the end of a reply, but
                // results have to follow their calls. The search came first.
                let is_call = |item: &IrInputItem| matches!(item, IrInputItem::ToolCall(_));
                let at = if is_search {
                    let last = decoded.iter().rposition(|item| !is_call(item));
                    last.map_or(0, |last| last + 1)
                } else {
                    decoded.len()
                };
                decoded.insert(at, ir_item);
            }
            decoded
        }
    };

    let tool_choice = req.tool_choice.as_ref().map(decode_tool_choice);

    let thinking = req.reasoning.and_then(|reasoning| {
        let effort = reasoning.effort.filter(|e| !e.is_empty())?;
        let summary_requested = reasoning.summary.is_some();
        let display = match reasoning.summary {
            Some(Value::String(summary)) if !summary.is_empty() => Some(summary),
            _ => None,
        };
        Some(IrThinkingRequest {
            mode: IrThinkingMode::Effort(effort),
            summary_requested,
            display,
        })
    });

    let sampling = IrSampling {
        presence_penalty: None,
        frequency_penalty: None,
        max_tokens: req.max_output_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: None,
        stop_sequences: None,
        parallel_tool_calls: req
            .extra
            .get("parallel_tool_calls")
            .and_then(Value::as_bool),
        max_tool_calls: crate::web_search::call_limit(req.extra.get("max_tool_calls")),
        candidate_count: None,
        service_tier: string_extra(&req.extra, "service_tier"),
    };

    let output_format = req
        .extra
        .get("text")
        .and_then(|text| text.get("format"))
        .filter(|value| !value.is_null())
        .map(decode_output_format);

    let include_output_logprobs = req
        .extra
        .get("include")
        .and_then(Value::as_array)
        .is_some_and(|include| {
            include
                .iter()
                .any(|value| value.as_str() == Some("message.output_text.logprobs"))
        });
    let top_logprobs = req
        .extra
        .get("top_logprobs")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0);
    let user = string_extra(&req.extra, "user");
    let prompt_cache_key = string_extra(&req.extra, "prompt_cache_key");
    let prompt_cache_retention = string_extra(&req.extra, "prompt_cache_retention");
    let verbosity = req
        .extra
        .get("text")
        .and_then(|text| text.get("verbosity"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let openai_controls = IrOpenAiControls {
        disable_storage: req.store == Some(false),
        user,
        prompt_cache_key,
        prompt_cache_retention,
        verbosity,
        top_logprobs,
        include_output_logprobs,
        include_usage: None,
        passthrough_extra: req.extra,
    };

    Ok(IrRequest {
        source: Dialect::OpenAiResponses,
        model: req.model,
        system,
        items,
        tools,
        tool_choice,
        thinking,
        sampling,
        openai_controls,
        output_format,
        metadata: req.metadata,
        top_level_cache_control: None,
        stream: req.stream,
        extra_controls,
        web_search,
        requested,
        tool_history,
    })
}

fn decode_responses_tool(tool: Value, path: String, out: &mut Vec<IrTool>) {
    if !tool.is_object() {
        out.push(IrTool {
            kind: IrToolKind::Unsupported {
                invalid_shape: true,
                invalid_field: None,
            },
            cache_control: None,
            has_server_callers: false,
            invalid_strict: false,
            source_path: path,
        });
        return;
    }

    let has_server_callers = crate::tools::client::has_server_callers(&tool);
    if crate::web_search::is_search_tool(&tool) {
        let object = tool.as_object().expect("checked object");
        let invalid_strict = invalid_strict_flag(object);
        let cache_control = object
            .get("cache_control")
            .filter(|value| nonempty(value))
            .cloned();
        out.push(IrTool {
            kind: IrToolKind::WebSearch { raw: tool },
            cache_control,
            has_server_callers,
            invalid_strict,
            source_path: path,
        });
        return;
    }

    let custom_grammar =
        if tool.get("type").and_then(Value::as_str).map(str::trim) == Some("custom") {
            crate::tools::client::custom_grammar(&tool)
                .map(|(syntax, definition)| (syntax.to_owned(), definition.to_owned()))
        } else {
            None
        };

    let Value::Object(mut object) = tool else {
        unreachable!();
    };
    let invalid_strict = invalid_strict_flag(&object);
    let strict = object.get("strict").and_then(Value::as_bool);
    let cache_control = object.remove("cache_control").filter(nonempty);
    let tool_type = match object.remove("type") {
        Some(Value::String(tool_type)) => tool_type,
        _ => String::new(),
    };

    match tool_type.trim() {
        "function" => {
            let name = tool_name(&object).unwrap_or_default().to_owned();
            let description = match object.remove("description") {
                Some(Value::String(description)) => Some(description),
                _ => None,
            };
            let parameters = object
                .remove("parameters")
                .or_else(|| object.remove("input_schema"));
            out.push(IrTool {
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
            });
        }
        "custom" => {
            let name = tool_name(&object).unwrap_or_default().to_owned();
            let description = match object.remove("description") {
                Some(Value::String(description)) => Some(description),
                _ => None,
            };
            let format = match object.get("format").filter(|value| !value.is_null()) {
                None => IrCustomToolFormat::None,
                Some(format)
                    if format.get("type").and_then(Value::as_str) == Some("text")
                        && format
                            .as_object()
                            .is_some_and(|fields| fields.keys().all(|key| key == "type")) =>
                {
                    IrCustomToolFormat::Text
                }
                Some(_) => match custom_grammar {
                    Some((syntax, definition)) => {
                        IrCustomToolFormat::Grammar { syntax, definition }
                    }
                    None => IrCustomToolFormat::Unsupported,
                },
            };
            out.push(IrTool {
                kind: IrToolKind::Custom {
                    name,
                    description,
                    format,
                    strict,
                },
                cache_control,
                has_server_callers,
                invalid_strict,
                source_path: path,
            });
        }
        "tool_search" => {
            let execution_is_client =
                object.get("execution").and_then(Value::as_str) == Some("client");
            out.push(IrTool {
                kind: IrToolKind::ToolSearch {
                    execution_is_client,
                },
                cache_control,
                has_server_callers,
                invalid_strict,
                source_path: path,
            });
        }
        "namespace" => {
            if has_server_callers || invalid_strict {
                out.push(IrTool {
                    kind: IrToolKind::Unsupported {
                        invalid_shape: false,
                        invalid_field: None,
                    },
                    cache_control,
                    has_server_callers,
                    invalid_strict,
                    source_path: path,
                });
                return;
            }
            let Some(Value::Array(children)) =
                object.remove("tools").or_else(|| object.remove("children"))
            else {
                out.push(IrTool {
                    kind: IrToolKind::Unsupported {
                        invalid_shape: true,
                        invalid_field: None,
                    },
                    cache_control,
                    has_server_callers: false,
                    invalid_strict: false,
                    source_path: path,
                });
                return;
            };
            let Some(namespace) = tool_name(&object).map(str::to_owned) else {
                out.push(IrTool {
                    kind: IrToolKind::Unsupported {
                        invalid_shape: false,
                        invalid_field: None,
                    },
                    cache_control,
                    has_server_callers: false,
                    invalid_strict: false,
                    source_path: path,
                });
                return;
            };
            for (child_index, child) in children.into_iter().enumerate() {
                decode_namespace_child(
                    child,
                    &namespace,
                    format!("{path}/tools/{child_index}"),
                    out,
                );
            }
        }
        _ => {
            out.push(IrTool {
                kind: IrToolKind::Unsupported {
                    invalid_shape: false,
                    invalid_field: None,
                },
                cache_control,
                has_server_callers,
                invalid_strict,
                source_path: path,
            });
        }
    }
}

fn decode_namespace_child(
    child: Value,
    namespace: &str,
    child_path: String,
    out: &mut Vec<IrTool>,
) {
    if !child.is_object() {
        out.push(IrTool {
            kind: IrToolKind::Unsupported {
                invalid_shape: false,
                invalid_field: None,
            },
            cache_control: None,
            has_server_callers: false,
            invalid_strict: false,
            source_path: child_path,
        });
        return;
    }
    let has_server_callers = crate::tools::client::has_server_callers(&child);
    let Value::Object(mut object) = child else {
        unreachable!();
    };
    let invalid_strict = invalid_strict_flag(&object);
    if object.get("type").and_then(Value::as_str) != Some("function") {
        out.push(IrTool {
            kind: IrToolKind::Unsupported {
                invalid_shape: false,
                invalid_field: None,
            },
            cache_control: None,
            has_server_callers,
            invalid_strict,
            source_path: child_path,
        });
        return;
    }
    let name = tool_name(&object).unwrap_or_default().to_owned();
    let cache_control = object.remove("cache_control").filter(nonempty);
    let description = match object.remove("description") {
        Some(Value::String(description)) => Some(description),
        _ => None,
    };
    let parameters = object
        .remove("parameters")
        .or_else(|| object.remove("input_schema"));
    let strict = object.get("strict").and_then(Value::as_bool);
    out.push(IrTool {
        kind: IrToolKind::Function {
            name,
            namespace: Some(namespace.to_owned()),
            description,
            parameters,
            strict,
        },
        cache_control,
        has_server_callers,
        invalid_strict,
        source_path: child_path,
    });
}

fn invalid_strict_flag(object: &Map<String, Value>) -> bool {
    object
        .get("strict")
        .is_some_and(|value| !value.is_null() && !value.is_boolean())
}

fn decode_tool_choice(choice: &Value) -> IrToolChoice {
    if let Some(mode) = choice.as_str() {
        return match mode {
            "auto" => IrToolChoice::Auto,
            "none" => IrToolChoice::None,
            "required" => IrToolChoice::Required,
            _ => IrToolChoice::Invalid {
                source_path: "tool_choice".to_owned(),
            },
        };
    }
    let Some(object) = choice.as_object() else {
        return IrToolChoice::Invalid {
            source_path: "tool_choice".to_owned(),
        };
    };
    if crate::web_search::is_search_tool(choice) {
        return IrToolChoice::WebSearch;
    }
    if object.get("type").and_then(Value::as_str) == Some("allowed_tools") {
        if object
            .keys()
            .any(|key| !matches!(key.as_str(), "type" | "mode" | "tools"))
        {
            return IrToolChoice::Invalid {
                source_path: "tool_choice".to_owned(),
            };
        }
        let mode = match object.get("mode").and_then(Value::as_str) {
            Some("auto") => crate::ir::IrAllowedToolsMode::Auto,
            Some("required") => crate::ir::IrAllowedToolsMode::Required,
            _ => {
                return IrToolChoice::Invalid {
                    source_path: "tool_choice.mode".to_owned(),
                };
            }
        };
        let Some(raw_selectors) = object.get("tools").and_then(Value::as_array) else {
            return IrToolChoice::Invalid {
                source_path: "tool_choice.tools".to_owned(),
            };
        };
        let mut selectors = Vec::with_capacity(raw_selectors.len());
        for (index, selector) in raw_selectors.iter().enumerate() {
            let selector_path = format!("tool_choice.tools[{index}]");
            match decode_tool_selector(selector, &selector_path) {
                Some(parsed) => selectors.push(parsed),
                None => {
                    return IrToolChoice::Invalid {
                        source_path: selector_path,
                    };
                }
            }
        }
        return IrToolChoice::AllowedTools { mode, selectors };
    }
    match decode_tool_selector(choice, "tool_choice") {
        Some(selector) => IrToolChoice::Specific(selector),
        None => IrToolChoice::Invalid {
            source_path: "tool_choice".to_owned(),
        },
    }
}

fn decode_tool_selector(selector: &Value, path: &str) -> Option<IrToolSelector> {
    let object = selector.as_object()?;
    match object.get("type").and_then(Value::as_str) {
        Some(kind @ ("function" | "custom")) => {
            if object
                .keys()
                .any(|key| !matches!(key.as_str(), "type" | "name" | "namespace"))
            {
                return None;
            }
            let name = object
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty())?
                .to_owned();
            let namespace = match object.get("namespace") {
                None => None,
                Some(value) => Some(
                    value
                        .as_str()
                        .filter(|ns| !ns.trim().is_empty())?
                        .to_owned(),
                ),
            };
            Some(IrToolSelector {
                kind: if kind == "custom" {
                    IrToolCallKind::Custom
                } else {
                    IrToolCallKind::Function
                },
                name,
                namespace,
                source_path: path.to_owned(),
            })
        }
        Some("tool_search") if object.len() == 1 => Some(IrToolSelector {
            kind: IrToolCallKind::ToolSearch,
            name: TOOL_SEARCH_PROXY_NAME.to_owned(),
            namespace: None,
            source_path: path.to_owned(),
        }),
        _ => None,
    }
}

fn decode_output_format(format: &Value) -> IrOutputFormat {
    let Some(object) = format.as_object() else {
        return IrOutputFormat::Invalid {
            source_path: "/text/format".to_owned(),
            code: ConversionCode::UnsupportedControl,
        };
    };
    match object.get("type").and_then(Value::as_str) {
        Some("text") => IrOutputFormat::Text,
        Some("json_object") => IrOutputFormat::JsonObject,
        Some("json_schema") => {
            let Some(schema) = object.get("schema").cloned() else {
                return IrOutputFormat::Invalid {
                    source_path: "/text/format/schema".to_owned(),
                    code: ConversionCode::InvalidRequest,
                };
            };
            let mut extra = object.clone();
            extra.remove("type");
            let name = extra
                .remove("name")
                .and_then(|value| value.as_str().map(str::to_owned));
            let strict = extra.remove("strict").and_then(|value| value.as_bool());
            extra.remove("schema");
            IrOutputFormat::JsonSchema {
                name,
                schema,
                strict,
                extra,
            }
        }
        _ => IrOutputFormat::Invalid {
            source_path: "/text/format".to_owned(),
            code: ConversionCode::UnsupportedControl,
        },
    }
}
