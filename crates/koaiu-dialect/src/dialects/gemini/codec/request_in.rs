//! Google Gemini `generateContent` request → Neutral IR decoder.

use serde_json::{Map, Value, json};

use crate::{
    Dialect, DialectError, Result,
    diagnostics::ConversionCode,
    dialects::gemini::{
        self, FileData, FunctionCallingConfig, InlineData, Part, SKIP_THOUGHT_SIGNATURE,
        ThinkingConfig,
    },
    ir::{
        CallIds, IrAllowedToolsMode, IrCallSignature, IrContentPart, IrExtraControls, IrInputItem,
        IrMedia, IrMediaKind, IrMediaSource, IrNativeHistoryKind, IrOpenAiControls, IrOutputFormat,
        IrReasoningItem, IrReasoningReplay, IrRequest, IrRole, IrSampling, IrSystemBlock,
        IrThinkingMode, IrThinkingRequest, IrTool, IrToolArguments, IrToolCall, IrToolCallKind,
        IrToolChoice, IrToolKind, IrToolResult, IrToolResultContent, IrToolSelector, IrWebSearch,
        TOOL_ERROR_PREFIX,
        tool_history::{CallsByName, ToolHistory, retransmissions},
    },
};

use super::mime_type_for_uri;
pub(crate) fn decode_request(body: crate::translate::RequestInput<'_>) -> Result<IrRequest> {
    let req: gemini::Request = body
        .decode()
        .map_err(|_| DialectError::InvalidJson("gemini request"))?;
    let requested = crate::ir::controls::RequestedControls::from_gemini(&req);

    let model = req
        .extra
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
        .to_owned();

    let mut system = Vec::new();
    let mut items = Vec::new();

    if let Some(sys) = req.system_instruction {
        for (part_idx, part) in sys.parts.into_iter().enumerate() {
            if let Some(text) = part.text {
                if !text.is_empty() {
                    system.push(IrSystemBlock {
                        text,
                        cache_control: None,
                        preserve_empty: false,
                    });
                }
            } else {
                items.push(IrInputItem::Message {
                    role: IrRole::System,
                    parts: vec![IrContentPart::Unsupported {
                        source_path: format!("/systemInstruction/parts/{part_idx}"),
                    }],
                    preserve_empty_text: false,
                    was_plain_text: false,
                    source_path: "/systemInstruction".to_owned(),
                });
            }
        }
    }

    let results = req.contents.iter().enumerate().flat_map(|(at, content)| {
        let parts = content.parts.iter().enumerate();
        parts.filter_map(move |(index, part)| {
            let id = part.function_response.as_ref()?.id.as_str();
            let path = move || format!("/contents/{at}/parts/{index}");
            (!id.is_empty()).then_some((path, id, part))
        })
    });
    let mut tool_history = ToolHistory {
        retransmitted: retransmissions(results),
        ..ToolHistory::default()
    };
    let mut calls_by_name = CallsByName::default();
    let mut ambiguous_result = None;
    let explicit_ids = req.contents.iter().flat_map(|content| &content.parts);
    let explicit_ids = explicit_ids.flat_map(|part| {
        let call = part.function_call.iter().map(|call| &call.id);
        call.chain(part.function_response.iter().map(|result| &result.id))
    });
    let mut call_ids = CallIds::besides(explicit_ids.cloned().collect());

    for (content_idx, content) in req.contents.into_iter().enumerate() {
        let content_path = format!("/contents/{content_idx}");
        let role = match content.role.trim() {
            "" | "user" => IrRole::User,
            "model" | "assistant" => IrRole::Assistant,
            "system" => IrRole::System,
            "tool" | "function" => IrRole::Tool,
            _ => IrRole::Other,
        };
        if role != IrRole::Assistant {
            calls_by_name.end_turn();
        }
        let mut message_parts: Vec<IrContentPart> = Vec::new();
        let flush_message = |items: &mut Vec<IrInputItem>, parts: &mut Vec<IrContentPart>| {
            if parts.is_empty() {
                return;
            }
            let was_plain_text = parts.len() == 1 && matches!(parts[0], IrContentPart::Text { .. });
            items.push(IrInputItem::Message {
                role,
                parts: std::mem::take(parts),
                preserve_empty_text: false,
                was_plain_text,
                source_path: content_path.clone(),
            });
        };

        for (part_idx, part) in content.parts.into_iter().enumerate() {
            let part_path = format!("{content_path}/parts/{part_idx}");
            let gemini::Part {
                text,
                thought,
                thought_signature,
                inline_data,
                file_data,
                function_call,
                function_response,
                tool_call,
                tool_response,
                executable_code,
                code_execution_result,
                media_resolution,
                extra,
            } = part;
            // Some clients end a turn with a part that only has a signature.
            let is_blank = extra.is_empty();

            let sig = thought_signature.filter(|s| !s.is_empty() && s != SKIP_THOUGHT_SIGNATURE);

            if let Some(call) = function_call {
                flush_message(&mut items, &mut message_parts);
                let call_id = if call.id.is_empty() {
                    call_ids.fresh()
                } else {
                    call.id
                };
                if let Err(path) = calls_by_name.add(&call.name, call_id.clone()) {
                    ambiguous_result.get_or_insert(path);
                }
                let (thought_signature, thought_signature_path) = match sig {
                    Some(s) => (
                        Some(IrCallSignature::Gemini(s)),
                        Some(format!("{part_path}/thoughtSignature")),
                    ),
                    None => (None, None),
                };
                items.push(IrInputItem::ToolCall(IrToolCall {
                    call_id,
                    name: call.name,
                    namespace: None,
                    kind: IrToolCallKind::Function,
                    arguments: IrToolArguments::JsonValue(call.args.unwrap_or_else(|| json!({}))),
                    is_unfinished: false,
                    execution_is_client: true,
                    thought_signature,
                    thought_signature_path,
                    cache_control: None,
                    source_path: part_path,
                }));
                continue;
            }

            if let Some(resp) = function_response {
                flush_message(&mut items, &mut message_parts);
                let call_id = if resp.id.is_empty() {
                    match calls_by_name.next(&resp.name, &part_path) {
                        Ok(Some(id)) => id,
                        Ok(None) => {
                            tool_history.unmatched_results += 1;
                            continue;
                        }
                        Err(path) => {
                            ambiguous_result.get_or_insert(path);
                            continue;
                        }
                    }
                } else {
                    calls_by_name.remove(&resp.name, &resp.id);
                    resp.id
                };
                let (ir_content, is_error) = decode_gemini_function_response(
                    resp.response,
                    resp.parts,
                    &part_path,
                    &mut tool_history,
                );
                items.push(IrInputItem::ToolResult(IrToolResult {
                    call_id,
                    kind: IrToolCallKind::Function,
                    execution_is_client: true,
                    is_error,
                    content: ir_content,
                    cache_control: None,
                    source_path: part_path,
                }));
                continue;
            }

            if thought {
                flush_message(&mut items, &mut message_parts);
                let summary = text.filter(|t| !t.is_empty());
                let replay_path = sig
                    .as_ref()
                    .map(|_| format!("{part_path}/thoughtSignature"));
                if summary.is_some() || sig.is_some() {
                    items.push(IrInputItem::Reasoning(IrReasoningItem {
                        summary,
                        replay: sig.map(IrReasoningReplay::GeminiSignature),
                        replay_issue: None,
                        replay_path,
                        source_path: part_path,
                    }));
                }
                continue;
            }

            if tool_call.is_some()
                || tool_response.is_some()
                || executable_code.is_some()
                || code_execution_result.is_some()
            {
                flush_message(&mut items, &mut message_parts);
                items.push(IrInputItem::NativeHistory {
                    kind: IrNativeHistoryKind::ItemReference,
                    source_path: part_path,
                });
                continue;
            }

            if let Some(text) = text {
                message_parts.push(IrContentPart::Text {
                    text,
                    cache_control: None,
                });
            } else if let Some(inline) = inline_data {
                let detail = decode_gemini_media_resolution(media_resolution.as_ref());
                message_parts.push(decode_gemini_inline_data(inline, detail, part_path.clone()));
            } else if let Some(file) = file_data {
                let detail = decode_gemini_media_resolution(media_resolution.as_ref());
                message_parts.push(decode_gemini_file_data(file, detail, part_path.clone()));
            } else {
                tool_history.unsupported_content += usize::from(!is_blank);
                continue;
            }
            if let Some(s) = sig {
                flush_message(&mut items, &mut message_parts);
                items.push(IrInputItem::Reasoning(IrReasoningItem {
                    summary: None,
                    replay: Some(IrReasoningReplay::GeminiSignature(s)),
                    replay_issue: None,
                    replay_path: Some(format!("{part_path}/thoughtSignature")),
                    source_path: part_path,
                }));
            }
        }
        flush_message(&mut items, &mut message_parts);
    }

    let mut tools = Vec::new();
    let mut raw_search_tools = Vec::new();
    let mut has_search = false;
    for (tool_idx, tool_decl) in req.tools.into_iter().enumerate() {
        let tool_path = format!("/tools/{tool_idx}");
        for (fn_idx, decl) in tool_decl.function_declarations.into_iter().enumerate() {
            let fn_path = format!("{tool_path}/functionDeclarations/{fn_idx}");
            let parameters = decl
                .parameters_json_schema
                .or_else(|| decl.parameters.map(normalize_gemini_openapi_schema));
            raw_search_tools.push(json!({
                "type": "function",
                "name": decl.name,
                "description": decl.description,
                "parameters": parameters,
            }));
            tools.push(IrTool {
                kind: IrToolKind::Function {
                    name: decl.name,
                    namespace: None,
                    description: (!decl.description.is_empty()).then_some(decl.description),
                    parameters,
                    strict: None,
                },
                cache_control: None,
                has_server_callers: false,
                invalid_strict: false,
                source_path: fn_path,
            });
        }
        if let Some(google_search) = tool_decl.google_search {
            has_search = true;
            let gs_val =
                serde_json::to_value(google_search).map_err(|_| DialectError::Serialize)?;
            let raw = json!({ "googleSearch": gs_val });
            raw_search_tools.push(raw.clone());
            tools.push(IrTool {
                kind: IrToolKind::WebSearch { raw },
                cache_control: None,
                has_server_callers: false,
                invalid_strict: false,
                source_path: format!("{tool_path}/googleSearch"),
            });
        }
        if !tool_decl.extra.is_empty() {
            tools.push(IrTool {
                kind: IrToolKind::Unsupported {
                    invalid_shape: false,
                    invalid_field: None,
                },
                cache_control: None,
                has_server_callers: false,
                invalid_strict: false,
                source_path: tool_path,
            });
        }
    }

    let deferred_rejection = gemini::native_control(
        req.extra.get("cachedContent"),
        !req.safety_settings.is_empty(),
        req.tool_config
            .as_ref()
            .and_then(|cfg| cfg.function_calling_config.as_ref())
            .map(|cfg| cfg.mode.as_str()),
    )
    .map(|(path, code)| (path.to_owned(), code))
    .or_else(|| {
        let path = ambiguous_result.or(calls_by_name.close().err())?;
        Some((path, ConversionCode::UnresolvedHistory))
    });
    let tool_choice = req
        .tool_config
        .and_then(|cfg| cfg.function_calling_config)
        .map(decode_gemini_tool_choice);

    let web_search = has_search.then(|| {
        let raw_tool_choice = tool_choice.as_ref().and_then(|choice| match choice {
            IrToolChoice::Auto => Some(json!("auto")),
            IrToolChoice::None => Some(json!("none")),
            IrToolChoice::Required => Some(json!("required")),
            IrToolChoice::Specific(sel) => Some(json!({ "type": "function", "name": sel.name })),
            _ => None,
        });
        IrWebSearch {
            raw_tools: raw_search_tools,
            raw_tool_choice,
        }
    });

    let mut sampling = IrSampling::default();
    let mut thinking = None;
    let mut output_format = None;

    if let Some(cfg) = req.generation_config {
        sampling.candidate_count = cfg.candidate_count;
        sampling.max_tokens = cfg.max_output_tokens;
        sampling.temperature = cfg.temperature;
        sampling.presence_penalty = cfg.extra.get("presencePenalty").and_then(Value::as_f64);
        sampling.frequency_penalty = cfg.extra.get("frequencyPenalty").and_then(Value::as_f64);
        sampling.top_p = cfg.top_p;
        sampling.top_k = cfg.top_k.filter(|k| *k > 0).map(i64::from);
        if !cfg.stop_sequences.is_empty() {
            sampling.stop_sequences = Some(cfg.stop_sequences);
        }
        if let Some(tc) = cfg.thinking_config {
            thinking = decode_gemini_thinking_config(tc);
        }
        output_format = decode_gemini_output_format(
            cfg.response_mime_type.as_deref(),
            cfg.response_json_schema
                .or_else(|| cfg.response_schema.map(normalize_gemini_openapi_schema)),
        );
    }

    Ok(IrRequest {
        source: Dialect::GeminiGenerateContent,
        model,
        system,
        items,
        tools,
        tool_choice,
        thinking,
        sampling,
        openai_controls: IrOpenAiControls::default(),
        output_format,
        metadata: None,
        top_level_cache_control: None,
        stream: None,
        extra_controls: IrExtraControls {
            deferred_rejection,
            ..Default::default()
        },
        web_search,
        requested,
        tool_history,
    })
}

fn decode_gemini_media_resolution(resolution: Option<&Value>) -> Option<String> {
    let raw = resolution.and_then(|v| {
        v.as_str()
            .or_else(|| v.get("level").and_then(Value::as_str))
    })?;
    match raw {
        "MEDIA_RESOLUTION_LOW" => Some("low".to_owned()),
        "MEDIA_RESOLUTION_MEDIUM" => Some("medium".to_owned()),
        "MEDIA_RESOLUTION_HIGH" => Some("high".to_owned()),
        "MEDIA_RESOLUTION_ULTRA_HIGH" => Some("ultra_high".to_owned()),
        _ => None,
    }
}

fn audio_format_from_mime(mime: &str) -> Option<String> {
    let base = mime.split(';').next().unwrap_or(mime).trim();
    match base.to_ascii_lowercase().as_str() {
        "audio/wav" | "audio/x-wav" => Some("wav".to_owned()),
        "audio/mpeg" | "audio/mp3" => Some("mp3".to_owned()),
        "audio/ogg" => Some("ogg".to_owned()),
        "audio/flac" => Some("flac".to_owned()),
        "audio/aac" => Some("aac".to_owned()),
        "audio/mp4" | "audio/m4a" => Some("m4a".to_owned()),
        "audio/webm" => Some("webm".to_owned()),
        other => other.strip_prefix("audio/").map(str::to_owned),
    }
}

fn media_kind_from_mime(mime: &str, detail: Option<String>) -> IrMediaKind {
    let base = mime.split(';').next().unwrap_or(mime).trim();
    if base.len() >= 6 && base.as_bytes()[..6].eq_ignore_ascii_case(b"image/") {
        IrMediaKind::Image { detail }
    } else if base.len() >= 6 && base.as_bytes()[..6].eq_ignore_ascii_case(b"audio/") {
        IrMediaKind::Audio {
            format: audio_format_from_mime(base),
        }
    } else if base.len() >= 6 && base.as_bytes()[..6].eq_ignore_ascii_case(b"video/") {
        IrMediaKind::Video
    } else {
        IrMediaKind::Document { filename: None }
    }
}

fn decode_gemini_inline_data(
    inline: InlineData,
    detail: Option<String>,
    source_path: String,
) -> IrContentPart {
    let kind = media_kind_from_mime(&inline.mime_type, detail);
    let source = if inline.mime_type.is_empty() || inline.data.is_empty() {
        IrMediaSource::Invalid { raw: None }
    } else {
        IrMediaSource::inline_base64(inline.mime_type, inline.data)
    };
    IrContentPart::Media(IrMedia {
        kind,
        source,
        cache_control: None,
        source_path,
    })
}

fn decode_gemini_file_data(
    file: FileData,
    detail: Option<String>,
    source_path: String,
) -> IrContentPart {
    let uri = file.file_uri.trim().to_owned();
    let effective_mime = if !file.mime_type.is_empty() {
        file.mime_type.as_str()
    } else {
        mime_type_for_uri(&uri).unwrap_or("application/octet-stream")
    };
    let kind = media_kind_from_mime(effective_mime, detail);
    let source = if uri.starts_with("https://generativelanguage.googleapis.com/")
        || uri.starts_with("gs://")
        || uri.starts_with("files/")
    {
        IrMediaSource::ProviderFileId { file_id: uri }
    } else if uri.starts_with("https://") || uri.starts_with("http://") {
        IrMediaSource::RemoteUrl { url: uri }
    } else {
        IrMediaSource::Invalid { raw: None }
    };
    IrContentPart::Media(IrMedia {
        kind,
        source,
        cache_control: None,
        source_path,
    })
}

fn decode_gemini_function_response(
    response: Value,
    nested_parts: Vec<Part>,
    base_path: &str,
    history: &mut ToolHistory,
) -> (IrToolResultContent, bool) {
    let mut parts = Vec::new();
    let mut is_error = false;
    if nested_parts.is_empty() {
        if let Some(obj) = response.as_object()
            && obj.len() == 1
        {
            if let Some(err) = obj.get("error") {
                let text = err
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| err.to_string());
                return (
                    IrToolResultContent::Text {
                        text,
                        empty_placeholder: false,
                    },
                    true,
                );
            }
            if let Some(text) = obj
                .get("content")
                .or_else(|| obj.get("output"))
                .or_else(|| obj.get("result"))
                .and_then(Value::as_str)
            {
                if let Some(rest) = text.strip_prefix(TOOL_ERROR_PREFIX) {
                    return (
                        IrToolResultContent::Text {
                            text: rest.to_owned(),
                            empty_placeholder: false,
                        },
                        true,
                    );
                }
                return (
                    IrToolResultContent::Text {
                        text: text.to_owned(),
                        empty_placeholder: false,
                    },
                    false,
                );
            }
        }
        return (IrToolResultContent::RawJson(response), false);
    }

    if let Some(err) = response.get("error") {
        is_error = true;
        let text = err
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| err.to_string());
        if !text.is_empty() {
            parts.push(IrContentPart::Text {
                text,
                cache_control: None,
            });
        }
    } else if let Some(text) = response
        .get("content")
        .or_else(|| response.get("output"))
        .or_else(|| response.get("result"))
        .and_then(Value::as_str)
    {
        if let Some(rest) = text.strip_prefix(TOOL_ERROR_PREFIX) {
            is_error = true;
            if !rest.is_empty() {
                parts.push(IrContentPart::Text {
                    text: rest.to_owned(),
                    cache_control: None,
                });
            }
        } else if !text.is_empty() {
            parts.push(IrContentPart::Text {
                text: text.to_owned(),
                cache_control: None,
            });
        }
    } else if !response.is_null() {
        parts.push(IrContentPart::Text {
            text: response.to_string(),
            cache_control: None,
        });
    }

    for (idx, part) in nested_parts.into_iter().enumerate() {
        let p = format!("{base_path}/functionResponse/parts/{idx}");
        if let Some(text) = part.text {
            parts.push(IrContentPart::Text {
                text,
                cache_control: None,
            });
        } else if let Some(inline) = part.inline_data {
            let detail = decode_gemini_media_resolution(part.media_resolution.as_ref());
            parts.push(decode_gemini_inline_data(inline, detail, p));
        } else if let Some(file) = part.file_data {
            let detail = decode_gemini_media_resolution(part.media_resolution.as_ref());
            parts.push(decode_gemini_file_data(file, detail, p));
        } else {
            history.unsupported_content += 1;
        }
    }

    (
        IrToolResultContent::Parts {
            parts,
            raw_parts: None,
            empty_placeholder: false,
        },
        is_error,
    )
}

fn decode_gemini_tool_choice(config: FunctionCallingConfig) -> IrToolChoice {
    let mode = config.mode.trim().to_ascii_uppercase();
    let selectors: Vec<IrToolSelector> = config
        .allowed_function_names
        .into_iter()
        .enumerate()
        .filter(|(_, name)| !name.trim().is_empty())
        .map(|(idx, name)| IrToolSelector {
            kind: IrToolCallKind::Function,
            name,
            namespace: None,
            source_path: format!("/toolConfig/functionCallingConfig/allowedFunctionNames/{idx}"),
        })
        .collect();
    match mode.as_str() {
        "" | "AUTO" => {
            if selectors.is_empty() {
                IrToolChoice::Auto
            } else {
                IrToolChoice::AllowedTools {
                    mode: IrAllowedToolsMode::Auto,
                    selectors,
                }
            }
        }
        "NONE" => IrToolChoice::None,
        "ANY" => match selectors.len() {
            0 => IrToolChoice::Required,
            1 => IrToolChoice::Specific(selectors.into_iter().next().expect("checked len == 1")),
            _ => IrToolChoice::AllowedTools {
                mode: IrAllowedToolsMode::Required,
                selectors,
            },
        },
        _ => IrToolChoice::Invalid {
            source_path: "/toolConfig/functionCallingConfig/mode".to_owned(),
        },
    }
}

fn decode_gemini_thinking_config(tc: ThinkingConfig) -> Option<IrThinkingRequest> {
    let summary_requested = tc.include_thoughts;
    let display = tc.include_thoughts.then(|| "summarized".to_owned());
    if let Some(level) = tc
        .thinking_level
        .as_deref()
        .map(str::trim)
        .filter(|l| !l.is_empty())
    {
        return Some(IrThinkingRequest {
            mode: IrThinkingMode::Effort(level.to_ascii_lowercase()),
            summary_requested,
            display,
        });
    }
    match tc.thinking_budget {
        Some(0) => Some(IrThinkingRequest {
            mode: IrThinkingMode::Disabled,
            summary_requested: false,
            display: None,
        }),
        Some(b) if b < 0 => Some(IrThinkingRequest {
            mode: IrThinkingMode::EnabledDynamic,
            summary_requested,
            display,
        }),
        Some(b) => Some(IrThinkingRequest {
            mode: IrThinkingMode::Budget {
                budget_tokens: i64::from(b),
                effort_hint: None,
            },
            summary_requested,
            display,
        }),
        None if tc.include_thoughts => Some(IrThinkingRequest {
            mode: IrThinkingMode::EnabledDynamic,
            summary_requested: true,
            display,
        }),
        None => None,
    }
}

fn decode_gemini_output_format(
    mime_type: Option<&str>,
    schema: Option<Value>,
) -> Option<IrOutputFormat> {
    if let Some(schema) = schema {
        return Some(IrOutputFormat::JsonSchema {
            name: Some("output".to_owned()),
            schema,
            strict: Some(true),
            extra: Map::new(),
        });
    }
    match mime_type?.trim() {
        "application/json" => Some(IrOutputFormat::JsonObject),
        "text/plain" => Some(IrOutputFormat::Text),
        _ => Some(IrOutputFormat::Invalid {
            source_path: "/generationConfig/responseMimeType".to_owned(),
            code: ConversionCode::UnsupportedControl,
        }),
    }
}

/// Lowers Gemini's OpenAPI-subset `Schema` (`parameters` / `responseSchema`)
/// into standard JSON Schema so downstream Anthropic/OpenAI validators accept
/// uppercase `Type` enums (`OBJECT`, `STRING`, `INTEGER`, ...) and `nullable`.
fn normalize_gemini_openapi_schema(mut schema: Value) -> Value {
    normalize_gemini_schema_node(&mut schema);
    schema
}

fn gemini_openapi_type_to_json_schema(kind: &str) -> Option<&'static str> {
    match kind {
        "STRING" => Some("string"),
        "NUMBER" => Some("number"),
        "INTEGER" => Some("integer"),
        "BOOLEAN" => Some("boolean"),
        "ARRAY" => Some("array"),
        "OBJECT" => Some("object"),
        "NULL" => Some("null"),
        _ => None,
    }
}

fn normalize_gemini_schema_node(node: &mut Value) {
    let Some(object) = node.as_object_mut() else {
        return;
    };
    let mut remove_type = false;
    if let Some(Value::String(kind)) = object.get_mut("type") {
        if kind == "TYPE_UNSPECIFIED" {
            remove_type = true;
        } else if let Some(lower) = gemini_openapi_type_to_json_schema(kind) {
            kind.clear();
            kind.push_str(lower);
        }
    }
    if remove_type {
        object.remove("type");
    }
    if let Some(nullable) = object.remove("nullable")
        && nullable.as_bool() == Some(true)
    {
        match object.get_mut("type") {
            Some(Value::String(kind)) if kind != "null" => {
                let kind = std::mem::take(kind);
                object.insert(
                    "type".to_owned(),
                    Value::Array(vec![Value::String(kind), Value::String("null".to_owned())]),
                );
            }
            Some(Value::Array(kinds))
                if !kinds.iter().any(|item| item.as_str() == Some("null")) =>
            {
                kinds.push(Value::String("null".to_owned()));
            }
            _ => {}
        }
    }
    object.remove("propertyOrdering");

    for map_key in ["properties", "$defs", "definitions", "patternProperties"] {
        if let Some(entries) = object.get_mut(map_key).and_then(Value::as_object_mut) {
            for child in entries.values_mut() {
                normalize_gemini_schema_node(child);
            }
        }
    }
    for array_key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
        if let Some(entries) = object.get_mut(array_key).and_then(Value::as_array_mut) {
            for child in entries {
                normalize_gemini_schema_node(child);
            }
        }
    }
    if let Some(items) = object.get_mut("items") {
        match items {
            Value::Array(entries) => {
                for child in entries {
                    normalize_gemini_schema_node(child);
                }
            }
            Value::Object(_) => normalize_gemini_schema_node(items),
            _ => {}
        }
    }
    for single_key in ["additionalProperties", "not"] {
        if let Some(child) = object.get_mut(single_key)
            && child.is_object()
        {
            normalize_gemini_schema_node(child);
        }
    }
}
