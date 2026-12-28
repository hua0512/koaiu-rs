//! Neutral IR → Google Gemini `generateContent` request encoder.

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{Map, Value, json};

use crate::{
    Dialect, DialectError, Result,
    diagnostics::{ConversionCode, ConversionDiagnostic},
    dialects::gemini::{
        self, Content, FileData, FunctionCall, FunctionCallingConfig, FunctionDeclaration,
        FunctionResponse, GenerationConfig, InlineData, Part, SKIP_THOUGHT_SIGNATURE,
        ThinkingConfig, ToolConfig, ToolDeclaration,
    },
    ir::{
        IrCallSignature, IrContentPart, IrInputItem, IrMedia, IrMediaKind, IrMediaSource,
        IrOutputFormat, IrReasoningReplay, IrRequest, IrRole, IrThinkingMode, IrThinkingRequest,
        IrToolArguments, IrToolChoice, IrToolKind, IrToolResultContent, RequestOptions,
        ReturnContext, TOOL_ERROR_PREFIX, flatten_namespace_tool_name,
        tool_catalog::{LoweredToolKind, ResolvedToolChoice, ToolCatalog, parse_tool_arguments},
        tool_history::ToolHistory,
    },
};

use super::{is_gemini_files_or_youtube_uri, mime_type_for_uri};
pub(crate) fn encode_request(
    ir: IrRequest,
    options: &RequestOptions,
    return_context: &mut ReturnContext,
    history: &mut ToolHistory,
) -> Result<gemini::Request> {
    let has_web_search = ir
        .tools
        .iter()
        .any(|tool| matches!(tool.kind, IrToolKind::WebSearch { .. }));
    if matches!(ir.tool_choice, Some(IrToolChoice::AllowedTools { .. })) && has_web_search {
        return Err(ConversionDiagnostic::rejected(
            ir.source,
            Dialect::GeminiGenerateContent,
            "tool_choice",
            ConversionCode::UnsupportedToolSelection,
        )
        .into());
    }

    let catalog = ToolCatalog::lower(&ir, true, return_context)?;
    let (allowed_filter, resolved_choice) = catalog.resolve_choice(
        ir.tool_choice.as_ref(),
        ir.source,
        Dialect::GeminiGenerateContent,
    )?;

    let mut system_parts: Vec<Part> = ir
        .system
        .into_iter()
        .filter(|block| !block.text.trim().is_empty())
        .map(|block| text_part(block.text))
        .collect();

    let mut conversation_items = Vec::with_capacity(ir.items.len());
    for item in ir.items {
        match item {
            IrInputItem::Message {
                role: IrRole::System | IrRole::Developer,
                parts,
                ..
            } => {
                for part in parts {
                    match part {
                        IrContentPart::Text { text, .. } => {
                            if !text.trim().is_empty() {
                                system_parts.push(text_part(text));
                            }
                        }
                        IrContentPart::Media(_) | IrContentPart::Unsupported { .. } => {
                            return Err(DialectError::UnexpectedShape(
                                "Gemini system instructions support only text",
                            ));
                        }
                    }
                }
            }
            other => conversation_items.push(other),
        }
    }

    let system_instruction = (!system_parts.is_empty()).then_some(Content {
        role: String::new(),
        parts: system_parts,
        extra: Map::new(),
    });

    let rules_model = options.model_facts.rules(&ir.model);
    let model_id = koaiu_models::google::strip_models_prefix(rules_model);
    let structured_error_key = options.native_gemini_tool_media;
    let nested_tool_media = options.native_gemini_tool_media
        && (model_id.starts_with("gemini-3") || model_id.starts_with("gemini-4"));

    let contents = encode_items_to_contents(
        conversation_items,
        nested_tool_media,
        structured_error_key,
        ir.source,
        options,
        history,
    )?;
    if contents.is_empty() {
        return Err(DialectError::UnexpectedShape(
            "responses request has no input representable as gemini contents",
        ));
    }

    let mut declarations = Vec::new();
    let mut has_google_search = false;
    for tool in catalog.tools {
        match tool.kind {
            LoweredToolKind::WebSearch => {
                if allowed_filter.is_none() {
                    has_google_search = true;
                }
            }
            LoweredToolKind::Function => {
                if let Some(allowed) = &allowed_filter
                    && !allowed.contains(&tool.flat_name)
                {
                    continue;
                }
                let mut parameters = tool
                    .parameters
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                if options.permissive_tool_schema {
                    crate::tools::schema::normalize_permissive(&mut parameters)?;
                } else {
                    crate::tools::schema::normalize(&mut parameters)?;
                }
                if !crate::tools::schema::object_root(&parameters) {
                    return Err(DialectError::ToolSchema(
                        "Gemini function schemas must describe object arguments",
                    ));
                }
                let obj = parameters
                    .as_object_mut()
                    .expect("normalize checked schema object");
                if !obj.contains_key("anyOf") && !obj.contains_key("oneOf") {
                    obj.insert("type".to_owned(), Value::String("object".to_owned()));
                }
                return_context.record_gemini_tool_schema(tool.flat_name.clone(), &parameters);
                declarations.push(FunctionDeclaration {
                    name: tool.flat_name,
                    description: tool.description.unwrap_or_default(),
                    parameters_json_schema: Some(parameters),
                    parameters: None,
                    extra: Map::new(),
                });
            }
        }
    }

    let mut tools = Vec::new();
    if !declarations.is_empty() {
        tools.push(ToolDeclaration {
            function_declarations: declarations,
            ..ToolDeclaration::default()
        });
    }
    if has_google_search {
        tools.push(ToolDeclaration {
            google_search: Some(gemini::GoogleSearch::default()),
            ..ToolDeclaration::default()
        });
    }

    let has_function_declarations = tools
        .iter()
        .any(|tool| !tool.function_declarations.is_empty());
    let has_google_search = tools.iter().any(|tool| tool.google_search.is_some());
    let mut tool_config = resolved_choice.map(resolved_tool_choice_to_config);
    if has_function_declarations && has_google_search {
        tool_config
            .get_or_insert_with(ToolConfig::default)
            .include_server_side_tool_invocations = Some(true);
    }

    let generation_config = encode_generation_config(
        rules_model,
        ir.thinking.as_ref(),
        &ir.sampling,
        ir.output_format.as_ref(),
    )?;

    Ok(gemini::Request {
        contents,
        system_instruction,
        generation_config: Some(generation_config),
        tools,
        tool_config,
        safety_settings: Vec::new(),
        extra: Map::new(),
    })
}

fn encode_items_to_contents(
    items: Vec<IrInputItem>,
    nested_tool_media: bool,
    structured_error_key: bool,
    source: Dialect,
    options: &crate::ir::RequestOptions,
    history: &mut ToolHistory,
) -> Result<Vec<Content>> {
    // Preserve bare-string single-turn text verbatim (even if empty).
    if items.len() == 1
        && let IrInputItem::Message {
            role: IrRole::User,
            parts,
            was_plain_text: true,
            ..
        } = &items[0]
        && parts.len() == 1
        && let IrContentPart::Text { text, .. } = &parts[0]
    {
        return Ok(vec![content("user", vec![text_part(text.clone())])]);
    }

    let items = normalize_gemini_tool_pairing(items, history);

    let mut output_positions: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, item) in items.iter().enumerate() {
        if let IrInputItem::ToolResult(result) = item
            && !result.call_id.is_empty()
        {
            output_positions
                .entry(result.call_id.clone())
                .or_default()
                .push(idx);
        }
    }

    let mut call_names: HashMap<String, String> = HashMap::new();
    let mut contents: Vec<Content> = Vec::new();
    let mut sibling_media: Vec<Part> = Vec::new();

    for (item_index, item) in items.into_iter().enumerate() {
        if !matches!(&item, IrInputItem::ToolResult(_)) {
            for part in sibling_media.drain(..) {
                push_part(&mut contents, "user", part);
            }
        }
        let has_matching_output = match &item {
            IrInputItem::ToolCall(call) => {
                call.call_id.is_empty()
                    || output_positions
                        .get(&call.call_id)
                        .is_some_and(|positions| positions.iter().any(|pos| *pos > item_index))
            }
            _ => true,
        };
        let model_turn_has_call = contents.last().is_some_and(|turn| {
            turn.role == "model" && turn.parts.iter().any(|part| part.function_call.is_some())
        });

        match item {
            IrInputItem::Message { role, parts, .. } => {
                let gemini_role = if role == IrRole::Assistant {
                    "model"
                } else {
                    "user"
                };
                for part in parts {
                    if let Some(encoded) = encode_gemini_part(&part)? {
                        push_part(&mut contents, gemini_role, encoded);
                    }
                }
            }
            IrInputItem::ToolCall(call) => {
                if call.thought_signature.is_some()
                    && (!has_matching_output || model_turn_has_call)
                    && !options.may_omit_signatures()
                {
                    return Err(ConversionDiagnostic::rejected(
                        source,
                        Dialect::GeminiGenerateContent,
                        call.thought_signature_path.unwrap_or(call.source_path),
                        ConversionCode::UnresolvedHistory,
                    )
                    .into());
                }
                let flat_name = match call.namespace.as_deref() {
                    Some(ns) => flatten_namespace_tool_name(ns, &call.name),
                    None => call.name,
                };
                let args = match call.arguments {
                    IrToolArguments::JsonString(s) => parse_tool_arguments(&s)?,
                    IrToolArguments::JsonValue(v) => v,
                    IrToolArguments::RawText(text) => json!({ "input": text }),
                };
                if !has_matching_output {
                    history.unanswered_calls += 1;
                    continue;
                }
                if !call.call_id.is_empty() && !flat_name.is_empty() {
                    call_names.insert(call.call_id.clone(), flat_name.clone());
                }
                let decoded_sig = match call.thought_signature {
                    Some(IrCallSignature::Gemini(sig)) if !sig.is_empty() => Some(sig),
                    _ => None,
                };
                // Per Gemini 3's parallel function-calling contract, only the
                // first `functionCall` in a model turn carries a thought
                // signature (or the bypass sentinel for unsigned history).
                let thought_signature = if model_turn_has_call {
                    None
                } else {
                    decoded_sig.or_else(|| Some(SKIP_THOUGHT_SIGNATURE.to_owned()))
                };
                push_part(
                    &mut contents,
                    "model",
                    Part {
                        thought_signature,
                        function_call: Some(FunctionCall {
                            name: flat_name,
                            args: Some(args),
                            id: call.call_id,
                            ..Default::default()
                        }),
                        ..Part::default()
                    },
                );
            }
            IrInputItem::ToolResult(result) => {
                let (response, media_parts) = encode_function_response_value(
                    result.content,
                    result.is_error,
                    structured_error_key,
                )?;
                let name = match call_names.get(&result.call_id) {
                    Some(name) => name.clone(),
                    None if media_parts.is_empty() => "tool".to_owned(),
                    None => {
                        return Err(DialectError::UnexpectedShape(
                            "Gemini tool media has no matching function call",
                        ));
                    }
                };
                let parts = if nested_tool_media {
                    // Gemini /v1beta functionResponse.parts[] accepts supported
                    // image/* and audio/* parts inline; document blobs (such as
                    // application/pdf) must be sent as sibling user parts after
                    // all consecutive functionResponse parts.
                    let mut inline_parts = Vec::new();
                    for part in media_parts {
                        if is_gemini_function_response_inline_media(&part) {
                            inline_parts.push(part);
                        } else {
                            sibling_media.push(part);
                        }
                    }
                    inline_parts
                } else {
                    sibling_media.extend(media_parts);
                    Vec::new()
                };
                push_part(
                    &mut contents,
                    "user",
                    Part {
                        function_response: Some(FunctionResponse {
                            name,
                            response,
                            id: result.call_id,
                            parts,
                            will_continue: None,
                            scheduling: None,
                            extra: Map::new(),
                        }),
                        ..Part::default()
                    },
                );
            }
            IrInputItem::Reasoning(reasoning) => {
                let Some(IrReasoningReplay::GeminiSignature(signature)) = reasoning.replay else {
                    continue;
                };
                push_part(
                    &mut contents,
                    "model",
                    Part {
                        text: Some(reasoning.summary.unwrap_or_default()),
                        thought: true,
                        thought_signature: Some(signature),
                        ..Part::default()
                    },
                );
            }
            IrInputItem::NativeHistory { .. } => {}
        }
    }

    for part in sibling_media {
        push_part(&mut contents, "user", part);
    }
    Ok(contents)
}

fn is_gemini_function_response_inline_media(part: &Part) -> bool {
    let mime = part
        .inline_data
        .as_ref()
        .map(|data| data.mime_type.as_str())
        .or_else(|| part.file_data.as_ref().map(|data| data.mime_type.as_str()));
    let Some(mime) = mime else {
        return false;
    };
    let media_type = mime
        .split(';')
        .next()
        .unwrap_or(mime)
        .trim()
        .to_ascii_lowercase();
    matches!(
        media_type.as_str(),
        "image/png" | "image/jpeg" | "image/webp" | "image/heic" | "image/heif"
    ) || media_type.starts_with("audio/")
}

fn normalize_gemini_tool_pairing(
    items: Vec<IrInputItem>,
    history: &mut ToolHistory,
) -> Vec<IrInputItem> {
    let mut output_queues: HashMap<String, VecDeque<usize>> = HashMap::new();
    for (idx, item) in items.iter().enumerate() {
        if let IrInputItem::ToolResult(result) = item
            && !result.call_id.is_empty()
        {
            output_queues
                .entry(result.call_id.clone())
                .or_default()
                .push_back(idx);
        }
    }
    if output_queues.is_empty() {
        return items;
    }

    let mut slots: Vec<Option<IrInputItem>> = items.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(slots.len());
    let mut pending_outputs: Vec<usize> = Vec::new();
    // Results that were placed before the loop got to where they were. Each
    // message or call that it finds on the way there is one they moved over.
    let mut ahead: HashSet<usize> = HashSet::new();

    for idx in 0..slots.len() {
        if matches!(slots[idx], Some(IrInputItem::ToolCall(_))) {
            let item = slots[idx].take().expect("checked above");
            history.moved_results += ahead.drain().count();
            if let IrInputItem::ToolCall(call) = &item
                && !call.call_id.is_empty()
                && let Some(queue) = output_queues.get_mut(&call.call_id)
            {
                while let Some(&pos) = queue.front() {
                    if pos > idx {
                        break;
                    }
                    queue.pop_front();
                }
                if let Some(pos) = queue.pop_front() {
                    pending_outputs.push(pos);
                }
            }
            out.push(item);
            continue;
        }
        if slots[idx].is_none() {
            ahead.remove(&idx);
            continue;
        }
        for pos in pending_outputs.drain(..) {
            if let Some(output_item) = slots[pos].take() {
                if pos != idx {
                    ahead.insert(pos);
                }
                out.push(output_item);
            }
        }
        if let Some(item) = slots[idx].take() {
            if matches!(item, IrInputItem::Message { .. }) {
                history.moved_results += ahead.drain().count();
            }
            out.push(item);
        }
    }
    for pos in pending_outputs {
        if let Some(output_item) = slots[pos].take() {
            out.push(output_item);
        }
    }
    out
}

fn encode_gemini_part(part: &IrContentPart) -> Result<Option<Part>> {
    match part {
        IrContentPart::Text { text, .. } => {
            Ok((!text.trim().is_empty()).then(|| text_part(text.clone())))
        }
        IrContentPart::Media(media) => encode_gemini_media(media),
        IrContentPart::Unsupported { .. } => Ok(None),
    }
}

fn encode_gemini_media_resolution(detail: Option<&str>) -> Option<Value> {
    let level = match detail? {
        "low" => "MEDIA_RESOLUTION_LOW",
        "medium" => "MEDIA_RESOLUTION_MEDIUM",
        "high" => "MEDIA_RESOLUTION_HIGH",
        "ultra_high" => "MEDIA_RESOLUTION_ULTRA_HIGH",
        _ => return None,
    };
    Some(json!({ "level": level }))
}

fn encode_gemini_media(media: &IrMedia) -> Result<Option<Part>> {
    match (&media.kind, &media.source) {
        (IrMediaKind::Image { detail }, IrMediaSource::InlineBase64 { media_type, data }) => {
            Ok(Some(Part {
                inline_data: Some(InlineData {
                    mime_type: super::normalize_gemini_inline_mime(media_type).into_owned(),
                    data: data.clone(),
                }),
                media_resolution: encode_gemini_media_resolution(detail.as_deref()),
                ..Part::default()
            }))
        }
        (IrMediaKind::Image { detail }, IrMediaSource::RemoteUrl { url }) => {
            Ok(file_data_from_uri(url).map(|mut part| {
                part.media_resolution = encode_gemini_media_resolution(detail.as_deref());
                part
            }))
        }
        (IrMediaKind::Audio { .. } | IrMediaKind::Video, IrMediaSource::InlineBase64 { media_type, data }) => {
            Ok(Some(Part {
                inline_data: Some(InlineData {
                    mime_type: super::normalize_gemini_inline_mime(media_type).into_owned(),
                    data: data.clone(),
                }),
                ..Part::default()
            }))
        }
        (IrMediaKind::Audio { .. } | IrMediaKind::Video, IrMediaSource::RemoteUrl { url }) => {
            Ok(file_data_from_uri(url))
        }
        (IrMediaKind::Document { .. }, IrMediaSource::InlineBase64 { media_type, data }) => {
            if !super::is_gemini_supported_document_mime(media_type) {
                return Err(DialectError::UnexpectedShape("Gemini file input requires a supported document MIME type or an http(s)/gs URL with a known extension"));
            }
            Ok(Some(Part {
                inline_data: Some(InlineData {
                    mime_type: super::normalize_gemini_inline_mime(media_type).into_owned(),
                    data: data.clone(),
                }),
                ..Part::default()
            }))
        }
        (IrMediaKind::Document { .. }, IrMediaSource::RemoteUrl { url }) => {
            file_data_from_uri(url).map(Some).ok_or(DialectError::UnexpectedShape("Gemini file input requires a supported document MIME type or an http(s)/gs URL with a known extension"))
        }
        (IrMediaKind::Document { .. }, IrMediaSource::ProviderFileId { .. }) => {
            Err(DialectError::UnexpectedShape("Gemini file input requires inline data or a supported URI, not a foreign file id"))
        }
        (IrMediaKind::Document { .. }, IrMediaSource::Invalid { .. }) => {
            Err(DialectError::UnexpectedShape("Gemini file input requires a supported document MIME type or an http(s)/gs URL with a known extension"))
        }
        (_, IrMediaSource::ProviderFileId { .. } | IrMediaSource::Invalid { .. }) => Ok(None),
    }
}

fn encode_function_response_value(
    content: IrToolResultContent,
    is_error: bool,
    structured_error_key: bool,
) -> Result<(Value, Vec<Part>)> {
    let wrap_text = |text: String| -> Value {
        if structured_error_key {
            if is_error {
                json!({ "error": text })
            } else {
                json!({ "content": text })
            }
        } else if is_error {
            json!({ "result": format!("{TOOL_ERROR_PREFIX}{text}") })
        } else {
            json!({ "result": text })
        }
    };
    match content {
        IrToolResultContent::Text {
            text,
            empty_placeholder,
        } => {
            let text = if empty_placeholder && text.is_empty() {
                "(empty)".to_owned()
            } else {
                text
            };
            Ok((wrap_text(text), Vec::new()))
        }
        IrToolResultContent::Parts {
            parts,
            empty_placeholder,
            ..
        } => {
            let mut texts: Vec<&str> = Vec::new();
            let mut media = Vec::new();
            for part in &parts {
                match part {
                    IrContentPart::Text { text, .. } => {
                        if !text.is_empty() {
                            texts.push(text.as_str());
                        }
                    }
                    IrContentPart::Media(m) => {
                        if let Some(encoded) = encode_gemini_media(m)? {
                            media.push(encoded);
                        }
                    }
                    _ => {}
                }
            }
            let mut joined = texts.join("\n\n");
            if empty_placeholder && joined.is_empty() {
                joined = "(empty)".to_owned();
            }
            Ok((wrap_text(joined), media))
        }
        IrToolResultContent::RawJson(Value::Object(map)) if !is_error => {
            Ok((Value::Object(map), Vec::new()))
        }
        IrToolResultContent::RawJson(other) => {
            if is_error {
                let text = serde_json::to_string(&other).unwrap_or_else(|_| "(empty)".to_owned());
                Ok((wrap_text(text), Vec::new()))
            } else if structured_error_key {
                Ok((json!({ "content": other }), Vec::new()))
            } else {
                Ok((json!({ "result": other }), Vec::new()))
            }
        }
    }
}

fn resolved_tool_choice_to_config(choice: ResolvedToolChoice) -> ToolConfig {
    let config = match choice {
        ResolvedToolChoice::Auto => FunctionCallingConfig {
            mode: "AUTO".to_owned(),
            allowed_function_names: Vec::new(),
            stream_function_call_arguments: None,
            extra: Map::new(),
        },
        ResolvedToolChoice::Required => FunctionCallingConfig {
            mode: "ANY".to_owned(),
            allowed_function_names: Vec::new(),
            stream_function_call_arguments: None,
            extra: Map::new(),
        },
        ResolvedToolChoice::None => FunctionCallingConfig {
            mode: "NONE".to_owned(),
            allowed_function_names: Vec::new(),
            stream_function_call_arguments: None,
            extra: Map::new(),
        },
        ResolvedToolChoice::Function(name) => FunctionCallingConfig {
            mode: "ANY".to_owned(),
            allowed_function_names: vec![name],
            stream_function_call_arguments: None,
            extra: Map::new(),
        },
    };
    ToolConfig {
        function_calling_config: Some(config),
        include_server_side_tool_invocations: None,
    }
}

fn encode_generation_config(
    model: &str,
    thinking: Option<&IrThinkingRequest>,
    sampling: &crate::ir::IrSampling,
    output_format: Option<&IrOutputFormat>,
) -> Result<GenerationConfig> {
    let (response_mime_type, response_json_schema) = match output_format {
        Some(IrOutputFormat::JsonObject) => (Some("application/json".to_owned()), None),
        Some(IrOutputFormat::JsonSchema { schema, .. }) => {
            if !schema.is_object() {
                return Err(DialectError::UnexpectedShape(
                    "text.format.schema must be a JSON schema object",
                ));
            }
            (Some("application/json".to_owned()), Some(schema.clone()))
        }
        _ => (None, None),
    };

    let thinking_config = if let Some(thinking) = thinking {
        if koaiu_models::google::is_gemini_model(model) {
            let (effort, budget, adaptive, enabled) = match &thinking.mode {
                IrThinkingMode::Disabled => (Some("none"), None, false, false),
                IrThinkingMode::Adaptive { effort } => (effort.as_deref(), None, true, false),
                IrThinkingMode::BetweenTools { effort } => (effort.as_deref(), None, false, true),
                IrThinkingMode::EnabledDynamic => (None, None, false, true),
                IrThinkingMode::Effort(effort) => (Some(effort.as_str()), None, false, false),
                IrThinkingMode::Budget {
                    budget_tokens,
                    effort_hint,
                } => (effort_hint.as_deref(), Some(*budget_tokens), false, true),
            };
            gemini::thinking_config_from_intent(model, effort, budget, adaptive, enabled)?
        } else {
            // Non-Gemini model served over Gemini/Antigravity wire (e.g. Antigravity Claude).
            let budget = match &thinking.mode {
                IrThinkingMode::Budget { budget_tokens, .. } => {
                    if *budget_tokens <= 0 {
                        return Err(DialectError::UnexpectedShape(
                            "thinking budget_tokens must be positive for target thinkingBudget",
                        ));
                    }
                    let budget = i32::try_from(*budget_tokens).map_err(|_| {
                        DialectError::UnexpectedShape(
                            "thinking budget_tokens exceeds 32-bit signed target thinkingBudget",
                        )
                    })?;
                    Some(budget)
                }
                IrThinkingMode::Effort(effort) => {
                    crate::reasoning::effort_to_thinking_budget(effort)
                        .map(|budget| {
                            i32::try_from(budget).map_err(|_| {
                                DialectError::UnexpectedShape(
                                    "thinking budget exceeds 32-bit signed target thinkingBudget",
                                )
                            })
                        })
                        .transpose()?
                }
                IrThinkingMode::Adaptive { effort } => {
                    crate::reasoning::effort_to_thinking_budget(effort.as_deref().unwrap_or("high"))
                        .map(|budget| {
                            i32::try_from(budget).map_err(|_| {
                                DialectError::UnexpectedShape(
                                    "thinking budget exceeds 32-bit signed target thinkingBudget",
                                )
                            })
                        })
                        .transpose()?
                }
                IrThinkingMode::BetweenTools { effort } => effort
                    .as_deref()
                    .and_then(crate::reasoning::effort_to_thinking_budget)
                    .map(|budget| {
                        i32::try_from(budget).map_err(|_| {
                            DialectError::UnexpectedShape(
                                "thinking budget exceeds 32-bit signed target thinkingBudget",
                            )
                        })
                    })
                    .transpose()?,
                IrThinkingMode::Disabled | IrThinkingMode::EnabledDynamic => None,
            };
            budget.map(|budget| ThinkingConfig {
                include_thoughts: true,
                thinking_budget: Some(budget),
                thinking_level: None,
            })
        }
    } else {
        None
    };

    let mut extra = Map::from_iter([("responseModalities".to_owned(), json!(["TEXT"]))]);
    if let Some(value) = sampling.presence_penalty {
        extra.insert("presencePenalty".to_owned(), Value::from(value));
    }
    if let Some(value) = sampling.frequency_penalty {
        extra.insert("frequencyPenalty".to_owned(), Value::from(value));
    }
    Ok(GenerationConfig {
        candidate_count: sampling.candidate_count,
        max_output_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling
            .top_k
            .filter(|top_k| *top_k > 0)
            .and_then(|top_k| u32::try_from(top_k).ok()),
        thinking_config,
        response_mime_type,
        response_schema: None,
        response_json_schema,
        stop_sequences: sampling.stop_sequences.clone().unwrap_or_default(),
        extra,
    })
}

fn text_part(text: String) -> Part {
    Part {
        text: Some(text),
        ..Part::default()
    }
}

fn content(role: &str, parts: Vec<Part>) -> Content {
    Content {
        role: role.to_owned(),
        parts,
        extra: Map::new(),
    }
}

fn push_part(contents: &mut Vec<Content>, role: &'static str, part: Part) {
    if let Some(last) = contents.last_mut()
        && last.role == role
    {
        last.parts.push(part);
        return;
    }
    contents.push(content(role, vec![part]));
}

fn file_data_from_uri(uri: &str) -> Option<Part> {
    let uri = uri.trim();
    if is_gemini_files_or_youtube_uri(uri) {
        return Some(Part {
            file_data: Some(FileData {
                mime_type: mime_type_for_uri(uri).unwrap_or_default().to_owned(),
                file_uri: uri.to_owned(),
            }),
            ..Part::default()
        });
    }
    if !(uri.starts_with("https://") || uri.starts_with("http://") || uri.starts_with("gs://")) {
        return None;
    }
    Some(Part {
        file_data: Some(FileData {
            mime_type: mime_type_for_uri(uri)?.to_owned(),
            file_uri: uri.to_owned(),
        }),
        ..Part::default()
    })
}

impl crate::ir::controls::CarriesControl for gemini::Request {
    fn carries(&self, path: &'static str, control: &crate::ir::controls::Control) -> bool {
        use crate::ir::controls::Control;
        let _ = path;
        let Some(config) = &self.generation_config else {
            return false;
        };
        match control {
            Control::Temperature => config.temperature.is_some(),
            Control::TopP => config.top_p.is_some(),
            Control::TopK => config.top_k.is_some(),
            Control::PresencePenalty => config.extra.contains_key("presencePenalty"),
            Control::FrequencyPenalty => config.extra.contains_key("frequencyPenalty"),
            // Gemini models get an explicit setting. Others default to off.
            Control::Reasoning { off } => *off || config.thinking_config.is_some(),
            Control::OutputFormat => config.response_mime_type.is_some(),
            Control::ServiceTier
            | Control::Metadata { .. }
            | Control::Verbosity
            | Control::Logprobs
            | Control::TopLogprobs
            | Control::Store(_)
            | Control::MaxToolCalls
            | Control::Field
            | Control::Unrecognized(_) => false,
        }
    }
}
