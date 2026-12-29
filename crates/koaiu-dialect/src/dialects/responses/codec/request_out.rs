//! Neutral IR → OpenAI Responses request encoder.

use serde_json::{Map, Value, json};

use crate::{
    Dialect, DialectError, Result,
    diagnostics::ConversionCode,
    dialects::responses::{self, Input, Item, KnownItem, MessageContent, Reasoning},
    ir::{
        IrCallSignature, IrContentPart, IrCustomToolFormat, IrInputItem, IrMedia, IrMediaKind,
        IrMediaSource, IrOutputFormat, IrReasoningReplay, IrRequest, IrRole, IrThinkingMode,
        IrThinkingRequest, IrTool, IrToolArguments, IrToolCallKind, IrToolChoice, IrToolKind,
        IrToolResultContent, IrToolSelector, RequestOptions, TOOL_ERROR_PREFIX,
        sanitize_chat_tool_id, tool_history::ToolHistory,
    },
};
/// Reserve valid IDs before aliasing so even a later explicit call cannot
/// collide with a shortened ID. Only the paired identity fields change.
fn shorten_chat_history_ids(items: &mut [IrInputItem]) {
    use std::collections::{HashMap, HashSet};

    let too_long = |id: &str| id.len() > 64 && id.chars().count() > 64;
    let calls = items.iter().filter_map(|item| match item {
        IrInputItem::ToolCall(call) => Some(call.call_id.as_str()),
        _ => None,
    });
    if !calls.clone().any(too_long) {
        return;
    }
    let mut used: HashSet<_> = calls
        .filter(|id| !too_long(id))
        .map(str::to_owned)
        .collect();
    let mut aliases = HashMap::new();
    for item in items {
        let id = match item {
            IrInputItem::ToolCall(call) => &mut call.call_id,
            IrInputItem::ToolResult(result) => &mut result.call_id,
            _ => continue,
        };
        if too_long(id) {
            let alias = aliases.entry(std::mem::take(id)).or_insert_with_key(|raw| {
                // The Chat sanitizer leaves room for a numeric suffix within 64 characters.
                let base = sanitize_chat_tool_id(raw);
                let mut candidate = base.clone();
                let mut suffix = 0_usize;
                while !used.insert(candidate.clone()) {
                    suffix += 1;
                    candidate = format!("{base}_{suffix}");
                }
                candidate
            });
            id.clone_from(alias);
        }
    }
}

pub(crate) fn encode_request(
    mut ir: IrRequest,
    options: &RequestOptions,
    history: &mut ToolHistory,
) -> Result<responses::Request> {
    if ir.source == Dialect::OpenAiChatCompletions {
        shorten_chat_history_ids(&mut ir.items);
    }
    let mut search = ir.encode_search(Dialect::OpenAiResponses)?;

    let mut input_items = Vec::new();
    if !ir.system.is_empty() {
        let parts: Vec<Value> = ir
            .system
            .into_iter()
            .map(|block| {
                let mut part = json!({ "type": "input_text", "text": block.text });
                if let Some(control) = block.cache_control {
                    part["cache_control"] = control;
                }
                part
            })
            .collect();
        if !parts.is_empty() {
            input_items.push(Item::Known(KnownItem::Message {
                role: "developer".to_owned(),
                content: MessageContent::Parts(parts),
                extra: Map::new(),
            }));
        }
    }

    let hoist_anthropic_tool_media = ir.source == Dialect::AnthropicMessages;
    let mut pending_tool_media: Vec<Value> = Vec::new();
    for item in ir.items {
        if !matches!(item, IrInputItem::ToolResult(_)) && !pending_tool_media.is_empty() {
            if let IrInputItem::Message {
                role: IrRole::User,
                parts,
                preserve_empty_text,
                was_plain_text,
                source_path,
            } = item
            {
                let mut msg_parts = encode_message_parts(parts, false, history);
                msg_parts.append(&mut pending_tool_media);
                if !msg_parts.is_empty() {
                    input_items.push(Item::Known(KnownItem::Message {
                        role: "user".to_owned(),
                        content: MessageContent::Parts(msg_parts),
                        extra: Map::new(),
                    }));
                }
                let _ = (preserve_empty_text, was_plain_text, source_path);
                continue;
            } else {
                input_items.push(Item::Known(KnownItem::Message {
                    role: "user".to_owned(),
                    content: MessageContent::Parts(std::mem::take(&mut pending_tool_media)),
                    extra: Map::new(),
                }));
            }
        }

        match item {
            IrInputItem::Message {
                role,
                parts,
                preserve_empty_text,
                was_plain_text,
                ..
            } => {
                let role_str = match role {
                    IrRole::Tool => continue,
                    IrRole::User | IrRole::Other => "user",
                    IrRole::Assistant => "assistant",
                    IrRole::System => "system",
                    IrRole::Developer => "developer",
                };
                if ir.source == Dialect::AnthropicMessages && role == IrRole::Assistant {
                    let mut text_parts: Vec<String> = parts
                        .into_iter()
                        .filter_map(|p| match p {
                            IrContentPart::Text { text, .. } if !text.is_empty() => Some(text),
                            _ => None,
                        })
                        .collect();
                    let text = if text_parts.len() == 1 {
                        text_parts.pop().unwrap_or_default()
                    } else {
                        text_parts.join("\n\n")
                    };
                    if !text.is_empty() {
                        input_items.push(Item::Known(KnownItem::Message {
                            role: "assistant".to_owned(),
                            content: MessageContent::Parts(vec![json!({
                                "type": "output_text",
                                "text": text,
                            })]),
                            extra: Map::new(),
                        }));
                    }
                    continue;
                }
                let has_cache_control = preserve_empty_text
                    || parts.iter().any(|part| match part {
                        IrContentPart::Text { cache_control, .. } => cache_control.is_some(),
                        IrContentPart::Media(media) => media.cache_control.is_some(),
                        _ => false,
                    });
                let has_media = parts
                    .iter()
                    .any(|part| matches!(part, IrContentPart::Media(_)));
                if was_plain_text && !has_cache_control && !has_media {
                    let text: String = parts
                        .into_iter()
                        .filter_map(|part| match part {
                            IrContentPart::Text { text, .. } => Some(text),
                            _ => None,
                        })
                        .collect();
                    if !(role == IrRole::Assistant && text.is_empty())
                        && !(role == IrRole::User
                            && text.is_empty()
                            && ir.source == Dialect::OpenAiChatCompletions)
                    {
                        input_items.push(Item::Known(KnownItem::Message {
                            role: role_str.to_owned(),
                            content: MessageContent::Text(text),
                            extra: Map::new(),
                        }));
                    }
                } else {
                    let is_assistant = role == IrRole::Assistant;
                    let encoded_parts = encode_message_parts(parts, is_assistant, history);
                    if !encoded_parts.is_empty() {
                        input_items.push(Item::Known(KnownItem::Message {
                            role: role_str.to_owned(),
                            content: MessageContent::Parts(encoded_parts),
                            extra: Map::new(),
                        }));
                    }
                }
            }
            IrInputItem::Reasoning(reasoning) => {
                let summary = reasoning
                    .summary
                    .filter(|text| !text.trim().is_empty())
                    .map(|text| json!([{ "type": "summary_text", "text": text }]));
                let mut encrypted_content = None;
                let mut extra = Map::new();
                match reasoning.replay {
                    Some(IrReasoningReplay::GeminiSignature(sig)) => {
                        encrypted_content = Some(crate::reasoning::encode_gemini_signature(&sig));
                    }
                    Some(IrReasoningReplay::ChatDetails(details)) => {
                        extra.insert("reasoning_details".to_owned(), details);
                    }
                    Some(IrReasoningReplay::ResponsesEncrypted(raw)) => {
                        encrypted_content = Some(raw);
                    }
                    Some(IrReasoningReplay::AnthropicSignature(_)) | None => {}
                }
                if summary.is_some() || encrypted_content.is_some() || !extra.is_empty() {
                    input_items.push(Item::Known(KnownItem::Reasoning {
                        summary,
                        encrypted_content,
                        extra,
                    }));
                }
            }
            IrInputItem::ToolCall(call) => {
                let arguments = match call.arguments {
                    IrToolArguments::JsonString(s) => s,
                    IrToolArguments::JsonValue(v) => {
                        serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_owned())
                    }
                    IrToolArguments::RawText(text) => {
                        serde_json::to_string(&json!({"input": text}))
                            .unwrap_or_else(|_| "{}".to_owned())
                    }
                };
                let mut extra = Map::new();
                if let Some(IrCallSignature::Gemini(sig)) = call.thought_signature {
                    extra.insert(
                        "thought_signature".to_owned(),
                        Value::String(crate::reasoning::encode_gemini_signature(&sig)),
                    );
                }
                if let Some(control) = call.cache_control {
                    extra.insert("cache_control".to_owned(), control);
                }
                input_items.push(Item::Known(KnownItem::FunctionCall {
                    call_id: call.call_id,
                    name: call.name,
                    arguments,
                    extra,
                }));
            }
            IrInputItem::ToolResult(result) => {
                let output = match result.content {
                    IrToolResultContent::Text {
                        text,
                        empty_placeholder,
                    } => {
                        let text = if empty_placeholder && text.is_empty() {
                            "(empty)".to_owned()
                        } else {
                            text
                        };
                        let text = if result.is_error {
                            format!("{TOOL_ERROR_PREFIX}{text}")
                        } else {
                            text
                        };
                        Value::String(text)
                    }
                    IrToolResultContent::Parts {
                        parts,
                        empty_placeholder,
                        ..
                    } => {
                        let mut text_parts: Vec<String> = Vec::new();
                        let mut media_parts = Vec::new();
                        for part in parts {
                            match part {
                                IrContentPart::Text { text, .. } => {
                                    if !text.is_empty() {
                                        text_parts.push(text);
                                    }
                                }
                                IrContentPart::Media(media) => {
                                    let encoded = encode_responses_media(media);
                                    media_parts.extend(history.if_supported(encoded));
                                }
                                IrContentPart::Unsupported { .. } => {
                                    history.unsupported_content += 1;
                                }
                            }
                        }
                        let mut joined = if text_parts.len() == 1 {
                            text_parts.pop().unwrap_or_default()
                        } else {
                            text_parts.join("\n\n")
                        };
                        if empty_placeholder && joined.is_empty() {
                            joined = "(empty)".to_owned();
                        }
                        if result.is_error {
                            joined = format!("{TOOL_ERROR_PREFIX}{joined}");
                        }
                        if hoist_anthropic_tool_media || media_parts.is_empty() {
                            pending_tool_media.extend(media_parts);
                            Value::String(joined)
                        } else {
                            let mut out_parts = Vec::with_capacity(media_parts.len() + 1);
                            if !joined.is_empty() {
                                out_parts.push(json!({"type": "input_text", "text": joined}));
                            }
                            out_parts.extend(media_parts);
                            Value::Array(out_parts)
                        }
                    }
                    IrToolResultContent::RawJson(value) => {
                        let is_typed_parts_array = value.as_array().is_some_and(|items| {
                            items.iter().all(|item| {
                                matches!(
                                    item.get("type").and_then(Value::as_str),
                                    Some("input_text" | "input_image" | "input_file")
                                )
                            })
                        });
                        if result.is_error {
                            let text = value.as_str().map(str::to_owned).unwrap_or_else(|| {
                                serde_json::to_string(&value)
                                    .unwrap_or_else(|_| "(empty)".to_owned())
                            });
                            Value::String(format!("{TOOL_ERROR_PREFIX}{text}"))
                        } else if value.is_string() || is_typed_parts_array {
                            value
                        } else {
                            Value::String(
                                serde_json::to_string(&value)
                                    .unwrap_or_else(|_| "(empty)".to_owned()),
                            )
                        }
                    }
                };
                input_items.push(Item::Known(KnownItem::FunctionCallOutput {
                    call_id: result.call_id,
                    output,
                    extra: Map::new(),
                }));
            }
            IrInputItem::NativeHistory { .. } => history.unsupported_content += 1,
        }
    }
    if !pending_tool_media.is_empty() {
        input_items.push(Item::Known(KnownItem::Message {
            role: "user".to_owned(),
            content: MessageContent::Parts(pending_tool_media),
            extra: Map::new(),
        }));
    }
    history.check_rest(input_items.is_empty(), ir.source, Dialect::OpenAiResponses)?;

    let reasoning = ir.thinking.and_then(thinking_to_responses);

    let tool_choice = if let Some(search) = &mut search {
        search.choice.take()
    } else {
        encode_tool_choice(ir.tool_choice, ir.source, &ir.tools)?
    };

    let tools = ir
        .tools
        .into_iter()
        .map(|tool| encode_responses_tool(tool, ir.source, search.as_ref().map(|s| &s.tool)))
        .collect::<Result<Vec<_>>>()?;

    let mut extra = if ir.source == Dialect::OpenAiChatCompletions {
        let mut extra = ir.openai_controls.passthrough_extra;
        for key in [
            "model",
            "tools",
            "tool_choice",
            "stream",
            "temperature",
            "top_p",
            "messages",
            "functions",
            "function_call",
            "response_format",
            "max_tokens",
            "max_completion_tokens",
            "stream_options",
            "stop",
            "background",
            "conversation",
            "include",
            "input",
            "instructions",
            "max_output_tokens",
            "max_tool_calls",
            "previous_response_id",
            "prompt",
            "reasoning",
            "store",
            "text",
            "truncation",
            "context_management",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "n",
            "logprobs",
            "logit_bias",
            "top_k",
            "audio",
            "dimensions",
            "modalities",
            "prediction",
            "web_search_options",
            "verbosity",
            "top_logprobs",
            "user",
            "prompt_cache_key",
            "prompt_cache_retention",
            "service_tier",
            "parallel_tool_calls",
            "metadata",
            "reasoning_effort",
        ] {
            extra.remove(key);
        }
        extra
    } else {
        Map::new()
    };
    if let Some(tier) = ir.sampling.service_tier.filter(|t| !t.trim().is_empty()) {
        let mapped = if ir.source == Dialect::AnthropicMessages && tier == "standard_only" {
            "default".to_owned()
        } else {
            tier
        };
        extra.insert("service_tier".to_owned(), Value::String(mapped));
    }
    if let Some(parallel) = ir.sampling.parallel_tool_calls {
        extra.insert("parallel_tool_calls".to_owned(), Value::Bool(parallel));
    }
    if let Some(contract) = search {
        extra.insert("max_tool_calls".to_owned(), Value::from(contract.max_calls));
    }
    if let Some(user) = ir.openai_controls.user {
        extra.insert("user".to_owned(), Value::String(user));
    }
    if let Some(key) = ir.openai_controls.prompt_cache_key {
        extra.insert("prompt_cache_key".to_owned(), Value::String(key));
    }
    if let Some(retention) = ir.openai_controls.prompt_cache_retention {
        extra.insert(
            "prompt_cache_retention".to_owned(),
            Value::String(retention),
        );
    }
    let facts = &options.model_facts;
    let always_reasoning_gpt6 = koaiu_models::openai::gpt6_profile(facts.rules(&ir.model))
        .is_some_and(|profile| !profile.supports_none_effort);
    let takes_sampling = facts.sampling_controls == Some(true) || !always_reasoning_gpt6;
    if ir.openai_controls.include_output_logprobs && !always_reasoning_gpt6 {
        if let Some(top_logprobs) = ir.openai_controls.top_logprobs.filter(|n| *n > 0) {
            extra.insert("top_logprobs".to_owned(), Value::from(top_logprobs));
        }
        extra.insert(
            "include".to_owned(),
            json!(["message.output_text.logprobs"]),
        );
    }
    if let Some(format) = ir.output_format.and_then(encode_output_format) {
        let text = extra
            .entry("text".to_owned())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(text) = text.as_object_mut() {
            text.insert("format".to_owned(), format);
        }
    }
    if let Some(verbosity) = ir.openai_controls.verbosity {
        let text = extra
            .entry("text".to_owned())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(text) = text.as_object_mut() {
            text.insert("verbosity".to_owned(), Value::String(verbosity));
        }
    }

    Ok(responses::Request {
        model: ir.model,
        input: Input::Items(input_items),
        instructions: None,
        max_output_tokens: ir.sampling.max_tokens,
        reasoning,
        tools,
        tool_choice,
        stream: ir.stream,
        temperature: takes_sampling.then_some(ir.sampling.temperature).flatten(),
        top_p: takes_sampling.then_some(ir.sampling.top_p).flatten(),
        store: ir.openai_controls.disable_storage.then_some(false),
        previous_response_id: None,
        metadata: ir.metadata.and_then(responses::normalize_metadata),
        extra,
    })
}

fn thinking_to_responses(thinking: IrThinkingRequest) -> Option<Reasoning> {
    let effort = match thinking.mode {
        IrThinkingMode::Disabled | IrThinkingMode::EnabledDynamic => return None,
        IrThinkingMode::Effort(effort) => effort,
        IrThinkingMode::Adaptive { effort } => effort.unwrap_or_else(|| "high".to_owned()),
        IrThinkingMode::BetweenTools { effort } => effort?,
        IrThinkingMode::Budget {
            budget_tokens,
            effort_hint,
        } => {
            if let Some(effort) = effort_hint.filter(|e| !e.is_empty()) {
                effort
            } else {
                let budget = u64::try_from(budget_tokens).ok()?;
                crate::reasoning::budget_to_effort(budget).to_owned()
            }
        }
    };
    let summary = thinking
        .display
        .and_then(|d| match d.as_str() {
            "auto" | "concise" | "detailed" => Some(Value::String(d)),
            "summarized" => Some(Value::String("auto".to_owned())),
            _ => None,
        })
        .or_else(|| {
            thinking
                .summary_requested
                .then(|| Value::String("auto".to_owned()))
        });
    Some(Reasoning {
        effort: Some(effort),
        summary,
        encrypted_content: None,
        extra: Map::new(),
    })
}

fn encode_responses_tool(
    tool: IrTool,
    source: Dialect,
    search_tool: Option<&Value>,
) -> Result<Value> {
    match tool.kind {
        IrToolKind::WebSearch { .. } => search_tool.cloned().ok_or(DialectError::UnexpectedShape(
            "search declaration has no validated Responses execution contract",
        )),
        IrToolKind::Function {
            name,
            description,
            parameters,
            strict,
            ..
        } => {
            let mut out = Map::new();
            out.insert("type".to_owned(), Value::String("function".to_owned()));
            out.insert("name".to_owned(), Value::String(name));
            if let Some(description) = description {
                out.insert("description".to_owned(), Value::String(description));
            }
            if source == Dialect::AnthropicMessages {
                out.insert(
                    "parameters".to_owned(),
                    normalize_anthropic_tool_parameters(parameters.unwrap_or(Value::Null)),
                );
                out.insert("strict".to_owned(), Value::Bool(strict.unwrap_or(false)));
            } else {
                if let Some(parameters) = parameters {
                    out.insert("parameters".to_owned(), parameters);
                }
                // Responses may strictify an omitted flag, whereas Chat defaults
                // to best-effort function parameters.
                if let Some(strict) =
                    strict.or((source == Dialect::OpenAiChatCompletions).then_some(false))
                {
                    out.insert("strict".to_owned(), Value::Bool(strict));
                }
                if let Some(control) = tool.cache_control {
                    out.insert("cache_control".to_owned(), control);
                }
            }
            Ok(Value::Object(out))
        }
        IrToolKind::Custom {
            name,
            description,
            format,
            strict,
        } => {
            let mut out = Map::new();
            out.insert("type".to_owned(), Value::String("custom".to_owned()));
            out.insert("name".to_owned(), Value::String(name));
            if let Some(description) = description {
                out.insert("description".to_owned(), Value::String(description));
            }
            match format {
                IrCustomToolFormat::Text => {
                    out.insert("format".to_owned(), json!({ "type": "text" }));
                }
                IrCustomToolFormat::Grammar { syntax, definition } => {
                    out.insert(
                        "format".to_owned(),
                        json!({
                            "type": "grammar",
                            "syntax": syntax,
                            "definition": definition,
                        }),
                    );
                }
                IrCustomToolFormat::None | IrCustomToolFormat::Unsupported => {}
            }
            if let Some(strict) = strict {
                out.insert("strict".to_owned(), Value::Bool(strict));
            }
            Ok(Value::Object(out))
        }
        _ => Err(DialectError::UnexpectedShape(
            "unsupported tool kind for Responses encoding",
        )),
    }
}

fn normalize_anthropic_tool_parameters(schema: Value) -> Value {
    match schema {
        Value::Null => json!({ "type": "object", "properties": {} }),
        Value::Object(mut object) => {
            if object.get("type").and_then(Value::as_str) == Some("object") {
                object
                    .entry("properties".to_owned())
                    .or_insert_with(|| json!({}));
            }
            Value::Object(object)
        }
        other => other,
    }
}

fn encode_tool_selector(selector: IrToolSelector) -> Value {
    match selector.kind {
        IrToolCallKind::Function => {
            let mut obj = Map::new();
            obj.insert("type".to_owned(), Value::String("function".to_owned()));
            obj.insert("name".to_owned(), Value::String(selector.name));
            if let Some(ns) = selector.namespace {
                obj.insert("namespace".to_owned(), Value::String(ns));
            }
            Value::Object(obj)
        }
        IrToolCallKind::Custom => json!({ "type": "custom", "name": selector.name }),
        IrToolCallKind::ToolSearch => json!({ "type": "tool_search" }),
    }
}

fn selector_matches_declared_tools(selector: &IrToolSelector, tools: &[IrTool]) -> bool {
    tools.iter().any(|tool| match (&selector.kind, &tool.kind) {
        (
            IrToolCallKind::Function,
            IrToolKind::Function {
                name, namespace, ..
            },
        ) => name.trim() == selector.name && namespace == &selector.namespace,
        (IrToolCallKind::Custom, IrToolKind::Custom { name, .. }) => name.trim() == selector.name,
        (IrToolCallKind::ToolSearch, IrToolKind::ToolSearch { .. }) => true,
        _ => false,
    })
}

fn encode_tool_choice(
    choice: Option<IrToolChoice>,
    from: Dialect,
    tools: &[IrTool],
) -> Result<Option<Value>> {
    let Some(choice) = choice else {
        return Ok(None);
    };
    let rejected = |path: &str| {
        crate::diagnostics::ConversionDiagnostic::rejected(
            from,
            Dialect::OpenAiResponses,
            path,
            ConversionCode::UnsupportedToolSelection,
        )
        .into()
    };
    match choice {
        IrToolChoice::Auto => Ok(Some(json!("auto"))),
        IrToolChoice::None => Ok(Some(json!("none"))),
        IrToolChoice::Required => Ok(Some(json!("required"))),
        IrToolChoice::Specific(selector) => Ok(Some(encode_tool_selector(selector))),
        IrToolChoice::WebSearch => Ok(Some(json!({ "type": "web_search" }))),
        IrToolChoice::AllowedTools { mode, selectors } => {
            for selector in &selectors {
                if !selector_matches_declared_tools(selector, tools) {
                    return Err(rejected(&selector.source_path));
                }
            }
            if mode == crate::ir::IrAllowedToolsMode::Required && selectors.is_empty() {
                return Err(rejected("tool_choice"));
            }
            let mode_str = match mode {
                crate::ir::IrAllowedToolsMode::Auto => "auto",
                crate::ir::IrAllowedToolsMode::Required => "required",
            };
            let encoded: Vec<Value> = selectors.into_iter().map(encode_tool_selector).collect();
            Ok(Some(json!({
                "type": "allowed_tools",
                "mode": mode_str,
                "tools": encoded,
            })))
        }
        IrToolChoice::Invalid { source_path } => Err(rejected(&source_path)),
    }
}

fn encode_output_format(format: IrOutputFormat) -> Option<Value> {
    match format {
        IrOutputFormat::Text => Some(json!({ "type": "text" })),
        IrOutputFormat::JsonObject => Some(json!({ "type": "json_object" })),
        IrOutputFormat::JsonSchema {
            name,
            schema,
            strict,
            mut extra,
        } => {
            extra.insert("type".to_owned(), Value::String("json_schema".to_owned()));
            if let Some(name) = name {
                extra.insert("name".to_owned(), Value::String(name));
            }
            extra.insert("schema".to_owned(), schema);
            if let Some(strict) = strict {
                extra.insert("strict".to_owned(), Value::Bool(strict));
            }
            Some(Value::Object(extra))
        }
        IrOutputFormat::Invalid { .. } => None,
    }
}

fn encode_message_parts(
    parts: Vec<IrContentPart>,
    is_assistant: bool,
    history: &mut ToolHistory,
) -> Vec<Value> {
    let text_type = if is_assistant {
        "output_text"
    } else {
        "input_text"
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        match part {
            IrContentPart::Text {
                text,
                cache_control,
                ..
            } => {
                let mut block = Map::with_capacity(if cache_control.is_some() { 3 } else { 2 });
                block.insert("type".to_owned(), Value::String(text_type.to_owned()));
                block.insert("text".to_owned(), Value::String(text));
                if let Some(control) = cache_control {
                    block.insert("cache_control".to_owned(), control);
                }
                out.push(Value::Object(block));
            }
            IrContentPart::Media(media) => {
                out.extend(history.if_supported(encode_responses_media(media)));
            }
            IrContentPart::Unsupported { .. } => history.unsupported_content += 1,
        }
    }
    out
}

fn encode_responses_media(media: IrMedia) -> Option<Value> {
    let mut block = match (media.kind, media.source) {
        (IrMediaKind::Image { detail }, IrMediaSource::InlineBase64 { media_type, data }) => {
            let mut obj = Map::with_capacity(3);
            obj.insert("type".to_owned(), Value::String("input_image".to_owned()));
            obj.insert(
                "image_url".to_owned(),
                Value::String(format!("data:{media_type};base64,{data}")),
            );
            if let Some(detail) = detail {
                obj.insert("detail".to_owned(), Value::String(detail));
            }
            Value::Object(obj)
        }
        (IrMediaKind::Image { detail }, IrMediaSource::RemoteUrl { url }) => {
            let mut obj = Map::with_capacity(3);
            obj.insert("type".to_owned(), Value::String("input_image".to_owned()));
            obj.insert("image_url".to_owned(), Value::String(url));
            if let Some(detail) = detail {
                obj.insert("detail".to_owned(), Value::String(detail));
            }
            Value::Object(obj)
        }
        (IrMediaKind::Image { detail }, IrMediaSource::ProviderFileId { file_id }) => {
            let mut obj = Map::with_capacity(3);
            obj.insert("type".to_owned(), Value::String("input_image".to_owned()));
            obj.insert("file_id".to_owned(), Value::String(file_id));
            if let Some(detail) = detail {
                obj.insert("detail".to_owned(), Value::String(detail));
            }
            Value::Object(obj)
        }
        (IrMediaKind::Document { filename }, IrMediaSource::InlineBase64 { media_type, data }) => {
            let mut obj = Map::with_capacity(3);
            obj.insert("type".to_owned(), Value::String("input_file".to_owned()));
            if let Some(name) = filename {
                obj.insert("filename".to_owned(), Value::String(name));
            }
            obj.insert(
                "file_data".to_owned(),
                Value::String(format!("data:{media_type};base64,{data}")),
            );
            Value::Object(obj)
        }
        (IrMediaKind::Document { filename }, IrMediaSource::RemoteUrl { url }) => {
            let mut obj = Map::with_capacity(3);
            obj.insert("type".to_owned(), Value::String("input_file".to_owned()));
            if let Some(name) = filename {
                obj.insert("filename".to_owned(), Value::String(name));
            }
            obj.insert("file_url".to_owned(), Value::String(url));
            Value::Object(obj)
        }
        (IrMediaKind::Document { filename }, IrMediaSource::ProviderFileId { file_id }) => {
            let mut obj = Map::with_capacity(3);
            obj.insert("type".to_owned(), Value::String("input_file".to_owned()));
            if let Some(name) = filename {
                obj.insert("filename".to_owned(), Value::String(name));
            }
            obj.insert("file_id".to_owned(), Value::String(file_id));
            Value::Object(obj)
        }
        (IrMediaKind::Document { .. }, IrMediaSource::Invalid { raw: Some(mut obj) }) => {
            obj.insert("type".to_owned(), Value::String("input_file".to_owned()));
            Value::Object(obj)
        }
        (IrMediaKind::Audio { .. } | IrMediaKind::Video, _)
        | (_, IrMediaSource::Invalid { .. }) => return None,
    };
    if let Some(control) = media.cache_control {
        block["cache_control"] = control;
    }
    Some(block)
}

impl crate::ir::controls::CarriesControl for responses::Request {
    fn carries(&self, path: &'static str, control: &crate::ir::controls::Control) -> bool {
        use crate::ir::controls::{Control, carries_metadata, field_name};
        let extra = |name: &str| self.extra.contains_key(name);
        let text = |name: &str| {
            self.extra
                .get("text")
                .is_some_and(|text| text.get(name).is_some())
        };
        match control {
            Control::Temperature => self.temperature.is_some(),
            Control::TopP => self.top_p.is_some(),
            Control::TopK => extra("top_k"),
            Control::PresencePenalty => extra("presence_penalty"),
            Control::FrequencyPenalty => extra("frequency_penalty"),
            // An omitted effort leaves the model's default reasoning on.
            Control::Reasoning { .. } => self.reasoning.is_some(),
            Control::OutputFormat => text("format"),
            Control::ServiceTier => extra("service_tier"),
            Control::Metadata { entries } => carries_metadata(self.metadata.as_ref(), *entries),
            Control::Verbosity => text("verbosity"),
            Control::Logprobs => extra("include"),
            Control::TopLogprobs => extra("top_logprobs"),
            Control::Store(store) => self.store == Some(*store),
            Control::MaxToolCalls => extra("max_tool_calls"),
            Control::Field => extra(field_name(path)),
            Control::Unrecognized(name) => extra(name),
        }
    }
}
