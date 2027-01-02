//! Neutral IR → Anthropic Messages request encoder.

use serde_json::{Map, Value, json};

use crate::{
    Dialect, DialectError, Result,
    dialects::anthropic::{self, ContentBlock, KnownBlock, System},
    ir::{
        ARGUMENT_WRAPPER_PROPERTY, IrContentPart, IrInputItem, IrMedia, IrMediaKind, IrMediaSource,
        IrOutputFormat, IrReasoningReplay, IrRequest, IrRole, IrSystemBlock, IrThinkingMode,
        IrThinkingRequest, IrToolResultContent, RequestOptions, ReturnContext,
        flatten_namespace_tool_name, sanitize_anthropic_tool_id,
        tool_catalog::{LoweredToolKind, ResolvedToolChoice, ToolCatalog},
        tool_history::{ToolCalls, ToolHistory},
    },
    web_search::CLIENT_SEARCH_ALIAS,
};
/// Anthropic's required `max_tokens` when the source request omits a cap.
const DEFAULT_MAX_TOKENS: u32 = 8192;
pub(crate) fn encode_request(
    ir: IrRequest,
    options: &RequestOptions,
    return_context: &mut ReturnContext,
    history: &mut ToolHistory,
) -> Result<anthropic::Request> {
    let mut search = ir.encode_search(Dialect::AnthropicMessages)?;

    // Step 1: Lower full materialized catalog (populating `responses_client_tools`
    // for Responses sources and `anthropic_wrapped_tools` for root-union schemas).
    let catalog = ToolCatalog::lower(&ir, true, return_context)?;
    // A Responses function and hosted search have different types, but Messages
    // requires distinct names. Only the client tool gets a reversible alias.
    let responses_search = ir.source == Dialect::OpenAiResponses && search.is_some();
    let alias_search =
        responses_search && catalog.tools.iter().any(|t| t.flat_name == "web_search");
    if responses_search && matches!(&ir.tool_choice, Some(crate::ir::IrToolChoice::Specific(_))) {
        catalog.resolve_choice(
            ir.tool_choice.as_ref(),
            ir.source,
            Dialect::AnthropicMessages,
        )?;
    }
    if alias_search {
        if catalog
            .tools
            .iter()
            .any(|t| t.flat_name == CLIENT_SEARCH_ALIAS)
        {
            return Err(DialectError::ToolSchema(
                "client search alias conflicts with a declared tool",
            ));
        }
        return_context.alias_responses_tool("web_search", CLIENT_SEARCH_ALIAS)?;
    }
    let mut anthropic_tools = Vec::with_capacity(catalog.tools.len());
    for tool in &catalog.tools {
        match &tool.kind {
            LoweredToolKind::WebSearch => {
                let Some(encoded) = search.as_mut().map(|s| s.tool.take()) else {
                    return Err(DialectError::UnexpectedShape(
                        "search declaration has no validated Anthropic execution contract",
                    ));
                };
                anthropic_tools.push((None, encoded));
            }
            LoweredToolKind::Function => {
                let mut out = Map::new();
                if let Some(control) = &tool.cache_control {
                    out.insert("cache_control".to_owned(), control.clone());
                }
                let name = if alias_search && tool.flat_name == "web_search" {
                    CLIENT_SEARCH_ALIAS.to_owned()
                } else {
                    tool.flat_name.clone()
                };
                out.insert("name".to_owned(), Value::String(name.clone()));
                if let Some(description) = &tool.description {
                    out.insert("description".to_owned(), Value::String(description.clone()));
                }
                if let Some(strict) = tool.strict {
                    out.insert("strict".to_owned(), Value::Bool(strict));
                }
                let schema = tool
                    .parameters
                    .clone()
                    .unwrap_or_else(|| json!({"type":"object","properties":{}}));
                let (schema, wrapped) =
                    normalize_anthropic_input_schema(schema, options.permissive_tool_schema)?;
                if wrapped {
                    return_context.wrap_function(name.clone());
                }
                out.insert("input_schema".to_owned(), schema);
                anthropic_tools.push((Some(name), Value::Object(out)));
            }
        }
    }

    // Step 2: Convert system + history using the full `return_context` (wrapping
    // historical arguments for root-union tools before any AllowedTools pruning).
    let mut system: Option<System> = None;
    for block in ir.system {
        push_system_block(&mut system, block)?;
    }

    let mut messages = encode_items_to_messages(ir.items, &mut system, history)?;
    history.check_rest(messages.is_empty(), ir.source, Dialect::AnthropicMessages)?;

    for message in &mut messages {
        if let anthropic::Content::Blocks(blocks) = &mut message.content {
            for block in blocks {
                if let ContentBlock::Known(KnownBlock::ToolUse { name, input, .. }) = block {
                    if alias_search {
                        if name == CLIENT_SEARCH_ALIAS {
                            return Err(DialectError::ToolSchema(
                                "client search alias conflicts with a historical tool call",
                            ));
                        }
                        if name == "web_search" {
                            *name = CLIENT_SEARCH_ALIAS.to_owned();
                        }
                    }
                    return_context.wrap_arguments(name, input)?;
                }
            }
        }
    }

    // Step 3: Resolve `tool_choice` and prune outbound `tools` by `AllowedTools`.
    let (allowed_filter, resolved_choice) = if search.is_some() {
        (None, None)
    } else {
        catalog.resolve_choice(
            ir.tool_choice.as_ref(),
            ir.source,
            Dialect::AnthropicMessages,
        )?
    };
    let tools: Vec<Value> = if let Some(allowed) = allowed_filter {
        anthropic_tools
            .into_iter()
            .filter_map(|(name, value)| {
                name.as_deref()
                    .is_some_and(|n| allowed.contains(n))
                    .then_some(value)
            })
            .collect()
    } else {
        anthropic_tools
            .into_iter()
            .map(|(_, value)| value)
            .collect()
    };

    let tool_choice = if let Some(search) = &mut search {
        search.choice.take()
    } else {
        resolved_choice.map(|choice| match choice {
            ResolvedToolChoice::Auto => json!({ "type": "auto" }),
            ResolvedToolChoice::None => json!({ "type": "none" }),
            ResolvedToolChoice::Required => json!({ "type": "any" }),
            ResolvedToolChoice::Function(name) => json!({ "type": "tool", "name": name }),
        })
    };

    let tool_choice_forces_tool = tool_choice
        .as_ref()
        .and_then(|choice| choice.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| matches!(kind, "any" | "tool"));

    let facts = &options.model_facts;
    let rules_model = facts.rules(&ir.model);
    let claude_profile = koaiu_models::anthropic::profile(rules_model);
    let adaptive_survives_forced_tool =
        claude_profile.is_some_and(|profile| profile.adaptive_thinking_survives_forced_tool_choice);
    let rejects_sampling_controls = facts.sampling_controls != Some(true)
        && claude_profile.is_some_and(|profile| {
            profile.sampling == koaiu_models::anthropic::ClaudeSamplingContract::NoSamplingControls
        });

    let mut extra = Map::new();
    let mut thinking =
        encode_model_thinking(ir.source, rules_model, ir.thinking.as_ref(), &mut extra)?;
    if tool_choice_forces_tool
        && thinking
            .as_ref()
            .and_then(|value| value.get("type"))
            .and_then(Value::as_str)
            .is_some_and(|kind| {
                kind == "enabled" || (kind == "adaptive" && !adaptive_survives_forced_tool)
            })
    {
        thinking = None;
    }

    let (thinking, max_tokens) = fit_thinking_to_cap(thinking, ir.sampling.max_tokens);
    let thinking_active = thinking
        .as_ref()
        .and_then(|value| value.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| matches!(kind, "enabled" | "adaptive" | "between_tools"));

    let (temperature, top_p, top_k) = if rejects_sampling_controls {
        (None, None, None)
    } else if thinking_active {
        (
            ir.sampling.temperature.filter(|value| *value == 1.0),
            ir.sampling
                .top_p
                .filter(|value| (0.95..=1.0).contains(value)),
            None,
        )
    } else {
        (
            ir.sampling.temperature,
            ir.sampling.top_p,
            ir.sampling.top_k,
        )
    };

    if let Some(IrOutputFormat::JsonSchema { schema, .. }) = ir.output_format {
        let output = extra
            .entry("output_config".to_owned())
            .or_insert_with(|| json!({}));
        if let Some(output) = output.as_object_mut() {
            output.insert(
                "format".to_owned(),
                json!({ "type": "json_schema", "schema": schema }),
            );
        }
    }

    if let Some(tier) = ir
        .sampling
        .service_tier
        .filter(|tier| matches!(tier.as_str(), "auto" | "standard_only"))
    {
        extra.insert("service_tier".to_owned(), Value::String(tier));
    }
    if let Some(control) = ir.top_level_cache_control {
        extra.insert("cache_control".to_owned(), control);
    }

    let metadata = ir.metadata.and_then(|metadata| {
        metadata
            .get("user_id")
            .map(|user_id| json!({ "user_id": user_id }))
    });

    let mut tools = tools;
    if options.auto_anthropic_cache_control && ir.source != Dialect::AnthropicMessages {
        inject_auto_cache_control(&mut system, &mut tools, &mut messages, &extra);
    }

    let disable_parallel = ir.sampling.parallel_tool_calls == Some(false);
    let tool_choice =
        apply_disable_parallel_tool_use(tool_choice, disable_parallel, tools.is_empty());

    Ok(anthropic::Request {
        model: ir.model,
        messages,
        system,
        max_tokens,
        stream: ir.stream,
        temperature,
        top_p,
        top_k: top_k.filter(|top_k| *top_k > 0),
        tools,
        tool_choice,
        thinking,
        stop_sequences: ir.sampling.stop_sequences,
        metadata,
        extra,
    })
}

fn inject_auto_cache_control(
    system: &mut Option<System>,
    tools: &mut [Value],
    messages: &mut [anthropic::Message],
    extra: &Map<String, Value>,
) {
    if extra.contains_key("cache_control") {
        return;
    }
    let has_system_cc = matches!(
        system,
        Some(System::Blocks(blocks)) if blocks.iter().any(|b| b.get("cache_control").is_some())
    );
    let has_tool_cc = tools.iter().any(|t| t.get("cache_control").is_some());
    let has_msg_cc = messages.iter().any(|m| match &m.content {
        anthropic::Content::Text(_) => false,
        anthropic::Content::Blocks(blocks) => blocks.iter().any(|b| match b {
            ContentBlock::Known(
                KnownBlock::Text { extra, .. }
                | KnownBlock::Thinking { extra, .. }
                | KnownBlock::ToolUse { extra, .. }
                | KnownBlock::ToolResult { extra, .. },
            ) => extra.contains_key("cache_control"),
            ContentBlock::Unknown(v) => v.get("cache_control").is_some(),
        }),
    });
    if has_system_cc || has_tool_cc || has_msg_cc {
        return;
    }

    let ephemeral = json!({ "type": "ephemeral" });
    match system {
        Some(System::Text(text)) if !text.trim().is_empty() => {
            *system = Some(System::Blocks(vec![json!({
                "type": "text",
                "text": text.clone(),
                "cache_control": ephemeral,
            })]));
        }
        Some(System::Blocks(blocks)) => {
            if let Some(last) = blocks.last_mut().and_then(Value::as_object_mut) {
                last.insert("cache_control".to_owned(), ephemeral.clone());
            }
        }
        _ => {}
    }

    if let Some(last_tool) = tools.last_mut().and_then(Value::as_object_mut) {
        last_tool.insert("cache_control".to_owned(), ephemeral.clone());
    }

    if let Some(last_user) = messages.iter_mut().rev().find(|m| m.role == "user") {
        let mut blocks = std::mem::replace(
            &mut last_user.content,
            anthropic::Content::Blocks(Vec::new()),
        )
        .into_blocks();
        if let Some(last_block) = blocks.last_mut() {
            match last_block {
                ContentBlock::Known(
                    KnownBlock::Text { extra, .. }
                    | KnownBlock::Thinking { extra, .. }
                    | KnownBlock::ToolUse { extra, .. }
                    | KnownBlock::ToolResult { extra, .. },
                ) => {
                    extra.insert("cache_control".to_owned(), ephemeral);
                }
                ContentBlock::Unknown(val) => {
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("cache_control".to_owned(), ephemeral);
                    }
                }
            }
        }
        last_user.content = anthropic::Content::Blocks(blocks);
    }
}

fn push_system_block(system: &mut Option<System>, block: IrSystemBlock) -> Result<()> {
    if block.cache_control.is_none() && system.is_none() && !block.preserve_empty {
        if !block.text.trim().is_empty() {
            *system = Some(System::Text(block.text));
        }
        return Ok(());
    }
    let mut json_block = json!({ "type": "text", "text": block.text });
    if let Some(control) = block.cache_control {
        json_block["cache_control"] = control;
    }
    append_system_json_block(system, json_block);
    Ok(())
}

fn append_system_json_block(system: &mut Option<System>, block: Value) {
    match system {
        Some(System::Text(text)) => {
            *system = Some(System::Blocks(vec![
                json!({"type": "text", "text": text}),
                block,
            ]));
        }
        Some(System::Blocks(blocks)) => blocks.push(block),
        None => *system = Some(System::Blocks(vec![block])),
    }
}

fn encode_items_to_messages(
    mut items: Vec<IrInputItem>,
    system: &mut Option<System>,
    history: &mut ToolHistory,
) -> Result<Vec<anthropic::Message>> {
    // Preserve bare-string user turn fast shape (`Content::Text`).
    if items.len() == 1
        && let IrInputItem::Message {
            role: IrRole::User,
            parts,
            was_plain_text: true,
            preserve_empty_text: false,
            ..
        } = &mut items[0]
        && parts.len() == 1
        && let IrContentPart::Text {
            text,
            cache_control: None,
            ..
        } = &mut parts[0]
    {
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        return Ok(vec![anthropic::Message {
            role: "user".to_owned(),
            content: anthropic::Content::Text(std::mem::take(text)),
        }]);
    }

    let mut messages: Vec<anthropic::Message> = Vec::new();
    let mut calls = ToolCalls::new();
    for item in items {
        match item {
            IrInputItem::Message {
                role,
                parts,
                preserve_empty_text,
                ..
            } => {
                let anthropic_role = match role {
                    IrRole::Tool => continue,
                    IrRole::Assistant => "assistant",
                    IrRole::System | IrRole::Developer => "system",
                    IrRole::User | IrRole::Other => "user",
                };
                let allow_media = anthropic_role == "user";
                let preserve_text = preserve_empty_text
                    || parts.iter().any(|p| match p {
                        IrContentPart::Text { cache_control, .. } => cache_control.is_some(),
                        _ => false,
                    });
                for part in parts {
                    let Some(block) =
                        encode_anthropic_part(part, allow_media, preserve_text, history)
                    else {
                        continue;
                    };
                    if anthropic_role == "system" {
                        let block_val =
                            serde_json::to_value(block).map_err(|_| DialectError::Serialize)?;
                        append_system_json_block(system, block_val);
                    } else {
                        push_block(&mut messages, anthropic_role.to_owned(), block);
                    }
                }
            }
            IrInputItem::Reasoning(reasoning) => {
                if let Some(IrReasoningReplay::ChatDetails(details)) = reasoning.replay {
                    let mut extra = Map::new();
                    extra.insert("reasoning_details".to_owned(), details);
                    push_block(
                        &mut messages,
                        "assistant".to_owned(),
                        ContentBlock::Known(KnownBlock::Thinking {
                            thinking: reasoning.summary.unwrap_or_default(),
                            signature: None,
                            extra,
                        }),
                    );
                } else {
                    let thinking = reasoning.summary.unwrap_or_default();
                    if !thinking.is_empty() {
                        push_block(
                            &mut messages,
                            "assistant".to_owned(),
                            ContentBlock::Known(KnownBlock::Thinking {
                                thinking,
                                signature: None,
                                extra: Map::new(),
                            }),
                        );
                    }
                }
            }
            IrInputItem::ToolCall(call) => {
                let flat_name = match call.namespace.as_deref() {
                    Some(ns) => flatten_namespace_tool_name(ns, &call.name),
                    None => call.name,
                };
                let input = call.arguments.into_object()?;
                let mut extra = Map::new();
                if let Some(control) = call.cache_control {
                    extra.insert("cache_control".to_owned(), control);
                }
                push_block(
                    &mut messages,
                    "assistant".to_owned(),
                    ContentBlock::Known(KnownBlock::ToolUse {
                        id: sanitize_anthropic_tool_id(&call.call_id),
                        name: flat_name,
                        input,
                        extra,
                    }),
                );
                calls.add(call.call_id, messages.len() - 1);
            }
            IrInputItem::ToolResult(result) => {
                let Some((message, answer)) = calls.answer(&result.call_id) else {
                    continue;
                };
                if !messages[message + 1..].iter().all(is_empty) {
                    history.moved_results += 1;
                }
                let content = match result.content {
                    IrToolResultContent::Text { text, .. } => Value::String(text),
                    IrToolResultContent::Parts { parts, .. } => {
                        let blocks: Vec<Value> = parts
                            .into_iter()
                            .filter_map(|part| encode_anthropic_tool_result_part(part, history))
                            .collect();
                        Value::Array(blocks)
                    }
                    IrToolResultContent::RawJson(Value::Null) => Value::String(String::new()),
                    IrToolResultContent::RawJson(other) => Value::String(other.to_string()),
                };
                let mut extra = Map::new();
                if let Some(control) = result.cache_control {
                    extra.insert("cache_control".to_owned(), control);
                }
                *answer = Some(ContentBlock::Known(KnownBlock::ToolResult {
                    tool_use_id: sanitize_anthropic_tool_id(&result.call_id),
                    content: Some(content),
                    is_error: result.is_error.then_some(true),
                    extra,
                }));
                // What the assistant says after a result is another message.
                if messages.last().is_some_and(|last| last.role == "assistant") {
                    messages.push(anthropic::Message {
                        role: "user".to_owned(),
                        content: anthropic::Content::Blocks(Vec::new()),
                    });
                }
            }
            IrInputItem::NativeHistory { .. } => history.unsupported_content += 1,
        }
    }

    let messages = attach_tool_results(messages, calls, history);
    Ok(merge_consecutive_messages(messages))
}

fn encode_anthropic_part(
    part: IrContentPart,
    allow_media: bool,
    preserve_text: bool,
    history: &mut ToolHistory,
) -> Option<ContentBlock> {
    match part {
        IrContentPart::Text {
            text,
            cache_control,
            ..
        } => {
            if !preserve_text && text.trim().is_empty() {
                return None;
            }
            let mut extra = Map::new();
            if let Some(control) = cache_control {
                extra.insert("cache_control".to_owned(), control);
            }
            Some(ContentBlock::Known(KnownBlock::Text { text, extra }))
        }
        IrContentPart::Media(media) if allow_media => {
            let block = history.if_supported(encode_anthropic_media(media));
            block.map(ContentBlock::Unknown)
        }
        _ => history.if_supported(None),
    }
}

fn encode_anthropic_tool_result_part(
    part: IrContentPart,
    history: &mut ToolHistory,
) -> Option<Value> {
    match part {
        IrContentPart::Text {
            text,
            cache_control,
            ..
        } => {
            if text.trim().is_empty() {
                return None;
            }
            let mut block = json!({ "type": "text" });
            block["text"] = Value::String(text);
            if let Some(control) = cache_control {
                block["cache_control"] = control;
            }
            Some(block)
        }
        IrContentPart::Media(media) => history.if_supported(encode_anthropic_media(media)),
        IrContentPart::Unsupported { .. } => history.if_supported(None),
    }
}

fn encode_anthropic_media(media: IrMedia) -> Option<Value> {
    let (kind, title) = match media.kind {
        IrMediaKind::Image { .. } => ("image", None),
        IrMediaKind::Document { filename } => ("document", filename),
        _ => return None,
    };
    let mut block = json!({ "type": kind, "source": {} });
    // Move the potentially large payload into the output instead of passing
    // it by reference through json! and retaining an extra full-size string.
    match media.source {
        IrMediaSource::InlineBase64 { media_type, data } => {
            block["source"]["type"] = Value::from("base64");
            block["source"]["media_type"] = Value::String(media_type);
            block["source"]["data"] = Value::String(data);
        }
        IrMediaSource::RemoteUrl { url } => {
            block["source"]["type"] = Value::from("url");
            block["source"]["url"] = Value::String(url);
        }
        _ => return None,
    }
    if let Some(title) = title.filter(|t| !t.is_empty()) {
        block["title"] = Value::String(title);
    }
    if let Some(control) = media.cache_control {
        block["cache_control"] = control;
    }
    Some(block)
}

fn encode_model_thinking(
    source: Dialect,
    model: &str,
    thinking: Option<&IrThinkingRequest>,
    extra: &mut Map<String, Value>,
) -> Result<Option<Value>> {
    let Some(thinking) = thinking else {
        return Ok(None);
    };
    if let Some(profile) = koaiu_models::anthropic::profile(model) {
        let (effort_opt, disabled, between_tools) = match &thinking.mode {
            IrThinkingMode::Disabled => (Some("none"), true, false),
            IrThinkingMode::BetweenTools { effort } => (effort.as_deref(), false, true),
            IrThinkingMode::Effort(effort) if effort == "none" => (Some("none"), true, false),
            IrThinkingMode::Effort(effort) => (Some(effort.as_str()), false, false),
            IrThinkingMode::Adaptive { effort } => (
                Some(effort.as_deref().unwrap_or(profile.default_effort)),
                false,
                false,
            ),
            IrThinkingMode::Budget {
                budget_tokens,
                effort_hint,
            } => {
                if let Some(effort) = effort_hint.as_deref() {
                    (Some(effort), effort == "none", false)
                } else {
                    let budget = u64::try_from(*budget_tokens).unwrap_or(0);
                    (
                        Some(crate::reasoning::budget_to_effort(budget)),
                        false,
                        false,
                    )
                }
            }
            IrThinkingMode::EnabledDynamic => (Some(profile.default_effort), false, false),
        };
        if disabled {
            return match profile.thinking_off_mode {
                koaiu_models::anthropic::ClaudeThinkingOffMode::Disabled { .. } => {
                    Ok(Some(json!({"type":"disabled"})))
                }
                koaiu_models::anthropic::ClaudeThinkingOffMode::BetweenTools => {
                    Ok(Some(json!({"type":"between_tools"})))
                }
                koaiu_models::anthropic::ClaudeThinkingOffMode::AlwaysOn => {
                    Err(DialectError::UnexpectedShape(
                        "model uses always-on thinking. Choose low or a higher effort",
                    ))
                }
            };
        }
        if between_tools {
            if let Some(effort) = effort_opt {
                let mapped = crate::reasoning::translated_effort(
                    source,
                    Dialect::AnthropicMessages,
                    model,
                    effort,
                );
                let output = extra
                    .entry("output_config".to_owned())
                    .or_insert_with(|| json!({}));
                if let Some(obj) = output.as_object_mut() {
                    obj.insert("effort".to_owned(), json!(mapped));
                }
            }
            return Ok(Some(json!({"type":"between_tools"})));
        }
        let Some(effort) = effort_opt else {
            return Ok(None);
        };
        let effort =
            crate::reasoning::translated_effort(source, Dialect::AnthropicMessages, model, effort);
        if !profile.effort_levels.contains(&effort) {
            return Err(DialectError::UnexpectedShape(
                "model effort must be low, medium, high, xhigh, or max",
            ));
        }
        let output = extra
            .entry("output_config".to_owned())
            .or_insert_with(|| json!({}));
        let output = output.as_object_mut().ok_or(DialectError::UnexpectedShape(
            "output_config must be an object",
        ))?;
        output.insert("effort".to_owned(), json!(effort));
        let mut out = json!({"type":"adaptive"});
        if thinking.summary_requested {
            out["display"] = json!("summarized");
        } else if let Some(display) = thinking
            .display
            .as_deref()
            .filter(|d| matches!(*d, "summarized" | "omitted"))
        {
            out["display"] = json!(display);
        }
        return Ok(Some(out));
    }

    let budget = match &thinking.mode {
        IrThinkingMode::Effort(effort) => crate::reasoning::effort_to_thinking_budget(effort),
        IrThinkingMode::Budget { budget_tokens, .. } => u32::try_from(*budget_tokens).ok(),
        IrThinkingMode::Adaptive { effort } => {
            crate::reasoning::effort_to_thinking_budget(effort.as_deref().unwrap_or("high"))
        }
        IrThinkingMode::Disabled
        | IrThinkingMode::BetweenTools { .. }
        | IrThinkingMode::EnabledDynamic => None,
    };
    Ok(budget.map(|budget| json!({ "type": "enabled", "budget_tokens": budget })))
}

fn fit_thinking_to_cap(
    thinking: Option<Value>,
    max_output_tokens: Option<u32>,
) -> (Option<Value>, u32) {
    let default_cap = max_output_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    let Some(mut thinking) = thinking else {
        return (None, default_cap);
    };
    let enabled = thinking.get("type").and_then(Value::as_str) == Some("enabled");
    let Some(raw_budget) = thinking.get("budget_tokens").and_then(Value::as_u64) else {
        return (Some(thinking), default_cap);
    };
    if !enabled {
        return (Some(thinking), default_cap);
    }
    if raw_budget == 0 {
        return (None, default_cap);
    }
    let cap = max_output_tokens.unwrap_or_else(|| {
        DEFAULT_MAX_TOKENS.max(
            u32::try_from(raw_budget.saturating_add(anthropic::policy::ANSWER_RESERVE))
                .unwrap_or(u32::MAX),
        )
    });
    let Some(budget) = anthropic::policy::manual_thinking_budget(raw_budget, u64::from(cap)) else {
        tracing::debug!("omitted manual thinking to preserve answer space");
        return (None, cap);
    };
    thinking["budget_tokens"] = Value::from(budget);
    (Some(thinking), cap)
}

fn apply_disable_parallel_tool_use(
    tool_choice: Option<Value>,
    disable: bool,
    no_tools: bool,
) -> Option<Value> {
    if !disable || no_tools {
        return tool_choice;
    }
    match tool_choice {
        Some(Value::Object(mut choice))
            if choice.get("type").and_then(Value::as_str) != Some("none") =>
        {
            choice.insert("disable_parallel_tool_use".to_owned(), Value::Bool(true));
            Some(Value::Object(choice))
        }
        Some(choice) => Some(choice),
        None => Some(json!({ "type": "auto", "disable_parallel_tool_use": true })),
    }
}

fn normalize_anthropic_input_schema(mut schema: Value, permissive: bool) -> Result<(Value, bool)> {
    if permissive {
        crate::tools::schema::normalize_permissive(&mut schema)?;
    } else {
        crate::tools::schema::normalize(&mut schema)?;
    }
    if !crate::tools::schema::object_root(&schema) {
        return Err(DialectError::ToolSchema(
            "Anthropic function schemas must describe object arguments",
        ));
    }
    let object = schema
        .as_object_mut()
        .expect("normalize checked schema object");
    if object.get("type").is_some_and(Value::is_null) {
        object.insert("type".to_owned(), Value::String("object".to_owned()));
    }
    if ["oneOf", "anyOf", "allOf"]
        .iter()
        .any(|key| object.contains_key(*key))
    {
        if contains_schema_reference(&schema) {
            return Err(DialectError::ToolSchema(
                "wrapped union schemas cannot contain references",
            ));
        }
        return Ok((
            json!({
                "type": "object",
                "properties": { ARGUMENT_WRAPPER_PROPERTY: schema },
                "required": [ARGUMENT_WRAPPER_PROPERTY],
                "additionalProperties": false,
            }),
            true,
        ));
    }
    object.insert("type".to_owned(), Value::String("object".to_owned()));
    object.entry("properties").or_insert_with(|| json!({}));
    Ok((schema, false))
}

fn contains_schema_reference(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    ["$ref", "$dynamicRef", "$recursiveRef"]
        .iter()
        .any(|key| object.contains_key(*key))
        || object
            .iter()
            .any(|(keyword, value)| match keyword.as_str() {
                "properties" | "patternProperties" | "$defs" | "definitions"
                | "dependentSchemas" | "dependencies" => value
                    .as_object()
                    .is_some_and(|schemas| schemas.values().any(contains_schema_reference)),
                "anyOf" | "allOf" | "oneOf" => value
                    .as_array()
                    .is_some_and(|schemas| schemas.iter().any(contains_schema_reference)),
                "items"
                | "additionalItems"
                | "additionalProperties"
                | "contains"
                | "not"
                | "if"
                | "then"
                | "else"
                | "propertyNames"
                | "unevaluatedProperties"
                | "unevaluatedItems" => contains_schema_reference(value),
                _ => false,
            })
}

fn push_block(messages: &mut Vec<anthropic::Message>, role: String, block: ContentBlock) {
    if let Some(last) = messages.last_mut()
        && last.role == role
    {
        match &mut last.content {
            anthropic::Content::Blocks(blocks) => blocks.push(block),
            anthropic::Content::Text(text) => {
                let existing = std::mem::take(text);
                last.content =
                    anthropic::Content::Blocks(vec![ContentBlock::text(existing), block]);
            }
        }
        return;
    }
    messages.push(anthropic::Message {
        role,
        content: anthropic::Content::Blocks(vec![block]),
    });
}

fn merge_consecutive_messages(messages: Vec<anthropic::Message>) -> Vec<anthropic::Message> {
    let mut merged: Vec<anthropic::Message> = Vec::new();
    for message in messages {
        if let Some(last) = merged.last_mut()
            && last.role == message.role
        {
            match &mut last.content {
                anthropic::Content::Blocks(blocks) => {
                    blocks.extend(message.content.into_blocks());
                }
                anthropic::Content::Text(text) => {
                    let mut blocks = vec![ContentBlock::text(std::mem::take(text))];
                    blocks.extend(message.content.into_blocks());
                    last.content = anthropic::Content::Blocks(blocks);
                }
            }
            continue;
        }
        merged.push(message);
    }
    for message in &mut merged {
        if message.role == "assistant"
            && let anthropic::Content::Blocks(blocks) = &mut message.content
        {
            let (mut thinking, mut rest): (Vec<_>, Vec<_>) =
                blocks.drain(..).partition(is_thinking_block);
            thinking.append(&mut rest);
            *blocks = thinking;
        }
    }
    merged
}

fn is_thinking_block(block: &ContentBlock) -> bool {
    match block {
        ContentBlock::Known(KnownBlock::Thinking { .. }) => true,
        ContentBlock::Unknown(value) => value
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| matches!(kind, "thinking" | "redacted_thinking")),
        ContentBlock::Known(_) => false,
    }
}

/// Put the results of each message directly after it, as this format requires.
/// Answer a call that still has none with an error.
fn attach_tool_results(
    messages: Vec<anthropic::Message>,
    mut calls: ToolCalls<ContentBlock>,
    history: &mut ToolHistory,
) -> Vec<anthropic::Message> {
    let mut out = Vec::with_capacity(messages.len());
    let mut push = |role: String, blocks: Vec<ContentBlock>| {
        if !blocks.is_empty() {
            let content = anthropic::Content::Blocks(blocks);
            out.push(anthropic::Message { role, content });
        }
    };
    for (index, message) in messages.into_iter().enumerate() {
        let blocks = message.content.into_blocks();
        let mut found = calls.take(index).into_iter();
        let mut results = Vec::with_capacity(found.len());
        for block in &blocks {
            let ContentBlock::Known(KnownBlock::ToolUse { id, .. }) = block else {
                continue;
            };
            results.push(found.next().flatten().unwrap_or_else(|| {
                history.marked_calls += 1;
                missing_result(id.clone())
            }));
        }
        push(message.role, blocks);
        push("user".to_owned(), results);
    }
    out
}

/// Say what is known about the call and nothing else.
fn missing_result(tool_use_id: String) -> ContentBlock {
    let text =
        "The conversation has no result for this call. It is not known whether the tool ran.";
    ContentBlock::Known(KnownBlock::ToolResult {
        tool_use_id,
        content: Some(text.into()),
        is_error: Some(true),
        extra: Map::new(),
    })
}

fn is_empty(message: &anthropic::Message) -> bool {
    matches!(&message.content, anthropic::Content::Blocks(blocks) if blocks.is_empty())
}

impl crate::ir::controls::CarriesControl for anthropic::Request {
    fn carries(&self, path: &'static str, control: &crate::ir::controls::Control) -> bool {
        use crate::ir::controls::{Control, carries_metadata};
        let _ = path;
        match control {
            Control::Temperature => self.temperature.is_some(),
            Control::TopP => self.top_p.is_some(),
            Control::TopK => self.top_k.is_some(),
            // Thinking is off unless it is requested.
            Control::Reasoning { off } => *off || self.thinking.is_some(),
            Control::OutputFormat => self
                .extra
                .get("output_config")
                .is_some_and(|config| config.get("format").is_some()),
            Control::ServiceTier => self.extra.contains_key("service_tier"),
            Control::Metadata { entries } => carries_metadata(self.metadata.as_ref(), *entries),
            Control::MaxToolCalls => self.tools.iter().any(|tool| tool.get("max_uses").is_some()),
            Control::PresencePenalty
            | Control::FrequencyPenalty
            | Control::Verbosity
            | Control::Logprobs
            | Control::TopLogprobs
            | Control::Store(_)
            | Control::Field
            | Control::Unrecognized(_) => false,
        }
    }
}
