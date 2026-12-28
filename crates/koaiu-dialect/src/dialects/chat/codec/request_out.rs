//! Neutral IR → OpenAI Chat Completions request encoder.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use crate::{
    Dialect, Result,
    dialects::{
        chat::{ChatContent, Message, Request},
        responses,
    },
    ir::{
        IrContentPart, IrInputItem, IrMedia, IrMediaKind, IrMediaSource, IrOutputFormat,
        IrReasoningReplay, IrRequest, IrRole, IrThinkingMode, IrThinkingRequest, IrToolArguments,
        IrToolCallKind, IrToolResultContent, ReturnContext, TOOL_ERROR_PREFIX,
        flatten_namespace_tool_name, sanitize_chat_tool_id,
        tool_catalog::{LoweredToolKind, ResolvedToolChoice, ToolCatalog},
    },
    tools::output_media::{
        ToolOutputImagePlan, extract_tool_output_images, tool_output_image_call_marker,
    },
};

use super::{merge_reasoning_details, non_empty_arguments};
type ToolOutputImages = HashMap<String, Vec<Value>>;

#[derive(Default)]
struct ReasoningReplay {
    pending: Option<String>,
    latest_turn: Option<String>,
    details: Option<Value>,
    latest_details: Option<Value>,
}

impl ReasoningReplay {
    fn observe(&mut self, reasoning: Option<String>) {
        self.pending = reasoning;
        if let Some(reasoning) = self.pending.as_ref() {
            self.latest_turn = Some(reasoning.clone());
        }
    }

    fn for_assistant(&mut self) -> Option<String> {
        self.pending.take().or_else(|| self.latest_turn.clone())
    }

    fn end_turn(&mut self) {
        self.pending = None;
        self.latest_turn = None;
        self.details = None;
        self.latest_details = None;
    }

    fn observe_details(&mut self, details: Option<&Value>, text_limit: usize) -> Result<()> {
        if let Some(details) = details {
            merge_reasoning_details(&mut self.details, details, text_limit)?;
        }
        self.latest_details = self.details.clone();
        Ok(())
    }

    fn attach_details(&mut self, message: &mut Message) {
        if let Some(details) = self.details.take().or_else(|| self.latest_details.clone()) {
            message
                .extra
                .insert("reasoning_details".to_owned(), details);
        }
    }
}

pub(crate) fn encode_request(ir: IrRequest, return_context: &mut ReturnContext) -> Result<Request> {
    let catalog = ToolCatalog::lower(&ir, false, return_context)?;
    let (allowed_filter, resolved_choice) = catalog.resolve_choice(
        ir.tool_choice.as_ref(),
        ir.source,
        Dialect::OpenAiChatCompletions,
    )?;

    let tools: Vec<Value> = catalog
        .tools
        .into_iter()
        .filter(|tool| matches!(tool.kind, LoweredToolKind::Function))
        .filter(|tool| {
            allowed_filter
                .as_ref()
                .is_none_or(|allowed| allowed.contains(&tool.flat_name))
        })
        .map(|tool| {
            let mut function = Map::new();
            function.insert("name".to_owned(), Value::String(tool.flat_name));
            if let Some(description) = tool.description {
                function.insert("description".to_owned(), Value::String(description));
            }
            if let Some(parameters) = tool.parameters {
                function.insert("parameters".to_owned(), parameters);
            } else if ir.source == Dialect::AnthropicMessages {
                function.insert(
                    "parameters".to_owned(),
                    json!({ "type": "object", "properties": {} }),
                );
            }
            if let Some(strict) = tool.strict {
                function.insert("strict".to_owned(), Value::Bool(strict));
            } else if ir.source == Dialect::AnthropicMessages {
                function.insert("strict".to_owned(), Value::Bool(false));
            }
            json!({ "type": "function", "function": function })
        })
        .collect();

    let tool_choice = resolved_choice.map(|choice| match choice {
        ResolvedToolChoice::Auto => json!("auto"),
        ResolvedToolChoice::None => json!("none"),
        ResolvedToolChoice::Required => json!("required"),
        ResolvedToolChoice::Function(name) => json!({
            "type": "function",
            "function": { "name": name },
        }),
    });

    let mut messages = Vec::new();
    if !ir.system.is_empty() {
        let joined = ir
            .system
            .into_iter()
            .map(|b| b.text)
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        if !joined.trim().is_empty() {
            messages.push(chat_message("system", Some(ChatContent::Text(joined))));
        }
    }

    let mut tool_output_images = ToolOutputImages::new();
    let mut reasoning = ReasoningReplay::default();
    let mut invalid_call_ids = HashSet::new();
    let mut invalid_empty_call_outputs = 0_usize;

    for item in ir.items {
        match item {
            IrInputItem::Reasoning(r) => {
                if let Some(IrReasoningReplay::ChatDetails(details)) = &r.replay {
                    reasoning
                        .observe_details(Some(details), return_context.reasoning_text_limit)?;
                }
                reasoning.observe(r.summary.filter(|s| !s.is_empty()));
            }
            IrInputItem::ToolCall(call) => {
                let flat_name = match call.namespace.as_deref() {
                    Some(ns) => flatten_namespace_tool_name(ns, &call.name),
                    None => call.name,
                };
                let arguments = match call.arguments {
                    IrToolArguments::JsonString(s) => {
                        let non_empty = non_empty_arguments(s);
                        if call.kind == IrToolCallKind::Function
                            && serde_json::from_str::<Value>(&non_empty).is_err()
                        {
                            if call.call_id.is_empty() {
                                invalid_empty_call_outputs =
                                    invalid_empty_call_outputs.saturating_add(1);
                            } else {
                                invalid_call_ids.insert(call.call_id);
                            }
                            reasoning.pending = None;
                            continue;
                        }
                        non_empty
                    }
                    IrToolArguments::JsonValue(v) => v.as_str().map_or_else(
                        || serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_owned()),
                        str::to_owned,
                    ),
                    IrToolArguments::RawText(text) => json!({ "input": text }).to_string(),
                };
                let chat_call = json!({
                    "id": sanitize_chat_tool_id(&call.call_id),
                    "type": "function",
                    "function": {
                        "name": flat_name,
                        "arguments": non_empty_arguments(arguments),
                    },
                });
                if let Some(last) = messages
                    .last_mut()
                    .filter(|message| message.role == "assistant")
                {
                    last.tool_calls.push(chat_call);
                    if last.reasoning_content.is_none() {
                        last.reasoning_content = reasoning.for_assistant();
                    }
                    reasoning.attach_details(last);
                } else {
                    let mut message = chat_message("assistant", None);
                    message.reasoning_content = reasoning.for_assistant();
                    reasoning.attach_details(&mut message);
                    message.tool_calls.push(chat_call);
                    messages.push(message);
                }
            }
            IrInputItem::ToolResult(result) => {
                if (result.call_id.is_empty() && invalid_empty_call_outputs > 0)
                    || invalid_call_ids.contains(&result.call_id)
                {
                    if result.call_id.is_empty() {
                        invalid_empty_call_outputs = invalid_empty_call_outputs.saturating_sub(1);
                    }
                    reasoning.pending = None;
                    continue;
                }
                let call_id = sanitize_chat_tool_id(&result.call_id);
                let output_value = tool_result_to_value(result.content, result.is_error);
                let ToolOutputImagePlan {
                    tool_content,
                    image_parts,
                } = extract_tool_output_images(output_value);
                if image_parts.is_empty() {
                    tool_output_images.remove(&call_id);
                } else {
                    tool_output_images.insert(call_id.clone(), image_parts);
                }
                messages.push(Message {
                    role: "tool".to_owned(),
                    content: Some(ChatContent::Text(tool_content)),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(call_id),
                    function_call: None,
                    extra: Map::new(),
                });
            }
            IrInputItem::Message {
                role,
                parts,
                was_plain_text,
                ..
            } => {
                let role_str = match role {
                    IrRole::Assistant => "assistant",
                    IrRole::System | IrRole::Developer => "system",
                    IrRole::User | IrRole::Other => "user",
                };
                let content = encode_chat_content(parts, role_str, was_plain_text);
                let mut message = chat_message(role_str, Some(content));
                if role_str == "assistant" {
                    message.reasoning_content = reasoning.for_assistant();
                    reasoning.attach_details(&mut message);
                } else {
                    reasoning.end_turn();
                }
                messages.push(message);
            }
            IrInputItem::NativeHistory { .. } => {}
        }
    }

    let messages = normalize_chat_messages(messages, tool_output_images);

    let reasoning_effort = ir.thinking.as_ref().and_then(thinking_to_chat_effort);

    let response_format = ir.output_format.and_then(encode_chat_response_format);

    let mut extra = if ir.source == Dialect::OpenAiResponses {
        let mut extra = ir.openai_controls.passthrough_extra;
        for key in [
            "model",
            "messages",
            "tools",
            "functions",
            "tool_choice",
            "function_call",
            "response_format",
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "temperature",
            "top_p",
            "reasoning_effort",
            "stream_options",
            "stop",
            "verbosity",
            "background",
            "conversation",
            "include",
            "max_tool_calls",
            "prompt",
            "text",
            "truncation",
            "context_management",
            "parallel_tool_calls",
            "service_tier",
            "top_logprobs",
            "logprobs",
            "user",
            "prompt_cache_key",
            "prompt_cache_retention",
            "metadata",
            "previous_response_id",
            "store",
            "instructions",
            "reasoning",
            "max_output_tokens",
            "input",
        ] {
            extra.remove(key);
        }
        extra
    } else {
        Map::new()
    };
    if ir.openai_controls.disable_storage {
        extra.insert("store".to_owned(), Value::Bool(false));
    }
    if let Some(value) = ir.sampling.presence_penalty {
        extra.insert("presence_penalty".to_owned(), Value::from(value));
    }
    if let Some(value) = ir.sampling.frequency_penalty {
        extra.insert("frequency_penalty".to_owned(), Value::from(value));
    }
    if let Some(stop) = ir.sampling.stop_sequences {
        extra.insert("stop".to_owned(), json!(stop));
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
    if let Some(verbosity) = ir.openai_controls.verbosity {
        extra.insert("verbosity".to_owned(), Value::String(verbosity));
    }
    if ir.openai_controls.include_output_logprobs {
        extra.insert("logprobs".to_owned(), Value::Bool(true));
        if let Some(top_logprobs) = ir.openai_controls.top_logprobs.filter(|n| *n > 0) {
            extra.insert("top_logprobs".to_owned(), Value::from(top_logprobs));
        }
    }

    let service_tier = ir.sampling.service_tier.map(|tier| {
        if ir.source == Dialect::AnthropicMessages && tier == "standard_only" {
            "default".to_owned()
        } else {
            tier
        }
    });

    let stream_options = (ir.stream == Some(true))
        .then(|| {
            ir.openai_controls
                .include_usage
                .map(|flag| json!({ "include_usage": flag }))
        })
        .flatten();

    if let Some(n) = ir.sampling.candidate_count.filter(|n| *n > 1) {
        extra.insert("n".to_owned(), Value::from(n));
    }

    Ok(Request {
        model: ir.model,
        messages,
        tools,
        functions: Vec::new(),
        tool_choice,
        function_call: None,
        parallel_tool_calls: ir.sampling.parallel_tool_calls,
        response_format,
        max_tokens: None,
        max_completion_tokens: ir.sampling.max_tokens,
        stream: ir.stream,
        temperature: ir.sampling.temperature,
        top_p: ir.sampling.top_p,
        reasoning_effort,
        service_tier,
        stream_options,
        metadata: ir.metadata.and_then(responses::normalize_metadata),
        extra,
    })
}

fn thinking_to_chat_effort(thinking: &IrThinkingRequest) -> Option<String> {
    match &thinking.mode {
        IrThinkingMode::Disabled | IrThinkingMode::EnabledDynamic => None,
        IrThinkingMode::Effort(effort) => Some(effort.clone()),
        IrThinkingMode::Adaptive { effort } => {
            Some(effort.clone().unwrap_or_else(|| "high".to_owned()))
        }
        IrThinkingMode::BetweenTools { effort } => effort.clone(),
        IrThinkingMode::Budget {
            budget_tokens,
            effort_hint,
        } => {
            if let Some(effort) = effort_hint.as_ref().filter(|e| !e.is_empty()) {
                Some(effort.clone())
            } else {
                let budget = u64::try_from(*budget_tokens).ok()?;
                Some(crate::reasoning::budget_to_effort(budget).to_owned())
            }
        }
    }
}

fn encode_chat_response_format(format: IrOutputFormat) -> Option<Value> {
    match format {
        IrOutputFormat::Text => Some(json!({ "type": "text" })),
        IrOutputFormat::JsonObject => Some(json!({ "type": "json_object" })),
        IrOutputFormat::JsonSchema {
            name,
            schema,
            strict,
            mut extra,
        } => {
            if let Some(name) = name {
                extra.insert("name".to_owned(), Value::String(name));
            }
            extra.insert("schema".to_owned(), schema);
            if let Some(strict) = strict {
                extra.insert("strict".to_owned(), Value::Bool(strict));
            }
            Some(json!({
                "type": "json_schema",
                "json_schema": Value::Object(extra),
            }))
        }
        IrOutputFormat::Invalid { .. } => None,
    }
}

fn tool_result_to_value(content: IrToolResultContent, is_error: bool) -> Value {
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
            if is_error {
                Value::String(format!("{TOOL_ERROR_PREFIX}{text}"))
            } else {
                Value::String(text)
            }
        }
        IrToolResultContent::Parts {
            parts,
            raw_parts,
            empty_placeholder,
        } => {
            if let Some(raw) = raw_parts {
                return Value::Array(raw);
            }
            let mut text_parts = Vec::new();
            let mut value_parts = Vec::new();
            for part in &parts {
                match part {
                    IrContentPart::Text { text, .. } => {
                        if !text.is_empty() {
                            text_parts.push(text.as_str());
                            value_parts.push(json!({ "type": "input_text", "text": text }));
                        }
                    }
                    IrContentPart::Media(media) => {
                        if let Some(encoded) = media_to_responses_like_value(media) {
                            value_parts.push(encoded);
                        }
                    }
                    _ => {}
                }
            }
            if value_parts
                .iter()
                .all(|v| v.get("type").and_then(Value::as_str) == Some("input_text"))
            {
                let mut joined = text_parts.join("\n\n");
                if empty_placeholder && joined.is_empty() {
                    joined = "(empty)".to_owned();
                }
                if is_error {
                    joined = format!("{TOOL_ERROR_PREFIX}{joined}");
                }
                Value::String(joined)
            } else {
                if is_error
                    && !text_parts.is_empty()
                    && let Some(first) = value_parts.first_mut()
                    && first.get("type").and_then(Value::as_str) == Some("input_text")
                    && let Some(t) = first.get("text").and_then(Value::as_str)
                {
                    first["text"] = Value::String(format!("{TOOL_ERROR_PREFIX}{t}"));
                }
                Value::Array(value_parts)
            }
        }
        IrToolResultContent::RawJson(value) => {
            if is_error {
                let text = value.as_str().map_or_else(
                    || serde_json::to_string(&value).unwrap_or_else(|_| "(empty)".to_owned()),
                    str::to_owned,
                );
                Value::String(format!("{TOOL_ERROR_PREFIX}{text}"))
            } else {
                value
            }
        }
    }
}

fn media_to_responses_like_value(media: &IrMedia) -> Option<Value> {
    match (&media.kind, &media.source) {
        (IrMediaKind::Image { detail }, IrMediaSource::InlineBase64 { media_type, data }) => {
            let mut obj = json!({
                "type": "input_image",
                "image_url": format!("data:{media_type};base64,{data}"),
            });
            if let Some(detail) = detail {
                obj["detail"] = Value::String(detail.clone());
            }
            Some(obj)
        }
        (IrMediaKind::Image { detail }, IrMediaSource::RemoteUrl { url }) => {
            let mut obj = json!({
                "type": "input_image",
                "image_url": url,
            });
            if let Some(detail) = detail {
                obj["detail"] = Value::String(detail.clone());
            }
            Some(obj)
        }
        _ => None,
    }
}

fn encode_chat_content(parts: Vec<IrContentPart>, role: &str, was_plain_text: bool) -> ChatContent {
    if was_plain_text
        && parts.len() == 1
        && let IrContentPart::Text { text, .. } = &parts[0]
    {
        return ChatContent::Text(text.clone());
    }
    let mut text_parts = Vec::new();
    let mut chat_parts = Vec::new();
    let mut has_non_text = false;

    for part in parts {
        match part {
            IrContentPart::Text { text, .. } => {
                if !text.is_empty() {
                    text_parts.push(text.clone());
                    chat_parts.push(json!({ "type": "text", "text": text }));
                }
            }
            IrContentPart::Media(media) => match (&media.kind, &media.source) {
                (
                    IrMediaKind::Image { detail },
                    IrMediaSource::InlineBase64 { media_type, data },
                ) => {
                    has_non_text = true;
                    let mut image_url =
                        json!({ "url": format!("data:{media_type};base64,{data}") });
                    if let Some(detail) = detail {
                        image_url["detail"] = Value::String(detail.clone());
                    }
                    chat_parts.push(json!({
                        "type": "image_url",
                        "image_url": image_url,
                    }));
                }
                (IrMediaKind::Image { detail }, IrMediaSource::RemoteUrl { url }) => {
                    if !url.is_empty() {
                        has_non_text = true;
                        let mut image_url = json!({ "url": url });
                        if let Some(detail) = detail {
                            image_url["detail"] = Value::String(detail.clone());
                        }
                        chat_parts.push(json!({
                            "type": "image_url",
                            "image_url": image_url,
                        }));
                    }
                }
                (
                    IrMediaKind::Audio { format },
                    IrMediaSource::InlineBase64 { media_type, data },
                ) => {
                    if !data.is_empty() {
                        let fmt = format
                            .clone()
                            .or_else(|| {
                                media_type
                                    .strip_prefix("audio/")
                                    .map(|s| if s == "mpeg" { "mp3" } else { s }.to_owned())
                            })
                            .unwrap_or_else(|| "wav".to_owned());
                        has_non_text = true;
                        chat_parts.push(json!({
                            "type": "input_audio",
                            "input_audio": {
                                "data": data,
                                "format": fmt,
                            },
                        }));
                    }
                }
                (IrMediaKind::Document { filename }, source) => {
                    let mut file = Map::new();
                    if let Some(name) = filename {
                        file.insert("filename".to_owned(), Value::String(name.clone()));
                    }
                    match source {
                        IrMediaSource::InlineBase64 { media_type, data } => {
                            file.insert(
                                "file_data".to_owned(),
                                Value::String(format!("data:{media_type};base64,{data}")),
                            );
                        }
                        IrMediaSource::RemoteUrl { url } => {
                            file.insert("file_url".to_owned(), Value::String(url.clone()));
                        }
                        IrMediaSource::ProviderFileId { file_id } => {
                            file.insert("file_id".to_owned(), Value::String(file_id.clone()));
                        }
                        IrMediaSource::Invalid { raw: Some(raw) } => {
                            for key in ["file_id", "file_data", "file_url", "filename"] {
                                if let Some(v) = raw.get(key) {
                                    file.insert(key.to_owned(), v.clone());
                                }
                            }
                        }
                        IrMediaSource::Invalid { raw: None } => {}
                    }
                    if !file.is_empty() {
                        has_non_text = true;
                        chat_parts.push(json!({ "type": "file", "file": Value::Object(file) }));
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    if !has_non_text || role != "user" {
        return ChatContent::Text(text_parts.join("\n\n"));
    }
    if chat_parts.is_empty() {
        return ChatContent::Text(String::new());
    }
    ChatContent::Parts(chat_parts)
}

fn chat_message(role: &str, content: Option<ChatContent>) -> Message {
    Message {
        role: role.to_owned(),
        content,
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        function_call: None,
        extra: Map::new(),
    }
}

fn normalize_chat_messages(
    messages: Vec<Message>,
    tool_output_images: ToolOutputImages,
) -> Vec<Message> {
    struct ToolReply {
        message: Message,
        image_parts: Vec<Value>,
    }

    let mut replies: HashMap<String, ToolReply> = HashMap::new();
    for message in &messages {
        if message.role == "tool"
            && let Some(id) = &message.tool_call_id
        {
            replies.insert(
                id.clone(),
                ToolReply {
                    message: message.clone(),
                    image_parts: Vec::new(),
                },
            );
        }
    }
    for (id, image_parts) in tool_output_images {
        if let Some(reply) = replies.get_mut(&id) {
            reply.image_parts = image_parts;
        }
    }

    let mut out = Vec::with_capacity(messages.len());
    for mut message in messages {
        if message.role == "tool" {
            if message.tool_call_id.is_none() {
                out.push(message);
            }
            continue;
        }

        if message.tool_calls.is_empty() {
            out.push(message);
            continue;
        }

        let mut kept_calls = Vec::new();
        let mut kept_replies = Vec::new();
        let mut reply_image_parts = Vec::new();
        for call in message.tool_calls {
            let Some(id) = call.get("id").and_then(Value::as_str).map(str::to_owned) else {
                continue;
            };
            let Some(reply) = replies.get(&id) else {
                continue;
            };
            kept_calls.push(call);
            kept_replies.push(reply.message.clone());
            if !reply.image_parts.is_empty() {
                reply_image_parts.push(tool_output_image_call_marker(&id));
                reply_image_parts.extend(reply.image_parts.iter().cloned());
            }
        }

        if kept_calls.is_empty() {
            if !message
                .content
                .as_ref()
                .is_none_or(|content| content.text().trim().is_empty())
            {
                message.tool_calls = Vec::new();
                out.push(message);
            }
            continue;
        }
        message.tool_calls = kept_calls;
        out.push(message);
        out.extend(kept_replies);
        if !reply_image_parts.is_empty() {
            out.push(chat_message(
                "user",
                Some(ChatContent::Parts(reply_image_parts)),
            ));
        }
    }
    out
}

impl crate::ir::controls::CarriesControl for Request {
    fn carries(&self, path: &'static str, control: &crate::ir::controls::Control) -> bool {
        use crate::ir::controls::{Control, carries_metadata, field_name};
        let extra = |name: &str| self.extra.contains_key(name);
        match control {
            Control::Temperature => self.temperature.is_some(),
            Control::TopP => self.top_p.is_some(),
            Control::TopK => extra("top_k"),
            Control::PresencePenalty => extra("presence_penalty"),
            Control::FrequencyPenalty => extra("frequency_penalty"),
            // An omitted effort leaves the model's default reasoning on.
            Control::Reasoning { .. } => self.reasoning_effort.is_some(),
            Control::OutputFormat => self.response_format.is_some(),
            Control::ServiceTier => self.service_tier.is_some(),
            Control::Metadata { entries } => carries_metadata(self.metadata.as_ref(), *entries),
            Control::Verbosity => extra("verbosity"),
            Control::Logprobs => extra("logprobs"),
            Control::TopLogprobs => extra("top_logprobs"),
            Control::Store(store) => self.extra.get("store") == Some(&Value::Bool(*store)),
            Control::MaxToolCalls => extra("max_tool_calls"),
            Control::Field => extra(field_name(path)),
            Control::Unrecognized(name) => extra(name),
        }
    }
}
