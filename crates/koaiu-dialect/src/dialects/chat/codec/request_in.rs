//! OpenAI Chat Completions request → Neutral IR decoder.

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::Value;

use crate::{
    Dialect, DialectError, Result,
    diagnostics::ConversionCode,
    dialects::chat::{ChatContent, Message, Request},
    ir::{
        IrAllowedToolsMode, IrCallSignature, IrContentPart, IrCustomToolFormat, IrExtraControls,
        IrInputItem, IrMedia, IrMediaKind, IrMediaSource, IrOpenAiControls, IrOutputFormat,
        IrReasoningItem, IrReasoningReplay, IrRequest, IrRole, IrSampling, IrThinkingMode,
        IrThinkingRequest, IrTool, IrToolArguments, IrToolCall, IrToolCallKind, IrToolChoice,
        IrToolKind, IrToolResult, IrToolResultContent, IrToolSelector, IrWebSearch, RequestOptions,
        TOOL_ERROR_PREFIX, TOOL_SEARCH_PROXY_NAME,
    },
};
pub(crate) fn decode_request(
    body: crate::translate::RequestInput<'_>,
    target: Dialect,
    options: &RequestOptions,
) -> Result<IrRequest> {
    let req: Request = body
        .decode()
        .map_err(|_| DialectError::InvalidJson("chat request"))?;
    let requested = crate::ir::controls::RequestedControls::from_chat(&req);

    let replay = ChatReplay { target, options };
    let mut own_ids = replay.own_ids(&req.messages)?;
    let mut used_call_ids = req
        .messages
        .iter()
        .flat_map(|message| &message.tool_calls)
        .filter_map(|call| {
            let raw = call
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())?;
            let own = crate::reasoning::strip_chat_signed_id(raw);
            Some(own.to_owned())
        })
        .chain(own_ids.values().cloned())
        .collect::<HashSet<_>>();
    let mut pending_calls = HashMap::<String, IrToolCallKind>::new();
    // Tracks unanswered calls from the immediately preceding assistant turn so
    // anonymous `role: "tool"` messages (omitted/null `tool_call_id`) pair in
    // declaration order without leaking across later turns.
    let mut pending_batch = VecDeque::<(String, bool)>::new();
    let mut legacy_calls = HashMap::<String, VecDeque<String>>::new();
    let mut next_legacy_id = 0_u64;

    let mut items = Vec::new();
    for (msg_idx, message) in req.messages.into_iter().enumerate() {
        let msg_path = format!("/messages/{msg_idx}");
        if !matches!(message.role.as_str(), "tool" | "function") {
            pending_batch.clear();
        }
        match message.role.as_str() {
            "system" | "developer" => {
                let role = if message.role == "developer" {
                    IrRole::Developer
                } else {
                    IrRole::System
                };
                if let Some(content) = message.content.as_ref()
                    && let Some(item) = decode_chat_message(role, content, &msg_path)
                {
                    items.push(item);
                }
            }
            "assistant" => {
                let reasoning = message
                    .reasoning_content
                    .as_deref()
                    .or_else(|| message.extra.get("reasoning").and_then(Value::as_str))
                    .filter(|text| !text.is_empty());
                let (gemini_text_sig, non_carrier_details) =
                    replay.text(message.extra.get("reasoning_details"), &msg_path)?;
                if let Some(sig) = gemini_text_sig {
                    items.push(IrInputItem::Reasoning(IrReasoningItem {
                        summary: reasoning.map(str::to_owned),
                        replay: Some(IrReasoningReplay::GeminiSignature(sig)),
                        replay_issue: None,
                        replay_path: Some(format!("{msg_path}/reasoning_details")),
                        source_path: msg_path.clone(),
                    }));
                } else if reasoning.is_some()
                    || non_carrier_details.as_ref().is_some_and(|details| {
                        crate::reasoning::opaque_reasoning_materials(details)
                            .next()
                            .is_some()
                    })
                {
                    items.push(IrInputItem::Reasoning(IrReasoningItem {
                        summary: reasoning.map(str::to_owned),
                        replay: non_carrier_details
                            .as_ref()
                            .cloned()
                            .map(IrReasoningReplay::ChatDetails),
                        replay_issue: None,
                        replay_path: non_carrier_details
                            .map(|_| format!("{msg_path}/reasoning_details")),
                        source_path: msg_path.clone(),
                    }));
                }
                if let Some(content) = message.content.as_ref()
                    && let Some(item) = decode_chat_message(IrRole::Assistant, content, &msg_path)
                {
                    items.push(item);
                }
                for (call_idx, call) in message.tool_calls.into_iter().enumerate() {
                    let call_path = format!("{msg_path}/tool_calls/{call_idx}");
                    let mut identity = replay.tool(&call, &call_path)?;
                    if let Some(own_id) = own_ids.remove(&(msg_idx, Some(call_idx))) {
                        identity.0 = Some(own_id);
                    }
                    if let Some((tc, synthesized)) = decode_chat_tool_call(
                        call,
                        msg_idx,
                        call_idx,
                        call_path,
                        &mut used_call_ids,
                        identity,
                    ) {
                        if pending_calls.contains_key(&tc.call_id) {
                            return Err(DialectError::UnexpectedShape(
                                "duplicate unanswered Chat tool call ID",
                            ));
                        }
                        pending_calls.insert(tc.call_id.clone(), tc.kind);
                        pending_batch.push_back((tc.call_id.clone(), synthesized));
                        items.push(IrInputItem::ToolCall(tc));
                    }
                }
                if let Some(call) = message.function_call {
                    let call_id = loop {
                        let candidate = format!("call_legacy_{next_legacy_id}");
                        next_legacy_id += 1;
                        if used_call_ids.insert(candidate.clone()) {
                            break candidate;
                        }
                    };
                    if let Some(tc) = decode_legacy_function_call(
                        call,
                        call_id.clone(),
                        format!("{msg_path}/function_call"),
                    ) {
                        legacy_calls
                            .entry(tc.name.clone())
                            .or_default()
                            .push_back(call_id.clone());
                        pending_calls.insert(call_id, tc.kind);
                        items.push(IrInputItem::ToolCall(tc));
                    }
                }
            }
            "tool" | "function" => {
                let (call_id, kind) =
                    if message.role == "function" {
                        let id = message
                            .extra
                            .get("name")
                            .and_then(Value::as_str)
                            .and_then(|name| legacy_calls.get_mut(name))
                            .and_then(VecDeque::pop_front)
                            .ok_or(DialectError::UnexpectedShape(
                                "Chat tool result has no unanswered call",
                            ))?;
                        let kind =
                            pending_calls
                                .remove(&id)
                                .ok_or(DialectError::UnexpectedShape(
                                    "Chat tool result has no unanswered call",
                                ))?;
                        (id, kind)
                    } else {
                        match message.tool_call_id {
                            Some(raw_id) if !raw_id.trim().is_empty() => {
                                let id = own_ids.remove(&(msg_idx, None)).unwrap_or(raw_id);
                                let kind = pending_calls.remove(&id).ok_or(
                                    DialectError::UnexpectedShape(
                                        "Chat tool result has no unanswered call",
                                    ),
                                )?;
                                if let Some(pos) = pending_batch
                                    .iter()
                                    .position(|(pending_id, _)| pending_id == &id)
                                {
                                    pending_batch.remove(pos);
                                }
                                (id, kind)
                            }
                            Some(_) => {
                                // Explicit empty string only pairs when the upstream
                                // assistant call itself lacked an ID and received a
                                // synthesized ID; explicit empty IDs against real
                                // call IDs still fail closed.
                                let pos = pending_batch
                                    .iter()
                                    .position(|(_, synthesized)| *synthesized)
                                    .ok_or(DialectError::UnexpectedShape(
                                        "Chat tool result has no unanswered call",
                                    ))?;
                                let (id, _) =
                                    pending_batch.remove(pos).expect("position in bounds");
                                let kind = pending_calls.remove(&id).ok_or(
                                    DialectError::UnexpectedShape(
                                        "Chat tool result has no unanswered call",
                                    ),
                                )?;
                                (id, kind)
                            }
                            None => {
                                // Omitted or null `tool_call_id` pairs FIFO with the
                                // immediately preceding assistant tool-call batch.
                                let (id, _) = pending_batch.pop_front().ok_or(
                                    DialectError::UnexpectedShape(
                                        "Chat tool result has no unanswered call",
                                    ),
                                )?;
                                let kind = pending_calls.remove(&id).ok_or(
                                    DialectError::UnexpectedShape(
                                        "Chat tool result has no unanswered call",
                                    ),
                                )?;
                                (id, kind)
                            }
                        }
                    };
                let (content, is_error) = decode_chat_tool_content(message.content, &msg_path);
                items.push(IrInputItem::ToolResult(IrToolResult {
                    call_id,
                    kind,
                    execution_is_client: true,
                    is_error,
                    content,
                    cache_control: None,
                    source_path: msg_path,
                }));
            }
            _ => {
                if let Some(content) = message.content
                    && let Some(item) = decode_chat_user_message(content, msg_path)
                {
                    items.push(item);
                }
            }
        }
    }

    let mut tools = decode_chat_tools(req.tools.clone(), req.functions);
    let mut has_web_search = tools
        .iter()
        .any(|tool| matches!(tool.kind, IrToolKind::WebSearch { .. }));
    let opts = crate::web_search::chat_options(req.extra.get("web_search_options"), has_web_search)
        .map_err(|_| DialectError::UnexpectedShape("invalid web search controls"))?;
    let synthesized_search_tool = opts.map(crate::web_search::chat_search_tool);
    if let Some(raw) = &synthesized_search_tool {
        has_web_search = true;
        tools.push(IrTool {
            kind: IrToolKind::WebSearch { raw: raw.clone() },
            cache_control: None,
            has_server_callers: false,
            invalid_strict: false,
            source_path: "/web_search_options".to_owned(),
        });
    }
    let web_search = has_web_search.then(|| {
        let mut raw_tools = req.tools;
        if let Some(tool) = synthesized_search_tool {
            raw_tools.push(tool);
        }
        IrWebSearch {
            raw_tools,
            raw_tool_choice: req.tool_choice.clone(),
        }
    });
    let tool_choice = req
        .tool_choice
        .or(req.function_call)
        .as_ref()
        .map(decode_chat_tool_choice);

    let effort = req.reasoning_effort.or_else(|| {
        req.extra
            .get("reasoning")
            .and_then(|value| value.get("effort"))
            .and_then(Value::as_str)
            .filter(|effort| !effort.is_empty())
            .map(str::to_owned)
    });
    let thinking = effort.map(|effort| IrThinkingRequest {
        mode: IrThinkingMode::Effort(effort),
        summary_requested: false,
        display: None,
    });

    let top_logprobs = req
        .extra
        .get("top_logprobs")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0);
    let logprobs_flag = req
        .extra
        .get("logprobs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|opts| opts.get("include_usage"))
        .and_then(Value::as_bool);
    let openai_controls = IrOpenAiControls {
        disable_storage: req.extra.get("store").and_then(Value::as_bool) == Some(false),
        user: req
            .extra
            .get("user")
            .and_then(Value::as_str)
            .map(str::to_owned),
        prompt_cache_key: req
            .extra
            .get("prompt_cache_key")
            .and_then(Value::as_str)
            .map(str::to_owned),
        prompt_cache_retention: req
            .extra
            .get("prompt_cache_retention")
            .and_then(Value::as_str)
            .map(str::to_owned),
        verbosity: req
            .extra
            .get("verbosity")
            .and_then(Value::as_str)
            .map(str::to_owned),
        top_logprobs,
        include_output_logprobs: top_logprobs.is_some() || logprobs_flag,
        include_usage,
        passthrough_extra: {
            let mut extra = req.extra.clone();
            extra.remove("web_search_options");
            extra
        },
    };

    let sampling = IrSampling {
        presence_penalty: req.extra.get("presence_penalty").and_then(Value::as_f64),
        frequency_penalty: req.extra.get("frequency_penalty").and_then(Value::as_f64),
        max_tokens: req.max_completion_tokens.or(req.max_tokens),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req
            .extra
            .get("top_k")
            .and_then(Value::as_i64)
            .filter(|k| *k > 0),
        stop_sequences: decode_chat_stop_sequences(req.extra.get("stop")),
        parallel_tool_calls: req.parallel_tool_calls,
        max_tool_calls: crate::web_search::call_limit(req.extra.get("max_tool_calls")),
        candidate_count: None,
        service_tier: req.service_tier,
    };

    let output_format = req.response_format.map(decode_chat_response_format);

    Ok(IrRequest {
        source: Dialect::OpenAiChatCompletions,
        model: req.model,
        system: Vec::new(),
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
        extra_controls: IrExtraControls {
            deferred_rejection: unsupported_chat_control(&req.extra)
                .map(|path| (path.to_owned(), ConversionCode::UnsupportedControl)),
            ..Default::default()
        },
        web_search,
        requested,
    })
}

/// Identify Chat controls whose semantics cannot be translated.
pub(crate) fn unsupported_chat_control(
    extra: &serde_json::Map<String, Value>,
) -> Option<&'static str> {
    if extra
        .get("n")
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 1)
    {
        return Some("/n");
    }
    if extra
        .get("modalities")
        .and_then(Value::as_array)
        .is_some_and(|modes| modes.iter().any(|mode| mode != "text"))
    {
        return Some("/modalities");
    }
    if extra
        .get("web_search_options")
        .is_some_and(|opts| !opts.is_null() && !crate::web_search::portable_chat_search(opts))
    {
        return Some("/web_search_options");
    }
    if extra.get("audio").is_some_and(|v| !v.is_null()) {
        return Some("/audio");
    }
    // Only the documented small-bias band is a preference. Token IDs are
    // tokenizer-specific, so do not project even a weak bias onto another model.
    if let Some(bias) = extra.get("logit_bias").filter(|v| !v.is_null())
        && !bias.as_object().is_some_and(|map| {
            map.values()
                .all(|v| v.as_f64().is_some_and(|n| n.abs() <= 1.0))
        })
    {
        return Some("/logit_bias");
    }
    None
}

fn decode_chat_stop_sequences(value: Option<&Value>) -> Option<Vec<String>> {
    match value? {
        Value::String(stop) => (!stop.is_empty()).then(|| vec![stop.clone()]),
        Value::Array(stops) => {
            let stops: Vec<String> = stops
                .iter()
                .filter_map(Value::as_str)
                .filter(|stop| !stop.is_empty())
                .map(str::to_owned)
                .collect();
            (!stops.is_empty()).then_some(stops)
        }
        _ => None,
    }
}

fn decode_chat_response_format(format: Value) -> IrOutputFormat {
    let Some(object) = format.as_object() else {
        return IrOutputFormat::Invalid {
            source_path: "/response_format".to_owned(),
            code: ConversionCode::UnsupportedControl,
        };
    };
    match object.get("type").and_then(Value::as_str) {
        Some("text") => IrOutputFormat::Text,
        Some("json_object") => IrOutputFormat::JsonObject,
        Some("json_schema") => {
            let Some(inner) = object.get("json_schema").and_then(Value::as_object) else {
                return IrOutputFormat::Invalid {
                    source_path: "/response_format".to_owned(),
                    code: ConversionCode::InvalidRequest,
                };
            };
            let Some(schema) = inner.get("schema").cloned() else {
                return IrOutputFormat::Invalid {
                    source_path: "/response_format/json_schema/schema".to_owned(),
                    code: ConversionCode::InvalidRequest,
                };
            };
            let mut extra = inner.clone();
            let name = extra
                .remove("name")
                .and_then(|v| v.as_str().map(str::to_owned));
            let strict = extra
                .remove("strict")
                .and_then(|v| v.as_bool())
                .or(Some(false));
            extra.remove("schema");
            IrOutputFormat::JsonSchema {
                name,
                schema,
                strict,
                extra,
            }
        }
        _ => IrOutputFormat::Invalid {
            source_path: "/response_format".to_owned(),
            code: ConversionCode::UnsupportedControl,
        },
    }
}

fn decode_chat_message(role: IrRole, content: &ChatContent, path: &str) -> Option<IrInputItem> {
    if let ChatContent::Parts(parts) = content
        && parts.iter().any(|part| {
            part.get("cache_control").is_some()
                && part
                    .get("text")
                    .or_else(|| part.get("input_text"))
                    .is_some_and(Value::is_string)
        })
    {
        let decoded_parts: Vec<IrContentPart> = parts
            .iter()
            .filter_map(|part| {
                let text = part
                    .get("text")
                    .or_else(|| part.get("input_text"))?
                    .as_str()?;
                let cache_control = part.get("cache_control").cloned();
                Some(IrContentPart::Text {
                    text: text.to_owned(),
                    cache_control,
                })
            })
            .collect();
        return Some(IrInputItem::Message {
            role,
            parts: decoded_parts,
            preserve_empty_text: true,
            was_plain_text: false,
            source_path: path.to_owned(),
        });
    }
    let text = content.text();
    if role == IrRole::Assistant && text.is_empty() {
        return None;
    }
    Some(IrInputItem::Message {
        role,
        parts: vec![IrContentPart::Text {
            text,
            cache_control: None,
        }],
        preserve_empty_text: false,
        was_plain_text: true,
        source_path: path.to_owned(),
    })
}

fn chat_parts_has_non_text(parts: &[Value]) -> bool {
    parts.iter().any(|part| {
        let Some(object) = part.as_object() else {
            return false;
        };
        !matches!(
            object.get("type").and_then(Value::as_str),
            Some("text" | "input_text") | None
        )
    })
}

fn decode_chat_tool_content(
    content: Option<ChatContent>,
    msg_path: &str,
) -> (IrToolResultContent, bool) {
    match content {
        Some(ChatContent::Parts(parts)) if chat_parts_has_non_text(&parts) => {
            let (mut decoded, _) = decode_chat_content_parts(parts, msg_path);
            let mut is_error = false;
            if let Some(IrContentPart::Text { text, .. }) = decoded.first_mut()
                && text.starts_with(TOOL_ERROR_PREFIX)
            {
                text.drain(..TOOL_ERROR_PREFIX.len());
                is_error = true;
                if text.is_empty() {
                    decoded.remove(0);
                }
            }
            (
                IrToolResultContent::Parts {
                    parts: decoded,
                    raw_parts: None,
                    empty_placeholder: false,
                },
                is_error,
            )
        }
        other => {
            let mut raw_output = match other {
                Some(ChatContent::Text(text)) => text,
                Some(content) => content.text(),
                None => String::new(),
            };
            let is_error = if raw_output.starts_with(TOOL_ERROR_PREFIX) {
                raw_output.drain(..TOOL_ERROR_PREFIX.len());
                true
            } else {
                false
            };
            (
                IrToolResultContent::Text {
                    text: raw_output,
                    empty_placeholder: false,
                },
                is_error,
            )
        }
    }
}

fn decode_chat_content_parts(parts: Vec<Value>, path: &str) -> (Vec<IrContentPart>, bool) {
    let mut decoded = Vec::with_capacity(parts.len());
    let mut has_cache_control = false;
    for (idx, part) in parts.into_iter().enumerate() {
        if !part.is_object() {
            continue;
        }
        if part.get("cache_control").is_some() {
            has_cache_control = true;
        }
        let part_path = format!("{path}/content/{idx}");
        if matches!(
            part.get("type").and_then(Value::as_str),
            Some("file" | "input_file" | "input_audio" | "audio_url")
        ) {
            decoded.push(crate::dialects::responses::codec::decode_responses_part(
                part, part_path,
            ));
            continue;
        }
        let Value::Object(mut object) = part else {
            continue;
        };
        let cache_control = object.remove("cache_control");
        match object.get("type").and_then(Value::as_str) {
            Some("text" | "input_text") => {
                let text = match object.remove("text") {
                    Some(Value::String(text)) => Some(text),
                    _ => match object.remove("input_text") {
                        Some(Value::String(text)) => Some(text),
                        _ => None,
                    },
                };
                if let Some(text) = text.filter(|text| !text.is_empty() || cache_control.is_some())
                {
                    decoded.push(IrContentPart::Text {
                        text,
                        cache_control,
                    });
                }
            }
            Some("image_url" | "input_image") => {
                let Some(image_url) = object.remove("image_url") else {
                    continue;
                };
                let (url, nested_detail) = match image_url {
                    Value::String(url) => (url, None),
                    Value::Object(mut obj) => {
                        let Some(Value::String(url)) = obj.remove("url") else {
                            continue;
                        };
                        let detail = match obj.remove("detail") {
                            Some(Value::String(detail)) => Some(detail),
                            _ => None,
                        };
                        (url, detail)
                    }
                    _ => continue,
                };
                let source = crate::dialects::responses::codec::decode_media_uri_owned(url);
                if matches!(source, IrMediaSource::Invalid { .. }) {
                    continue;
                }
                let detail = match object.remove("detail") {
                    Some(Value::String(detail)) => Some(detail),
                    _ => nested_detail,
                };
                decoded.push(IrContentPart::Media(IrMedia {
                    kind: IrMediaKind::Image { detail },
                    source,
                    cache_control,
                    source_path: part_path,
                }));
            }
            _ => {
                decoded.push(IrContentPart::Unsupported {
                    source_path: part_path,
                });
            }
        }
    }
    (decoded, has_cache_control)
}

fn decode_chat_user_message(content: ChatContent, path: String) -> Option<IrInputItem> {
    match content {
        ChatContent::Text(text) if !text.is_empty() => Some(IrInputItem::Message {
            role: IrRole::User,
            parts: vec![IrContentPart::Text {
                text,
                cache_control: None,
            }],
            preserve_empty_text: false,
            was_plain_text: true,
            source_path: path,
        }),
        ChatContent::Text(_) => None,
        ChatContent::Parts(parts) => {
            let (decoded, has_cache_control) = decode_chat_content_parts(parts, &path);
            if decoded.is_empty() {
                return None;
            }
            Some(IrInputItem::Message {
                role: IrRole::User,
                parts: decoded,
                preserve_empty_text: has_cache_control,
                was_plain_text: false,
                source_path: path,
            })
        }
    }
}

/// A message, and the call in it. Without a call it is a result.
type IdPosition = (usize, Option<usize>);

struct ChatReplay<'a> {
    target: Dialect,
    options: &'a RequestOptions,
}

impl ChatReplay<'_> {
    fn unresolved(&self, path: &str, field: &str) -> DialectError {
        crate::diagnostics::ConversionDiagnostic::rejected(
            Dialect::OpenAiChatCompletions,
            self.target,
            format!("{path}/{field}"),
            ConversionCode::UnresolvedHistory,
        )
        .into()
    }

    /// The IDs that change when their signatures go into a field of their own.
    /// Two calls never get the same ID, and results follow their calls.
    fn own_ids(&self, messages: &[Message]) -> Result<HashMap<IdPosition, String>> {
        let ids = messages.iter().enumerate().flat_map(|(at, message)| {
            let calls = message.tool_calls.iter().enumerate();
            let calls = calls.filter_map(move |(index, call)| {
                Some(((at, Some(index)), call.get("id")?.as_str()?, true))
            });
            let result = message.tool_call_id.as_deref();
            calls.chain(result.map(|id| ((at, None), id, false)))
        });
        // A blank ID counts as none, and position decides.
        let ids = ids.filter(|(_, id, _)| !id.trim().is_empty()).collect();
        match crate::reasoning::unsigned_chat_ids(ids) {
            Ok(renamed) => Ok(renamed.into_iter().collect()),
            Err((at, _)) => Err(self.unresolved(&format!("/messages/{at}"), "tool_call_id")),
        }
    }

    fn resolve(
        &self,
        carrier: crate::reasoning::ParsedChatGeminiSig<'_>,
        path: &str,
        field: &str,
    ) -> Result<Option<String>> {
        use crate::reasoning::ParsedChatGeminiSig;
        if self.target == Dialect::GeminiGenerateContent {
            let sig = match carrier {
                ParsedChatGeminiSig::Kept { key, .. } => {
                    self.options.resolved_gemini_signatures.get(key).cloned()
                }
                ParsedChatGeminiSig::Inline { signature, .. } => Some(signature),
                ParsedChatGeminiSig::Unsigned => None,
            };
            if sig.as_ref().is_some_and(|s| !s.is_empty()) {
                return Ok(sig);
            }
        }
        if self.options.may_omit_signatures() {
            Ok(None)
        } else {
            Err(self.unresolved(path, field))
        }
    }

    fn text(&self, raw: Option<&Value>, path: &str) -> Result<(Option<String>, Option<Value>)> {
        let Some(raw) = raw else {
            return Ok((None, None));
        };
        let Some(entries) = raw.as_array() else {
            return Ok((None, Some(raw.clone())));
        };
        let mut signature = None;
        let mut kept = Vec::with_capacity(entries.len());
        for entry in entries {
            if let Some(obj) = entry.as_object()
                && crate::reasoning::is_chat_gemini_text_sig_entry(obj)
            {
                let data = entry["data"].as_str().unwrap_or_default();
                if let Some(sig) = self.resolve(
                    crate::reasoning::parse_chat_text_sig_carrier(data),
                    path,
                    "reasoning_details",
                )? {
                    if signature.is_some() && !self.options.may_omit_signatures() {
                        return Err(self.unresolved(path, "reasoning_details"));
                    }
                    signature = Some(sig);
                }
            } else {
                kept.push(entry.clone());
            }
        }
        let remaining = (!kept.is_empty()).then_some(Value::Array(kept));
        if signature.is_some()
            && !self.options.may_omit_signatures()
            && remaining.as_ref().is_some_and(|v| {
                crate::reasoning::opaque_reasoning_materials(v)
                    .next()
                    .is_some()
            })
        {
            return Err(self.unresolved(path, "reasoning_details"));
        }
        Ok((signature, remaining))
    }

    fn tool(&self, call: &Value, path: &str) -> Result<(Option<String>, Option<String>)> {
        use crate::reasoning::ParsedChatGeminiSig;
        let mut signature = None;
        let mut id = call
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty());
        if let Some(raw) = id {
            let carrier = crate::reasoning::parse_chat_signed_id(raw);
            if let ParsedChatGeminiSig::Kept { own_id, .. }
            | ParsedChatGeminiSig::Inline { own_id, .. } = carrier
            {
                id = Some(own_id);
                signature = self.resolve(carrier, path, "id")?;
            }
        }
        if let Some(extra) =
            crate::reasoning::extract_google_extra_signature(call.get("extra_content"))
        {
            if !self.options.may_omit_signatures()
                && (self.target != Dialect::GeminiGenerateContent
                    || signature.as_deref().is_some_and(|s| s != extra))
            {
                return Err(self.unresolved(path, "extra_content/google/thought_signature"));
            }
            if self.target == Dialect::GeminiGenerateContent {
                signature = Some(extra.to_owned());
            }
        }
        Ok((id.map(str::to_owned), signature))
    }
}

fn decode_chat_tool_call(
    call: Value,
    msg_idx: usize,
    call_idx: usize,
    path: String,
    used_call_ids: &mut HashSet<String>,
    identity: (Option<String>, Option<String>),
) -> Option<(IrToolCall, bool)> {
    let obj = call.as_object()?;
    let (explicit_id, parsed_sig) = identity;
    let thought_signature = parsed_sig.map(IrCallSignature::Gemini);
    let thought_signature_path = thought_signature
        .as_ref()
        .map(|_| format!("{path}/extra_content/google/thought_signature"));
    if obj.get("type").and_then(Value::as_str) == Some("custom") {
        let custom = obj.get("custom").and_then(Value::as_object).unwrap_or(obj);
        let name = custom.get("name").and_then(Value::as_str)?.to_owned();
        let input = custom
            .get("input")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let (call_id, synthesized) = match explicit_id {
            Some(id) => (id, false),
            None => (
                deterministic_chat_call_id(
                    msg_idx,
                    call_idx,
                    IrToolCallKind::Custom,
                    &name,
                    &input,
                    used_call_ids,
                ),
                true,
            ),
        };
        return Some((
            IrToolCall {
                call_id,
                name,
                namespace: None,
                kind: IrToolCallKind::Custom,
                arguments: IrToolArguments::RawText(input),
                execution_is_client: true,
                thought_signature,
                thought_signature_path,
                cache_control: None,
                source_path: path,
            },
            synthesized,
        ));
    }
    let function = obj.get("function").and_then(Value::as_object)?;
    let name = function.get("name").and_then(Value::as_str)?.to_owned();
    let arguments = function
        .get("arguments")
        .and_then(Value::as_str)
        .unwrap_or("{}")
        .to_owned();
    let (call_id, synthesized) = match explicit_id {
        Some(id) => (id, false),
        None => (
            deterministic_chat_call_id(
                msg_idx,
                call_idx,
                IrToolCallKind::Function,
                &name,
                &arguments,
                used_call_ids,
            ),
            true,
        ),
    };
    Some((
        IrToolCall {
            call_id,
            name,
            namespace: None,
            kind: IrToolCallKind::Function,
            arguments: IrToolArguments::JsonString(arguments),
            execution_is_client: true,
            thought_signature,
            thought_signature_path,
            cache_control: None,
            source_path: path,
        },
        synthesized,
    ))
}

/// Synthesizes a deterministic position- and payload-bound tool call ID so
/// repeated turns replay identical history bytes and preserve prompt caching.
fn deterministic_chat_call_id(
    msg_idx: usize,
    call_idx: usize,
    kind: IrToolCallKind,
    name: &str,
    arguments: &str,
    used_call_ids: &mut HashSet<String>,
) -> String {
    use sha2::{Digest as _, Sha256};
    use std::fmt::Write as _;

    let mut hasher = Sha256::new();
    hasher.update(msg_idx.to_string().as_bytes());
    hasher.update(b".");
    hasher.update(call_idx.to_string().as_bytes());
    hasher.update(b"\0");
    hasher.update(match kind {
        IrToolCallKind::Function => b"function".as_slice(),
        IrToolCallKind::Custom => b"custom".as_slice(),
        IrToolCallKind::ToolSearch => b"tool_search".as_slice(),
    });
    hasher.update(b"\0");
    hasher.update(name.as_bytes());
    hasher.update(b"\0");
    hasher.update(arguments.as_bytes());
    let digest = hasher.finalize();

    let mut base = String::with_capacity(5 + 24);
    base.push_str("call_");
    for byte in &digest[..12] {
        let _ = write!(&mut base, "{byte:02x}");
    }
    if used_call_ids.insert(base.clone()) {
        return base;
    }
    for suffix in 1_u64.. {
        let candidate = format!("{base}_{suffix}");
        if used_call_ids.insert(candidate.clone()) {
            return candidate;
        }
    }
    unreachable!("u64 suffix space cannot be exhausted")
}

fn decode_legacy_function_call(call: Value, call_id: String, path: String) -> Option<IrToolCall> {
    let obj = call.as_object()?;
    let name = obj.get("name").and_then(Value::as_str)?.to_owned();
    let arguments = obj
        .get("arguments")
        .and_then(Value::as_str)
        .unwrap_or("{}")
        .to_owned();
    Some(IrToolCall {
        call_id,
        name,
        namespace: None,
        kind: IrToolCallKind::Function,
        arguments: IrToolArguments::JsonString(arguments),
        execution_is_client: true,
        thought_signature: None,
        thought_signature_path: None,
        cache_control: None,
        source_path: path,
    })
}

fn decode_chat_tools(tools: Vec<Value>, functions: Vec<Value>) -> Vec<IrTool> {
    if !tools.is_empty() {
        return tools
            .into_iter()
            .enumerate()
            .map(|(index, tool)| decode_one_chat_tool(tool, format!("/tools/{index}")))
            .collect();
    }
    functions
        .into_iter()
        .enumerate()
        .filter_map(|(index, function)| {
            let obj = function.as_object()?;
            let path = format!("/functions/{index}");
            let name = obj.get("name").and_then(Value::as_str)?.to_owned();
            Some(IrTool {
                kind: IrToolKind::Function {
                    name,
                    namespace: None,
                    description: obj
                        .get("description")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    parameters: obj.get("parameters").cloned(),
                    strict: obj.get("strict").and_then(Value::as_bool),
                },
                cache_control: None,
                has_server_callers: false,
                invalid_strict: obj
                    .get("strict")
                    .is_some_and(|v| !v.is_null() && !v.is_boolean()),
                source_path: path,
            })
        })
        .collect()
}

fn decode_one_chat_tool(tool: Value, path: String) -> IrTool {
    let Some(object) = tool.as_object() else {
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
    };
    if object.get("type").and_then(Value::as_str) == Some("custom") {
        let custom = object
            .get("custom")
            .and_then(Value::as_object)
            .unwrap_or(object);
        let Some(name) = custom
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.trim().is_empty())
            .map(str::to_owned)
        else {
            return IrTool {
                kind: IrToolKind::Unsupported {
                    invalid_shape: true,
                    invalid_field: Some("name"),
                },
                cache_control: None,
                has_server_callers: false,
                invalid_strict: false,
                source_path: path,
            };
        };
        let format = match custom.get("format").filter(|v| !v.is_null()) {
            None => IrCustomToolFormat::None,
            Some(fmt) if fmt.get("type").and_then(Value::as_str) == Some("text") => {
                IrCustomToolFormat::Text
            }
            Some(fmt) if fmt.get("type").and_then(Value::as_str) == Some("grammar") => {
                let inner = fmt
                    .get("grammar")
                    .and_then(Value::as_object)
                    .or_else(|| fmt.as_object());
                match (
                    inner.and_then(|g| g.get("syntax")).and_then(Value::as_str),
                    inner
                        .and_then(|g| g.get("definition"))
                        .and_then(Value::as_str),
                ) {
                    (Some(syntax), Some(definition))
                        if !syntax.trim().is_empty() && !definition.trim().is_empty() =>
                    {
                        IrCustomToolFormat::Grammar {
                            syntax: syntax.to_owned(),
                            definition: definition.to_owned(),
                        }
                    }
                    _ => IrCustomToolFormat::Unsupported,
                }
            }
            Some(_) => IrCustomToolFormat::Unsupported,
        };
        let cache_control = object
            .get("cache_control")
            .or_else(|| custom.get("cache_control"))
            .filter(|v| !v.is_null())
            .cloned();
        return IrTool {
            kind: IrToolKind::Custom {
                name,
                description: custom
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                format,
                strict: custom.get("strict").and_then(Value::as_bool),
            },
            cache_control,
            has_server_callers: crate::tools::client::has_server_callers(&tool),
            invalid_strict: custom
                .get("strict")
                .is_some_and(|v| !v.is_null() && !v.is_boolean()),
            source_path: path,
        };
    }
    if crate::web_search::is_search_tool(&tool) {
        return IrTool {
            kind: IrToolKind::WebSearch { raw: tool },
            cache_control: None,
            has_server_callers: false,
            invalid_strict: false,
            source_path: path,
        };
    }
    if object.get("type").and_then(Value::as_str) != Some("function") {
        return IrTool {
            kind: IrToolKind::Unsupported {
                invalid_shape: false,
                invalid_field: None,
            },
            cache_control: None,
            has_server_callers: crate::tools::client::has_server_callers(&tool),
            invalid_strict: false,
            source_path: path,
        };
    }
    let Some(function) = object.get("function").and_then(Value::as_object) else {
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
    };
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.trim().is_empty())
        .map(str::to_owned);
    let Some(name) = name else {
        return IrTool {
            kind: IrToolKind::Unsupported {
                invalid_shape: true,
                invalid_field: Some("name"),
            },
            cache_control: None,
            has_server_callers: false,
            invalid_strict: false,
            source_path: path,
        };
    };
    let cache_control = object
        .get("cache_control")
        .or_else(|| function.get("cache_control"))
        .filter(|value| !value.is_null())
        .cloned();
    IrTool {
        kind: IrToolKind::Function {
            name,
            namespace: None,
            description: function
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_owned),
            parameters: function.get("parameters").cloned(),
            strict: function.get("strict").and_then(Value::as_bool),
        },
        cache_control,
        has_server_callers: crate::tools::client::has_server_callers(&tool),
        invalid_strict: function
            .get("strict")
            .is_some_and(|v| !v.is_null() && !v.is_boolean()),
        source_path: path,
    }
}

fn decode_chat_allowed_selector(selector: &Value, path: &str) -> Option<IrToolSelector> {
    let object = selector.as_object()?;
    match object.get("type").and_then(Value::as_str) {
        Some("function") => {
            if let Some(function) = object.get("function").and_then(Value::as_object) {
                if object
                    .keys()
                    .any(|key| !matches!(key.as_str(), "type" | "function"))
                {
                    return None;
                }
                let name = function
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|n| !n.trim().is_empty())?
                    .to_owned();
                return Some(IrToolSelector {
                    kind: IrToolCallKind::Function,
                    name,
                    namespace: None,
                    source_path: path.to_owned(),
                });
            }
            if object
                .keys()
                .any(|key| !matches!(key.as_str(), "type" | "name" | "namespace"))
            {
                return None;
            }
            let name = object
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.trim().is_empty())?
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
                kind: IrToolCallKind::Function,
                name,
                namespace,
                source_path: path.to_owned(),
            })
        }
        Some("custom") => {
            if let Some(custom) = object.get("custom").and_then(Value::as_object) {
                if object
                    .keys()
                    .any(|key| !matches!(key.as_str(), "type" | "custom"))
                {
                    return None;
                }
                let name = custom
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|n| !n.trim().is_empty())?
                    .to_owned();
                return Some(IrToolSelector {
                    kind: IrToolCallKind::Custom,
                    name,
                    namespace: None,
                    source_path: path.to_owned(),
                });
            }
            if object
                .keys()
                .any(|key| !matches!(key.as_str(), "type" | "name"))
            {
                return None;
            }
            let name = object
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.trim().is_empty())?
                .to_owned();
            Some(IrToolSelector {
                kind: IrToolCallKind::Custom,
                name,
                namespace: None,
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

fn decode_chat_tool_choice(choice: &Value) -> IrToolChoice {
    if let Some(s) = choice.as_str() {
        return match s {
            "auto" => IrToolChoice::Auto,
            "none" => IrToolChoice::None,
            "required" => IrToolChoice::Required,
            _ => IrToolChoice::Invalid {
                source_path: "tool_choice".to_owned(),
            },
        };
    }
    if let Some(obj) = choice.as_object() {
        if obj.get("type").and_then(Value::as_str) == Some("allowed_tools") {
            let (body, path_prefix) =
                if let Some(nested) = obj.get("allowed_tools").and_then(Value::as_object) {
                    if obj
                        .keys()
                        .any(|key| !matches!(key.as_str(), "type" | "allowed_tools"))
                        || nested
                            .keys()
                            .any(|key| !matches!(key.as_str(), "mode" | "tools"))
                    {
                        return IrToolChoice::Invalid {
                            source_path: "tool_choice".to_owned(),
                        };
                    }
                    (nested, "tool_choice.allowed_tools")
                } else {
                    if obj
                        .keys()
                        .any(|key| !matches!(key.as_str(), "type" | "mode" | "tools"))
                    {
                        return IrToolChoice::Invalid {
                            source_path: "tool_choice".to_owned(),
                        };
                    }
                    (obj, "tool_choice")
                };
            let mode = match body.get("mode").and_then(Value::as_str) {
                Some("auto") => IrAllowedToolsMode::Auto,
                Some("required") => IrAllowedToolsMode::Required,
                _ => {
                    return IrToolChoice::Invalid {
                        source_path: format!("{path_prefix}.mode"),
                    };
                }
            };
            let Some(raw_selectors) = body.get("tools").and_then(Value::as_array) else {
                return IrToolChoice::Invalid {
                    source_path: format!("{path_prefix}.tools"),
                };
            };
            let mut selectors = Vec::with_capacity(raw_selectors.len());
            for (index, selector) in raw_selectors.iter().enumerate() {
                let selector_path = format!("{path_prefix}.tools[{index}]");
                match decode_chat_allowed_selector(selector, &selector_path) {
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
        if obj.get("type").and_then(Value::as_str) == Some("custom")
            && let Some(name) = obj
                .get("custom")
                .and_then(Value::as_object)
                .and_then(|c| c.get("name"))
                .or_else(|| obj.get("name"))
                .and_then(Value::as_str)
                .filter(|n| !n.trim().is_empty())
        {
            return IrToolChoice::Specific(IrToolSelector {
                kind: IrToolCallKind::Custom,
                name: name.to_owned(),
                namespace: None,
                source_path: "tool_choice".to_owned(),
            });
        }
        if obj.get("type").and_then(Value::as_str) == Some("function")
            && let Some(name) = obj
                .get("function")
                .and_then(Value::as_object)
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .filter(|n| !n.trim().is_empty())
        {
            return IrToolChoice::Specific(IrToolSelector {
                kind: IrToolCallKind::Function,
                name: name.to_owned(),
                namespace: None,
                source_path: "tool_choice".to_owned(),
            });
        }
        if obj.get("type").is_none()
            && let Some(name) = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.trim().is_empty())
        {
            return IrToolChoice::Specific(IrToolSelector {
                kind: IrToolCallKind::Function,
                name: name.to_owned(),
                namespace: None,
                source_path: "tool_choice".to_owned(),
            });
        }
    }
    IrToolChoice::Invalid {
        source_path: "tool_choice".to_owned(),
    }
}
