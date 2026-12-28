//! OpenAI Responses buffered response ↔ Neutral IR codec.

use serde_json::{Map, Value, json};

use crate::{
    Dialect, DialectError, Result,
    dialects::responses::{
        self, Item, KnownItem, MessageContent, is_server_side_custom_tool_call,
        normalizer::{json_timestamp_u64, unix_timestamp},
        terminal::{
            ResponsesTerminalKind, classify_responses_terminal, is_statusless_request_error,
        },
    },
    ir::{
        IrAnnotation, IrCallSignature, IrOutputItem, IrOutputPart, IrOutputToolCall,
        IrReasoningReplay, IrResponse, IrStopReason, IrTerminalError, IrUsage, IrWebSearchHit,
        TOOL_SEARCH_PROXY_NAME, restored_tool_output_item,
    },
    tools::arguments::{INCOMPLETE, is_unfinished},
    translate::ResponseTranslator,
};

use super::{custom_arguments, string_extra, summary_text};

pub(crate) fn decode_response(
    value: Value,
    text_limit: usize,
    projection: crate::translate::ReplayProjection,
) -> Result<IrResponse> {
    let statusless_request_error = is_statusless_request_error(&value);
    let terminal =
        classify_responses_terminal(&value).filter(|t| t.kind != ResponsesTerminalKind::Incomplete);
    // Check presence before deserializing the response, whose counts default to zero.
    let mut tokens = responses::ReportedTokens::default();
    if let Some(usage) = value.get("usage") {
        tokens.observe(usage);
    }
    let resp: responses::Response = serde_json::from_value(value)
        .map_err(|_| DialectError::UnexpectedShape("responses response"))?;

    let created_at = resp.extra.get("created_at").and_then(json_timestamp_u64);
    let service_tier = resp
        .extra
        .get("service_tier")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);

    let stops_early = resp.status == INCOMPLETE || resp.status == "failed" || terminal.is_some();
    let mut outputs = Vec::new();
    let mut has_tool_call = false;
    for item in resp.output {
        if projection.is_strict()
            && let Some(field) = item.unmapped_replay()
        {
            projection.unrepresentable(format!("/output/{field}"))?;
        }
        match item {
            Item::Known(KnownItem::Message { content, .. }) => {
                let parts = match content {
                    MessageContent::Text(text) => vec![IrOutputPart::Text {
                        text,
                        annotations: Vec::new(),
                        logprobs: None,
                    }],
                    MessageContent::Parts(raw_parts) => {
                        let mut out_parts = Vec::new();
                        for part in raw_parts {
                            let kind = part.get("type").and_then(Value::as_str);
                            if kind == Some("refusal") {
                                if let Some(refusal) = part.get("refusal").and_then(Value::as_str) {
                                    out_parts.push(IrOutputPart::Refusal(refusal.to_owned()));
                                }
                                continue;
                            }
                            let text = part.get("text").and_then(Value::as_str).map(str::to_owned);
                            let annotations = part
                                .get("annotations")
                                .and_then(Value::as_array)
                                .map(|arr| {
                                    arr.iter()
                                        .cloned()
                                        .map(|raw| IrAnnotation { raw })
                                        .collect::<Vec<_>>()
                                })
                                .unwrap_or_default();
                            let logprobs = (kind == Some("output_text"))
                                .then(|| part.get("logprobs").and_then(Value::as_array).cloned())
                                .flatten();
                            if let Some(text) = text {
                                out_parts.push(IrOutputPart::Text {
                                    text,
                                    annotations,
                                    logprobs,
                                });
                            } else if let Some(refusal) =
                                part.get("refusal").and_then(Value::as_str)
                            {
                                out_parts.push(IrOutputPart::Refusal(refusal.to_owned()));
                            }
                        }
                        out_parts
                    }
                };
                if !parts.is_empty() {
                    outputs.push(IrOutputItem::Message { parts });
                }
            }
            Item::Known(KnownItem::FunctionCall {
                call_id,
                name,
                arguments,
                extra,
            }) => {
                has_tool_call = true;
                let thought_signature =
                    projection.tool_signature(extra.get("thought_signature"))?;
                let status = string_extra(&extra, "status").or_else(|| {
                    (stops_early && is_unfinished(&arguments)).then(|| INCOMPLETE.to_owned())
                });
                outputs.push(IrOutputItem::ToolCall(IrOutputToolCall {
                    item_id: string_extra(&extra, "id"),
                    call_id,
                    name,
                    arguments,
                    thought_signature,
                    status,
                }));
            }
            Item::Known(KnownItem::Reasoning {
                summary,
                encrypted_content,
                extra,
            }) => {
                let mut text = summary.as_ref().map(summary_text).unwrap_or_default();
                if text.is_empty() {
                    text.extend(responses::visible_reasoning_parts(extra.get("content")));
                }
                let mut replay = None;
                if let Some(encoded) = encrypted_content
                    .as_deref()
                    .filter(|value| !value.is_empty())
                {
                    if let Some(details) =
                        crate::reasoning::decode_replay_with_limit(encoded, text_limit)?
                    {
                        replay = Some(IrReasoningReplay::ChatDetails(details));
                    } else if let Some(sig) = crate::reasoning::decode_gemini_signature(encoded)? {
                        replay = Some(IrReasoningReplay::GeminiSignature(sig));
                    } else {
                        replay = Some(IrReasoningReplay::ResponsesEncrypted(encoded.to_owned()));
                    }
                }
                if let Some(details) = extra.get("reasoning_details") {
                    replay = Some(IrReasoningReplay::ChatDetails(details.clone()));
                }
                outputs.push(IrOutputItem::Reasoning {
                    summary: (!text.is_empty()).then_some(text),
                    replay,
                });
            }
            Item::Known(KnownItem::FunctionCallOutput { .. }) => {}
            Item::Unknown(raw) => {
                let raw_type = raw.get("type").and_then(Value::as_str);
                if raw_type == Some("custom_tool_call") {
                    if is_server_side_custom_tool_call(&raw) {
                        continue;
                    }
                    has_tool_call = true;
                    let call_id = raw
                        .get("call_id")
                        .or_else(|| raw.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let name = raw
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let input = raw.get("input").and_then(Value::as_str).unwrap_or_default();
                    let arguments = custom_arguments(&raw, input);
                    let thought_signature =
                        projection.tool_signature(raw.get("thought_signature"))?;
                    outputs.push(IrOutputItem::ToolCall(IrOutputToolCall {
                        item_id: raw.get("id").and_then(Value::as_str).map(str::to_owned),
                        call_id,
                        name,
                        arguments,
                        thought_signature,
                        status: raw.get("status").and_then(Value::as_str).map(str::to_owned),
                    }));
                    continue;
                }
                // The known item requires a `call_id`.
                if raw_type == Some("function_call") {
                    has_tool_call = true;
                    let text = |name: &str| raw.get(name).and_then(Value::as_str);
                    let arguments = text("arguments").unwrap_or_default().to_owned();
                    let status = text("status").map(str::to_owned).or_else(|| {
                        (stops_early && is_unfinished(&arguments)).then(|| INCOMPLETE.to_owned())
                    });
                    outputs.push(IrOutputItem::ToolCall(IrOutputToolCall {
                        item_id: text("id").map(str::to_owned),
                        call_id: text("call_id")
                            .or(text("id"))
                            .unwrap_or_default()
                            .to_owned(),
                        name: text("name").unwrap_or_default().to_owned(),
                        arguments,
                        thought_signature: projection
                            .tool_signature(raw.get("thought_signature"))?,
                        status,
                    }));
                    continue;
                }
                if raw_type == Some("tool_search_call") {
                    has_tool_call = true;
                    let call_id = raw
                        .get("call_id")
                        .or_else(|| raw.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let arguments = raw
                        .get("arguments")
                        .and_then(|v| serde_json::to_string(v).ok())
                        .unwrap_or_else(|| "{}".to_owned());
                    outputs.push(IrOutputItem::ToolCall(IrOutputToolCall {
                        item_id: raw.get("id").and_then(Value::as_str).map(str::to_owned),
                        call_id,
                        name: TOOL_SEARCH_PROXY_NAME.to_owned(),
                        arguments,
                        thought_signature: None,
                        status: raw.get("status").and_then(Value::as_str).map(str::to_owned),
                    }));
                    continue;
                }
                let search_id = crate::web_search::responses_search_id(&raw).map(str::to_owned);
                let structured = crate::web_search::responses_search_structured(&raw);
                let rendered = crate::web_search::responses_search_text(&raw);
                let failed = crate::web_search::responses_search_failed(&raw);
                if let Some((query, hits)) = structured {
                    outputs.push(IrOutputItem::WebSearch {
                        id: search_id,
                        query,
                        hits,
                        failed,
                        rendered_text: rendered,
                    });
                } else if let Some(rendered) = rendered {
                    outputs.push(IrOutputItem::WebSearch {
                        id: search_id,
                        query: None,
                        hits: Vec::new(),
                        failed,
                        rendered_text: Some(rendered),
                    });
                } else if search_id.is_some() {
                    outputs.push(IrOutputItem::WebSearch {
                        id: search_id,
                        query: None,
                        hits: Vec::new(),
                        failed,
                        rendered_text: None,
                    });
                } else if let Some(text) = raw
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|t| !t.trim().is_empty())
                {
                    outputs.push(IrOutputItem::Message {
                        parts: vec![IrOutputPart::Text {
                            text: text.to_owned(),
                            annotations: Vec::new(),
                            logprobs: None,
                        }],
                    });
                }
            }
        }
    }

    let incomplete_reason = resp
        .extra
        .get("incomplete_details")
        .and_then(|details| details.get("reason"))
        .and_then(Value::as_str);

    let stop_reason = if resp.status == "failed" || terminal.is_some() {
        IrStopReason::Failed
    } else if resp.status == "incomplete" {
        if incomplete_reason == Some("content_filter") {
            IrStopReason::ContentFilter
        } else {
            IrStopReason::MaxTokens
        }
    } else if has_tool_call {
        IrStopReason::ToolUse
    } else {
        IrStopReason::EndTurn
    };

    let error = terminal.map(|t| IrTerminalError {
        code: t.code,
        error_type: None,
        message: t.message,
        statusless_request_error,
        raw_error: resp.extra.get("error").cloned(),
    });

    let usage = resp
        .usage
        .filter(|_| tokens.complete().is_some())
        .map(decode_responses_usage);

    Ok(IrResponse {
        id: resp.id,
        model: resp.model,
        created_at,
        outputs,
        stop_reason,
        stop_sequence: None,
        usage,
        service_tier,
        error,
    })
}

fn decode_responses_usage(usage: responses::Usage) -> IrUsage {
    let cache_read_tokens = usage
        .input_tokens_details
        .as_ref()
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64);
    let cache_creation_tokens = usage.cache_write_tokens();
    let cache_creation_5m_tokens = usage
        .cache_creation
        .as_ref()
        .and_then(|c| c.get("ephemeral_5m_input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_creation_1h_tokens = usage
        .cache_creation
        .as_ref()
        .and_then(|c| c.get("ephemeral_1h_input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write_tiers = usage
        .input_tokens_details
        .as_ref()
        .and_then(|d| d.get("cache_write_tokens_details"))
        .map(|raw| {
            let mut writes = koaiu_protocol::CacheWriteTiers::default();
            responses::observe_cache_write_tiers(&mut writes, raw);
            writes
        });
    let reasoning_tokens = usage
        .output_tokens_details
        .as_ref()
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64);
    let input_image_tokens = usage
        .input_tokens_details
        .as_ref()
        .and_then(|d| d.get("image_tokens"))
        .and_then(Value::as_u64);
    let output_image_tokens = usage
        .output_tokens_details
        .as_ref()
        .and_then(|d| d.get("image_tokens"))
        .and_then(Value::as_u64);
    let audio_input_tokens = usage
        .input_tokens_details
        .as_ref()
        .and_then(|d| d.get("audio_tokens"))
        .and_then(Value::as_u64);
    let audio_output_tokens = usage
        .output_tokens_details
        .as_ref()
        .and_then(|d| d.get("audio_tokens"))
        .and_then(Value::as_u64);
    IrUsage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        total_tokens: None,
        cache_read_tokens,
        cache_creation_tokens,
        cache_creation_5m_tokens,
        cache_creation_1h_tokens,
        cache_write_tiers,
        reasoning_tokens,
        input_image_tokens,
        output_image_tokens,
        audio_input_tokens,
        audio_output_tokens,
        tool_use_prompt_tokens: None,
        web_search_requests: None,
        web_fetch_requests: None,
    }
}

/// The `web_search_call` item for a search of another provider.
pub(crate) fn web_search_item(
    id: &str,
    query: &str,
    hits: &[IrWebSearchHit],
    failed: bool,
) -> Value {
    let queries = query.split("; ").map(str::trim).filter(|q| !q.is_empty());
    let sources = hits
        .iter()
        .map(|hit| json!({ "type": "url", "url": hit.url }));
    json!({
        "type": "web_search_call",
        "id": id,
        "status": if failed { "failed" } else { "completed" },
        "action": {
            "type": "search",
            "query": query,
            "queries": queries.collect::<Vec<_>>(),
            "sources": sources.collect::<Vec<_>>(),
        },
    })
}

pub(crate) fn encode_response(
    ir: IrResponse,
    source: Dialect,
    reply: &ResponseTranslator,
) -> Result<Value> {
    let created_at = ir
        .created_at
        .or(reply.options.response_created_at)
        .unwrap_or_else(unix_timestamp);

    let (status, incomplete_reason) = match ir.stop_reason {
        IrStopReason::Failed => ("failed", None),
        IrStopReason::MaxTokens => ("incomplete", Some("max_output_tokens")),
        IrStopReason::ContentFilter => ("incomplete", Some("content_filter")),
        IrStopReason::PauseTurn => ("incomplete", Some("pause_turn")),
        IrStopReason::EndTurn | IrStopReason::ToolUse | IrStopReason::Compaction => {
            ("completed", None)
        }
    };

    let mut output = Vec::new();
    let mut call_index = 0usize;
    let mut msg_index = 0usize;
    let mut rs_index = 0usize;
    for (item_idx, item) in ir.outputs.into_iter().enumerate() {
        match item {
            IrOutputItem::Message { parts } => {
                let mut content = Vec::new();
                for part in parts {
                    match part {
                        IrOutputPart::Text {
                            text,
                            annotations,
                            logprobs,
                        } => {
                            let anns: Vec<Value> = annotations.into_iter().map(|a| a.raw).collect();
                            let mut obj = json!({
                                "type": "output_text",
                                "text": text,
                                "annotations": anns,
                            });
                            if let Some(entries) = logprobs {
                                obj["logprobs"] = Value::Array(entries);
                            }
                            content.push(obj);
                        }
                        IrOutputPart::Refusal(refusal) => {
                            content.push(json!({ "type": "refusal", "refusal": refusal }));
                        }
                    }
                }
                let msg = json!({
                    "type": "message",
                    "id": format!("msg_{msg_index}"),
                    "role": "assistant",
                    "status": "completed",
                    "content": content,
                });
                msg_index += 1;
                output.push(msg);
            }
            IrOutputItem::Reasoning { summary, replay } => {
                let mut obj = Map::new();
                obj.insert("type".to_owned(), json!("reasoning"));
                if replay.is_some() && summary.is_none() {
                    let id = if rs_index == 0 && source == Dialect::OpenAiChatCompletions {
                        "rs_details".to_owned()
                    } else {
                        format!("rs_details_{rs_index}")
                    };
                    obj.insert("id".to_owned(), Value::String(id));
                } else {
                    obj.insert("id".to_owned(), Value::String(format!("rs_{rs_index}")));
                }
                rs_index += 1;
                if let Some(text) = summary {
                    obj.insert(
                        "summary".to_owned(),
                        json!([{ "type": "summary_text", "text": text }]),
                    );
                } else {
                    obj.insert("summary".to_owned(), json!([]));
                }
                match replay {
                    Some(IrReasoningReplay::GeminiSignature(sig)) => {
                        obj.insert(
                            "encrypted_content".to_owned(),
                            Value::String(crate::reasoning::encode_gemini_signature(&sig)),
                        );
                    }
                    Some(IrReasoningReplay::ChatDetails(details)) => {
                        if source == Dialect::AnthropicMessages {
                            obj.insert("reasoning_details".to_owned(), details);
                        } else {
                            obj.insert(
                                "encrypted_content".to_owned(),
                                Value::String(crate::reasoning::encode_replay(&details)),
                            );
                        }
                    }
                    Some(IrReasoningReplay::AnthropicSignature(sig))
                    | Some(IrReasoningReplay::ResponsesEncrypted(sig)) => {
                        obj.insert("encrypted_content".to_owned(), Value::String(sig));
                    }
                    None => {}
                }
                output.push(Value::Object(obj));
            }
            IrOutputItem::ToolCall(call) => {
                let default_id = if source == Dialect::OpenAiChatCompletions {
                    format!("fc_{call_index}")
                } else if source == Dialect::GeminiGenerateContent {
                    format!("fc_{}", call.call_id)
                } else {
                    format!("fc_{item_idx}")
                };
                call_index += 1;
                let item_id = call.item_id.unwrap_or(default_id);
                let status_str = call.status.as_deref().unwrap_or("completed");
                let has_restore = reply.return_context.restored_tool(&call.name).is_some();
                let mut item_val = if has_restore || source != Dialect::GeminiGenerateContent {
                    restored_tool_output_item(
                        &reply.return_context,
                        &call.name,
                        item_id,
                        &call.call_id,
                        call.arguments,
                        status_str,
                    )
                } else {
                    json!({
                        "type": "function_call",
                        "id": item_id,
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": call.arguments,
                        "status": status_str,
                    })
                };
                if let Some(IrCallSignature::Gemini(sig)) = call.thought_signature
                    && let Some(obj) = item_val.as_object_mut()
                {
                    obj.insert(
                        "thought_signature".to_owned(),
                        Value::String(crate::reasoning::encode_gemini_signature(&sig)),
                    );
                }
                output.push(item_val);
            }
            IrOutputItem::WebSearch {
                id,
                query,
                hits,
                failed,
                rendered_text,
            } => {
                if query.is_some() || !hits.is_empty() {
                    let ws_id = id.unwrap_or_else(|| format!("ws_{item_idx}"));
                    let query = query.unwrap_or_default();
                    output.push(web_search_item(&ws_id, &query, &hits, failed));
                } else if let Some(text) = rendered_text {
                    output.push(json!({
                        "type": "message",
                        "id": format!("msg_{msg_index}"),
                        "role": "assistant",
                        "status": "completed",
                        "content": [{ "type": "output_text", "text": text, "annotations": [] }],
                    }));
                    msg_index += 1;
                }
            }
        }
    }

    if output.is_empty() && source == Dialect::OpenAiChatCompletions {
        output.push(json!({
            "type": "message",
            "id": "msg_0",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "", "annotations": [] }],
            "status": "completed",
        }));
    }

    let mut response = json!({
        "id": ir.id,
        "object": "response",
        "model": ir.model,
        "status": status,
        "output": output,
        "created_at": created_at,
    });
    if let Some(error) = ir.error {
        response["error"] = error.raw_error.unwrap_or_else(|| {
            json!({
                "code": error.code,
                "message": error.message,
            })
        });
    } else if let Some(reason) = incomplete_reason {
        response["incomplete_details"] = json!({ "reason": reason });
    }
    if let Some(usage) = ir.usage {
        response["usage"] = encode_responses_usage(&usage, true);
    }
    if let Some(tier) = ir.service_tier {
        response["service_tier"] = Value::String(tier);
    }
    Ok(response)
}

pub(in crate::dialects::responses) fn encode_responses_usage(
    usage: &IrUsage,
    include_computed_total: bool,
) -> Value {
    let mut map = Map::new();
    map.insert("input_tokens".to_owned(), usage.input_tokens.into());
    map.insert("output_tokens".to_owned(), usage.output_tokens.into());
    let total = if include_computed_total {
        Some(
            usage
                .total_tokens
                .unwrap_or_else(|| usage.input_tokens.saturating_add(usage.output_tokens)),
        )
    } else {
        usage.total_tokens
    };
    if let Some(total) = total {
        map.insert("total_tokens".to_owned(), total.into());
    }
    if let Some(written) = usage.cache_creation_tokens {
        map.insert("cache_creation_input_tokens".to_owned(), written.into());
    }
    if usage.cache_creation_5m_tokens > 0 || usage.cache_creation_1h_tokens > 0 {
        let mut tiers = Map::new();
        if usage.cache_creation_5m_tokens > 0 {
            tiers.insert(
                "ephemeral_5m_input_tokens".to_owned(),
                usage.cache_creation_5m_tokens.into(),
            );
        }
        if usage.cache_creation_1h_tokens > 0 {
            tiers.insert(
                "ephemeral_1h_input_tokens".to_owned(),
                usage.cache_creation_1h_tokens.into(),
            );
        }
        map.insert("cache_creation".to_owned(), Value::Object(tiers));
    }
    let mut input_details = Map::new();
    if let Some(cached) = usage.cache_read_tokens {
        input_details.insert(
            "cached_tokens".to_owned(),
            cached.min(usage.input_tokens).into(),
        );
    }
    if let Some(img) = usage.input_image_tokens {
        input_details.insert("image_tokens".to_owned(), img.into());
    }
    if let Some(writes) = &usage.cache_write_tiers {
        if let Some(total) = usage.cache_creation_tokens {
            input_details.insert("cache_write_tokens".to_owned(), total.into());
        }
        if writes.ttl_30m_tokens.is_some() || writes.ttl_12h_tokens.is_some() {
            input_details.insert("cache_write_tokens_details".to_owned(), json!(writes));
        }
    }
    if !input_details.is_empty() {
        map.insert(
            "input_tokens_details".to_owned(),
            Value::Object(input_details),
        );
    }
    let mut output_details = Map::new();
    if let Some(reasoning) = usage.reasoning_tokens {
        output_details.insert("reasoning_tokens".to_owned(), reasoning.into());
    }
    if let Some(img) = usage.output_image_tokens {
        output_details.insert("image_tokens".to_owned(), img.into());
    }
    if !output_details.is_empty() {
        map.insert(
            "output_tokens_details".to_owned(),
            Value::Object(output_details),
        );
    }
    Value::Object(map)
}
