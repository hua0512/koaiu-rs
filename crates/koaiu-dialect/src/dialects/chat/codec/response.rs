//! OpenAI Chat Completions buffered response ↔ Neutral IR codec.

use serde_json::{Map, Value, json};

use crate::{
    Dialect, Result,
    dialects::{
        chat::{
            chat_choice_error,
            response::{self, ChatUsage},
        },
        responses,
    },
    ir::{
        IrAnnotation, IrCallSignature, IrOutputItem, IrOutputPart, IrOutputToolCall,
        IrReasoningReplay, IrResponse, IrStopReason, IrTerminalError, IrUsage,
    },
    translate::ResponseTranslator,
};

use super::{
    chat_reasoning_text, chat_wire_annotation, merge_reasoning_details, non_empty_arguments,
    normalize_chat_annotation, validate_buffered_details,
};
pub(crate) fn decode_response(
    body: crate::translate::RequestInput<'_>,
    reply: &ResponseTranslator,
) -> Result<IrResponse> {
    let mut resp = body.response_value("chat response")?;
    if reply
        .options
        .chat_normalization
        .applies(Dialect::OpenAiChatCompletions)
    {
        crate::translate::normalize_chat_response(&mut resp, reply.options.chat_normalization);
    }
    validate_buffered_details(&resp, reply.return_context.reasoning_text_limit)?;

    let id = resp
        .get("id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .unwrap_or("resp_chat")
        .to_owned();
    let model = reply
        .options
        .openai_response_model
        .as_deref()
        .filter(|value| !value.is_empty())
        .or_else(|| resp.get("model").and_then(Value::as_str))
        .unwrap_or_default()
        .to_owned();
    let choice = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first());
    let reason = response::finish_reason(
        choice
            .and_then(|choice| choice.get("finish_reason"))
            .and_then(Value::as_str)
            .unwrap_or_default(),
    );
    let raw_error = chat_choice_error(&resp)
        .or_else(|| {
            resp.get("choices")
                .and_then(Value::as_array)
                .and_then(|choices| choices.iter().find_map(chat_choice_error))
        })
        .or_else(|| (reason == IrStopReason::Failed).then(response::unknown_finish_error));
    let reason = if raw_error.is_some() {
        IrStopReason::Failed
    } else {
        reason
    };

    let error = raw_error.map(|err_val| {
        let code = err_val
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("upstream_error")
            .to_owned();
        let message = err_val
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("upstream response failed")
            .to_owned();
        let statusless_request_error = responses::terminal::is_statusless_request_error(&err_val);
        IrTerminalError {
            code,
            error_type: None,
            message,
            statusless_request_error,
            raw_error: Some(err_val),
        }
    });

    let output_logprobs = choice
        .and_then(|choice| choice.get("logprobs"))
        .and_then(|logprobs| logprobs.get("content"))
        .and_then(Value::as_array)
        .filter(|entries| !entries.is_empty())
        .cloned();

    let mut outputs = Vec::new();
    if let Some(message) = choice.and_then(|c| c.get("message")) {
        let alias = chat_reasoning_text(message);
        let detail_text = message
            .get("reasoning_details")
            .map(crate::reasoning::display_text)
            .unwrap_or_default();
        let reasoning = if alias.is_empty() {
            detail_text.as_str()
        } else {
            alias
        };
        if !reasoning.is_empty() {
            outputs.push(IrOutputItem::Reasoning {
                summary: Some(reasoning.to_owned()),
                replay: None,
            });
        }
        if let Some(details) = message.get("reasoning_details") {
            outputs.push(IrOutputItem::Reasoning {
                summary: None,
                replay: Some(IrReasoningReplay::ChatDetails(details.clone())),
            });
        }

        let mut text = chat_content_text(message.get("content"));
        if reasoning.is_empty() && !text.is_empty() {
            let (tag_reasoning, remaining) = crate::dialects::chat::split_leading_think_tag(&text);
            if let Some(tag_reasoning) = tag_reasoning {
                outputs.push(IrOutputItem::Reasoning {
                    summary: Some(tag_reasoning),
                    replay: None,
                });
                text = remaining;
            }
        }
        let mut tool_calls = message
            .get("tool_calls")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if tool_calls.is_empty()
            && let Some(legacy_fn) = message.get("function_call").filter(|v| v.is_object())
        {
            tool_calls.push(json!({
                "id": "call_legacy_0",
                "type": "function",
                "function": legacy_fn,
            }));
        }
        let refusal = message
            .get("refusal")
            .and_then(Value::as_str)
            .filter(|refusal| !refusal.is_empty())
            .map(str::to_owned);
        if !text.is_empty() || refusal.is_some() || (tool_calls.is_empty() && outputs.is_empty()) {
            let mut parts = Vec::new();
            if !text.is_empty() || refusal.is_none() {
                let annotations = message
                    .get("annotations")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .map(|ann| IrAnnotation {
                        raw: normalize_chat_annotation(ann),
                    })
                    .collect();
                parts.push(IrOutputPart::Text {
                    text,
                    annotations,
                    logprobs: output_logprobs,
                });
            }
            if let Some(refusal) = refusal {
                parts.push(IrOutputPart::Refusal(refusal));
            }
            outputs.push(IrOutputItem::Message { parts });
        }

        for (idx, call) in tool_calls.into_iter().enumerate() {
            if call.get("type").and_then(Value::as_str) == Some("custom") {
                let custom = call.get("custom").unwrap_or(&Value::Null);
                let name = custom
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let input = custom
                    .get("input")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                outputs.push(IrOutputItem::ToolCall(IrOutputToolCall {
                    item_id: Some(format!("ctc_{idx}")),
                    call_id: call
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("call_unknown")
                        .to_owned(),
                    name,
                    arguments: json!({ "input": input }).to_string(),
                    thought_signature: None,
                    status: Some("completed".to_owned()),
                }));
                continue;
            }
            let function = call.get("function").unwrap_or(&Value::Null);
            let chat_name = function
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let arguments = non_empty_arguments(
                function
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}")
                    .to_owned(),
            );
            if let Err(error) =
                response::validate_arguments(&reply.return_context, chat_name, &arguments)
            {
                if reason == IrStopReason::Failed {
                    continue;
                }
                return Err(error);
            }
            outputs.push(IrOutputItem::ToolCall(IrOutputToolCall {
                item_id: Some(format!("fc_{idx}")),
                call_id: call
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("call_unknown")
                    .to_owned(),
                name: chat_name.to_owned(),
                arguments,
                thought_signature: None,
                status: Some("completed".to_owned()),
            }));
        }
    }

    let stop_reason = response::reconcile_finish(
        reason,
        outputs
            .iter()
            .any(|o| matches!(o, IrOutputItem::ToolCall(_))),
    );
    let usage = resp.get("usage").and_then(|value| {
        let mut usage = ChatUsage::default();
        usage.observe(value);
        usage.into_ir()
    });
    let service_tier = resp
        .get("service_tier")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);

    Ok(IrResponse {
        id,
        model,
        created_at: resp
            .get("created")
            .and_then(crate::dialects::responses::normalizer::json_timestamp_u64),
        outputs,
        stop_reason,
        stop_sequence: None,
        usage,
        service_tier,
        error,
    })
}

pub(crate) fn encode_response(ir: IrResponse, reply: &ResponseTranslator) -> Result<Value> {
    let mut content = String::new();
    let mut refusal = String::new();
    let mut tool_calls = Vec::new();
    let mut details = None;
    let mut gemini_sig_index: usize = 0;
    let mut reasoning = String::new();
    let mut logprobs = Vec::new();
    let mut annotations = Vec::new();

    for item in ir.outputs {
        match item {
            IrOutputItem::Message { parts } => {
                for part in parts {
                    match part {
                        IrOutputPart::Text {
                            text,
                            annotations: part_anns,
                            logprobs: part_logprobs,
                        } => {
                            let char_offset = content.chars().count();
                            content.push_str(&text);
                            for ann in part_anns {
                                annotations.push(chat_wire_annotation(&rebase_annotation_indices(
                                    &ann.raw,
                                    char_offset,
                                )));
                            }
                            if let Some(entries) = part_logprobs {
                                logprobs.extend(entries);
                            }
                        }
                        IrOutputPart::Refusal(text) => refusal.push_str(&text),
                    }
                }
            }
            IrOutputItem::ToolCall(call) => {
                let call_id = match call.thought_signature {
                    Some(IrCallSignature::Gemini(sig)) if !sig.is_empty() => {
                        if let Some(recorder) = &reply.options.gemini_signature_recorder {
                            let key = crate::reasoning::gemini_sig_key(&sig);
                            recorder.record(&key, &sig);
                            crate::reasoning::encode_chat_signed_id_ref(&call.call_id, &key)
                        } else {
                            crate::reasoning::encode_chat_signed_id_inline(&call.call_id, &sig)
                        }
                    }
                    _ => call.call_id,
                };
                let arguments = if call.arguments.trim().is_empty() {
                    "{}"
                } else {
                    call.arguments.as_str()
                };
                tool_calls.push(json!({
                    "id": call_id,
                    "type": "function",
                    "function": { "name": call.name, "arguments": arguments },
                }));
            }
            IrOutputItem::Reasoning { summary, replay } => {
                if let Some(text) = summary {
                    reasoning.push_str(&text);
                }
                match replay {
                    Some(IrReasoningReplay::GeminiSignature(sig)) if !sig.is_empty() => {
                        let entry = if let Some(recorder) = &reply.options.gemini_signature_recorder
                        {
                            let key = crate::reasoning::gemini_sig_key(&sig);
                            recorder.record(&key, &sig);
                            crate::reasoning::chat_text_sig_detail_ref(&key, gemini_sig_index)
                        } else {
                            crate::reasoning::chat_text_sig_detail_inline(&sig, gemini_sig_index)
                        };
                        gemini_sig_index += 1;
                        merge_reasoning_details(
                            &mut details,
                            &Value::Array(vec![entry]),
                            reply.return_context.reasoning_text_limit,
                        )?;
                    }
                    Some(IrReasoningReplay::ChatDetails(value)) => {
                        merge_reasoning_details(
                            &mut details,
                            &value,
                            reply.return_context.reasoning_text_limit,
                        )?;
                    }
                    Some(other) => reply.replay_projection().validate(&other)?,
                    None => {}
                }
            }
            IrOutputItem::WebSearch { .. } => {}
        }
    }

    let finish_reason = match ir.stop_reason {
        IrStopReason::Failed => "error",
        IrStopReason::ContentFilter => "content_filter",
        IrStopReason::MaxTokens => "length",
        IrStopReason::EndTurn
        | IrStopReason::ToolUse
        | IrStopReason::PauseTurn
        | IrStopReason::Compaction => {
            if tool_calls.is_empty() {
                "stop"
            } else {
                "tool_calls"
            }
        }
    };

    let mut message = json!({
        "role": "assistant",
        "content": content,
    });
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(tool_calls);
    }
    if !refusal.is_empty() {
        message["refusal"] = Value::String(refusal);
    }
    if !reasoning.is_empty() {
        message["reasoning_content"] = Value::String(reasoning);
    }
    if let Some(details) = details {
        message["reasoning_details"] = details;
    }
    if !annotations.is_empty() {
        message["annotations"] = Value::Array(annotations);
    }
    let mut choice = json!({
        "index": 0,
        "message": message,
        "finish_reason": finish_reason,
    });
    if !logprobs.is_empty() {
        choice["logprobs"] = json!({ "content": logprobs });
    }
    if finish_reason == "error" {
        choice["error"] = ir
            .error
            .map(|err| {
                err.raw_error.unwrap_or_else(|| {
                    json!({
                        "code": err.code,
                        "message": err.message,
                    })
                })
            })
            .unwrap_or_else(|| {
                json!({
                    "code": "upstream_error",
                    "message": "upstream response failed",
                })
            });
    }
    let created = ir
        .created_at
        .or(reply.options.response_created_at)
        .unwrap_or_else(crate::dialects::responses::normalizer::unix_timestamp);

    let mut response = json!({
        "id": ir.id,
        "object": "chat.completion",
        "created": created,
        "model": ir.model,
        "choices": [choice],
    });
    if let Some(usage) = ir.usage.as_ref() {
        response["usage"] = encode_chat_usage(usage);
    }
    if let Some(tier) = ir.service_tier {
        response["service_tier"] = Value::String(tier);
    }
    Ok(response)
}

pub(in crate::dialects::chat) fn encode_chat_usage(usage: &IrUsage) -> Value {
    let total = usage
        .total_tokens
        .unwrap_or_else(|| usage.input_tokens.saturating_add(usage.output_tokens));
    let mut out = json!({
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": total,
    });
    let mut details = Map::new();
    if let Some(read) = usage.cache_read_tokens {
        details.insert("cached_tokens".to_owned(), read.into());
    }
    if let Some(audio) = usage.audio_input_tokens.filter(|n| *n > 0) {
        details.insert("audio_tokens".to_owned(), audio.into());
    }
    if let Some(writes) = usage.cache_creation_tokens {
        details.insert("cache_creation_tokens".to_owned(), writes.into());
    }
    if let Some(lifetimes) = &usage.cache_write_tiers
        && (lifetimes.ttl_30m_tokens.is_some() || lifetimes.ttl_12h_tokens.is_some())
    {
        details.insert("cache_write_tokens_details".to_owned(), json!(lifetimes));
    }
    if !details.is_empty() {
        out["prompt_tokens_details"] = Value::Object(details);
    }
    let mut completion_details = Map::new();
    if let Some(reasoning) = usage.reasoning_tokens.filter(|r| *r > 0) {
        completion_details.insert("reasoning_tokens".to_owned(), reasoning.into());
    }
    if let Some(audio) = usage.audio_output_tokens.filter(|n| *n > 0) {
        completion_details.insert("audio_tokens".to_owned(), audio.into());
    }
    if !completion_details.is_empty() {
        out["completion_tokens_details"] = Value::Object(completion_details);
    }
    out
}

fn chat_content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                if part.get("type").and_then(Value::as_str) == Some("text") {
                    part.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => String::new(),
    }
}

fn rebase_annotation_indices(annotation: &Value, char_offset: usize) -> Value {
    if char_offset == 0 {
        return annotation.clone();
    }
    let mut cloned = annotation.clone();
    let offset = u64::try_from(char_offset).unwrap_or(u64::MAX);
    let bump = |obj: &mut Map<String, Value>| {
        for key in ["start_index", "end_index"] {
            if let Some(idx) = obj.get(key).and_then(Value::as_u64) {
                obj.insert(key.to_owned(), Value::from(idx.saturating_add(offset)));
            }
        }
    };
    if let Some(obj) = cloned.as_object_mut() {
        if let Some(nested) = obj.get_mut("url_citation").and_then(Value::as_object_mut) {
            bump(nested);
        } else {
            bump(obj);
        }
    }
    cloned
}
