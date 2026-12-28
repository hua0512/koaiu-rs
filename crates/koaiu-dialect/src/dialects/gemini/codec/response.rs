//! Google Gemini `generateContent` buffered response ↔ Neutral IR codec.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::{
    Dialect, DialectError, Result,
    dialects::gemini::{
        self, Content, FunctionCall, Part,
        grounding::{
            attach_grounding_annotations, collect_grounding_annotation, grounding_citations,
            grounding_search,
        },
    },
    ir::{
        IrCallSignature, IrOutputItem, IrOutputPart, IrOutputToolCall, IrReasoningReplay,
        IrResponse, IrStopReason, IrTerminalError, IrUsage,
    },
    translate::ResponseTranslator,
};

use super::decode_gemini_usage;
pub(crate) fn gemini_finish_reason_to_status(
    finish_reason: &str,
) -> (&'static str, Option<&'static str>) {
    match finish_reason {
        "MALFORMED_FUNCTION_CALL"
        | "MALFORMED_RESPONSE"
        | "UNEXPECTED_TOOL_CALL"
        | "TOO_MANY_TOOL_CALLS"
        | "MISSING_THOUGHT_SIGNATURE" => ("failed", None),
        "MAX_TOKENS" => ("incomplete", Some("max_output_tokens")),
        "SAFETY"
        | "RECITATION"
        | "LANGUAGE"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "IMAGE_RECITATION"
        | "NO_IMAGE"
        | "IMAGE_OTHER" => ("incomplete", Some("content_filter")),
        _ => ("completed", None),
    }
}

pub(crate) fn gemini_failed_finish_message(finish_reason: &str) -> &'static str {
    match finish_reason {
        "MALFORMED_RESPONSE" => "upstream produced a malformed response",
        "UNEXPECTED_TOOL_CALL" => "upstream emitted an unexpected tool call",
        "TOO_MANY_TOOL_CALLS" => "upstream exceeded tool call limit",
        "MISSING_THOUGHT_SIGNATURE" => "upstream rejected missing thought signature",
        _ => "upstream produced a malformed function call",
    }
}

pub(crate) fn format_server_side_part(
    tool_call: Option<&Value>,
    tool_response: Option<&Value>,
    executable_code: Option<&Value>,
    code_execution_result: Option<&Value>,
) -> Option<String> {
    if let Some(code) = executable_code {
        let lang = code
            .get("language")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_ascii_lowercase();
        if let Some(src) = code.get("code").and_then(Value::as_str)
            && !src.is_empty()
        {
            return Some(format!("```{lang}\n{src}\n```"));
        }
    }
    if let Some(res) = code_execution_result
        && let Some(output) = res.get("output").and_then(Value::as_str)
        && !output.is_empty()
    {
        return Some(output.to_owned());
    }
    if let Some(call) = tool_call {
        let kind = call
            .get("toolType")
            .and_then(Value::as_str)
            .unwrap_or("server_tool");
        return Some(format!("[{kind}]"));
    }
    if let Some(resp) = tool_response {
        if let Some(text) = resp
            .pointer("/response/output")
            .or_else(|| resp.pointer("/response/content"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Some(text.to_owned());
        }
        let kind = resp
            .get("toolType")
            .and_then(Value::as_str)
            .unwrap_or("server_tool_result");
        return Some(format!("[{kind}]"));
    }
    None
}

fn prompt_blocked(extra: &Map<String, Value>) -> bool {
    extra
        .get("promptFeedback")
        .and_then(|feedback| feedback.get("blockReason"))
        .and_then(Value::as_str)
        .is_some_and(gemini::is_prompt_block_reason)
}

pub(crate) fn decode_response(
    body: crate::translate::RequestInput<'_>,
    target: Dialect,
    reply: &ResponseTranslator,
) -> Result<IrResponse> {
    let resp: gemini::Response = body
        .decode()
        .map_err(|_| DialectError::UnexpectedShape("gemini response"))?;
    gemini::validate_translated_candidates(&resp.candidates, target)?;
    let mut completion = gemini::ResponseCompletion::new(1);
    completion.observe_response(&resp);
    if !completion.is_complete() {
        return Err(gemini::missing_terminal_error(target));
    }

    let gemini::Response {
        candidates,
        usage_metadata,
        response_id,
        model_version,
        extra,
    } = resp;
    let mut usage = usage_metadata
        .as_ref()
        .map(|u| decode_gemini_usage(u, false));
    let candidate = candidates.into_iter().next();
    let (mut stop_reason, mut error) = match &candidate {
        Some(candidate) => match gemini_finish_reason_to_status(&candidate.finish_reason) {
            ("failed", _) => (
                IrStopReason::Failed,
                Some(IrTerminalError {
                    code: candidate.finish_reason.clone(),
                    error_type: None,
                    message: gemini_failed_finish_message(&candidate.finish_reason).to_owned(),
                    statusless_request_error: false,
                    raw_error: None,
                }),
            ),
            ("incomplete", Some("content_filter")) => (IrStopReason::ContentFilter, None),
            ("incomplete", _) => (IrStopReason::MaxTokens, None),
            _ => (IrStopReason::EndTurn, None),
        },
        None if prompt_blocked(&extra) => (IrStopReason::ContentFilter, None),
        None => (IrStopReason::EndTurn, None),
    };

    let citations = candidate
        .as_ref()
        .map(|candidate| grounding_citations(&candidate.extra))
        .unwrap_or_default();
    let search = candidate
        .as_ref()
        .and_then(|candidate| grounding_search(&candidate.extra, &[], &[]));

    let mut outputs = Vec::new();
    let mut part_index_to_text_ordinal = HashMap::new();
    let mut has_tool_call = false;
    let mut has_usable_output = false;

    if let Some(content) = candidate.and_then(|candidate| candidate.content) {
        let mut next_call_index = 0u64;
        let mut next_text_ordinal = 0usize;
        for (part_index, part) in content.parts.into_iter().enumerate() {
            gemini::validate_translated_part(&part, part_index, target)?;
            let gemini::Part {
                text,
                thought,
                thought_signature,
                function_call,
                tool_call,
                tool_response,
                executable_code,
                code_execution_result,
                ..
            } = part;

            if let Some(call) = function_call {
                has_tool_call = true;
                has_usable_output = true;
                let call_id = if call.id.is_empty() {
                    let index = next_call_index;
                    next_call_index += 1;
                    format!("call_{index}")
                } else {
                    call.id
                };
                let name = if call.name.is_empty() {
                    "tool".to_owned()
                } else {
                    call.name
                };
                let arguments = match call.args {
                    Some(mut args) => {
                        reply
                            .return_context
                            .coerce_gemini_tool_args(&name, &mut args);
                        serde_json::to_string(&args).map_err(|_| DialectError::Serialize)?
                    }
                    None => "{}".to_owned(),
                };
                let sig = thought_signature
                    .filter(|s| !s.is_empty())
                    .map(IrCallSignature::Gemini);
                outputs.push(IrOutputItem::ToolCall(IrOutputToolCall {
                    item_id: Some(format!("fc_{call_id}")),
                    call_id,
                    name,
                    arguments,
                    thought_signature: sig,
                    status: Some("completed".to_owned()),
                }));
                continue;
            }

            if thought {
                let text = text.unwrap_or_default();
                let signature = thought_signature.filter(|s| !s.is_empty());
                if text.is_empty() && signature.is_none() {
                    continue;
                }
                if !text.is_empty() {
                    has_usable_output = true;
                }
                outputs.push(IrOutputItem::Reasoning {
                    summary: Some(text),
                    replay: signature.map(IrReasoningReplay::GeminiSignature),
                });
                continue;
            }

            if let Some(text) = text {
                let signature = thought_signature.filter(|s| !s.is_empty());
                if !text.is_empty() {
                    has_usable_output = true;
                    part_index_to_text_ordinal.insert(part_index, next_text_ordinal);
                    next_text_ordinal += 1;
                    outputs.push(IrOutputItem::Message {
                        parts: vec![IrOutputPart::Text {
                            text,
                            annotations: Vec::new(),
                            logprobs: None,
                        }],
                    });
                }
                if let Some(sig) = signature {
                    if let Some(replay) = outputs.iter_mut().rev().find_map(|item| match item {
                        IrOutputItem::Reasoning {
                            replay: replay @ None,
                            ..
                        } => Some(replay),
                        _ => None,
                    }) {
                        *replay = Some(IrReasoningReplay::GeminiSignature(sig));
                    } else if target != Dialect::AnthropicMessages {
                        outputs.push(IrOutputItem::Reasoning {
                            summary: None,
                            replay: Some(IrReasoningReplay::GeminiSignature(sig)),
                        });
                    } else {
                        reply
                            .replay_projection()
                            .unrepresentable("/candidates/content/parts/thoughtSignature")?;
                    }
                }
                continue;
            }

            if thought_signature.as_ref().is_some_and(|s| !s.is_empty()) {
                reply
                    .replay_projection()
                    .unrepresentable("/candidates/content/parts/thoughtSignature")?;
            }
            if let Some(rendered) = format_server_side_part(
                tool_call.as_ref(),
                tool_response.as_ref(),
                executable_code.as_ref(),
                code_execution_result.as_ref(),
            ) {
                has_usable_output = true;
                part_index_to_text_ordinal.insert(part_index, next_text_ordinal);
                next_text_ordinal += 1;
                outputs.push(IrOutputItem::Message {
                    parts: vec![IrOutputPart::Text {
                        text: rendered,
                        annotations: Vec::new(),
                        logprobs: None,
                    }],
                });
            }
        }
    }

    attach_grounding_annotations(&mut outputs, &citations, &part_index_to_text_ordinal);
    if let Some(search) = search {
        outputs.push(IrOutputItem::WebSearch {
            id: Some("ws_gemini_0".to_owned()),
            query: search.query,
            hits: search.hits,
            rendered_text: None,
        });
        if let Some(usage) = usage.as_mut() {
            if usage.web_search_requests.is_none() {
                usage.web_search_requests = Some(1);
            }
        } else {
            usage = Some(IrUsage {
                web_search_requests: Some(1),
                ..IrUsage::default()
            });
        }
    }

    if let Some(raw_err) = extra.get("error").filter(|error| !error.is_null()) {
        stop_reason = IrStopReason::Failed;
        let code = raw_err
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("upstream_error")
            .to_owned();
        let message = raw_err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("gemini upstream error")
            .to_owned();
        error = Some(IrTerminalError {
            code,
            error_type: None,
            message,
            statusless_request_error: false,
            raw_error: None,
        });
    } else if stop_reason == IrStopReason::EndTurn && !has_usable_output {
        stop_reason = IrStopReason::Failed;
        error = Some(IrTerminalError {
            code: "empty_response".to_owned(),
            error_type: None,
            message: "upstream response completed without usable output".to_owned(),
            statusless_request_error: false,
            raw_error: None,
        });
    } else if stop_reason == IrStopReason::EndTurn && has_tool_call {
        stop_reason = IrStopReason::ToolUse;
    }

    Ok(IrResponse {
        id: if response_id.is_empty() {
            crate::dialects::gemini::next_fallback_response_id()
        } else {
            response_id
        },
        model: model_version,
        created_at: None,
        outputs,
        stop_reason,
        stop_sequence: None,
        usage,
        service_tier: None,
        error,
    })
}

// ---------------------------------------------------------------------------
// Neutral IR → Gemini `generateContent` Response
// ---------------------------------------------------------------------------

pub(crate) fn encode_response(
    ir: IrResponse,
    projection: crate::translate::ReplayProjection,
) -> Result<Value> {
    if let Some(err) = &ir.error
        && ir.outputs.is_empty()
        && ir.stop_reason == IrStopReason::Failed
    {
        if matches!(
            err.code.as_str(),
            "MALFORMED_FUNCTION_CALL"
                | "UNEXPECTED_TOOL_CALL"
                | "TOO_MANY_TOOL_CALLS"
                | "MISSING_THOUGHT_SIGNATURE"
        ) {
            let mut resp = json!({
                "candidates": [{
                    "index": 0,
                    "finishReason": err.code,
                }],
            });
            if !ir.id.is_empty() {
                resp["responseId"] = Value::String(ir.id);
            }
            if !ir.model.is_empty() {
                resp["modelVersion"] = Value::String(ir.model);
            }
            if let Some(u) = ir.usage.as_ref() {
                resp["usageMetadata"] = encode_gemini_usage(u);
            }
            return Ok(resp);
        }
        return Ok(json!({
            "error": {
                "status": err.code,
                "message": err.message,
            }
        }));
    }

    let mut parts: Vec<Part> = Vec::new();
    let mut grounding_queries: Vec<String> = Vec::new();
    let mut grounding_chunks: Vec<Value> = Vec::new();
    let mut grounding_supports: Vec<Value> = Vec::new();
    let mut url_to_chunk: HashMap<(String, String), usize> = HashMap::new();

    for item in ir.outputs {
        match item {
            IrOutputItem::Reasoning { summary, replay } => {
                let thought_signature = match replay {
                    Some(IrReasoningReplay::GeminiSignature(sig)) if !sig.is_empty() => Some(sig),
                    Some(other) => {
                        projection.validate(&other)?;
                        None
                    }
                    None => None,
                };
                if summary.as_deref().is_none_or(str::is_empty) && thought_signature.is_none() {
                    continue;
                }
                parts.push(Part {
                    text: Some(summary.unwrap_or_default()),
                    thought: true,
                    thought_signature,
                    ..Part::default()
                });
            }
            IrOutputItem::Message { parts: msg_parts } => {
                for part in msg_parts {
                    match part {
                        IrOutputPart::Text {
                            text, annotations, ..
                        } => {
                            let part_idx = parts.len();
                            for ann in &annotations {
                                collect_grounding_annotation(
                                    &ann.raw,
                                    &text,
                                    Some(part_idx),
                                    &mut url_to_chunk,
                                    &mut grounding_chunks,
                                    &mut grounding_supports,
                                );
                            }
                            parts.push(Part {
                                text: Some(text),
                                ..Part::default()
                            });
                        }
                        IrOutputPart::Refusal(text) => {
                            if !text.is_empty() {
                                parts.push(Part {
                                    text: Some(text),
                                    ..Part::default()
                                });
                            }
                        }
                    }
                }
            }
            IrOutputItem::ToolCall(call) => {
                let args = serde_json::from_str::<Value>(&call.arguments)
                    .ok()
                    .filter(Value::is_object)
                    .unwrap_or_else(|| {
                        if call.arguments.trim().is_empty() {
                            json!({})
                        } else {
                            json!({ "input": call.arguments })
                        }
                    });
                let thought_signature = match call.thought_signature {
                    Some(IrCallSignature::Gemini(sig)) if !sig.is_empty() => Some(sig),
                    _ => None,
                };
                parts.push(Part {
                    thought_signature,
                    function_call: Some(FunctionCall {
                        name: call.name,
                        args: Some(args),
                        id: call.call_id,
                        ..FunctionCall::default()
                    }),
                    ..Part::default()
                });
            }
            IrOutputItem::WebSearch {
                query,
                hits,
                rendered_text,
                ..
            } => {
                if query.is_some() || !hits.is_empty() {
                    if let Some(query) = query {
                        for segment in query.split("; ") {
                            let trimmed = segment.trim();
                            if !trimmed.is_empty()
                                && !grounding_queries.iter().any(|q| q == trimmed)
                            {
                                grounding_queries.push(trimmed.to_owned());
                            }
                        }
                    }
                    for hit in hits {
                        url_to_chunk
                            .entry((hit.url.clone(), hit.title.clone()))
                            .or_insert_with(|| {
                                let idx = grounding_chunks.len();
                                grounding_chunks.push(json!({
                                    "web": { "uri": hit.url, "title": hit.title }
                                }));
                                idx
                            });
                    }
                } else if let Some(text) = rendered_text
                    && !text.is_empty()
                {
                    parts.push(Part {
                        text: Some(text),
                        ..Part::default()
                    });
                }
            }
        }
    }

    let finish_reason = ir_stop_reason_to_gemini(ir.stop_reason);
    let mut candidate_extra = Map::new();
    if !grounding_chunks.is_empty() || !grounding_queries.is_empty() {
        let mut metadata = Map::new();
        if !grounding_queries.is_empty() {
            metadata.insert("webSearchQueries".to_owned(), json!(grounding_queries));
        }
        metadata.insert("groundingChunks".to_owned(), json!(grounding_chunks));
        if !grounding_supports.is_empty() {
            metadata.insert("groundingSupports".to_owned(), json!(grounding_supports));
        }
        candidate_extra.insert("groundingMetadata".to_owned(), Value::Object(metadata));
    }

    let candidate = gemini::Candidate {
        content: Some(Content {
            role: "model".to_owned(),
            parts,
            extra: Map::new(),
        }),
        finish_reason: finish_reason.to_owned(),
        index: 0,
        extra: candidate_extra,
    };

    let mut resp = json!({
        "candidates": [candidate],
    });
    if let Some(u) = ir.usage.as_ref() {
        resp["usageMetadata"] = encode_gemini_usage(u);
    }
    if !ir.id.is_empty() {
        resp["responseId"] = Value::String(ir.id);
    }
    if !ir.model.is_empty() {
        resp["modelVersion"] = Value::String(ir.model);
    }
    Ok(resp)
}

pub(crate) fn ir_stop_reason_to_gemini(reason: IrStopReason) -> &'static str {
    match reason {
        IrStopReason::MaxTokens => "MAX_TOKENS",
        IrStopReason::ContentFilter => "SAFETY",
        IrStopReason::Failed => "OTHER",
        IrStopReason::EndTurn
        | IrStopReason::ToolUse
        | IrStopReason::PauseTurn
        | IrStopReason::Compaction => "STOP",
    }
}

pub(crate) fn encode_gemini_usage(usage: &IrUsage) -> Value {
    let thoughts = usage.reasoning_tokens.unwrap_or(0);
    let candidates = usage.output_tokens.saturating_sub(thoughts);
    let tool_use_prompt = usage.tool_use_prompt_tokens.unwrap_or(0);
    let prompt = usage.input_tokens.saturating_sub(tool_use_prompt);
    let total = usage
        .total_tokens
        .unwrap_or_else(|| usage.input_tokens.saturating_add(usage.output_tokens));
    let mut out = json!({
        "promptTokenCount": prompt,
        "candidatesTokenCount": candidates,
        "totalTokenCount": total,
    });
    if let Some(cached) = usage.cache_read_tokens.filter(|c| *c > 0) {
        out["cachedContentTokenCount"] = json!(cached);
    }
    if thoughts > 0 {
        out["thoughtsTokenCount"] = json!(thoughts);
    }
    if tool_use_prompt > 0 {
        out["toolUsePromptTokenCount"] = json!(tool_use_prompt);
    }
    let mut prompt_details = Vec::new();
    if let Some(img) = usage.input_image_tokens.filter(|n| *n > 0) {
        prompt_details.push(json!({ "modality": "IMAGE", "tokenCount": img }));
    }
    if let Some(aud) = usage.audio_input_tokens.filter(|n| *n > 0) {
        prompt_details.push(json!({ "modality": "AUDIO", "tokenCount": aud }));
    }
    if !prompt_details.is_empty() {
        out["promptTokensDetails"] = Value::Array(prompt_details);
    }
    let mut candidate_details = Vec::new();
    if let Some(img) = usage.output_image_tokens.filter(|n| *n > 0) {
        candidate_details.push(json!({ "modality": "IMAGE", "tokenCount": img }));
    }
    if let Some(aud) = usage.audio_output_tokens.filter(|n| *n > 0) {
        candidate_details.push(json!({ "modality": "AUDIO", "tokenCount": aud }));
    }
    if !candidate_details.is_empty() {
        out["candidatesTokensDetails"] = Value::Array(candidate_details);
    }
    out
}
