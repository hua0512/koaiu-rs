//! Anthropic Messages buffered response ↔ Neutral IR codec.

use std::collections::HashSet;

use serde_json::{Map, Value, json};

use crate::{
    DialectError, Result,
    dialects::anthropic::{self, ContentBlock, KnownBlock, says_unfinished},
    ir::{
        IrAnnotation, IrCallSignature, IrOutputItem, IrOutputPart, IrOutputToolCall,
        IrReasoningReplay, IrResponse, IrStopReason, IrWebSearchHit,
    },
    tools::arguments::{INCOMPLETE, object_arguments, sanitize_read_input},
    translate::ResponseTranslator,
    web_search::{
        MessagesSearch, MessagesSearches, is_web_search_server_call, messages_search_query,
    },
};
pub(crate) fn decode_response(mut value: Value, reply: &ResponseTranslator) -> Result<IrResponse> {
    // Null counters are absent. Leave every other value for typed validation.
    if let Some(usage) = value.get_mut("usage").and_then(Value::as_object_mut) {
        usage.retain(|_, v| !v.is_null());
        if let Some(tiers) = usage
            .get_mut("cache_creation")
            .and_then(Value::as_object_mut)
        {
            tiers.retain(|_, v| !v.is_null());
        }
    }
    let mut observed = None;
    if let Some(usage) = value.get("usage") {
        anthropic::WireUsage::observe_counts(&mut observed, usage);
    }
    let usage = observed.map(anthropic::WireUsage::snapshot);

    let service_tier = value
        .pointer("/usage/service_tier")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let partial = value
        .as_object_mut()
        .map(anthropic::partial::partial_blocks);
    let partial = partial.transpose()?.unwrap_or_default();
    let mut resp: anthropic::Response = serde_json::from_value(value)
        .map_err(|_| DialectError::UnexpectedShape("anthropic response"))?;
    anthropic::types::check_tool_blocks(&mut resp.content)?;
    let stop_reason = resp.stop_reason.as_deref();
    let stop_reason = stop_reason.map_or(IrStopReason::EndTurn, anthropic::stop_reason);

    let mut outputs = Vec::new();
    let mut searches = MessagesSearches::default();
    let search_item = |search: MessagesSearch| IrOutputItem::WebSearch {
        id: Some(search.id),
        query: Some(search.query),
        hits: search.hits,
        failed: search.failed,
        rendered_text: None,
    };
    for block in resp.content.into_iter().chain(partial) {
        match block {
            ContentBlock::Known(KnownBlock::Text { text, extra }) => {
                let annotations = extra
                    .get("citations")
                    .and_then(Value::as_array)
                    .map(|citations| {
                        anthropic_citations_to_annotations(citations, &text)
                            .into_iter()
                            .map(|raw| IrAnnotation { raw })
                            .collect()
                    })
                    .unwrap_or_default();
                outputs.push(IrOutputItem::Message {
                    parts: vec![IrOutputPart::Text {
                        text,
                        annotations,
                        logprobs: None,
                    }],
                    is_unfinished: says_unfinished(&extra),
                });
            }
            ContentBlock::Known(KnownBlock::Thinking {
                thinking,
                signature,
                extra,
            }) => {
                let mut replay = None;
                if let Some(sig) = signature.as_deref().filter(|s| !s.trim().is_empty()) {
                    if let Some(details) = crate::reasoning::decode_replay_with_limit(
                        sig,
                        reply.return_context.reasoning_text_limit,
                    )? {
                        replay = Some(IrReasoningReplay::ChatDetails(details));
                    } else if let Some(gemini_sig) = crate::reasoning::decode_gemini_signature(sig)?
                    {
                        replay = Some(IrReasoningReplay::GeminiSignature(gemini_sig));
                    } else {
                        replay = Some(IrReasoningReplay::AnthropicSignature(sig.to_owned()));
                    }
                }
                if let Some(details) = extra.get("reasoning_details") {
                    if replay.is_some() {
                        reply
                            .replay_projection()
                            .unrepresentable("/content/reasoning_details")?;
                    }
                    replay = Some(IrReasoningReplay::ChatDetails(details.clone()));
                }
                outputs.push(IrOutputItem::Reasoning {
                    summary: Some(thinking),
                    replay,
                });
            }
            ContentBlock::Known(KnownBlock::ToolUse {
                id,
                name,
                input,
                extra,
            }) => {
                let is_marked = says_unfinished(&extra);
                let is_empty = input.as_object().is_some_and(Map::is_empty);
                let is_unfinished = is_marked || stop_reason.stops_early() && is_empty;
                let context = &reply.return_context;
                let arguments = match extra.get("partial_json").and_then(Value::as_str) {
                    Some(json) if is_marked => context.unfinished_arguments(&name, json),
                    _ if is_unfinished && is_empty => String::new(),
                    _ if is_marked => context.unfinished_arguments(&name, &input.to_string()),
                    _ => context.unwrap_arguments(&name, &input)?,
                };
                let thought_signature = reply
                    .replay_projection()
                    .tool_signature(extra.get("thought_signature"))?;
                outputs.push(IrOutputItem::ToolCall(IrOutputToolCall {
                    item_id: None,
                    call_id: id,
                    name,
                    arguments,
                    thought_signature,
                    status: is_unfinished.then(|| INCOMPLETE.to_owned()),
                }));
            }
            ContentBlock::Known(KnownBlock::ToolResult { .. }) => {}
            ContentBlock::Unknown(raw) => match raw.get("type").and_then(Value::as_str) {
                Some("redacted_thinking") => {
                    reply.replay_projection().unrepresentable("/content/data")?;
                }
                Some("server_tool_use") if is_web_search_server_call(&raw) => {
                    let id = raw["id"].as_str().unwrap_or_default();
                    searches.call(id, messages_search_query(&raw["input"]));
                }
                Some("web_search_tool_result") => {
                    outputs.push(search_item(searches.result(&raw)));
                }
                _ => {}
            },
        }
    }
    outputs.extend(searches.unfinished().map(search_item));

    Ok(IrResponse {
        id: resp.id,
        model: resp.model,
        created_at: None,
        outputs,
        stop_reason,
        stop_sequence: resp.stop_sequence,
        usage,
        service_tier,
        error: None,
    })
}

pub(crate) fn encode_response(ir: IrResponse) -> Result<anthropic::Response> {
    let mut content = Vec::new();
    let mut search_blocks = Vec::new();
    let mut has_tool_use = false;
    let mut search_ids = HashSet::new();
    let mut search_seq: u64 = 0;
    let has_structured_search = ir.outputs.iter().any(|item| {
        matches!(
            item,
            IrOutputItem::WebSearch { query, hits, .. } if query.is_some() || !hits.is_empty()
        )
    });

    for item in ir.outputs {
        match item {
            IrOutputItem::Message { parts, .. } => {
                let mut text = String::new();
                let mut citations: Vec<Value> = Vec::new();
                for part in parts {
                    match part {
                        IrOutputPart::Text {
                            text: fragment,
                            annotations,
                            ..
                        } => {
                            text.push_str(&fragment);
                            if has_structured_search {
                                for ann in &annotations {
                                    if let Some(citation) =
                                        annotation_to_anthropic_citation(&ann.raw, &fragment)
                                    {
                                        citations.push(citation);
                                    }
                                }
                            } else {
                                for ann in &annotations {
                                    if let Some(link) = annotation_to_source_link(&ann.raw) {
                                        text.push_str(&link);
                                    }
                                }
                            }
                        }
                        IrOutputPart::Refusal(refusal) => {
                            text.push_str(&refusal);
                        }
                    }
                }
                if !text.is_empty() {
                    if citations.is_empty() {
                        content.push(ContentBlock::text(text));
                    } else {
                        let mut extra = Map::new();
                        extra.insert("citations".to_owned(), Value::Array(citations));
                        content.push(ContentBlock::Known(KnownBlock::Text { text, extra }));
                    }
                }
            }
            IrOutputItem::Reasoning { summary, replay } => {
                let thinking = summary.unwrap_or_default();
                let signature = match replay {
                    Some(IrReasoningReplay::GeminiSignature(sig)) => {
                        Some(crate::reasoning::encode_gemini_signature(&sig))
                    }
                    Some(IrReasoningReplay::ChatDetails(details)) => {
                        Some(crate::reasoning::encode_replay(&details))
                    }
                    Some(IrReasoningReplay::AnthropicSignature(sig))
                    | Some(IrReasoningReplay::ResponsesEncrypted(sig)) => Some(sig),
                    None => None,
                };
                if thinking.is_empty() && signature.is_none() {
                    continue;
                }
                content.push(ContentBlock::Known(KnownBlock::Thinking {
                    thinking,
                    signature,
                    extra: Map::new(),
                }));
            }
            IrOutputItem::ToolCall(call) => {
                let Some(mut input) = object_arguments(&call)? else {
                    continue;
                };
                has_tool_use = true;
                sanitize_read_input(&call.name, &mut input);
                let mut extra = Map::new();
                if let Some(IrCallSignature::Gemini(sig)) = call.thought_signature {
                    extra.insert(
                        "thought_signature".to_owned(),
                        Value::String(crate::reasoning::encode_gemini_signature(&sig)),
                    );
                }
                content.push(ContentBlock::Known(KnownBlock::ToolUse {
                    id: call.call_id,
                    name: call.name,
                    input,
                    extra,
                }));
            }
            IrOutputItem::WebSearch {
                id,
                query,
                hits,
                failed,
                rendered_text,
            } => {
                let count_key = id
                    .clone()
                    .unwrap_or_else(|| format!("ws_anon_{search_seq}"));
                if query.is_some() || !hits.is_empty() {
                    search_ids.insert(count_key);
                    let tool_use_id = format!("srvtoolu_{search_seq}");
                    search_seq += 1;
                    let query_str = query.unwrap_or_default();
                    search_blocks.push(ContentBlock::Unknown(json!({
                        "type": "server_tool_use",
                        "id": tool_use_id,
                        "name": "web_search",
                        "input": { "query": query_str },
                    })));
                    let result = search_result_block(&tool_use_id, hits, failed);
                    search_blocks.push(ContentBlock::Unknown(result));
                } else {
                    if let Some(id) = id {
                        search_ids.insert(id);
                    }
                    if let Some(text) = rendered_text {
                        content.push(ContentBlock::text(text));
                    }
                }
            }
        }
    }
    if !search_blocks.is_empty() {
        // Keep leading thinking/redacted_thinking blocks first to satisfy
        // Anthropic's assistant-turn ordering contract when extended thinking
        // is enabled, while placing structured search blocks ahead of answer text.
        let insert_at = content
            .iter()
            .take_while(|block| match block {
                ContentBlock::Known(KnownBlock::Thinking { .. }) => true,
                ContentBlock::Unknown(raw) => {
                    raw.get("type").and_then(Value::as_str) == Some("redacted_thinking")
                }
                _ => false,
            })
            .count();
        let tail = content.split_off(insert_at);
        content.extend(search_blocks);
        content.extend(tail);
    }

    let stop_reason = match ir.stop_reason {
        IrStopReason::EndTurn if ir.stop_sequence.is_some() => "stop_sequence",
        IrStopReason::MaxTokens => "max_tokens",
        IrStopReason::ContentFilter => "refusal",
        IrStopReason::ToolUse => "tool_use",
        IrStopReason::PauseTurn => "pause_turn",
        IrStopReason::Compaction => "compaction",
        IrStopReason::EndTurn | IrStopReason::Failed if has_tool_use => "tool_use",
        IrStopReason::EndTurn | IrStopReason::Failed => "end_turn",
    };

    let search_count = (!search_ids.is_empty()).then_some(search_ids.len() as u64);

    let usage = ir.usage.map(|u| {
        let cached = u.cache_read_tokens.unwrap_or(0);
        let written = u.cache_creation_tokens.unwrap_or(0);
        let web_search_requests = search_count
            .or_else(|| u.web_search_requests.filter(|n| *n > 0))
            .unwrap_or(0);
        let web_fetch_requests = u.web_fetch_requests.unwrap_or(0);
        let server_tool_use = (web_search_requests > 0 || web_fetch_requests > 0).then_some(
            anthropic::ServerToolUsage {
                web_search_requests,
                web_fetch_requests,
            },
        );
        let cache_creation = (u.cache_creation_5m_tokens > 0 || u.cache_creation_1h_tokens > 0)
            .then_some(anthropic::CacheCreationUsage {
                ephemeral_5m_input_tokens: u.cache_creation_5m_tokens,
                ephemeral_1h_input_tokens: u.cache_creation_1h_tokens,
            });
        anthropic::Usage {
            input_tokens: u.uncached_input(),
            output_tokens: u.output_tokens,
            cache_creation_input_tokens: written,
            cache_read_input_tokens: cached,
            cache_creation,
            server_tool_use,
        }
    });

    let mut out = anthropic::Response {
        id: ir.id,
        kind: "message".to_owned(),
        role: "assistant".to_owned(),
        model: ir.model,
        content,
        stop_reason: Some(stop_reason.to_owned()),
        stop_sequence: ir.stop_sequence,
        usage,
        extra: Map::new(),
    };

    if let Some(err) = ir.error {
        let error_type = err.error_type.as_deref().unwrap_or_else(|| {
            if err.statusless_request_error {
                "invalid_request_error"
            } else {
                anthropic::error_type_for_code(&err.code)
            }
        });
        out.kind = "error".to_owned();
        out.stop_reason = None;
        out.extra.insert(
            "error".to_owned(),
            json!({
                "type": error_type,
                "message": err.message,
            }),
        );
    }

    Ok(out)
}

/// The `web_search_tool_result` block for a search of another provider.
pub(crate) fn search_result_block(
    tool_use_id: &str,
    hits: Vec<IrWebSearchHit>,
    failed: bool,
) -> Value {
    let content = if failed && hits.is_empty() {
        json!({ "type": "web_search_tool_result_error", "error_code": "unavailable" })
    } else {
        let results = hits.into_iter().map(|hit| {
            json!({
                "type": "web_search_result",
                "title": hit.title,
                "url": hit.url,
                "encrypted_content": "",
                "page_age": hit.page_age,
            })
        });
        results.collect()
    };
    json!({
        "type": "web_search_tool_result",
        "tool_use_id": tool_use_id,
        "content": content,
    })
}

/// Project Anthropic text-block `citations` into Responses `url_citation`
/// annotations.
pub(crate) fn anthropic_citations_to_annotations(citations: &[Value], text: &str) -> Vec<Value> {
    citations
        .iter()
        .filter_map(|citation| {
            let url = citation
                .get("url")
                .or_else(|| citation.get("source"))
                .and_then(Value::as_str)?;
            if url.trim().is_empty() {
                return None;
            }
            let mut annotation = json!({ "type": "url_citation", "url": url });
            if let Some(title) = citation
                .get("title")
                .and_then(Value::as_str)
                .filter(|title| !title.trim().is_empty())
            {
                annotation["title"] = json!(title);
            }
            if let Some(cited_text) = citation
                .get("cited_text")
                .and_then(Value::as_str)
                .filter(|cited| !cited.is_empty())
                && let Some(offset) = text.find(cited_text)
            {
                let start_index = text[..offset].chars().count();
                annotation["cited_text"] = json!(cited_text);
                annotation["start_index"] = json!(start_index);
                annotation["end_index"] = json!(start_index + cited_text.chars().count());
            }
            Some(annotation)
        })
        .collect()
}

pub(crate) fn annotation_to_anthropic_citation(annotation: &Value, text: &str) -> Option<Value> {
    let source = annotation.get("url_citation").unwrap_or(annotation);
    if annotation
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t != "url_citation")
        && annotation.get("url_citation").is_none()
    {
        return None;
    }
    let url = source
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|u| !u.is_empty())?;
    let title = source
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .unwrap_or(url);
    let cited_text = match (
        source
            .get("start_index")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok()),
        source
            .get("end_index")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok()),
    ) {
        (Some(start), Some(end)) if start < end => text
            .chars()
            .skip(start)
            .take(end - start)
            .collect::<String>(),
        _ => String::new(),
    };
    Some(json!({
        "type": "web_search_result_location",
        "url": url,
        "title": title,
        "cited_text": cited_text,
        "encrypted_index": "",
    }))
}

pub(crate) fn annotation_to_source_link(annotation: &Value) -> Option<String> {
    let nested = annotation.get("url_citation");
    let source = nested.unwrap_or(annotation);
    if annotation
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind != "url_citation")
        && nested.is_none()
    {
        return None;
    }
    crate::web_search::public_source_link(source).map(|link| format!("\n\n{link}"))
}
