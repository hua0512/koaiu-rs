//! Anthropic Messages conversation blocks, media, and tool results → Neutral IR decoder.

use base64::Engine as _;
use serde_json::Value;

use crate::{
    DialectError, Result,
    dialects::anthropic::{self, ContentBlock, KnownBlock, says_unfinished},
    ir::{
        IrContentPart, IrInputItem, IrMedia, IrMediaKind, IrMediaSource, IrNativeHistoryKind,
        IrReasoningItem, IrRole, IrToolArguments, IrToolCall, IrToolCallKind, IrToolResult,
        IrToolResultContent,
        tool_history::{ToolHistory, retransmissions},
        value_nonempty as nonempty,
    },
};
pub(super) fn decode_messages(
    messages: Vec<anthropic::Message>,
    config_effort_override: &mut Option<String>,
    history: &mut ToolHistory,
) -> Result<Vec<IrInputItem>> {
    let results = messages.iter().enumerate().flat_map(|(msg_idx, message)| {
        let blocks = match &message.content {
            anthropic::Content::Text(_) => &[][..],
            anthropic::Content::Blocks(blocks) => blocks,
        };
        let blocks = blocks.iter().enumerate();
        blocks.filter_map(move |(blk_idx, block)| match block {
            ContentBlock::Known(KnownBlock::ToolResult { tool_use_id, .. }) => Some((
                move || format!("/messages/{msg_idx}/content/{blk_idx}"),
                tool_use_id.as_str(),
                block,
            )),
            _ => None,
        })
    });
    history.retransmitted = retransmissions(results);
    let mut items = Vec::new();
    for (msg_idx, message) in messages.into_iter().enumerate() {
        let msg_path = format!("/messages/{msg_idx}");
        let mut blocks = message.content.into_blocks();
        anthropic::types::check_tool_blocks(&mut blocks)?;
        // Without the ID of a call, a result has no other form either.
        let is_unmatched = |block: &&ContentBlock| {
            matches!(block, ContentBlock::Unknown(raw)
                if raw.get("type").and_then(Value::as_str) == Some("tool_result"))
        };
        history.unmatched_results += blocks.iter().filter(is_unmatched).count();
        if message.role == "user" {
            decode_user_blocks(
                blocks,
                &msg_path,
                &mut items,
                config_effort_override,
                history,
            )?;
        } else if message.role == "assistant" {
            decode_assistant_blocks(blocks, &msg_path, &mut items, history);
        } else {
            let role = match message.role.as_str() {
                "system" => IrRole::System,
                "developer" => IrRole::Developer,
                "tool" | "function" => IrRole::Tool,
                _ => IrRole::Other,
            };
            for (blk_idx, block) in blocks.into_iter().enumerate() {
                let blk_path = format!("{msg_path}/content/{blk_idx}");
                if let Some(item) = decode_fallback_block(role, block, blk_path, history) {
                    items.push(item);
                }
            }
        }
    }
    Ok(items)
}

fn decode_assistant_blocks(
    blocks: Vec<ContentBlock>,
    msg_path: &str,
    items: &mut Vec<IrInputItem>,
    history: &mut ToolHistory,
) {
    let mut text_parts: Vec<IrContentPart> = Vec::new();
    let flush_text = |items: &mut Vec<IrInputItem>, parts: &mut Vec<IrContentPart>| {
        if parts.is_empty() {
            return;
        }
        items.push(IrInputItem::Message {
            role: IrRole::Assistant,
            parts: std::mem::take(parts),
            preserve_empty_text: false,
            was_plain_text: false,
            source_path: msg_path.to_owned(),
        });
    };

    for (blk_idx, block) in blocks.into_iter().enumerate() {
        match block {
            ContentBlock::Known(KnownBlock::Text { text, mut extra }) => {
                let cache_control = extra.remove("cache_control").filter(nonempty);
                if !text.is_empty() || cache_control.is_some() {
                    text_parts.push(IrContentPart::Text {
                        text,
                        cache_control,
                    });
                }
            }
            ContentBlock::Known(KnownBlock::Thinking {
                thinking,
                signature,
                mut extra,
            }) => {
                flush_text(items, &mut text_parts);
                let blk_path = format!("{msg_path}/content/{blk_idx}");
                let item = IrReasoningItem::from_history(
                    blk_path,
                    (!thinking.trim().is_empty()).then_some(thinking),
                    "signature",
                    signature.as_deref().filter(|s| !s.trim().is_empty()),
                    extra.remove("reasoning_details"),
                );
                if item.summary.is_some() || item.replay.is_some() || item.replay_issue.is_some() {
                    items.push(IrInputItem::Reasoning(item));
                }
            }
            ContentBlock::Known(KnownBlock::ToolUse {
                id,
                name,
                input,
                mut extra,
            }) => {
                flush_text(items, &mut text_parts);
                let blk_path = format!("{msg_path}/content/{blk_idx}");
                let (thought_signature, thought_signature_path) =
                    crate::dialects::responses::codec::decode_thought_signature(
                        extra.get("thought_signature"),
                        &blk_path,
                    );
                let cache_control = extra.remove("cache_control").filter(nonempty);
                items.push(IrInputItem::ToolCall(IrToolCall {
                    call_id: id,
                    name,
                    namespace: None,
                    kind: IrToolCallKind::Function,
                    arguments: IrToolArguments::JsonValue(input),
                    is_unfinished: says_unfinished(&extra),
                    execution_is_client: true,
                    thought_signature,
                    thought_signature_path,
                    cache_control,
                    source_path: blk_path,
                }));
            }
            ContentBlock::Known(KnownBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
                mut extra,
            }) => {
                flush_text(items, &mut text_parts);
                let blk_path = format!("{msg_path}/content/{blk_idx}");
                let cache_control = extra.remove("cache_control").filter(nonempty);
                items.push(decode_anthropic_tool_result(
                    tool_use_id,
                    content,
                    is_error,
                    cache_control,
                    blk_path,
                    history,
                ));
            }
            ContentBlock::Unknown(value) => {
                if let Some(native_kind) = anthropic_native_history_kind(&value) {
                    flush_text(items, &mut text_parts);
                    items.push(IrInputItem::NativeHistory {
                        kind: native_kind,
                        source_path: format!("{msg_path}/content/{blk_idx}"),
                    });
                } else if let Some(text) = portable_block_text(&value, history) {
                    text_parts.push(IrContentPart::Text {
                        text,
                        cache_control: None,
                    });
                }
            }
        }
    }
    flush_text(items, &mut text_parts);
}

fn decode_user_blocks(
    blocks: Vec<ContentBlock>,
    msg_path: &str,
    items: &mut Vec<IrInputItem>,
    config_effort_override: &mut Option<String>,
    history: &mut ToolHistory,
) -> Result<()> {
    let mut parts: Vec<IrContentPart> = Vec::new();
    let mut deferred_items: Vec<IrInputItem> = Vec::new();

    for (blk_idx, block) in blocks.into_iter().enumerate() {
        match block {
            ContentBlock::Known(KnownBlock::Text { text, mut extra }) => {
                let cache_control = extra.remove("cache_control").filter(nonempty);
                parts.push(IrContentPart::Text {
                    text,
                    cache_control,
                });
            }
            ContentBlock::Known(KnownBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
                mut extra,
            }) => {
                let blk_path = format!("{msg_path}/content/{blk_idx}");
                // Check for nested native-history blocks inside tool_result content.
                if let Some(Value::Array(arr)) = &content {
                    for (sub_idx, sub) in arr.iter().enumerate() {
                        if let Some(native_kind) = anthropic_native_history_kind(sub) {
                            deferred_items.push(IrInputItem::NativeHistory {
                                kind: native_kind,
                                source_path: format!("{blk_path}/content/{sub_idx}"),
                            });
                        }
                    }
                }
                let cache_control = extra.remove("cache_control").filter(nonempty);
                items.push(decode_anthropic_tool_result(
                    tool_use_id,
                    content,
                    is_error,
                    cache_control,
                    blk_path,
                    history,
                ));
            }
            ContentBlock::Unknown(value) => {
                if value.get("type").and_then(Value::as_str) == Some("configuration_update") {
                    use crate::dialects::responses::ResponsesReasoningUpdate;
                    let update = ResponsesReasoningUpdate::from_item(&value);
                    if let Some(effort) = update
                        .resolve(None)
                        .map_err(|_| DialectError::UnexpectedShape("invalid reasoning update"))?
                    {
                        *config_effort_override = Some(effort.as_str().to_owned());
                    }
                } else if let Some(native_kind) = anthropic_native_history_kind(&value) {
                    deferred_items.push(IrInputItem::NativeHistory {
                        kind: native_kind,
                        source_path: format!("{msg_path}/content/{blk_idx}"),
                    });
                } else if matches!(
                    value.get("type").and_then(Value::as_str),
                    Some("image" | "document")
                ) {
                    let blk_path = format!("{msg_path}/content/{blk_idx}");
                    let media_parts = decode_anthropic_media_or_doc_parts(value, &blk_path);
                    history.unsupported_content += usize::from(media_parts.is_empty());
                    parts.extend(media_parts);
                } else if let Some(text) = portable_block_text(&value, history) {
                    parts.push(IrContentPart::Text {
                        text,
                        cache_control: None,
                    });
                }
            }
            other => {
                let blk_path = format!("{msg_path}/content/{blk_idx}");
                if let Some(item) = decode_fallback_block(IrRole::User, other, blk_path, history) {
                    deferred_items.push(item);
                }
            }
        }
    }

    if !parts.is_empty() {
        items.push(IrInputItem::Message {
            role: IrRole::User,
            parts,
            preserve_empty_text: false,
            was_plain_text: false,
            source_path: msg_path.to_owned(),
        });
    }
    items.extend(deferred_items);
    Ok(())
}

fn decode_fallback_block(
    role: IrRole,
    block: ContentBlock,
    path: String,
    history: &mut ToolHistory,
) -> Option<IrInputItem> {
    match block {
        ContentBlock::Known(KnownBlock::Text { text, .. }) => Some(IrInputItem::Message {
            role,
            parts: vec![IrContentPart::Text {
                text,
                cache_control: None,
            }],
            preserve_empty_text: false,
            was_plain_text: true,
            source_path: path,
        }),
        ContentBlock::Known(KnownBlock::Thinking {
            thinking,
            signature,
            ..
        }) => Some(IrInputItem::Reasoning(IrReasoningItem::from_history(
            path,
            Some(thinking),
            "signature",
            signature.as_deref().filter(|s| !s.trim().is_empty()),
            None,
        ))),
        ContentBlock::Known(KnownBlock::ToolUse {
            id,
            name,
            input,
            extra,
        }) => {
            let (thought_signature, thought_signature_path) =
                crate::dialects::responses::codec::decode_thought_signature(
                    extra.get("thought_signature"),
                    &path,
                );
            Some(IrInputItem::ToolCall(IrToolCall {
                call_id: id,
                name,
                namespace: None,
                kind: IrToolCallKind::Function,
                arguments: IrToolArguments::JsonValue(input),
                is_unfinished: says_unfinished(&extra),
                execution_is_client: true,
                thought_signature,
                thought_signature_path,
                cache_control: None,
                source_path: path,
            }))
        }
        ContentBlock::Known(KnownBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
            mut extra,
        }) => {
            let cache_control = extra.remove("cache_control").filter(nonempty);
            Some(decode_anthropic_tool_result(
                tool_use_id,
                content,
                is_error,
                cache_control,
                path,
                history,
            ))
        }
        ContentBlock::Unknown(value) => {
            if let Some(native_kind) = anthropic_native_history_kind(&value) {
                return Some(IrInputItem::NativeHistory {
                    kind: native_kind,
                    source_path: path,
                });
            }
            portable_block_text(&value, history).map(|text| IrInputItem::Message {
                role,
                parts: vec![IrContentPart::Text {
                    text,
                    cache_control: None,
                }],
                preserve_empty_text: false,
                was_plain_text: true,
                source_path: path,
            })
        }
    }
}

fn decode_anthropic_tool_result(
    call_id: String,
    content: Option<Value>,
    is_error: Option<bool>,
    cache_control: Option<Value>,
    path: String,
    history: &mut ToolHistory,
) -> IrInputItem {
    let is_error = is_error == Some(true);
    let ir_content = match content {
        None | Some(Value::Null) => IrToolResultContent::Text {
            text: String::new(),
            empty_placeholder: true,
        },
        Some(Value::String(text)) => IrToolResultContent::Text {
            text,
            empty_placeholder: true,
        },
        Some(Value::Array(blocks)) => {
            let mut parts = Vec::new();
            let unsupported_before = history.unsupported_content;
            for (idx, block) in blocks.into_iter().enumerate() {
                if block.get("type").and_then(Value::as_str) == Some("text") {
                    let Value::Object(mut object) = block else {
                        unreachable!();
                    };
                    if let Some(Value::String(text)) = object.remove("text")
                        && !text.is_empty()
                    {
                        let cache_control = object.remove("cache_control").filter(nonempty);
                        parts.push(IrContentPart::Text {
                            text,
                            cache_control,
                        });
                    }
                } else if matches!(
                    block.get("type").and_then(Value::as_str),
                    Some("image" | "document")
                ) {
                    let sub_path = format!("{path}/content/{idx}");
                    let media_parts = decode_anthropic_media_or_doc_parts(block, &sub_path);
                    history.unsupported_content += usize::from(media_parts.is_empty());
                    parts.extend(media_parts);
                } else if let Some(text) = portable_block_text(&block, history) {
                    parts.push(IrContentPart::Text {
                        text,
                        cache_control: None,
                    });
                }
            }
            IrToolResultContent::Parts {
                parts,
                raw_parts: None,
                // The tool did return something if a block was left out.
                empty_placeholder: history.unsupported_content == unsupported_before,
            }
        }
        Some(other) => IrToolResultContent::RawJson(other),
    };
    IrInputItem::ToolResult(IrToolResult {
        call_id,
        kind: IrToolCallKind::Function,
        execution_is_client: true,
        is_error,
        content: ir_content,
        cache_control,
        source_path: path,
    })
}

fn anthropic_native_history_kind(value: &Value) -> Option<IrNativeHistoryKind> {
    match value.get("type").and_then(Value::as_str)? {
        "redacted_thinking" => Some(IrNativeHistoryKind::RedactedThinking),
        "server_tool_use" if !crate::web_search::is_web_search_server_call(value) => {
            Some(IrNativeHistoryKind::ServerToolUse)
        }
        "web_search_tool_result" if crate::web_search::search_result_is_opaque(value) => {
            Some(IrNativeHistoryKind::WebSearchToolResult)
        }
        // Search calls and public results render as portable text instead of
        // opaque history; opaque results above stay native.
        "server_tool_use" | "web_search_tool_result" => None,
        "compaction" => Some(IrNativeHistoryKind::CompactionBlock),
        "mcp_tool_use" => Some(IrNativeHistoryKind::McpToolUse),
        "mcp_tool_result" => Some(IrNativeHistoryKind::McpToolResult),
        "container_upload" => Some(IrNativeHistoryKind::ContainerUpload),
        _ => None,
    }
}

fn decode_anthropic_media_or_doc_parts(value: Value, path: &str) -> Vec<IrContentPart> {
    let Value::Object(mut object) = value else {
        return Vec::new();
    };
    let cache_control = object.remove("cache_control").filter(nonempty);
    let Some(Value::String(block_type)) = object.remove("type") else {
        return Vec::new();
    };
    match block_type.as_str() {
        "image" => {
            let Some(Value::Object(mut source)) = object.remove("source") else {
                return Vec::new();
            };
            let Some(Value::String(source_type)) = source.remove("type") else {
                return Vec::new();
            };
            let ir_source = match source_type.as_str() {
                "base64" => {
                    let Some(Value::String(data)) = source.remove("data") else {
                        return Vec::new();
                    };
                    if data.is_empty() {
                        return Vec::new();
                    }
                    let media_type = match source.remove("media_type") {
                        Some(Value::String(media_type)) if !media_type.is_empty() => media_type,
                        _ => "image/png".to_owned(),
                    };
                    IrMediaSource::inline_base64(media_type, data)
                }
                "url" => {
                    let Some(Value::String(url)) = source.remove("url") else {
                        return Vec::new();
                    };
                    IrMediaSource::RemoteUrl { url }
                }
                "file" => {
                    let Some(Value::String(file_id)) = source.remove("file_id") else {
                        return Vec::new();
                    };
                    if file_id.is_empty() {
                        return Vec::new();
                    }
                    IrMediaSource::ProviderFileId { file_id }
                }
                _ => return Vec::new(),
            };
            vec![IrContentPart::Media(IrMedia {
                kind: IrMediaKind::Image { detail: None },
                source: ir_source,
                cache_control,
                source_path: path.to_owned(),
            })]
        }
        "document" => {
            let Some(Value::Object(mut source)) = object.remove("source") else {
                return Vec::new();
            };
            let filename = match object.remove("title") {
                Some(Value::String(title)) if !title.is_empty() => title,
                _ => "document.pdf".to_owned(),
            };
            let Some(Value::String(source_type)) = source.remove("type") else {
                return Vec::new();
            };
            match source_type.as_str() {
                "text" => {
                    let Some(Value::String(data)) = source.remove("data") else {
                        return Vec::new();
                    };
                    if data.is_empty() {
                        Vec::new()
                    } else {
                        vec![IrContentPart::Text {
                            text: data,
                            cache_control,
                        }]
                    }
                }
                "base64" => {
                    let Some(Value::String(mut data)) = source.remove("data") else {
                        return Vec::new();
                    };
                    if data.is_empty() {
                        return Vec::new();
                    }
                    crate::ir::normalize_inline_base64_in_place(&mut data);
                    let media_type = match source.remove("media_type") {
                        Some(Value::String(media_type)) if !media_type.is_empty() => media_type,
                        _ => "application/pdf".to_owned(),
                    };
                    if media_type.starts_with("text/")
                        && let Some(text) = decode_base64_text(&data)
                    {
                        return vec![IrContentPart::Text {
                            text,
                            cache_control,
                        }];
                    }
                    vec![IrContentPart::Media(IrMedia {
                        kind: IrMediaKind::Document {
                            filename: Some(filename),
                        },
                        source: IrMediaSource::InlineBase64 { media_type, data },
                        cache_control,
                        source_path: path.to_owned(),
                    })]
                }
                "url" => {
                    let Some(Value::String(url)) = source.remove("url") else {
                        return Vec::new();
                    };
                    vec![IrContentPart::Media(IrMedia {
                        kind: IrMediaKind::Document {
                            filename: Some(filename),
                        },
                        source: IrMediaSource::RemoteUrl { url },
                        cache_control,
                        source_path: path.to_owned(),
                    })]
                }
                "file" => {
                    let Some(Value::String(file_id)) = source.remove("file_id") else {
                        return Vec::new();
                    };
                    if file_id.is_empty() {
                        return Vec::new();
                    }
                    vec![IrContentPart::Media(IrMedia {
                        kind: IrMediaKind::Document {
                            filename: Some(filename),
                        },
                        source: IrMediaSource::ProviderFileId { file_id },
                        cache_control,
                        source_path: path.to_owned(),
                    })]
                }
                "content" => {
                    let Some(Value::Array(entries)) = source.remove("content") else {
                        return Vec::new();
                    };
                    let mut out = Vec::new();
                    let mut texts: Vec<String> = Vec::new();
                    let flush_texts = |out: &mut Vec<IrContentPart>, texts: &mut Vec<String>| {
                        if texts.is_empty() {
                            return;
                        }
                        let text = if texts.len() == 1 {
                            texts.pop().unwrap_or_default()
                        } else {
                            let joined = texts.join("\n");
                            texts.clear();
                            joined
                        };
                        out.push(IrContentPart::Text {
                            text,
                            cache_control: None,
                        });
                    };
                    for (sub_idx, part) in entries.into_iter().enumerate() {
                        if part.get("type").and_then(Value::as_str) == Some("text") {
                            if let Value::Object(mut obj) = part
                                && let Some(Value::String(t)) = obj.remove("text")
                                && !t.is_empty()
                            {
                                texts.push(t);
                            }
                        } else if part.get("type").and_then(Value::as_str) == Some("image") {
                            flush_texts(&mut out, &mut texts);
                            out.extend(decode_anthropic_media_or_doc_parts(
                                part,
                                &format!("{path}/source/content/{sub_idx}"),
                            ));
                        }
                    }
                    flush_texts(&mut out, &mut texts);
                    if let Some(ctrl) = cache_control
                        && let Some(last) = out.last_mut()
                    {
                        match last {
                            IrContentPart::Text { cache_control, .. } => {
                                *cache_control = Some(ctrl);
                            }
                            IrContentPart::Media(m) => {
                                m.cache_control = Some(ctrl);
                            }
                            IrContentPart::Unsupported { .. } => {}
                        }
                    }
                    out
                }
                _ => Vec::new(),
            }
        }
        _ => Vec::new(),
    }
}

fn decode_base64_text(data: &str) -> Option<String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .ok()?;
    String::from_utf8(bytes).ok()
}

/// The text of a block, or `None` and a report that it is left out.
fn portable_block_text(value: &Value, history: &mut ToolHistory) -> Option<String> {
    match value.get("type").and_then(Value::as_str) {
        // Counted as a result, or applied as a setting of the request.
        Some("tool_result" | "tool_addition" | "configuration_update") => None,
        _ => history.if_supported(anthropic_block_text(value)),
    }
}

fn anthropic_block_text(value: &Value) -> Option<String> {
    let object = value.as_object()?;
    match object.get("type").and_then(Value::as_str)? {
        "server_tool_use" => {
            let name = object.get("name").and_then(Value::as_str)?;
            let input = object.get("input");
            let detail = match name {
                "web_search" | "web_search_preview" => input
                    .and_then(|input| input.get("query"))
                    .and_then(Value::as_str),
                "web_fetch" => input
                    .and_then(|input| input.get("url"))
                    .and_then(Value::as_str),
                _ => None,
            };
            Some(match detail {
                Some(detail) => format!("[{}: {detail}]", server_tool_label(name)),
                None => format!("[{}]", server_tool_label(name)),
            })
        }
        "tool_reference" | "tool_definition" => object
            .get("tool_name")
            .or_else(|| {
                object
                    .get("definition")
                    .and_then(|definition| definition.get("name"))
            })
            .and_then(Value::as_str)
            .map(|name| format!("Tool {name} is loaded and can be called now.")),
        "tool_search_tool_result" => {
            let content = object.get("content")?;
            if let Some(error) = tool_result_error_text(content) {
                return Some(error);
            }
            let references = content.get("tool_references")?.as_array()?;
            let text = references
                .iter()
                .filter_map(|reference| reference.get("tool_name").and_then(Value::as_str))
                .map(|name| format!("[tool] {name}"))
                .collect::<Vec<_>>()
                .join("\n");
            (!text.is_empty()).then_some(text)
        }
        "web_search_tool_result" => {
            let content = object.get("content")?;
            if let Some(error) = tool_result_error_text(content) {
                return Some(error);
            }
            let results = content.as_array()?;
            let text = results
                .iter()
                .filter_map(|result| {
                    let title = result
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let url = result
                        .get("url")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    (!title.is_empty() || !url.is_empty())
                        .then(|| format!("{title} {url}").trim().to_owned())
                })
                .collect::<Vec<_>>()
                .join("\n");
            Some(if text.is_empty() {
                "[web search results]".to_owned()
            } else {
                text
            })
        }
        "web_fetch_tool_result" => {
            let content = object.get("content")?;
            if let Some(error) = tool_result_error_text(content) {
                return Some(error);
            }
            let body = content.get("content")?;
            Some(
                body.pointer("/source/data")
                    .or_else(|| body.get("text"))
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| "[web fetch result]".to_owned()),
            )
        }
        "code_execution_tool_result" | "bash_code_execution_tool_result" => {
            let content = object.get("content")?;
            if let Some(error) = tool_result_error_text(content) {
                return Some(error);
            }
            let text = ["stdout", "stderr"]
                .into_iter()
                .filter_map(|field| content.get(field).and_then(Value::as_str))
                .filter(|line| !line.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            Some(if text.is_empty() {
                "[code execution result]".to_owned()
            } else {
                text
            })
        }
        "text_editor_code_execution_tool_result" => {
            let content = object.get("content")?;
            if let Some(error) = tool_result_error_text(content) {
                return Some(error);
            }
            Some(
                content
                    .get("text")
                    .or_else(|| content.get("stdout"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| "[code execution result]".to_owned()),
            )
        }
        "search_result" => {
            let title = object
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let source = object
                .get("source")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let content = object
                .get("content")
                .and_then(Value::as_array)
                .map(|parts| {
                    parts
                        .iter()
                        .filter_map(|part| part.get("text").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default();
            let text = format!("{title} {source}\n{content}").trim().to_owned();
            (!text.is_empty()).then_some(text)
        }
        "container_upload" => object
            .get("file_id")
            .and_then(Value::as_str)
            .map(|file_id| format!("[uploaded file {file_id}]")),
        _ => None,
    }
}

fn server_tool_label(name: &str) -> &str {
    match name {
        "web_search" | "web_search_preview" => "web search",
        "web_fetch" => "web fetch",
        "code_execution" | "bash_code_execution" => "code execution",
        "text_editor_code_execution" => "text editor",
        _ => name,
    }
}

fn tool_result_error_text(content: &Value) -> Option<String> {
    let code = content.get("error_code").and_then(Value::as_str)?;
    Some(format!("[tool error: {code}]"))
}
