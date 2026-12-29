//! OpenAI Responses input items, content parts, and media URIs → Neutral IR decoder.

use serde_json::{Value, json};

use crate::{
    Result,
    dialects::responses::{
        self, Item, KnownItem, MessageContent, ResponsesInputItemKind,
        tool_search::normalized_tool_search_output, types::says_incomplete,
    },
    ir::{
        IrCallSignature, IrContentPart, IrInputItem, IrMedia, IrMediaKind, IrMediaSource,
        IrNativeHistoryKind, IrReasoningItem, IrRole, IrToolArguments, IrToolCall, IrToolCallKind,
        IrToolResult, IrToolResultContent, TOOL_ERROR_PREFIX, TOOL_SEARCH_PROXY_NAME,
        value_nonempty as nonempty,
    },
    tools::arguments::argument_text,
};

use super::{reasoning_extra_text, summary_text_opt};

/// The call ID of an item that is a result.
pub(super) fn result_id(item: &Item) -> Option<&str> {
    match item {
        Item::Known(KnownItem::FunctionCallOutput { call_id, .. }) => Some(call_id),
        Item::Known(_) => None,
        Item::Unknown(raw) => {
            let is_result = raw.get("type")?.as_str()?.ends_with("_output");
            let call_id = raw.get("call_id").and_then(Value::as_str);
            is_result.then(|| call_id.unwrap_or_default())
        }
    }
}

pub(super) fn decode_input_item(item: Item, path: String) -> Result<Option<IrInputItem>> {
    match item {
        Item::Known(known) => Ok(Some(match known {
            KnownItem::Message { role, content, .. } => {
                let ir_role = match role.as_str() {
                    "user" => IrRole::User,
                    "assistant" => IrRole::Assistant,
                    "system" => IrRole::System,
                    "developer" => IrRole::Developer,
                    "tool" | "function" => IrRole::Tool,
                    _ => IrRole::Other,
                };
                match content {
                    MessageContent::Text(text) => IrInputItem::Message {
                        role: ir_role,
                        parts: vec![IrContentPart::Text {
                            text,
                            cache_control: None,
                        }],
                        preserve_empty_text: false,
                        was_plain_text: true,
                        source_path: path,
                    },
                    MessageContent::Parts(parts) => {
                        let preserve_empty_text =
                            parts.iter().any(|part| part.get("cache_control").is_some());
                        let decoded_parts = parts
                            .into_iter()
                            .enumerate()
                            .map(|(idx, part)| {
                                decode_responses_part(part, format!("{path}/content/{idx}"))
                            })
                            .collect();
                        IrInputItem::Message {
                            role: ir_role,
                            parts: decoded_parts,
                            preserve_empty_text,
                            was_plain_text: false,
                            source_path: path,
                        }
                    }
                }
            }
            KnownItem::Reasoning {
                summary,
                encrypted_content,
                mut extra,
            } => {
                let visible =
                    summary_text_opt(summary.as_ref()).or_else(|| reasoning_extra_text(&extra));
                IrInputItem::Reasoning(IrReasoningItem::from_history(
                    path,
                    visible,
                    "encrypted_content",
                    encrypted_content.as_deref().filter(|v| !v.is_empty()),
                    extra.remove("reasoning_details"),
                ))
            }
            KnownItem::FunctionCall {
                call_id,
                name,
                arguments,
                extra,
            } => decode_function_call(call_id, name, arguments, extra, path),
            KnownItem::FunctionCallOutput {
                call_id,
                output,
                extra,
            } => decode_function_output(call_id, output, extra, path),
        })),
        Item::Unknown(value) => decode_unknown_input_item(value, path),
    }
}

fn decode_function_call(
    call_id: String,
    name: String,
    arguments: String,
    mut extra: serde_json::Map<String, Value>,
    path: String,
) -> IrInputItem {
    let namespace = remove_string_opt(&mut extra, "namespace");
    let (thought_signature, thought_signature_path) =
        decode_thought_signature(extra.get("thought_signature"), &path);
    let cache_control = extra.remove("cache_control");
    IrInputItem::ToolCall(IrToolCall {
        call_id,
        name,
        namespace,
        kind: IrToolCallKind::Function,
        arguments: IrToolArguments::JsonString(arguments),
        is_unfinished: says_incomplete(&extra),
        execution_is_client: true,
        thought_signature,
        thought_signature_path,
        cache_control,
        source_path: path,
    })
}

fn decode_function_output(
    call_id: String,
    output: Value,
    mut extra: serde_json::Map<String, Value>,
    path: String,
) -> IrInputItem {
    let (content, is_error) = decode_tool_output(output, &format!("{path}/output"));
    let cache_control = extra.remove("cache_control");
    IrInputItem::ToolResult(IrToolResult {
        call_id,
        kind: IrToolCallKind::Function,
        execution_is_client: true,
        is_error,
        content,
        cache_control,
        source_path: path,
    })
}

fn remove_string_opt(object: &mut serde_json::Map<String, Value>, key: &str) -> Option<String> {
    match object.remove(key) {
        Some(Value::String(text)) => Some(text),
        _ => None,
    }
}

fn decode_unknown_input_item(value: Value, path: String) -> Result<Option<IrInputItem>> {
    if let Value::String(text) = value {
        return Ok(Some(IrInputItem::Message {
            role: IrRole::User,
            parts: vec![IrContentPart::Text {
                text,
                cache_control: None,
            }],
            preserve_empty_text: false,
            was_plain_text: true,
            source_path: path,
        }));
    }
    let Value::Object(mut object) = value else {
        return Ok(Some(IrInputItem::NativeHistory {
            kind: IrNativeHistoryKind::UnsupportedResponsesItem,
            source_path: path,
        }));
    };
    let kind_str = object
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    match ResponsesInputItemKind::from_type_str(&kind_str) {
        ResponsesInputItemKind::ContentPart => {
            if matches!(kind_str.as_str(), "input_text" | "text") {
                let text = remove_string_opt(&mut object, "text").unwrap_or_default();
                Ok(Some(IrInputItem::Message {
                    role: IrRole::User,
                    parts: vec![IrContentPart::Text {
                        text,
                        cache_control: None,
                    }],
                    preserve_empty_text: false,
                    was_plain_text: true,
                    source_path: path,
                }))
            } else {
                let part = decode_responses_part(Value::Object(object), path.clone());
                Ok(Some(IrInputItem::Message {
                    role: IrRole::User,
                    parts: vec![part],
                    preserve_empty_text: false,
                    was_plain_text: false,
                    source_path: path,
                }))
            }
        }
        ResponsesInputItemKind::ConfigurationUpdate | ResponsesInputItemKind::AdditionalTools => {
            Ok(None)
        }
        ResponsesInputItemKind::ItemReference => Ok(Some(IrInputItem::NativeHistory {
            kind: IrNativeHistoryKind::ItemReference,
            source_path: path,
        })),
        ResponsesInputItemKind::WebSearchCall => {
            let item = Value::Object(object);
            let text = crate::web_search::is_portable_search_item(&item)
                .then(|| crate::web_search::responses_search_text(&item))
                .flatten();
            Ok(Some(match text {
                Some(text) => IrInputItem::Message {
                    role: IrRole::Assistant,
                    parts: vec![IrContentPart::Text {
                        text,
                        cache_control: None,
                    }],
                    preserve_empty_text: false,
                    was_plain_text: false,
                    source_path: path,
                },
                None => IrInputItem::NativeHistory {
                    kind: IrNativeHistoryKind::WebSearchCall,
                    source_path: path,
                },
            }))
        }
        ResponsesInputItemKind::Compaction => {
            let native_kind = if kind_str == "compaction_trigger" {
                IrNativeHistoryKind::UnsupportedResponsesItem
            } else {
                IrNativeHistoryKind::Compaction
            };
            Ok(Some(IrInputItem::NativeHistory {
                kind: native_kind,
                source_path: path,
            }))
        }
        ResponsesInputItemKind::AgentMessage => {
            let text = responses::agent_message_text(&object)?;
            if text.is_empty() {
                return Ok(None);
            }
            Ok(Some(IrInputItem::Message {
                role: IrRole::User,
                parts: vec![IrContentPart::Text {
                    text,
                    cache_control: None,
                }],
                preserve_empty_text: false,
                was_plain_text: true,
                source_path: path,
            }))
        }
        // Not a known item, because a field is missing or has another type.
        ResponsesInputItemKind::ToolCall if kind_str == "function_call" => {
            let call_id = remove_string_opt(&mut object, "call_id").unwrap_or_default();
            let name = remove_string_opt(&mut object, "name").unwrap_or_default();
            let arguments = argument_text(object.get("arguments")).unwrap_or_default();
            let arguments = arguments.into_owned();
            Ok(Some(decode_function_call(
                call_id, name, arguments, object, path,
            )))
        }
        ResponsesInputItemKind::ToolOutput if kind_str == "function_call_output" => {
            let call_id = remove_string_opt(&mut object, "call_id").unwrap_or_default();
            let output = object.remove("output").unwrap_or(Value::Null);
            Ok(Some(decode_function_output(call_id, output, object, path)))
        }
        ResponsesInputItemKind::ToolCall if kind_str == "custom_tool_call" => {
            let (thought_signature, thought_signature_path) =
                decode_thought_signature(object.get("thought_signature"), &path);
            let call_id = remove_string_opt(&mut object, "call_id").unwrap_or_default();
            let name = remove_string_opt(&mut object, "name").unwrap_or_default();
            let input = remove_string_opt(&mut object, "input").unwrap_or_default();
            Ok(Some(IrInputItem::ToolCall(IrToolCall {
                call_id,
                name,
                namespace: None,
                kind: IrToolCallKind::Custom,
                arguments: IrToolArguments::RawText(input),
                is_unfinished: says_incomplete(&object),
                execution_is_client: true,
                thought_signature,
                thought_signature_path,
                cache_control: None,
                source_path: path,
            })))
        }
        ResponsesInputItemKind::ToolSearchCall => {
            let execution_is_client =
                object.get("execution").and_then(Value::as_str) == Some("client");
            let (thought_signature, thought_signature_path) =
                decode_thought_signature(object.get("thought_signature"), &path);
            let call_id = remove_string_opt(&mut object, "call_id").unwrap_or_default();
            let arguments = object.remove("arguments").unwrap_or_else(|| json!({}));
            Ok(Some(IrInputItem::ToolCall(IrToolCall {
                call_id,
                name: TOOL_SEARCH_PROXY_NAME.to_owned(),
                namespace: None,
                kind: IrToolCallKind::ToolSearch,
                arguments: IrToolArguments::JsonValue(arguments),
                is_unfinished: says_incomplete(&object),
                execution_is_client,
                thought_signature,
                thought_signature_path,
                cache_control: None,
                source_path: path,
            })))
        }
        ResponsesInputItemKind::ToolOutput if kind_str == "custom_tool_call_output" => {
            let call_id = remove_string_opt(&mut object, "call_id").unwrap_or_default();
            let raw_output = object.remove("output").unwrap_or(Value::Null);
            let (content, is_error) = decode_tool_output(raw_output, &format!("{path}/output"));
            Ok(Some(IrInputItem::ToolResult(IrToolResult {
                call_id,
                kind: IrToolCallKind::Custom,
                execution_is_client: true,
                is_error,
                content,
                cache_control: None,
                source_path: path,
            })))
        }
        ResponsesInputItemKind::ToolSearchOutput => {
            let execution_is_client =
                object.get("execution").and_then(Value::as_str) == Some("client");
            let content = if execution_is_client {
                let normalized = normalized_tool_search_output(&object)?;
                let (content, _) = decode_tool_output(normalized, &format!("{path}/output"));
                content
            } else {
                IrToolResultContent::Text {
                    text: String::new(),
                    empty_placeholder: false,
                }
            };
            let call_id = remove_string_opt(&mut object, "call_id").unwrap_or_default();
            Ok(Some(IrInputItem::ToolResult(IrToolResult {
                call_id,
                kind: IrToolCallKind::ToolSearch,
                execution_is_client,
                is_error: false,
                content,
                cache_control: None,
                source_path: path,
            })))
        }
        ResponsesInputItemKind::Message
        | ResponsesInputItemKind::ToolCall
        | ResponsesInputItemKind::ToolOutput
        | ResponsesInputItemKind::ClockCall
        | ResponsesInputItemKind::ClockCallOutput
        | ResponsesInputItemKind::ReasoningDeadline
        | ResponsesInputItemKind::CurrentTimeReminder
        | ResponsesInputItemKind::Reasoning
        | ResponsesInputItemKind::Unknown => Ok(Some(IrInputItem::NativeHistory {
            kind: IrNativeHistoryKind::UnsupportedResponsesItem,
            source_path: path,
        })),
    }
}

pub(crate) fn decode_thought_signature(
    value: Option<&Value>,
    item_path: &str,
) -> (Option<IrCallSignature>, Option<String>) {
    let Some(value) = value.filter(|value| nonempty(value)) else {
        return (None, None);
    };
    let sig_path = format!("{item_path}/thought_signature");
    let decoded = value.as_str().and_then(|raw| {
        if raw == crate::reasoning::SKIP_THOUGHT_SIGNATURE {
            return Some(crate::reasoning::SKIP_THOUGHT_SIGNATURE.to_owned());
        }
        crate::reasoning::decode_gemini_signature(raw)
            .ok()
            .flatten()
    });
    match decoded {
        Some(sig) => (Some(IrCallSignature::Gemini(sig)), Some(sig_path)),
        None => (
            Some(IrCallSignature::InvalidCarrier {
                source_path: sig_path.clone(),
            }),
            Some(sig_path),
        ),
    }
}

fn decode_tool_output(output: Value, output_path: &str) -> (IrToolResultContent, bool) {
    match output {
        Value::String(text) => {
            if let Some(rest) = text.strip_prefix(TOOL_ERROR_PREFIX) {
                (
                    IrToolResultContent::Text {
                        text: rest.to_owned(),
                        empty_placeholder: false,
                    },
                    true,
                )
            } else {
                (
                    IrToolResultContent::Text {
                        text,
                        empty_placeholder: false,
                    },
                    false,
                )
            }
        }
        Value::Array(parts) => {
            let decoded = parts
                .iter()
                .enumerate()
                .map(|(idx, part)| {
                    decode_responses_part(part.clone(), format!("{output_path}/{idx}"))
                })
                .collect();
            (
                IrToolResultContent::Parts {
                    parts: decoded,
                    raw_parts: Some(parts),
                    empty_placeholder: false,
                },
                false,
            )
        }
        other => (IrToolResultContent::RawJson(other), false),
    }
}

pub(crate) fn decode_responses_part(part: Value, path: String) -> IrContentPart {
    #[derive(Clone, Copy)]
    enum PartKind {
        Text,
        Refusal,
        Image,
        File,
        Audio,
        AudioUrl,
        Unsupported,
    }

    let Value::Object(mut object) = part else {
        return IrContentPart::Unsupported { source_path: path };
    };
    let kind = match object.get("type").and_then(Value::as_str) {
        Some("input_text" | "output_text" | "text") => PartKind::Text,
        Some("refusal") => PartKind::Refusal,
        Some("input_image" | "image_url") => PartKind::Image,
        Some("input_file" | "file") => PartKind::File,
        Some("input_audio") => PartKind::Audio,
        Some("audio_url") => PartKind::AudioUrl,
        _ => PartKind::Unsupported,
    };
    match kind {
        PartKind::Text | PartKind::Refusal => {
            let field = match kind {
                PartKind::Refusal => "refusal",
                _ => "text",
            };
            let Some(text) = remove_string_opt(&mut object, field) else {
                return IrContentPart::Unsupported { source_path: path };
            };
            let cache_control = object.remove("cache_control");
            IrContentPart::Text {
                text,
                cache_control,
            }
        }
        PartKind::Image => {
            let has_file_id = object.get("file_id").is_some_and(|value| !value.is_null());
            let has_uri = !has_file_id
                && object.get("image_url").is_some_and(|val| {
                    val.is_string() || val.get("url").is_some_and(Value::is_string)
                });
            if !has_file_id && !has_uri {
                let cache_control = object.get("cache_control").cloned();
                let detail = object
                    .get("detail")
                    .or_else(|| object.get("image_url").and_then(|val| val.get("detail")))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                return IrContentPart::Media(IrMedia {
                    kind: IrMediaKind::Image { detail },
                    source: IrMediaSource::Invalid { raw: Some(object) },
                    cache_control,
                    source_path: path,
                });
            }
            let cache_control = object.remove("cache_control");
            let detail = match object.remove("detail") {
                Some(Value::String(detail)) => Some(detail),
                Some(_) => None,
                None => object
                    .get_mut("image_url")
                    .and_then(Value::as_object_mut)
                    .and_then(|val| remove_string_opt(val, "detail")),
            };
            let source = if has_file_id {
                let file_id = remove_string_opt(&mut object, "file_id").unwrap_or_default();
                IrMediaSource::ProviderFileId { file_id }
            } else {
                let uri = match object.remove("image_url") {
                    Some(Value::String(uri)) => uri,
                    Some(Value::Object(mut image_url)) => {
                        remove_string_opt(&mut image_url, "url").unwrap_or_default()
                    }
                    _ => unreachable!(),
                };
                decode_media_uri_owned(uri)
            };
            IrContentPart::Media(IrMedia {
                kind: IrMediaKind::Image { detail },
                source,
                cache_control,
                source_path: path,
            })
        }
        PartKind::File => decode_file_part(object, path),
        PartKind::Audio => decode_audio_part(object, path),
        PartKind::AudioUrl => decode_audio_url_part(object, path),
        PartKind::Unsupported => IrContentPart::Unsupported { source_path: path },
    }
}

fn decode_file_part(mut object: serde_json::Map<String, Value>, path: String) -> IrContentPart {
    let has_nested_file = object.get("file").is_some_and(Value::is_object);
    let outer_cache_control = if has_nested_file {
        object.remove("cache_control")
    } else {
        None
    };
    let mut file = if has_nested_file {
        let Some(Value::Object(file)) = object.remove("file") else {
            unreachable!();
        };
        file
    } else {
        object
    };
    let has_file_id = file.get("file_id").is_some_and(|v| !v.is_null());
    let file_data_offsets = (!has_file_id)
        .then(|| {
            file.get("file_data")
                .and_then(Value::as_str)
                .and_then(parse_base64_data_uri_offsets)
        })
        .flatten();
    let has_valid_file_url = !has_file_id
        && file_data_offsets.is_none()
        && file.get("file_data").and_then(Value::as_str).is_none()
        && file
            .get("file_url")
            .and_then(Value::as_str)
            .is_some_and(|url| {
                let trimmed = url.trim();
                trimmed.starts_with("http://") || trimmed.starts_with("https://")
            });
    if !has_file_id && file_data_offsets.is_none() && !has_valid_file_url {
        let cache_control = if has_nested_file {
            outer_cache_control
        } else {
            file.get("cache_control").cloned()
        };
        let filename = file
            .get("filename")
            .and_then(Value::as_str)
            .map(str::to_owned);
        return IrContentPart::Media(IrMedia {
            kind: IrMediaKind::Document { filename },
            source: IrMediaSource::Invalid { raw: Some(file) },
            cache_control,
            source_path: path,
        });
    }
    let cache_control = if has_nested_file {
        outer_cache_control
    } else {
        file.remove("cache_control")
    };
    let filename = remove_string_opt(&mut file, "filename");
    let source = if has_file_id {
        let file_id = remove_string_opt(&mut file, "file_id").unwrap_or_default();
        IrMediaSource::ProviderFileId { file_id }
    } else if let Some(offsets) = file_data_offsets {
        let Some(Value::String(file_data)) = file.remove("file_data") else {
            unreachable!();
        };
        let (media_type, data) = strip_data_uri_in_place(file_data, offsets);
        IrMediaSource::inline_base64(media_type, data)
    } else {
        let Some(Value::String(file_url)) = file.remove("file_url") else {
            unreachable!();
        };
        IrMediaSource::RemoteUrl {
            url: trim_in_place(file_url),
        }
    };
    let kind = match &source {
        IrMediaSource::InlineBase64 { media_type, .. } if is_audio_mime(media_type) => {
            IrMediaKind::Audio {
                format: audio_format_from_mime(media_type),
            }
        }
        _ => IrMediaKind::Document { filename },
    };
    IrContentPart::Media(IrMedia {
        kind,
        source,
        cache_control,
        source_path: path,
    })
}

fn decode_audio_part(mut object: serde_json::Map<String, Value>, path: String) -> IrContentPart {
    let has_nested_audio = object.get("input_audio").is_some_and(Value::is_object);
    let outer_cache_control = if has_nested_audio {
        object.remove("cache_control")
    } else {
        None
    };
    if has_nested_audio && object.get("file_id").is_some_and(|v| !v.is_null()) {
        let file_id = remove_string_opt(&mut object, "file_id").unwrap_or_default();
        return IrContentPart::Media(IrMedia {
            kind: IrMediaKind::Audio { format: None },
            source: IrMediaSource::ProviderFileId { file_id },
            cache_control: outer_cache_control,
            source_path: path,
        });
    }
    let mut audio = if has_nested_audio {
        let Some(Value::Object(audio)) = object.remove("input_audio") else {
            unreachable!();
        };
        audio
    } else {
        object
    };
    if audio.get("file_id").is_some_and(|v| !v.is_null()) {
        let cache_control = if has_nested_audio {
            outer_cache_control
        } else {
            audio.remove("cache_control")
        };
        let file_id = remove_string_opt(&mut audio, "file_id").unwrap_or_default();
        return IrContentPart::Media(IrMedia {
            kind: IrMediaKind::Audio { format: None },
            source: IrMediaSource::ProviderFileId { file_id },
            cache_control,
            source_path: path,
        });
    }
    let (payload_key, raw_data) = if let Some(data) = audio.get("data").and_then(Value::as_str) {
        ("data", Some(data))
    } else if let Some(url) = audio.get("audio_url").and_then(Value::as_str) {
        ("audio_url", Some(url))
    } else if let Some(url) = audio
        .get("audio_url")
        .and_then(|value| value.get("url"))
        .and_then(Value::as_str)
    {
        ("audio_url_obj", Some(url))
    } else {
        ("data", None)
    };
    let raw_format = audio
        .get("format")
        .and_then(|value| {
            value
                .as_str()
                .or_else(|| value.get("type").and_then(Value::as_str))
        })
        .map(str::trim)
        .filter(|f| !f.is_empty());
    let is_data_uri = raw_data.is_some_and(has_data_uri_prefix);
    let data_uri_offsets = raw_data.filter(|_| is_data_uri).and_then(|d| {
        let offsets = parse_base64_data_uri_offsets(d)?;
        is_audio_mime(&d[offsets.media_type_start..offsets.media_type_end]).then_some(offsets)
    });
    let valid_raw = payload_key == "data"
        && !is_data_uri
        && raw_data.is_some_and(|d| !d.trim().is_empty())
        && raw_format.is_some();
    if data_uri_offsets.is_none() && !valid_raw {
        let cache_control = if has_nested_audio {
            outer_cache_control
        } else {
            audio.get("cache_control").cloned()
        };
        let format = raw_format.map(str::to_ascii_lowercase);
        return IrContentPart::Media(IrMedia {
            kind: IrMediaKind::Audio { format },
            source: IrMediaSource::Invalid { raw: Some(audio) },
            cache_control,
            source_path: path,
        });
    }
    let cache_control = if has_nested_audio {
        outer_cache_control
    } else {
        audio.remove("cache_control")
    };
    let data = match payload_key {
        "data" => match audio.remove("data") {
            Some(Value::String(data)) => data,
            _ => unreachable!(),
        },
        "audio_url" => match audio.remove("audio_url") {
            Some(Value::String(data)) => data,
            _ => unreachable!(),
        },
        "audio_url_obj" => match audio
            .remove("audio_url")
            .and_then(|mut value| value.as_object_mut()?.remove("url"))
        {
            Some(Value::String(data)) => data,
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let explicit_format = audio
        .remove("format")
        .and_then(|value| match value {
            Value::String(text) => Some(text),
            Value::Object(mut obj) => remove_string_opt(&mut obj, "type"),
            _ => None,
        })
        .filter(|f| !f.trim().is_empty());
    if let Some(offsets) = data_uri_offsets {
        let (media_type, data) = strip_data_uri_in_place(data, offsets);
        let format = explicit_format
            .as_deref()
            .map(normalize_audio_format)
            .or_else(|| audio_format_from_mime(&media_type));
        return IrContentPart::Media(IrMedia {
            kind: IrMediaKind::Audio { format },
            source: IrMediaSource::inline_base64(media_type, data),
            cache_control,
            source_path: path,
        });
    }
    let raw_fmt = explicit_format.as_deref().unwrap_or_default();
    let format = normalize_audio_format(raw_fmt);
    let media_type = audio_mime_from_format(raw_fmt);
    IrContentPart::Media(IrMedia {
        kind: IrMediaKind::Audio {
            format: Some(format),
        },
        source: IrMediaSource::inline_base64(media_type, trim_in_place(data)),
        cache_control,
        source_path: path,
    })
}

fn decode_audio_url_part(
    mut object: serde_json::Map<String, Value>,
    path: String,
) -> IrContentPart {
    let has_file_id = object.get("file_id").is_some_and(|value| !value.is_null());
    let has_uri = !has_file_id
        && object
            .get("audio_url")
            .is_some_and(|val| val.is_string() || val.get("url").is_some_and(Value::is_string));
    if !has_file_id && !has_uri {
        let cache_control = object.get("cache_control").cloned();
        return IrContentPart::Media(IrMedia {
            kind: IrMediaKind::Audio { format: None },
            source: IrMediaSource::Invalid { raw: Some(object) },
            cache_control,
            source_path: path,
        });
    }
    let cache_control = object.remove("cache_control");
    if has_file_id {
        let file_id = remove_string_opt(&mut object, "file_id").unwrap_or_default();
        return IrContentPart::Media(IrMedia {
            kind: IrMediaKind::Audio { format: None },
            source: IrMediaSource::ProviderFileId { file_id },
            cache_control,
            source_path: path,
        });
    }
    let uri = match object.remove("audio_url") {
        Some(Value::String(uri)) => uri,
        Some(Value::Object(mut audio_url)) => {
            remove_string_opt(&mut audio_url, "url").unwrap_or_default()
        }
        _ => unreachable!(),
    };
    let source = match decode_media_uri_owned(uri) {
        IrMediaSource::InlineBase64 { media_type, data } if is_audio_mime(&media_type) => {
            IrMediaSource::InlineBase64 { media_type, data }
        }
        IrMediaSource::InlineBase64 { .. } => IrMediaSource::Invalid { raw: None },
        IrMediaSource::RemoteUrl { url } if !has_data_uri_prefix(&url) => {
            IrMediaSource::RemoteUrl { url }
        }
        _ => IrMediaSource::Invalid { raw: None },
    };
    let format = match &source {
        IrMediaSource::InlineBase64 { media_type, .. } => audio_format_from_mime(media_type),
        _ => None,
    };
    IrContentPart::Media(IrMedia {
        kind: IrMediaKind::Audio { format },
        source,
        cache_control,
        source_path: path,
    })
}

const MAX_DATA_URI_HEADER_BYTES: usize = 256;

#[derive(Clone, Copy)]
struct DataUriOffsets {
    media_type_start: usize,
    media_type_end: usize,
    data_start: usize,
    data_end: usize,
}

#[inline]
fn has_data_uri_prefix(value: &str) -> bool {
    let bytes = value.as_bytes();
    let first = match bytes.first() {
        Some(&byte) => byte,
        None => return false,
    };
    let bytes = if matches!(first, b'd' | b'D') {
        bytes
    } else if first.is_ascii_whitespace() {
        value.trim_start().as_bytes()
    } else {
        return false;
    };
    bytes
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"data:"))
}

fn is_audio_mime(value: &str) -> bool {
    let base = value.split(';').next().unwrap_or_default().trim();
    let Some((kind, subtype)) = base.split_once('/') else {
        return false;
    };
    kind.eq_ignore_ascii_case("audio")
        && !subtype.is_empty()
        && subtype
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
}

fn canonical_audio_format_str(subtype: &str) -> Option<&'static str> {
    if subtype.eq_ignore_ascii_case("wav") || subtype.eq_ignore_ascii_case("x-wav") {
        Some("wav")
    } else if subtype.eq_ignore_ascii_case("mpeg") || subtype.eq_ignore_ascii_case("mp3") {
        Some("mp3")
    } else if subtype.eq_ignore_ascii_case("ogg") {
        Some("ogg")
    } else if subtype.eq_ignore_ascii_case("flac") {
        Some("flac")
    } else if subtype.eq_ignore_ascii_case("aac") {
        Some("aac")
    } else if subtype.eq_ignore_ascii_case("mp4") || subtype.eq_ignore_ascii_case("m4a") {
        Some("m4a")
    } else if subtype.eq_ignore_ascii_case("webm") {
        Some("webm")
    } else {
        None
    }
}

fn audio_format_from_mime(mime: &str) -> Option<String> {
    let base = mime.split(';').next().unwrap_or_default().trim();
    let (kind, subtype) = base.split_once('/')?;
    if !kind.eq_ignore_ascii_case("audio") || subtype.is_empty() {
        return None;
    }
    Some(
        canonical_audio_format_str(subtype)
            .map(str::to_owned)
            .unwrap_or_else(|| subtype.to_ascii_lowercase()),
    )
}

fn normalize_audio_format(format: &str) -> String {
    let base = format.split(';').next().unwrap_or(format).trim();
    let bare = base
        .split_once('/')
        .filter(|(kind, _)| kind.eq_ignore_ascii_case("audio"))
        .map_or(base, |(_, subtype)| subtype);
    canonical_audio_format_str(bare)
        .map(str::to_owned)
        .unwrap_or_else(|| bare.to_ascii_lowercase())
}

fn audio_mime_from_format(format: &str) -> String {
    let trimmed = format.trim();
    if is_audio_mime(trimmed) {
        let base = trimmed.split(';').next().unwrap_or_default().trim();
        if base.eq_ignore_ascii_case("audio/l16") || base.eq_ignore_ascii_case("audio/pcm") {
            return trimmed.to_owned();
        }
        return trimmed.to_ascii_lowercase();
    }
    let bare = trimmed
        .split_once('/')
        .filter(|(kind, _)| kind.eq_ignore_ascii_case("audio"))
        .map_or(trimmed, |(_, subtype)| subtype);
    if bare.eq_ignore_ascii_case("wav") || bare.eq_ignore_ascii_case("x-wav") {
        "audio/wav".to_owned()
    } else if bare.eq_ignore_ascii_case("mp3") || bare.eq_ignore_ascii_case("mpeg") {
        "audio/mpeg".to_owned()
    } else if bare.eq_ignore_ascii_case("ogg") || bare.eq_ignore_ascii_case("opus") {
        "audio/ogg".to_owned()
    } else if bare.eq_ignore_ascii_case("flac") {
        "audio/flac".to_owned()
    } else if bare.eq_ignore_ascii_case("aac") {
        "audio/aac".to_owned()
    } else if bare.eq_ignore_ascii_case("m4a") || bare.eq_ignore_ascii_case("mp4") {
        "audio/mp4".to_owned()
    } else if bare.eq_ignore_ascii_case("webm") {
        "audio/webm".to_owned()
    } else {
        format!("audio/{}", bare.to_ascii_lowercase())
    }
}

fn strip_data_uri_in_place(mut raw: String, offsets: DataUriOffsets) -> (String, String) {
    let media_type = raw[offsets.media_type_start..offsets.media_type_end].to_owned();
    raw.truncate(offsets.data_end);
    raw.drain(..offsets.data_start);
    (media_type, raw)
}

fn trim_in_place(mut raw: String) -> String {
    let trimmed = raw.trim();
    if trimmed.len() == raw.len() {
        return raw;
    }
    let start = trimmed.as_ptr() as usize - raw.as_ptr() as usize;
    let end = start + trimmed.len();
    raw.truncate(end);
    raw.drain(..start);
    raw
}

fn parse_base64_data_uri_offsets(uri: &str) -> Option<DataUriOffsets> {
    let base_ptr = uri.as_ptr() as usize;
    let trimmed = uri.trim();
    if !trimmed
        .as_bytes()
        .get(..5)
        .is_some_and(|head| head.eq_ignore_ascii_case(b"data:"))
    {
        return None;
    }
    let payload = &trimmed[5..];
    let header_cap = payload.len().min(MAX_DATA_URI_HEADER_BYTES);
    let comma_rel = payload.as_bytes()[..header_cap]
        .iter()
        .position(|&byte| byte == b',')?;
    let metadata = &payload[..comma_rel];
    let data_trimmed = payload[comma_rel + 1..].trim();
    if data_trimmed.is_empty() {
        return None;
    }
    let semi_rel = metadata.rfind(';')?;
    if !metadata[semi_rel + 1..]
        .trim()
        .eq_ignore_ascii_case("base64")
    {
        return None;
    }
    let media_type = metadata[..semi_rel].trim();
    if media_type.is_empty() {
        return None;
    }
    let media_type_start = media_type.as_ptr() as usize - base_ptr;
    let data_start = data_trimmed.as_ptr() as usize - base_ptr;
    Some(DataUriOffsets {
        media_type_start,
        media_type_end: media_type_start + media_type.len(),
        data_start,
        data_end: data_start + data_trimmed.len(),
    })
}

fn is_empty_base64_data_uri(trimmed: &str) -> bool {
    if !trimmed
        .as_bytes()
        .get(..5)
        .is_some_and(|head| head.eq_ignore_ascii_case(b"data:"))
    {
        return false;
    }
    let rest = &trimmed[5..];
    let header_cap = rest.len().min(MAX_DATA_URI_HEADER_BYTES);
    let Some(comma) = rest.as_bytes()[..header_cap]
        .iter()
        .position(|&byte| byte == b',')
    else {
        return false;
    };
    let metadata = &rest[..comma];
    let payload = &rest[comma + 1..];
    metadata
        .rsplit(';')
        .next()
        .is_some_and(|encoding| encoding.trim().eq_ignore_ascii_case("base64"))
        && payload.trim().is_empty()
}

pub(crate) fn decode_media_uri_owned(uri: String) -> IrMediaSource {
    if let Some(offsets) = parse_base64_data_uri_offsets(&uri) {
        let (media_type, data) = strip_data_uri_in_place(uri, offsets);
        return IrMediaSource::inline_base64(media_type, data);
    }
    let trimmed = uri.trim();
    if trimmed.is_empty() || is_empty_base64_data_uri(trimmed) {
        return IrMediaSource::Invalid { raw: None };
    }
    IrMediaSource::RemoteUrl {
        url: trim_in_place(uri),
    }
}
