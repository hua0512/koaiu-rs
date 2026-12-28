//! Image extraction for native and translated Responses tool outputs.

use serde_json::{Map, Value, json};

const TOOL_RESULT_IMAGE_MOVED_MARKER: &str = "[Image in next message]";

const WHOLE_DATA_URL_MIN_BYTES: usize = 8 * 1024;
const BASE64ISH_MIN_BYTES: usize = 16 * 1024;
const MAX_IMAGE_TRAVERSAL_DEPTH: usize = 32;

pub struct ToolOutputImagePlan {
    pub tool_content: String,
    pub image_parts: Vec<Value>,
}

/// Removes recognized image payloads from one tool output and returns their
/// Chat user-content representation. Media-free strings are never reserialized.
#[must_use]
pub fn extract_tool_output_images(output: Value) -> ToolOutputImagePlan {
    extract_tool_output_images_inner(output, true)
}

/// Removes recognized images while preserving every non-image payload,
/// including encoded files and opaque data carried by native tool results.
#[must_use]
pub fn extract_native_tool_output_images(output: Value) -> ToolOutputImagePlan {
    extract_tool_output_images_inner(output, false)
}

fn extract_tool_output_images_inner(
    mut output: Value,
    clamp_residual_payloads: bool,
) -> ToolOutputImagePlan {
    let replacement_block = json!({
        "type": "text",
        "text": TOOL_RESULT_IMAGE_MOVED_MARKER,
    });
    let mut image_parts = Vec::new();
    let replaced = strip_images_from_tool_value(
        &mut output,
        &mut image_parts,
        &replacement_block,
        TOOL_RESULT_IMAGE_MOVED_MARKER,
        0,
        clamp_residual_payloads,
    );
    if replaced > 0 && clamp_residual_payloads {
        clamp_base64ish_strings(&mut output);
    }

    ToolOutputImagePlan {
        tool_content: value_to_text(output),
        image_parts,
    }
}

#[must_use]
pub fn tool_output_image_call_marker(call_id: &str) -> Value {
    json!({
        "type": "text",
        "text": format!("[Image from tool call {call_id}]"),
    })
}

fn strip_images_from_tool_value(
    value: &mut Value,
    image_parts: &mut Vec<Value>,
    replacement_block: &Value,
    replacement_text: &str,
    depth: usize,
    clamp_residual_payloads: bool,
) -> usize {
    if depth > MAX_IMAGE_TRAVERSAL_DEPTH {
        return 0;
    }

    match value {
        Value::String(text) => {
            if let Some(image_part) = whole_string_image_data_url(text) {
                image_parts.push(image_part);
                *text = replacement_text.to_owned();
                return 1;
            }

            let trimmed = text.trim();
            if trimmed.is_empty() {
                return 0;
            }
            let Ok(mut parsed) = serde_json::from_str::<Value>(trimmed) else {
                return 0;
            };
            let replaced = strip_images_from_tool_value(
                &mut parsed,
                image_parts,
                replacement_block,
                replacement_text,
                depth + 1,
                clamp_residual_payloads,
            );
            if replaced > 0 {
                if clamp_residual_payloads {
                    clamp_base64ish_strings(&mut parsed);
                }
                *text = parsed.to_string();
            }
            replaced
        }
        Value::Array(items) => items
            .iter_mut()
            .map(|item| {
                strip_images_from_tool_value(
                    item,
                    image_parts,
                    replacement_block,
                    replacement_text,
                    depth + 1,
                    clamp_residual_payloads,
                )
            })
            .sum(),
        Value::Object(_) => {
            if let Some(image_part) = chat_image_part(value) {
                image_parts.push(image_part);
                *value = replacement_block.clone();
                return 1;
            }

            let object = value
                .as_object_mut()
                .expect("object match arm must remain an object");
            let mut replaced = 0;
            if let Some(images) = object.get_mut("images").and_then(Value::as_array_mut) {
                for image in images {
                    let raw_url = image
                        .as_str()
                        .or_else(|| image.get("url").and_then(Value::as_str));
                    let part = raw_url
                        .filter(|url| {
                            url.starts_with("https://")
                                || url.starts_with("http://")
                                || url.starts_with("data:image/")
                        })
                        .map(|url| json!({"type":"image_url","image_url":{"url":url}}))
                        .or_else(|| chat_image_part(image));
                    if let Some(part) = part {
                        image_parts.push(part);
                        *image = replacement_block.clone();
                        replaced += 1;
                    }
                }
            }
            for field in ["content", "output", "results"] {
                if let Some(child) = object.get_mut(field) {
                    replaced += strip_images_from_tool_value(
                        child,
                        image_parts,
                        replacement_block,
                        replacement_text,
                        depth + 1,
                        clamp_residual_payloads,
                    );
                }
            }
            replaced
        }
        _ => 0,
    }
}

fn chat_image_part(part: &Value) -> Option<Value> {
    match part.get("type").and_then(Value::as_str) {
        Some("input_image" | "image_url") => normalized_image_url(part)
            .map(|image_url| json!({ "type": "image_url", "image_url": image_url })),
        Some("image") => typed_image_url(part)
            .map(|image_url| json!({ "type": "image_url", "image_url": image_url })),
        None => loose_data_image_url(part)
            .map(|image_url| json!({ "type": "image_url", "image_url": image_url })),
        _ => None,
    }
}

fn normalized_image_url(part: &Value) -> Option<Value> {
    let image_url = part.get("image_url").or_else(|| {
        matches!(
            part.get("type").and_then(Value::as_str),
            Some("input_image" | "image_url")
        )
        .then(|| part.get("url"))
        .flatten()
    })?;
    let mut object = match image_url {
        Value::String(url) if !url.trim().is_empty() => {
            Map::from_iter([("url".to_owned(), Value::String(url.clone()))])
        }
        Value::Object(object)
            if object
                .get("url")
                .and_then(Value::as_str)
                .is_some_and(|url| !url.trim().is_empty()) =>
        {
            object.clone()
        }
        _ => return None,
    };
    merge_top_level_detail(part, &mut object);
    Some(Value::Object(object))
}

fn loose_data_image_url(part: &Value) -> Option<Value> {
    if part.get("type").is_some() {
        return None;
    }
    let normalized = normalized_image_url(part)?;
    let url = normalized.get("url").and_then(Value::as_str)?;
    url.get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
        .then_some(normalized)
}

fn typed_image_url(part: &Value) -> Option<Value> {
    let object = part.as_object()?;
    if let Some(source) = object.get("source").and_then(Value::as_object) {
        if !source_media_type_is_image(source) {
            return None;
        }
        if let Some(url) = source
            .get("url")
            .and_then(Value::as_str)
            .filter(|url| !url.trim().is_empty())
        {
            let mut image_url = Map::from_iter([("url".to_owned(), Value::String(url.to_owned()))]);
            merge_top_level_detail(part, &mut image_url);
            return Some(Value::Object(image_url));
        }
        if let Some(data) = source
            .get("data")
            .and_then(Value::as_str)
            .filter(|data| !data.is_empty())
        {
            let media_type = source
                .get("media_type")
                .or_else(|| source.get("mime_type"))
                .or_else(|| source.get("mimeType"))
                .and_then(Value::as_str)
                .unwrap_or("image/png");
            return Some(image_url_from_data(part, media_type, data));
        }
    }

    let data = object
        .get("data")
        .and_then(Value::as_str)
        .filter(|data| !data.is_empty())?;
    let media_type = object
        .get("mimeType")
        .or_else(|| object.get("mime_type"))
        .and_then(Value::as_str)
        .filter(|media_type| is_image_mime_type(media_type))?;
    Some(image_url_from_data(part, media_type, data))
}

fn image_url_from_data(part: &Value, media_type: &str, data: &str) -> Value {
    let url = if data
        .get(..11)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:image/"))
    {
        data.to_owned()
    } else {
        format!("data:{media_type};base64,{data}")
    };
    let mut image_url = Map::from_iter([("url".to_owned(), Value::String(url))]);
    merge_top_level_detail(part, &mut image_url);
    Value::Object(image_url)
}

fn merge_top_level_detail(part: &Value, image_url: &mut Map<String, Value>) {
    if image_url.get("detail").is_none()
        && let Some(detail) = part.get("detail")
    {
        image_url.insert("detail".to_owned(), detail.clone());
    }
}

fn source_media_type_is_image(source: &Map<String, Value>) -> bool {
    source
        .get("media_type")
        .or_else(|| source.get("mime_type"))
        .or_else(|| source.get("mimeType"))
        .and_then(Value::as_str)
        .is_none_or(is_image_mime_type)
}

fn whole_string_image_data_url(value: &str) -> Option<Value> {
    let trimmed = value.trim();
    if trimmed.len() < WHOLE_DATA_URL_MIN_BYTES || !is_image_base64_data_url(trimmed) {
        return None;
    }
    Some(json!({
        "type": "image_url",
        "image_url": { "url": trimmed },
    }))
}

fn clamp_base64ish_strings(value: &mut Value) {
    match value {
        Value::String(text) => {
            let trimmed = text.trim();
            let should_omit = (trimmed.len() >= WHOLE_DATA_URL_MIN_BYTES
                && trimmed
                    .get(..5)
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:")))
                || looks_like_base64_payload(trimmed);
            if should_omit {
                let byte_len = text.len();
                *text = format!("[{byte_len} bytes omitted]");
            }
        }
        Value::Array(items) => {
            for item in items {
                clamp_base64ish_strings(item);
            }
        }
        Value::Object(object) => {
            for nested in object.values_mut() {
                clamp_base64ish_strings(nested);
            }
        }
        _ => {}
    }
}

fn is_image_base64_data_url(value: &str) -> bool {
    let Some(comma_index) = value.find(',') else {
        return false;
    };
    let header = value[..comma_index].to_ascii_lowercase();
    header.starts_with("data:image/") && header.ends_with(";base64")
}

fn looks_like_base64_payload(value: &str) -> bool {
    value.len() >= BASE64ISH_MIN_BYTES
        && value.bytes().all(
            |byte| matches!(byte, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' | b'='),
        )
}

fn is_image_mime_type(value: &str) -> bool {
    value
        .get(..6)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("image/"))
}

fn value_to_text(value: Value) -> String {
    match value {
        Value::String(text) => text,
        other => other.to_string(),
    }
}
