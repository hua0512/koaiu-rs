//! OpenAI Chat Completions ↔ Neutral IR request & buffered response codec.

mod request_in;
mod request_out;
mod response;

use serde_json::{Value, json};

use crate::{DialectError, Result};

pub(crate) use request_in::{decode_request, unsupported_chat_control};
pub(crate) use request_out::encode_request;
pub(in crate::dialects::chat) use response::encode_chat_usage;
pub(crate) use response::{decode_response, encode_response};
/// Convert a flat IR/Responses `url_citation` annotation into Chat Completions'
/// nested `{"type":"url_citation","url_citation":{...}}` wire shape.
pub(in crate::dialects::chat) fn chat_wire_annotation(annotation: &Value) -> Value {
    if annotation.get("type").and_then(Value::as_str) == Some("url_citation")
        && annotation.get("url_citation").is_none()
        && let Some(obj) = annotation.as_object()
    {
        let mut inner = obj.clone();
        inner.remove("type");
        return json!({
            "type": "url_citation",
            "url_citation": Value::Object(inner),
        });
    }
    annotation.clone()
}

pub(crate) fn validate_buffered_details(value: &Value, text_limit: usize) -> Result<()> {
    for choice in value
        .get("choices")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(details) = choice.pointer("/message/reasoning_details") {
            crate::reasoning::validate_reasoning_details(details, text_limit)?;
        }
    }
    Ok(())
}

pub(in crate::dialects::chat) fn normalize_chat_annotation(annotation: &Value) -> Value {
    if annotation["type"] == "url_citation"
        && let Some(citation) = annotation.get("url_citation").and_then(Value::as_object)
    {
        let mut citation = citation.clone();
        citation.insert("type".to_owned(), "url_citation".into());
        Value::Object(citation)
    } else {
        annotation.clone()
    }
}

pub(in crate::dialects::chat) fn chat_reasoning_text(value: &Value) -> &str {
    value
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|reasoning| !reasoning.is_empty())
        .or_else(|| {
            value
                .get("reasoning")
                .and_then(Value::as_str)
                .filter(|reasoning| !reasoning.is_empty())
        })
        .unwrap_or_default()
}

pub(in crate::dialects::chat) fn non_empty_arguments(arguments: String) -> String {
    if arguments.trim().is_empty() {
        "{}".to_owned()
    } else {
        arguments
    }
}

pub(super) fn merge_reasoning_details(
    target: &mut Option<Value>,
    details: &Value,
    text_limit: usize,
) -> Result<()> {
    match target {
        None => *target = Some(details.clone()),
        Some(Value::Array(values)) if details.is_array() => {
            values.extend(details.as_array().expect("array checked").iter().cloned())
        }
        Some(value) if value == details => {}
        Some(_) => {
            return Err(DialectError::UnexpectedShape(
                "opaque reasoning objects cannot be reconstructed or merged",
            ));
        }
    }
    if let Some(value) = target {
        crate::reasoning::validate_reasoning_details(value, text_limit)?;
    }
    Ok(())
}
