//! OpenAI Responses API ↔ Neutral IR request & buffered response codec.

mod input_in;
mod request_in;
mod request_out;
mod response;

use serde_json::{Map, Value, json};

use crate::tools::arguments::INCOMPLETE;

pub(crate) use input_in::{
    decode_media_uri_owned, decode_responses_part, decode_thought_signature,
};
pub(crate) use request_in::decode_request;
pub(crate) use request_out::encode_request;
pub(crate) use response::{decode_response, encode_response};
pub(in crate::dialects::responses) use response::{encode_responses_usage, web_search_item};
/// Free-form input as an object. An unfinished input keeps its object open,
/// so it cannot pass for a complete call.
pub(in crate::dialects::responses) fn custom_arguments(item: &Value, input: &str) -> String {
    let mut arguments = json!({ "input": input }).to_string();
    if item.get("status").and_then(Value::as_str) == Some(INCOMPLETE) {
        arguments.truncate(arguments.len() - "\"}".len());
    }
    arguments
}

/// Displayed text of a reasoning item.
pub(in crate::dialects::responses) fn reasoning_text(item: &Value) -> String {
    let summary = item.get("summary").map(summary_text).unwrap_or_default();
    if !summary.is_empty() {
        return summary;
    }
    super::visible_reasoning_parts(item.get("content")).collect()
}

pub(crate) fn summary_text(summary: &Value) -> String {
    match summary {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

pub(super) fn summary_text_opt(summary: Option<&Value>) -> Option<String> {
    let text = summary.map(summary_text)?;
    (!text.is_empty()).then_some(text)
}

pub(super) fn reasoning_extra_text(extra: &Map<String, Value>) -> Option<String> {
    let from_content = extra.get("content").and_then(|value| match value {
        Value::String(text) if !text.is_empty() => Some(text.clone()),
        Value::Array(parts) => {
            let joined = parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            (!joined.is_empty()).then_some(joined)
        }
        _ => None,
    });
    from_content.or_else(|| {
        extra
            .get("text")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    })
}

pub(super) fn string_extra(extra: &Map<String, Value>, key: &str) -> Option<String> {
    extra.get(key).and_then(Value::as_str).map(str::to_owned)
}
