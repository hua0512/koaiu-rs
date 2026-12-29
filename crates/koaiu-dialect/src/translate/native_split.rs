//! Write a whole reply as the stream events of the same format.
//!
//! Works on the wire values, so fields that this crate does not know survive.
//! Each piece of content arrives in one delta.

use serde_json::{Map, Value, json};

use super::{ReplyError, ReplyLimit};
use crate::{
    Dialect, DialectError,
    dialects::{
        anthropic::{open_partial, says_unfinished, take_partial},
        responses::items::is_call_finished,
    },
    sse::serialize_sse_payload_into,
    tools::arguments::argument_text,
};

type Fields = Map<String, Value>;

/// SSE bytes with the limit set by the caller.
pub(super) struct SseOutput {
    pub(super) bytes: Vec<u8>,
    limit: usize,
}

impl SseOutput {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
        }
    }

    pub(super) fn check(&self) -> Result<(), ReplyError> {
        if self.bytes.len() > self.limit {
            return Err(ReplyError::TooLarge(ReplyLimit::OutputBytes));
        }
        Ok(())
    }

    fn event(&mut self, name: Option<&str>, data: &Value) -> Result<(), ReplyError> {
        serialize_sse_payload_into(name, data, &mut self.bytes);
        self.check()
    }
}

pub(super) fn split(
    dialect: Dialect,
    body: Value,
    include_usage: Option<bool>,
    out: &mut SseOutput,
) -> Result<(), ReplyError> {
    let Value::Object(body) = body else {
        return Err(MALFORMED.into());
    };
    match dialect {
        Dialect::OpenAiChatCompletions => split_chat(body, include_usage, out),
        Dialect::OpenAiResponses => split_responses(body, out),
        Dialect::AnthropicMessages => split_messages(body, out),
        // One event of a GenerateContent stream is a whole response.
        Dialect::GeminiGenerateContent => out.event(None, &body.into()),
        _ => Err(DialectError::UnsupportedPair {
            from: dialect,
            to: dialect,
        }
        .into()),
    }
}

const MALFORMED: DialectError = DialectError::UnexpectedShape("whole reply");

fn object(value: Value) -> Result<Fields, DialectError> {
    match value {
        Value::Object(fields) => Ok(fields),
        _ => Err(MALFORMED),
    }
}

/// Take the entries of a list. A missing list is empty.
fn take_list(fields: &mut Fields, key: &str) -> Vec<Value> {
    match fields.get_mut(key).map(Value::take) {
        Some(Value::Array(entries)) => entries,
        _ => Vec::new(),
    }
}

fn take_text(fields: &mut Fields, key: &str) -> Option<Value> {
    let text = fields.get_mut(key).filter(|text| text.is_string())?;
    Some(std::mem::replace(text, "".into()))
}

fn split_chat(
    mut body: Fields,
    include_usage: Option<bool>,
    out: &mut SseOutput,
) -> Result<(), ReplyError> {
    let choices = take_list(&mut body, "choices");
    let usage = body.remove("usage").filter(|usage| !usage.is_null());
    body.insert("object".to_owned(), "chat.completion.chunk".into());
    let mut finishes = Vec::with_capacity(choices.len());
    for choice in choices {
        let mut choice = object(choice)?;
        let mut delta = object(choice.remove("message").ok_or(MALFORMED)?)?;
        if let Some(calls) = delta.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for (index, call) in calls.iter_mut().enumerate() {
                let fields = object(call.take())?;
                let mut indexed = Map::with_capacity(fields.len() + 1);
                indexed.insert("index".to_owned(), index.into());
                indexed.extend(fields);
                *call = indexed.into();
            }
        }
        let index = choice.get("index").cloned().unwrap_or_else(|| 0.into());
        let mut content = json!({"index": index, "delta": delta, "finish_reason": null});
        if let Some(logprobs) = choice.remove("logprobs") {
            content["logprobs"] = logprobs;
        }
        body.insert("choices".to_owned(), json!([content]));
        out.event(None, &Value::Object(body.clone()))?;
        // Only the identity of the reply repeats in every chunk.
        body.retain(|key, _| {
            matches!(
                key.as_str(),
                "id" | "object"
                    | "created"
                    | "model"
                    | "choices"
                    | "service_tier"
                    | "system_fingerprint"
            )
        });
        choice.insert("index".to_owned(), index);
        choice.insert("delta".to_owned(), json!({}));
        finishes.push(Value::Object(choice));
    }
    for finish in finishes {
        body.insert("choices".to_owned(), json!([finish]));
        out.event(None, &Value::Object(body.clone()))?;
    }
    if let Some(usage) = usage.filter(|_| include_usage != Some(false)) {
        body.insert("choices".to_owned(), json!([]));
        body.insert("usage".to_owned(), usage);
        out.event(None, &body.into())?;
    }
    out.bytes.extend_from_slice(b"data: [DONE]\n\n");
    out.check()
}

fn split_messages(mut message: Fields, out: &mut SseOutput) -> Result<(), ReplyError> {
    let partial = take_partial(&mut message).into_iter();
    let partial = partial.map(|block| (block.into(), true));
    let blocks = take_list(&mut message, "content").into_iter();
    let blocks = blocks.map(|block| (block, false)).chain(partial);
    message.insert("content".to_owned(), json!([]));
    // These fields are only known when the reply ends.
    let mut delta = Map::new();
    for key in ["stop_reason", "stop_sequence", "stop_details", "container"] {
        if let Some(value) = message.get_mut(key) {
            delta.insert(key.to_owned(), value.take());
        }
    }
    let mut end = json!({"type": "message_delta", "delta": delta});
    if let Some(context) = message.remove("context_management") {
        end["context_management"] = context;
    }
    if let Some(usage) = message.get_mut("usage").and_then(Value::as_object_mut) {
        end["usage"] = usage.clone().into();
        // The start of a stream carries a placeholder for this count.
        if let Some(count) = usage.get_mut("output_tokens") {
            *count = 0.into();
        }
    }
    let mut event = |data: Value| {
        let name = data["type"].as_str().map(str::to_owned);
        out.event(name.as_deref(), &data)
    };
    event(json!({"type": "message_start", "message": message}))?;
    for (index, (block, is_partial)) in blocks.enumerate() {
        let mut block = object(block)?;
        let is_unfinished = is_partial || says_unfinished(&block);
        let input = if is_partial {
            open_partial(&mut block)
        } else {
            let input = block.get_mut("input").filter(|input| !input.is_null());
            input.map(|input| std::mem::replace(input, json!({})).to_string())
        };
        let mut deltas = Vec::new();
        for (key, kind) in [
            ("text", "text_delta"),
            ("thinking", "thinking_delta"),
            ("signature", "signature_delta"),
        ] {
            if let Some(text) = take_text(&mut block, key) {
                deltas.push(json!({"type": kind, key: text}));
            }
        }
        if let Some(citations) = block.get_mut("citations").and_then(Value::as_array_mut) {
            let citations = std::mem::take(citations).into_iter();
            deltas.extend(
                citations.map(|citation| json!({"type": "citations_delta", "citation": citation})),
            );
        }
        if let Some(json) = input.filter(|json| !json.is_empty()) {
            deltas.push(json!({"type": "input_json_delta", "partial_json": json}));
        }
        event(json!({"type": "content_block_start", "index": index, "content_block": block}))?;
        for delta in deltas {
            event(json!({"type": "content_block_delta", "index": index, "delta": delta}))?;
        }
        let mut stop = json!({"type": "content_block_stop", "index": index});
        if is_unfinished {
            stop["incomplete"] = true.into();
        }
        event(stop)?;
    }
    event(end)?;
    event(json!({"type": "message_stop"}))
}

/// Numbers the events of one Responses stream.
struct ResponsesEvents<'a> {
    out: &'a mut SseOutput,
    sequence: u64,
}

impl ResponsesEvents<'_> {
    fn send(&mut self, kind: &str, fields: Value) -> Result<(), ReplyError> {
        let mut event = Map::new();
        event.insert("type".to_owned(), kind.into());
        event.insert("sequence_number".to_owned(), self.sequence.into());
        event.extend(object(fields)?);
        self.sequence += 1;
        self.out.event(Some(kind), &event.into())
    }
}

fn split_responses(response: Fields, out: &mut SseOutput) -> Result<(), ReplyError> {
    let mut events = ResponsesEvents { out, sequence: 0 };
    let mut opening = Map::with_capacity(response.len());
    for (key, value) in &response {
        let value = match key.as_str() {
            "status" => "in_progress".into(),
            "output" => json!([]),
            // Only known when the reply ends.
            "usage" | "completed_at" | "incomplete_details" => Value::Null,
            // A convenience copy of the whole text.
            "output_text" => continue,
            _ => value.clone(),
        };
        opening.insert(key.clone(), value);
    }
    let opening = Value::Object(opening);
    events.send("response.created", json!({"response": &opening}))?;
    events.send("response.in_progress", json!({"response": opening}))?;
    let is_partial = response.get("status").and_then(Value::as_str) == Some("incomplete");
    let items = response.get("output").and_then(Value::as_array);
    for (index, item) in items.into_iter().flatten().enumerate() {
        split_item(index, item, is_partial, &mut events)?;
    }
    let kind = if is_partial {
        "response.incomplete"
    } else {
        "response.completed"
    };
    events.send(kind, json!({"response": response}))
}

fn split_item(
    index: usize,
    item: &Value,
    is_partial: bool,
    events: &mut ResponsesEvents<'_>,
) -> Result<(), ReplyError> {
    let item = item.as_object().ok_or(MALFORMED)?;
    let id = item.get("id").and_then(Value::as_str).unwrap_or_default();
    let kind = item.get("type").and_then(Value::as_str).unwrap_or_default();
    let status = item.get("status").and_then(Value::as_str);
    let arguments = argument_text(item.get("arguments"));
    let arguments = arguments.as_deref().filter(|_| kind == "function_call");
    // Clients run a call as soon as its item is done, so an unfinished one has
    // no done events and only its place in the last event.
    let is_unfinished = kind.ends_with("_call")
        && is_call_finished(status, arguments, Some(is_partial)) == Some(false);
    let mut opening = item.clone();
    if let Some(status) = opening.get_mut("status") {
        *status = "in_progress".into();
    }
    for list in ["content", "summary"] {
        if let Some(parts) = opening.get_mut(list).filter(|parts| parts.is_array()) {
            *parts = json!([]);
        }
    }
    // The finished item carries the replay state.
    opening.remove("encrypted_content");
    let text = match kind {
        "function_call" => Some(("arguments", "response.function_call_arguments")),
        "custom_tool_call" => Some(("input", "response.custom_tool_call_input")),
        _ => None,
    }
    .and_then(|(key, kind)| Some((key, kind, take_text(&mut opening, key)?)));
    events.send(
        "response.output_item.added",
        json!({"output_index": index, "item": opening}),
    )?;
    if let Some((key, kind, text)) = text {
        events.send(
            &format!("{kind}.delta"),
            json!({"item_id": id, "output_index": index, "delta": &text}),
        )?;
        if !is_unfinished {
            events.send(
                &format!("{kind}.done"),
                json!({"item_id": id, "output_index": index, key: text}),
            )?;
        }
    }
    for (list, position, part_event) in [
        (
            "summary",
            "summary_index",
            "response.reasoning_summary_part",
        ),
        ("content", "content_index", "response.content_part"),
    ] {
        let parts = item.get(list).and_then(Value::as_array);
        for (at, part) in parts.into_iter().flatten().enumerate() {
            let place = json!({"item_id": id, "output_index": index, position: at});
            split_part(&place, part_event, part, events)?;
        }
    }
    if is_unfinished {
        return Ok(());
    }
    events.send(
        "response.output_item.done",
        json!({"output_index": index, "item": item}),
    )
}

fn split_part(
    place: &Value,
    part_event: &str,
    part: &Value,
    events: &mut ResponsesEvents<'_>,
) -> Result<(), ReplyError> {
    let with = |key: &str, value: Value| {
        let mut fields = place.clone();
        fields[key] = value;
        fields
    };
    let mut opening = part.as_object().ok_or(MALFORMED)?.clone();
    let annotations = take_list(&mut opening, "annotations");
    if opening.contains_key("annotations") {
        opening.insert("annotations".to_owned(), json!([]));
    }
    let logprobs = opening.get_mut("logprobs").map(Value::take);
    if logprobs.is_some() {
        opening.insert("logprobs".to_owned(), json!([]));
    }
    let text = match part.get("type").and_then(Value::as_str) {
        Some("output_text") => Some(("text", "response.output_text")),
        Some("refusal") => Some(("refusal", "response.refusal")),
        Some("reasoning_text") => Some(("text", "response.reasoning_text")),
        Some("summary_text") => Some(("text", "response.reasoning_summary_text")),
        _ => None,
    }
    .and_then(|(key, kind)| Some((key, kind, take_text(&mut opening, key)?)));
    events.send(&format!("{part_event}.added"), with("part", opening.into()))?;
    if let Some((key, kind, text)) = text {
        let mut delta = with("delta", text.clone());
        let mut done = with(key, text);
        if kind == "response.output_text" {
            let logprobs = logprobs.unwrap_or_else(|| json!([]));
            delta["logprobs"] = logprobs.clone();
            done["logprobs"] = logprobs;
        }
        events.send(&format!("{kind}.delta"), delta)?;
        for (at, annotation) in annotations.into_iter().enumerate() {
            let mut fields = with("annotation", annotation);
            fields["annotation_index"] = at.into();
            events.send("response.output_text.annotation.added", fields)?;
        }
        events.send(&format!("{kind}.done"), done)?;
    }
    events.send(&format!("{part_event}.done"), with("part", part.clone()))
}
