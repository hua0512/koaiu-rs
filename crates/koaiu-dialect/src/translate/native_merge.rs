//! Merge the events of a stream into a whole reply of the same format.
//!
//! These merges work on the wire values, not on the IR, so fields that this
//! crate does not know survive. Material that cannot be merged is an error.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use super::{ChatResponseNormalization, ResponseTranslator, normalize_chat_response};
use crate::{
    Dialect, DialectError, Result,
    dialects::{
        gemini::{self, PartialFunctionCall, incomplete_partial_call_error},
        responses::{
            normalizer::normalize_responses_done_terminal, terminal::ResponsesTerminalKind,
        },
    },
    ir::{reply::Budget, value_nonempty},
    json_serialized_len,
    reasoning::ChatReasoningStream,
    sse::SseEvent,
    tools::arguments::{completed_object, is_unfinished},
};

type Fields = Map<String, Value>;

pub(super) enum NativeMerge {
    Chat(ChatMerge),
    Responses(ResponsesMerge),
    Messages(MessagesMerge),
    Gemini(GeminiMerge),
    /// Not a text format. Nothing is known about its events.
    Unsupported(Dialect),
}

impl NativeMerge {
    pub(super) fn new(reply: &ResponseTranslator) -> Self {
        match reply.pair.upstream {
            Dialect::OpenAiChatCompletions => Self::Chat(ChatMerge {
                body: Map::new(),
                choices: BTreeMap::new(),
                reasoning: ChatReasoningStream::new(reply.return_context.reasoning_text_limit),
                normalization: reply.options.chat_normalization,
            }),
            Dialect::OpenAiResponses => Self::Responses(ResponsesMerge::default()),
            Dialect::AnthropicMessages => Self::Messages(MessagesMerge::default()),
            Dialect::GeminiGenerateContent => Self::Gemini(GeminiMerge::default()),
            other => Self::Unsupported(other),
        }
    }

    pub(super) fn push(&mut self, event: SseEvent, budget: &mut Budget) -> Result<()> {
        match self {
            Self::Chat(merge) => merge.push(event, budget),
            Self::Responses(merge) => merge.push(event, budget),
            Self::Messages(merge) => merge.push(event, budget),
            Self::Gemini(merge) => merge.push(event.data, budget),
            Self::Unsupported(dialect) => Err(DialectError::UnsupportedPair {
                from: *dialect,
                to: *dialect,
            }),
        }
    }

    /// Completion that the merge can judge better than the stream facts.
    pub(super) fn is_complete(&self) -> Option<bool> {
        match self {
            Self::Gemini(merge) => Some(merge.is_complete()),
            _ => None,
        }
    }

    pub(super) fn finish(self, budget: &mut Budget) -> Result<Value> {
        match self {
            Self::Chat(merge) => merge.finish(budget),
            Self::Responses(merge) => merge.finish(),
            Self::Messages(merge) => merge.finish(),
            Self::Gemini(merge) => merge.finish(),
            Self::Unsupported(dialect) => Err(DialectError::UnsupportedPair {
                from: dialect,
                to: dialect,
            }),
        }
    }
}

/// Keep the latest value. A null never replaces a known value.
fn replace(fields: &mut Fields, key: &str, value: Value, budget: &mut Budget) -> Result<()> {
    match fields.get_mut(key) {
        Some(old) if value.is_null() || *old == value => {}
        Some(old) => {
            budget.release(json_serialized_len(old)?);
            budget.charge_json(&value)?;
            *old = value;
        }
        None => {
            budget.charge(key.len())?;
            budget.charge_json(&value)?;
            fields.insert(key.to_owned(), value);
        }
    }
    Ok(())
}

/// Append a delta. Text and arrays grow. Identities keep the first value,
/// because some providers repeat them in every chunk.
fn grow(fields: &mut Fields, key: &str, value: Value, budget: &mut Budget) -> Result<()> {
    let is_identity = matches!(key, "id" | "type" | "role" | "name");
    let Some(old) = fields.get_mut(key).filter(|old| value_nonempty(old)) else {
        return replace(fields, key, value, budget);
    };
    match (old, value) {
        (_, Value::Null) => {}
        (Value::String(_), Value::String(_)) if is_identity => {}
        (Value::String(old), Value::String(new)) => {
            budget.charge(new.len())?;
            old.push_str(&new);
        }
        (Value::Object(old), Value::Object(new)) => {
            for (key, value) in new {
                grow(old, &key, value, budget)?;
            }
        }
        (Value::Array(old), new) => {
            let mut new = match new {
                Value::Array(new) => new,
                // Mistral sends content as parts and as plain text.
                Value::String(text) if key == "content" => {
                    vec![json!({"type":"text","text":text})]
                }
                _ => return Err(DialectError::UnexpectedShape("chat delta changed its type")),
            };
            for value in &new {
                budget.charge_json(value)?;
            }
            old.append(&mut new);
        }
        (old @ Value::String(_), Value::Array(mut new)) if key == "content" => {
            for value in &new {
                budget.charge_json(value)?;
            }
            new.insert(0, json!({"type":"text","text":old.take()}));
            *old = Value::Array(new);
        }
        (_, value) => replace(fields, key, value, budget)?,
    }
    Ok(())
}

pub(super) struct ChatMerge {
    body: Fields,
    choices: BTreeMap<u64, ChatChoice>,
    reasoning: ChatReasoningStream,
    normalization: ChatResponseNormalization,
}

#[derive(Default)]
struct ChatChoice {
    fields: Fields,
    message: Fields,
    calls: BTreeMap<u64, Fields>,
}

impl ChatMerge {
    fn push(&mut self, mut event: SseEvent, budget: &mut Budget) -> Result<()> {
        if self.normalization != ChatResponseNormalization::None {
            normalize_chat_response(&mut event.data, self.normalization);
        }
        for event in self.reasoning.push(event)? {
            self.merge(event.data, budget)?;
        }
        Ok(())
    }

    fn merge(&mut self, chunk: Value, budget: &mut Budget) -> Result<()> {
        let Value::Object(chunk) = chunk else {
            return Err(DialectError::UnexpectedShape("chat chunk"));
        };
        for (key, value) in chunk {
            match (key.as_str(), value) {
                ("object", _) => {
                    self.body.insert(key, "chat.completion".into());
                }
                ("choices", Value::Array(choices)) => {
                    // Reserve the position of the field.
                    self.body.entry(key).or_insert(Value::Null);
                    for choice in choices {
                        self.merge_choice(choice, budget)?;
                    }
                }
                (_, value) => replace(&mut self.body, &key, value, budget)?,
            }
        }
        Ok(())
    }

    fn merge_choice(&mut self, choice: Value, budget: &mut Budget) -> Result<()> {
        let Value::Object(choice) = choice else {
            return Err(DialectError::UnexpectedShape("chat choice"));
        };
        let index = choice.get("index").and_then(Value::as_u64).unwrap_or(0);
        let merged = self.choices.entry(index).or_default();
        for (key, value) in choice {
            match (key.as_str(), value) {
                ("index", _) => {}
                ("delta", Value::Object(delta)) => merged.merge_delta(delta, budget)?,
                // Token entries accumulate like the text they describe.
                ("logprobs", value) => grow(&mut merged.fields, &key, value, budget)?,
                (_, value) => replace(&mut merged.fields, &key, value, budget)?,
            }
        }
        Ok(())
    }

    fn finish(mut self, budget: &mut Budget) -> Result<Value> {
        for event in self.reasoning.finish()? {
            self.merge(event.data, budget)?;
        }
        let choices = self.choices.into_iter().map(|(index, choice)| {
            let mut out = Map::new();
            out.insert("index".to_owned(), index.into());
            let mut message = choice.message;
            message
                .entry("role")
                .or_insert_with(|| Value::from("assistant"));
            message.entry("content").or_insert(Value::Null);
            if !choice.calls.is_empty() {
                let calls = choice.calls.into_values().map(Value::Object).collect();
                message.insert("tool_calls".to_owned(), calls);
            }
            out.insert("message".to_owned(), message.into());
            out.extend(choice.fields);
            out.entry("finish_reason").or_insert(Value::Null);
            Value::Object(out)
        });
        let choices = choices.collect();
        self.body.insert("choices".to_owned(), choices);
        Ok(self.body.into())
    }
}

impl ChatChoice {
    fn merge_delta(&mut self, delta: Fields, budget: &mut Budget) -> Result<()> {
        for (key, value) in delta {
            match (key.as_str(), value) {
                ("tool_calls", Value::Array(calls)) => {
                    for call in calls {
                        self.merge_call(call, budget)?;
                    }
                }
                ("tool_calls", Value::Null) => {}
                (_, value) => grow(&mut self.message, &key, value, budget)?,
            }
        }
        Ok(())
    }

    fn merge_call(&mut self, call: Value, budget: &mut Budget) -> Result<()> {
        let Value::Object(call) = call else {
            return Err(DialectError::UnexpectedShape("chat tool call"));
        };
        // An entry without an index is a complete call of its own.
        let next = self.calls.len() as u64;
        let index = call.get("index").and_then(Value::as_u64).unwrap_or(next);
        let merged = self.calls.entry(index).or_default();
        let id = |fields: &Fields| {
            let id = fields.get("id").and_then(Value::as_str);
            id.filter(|id| !id.is_empty()).map(str::to_owned)
        };
        if let (Some(old), Some(new)) = (id(merged), id(&call))
            && old != new
        {
            return Err(DialectError::UnexpectedShape(
                "Chat tool identity changed within a stream slot",
            ));
        }
        for (key, value) in call {
            if key != "index" {
                grow(merged, &key, value, budget)?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct MessagesMerge {
    message: Fields,
    blocks: BTreeMap<u64, MessagesBlock>,
    /// `message_start` carries a placeholder for the output count.
    has_output_count: bool,
}

struct MessagesBlock {
    fields: Fields,
    input: String,
    is_open: bool,
}

const MESSAGES_EVENT: DialectError = DialectError::UnexpectedShape("messages stream event");

impl MessagesMerge {
    fn push(&mut self, event: SseEvent, budget: &mut Budget) -> Result<()> {
        let Value::Object(mut data) = event.data else {
            return Err(MESSAGES_EVENT);
        };
        let kind = data.remove("type");
        let kind = kind.as_ref().and_then(Value::as_str);
        match kind.or(event.event.as_deref()) {
            Some("message_start") => {
                let Some(Value::Object(mut message)) = data.remove("message") else {
                    return Err(MESSAGES_EVENT);
                };
                if message.get("content").is_some_and(value_nonempty) {
                    return Err(MESSAGES_EVENT);
                }
                message.insert("content".to_owned(), json!([]));
                for value in message.values() {
                    budget.charge_json(value)?;
                }
                self.message = message;
            }
            Some("content_block_start") => {
                let Some(Value::Object(fields)) = data.remove("content_block") else {
                    return Err(MESSAGES_EVENT);
                };
                for value in fields.values() {
                    budget.charge_json(value)?;
                }
                let block = MessagesBlock {
                    fields,
                    input: String::new(),
                    is_open: true,
                };
                if self.blocks.insert(index_of(&data)?, block).is_some() {
                    return Err(MESSAGES_EVENT);
                }
            }
            Some("content_block_delta") => {
                let Some(Value::Object(delta)) = data.remove("delta") else {
                    return Err(MESSAGES_EVENT);
                };
                self.open_block(&data)?.merge(delta, budget)?;
            }
            Some("content_block_stop") => self.open_block(&data)?.is_open = false,
            Some("message_delta") => {
                if let Some(Value::Object(delta)) = data.remove("delta") {
                    for (key, value) in delta {
                        replace(&mut self.message, &key, value, budget)?;
                    }
                }
                if let Some(Value::Object(usage)) = data.remove("usage") {
                    self.has_output_count |= usage.get("output_tokens").is_some_and(Value::is_u64);
                    let merged = self.message.entry("usage").or_insert_with(|| json!({}));
                    let Some(merged) = merged.as_object_mut() else {
                        return Err(MESSAGES_EVENT);
                    };
                    for (key, value) in usage {
                        replace(merged, &key, value, budget)?;
                    }
                }
                // Other fields next to the delta belong to the message.
                for (key, value) in data {
                    replace(&mut self.message, &key, value, budget)?;
                }
            }
            // The API documents that new event types can appear.
            _ => {}
        }
        Ok(())
    }

    fn open_block(&mut self, data: &Fields) -> Result<&mut MessagesBlock> {
        self.blocks
            .get_mut(&index_of(data)?)
            .filter(|block| block.is_open)
            .ok_or(MESSAGES_EVENT)
    }

    fn finish(mut self) -> Result<Value> {
        let stop = self.message.get("stop_reason").and_then(Value::as_str);
        let stops_early = matches!(
            stop,
            Some(
                "max_tokens"
                    | "model_context_window_exceeded"
                    | "schema_enforcement_failed"
                    | "refusal"
            )
        );
        let mut content = Vec::with_capacity(self.blocks.len());
        for block in self.blocks.into_values() {
            if block.is_open {
                return Err(DialectError::UnexpectedShape(
                    "anthropic message stopped with open blocks",
                ));
            }
            let mut fields = block.fields;
            if !block.input.is_empty() {
                // An object cannot say that its input was cut off.
                if stops_early && is_unfinished(&block.input) {
                    continue;
                }
                fields.insert("input".to_owned(), completed_object(&block.input)?);
            }
            content.push(Value::Object(fields));
        }
        self.message.insert("content".to_owned(), content.into());
        if !self.has_output_count
            && let Some(usage) = self.message.get_mut("usage").and_then(Value::as_object_mut)
        {
            usage.remove("output_tokens");
        }
        Ok(self.message.into())
    }
}

fn index_of(data: &Fields) -> Result<u64> {
    data.get("index")
        .and_then(Value::as_u64)
        .ok_or(MESSAGES_EVENT)
}

impl MessagesBlock {
    fn merge(&mut self, mut delta: Fields, budget: &mut Budget) -> Result<()> {
        let kind = delta.remove("type");
        let kind = kind.as_ref().and_then(Value::as_str).unwrap_or_default();
        let (key, field) = match kind {
            "text_delta" => ("text", "text"),
            "thinking_delta" => ("thinking", "thinking"),
            "signature_delta" => ("signature", "signature"),
            "input_json_delta" => {
                let text = delta.get("partial_json").and_then(Value::as_str);
                let text = text.unwrap_or_default();
                budget.charge(text.len())?;
                self.input.push_str(text);
                return Ok(());
            }
            "citations_delta" => {
                let Some(citation) = delta.remove("citation") else {
                    return Err(MESSAGES_EVENT);
                };
                return grow(&mut self.fields, "citations", json!([citation]), budget);
            }
            // A new kind of delta cannot be merged without its rules.
            _ => {
                return Err(DialectError::UnexpectedShape(
                    "unsupported messages content delta",
                ));
            }
        };
        let text = delta.remove(field).unwrap_or_default();
        grow(&mut self.fields, key, text, budget)
    }
}

/// The terminal event normally repeats the whole reply. Some backends leave
/// its output empty, so the streamed items are kept until it arrives.
#[derive(Default)]
pub(super) struct ResponsesMerge {
    items: BTreeMap<u64, ResponsesItem>,
    /// Output that no announced item owns.
    has_orphans: bool,
    response: Fields,
}

struct ResponsesItem {
    fields: Fields,
    is_done: bool,
}

impl ResponsesMerge {
    fn push(&mut self, mut event: SseEvent, budget: &mut Budget) -> Result<()> {
        normalize_responses_done_terminal(&mut event);
        let is_partial = match ResponsesTerminalKind::read(event.event.as_deref(), &event.data) {
            Some(ResponsesTerminalKind::Completed) => Some(false),
            Some(ResponsesTerminalKind::Incomplete) => Some(true),
            // A failure is reported elsewhere.
            _ => None,
        };
        let Value::Object(mut data) = event.data else {
            return Err(DialectError::UnexpectedShape("responses stream event"));
        };
        let kind = data.remove("type");
        let kind = kind.as_ref().and_then(Value::as_str);
        let index = data.get("output_index").and_then(Value::as_u64);
        let part = |name: &str| {
            let index = data.get(name).and_then(Value::as_u64).unwrap_or(0);
            usize::try_from(index).unwrap_or(usize::MAX)
        };
        let (content_index, summary_index) = (part("content_index"), part("summary_index"));
        let kind = kind.or(event.event.as_deref()).unwrap_or_default();
        let (list, at, part_kind, field) = match kind {
            "response.completed" | "response.incomplete" => {
                let Some(is_partial) = is_partial else {
                    return Ok(());
                };
                let Some(Value::Object(response)) = data.remove("response") else {
                    return Err(DialectError::UnexpectedShape("responses terminal"));
                };
                return self.end(response, is_partial, budget);
            }
            "response.output_item.added" | "response.output_item.done" => {
                let (Some(index), Some(Value::Object(fields))) = (index, data.remove("item"))
                else {
                    return Err(DialectError::UnexpectedShape("responses output item"));
                };
                for value in fields.values() {
                    budget.charge_json(value)?;
                }
                let is_done = kind == "response.output_item.done";
                self.items.insert(index, ResponsesItem { fields, is_done });
                return Ok(());
            }
            "response.output_text.delta" => ("content", content_index, "output_text", "text"),
            "response.refusal.delta" => ("content", content_index, "refusal", "refusal"),
            "response.reasoning_text.delta" => ("content", content_index, "reasoning_text", "text"),
            "response.reasoning_summary_text.delta" => {
                ("summary", summary_index, "summary_text", "text")
            }
            "response.function_call_arguments.delta" => ("", 0, "", "arguments"),
            "response.custom_tool_call_input.delta" => ("", 0, "", "input"),
            _ => return Ok(()),
        };
        let delta = data.remove("delta").unwrap_or_default();
        let item = index.and_then(|index| self.items.get_mut(&index));
        let Some(item) = item else {
            self.has_orphans |= value_nonempty(&delta);
            return Ok(());
        };
        if list.is_empty() {
            return grow(&mut item.fields, field, delta, budget);
        }
        let parts = item.fields.entry(list).or_insert_with(|| json!([]));
        let parts = parts
            .as_array_mut()
            .ok_or(DialectError::UnexpectedShape("responses output item"))?;
        if at == parts.len() {
            let mut part = json!({"type": part_kind, field: ""});
            if part_kind == "output_text" {
                part["annotations"] = json!([]);
            }
            parts.push(part);
        }
        match parts.get_mut(at).and_then(Value::as_object_mut) {
            Some(part) => grow(part, field, delta, budget),
            None => Err(DialectError::UnexpectedShape("responses content index")),
        }
    }

    fn end(&mut self, mut response: Fields, is_partial: bool, budget: &mut Budget) -> Result<()> {
        // Without the event around it, only the status says how it ended.
        let status = if is_partial {
            "incomplete"
        } else {
            "completed"
        };
        response.insert("status".to_owned(), status.into());
        if response.get("output").is_none_or(|v| !value_nonempty(v)) {
            let mut output = Vec::with_capacity(self.items.len());
            for mut item in std::mem::take(&mut self.items).into_values() {
                if !item.is_done {
                    if !is_partial {
                        return Err(MISSING_OUTPUT);
                    }
                    item.fields.insert("status".to_owned(), "incomplete".into());
                }
                output.push(Value::Object(item.fields));
            }
            if self.has_orphans {
                return Err(MISSING_OUTPUT);
            }
            response.insert("output".to_owned(), output.into());
        } else {
            // The terminal repeats the items, so only one copy is kept.
            self.items.clear();
            *budget = budget.restarted();
            for value in response.values() {
                budget.charge_json(value)?;
            }
        }
        self.response = response;
        Ok(())
    }

    fn finish(self) -> Result<Value> {
        Ok(self.response.into())
    }
}

const MISSING_OUTPUT: DialectError =
    DialectError::UnexpectedShape("terminal response lacks output that was streamed");

#[derive(Default)]
pub(super) struct GeminiMerge {
    /// Fields around a `response` envelope, which some endpoints add.
    envelope: Option<Fields>,
    body: Fields,
    candidates: BTreeMap<u64, GeminiCandidate>,
}

#[derive(Default)]
struct GeminiCandidate {
    fields: Fields,
    content: Fields,
    parts: Vec<Value>,
    partial_call: Option<PartialFunctionCall>,
}

const GEMINI_CHUNK: DialectError = DialectError::UnexpectedShape("gemini stream chunk");

impl GeminiMerge {
    fn push(&mut self, chunk: Value, budget: &mut Budget) -> Result<()> {
        let Value::Object(mut chunk) = chunk else {
            return Err(GEMINI_CHUNK);
        };
        if chunk.get("response").is_some_and(Value::is_object) {
            let inner = chunk.get_mut("response").map(Value::take);
            let envelope = self.envelope.get_or_insert_default();
            // The null keeps the position of the field.
            for (key, value) in chunk {
                replace(envelope, &key, value, budget)?;
            }
            chunk = match inner {
                Some(Value::Object(inner)) => inner,
                _ => return Err(GEMINI_CHUNK),
            };
        }
        for (key, value) in chunk {
            if key == "candidates"
                && let Value::Array(candidates) = value
            {
                self.body.entry(key).or_insert(Value::Null);
                for candidate in candidates {
                    let Value::Object(candidate) = candidate else {
                        return Err(GEMINI_CHUNK);
                    };
                    let index = candidate.get("index").and_then(Value::as_u64).unwrap_or(0);
                    self.candidates
                        .entry(index)
                        .or_default()
                        .merge(candidate, budget)?;
                }
            } else {
                // Counts are cumulative, so the last object is the total.
                replace(&mut self.body, &key, value, budget)?;
            }
        }
        Ok(())
    }

    /// Every candidate that produced output must have finished.
    fn is_complete(&self) -> bool {
        let is_blocked = self
            .body
            .get("promptFeedback")
            .and_then(|feedback| feedback.get("blockReason"))
            .and_then(Value::as_str)
            .is_some_and(gemini::is_prompt_block_reason);
        let is_finished = |candidate: &GeminiCandidate| {
            let reason = candidate.fields.get("finishReason").and_then(Value::as_str);
            reason.is_some_and(gemini::is_finish_reason)
        };
        is_blocked || !self.candidates.is_empty() && self.candidates.values().all(is_finished)
    }

    fn finish(mut self) -> Result<Value> {
        if !self.candidates.is_empty() {
            let candidates = self.candidates.into_values().map(GeminiCandidate::finish);
            let candidates = candidates.collect::<Result<_>>()?;
            self.body.insert("candidates".to_owned(), candidates);
        }
        let Some(mut envelope) = self.envelope else {
            return Ok(self.body.into());
        };
        envelope.insert("response".to_owned(), self.body.into());
        Ok(envelope.into())
    }
}

impl GeminiCandidate {
    fn merge(&mut self, candidate: Fields, budget: &mut Budget) -> Result<()> {
        for (key, value) in candidate {
            match (key.as_str(), value) {
                ("content", Value::Object(content)) => {
                    self.fields.entry(key).or_insert(Value::Null);
                    for (key, value) in content {
                        match (key.as_str(), value) {
                            ("parts", Value::Array(parts)) => {
                                self.content.entry(key).or_insert(Value::Null);
                                for part in parts {
                                    self.push_part(part, budget)?;
                                }
                            }
                            (_, value) => replace(&mut self.content, &key, value, budget)?,
                        }
                    }
                }
                // Each chunk cites only the text it carries.
                ("citationMetadata", Value::Object(new)) => {
                    let old = self.fields.entry(key).or_insert_with(|| json!({}));
                    let old = old.as_object_mut().ok_or(GEMINI_CHUNK)?;
                    for (key, value) in new {
                        grow(old, &key, value, budget)?;
                    }
                }
                (_, value) => replace(&mut self.fields, &key, value, budget)?,
            }
        }
        Ok(())
    }

    fn push_part(&mut self, part: Value, budget: &mut Budget) -> Result<()> {
        let call = part.get("functionCall");
        let continues = |call: &Value| {
            call.get("willContinue").and_then(Value::as_bool) == Some(true)
                || call.get("partialArgs").is_some()
        };
        if self.partial_call.is_some() || call.is_some_and(continues) {
            let Some(call) = call else {
                return Err(incomplete_partial_call_error(
                    Dialect::GeminiGenerateContent,
                ));
            };
            budget.charge_json(call)?;
            let signature = part.get("thoughtSignature").and_then(Value::as_str);
            let call: gemini::FunctionCall =
                serde_json::from_value(call.clone()).map_err(|_| GEMINI_CHUNK)?;
            let partial = self.partial_call.get_or_insert_default();
            partial.apply_chunk(&call, signature.map(str::to_owned))?;
            if !call.will_continue
                && let Some(partial) = self.partial_call.take()
            {
                let (call, signature) = partial.into_function_call();
                let mut part = json!({ "functionCall": call });
                if let Some(signature) = signature {
                    part["thoughtSignature"] = signature.into();
                }
                self.parts.push(part);
            }
            return Ok(());
        }
        if let Some(new) = plain_text(&part)
            && let Some(last) = self.parts.last_mut()
            && plain_text(last).is_some()
            && last.get("thought") == part.get("thought")
            && let Some(Value::String(text)) = last.get_mut("text")
        {
            budget.charge(new.len())?;
            text.push_str(new);
            return Ok(());
        }
        budget.charge_json(&part)?;
        self.parts.push(part);
        Ok(())
    }

    fn finish(mut self) -> Result<Value> {
        // The call has no form without its remaining arguments.
        let reason = self.fields.get("finishReason").and_then(Value::as_str);
        let stops_early = reason.is_some_and(|reason| {
            gemini::codec::gemini_finish_reason_to_status(reason).0 == "incomplete"
        });
        if self.partial_call.is_some() && !stops_early {
            return Err(incomplete_partial_call_error(
                Dialect::GeminiGenerateContent,
            ));
        }
        if !self.parts.is_empty() || self.content.contains_key("parts") {
            self.content.insert("parts".to_owned(), self.parts.into());
        }
        if !self.content.is_empty() {
            self.fields
                .insert("content".to_owned(), self.content.into());
        }
        Ok(self.fields.into())
    }
}

/// The text of a part that carries nothing else. A signature ends a part.
fn plain_text(part: &Value) -> Option<&str> {
    let fields = part.as_object()?;
    fields
        .keys()
        .all(|key| key == "text" || key == "thought")
        .then(|| fields.get("text")?.as_str())
        .flatten()
}
