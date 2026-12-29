//! Merge the events of a stream into a whole reply of the same format.
//!
//! These merges work on the wire values, not on the IR, so fields that this
//! crate does not know survive. Material that cannot be merged is an error.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde_json::{Map, Value, json};

use super::{ChatResponseNormalization, ResponseTranslator, normalize_chat_response};
use crate::{
    Dialect, DialectError, Result,
    dialects::{
        anthropic::{
            self, INCOMPLETE_CONTENT, event_says_unfinished, into_partial, says_unfinished,
        },
        chat::calls::CallPlaces,
        gemini::{self, PartialFunctionCall, incomplete_partial_call_error},
        responses::{
            items::{
                CHANGED_IDENTITY, CallText, ItemIds, LATE_ARGUMENTS, added_text, is_call_finished,
                known_items, text_field, text_key,
            },
            normalizer::normalize_responses_done_terminal,
            terminal::ResponsesTerminalKind,
        },
    },
    ir::{reply::Budget, value_nonempty},
    json_serialized_len,
    reasoning::ChatReasoningStream,
    sse::SseEvent,
    tools::arguments::{argument_text, completed_object, is_unfinished},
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
    places: CallPlaces,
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
        let (index, kept) = self.places.place(&call)?;
        budget.charge(kept)?;
        let Value::Object(call) = call else {
            return Err(DialectError::UnexpectedShape("chat tool call"));
        };
        let merged = self.calls.entry(index).or_default();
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
    /// The provider itself said so.
    is_unfinished: bool,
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
                    is_unfinished: event_says_unfinished(&data) || says_unfinished(&fields),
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
            Some("content_block_stop") => {
                let block = self.open_block(&data)?;
                block.is_open = false;
                block.is_unfinished |= event_says_unfinished(&data);
            }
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
        let stops_early = stop.is_some_and(|stop| anthropic::stop_reason(stop).stops_early());
        let mut content = Vec::with_capacity(self.blocks.len());
        let mut partial = Vec::new();
        for block in self.blocks.into_values() {
            if block.is_open {
                return Err(DialectError::UnexpectedShape(
                    "anthropic message stopped with open blocks",
                ));
            }
            if block.is_unfinished {
                partial.push(into_partial(block.fields, block.input));
                continue;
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
        match self.message.get_mut(INCOMPLETE_CONTENT) {
            Some(Value::Array(blocks)) => blocks.extend(partial),
            _ if partial.is_empty() => {}
            _ => {
                let blocks = partial.into();
                self.message.insert(INCOMPLETE_CONTENT.to_owned(), blocks);
            }
        }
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
/// its output or the text of its items empty, so the streamed items are kept
/// until it arrives.
#[derive(Default)]
pub(super) struct ResponsesMerge {
    items: BTreeMap<usize, ResponsesItem>,
    ids: ItemIds,
    /// The calls without a done event.
    open_calls: BTreeSet<usize>,
    /// Output that no announced item owns.
    has_orphans: bool,
    response: Fields,
}

#[derive(Default)]
struct ResponsesItem {
    /// Empty if only the arguments of a call arrived.
    fields: Fields,
    is_done: bool,
    /// Whether an event brought text of the item, besides the one that opens it.
    has_text: bool,
    /// A call keeps its text apart until all events agree on it.
    call: Option<CallText>,
}

/// What names a call and its tool.
const IDENTITY: [&str; 5] = ["type", "id", "call_id", "namespace", "name"];

const CHANGED_TEXT: DialectError =
    DialectError::UnexpectedShape("completed Responses text contradicts delivered text");
const RESPONSES_ITEM: DialectError = DialectError::UnexpectedShape("responses output item");

fn agree<T>(outcome: std::result::Result<T, &'static str>) -> Result<T> {
    outcome.map_err(DialectError::UnexpectedShape)
}

fn call_of(item: &Fields) -> Option<CallText> {
    match item.get("type").and_then(Value::as_str)? {
        "function_call" | "tool_search_call" => Some(CallText::new(false)),
        "custom_tool_call" => Some(CallText::new(true)),
        _ => None,
    }
}

/// Take over the text of a done event or of a finished item. The last event
/// also shows whether the reply was cut short.
fn end_call(
    call: &mut CallText,
    shown: &Fields,
    is_cut_short: Option<bool>,
    budget: &mut Budget,
) -> Result<()> {
    let added = agree(call.merge(shown.get(call.key())))?;
    call.end(shown.get("status").and_then(Value::as_str), is_cut_short);
    budget.charge(added)
}

/// Give the item of a call all of the text that is known.
fn fill_call(call: &mut CallText, item: &mut Fields, budget: &mut Budget) -> Result<()> {
    if call.has_ended() {
        budget.charge(agree(call.finish())?)?;
    } else {
        call.cut();
    }
    let text = call.known();
    let has_text = match item.get(call.key()) {
        Some(Value::Object(object)) => !object.is_empty(),
        shown => shown.and_then(Value::as_str) == Some(text),
    };
    // An empty object only held the place of arguments that never arrived.
    let is_missing = !call.has_ended() && text.is_empty();
    let is_place = is_missing && argument_text(item.get(call.key())).as_deref() == Some("{}");
    if is_place || !has_text && !text.is_empty() {
        item.insert(call.key().to_owned(), text.into());
    }
    Ok(())
}

impl ResponsesItem {
    fn kind(&self) -> Option<&str> {
        self.fields.get("type").and_then(Value::as_str)
    }

    /// Whether a copy can be this item, as far as its type says.
    fn is_like(&self, copy: &Fields) -> bool {
        match &self.call {
            Some(call) => call_of(copy).is_some_and(|copy| copy.is_custom() == call.is_custom()),
            None => self.kind() == copy.get("type").and_then(Value::as_str),
        }
    }

    /// Fail if a call has another identity in a later copy.
    fn check(&self, copy: &Fields) -> Result<()> {
        let is_call = self.call.is_some() || call_of(copy).is_some();
        let is_same = IDENTITY.iter().all(|key| {
            let [old, new] = [&self.fields, copy].map(|fields| {
                let text = fields.get(*key).and_then(Value::as_str);
                text.unwrap_or_default()
            });
            old.is_empty() || new.is_empty() || old == new
        });
        // Arguments that came first already say which kind of call it is.
        let is_kind = if self.call.is_some() {
            copy.get("type").is_none_or(Value::is_null) || self.is_like(copy)
        } else {
            self.fields.is_empty()
        };
        let is_same = !is_call || is_same && is_kind;
        agree(is_same.then_some(()).ok_or(CHANGED_IDENTITY))
    }

    /// The event that opens the item. A repeated one takes nothing back.
    fn begin(&mut self, fields: Fields, budget: &mut Budget) -> Result<()> {
        if let Some(call) = &mut self.call {
            let status = fields.get("status").and_then(Value::as_str);
            budget.charge(agree(call.begin(fields.get(call.key()), status))?)?;
        } else if self.kind() != fields.get("type").and_then(Value::as_str) {
            self.fields = fields;
            self.is_done = false;
            self.has_text = false;
            return Ok(());
        }
        for (key, value) in fields {
            if !self.fields.get(&key).is_some_and(value_nonempty) {
                self.fields.insert(key, value);
            }
        }
        Ok(())
    }

    /// Replace the item by a later copy. What was streamed stays where that
    /// copy is empty.
    fn replace(
        &mut self,
        mut fields: Fields,
        is_cut_short: Option<bool>,
        budget: &mut Budget,
    ) -> Result<()> {
        if let Some(call) = &mut self.call {
            end_call(call, &fields, is_cut_short, budget)?;
            for key in IDENTITY {
                let known = self.fields.remove(key).filter(value_nonempty);
                if let Some(known) = known.filter(|_| !fields.get(key).is_some_and(value_nonempty))
                {
                    fields.insert(key.to_owned(), known);
                }
            }
        } else {
            if self.is_done || self.has_text {
                check_text(&fields, &self.fields)?;
            }
            keep_text(&mut fields, &mut self.fields);
        }
        self.fields = fields;
        self.is_done = true;
        Ok(())
    }

    /// The item as it is when the reply ends. `None` if it has no name.
    fn end(mut self, is_cut_short: bool, budget: &mut Budget) -> Result<Option<Value>> {
        if self.fields.is_empty() {
            return if is_cut_short {
                Ok(None)
            } else {
                Err(MISSING_OUTPUT)
            };
        }
        let mut is_finished = !is_cut_short;
        let mut says_so = self.is_done;
        if let Some(call) = &mut self.call {
            let status = self.fields.get("status").and_then(Value::as_str);
            let is_said = is_call_finished(status, call.arguments(), Some(is_cut_short));
            is_finished = call.end(None, Some(is_cut_short)) == Some(true);
            says_so &= is_said == Some(is_finished);
            fill_call(call, &mut self.fields, budget)?;
        }
        // Without the events, the item has to show whether it is complete.
        if !says_so {
            let status = if is_finished {
                "completed"
            } else {
                "incomplete"
            };
            self.fields.insert("status".to_owned(), status.into());
        }
        Ok(Some(self.fields.into()))
    }
}

/// The key of the displayed text of a content or summary part.
fn part_key(part: &Value) -> &'static str {
    if part.get("refusal").is_some() {
        "refusal"
    } else {
        "text"
    }
}

/// All text in a list of parts.
fn text_of(list: Option<&Value>) -> impl Iterator<Item = u8> {
    let parts = list.and_then(Value::as_array).into_iter().flatten();
    let texts = parts.filter_map(|part| part.get(part_key(part))?.as_str());
    texts.flat_map(str::bytes)
}

/// The two lists of parts in a message or a thought.
const LISTS: [&str; 2] = ["summary", "content"];

/// Fail if a later copy takes back text of a part. A part without text only
/// holds its place, and the other list of a thought has its own text.
fn check_text(new: &Fields, old: &Fields) -> Result<()> {
    let is_same = LISTS.into_iter().all(|list| {
        let lists = [old, new].map(|fields| fields.get(list));
        let [old, new] = lists.map(|list| list.and_then(Value::as_array).into_iter().flatten());
        let has_all = old.zip(new).all(|(old, new)| {
            ["text", "refusal"].into_iter().all(|key| {
                let [old, new] = [old, new].map(|part| text_field(part, key).unwrap_or_default());
                added_text(old, new, true).is_some()
            })
        });
        // Without their indices, the deltas can be split otherwise.
        let [old, mut new] = lists.map(text_of);
        has_all || old.into_iter().all(|byte| new.next() == Some(byte))
    });
    is_same.then_some(()).ok_or(CHANGED_TEXT)
}

/// Keep the streamed text of a message or a thought where a later copy of
/// the item has none.
fn keep_text(new: &mut Fields, old: &mut Fields) {
    let is_missing = LISTS.map(|list| {
        let has_text = text_of(old.get(list)).next().is_some();
        // The copy can have the same text in the other list.
        let is_shown = |copy| text_of(old.get(list)).eq(text_of(new.get(copy)));
        has_text && !LISTS.into_iter().any(is_shown)
    });
    for (list, _) in LISTS
        .into_iter()
        .zip(is_missing)
        .filter(|(_, is_missing)| *is_missing)
    {
        let Some(Value::Array(old)) = old.get_mut(list).map(Value::take) else {
            continue;
        };
        match new.get_mut(list) {
            Some(Value::Array(new)) if !new.is_empty() => {
                for (new, mut old) in new.iter_mut().zip(old) {
                    let key = part_key(&old);
                    if new
                        .get(part_key(new))
                        .is_none_or(|text| !value_nonempty(text))
                        && let (Some(new), Some(text)) = (new.as_object_mut(), old.get_mut(key))
                    {
                        new.insert(key.to_owned(), text.take());
                    }
                }
            }
            _ => drop(new.insert(list.to_owned(), old.into())),
        }
    }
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
        let index = index.and_then(|index| usize::try_from(index).ok());
        let part = |name: &str| {
            let index = data.get(name).and_then(Value::as_u64).unwrap_or(0);
            usize::try_from(index).unwrap_or(usize::MAX)
        };
        let (content_index, summary_index) = (part("content_index"), part("summary_index"));
        let kind = kind.or(event.event.as_deref()).unwrap_or_default();
        match kind {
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
                let Some(Value::Object(fields)) = data.remove("item") else {
                    return Err(RESPONSES_ITEM);
                };
                for value in fields.values() {
                    budget.charge_json(value)?;
                }
                let is_done = kind == "response.output_item.done";
                return self.show(index, fields, is_done, budget);
            }
            _ => {}
        }
        let (name, is_whole) = match kind.rsplit_once('.') {
            Some((name, "delta")) => (name, false),
            Some((name, "done")) => (name, true),
            _ => return Ok(()),
        };
        let field = |name| if is_whole { name } else { "delta" };
        let (list, at, part_kind, key) = match name {
            "response.function_call_arguments" => {
                return self.push_call(false, index, &data, is_whole, budget);
            }
            "response.custom_tool_call_input" => {
                return self.push_call(true, index, &data, is_whole, budget);
            }
            "response.output_text" => ("content", content_index, "output_text", "text"),
            "response.refusal" => ("content", content_index, "refusal", "refusal"),
            "response.reasoning_text" => ("content", content_index, "reasoning_text", "text"),
            // The short name is only known with text.
            "response.reasoning" if data.get(field("text")).is_some_and(Value::is_string) => {
                ("content", content_index, "reasoning_text", "text")
            }
            "response.reasoning_summary_text" => ("summary", summary_index, "summary_text", "text"),
            _ => return Ok(()),
        };
        let mut delta = data.remove(field(key)).unwrap_or_default();
        let id = data.get("item_id").and_then(Value::as_str);
        let index = index.or_else(|| self.ids.get(id?));
        let item = index.and_then(|index| self.items.get_mut(&index));
        let Some(item) = item else {
            self.has_orphans |= value_nonempty(&delta);
            return Ok(());
        };
        if is_whole {
            // The whole text can go on where the deltas stopped.
            let Some(text) = delta.as_str().filter(|text| !text.is_empty()) else {
                return Ok(());
            };
            let part = item.fields.get(list).and_then(|parts| parts.get(at));
            let known = part.and_then(|part| text_field(part, key));
            let is_named = data.contains_key(if list == "summary" {
                "summary_index"
            } else {
                "content_index"
            });
            let rest = added_text(known.unwrap_or_default(), text, is_named);
            let rest = rest.ok_or(CHANGED_TEXT)?;
            if item.is_done || rest.is_empty() {
                return Ok(());
            }
            delta = rest.into();
        }
        item.has_text |= value_nonempty(&delta);
        let parts = item.fields.entry(list).or_insert_with(|| json!([]));
        let parts = parts.as_array_mut().ok_or(RESPONSES_ITEM)?;
        if at == parts.len() {
            let mut part = json!({"type": part_kind, key: ""});
            if part_kind == "output_text" {
                part["annotations"] = json!([]);
            }
            parts.push(part);
        }
        let Some(part) = parts.get_mut(at).and_then(Value::as_object_mut) else {
            return Err(DialectError::UnexpectedShape("responses content index"));
        };
        grow(part, key, delta, budget)
    }

    /// Take over the item of an event.
    fn show(
        &mut self,
        index: Option<usize>,
        fields: Fields,
        is_done: bool,
        budget: &mut Budget,
    ) -> Result<()> {
        let text = |key| {
            fields
                .get(key)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
        };
        let id = text("id");
        let new_call = call_of(&fields);
        let is_call = |index: usize| {
            self.items
                .get(&index)
                .is_some_and(|item| item.call.is_some())
        };
        let place = index.or_else(|| self.ids.get(id?));
        let known = if new_call.is_some() || place.is_some_and(is_call) {
            let is_same = |index: &usize| {
                let item = &self.items[index].fields;
                item.is_empty() || item.get("call_id").and_then(Value::as_str) == text("call_id")
            };
            let open = self.open_calls.iter().copied().filter(is_same);
            agree(self.ids.find_call(index, id, open))?
        } else if place.is_none() && id.is_none() {
            return Err(RESPONSES_ITEM);
        } else {
            place
        };
        let index = self.place(known, id, budget)?;
        let item = self.items.entry(index).or_default();
        item.check(&fields)?;
        if item.call.is_none() {
            item.call = new_call;
        }
        if is_done {
            self.open_calls.remove(&index);
            return item.replace(fields, None, budget);
        }
        if item.call.is_some() && !item.is_done {
            self.open_calls.insert(index);
        }
        item.begin(fields, budget)
    }

    /// Give an item its place. An unknown one without an index is the next.
    fn place(
        &mut self,
        known: Option<usize>,
        id: Option<&str>,
        budget: &mut Budget,
    ) -> Result<usize> {
        let last = self.items.keys().next_back();
        let next = || last.map_or(Some(0), |last| last.checked_add(1));
        let index = known.or_else(next).ok_or(RESPONSES_ITEM)?;
        if let Some(id) = id
            && self.ids.get(id) != Some(index)
        {
            budget.charge(id.len())?;
            self.ids.bind(id, index);
        }
        Ok(index)
    }

    /// The arguments of a function or the input of a free-form call.
    fn push_call(
        &mut self,
        is_custom: bool,
        index: Option<usize>,
        data: &Fields,
        is_whole: bool,
        budget: &mut Budget,
    ) -> Result<()> {
        let key = if is_whole {
            text_key(is_custom)
        } else {
            "delta"
        };
        if !data.get(key).is_some_and(value_nonempty) && !is_whole {
            return Ok(());
        }
        let id = data.get("item_id").and_then(Value::as_str);
        let id = id.filter(|id| !id.is_empty());
        let is_kind = |item: &ResponsesItem| {
            let call = item.call.as_ref();
            call.is_some_and(|call| call.is_custom() == is_custom)
        };
        let open = self.open_calls.iter().copied();
        let open = open.filter(|index| is_kind(&self.items[index]));
        let known = agree(self.ids.find_call(index, id, open))?;
        let index = self.place(known, id, budget)?;
        let item = self.items.entry(index).or_default();
        if item.fields.is_empty() && item.call.is_none() {
            item.call = Some(CallText::new(is_custom));
            self.open_calls.insert(index);
        }
        if !is_kind(item) {
            return agree(Err(CHANGED_IDENTITY));
        }
        let Some(call) = &mut item.call else {
            return Ok(());
        };
        if is_whole {
            end_call(call, data, None, budget)?;
            return item.check(data);
        }
        if item.is_done {
            return agree(Err(LATE_ARGUMENTS));
        }
        let delta = data.get("delta").and_then(Value::as_str);
        budget.charge(agree(call.push(delta.unwrap_or_default()))?)
    }

    fn end(&mut self, mut response: Fields, is_partial: bool, budget: &mut Budget) -> Result<()> {
        // Without the event around it, only the status says how it ended.
        let status = if is_partial {
            "incomplete"
        } else {
            "completed"
        };
        response.insert("status".to_owned(), status.into());
        let mut items = std::mem::take(&mut self.items);
        let output = response.get_mut("output").and_then(Value::as_array_mut);
        let Some(output) = output.filter(|output| !output.is_empty()) else {
            let mut output = Vec::with_capacity(items.len());
            for item in items.into_values() {
                output.extend(item.end(is_partial, budget)?);
            }
            if self.has_orphans {
                return Err(MISSING_OUTPUT);
            }
            response.insert("output".to_owned(), output.into());
            self.response = response;
            return Ok(());
        };
        // The terminal repeats the items, so only one copy is kept.
        *budget = budget.restarted();
        let calls = items.iter().filter(|(_, item)| item.call.is_some());
        let calls = calls.filter_map(|(index, item)| {
            let call_id = item.fields.get("call_id")?.as_str()?;
            Some((*index, call_id))
        });
        let known = known_items(output, &self.ids, calls);
        let taken: HashSet<_> = known.iter().flatten().copied().collect();
        for (index, (item, known)) in output.iter_mut().zip(known).enumerate() {
            budget.charge_json(item)?;
            let here = items.get(&index).filter(|_| !taken.contains(&index));
            let is_here =
                here.is_some_and(|old| item.as_object().is_some_and(|item| old.is_like(item)));
            let index = known.or(is_here.then_some(index));
            let old = index.and_then(|index| items.remove(&index));
            if old.as_ref().is_some_and(|old| old.call.is_some()) {
                agree(self.ids.find(index, text_field(item, "id")))?;
            }
            if let (Some(mut old), Some(fields)) = (old, item.as_object_mut()) {
                old.check(fields)?;
                let fields = std::mem::take(fields);
                old.replace(fields, Some(is_partial), budget)?;
                // It has fields, so it stays an item.
                *item = old.end(is_partial, budget)?.unwrap_or_default();
            }
        }
        // A copy without a call does not undo it.
        for (index, item) in items.into_iter().filter(|(_, item)| item.call.is_some()) {
            if let Some(item) = item.end(is_partial, budget)? {
                budget.charge_json(&item)?;
                output.insert(index.min(output.len()), item);
            }
        }
        for (_, value) in response.iter().filter(|(key, _)| *key != "output") {
            budget.charge_json(value)?;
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
