//! Content, reasoning, and tool-argument delta/recovery handlers for
//! [`super::ResponsesStreamIn`].

use std::borrow::Cow;

use serde::Deserialize;
use serde_json::Value;

use crate::{
    Result,
    dialects::responses::{codec::reasoning_text, items::added_text},
    ir::{
        IrAnnotation,
        stream::{
            EmptySeqOrNull, FastDeltaFacts, IrStreamEvent, NonNullU64, OutboundStream, Presence,
        },
    },
};

use super::{
    MAX_RECOVERED_PARTS, MAX_RECOVERED_TEXT_BYTES, ResponsesSlotKind, ResponsesSlotState,
    ResponsesStreamIn,
};

/// The two lists of a reasoning item. Both describe the same thought, but
/// neither is a copy of the other.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) enum Thought {
    Summary,
    Raw,
}

const CHANGED_REASONING: &str = "completed Responses reasoning contradicts delivered reasoning";

/// The item, its list and the part in it.
type ReasoningKey = (usize, Thought, usize);

impl Thought {
    /// The list that an event belongs to.
    fn of(kind: &str) -> Self {
        if kind.starts_with("response.reasoning_summary") {
            Self::Summary
        } else {
            Self::Raw
        }
    }

    fn other(self) -> Self {
        match self {
            Self::Summary => Self::Raw,
            Self::Raw => Self::Summary,
        }
    }

    /// The texts of the parts in an item, with their indices.
    fn parts(self, item: &Value) -> impl Iterator<Item = (usize, &str)> {
        let list = match self {
            Self::Summary => item.get("summary"),
            Self::Raw => item.get("content"),
        };
        let parts = list.and_then(Value::as_array).into_iter().flatten();
        let parts = parts.enumerate().filter(move |(_, part)| {
            self == Self::Summary
                || part.get("type").and_then(Value::as_str) == Some("reasoning_text")
        });
        let texts = parts.filter_map(|(index, part)| Some((index, part.get("text")?.as_str()?)));
        texts.filter(|(_, text)| !text.is_empty())
    }
}

impl ResponsesStreamIn {
    pub(crate) fn try_push_raw_delta(
        &mut self,
        event_name: Option<&str>,
        json: &str,
        outbound: &mut OutboundStream,
        out: &mut Vec<u8>,
    ) -> Result<Option<FastDeltaFacts>> {
        if self.terminal_emitted {
            return Ok(Some(FastDeltaFacts::None));
        }
        let Ok(frame) = serde_json::from_str::<RawResponsesDeltaFrame<'_>>(json) else {
            return Ok(None);
        };
        if !frame.error.is_absent() || !frame.response.is_absent() || !frame.status.is_absent() {
            return Ok(None);
        }
        let Some(kind) = event_name.or(frame.frame_type.as_deref()) else {
            return Ok(None);
        };
        if let (Some(ev), Some(ft)) = (event_name, frame.frame_type.as_deref())
            && ev != ft
        {
            return Ok(None);
        }
        match kind {
            "response.output_text.delta" => {
                let slot = match frame.output_index.0 {
                    Some(index) => match usize::try_from(index) {
                        Ok(slot) => slot,
                        Err(_) => return Ok(None),
                    },
                    None => match frame.item_id.0.as_deref() {
                        Some(id) => match self.item_ids.get(id) {
                            Some(slot) => slot,
                            None => {
                                return if self.strict_indices {
                                    Ok(None)
                                } else {
                                    Ok(Some(FastDeltaFacts::ResponsesTextDelta {
                                        non_whitespace: false,
                                    }))
                                };
                            }
                        },
                        None => 0,
                    },
                };
                let content_index = match frame.content_index.0 {
                    None => 0,
                    Some(index) => match usize::try_from(index) {
                        Ok(index) => index,
                        Err(_) => return Ok(None),
                    },
                };
                let delta = frame.delta.as_deref().unwrap_or_default();
                if delta.is_empty() {
                    return Ok(Some(FastDeltaFacts::ResponsesTextDelta {
                        non_whitespace: false,
                    }));
                }
                let key = (slot, content_index, false);
                if self.ensure_slot_capacity(slot).is_err()
                    || self.check_content_budget(key, delta.len()).is_err()
                {
                    return Ok(None);
                }
                let non_whitespace = !delta.trim().is_empty();
                self.record_content(key, delta);
                self.slots
                    .entry(slot)
                    .or_insert(ResponsesSlotState::new(ResponsesSlotKind::Message));
                outbound.push_into(
                    IrStreamEvent::TextDelta {
                        slot,
                        text: delta.to_owned(),
                        logprobs: None,
                    },
                    out,
                )?;
                Ok(Some(FastDeltaFacts::ResponsesTextDelta { non_whitespace }))
            }
            "response.reasoning_summary_text.delta"
            | "response.reasoning_text.delta"
            | "response.reasoning.delta" => {
                let list = Thought::of(kind);
                let slot = match frame.output_index.0 {
                    None => {
                        let id = frame.item_id.0.as_deref();
                        match id.and_then(|id| self.item_ids.get(id)) {
                            Some(slot) => slot,
                            None => return Ok(None),
                        }
                    }
                    Some(index) => match usize::try_from(index) {
                        Ok(slot) => slot,
                        Err(_) => return Ok(Some(FastDeltaFacts::None)),
                    },
                };
                let [summary, raw] = [frame.summary_index.0, frame.content_index.0];
                let index = match list {
                    Thought::Summary => summary.or(raw),
                    Thought::Raw => raw.or(summary),
                };
                let Ok(index) = usize::try_from(index.unwrap_or(0)) else {
                    return Ok(Some(FastDeltaFacts::None));
                };
                let delta = frame.delta.as_deref().unwrap_or_default();
                if delta.is_empty() {
                    return Ok(Some(FastDeltaFacts::None));
                }
                if self.ensure_slot_capacity(slot).is_err()
                    || self.record_reasoning((slot, list, index), delta).is_err()
                {
                    return Ok(None);
                }
                if let std::collections::hash_map::Entry::Vacant(entry) = self.slots.entry(slot) {
                    entry.insert(ResponsesSlotState::new(ResponsesSlotKind::Reasoning));
                    outbound
                        .push_into(IrStreamEvent::ReasoningStart { slot, replay: None }, out)?;
                }
                outbound.push_into(
                    IrStreamEvent::ReasoningDelta {
                        slot,
                        text: delta.to_owned(),
                    },
                    out,
                )?;
                Ok(Some(FastDeltaFacts::None))
            }
            "response.function_call_arguments.delta" => {
                let output_index = frame.output_index.0;
                let facts = FastDeltaFacts::ResponsesToolArgsDelta { output_index };
                let delta = frame.delta.as_deref().unwrap_or_default();
                if delta.is_empty() {
                    return Ok(Some(facts));
                }
                let Some(slot) = self.ready_function(output_index, frame.item_id.0.as_deref())
                else {
                    return Ok(None);
                };
                if !self.push_ready(slot, delta) {
                    return Ok(None);
                }
                outbound.push_into(
                    IrStreamEvent::ToolCallArgsDelta {
                        slot,
                        delta: delta.to_owned(),
                    },
                    out,
                )?;
                Ok(Some(facts))
            }
            _ => Ok(None),
        }
    }

    fn check_content_budget(
        &self,
        key: (usize, usize, bool),
        additional_bytes: usize,
    ) -> std::result::Result<(), &'static str> {
        if self
            .delivered_content_bytes
            .saturating_add(additional_bytes)
            > MAX_RECOVERED_TEXT_BYTES
            || (!self.delivered_content.contains_key(&key)
                && self.delivered_content.len() >= MAX_RECOVERED_PARTS)
        {
            return Err("Responses text exceeds the recovery budget");
        }
        Ok(())
    }

    fn record_content(&mut self, key: (usize, usize, bool), text: &str) {
        self.delivered_content_bytes += text.len();
        self.delivered_content
            .entry(key)
            .or_default()
            .push_str(text);
        let (slot, content_index, refusal) = key;
        if !refusal {
            self.joined_text
                .entry(slot)
                .or_default()
                .push(content_index, text);
        }
    }

    pub(super) fn on_content_delta(&mut self, data: &Value, refusal: bool) -> Vec<IrStreamEvent> {
        let slot = match self.resolve_slot(data) {
            Ok(slot) => slot,
            Err(msg) => {
                return if self.strict_indices {
                    self.fail("invalid_response_text", msg)
                } else {
                    Vec::new()
                };
            }
        };
        let content_index = match Self::resolve_content_index(data) {
            Ok(index) => index,
            Err(msg) => {
                return if self.strict_indices {
                    self.fail("invalid_response_text", msg)
                } else {
                    Vec::new()
                };
            }
        };
        let delta = data
            .get("delta")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if delta.is_empty() {
            return Vec::new();
        }
        if let Err(msg) = self.ensure_slot_capacity(slot) {
            return self.fail("invalid_response_text", msg);
        }
        let key = (slot, content_index, refusal);
        if let Err(msg) = self.check_content_budget(key, delta.len()) {
            return self.fail("invalid_response_text", msg);
        }
        self.record_content(key, delta);
        self.slots
            .entry(slot)
            .or_insert(ResponsesSlotState::new(ResponsesSlotKind::Message));
        if refusal {
            vec![IrStreamEvent::RefusalDelta {
                slot,
                text: delta.to_owned(),
            }]
        } else {
            let logprobs = data
                .get("logprobs")
                .and_then(Value::as_array)
                .filter(|entries| !entries.is_empty())
                .cloned();
            vec![IrStreamEvent::TextDelta {
                slot,
                text: delta.to_owned(),
                logprobs,
            }]
        }
    }

    pub(super) fn on_content_done(&mut self, data: &Value, refusal: bool) -> Vec<IrStreamEvent> {
        let slot = match self.resolve_slot(data) {
            Ok(slot) => slot,
            Err(msg) => {
                return if self.strict_indices {
                    self.fail("invalid_response_text", msg)
                } else {
                    Vec::new()
                };
            }
        };
        let content_index = match Self::resolve_content_index(data) {
            Ok(index) => index,
            Err(msg) => {
                return if self.strict_indices {
                    self.fail("invalid_response_text", msg)
                } else {
                    Vec::new()
                };
            }
        };
        let Some(text) = data
            .get(if refusal { "refusal" } else { "text" })
            .and_then(Value::as_str)
        else {
            return Vec::new();
        };
        self.recover_content(slot, content_index, refusal, text)
    }

    fn recover_content(
        &mut self,
        slot: usize,
        content_index: usize,
        refusal: bool,
        text: &str,
    ) -> Vec<IrStreamEvent> {
        // An empty text only holds its place.
        if text.is_empty() {
            return Vec::new();
        }
        let key = (slot, content_index, refusal);
        let delivered = self.delivered_content.get(&key).map_or("", String::as_str);
        let Some(suffix) = text.strip_prefix(delivered) else {
            return self.fail(
                "invalid_response_text",
                "completed Responses text contradicts delivered text",
            );
        };
        if suffix.is_empty() {
            return Vec::new();
        }
        if let Err(msg) = self.ensure_slot_capacity(slot) {
            return self.fail("invalid_response_text", msg);
        }
        if let Err(msg) = self.check_content_budget(key, suffix.len()) {
            return self.fail("invalid_response_text", msg);
        }
        let suffix = suffix.to_owned();
        self.record_content(key, &suffix);
        self.slots
            .entry(slot)
            .or_insert(ResponsesSlotState::new(ResponsesSlotKind::Message));
        if refusal {
            vec![IrStreamEvent::RefusalDelta { slot, text: suffix }]
        } else {
            vec![IrStreamEvent::TextDelta {
                slot,
                text: suffix,
                logprobs: None,
            }]
        }
    }

    pub(super) fn on_annotation_added(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let Some(slot) = Self::resolve_explicit_slot(data) else {
            return Vec::new();
        };
        let Ok(content_index) = Self::resolve_content_index(data) else {
            return Vec::new();
        };
        let Some(annotation) = data.get("annotation").filter(|v| v.is_object()) else {
            return Vec::new();
        };
        self.annotate(slot, content_index, annotation, true)
    }

    /// Send an annotation once. The finished part, the finished item and the
    /// end of the stream each repeat it.
    fn annotate(
        &mut self,
        slot: usize,
        content_index: usize,
        annotation: &Value,
        live_event: bool,
    ) -> Vec<IrStreamEvent> {
        let delivered = self.delivered_annotations.get(&(slot, content_index));
        if delivered.is_some_and(|seen| seen.contains(annotation)) {
            return Vec::new();
        }
        let bytes = crate::json_serialized_len(annotation).unwrap_or(usize::MAX);
        if let Err(msg) = self
            .ensure_slot_capacity(slot)
            .and_then(|()| self.check_content_budget((slot, content_index, false), bytes))
        {
            return self.fail("invalid_response_text", msg);
        }
        self.delivered_content_bytes += bytes;
        self.delivered_annotations
            .entry((slot, content_index))
            .or_default()
            .push(annotation.clone());
        let mut raw = annotation.clone();
        // The stream joins the text parts of one message.
        if let Some(text) = self.joined_text.get(&slot) {
            text.place(content_index, &mut raw);
        }
        vec![IrStreamEvent::TextAnnotation {
            slot,
            content_index,
            annotation: IrAnnotation { raw },
            live_event,
        }]
    }

    /// The part of an event, and whether the event really names it.
    fn reasoning_key(&mut self, kind: &str, data: &Value) -> Option<(ReasoningKey, bool)> {
        let list = Thought::of(kind);
        let slot = match data.get("output_index") {
            None => {
                let id = data.get("item_id").and_then(Value::as_str);
                let known = id.and_then(|id| self.item_ids.get(id));
                self.has_unnamed_thoughts |= known.is_none();
                known.unwrap_or(0)
            }
            Some(v) => usize::try_from(v.as_u64()?).ok()?,
        };
        let [own, other] = match list {
            Thought::Summary => ["summary_index", "content_index"],
            Thought::Raw => ["content_index", "summary_index"],
        };
        let part_index = data.get(own).or_else(|| data.get(other));
        let index = match part_index {
            None => 0,
            Some(v) => usize::try_from(v.as_u64()?).ok()?,
        };
        Some(((slot, list, index), part_index.is_some()))
    }

    fn record_reasoning(
        &mut self,
        (slot, list, index): ReasoningKey,
        text: &str,
    ) -> std::result::Result<(), &'static str> {
        let parts = self.delivered_reasoning.entry((slot, list)).or_default();
        let count = self.delivered_reasoning_parts + usize::from(!parts.contains_key(&index));
        let bytes = self.delivered_reasoning_bytes.saturating_add(text.len());
        if bytes > MAX_RECOVERED_TEXT_BYTES || count > MAX_RECOVERED_PARTS {
            return Err("response reasoning exceeded stream limit");
        }
        self.delivered_reasoning_parts = count;
        self.delivered_reasoning_bytes = bytes;
        parts.entry(index).or_default().push_str(text);
        Ok(())
    }

    fn send_reasoning(&mut self, slot: usize, text: String) -> Vec<IrStreamEvent> {
        if text.is_empty() {
            return Vec::new();
        }
        if let Err(msg) = self.ensure_slot_capacity(slot) {
            return self.fail("invalid_response_text", msg);
        }
        let mut out = Vec::new();
        if let std::collections::hash_map::Entry::Vacant(entry) = self.slots.entry(slot) {
            entry.insert(ResponsesSlotState::new(ResponsesSlotKind::Reasoning));
            out.push(IrStreamEvent::ReasoningStart { slot, replay: None });
        }
        out.push(IrStreamEvent::ReasoningDelta { slot, text });
        out
    }

    pub(super) fn on_reasoning_delta(&mut self, kind: &str, data: &Value) -> Vec<IrStreamEvent> {
        let Some((key, _)) = self.reasoning_key(kind, data) else {
            return Vec::new();
        };
        let delta = data
            .get("delta")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if delta.is_empty() {
            return Vec::new();
        }
        if let Err(msg) = self.record_reasoning(key, delta) {
            return self.fail("invalid_response_text", msg);
        }
        self.send_reasoning(key.0, delta.to_owned())
    }

    pub(super) fn on_reasoning_done(&mut self, kind: &str, data: &Value) -> Vec<IrStreamEvent> {
        let Some((key, is_named)) = self.reasoning_key(kind, data) else {
            return Vec::new();
        };
        let text = data.get("text").and_then(Value::as_str);
        match self.complete_reasoning(key, text.unwrap_or_default(), is_named) {
            Ok(rest) => self.send_reasoning(key.0, rest.to_owned()),
            Err(msg) => self.fail("invalid_response_text", msg),
        }
    }

    /// Take over the finished text of a part. The result is what no delta
    /// delivered of it.
    fn complete_reasoning<'a>(
        &mut self,
        key: ReasoningKey,
        text: &'a str,
        is_named: bool,
    ) -> std::result::Result<&'a str, &'static str> {
        let (slot, list, index) = key;
        let rest = match self.delivered_reasoning.get(&(slot, list)) {
            Some(parts) => {
                let delivered = parts.get(&index).map_or("", String::as_str);
                match added_text(delivered, text, is_named) {
                    Some(rest) => rest,
                    None if self.has_unnamed_thoughts => "",
                    None => return Err(CHANGED_REASONING),
                }
            }
            // A summary next to streamed raw reasoning is a second description
            // of the same thought, not a continuation.
            None if self.delivered_reasoning.contains_key(&(slot, list.other())) => "",
            None => text,
        };
        if !rest.is_empty() {
            self.record_reasoning(key, rest)?;
        }
        Ok(rest)
    }

    /// Emit the part of a finished item's text that no delta delivered.
    pub(super) fn recover_reasoning(&mut self, slot: usize, item: &Value) -> Vec<IrStreamEvent> {
        match self.complete_thought(slot, item) {
            Ok(rest) => self.send_reasoning(slot, rest),
            Err(msg) => self.fail("invalid_response_text", msg),
        }
    }

    /// Like [`Self::complete_reasoning`] for a whole item.
    fn complete_thought(
        &mut self,
        slot: usize,
        item: &Value,
    ) -> std::result::Result<String, &'static str> {
        let mut rest = String::new();
        let mut is_shown = false;
        let mut delivered = String::new();
        let mut last = (slot, Thought::Summary, 0);
        for list in [Thought::Summary, Thought::Raw] {
            if let Some(parts) = self.delivered_reasoning.get(&(slot, list)) {
                let known: String = parts.values().map(String::as_str).collect();
                let shown: String = list.parts(item).map(|(_, text)| text).collect();
                let index = parts.keys().next_back().copied().unwrap_or_default();
                is_shown |= !shown.is_empty();
                delivered.push_str(&known);
                last = (slot, list, index);
                // Without their indices, the deltas can be split otherwise.
                if let Some(more) = added_text(&known, &shown, true) {
                    self.record_reasoning(last, more)?;
                    rest.push_str(more);
                    continue;
                }
            }
            for (index, text) in list.parts(item) {
                rest.push_str(self.complete_reasoning((slot, list, index), text, true)?);
            }
        }
        if !is_shown && rest.is_empty() {
            // The finished item can have the same text in its other list.
            let text = reasoning_text(item);
            rest = text.strip_prefix(&delivered).unwrap_or_default().to_owned();
            if !rest.is_empty() {
                self.record_reasoning(last, &rest)?;
            }
        }
        Ok(rest)
    }

    pub(super) fn on_content_part_done(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let Ok(slot) = self.resolve_slot(data) else {
            return self.fail("invalid_response_text", "unknown response item ID");
        };
        let Ok(content_index) = Self::resolve_content_index(data) else {
            return Vec::new();
        };
        let part = data.get("part").unwrap_or(&Value::Null);
        self.recover_part(slot, content_index, part)
    }

    pub(super) fn recover_part(
        &mut self,
        slot: usize,
        content_index: usize,
        part: &Value,
    ) -> Vec<IrStreamEvent> {
        let refusal = match part.get("type").and_then(Value::as_str) {
            Some("output_text") => false,
            Some("refusal") => true,
            _ => return Vec::new(),
        };
        let mut out = Vec::new();
        if let Some(text) = part
            .get(if refusal { "refusal" } else { "text" })
            .and_then(Value::as_str)
        {
            out.extend(self.recover_content(slot, content_index, refusal, text));
            if self.terminal_emitted {
                return out;
            }
        }
        if !refusal && let Some(annotations) = part.get("annotations").and_then(Value::as_array) {
            for annotation in annotations {
                out.extend(self.annotate(slot, content_index, annotation, false));
                if self.terminal_emitted {
                    return out;
                }
            }
        }
        out
    }
}

#[derive(Default)]
struct NonNullCow<'a>(Option<Cow<'a, str>>);

impl<'de: 'a, 'a> Deserialize<'de> for NonNullCow<'a> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Cow<'de, str>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a string")
            }

            fn visit_borrowed_str<E>(self, v: &'de str) -> std::result::Result<Self::Value, E> {
                Ok(Cow::Borrowed(v))
            }

            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(Cow::Owned(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(Cow::Owned(v))
            }
        }

        deserializer.deserialize_str(Visitor).map(|s| Self(Some(s)))
    }
}

#[derive(Deserialize)]
struct RawResponsesDeltaFrame<'a> {
    #[serde(default, rename = "type", borrow)]
    frame_type: Option<Cow<'a, str>>,
    #[serde(default)]
    output_index: NonNullU64,
    #[serde(default, borrow)]
    item_id: NonNullCow<'a>,
    #[serde(default)]
    content_index: NonNullU64,
    #[serde(default)]
    summary_index: NonNullU64,
    #[serde(default, borrow)]
    delta: Option<Cow<'a, str>>,
    #[serde(default, rename = "logprobs")]
    _logprobs: EmptySeqOrNull,
    #[serde(default)]
    error: Presence,
    #[serde(default)]
    response: Presence,
    #[serde(default)]
    status: Presence,
}
