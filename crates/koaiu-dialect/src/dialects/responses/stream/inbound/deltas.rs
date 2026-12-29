//! Content, reasoning, and tool-argument delta/recovery handlers for
//! [`super::ResponsesStreamIn`].

use std::borrow::Cow;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    Result,
    dialects::responses::codec::reasoning_text,
    ir::{
        IrAnnotation,
        stream::{
            EmptySeqOrNull, FastDeltaFacts, IrStreamEvent, NonNullU64, OutboundStream, Presence,
        },
    },
    tools::arguments::argument_text,
    translate::MAX_SSE_EVENT_BYTES,
};

use super::{
    MAX_RECOVERED_PARTS, MAX_RECOVERED_TEXT_BYTES, ResponsesSlotKind, ResponsesSlotState,
    ResponsesStreamIn,
};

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
                        Some(id) => match self.item_output_indices.get(id).copied() {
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
                self.slots.entry(slot).or_insert(ResponsesSlotState {
                    kind: ResponsesSlotKind::Message,
                    closed: false,
                    arguments_done: false,
                    arguments_buffer: String::new(),
                    emitted_replay: None,
                });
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
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                let slot = match frame.output_index.0 {
                    None => 0,
                    Some(index) => match usize::try_from(index) {
                        Ok(slot) => slot,
                        Err(_) => return Ok(Some(FastDeltaFacts::None)),
                    },
                };
                let summary_raw = frame.summary_index.0.or(frame.content_index.0);
                let summary_index = match summary_raw {
                    None => 0,
                    Some(index) => match usize::try_from(index) {
                        Ok(index) => index,
                        Err(_) => return Ok(Some(FastDeltaFacts::None)),
                    },
                };
                let delta = frame.delta.as_deref().unwrap_or_default();
                if delta.is_empty() {
                    return Ok(Some(FastDeltaFacts::None));
                }
                let key = (slot, summary_index);
                if self.ensure_slot_capacity(slot).is_err()
                    || self.check_reasoning_budget(key, delta.len()).is_err()
                {
                    return Ok(None);
                }
                self.delivered_reasoning_bytes += delta.len();
                self.delivered_reasoning
                    .entry(key)
                    .or_default()
                    .push_str(delta);
                if let std::collections::hash_map::Entry::Vacant(entry) = self.slots.entry(slot) {
                    entry.insert(ResponsesSlotState {
                        kind: ResponsesSlotKind::Reasoning,
                        closed: false,
                        arguments_done: false,
                        arguments_buffer: String::new(),
                        emitted_replay: None,
                    });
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
                let slot = match output_index {
                    Some(index) => match usize::try_from(index) {
                        Ok(slot) => slot,
                        Err(_) => return Ok(Some(facts)),
                    },
                    None => match frame.item_id.0.as_deref() {
                        Some(id) => match self.item_output_indices.get(id).copied() {
                            Some(slot) => slot,
                            None => return Ok(Some(facts)),
                        },
                        None => 0,
                    },
                };
                let delta = frame.delta.as_deref().unwrap_or_default();
                if delta.is_empty() {
                    return Ok(Some(facts));
                }
                let Some(state) = self.slots.get(&slot) else {
                    return Ok(Some(facts));
                };
                if state.kind != ResponsesSlotKind::FunctionCall
                    || state.closed
                    || state.arguments_done
                {
                    return Ok(Some(facts));
                }
                if self.retained_arguments_bytes.saturating_add(delta.len()) > MAX_SSE_EVENT_BYTES {
                    return Ok(None);
                }
                self.retained_arguments_bytes += delta.len();
                if let Some(state) = self.slots.get_mut(&slot) {
                    state.arguments_buffer.push_str(delta);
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
        self.slots.entry(slot).or_insert(ResponsesSlotState {
            kind: ResponsesSlotKind::Message,
            closed: false,
            arguments_done: false,
            arguments_buffer: String::new(),
            emitted_replay: None,
        });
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
        self.slots.entry(slot).or_insert(ResponsesSlotState {
            kind: ResponsesSlotKind::Message,
            closed: false,
            arguments_done: false,
            arguments_buffer: String::new(),
            emitted_replay: None,
        });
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

    fn reasoning_key(data: &Value) -> Option<(usize, usize)> {
        let slot = match data.get("output_index") {
            None => 0,
            Some(v) => usize::try_from(v.as_u64()?).ok()?,
        };
        let summary_index = match data
            .get("summary_index")
            .or_else(|| data.get("content_index"))
        {
            None => 0,
            Some(v) => usize::try_from(v.as_u64()?).ok()?,
        };
        Some((slot, summary_index))
    }

    fn check_reasoning_budget(
        &self,
        key: (usize, usize),
        additional_bytes: usize,
    ) -> std::result::Result<(), &'static str> {
        if self
            .delivered_reasoning_bytes
            .saturating_add(additional_bytes)
            > MAX_RECOVERED_TEXT_BYTES
            || (!self.delivered_reasoning.contains_key(&key)
                && self.delivered_reasoning.len() >= MAX_RECOVERED_PARTS)
        {
            return Err("response reasoning exceeded stream limit");
        }
        Ok(())
    }

    pub(super) fn on_reasoning_delta(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let Some(key) = Self::reasoning_key(data) else {
            return Vec::new();
        };
        let delta = data
            .get("delta")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if delta.is_empty() {
            return Vec::new();
        }
        if let Err(msg) = self.ensure_slot_capacity(key.0) {
            return self.fail("invalid_response_text", msg);
        }
        if let Err(msg) = self.check_reasoning_budget(key, delta.len()) {
            return self.fail("invalid_response_text", msg);
        }
        self.delivered_reasoning_bytes += delta.len();
        self.delivered_reasoning
            .entry(key)
            .or_default()
            .push_str(delta);
        let mut out = Vec::new();
        if let std::collections::hash_map::Entry::Vacant(entry) = self.slots.entry(key.0) {
            entry.insert(ResponsesSlotState {
                kind: ResponsesSlotKind::Reasoning,
                closed: false,
                arguments_done: false,
                arguments_buffer: String::new(),
                emitted_replay: None,
            });
            out.push(IrStreamEvent::ReasoningStart {
                slot: key.0,
                replay: None,
            });
        }
        out.push(IrStreamEvent::ReasoningDelta {
            slot: key.0,
            text: delta.to_owned(),
        });
        out
    }

    pub(super) fn on_reasoning_done(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let Some(key) = Self::reasoning_key(data) else {
            return Vec::new();
        };
        let Some(text) = data.get("text").and_then(Value::as_str) else {
            return Vec::new();
        };
        let delivered = self
            .delivered_reasoning
            .get(&key)
            .map_or("", String::as_str);
        let Some(suffix) = text.strip_prefix(delivered) else {
            return Vec::new();
        };
        if suffix.is_empty() {
            return Vec::new();
        }
        if let Err(msg) = self.ensure_slot_capacity(key.0) {
            return self.fail("invalid_response_text", msg);
        }
        let suffix = suffix.to_owned();
        if let Err(msg) = self.check_reasoning_budget(key, suffix.len()) {
            return self.fail("invalid_response_text", msg);
        }
        self.delivered_reasoning_bytes += suffix.len();
        self.delivered_reasoning
            .entry(key)
            .or_default()
            .push_str(&suffix);
        let mut out = Vec::new();
        if let std::collections::hash_map::Entry::Vacant(entry) = self.slots.entry(key.0) {
            entry.insert(ResponsesSlotState {
                kind: ResponsesSlotKind::Reasoning,
                closed: false,
                arguments_done: false,
                arguments_buffer: String::new(),
                emitted_replay: None,
            });
            out.push(IrStreamEvent::ReasoningStart {
                slot: key.0,
                replay: None,
            });
        }
        out.push(IrStreamEvent::ReasoningDelta {
            slot: key.0,
            text: suffix,
        });
        out
    }

    /// Emit the part of a finished item's text that no delta delivered.
    pub(super) fn recover_reasoning(&mut self, slot: usize, item: &Value) -> Vec<IrStreamEvent> {
        let text = reasoning_text(item);
        let mut delivered: Vec<_> = self
            .delivered_reasoning
            .iter()
            .filter(|((owner, _), _)| *owner == slot)
            .map(|((_, index), text)| (*index, text.as_str()))
            .collect();
        delivered.sort_unstable();
        let index = delivered.last().map_or(0, |(index, _)| *index);
        let delivered: String = delivered.into_iter().map(|(_, text)| text).collect();
        // A summary next to streamed raw reasoning is a second description of
        // the same thought, not a continuation.
        let Some(rest) = text.strip_prefix(&delivered) else {
            return Vec::new();
        };
        self.on_reasoning_delta(&json!({
            "output_index": slot, "summary_index": index, "delta": rest,
        }))
    }

    /// Close a call that the reply ended before its arguments were complete.
    pub(super) fn on_args_cut_off(&mut self, slot: usize, arguments: &str) -> Vec<IrStreamEvent> {
        let Some(state) = self.slots.get_mut(&slot).filter(|state| !state.closed) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let rest = arguments.strip_prefix(state.arguments_buffer.as_str());
        if let Some(rest) = rest.filter(|rest| !rest.is_empty()) {
            state.arguments_buffer.push_str(rest);
            out.push(IrStreamEvent::ToolCallArgsDelta {
                slot,
                delta: rest.to_owned(),
            });
        }
        state.closed = true;
        out.push(IrStreamEvent::ToolCallIncomplete { slot });
        if let Err(msg) = self.charge_arguments_bytes(rest.map_or(0, str::len)) {
            return self.fail("malformed_tool_arguments", msg);
        }
        out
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

    pub(super) fn on_args_delta(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let Ok(slot) = self.resolve_slot(data) else {
            return Vec::new();
        };
        let delta = data
            .get("delta")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if delta.is_empty() {
            return Vec::new();
        }
        let Some(state) = self.slots.get(&slot) else {
            return Vec::new();
        };
        if state.kind != ResponsesSlotKind::FunctionCall || state.closed || state.arguments_done {
            return Vec::new();
        }
        if let Err(msg) = self.charge_arguments_bytes(delta.len()) {
            return self.fail("malformed_tool_arguments", msg);
        }
        if let Some(state) = self.slots.get_mut(&slot) {
            state.arguments_buffer.push_str(delta);
        }
        vec![IrStreamEvent::ToolCallArgsDelta {
            slot,
            delta: delta.to_owned(),
        }]
    }

    pub(super) fn on_args_done(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let Ok(slot) = self.resolve_slot(data) else {
            return Vec::new();
        };
        let arguments = data.get("arguments");
        let arguments = arguments.or_else(|| data.pointer("/item/arguments"));
        let Some(arguments) = self.final_arguments(slot, arguments) else {
            return Vec::new();
        };
        self.handle_args_done(slot, &arguments, false)
    }

    /// The text of the arguments with which a call ends. If that is an object,
    /// text that was streamed before can have it in another spelling.
    pub(super) fn final_arguments<'a>(
        &self,
        slot: usize,
        arguments: Option<&'a Value>,
    ) -> Option<Cow<'a, str>> {
        let text = argument_text(arguments)?;
        let streamed = self.slots.get(&slot).map(|state| &state.arguments_buffer);
        let is_same = |streamed: &&String| {
            arguments.is_some_and(Value::is_object)
                && serde_json::from_str::<Value>(streamed).ok().as_ref() == arguments
        };
        let streamed = streamed.filter(is_same).cloned();
        Some(streamed.map_or(text, Cow::Owned))
    }

    pub(super) fn on_custom_input_delta(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let Ok(slot) = self.resolve_slot(data) else {
            return Vec::new();
        };
        let delta = data
            .get("delta")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if delta.is_empty() {
            return Vec::new();
        }
        let Some(state) = self.slots.get(&slot) else {
            return Vec::new();
        };
        if state.kind != ResponsesSlotKind::CustomToolCall || state.closed || state.arguments_done {
            return Vec::new();
        }
        if let Err(msg) = self.charge_arguments_bytes(delta.len()) {
            return self.fail("malformed_tool_arguments", msg);
        }
        if let Some(state) = self.slots.get_mut(&slot) {
            state.arguments_buffer.push_str(delta);
        }
        Vec::new()
    }

    pub(super) fn on_custom_input_done(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let Ok(slot) = self.resolve_slot(data) else {
            return Vec::new();
        };
        let Some(input) = data
            .get("input")
            .or_else(|| data.pointer("/item/input"))
            .and_then(Value::as_str)
        else {
            return Vec::new();
        };
        self.handle_custom_input_done(slot, input, false)
    }

    pub(super) fn handle_custom_input_done(
        &mut self,
        slot: usize,
        input: &str,
        close_item: bool,
    ) -> Vec<IrStreamEvent> {
        let Some(state) = self.slots.get_mut(&slot) else {
            return Vec::new();
        };
        if state.kind != ResponsesSlotKind::CustomToolCall {
            return Vec::new();
        }
        if state.closed {
            return Vec::new();
        }
        if input.len() > MAX_SSE_EVENT_BYTES {
            return self.fail(
                "malformed_tool_arguments",
                "tool arguments exceeded stream byte limit",
            );
        }
        let wrapped = json!({ "input": input }).to_string();
        let emit_delta = !state.arguments_done;
        state.arguments_buffer = wrapped.clone();
        state.arguments_done = true;
        if close_item {
            state.closed = true;
        }
        let mut out = Vec::new();
        if emit_delta {
            out.push(IrStreamEvent::ToolCallArgsDelta {
                slot,
                delta: wrapped.clone(),
            });
        }
        out.push(IrStreamEvent::ToolCallDone {
            slot,
            final_arguments: Some(wrapped),
            close_item,
        });
        out
    }

    pub(super) fn handle_args_done(
        &mut self,
        slot: usize,
        arguments: &str,
        close_item: bool,
    ) -> Vec<IrStreamEvent> {
        let (closed, arguments_done, existing_len) = {
            let Some(state) = self.slots.get(&slot) else {
                return Vec::new();
            };
            if state.kind != ResponsesSlotKind::FunctionCall {
                return Vec::new();
            }
            (
                state.closed,
                state.arguments_done,
                state.arguments_buffer.len(),
            )
        };
        if arguments.len() > MAX_SSE_EVENT_BYTES {
            return self.fail(
                "malformed_tool_arguments",
                "tool arguments exceeded stream byte limit",
            );
        }
        if closed {
            let agrees = {
                let state = self.slots.get(&slot).expect("checked slot");
                let no_arg_output = existing_len == 0 && !arguments_done;
                if no_arg_output {
                    arguments.trim().is_empty()
                        || serde_json::from_str::<Value>(arguments).is_ok_and(|value| {
                            value.as_object().is_some_and(serde_json::Map::is_empty)
                        })
                } else {
                    arguments == state.arguments_buffer
                }
            };
            if !agrees {
                return self.fail(
                    "malformed_tool_arguments",
                    "completed tool arguments contradict emitted arguments",
                );
            }
            return Vec::new();
        }
        if arguments.trim().is_empty() && existing_len == 0 {
            if let Some(state) = self.slots.get_mut(&slot) {
                state.arguments_done = true;
                if close_item {
                    state.closed = true;
                }
            }
            return vec![IrStreamEvent::ToolCallDone {
                slot,
                final_arguments: Some(arguments.to_owned()),
                close_item,
            }];
        }
        let suffix_len = {
            let state = self.slots.get(&slot).expect("checked slot");
            let Some(suffix) = arguments.strip_prefix(state.arguments_buffer.as_str()) else {
                return self.fail(
                    "malformed_tool_arguments",
                    "completed tool arguments contradict emitted arguments",
                );
            };
            suffix.len()
        };
        if let Err(msg) = self.charge_arguments_bytes(suffix_len) {
            return self.fail("malformed_tool_arguments", msg);
        }
        if let Some(state) = self.slots.get_mut(&slot) {
            let suffix = &arguments[state.arguments_buffer.len()..];
            state.arguments_buffer.push_str(suffix);
            state.arguments_done = true;
            if close_item {
                state.closed = true;
            }
        }
        vec![IrStreamEvent::ToolCallDone {
            slot,
            final_arguments: Some(arguments.to_owned()),
            close_item,
        }]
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
