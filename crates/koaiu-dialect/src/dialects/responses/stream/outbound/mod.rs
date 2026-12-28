//! [`crate::ir::stream::IrStreamEvent`] → OpenAI Responses SSE outbound encoder.

mod finalize;

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::{
    DialectError, Result,
    ir::{
        IrCallSignature, IrReasoningReplay, IrUsage, RestoredResponsesTool, ReturnContext,
        restored_tool_output_item,
        stream::{IrStreamEvent, OutboundSseFrame},
    },
    sse::{SseEvent, serialize_sse_payload_into},
    translate::MAX_SSE_EVENT_BYTES,
};

use super::MAX_RECOVERED_PARTS;
use finalize::apply_replay_to_responses_item;
#[derive(Debug)]
enum OpenResponsesSlot {
    Message {
        output_index: u64,
        item_id: String,
        text_part_open: bool,
        text_part_index: u64,
        text: String,
        annotations: Vec<Value>,
        logprobs: Option<Vec<Value>>,
        refusal_part_open: bool,
        refusal_part_index: u64,
        refusal: String,
    },
    Reasoning {
        output_index: u64,
        item_id: String,
        part_added: bool,
        summary: String,
        replay: Option<IrReasoningReplay>,
    },
    ToolCall {
        output_index: u64,
        item_id: String,
        call_id: String,
        name: String,
        restored: RestoredResponsesTool,
        thought_signature: Option<String>,
        arguments: String,
        deltas_emitted: bool,
    },
}

impl OpenResponsesSlot {
    fn output_index(&self) -> u64 {
        match self {
            Self::Message { output_index, .. }
            | Self::Reasoning { output_index, .. }
            | Self::ToolCall { output_index, .. } => *output_index,
        }
    }
}

#[derive(Debug)]
pub(crate) struct ResponsesStreamOut {
    return_context: ReturnContext,
    created_at: u64,
    seq: u64,
    created_sent: bool,
    terminal_sent: bool,
    response_id: String,
    model: String,
    service_tier: Option<String>,
    usage: Option<IrUsage>,
    next_output_index: u64,
    open_slots: HashMap<usize, OpenResponsesSlot>,
    /// Completed items keyed by `(output_index, slot, item)` so terminal
    /// `response.output` is sorted in `output_index` order and late Gemini
    /// grounding annotations can back-patch the closed text slot.
    completed_items: Vec<(u64, usize, Value)>,
    accumulated_bytes: usize,
}

#[derive(serde::Serialize)]
struct ResponsesOutputTextDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    item_id: &'a str,
    output_index: u64,
    content_index: u64,
    delta: &'a str,
    logprobs: &'a [Value],
    sequence_number: u64,
}

#[derive(serde::Serialize)]
struct ResponsesRefusalDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    item_id: &'a str,
    output_index: u64,
    content_index: u64,
    delta: &'a str,
    sequence_number: u64,
}

#[derive(serde::Serialize)]
struct ResponsesReasoningSummaryDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    item_id: &'a str,
    output_index: u64,
    summary_index: u64,
    delta: &'a str,
    sequence_number: u64,
}

#[derive(serde::Serialize)]
struct ResponsesFunctionCallArgsDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    item_id: &'a str,
    output_index: u64,
    delta: &'a str,
    sequence_number: u64,
}

fn text_delta_bytes(text: &str, logprobs: Option<&[Value]>) -> usize {
    let logprob_bytes = logprobs.map_or(0, |entries| {
        entries
            .iter()
            .map(|entry| crate::json_serialized_len(entry).unwrap_or(0))
            .sum()
    });
    text.len().saturating_add(logprob_bytes)
}

impl ResponsesStreamOut {
    #[must_use]
    pub(crate) fn new(return_context: ReturnContext, created_at: u64) -> Self {
        Self {
            return_context,
            created_at,
            seq: 0,
            created_sent: false,
            terminal_sent: false,
            response_id: String::new(),
            model: String::new(),
            service_tier: None,
            usage: None,
            next_output_index: 0,
            open_slots: HashMap::new(),
            completed_items: Vec::new(),
            accumulated_bytes: 0,
        }
    }

    fn charge_bytes(&mut self, len: usize) -> Result<()> {
        let next = self.accumulated_bytes.saturating_add(len);
        if next > MAX_SSE_EVENT_BYTES {
            return Err(DialectError::UnexpectedShape(
                "responses stream accumulated output exceeded size limit",
            ));
        }
        self.accumulated_bytes = next;
        Ok(())
    }

    fn check_slot_cap(&self, slot: usize) -> Result<()> {
        if !self.open_slots.contains_key(&slot)
            && self
                .open_slots
                .len()
                .saturating_add(self.completed_items.len())
                >= MAX_RECOVERED_PARTS
        {
            return Err(DialectError::UnexpectedShape(
                "responses stream exceeded output item limit",
            ));
        }
        Ok(())
    }

    fn write_text_delta_into(
        &mut self,
        slot: usize,
        text: &str,
        logprobs: Option<&[Value]>,
        out: &mut Vec<u8>,
    ) {
        for frame in self.open_text_slot(slot, false) {
            frame.write_to(out);
        }
        let added = {
            let Some(OpenResponsesSlot::Message {
                output_index,
                item_id,
                text_part_open,
                text_part_index,
                text: stored_text,
                logprobs: stored_logprobs,
                refusal_part_open,
                ..
            }) = self.open_slots.get_mut(&slot)
            else {
                return;
            };
            let need_part_added = !*text_part_open;
            if need_part_added {
                *text_part_open = true;
                *text_part_index = u64::from(*refusal_part_open);
            }
            stored_text.push_str(text);
            if let Some(entries) = logprobs {
                stored_logprobs
                    .get_or_insert_with(Vec::new)
                    .extend(entries.iter().cloned());
            }
            need_part_added.then(|| (*output_index, item_id.clone(), *text_part_index))
        };
        if let Some((output_index, item_id, content_index)) = added {
            self.event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": content_index,
                    "part": { "type": "output_text", "text": "", "annotations": [] },
                }),
            )
            .write_to(out);
        }
        let seq = &mut self.seq;
        let Some(OpenResponsesSlot::Message {
            output_index,
            item_id,
            text_part_index,
            ..
        }) = self.open_slots.get(&slot)
        else {
            return;
        };
        let sequence_number = *seq;
        *seq = seq.saturating_add(1);
        serialize_sse_payload_into(
            Some("response.output_text.delta"),
            &ResponsesOutputTextDelta {
                kind: "response.output_text.delta",
                item_id,
                output_index: *output_index,
                content_index: *text_part_index,
                delta: text,
                logprobs: logprobs.unwrap_or(&[]),
                sequence_number,
            },
            out,
        );
    }

    pub(crate) fn push_into(&mut self, event: IrStreamEvent, out: &mut Vec<u8>) -> Result<()> {
        if self.terminal_sent {
            return Ok(());
        }
        match event {
            IrStreamEvent::TextDelta {
                slot,
                text,
                logprobs,
                ..
            } => {
                self.check_slot_cap(slot)?;
                self.charge_bytes(text_delta_bytes(&text, logprobs.as_deref()))?;
                self.write_text_delta_into(slot, &text, logprobs.as_deref(), out);
                Ok(())
            }
            IrStreamEvent::WebSearch {
                slot,
                query: None,
                hits,
                rendered_text,
                ..
            } if hits.is_empty() => {
                let Some(text) = rendered_text else {
                    return Ok(());
                };
                self.check_slot_cap(slot)?;
                self.charge_bytes(text.len())?;
                for frame in self.open_text_slot(slot, true) {
                    frame.write_to(out);
                }
                self.write_text_delta_into(slot, &text, None, out);
                for frame in self.on_text_done(slot, Some(text), true) {
                    frame.write_to(out);
                }
                Ok(())
            }
            IrStreamEvent::RefusalDelta { slot, text, .. } => {
                self.check_slot_cap(slot)?;
                self.charge_bytes(text.len())?;
                for frame in self.open_text_slot(slot, false) {
                    frame.write_to(out);
                }
                let added = {
                    let Some(OpenResponsesSlot::Message {
                        output_index,
                        item_id,
                        text_part_open,
                        refusal_part_open,
                        refusal_part_index,
                        refusal,
                        ..
                    }) = self.open_slots.get_mut(&slot)
                    else {
                        return Ok(());
                    };
                    let need_part_added = !*refusal_part_open;
                    if need_part_added {
                        *refusal_part_open = true;
                        *refusal_part_index = u64::from(*text_part_open);
                    }
                    refusal.push_str(&text);
                    need_part_added.then(|| (*output_index, item_id.clone(), *refusal_part_index))
                };
                if let Some((output_index, item_id, content_index)) = added {
                    self.event(
                        "response.content_part.added",
                        json!({
                            "type": "response.content_part.added",
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": content_index,
                            "part": { "type": "refusal", "refusal": "" },
                        }),
                    )
                    .write_to(out);
                }
                let seq = &mut self.seq;
                let Some(OpenResponsesSlot::Message {
                    output_index,
                    item_id,
                    refusal_part_index,
                    ..
                }) = self.open_slots.get(&slot)
                else {
                    return Ok(());
                };
                let sequence_number = *seq;
                *seq = seq.saturating_add(1);
                serialize_sse_payload_into(
                    Some("response.refusal.delta"),
                    &ResponsesRefusalDelta {
                        kind: "response.refusal.delta",
                        item_id,
                        output_index: *output_index,
                        content_index: *refusal_part_index,
                        delta: &text,
                        sequence_number,
                    },
                    out,
                );
                Ok(())
            }
            IrStreamEvent::ReasoningDelta { slot, text } => {
                self.check_slot_cap(slot)?;
                self.charge_bytes(text.len())?;
                for frame in self.open_reasoning_slot(slot, None, true) {
                    frame.write_to(out);
                }
                let added = {
                    let Some(OpenResponsesSlot::Reasoning {
                        output_index,
                        item_id,
                        part_added,
                        summary,
                        ..
                    }) = self.open_slots.get_mut(&slot)
                    else {
                        return Ok(());
                    };
                    let need_part = !*part_added;
                    *part_added = true;
                    summary.push_str(&text);
                    need_part.then(|| (*output_index, item_id.clone()))
                };
                if let Some((output_index, item_id)) = added {
                    self.event(
                        "response.reasoning_summary_part.added",
                        json!({
                            "type": "response.reasoning_summary_part.added",
                            "item_id": item_id,
                            "output_index": output_index,
                            "summary_index": 0,
                            "part": { "type": "summary_text", "text": "" },
                        }),
                    )
                    .write_to(out);
                }
                let seq = &mut self.seq;
                let Some(OpenResponsesSlot::Reasoning {
                    output_index,
                    item_id,
                    ..
                }) = self.open_slots.get(&slot)
                else {
                    return Ok(());
                };
                let sequence_number = *seq;
                *seq = seq.saturating_add(1);
                serialize_sse_payload_into(
                    Some("response.reasoning_summary_text.delta"),
                    &ResponsesReasoningSummaryDelta {
                        kind: "response.reasoning_summary_text.delta",
                        item_id,
                        output_index: *output_index,
                        summary_index: 0,
                        delta: &text,
                        sequence_number,
                    },
                    out,
                );
                Ok(())
            }
            IrStreamEvent::ToolCallArgsDelta { slot, delta } => {
                self.charge_bytes(delta.len())?;
                let seq = &mut self.seq;
                let Some(OpenResponsesSlot::ToolCall {
                    output_index,
                    item_id,
                    restored,
                    arguments,
                    deltas_emitted,
                    ..
                }) = self.open_slots.get_mut(&slot)
                else {
                    return Ok(());
                };
                arguments.push_str(&delta);
                if matches!(
                    restored,
                    RestoredResponsesTool::Custom { .. } | RestoredResponsesTool::ToolSearch
                ) {
                    return Ok(());
                }
                *deltas_emitted = true;
                let sequence_number = *seq;
                *seq = seq.saturating_add(1);
                serialize_sse_payload_into(
                    Some("response.function_call_arguments.delta"),
                    &ResponsesFunctionCallArgsDelta {
                        kind: "response.function_call_arguments.delta",
                        item_id,
                        output_index: *output_index,
                        delta: &delta,
                        sequence_number,
                    },
                    out,
                );
                Ok(())
            }
            other => {
                for frame in self.push_cold(other)? {
                    frame.write_to(out);
                }
                Ok(())
            }
        }
    }

    fn push_cold(&mut self, event: IrStreamEvent) -> Result<Vec<OutboundSseFrame>> {
        if self.terminal_sent {
            return Ok(Vec::new());
        }
        Ok(match event {
            IrStreamEvent::Start {
                id,
                model,
                created_at,
                service_tier,
            } => {
                if !id.is_empty() {
                    self.response_id = id;
                }
                if !model.is_empty() {
                    self.model = model;
                }
                if !self.created_sent
                    && let Some(ts) = created_at
                {
                    self.created_at = ts;
                }
                if service_tier.is_some() {
                    self.service_tier = service_tier;
                }
                self.ensure_created()
            }
            IrStreamEvent::TextStart { slot } => {
                self.check_slot_cap(slot)?;
                self.open_text_slot(slot, true)
            }
            IrStreamEvent::TextDelta { .. }
            | IrStreamEvent::RefusalDelta { .. }
            | IrStreamEvent::ReasoningDelta { .. }
            | IrStreamEvent::ToolCallArgsDelta { .. } => {
                unreachable!("hot deltas are written directly in push_into")
            }
            IrStreamEvent::TextAnnotation {
                slot,
                annotation,
                live_event,
                ..
            } => {
                let closed_slot = self.completed_items.iter().any(|(_, s, _)| *s == slot);
                if !closed_slot {
                    self.check_slot_cap(slot)?;
                }
                let annotation_bytes = crate::json_serialized_len(&annotation.raw).unwrap_or(0);
                self.charge_bytes(annotation_bytes)?;
                self.on_text_annotation(slot, annotation.raw, live_event)
            }
            IrStreamEvent::TextDone {
                slot,
                final_text,
                close_item,
                ..
            } => {
                if let Some(text) = &final_text
                    && let Some(OpenResponsesSlot::Message { text: existing, .. }) =
                        self.open_slots.get(&slot)
                    && existing.is_empty()
                {
                    self.charge_bytes(text.len())?;
                }
                self.on_text_done(slot, final_text, close_item)
            }
            IrStreamEvent::ReasoningStart { slot, replay } => {
                self.check_slot_cap(slot)?;
                self.open_reasoning_slot(slot, replay, true)
            }
            IrStreamEvent::ReasoningReplay { slot, replay } => {
                self.on_reasoning_replay(slot, replay)
            }
            IrStreamEvent::ReasoningDone {
                slot,
                final_text,
                replay,
                close_item,
            } => {
                if let Some(text) = &final_text
                    && let Some(OpenResponsesSlot::Reasoning { summary, .. }) =
                        self.open_slots.get(&slot)
                    && summary.is_empty()
                {
                    self.charge_bytes(text.len())?;
                }
                self.on_reasoning_done(slot, final_text, replay, close_item)
            }
            IrStreamEvent::ToolCallStart {
                slot,
                call_id,
                name,
                thought_signature,
            } => {
                self.check_slot_cap(slot)?;
                self.on_tool_start(slot, call_id, name, thought_signature)
            }
            IrStreamEvent::ToolCallIncomplete { slot } => self.close_slot_with_status(slot, true),
            IrStreamEvent::ToolCallDone {
                slot,
                final_arguments,
                close_item,
            } => {
                if let Some(args) = &final_arguments
                    && let Some(OpenResponsesSlot::ToolCall { arguments, .. }) =
                        self.open_slots.get(&slot)
                {
                    self.charge_bytes(args.len().saturating_sub(arguments.len()))?;
                }
                self.on_tool_done(slot, final_arguments, close_item)
            }
            IrStreamEvent::WebSearch {
                slot,
                id,
                query,
                hits,
                rendered_text: _,
            } => {
                if query.is_some() || !hits.is_empty() {
                    self.check_slot_cap(slot)?;
                    let mut out = self.ensure_created();
                    let output_index = self.alloc_output_index();
                    let ws_id = id.unwrap_or_else(|| format!("ws_{output_index}"));
                    let query_str = query.unwrap_or_default();
                    let queries: Vec<&str> = query_str
                        .split("; ")
                        .map(str::trim)
                        .filter(|q| !q.is_empty())
                        .collect();
                    let sources: Vec<Value> = hits
                        .into_iter()
                        .map(|hit| json!({ "type": "url", "url": hit.url }))
                        .collect();
                    let added_item = json!({
                        "type": "web_search_call",
                        "id": ws_id,
                        "status": "in_progress",
                    });
                    let done_item = json!({
                        "type": "web_search_call",
                        "id": ws_id,
                        "status": "completed",
                        "action": {
                            "type": "search",
                            "query": query_str,
                            "queries": queries,
                            "sources": sources,
                        },
                    });
                    self.charge_bytes(crate::json_serialized_len(&done_item).unwrap_or(0))?;
                    out.push(self.event(
                        "response.output_item.added",
                        json!({
                            "type": "response.output_item.added",
                            "output_index": output_index,
                            "item": added_item,
                        }),
                    ));
                    out.push(self.event(
                        "response.output_item.done",
                        json!({
                            "type": "response.output_item.done",
                            "output_index": output_index,
                            "item": done_item,
                        }),
                    ));
                    self.completed_items.push((output_index, slot, done_item));
                    out
                } else {
                    unreachable!("rendered_text WebSearch fallback is handled in push_into")
                }
            }
            IrStreamEvent::Ping => Vec::new(),
            IrStreamEvent::ServiceTier(tier) => {
                self.service_tier = Some(tier);
                Vec::new()
            }
            IrStreamEvent::Usage(usage) => {
                self.usage = Some(usage);
                Vec::new()
            }
            IrStreamEvent::Finish { reason } => self.on_finish(reason),
            IrStreamEvent::Failed {
                code,
                message,
                raw_error,
                ..
            } => self.on_failed(code, message, raw_error),
        })
    }

    fn next_seq(&mut self) -> u64 {
        let seq = self.seq;
        self.seq = self.seq.saturating_add(1);
        seq
    }

    fn alloc_output_index(&mut self) -> u64 {
        let idx = self.next_output_index;
        self.next_output_index = self.next_output_index.saturating_add(1);
        idx
    }

    fn event(&mut self, name: &str, mut data: Value) -> OutboundSseFrame {
        if let Some(obj) = data.as_object_mut() {
            obj.insert("sequence_number".to_owned(), Value::from(self.next_seq()));
        }
        OutboundSseFrame::Event(SseEvent::new(name, data))
    }

    fn response_id(&self) -> &str {
        if self.response_id.is_empty() {
            "resp_stream"
        } else {
            &self.response_id
        }
    }

    fn response_envelope(&self, status: &str) -> Value {
        json!({
            "id": self.response_id(),
            "object": "response",
            "model": self.model,
            "status": status,
            "created_at": self.created_at,
            "output": [],
        })
    }

    fn ensure_created(&mut self) -> Vec<OutboundSseFrame> {
        if self.created_sent {
            return Vec::new();
        }
        self.created_sent = true;
        let envelope = self.response_envelope("in_progress");
        vec![
            self.event(
                "response.created",
                json!({
                    "type": "response.created",
                    "response": envelope.clone(),
                }),
            ),
            self.event(
                "response.in_progress",
                json!({
                    "type": "response.in_progress",
                    "response": envelope,
                }),
            ),
        ]
    }

    fn open_text_slot(&mut self, slot: usize, open_text_part: bool) -> Vec<OutboundSseFrame> {
        if self.open_slots.contains_key(&slot) {
            return Vec::new();
        }
        let mut out = self.ensure_created();
        let output_index = self.alloc_output_index();
        let item_id = format!("msg_{output_index}");
        self.open_slots.insert(
            slot,
            OpenResponsesSlot::Message {
                output_index,
                item_id: item_id.clone(),
                text_part_open: open_text_part,
                text_part_index: 0,
                text: String::new(),
                annotations: Vec::new(),
                logprobs: None,
                refusal_part_open: false,
                refusal_part_index: 0,
                refusal: String::new(),
            },
        );
        out.push(self.event(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": {
                    "type": "message",
                    "id": item_id,
                    "role": "assistant",
                    "content": [],
                    "status": "in_progress",
                },
            }),
        ));
        if open_text_part {
            out.push(self.event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": "",
                        "annotations": [],
                    },
                }),
            ));
        }
        out
    }

    fn on_text_annotation(
        &mut self,
        slot: usize,
        annotation: Value,
        live_event: bool,
    ) -> Vec<OutboundSseFrame> {
        // Late annotation arriving after the text slot already closed (e.g.
        // trailing Gemini `groundingMetadata` chunk): back-patch the completed item.
        if !self.open_slots.contains_key(&slot) && !live_event {
            if let Some((_, _, item)) =
                self.completed_items
                    .iter_mut()
                    .rev()
                    .find(|(_, item_slot, item)| {
                        *item_slot == slot
                            && item.get("type").and_then(Value::as_str) == Some("message")
                    })
                && let Some(parts) = item.get_mut("content").and_then(Value::as_array_mut)
            {
                for part in parts {
                    if part.get("type").and_then(Value::as_str) == Some("output_text")
                        && let Some(arr) = part.as_object_mut().and_then(|obj| {
                            obj.entry("annotations".to_owned())
                                .or_insert_with(|| json!([]))
                                .as_array_mut()
                        })
                    {
                        arr.push(annotation);
                        break;
                    }
                }
            }
            return Vec::new();
        }

        let mut out = if live_event {
            self.open_text_slot(slot, false)
        } else {
            Vec::new()
        };
        let (output_index, item_id, content_index, annotation_index, need_part_added) = {
            let Some(OpenResponsesSlot::Message {
                output_index,
                item_id,
                text_part_open,
                text_part_index,
                annotations,
                refusal_part_open,
                ..
            }) = self.open_slots.get_mut(&slot)
            else {
                return out;
            };
            let need_part_added = live_event && !*text_part_open;
            if need_part_added {
                *text_part_open = true;
                *text_part_index = u64::from(*refusal_part_open);
            }
            let idx = annotations.len();
            annotations.push(annotation.clone());
            (
                *output_index,
                item_id.clone(),
                *text_part_index,
                idx,
                need_part_added,
            )
        };
        if need_part_added {
            out.push(self.event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": content_index,
                    "part": { "type": "output_text", "text": "", "annotations": [] },
                }),
            ));
        }
        if live_event {
            out.push(self.event(
                "response.output_text.annotation.added",
                json!({
                    "type": "response.output_text.annotation.added",
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": content_index,
                    "annotation_index": annotation_index,
                    "annotation": annotation,
                }),
            ));
        }
        out
    }

    fn on_text_done(
        &mut self,
        slot: usize,
        final_text: Option<String>,
        close_item: bool,
    ) -> Vec<OutboundSseFrame> {
        if let Some(final_text) = final_text
            && let Some(OpenResponsesSlot::Message { text, .. }) = self.open_slots.get_mut(&slot)
            && text.is_empty()
            && !final_text.is_empty()
        {
            *text = final_text;
        }
        if !close_item {
            return Vec::new();
        }
        self.close_slot(slot)
    }

    fn open_reasoning_slot(
        &mut self,
        slot: usize,
        replay: Option<IrReasoningReplay>,
        emit_part_added: bool,
    ) -> Vec<OutboundSseFrame> {
        if self.open_slots.contains_key(&slot) {
            return Vec::new();
        }
        let mut out = self.ensure_created();
        let output_index = self.alloc_output_index();
        let item_id = format!("rs_{output_index}");
        let mut added_item = json!({
            "type": "reasoning",
            "id": item_id,
            "summary": [],
        });
        if let Some(replay_ref) = &replay {
            apply_replay_to_responses_item(&mut added_item, replay_ref);
        }
        self.open_slots.insert(
            slot,
            OpenResponsesSlot::Reasoning {
                output_index,
                item_id: item_id.clone(),
                part_added: emit_part_added,
                summary: String::new(),
                replay,
            },
        );
        out.push(self.event(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": added_item,
            }),
        ));
        if emit_part_added {
            out.push(self.event(
                "response.reasoning_summary_part.added",
                json!({
                    "type": "response.reasoning_summary_part.added",
                    "item_id": item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "part": { "type": "summary_text", "text": "" },
                }),
            ));
        }
        out
    }

    fn on_reasoning_replay(
        &mut self,
        slot: usize,
        replay: IrReasoningReplay,
    ) -> Vec<OutboundSseFrame> {
        if let Some(OpenResponsesSlot::Reasoning { replay: stored, .. }) =
            self.open_slots.get_mut(&slot)
        {
            *stored = Some(replay);
            return Vec::new();
        }
        // Standalone opaque replay (e.g. Chat `reasoning_details` flushed at stream finish).
        let mut out = self.ensure_created();
        let output_index = self.alloc_output_index();
        let item_id = format!("rs_details_{output_index}");
        let mut item = json!({
            "type": "reasoning",
            "id": item_id,
            "summary": [],
        });
        apply_replay_to_responses_item(&mut item, &replay);
        self.completed_items
            .push((output_index, slot, item.clone()));
        out.push(self.event(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": item.clone(),
            }),
        ));
        out.push(self.event(
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": item,
            }),
        ));
        out
    }

    fn on_reasoning_done(
        &mut self,
        slot: usize,
        final_text: Option<String>,
        replay: Option<IrReasoningReplay>,
        close_item: bool,
    ) -> Vec<OutboundSseFrame> {
        if let Some(OpenResponsesSlot::Reasoning {
            summary,
            replay: stored_replay,
            ..
        }) = self.open_slots.get_mut(&slot)
        {
            if let Some(text) = final_text
                && summary.is_empty()
                && !text.is_empty()
            {
                *summary = text;
            }
            if replay.is_some() {
                *stored_replay = replay;
            }
        } else if let Some(replay) = replay {
            return self.on_reasoning_replay(slot, replay);
        }
        if !close_item {
            return Vec::new();
        }
        self.close_slot(slot)
    }

    fn on_tool_start(
        &mut self,
        slot: usize,
        call_id: String,
        name: String,
        thought_signature: Option<IrCallSignature>,
    ) -> Vec<OutboundSseFrame> {
        let mut out = self.ensure_created();
        let output_index = self.alloc_output_index();
        let restored = self
            .return_context
            .restored_tool(&name)
            .cloned()
            .unwrap_or_else(|| RestoredResponsesTool::Function {
                name: name.clone(),
                namespace: None,
            });
        let encoded_sig = match thought_signature {
            Some(IrCallSignature::Gemini(sig)) if !sig.is_empty() => {
                Some(crate::reasoning::encode_gemini_signature(&sig))
            }
            _ => None,
        };
        let mut added = restored_tool_output_item(
            &self.return_context,
            &name,
            format!("fc_{output_index}"),
            &call_id,
            String::new(),
            "in_progress",
        );
        let item_id = added
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if let Some(sig) = &encoded_sig {
            added["thought_signature"] = json!(sig);
        }
        self.open_slots.insert(
            slot,
            OpenResponsesSlot::ToolCall {
                output_index,
                item_id,
                call_id,
                name,
                restored,
                thought_signature: encoded_sig,
                arguments: String::new(),
                deltas_emitted: false,
            },
        );
        out.push(self.event(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": added,
            }),
        ));
        out
    }

    fn on_tool_done(
        &mut self,
        slot: usize,
        final_arguments: Option<String>,
        close_item: bool,
    ) -> Vec<OutboundSseFrame> {
        if let Some(args) = final_arguments
            && let Some(OpenResponsesSlot::ToolCall { arguments, .. }) =
                self.open_slots.get_mut(&slot)
        {
            *arguments = args;
        }
        if !close_item {
            return Vec::new();
        }
        self.close_slot(slot)
    }
}
