//! [`crate::ir::stream::IrStreamEvent`] → Anthropic Messages SSE encoder.

use std::collections::{HashMap, HashSet};

use serde_json::{Value, json};

use crate::{
    DialectError, Result,
    dialects::anthropic::{
        self,
        codec::{annotation_to_anthropic_citation, annotation_to_source_link, search_result_block},
    },
    ir::{
        IrCallSignature, IrReasoningReplay, IrStopReason, IrUsage,
        stream::{IrStreamEvent, OutboundSseFrame},
    },
    sse::{SseEvent, serialize_sse_payload_into},
    tools::arguments::{
        MAX_BUFFERED_READ_ARGUMENT_BYTES, NOT_AN_OBJECT, is_object, is_unfinished,
        sanitize_buffered_read_arguments,
    },
    translate::MAX_SSE_EVENT_BYTES,
};

const MAX_SOURCE_LINK_BYTES: usize = 4 * 1024 * 1024;
const MAX_CITABLE_BYTES: usize = 1024 * 1024;
const ARGUMENTS_TOO_LARGE: DialectError =
    DialectError::UnexpectedShape("tool arguments exceeded stream byte limit");
const ARGUMENTS_CONTRADICT: DialectError =
    DialectError::UnexpectedShape("completed tool arguments contradict emitted arguments");

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutBlockKind {
    Text,
    Reasoning,
    ToolUse,
}

#[derive(Debug)]
struct OpenOutBlock {
    index: u64,
    kind: OutBlockKind,
    closed: bool,
    arguments_done: bool,
    tool_name: String,
    argument_buffer: String,
    argument_buffer_overflowed: bool,
    reasoning_signature: Option<String>,
    has_inline_details: bool,
}

#[derive(Debug, Default)]
pub(crate) struct AnthropicStreamOut {
    pub(crate) matched_stop: Option<String>,
    message_started: bool,
    terminal_emitted: bool,
    response_id: String,
    model: String,
    next_index: u64,
    blocks: HashMap<usize, OpenOutBlock>,
    delivered_source_links: HashMap<(usize, usize), Vec<String>>,
    delivered_source_bytes: usize,
    search_calls: HashSet<String>,
    search_seq: u64,
    had_structured_search: bool,
    /// Text of the messages that started after a search, for `cited_text`.
    citable_text: HashMap<usize, String>,
    citable_bytes: usize,
    usage: IrUsage,
}

#[derive(serde::Serialize)]
struct ContentBlockDeltaEvent<D> {
    #[serde(rename = "type")]
    kind: &'static str,
    index: u64,
    delta: D,
}

#[derive(serde::Serialize)]
struct TextDeltaPayload<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

#[derive(serde::Serialize)]
struct ThinkingDeltaPayload<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    thinking: &'a str,
}

#[derive(serde::Serialize)]
struct InputJsonDeltaPayload<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    partial_json: &'a str,
}

impl AnthropicStreamOut {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Write the event's frames. An error is a failure of this encoder. A
    /// failure that the provider reported becomes an `error` event instead.
    pub(crate) fn push_into(&mut self, event: IrStreamEvent, out: &mut Vec<u8>) -> Result<()> {
        if self.terminal_emitted {
            return Ok(());
        }
        match event {
            IrStreamEvent::TextDelta { slot, text, .. } => {
                self.write_text(slot, &text, out);
                self.record_citable_text(slot, &text);
            }
            IrStreamEvent::RefusalDelta { slot, text } => self.write_text(slot, &text, out),
            IrStreamEvent::ReasoningDelta { slot, text } => {
                if text.is_empty() {
                    return Ok(());
                }
                for frame in self.open_reasoning_block(slot, None) {
                    frame.write_to(out);
                }
                let Some(open) = self.blocks.get(&slot) else {
                    return Ok(());
                };
                if open.closed {
                    return Ok(());
                }
                serialize_sse_payload_into(
                    Some("content_block_delta"),
                    &ContentBlockDeltaEvent {
                        kind: "content_block_delta",
                        index: open.index,
                        delta: ThinkingDeltaPayload {
                            kind: "thinking_delta",
                            thinking: &text,
                        },
                    },
                    out,
                );
            }
            IrStreamEvent::ToolCallArgsDelta { slot, delta } => {
                if delta.is_empty() {
                    return Ok(());
                }
                let read_buffered = {
                    let Some(open) = self.blocks.get(&slot) else {
                        return Ok(());
                    };
                    if open.kind != OutBlockKind::ToolUse || open.closed || open.arguments_done {
                        return Ok(());
                    }
                    open.tool_name == "Read" && !open.argument_buffer_overflowed
                };
                if read_buffered {
                    for frame in self.on_tool_delta(slot, &delta)? {
                        frame.write_to(out);
                    }
                    return Ok(());
                }
                let Some(open) = self.blocks.get_mut(&slot) else {
                    return Ok(());
                };
                if open.argument_buffer.len().saturating_add(delta.len()) > MAX_SSE_EVENT_BYTES {
                    return Err(ARGUMENTS_TOO_LARGE);
                }
                open.argument_buffer.push_str(&delta);
                let index = open.index;
                serialize_sse_payload_into(
                    Some("content_block_delta"),
                    &ContentBlockDeltaEvent {
                        kind: "content_block_delta",
                        index,
                        delta: InputJsonDeltaPayload {
                            kind: "input_json_delta",
                            partial_json: &delta,
                        },
                    },
                    out,
                );
            }
            other => {
                for frame in self.push_cold(other)? {
                    frame.write_to(out);
                }
            }
        }
        Ok(())
    }

    fn write_text(&mut self, slot: usize, text: &str, out: &mut Vec<u8>) {
        if text.is_empty() {
            return;
        }
        for frame in self.open_text_block(slot) {
            frame.write_to(out);
        }
        let Some(open) = self.blocks.get(&slot) else {
            return;
        };
        serialize_sse_payload_into(
            Some("content_block_delta"),
            &ContentBlockDeltaEvent {
                kind: "content_block_delta",
                index: open.index,
                delta: TextDeltaPayload {
                    kind: "text_delta",
                    text,
                },
            },
            out,
        );
    }

    /// Keep text that a citation can quote, in messages after a search.
    fn record_citable_text(&mut self, slot: usize, text: &str) {
        let Some(kept) = self.citable_text.get_mut(&slot) else {
            return;
        };
        if self.citable_bytes.saturating_add(text.len()) > MAX_CITABLE_BYTES {
            // Citations of this message have no quotes from here on.
            self.citable_bytes -= kept.len();
            self.citable_text.remove(&slot);
            return;
        }
        self.citable_bytes += text.len();
        kept.push_str(text);
    }

    fn push_cold(&mut self, event: IrStreamEvent) -> Result<Vec<OutboundSseFrame>> {
        if self.terminal_emitted {
            return Ok(Vec::new());
        }
        Ok(match event {
            IrStreamEvent::Start { id, model, .. } => {
                if !id.is_empty() {
                    self.response_id = id;
                }
                if !model.is_empty() {
                    self.model = model;
                }
                self.ensure_started()
            }
            IrStreamEvent::Usage(usage) => {
                self.merge_usage(usage);
                Vec::new()
            }
            IrStreamEvent::TextStart { slot } => self.open_text_block(slot),
            IrStreamEvent::TextDelta { .. }
            | IrStreamEvent::RefusalDelta { .. }
            | IrStreamEvent::ReasoningDelta { .. }
            | IrStreamEvent::ToolCallArgsDelta { .. } => {
                unreachable!("hot deltas are written directly in push_into")
            }
            IrStreamEvent::TextAnnotation {
                slot,
                content_index,
                annotation,
                ..
            } => self.emit_source_link(slot, content_index, &annotation.raw)?,
            IrStreamEvent::TextDone {
                slot, close_item, ..
            } => {
                if close_item {
                    self.close_block(slot)
                } else {
                    Vec::new()
                }
            }
            IrStreamEvent::ReasoningStart { slot, replay } => {
                self.open_reasoning_block(slot, replay)
            }
            IrStreamEvent::ReasoningReplay { slot, replay } => {
                self.on_reasoning_replay(slot, replay)
            }
            IrStreamEvent::ReasoningDone {
                slot,
                replay,
                close_item,
                ..
            } => {
                let mut out = Vec::new();
                if let Some(replay) = replay {
                    if !self.blocks.contains_key(&slot) {
                        out.extend(self.open_reasoning_block(slot, None));
                    }
                    self.attach_replay(slot, replay);
                }
                if close_item {
                    out.extend(self.close_block(slot));
                }
                out
            }
            IrStreamEvent::ToolCallStart {
                slot,
                call_id,
                name,
                thought_signature,
            } => self.open_tool_block(slot, call_id, name, thought_signature),
            IrStreamEvent::ToolCallIncomplete { slot } => {
                let mut out = Vec::new();
                // Whole arguments, or `{}` for none, would look like a finished call.
                if self.blocks.get(&slot).is_some_and(|open| {
                    !open.argument_buffer.is_empty() && is_unfinished(&open.argument_buffer)
                }) {
                    out.extend(self.finalize_read_arguments(slot, None)?);
                }
                let mut end = self.close_block(slot);
                // Without this the arguments can pass for complete ones.
                if let Some(OutboundSseFrame::Event(stop)) = end.last_mut() {
                    stop.data["incomplete"] = true.into();
                }
                out.extend(end);
                // It is no reason for a client to run tools.
                self.blocks.remove(&slot);
                out
            }
            IrStreamEvent::ToolCallDone {
                slot,
                final_arguments,
                close_item,
            } => self.on_tool_done(slot, final_arguments.as_deref(), close_item)?,
            IrStreamEvent::WebSearch {
                slot,
                id,
                query,
                hits,
                failed,
                rendered_text,
            } => {
                if query.is_some() || !hits.is_empty() {
                    let count_key = id
                        .clone()
                        .unwrap_or_else(|| format!("ws_anon_{}", self.search_seq));
                    self.search_calls.insert(count_key);
                    self.had_structured_search = true;
                    let mut out = self.ensure_started();
                    out.extend(self.close_text_blocks());
                    let tool_use_id = format!("srvtoolu_{}", self.search_seq);
                    self.search_seq += 1;
                    let query_json = json!({ "query": query.unwrap_or_default() }).to_string();

                    let call_index = self.next_index;
                    self.next_index += 1;
                    out.push(OutboundSseFrame::Event(SseEvent::new(
                        "content_block_start",
                        json!({
                            "type": "content_block_start",
                            "index": call_index,
                            "content_block": {
                                "type": "server_tool_use",
                                "id": tool_use_id,
                                "name": "web_search",
                                "input": {},
                            },
                        }),
                    )));
                    out.push(OutboundSseFrame::Event(SseEvent::new(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": call_index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": query_json,
                            },
                        }),
                    )));
                    out.push(OutboundSseFrame::Event(SseEvent::new(
                        "content_block_stop",
                        json!({
                            "type": "content_block_stop",
                            "index": call_index,
                        }),
                    )));

                    let result_index = self.next_index;
                    self.next_index += 1;
                    out.push(OutboundSseFrame::Event(SseEvent::new(
                        "content_block_start",
                        json!({
                            "type": "content_block_start",
                            "index": result_index,
                            "content_block": search_result_block(&tool_use_id, hits, failed),
                        }),
                    )));
                    out.push(OutboundSseFrame::Event(SseEvent::new(
                        "content_block_stop",
                        json!({
                            "type": "content_block_stop",
                            "index": result_index,
                        }),
                    )));
                    out
                } else {
                    if let Some(id) = id {
                        self.search_calls.insert(id);
                    }
                    let mut out = Vec::new();
                    if let Some(text) = rendered_text {
                        out.extend(self.emit_text_delta(slot, &text));
                    }
                    out.extend(self.close_block(slot));
                    out
                }
            }
            IrStreamEvent::Ping => vec![OutboundSseFrame::Event(SseEvent::new(
                "ping",
                json!({ "type": "ping" }),
            ))],
            IrStreamEvent::ServiceTier(_) => Vec::new(),
            IrStreamEvent::Finish { reason } => self.on_finish(reason)?,
            IrStreamEvent::Failed {
                code,
                error_type,
                message,
                statusless_request_error,
                ..
            } => {
                let resolved_type = error_type.unwrap_or_else(|| {
                    if statusless_request_error {
                        "invalid_request_error".to_owned()
                    } else {
                        anthropic::error_type_for_code(code.as_deref().unwrap_or("api_error"))
                            .to_owned()
                    }
                });
                self.emit_terminal_error(&resolved_type, &message)
            }
        })
    }

    fn merge_usage(&mut self, incoming: IrUsage) {
        if incoming.input_tokens > 0 || self.usage.input_tokens == 0 {
            self.usage.input_tokens = incoming.input_tokens;
        }
        if incoming.output_tokens > 0 || self.usage.output_tokens == 0 {
            self.usage.output_tokens = incoming.output_tokens;
        }
        if incoming.cache_read_tokens.is_some() {
            self.usage.cache_read_tokens = incoming.cache_read_tokens;
        }
        if incoming
            .cache_write_tiers
            .is_some_and(|writes| writes.invalid_total)
        {
            self.usage.cache_creation_tokens = None;
        } else if incoming.cache_creation_tokens.is_some() {
            self.usage.cache_creation_tokens = incoming.cache_creation_tokens;
        }
        if incoming.cache_creation_5m_tokens > 0 {
            self.usage.cache_creation_5m_tokens = incoming.cache_creation_5m_tokens;
        }
        if incoming.cache_creation_1h_tokens > 0 {
            self.usage.cache_creation_1h_tokens = incoming.cache_creation_1h_tokens;
        }
        if incoming.cache_write_tiers.is_some() {
            self.usage.cache_write_tiers = incoming.cache_write_tiers;
        }
        if incoming.web_search_requests.is_some() {
            self.usage.web_search_requests = incoming.web_search_requests;
        }
        if incoming.web_fetch_requests.is_some() {
            self.usage.web_fetch_requests = incoming.web_fetch_requests;
        }
    }

    fn anthropic_usage(&self, output_tokens: u64) -> Value {
        let cached = self.usage.cache_read_tokens.unwrap_or(0);
        let written = self.usage.cache_creation_tokens;
        let mut usage = json!({
            "input_tokens": self.usage.uncached_input(),
            "output_tokens": output_tokens,
        });
        if cached > 0 {
            usage["cache_read_input_tokens"] = json!(cached);
        }
        if let Some(count) = written {
            usage["cache_creation_input_tokens"] = json!(count);
        }
        if self.usage.cache_creation_5m_tokens > 0 || self.usage.cache_creation_1h_tokens > 0 {
            let mut tiers = serde_json::Map::new();
            if self.usage.cache_creation_5m_tokens > 0 {
                tiers.insert(
                    "ephemeral_5m_input_tokens".to_owned(),
                    json!(self.usage.cache_creation_5m_tokens),
                );
            }
            if self.usage.cache_creation_1h_tokens > 0 {
                tiers.insert(
                    "ephemeral_1h_input_tokens".to_owned(),
                    json!(self.usage.cache_creation_1h_tokens),
                );
            }
            usage["cache_creation"] = Value::Object(tiers);
        }
        let searches = if !self.search_calls.is_empty() {
            Some(self.search_calls.len() as u64)
        } else {
            self.usage.web_search_requests.filter(|n| *n > 0)
        };
        let fetches = self.usage.web_fetch_requests.filter(|n| *n > 0);
        if searches.is_some() || fetches.is_some() {
            let mut server = serde_json::Map::new();
            if let Some(count) = searches {
                server.insert("web_search_requests".to_owned(), json!(count));
            }
            if let Some(count) = fetches {
                server.insert("web_fetch_requests".to_owned(), json!(count));
            }
            usage["server_tool_use"] = Value::Object(server);
        }
        usage
    }

    fn ensure_started(&mut self) -> Vec<OutboundSseFrame> {
        if self.message_started {
            return Vec::new();
        }
        self.message_started = true;
        let id = if self.response_id.is_empty() {
            "msg_stream"
        } else {
            &self.response_id
        };
        let usage = self.anthropic_usage(0);
        vec![OutboundSseFrame::Event(SseEvent::new(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": usage,
                },
            }),
        ))]
    }

    fn open_text_block(&mut self, slot: usize) -> Vec<OutboundSseFrame> {
        if self.blocks.get(&slot).is_some_and(|b| !b.closed) {
            return Vec::new();
        }
        if self.had_structured_search && !self.blocks.contains_key(&slot) {
            self.citable_text.insert(slot, String::new());
        }
        let mut out = self.ensure_started();
        let index = self.next_index;
        self.next_index += 1;
        self.blocks.insert(
            slot,
            OpenOutBlock {
                index,
                kind: OutBlockKind::Text,
                closed: false,
                arguments_done: false,
                tool_name: String::new(),
                argument_buffer: String::new(),
                argument_buffer_overflowed: false,
                reasoning_signature: None,
                has_inline_details: false,
            },
        );
        out.push(OutboundSseFrame::Event(SseEvent::new(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": { "type": "text", "text": "" },
            }),
        )));
        out
    }

    fn emit_text_delta(&mut self, slot: usize, text: &str) -> Vec<OutboundSseFrame> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = self.open_text_block(slot);
        let Some(open) = self.blocks.get(&slot) else {
            return out;
        };
        out.push(OutboundSseFrame::Event(SseEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": open.index,
                "delta": { "type": "text_delta", "text": text },
            }),
        )));
        out
    }

    fn emit_source_link(
        &mut self,
        slot: usize,
        content_index: usize,
        annotation: &Value,
    ) -> Result<Vec<OutboundSseFrame>> {
        let text = self.citable_text.get(&slot).map_or("", String::as_str);
        // A citation needs text in its own block, which is gone once closed.
        if self.had_structured_search
            && let Some(open) = self.blocks.get(&slot).filter(|open| !open.closed)
            && let Some(citation) = annotation_to_anthropic_citation(annotation, text)
        {
            return Ok(vec![OutboundSseFrame::Event(SseEvent::new(
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": open.index,
                    "delta": {
                        "type": "citations_delta",
                        "citation": citation,
                    },
                }),
            ))]);
        }
        let Some(source_link) = annotation_to_source_link(annotation) else {
            return Ok(Vec::new());
        };
        let key = (slot, content_index);
        if self
            .delivered_source_links
            .get(&key)
            .is_some_and(|links| links.contains(&source_link))
        {
            return Ok(Vec::new());
        }
        if self
            .delivered_source_bytes
            .saturating_add(source_link.len())
            > MAX_SOURCE_LINK_BYTES
        {
            return Err(DialectError::UnexpectedShape(
                "Responses source links exceed the recovery budget",
            ));
        }
        self.delivered_source_bytes += source_link.len();
        self.delivered_source_links
            .entry(key)
            .or_default()
            .push(source_link.clone());
        Ok(self.emit_text_delta(slot, &source_link))
    }

    fn open_reasoning_block(
        &mut self,
        slot: usize,
        replay: Option<IrReasoningReplay>,
    ) -> Vec<OutboundSseFrame> {
        if self.blocks.get(&slot).is_some_and(|b| !b.closed) {
            return Vec::new();
        }
        let mut out = self.ensure_started();
        out.extend(self.close_text_blocks());
        let index = self.next_index;
        self.next_index += 1;
        let mut content_block = json!({ "type": "thinking", "thinking": "", "signature": "" });
        let mut reasoning_signature = None;
        let mut has_inline_details = false;
        match replay {
            Some(IrReasoningReplay::ChatDetails(details)) => {
                content_block["reasoning_details"] = details;
                content_block
                    .as_object_mut()
                    .expect("block object")
                    .remove("signature");
                has_inline_details = true;
            }
            Some(other) => {
                reasoning_signature = encode_replay_signature(other);
            }
            None => {}
        }
        self.blocks.insert(
            slot,
            OpenOutBlock {
                index,
                kind: OutBlockKind::Reasoning,
                closed: false,
                arguments_done: false,
                tool_name: String::new(),
                argument_buffer: String::new(),
                argument_buffer_overflowed: false,
                reasoning_signature,
                has_inline_details,
            },
        );
        out.push(OutboundSseFrame::Event(SseEvent::new(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": content_block,
            }),
        )));
        out
    }

    fn attach_replay(&mut self, slot: usize, replay: IrReasoningReplay) {
        if let Some(open) = self.blocks.get_mut(&slot)
            && !open.has_inline_details
            && let Some(sig) = encode_replay_signature(replay)
        {
            open.reasoning_signature = Some(sig);
        }
    }

    fn on_reasoning_replay(
        &mut self,
        slot: usize,
        replay: IrReasoningReplay,
    ) -> Vec<OutboundSseFrame> {
        if self.blocks.get(&slot).is_some_and(|b| !b.closed) {
            self.attach_replay(slot, replay);
            return Vec::new();
        }
        // Standalone replay block (e.g. Chat `reasoning_details` emitted at finish).
        let mut out = self.open_reasoning_block(slot, None);
        self.attach_replay(slot, replay);
        out.extend(self.close_block(slot));
        out
    }

    fn open_tool_block(
        &mut self,
        slot: usize,
        call_id: String,
        name: String,
        thought_signature: Option<IrCallSignature>,
    ) -> Vec<OutboundSseFrame> {
        let mut out = self.ensure_started();
        let index = self.next_index;
        self.next_index += 1;
        let mut block = json!({
            "type": "tool_use",
            "id": call_id,
            "name": name,
            "input": {},
        });
        if let Some(IrCallSignature::Gemini(sig)) = thought_signature
            && !sig.is_empty()
        {
            block["thought_signature"] = json!(crate::reasoning::encode_gemini_signature(&sig));
        }
        self.blocks.insert(
            slot,
            OpenOutBlock {
                index,
                kind: OutBlockKind::ToolUse,
                closed: false,
                arguments_done: false,
                tool_name: name,
                argument_buffer: String::new(),
                argument_buffer_overflowed: false,
                reasoning_signature: None,
                has_inline_details: false,
            },
        );
        out.push(OutboundSseFrame::Event(SseEvent::new(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": block,
            }),
        )));
        out
    }

    fn on_tool_delta(&mut self, slot: usize, delta: &str) -> Result<Vec<OutboundSseFrame>> {
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        let Some(open) = self.blocks.get_mut(&slot) else {
            return Ok(Vec::new());
        };
        if open.kind != OutBlockKind::ToolUse || open.closed || open.arguments_done {
            return Ok(Vec::new());
        }
        if open.tool_name == "Read" && !open.argument_buffer_overflowed {
            let new_len = open.argument_buffer.len().saturating_add(delta.len());
            if new_len <= MAX_BUFFERED_READ_ARGUMENT_BYTES {
                open.argument_buffer.push_str(delta);
                return Ok(Vec::new());
            }
            if new_len > MAX_SSE_EVENT_BYTES {
                return Err(ARGUMENTS_TOO_LARGE);
            }
            open.argument_buffer_overflowed = true;
            open.argument_buffer.push_str(delta);
            let flushed = open.argument_buffer.clone();
            let index = open.index;
            return Ok(vec![OutboundSseFrame::Event(SseEvent::new(
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": { "type": "input_json_delta", "partial_json": flushed },
                }),
            ))]);
        }
        if open.argument_buffer.len().saturating_add(delta.len()) > MAX_SSE_EVENT_BYTES {
            return Err(ARGUMENTS_TOO_LARGE);
        }
        open.argument_buffer.push_str(delta);
        let index = open.index;
        Ok(vec![OutboundSseFrame::Event(SseEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": { "type": "input_json_delta", "partial_json": delta },
            }),
        ))])
    }

    fn on_tool_done(
        &mut self,
        slot: usize,
        final_arguments: Option<&str>,
        close_item: bool,
    ) -> Result<Vec<OutboundSseFrame>> {
        let mut out = Vec::new();
        let read_tool = self.blocks.get(&slot).is_some_and(|open| {
            open.kind == OutBlockKind::ToolUse
                && open.tool_name == "Read"
                && !open.argument_buffer_overflowed
        });
        if read_tool {
            out.extend(self.finalize_read_arguments(slot, final_arguments)?);
        } else if let Some(arguments) = final_arguments
            && let Some(open) = self.blocks.get_mut(&slot)
            && open.kind == OutBlockKind::ToolUse
            && !open.closed
        {
            if arguments.len() > MAX_SSE_EVENT_BYTES {
                return Err(ARGUMENTS_TOO_LARGE);
            }
            let Some(suffix) = arguments.strip_prefix(open.argument_buffer.as_str()) else {
                return Err(ARGUMENTS_CONTRADICT);
            };
            let suffix = suffix.to_owned();
            open.arguments_done = true;
            if !suffix.is_empty() {
                open.argument_buffer.push_str(&suffix);
                let index = open.index;
                out.push(OutboundSseFrame::Event(SseEvent::new(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": { "type": "input_json_delta", "partial_json": suffix },
                    }),
                )));
            }
        }
        if close_item {
            self.check_input(slot)?;
            out.extend(self.close_block(slot));
        }
        Ok(out)
    }

    /// The input of a finished call must form an object, because the client
    /// parses it when the block stops.
    fn check_input(&self, slot: usize) -> Result<()> {
        match self.blocks.get(&slot) {
            Some(open)
                if open.kind == OutBlockKind::ToolUse
                    && !open.closed
                    && !is_object(&open.argument_buffer) =>
            {
                Err(NOT_AN_OBJECT)
            }
            _ => Ok(()),
        }
    }

    fn finalize_read_arguments(
        &mut self,
        slot: usize,
        authoritative_arguments: Option<&str>,
    ) -> Result<Vec<OutboundSseFrame>> {
        let Some(open) = self.blocks.get_mut(&slot) else {
            return Ok(Vec::new());
        };
        if open.kind != OutBlockKind::ToolUse || open.tool_name != "Read" || open.closed {
            return Ok(Vec::new());
        }
        if open.arguments_done && authoritative_arguments.is_none() {
            return Ok(Vec::new());
        }
        if open.argument_buffer_overflowed {
            return Ok(Vec::new());
        }
        let arguments = authoritative_arguments.unwrap_or(&open.argument_buffer);
        // Input that is not a complete object is shown as it arrived, like
        // the arguments of any other tool.
        let arguments =
            sanitize_buffered_read_arguments(arguments).unwrap_or_else(|| arguments.to_owned());
        if open.arguments_done {
            if arguments == open.argument_buffer {
                return Ok(Vec::new());
            }
            return Err(ARGUMENTS_CONTRADICT);
        }
        open.arguments_done = true;
        open.argument_buffer.clone_from(&arguments);
        Ok(vec![OutboundSseFrame::Event(SseEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": open.index,
                "delta": { "type": "input_json_delta", "partial_json": arguments },
            }),
        ))])
    }

    /// Open blocks as `(index, slot)`, in the order the client saw them start.
    fn open_blocks(&self) -> Vec<(u64, usize)> {
        let mut open: Vec<(u64, usize)> = self
            .blocks
            .iter()
            .filter(|(_, block)| !block.closed)
            .map(|(slot, block)| (block.index, *slot))
            .collect();
        open.sort_unstable();
        open
    }

    /// Text after a search or a new thought belongs in a new block. A tool call
    /// or thought stays open, because its remaining arguments or its signature
    /// can only arrive in the same block.
    fn close_text_blocks(&mut self) -> Vec<OutboundSseFrame> {
        let mut out = Vec::new();
        for (_, slot) in self.open_blocks() {
            if self.blocks[&slot].kind == OutBlockKind::Text {
                out.extend(self.close_block(slot));
            }
        }
        out
    }

    fn close_block(&mut self, slot: usize) -> Vec<OutboundSseFrame> {
        let Some(open) = self.blocks.get_mut(&slot) else {
            return Vec::new();
        };
        if open.closed {
            return Vec::new();
        }
        open.closed = true;
        let index = open.index;
        let mut out = Vec::new();
        if open.kind == OutBlockKind::Reasoning && !open.has_inline_details {
            let sig = open.reasoning_signature.take();
            out.push(OutboundSseFrame::Event(SseEvent::new(
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "signature_delta",
                        "signature": sig.as_deref().unwrap_or(""),
                    },
                }),
            )));
        }
        out.push(OutboundSseFrame::Event(SseEvent::new(
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": index }),
        )));
        out
    }

    fn on_finish(&mut self, reason: IrStopReason) -> Result<Vec<OutboundSseFrame>> {
        let mut out = self.ensure_started();
        for (_, slot) in self.open_blocks() {
            if self
                .blocks
                .get(&slot)
                .is_some_and(|b| b.kind == OutBlockKind::ToolUse && b.tool_name == "Read")
            {
                out.extend(self.finalize_read_arguments(slot, None)?);
            }
            if !reason.stops_early() {
                self.check_input(slot)?;
            }
            out.extend(self.close_block(slot));
        }

        let has_tool = self
            .blocks
            .values()
            .any(|b| b.kind == OutBlockKind::ToolUse);
        let stop_reason = match reason {
            IrStopReason::EndTurn if self.matched_stop.is_some() => "stop_sequence",
            IrStopReason::ContentFilter => "refusal",
            IrStopReason::MaxTokens => "max_tokens",
            IrStopReason::ToolUse => "tool_use",
            IrStopReason::PauseTurn => "pause_turn",
            IrStopReason::Compaction => "compaction",
            IrStopReason::EndTurn | IrStopReason::Failed if has_tool => "tool_use",
            IrStopReason::EndTurn | IrStopReason::Failed => "end_turn",
        };
        let usage = self.anthropic_usage(self.usage.output_tokens);
        self.terminal_emitted = true;
        out.push(OutboundSseFrame::Event(SseEvent::new(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason, "stop_sequence": self.matched_stop },
                "usage": usage,
            }),
        )));
        out.push(OutboundSseFrame::Event(SseEvent::new(
            "message_stop",
            json!({ "type": "message_stop" }),
        )));
        Ok(out)
    }

    fn emit_terminal_error(&mut self, error_type: &str, message: &str) -> Vec<OutboundSseFrame> {
        self.terminal_emitted = true;
        let open_blocks = self.open_blocks();
        let mut out = Vec::with_capacity(open_blocks.len() + 1);
        for (index, slot) in open_blocks {
            if let Some(open) = self.blocks.get_mut(&slot) {
                open.closed = true;
            }
            out.push(OutboundSseFrame::Event(SseEvent::new(
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": index }),
            )));
        }
        out.push(OutboundSseFrame::Event(SseEvent::new(
            "error",
            json!({
                "type": "error",
                "error": {
                    "type": error_type,
                    "message": message,
                },
            }),
        )));
        out
    }
}

fn encode_replay_signature(replay: IrReasoningReplay) -> Option<String> {
    match replay {
        IrReasoningReplay::AnthropicSignature(sig) | IrReasoningReplay::ResponsesEncrypted(sig) => {
            (!sig.is_empty()).then_some(sig)
        }
        IrReasoningReplay::GeminiSignature(sig) => {
            (!sig.is_empty()).then(|| crate::reasoning::encode_gemini_signature(&sig))
        }
        IrReasoningReplay::ChatDetails(details) => Some(crate::reasoning::encode_replay(&details)),
    }
}
