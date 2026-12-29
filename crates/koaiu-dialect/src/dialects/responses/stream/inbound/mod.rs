//! OpenAI Responses SSE → [`crate::ir::stream::IrStreamEvent`] inbound decoder.

mod calls;
mod deltas;
mod terminal;

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::Value;

use crate::{
    Dialect, Result,
    dialects::responses::{
        items::{ItemIds, ToolNames},
        normalizer::json_timestamp_u64,
        terminal::{ResponsesTerminalKind, is_statusless_request_error, responses_failure},
    },
    ir::{IrReasoningReplay, IrUsage, joined_text::JoinedText, stream::IrStreamEvent},
    sse::SseEvent,
    translate::MAX_SSE_EVENT_BYTES,
    usage::{self, Readings},
};

use super::MAX_RECOVERED_PARTS;
use calls::{Call, Shown};
use deltas::Thought;

const MAX_RECOVERED_TEXT_BYTES: usize = 4 * 1024 * 1024;
const TOO_MANY_ITEMS: &str = "response item count exceeded stream limit";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResponsesSlotKind {
    Message,
    Reasoning,
    FunctionCall,
    CustomToolCall,
    /// A call that the provider runs. Clients do not see it.
    ServerCall,
    WebSearch,
    Ignored,
}

#[derive(Debug)]
struct ResponsesSlotState {
    kind: ResponsesSlotKind,
    /// An event showed the item itself, not only its content.
    is_announced: bool,
    closed: bool,
    emitted_replay: Option<IrReasoningReplay>,
    call: Call,
}

impl ResponsesSlotState {
    fn new(kind: ResponsesSlotKind) -> Self {
        Self {
            kind,
            is_announced: false,
            closed: false,
            emitted_replay: None,
            call: Call::default(),
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct ResponsesStreamIn {
    projection: crate::translate::ReplayProjection,
    text_limit: usize,
    strict_indices: bool,
    emit_search_usage: bool,
    started: bool,
    terminal_emitted: bool,
    response_id: String,
    model: String,
    created_at: Option<u64>,
    service_tier: Option<String>,
    item_ids: ItemIds,
    tool_names: ToolNames,
    /// Bytes of the IDs and names that are kept.
    item_bytes: usize,
    slots: HashMap<usize, ResponsesSlotState>,
    retained_arguments_bytes: usize,
    delivered_content: HashMap<(usize, usize, bool), String>,
    delivered_content_bytes: usize,
    /// The text of each message, by content part.
    joined_text: HashMap<usize, JoinedText<usize>>,
    /// Annotations sent for each text part, as the provider wrote them.
    delivered_annotations: HashMap<(usize, usize), Vec<Value>>,
    /// The parts of each list of each item.
    delivered_reasoning: HashMap<(usize, Thought), BTreeMap<usize, String>>,
    delivered_reasoning_parts: usize,
    delivered_reasoning_bytes: usize,
    /// Reasoning came without the place or the known ID of its item. What is
    /// kept as one item can be several, which do not contradict each other.
    has_unnamed_thoughts: bool,
    delivered_opaque_bytes: usize,
    delivered_opaque_materials: usize,
    delivered_signature_bytes: usize,
    search_calls: HashSet<String>,
    search_call_bytes: usize,
    usage: Readings,
}

impl ResponsesStreamIn {
    #[must_use]
    pub(crate) fn new(
        target: Dialect,
        text_limit: usize,
        projection: crate::translate::ReplayProjection,
    ) -> Self {
        Self {
            projection,
            text_limit,
            strict_indices: target == Dialect::OpenAiChatCompletions,
            emit_search_usage: target == Dialect::AnthropicMessages,
            ..Self::default()
        }
    }

    pub(crate) fn push(&mut self, event: &SseEvent) -> Result<Vec<IrStreamEvent>> {
        if self.terminal_emitted {
            return Ok(Vec::new());
        }
        let data = &event.data;
        if let Some(terminal) = responses_failure(event.event.as_deref(), data) {
            self.terminal_emitted = true;
            let statusless_request_error = is_statusless_request_error(data);
            let error_type =
                crate::dialects::anthropic::responses_error_type(data, &terminal.code).to_owned();
            let raw_error = data
                .get("response")
                .and_then(|response| response.get("error"))
                .or_else(|| data.get("error"))
                .filter(|value| !value.is_null())
                .cloned();
            return Ok(vec![IrStreamEvent::Failed {
                source: Dialect::OpenAiResponses,
                code: Some(terminal.code),
                error_type: Some(error_type),
                message: terminal.message,
                statusless_request_error,
                raw_error,
            }]);
        }

        let kind = event
            .event
            .as_deref()
            .or_else(|| data.get("type").and_then(Value::as_str))
            .unwrap_or_default();

        if self.projection.is_strict() {
            let fields =
                |item: &Value| crate::dialects::responses::types::raw_unmapped_replay(item);
            let dropped = match kind {
                "response.output_item.added" | "response.output_item.done" => {
                    data.get("item").and_then(fields)
                }
                "response.completed" | "response.done" | "response.incomplete" => data
                    .get("response")
                    .and_then(|r| r.get("output"))
                    .and_then(Value::as_array)
                    .and_then(|items| items.iter().find_map(fields)),
                _ => None,
            };
            if let Some(field) = dropped {
                self.projection
                    .unrepresentable(format!("/output/{field}"))?;
            }
        }
        let out = match kind {
            "response.created" | "response.in_progress" => self.on_created(data),
            "response.output_item.added" => self.on_item_added(data),
            "response.output_text.delta" => self.on_content_delta(data, false),
            "response.refusal.delta" => self.on_content_delta(data, true),
            "response.output_text.done" => self.on_content_done(data, false),
            "response.refusal.done" => self.on_content_done(data, true),
            "response.output_text.annotation.added" => self.on_annotation_added(data),
            "response.reasoning_summary_text.delta"
            | "response.reasoning_text.delta"
            | "response.reasoning.delta" => self.on_reasoning_delta(kind, data),
            "response.reasoning_summary_text.done"
            | "response.reasoning_text.done"
            | "response.reasoning.done" => self.on_reasoning_done(kind, data),
            "response.content_part.done" => self.on_content_part_done(data),
            "response.function_call_arguments.delta" => {
                let outcome = self.on_call_delta(ResponsesSlotKind::FunctionCall, data);
                self.settle(outcome)
            }
            "response.function_call_arguments.done" => {
                let outcome = self.on_call_text_done(ResponsesSlotKind::FunctionCall, data);
                self.settle(outcome)
            }
            "response.custom_tool_call_input.delta" => {
                let outcome = self.on_call_delta(ResponsesSlotKind::CustomToolCall, data);
                self.settle(outcome)
            }
            "response.custom_tool_call_input.done" => {
                let outcome = self.on_call_text_done(ResponsesSlotKind::CustomToolCall, data);
                self.settle(outcome)
            }
            "response.output_item.done" => self.on_item_done(data),
            "response.completed" | "response.done" | "response.incomplete" => {
                match ResponsesTerminalKind::read(event.event.as_deref(), data) {
                    Some(end) => self.on_terminal(end, data),
                    // The status says that the reply is still running.
                    None => Vec::new(),
                }
            }
            _ => Vec::new(),
        };
        Ok(out)
    }

    pub(crate) fn finish(&mut self) -> Vec<IrStreamEvent> {
        if self.terminal_emitted
            || (!self.started
                && self.slots.is_empty()
                && self.delivered_content.is_empty()
                && self.delivered_reasoning.is_empty())
        {
            self.clear_buffers();
            return Vec::new();
        }
        self.terminal_emitted = true;
        self.clear_buffers();
        vec![IrStreamEvent::Failed {
            source: Dialect::OpenAiResponses,
            code: Some("incomplete_stream".to_owned()),
            error_type: Some("api_error".to_owned()),
            message: "upstream response stream ended before completion".to_owned(),
            statusless_request_error: false,
            raw_error: None,
        }]
    }

    fn clear_buffers(&mut self) {
        self.item_ids = ItemIds::default();
        self.tool_names = ToolNames::default();
        self.item_bytes = 0;
        self.slots.clear();
        self.retained_arguments_bytes = 0;
        self.delivered_content.clear();
        self.delivered_content_bytes = 0;
        self.joined_text.clear();
        self.delivered_annotations.clear();
        self.delivered_reasoning.clear();
        self.delivered_reasoning_parts = 0;
        self.has_unnamed_thoughts = false;
        self.delivered_reasoning_bytes = 0;
        self.delivered_signature_bytes = 0;
        self.search_calls.clear();
        self.search_call_bytes = 0;
    }

    fn ensure_slot_capacity(&self, slot: usize) -> std::result::Result<(), &'static str> {
        if !self.slots.contains_key(&slot) && self.slots.len() >= MAX_RECOVERED_PARTS {
            return Err(TOO_MANY_ITEMS);
        }
        Ok(())
    }

    fn record_search_call(&mut self, id: &str) -> std::result::Result<(), &'static str> {
        if self.search_calls.contains(id) {
            return Ok(());
        }
        if self.search_calls.len() >= MAX_RECOVERED_PARTS
            || self.search_call_bytes.saturating_add(id.len()) > MAX_RECOVERED_TEXT_BYTES
        {
            return Err("web search call count exceeded stream limit");
        }
        self.search_call_bytes += id.len();
        self.search_calls.insert(id.to_owned());
        Ok(())
    }

    fn charge_arguments_bytes(
        &mut self,
        additional: usize,
    ) -> std::result::Result<(), &'static str> {
        if self.retained_arguments_bytes.saturating_add(additional) > MAX_SSE_EVENT_BYTES {
            return Err("tool arguments exceeded stream byte limit");
        }
        self.retained_arguments_bytes += additional;
        Ok(())
    }

    fn charge_item_bytes(&mut self, additional: usize) -> std::result::Result<(), &'static str> {
        if self.item_bytes.saturating_add(additional) > MAX_RECOVERED_TEXT_BYTES {
            return Err(TOO_MANY_ITEMS);
        }
        self.item_bytes += additional;
        Ok(())
    }

    fn bind_item(&mut self, id: &str, slot: usize) -> std::result::Result<(), &'static str> {
        if self.item_ids.get(id).is_none() {
            if self.item_ids.len() >= MAX_RECOVERED_PARTS {
                return Err(TOO_MANY_ITEMS);
            }
            self.charge_item_bytes(id.len())?;
        }
        self.item_ids.bind(id, slot);
        Ok(())
    }

    fn fail(&mut self, code: &str, message: impl Into<String>) -> Vec<IrStreamEvent> {
        self.terminal_emitted = true;
        self.clear_buffers();
        let error_type = crate::dialects::anthropic::error_type_for_code(code).to_owned();
        vec![IrStreamEvent::Failed {
            source: Dialect::OpenAiResponses,
            code: Some(code.to_owned()),
            error_type: Some(error_type),
            message: message.into(),
            statusless_request_error: false,
            raw_error: None,
        }]
    }

    fn on_created(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let response = data.get("response");
        if let Some(id) = response
            .and_then(|r| r.get("id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.response_id = id.to_owned();
        }
        if let Some(model) = response
            .and_then(|r| r.get("model"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.model = model.to_owned();
        }
        if self.created_at.is_none() {
            self.created_at = response
                .and_then(|r| r.get("created_at"))
                .and_then(json_timestamp_u64);
        }
        let mut tier_update = None;
        if let Some(tier) = response
            .and_then(|r| r.get("service_tier"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            && self.service_tier.as_deref() != Some(tier)
        {
            self.service_tier = Some(tier.to_owned());
            if self.started {
                tier_update = Some(tier.to_owned());
            }
        }
        self.capture_usage(response.and_then(|r| r.get("usage")));
        if self.started {
            return tier_update
                .map(|tier| vec![IrStreamEvent::ServiceTier(tier)])
                .unwrap_or_default();
        }
        self.started = true;
        let mut out = Vec::new();
        if let Some(usage) = self.snapshot_usage() {
            out.push(IrStreamEvent::Usage(usage));
        }
        out.push(IrStreamEvent::Start {
            id: self.response_id.clone(),
            model: self.model.clone(),
            created_at: self.created_at,
            service_tier: self.service_tier.clone(),
        });
        out
    }

    fn capture_usage(&mut self, usage: Option<&Value>) {
        if let Some(usage) = usage {
            self.usage.observe(usage::RESPONSES, usage);
        }
    }

    fn snapshot_usage(&self) -> Option<IrUsage> {
        let usage = self.usage.to_ir()?;
        Some(IrUsage {
            total_tokens: usage.input_tokens.checked_add(usage.output_tokens),
            web_search_requests: (!self.search_calls.is_empty())
                .then_some(self.search_calls.len() as u64),
            ..usage
        })
    }

    fn resolve_slot(&self, data: &Value) -> std::result::Result<usize, &'static str> {
        if let Some(index) = data.get("output_index") {
            return index
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("invalid output index");
        }
        if let Some(id) = data.get("item_id") {
            return id
                .as_str()
                .and_then(|id| self.item_ids.get(id))
                .ok_or("unknown response item ID");
        }
        Ok(0)
    }

    fn resolve_explicit_slot(data: &Value) -> Option<usize> {
        data.get("output_index")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    }

    fn resolve_content_index(data: &Value) -> std::result::Result<usize, &'static str> {
        match data.get("content_index") {
            None => Ok(0),
            Some(index) => index
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("invalid content index"),
        }
    }

    fn on_item_added(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let item = data.get("item").unwrap_or(&Value::Null);
        if self.is_call_event(data, item) {
            let outcome = self.on_call_item(Shown::Added, data, item);
            return self.settle(outcome);
        }
        let Some(slot) = Self::resolve_explicit_slot(data) else {
            return Vec::new();
        };
        let id = item.get("id").and_then(Value::as_str);
        let id = id.filter(|id| !id.is_empty());
        let bound = id.map_or(Ok(()), |id| self.bind_item(id, slot));
        if let Err(msg) = self.ensure_slot_capacity(slot).and(bound) {
            return self.fail("invalid_response_text", msg);
        }
        let mut out = Vec::new();
        let mut state = ResponsesSlotState::new(match item.get("type").and_then(Value::as_str) {
            Some("reasoning") => {
                let replay = match self.extract_reasoning_replay(slot, item) {
                    Ok(replay) => replay,
                    Err(msg) => return self.fail("invalid_response_text", msg),
                };
                // Duplicate `output_item.added` on an existing reasoning slot
                // (e.g. re-sending identical replay material) is a no-op once
                // replay deduplication passed.
                if let Some(existing) = self.slots.get_mut(&slot)
                    && existing.kind == ResponsesSlotKind::Reasoning
                {
                    existing.is_announced = true;
                    if let Some(replay) = replay {
                        existing.emitted_replay = Some(replay.clone());
                        out.push(IrStreamEvent::ReasoningReplay { slot, replay });
                    }
                    return out;
                }
                out.push(IrStreamEvent::ReasoningStart { slot, replay });
                ResponsesSlotKind::Reasoning
            }
            Some("web_search_call") => ResponsesSlotKind::WebSearch,
            Some("message") => {
                out.push(IrStreamEvent::TextStart { slot });
                ResponsesSlotKind::Message
            }
            _ => ResponsesSlotKind::Ignored,
        });
        state.is_announced = true;
        state.closed = state.kind == ResponsesSlotKind::Ignored;
        if let Some(IrStreamEvent::ReasoningStart { replay, .. }) = out.first() {
            state.emitted_replay.clone_from(replay);
        }
        self.slots.insert(slot, state);
        out
    }
}
