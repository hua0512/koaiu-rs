//! OpenAI Responses SSE → [`crate::ir::stream::IrStreamEvent`] inbound decoder.

mod deltas;
mod terminal;

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::{
    Dialect, Result,
    dialects::responses::{
        self, is_server_side_custom_tool_call,
        normalizer::json_timestamp_u64,
        terminal::{
            ResponsesTerminalKind, classify_responses_terminal, is_statusless_request_error,
        },
    },
    ir::{
        IrReasoningReplay, IrUsage, TOOL_SEARCH_PROXY_NAME, joined_text::JoinedText,
        stream::IrStreamEvent,
    },
    sse::SseEvent,
    translate::MAX_SSE_EVENT_BYTES,
};

use super::MAX_RECOVERED_PARTS;

const MAX_RECOVERED_TEXT_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResponsesSlotKind {
    Message,
    Reasoning,
    FunctionCall,
    CustomToolCall,
    WebSearch,
    Ignored,
}

#[derive(Debug)]
struct ResponsesSlotState {
    kind: ResponsesSlotKind,
    closed: bool,
    arguments_done: bool,
    arguments_buffer: String,
    emitted_replay: Option<IrReasoningReplay>,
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
    item_output_indices: HashMap<String, usize>,
    item_index_bytes: usize,
    slots: HashMap<usize, ResponsesSlotState>,
    retained_arguments_bytes: usize,
    delivered_content: HashMap<(usize, usize, bool), String>,
    delivered_content_bytes: usize,
    /// The text of each message, by content part.
    joined_text: HashMap<usize, JoinedText<usize>>,
    /// Annotations sent for each text part, as the provider wrote them.
    delivered_annotations: HashMap<(usize, usize), Vec<Value>>,
    delivered_reasoning: HashMap<(usize, usize), String>,
    delivered_reasoning_bytes: usize,
    delivered_opaque_bytes: usize,
    delivered_opaque_materials: usize,
    delivered_signature_bytes: usize,
    search_calls: HashSet<String>,
    search_call_bytes: usize,
    tokens: responses::ReportedTokens,
    cached_input_tokens: Option<u64>,
    cache_writes: koaiu_protocol::CacheWriteTiers,
    audio_input_tokens: Option<u64>,
    audio_output_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    input_image_tokens: Option<u64>,
    output_image_tokens: Option<u64>,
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
        if let Some(terminal) = classify_responses_terminal(data)
            && terminal.kind != ResponsesTerminalKind::Incomplete
        {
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
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                self.on_reasoning_delta(data)
            }
            "response.reasoning_summary_text.done" | "response.reasoning_text.done" => {
                self.on_reasoning_done(data)
            }
            "response.content_part.done" => self.on_content_part_done(data),
            "response.function_call_arguments.delta" => self.on_args_delta(data),
            "response.function_call_arguments.done" => self.on_args_done(data),
            "response.custom_tool_call_input.delta" => self.on_custom_input_delta(data),
            "response.custom_tool_call_input.done" => self.on_custom_input_done(data),
            "response.output_item.done" => self.on_item_done(data),
            "response.completed" | "response.done" | "response.incomplete" => {
                self.on_terminal(kind, data)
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
        self.item_output_indices.clear();
        self.item_index_bytes = 0;
        self.slots.clear();
        self.retained_arguments_bytes = 0;
        self.delivered_content.clear();
        self.delivered_content_bytes = 0;
        self.joined_text.clear();
        self.delivered_annotations.clear();
        self.delivered_reasoning.clear();
        self.delivered_reasoning_bytes = 0;
        self.delivered_signature_bytes = 0;
        self.search_calls.clear();
        self.search_call_bytes = 0;
    }

    fn ensure_slot_capacity(&self, slot: usize) -> std::result::Result<(), &'static str> {
        if !self.slots.contains_key(&slot) && self.slots.len() >= MAX_RECOVERED_PARTS {
            return Err("response item count exceeded stream limit");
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
        let Some(usage) = usage.filter(|value| value.is_object()) else {
            return;
        };
        self.tokens.observe(usage);
        self.audio_input_tokens = usage
            .pointer("/input_tokens_details/audio_tokens")
            .and_then(Value::as_u64)
            .or(self.audio_input_tokens);
        self.audio_output_tokens = usage
            .pointer("/output_tokens_details/audio_tokens")
            .and_then(Value::as_u64)
            .or(self.audio_output_tokens);
        if let Some(cached) = usage
            .pointer("/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
        {
            self.cached_input_tokens = Some(cached);
        }
        if let Some(image) = usage
            .pointer("/input_tokens_details/image_tokens")
            .and_then(Value::as_u64)
        {
            self.input_image_tokens = Some(image);
        }
        if let Some(count) = usage
            .pointer("/input_tokens_details/cache_write_tokens")
            .or_else(|| usage.get("cache_creation_input_tokens"))
        {
            self.cache_writes.reported_total = count.as_u64();
            self.cache_writes.invalid_total = self.cache_writes.reported_total.is_none();
        }
        if let Some(details) = usage.pointer("/input_tokens_details/cache_write_tokens_details") {
            responses::observe_cache_write_tiers(&mut self.cache_writes, details);
        }
        if let Some(reasoning) = usage
            .pointer("/output_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
        {
            self.reasoning_tokens = Some(reasoning);
        }
        if let Some(image) = usage
            .pointer("/output_tokens_details/image_tokens")
            .and_then(Value::as_u64)
        {
            self.output_image_tokens = Some(image);
        }
    }

    fn snapshot_usage(&self) -> Option<IrUsage> {
        let (input_tokens, output_tokens) = self.tokens.complete()?;
        let written = (!self.cache_writes.invalid_total)
            .then(|| {
                self.cache_writes
                    .reported_total
                    .or_else(|| self.cache_writes.lifetime_total())
            })
            .flatten();
        let has_cache_write_tiers = self.cache_writes.reported_total.is_some()
            || self.cache_writes.invalid_total
            || self.cache_writes.ttl_30m_tokens.is_some()
            || self.cache_writes.ttl_12h_tokens.is_some();
        Some(IrUsage {
            input_tokens,
            output_tokens,
            total_tokens: input_tokens.checked_add(output_tokens),
            cache_read_tokens: self.cached_input_tokens,
            cache_creation_tokens: written,
            cache_creation_5m_tokens: 0,
            cache_creation_1h_tokens: 0,
            cache_write_tiers: has_cache_write_tiers.then_some(self.cache_writes),
            reasoning_tokens: self.reasoning_tokens,
            input_image_tokens: self.input_image_tokens,
            output_image_tokens: self.output_image_tokens,
            audio_input_tokens: self.audio_input_tokens,
            audio_output_tokens: self.audio_output_tokens,
            tool_use_prompt_tokens: None,
            web_search_requests: (!self.search_calls.is_empty())
                .then_some(self.search_calls.len() as u64),
            web_fetch_requests: None,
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
                .and_then(|id| self.item_output_indices.get(id))
                .copied()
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
        let Some(slot) = Self::resolve_explicit_slot(data) else {
            return Vec::new();
        };
        if let Err(msg) = self.ensure_slot_capacity(slot) {
            return self.fail("invalid_response_text", msg);
        }
        let item = data.get("item").unwrap_or(&Value::Null);
        if let Some(id) = item.get("id").and_then(Value::as_str) {
            if !self.item_output_indices.contains_key(id) {
                if self.item_output_indices.len() >= MAX_RECOVERED_PARTS
                    || self.item_index_bytes.saturating_add(id.len()) > MAX_RECOVERED_TEXT_BYTES
                {
                    return self.fail(
                        "invalid_response_text",
                        "response item count exceeded stream limit",
                    );
                }
                self.item_index_bytes += id.len();
                self.item_output_indices.insert(id.to_owned(), slot);
            } else if let Some(entry) = self.item_output_indices.get_mut(id) {
                *entry = slot;
            }
        }

        let item_type = item.get("type").and_then(Value::as_str);

        match item_type {
            Some("reasoning") => {
                let mut out = Vec::new();
                let initial_replay = match self.extract_reasoning_replay(slot, item) {
                    Ok(replay) => replay,
                    Err(msg) => return self.fail("invalid_response_text", msg),
                };
                if let Some(existing) = self.slots.get_mut(&slot) {
                    // Duplicate `output_item.added` on an existing reasoning slot
                    // (e.g. re-sending identical replay material) is a no-op once
                    // replay deduplication passed.
                    if existing.kind == ResponsesSlotKind::Reasoning {
                        if let Some(replay) = initial_replay {
                            existing.emitted_replay = Some(replay.clone());
                            out.push(IrStreamEvent::ReasoningReplay { slot, replay });
                        }
                        return out;
                    }
                }
                self.slots.insert(
                    slot,
                    ResponsesSlotState {
                        kind: ResponsesSlotKind::Reasoning,
                        closed: false,
                        arguments_done: false,
                        arguments_buffer: String::new(),
                        emitted_replay: initial_replay.clone(),
                    },
                );
                out.push(IrStreamEvent::ReasoningStart {
                    slot,
                    replay: initial_replay,
                });
                out
            }
            // xAI server-side search calls (`xs_` / `as_`) fall through to
            // `ResponsesSlotKind::Ignored` so later deltas and done events drop cleanly.
            Some(tool_type @ ("function_call" | "custom_tool_call"))
                if tool_type == "function_call" || !is_server_side_custom_tool_call(item) =>
            {
                let kind = if tool_type == "function_call" {
                    ResponsesSlotKind::FunctionCall
                } else {
                    ResponsesSlotKind::CustomToolCall
                };
                let call_id = item
                    .get("call_id")
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("toolu_0")
                    .to_owned();
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let thought_signature = match self
                    .projection
                    .tool_signature(item.get("thought_signature"))
                {
                    Ok(signature) => signature,
                    Err(error) => return self.fail("invalid_response_text", error.to_string()),
                };
                self.slots.insert(
                    slot,
                    ResponsesSlotState {
                        kind,
                        closed: false,
                        arguments_done: false,
                        arguments_buffer: String::new(),
                        emitted_replay: None,
                    },
                );
                vec![IrStreamEvent::ToolCallStart {
                    slot,
                    call_id,
                    name,
                    thought_signature,
                }]
            }
            Some("tool_search_call") => {
                let call_id = item
                    .get("call_id")
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("toolu_search")
                    .to_owned();
                self.slots.insert(
                    slot,
                    ResponsesSlotState {
                        kind: ResponsesSlotKind::FunctionCall,
                        closed: false,
                        arguments_done: false,
                        arguments_buffer: String::new(),
                        emitted_replay: None,
                    },
                );
                vec![IrStreamEvent::ToolCallStart {
                    slot,
                    call_id,
                    name: TOOL_SEARCH_PROXY_NAME.to_owned(),
                    thought_signature: None,
                }]
            }
            Some("web_search_call") => {
                self.slots.insert(
                    slot,
                    ResponsesSlotState {
                        kind: ResponsesSlotKind::WebSearch,
                        closed: false,
                        arguments_done: false,
                        arguments_buffer: String::new(),
                        emitted_replay: None,
                    },
                );
                Vec::new()
            }
            Some("message") => {
                self.slots.insert(
                    slot,
                    ResponsesSlotState {
                        kind: ResponsesSlotKind::Message,
                        closed: false,
                        arguments_done: false,
                        arguments_buffer: String::new(),
                        emitted_replay: None,
                    },
                );
                vec![IrStreamEvent::TextStart { slot }]
            }
            _ => {
                self.slots.insert(
                    slot,
                    ResponsesSlotState {
                        kind: ResponsesSlotKind::Ignored,
                        closed: true,
                        arguments_done: false,
                        arguments_buffer: String::new(),
                        emitted_replay: None,
                    },
                );
                Vec::new()
            }
        }
    }
}
