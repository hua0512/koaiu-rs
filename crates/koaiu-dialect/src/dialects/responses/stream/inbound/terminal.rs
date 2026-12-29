//! Item-completion, reasoning-replay extraction, and terminal recovery handlers
//! for [`super::ResponsesStreamIn`].

use serde_json::Value;

use crate::{
    dialects::responses::{codec::reasoning_text, terminal::ResponsesTerminalKind},
    ir::{IrReasoningReplay, IrStopReason, stream::IrStreamEvent},
    translate::MAX_SSE_EVENT_BYTES,
};

use super::{
    ResponsesSlotKind, ResponsesSlotState, ResponsesStreamIn,
    calls::{Shown, call_kind},
};

impl ResponsesStreamIn {
    pub(super) fn on_item_done(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        let item = data.get("item").unwrap_or(&Value::Null);
        if self.is_call_event(data, item) {
            let outcome = self.on_call_item(Shown::Done, data, item);
            return self.settle(outcome);
        }
        if data.get("output_index").is_some() && Self::resolve_explicit_slot(data).is_none() {
            return Vec::new();
        }
        let own_id = item.get("id").and_then(Value::as_str);
        let known = own_id.and_then(|id| self.item_ids.get(id));
        let slot = match (data.get("output_index"), known) {
            (None, Some(slot)) => slot,
            _ => match self.resolve_slot(data) {
                Ok(slot) => slot,
                Err(_) => return Vec::new(),
            },
        };
        let kind = self.slots.get(&slot).map(|state| state.kind);
        let own_type = item.get("type").and_then(Value::as_str);
        if kind.is_none() && !matches!(own_type, Some("message" | "reasoning" | "web_search_call"))
        {
            // An item that shows nothing here still has its place.
            return self.on_item_added(data);
        }
        if let Some(id) = own_id.filter(|id| !id.is_empty())
            && let Err(msg) = self.bind_item(id, slot)
        {
            return self.fail("invalid_response_text", msg);
        }
        let mut out = Vec::new();

        if let Some(id) = crate::web_search::responses_search_id(item)
            && let Err(msg) = self.record_search_call(id)
        {
            return self.fail("invalid_response_text", msg);
        }
        let search_text = crate::web_search::responses_search_text(item);
        let search_id = crate::web_search::responses_search_id(item).map(str::to_owned);
        let search_structured = crate::web_search::responses_search_structured(item);

        let already_closed = self.slots.get(&slot).is_some_and(|state| state.closed);

        if kind == Some(ResponsesSlotKind::Ignored) {
            return out;
        }

        if own_type == Some("reasoning") || kind == Some(ResponsesSlotKind::Reasoning) {
            self.has_unnamed_thoughts |= data.get("output_index").is_none() && known.is_none();
            let text = self.recover_reasoning(slot, item);
            if self.terminal_emitted {
                return text;
            }
            // The client already has the end of a closed item.
            if !already_closed {
                out.extend(text);
            }
            match self.extract_reasoning_replay(slot, item) {
                Ok(Some(replay)) => {
                    if let Some(state) = self.slots.get_mut(&slot) {
                        state.emitted_replay = Some(replay.clone());
                        if !state.closed {
                            state.closed = true;
                            out.push(IrStreamEvent::ReasoningDone {
                                slot,
                                final_text: None,
                                replay: Some(replay),
                                close_item: true,
                            });
                        } else {
                            out.push(IrStreamEvent::ReasoningReplay { slot, replay });
                        }
                    } else {
                        if let Err(msg) = self.ensure_slot_capacity(slot) {
                            return self.fail("invalid_response_text", msg);
                        }
                        let mut state = ResponsesSlotState::new(ResponsesSlotKind::Reasoning);
                        state.closed = true;
                        state.emitted_replay = Some(replay.clone());
                        self.slots.insert(slot, state);
                        out.push(IrStreamEvent::ReasoningReplay { slot, replay });
                    }
                    return out;
                }
                Ok(None) => {
                    if let Some(state) = self.slots.get_mut(&slot)
                        && !state.closed
                    {
                        state.closed = true;
                        out.push(IrStreamEvent::ReasoningDone {
                            slot,
                            final_text: None,
                            replay: None,
                            close_item: true,
                        });
                    }
                    return out;
                }
                Err(msg) => return self.fail("invalid_response_text", msg),
            }
        }

        if own_type == Some("message")
            && let Some(parts) = item.get("content").and_then(Value::as_array)
        {
            for (content_index, part) in parts.iter().enumerate() {
                out.extend(self.recover_part(slot, content_index, part));
                if self.terminal_emitted {
                    return out;
                }
            }
        }

        let Some(state) = self.slots.get_mut(&slot) else {
            return out;
        };
        state.is_announced = true;
        if already_closed || state.closed {
            return out;
        }
        state.closed = true;
        match state.kind {
            ResponsesSlotKind::WebSearch => {
                let (query, hits) = search_structured.unwrap_or((None, Vec::new()));
                out.push(IrStreamEvent::WebSearch {
                    slot,
                    id: search_id,
                    query,
                    hits,
                    failed: crate::web_search::responses_search_failed(item),
                    rendered_text: search_text,
                });
            }
            ResponsesSlotKind::Message => {
                out.push(IrStreamEvent::TextDone {
                    slot,
                    final_text: None,
                    close_item: true,
                    is_unfinished: false,
                });
            }
            ResponsesSlotKind::Reasoning => {
                out.push(IrStreamEvent::ReasoningDone {
                    slot,
                    final_text: None,
                    replay: None,
                    close_item: true,
                });
            }
            // Calls have their own rules.
            ResponsesSlotKind::FunctionCall
            | ResponsesSlotKind::CustomToolCall
            | ResponsesSlotKind::ServerCall
            | ResponsesSlotKind::Ignored => {}
        }
        out
    }

    pub(super) fn extract_reasoning_replay(
        &mut self,
        slot: usize,
        item: &Value,
    ) -> std::result::Result<Option<IrReasoningReplay>, String> {
        let encrypted = item
            .get("encrypted_content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let has_raw_details_key = item.get("reasoning_details").is_some();
        let raw_details = item.get("reasoning_details").filter(|v| !v.is_null());

        let candidate = if let Some(encoded) = encrypted {
            if let Some(details) =
                crate::reasoning::decode_replay_with_limit(encoded, self.text_limit)
                    .map_err(|e| e.to_string())?
            {
                if has_raw_details_key {
                    return Err("reasoning item carries conflicting replay fields".to_owned());
                }
                Some(IrReasoningReplay::ChatDetails(details))
            } else if let Some(sig) =
                crate::reasoning::decode_gemini_signature(encoded).map_err(|e| e.to_string())?
            {
                if has_raw_details_key {
                    return Err("reasoning item carries conflicting replay fields".to_owned());
                }
                Some(IrReasoningReplay::GeminiSignature(sig))
            } else if let Some(details) = raw_details {
                Some(IrReasoningReplay::ChatDetails(details.clone()))
            } else {
                Some(IrReasoningReplay::ResponsesEncrypted(encoded.to_owned()))
            }
        } else {
            raw_details.map(|details| IrReasoningReplay::ChatDetails(details.clone()))
        };

        let Some(candidate) = candidate else {
            return Ok(None);
        };

        if let Some(delivered) = self
            .slots
            .get(&slot)
            .and_then(|state| state.emitted_replay.as_ref())
        {
            if delivered == &candidate {
                return Ok(None);
            }
            return Err("completed opaque reasoning contradicts emitted material".to_owned());
        }

        match &candidate {
            IrReasoningReplay::ChatDetails(details) => {
                crate::reasoning::validate_reasoning_details(details, self.text_limit)
                    .map_err(|e| e.to_string())?;
                let materials = crate::reasoning::opaque_reasoning_materials(details).count();
                let bytes = crate::reasoning::opaque_reasoning_materials(details)
                    .map(|value| {
                        serde_json::to_vec(value)
                            .expect("JSON details serialize")
                            .len()
                    })
                    .sum::<usize>();
                if self.delivered_opaque_bytes.saturating_add(bytes)
                    > koaiu_protocol::MAX_OPAQUE_REASONING_BYTES
                    || self.delivered_opaque_materials.saturating_add(materials)
                        > koaiu_protocol::MAX_OPAQUE_REASONING_MATERIALS
                {
                    return Err("opaque reasoning exceeds continuation bounds".to_owned());
                }
                self.delivered_opaque_bytes += bytes;
                self.delivered_opaque_materials += materials;
            }
            IrReasoningReplay::GeminiSignature(sig)
            | IrReasoningReplay::ResponsesEncrypted(sig)
            | IrReasoningReplay::AnthropicSignature(sig) => {
                if self.delivered_signature_bytes.saturating_add(sig.len()) > MAX_SSE_EVENT_BYTES {
                    return Err("reasoning signature exceeded stream byte limit".to_owned());
                }
                self.delivered_signature_bytes += sig.len();
            }
        }
        Ok(Some(candidate))
    }

    /// The reply was completed or cut short. A failure never gets here.
    pub(super) fn on_terminal(
        &mut self,
        end: ResponsesTerminalKind,
        data: &Value,
    ) -> Vec<IrStreamEvent> {
        let is_cut_short = end == ResponsesTerminalKind::Incomplete;
        let response = data.get("response");
        let mut out = Vec::new();
        if let Some(response) = response {
            if let Some(id) = response
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                self.response_id = id.to_owned();
            }
            if let Some(model) = response
                .get("model")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                self.model = model.to_owned();
            }
            if !self.started {
                self.started = true;
                out.push(IrStreamEvent::Start {
                    id: self.response_id.clone(),
                    model: self.model.clone(),
                    created_at: self.created_at,
                    service_tier: self.service_tier.clone(),
                });
            }

            if let Some(items) = response.get("output").and_then(Value::as_array) {
                let known = self.known_slots(items);
                let mut taken = known.iter().flatten().copied().collect();
                for (index, (item, known)) in items.iter().zip(known).enumerate() {
                    let slot = known.unwrap_or(index);
                    let is_call = |state: &ResponsesSlotState| state.kind.is_call();
                    if call_kind(item).is_some()
                        || known.is_some() && self.slots.get(&slot).is_some_and(is_call)
                    {
                        let outcome =
                            self.on_last_call(item, index, known, &mut taken, is_cut_short);
                        let events = self.settle(outcome);
                        if self.terminal_emitted {
                            return events;
                        }
                        out.extend(events);
                        continue;
                    }
                    if let Some(id) = crate::web_search::responses_search_id(item)
                        && let Err(msg) = self.record_search_call(id)
                    {
                        return self.fail("invalid_response_text", msg);
                    }
                    match item.get("type").and_then(Value::as_str).unwrap_or_default() {
                        "message" => {
                            if let Some(parts) = item.get("content").and_then(Value::as_array) {
                                for (content_index, part) in parts.iter().enumerate() {
                                    out.extend(self.recover_part(slot, content_index, part));
                                    if self.terminal_emitted {
                                        return out;
                                    }
                                }
                            }
                        }
                        "reasoning" => {
                            let replay = match self.extract_reasoning_replay(slot, item) {
                                Ok(replay) => replay,
                                Err(msg) => return self.fail("invalid_response_text", msg),
                            };
                            if !self.slots.contains_key(&slot) {
                                if let Err(msg) = self.ensure_slot_capacity(slot) {
                                    return self.fail("invalid_response_text", msg);
                                }
                                let text = reasoning_text(item);
                                let mut state =
                                    ResponsesSlotState::new(ResponsesSlotKind::Reasoning);
                                state.closed = true;
                                state.emitted_replay.clone_from(&replay);
                                self.slots.insert(slot, state);
                                out.push(IrStreamEvent::ReasoningStart {
                                    slot,
                                    replay: match &replay {
                                        Some(IrReasoningReplay::ChatDetails(_)) => replay.clone(),
                                        _ => None,
                                    },
                                });
                                if !text.is_empty() {
                                    out.push(IrStreamEvent::ReasoningDelta { slot, text });
                                }
                                out.push(IrStreamEvent::ReasoningDone {
                                    slot,
                                    final_text: None,
                                    replay,
                                    close_item: true,
                                });
                            } else {
                                let is_open =
                                    self.slots.get(&slot).is_some_and(|state| !state.closed);
                                let text = self.recover_reasoning(slot, item);
                                if self.terminal_emitted {
                                    return text;
                                }
                                if is_open {
                                    out.extend(text);
                                }
                                if let Some(replay) = replay
                                    && let Some(state) = self.slots.get_mut(&slot)
                                {
                                    state.emitted_replay = Some(replay.clone());
                                    out.push(IrStreamEvent::ReasoningReplay { slot, replay });
                                }
                            }
                        }
                        "web_search_call" if !self.slots.contains_key(&slot) => {
                            if let Err(msg) = self.ensure_slot_capacity(slot) {
                                return self.fail("invalid_response_text", msg);
                            }
                            let mut state = ResponsesSlotState::new(ResponsesSlotKind::WebSearch);
                            state.closed = true;
                            self.slots.insert(slot, state);
                            let (query, hits) =
                                crate::web_search::responses_search_structured(item)
                                    .unwrap_or((None, Vec::new()));
                            out.push(IrStreamEvent::WebSearch {
                                slot,
                                id: crate::web_search::responses_search_id(item).map(str::to_owned),
                                query,
                                hits,
                                failed: crate::web_search::responses_search_failed(item),
                                rendered_text: crate::web_search::responses_search_text(item),
                            });
                        }
                        _ => {}
                    }
                }
            }
        }

        // Close any still-open slots deterministically.
        let mut open_slots: Vec<usize> = self
            .slots
            .iter()
            .filter(|(_, state)| !state.closed)
            .map(|(slot, _)| *slot)
            .collect();
        open_slots.sort_unstable();
        for slot in open_slots {
            let kind = self.slots.get(&slot).map(|state| state.kind);
            if let Some(ResponsesSlotKind::FunctionCall | ResponsesSlotKind::CustomToolCall) = kind
            {
                let outcome = self.end_call(slot, is_cut_short);
                let events = self.settle(outcome);
                if self.terminal_emitted {
                    return events;
                }
                out.extend(events);
                continue;
            }
            if let Some(state) = self.slots.get_mut(&slot) {
                state.closed = true;
                match state.kind {
                    ResponsesSlotKind::Message => out.push(IrStreamEvent::TextDone {
                        slot,
                        final_text: None,
                        close_item: true,
                        is_unfinished: false,
                    }),
                    ResponsesSlotKind::Reasoning => out.push(IrStreamEvent::ReasoningDone {
                        slot,
                        final_text: None,
                        replay: None,
                        close_item: true,
                    }),
                    ResponsesSlotKind::FunctionCall
                    | ResponsesSlotKind::CustomToolCall
                    | ResponsesSlotKind::ServerCall
                    | ResponsesSlotKind::WebSearch
                    | ResponsesSlotKind::Ignored => {}
                }
            }
        }

        self.capture_usage(response.and_then(|r| r.get("usage")));
        if let Some(usage) = self.snapshot_usage() {
            out.push(IrStreamEvent::Usage(usage));
        } else if self.emit_search_usage && !self.search_calls.is_empty() {
            // Messages still carries independent server-tool usage without token counters.
            out.push(IrStreamEvent::Usage(crate::ir::IrUsage {
                web_search_requests: Some(self.search_calls.len() as u64),
                ..Default::default()
            }));
        }

        let incomplete_reason = response
            .and_then(|r| r.pointer("/incomplete_details/reason"))
            .and_then(Value::as_str);
        // An unfinished call is no reason to run tools.
        let has_tool = self.slots.values().any(|state| state.call.is_whole);
        let reason = if is_cut_short && incomplete_reason == Some("content_filter") {
            IrStopReason::ContentFilter
        } else if is_cut_short {
            IrStopReason::MaxTokens
        } else if has_tool {
            IrStopReason::ToolUse
        } else {
            IrStopReason::EndTurn
        };

        self.terminal_emitted = true;
        self.clear_buffers();
        out.push(IrStreamEvent::Finish { reason });
        out
    }
}
