//! Item-completion, reasoning-replay extraction, and terminal recovery handlers
//! for [`super::ResponsesStreamIn`].

use std::borrow::Cow;

use serde_json::{Value, json};

use crate::{
    dialects::responses::codec::{custom_arguments, reasoning_text},
    ir::{IrReasoningReplay, IrStopReason, TOOL_SEARCH_PROXY_NAME, stream::IrStreamEvent},
    tools::arguments::{INCOMPLETE, is_unfinished},
    translate::MAX_SSE_EVENT_BYTES,
};

use super::{
    ResponsesSlotKind, ResponsesSlotState, ResponsesStreamIn, is_server_side_custom_tool_call,
};

/// Arguments of a call item in the form the other formats use.
fn call_arguments(item: &Value) -> Cow<'_, str> {
    if let Some(input) = item.get("input").and_then(Value::as_str) {
        return custom_arguments(item, input).into();
    }
    item.get("arguments")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .into()
}

/// Whether the reply ended inside this call.
fn is_cut_off(item: &Value) -> bool {
    matches!(
        item.get("type").and_then(Value::as_str),
        Some("function_call" | "custom_tool_call")
    ) && item.get("status").and_then(Value::as_str) == Some(INCOMPLETE)
        && is_unfinished(&call_arguments(item))
}

impl ResponsesStreamIn {
    pub(super) fn on_item_done(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        if data.get("output_index").is_some() && Self::resolve_explicit_slot(data).is_none() {
            return Vec::new();
        }
        let Ok(slot) = self.resolve_slot(data) else {
            return Vec::new();
        };
        let item = data.get("item").unwrap_or(&Value::Null);
        let mut out = Vec::new();

        if let Some(id) = crate::web_search::responses_search_id(item)
            && let Err(msg) = self.record_search_call(id)
        {
            return self.fail("invalid_response_text", msg);
        }
        let search_text = crate::web_search::responses_search_text(item);
        let search_id = crate::web_search::responses_search_id(item).map(str::to_owned);
        let search_structured = crate::web_search::responses_search_structured(item);

        let kind = self.slots.get(&slot).map(|state| state.kind);
        let already_closed = self.slots.get(&slot).is_some_and(|state| state.closed);

        if kind == Some(ResponsesSlotKind::Ignored) {
            return out;
        }

        if is_cut_off(item) {
            out.extend(self.on_args_cut_off(slot, &call_arguments(item)));
            return out;
        }
        if let Some(arguments) = item.get("arguments").and_then(Value::as_str) {
            out.extend(self.handle_args_done(slot, arguments, true));
            if self.terminal_emitted {
                return out;
            }
        } else if item.get("type").and_then(Value::as_str) == Some("custom_tool_call")
            && let Some(input) = item.get("input").and_then(Value::as_str)
        {
            out.extend(self.handle_custom_input_done(slot, input, true));
            if self.terminal_emitted {
                return out;
            }
        }

        if item.get("type").and_then(Value::as_str) == Some("reasoning")
            || kind == Some(ResponsesSlotKind::Reasoning)
        {
            if !already_closed {
                out.extend(self.recover_reasoning(slot, item));
                if self.terminal_emitted {
                    return out;
                }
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
                        self.slots.insert(
                            slot,
                            ResponsesSlotState {
                                kind: ResponsesSlotKind::Reasoning,
                                closed: true,
                                arguments_done: false,
                                arguments_buffer: String::new(),
                                emitted_replay: Some(replay.clone()),
                            },
                        );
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

        if item.get("type").and_then(Value::as_str) == Some("message")
            && let Some(parts) = item.get("content").and_then(Value::as_array)
        {
            for (content_index, part) in parts.iter().enumerate() {
                out.extend(self.recover_part(slot, content_index, part));
                if self.terminal_emitted {
                    return out;
                }
            }
        }

        if already_closed {
            return out;
        }
        let Some(state) = self.slots.get_mut(&slot) else {
            return out;
        };
        if state.closed {
            return out;
        }
        state.closed = true;
        match state.kind {
            ResponsesSlotKind::FunctionCall => {
                out.push(IrStreamEvent::ToolCallDone {
                    slot,
                    final_arguments: None,
                    close_item: true,
                });
            }
            ResponsesSlotKind::CustomToolCall => {
                let wrapped = if state.arguments_done {
                    None
                } else {
                    Some(json!({ "input": state.arguments_buffer }).to_string())
                };
                if let Some(ref w) = wrapped {
                    out.push(IrStreamEvent::ToolCallArgsDelta {
                        slot,
                        delta: w.clone(),
                    });
                }
                out.push(IrStreamEvent::ToolCallDone {
                    slot,
                    final_arguments: wrapped,
                    close_item: true,
                });
            }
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
            ResponsesSlotKind::Ignored => {}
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

    pub(super) fn on_terminal(&mut self, event_kind: &str, data: &Value) -> Vec<IrStreamEvent> {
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
                for (index, item) in items.iter().enumerate() {
                    let slot = item
                        .get("id")
                        .and_then(Value::as_str)
                        .and_then(|id| self.item_output_indices.get(id))
                        .copied()
                        .unwrap_or(index);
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
                        "function_call" => {
                            if !self.slots.contains_key(&slot) {
                                if let Err(msg) = self.ensure_slot_capacity(slot) {
                                    return self.fail("invalid_response_text", msg);
                                }
                                let call_id = item
                                    .get("call_id")
                                    .or_else(|| item.get("id"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("call_unknown")
                                    .to_owned();
                                let name = item
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_owned();
                                let args = item
                                    .get("arguments")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_owned();
                                if let Err(msg) = self.charge_arguments_bytes(args.len()) {
                                    return self.fail("malformed_tool_arguments", msg);
                                }
                                let thought_signature = match self
                                    .projection
                                    .tool_signature(item.get("thought_signature"))
                                {
                                    Ok(signature) => signature,
                                    Err(error) => {
                                        return self
                                            .fail("invalid_response_text", error.to_string());
                                    }
                                };
                                self.slots.insert(
                                    slot,
                                    ResponsesSlotState {
                                        kind: ResponsesSlotKind::FunctionCall,
                                        closed: true,
                                        arguments_done: true,
                                        arguments_buffer: args.clone(),
                                        emitted_replay: None,
                                    },
                                );
                                out.push(IrStreamEvent::ToolCallStart {
                                    slot,
                                    call_id,
                                    name,
                                    thought_signature,
                                });
                                if is_cut_off(item) {
                                    out.push(IrStreamEvent::ToolCallArgsDelta {
                                        slot,
                                        delta: args,
                                    });
                                    out.push(IrStreamEvent::ToolCallIncomplete { slot });
                                } else {
                                    out.push(IrStreamEvent::ToolCallDone {
                                        slot,
                                        final_arguments: Some(args),
                                        close_item: true,
                                    });
                                }
                            } else if is_cut_off(item) {
                                out.extend(self.on_args_cut_off(slot, &call_arguments(item)));
                            } else if let Some(args) = item
                                .get("arguments")
                                .and_then(Value::as_str)
                                .filter(|args| !args.is_empty())
                                && self.slots.get(&slot).is_some_and(|state| !state.closed)
                            {
                                out.extend(self.handle_args_done(slot, args, true));
                            }
                            if self.terminal_emitted {
                                return out;
                            }
                        }
                        "custom_tool_call" if !is_server_side_custom_tool_call(item) => {
                            if let Some(state) = self.slots.get_mut(&slot) {
                                if state.kind == ResponsesSlotKind::CustomToolCall
                                    && !state.arguments_done
                                    && let Some(terminal_input) =
                                        item.get("input").and_then(Value::as_str)
                                {
                                    if terminal_input.starts_with(&state.arguments_buffer) {
                                        let delta_len =
                                            terminal_input.len() - state.arguments_buffer.len();
                                        if delta_len > 0 {
                                            if let Err(msg) = self.charge_arguments_bytes(delta_len)
                                            {
                                                return self.fail("malformed_tool_arguments", msg);
                                            }
                                            if let Some(state) = self.slots.get_mut(&slot) {
                                                state.arguments_buffer = terminal_input.to_owned();
                                            }
                                        }
                                    } else if !terminal_input.is_empty()
                                        && !state.arguments_buffer.is_empty()
                                    {
                                        return self.fail(
                                            "malformed_tool_arguments",
                                            "terminal custom_tool_call input contradicts streamed deltas",
                                        );
                                    }
                                }
                            } else {
                                if let Err(msg) = self.ensure_slot_capacity(slot) {
                                    return self.fail("invalid_response_text", msg);
                                }
                                let call_id = item
                                    .get("call_id")
                                    .or_else(|| item.get("id"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("call_custom")
                                    .to_owned();
                                let name = item
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_owned();
                                let input = item
                                    .get("input")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default();
                                let wrapped = custom_arguments(item, input);
                                if let Err(msg) = self.charge_arguments_bytes(wrapped.len()) {
                                    return self.fail("malformed_tool_arguments", msg);
                                }
                                self.slots.insert(
                                    slot,
                                    ResponsesSlotState {
                                        kind: ResponsesSlotKind::CustomToolCall,
                                        closed: true,
                                        arguments_done: true,
                                        arguments_buffer: wrapped.clone(),
                                        emitted_replay: None,
                                    },
                                );
                                out.push(IrStreamEvent::ToolCallStart {
                                    slot,
                                    call_id,
                                    name,
                                    thought_signature: None,
                                });
                                out.push(IrStreamEvent::ToolCallArgsDelta {
                                    slot,
                                    delta: wrapped.clone(),
                                });
                                out.push(if is_cut_off(item) {
                                    IrStreamEvent::ToolCallIncomplete { slot }
                                } else {
                                    IrStreamEvent::ToolCallDone {
                                        slot,
                                        final_arguments: Some(wrapped),
                                        close_item: true,
                                    }
                                });
                            }
                        }
                        "tool_search_call" => {
                            if !self.slots.contains_key(&slot) {
                                if let Err(msg) = self.ensure_slot_capacity(slot) {
                                    return self.fail("invalid_response_text", msg);
                                }
                                let call_id = item
                                    .get("call_id")
                                    .or_else(|| item.get("id"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("call_tool_search")
                                    .to_owned();
                                let args = item
                                    .get("arguments")
                                    .and_then(|v| serde_json::to_string(v).ok())
                                    .unwrap_or_else(|| "{}".to_owned());
                                self.slots.insert(
                                    slot,
                                    ResponsesSlotState {
                                        kind: ResponsesSlotKind::FunctionCall,
                                        closed: true,
                                        arguments_done: true,
                                        arguments_buffer: args.clone(),
                                        emitted_replay: None,
                                    },
                                );
                                out.push(IrStreamEvent::ToolCallStart {
                                    slot,
                                    call_id,
                                    name: TOOL_SEARCH_PROXY_NAME.to_owned(),
                                    thought_signature: None,
                                });
                                out.push(IrStreamEvent::ToolCallDone {
                                    slot,
                                    final_arguments: Some(args),
                                    close_item: true,
                                });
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
                                self.slots.insert(
                                    slot,
                                    ResponsesSlotState {
                                        kind: ResponsesSlotKind::Reasoning,
                                        closed: true,
                                        arguments_done: false,
                                        arguments_buffer: String::new(),
                                        emitted_replay: replay.clone(),
                                    },
                                );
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
                                if self.slots.get(&slot).is_some_and(|state| !state.closed) {
                                    out.extend(self.recover_reasoning(slot, item));
                                    if self.terminal_emitted {
                                        return out;
                                    }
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
                            self.slots.insert(
                                slot,
                                ResponsesSlotState {
                                    kind: ResponsesSlotKind::WebSearch,
                                    closed: true,
                                    arguments_done: false,
                                    arguments_buffer: String::new(),
                                    emitted_replay: None,
                                },
                            );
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
            // The provider never finished this call.
            if event_kind == "response.incomplete"
                && let Some(state) = self.slots.get(&slot)
                && state.kind == ResponsesSlotKind::FunctionCall
                && !state.arguments_done
                && is_unfinished(&state.arguments_buffer)
            {
                out.extend(self.on_args_cut_off(slot, ""));
                continue;
            }
            if let Some(state) = self.slots.get_mut(&slot) {
                state.closed = true;
                match state.kind {
                    ResponsesSlotKind::Message => out.push(IrStreamEvent::TextDone {
                        slot,
                        final_text: None,
                        close_item: true,
                    }),
                    ResponsesSlotKind::Reasoning => out.push(IrStreamEvent::ReasoningDone {
                        slot,
                        final_text: None,
                        replay: None,
                        close_item: true,
                    }),
                    ResponsesSlotKind::FunctionCall => out.push(IrStreamEvent::ToolCallDone {
                        slot,
                        final_arguments: None,
                        close_item: true,
                    }),
                    ResponsesSlotKind::CustomToolCall => {
                        let wrapped = if state.arguments_done {
                            None
                        } else {
                            Some(json!({ "input": state.arguments_buffer }).to_string())
                        };
                        if let Some(ref w) = wrapped {
                            out.push(IrStreamEvent::ToolCallArgsDelta {
                                slot,
                                delta: w.clone(),
                            });
                        }
                        out.push(IrStreamEvent::ToolCallDone {
                            slot,
                            final_arguments: wrapped,
                            close_item: true,
                        });
                    }
                    ResponsesSlotKind::WebSearch | ResponsesSlotKind::Ignored => {}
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

        let default_status = if event_kind == "response.incomplete" {
            "incomplete"
        } else {
            "completed"
        };
        let status = response
            .and_then(|r| r.get("status"))
            .and_then(Value::as_str)
            .unwrap_or(default_status);
        let incomplete_reason = response
            .and_then(|r| r.pointer("/incomplete_details/reason"))
            .and_then(Value::as_str);
        let has_tool = self.slots.values().any(|s| {
            matches!(
                s.kind,
                ResponsesSlotKind::FunctionCall | ResponsesSlotKind::CustomToolCall
            )
        });
        let reason = if status == "incomplete" && incomplete_reason == Some("content_filter") {
            IrStopReason::ContentFilter
        } else if status == "incomplete" {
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
