//! Slot closing and terminal envelope emission for [`super::ResponsesStreamOut`].

use serde_json::{Value, json};

use crate::{
    dialects::responses::codec::encode_responses_usage,
    ir::{
        IrReasoningReplay, IrStopReason, RestoredResponsesTool, extract_custom_tool_call_input,
        restored_tool_output_item, stream::OutboundSseFrame,
    },
};

use super::{OpenResponsesSlot, ResponsesStreamOut};

impl ResponsesStreamOut {
    pub(super) fn close_slot(&mut self, slot: usize) -> Vec<OutboundSseFrame> {
        self.close_slot_with_status(slot, false)
    }

    pub(super) fn close_slot_with_status(
        &mut self,
        slot: usize,
        failed: bool,
    ) -> Vec<OutboundSseFrame> {
        let Some(open) = self.open_slots.remove(&slot) else {
            return Vec::new();
        };
        let item_status = if failed { "incomplete" } else { "completed" };
        let mut out = Vec::new();
        match open {
            OpenResponsesSlot::Message {
                output_index,
                item_id,
                text_part_open,
                text_part_index,
                text,
                annotations,
                logprobs,
                refusal_part_open,
                refusal_part_index,
                refusal,
            } => {
                let mut content = Vec::new();
                if text_part_open || refusal.is_empty() {
                    if !text_part_open {
                        out.push(self.event(
                            "response.content_part.added",
                            json!({
                                "type": "response.content_part.added",
                                "item_id": item_id,
                                "output_index": output_index,
                                "content_index": text_part_index,
                                "part": {
                                    "type": "output_text",
                                    "text": "",
                                    "annotations": [],
                                },
                            }),
                        ));
                    }
                    let done = json!({
                        "type": "response.output_text.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": text_part_index,
                        "text": text,
                        "logprobs": logprobs.clone().unwrap_or_default(),
                    });
                    let mut part = json!({
                        "type": "output_text",
                        "text": text,
                        "annotations": annotations,
                    });
                    if let Some(entries) = &logprobs {
                        part["logprobs"] = Value::Array(entries.clone());
                    }
                    out.push(self.event("response.output_text.done", done));
                    out.push(self.event(
                        "response.content_part.done",
                        json!({
                            "type": "response.content_part.done",
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": text_part_index,
                            "part": part.clone(),
                        }),
                    ));
                    content.push(part);
                }
                if refusal_part_open {
                    out.push(self.event(
                        "response.refusal.done",
                        json!({
                            "type": "response.refusal.done",
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": refusal_part_index,
                            "refusal": refusal,
                        }),
                    ));
                    let part = json!({ "type": "refusal", "refusal": refusal });
                    out.push(self.event(
                        "response.content_part.done",
                        json!({
                            "type": "response.content_part.done",
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": refusal_part_index,
                            "part": part.clone(),
                        }),
                    ));
                    if refusal_part_index == 0 {
                        content.insert(0, part);
                    } else {
                        content.push(part);
                    }
                }
                let item = json!({
                    "type": "message",
                    "id": item_id,
                    "role": "assistant",
                    "status": item_status,
                    "content": content,
                });
                self.completed_items
                    .push((output_index, slot, item.clone()));
                out.push(self.event(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "output_index": output_index,
                        "item": item,
                    }),
                ));
            }
            OpenResponsesSlot::Reasoning {
                output_index,
                item_id,
                part_added,
                summary,
                replay,
            } => {
                if part_added {
                    out.push(self.event(
                        "response.reasoning_summary_text.done",
                        json!({
                            "type": "response.reasoning_summary_text.done",
                            "item_id": item_id,
                            "output_index": output_index,
                            "summary_index": 0,
                            "text": summary,
                        }),
                    ));
                    out.push(self.event(
                        "response.reasoning_summary_part.done",
                        json!({
                            "type": "response.reasoning_summary_part.done",
                            "item_id": item_id,
                            "output_index": output_index,
                            "summary_index": 0,
                            "part": { "type": "summary_text", "text": summary },
                        }),
                    ));
                }
                let mut item = json!({
                    "type": "reasoning",
                    "id": item_id,
                    "summary": [{ "type": "summary_text", "text": summary }],
                });
                if let Some(replay) = &replay {
                    apply_replay_to_responses_item(&mut item, replay);
                }
                self.completed_items
                    .push((output_index, slot, item.clone()));
                out.push(self.event(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "output_index": output_index,
                        "item": item,
                    }),
                ));
            }
            OpenResponsesSlot::ToolCall {
                output_index,
                item_id,
                call_id,
                name,
                restored,
                thought_signature,
                arguments,
                deltas_emitted,
            } => {
                if !failed {
                    match &restored {
                        RestoredResponsesTool::Custom { name: custom_name } => {
                            let input = extract_custom_tool_call_input(&arguments);
                            if !input.is_empty() {
                                out.push(self.event(
                                    "response.custom_tool_call_input.delta",
                                    json!({
                                        "type": "response.custom_tool_call_input.delta",
                                        "item_id": item_id,
                                        "output_index": output_index,
                                        "delta": input,
                                    }),
                                ));
                            }
                            out.push(self.event(
                                "response.custom_tool_call_input.done",
                                json!({
                                    "type": "response.custom_tool_call_input.done",
                                    "item_id": item_id,
                                    "call_id": call_id,
                                    "name": custom_name,
                                    "output_index": output_index,
                                    "input": input,
                                }),
                            ));
                        }
                        RestoredResponsesTool::ToolSearch => {}
                        RestoredResponsesTool::Function {
                            name: restored_name,
                            ..
                        } => {
                            if !deltas_emitted && !arguments.is_empty() {
                                out.push(self.event(
                                    "response.function_call_arguments.delta",
                                    json!({
                                        "type": "response.function_call_arguments.delta",
                                        "item_id": item_id,
                                        "output_index": output_index,
                                        "delta": arguments,
                                    }),
                                ));
                            }
                            out.push(self.event(
                                "response.function_call_arguments.done",
                                json!({
                                    "type": "response.function_call_arguments.done",
                                    "item_id": item_id,
                                    "name": restored_name,
                                    "output_index": output_index,
                                    "arguments": arguments,
                                }),
                            ));
                        }
                    }
                }
                let mut item = restored_tool_output_item(
                    &self.return_context,
                    &name,
                    item_id,
                    &call_id,
                    arguments,
                    item_status,
                );
                if let Some(sig) = thought_signature {
                    item["thought_signature"] = json!(sig);
                }
                self.completed_items
                    .push((output_index, slot, item.clone()));
                out.push(self.event(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "output_index": output_index,
                        "item": item,
                    }),
                ));
            }
        }
        out
    }

    fn close_all_open(&mut self) -> Vec<OutboundSseFrame> {
        self.close_all_open_with_status(false)
    }

    fn close_all_open_failed(&mut self) -> Vec<OutboundSseFrame> {
        self.close_all_open_with_status(true)
    }

    fn close_all_open_with_status(&mut self, failed: bool) -> Vec<OutboundSseFrame> {
        let mut slots: Vec<(u64, usize)> = self
            .open_slots
            .iter()
            .map(|(slot, open)| (open.output_index(), *slot))
            .collect();
        slots.sort_unstable();
        let mut out = Vec::new();
        for (_, slot) in slots {
            out.extend(self.close_slot_with_status(slot, failed));
        }
        out
    }

    fn drain_sorted_output(&mut self) -> Vec<Value> {
        let mut items = std::mem::take(&mut self.completed_items);
        items.sort_by_key(|(idx, _, _)| *idx);
        items.into_iter().map(|(_, _, item)| item).collect()
    }

    pub(super) fn on_finish(&mut self, reason: IrStopReason) -> Vec<OutboundSseFrame> {
        let mut out = self.ensure_created();
        out.extend(self.close_all_open());
        self.terminal_sent = true;

        let (status, incomplete_reason) = match reason {
            IrStopReason::ContentFilter => ("incomplete", Some("content_filter")),
            IrStopReason::MaxTokens => ("incomplete", Some("max_output_tokens")),
            IrStopReason::PauseTurn => ("incomplete", Some("pause_turn")),
            IrStopReason::EndTurn | IrStopReason::ToolUse | IrStopReason::Compaction => {
                ("completed", None)
            }
            IrStopReason::Failed => ("failed", None),
        };
        let mut response = self.response_envelope(status);
        response["output"] = Value::Array(self.drain_sorted_output());
        if let Some(usage) = self.usage.take() {
            response["usage"] = encode_responses_usage(&usage, true);
        }
        if let Some(service_tier) = self.service_tier.take() {
            response["service_tier"] = Value::String(service_tier);
        }
        if let Some(reason) = incomplete_reason {
            response["incomplete_details"] = json!({ "reason": reason });
        }
        let terminal_event = if status == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        out.push(self.event(
            terminal_event,
            json!({
                "type": terminal_event,
                "response": response,
            }),
        ));
        out
    }

    pub(super) fn on_failed(
        &mut self,
        code: Option<String>,
        message: String,
        raw_error: Option<Value>,
    ) -> Vec<OutboundSseFrame> {
        let mut out = self.ensure_created();
        out.extend(self.close_all_open_failed());
        self.terminal_sent = true;
        let mut response = self.response_envelope("failed");
        response["output"] = Value::Array(self.drain_sorted_output());
        if let Some(usage) = self.usage.take() {
            response["usage"] = encode_responses_usage(&usage, true);
        }
        if let Some(service_tier) = self.service_tier.take() {
            response["service_tier"] = Value::String(service_tier);
        }
        response["error"] = raw_error.unwrap_or_else(|| {
            json!({
                "code": code.unwrap_or_else(|| "upstream_error".to_owned()),
                "message": message,
            })
        });
        out.push(self.event(
            "response.failed",
            json!({
                "type": "response.failed",
                "response": response,
            }),
        ));
        out
    }
}

pub(super) fn apply_replay_to_responses_item(item: &mut Value, replay: &IrReasoningReplay) {
    match replay {
        IrReasoningReplay::AnthropicSignature(sig) | IrReasoningReplay::ResponsesEncrypted(sig) => {
            if !sig.is_empty() {
                item["encrypted_content"] = json!(sig);
            }
        }
        IrReasoningReplay::GeminiSignature(sig) => {
            if !sig.is_empty() {
                item["encrypted_content"] = json!(crate::reasoning::encode_gemini_signature(sig));
            }
        }
        IrReasoningReplay::ChatDetails(details) => {
            item["encrypted_content"] = json!(crate::reasoning::encode_replay(details));
        }
    }
}
