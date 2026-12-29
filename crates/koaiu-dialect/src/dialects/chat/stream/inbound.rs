//! OpenAI Chat Completions SSE → [`crate::ir::stream::IrStreamEvent`] decoder.

use std::{borrow::Cow, collections::BTreeMap};

use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::{
    Dialect, DialectError, Result,
    diagnostics::{ConversionCode, ConversionDiagnostic},
    dialects::{
        chat::{
            ThinkTagSplitter, chat_choice_error,
            codec::{chat_reasoning_text, non_empty_arguments, normalize_chat_annotation},
            response,
        },
        responses,
    },
    ir::{
        IrAnnotation, IrReasoningReplay, IrStopReason, ReturnContext,
        stream::{
            EmptySeqOrNull, FastDeltaFacts, IrStreamEvent, NonNullU64, OutboundStream, Presence,
            SingleItem,
        },
    },
    sse::SseEvent,
    tools::arguments::{argument_text, is_unfinished},
    translate::MAX_SSE_EVENT_BYTES,
    usage::{self, Readings},
};

use super::MAX_CHAT_STREAM_SLOTS;

const MAX_REASONING_ITEMS: usize = 128;

#[derive(Debug)]
struct StreamChatToolCall {
    slot: usize,
    /// As the upstream sent it. Empty if it did not.
    id: String,
    name: String,
    arguments: String,
    is_custom: bool,
    announced: bool,
}

impl StreamChatToolCall {
    fn announce(&mut self, force: bool, out: &mut Vec<IrStreamEvent>) {
        if self.announced || (!force && self.name.is_empty()) {
            return;
        }
        self.announced = true;
        out.push(IrStreamEvent::ToolCallStart {
            slot: self.slot,
            call_id: self.id.clone(),
            name: self.name.clone(),
            thought_signature: None,
        });
        if !self.arguments.is_empty() && !self.is_custom {
            out.push(IrStreamEvent::ToolCallArgsDelta {
                slot: self.slot,
                delta: self.arguments.clone(),
            });
        }
    }
}

#[derive(Debug)]
pub(crate) struct ChatStreamIn {
    target: Dialect,
    return_context: ReturnContext,
    model_override: Option<String>,
    created_sent: bool,
    completed_sent: bool,
    next_slot: usize,
    reasoning_slot: Option<usize>,
    /// Reasoning can continue after a part of the answer, as a new item.
    reasoning_items: usize,
    think_tags: ThinkTagSplitter,
    message_slot: Option<usize>,
    tool_calls: BTreeMap<u64, StreamChatToolCall>,
    /// The only call came in the legacy field `function_call`.
    is_legacy_call: bool,
    accumulated_bytes: usize,
    finish_reason: Option<IrStopReason>,
    source_done: bool,
    error: Option<Value>,
    usage: Readings,
    service_tier: Option<String>,
    reasoning_details: crate::reasoning::ReasoningAssembler,
}

impl ChatStreamIn {
    #[must_use]
    pub(crate) fn new(
        target: Dialect,
        model_override: Option<String>,
        return_context: ReturnContext,
    ) -> Self {
        Self {
            target,
            return_context,
            model_override: model_override.filter(|model| !model.is_empty()),
            created_sent: false,
            completed_sent: false,
            next_slot: 0,
            reasoning_slot: None,
            reasoning_items: 0,
            think_tags: ThinkTagSplitter::default(),
            message_slot: None,
            tool_calls: BTreeMap::new(),
            is_legacy_call: false,
            accumulated_bytes: 0,
            finish_reason: None,
            source_done: false,
            error: None,
            usage: Readings::default(),
            service_tier: None,
            reasoning_details: crate::reasoning::ReasoningAssembler::default(),
        }
    }

    pub(crate) fn mark_source_done(&mut self) {
        self.source_done = true;
    }

    pub(crate) fn push(&mut self, event: &SseEvent) -> Result<Vec<IrStreamEvent>> {
        if self.completed_sent {
            return Ok(Vec::new());
        }
        if let Some(error) = chat_choice_error(&event.data) {
            self.error.get_or_insert(error);
        }
        if let Some(usage) = event.data.get("usage").filter(|u| !u.is_null()) {
            self.usage.observe(usage::CHAT, usage);
        }
        let mut tier_update = None;
        if let Some(tier) = event
            .data
            .get("service_tier")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            && self.service_tier.as_deref() != Some(tier)
        {
            self.service_tier = Some(tier.to_owned());
            if self.created_sent {
                tier_update = Some(tier.to_owned());
            }
        }

        let mut out = self.ensure_created(&event.data);
        if let Some(tier) = tier_update {
            out.push(IrStreamEvent::ServiceTier(tier));
        }
        let Some(choices) = event.data.get("choices").and_then(Value::as_array) else {
            return Ok(out);
        };
        let Some(choice) = choices.first() else {
            return Ok(out);
        };
        if choices.len() > 1
            || choice
                .get("index")
                .and_then(Value::as_u64)
                .is_some_and(|index| index != 0)
        {
            return Err(DialectError::UnexpectedShape(
                "Chat Completions multiple choices have no Responses equivalent",
            ));
        }
        // The trailer may repeat the terminal or supply usage, never reopen a choice.
        if let Some(reason) = self.finish_reason {
            if let Some(error) = chat_choice_error(choice) {
                self.error.get_or_insert(error);
            } else if choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .is_some_and(|value| !value.is_empty() && response::finish_reason(value) != reason)
                || choice
                    .get("delta")
                    .and_then(Value::as_object)
                    .is_some_and(|delta| {
                        delta.values().any(|value| match value {
                            Value::Null => false,
                            Value::String(s) => !s.is_empty(),
                            Value::Array(a) => !a.is_empty(),
                            _ => true,
                        })
                    })
            {
                return Err(DialectError::UnexpectedShape(
                    "Chat choice changed after finish_reason",
                ));
            }
            return Ok(out);
        }
        self.push_choice(choice, &mut out)?;
        Ok(out)
    }

    pub(crate) fn try_push_raw_delta(
        &mut self,
        _event_name: Option<&str>,
        json: &str,
        outbound: &mut OutboundStream,
        out: &mut Vec<u8>,
    ) -> Result<Option<FastDeltaFacts>> {
        if !self.created_sent
            || self.completed_sent
            || self.finish_reason.is_some()
            || self.error.is_some()
        {
            return Ok(None);
        }
        let Ok(frame) = serde_json::from_str::<RawChatDeltaFrame<'_>>(json) else {
            return Ok(None);
        };
        if let Some(tier) = frame.service_tier.as_deref().filter(|s| !s.is_empty())
            && self.service_tier.as_deref() != Some(tier)
        {
            return Ok(None);
        }
        let choice = frame.choices.0;
        if choice.index.0.is_some_and(|index| index != 0)
            || choice
                .finish_reason
                .as_deref()
                .is_some_and(|reason| !reason.is_empty())
        {
            return Ok(None);
        }
        let Some(delta) = choice.delta else {
            return Ok(Some(FastDeltaFacts::None));
        };
        if !delta.reasoning_details.is_absent()
            || delta.refusal.as_deref().is_some_and(|s| !s.is_empty())
        {
            return Ok(None);
        }
        let reasoning = delta
            .reasoning_content
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| delta.reasoning.as_deref().filter(|s| !s.is_empty()))
            .unwrap_or_default();
        let content = delta.content.as_deref().unwrap_or_default();

        // Pre-validate every tool call entry and total byte budget before mutating state.
        let mut tool_bytes = 0usize;
        if let Some(tool_calls) = delta.tool_calls.as_deref() {
            if self.is_legacy_call && !tool_calls.is_empty() {
                return Ok(None);
            }
            for tool_call in tool_calls {
                if !tool_call.custom.is_absent() {
                    return Ok(None);
                }
                if tool_call
                    .call_type
                    .as_deref()
                    .is_some_and(|kind| kind != "function")
                {
                    return Ok(None);
                }
                let Some(index) = tool_call.index else {
                    return Ok(None);
                };
                let Some(stored) = self.tool_calls.get(&index) else {
                    return Ok(None);
                };
                if !stored.announced || stored.is_custom {
                    return Ok(None);
                }
                if let Some(id) = tool_call.id.as_deref().filter(|s| !s.is_empty())
                    && id != stored.id
                {
                    return Ok(None);
                }
                if let Some(func) = tool_call.function.as_ref() {
                    if func.name.as_deref().is_some_and(|s| !s.is_empty()) {
                        return Ok(None);
                    }
                    if let Some(args) = func.arguments.as_deref() {
                        tool_bytes = tool_bytes.saturating_add(args.len());
                    }
                }
            }
        }
        let total_bytes = reasoning
            .len()
            .saturating_add(content.len())
            .saturating_add(tool_bytes);
        if self.accumulated_bytes.saturating_add(total_bytes) > MAX_SSE_EVENT_BYTES {
            return Ok(None);
        }

        let mut events = Vec::new();
        if !reasoning.is_empty() {
            self.think_tags.disable();
            self.push_reasoning_text(reasoning, &mut events)?;
        }
        if !content.is_empty() {
            if self.think_tags.is_passthrough() {
                self.push_content_text(content.to_owned(), None, &mut events);
            } else {
                let parts = self.think_tags.push(content);
                if !parts.reasoning.is_empty() {
                    self.push_reasoning_text(&parts.reasoning, &mut events)?;
                }
                if !parts.text.is_empty() {
                    self.push_content_text(parts.text, None, &mut events);
                }
            }
        }
        if let Some(tool_calls) = delta.tool_calls.as_deref() {
            for tool_call in tool_calls {
                let index = tool_call.index.expect("pre-validated tool index");
                let args = tool_call
                    .function
                    .as_ref()
                    .and_then(|func| func.arguments.as_deref())
                    .unwrap_or_default();
                self.charge_bytes(args.len())?;
                let call = self
                    .tool_calls
                    .get_mut(&index)
                    .expect("pre-validated announced tool call");
                call.arguments.push_str(args);
                if !args.is_empty() {
                    events.push(IrStreamEvent::ToolCallArgsDelta {
                        slot: call.slot,
                        delta: args.to_owned(),
                    });
                }
            }
        }
        for event in events {
            outbound.push_into(event, out)?;
        }
        Ok(Some(FastDeltaFacts::None))
    }

    pub(crate) fn finish(&mut self) -> Result<Vec<IrStreamEvent>> {
        if self.completed_sent {
            return Ok(Vec::new());
        }
        if self.error.is_none() && self.finish_reason.is_none() && !self.source_done {
            return Err(ConversionDiagnostic::rejected(
                Dialect::OpenAiChatCompletions,
                self.target,
                "/choices/0/finish_reason",
                ConversionCode::StreamTerminalMissing,
            )
            .into());
        }
        let stops_early =
            self.error.is_some() || self.finish_reason.is_some_and(IrStopReason::stops_early);
        if !stops_early {
            self.validate_tool_call_arguments()?;
        }

        let mut out = self.ensure_created(&Value::Null);
        let flushed = self.think_tags.finish();
        if !flushed.reasoning.is_empty() {
            self.push_reasoning_text(&flushed.reasoning, &mut out)?;
        }
        if !flushed.text.is_empty() {
            self.push_content_text(flushed.text, None, &mut out);
        }
        self.finish_reasoning(&mut out);

        if let Some(slot) = self.message_slot.take() {
            out.push(IrStreamEvent::TextDone {
                slot,
                final_text: None,
                close_item: true,
            });
        }

        // Flush and close all tool calls in deterministic index order.
        for call in self.tool_calls.values_mut() {
            if stops_early && !call.is_custom && is_unfinished(&call.arguments) {
                call.announce(false, &mut out);
                if call.announced {
                    out.push(IrStreamEvent::ToolCallIncomplete { slot: call.slot });
                }
                continue;
            }
            call.announce(true, &mut out);
            let arguments = std::mem::take(&mut call.arguments);
            let arguments = if call.is_custom {
                let wrapped = json!({ "input": arguments }).to_string();
                out.push(IrStreamEvent::ToolCallArgsDelta {
                    slot: call.slot,
                    delta: wrapped.clone(),
                });
                wrapped
            } else {
                non_empty_arguments(arguments)
            };
            out.push(IrStreamEvent::ToolCallDone {
                slot: call.slot,
                final_arguments: Some(arguments),
                close_item: true,
            });
        }

        if let Some(details) = std::mem::take(&mut self.reasoning_details).finish()? {
            let slot = self.alloc_slot();
            out.push(IrStreamEvent::ReasoningReplay {
                slot,
                replay: IrReasoningReplay::ChatDetails(details),
            });
        }

        if let Some(usage) = response::chat_usage(&self.usage) {
            out.push(IrStreamEvent::Usage(usage));
        }

        self.completed_sent = true;
        if let Some(error) = self.error.take() {
            let code = error.get("code").and_then(Value::as_str).map(str::to_owned);
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("upstream response failed")
                .to_owned();
            let statusless_request_error = responses::terminal::is_statusless_request_error(&error);
            out.push(IrStreamEvent::Failed {
                source: Dialect::OpenAiChatCompletions,
                code,
                error_type: None,
                message,
                statusless_request_error,
                raw_error: Some(error),
            });
        } else {
            let reason = response::reconcile_finish(
                self.finish_reason.unwrap_or(IrStopReason::EndTurn),
                !self.tool_calls.is_empty(),
            );
            out.push(IrStreamEvent::Finish { reason });
        }
        Ok(out)
    }

    fn alloc_slot(&mut self) -> usize {
        let slot = self.next_slot;
        self.next_slot += 1;
        slot
    }

    fn ensure_created(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        if self.created_sent {
            return Vec::new();
        }
        self.created_sent = true;
        let id = data
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .unwrap_or("resp_chat")
            .to_owned();
        let model = self.model_override.take().unwrap_or_else(|| {
            data.get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        });
        vec![IrStreamEvent::Start {
            id,
            model,
            created_at: data
                .get("created")
                .and_then(responses::normalizer::json_timestamp_u64),
            service_tier: self.service_tier.clone(),
        }]
    }

    fn push_reasoning_text(&mut self, text: &str, out: &mut Vec<IrStreamEvent>) -> Result<()> {
        self.charge_bytes(text.len())?;
        let slot = match self.reasoning_slot {
            Some(slot) => slot,
            None => {
                let slot = self.alloc_slot();
                self.reasoning_slot = Some(slot);
                self.reasoning_items += 1;
                out.push(IrStreamEvent::ReasoningStart { slot, replay: None });
                slot
            }
        };
        out.push(IrStreamEvent::ReasoningDelta {
            slot,
            text: text.to_owned(),
        });
        Ok(())
    }

    fn push_content_text(
        &mut self,
        text: String,
        logprobs: Option<Vec<Value>>,
        out: &mut Vec<IrStreamEvent>,
    ) {
        let slot = self.open_message(out);
        out.push(IrStreamEvent::TextDelta {
            slot,
            text,
            logprobs,
        });
    }

    fn open_message(&mut self, out: &mut Vec<IrStreamEvent>) -> usize {
        self.close_reasoning(out);
        *self.message_slot.get_or_insert_with(|| {
            let slot = self.next_slot;
            self.next_slot += 1;
            slot
        })
    }

    /// End the current thought before other output. The last item that fits
    /// stays open, so that it can take all reasoning that is still to come.
    fn close_reasoning(&mut self, out: &mut Vec<IrStreamEvent>) {
        if self.reasoning_items < MAX_REASONING_ITEMS {
            self.finish_reasoning(out);
        }
    }

    fn finish_reasoning(&mut self, out: &mut Vec<IrStreamEvent>) {
        let Some(slot) = self.reasoning_slot.take() else {
            return;
        };
        out.push(IrStreamEvent::ReasoningDone {
            slot,
            final_text: None,
            replay: None,
            close_item: true,
        });
    }

    fn validate_tool_call_arguments(&self) -> Result<()> {
        for call in self.tool_calls.values() {
            if !call.is_custom {
                response::validate_arguments(&self.return_context, &call.name, &call.arguments)?;
            }
        }
        Ok(())
    }

    fn push_choice(&mut self, choice: &Value, out: &mut Vec<IrStreamEvent>) -> Result<()> {
        if let Some(error) = chat_choice_error(choice) {
            self.error.get_or_insert(error);
        }
        let delta = choice.get("delta").unwrap_or(&Value::Null);
        let details = delta.get("reasoning_details");
        if let Some(details) = details {
            self.reasoning_details
                .push(details, self.return_context.reasoning_text_limit)?;
        }
        let alias = chat_reasoning_text(delta);
        let detail_text;
        let reasoning = if alias.is_empty() {
            detail_text = details
                .map(crate::reasoning::display_text)
                .unwrap_or_default();
            detail_text.as_str()
        } else {
            alias
        };
        if details.is_some() || !reasoning.is_empty() {
            self.think_tags.disable();
        }
        if !reasoning.is_empty() {
            self.push_reasoning_text(reasoning, out)?;
        }

        if let Some(content) = delta
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let logprobs = choice
                .pointer("/logprobs/content")
                .and_then(Value::as_array)
                .filter(|entries| !entries.is_empty())
                .cloned();
            if self.think_tags.is_passthrough() {
                self.push_content_text(content.to_owned(), logprobs, out);
            } else {
                let parts = self.think_tags.push(content);
                if !parts.reasoning.is_empty() {
                    self.push_reasoning_text(&parts.reasoning, out)?;
                }
                if !parts.text.is_empty() {
                    self.push_content_text(parts.text, logprobs, out);
                }
            }
        }

        if let Some(refusal) = delta
            .get("refusal")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let slot = self.open_message(out);
            out.push(IrStreamEvent::RefusalDelta {
                slot,
                text: refusal.to_owned(),
            });
        }

        if let Some(annotations) = delta.get("annotations").and_then(Value::as_array) {
            for annotation in annotations {
                if annotation.get("type").and_then(Value::as_str) != Some("url_citation") {
                    continue;
                }
                let normalized = normalize_chat_annotation(annotation);
                let slot = self.open_message(out);
                out.push(IrStreamEvent::TextAnnotation {
                    slot,
                    content_index: 0,
                    annotation: IrAnnotation { raw: normalized },
                    live_event: true,
                });
            }
        }

        let tool_calls = delta.get("tool_calls").and_then(Value::as_array);
        if let Some(tool_calls) = tool_calls.filter(|calls| !calls.is_empty()) {
            if self.is_legacy_call {
                return Err(DialectError::UnexpectedShape(
                    "Chat reply has calls in function_call and in tool_calls",
                ));
            }
            for tool_call in tool_calls {
                self.push_tool_call_delta(tool_call, out)?;
            }
        } else if let Some(legacy_fn) = delta.get("function_call").filter(|v| v.is_object())
            // An upstream that sends both forms repeats the call.
            && (self.is_legacy_call || self.tool_calls.is_empty())
        {
            self.is_legacy_call = true;
            let call = json!({"index": 0, "type": "function", "function": legacy_fn});
            self.push_tool_call_delta(&call, out)?;
        }

        if let Some(finish_reason) = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let reason = response::finish_reason(finish_reason);
            if reason == IrStopReason::Failed {
                self.error
                    .get_or_insert_with(response::unknown_finish_error);
            }
            self.finish_reason = Some(reason);
        }
        Ok(())
    }

    fn charge_bytes(&mut self, len: usize) -> Result<()> {
        let next = self.accumulated_bytes.saturating_add(len);
        if next > MAX_SSE_EVENT_BYTES {
            return Err(DialectError::UnexpectedShape(
                "chat stream buffered content exceeded size limit",
            ));
        }
        self.accumulated_bytes = next;
        Ok(())
    }

    fn push_tool_call_delta(
        &mut self,
        tool_call: &Value,
        out: &mut Vec<IrStreamEvent>,
    ) -> Result<()> {
        let index = tool_call
            .get("index")
            .and_then(Value::as_u64)
            .unwrap_or(self.tool_calls.len() as u64);
        let stored = self.tool_calls.get(&index);
        let is_new = stored.is_none();
        if is_new && self.tool_calls.len() >= MAX_CHAT_STREAM_SLOTS {
            return Err(DialectError::UnexpectedShape(
                "chat stream exceeded tool call slot limit",
            ));
        }
        if let Some(call) = stored {
            let changed_id = tool_call
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| {
                    !id.is_empty() && id != call.id && (call.announced || !call.id.is_empty())
                });
            let changed_kind = if call.is_custom {
                tool_call.get("function").is_some_and(Value::is_object)
                    || tool_call.get("type").and_then(Value::as_str) == Some("function")
            } else {
                tool_call.get("custom").is_some_and(Value::is_object)
                    || tool_call.get("type").and_then(Value::as_str) == Some("custom")
            };
            if changed_id || changed_kind {
                return Err(DialectError::UnexpectedShape(
                    "Chat tool identity changed within a stream slot",
                ));
            }
        }
        let is_custom = stored.is_some_and(|call| call.is_custom)
            || tool_call.get("type").and_then(Value::as_str) == Some("custom")
            || tool_call.get("custom").is_some_and(Value::is_object);
        let payload = tool_call
            .get(if is_custom { "custom" } else { "function" })
            .unwrap_or(&Value::Null);
        let name = payload
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .filter(|name| {
                stored.is_none_or(|call| {
                    call.name.is_empty() || (!call.announced && call.name != *name)
                })
            })
            .unwrap_or_default();
        let delta = if is_custom {
            payload.get("input").and_then(Value::as_str).map(Into::into)
        } else {
            // A call can start with an empty object before its arguments come.
            let arguments = payload.get("arguments");
            let is_start = |value: &&Value| value.as_object().is_some_and(Map::is_empty);
            argument_text(arguments.filter(|value| !is_start(value)))
        };
        let delta: Cow<'_, str> = delta.unwrap_or_default();
        self.charge_bytes(name.len().saturating_add(delta.len()))?;

        if is_new {
            self.close_reasoning(out);
            let slot = self.alloc_slot();
            self.tool_calls.insert(
                index,
                StreamChatToolCall {
                    slot,
                    id: String::new(),
                    name: String::new(),
                    arguments: String::new(),
                    is_custom,
                    announced: false,
                },
            );
        }
        let Some(call) = self.tool_calls.get_mut(&index) else {
            return Ok(());
        };
        if let Some(id) = tool_call
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            && call.id != id
        {
            id.clone_into(&mut call.id);
        }
        call.name.push_str(name);
        call.arguments.push_str(&delta);
        if !call.announced {
            call.announce(false, out);
        } else if !delta.is_empty() && !call.is_custom {
            out.push(IrStreamEvent::ToolCallArgsDelta {
                slot: call.slot,
                delta: delta.into_owned(),
            });
        }
        Ok(())
    }
}

struct NullOnly;

impl<'de> Deserialize<'de> for NullOnly {
    fn deserialize<D>(_deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Err(serde::de::Error::custom("expected null"))
    }
}

#[derive(Default)]
struct EmptyChatLogprobs;

impl<'de> Deserialize<'de> for EmptyChatLogprobs {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = EmptyChatLogprobs;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("null or logprobs object with empty content")
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(EmptyChatLogprobs)
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    if key == "content" {
                        map.next_value::<EmptySeqOrNull>()?;
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(EmptyChatLogprobs)
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

#[derive(Deserialize)]
struct RawChatDeltaFrame<'a> {
    #[serde(default, rename = "error")]
    _error: Option<NullOnly>,
    #[serde(default, rename = "usage")]
    _usage: Option<NullOnly>,
    #[serde(default, borrow)]
    service_tier: Option<Cow<'a, str>>,
    #[serde(borrow)]
    choices: SingleItem<RawChatChoice<'a>>,
}

#[derive(Deserialize)]
struct RawChatChoice<'a> {
    #[serde(default)]
    index: NonNullU64,
    #[serde(default, rename = "error")]
    _error: Option<NullOnly>,
    #[serde(default, borrow)]
    finish_reason: Option<Cow<'a, str>>,
    #[serde(default, rename = "logprobs")]
    _logprobs: EmptyChatLogprobs,
    #[serde(default, borrow)]
    delta: Option<RawChatDelta<'a>>,
}

#[derive(Deserialize)]
struct RawChatDelta<'a> {
    #[serde(default)]
    reasoning_details: Presence,
    #[serde(default, borrow)]
    reasoning_content: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    reasoning: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    content: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    refusal: Option<Cow<'a, str>>,
    #[serde(default, rename = "annotations")]
    _annotations: EmptySeqOrNull,
    #[serde(default, rename = "function_call")]
    _function_call: Option<NullOnly>,
    #[serde(default, borrow)]
    tool_calls: Option<Vec<RawChatToolCall<'a>>>,
}

#[derive(Deserialize)]
struct RawChatToolCall<'a> {
    #[serde(default)]
    index: Option<u64>,
    #[serde(default, rename = "type", borrow)]
    call_type: Option<Cow<'a, str>>,
    #[serde(default)]
    custom: Presence,
    #[serde(default, borrow)]
    id: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    function: Option<RawChatToolFunction<'a>>,
}

#[derive(Deserialize)]
struct RawChatToolFunction<'a> {
    #[serde(default, borrow)]
    name: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    arguments: Option<Cow<'a, str>>,
}
