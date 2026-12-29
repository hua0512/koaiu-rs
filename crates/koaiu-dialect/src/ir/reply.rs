//! Fold stream events into one whole reply, and unfold a reply into events.
//!
//! Both directions stay in the IR, so whole and streamed replies share the
//! decoders, the encoders and the rules for unfinished calls.

use std::collections::HashMap;

use serde_json::Value;

use crate::{
    DialectError, Result,
    ir::{
        IrAnnotation, IrOutputItem, IrOutputPart, IrOutputToolCall, IrReasoningReplay, IrResponse,
        IrStopReason, IrTerminalError,
        joined_text::{char_range, shift_range, shift_range_back},
        stream::IrStreamEvent,
        value_nonempty,
    },
    json_serialized_len,
    tools::arguments::{INCOMPLETE, is_unfinished},
};

/// Bytes retained for one reply, counted before they are stored.
#[derive(Debug)]
pub(crate) struct Budget {
    retained: usize,
    limit: usize,
}

impl Budget {
    pub(crate) fn new(limit: usize) -> Self {
        Self { retained: 0, limit }
    }

    pub(crate) fn is_exceeded(&self) -> bool {
        self.retained > self.limit
    }

    pub(crate) fn charge(&mut self, bytes: usize) -> Result<()> {
        self.retained = self.retained.saturating_add(bytes);
        if self.is_exceeded() {
            return Err(DialectError::UnexpectedShape(
                "reply exceeds the limit set by the caller",
            ));
        }
        Ok(())
    }

    pub(crate) fn charge_json(&mut self, value: &Value) -> Result<()> {
        self.charge(json_serialized_len(value)?)
    }

    /// The same limit for content that replaces everything kept so far.
    pub(crate) fn restarted(&self) -> Self {
        Self::new(self.limit)
    }

    /// Stop counting content that is no longer kept.
    pub(crate) fn release(&mut self, bytes: usize) {
        self.retained = self.retained.saturating_sub(bytes);
    }
}

/// Collects the events of one stream.
#[derive(Debug)]
pub(crate) struct ReplyFold {
    reply: IrResponse,
    /// Index in `reply.outputs` of each slot.
    items: HashMap<usize, usize>,
    budget: Budget,
}

impl ReplyFold {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            reply: IrResponse {
                id: String::new(),
                model: String::new(),
                created_at: None,
                outputs: Vec::new(),
                stop_reason: IrStopReason::EndTurn,
                stop_sequence: None,
                usage: None,
                service_tier: None,
                error: None,
            },
            items: HashMap::new(),
            budget: Budget::new(limit),
        }
    }

    pub(crate) fn budget(&self) -> &Budget {
        &self.budget
    }

    pub(crate) fn set_stop_sequence(&mut self, stop: String) {
        self.reply.stop_sequence = Some(stop);
    }

    /// The failure in the stream, whether the provider or a decoder saw it.
    pub(crate) fn error(&self) -> Option<&IrTerminalError> {
        self.reply.error.as_ref()
    }

    pub(crate) fn into_reply(self) -> IrResponse {
        self.reply
    }

    /// The item of a slot. The first event of a slot fixes its position.
    fn item(&mut self, slot: usize, new: impl FnOnce() -> IrOutputItem) -> &mut IrOutputItem {
        let outputs = &mut self.reply.outputs;
        let index = *self.items.entry(slot).or_insert_with(|| {
            outputs.push(new());
            outputs.len() - 1
        });
        &mut outputs[index]
    }

    fn parts(&mut self, slot: usize) -> Option<&mut Vec<IrOutputPart>> {
        match self.item(slot, || IrOutputItem::message(Vec::new())) {
            IrOutputItem::Message { parts, .. } => Some(parts),
            _ => None,
        }
    }

    fn call(&mut self, slot: usize) -> Option<&mut IrOutputToolCall> {
        let index = *self.items.get(&slot)?;
        match &mut self.reply.outputs[index] {
            IrOutputItem::ToolCall(call) => Some(call),
            _ => None,
        }
    }

    pub(crate) fn push(&mut self, event: IrStreamEvent) -> Result<()> {
        use IrStreamEvent as Event;
        match event {
            Event::Start {
                id,
                model,
                created_at,
                service_tier,
            } => {
                self.budget.charge(id.len().saturating_add(model.len()))?;
                self.reply.id = id;
                self.reply.model = model;
                self.reply.created_at = created_at;
                self.reply.service_tier = service_tier;
            }
            Event::ServiceTier(tier) => self.reply.service_tier = Some(tier),
            Event::TextStart { slot } => {
                self.parts(slot);
            }
            Event::TextDelta {
                slot,
                text,
                logprobs,
            } => self.push_text(slot, &text, logprobs)?,
            Event::RefusalDelta { slot, text } => {
                self.budget.charge(text.len())?;
                if let Some(parts) = self.parts(slot) {
                    if let Some(IrOutputPart::Refusal(refusal)) = parts.last_mut() {
                        refusal.push_str(&text);
                    } else {
                        parts.push(IrOutputPart::Refusal(text));
                    }
                }
            }
            Event::TextAnnotation {
                slot, annotation, ..
            } => {
                self.budget.charge_json(&annotation.raw)?;
                if let Some(parts) = self.parts(slot) {
                    annotate(parts, annotation);
                }
            }
            Event::ReasoningStart { slot, replay } => {
                self.push_reasoning(slot, "")?;
                self.set_replay(slot, replay)?;
            }
            Event::ReasoningDelta { slot, text } => self.push_reasoning(slot, &text)?,
            Event::ReasoningReplay { slot, replay } => self.set_replay(slot, Some(replay))?,
            Event::ReasoningDone { slot, replay, .. } => self.set_replay(slot, replay)?,
            Event::ToolCallStart {
                slot,
                call_id,
                name,
                thought_signature,
            } => {
                self.budget
                    .charge(call_id.len().saturating_add(name.len()))?;
                self.item(slot, || {
                    IrOutputItem::ToolCall(IrOutputToolCall {
                        item_id: None,
                        call_id,
                        name,
                        arguments: String::new(),
                        thought_signature,
                        status: None,
                    })
                });
            }
            Event::ToolCallArgsDelta { slot, delta } => {
                self.budget.charge(delta.len())?;
                if let Some(call) = self.call(slot) {
                    call.arguments.push_str(&delta);
                }
            }
            Event::ToolCallDone {
                slot,
                final_arguments,
                ..
            } => self.finish_call(slot, final_arguments)?,
            Event::ToolCallIncomplete { slot } => {
                if let Some(call) = self.call(slot) {
                    call.status = Some(INCOMPLETE.to_owned());
                }
            }
            Event::WebSearch {
                id,
                query,
                hits,
                failed,
                rendered_text,
                ..
            } => {
                let texts = [&id, &query, &rendered_text].into_iter().flatten();
                let hit_bytes = hits.iter().map(|hit| hit.title.len() + hit.url.len());
                self.budget
                    .charge(texts.map(String::len).chain(hit_bytes).sum())?;
                self.reply.outputs.push(IrOutputItem::WebSearch {
                    id,
                    query,
                    hits,
                    failed,
                    rendered_text,
                });
            }
            Event::Usage(usage) => self.reply.usage = Some(usage),
            Event::Finish { reason } => self.finish(reason),
            Event::Failed {
                code,
                error_type,
                message,
                statusless_request_error,
                raw_error,
                ..
            } => {
                self.reply.stop_reason = IrStopReason::Failed;
                self.reply.error = Some(IrTerminalError {
                    code: code.unwrap_or_default(),
                    error_type,
                    message,
                    statusless_request_error,
                    raw_error,
                });
            }
            // The deltas already carried the text that this repeats.
            Event::TextDone {
                slot,
                is_unfinished: true,
                ..
            } => {
                let item = self.items.get(&slot).copied();
                if let Some(index) = item
                    && let IrOutputItem::Message { is_unfinished, .. } =
                        &mut self.reply.outputs[index]
                {
                    *is_unfinished = true;
                }
            }
            Event::TextDone { .. } | Event::Ping => {}
        }
        Ok(())
    }

    fn push_text(&mut self, slot: usize, text: &str, logprobs: Option<Vec<Value>>) -> Result<()> {
        self.budget.charge(text.len())?;
        for entry in logprobs.iter().flatten() {
            self.budget.charge_json(entry)?;
        }
        if let Some(parts) = self.parts(slot) {
            let (retained, retained_logprobs) = text_part(parts);
            retained.push_str(text);
            if let Some(entries) = logprobs {
                retained_logprobs.get_or_insert_default().extend(entries);
            }
        }
        Ok(())
    }

    fn push_reasoning(&mut self, slot: usize, text: &str) -> Result<()> {
        self.budget.charge(text.len())?;
        let item = self.item(slot, || IrOutputItem::Reasoning {
            summary: None,
            replay: None,
        });
        if let IrOutputItem::Reasoning { summary, .. } = item
            && !text.is_empty()
        {
            summary.get_or_insert_default().push_str(text);
        }
        Ok(())
    }

    fn set_replay(&mut self, slot: usize, replay: Option<IrReasoningReplay>) -> Result<()> {
        let Some(replay) = replay else { return Ok(()) };
        match &replay {
            IrReasoningReplay::ChatDetails(details) => self.budget.charge_json(details)?,
            IrReasoningReplay::AnthropicSignature(text)
            | IrReasoningReplay::ResponsesEncrypted(text)
            | IrReasoningReplay::GeminiSignature(text) => self.budget.charge(text.len())?,
        }
        if let Some(&index) = self.items.get(&slot) {
            if let IrOutputItem::Reasoning { replay: old, .. } = &mut self.reply.outputs[index] {
                *old = Some(replay);
            }
            return Ok(());
        }
        // Chat completes its opaque details at the end of the stream, but
        // they belong to the reasoning that came before the answer.
        let index = match &replay {
            IrReasoningReplay::ChatDetails(_) => self
                .reply
                .outputs
                .iter()
                .rposition(|item| matches!(item, IrOutputItem::Reasoning { .. }))
                .map_or(0, |last| last + 1),
            _ => self.reply.outputs.len(),
        };
        for item in self.items.values_mut().filter(|item| **item >= index) {
            *item += 1;
        }
        self.items.insert(slot, index);
        let item = IrOutputItem::Reasoning {
            summary: None,
            replay: Some(replay),
        };
        self.reply.outputs.insert(index, item);
        Ok(())
    }

    fn finish_call(&mut self, slot: usize, complete: Option<String>) -> Result<()> {
        let Some(call) = self.call(slot) else {
            return Ok(());
        };
        let mut rest = 0;
        if let Some(complete) = complete {
            let Some(suffix) = complete.strip_prefix(call.arguments.as_str()) else {
                return Err(DialectError::UnexpectedShape(
                    "completed tool arguments contradict emitted arguments",
                ));
            };
            rest = suffix.len();
            call.arguments = complete;
        }
        if call.arguments.is_empty() {
            "{}".clone_into(&mut call.arguments);
        }
        self.budget.charge(rest)
    }

    fn finish(&mut self, reason: IrStopReason) {
        self.reply.stop_reason = reason;
        for item in &mut self.reply.outputs {
            if let IrOutputItem::ToolCall(call) = item
                && reason.stops_early()
                && is_unfinished(&call.arguments)
            {
                call.status = Some(INCOMPLETE.to_owned());
            }
        }
        // A block that was opened and never written has no content.
        self.reply.outputs.retain(|item| match item {
            IrOutputItem::Message { parts, .. } => !parts.is_empty(),
            IrOutputItem::Reasoning { summary, replay } => summary.is_some() || replay.is_some(),
            _ => true,
        });
    }
}

/// The open text part. Text after a refusal starts a new part.
fn text_part(parts: &mut Vec<IrOutputPart>) -> (&mut String, &mut Option<Vec<Value>>) {
    if !matches!(parts.last(), Some(IrOutputPart::Text { .. })) {
        parts.push(IrOutputPart::Text {
            text: String::new(),
            annotations: Vec::new(),
            logprobs: None,
        });
    }
    match parts.last_mut() {
        Some(IrOutputPart::Text { text, logprobs, .. }) => (text, logprobs),
        _ => unreachable!("a text part was just added"),
    }
}

/// Add an annotation to the text that it describes. In a stream it counts all
/// text of the message, which a refusal can have split.
fn annotate(parts: &mut Vec<IrOutputPart>, mut annotation: IrAnnotation) {
    let is_text = |part: &&mut IrOutputPart| matches!(part, IrOutputPart::Text { .. });
    if !parts.iter_mut().any(|part| is_text(&part)) {
        text_part(parts);
    }
    let start = char_range(&annotation.raw).map(|(start, _)| start);
    let mut texts = parts.iter_mut().filter(is_text).peekable();
    let mut chars_before = 0;
    while let Some(IrOutputPart::Text {
        text, annotations, ..
    }) = texts.next()
    {
        if texts.peek().is_some() {
            let chars = text.chars().count();
            if start.is_none_or(|start| start >= chars_before + chars) {
                chars_before += chars;
                continue;
            }
        }
        shift_range_back(&mut annotation.raw, chars_before);
        annotations.push(annotation);
        return;
    }
}

impl IrOutputItem {
    /// A text that nothing says to be unfinished.
    pub(crate) fn message(parts: Vec<IrOutputPart>) -> Self {
        Self::Message {
            parts,
            is_unfinished: false,
        }
    }

    /// Whether this is a call that a client can run.
    pub(crate) fn is_whole_call(&self) -> bool {
        matches!(self, Self::ToolCall(call) if call.status.as_deref() != Some(INCOMPLETE))
    }
}

impl IrResponse {
    /// Leave out the items that only their status shows to be unfinished.
    /// Responses alone has this status, so elsewhere they would look complete.
    /// Arguments that break off show it in any format. Empty ones do not,
    /// because they can also mean a call without arguments. A text shows it
    /// only together with a reply that was cut short.
    pub(crate) fn omit_misleading_items(&mut self) {
        let is_cut_short = self.stop_reason.stops_early();
        self.outputs.retain(|item| match item {
            IrOutputItem::Message { is_unfinished, .. } => is_cut_short || !is_unfinished,
            IrOutputItem::ToolCall(call) => {
                let arguments = call.arguments.trim();
                item.is_whole_call() || !arguments.is_empty() && is_unfinished(arguments)
            }
            _ => true,
        });
    }

    /// The events a stream would have carried. Each item arrives at once,
    /// because the original timing is unknown.
    pub(crate) fn into_events(self) -> Vec<IrStreamEvent> {
        use IrStreamEvent as Event;
        let mut events = vec![Event::Start {
            id: self.id,
            model: self.model,
            created_at: self.created_at,
            service_tier: self.service_tier,
        }];
        for (slot, item) in self.outputs.into_iter().enumerate() {
            match item {
                IrOutputItem::Message {
                    parts,
                    is_unfinished,
                } => unfold_message(slot, parts, is_unfinished, &mut events),
                IrOutputItem::Reasoning { summary, replay } => {
                    let replay = replay.filter(|replay| match replay {
                        IrReasoningReplay::ChatDetails(details) => value_nonempty(details),
                        _ => true,
                    });
                    events.push(Event::ReasoningStart { slot, replay: None });
                    if let Some(text) = summary.filter(|text| !text.is_empty()) {
                        events.push(Event::ReasoningDelta { slot, text });
                    }
                    events.push(Event::ReasoningDone {
                        slot,
                        final_text: None,
                        replay,
                        close_item: true,
                    });
                }
                IrOutputItem::ToolCall(call) => {
                    let unfinished = call.status.as_deref() == Some(INCOMPLETE);
                    let mut delta = call.arguments;
                    if delta.is_empty() && !unfinished {
                        "{}".clone_into(&mut delta);
                    }
                    events.push(Event::ToolCallStart {
                        slot,
                        call_id: call.call_id,
                        name: call.name,
                        thought_signature: call.thought_signature,
                    });
                    events.push(Event::ToolCallArgsDelta { slot, delta });
                    events.push(if unfinished {
                        Event::ToolCallIncomplete { slot }
                    } else {
                        Event::ToolCallDone {
                            slot,
                            final_arguments: None,
                            close_item: true,
                        }
                    });
                }
                IrOutputItem::WebSearch {
                    id,
                    query,
                    hits,
                    failed,
                    rendered_text,
                } => events.push(Event::WebSearch {
                    slot,
                    id,
                    query,
                    hits,
                    failed,
                    rendered_text,
                }),
            }
        }
        events.extend(self.usage.map(Event::Usage));
        events.push(Event::Finish {
            reason: self.stop_reason,
        });
        events
    }
}

fn unfold_message(
    slot: usize,
    parts: Vec<IrOutputPart>,
    is_unfinished: bool,
    events: &mut Vec<IrStreamEvent>,
) {
    use IrStreamEvent as Event;
    let mut offset = 0;
    for part in parts {
        match part {
            IrOutputPart::Text {
                text,
                annotations,
                logprobs,
            } => {
                let chars = text.chars().count();
                if !text.is_empty() {
                    events.push(Event::TextDelta {
                        slot,
                        text,
                        logprobs,
                    });
                }
                for mut annotation in annotations {
                    // A stream joins the text parts of one message.
                    shift_range(&mut annotation.raw, offset);
                    events.push(Event::TextAnnotation {
                        slot,
                        content_index: 0,
                        annotation,
                        live_event: true,
                    });
                }
                offset += chars;
            }
            IrOutputPart::Refusal(text) => events.push(Event::RefusalDelta { slot, text }),
        }
    }
    events.push(Event::TextDone {
        slot,
        final_text: None,
        close_item: true,
        is_unfinished,
    });
}
