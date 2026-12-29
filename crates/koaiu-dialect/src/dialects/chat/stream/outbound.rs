//! [`crate::ir::stream::IrStreamEvent`] → OpenAI Chat Completions SSE encoder.

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::{
    Dialect, DialectError, Result,
    dialects::chat::codec::{chat_wire_annotation, encode_chat_usage},
    ir::{
        IrCallSignature, IrReasoningReplay, IrStopReason, IrUsage,
        joined_text::JoinedText,
        stream::{IrStreamEvent, OutboundSseFrame},
    },
    sse::{SseEvent, serialize_sse_payload_into},
    tools::arguments::LastBracket,
    translate::{GeminiSignatureRecorder, MAX_SSE_EVENT_BYTES},
};

use super::MAX_CHAT_STREAM_SLOTS;
#[derive(Debug)]
pub(crate) struct ChatStreamOut {
    source: Dialect,
    include_usage: Option<bool>,
    gemini_signature_recorder: Option<GeminiSignatureRecorder>,
    gemini_sig_index: usize,
    response_id: String,
    model: String,
    service_tier: Option<String>,
    created: u64,
    text_limit: usize,
    role_sent: bool,
    terminal_sent: bool,
    /// `content` of the message, by the slot that each piece came from.
    content: JoinedText<usize>,
    next_tool_index: u64,
    tools: HashMap<usize, OpenTool>,
    delivered_opaque: HashMap<usize, Value>,
    delivered_opaque_bytes: usize,
    delivered_opaque_materials: usize,
    usage: Option<IrUsage>,
}

#[derive(serde::Serialize)]
struct ChatChunkEvent<'a, D> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChatChunkChoice<'a, D>; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    service_tier: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<()>,
}

#[derive(serde::Serialize)]
struct ChatChunkChoice<'a, D> {
    index: u64,
    delta: D,
    finish_reason: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChatChunkLogprobs<'a>>,
}

#[derive(serde::Serialize)]
struct ChatChunkLogprobs<'a> {
    content: &'a [Value],
}

#[derive(serde::Serialize)]
struct ChatContentDelta<'a> {
    content: &'a str,
}

#[derive(serde::Serialize)]
struct ChatRefusalDelta<'a> {
    refusal: &'a str,
}

#[derive(serde::Serialize)]
struct ChatReasoningDelta<'a> {
    reasoning_content: &'a str,
}

#[derive(serde::Serialize)]
struct ChatToolArgsDelta<'a> {
    tool_calls: [ChatToolCallArgsEntry<'a>; 1],
}

#[derive(serde::Serialize)]
struct ChatToolCallArgsEntry<'a> {
    index: u64,
    function: ChatToolFunctionArgs<'a>,
}

#[derive(serde::Serialize)]
struct ChatToolFunctionArgs<'a> {
    arguments: &'a str,
}

/// A call that is not known to be unfinished. Chat cannot say that about a
/// single call, so the client gets the bracket that completes the arguments
/// only with the end of the call.
#[derive(Debug, Default)]
struct OpenTool {
    index: u64,
    arguments: String,
    /// The bytes that the client already has.
    sent: usize,
    last_bracket: LastBracket,
}

impl OpenTool {
    fn new(index: u64) -> Self {
        Self {
            index,
            ..Self::default()
        }
    }

    /// What the client does not have yet of a finished call.
    fn take_rest(&mut self) -> String {
        if self.arguments.trim().is_empty() {
            self.arguments.push_str("{}");
        }
        let rest = self.arguments[self.sent..].to_owned();
        self.sent = self.arguments.len();
        rest
    }
}

impl ChatStreamOut {
    #[must_use]
    pub(crate) fn new(
        source: Dialect,
        created: u64,
        text_limit: usize,
        include_usage: Option<bool>,
        gemini_signature_recorder: Option<GeminiSignatureRecorder>,
    ) -> Self {
        Self {
            source,
            include_usage,
            gemini_signature_recorder,
            gemini_sig_index: 0,
            response_id: String::new(),
            model: String::new(),
            service_tier: None,
            created,
            text_limit,
            role_sent: false,
            terminal_sent: false,
            content: JoinedText::default(),
            next_tool_index: 0,
            tools: HashMap::new(),
            delivered_opaque: HashMap::new(),
            delivered_opaque_bytes: 0,
            delivered_opaque_materials: 0,
            usage: None,
        }
    }

    fn failure_description(&self) -> &'static str {
        match self.source {
            Dialect::OpenAiResponses => "responses stream failed",
            Dialect::GeminiGenerateContent => "gemini stream failed",
            Dialect::AnthropicMessages => "anthropic stream failed",
            _ => "upstream stream failed",
        }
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
            } => {
                if text.is_empty() {
                    return Ok(());
                }
                self.content.push(slot, &text);
                for frame in self.ensure_role() {
                    frame.write_to(out);
                }
                self.write_delta_chunk(
                    ChatContentDelta { content: &text },
                    logprobs.as_deref(),
                    out,
                );
                Ok(())
            }
            IrStreamEvent::RefusalDelta { text, .. } => {
                if text.is_empty() {
                    return Ok(());
                }
                for frame in self.ensure_role() {
                    frame.write_to(out);
                }
                self.write_delta_chunk(ChatRefusalDelta { refusal: &text }, None, out);
                Ok(())
            }
            IrStreamEvent::ReasoningDelta { text, .. } => {
                if text.is_empty() {
                    return Ok(());
                }
                for frame in self.ensure_role() {
                    frame.write_to(out);
                }
                self.write_delta_chunk(
                    ChatReasoningDelta {
                        reasoning_content: &text,
                    },
                    None,
                    out,
                );
                Ok(())
            }
            IrStreamEvent::ToolCallArgsDelta { slot, delta } => {
                if delta.is_empty() {
                    return Ok(());
                }
                let Some(tool) = self.tools.get_mut(&slot) else {
                    return Ok(());
                };
                if tool.arguments.len().saturating_add(delta.len()) > MAX_SSE_EVENT_BYTES {
                    return Err(DialectError::UnexpectedShape(
                        "tool arguments exceeded stream byte limit",
                    ));
                }
                tool.arguments.push_str(&delta);
                let sent = tool.last_bracket.before(&delta);
                if sent == 0 {
                    return Ok(());
                }
                tool.sent += sent;
                let index = tool.index;
                self.write_delta_chunk(
                    ChatToolArgsDelta {
                        tool_calls: [ChatToolCallArgsEntry {
                            index,
                            function: ChatToolFunctionArgs {
                                arguments: &delta[..sent],
                            },
                        }],
                    },
                    None,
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

    fn write_delta_chunk<D: serde::Serialize>(
        &self,
        delta: D,
        logprobs: Option<&[Value]>,
        out: &mut Vec<u8>,
    ) {
        let payload = ChatChunkEvent {
            id: &self.response_id,
            object: "chat.completion.chunk",
            created: self.created,
            model: &self.model,
            choices: [ChatChunkChoice {
                index: 0,
                delta,
                finish_reason: None,
                logprobs: logprobs.map(|content| ChatChunkLogprobs { content }),
            }],
            service_tier: self.service_tier.as_deref(),
            usage: (self.include_usage == Some(true)).then_some(()),
        };
        serialize_sse_payload_into(None, &payload, out);
    }

    fn push_cold(&mut self, event: IrStreamEvent) -> Result<Vec<OutboundSseFrame>> {
        if self.terminal_sent {
            return Ok(Vec::new());
        }
        match event {
            IrStreamEvent::Ping => Ok(vec![OutboundSseFrame::Comment("ping".to_owned())]),
            IrStreamEvent::ServiceTier(tier) => {
                if !tier.is_empty() {
                    self.service_tier = Some(tier);
                }
                Ok(Vec::new())
            }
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
                if let Some(tier) = service_tier.filter(|t| !t.is_empty()) {
                    self.service_tier = Some(tier);
                }
                if !self.role_sent
                    && let Some(ts) = created_at
                {
                    self.created = ts;
                }
                Ok(self.ensure_role())
            }
            IrStreamEvent::TextStart { .. } => Ok(Vec::new()),
            IrStreamEvent::TextDelta { .. }
            | IrStreamEvent::RefusalDelta { .. }
            | IrStreamEvent::ReasoningDelta { .. }
            | IrStreamEvent::ToolCallArgsDelta { .. } => {
                unreachable!("hot deltas are written directly in push_into")
            }
            IrStreamEvent::TextAnnotation {
                slot,
                mut annotation,
                ..
            } => {
                if annotation.raw.get("type").and_then(Value::as_str) != Some("url_citation") {
                    return Ok(Vec::new());
                }
                let mut out = self.ensure_role();
                self.content.place(slot, &mut annotation.raw);
                let wire = chat_wire_annotation(&annotation.raw);
                out.push(self.chunk(json!({ "annotations": [wire] }), None));
                Ok(out)
            }
            IrStreamEvent::TextDone { .. } => Ok(Vec::new()),
            IrStreamEvent::ReasoningStart { slot, replay } => {
                if let Some(replay) = replay {
                    self.emit_reasoning_replay(slot, replay)
                } else {
                    Ok(Vec::new())
                }
            }
            IrStreamEvent::ReasoningReplay { slot, replay } => {
                self.emit_reasoning_replay(slot, replay)
            }
            IrStreamEvent::ReasoningDone { slot, replay, .. } => {
                if let Some(replay) = replay {
                    self.emit_reasoning_replay(slot, replay)
                } else {
                    Ok(Vec::new())
                }
            }
            IrStreamEvent::ToolCallStart {
                slot,
                call_id,
                name,
                thought_signature,
            } => {
                let wire_id = match thought_signature {
                    Some(IrCallSignature::Gemini(sig)) if !sig.is_empty() => {
                        if let Some(recorder) = &self.gemini_signature_recorder {
                            let key = crate::reasoning::gemini_sig_key(&sig);
                            recorder.record(&key, &sig);
                            crate::reasoning::encode_chat_signed_id_ref(&call_id, &key)
                        } else {
                            crate::reasoning::encode_chat_signed_id_inline(&call_id, &sig)
                        }
                    }
                    _ => call_id,
                };
                if !self.tools.contains_key(&slot) && self.tools.len() >= MAX_CHAT_STREAM_SLOTS {
                    return Err(DialectError::UnexpectedShape(
                        "tool call count exceeded stream limit",
                    ));
                }
                let tool_index = self.next_tool_index;
                self.next_tool_index = self.next_tool_index.saturating_add(1);
                self.tools.insert(slot, OpenTool::new(tool_index));
                let mut out = self.ensure_role();
                out.push(self.chunk(
                    json!({
                        "tool_calls": [{
                            "index": tool_index,
                            "id": wire_id,
                            "type": "function",
                            "function": { "name": name, "arguments": "" },
                        }]
                    }),
                    None,
                ));
                Ok(out)
            }
            IrStreamEvent::ToolCallIncomplete { slot } => {
                let tool = self.tools.remove(&slot);
                // A client can take no arguments for an empty object.
                let tool = tool.filter(|tool| tool.arguments[..tool.sent].trim().is_empty());
                let open = tool.map(|tool| self.arguments_chunk(tool.index, "{"));
                Ok(open.into_iter().collect())
            }
            IrStreamEvent::ToolCallDone {
                slot,
                final_arguments,
                ..
            } => {
                let Some(tool) = self.tools.get_mut(&slot) else {
                    return Ok(Vec::new());
                };
                if let Some(arguments) = final_arguments {
                    if arguments.len() > MAX_SSE_EVENT_BYTES {
                        return Err(DialectError::UnexpectedShape(
                            "tool arguments exceeded stream byte limit",
                        ));
                    }
                    if !arguments.starts_with(&tool.arguments) {
                        return Err(DialectError::UnexpectedShape(
                            "completed tool arguments contradict emitted arguments",
                        ));
                    }
                    tool.arguments = arguments;
                }
                let (index, rest) = (tool.index, tool.take_rest());
                Ok((!rest.is_empty())
                    .then(|| self.arguments_chunk(index, &rest))
                    .into_iter()
                    .collect())
            }
            // A Chat reply has no place for a search. Text in `content` that
            // the model did not write could break its format.
            IrStreamEvent::WebSearch { .. } => Ok(Vec::new()),
            IrStreamEvent::Usage(usage) => {
                self.usage = Some(usage);
                Ok(Vec::new())
            }
            IrStreamEvent::Finish { reason } => Ok(self.on_finish(reason)),
            IrStreamEvent::Failed {
                source,
                code,
                message,
                ..
            } => {
                self.terminal_sent = true;
                if source == Dialect::AnthropicMessages {
                    Ok(vec![OutboundSseFrame::Event(SseEvent::new(
                        "error",
                        json!({
                            "error": {
                                "type": "api_error",
                                "code": code,
                                "message": message,
                            }
                        }),
                    ))])
                } else {
                    Err(DialectError::UnexpectedShape(self.failure_description()))
                }
            }
        }
    }

    fn emit_reasoning_replay(
        &mut self,
        slot: usize,
        replay: IrReasoningReplay,
    ) -> Result<Vec<OutboundSseFrame>> {
        match replay {
            IrReasoningReplay::GeminiSignature(sig) => {
                if sig.is_empty() {
                    return Ok(Vec::new());
                }
                let entry = if let Some(recorder) = &self.gemini_signature_recorder {
                    let key = crate::reasoning::gemini_sig_key(&sig);
                    recorder.record(&key, &sig);
                    crate::reasoning::chat_text_sig_detail_ref(&key, self.gemini_sig_index)
                } else {
                    crate::reasoning::chat_text_sig_detail_inline(&sig, self.gemini_sig_index)
                };
                self.gemini_sig_index += 1;
                let mut out = self.ensure_role();
                out.push(self.chunk(json!({ "reasoning_details": [entry] }), None));
                Ok(out)
            }
            IrReasoningReplay::ChatDetails(details) => {
                if let Some(delivered) = self.delivered_opaque.get(&slot) {
                    if delivered == &details {
                        return Ok(Vec::new());
                    }
                    return Err(DialectError::UnexpectedShape(
                        "completed opaque reasoning contradicts emitted material",
                    ));
                }
                crate::reasoning::validate_reasoning_details(&details, self.text_limit)?;
                let materials = crate::reasoning::opaque_reasoning_materials(&details).count();
                let bytes = crate::reasoning::opaque_reasoning_materials(&details)
                    .map(|v| serde_json::to_vec(v).expect("JSON serializes").len())
                    .sum::<usize>();
                if self.delivered_opaque_bytes.saturating_add(bytes)
                    > koaiu_protocol::MAX_OPAQUE_REASONING_BYTES
                    || self.delivered_opaque_materials.saturating_add(materials)
                        > koaiu_protocol::MAX_OPAQUE_REASONING_MATERIALS
                {
                    return Err(DialectError::UnexpectedShape(
                        "opaque reasoning exceeds continuation bounds",
                    ));
                }
                self.delivered_opaque_bytes += bytes;
                self.delivered_opaque_materials += materials;
                self.delivered_opaque.insert(slot, details.clone());
                let mut out = self.ensure_role();
                out.push(self.chunk(json!({ "reasoning_details": details }), None));
                Ok(out)
            }
            IrReasoningReplay::AnthropicSignature(_) | IrReasoningReplay::ResponsesEncrypted(_) => {
                Ok(Vec::new())
            }
        }
    }

    fn on_finish(&mut self, reason: IrStopReason) -> Vec<OutboundSseFrame> {
        let mut out = self.ensure_role();
        let finish_reason = match reason {
            IrStopReason::ContentFilter => "content_filter",
            IrStopReason::MaxTokens => "length",
            // An unfinished call is no reason to run tools.
            _ if !self.tools.is_empty() => "tool_calls",
            _ => "stop",
        };
        self.terminal_sent = true;
        out.push(self.chunk(json!({}), Some(finish_reason)));
        if self.include_usage != Some(false)
            && let Some(usage) = self.usage.take()
        {
            let usage = encode_chat_usage(&usage);
            let mut usage_chunk = json!({
                "id": self.response_id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [],
                "usage": usage,
            });
            if let Some(tier) = &self.service_tier {
                usage_chunk["service_tier"] = Value::String(tier.clone());
            }
            out.push(OutboundSseFrame::Event(SseEvent {
                event: None,
                data: usage_chunk,
            }));
        }
        out.push(OutboundSseFrame::Done);
        out
    }

    fn ensure_role(&mut self) -> Vec<OutboundSseFrame> {
        if self.role_sent {
            return Vec::new();
        }
        self.role_sent = true;
        vec![self.chunk(json!({ "role": "assistant" }), None)]
    }

    fn arguments_chunk(&self, index: u64, arguments: &str) -> OutboundSseFrame {
        let call = json!({"index": index, "function": {"arguments": arguments}});
        self.chunk(json!({"tool_calls": [call]}), None)
    }

    fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> OutboundSseFrame {
        let choice = json!({
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        });
        let mut data = json!({
            "id": self.response_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [choice],
        });
        if let Some(tier) = &self.service_tier {
            data["service_tier"] = Value::String(tier.clone());
        }
        if self.include_usage == Some(true) {
            data["usage"] = Value::Null;
        }
        OutboundSseFrame::Event(SseEvent { event: None, data })
    }
}
