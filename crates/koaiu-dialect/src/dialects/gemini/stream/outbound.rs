//! [`crate::ir::stream::IrStreamEvent`] → Google Gemini `streamGenerateContent?alt=sse` encoder.

use std::collections::{BTreeMap, HashSet};

use serde_json::{Map, Value, json};

use crate::{
    DialectError, Result,
    dialects::gemini::{
        self,
        codec::{encode_gemini_usage, ir_stop_reason_to_gemini},
        grounding::{GroundingMetadata, MAX_GROUNDING_CITATION_BYTES, MAX_GROUNDING_CITATIONS},
    },
    ir::{
        IrCallSignature, IrReasoningReplay, IrStopReason, IrUsage,
        joined_text::{JoinedText, char_range},
        stream::{IrStreamEvent, OutboundSseFrame},
    },
    sse::{SseEvent, serialize_sse_payload_into},
    tools::arguments::{completed_object, is_unfinished},
    translate::MAX_SSE_EVENT_BYTES,
};

const MAX_GROUNDING_TEXT_BYTES: usize = 1024 * 1024;
const MAX_OPEN_TOOLS: usize = 256;
#[derive(Debug)]
struct OpenGeminiOutTool {
    call_id: String,
    name: String,
    thought_signature: Option<String>,
    arguments: String,
    done: bool,
}

#[derive(Debug, Default)]
pub(crate) struct GeminiStreamOut {
    terminal_sent: bool,
    response_id: String,
    model: String,
    /// The visible text, to count positions in bytes. Text without a slot
    /// has no citations.
    text: JoinedText<Option<usize>>,
    retained_text: String,
    text_cut: bool,
    grounding: GroundingMetadata,
    annotations: Vec<(usize, Value)>,
    grounding_entries: usize,
    grounding_bytes: usize,
    open_tools: BTreeMap<usize, OpenGeminiOutTool>,
    open_tools_bytes: usize,
    emitted_signatures: HashSet<usize>,
    usage: Option<IrUsage>,
}

#[derive(serde::Serialize)]
struct GeminiTextChunk<'a> {
    candidates: [GeminiTextCandidate<'a>; 1],
    #[serde(rename = "responseId", skip_serializing_if = "Option::is_none")]
    response_id: Option<&'a str>,
    #[serde(rename = "modelVersion", skip_serializing_if = "Option::is_none")]
    model_version: Option<&'a str>,
}

#[derive(serde::Serialize)]
struct GeminiTextCandidate<'a> {
    index: u64,
    content: GeminiTextContent<'a>,
}

#[derive(serde::Serialize)]
struct GeminiTextContent<'a> {
    role: &'static str,
    parts: [GeminiTextPart<'a>; 1],
}

#[derive(serde::Serialize)]
struct GeminiTextPart<'a> {
    text: &'a str,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    thought: bool,
}

impl GeminiStreamOut {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn record_text(&mut self, slot: Option<usize>, text: &str) {
        self.text.push(slot, text);
        self.text_cut |=
            self.retained_text.len().saturating_add(text.len()) > MAX_GROUNDING_TEXT_BYTES;
        if !self.text_cut {
            self.retained_text.push_str(text);
        }
    }

    /// Whether a source of this size can still be kept until the end.
    fn charge_grounding(&mut self, bytes: usize) -> bool {
        let total = self.grounding_bytes.saturating_add(bytes);
        let fits = self.grounding_entries < MAX_GROUNDING_CITATIONS
            && total <= MAX_GROUNDING_CITATION_BYTES;
        if fits {
            self.grounding_entries += 1;
            self.grounding_bytes = total;
        }
        fits
    }

    fn write_text_chunk(&self, text: &str, thought: bool, out: &mut Vec<u8>) {
        let payload = GeminiTextChunk {
            candidates: [GeminiTextCandidate {
                index: 0,
                content: GeminiTextContent {
                    role: "model",
                    parts: [GeminiTextPart { text, thought }],
                },
            }],
            response_id: (!self.response_id.is_empty()).then_some(self.response_id.as_str()),
            model_version: (!self.model.is_empty()).then_some(self.model.as_str()),
        };
        serialize_sse_payload_into(None, &payload, out);
    }

    pub(crate) fn push_into(&mut self, event: IrStreamEvent, out: &mut Vec<u8>) -> Result<()> {
        if self.terminal_sent {
            return Ok(());
        }
        match event {
            IrStreamEvent::TextDelta { slot, text, .. } if !text.is_empty() => {
                self.record_text(Some(slot), &text);
                self.write_text_chunk(&text, false, out);
            }
            IrStreamEvent::RefusalDelta { text, .. } if !text.is_empty() => {
                self.record_text(None, &text);
                self.write_text_chunk(&text, false, out);
            }
            IrStreamEvent::TextDelta { .. } | IrStreamEvent::RefusalDelta { .. } => {}
            IrStreamEvent::ReasoningDelta { text, .. } => {
                if text.is_empty() {
                    return Ok(());
                }
                self.write_text_chunk(&text, true, out);
            }
            other => {
                for frame in self.push_cold(other)? {
                    frame.write_to(out);
                }
            }
        }
        Ok(())
    }

    fn charge_tool_bytes(&mut self, additional: usize) -> Result<()> {
        let next = self.open_tools_bytes.saturating_add(additional);
        if next > MAX_SSE_EVENT_BYTES {
            return Err(DialectError::UnexpectedShape(
                "tool arguments exceeded stream byte limit",
            ));
        }
        self.open_tools_bytes = next;
        Ok(())
    }

    /// Send finished calls in the order they were made. A later call that
    /// finishes first waits, because the position of a part has a meaning.
    fn flush_tools(&mut self) -> Vec<OutboundSseFrame> {
        let mut parts = Vec::new();
        while let Some(entry) = self.open_tools.first_entry() {
            let tool = entry.get();
            // Whether malformed arguments are an error depends on the stop.
            if !tool.done || completed_object(&tool.arguments).is_err() {
                break;
            }
            let tool = entry.remove();
            self.open_tools_bytes = self.open_tools_bytes.saturating_sub(tool.arguments.len());
            parts.extend(encode_out_tool_part(tool));
        }
        parts
            .into_iter()
            .map(|part| self.part_chunk(vec![part]))
            .collect()
    }

    fn push_cold(&mut self, event: IrStreamEvent) -> Result<Vec<OutboundSseFrame>> {
        if self.terminal_sent {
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
                Vec::new()
            }
            IrStreamEvent::TextDelta { .. }
            | IrStreamEvent::RefusalDelta { .. }
            | IrStreamEvent::ReasoningDelta { .. } => {
                unreachable!("hot deltas are written directly in push_into")
            }
            IrStreamEvent::TextAnnotation {
                slot, annotation, ..
            } => {
                let bytes = crate::json_serialized_len(&annotation.raw).unwrap_or(usize::MAX);
                if self.charge_grounding(bytes) {
                    self.annotations.push((slot, annotation.raw));
                }
                Vec::new()
            }
            IrStreamEvent::ReasoningStart {
                slot,
                replay: Some(IrReasoningReplay::GeminiSignature(sig)),
            }
            | IrStreamEvent::ReasoningReplay {
                slot,
                replay: IrReasoningReplay::GeminiSignature(sig),
            }
            | IrStreamEvent::ReasoningDone {
                slot,
                replay: Some(IrReasoningReplay::GeminiSignature(sig)),
                ..
            } => {
                if sig.is_empty()
                    || self.emitted_signatures.len() >= MAX_GROUNDING_CITATIONS
                    || !self.emitted_signatures.insert(slot)
                {
                    return Ok(Vec::new());
                }
                vec![self.part_chunk(vec![gemini::Part {
                    text: Some(String::new()),
                    thought: true,
                    thought_signature: Some(sig),
                    ..gemini::Part::default()
                }])]
            }
            IrStreamEvent::ToolCallStart {
                slot,
                call_id,
                name,
                thought_signature,
            } => {
                if self.open_tools.len() >= MAX_OPEN_TOOLS && !self.open_tools.contains_key(&slot) {
                    return Err(DialectError::UnexpectedShape(
                        "tool call count exceeded stream limit",
                    ));
                }
                let sig = match thought_signature {
                    Some(IrCallSignature::Gemini(s)) if !s.is_empty() => Some(s),
                    _ => None,
                };
                if let Some(prev) = self.open_tools.insert(
                    slot,
                    OpenGeminiOutTool {
                        call_id,
                        name,
                        thought_signature: sig,
                        arguments: String::new(),
                        done: false,
                    },
                ) {
                    self.open_tools_bytes =
                        self.open_tools_bytes.saturating_sub(prev.arguments.len());
                }
                Vec::new()
            }
            IrStreamEvent::ToolCallArgsDelta { slot, delta } => {
                if self.open_tools.contains_key(&slot) {
                    self.charge_tool_bytes(delta.len())?;
                }
                if let Some(tool) = self.open_tools.get_mut(&slot) {
                    tool.arguments.push_str(&delta);
                }
                Vec::new()
            }
            IrStreamEvent::ToolCallIncomplete { slot } => {
                if let Some(tool) = self.open_tools.remove(&slot) {
                    self.open_tools_bytes =
                        self.open_tools_bytes.saturating_sub(tool.arguments.len());
                }
                self.flush_tools()
            }
            IrStreamEvent::ToolCallDone {
                slot,
                final_arguments,
                close_item,
            } => {
                if let Some(args) = final_arguments
                    && let Some(tool) = self.open_tools.get_mut(&slot)
                {
                    self.open_tools_bytes =
                        self.open_tools_bytes.saturating_sub(tool.arguments.len());
                    tool.arguments = args;
                    let bytes = tool.arguments.len();
                    self.charge_tool_bytes(bytes)?;
                }
                if let Some(tool) = self.open_tools.get_mut(&slot) {
                    tool.done |= close_item;
                }
                self.flush_tools()
            }
            IrStreamEvent::WebSearch {
                query,
                mut hits,
                rendered_text,
                ..
            } => {
                // The end of the stream reports searches and citations together.
                if query.is_some() || !hits.is_empty() {
                    let query = query.filter(|query| self.charge_grounding(query.len()));
                    hits.retain(|hit| self.charge_grounding(hit.url.len() + hit.title.len()));
                    self.grounding.add_search(query.as_deref(), &hits);
                    return Ok(Vec::new());
                }
                if let Some(text) = rendered_text
                    && !text.is_empty()
                {
                    self.record_text(None, &text);
                    return Ok(vec![self.part_chunk(vec![gemini::Part {
                        text: Some(text),
                        ..gemini::Part::default()
                    }])]);
                }
                Vec::new()
            }
            IrStreamEvent::Usage(usage) => {
                self.usage = Some(usage);
                Vec::new()
            }
            IrStreamEvent::Finish { reason } => self.on_finish(reason)?,
            IrStreamEvent::Failed { code, message, .. } => self.on_failed(code, message),
            IrStreamEvent::TextStart { .. }
            | IrStreamEvent::TextDone { .. }
            | IrStreamEvent::ReasoningStart { .. }
            | IrStreamEvent::ReasoningReplay { .. }
            | IrStreamEvent::ReasoningDone { .. }
            | IrStreamEvent::Ping
            | IrStreamEvent::ServiceTier(_) => Vec::new(),
        })
    }

    fn part_chunk(&self, parts: Vec<gemini::Part>) -> OutboundSseFrame {
        let mut data = json!({
            "candidates": [{
                "index": 0,
                "content": {
                    "role": "model",
                    "parts": parts,
                },
            }],
        });
        if !self.response_id.is_empty() {
            data["responseId"] = Value::String(self.response_id.clone());
        }
        if !self.model.is_empty() {
            data["modelVersion"] = Value::String(self.model.clone());
        }
        OutboundSseFrame::Event(SseEvent { event: None, data })
    }

    fn take_grounding(&mut self) -> Option<Value> {
        let mut grounding = std::mem::take(&mut self.grounding);
        let known_chars = self.text_cut.then(|| self.retained_text.chars().count());
        for (slot, mut annotation) in std::mem::take(&mut self.annotations) {
            self.text.place(Some(slot), &mut annotation);
            let end = char_range(&annotation).map(|(_, end)| end);
            let is_known = known_chars.is_none_or(|known| end.is_none_or(|end| end <= known));
            // Without its text, a citation still names its source.
            let text = if is_known { &self.retained_text } else { "" };
            grounding.add_citation(&annotation, text, None);
        }
        grounding.into_value()
    }

    fn on_finish(&mut self, reason: IrStopReason) -> Result<Vec<OutboundSseFrame>> {
        self.terminal_sent = true;
        let parts = std::mem::take(&mut self.open_tools)
            .into_values()
            // A part cannot say that its arguments were cut off.
            .filter(|tool| !(reason.stops_early() && is_unfinished(&tool.arguments)))
            .map(encode_out_tool_part)
            .collect::<Result<Vec<_>>>()?;
        let mut candidate = json!({
            "index": 0,
            "finishReason": ir_stop_reason_to_gemini(reason),
        });
        if !parts.is_empty() {
            candidate["content"] = json!({
                "role": "model",
                "parts": parts,
            });
        }
        if let Some(metadata) = self.take_grounding() {
            candidate["groundingMetadata"] = metadata;
        }
        let mut data = json!({
            "candidates": [candidate],
        });
        if let Some(usage) = self.usage.take() {
            data["usageMetadata"] = encode_gemini_usage(&usage);
        }
        if !self.response_id.is_empty() {
            data["responseId"] = Value::String(self.response_id.clone());
        }
        if !self.model.is_empty() {
            data["modelVersion"] = Value::String(self.model.clone());
        }
        Ok(vec![OutboundSseFrame::Event(SseEvent {
            event: None,
            data,
        })])
    }

    fn on_failed(&mut self, code: Option<String>, message: String) -> Vec<OutboundSseFrame> {
        self.terminal_sent = true;
        let code_str = code.as_deref().unwrap_or("INTERNAL");
        let data = if matches!(
            code_str,
            "MALFORMED_FUNCTION_CALL"
                | "UNEXPECTED_TOOL_CALL"
                | "TOO_MANY_TOOL_CALLS"
                | "MISSING_THOUGHT_SIGNATURE"
        ) {
            let mut resp = json!({
                "candidates": [{
                    "index": 0,
                    "finishReason": code_str,
                }],
            });
            if let Some(usage) = self.usage.take() {
                resp["usageMetadata"] = encode_gemini_usage(&usage);
            }
            resp
        } else {
            json!({
                "error": {
                    "status": code_str,
                    "message": message,
                }
            })
        };
        vec![OutboundSseFrame::Event(SseEvent { event: None, data })]
    }
}

fn encode_out_tool_part(tool: OpenGeminiOutTool) -> Result<gemini::Part> {
    let args = completed_object(&tool.arguments)?;
    Ok(gemini::Part {
        thought_signature: tool.thought_signature,
        function_call: Some(gemini::FunctionCall {
            name: tool.name,
            args: Some(args),
            id: tool.call_id,
            partial_args: None,
            will_continue: false,
            extra: Map::new(),
        }),
        ..gemini::Part::default()
    })
}
