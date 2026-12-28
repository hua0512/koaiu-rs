//! [`crate::ir::stream::IrStreamEvent`] → Google Gemini `streamGenerateContent?alt=sse` encoder.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::{Map, Value, json};

use crate::{
    dialects::gemini::{
        self,
        codec::{encode_gemini_usage, ir_stop_reason_to_gemini},
        grounding::{
            MAX_GROUNDING_CITATION_BYTES, MAX_GROUNDING_CITATIONS, collect_grounding_annotation,
        },
    },
    ir::{
        IrCallSignature, IrReasoningReplay, IrStopReason, IrUsage,
        stream::{IrStreamEvent, OutboundSseFrame},
    },
    sse::{SseEvent, serialize_sse_payload_into},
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
}

#[derive(Debug, Default)]
pub(crate) struct GeminiStreamOut {
    terminal_sent: bool,
    response_id: String,
    model: String,
    accumulated_text: String,
    annotations: Vec<Value>,
    annotations_bytes: usize,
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

    fn record_retained_text(&mut self, text: &str) {
        if self.accumulated_text.len().saturating_add(text.len()) <= MAX_GROUNDING_TEXT_BYTES {
            self.accumulated_text.push_str(text);
        }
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

    pub(crate) fn push_into(&mut self, event: IrStreamEvent, out: &mut Vec<u8>) {
        if self.terminal_sent {
            return;
        }
        match event {
            IrStreamEvent::TextDelta { text, .. } | IrStreamEvent::RefusalDelta { text, .. } => {
                if text.is_empty() {
                    return;
                }
                self.record_retained_text(&text);
                self.write_text_chunk(&text, false, out);
            }
            IrStreamEvent::ReasoningDelta { text, .. } => {
                if text.is_empty() {
                    return;
                }
                self.write_text_chunk(&text, true, out);
            }
            other => {
                for frame in self.push_cold(other) {
                    frame.write_to(out);
                }
            }
        }
    }

    fn push_cold(&mut self, event: IrStreamEvent) -> Vec<OutboundSseFrame> {
        if self.terminal_sent {
            return Vec::new();
        }
        match event {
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
            IrStreamEvent::TextAnnotation { annotation, .. } => {
                if self.annotations.len() < MAX_GROUNDING_CITATIONS {
                    let bytes = crate::json_serialized_len(&annotation.raw).unwrap_or(0);
                    if self.annotations_bytes.saturating_add(bytes) <= MAX_GROUNDING_CITATION_BYTES
                    {
                        self.annotations_bytes += bytes;
                        self.annotations.push(annotation.raw);
                    }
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
                    return Vec::new();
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
                    return Vec::new();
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
                    },
                ) {
                    self.open_tools_bytes =
                        self.open_tools_bytes.saturating_sub(prev.arguments.len());
                }
                Vec::new()
            }
            IrStreamEvent::ToolCallArgsDelta { slot, delta } => {
                if let Some(tool) = self.open_tools.get_mut(&slot)
                    && self.open_tools_bytes.saturating_add(delta.len()) <= MAX_SSE_EVENT_BYTES
                {
                    self.open_tools_bytes += delta.len();
                    tool.arguments.push_str(&delta);
                }
                Vec::new()
            }
            IrStreamEvent::ToolCallIncomplete { slot } => {
                if let Some(tool) = self.open_tools.remove(&slot) {
                    self.open_tools_bytes =
                        self.open_tools_bytes.saturating_sub(tool.arguments.len());
                }
                Vec::new()
            }
            IrStreamEvent::ToolCallDone {
                slot,
                final_arguments,
                close_item,
            } => {
                if let Some(args) = final_arguments
                    && let Some(tool) = self.open_tools.get_mut(&slot)
                {
                    let next_bytes = self
                        .open_tools_bytes
                        .saturating_sub(tool.arguments.len())
                        .saturating_add(args.len());
                    if next_bytes <= MAX_SSE_EVENT_BYTES {
                        self.open_tools_bytes = next_bytes;
                        tool.arguments = args;
                    }
                }
                if close_item && let Some(tool) = self.open_tools.remove(&slot) {
                    self.open_tools_bytes =
                        self.open_tools_bytes.saturating_sub(tool.arguments.len());
                    return vec![self.part_chunk(vec![encode_out_tool_part(tool)])];
                }
                Vec::new()
            }
            IrStreamEvent::WebSearch {
                query,
                hits,
                rendered_text,
                ..
            } => {
                if query.is_some() || !hits.is_empty() {
                    let mut metadata = Map::new();
                    if let Some(query) = query {
                        let queries: Vec<String> = query
                            .split("; ")
                            .map(str::trim)
                            .filter(|q| !q.is_empty())
                            .map(str::to_owned)
                            .collect();
                        if !queries.is_empty() {
                            metadata.insert("webSearchQueries".to_owned(), json!(queries));
                        }
                    }
                    let chunks: Vec<Value> = hits
                        .into_iter()
                        .map(|hit| json!({ "web": { "uri": hit.url, "title": hit.title } }))
                        .collect();
                    metadata.insert("groundingChunks".to_owned(), Value::Array(chunks));
                    let mut data = json!({
                        "candidates": [{
                            "index": 0,
                            "content": { "role": "model", "parts": [] },
                            "groundingMetadata": Value::Object(metadata),
                        }],
                    });
                    if !self.response_id.is_empty() {
                        data["responseId"] = Value::String(self.response_id.clone());
                    }
                    if !self.model.is_empty() {
                        data["modelVersion"] = Value::String(self.model.clone());
                    }
                    return vec![OutboundSseFrame::Event(SseEvent { event: None, data })];
                }
                if let Some(text) = rendered_text
                    && !text.is_empty()
                {
                    self.record_retained_text(&text);
                    return vec![self.part_chunk(vec![gemini::Part {
                        text: Some(text),
                        ..gemini::Part::default()
                    }])];
                }
                Vec::new()
            }
            IrStreamEvent::Usage(usage) => {
                self.usage = Some(usage);
                Vec::new()
            }
            IrStreamEvent::Finish { reason } => self.on_finish(reason),
            IrStreamEvent::Failed { code, message, .. } => self.on_failed(code, message),
            IrStreamEvent::TextStart { .. }
            | IrStreamEvent::TextDone { .. }
            | IrStreamEvent::ReasoningStart { .. }
            | IrStreamEvent::ReasoningReplay { .. }
            | IrStreamEvent::ReasoningDone { .. }
            | IrStreamEvent::Ping
            | IrStreamEvent::ServiceTier(_) => Vec::new(),
        }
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

    fn on_finish(&mut self, reason: IrStopReason) -> Vec<OutboundSseFrame> {
        self.terminal_sent = true;
        let parts: Vec<gemini::Part> = std::mem::take(&mut self.open_tools)
            .into_values()
            .map(encode_out_tool_part)
            .collect();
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
        if !self.annotations.is_empty() {
            let mut url_to_chunk = HashMap::new();
            let mut grounding_chunks = Vec::new();
            let mut grounding_supports = Vec::new();
            for ann in &self.annotations {
                collect_grounding_annotation(
                    ann,
                    &self.accumulated_text,
                    None,
                    &mut url_to_chunk,
                    &mut grounding_chunks,
                    &mut grounding_supports,
                );
            }
            if !grounding_chunks.is_empty() {
                candidate["groundingMetadata"] = json!({
                    "groundingChunks": grounding_chunks,
                    "groundingSupports": grounding_supports,
                });
            }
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
        vec![OutboundSseFrame::Event(SseEvent { event: None, data })]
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

fn encode_out_tool_part(tool: OpenGeminiOutTool) -> gemini::Part {
    let args = serde_json::from_str::<Value>(&tool.arguments)
        .ok()
        .filter(Value::is_object)
        .unwrap_or_else(|| {
            if tool.arguments.trim().is_empty() {
                json!({})
            } else {
                json!({ "input": tool.arguments })
            }
        });
    gemini::Part {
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
    }
}
