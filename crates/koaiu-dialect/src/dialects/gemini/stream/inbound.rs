//! Google Gemini `streamGenerateContent?alt=sse` → [`crate::ir::stream::IrStreamEvent`] decoder.

use std::{borrow::Cow, collections::HashSet};

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{
    Dialect, DialectError, Result,
    dialects::gemini::{
        self,
        codec::{
            decode_gemini_usage, format_server_side_part, gemini_failed_finish_message,
            gemini_finish_reason_to_status,
        },
        grounding::{
            GroundingCitation, MAX_GROUNDING_CITATION_BYTES, MAX_GROUNDING_CITATIONS,
            citation_char_range, grounding_citations_with_chunks, grounding_search,
        },
    },
    ir::{
        CallIds, IrAnnotation, IrCallSignature, IrReasoningReplay, IrStopReason, ReturnContext,
        stream::{FastDeltaFacts, IrStreamEvent, NonNullU64, OutboundStream, Presence, SingleItem},
    },
    sse::SseEvent,
    translate::MAX_SSE_EVENT_BYTES,
};

const MAX_CLOSED_TEXT_SLOTS: usize = 256;
const MAX_RETAINED_TEXT_BYTES: usize = 2 * 1024 * 1024;
const MAX_PART_SPANS_PER_SLOT: usize = 512;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OpenGeminiKind {
    Text,
    Reasoning,
}

#[derive(Clone, Copy, Debug)]
struct PartTextSpan {
    part_index: usize,
    slot_byte_start: usize,
    slot_byte_end: usize,
    slot_char_start: usize,
}

#[derive(Debug)]
struct OpenGeminiItem {
    slot: usize,
    kind: OpenGeminiKind,
    byte_offset: usize,
    char_len: usize,
    part_spans: Vec<PartTextSpan>,
    content: String,
    signature: Option<String>,
}

#[derive(Debug)]
struct ClosedTextSlot {
    slot: usize,
    byte_offset: usize,
    part_spans: Vec<PartTextSpan>,
    text: String,
    emitted_citations: HashSet<(usize, usize, String, String)>,
}

#[derive(Debug)]
pub(crate) struct GeminiStreamIn {
    target: Dialect,
    return_context: ReturnContext,
    call_ids: CallIds,
    projection: crate::translate::ReplayProjection,
    created_sent: bool,
    terminal_sent: bool,
    next_slot: usize,
    total_text_bytes: usize,
    open: Option<OpenGeminiItem>,
    closed_texts: Vec<ClosedTextSlot>,
    closed_texts_bytes: usize,
    partial_call: Option<gemini::PartialFunctionCall>,
    usage: Option<Box<gemini::UsageMetadata>>,
    finish_reason: Option<String>,
    grounding_chunks: Vec<Value>,
    grounding_chunks_bytes: usize,
    grounding_queries: Vec<String>,
    grounding_search_emitted: bool,
    grounding_searched: bool,
    grounding_citations: Vec<GroundingCitation>,
    grounding_citations_bytes: usize,
    seen_citations: HashSet<(Option<usize>, usize, usize, String, String)>,
    prompt_blocked: bool,
    has_usable_output: bool,
}

impl GeminiStreamIn {
    #[must_use]
    pub(crate) fn new(
        target: Dialect,
        return_context: ReturnContext,
        projection: crate::translate::ReplayProjection,
    ) -> Self {
        Self {
            projection,
            target,
            call_ids: return_context.reply_call_ids(),
            return_context,
            created_sent: false,
            terminal_sent: false,
            next_slot: 0,
            total_text_bytes: 0,
            open: None,
            closed_texts: Vec::new(),
            closed_texts_bytes: 0,
            partial_call: None,
            usage: None,
            finish_reason: None,
            grounding_chunks: Vec::new(),
            grounding_chunks_bytes: 0,
            grounding_queries: Vec::new(),
            grounding_search_emitted: false,
            grounding_searched: false,
            grounding_citations: Vec::new(),
            grounding_citations_bytes: 0,
            seen_citations: HashSet::new(),
            prompt_blocked: false,
            has_usable_output: false,
        }
    }

    pub(crate) fn push(&mut self, event: &SseEvent) -> Result<Vec<IrStreamEvent>> {
        if self.terminal_sent {
            return Ok(Vec::new());
        }
        let Chunk {
            candidates,
            response_id,
            model_version,
        } = parse_chunk(&event.data)?;
        gemini::validate_translated_candidates(&candidates, self.target)?;

        let mut out = Vec::new();
        if !self.created_sent {
            self.created_sent = true;
            out.push(IrStreamEvent::Start {
                id: if response_id.is_empty() {
                    gemini::next_fallback_response_id()
                } else {
                    response_id
                },
                model: model_version,
                created_at: None,
                service_tier: None,
            });
        }

        if let Some(raw_usage) = gemini::usage_metadata(&event.data) {
            merge_usage_metadata(
                &mut self.usage,
                raw_usage,
                event.data.get("usageMetadata").is_some(),
            )?;
        }
        if event
            .data
            .get("promptFeedback")
            .and_then(|feedback| feedback.get("blockReason"))
            .and_then(Value::as_str)
            .is_some_and(gemini::is_prompt_block_reason)
        {
            self.prompt_blocked = true;
        }

        if let Some(candidate) = candidates.first() {
            if let Some(raw_queries) = candidate
                .extra
                .get("groundingMetadata")
                .and_then(|metadata| metadata.get("webSearchQueries"))
                .and_then(Value::as_array)
            {
                for query in raw_queries.iter().filter_map(Value::as_str) {
                    let trimmed = query.trim();
                    if !trimmed.is_empty()
                        && self.grounding_queries.len() < MAX_GROUNDING_CITATIONS
                        && !self.grounding_queries.iter().any(|q| q == trimmed)
                    {
                        self.grounding_queries.push(trimmed.to_owned());
                    }
                }
            }
            if let Some(frame_chunks) = candidate
                .extra
                .get("groundingMetadata")
                .and_then(|metadata| metadata.get("groundingChunks"))
                .and_then(Value::as_array)
                && !frame_chunks.is_empty()
            {
                let is_cumulative = !self.grounding_chunks.is_empty()
                    && frame_chunks.len() >= self.grounding_chunks.len()
                    && frame_chunks.first() == self.grounding_chunks.first();
                if is_cumulative {
                    self.grounding_chunks.clear();
                    self.grounding_chunks_bytes = 0;
                }
                for chunk in frame_chunks {
                    if self.grounding_chunks.len() >= MAX_GROUNDING_CITATIONS {
                        break;
                    }
                    let chunk_bytes = crate::json_serialized_len(chunk).unwrap_or(0);
                    if self.grounding_chunks_bytes.saturating_add(chunk_bytes)
                        > MAX_GROUNDING_CITATION_BYTES
                    {
                        break;
                    }
                    self.grounding_chunks_bytes += chunk_bytes;
                    self.grounding_chunks.push(chunk.clone());
                }
            }
            let citations =
                grounding_citations_with_chunks(&candidate.extra, &self.grounding_chunks);
            let mut added_any = false;
            for citation in citations {
                if self.grounding_citations.len() >= MAX_GROUNDING_CITATIONS {
                    break;
                }
                let entry_bytes = citation.url.len().saturating_add(citation.title.len());
                if self.grounding_citations_bytes.saturating_add(entry_bytes)
                    > MAX_GROUNDING_CITATION_BYTES
                {
                    break;
                }
                let key = (
                    citation.part_index,
                    citation.start_byte,
                    citation.end_byte,
                    citation.url.clone(),
                    citation.title.clone(),
                );
                if self.seen_citations.insert(key) {
                    self.grounding_citations_bytes += entry_bytes;
                    self.grounding_citations.push(citation);
                    added_any = true;
                }
            }
            if added_any {
                out.extend(self.emit_late_grounding_annotations());
            }
            if !self.grounding_queries.is_empty() || !self.grounding_chunks.is_empty() {
                self.grounding_searched = true;
                if !self.grounding_search_emitted && !self.has_usable_output {
                    out.extend(self.emit_grounding_search(&candidate.extra));
                }
            }
        }
        if let Some(candidate) = candidates.into_iter().next() {
            if let Some(content) = candidate.content {
                for (index, part) in content.parts.into_iter().enumerate() {
                    gemini::validate_streaming_translated_part(&part, index, self.target)?;
                    out.extend(self.push_part(index, part)?);
                }
            }
            if gemini::is_finish_reason(&candidate.finish_reason) {
                self.finish_reason = Some(candidate.finish_reason);
            }
        }

        if let Some(error) = event.data.get("error").filter(|error| !error.is_null()) {
            self.partial_call = None;
            out.extend(self.emit_failed(error));
            return Ok(out);
        }

        if (self.finish_reason.is_some() || self.prompt_blocked)
            && let Some(partial) = self.partial_call.take()
        {
            // Only a reply that stopped early can end inside a call.
            let reason = self.finish_reason.as_deref().unwrap_or("SAFETY");
            if gemini_finish_reason_to_status(reason).0 != "incomplete" {
                return Err(gemini::incomplete_partial_call_error(self.target));
            }
            out.extend(self.push_unfinished_call(partial)?);
        }
        if (self.finish_reason.is_some() || self.prompt_blocked)
            && self
                .open
                .as_ref()
                .is_some_and(|open| open.kind == OpenGeminiKind::Reasoning)
        {
            out.extend(self.close_open_item());
        }
        Ok(out)
    }

    pub(crate) fn try_push_raw_delta(
        &mut self,
        _event_name: Option<&str>,
        json: &str,
        outbound: &mut OutboundStream,
        out: &mut Vec<u8>,
    ) -> Result<Option<FastDeltaFacts>> {
        if !self.created_sent || self.terminal_sent || self.partial_call.is_some() {
            return Ok(None);
        }
        let Ok(frame) = serde_json::from_str::<RawGeminiDeltaFrame<'_>>(json) else {
            return Ok(None);
        };
        if !frame.error.is_absent()
            || !frame.prompt_feedback.is_absent()
            || !frame.usage_metadata.is_absent()
            || !frame.usage_metadata_snake.is_absent()
            || !frame.grounding_metadata.is_absent()
            || !frame.grounding_metadata_snake.is_absent()
        {
            return Ok(None);
        }
        let candidate = frame.candidates.0;
        if !candidate.grounding_metadata.is_absent()
            || !candidate.grounding_metadata_snake.is_absent()
            || candidate.index.0.is_some_and(|index| index != 0)
            || candidate
                .finish_reason
                .as_deref()
                .is_some_and(|reason| !reason.is_empty())
        {
            return Ok(None);
        }
        let Some(content) = candidate.content else {
            return Ok(Some(FastDeltaFacts::GeminiTextDelta {
                saw_visible: false,
                saw_thought: false,
            }));
        };
        // Pre-validate every part and text byte budget before mutating state.
        let mut total_text_bytes = 0usize;
        for part in &content.parts {
            if !part.thought_signature.is_absent()
                || !part.inline_data.is_absent()
                || !part.file_data.is_absent()
                || !part.function_call.is_absent()
                || !part.function_response.is_absent()
                || !part.tool_call.is_absent()
                || !part.tool_response.is_absent()
                || !part.executable_code.is_absent()
                || !part.code_execution_result.is_absent()
            {
                return Ok(None);
            }
            if let Some(text) = part.text.as_deref() {
                total_text_bytes = total_text_bytes.saturating_add(text.len());
            }
        }
        let open_len = self.open.as_ref().map_or(0, |open| open.content.len());
        if open_len.saturating_add(total_text_bytes) > MAX_SSE_EVENT_BYTES {
            return Ok(None);
        }

        let mut saw_visible = false;
        let mut saw_thought = false;
        for (index, part) in content.parts.into_iter().enumerate() {
            if part.thought {
                let Some(text) = part.text.filter(|text| !text.is_empty()) else {
                    continue;
                };
                saw_thought = true;
                for event in self.push_text(
                    text.into_owned(),
                    OpenGeminiKind::Reasoning,
                    Some(index),
                    None,
                )? {
                    outbound.push_into(event, out)?;
                }
            } else if let Some(text) = part.text
                && !text.is_empty()
            {
                saw_visible = true;
                for event in
                    self.push_text(text.into_owned(), OpenGeminiKind::Text, Some(index), None)?
                {
                    outbound.push_into(event, out)?;
                }
            }
        }
        Ok(Some(FastDeltaFacts::GeminiTextDelta {
            saw_visible,
            saw_thought,
        }))
    }

    pub(crate) fn finish(&mut self) -> Result<Vec<IrStreamEvent>> {
        if self.terminal_sent {
            return Ok(Vec::new());
        }
        if self.partial_call.is_some() {
            return Err(gemini::incomplete_partial_call_error(self.target));
        }
        if self.finish_reason.is_some() || self.prompt_blocked {
            return Ok(self.emit_terminal());
        }
        Err(gemini::missing_terminal_error(self.target))
    }

    fn alloc_slot(&mut self) -> usize {
        let slot = self.next_slot;
        self.next_slot += 1;
        slot
    }

    fn push_part(&mut self, part_index: usize, part: gemini::Part) -> Result<Vec<IrStreamEvent>> {
        let gemini::Part {
            text,
            thought,
            thought_signature,
            inline_data,
            file_data,
            function_call,
            function_response,
            tool_call,
            tool_response,
            executable_code,
            code_execution_result,
            media_resolution: _,
            extra: _,
        } = part;

        if let Some(call) = function_call {
            if self.partial_call.is_some() || call.partial_args.is_some() || call.will_continue {
                return self.push_partial_function_call(call, thought_signature);
            }
            return self.push_function_call(call, thought_signature);
        }
        if self.partial_call.is_some()
            && (thought
                || text.is_some()
                || inline_data.is_some()
                || file_data.is_some()
                || function_response.is_some()
                || tool_call.is_some()
                || tool_response.is_some()
                || executable_code.is_some()
                || code_execution_result.is_some())
        {
            return Err(gemini::incomplete_partial_call_error(self.target));
        }
        if thought {
            if text.as_deref().is_none_or(str::is_empty)
                && thought_signature.as_deref().is_none_or(str::is_empty)
            {
                return Ok(Vec::new());
            }
            return self.push_text(
                text.unwrap_or_default(),
                OpenGeminiKind::Reasoning,
                Some(part_index),
                thought_signature,
            );
        }
        if let Some(text) = text {
            let mut out = Vec::new();
            let mut signature = thought_signature.filter(|s| !s.is_empty());
            if self.target == Dialect::AnthropicMessages
                && let Some(sig) = signature.take()
            {
                // A text signature can complete the preceding thought while
                // its block is open. Do not invent an empty thinking block.
                if let Some(open) = self.open.as_mut()
                    && open.kind == OpenGeminiKind::Reasoning
                    && open.signature.is_none()
                {
                    open.signature = Some(sig);
                } else {
                    self.projection
                        .unrepresentable("/candidates/content/parts/thoughtSignature")?;
                }
            }
            if !text.is_empty() {
                out.extend(self.push_text(text, OpenGeminiKind::Text, Some(part_index), None)?);
            }
            if let Some(sig) = signature {
                out.extend(self.close_open_item());
                let slot = self.alloc_slot();
                out.push(IrStreamEvent::ReasoningReplay {
                    slot,
                    replay: IrReasoningReplay::GeminiSignature(sig),
                });
            }
            return Ok(out);
        }
        if thought_signature.as_ref().is_some_and(|s| !s.is_empty()) {
            self.projection
                .unrepresentable("/candidates/content/parts/thoughtSignature")?;
        }
        if let Some(rendered) = format_server_side_part(
            tool_call.as_ref(),
            tool_response.as_ref(),
            executable_code.as_ref(),
            code_execution_result.as_ref(),
        ) {
            return self.push_text(rendered, OpenGeminiKind::Text, Some(part_index), None);
        }
        Ok(Vec::new())
    }

    fn push_partial_function_call(
        &mut self,
        call: gemini::FunctionCall,
        thought_signature: Option<String>,
    ) -> Result<Vec<IrStreamEvent>> {
        if self.partial_call.is_some()
            && call.args.is_some()
            && call.partial_args.is_none()
            && !call.will_continue
        {
            return Err(gemini::incomplete_partial_call_error(self.target));
        }
        let mut out = self.close_open_item();
        let mut partial = self.partial_call.take().unwrap_or_default();
        partial.apply_chunk(&call, thought_signature)?;
        if call.will_continue {
            self.partial_call = Some(partial);
            return Ok(out);
        }
        let (finalized_call, finalized_signature) = partial.into_function_call();
        out.extend(self.push_function_call(finalized_call, finalized_signature)?);
        Ok(out)
    }

    fn push_text(
        &mut self,
        text: String,
        kind: OpenGeminiKind,
        part_index: Option<usize>,
        signature: Option<String>,
    ) -> Result<Vec<IrStreamEvent>> {
        let mut out = Vec::new();
        if self.open.as_ref().is_none_or(|open| {
            open.kind != kind
                || (open.signature.is_some()
                    && (!text.is_empty()
                        || signature
                            .as_ref()
                            .is_some_and(|sig| open.signature.as_ref() != Some(sig))))
        }) {
            out.extend(self.close_open_item());
            let slot = self.alloc_slot();
            self.open = Some(OpenGeminiItem {
                slot,
                kind,
                byte_offset: self.total_text_bytes,
                char_len: 0,
                part_spans: Vec::new(),
                content: String::new(),
                signature: None,
            });
            match kind {
                OpenGeminiKind::Text => out.push(IrStreamEvent::TextStart { slot }),
                OpenGeminiKind::Reasoning => {
                    out.push(IrStreamEvent::ReasoningStart { slot, replay: None })
                }
            }
        }
        let Some(open) = self.open.as_mut() else {
            return Ok(out);
        };
        if let Some(sig) = signature.filter(|s| !s.is_empty()) {
            open.signature = Some(sig);
        }
        if text.is_empty() {
            return Ok(out);
        }
        if open.content.len().saturating_add(text.len()) > MAX_SSE_EVENT_BYTES {
            return Err(DialectError::UnexpectedShape(
                "gemini stream item exceeded size limit",
            ));
        }
        let span_byte_start = open.content.len();
        let span_char_start = open.char_len;
        let text_chars = text.chars().count();
        open.content.push_str(&text);
        open.char_len = open.char_len.saturating_add(text_chars);
        let span_byte_end = open.content.len();
        if kind == OpenGeminiKind::Text {
            self.total_text_bytes = self.total_text_bytes.saturating_add(text.len());
            if let Some(part_idx) = part_index {
                if let Some(last) = open
                    .part_spans
                    .last_mut()
                    .filter(|span| span.part_index == part_idx)
                {
                    last.slot_byte_end = span_byte_end;
                } else if open.part_spans.len() < MAX_PART_SPANS_PER_SLOT {
                    open.part_spans.push(PartTextSpan {
                        part_index: part_idx,
                        slot_byte_start: span_byte_start,
                        slot_byte_end: span_byte_end,
                        slot_char_start: span_char_start,
                    });
                }
            }
        }
        let slot = open.slot;
        self.has_usable_output = true;
        match kind {
            OpenGeminiKind::Text => out.push(IrStreamEvent::TextDelta {
                slot,
                text,
                logprobs: None,
            }),
            OpenGeminiKind::Reasoning => out.push(IrStreamEvent::ReasoningDelta { slot, text }),
        }
        Ok(out)
    }

    fn close_open_item(&mut self) -> Vec<IrStreamEvent> {
        let Some(open) = self.open.take() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        match open.kind {
            OpenGeminiKind::Text => {
                let mut closed = ClosedTextSlot {
                    slot: open.slot,
                    byte_offset: open.byte_offset,
                    part_spans: open.part_spans,
                    text: open.content,
                    emitted_citations: HashSet::new(),
                };
                out.extend(emit_citations_for_slot(
                    &mut closed,
                    &self.grounding_citations,
                ));
                if self.closed_texts.len() < MAX_CLOSED_TEXT_SLOTS
                    && self.closed_texts_bytes.saturating_add(closed.text.len())
                        <= MAX_RETAINED_TEXT_BYTES
                {
                    self.closed_texts_bytes += closed.text.len();
                    self.closed_texts.push(closed);
                }
                // Every text part emitted a delta. Only late citations need the full text.
                out.push(IrStreamEvent::TextDone {
                    slot: open.slot,
                    final_text: None,
                    close_item: true,
                });
            }
            OpenGeminiKind::Reasoning => {
                out.push(IrStreamEvent::ReasoningDone {
                    slot: open.slot,
                    final_text: Some(open.content),
                    replay: open.signature.map(IrReasoningReplay::GeminiSignature),
                    close_item: true,
                });
            }
        }
        out
    }

    fn emit_late_grounding_annotations(&mut self) -> Vec<IrStreamEvent> {
        if self
            .open
            .as_ref()
            .is_some_and(|open| open.kind == OpenGeminiKind::Text)
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        for closed in &mut self.closed_texts {
            out.extend(emit_citations_for_slot(closed, &self.grounding_citations));
        }
        out
    }

    fn push_function_call(
        &mut self,
        call: gemini::FunctionCall,
        thought_signature: Option<String>,
    ) -> Result<Vec<IrStreamEvent>> {
        let mut out = self.close_open_item();
        self.has_usable_output = true;
        let slot = self.alloc_slot();
        let call_id = self.call_ids.assign(call.id)?;
        let name = if call.name.is_empty() {
            "tool".to_owned()
        } else {
            call.name
        };
        let arguments = match call.args {
            Some(mut args) => {
                self.return_context
                    .coerce_gemini_tool_args(&name, &mut args);
                serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_owned())
            }
            None => "{}".to_owned(),
        };
        let sig = thought_signature
            .filter(|s| !s.is_empty())
            .map(IrCallSignature::Gemini);
        out.push(IrStreamEvent::ToolCallStart {
            slot,
            call_id,
            name,
            thought_signature: sig,
        });
        out.push(IrStreamEvent::ToolCallArgsDelta {
            slot,
            delta: arguments.clone(),
        });
        out.push(IrStreamEvent::ToolCallDone {
            slot,
            final_arguments: Some(arguments),
            close_item: true,
        });
        Ok(out)
    }

    /// The arguments arrive as paths and values, so there is no text to show.
    fn push_unfinished_call(
        &mut self,
        partial: gemini::PartialFunctionCall,
    ) -> Result<Vec<IrStreamEvent>> {
        if partial.name.is_empty() {
            return Ok(Vec::new());
        }
        let slot = self.alloc_slot();
        let call_id = self.call_ids.assign(partial.id)?;
        Ok(vec![
            IrStreamEvent::ToolCallStart {
                slot,
                call_id,
                name: partial.name,
                thought_signature: partial.thought_signature.map(IrCallSignature::Gemini),
            },
            IrStreamEvent::ToolCallIncomplete { slot },
        ])
    }

    fn emit_grounding_search(&mut self, extra: &Map<String, Value>) -> Vec<IrStreamEvent> {
        if self.grounding_search_emitted {
            return Vec::new();
        }
        let Some(search) = grounding_search(extra, &self.grounding_chunks, &self.grounding_queries)
        else {
            return Vec::new();
        };
        self.grounding_search_emitted = true;
        self.grounding_searched = true;
        let slot = self.alloc_slot();
        vec![IrStreamEvent::WebSearch {
            slot,
            id: Some("ws_gemini_0".to_owned()),
            query: search.query,
            hits: search.hits,
            failed: false,
            rendered_text: None,
        }]
    }

    fn emit_terminal(&mut self) -> Vec<IrStreamEvent> {
        let mut out = self.close_open_item();
        if !self.grounding_search_emitted && self.grounding_searched {
            out.extend(self.emit_grounding_search(&Map::new()));
        }
        self.terminal_sent = true;

        if let Some(usage) = self.usage.take() {
            let mut decoded = decode_gemini_usage(&usage, true);
            if self.grounding_searched && decoded.web_search_requests.is_none() {
                decoded.web_search_requests = Some(1);
            }
            out.push(IrStreamEvent::Usage(decoded));
        } else if self.grounding_searched && self.target == Dialect::AnthropicMessages {
            // A Messages stream always reports counts, and unknown ones are
            // zero. Other clients would take these zeros for a report.
            out.push(IrStreamEvent::Usage(crate::ir::IrUsage {
                web_search_requests: Some(1),
                ..crate::ir::IrUsage::default()
            }));
        }

        let raw_finish_reason = self.finish_reason.take();
        let (status, incomplete_reason) = match raw_finish_reason.as_deref() {
            Some(reason) => gemini_finish_reason_to_status(reason),
            None if self.prompt_blocked => ("incomplete", Some("content_filter")),
            None => ("completed", None),
        };

        if status == "failed" {
            let code = raw_finish_reason.unwrap_or_else(|| "MALFORMED_FUNCTION_CALL".to_owned());
            let message = gemini_failed_finish_message(&code).to_owned();
            out.push(IrStreamEvent::Failed {
                source: Dialect::GeminiGenerateContent,
                code: Some(code),
                error_type: None,
                message,
                statusless_request_error: false,
                raw_error: None,
            });
            return out;
        }

        if status == "completed" && !self.has_usable_output {
            out.push(IrStreamEvent::Failed {
                source: Dialect::GeminiGenerateContent,
                code: Some("empty_response".to_owned()),
                error_type: None,
                message: "upstream response completed without usable output".to_owned(),
                statusless_request_error: false,
                raw_error: None,
            });
            return out;
        }

        let reason = match (status, incomplete_reason) {
            ("incomplete", Some("content_filter")) => IrStopReason::ContentFilter,
            ("incomplete", _) => IrStopReason::MaxTokens,
            _ => IrStopReason::EndTurn,
        };
        out.push(IrStreamEvent::Finish { reason });
        out
    }

    fn emit_failed(&mut self, error: &Value) -> Vec<IrStreamEvent> {
        let code = error
            .get("status")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("upstream_error")
            .to_owned();
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("gemini upstream error")
            .to_owned();
        let mut out = self.close_open_item();
        self.terminal_sent = true;
        if let Some(usage) = self.usage.take() {
            out.push(IrStreamEvent::Usage(decode_gemini_usage(&usage, true)));
        }
        out.push(IrStreamEvent::Failed {
            source: Dialect::GeminiGenerateContent,
            code: Some(code),
            error_type: None,
            message,
            statusless_request_error: false,
            raw_error: None,
        });
        out
    }
}

fn emit_citations_for_slot(
    closed: &mut ClosedTextSlot,
    citations: &[GroundingCitation],
) -> Vec<IrStreamEvent> {
    let mut out = Vec::new();
    let slot_end = closed.byte_offset.saturating_add(closed.text.len());
    for citation in citations {
        let range = match citation.part_index {
            Some(part_idx) if !closed.part_spans.is_empty() => closed
                .part_spans
                .iter()
                .find(|span| span.part_index == part_idx)
                .and_then(|span| {
                    let part_text = closed.text.get(span.slot_byte_start..span.slot_byte_end)?;
                    let (local_start, local_end) =
                        citation_char_range(part_text, citation.start_byte, citation.end_byte)?;
                    Some((
                        span.slot_char_start.saturating_add(local_start),
                        span.slot_char_start.saturating_add(local_end),
                    ))
                }),
            _ => {
                if citation.start_byte < closed.byte_offset || citation.start_byte >= slot_end {
                    None
                } else {
                    let local_start = citation.start_byte - closed.byte_offset;
                    let local_end = citation.end_byte.min(slot_end) - closed.byte_offset;
                    citation_char_range(&closed.text, local_start, local_end)
                }
            }
        };
        let Some((start_index, end_index)) = range else {
            continue;
        };
        let key = (
            start_index,
            end_index,
            citation.url.clone(),
            citation.title.clone(),
        );
        if !closed.emitted_citations.insert(key) {
            continue;
        }
        out.push(IrStreamEvent::TextAnnotation {
            slot: closed.slot,
            content_index: 0,
            annotation: IrAnnotation {
                raw: citation.annotation(start_index, end_index),
            },
            live_event: false,
        });
    }
    out
}

fn parse_details(raw: &Value) -> Result<Vec<gemini::TokenDetail>> {
    let details = raw.as_array().ok_or(DialectError::UnexpectedShape(
        "gemini usageMetadata: expected token details array",
    ))?;
    details
        .iter()
        .map(|detail| {
            let mut parsed = gemini::TokenDetail::deserialize(detail)
                .map_err(|_| DialectError::UnexpectedShape("gemini token detail"))?;
            if detail.get("tokenCount").is_none()
                && let Some(alias) = detail.get("token_count")
            {
                parsed.token_count = alias.as_u64().ok_or(DialectError::UnexpectedShape(
                    "gemini token detail: invalid token_count",
                ))?;
            }
            Ok(parsed)
        })
        .collect()
}

fn merge_usage_metadata(
    slot: &mut Option<Box<gemini::UsageMetadata>>,
    raw: &Value,
    native_metadata: bool,
) -> Result<()> {
    let counters = gemini::UsageCounters::for_translation(raw, native_metadata).ok_or(
        DialectError::UnexpectedShape("gemini usageMetadata: invalid token count"),
    )?;
    let details = |camel: &str, snake: &str| {
        raw.get(camel)
            .or_else(|| raw.get(snake))
            .filter(|value| !value.is_null())
            .map(parse_details)
            .transpose()
    };
    let prompt = details("promptTokensDetails", "prompt_tokens_details")?;
    let candidates = details("candidatesTokensDetails", "candidates_tokens_details")?;
    let tools = details(
        "toolUsePromptTokensDetails",
        "tool_use_prompt_tokens_details",
    )?;
    if !counters.has_token_counts()
        && counters.cached.is_none()
        && counters.total.is_none()
        && prompt.is_none()
        && candidates.is_none()
        && tools.is_none()
    {
        return Ok(());
    }

    let target = slot.get_or_insert_with(Box::default);
    target.prompt_token_count = counters.prompt.unwrap_or(target.prompt_token_count);
    target.candidates_token_count = counters.candidates.unwrap_or(target.candidates_token_count);
    target.cached_content_token_count =
        counters.cached.unwrap_or(target.cached_content_token_count);
    target.thoughts_token_count = counters.thoughts.unwrap_or(target.thoughts_token_count);
    target.tool_use_prompt_token_count = counters
        .tool_use_prompt
        .unwrap_or(target.tool_use_prompt_token_count);
    if let Some(prompt) = prompt {
        target.prompt_tokens_details = prompt;
    }
    if let Some(candidates) = candidates {
        target.candidates_tokens_details = candidates;
    }
    if let Some(tools) = tools {
        target.tool_use_prompt_tokens_details = tools;
    }
    if let Some(total) = counters.total {
        target.total_token_count = total;
    } else if counters.has_token_counts() && target.total_token_count > 0 {
        let min_total = target
            .prompt_token_count
            .saturating_add(target.tool_use_prompt_token_count)
            .saturating_add(target.candidates_token_count)
            .saturating_add(target.thoughts_token_count);
        if target.total_token_count < min_total {
            target.total_token_count = 0;
        }
    }
    Ok(())
}

// Usage, errors and prompt feedback are read from the borrowed SSE object.
// Exclude them from deserialization so nested metadata is never copied twice.
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct Chunk {
    candidates: Vec<gemini::Candidate>,
    response_id: String,
    model_version: String,
}

const CHUNK_MARKER_KEYS: [&str; 7] = [
    "candidates",
    "usageMetadata",
    "usage_metadata",
    "promptFeedback",
    "responseId",
    "modelVersion",
    "error",
];

fn parse_chunk(data: &Value) -> Result<Chunk> {
    let Some(object) = data.as_object() else {
        return Err(DialectError::UnexpectedShape(
            "gemini stream chunk is not a JSON object",
        ));
    };
    if !CHUNK_MARKER_KEYS
        .iter()
        .any(|key| object.contains_key(*key))
    {
        return Err(DialectError::UnexpectedShape(
            "gemini stream chunk has none of candidates/usageMetadata/promptFeedback/error",
        ));
    }
    if object
        .get("usageMetadata")
        .is_some_and(|usage| !usage.is_object() && !usage.is_null())
    {
        return Err(DialectError::UnexpectedShape(
            "gemini usageMetadata: expected an object",
        ));
    }
    Chunk::deserialize(data).map_err(|_| DialectError::UnexpectedShape("gemini stream chunk"))
}

#[derive(Deserialize)]
struct RawGeminiDeltaFrame<'a> {
    #[serde(default)]
    error: Presence,
    #[serde(default, rename = "promptFeedback")]
    prompt_feedback: Presence,
    #[serde(default, rename = "usageMetadata")]
    usage_metadata: Presence,
    #[serde(default, rename = "usage_metadata")]
    usage_metadata_snake: Presence,
    #[serde(default, rename = "groundingMetadata")]
    grounding_metadata: Presence,
    #[serde(default, rename = "grounding_metadata")]
    grounding_metadata_snake: Presence,
    #[serde(borrow)]
    candidates: SingleItem<RawGeminiCandidate<'a>>,
}

#[derive(Deserialize)]
struct RawGeminiCandidate<'a> {
    #[serde(default)]
    index: NonNullU64,
    #[serde(default, rename = "finishReason", borrow)]
    finish_reason: Option<Cow<'a, str>>,
    #[serde(default, rename = "groundingMetadata")]
    grounding_metadata: Presence,
    #[serde(default, rename = "grounding_metadata")]
    grounding_metadata_snake: Presence,
    #[serde(default, borrow)]
    content: Option<RawGeminiContent<'a>>,
}

#[derive(Deserialize)]
struct RawGeminiContent<'a> {
    #[serde(default, borrow)]
    parts: Vec<RawGeminiPart<'a>>,
}

#[derive(Deserialize)]
struct RawGeminiPart<'a> {
    #[serde(default, borrow)]
    text: Option<Cow<'a, str>>,
    #[serde(default)]
    thought: bool,
    #[serde(default, rename = "thoughtSignature")]
    thought_signature: Presence,
    #[serde(default, rename = "inlineData")]
    inline_data: Presence,
    #[serde(default, rename = "fileData")]
    file_data: Presence,
    #[serde(default, rename = "functionCall")]
    function_call: Presence,
    #[serde(default, rename = "functionResponse")]
    function_response: Presence,
    #[serde(default, rename = "toolCall")]
    tool_call: Presence,
    #[serde(default, rename = "toolResponse")]
    tool_response: Presence,
    #[serde(default, rename = "executableCode")]
    executable_code: Presence,
    #[serde(default, rename = "codeExecutionResult")]
    code_execution_result: Presence,
}
