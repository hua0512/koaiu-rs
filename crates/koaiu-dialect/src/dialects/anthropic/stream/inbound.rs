//! Anthropic Messages SSE → [`crate::ir::stream::IrStreamEvent`] decoder.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use serde::Deserialize;
use serde_json::Value;

use crate::{
    Dialect, DialectError, Result,
    dialects::anthropic::{
        self, codec::anthropic_citations_to_annotations, event_says_unfinished,
        partial::unfinished_call_id,
    },
    ir::{
        IrAnnotation, IrReasoningReplay, IrStopReason, ReturnContext,
        stream::{FastDeltaFacts, IrStreamEvent, OutboundStream},
    },
    sse::SseEvent,
    translate::MAX_SSE_EVENT_BYTES,
    web_search::{
        MessagesSearch, MessagesSearches, is_web_search_server_call, messages_search_query,
    },
};

const MAX_ANTHROPIC_STREAM_BLOCKS: usize = 1024;
const MAX_WRAPPED_ARGUMENT_BYTES: usize = 8 * 1024 * 1024;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AnthropicBlockKind {
    Text,
    Thinking,
    ToolUse,
    WebSearch,
    /// Complete from its start.
    WebSearchResult,
}

#[derive(Debug)]
struct OpenAnthropicBlock {
    slot: usize,
    kind: AnthropicBlockKind,
    /// The ID of a search.
    search_id: String,
    name: String,
    content: String,
    pending_input: Option<String>,
    signature: Option<String>,
    reasoning_details: Option<Value>,
    citations: Vec<Value>,
    retained_bytes: usize,
    /// The provider itself said so.
    is_unfinished: bool,
}

#[derive(Debug, Default)]
pub(crate) struct AnthropicStreamIn {
    projection: crate::translate::ReplayProjection,
    return_context: ReturnContext,
    message_id: Option<String>,
    /// The JSON of a call breaks off, and the provider did not say why.
    truncated_tool: bool,
    // At most one deferred seed per bounded, unique call ID.
    empty_tools: Vec<usize>,
    next_slot: usize,
    blocks: HashMap<u64, OpenAnthropicBlock>,
    call_ids: HashSet<String>,
    searches: MessagesSearches,
    accumulated_bytes: usize,
    stop_reason: Option<String>,
    usage: Option<anthropic::WireUsage>,
    finished: bool,
}

impl AnthropicStreamIn {
    #[must_use]
    pub(crate) fn new(
        return_context: ReturnContext,
        projection: crate::translate::ReplayProjection,
    ) -> Self {
        Self {
            projection,
            return_context,
            ..Self::default()
        }
    }

    pub(crate) fn push(&mut self, event: &SseEvent) -> Result<Vec<IrStreamEvent>> {
        if self.finished {
            return Ok(Vec::new());
        }
        let data_kind = event.data.get("type").and_then(Value::as_str);
        let kind = if event.event.as_deref() == Some("error") || data_kind == Some("error") {
            Some("error")
        } else {
            event.event.as_deref().or(data_kind)
        };
        Ok(match kind {
            Some("ping") => vec![IrStreamEvent::Ping],
            Some("message_start") => self.on_message_start(&event.data)?,
            Some("content_block_start") => self.on_block_start(&event.data)?,
            Some("content_block_delta") => self.on_block_delta(&event.data)?,
            Some("content_block_stop") => self.on_block_stop(&event.data)?,
            Some("message_delta") => self.on_message_delta(&event.data),
            Some("message_stop") => self.on_message_stop()?,
            Some("error") => {
                let raw_type = event.data.pointer("/error/type").and_then(Value::as_str);
                let allowed_type = raw_type.filter(|code| {
                    matches!(
                        *code,
                        "overloaded_error"
                            | "rate_limit_error"
                            | "authentication_error"
                            | "permission_error"
                            | "invalid_request_error"
                            | "not_found_error"
                            | "request_too_large"
                            | "billing_error"
                            | "api_error"
                    )
                });
                let code = allowed_type.unwrap_or("anthropic_stream_error");
                let error_type = allowed_type.unwrap_or("api_error");
                let message = event
                    .data
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .filter(|m| !m.trim().is_empty())
                    .unwrap_or("The upstream response did not complete.");
                self.fail_with(code, error_type, message)
            }
            _ => Vec::new(),
        })
    }

    pub(crate) fn try_push_raw_delta(
        &mut self,
        event_name: Option<&str>,
        json: &str,
        outbound: &mut OutboundStream,
        out: &mut Vec<u8>,
    ) -> Result<Option<FastDeltaFacts>> {
        if self.finished {
            return Ok(Some(FastDeltaFacts::None));
        }
        let Ok(frame) = serde_json::from_str::<RawAnthropicDeltaFrame<'_>>(json) else {
            return Ok(None);
        };
        let kind = if event_name == Some("error") || frame.frame_type.as_deref() == Some("error") {
            return Ok(None);
        } else {
            event_name.or(frame.frame_type.as_deref())
        };
        if kind != Some("content_block_delta") {
            return Ok(None);
        }
        let Some(delta) = frame.delta else {
            return Ok(None);
        };
        let delta_type = delta.delta_type.as_deref();
        let Some((index, kind)) = self.delta_slot(frame.index, delta_type)? else {
            return Ok(Some(FastDeltaFacts::None));
        };
        if matches!(delta_type, Some("signature_delta" | "citations_delta")) {
            return Ok(None);
        }
        if kind == AnthropicBlockKind::ToolUse
            && (delta_type != Some("input_json_delta") || delta.partial_json.is_none())
        {
            return Ok(None);
        }
        let text = match kind {
            AnthropicBlockKind::Text => delta.text.as_deref().unwrap_or_default(),
            AnthropicBlockKind::Thinking => delta.thinking.as_deref().unwrap_or_default(),
            AnthropicBlockKind::ToolUse | AnthropicBlockKind::WebSearch => {
                delta.partial_json.as_deref().unwrap_or_default()
            }
            AnthropicBlockKind::WebSearchResult => return Ok(Some(FastDeltaFacts::None)),
        };
        if let Some(event) = self.apply_block_delta(index, delta_type, text)? {
            outbound.push_into(event, out)?;
        }
        Ok(Some(FastDeltaFacts::None))
    }

    pub(crate) fn finish(&mut self) -> Vec<IrStreamEvent> {
        if self.finished {
            Vec::new()
        } else {
            self.fail_with(
                "anthropic_stream_incomplete",
                "api_error",
                "The upstream response did not complete.",
            )
        }
    }

    fn fail_with(&mut self, code: &str, error_type: &str, message: &str) -> Vec<IrStreamEvent> {
        self.finished = true;
        self.blocks.clear();
        self.accumulated_bytes = 0;
        let mut out = Vec::new();
        if let Some(usage) = self.usage.take() {
            out.push(IrStreamEvent::Usage(usage.snapshot()));
        }
        out.push(IrStreamEvent::Failed {
            source: Dialect::AnthropicMessages,
            code: Some(code.to_owned()),
            error_type: Some(error_type.to_owned()),
            message: message.to_owned(),
            statusless_request_error: false,
            raw_error: None,
        });
        out
    }

    fn on_message_start(&mut self, data: &Value) -> Result<Vec<IrStreamEvent>> {
        let message = data.get("message");
        let id = message.and_then(|m| m.get("id")).and_then(Value::as_str);
        if let Some(id) = id.filter(|id| !id.is_empty()) {
            // The client already has a part of this message, and nothing shows
            // how much of it comes again.
            if self.next_slot > 0 && self.message_id.as_deref() == Some(id) {
                return Err(DialectError::UnexpectedShape(
                    "anthropic message started again",
                ));
            }
            self.message_id = Some(id.to_owned());
        }
        let id = id.unwrap_or("resp_stream").to_owned();
        let model = message
            .and_then(|m| m.get("model"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let service_tier = message
            .and_then(|m| m.pointer("/usage/service_tier"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if let Some(usage) = message.and_then(|m| m.get("usage")) {
            anthropic::WireUsage::observe_counts(&mut self.usage, usage);
        }
        Ok(vec![IrStreamEvent::Start {
            id,
            model,
            created_at: None,
            service_tier,
        }])
    }

    fn charge_bytes(&mut self, len: usize) -> Result<()> {
        let next = self.accumulated_bytes.saturating_add(len);
        if next > MAX_SSE_EVENT_BYTES {
            return Err(DialectError::UnexpectedShape(
                "anthropic stream buffered content exceeded size limit",
            ));
        }
        self.accumulated_bytes = next;
        Ok(())
    }

    fn release_bytes(&mut self, len: usize) {
        self.accumulated_bytes = self.accumulated_bytes.saturating_sub(len);
    }

    fn on_block_start(&mut self, data: &Value) -> Result<Vec<IrStreamEvent>> {
        let block = data.get("content_block");
        let block_type = block
            .and_then(|b| b.get("type"))
            .and_then(Value::as_str)
            .ok_or(DialectError::UnexpectedShape(
                "anthropic content block type",
            ))?;
        let Some(index) = data.get("index").and_then(Value::as_u64) else {
            if block_type == "tool_use" {
                return Err(DialectError::UnexpectedShape("anthropic tool index"));
            }
            return Ok(Vec::new());
        };
        if self.blocks.contains_key(&index) {
            return Err(DialectError::UnexpectedShape(
                "duplicate anthropic block index",
            ));
        }
        if block_type == "redacted_thinking" {
            self.projection.unrepresentable("/content/data")?;
        }
        let unfinished_id = block.and_then(Value::as_object).map(unfinished_call_id);
        let unfinished_id = unfinished_id.transpose()?.flatten();
        let kind = match block_type {
            "text" => AnthropicBlockKind::Text,
            "thinking" => AnthropicBlockKind::Thinking,
            "tool_use" => AnthropicBlockKind::ToolUse,
            "web_search_tool_result" => AnthropicBlockKind::WebSearchResult,
            _ if unfinished_id.is_some() => AnthropicBlockKind::ToolUse,
            _ if block.is_some_and(is_web_search_server_call) => AnthropicBlockKind::WebSearch,
            _ => return Ok(Vec::new()),
        };
        if self.blocks.len() >= MAX_ANTHROPIC_STREAM_BLOCKS {
            return Err(DialectError::UnexpectedShape(
                "anthropic stream exceeded open content block limit",
            ));
        }

        let slot = self.next_slot;
        self.next_slot += 1;

        let (name, call_id) = match kind {
            AnthropicBlockKind::WebSearch => {
                if self.searches.open_count() >= MAX_ANTHROPIC_STREAM_BLOCKS {
                    return Err(DialectError::UnexpectedShape(
                        "anthropic stream exceeded web search limit",
                    ));
                }
                let id = block.and_then(|b| b.get("id")).and_then(Value::as_str);
                ("web_search".to_owned(), id.unwrap_or_default().to_owned())
            }
            AnthropicBlockKind::ToolUse => {
                let identity = |field: &str| {
                    block
                        .and_then(|b| b.get(field))
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or(DialectError::UnexpectedShape("anthropic tool identity"))
                };
                let id = unfinished_id.map_or_else(|| identity("id"), Ok)?;
                if self.call_ids.len() >= MAX_ANTHROPIC_STREAM_BLOCKS || self.call_ids.contains(id)
                {
                    return Err(DialectError::UnexpectedShape(
                        "duplicate or excessive anthropic tool identity",
                    ));
                }
                if block
                    .and_then(|b| b.get("input"))
                    .is_some_and(|v| !v.is_null() && !v.is_object())
                {
                    return Err(DialectError::UnexpectedShape("anthropic tool input"));
                }
                (identity("name")?.to_owned(), id.to_owned())
            }
            _ => (String::new(), String::new()),
        };

        let initial_sig = block
            .and_then(|b| b.get("signature"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let initial_details = block.and_then(|b| b.get("reasoning_details")).cloned();
        let initial_citations = block
            .and_then(|b| b.get("citations"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if initial_citations.len() > MAX_ANTHROPIC_STREAM_BLOCKS {
            return Err(DialectError::UnexpectedShape(
                "anthropic stream exceeded citation limit",
            ));
        }
        let pending_input = matches!(
            kind,
            AnthropicBlockKind::ToolUse | AnthropicBlockKind::WebSearch
        )
        .then(|| {
            block
                .and_then(|b| b.get("input"))
                .filter(|input| !input.is_null())
                .map_or_else(|| "{}".to_owned(), Value::to_string)
        });
        let initial_text = match kind {
            AnthropicBlockKind::Text => block
                .and_then(|b| b.get("text"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            AnthropicBlockKind::Thinking => block
                .and_then(|b| b.get("thinking"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            _ => None,
        };
        let content = initial_text.clone().unwrap_or_default();

        let initial_bytes = name
            .len()
            .saturating_add(content.len())
            .saturating_add(pending_input.as_deref().map_or(0, str::len))
            .saturating_add(initial_sig.as_deref().map_or(0, str::len))
            .saturating_add(
                initial_details
                    .as_ref()
                    .map_or(0, |value| crate::json_serialized_len(value).unwrap_or(0)),
            )
            .saturating_add(
                initial_citations
                    .iter()
                    .map(|citation| crate::json_serialized_len(citation).unwrap_or(0))
                    .sum(),
            );
        // IDs remain reserved after a block closes. Only block-local bytes
        // are released by content_block_stop.
        self.charge_bytes(initial_bytes.saturating_add(call_id.len()))?;
        if kind == AnthropicBlockKind::ToolUse {
            self.call_ids.insert(call_id.clone());
        }

        self.blocks.insert(
            index,
            OpenAnthropicBlock {
                slot,
                kind,
                search_id: match kind {
                    AnthropicBlockKind::WebSearch => call_id.clone(),
                    _ => String::new(),
                },
                name: name.clone(),
                content,
                pending_input,
                signature: initial_sig,
                reasoning_details: initial_details.clone(),
                citations: initial_citations,
                retained_bytes: initial_bytes,
                is_unfinished: data.as_object().is_some_and(event_says_unfinished),
            },
        );

        Ok(match kind {
            // The search is complete once its result is known.
            AnthropicBlockKind::WebSearch => Vec::new(),
            AnthropicBlockKind::WebSearchResult => {
                let search = self.searches.result(block.unwrap_or(&Value::Null));
                vec![search_event(slot, search)]
            }
            AnthropicBlockKind::Text => {
                let mut out = vec![IrStreamEvent::TextStart { slot }];
                if let Some(text) = initial_text {
                    out.push(IrStreamEvent::TextDelta {
                        slot,
                        text,
                        logprobs: None,
                    });
                }
                out
            }
            AnthropicBlockKind::Thinking => {
                let mut out = vec![IrStreamEvent::ReasoningStart {
                    slot,
                    replay: initial_details.map(IrReasoningReplay::ChatDetails),
                }];
                if let Some(text) = initial_text {
                    out.push(IrStreamEvent::ReasoningDelta { slot, text });
                }
                out
            }
            AnthropicBlockKind::ToolUse => vec![IrStreamEvent::ToolCallStart {
                slot,
                call_id,
                name,
                thought_signature: self
                    .projection
                    .tool_signature(block.and_then(|b| b.get("thought_signature")))?,
            }],
        })
    }

    fn delta_slot(
        &self,
        index: Option<u64>,
        delta_type: Option<&str>,
    ) -> Result<Option<(u64, AnthropicBlockKind)>> {
        let slot = index.and_then(|i| self.blocks.get(&i).map(|open| (i, open.kind)));
        if delta_type == Some("input_json_delta")
            && !matches!(
                slot,
                Some((
                    _,
                    AnthropicBlockKind::ToolUse | AnthropicBlockKind::WebSearch
                ))
            )
        {
            return Err(DialectError::UnexpectedShape("orphan anthropic tool delta"));
        }
        Ok(slot)
    }

    fn on_block_delta(&mut self, data: &Value) -> Result<Vec<IrStreamEvent>> {
        let delta = data.get("delta");
        let delta_type = delta.and_then(|d| d.get("type")).and_then(Value::as_str);
        let Some((index, kind)) =
            self.delta_slot(data.get("index").and_then(Value::as_u64), delta_type)?
        else {
            return Ok(Vec::new());
        };
        if kind == AnthropicBlockKind::ToolUse
            && (delta_type != Some("input_json_delta")
                || !matches!(
                    delta.and_then(|d| d.get("partial_json")),
                    Some(Value::String(_) | Value::Null)
                ))
        {
            return Err(DialectError::UnexpectedShape("anthropic tool delta"));
        }

        if delta_type == Some("signature_delta") {
            if let Some(sig) = delta
                .and_then(|d| d.get("signature"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                && kind == AnthropicBlockKind::Thinking
            {
                self.charge_bytes(sig.len())?;
                if let Some(open) = self.blocks.get_mut(&index) {
                    open.signature.get_or_insert_default().push_str(sig);
                    open.retained_bytes = open.retained_bytes.saturating_add(sig.len());
                }
            }
            return Ok(Vec::new());
        }
        if delta_type == Some("citations_delta") {
            if let Some(citation) = delta.and_then(|d| d.get("citation"))
                && kind == AnthropicBlockKind::Text
            {
                let citation_bytes = crate::json_serialized_len(citation).unwrap_or(0);
                self.charge_bytes(citation_bytes)?;
                if let Some(open) = self.blocks.get_mut(&index) {
                    if open.citations.len() >= MAX_ANTHROPIC_STREAM_BLOCKS {
                        return Err(DialectError::UnexpectedShape(
                            "anthropic stream exceeded citation limit",
                        ));
                    }
                    open.citations.push(citation.clone());
                    open.retained_bytes = open.retained_bytes.saturating_add(citation_bytes);
                }
            }
            return Ok(Vec::new());
        }

        let field = match kind {
            AnthropicBlockKind::Text => "text",
            AnthropicBlockKind::Thinking => "thinking",
            AnthropicBlockKind::ToolUse | AnthropicBlockKind::WebSearch => "partial_json",
            AnthropicBlockKind::WebSearchResult => return Ok(Vec::new()),
        };
        let text = delta
            .and_then(|d| d.get(field))
            .and_then(Value::as_str)
            .unwrap_or_default();
        Ok(self
            .apply_block_delta(index, delta_type, text)?
            .into_iter()
            .collect())
    }

    fn apply_block_delta(
        &mut self,
        index: u64,
        delta_type: Option<&str>,
        text: &str,
    ) -> Result<Option<IrStreamEvent>> {
        let Some((kind, wrapped, current_len, pending_len)) = self.blocks.get(&index).map(|open| {
            (
                open.kind,
                self.return_context.wraps_arguments(&open.name),
                open.content.len(),
                open.pending_input.as_deref().map_or(0, str::len),
            )
        }) else {
            return Ok(None);
        };
        if matches!(
            kind,
            AnthropicBlockKind::ToolUse | AnthropicBlockKind::WebSearch
        ) && (delta_type != Some("input_json_delta") || text.is_empty())
        {
            return Ok(None);
        }
        if kind == AnthropicBlockKind::Text && delta_type.is_some_and(|dt| dt != "text_delta") {
            return Ok(None);
        }
        if kind == AnthropicBlockKind::Thinking
            && delta_type.is_some_and(|dt| dt != "thinking_delta")
        {
            return Ok(None);
        }
        if (wrapped || kind == AnthropicBlockKind::WebSearch)
            && current_len.saturating_add(text.len()) > MAX_WRAPPED_ARGUMENT_BYTES
        {
            return Err(DialectError::ToolSchema(
                "wrapped tool arguments exceeded the 8 MiB cap",
            ));
        }
        let released_pending = if matches!(
            kind,
            AnthropicBlockKind::ToolUse | AnthropicBlockKind::WebSearch
        ) {
            pending_len
        } else {
            0
        };
        // Check the post-release budget before mutating so oversized deltas fail atomically.
        let next_bytes = self
            .accumulated_bytes
            .saturating_sub(released_pending)
            .saturating_add(text.len());
        if next_bytes > MAX_SSE_EVENT_BYTES {
            return Err(DialectError::UnexpectedShape(
                "anthropic stream buffered content exceeded size limit",
            ));
        }
        self.accumulated_bytes = next_bytes;

        let Some(open) = self.blocks.get_mut(&index) else {
            return Ok(None);
        };
        if matches!(
            kind,
            AnthropicBlockKind::ToolUse | AnthropicBlockKind::WebSearch
        ) {
            open.pending_input = None;
            open.retained_bytes = open.retained_bytes.saturating_sub(released_pending);
        }
        open.content.push_str(text);
        open.retained_bytes = open.retained_bytes.saturating_add(text.len());

        Ok(match open.kind {
            AnthropicBlockKind::WebSearch | AnthropicBlockKind::WebSearchResult => None,
            AnthropicBlockKind::Text => Some(IrStreamEvent::TextDelta {
                slot: open.slot,
                text: text.to_owned(),
                logprobs: None,
            }),
            AnthropicBlockKind::Thinking => Some(IrStreamEvent::ReasoningDelta {
                slot: open.slot,
                text: text.to_owned(),
            }),
            AnthropicBlockKind::ToolUse if wrapped => None,
            AnthropicBlockKind::ToolUse => Some(IrStreamEvent::ToolCallArgsDelta {
                slot: open.slot,
                delta: text.to_owned(),
            }),
        })
    }

    fn on_block_stop(&mut self, data: &Value) -> Result<Vec<IrStreamEvent>> {
        let Some(index) = data.get("index").and_then(Value::as_u64) else {
            return Ok(Vec::new());
        };
        let Some(mut open) = self.blocks.remove(&index) else {
            return Ok(Vec::new());
        };
        self.release_bytes(open.retained_bytes);
        open.is_unfinished |= data.as_object().is_some_and(event_says_unfinished);
        if open.is_unfinished && open.kind == AnthropicBlockKind::ToolUse {
            return Ok(self.end_unfinished_call(open));
        }
        let wrapped = self.return_context.wraps_arguments(&open.name);
        let emit_seed = open.pending_input.is_some() || wrapped;
        if let Some(input) = open.pending_input.take() {
            // An empty seed may mean either a zero-argument call or a cutoff
            // before the first argument. Only the stop reason disambiguates it.
            if open.kind == AnthropicBlockKind::ToolUse && input == "{}" {
                if wrapped {
                    self.truncated_tool = true;
                    return Ok(vec![IrStreamEvent::ToolCallIncomplete { slot: open.slot }]);
                }
                self.empty_tools.push(open.slot);
                return Ok(Vec::new());
            }
            open.content = input;
        }

        let mut out = Vec::new();
        match open.kind {
            AnthropicBlockKind::WebSearch => {
                let input = match serde_json::from_str::<Value>(&open.content) {
                    Ok(input) => input,
                    // Like a tool call, it can end where the reply does.
                    Err(error) if error.is_eof() => {
                        self.truncated_tool |= !open.is_unfinished;
                        Value::Null
                    }
                    Err(_) => {
                        return Err(DialectError::UnexpectedShape("native web search input"));
                    }
                };
                let query = messages_search_query(&input);
                self.charge_bytes(query.len())?;
                self.searches.call(&open.search_id, query);
            }
            AnthropicBlockKind::WebSearchResult => {}
            AnthropicBlockKind::Text => {
                if !open.citations.is_empty() {
                    for annotation in
                        anthropic_citations_to_annotations(&open.citations, &open.content)
                    {
                        out.push(IrStreamEvent::TextAnnotation {
                            slot: open.slot,
                            content_index: 0,
                            annotation: IrAnnotation { raw: annotation },
                            live_event: false,
                        });
                    }
                }
                out.push(IrStreamEvent::TextDone {
                    slot: open.slot,
                    final_text: Some(open.content),
                    close_item: true,
                    is_unfinished: open.is_unfinished,
                });
            }
            AnthropicBlockKind::Thinking => {
                let replay = if let Some(details) = open.reasoning_details {
                    if open.signature.as_ref().is_some_and(|s| !s.is_empty()) {
                        self.projection
                            .unrepresentable("/content/reasoning_details")?;
                    }
                    Some(IrReasoningReplay::ChatDetails(details))
                } else if let Some(sig) = open.signature {
                    if let Some(details) = crate::reasoning::decode_replay_with_limit(
                        &sig,
                        self.return_context.reasoning_text_limit,
                    )? {
                        Some(IrReasoningReplay::ChatDetails(details))
                    } else if let Some(gemini_sig) =
                        crate::reasoning::decode_gemini_signature(&sig)?
                    {
                        Some(IrReasoningReplay::GeminiSignature(gemini_sig))
                    } else {
                        Some(IrReasoningReplay::AnthropicSignature(sig))
                    }
                } else {
                    None
                };
                out.push(IrStreamEvent::ReasoningDone {
                    slot: open.slot,
                    final_text: Some(open.content),
                    replay,
                    close_item: true,
                });
            }
            AnthropicBlockKind::ToolUse => {
                if wrapped && open.content.len() > MAX_WRAPPED_ARGUMENT_BYTES {
                    return Err(DialectError::ToolSchema(
                        "wrapped tool arguments exceeded the 8 MiB cap",
                    ));
                }
                // Validate streamed JSON once. Plain deltas keep their exact spelling.
                // A provider can report a token cutoff only after closing the block.
                let parsed = if wrapped {
                    serde_json::from_str::<Value>(&open.content).map(Some)
                } else if emit_seed {
                    Ok(None)
                } else {
                    serde_json::from_str::<serde::de::IgnoredAny>(&open.content)
                        .map(|_| None)
                        .map_err(|error| {
                            // The skipping parser reports a cut inside a number as
                            // InvalidNumber. Reclassify only a confirmed EOF.
                            if !error.is_eof()
                                && let Err(full) = serde_json::from_str::<Value>(&open.content)
                                && full.is_eof()
                            {
                                return full;
                            }
                            error
                        })
                };
                match parsed {
                    Err(e) if e.is_eof() && open.content.trim_start().starts_with('{') => {
                        self.truncated_tool = true;
                        return Ok(vec![IrStreamEvent::ToolCallIncomplete { slot: open.slot }]);
                    }
                    Err(_) if wrapped => {
                        return Err(DialectError::ToolSchema(
                            "wrapped tool arguments are invalid JSON",
                        ));
                    }
                    Err(_) => return Err(DialectError::InvalidJson("anthropic tool input")),
                    Ok(Some(envelope)) => {
                        open.content = self
                            .return_context
                            .unwrap_arguments(&open.name, &envelope)?;
                    }
                    Ok(None) if !open.content.trim_start().starts_with('{') => {
                        return Err(DialectError::UnexpectedShape("anthropic tool input"));
                    }
                    Ok(None) => {}
                }
                if emit_seed {
                    out.push(IrStreamEvent::ToolCallArgsDelta {
                        slot: open.slot,
                        delta: open.content.clone(),
                    });
                }
                out.push(IrStreamEvent::ToolCallDone {
                    slot: open.slot,
                    final_arguments: Some(open.content),
                    close_item: true,
                });
            }
        }
        Ok(out)
    }

    /// End a call that the provider says it did not finish. Its input is not
    /// checked, because no client may run it.
    fn end_unfinished_call(&self, open: OpenAnthropicBlock) -> Vec<IrStreamEvent> {
        let slot = open.slot;
        let is_seed = open.pending_input.is_some();
        let input = open.pending_input.unwrap_or(open.content);
        // The client already has the deltas, unless they were in a wrapper.
        let unsent = if self.return_context.wraps_arguments(&open.name) {
            let context = &self.return_context;
            Some(context.unfinished_arguments(&open.name, &input))
        } else {
            Some(input).filter(|input| is_seed && input != "{}")
        };
        let unsent = unsent.map(|delta| IrStreamEvent::ToolCallArgsDelta { slot, delta });
        unsent
            .into_iter()
            .chain([IrStreamEvent::ToolCallIncomplete { slot }])
            .collect()
    }

    fn on_message_delta(&mut self, data: &Value) -> Vec<IrStreamEvent> {
        if let Some(reason) = data.pointer("/delta/stop_reason").and_then(Value::as_str) {
            self.stop_reason = Some(reason.to_owned());
        }
        if let Some(usage) = data.get("usage") {
            anthropic::WireUsage::observe_counts(&mut self.usage, usage);
        }
        if let Some(tier) = data
            .pointer("/usage/service_tier")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return vec![IrStreamEvent::ServiceTier(tier.to_owned())];
        }
        Vec::new()
    }

    fn on_message_stop(&mut self) -> Result<Vec<IrStreamEvent>> {
        if !self.blocks.is_empty() {
            return Err(DialectError::UnexpectedShape(
                "anthropic message stopped with open blocks",
            ));
        }
        let reason = self.stop_reason.as_deref();
        let reason = reason.map_or(IrStopReason::EndTurn, anthropic::stop_reason);
        if self.truncated_tool && !reason.stops_early() {
            return Err(DialectError::UnexpectedShape(
                "incomplete anthropic tool input",
            ));
        }
        self.finished = true;
        let mut out = Vec::new();
        for slot in self.empty_tools.drain(..) {
            if reason.stops_early() {
                out.push(IrStreamEvent::ToolCallIncomplete { slot });
            } else {
                out.push(IrStreamEvent::ToolCallArgsDelta {
                    slot,
                    delta: "{}".to_owned(),
                });
                out.push(IrStreamEvent::ToolCallDone {
                    slot,
                    final_arguments: Some("{}".to_owned()),
                    close_item: true,
                });
            }
        }
        for search in self.searches.unfinished() {
            out.push(search_event(self.next_slot, search));
            self.next_slot += 1;
        }
        if let Some(usage) = self.usage.take() {
            out.push(IrStreamEvent::Usage(usage.snapshot()));
        }
        out.push(IrStreamEvent::Finish { reason });
        Ok(out)
    }
}

fn search_event(slot: usize, search: MessagesSearch) -> IrStreamEvent {
    IrStreamEvent::WebSearch {
        slot,
        id: Some(search.id),
        query: Some(search.query),
        hits: search.hits,
        failed: search.failed,
        rendered_text: None,
    }
}

#[derive(Deserialize)]
struct RawAnthropicDeltaFrame<'a> {
    #[serde(default, rename = "type", borrow)]
    frame_type: Option<Cow<'a, str>>,
    #[serde(default)]
    index: Option<u64>,
    #[serde(default, borrow)]
    delta: Option<RawAnthropicDelta<'a>>,
}

#[derive(Deserialize)]
struct RawAnthropicDelta<'a> {
    #[serde(default, rename = "type", borrow)]
    delta_type: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    text: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    thinking: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    partial_json: Option<Cow<'a, str>>,
}
