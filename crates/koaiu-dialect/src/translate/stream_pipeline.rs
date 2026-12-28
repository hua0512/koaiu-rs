//! Incremental SSE framing, decoding and encoding.

use bytes::Bytes;

use crate::{
    Dialect,
    dialects::{
        anthropic::stream::{AnthropicStreamIn, AnthropicStreamOut},
        chat::stream::{ChatStreamIn, ChatStreamOut},
        gemini::stream::{GeminiStreamIn, GeminiStreamOut},
        responses::{
            normalizer::{
                ResponsesMetadataNormalizer, ResponsesTerminalOutputNormalizer,
                normalize_responses_done_terminal,
            },
            stream::{ResponsesStreamIn, ResponsesStreamOut},
            terminal::ResponsesTerminalKind,
        },
    },
    error::{DialectError, Result},
    ir::{
        CallIds,
        reply::ReplyFold,
        stream::{FastDeltaFacts, InboundStream, OutboundStream},
    },
    sse::{SseDecodeError, SseDecoder, SseEvent, WireSseFrame, serialize_sse_into},
    terminal::{Failure, reports_failure},
};

use super::{
    ChatResponseNormalization, MAX_SSE_EVENT_BYTES, ResponseTranslator, normalize_chat_response,
};

/// The Chat Completions stream terminator, emitted on native Chat finish.
const DONE_FRAME: &[u8] = b"data: [DONE]\n\n";

/// Result of advancing a synchronous SSE conversion.
///
/// Deliver `bytes` (possibly empty) before handling `error`. A failure is final,
/// even when earlier frames from the same input chunk produced output.
#[must_use]
#[non_exhaustive]
pub struct ChunkOutput {
    /// Complete translated frames, in delivery order.
    pub bytes: Bytes,
    /// First conversion failure, after the last valid frame.
    pub error: Option<DialectError>,
    /// What is known after this call. Read the final value from
    /// [`SseChunkTranslator::finish`], because `error` can stay empty
    /// when the provider fails or the stream is cut short.
    pub outcome: StreamOutcome,
}

/// Source completion and conversion result, reported separately because a
/// failed source can also be impossible to convert.
///
/// ```
/// use bytes::Bytes;
/// use koaiu_dialect::{Dialect, DialectPair, translate::SourceOutcome};
///
/// let pair = DialectPair {
///     client: Dialect::OpenAiResponses,
///     upstream: Dialect::AnthropicMessages,
/// };
/// let body = Bytes::from_static(br#"{"model":"m","input":"hi"}"#);
/// let mut chunks = pair.request(&body).unwrap().into_parts().1.chunks();
/// let start = br#"data: {"type":"message_start","message":{"id":"a","model":"m"}}"#;
/// let _ = chunks.push(Bytes::from([start.as_slice(), b"\n\n"].concat()));
///
/// // The connection closed early. The client still gets a failure event.
/// let end = chunks.finish();
/// assert!(end.error.is_none() && !end.bytes.is_empty());
/// assert_eq!(end.outcome.source, SourceOutcome::Truncated);
/// assert!(!end.outcome.succeeded());
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct StreamOutcome {
    /// What the upstream stream proved about its own completion.
    pub source: SourceOutcome,
    /// Whether the output represents that stream.
    pub conversion: ConversionOutcome,
}

impl StreamOutcome {
    /// Whether the source completed and its output was converted. This is
    /// `false` for [`SourceOutcome::Unverified`], where neither is known.
    #[must_use]
    pub const fn succeeded(self) -> bool {
        matches!(self.source, SourceOutcome::Completed)
            && matches!(self.conversion, ConversionOutcome::Converted)
    }
}

/// Evidence of completion found in the upstream stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SourceOutcome {
    /// No terminal event has arrived yet. This stays the final value if a
    /// conversion failure stopped the translator from reading further.
    Pending,
    /// The provider ended the stream itself. This includes stops for a token
    /// limit or a content filter, and does not prove that usage was reported.
    Completed,
    /// The provider reported a failure or cancelled the response.
    Failed,
    /// Input ended without the terminal evidence this protocol requires.
    Truncated,
    /// The bytes passed through without inspection. Nothing is known.
    Unverified,
}

/// Whether the translator could represent the stream for the client.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ConversionOutcome {
    /// No conversion failure so far.
    Converted,
    /// The translator returned an error, or ended the client's stream with a
    /// failure event the provider did not send, for example at a size limit.
    Failed,
}

/// Incremental SSE translation obtained from [`super::ResponseTranslator::chunks`].
///
/// Feed owned chunks to [`Self::push`] in order and call [`Self::finish`] at
/// EOF. After the first error or EOF, further calls return empty output.
/// A single unfinished event is bounded by [`MAX_SSE_EVENT_BYTES`]. Limit
/// input chunk sizes to bound the output collected in one call.
#[must_use]
pub struct SseChunkTranslator {
    closed: bool,
    from: Dialect,
    to: Dialect,
    decoder: SseDecoder,
    pending_chunk: Bytes,
    chat_normalization: ChatResponseNormalization,
    chat_include_usage: Option<bool>,
    responses_terminal_output: Option<ResponsesTerminalOutputNormalizer>,
    responses_metadata: Option<ResponsesMetadataNormalizer>,
    machine: SseMachine,
    call_ids: CallIds,
    replay_projection: super::ReplayProjection,
    stop_filter: Option<super::stop::StopFilter>,
    source_facts: SourceCompletionFacts,
    failure: Option<Box<Failure>>,
    source_ended: bool,
    emitted_failure: bool,
    conversion_failed: bool,
}

redacted_debug!(ChunkOutput, SseChunkTranslator);

enum SseMachine {
    Passthrough,
    ChatNative(crate::reasoning::ChatReasoningStream),
    CrossDialect {
        inbound: Box<InboundStream>,
        outbound: Box<OutboundStream>,
    },
}

/// The encoder for the client's format, if it takes part in conversion.
pub(super) fn client_stream(reply: &ResponseTranslator) -> Option<OutboundStream> {
    let options = &reply.options;
    let context = &reply.return_context;
    let created_at = || {
        options
            .response_created_at
            .unwrap_or_else(crate::dialects::responses::normalizer::unix_timestamp)
    };
    Some(match reply.pair.client {
        Dialect::OpenAiResponses => {
            OutboundStream::Responses(ResponsesStreamOut::new(context.clone(), created_at()))
        }
        Dialect::AnthropicMessages => OutboundStream::Anthropic(AnthropicStreamOut::new()),
        Dialect::OpenAiChatCompletions => OutboundStream::Chat(ChatStreamOut::new(
            reply.pair.upstream,
            created_at(),
            context.reasoning_text_limit,
            options.chat_include_usage,
            options.gemini_signature_recorder.clone(),
        )),
        Dialect::GeminiGenerateContent => OutboundStream::Gemini(GeminiStreamOut::new()),
        _ => return None,
    })
}

impl SseChunkTranslator {
    pub(super) fn new(reply: ResponseTranslator) -> Self {
        let is_native = reply.pair.client == reply.pair.upstream;
        let outbound = (!is_native).then(|| client_stream(&reply)).flatten();
        Self::with_outbound(reply, outbound)
    }

    /// Decode a cross-format stream into one reply. Produces no bytes.
    pub(super) fn folding(reply: ResponseTranslator, limit: usize) -> Self {
        Self::with_outbound(reply, Some(OutboundStream::Reply(ReplyFold::new(limit))))
    }

    fn with_outbound(reply: ResponseTranslator, outbound: Option<OutboundStream>) -> Self {
        let from = reply.pair.upstream;
        let to = reply.pair.client;
        let replay_projection = reply.replay_projection();
        let options = reply.options;
        let mut context = reply.return_context;
        let call_ids = context.reply_call_ids();
        let text_limit = context.reasoning_text_limit;
        let stop_filter = context.local_stops.take().map(super::stop::StopFilter::new);
        let machine =
            if from == to {
                if from == Dialect::OpenAiChatCompletions {
                    SseMachine::ChatNative(crate::reasoning::ChatReasoningStream::new(text_limit))
                } else {
                    SseMachine::Passthrough
                }
            } else {
                let inbound =
                    match from {
                        Dialect::OpenAiResponses => Some(InboundStream::Responses(
                            ResponsesStreamIn::new(to, text_limit, replay_projection),
                        )),
                        Dialect::AnthropicMessages => Some(InboundStream::Anthropic(
                            AnthropicStreamIn::new(context, replay_projection),
                        )),
                        Dialect::OpenAiChatCompletions => Some(InboundStream::Chat(
                            ChatStreamIn::new(to, options.openai_response_model, context),
                        )),
                        Dialect::GeminiGenerateContent => Some(InboundStream::Gemini(
                            GeminiStreamIn::new(to, context, replay_projection),
                        )),
                        _ => None,
                    };
                match (inbound, outbound) {
                    (Some(inbound), Some(outbound)) => SseMachine::CrossDialect {
                        inbound: Box::new(inbound),
                        outbound: Box::new(outbound),
                    },
                    _ => SseMachine::Passthrough,
                }
            };

        Self {
            closed: false,
            from,
            to,
            decoder: SseDecoder::new(MAX_SSE_EVENT_BYTES),
            pending_chunk: Bytes::new(),
            chat_normalization: options.chat_normalization,
            chat_include_usage: options.chat_include_usage,
            responses_terminal_output: options
                .reconstruct_responses_terminal_output
                .then(ResponsesTerminalOutputNormalizer::default),
            responses_metadata: (from == to && to == Dialect::OpenAiResponses).then(|| {
                ResponsesMetadataNormalizer::new(options.response_created_at)
                    .with_instructions_echo(options.instructions_echo)
            }),
            machine,
            call_ids,
            replay_projection,
            stop_filter,
            source_facts: SourceCompletionFacts::default(),
            failure: None,
            source_ended: false,
            emitted_failure: false,
            conversion_failed: false,
        }
    }

    fn source_outcome(&self) -> SourceOutcome {
        let facts = self.source_facts;
        if self.is_passthrough() || !super::is_text_dialect(self.from) {
            SourceOutcome::Unverified
        } else if facts.failed {
            SourceOutcome::Failed
        } else if facts.terminal || (self.source_ended && facts.terminal_at_eof()) {
            SourceOutcome::Completed
        } else if self.source_ended {
            SourceOutcome::Truncated
        } else {
            SourceOutcome::Pending
        }
    }

    /// The failure that the provider reported, once the source is
    /// [`SourceOutcome::Failed`]. The client's stream carries it too, in its
    /// own format, so no second look at the source is needed.
    #[must_use]
    pub fn failure(&self) -> Option<&Failure> {
        self.failure.as_deref()
    }

    /// Attach the current outcome. A conversion failure is permanent.
    fn output(&mut self, bytes: Bytes, error: Option<DialectError>) -> ChunkOutput {
        // A failure event is faithful if the source failed or was cut short.
        self.conversion_failed |= error.is_some()
            || (self.emitted_failure
                && matches!(
                    self.source_outcome(),
                    SourceOutcome::Pending | SourceOutcome::Completed
                ));
        ChunkOutput {
            bytes,
            error,
            outcome: self.outcome(),
        }
    }

    pub(super) fn outcome(&self) -> StreamOutcome {
        StreamOutcome {
            source: self.source_outcome(),
            conversion: if self.conversion_failed {
                ConversionOutcome::Failed
            } else {
                ConversionOutcome::Converted
            },
        }
    }

    #[cfg(feature = "async-stream")]
    pub(super) fn project_frame(&mut self, frame: WireSseFrame) -> ChunkOutput {
        match self.project_wire_frame(frame) {
            Ok(bytes) => self.output(bytes, None),
            Err(error) => self.output(Bytes::new(), Some(error)),
        }
    }

    #[cfg(feature = "async-stream")]
    pub(super) fn source_dialect(&self) -> Dialect {
        self.from
    }

    /// What was collected so far. `None` unless built with [`Self::folding`].
    pub(super) fn fold(&self) -> Option<&ReplyFold> {
        match &self.machine {
            SseMachine::CrossDialect { outbound, .. } => match outbound.as_ref() {
                OutboundStream::Reply(fold) => Some(fold),
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn into_fold(self) -> Option<ReplyFold> {
        match self.machine {
            SseMachine::CrossDialect { outbound, .. } => match *outbound {
                OutboundStream::Reply(fold) => Some(fold),
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn source_facts(&self) -> SourceCompletionFacts {
        self.source_facts
    }

    /// Moves out the live SSE decoder (preserving framing and oversized-discard
    /// state) together with any unconsumed bytes from the failing transport chunk
    /// so `TranslationDrain` can observe trailing usage and terminal frames
    /// without resetting framing state.
    #[cfg(feature = "async-stream")]
    pub(super) fn take_drain_state(&mut self) -> (SseDecoder, Bytes) {
        let decoder = std::mem::replace(&mut self.decoder, SseDecoder::new(MAX_SSE_EVENT_BYTES));
        let pending = std::mem::take(&mut self.pending_chunk);
        (decoder, pending)
    }

    /// Whether this translator is a byte passthrough.
    #[must_use]
    fn is_passthrough(&self) -> bool {
        matches!(self.machine, SseMachine::Passthrough)
            && self.from == self.to
            && !self.chat_normalization.applies(self.from)
            && self.responses_terminal_output.is_none()
            && self.responses_metadata.is_none()
    }

    /// Whether this translator is on the equal-dialect `OpenAiResponses -> OpenAiResponses`
    /// path where only `ResponsesMetadataNormalizer`, optional
    /// `ResponsesTerminalOutputNormalizer`, and `SourceCompletionFacts` apply.
    fn is_responses_passthrough(&self) -> bool {
        self.from == Dialect::OpenAiResponses
            && self.to == Dialect::OpenAiResponses
            && matches!(self.machine, SseMachine::Passthrough)
            && !self.chat_normalization.applies(self.from)
    }

    /// Whether this translator is on the equal-dialect
    /// `OpenAiChatCompletions -> OpenAiChatCompletions` path without active
    /// reasoning-detail assembly or Chat normalization.
    fn is_chat_native_passthrough(&self) -> bool {
        self.from == Dialect::OpenAiChatCompletions
            && self.to == Dialect::OpenAiChatCompletions
            && matches!(&self.machine, SseMachine::ChatNative(machine) if !machine.has_pending() && !machine.finished)
            && !self.chat_normalization.applies(self.from)
    }

    /// Whether this translator is on a cross-dialect path eligible for the
    /// zero-DOM inbound delta fast path.
    fn is_cross_dialect_fast_path(&self) -> bool {
        self.stop_filter.is_none()
            && matches!(self.machine, SseMachine::CrossDialect { .. })
            && !self.chat_normalization.applies(self.from)
    }

    fn validate_pair(&self) -> Result<()> {
        if self.from != self.to && matches!(self.machine, SseMachine::Passthrough) {
            return Err(DialectError::UnsupportedPair {
                from: self.from,
                to: self.to,
            });
        }
        Ok(())
    }

    /// Advance synchronously. An unmodified passthrough can return the
    /// original allocation. A chunk can contain many complete events.
    pub fn push(&mut self, chunk: Bytes) -> ChunkOutput {
        if self.closed {
            return self.output(Bytes::new(), None);
        }
        let mut unlimited = usize::MAX;
        let output = self.start_chunk(chunk, &mut unlimited);
        if output.error.is_some() {
            self.closed = true;
            self.pending_chunk = Bytes::new();
            // The synchronous path has no consumer for failure recovery.
            drop(self.decoder.take_remainder());
        }
        output
    }

    pub(super) fn start_chunk(&mut self, chunk: Bytes, budget: &mut usize) -> ChunkOutput {
        if let Err(error) = self.validate_pair() {
            return self.output(Bytes::new(), Some(error));
        }
        if self.is_passthrough()
            && !matches!(
                self.from,
                Dialect::AnthropicMessages | Dialect::GeminiGenerateContent
            )
        {
            return self.output(chunk, None);
        }
        debug_assert!(self.pending_chunk.is_empty());
        self.pending_chunk = chunk;
        self.advance(budget)
    }

    pub(super) fn has_pending_chunk(&self) -> bool {
        !self.pending_chunk.is_empty()
    }

    // One unit per frame, even when a frame produces no output. Leave the
    // unprocessed suffix in place across an asynchronous cooperative yield.
    pub(super) fn advance(&mut self, budget: &mut usize) -> ChunkOutput {
        let mut out = Vec::new();
        let mut single_frame: Option<Bytes> = None;
        let mut failure = None;
        let responses_passthrough = self.is_responses_passthrough();
        let native_passthrough = self.is_passthrough();
        while !self.pending_chunk.is_empty() && *budget > 0 {
            *budget -= 1;
            let result = if native_passthrough {
                let Some(batch) = self.decoder.next_raw_batch(&mut self.pending_chunk, budget)
                else {
                    break;
                };
                batch.map_err(|error| match error {
                    SseDecodeError::FrameTooLarge { max_bytes } => {
                        DialectError::SseParse(max_bytes)
                    }
                    _ => unreachable!("raw framing only checks event size"),
                })
            } else if responses_passthrough {
                let Some(raw_frame) = self.decoder.next_raw_frame(&mut self.pending_chunk) else {
                    break;
                };
                self.project_responses_raw_frame(raw_frame)
            } else if self.is_chat_native_passthrough() {
                let Some(raw_frame) = self.decoder.next_raw_frame(&mut self.pending_chunk) else {
                    break;
                };
                self.project_chat_native_raw_frame(raw_frame)
            } else if self.is_cross_dialect_fast_path() {
                let Some(raw_frame) = self.decoder.next_raw_frame(&mut self.pending_chunk) else {
                    break;
                };
                self.project_cross_dialect_raw_frame(raw_frame)
            } else {
                let Some(frame) = self.decoder.next_wire(&mut self.pending_chunk) else {
                    break;
                };
                self.project_wire_frame(frame)
            };
            match result {
                Ok(projected) => {
                    if projected.is_empty() {
                        continue;
                    }
                    if out.is_empty() && single_frame.is_none() {
                        single_frame = Some(projected);
                    } else {
                        if let Some(first) = single_frame.take() {
                            out.extend_from_slice(&first);
                        }
                        out.extend_from_slice(&projected);
                    }
                }
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        }
        let bytes = single_frame.unwrap_or_else(|| Bytes::from(out));
        self.output(bytes, failure)
    }

    fn project_responses_raw_frame(
        &mut self,
        raw_frame: std::result::Result<Bytes, SseDecodeError>,
    ) -> Result<Bytes> {
        let raw = match raw_frame {
            Ok(raw) => raw,
            Err(SseDecodeError::FrameTooLarge { max_bytes }) => {
                return Err(DialectError::SseParse(max_bytes));
            }
            Err(_) => return Ok(Bytes::new()),
        };
        match classify_responses_raw_frame(&raw, self.responses_terminal_output.as_ref()) {
            ResponsesPrefilterAction::Bypass => Ok(raw),
            ResponsesPrefilterAction::ToolDeltaOnly => {
                if let Some(normalizer) = self.responses_terminal_output.as_mut()
                    && try_observe_responses_tool_delta(&raw, normalizer)
                {
                    return Ok(raw);
                }
                self.project_wire_frame(WireSseFrame::parse(raw))
            }
            ResponsesPrefilterAction::FullParse => {
                self.project_wire_frame(WireSseFrame::parse(raw))
            }
        }
    }

    fn project_chat_native_raw_frame(
        &mut self,
        raw_frame: std::result::Result<Bytes, SseDecodeError>,
    ) -> Result<Bytes> {
        let raw = match raw_frame {
            Ok(raw) => raw,
            Err(SseDecodeError::FrameTooLarge { max_bytes }) => {
                return Err(DialectError::SseParse(max_bytes));
            }
            Err(_) => return Ok(Bytes::new()),
        };
        if can_bypass_chat_native_raw_frame(
            &raw,
            self.chat_include_usage == Some(false),
            self.source_facts.unsupported_chat_choices,
        ) {
            return Ok(raw);
        }
        self.project_wire_frame(WireSseFrame::parse(raw))
    }

    fn project_cross_dialect_raw_frame(
        &mut self,
        raw_frame: std::result::Result<Bytes, SseDecodeError>,
    ) -> Result<Bytes> {
        let raw = match raw_frame {
            Ok(raw) => raw,
            Err(SseDecodeError::FrameTooLarge { max_bytes }) => {
                return Err(DialectError::SseParse(max_bytes));
            }
            Err(_) => return Ok(Bytes::new()),
        };
        if let Ok(text) = std::str::from_utf8(&raw)
            && let Some((event_name, json)) = extract_single_sse_data(text)
            && let SseMachine::CrossDialect { inbound, outbound } = &mut self.machine
        {
            let mut out = Vec::new();
            if let Some(facts) = inbound.try_push_raw_delta(event_name, json, outbound, &mut out)? {
                match facts {
                    FastDeltaFacts::None
                    | FastDeltaFacts::ResponsesTextDelta {
                        non_whitespace: false,
                    } => {}
                    FastDeltaFacts::ResponsesTextDelta {
                        non_whitespace: true,
                    } => {
                        if let Some(output) = self.responses_terminal_output.as_mut() {
                            output.mark_emitted_output();
                        }
                    }
                    FastDeltaFacts::ResponsesToolArgsDelta { output_index } => {
                        if let Some(output) = self.responses_terminal_output.as_mut() {
                            output.observe_tool_delta_output_index(output_index);
                        }
                    }
                    FastDeltaFacts::GeminiTextDelta {
                        saw_visible,
                        saw_thought,
                    } => {
                        self.source_facts
                            .observe_gemini_text_output(saw_visible, saw_thought);
                    }
                }
                return Ok(Bytes::from(out));
            }
        }
        self.project_wire_frame(WireSseFrame::parse(raw))
    }

    /// Project a single pre-framed [`WireSseFrame`].
    fn project_wire_frame(&mut self, frame: WireSseFrame) -> Result<Bytes> {
        self.validate_pair()?;
        if frame.raw().len() > MAX_SSE_EVENT_BYTES {
            return Err(DialectError::SseParse(MAX_SSE_EVENT_BYTES));
        }
        if self.is_passthrough() {
            return match frame {
                WireSseFrame::Malformed {
                    error: SseDecodeError::FrameTooLarge { max_bytes },
                    ..
                } => Err(DialectError::SseParse(max_bytes)),
                frame => Ok(frame.into_raw()),
            };
        }
        let cross = self.from != self.to;
        let frame = if cross {
            frame.decode_deferred()
        } else {
            frame
        };
        let (raw, events) = match frame {
            WireSseFrame::Raw(raw) => {
                if self.is_responses_passthrough() {
                    return self.project_responses_raw_frame(Ok(raw));
                }
                if self.is_chat_native_passthrough()
                    && can_bypass_chat_native_raw_frame(
                        &raw,
                        self.chat_include_usage == Some(false),
                        self.source_facts.unsupported_chat_choices,
                    )
                {
                    return Ok(raw);
                }
                if self.is_cross_dialect_fast_path() {
                    return self.project_cross_dialect_raw_frame(Ok(raw));
                }
                return self.project_wire_frame(WireSseFrame::parse(raw));
            }
            WireSseFrame::Decoded(frame) => (
                frame.raw,
                (!frame.events.is_empty()).then_some(frame.events),
            ),
            WireSseFrame::Malformed {
                error: SseDecodeError::FrameTooLarge { max_bytes },
                ..
            } => {
                return Err(DialectError::SseParse(max_bytes));
            }
            WireSseFrame::Malformed { .. } if cross => {
                return Err(DialectError::InvalidJson("SSE payload"));
            }
            WireSseFrame::Malformed { raw, .. } => (raw, None),
        };
        let Ok(block) = std::str::from_utf8(&raw) else {
            if cross {
                return Err(DialectError::InvalidJson("SSE payload"));
            }
            return Ok(raw);
        };
        Ok(self.project_events(block, events)?.map_or(raw, Bytes::from))
    }

    /// Finish an unterminated event and flush the output protocol once.
    pub fn finish(&mut self) -> ChunkOutput {
        if std::mem::replace(&mut self.closed, true) {
            return self.output(Bytes::new(), None);
        }
        self.source_ended = true;
        if self.is_passthrough() {
            let remainder = self.decoder.take_remainder().into();
            return self.output(remainder, None);
        }
        let mut out = Vec::new();
        let error = self.flush(&mut out).err();
        self.output(Bytes::from(out), error)
    }

    fn flush(&mut self, out: &mut Vec<u8>) -> Result<()> {
        self.validate_pair()?;
        debug_assert!(self.pending_chunk.is_empty());
        let remainder = self.decoder.take_remainder();
        if !remainder.iter().all(u8::is_ascii_whitespace) {
            let frame = if self.is_responses_passthrough() {
                self.project_responses_raw_frame(Ok(Bytes::from(remainder)))?
            } else if self.is_chat_native_passthrough() {
                self.project_chat_native_raw_frame(Ok(Bytes::from(remainder)))?
            } else {
                self.project_wire_frame(WireSseFrame::parse(Bytes::from(remainder)))?
            };
            out.extend_from_slice(&frame);
        }
        self.finish_machine(out)
    }

    // None preserves the source bytes, including comments, separators, and extensions.
    fn project_events(
        &mut self,
        block: &str,
        events: Option<Vec<SseEvent>>,
    ) -> Result<Option<Vec<u8>>> {
        let Some(mut events) = events else {
            if self.from == Dialect::OpenAiChatCompletions && is_done_sentinel(block) {
                self.source_facts.terminal = true;
                let mut out = Vec::new();
                self.finish_machine(&mut out)?;
                return Ok(Some(out));
            }
            // Chat targets emit their own `[DONE]` from the terminal event;
            // forwarding an upstream copy would duplicate it.
            if self.to == Dialect::OpenAiChatCompletions && is_done_sentinel(block) {
                return Ok(Some(Vec::new()));
            }
            // An unterminated comment or field would become part of the
            // terminal event synthesized at EOF.
            if self.from != self.to && !block.ends_with("\n\n") && !block.ends_with("\n\r\n") {
                return Ok(Some(Vec::new()));
            }
            return Ok(None);
        };
        for event in &events {
            self.source_facts.observe(self.from, event);
            if self.source_facts.failed && self.failure.is_none() {
                let name = event.event.as_deref();
                let failure = Failure::reported(self.from, name, &event.data);
                self.failure = Some(Box::new(failure));
            }
        }
        if matches!(&self.machine, SseMachine::Passthrough)
            && !self.chat_normalization.applies(self.from)
        {
            let mut changed = false;
            for event in &mut events {
                if let Some(metadata) = self.responses_metadata.as_mut() {
                    changed |= metadata.observe_event(&mut event.data, event.event.as_deref());
                }
                if let Some(output) = self.responses_terminal_output.as_mut()
                    && self.from == Dialect::OpenAiResponses
                    && output.observe(&mut event.data)
                {
                    changed = true;
                    event.event = event
                        .data
                        .get("type")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned);
                }
            }
            if !changed {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(events.len() * 128);
            for event in &events {
                serialize_sse_into(event, &mut out);
            }
            return Ok(Some(out));
        }
        let suppress_native_chat_usage =
            self.from == Dialect::OpenAiChatCompletions && self.chat_include_usage == Some(false);
        let preserve_native_chat = matches!(&self.machine, SseMachine::ChatNative(machine) if !machine.has_pending())
            && !self.chat_normalization.applies(self.from)
            && !(suppress_native_chat_usage
                && events.iter().any(|event| event.data.get("usage").is_some()))
            && !events.iter().any(|event| {
                event
                    .data
                    .get("choices")
                    .and_then(serde_json::Value::as_array)
                    .into_iter()
                    .flatten()
                    .any(|choice| choice.pointer("/delta/reasoning_details").is_some())
            });
        let mut out = Vec::new();
        if self.to == Dialect::OpenAiChatCompletions && !preserve_native_chat {
            for line in block.lines().filter(|line| line.starts_with(':')) {
                out.extend_from_slice(line.as_bytes());
                out.push(b'\n');
            }
            if !out.is_empty() {
                out.push(b'\n');
            }
        }
        for mut event in events {
            if self.chat_normalization.applies(self.from) {
                normalize_chat_response(&mut event.data, self.chat_normalization);
            }
            if let Some(output) = self.responses_terminal_output.as_mut()
                && self.from == Dialect::OpenAiResponses
                && output.observe(&mut event.data)
            {
                event.event = event
                    .data
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned);
            }
            if self.from == Dialect::OpenAiResponses {
                normalize_responses_done_terminal(&mut event);
            }
            match &mut self.machine {
                SseMachine::ChatNative(machine) => {
                    let translated = machine.push(event)?;
                    if !preserve_native_chat {
                        for mut event in translated {
                            if suppress_native_chat_usage
                                && !apply_chat_usage_suppression(&mut event.data)
                            {
                                continue;
                            }
                            serialize_sse_into(&event, &mut out);
                        }
                    }
                }
                SseMachine::Passthrough => {
                    serialize_sse_into(&event, &mut out);
                }
                SseMachine::CrossDialect { inbound, outbound } => {
                    let events = inbound.push(&event)?;
                    self.emitted_failure |= has_failure(&events);
                    project_ir(
                        events,
                        Some(&mut self.call_ids),
                        self.replay_projection,
                        &mut self.stop_filter,
                        outbound,
                        &mut out,
                    )?;
                }
            }
        }
        Ok((!preserve_native_chat).then_some(out))
    }

    fn finish_machine(&mut self, out: &mut Vec<u8>) -> Result<()> {
        match &mut self.machine {
            SseMachine::ChatNative(machine) => {
                let suppress_native_chat_usage = self.from == Dialect::OpenAiChatCompletions
                    && self.chat_include_usage == Some(false);
                if !machine.finished {
                    for mut translated in machine.finish()? {
                        if suppress_native_chat_usage
                            && !apply_chat_usage_suppression(&mut translated.data)
                        {
                            continue;
                        }
                        serialize_sse_into(&translated, out);
                    }
                    if self.source_facts.terminal {
                        out.extend_from_slice(DONE_FRAME);
                    }
                }
            }
            SseMachine::CrossDialect { inbound, outbound } => {
                if self.source_facts.terminal {
                    inbound.mark_source_done();
                }
                let events = inbound.finish()?;
                self.emitted_failure |= has_failure(&events);
                project_ir(
                    events,
                    Some(&mut self.call_ids),
                    self.replay_projection,
                    &mut self.stop_filter,
                    outbound,
                    out,
                )?;
            }
            SseMachine::Passthrough => {}
        }
        Ok(())
    }
}

fn has_failure(events: &[crate::ir::stream::IrStreamEvent]) -> bool {
    events
        .iter()
        .any(|event| matches!(event, crate::ir::stream::IrStreamEvent::Failed { .. }))
}

/// Send events to the client's encoder. `call_ids` is absent for events from a
/// whole reply, whose calls already have their IDs.
pub(super) fn project_ir(
    events: Vec<crate::ir::stream::IrStreamEvent>,
    mut call_ids: Option<&mut CallIds>,
    projection: super::ReplayProjection,
    filter: &mut Option<super::stop::StopFilter>,
    outbound: &mut OutboundStream,
    out: &mut Vec<u8>,
) -> Result<()> {
    use crate::ir::stream::IrStreamEvent;
    for mut event in events {
        if let IrStreamEvent::ToolCallStart { call_id, .. } = &mut event
            && let Some(ids) = &mut call_ids
        {
            *call_id = ids.assign(std::mem::take(call_id))?;
        }
        if let IrStreamEvent::ReasoningStart {
            replay: Some(replay),
            ..
        }
        | IrStreamEvent::ReasoningReplay { replay, .. }
        | IrStreamEvent::ReasoningDone {
            replay: Some(replay),
            ..
        } = &event
        {
            projection.validate(replay)?;
        }
        if let Some(filter) = filter {
            filter.push(event, outbound, out)?;
        } else {
            outbound.push_into(event, out)?;
        }
    }
    Ok(())
}

/// Extract a single-line JSON `data:` payload and optional `event:` name from
/// a raw SSE block. Returns `None` for comment frames, multi-line payloads,
/// empty/`[DONE]` sentinels, and non-object payloads so callers fall back to
/// the full decoder.
fn extract_single_sse_data(text: &str) -> Option<(Option<&str>, &str)> {
    let mut event_name = None;
    let mut data_line = None;
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.starts_with(':') {
            return None;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            if data_line.is_some() {
                return None;
            }
            data_line = Some(rest.strip_prefix(' ').unwrap_or(rest));
        } else if line == "data" {
            return None;
        } else if let Some(rest) = line.strip_prefix("event:") {
            event_name = Some(rest.trim());
        }
    }
    let trimmed = data_line?.trim();
    if trimmed.is_empty()
        || trimmed == "[DONE]"
        || !trimmed.starts_with('{')
        || !trimmed.ends_with('}')
    {
        return None;
    }
    Some((event_name, trimmed))
}

/// Whether an unparseable SSE block is the OpenAI `[DONE]` sentinel.
pub(super) fn is_done_sentinel(block: &str) -> bool {
    block.lines().any(|line| {
        line.strip_prefix("data:")
            .is_some_and(|rest| rest.trim() == "[DONE]")
    })
}

static RESPONSE_FINDER: std::sync::LazyLock<memchr::memmem::Finder<'static>> =
    std::sync::LazyLock::new(|| memchr::memmem::Finder::new(b"response"));

static ERROR_FINDER: std::sync::LazyLock<memchr::memmem::Finder<'static>> =
    std::sync::LazyLock::new(|| memchr::memmem::Finder::new(b"\"error\""));

/// Whether a frame may report a provider failure. Escaped quotes keep ordinary
/// text from matching, and a false match only costs a parse.
fn may_report_error(raw: &[u8]) -> bool {
    ERROR_FINDER.find(raw).is_some() && !every_field_is_null(raw, b"\"error\"")
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResponsesPrefilterAction {
    Bypass,
    ToolDeltaOnly,
    FullParse,
}

fn contains_unicode_escape(raw: &[u8]) -> bool {
    memchr::memchr_iter(b'\\', raw).any(|pos| raw.get(pos + 1) == Some(&b'u'))
}

fn skip_json_ws(bytes: &[u8], mut idx: usize) -> usize {
    while idx < bytes.len() && matches!(bytes[idx], b' ' | b'\t' | b'\r' | b'\n') {
        idx += 1;
    }
    idx
}

/// Returns `true` when every occurrence of `field_key` (including surrounding
/// quotes, e.g. `b"\"finish_reason\""`) is immediately followed by `: null`.
fn every_field_is_null(raw: &[u8], field_key: &[u8]) -> bool {
    for pos in memchr::memmem::find_iter(raw, field_key) {
        let idx = skip_json_ws(raw, pos + field_key.len());
        if raw.get(idx) != Some(&b':') {
            return false;
        }
        let val_idx = skip_json_ws(raw, idx + 1);
        let Some(after) = raw.get(val_idx..).and_then(|s| s.strip_prefix(b"null")) else {
            return false;
        };
        if !matches!(
            after.first(),
            Some(b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') | None
        ) {
            return false;
        }
    }
    true
}

/// Returns `true` when every occurrence of `b"\"index\""` is followed by `: 0`.
fn every_index_is_zero(raw: &[u8]) -> bool {
    for pos in memchr::memmem::find_iter(raw, b"\"index\"") {
        let idx = skip_json_ws(raw, pos + b"\"index\"".len());
        if raw.get(idx) != Some(&b':') {
            return false;
        }
        let val_idx = skip_json_ws(raw, idx + 1);
        if raw.get(val_idx) != Some(&b'0') {
            return false;
        }
        if !matches!(
            raw.get(val_idx + 1),
            Some(b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') | None
        ) {
            return false;
        }
    }
    true
}

/// Returns `true` when every `"choices": [...]` array in `raw` contains at most
/// one top-level element and spans a single `data:` line.
fn choices_arrays_have_at_most_one_element(raw: &[u8]) -> bool {
    for pos in memchr::memmem::find_iter(raw, b"\"choices\"") {
        let idx = skip_json_ws(raw, pos + b"\"choices\"".len());
        if raw.get(idx) != Some(&b':') {
            return false;
        }
        let open_idx = skip_json_ws(raw, idx + 1);
        if raw.get(open_idx) != Some(&b'[') {
            return false;
        }
        let mut depth: usize = 0;
        let mut in_string = false;
        let mut escaped = false;
        let mut closed = false;
        for &byte in &raw[open_idx..] {
            if byte == b'\n' || byte == b'\r' {
                return false;
            }
            if in_string {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    in_string = false;
                }
                continue;
            }
            match byte {
                b'"' => in_string = true,
                b'[' | b'{' => depth += 1,
                b']' | b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        closed = byte == b']';
                        break;
                    }
                }
                b',' if depth == 1 => return false,
                _ => {}
            }
        }
        if !closed {
            return false;
        }
    }
    true
}

/// Strictly sound byte-level prefilter for equal-dialect
/// `OpenAiChatCompletions -> OpenAiChatCompletions` frames when
/// `ChatReasoningStream` has no pending assembly and normalization is off.
fn can_bypass_chat_native_raw_frame(
    raw: &[u8],
    suppress_usage: bool,
    already_unsupported_choices: bool,
) -> bool {
    if contains_unicode_escape(raw)
        || memchr::memmem::find(raw, b"}{").is_some()
        || memchr::memmem::find(raw, b"[DONE]").is_some()
        || memchr::memmem::find(raw, b"reasoning_details").is_some()
    {
        return false;
    }
    if suppress_usage {
        if memchr::memmem::find(raw, b"usage").is_some() {
            return false;
        }
    } else if memchr::memmem::find(raw, b"prompt_tokens").is_some() {
        return false;
    }
    if !every_field_is_null(raw, b"\"finish_reason\"") || may_report_error(raw) {
        return false;
    }
    if !already_unsupported_choices
        && (!every_index_is_zero(raw) || !choices_arrays_have_at_most_one_element(raw))
    {
        return false;
    }
    true
}

/// Strictly sound byte-level prefilter for equal-dialect
/// `OpenAiResponses -> OpenAiResponses` frames.
///
/// Only returns `Bypass` when `ResponsesMetadataNormalizer`,
/// `ResponsesTerminalOutputNormalizer`, and `SourceCompletionFacts` are all
/// guaranteed to treat the frame as a pure no-op. Any JSON `\u` escape forces
/// full parsing so escaped field/event names cannot bypass inspection.
fn classify_responses_raw_frame(
    raw: &[u8],
    terminal_output: Option<&ResponsesTerminalOutputNormalizer>,
) -> ResponsesPrefilterAction {
    if contains_unicode_escape(raw) || may_report_error(raw) {
        return ResponsesPrefilterAction::FullParse;
    }
    let track_emitted_output =
        terminal_output.is_some_and(|normalizer| !normalizer.has_emitted_output());
    let track_tool_deltas =
        terminal_output.is_some_and(|normalizer| !normalizer.observed_items_saturated());
    let mut saw_tool_delta = false;

    for pos in RESPONSE_FINDER.find_iter(raw) {
        let quoted = pos > 0 && raw[pos - 1] == b'"';
        let after = &raw[pos + b"response".len()..];
        if quoted && after.starts_with(b"\"") {
            return ResponsesPrefilterAction::FullParse;
        }
        let Some(suffix) = after.strip_prefix(b".") else {
            continue;
        };
        if suffix.starts_with(b"completed")
            || suffix.starts_with(b"failed")
            || suffix.starts_with(b"incomplete")
            || suffix.starts_with(b"done")
            || suffix.starts_with(b"cancelled")
            || suffix.starts_with(b"canceled")
        {
            return ResponsesPrefilterAction::FullParse;
        }
        if terminal_output.is_some() && quoted {
            if suffix.starts_with(b"output_item.added\"")
                || suffix.starts_with(b"output_item.done\"")
                || suffix.starts_with(b"function_call_arguments.done\"")
                || suffix.starts_with(b"custom_tool_call_input.done\"")
            {
                return ResponsesPrefilterAction::FullParse;
            }
            if track_emitted_output
                && (suffix.starts_with(b"output_text.delta\"")
                    || suffix.starts_with(b"refusal.delta\""))
            {
                return ResponsesPrefilterAction::FullParse;
            }
            if track_tool_deltas
                && (suffix.starts_with(b"function_call_arguments.delta\"")
                    || suffix.starts_with(b"custom_tool_call_input.delta\""))
            {
                saw_tool_delta = true;
            }
        }
    }

    if saw_tool_delta {
        ResponsesPrefilterAction::ToolDeltaOnly
    } else {
        ResponsesPrefilterAction::Bypass
    }
}

/// Zero-allocation fast path for `response.function_call_arguments.delta` and
/// `response.custom_tool_call_input.delta` frames when
/// `ResponsesTerminalOutputNormalizer` is active: extracts only `type` and
/// `output_index` without building a `serde_json::Value` DOM. Returns `false`
/// on multi-line `data:`, concatenated JSON documents, or unexpected shapes so
/// the caller falls back to full parsing.
fn try_observe_responses_tool_delta(
    raw: &[u8],
    normalizer: &mut ResponsesTerminalOutputNormalizer,
) -> bool {
    let Ok(text) = std::str::from_utf8(raw) else {
        return true;
    };
    let mut data_line: Option<&str> = None;
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix("data:") {
            if data_line.is_some() {
                return false;
            }
            data_line = Some(rest.strip_prefix(' ').unwrap_or(rest));
        }
    }
    let Some(data) = data_line else {
        return true;
    };
    let trimmed = data.trim();
    if trimmed == "[DONE]" || !trimmed.starts_with('{') {
        return true;
    }
    let mut documents = serde_json::Deserializer::from_str(trimmed).into_iter::<ToolDeltaProbe>();
    let Some(Ok(probe)) = documents.next() else {
        return true;
    };
    if documents.next().is_some() {
        return false;
    }
    if probe.is_tool_delta {
        normalizer.observe_tool_delta_output_index(probe.output_index);
    }
    true
}

struct ToolDeltaProbe {
    is_tool_delta: bool,
    output_index: Option<u64>,
}

enum ToolDeltaKey {
    Type,
    OutputIndex,
    Other,
}

impl<'de> serde::Deserialize<'de> for ToolDeltaKey {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl serde::de::Visitor<'_> for Visitor {
            type Value = ToolDeltaKey;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("JSON object key")
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(match value {
                    "type" => ToolDeltaKey::Type,
                    "output_index" => ToolDeltaKey::OutputIndex,
                    _ => ToolDeltaKey::Other,
                })
            }
        }

        deserializer.deserialize_identifier(Visitor)
    }
}

struct IsToolDelta(bool);

impl<'de> serde::Deserialize<'de> for IsToolDelta {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = IsToolDelta;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("any JSON value")
            }

            fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(IsToolDelta(false))
            }

            fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(IsToolDelta(false))
            }

            fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(IsToolDelta(false))
            }

            fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(IsToolDelta(false))
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(IsToolDelta(matches!(
                    value,
                    "response.function_call_arguments.delta"
                        | "response.custom_tool_call_input.delta"
                )))
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(IsToolDelta(false))
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(IsToolDelta(false))
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(IsToolDelta(false))
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(IsToolDelta(false))
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

struct MaybeU64(Option<u64>);

impl<'de> serde::Deserialize<'de> for MaybeU64 {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = MaybeU64;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("any JSON value")
            }

            fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(MaybeU64(None))
            }

            fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(MaybeU64(u64::try_from(value).ok()))
            }

            fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(MaybeU64(Some(value)))
            }

            fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(MaybeU64(None))
            }

            fn visit_str<E>(self, _: &str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(MaybeU64(None))
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(MaybeU64(None))
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(MaybeU64(None))
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(MaybeU64(None))
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(MaybeU64(None))
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

impl<'de> serde::Deserialize<'de> for ToolDeltaProbe {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = ToolDeltaProbe;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("JSON object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut is_tool_delta = false;
                let mut output_index = None;
                while let Some(key) = map.next_key::<ToolDeltaKey>()? {
                    match key {
                        ToolDeltaKey::Type => {
                            is_tool_delta = map.next_value::<IsToolDelta>()?.0;
                        }
                        ToolDeltaKey::OutputIndex => {
                            output_index = map.next_value::<MaybeU64>()?.0;
                        }
                        ToolDeltaKey::Other => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(ToolDeltaProbe {
                    is_tool_delta,
                    output_index,
                })
            }
        }

        deserializer.deserialize_map(Visitor)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SourceCompletionFacts {
    pub(super) terminal: bool,
    pub(super) usage: bool,
    /// The provider itself reported an unsuccessful end.
    pub(super) failed: bool,
    anthropic_stop_reason: bool,
    chat_finish_reason: bool,
    unsupported_chat_choices: bool,
    gemini_usage: crate::dialects::gemini::UsageEvidence,
}

impl SourceCompletionFacts {
    pub(super) fn observe(&mut self, from: Dialect, event: &SseEvent) {
        let kind = event
            .data
            .get("type")
            .and_then(serde_json::Value::as_str)
            .or(event.event.as_deref());
        self.failed |= reports_failure(from, event.event.as_deref(), &event.data);
        match from {
            Dialect::AnthropicMessages => {
                if kind == Some("message_delta") {
                    self.anthropic_stop_reason |= event
                        .data
                        .pointer("/delta/stop_reason")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|reason| !reason.is_empty());
                    self.usage |= event
                        .data
                        .pointer("/usage/output_tokens")
                        .and_then(serde_json::Value::as_u64)
                        .is_some();
                }
                self.terminal |= kind == Some("message_stop") && self.anthropic_stop_reason;
            }
            Dialect::OpenAiResponses => {
                let terminal =
                    matches!(
                        kind,
                        Some(
                            "response.completed"
                                | "response.failed"
                                | "response.incomplete"
                                | "response.done"
                        )
                    ) && ResponsesTerminalKind::read(event.event.as_deref(), &event.data).is_some();
                self.terminal |= terminal;
                self.usage |= terminal
                    && event
                        .data
                        .get("response")
                        .unwrap_or(&event.data)
                        .get("usage")
                        .is_some_and(|usage| {
                            ["input_tokens", "output_tokens"].iter().all(|field| {
                                usage
                                    .get(*field)
                                    .and_then(serde_json::Value::as_u64)
                                    .is_some()
                            })
                        });
            }
            Dialect::OpenAiChatCompletions => {
                self.usage |= event.data.get("usage").is_some_and(|usage| {
                    ["prompt_tokens", "completion_tokens"].iter().all(|field| {
                        usage
                            .get(*field)
                            .and_then(serde_json::Value::as_u64)
                            .is_some()
                    })
                });
                if let Some(choices) = event
                    .data
                    .get("choices")
                    .and_then(serde_json::Value::as_array)
                {
                    self.unsupported_chat_choices |= choices.len() > 1
                        || choices.iter().any(|choice| {
                            choice
                                .get("index")
                                .and_then(serde_json::Value::as_u64)
                                .is_some_and(|index| index != 0)
                        });
                    self.chat_finish_reason |= choices.iter().any(|choice| {
                        choice
                            .get("finish_reason")
                            .and_then(serde_json::Value::as_str)
                            .is_some_and(|reason| !reason.is_empty())
                    });
                }
            }
            Dialect::GeminiGenerateContent => {
                let frame_terminal = crate::dialects::gemini::response_has_terminal(&event.data);
                self.terminal |= frame_terminal;
                self.usage = self.gemini_usage.observe_drain(&event.data, frame_terminal);
            }
            _ => {}
        }
    }

    pub(super) fn observe_gemini_text_output(&mut self, saw_visible: bool, saw_thought: bool) {
        self.gemini_usage
            .observe_text_output(saw_visible, saw_thought);
        self.usage = self.gemini_usage.is_complete();
    }

    #[cfg(feature = "async-stream")]
    pub(super) fn complete(self) -> bool {
        self.terminal && self.usage
    }

    #[cfg(feature = "async-stream")]
    pub(super) fn complete_at_eof(self) -> bool {
        self.usage && self.terminal_at_eof()
    }

    /// Some Chat providers close the connection instead of sending `[DONE]`.
    pub(super) fn terminal_at_eof(self) -> bool {
        self.terminal || (self.chat_finish_reason && !self.unsupported_chat_choices)
    }
}

/// Removes `usage` from native Chat SSE chunks when the caller explicitly
/// opted out via `stream_options.include_usage = false`. Returns `false` if
/// the frame was a usage-only trailer (`choices: []`) that should be dropped.
fn apply_chat_usage_suppression(data: &mut serde_json::Value) -> bool {
    let Some(object) = data.as_object_mut() else {
        return true;
    };
    let had_usage = object.remove("usage").is_some();
    let empty_choices = object
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .is_some_and(Vec::is_empty);
    !(had_usage && empty_choices)
}
