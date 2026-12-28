//! One JSON reply from an SSE stream, without a runtime.

use std::{fmt, ops::ControlFlow};

use bytes::Bytes;
use serde_json::Value;

use super::{
    ChunkOutput, MAX_SSE_EVENT_BYTES, ResponseTranslator, SourceOutcome, SseChunkTranslator,
    native_merge::NativeMerge,
    stream_pipeline::{SourceCompletionFacts, is_done_sentinel},
};
use crate::{
    Dialect, DialectError,
    dialects::responses::normalizer::ResponsesTerminalOutputNormalizer,
    ir::reply::Budget,
    sse::{SseDecodeError, SseDecoder, WireSseFrame},
    terminal::Failure,
};

/// Limits for [`ResponseTranslator::collect`]. Both are required, because
/// only the caller knows what a reply may cost.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CollectLimits {
    /// SSE bytes read, including framing, comments and ignored events.
    pub wire_bytes: usize,
    /// Text, reasoning, arguments and other content kept for the reply. The
    /// JSON body adds its own syntax and escapes to these bytes.
    pub reply_bytes: usize,
}

/// A limit that a reply exceeded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ReplyLimit {
    /// [`CollectLimits::wire_bytes`].
    WireBytes,
    /// [`CollectLimits::reply_bytes`].
    ReplyBytes,
    /// The output limit of [`ResponseTranslator::sse_from_json`].
    OutputBytes,
    /// The 128 MiB of input that `ResponseTranslator::json_stream` accepts.
    JsonBytes,
}

impl fmt::Display for ReplyLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::WireBytes => "SSE input",
            Self::ReplyBytes => "retained content",
            Self::OutputBytes => "SSE output",
            Self::JsonBytes => "JSON input",
        })
    }
}

/// Why no complete reply could be produced. Nothing was delivered yet, so
/// the caller can still try another request, or turn this into a [`Failure`]
/// and answer the client with it.
#[derive(thiserror::Error)]
#[non_exhaustive]
pub enum ReplyError {
    /// The provider reported a failure or completed without usable output.
    #[error("the upstream reply reports a failure")]
    Failed {
        /// What the provider reported. Use [`Failure::http_status`] to answer
        /// the client.
        failure: Box<Failure>,
        /// Error body in the client's format. It can contain provider text.
        body: Bytes,
    },
    /// The input ended without the terminal evidence its protocol requires.
    #[error("the upstream reply ended before it was complete")]
    Truncated,
    /// A limit set by the caller was exceeded.
    #[error("the reply exceeds the {0} limit")]
    TooLarge(ReplyLimit),
    /// The input is malformed or has no equivalent in the client's format.
    #[error(transparent)]
    Conversion(#[from] DialectError),
}

impl fmt::Debug for ReplyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed { failure, .. } => f
                .debug_struct("Failed")
                .field("failure", failure)
                .finish_non_exhaustive(),
            Self::Truncated => f.write_str("Truncated"),
            Self::TooLarge(limit) => f.debug_tuple("TooLarge").field(limit).finish(),
            Self::Conversion(error) => f.debug_tuple("Conversion").field(error).finish(),
        }
    }
}

/// Collects one SSE reply into one JSON body for the client. Obtained from
/// [`ResponseTranslator::collect`].
///
/// ```
/// use bytes::Bytes;
/// use koaiu_dialect::{Dialect, DialectPair, translate::CollectLimits};
///
/// let pair = DialectPair {
///     client: Dialect::OpenAiChatCompletions,
///     upstream: Dialect::GeminiGenerateContent,
/// };
/// let body = Bytes::from_static(
///     br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
/// );
/// let (_, reply) = pair.request(&body).unwrap().into_parts();
/// let mut reply = reply.collect(CollectLimits {
///     wire_bytes: 16 << 20,
///     reply_bytes: 4 << 20,
/// });
/// for chunk in [
///     r#"data: {"responseId":"r","candidates":[{"content":{"parts":[{"text":"Hel"}]}}]}"#,
///     "\n\n",
///     r#"data: {"candidates":[{"content":{"parts":[{"text":"lo"}]},"finishReason":"STOP"}]}"#,
///     "\n\n",
/// ] {
///     if reply.push(Bytes::from_static(chunk.as_bytes())).is_break() {
///         break;
///     }
/// }
/// let whole: serde_json::Value = serde_json::from_slice(&reply.finish().unwrap()).unwrap();
/// assert_eq!(whole["choices"][0]["message"]["content"], "Hello");
/// // The provider reported no counts, so the reply has none.
/// assert!(whole.get("usage").is_none());
/// ```
#[must_use]
pub struct ReplyCollector {
    source: Source,
    wire_left: usize,
    failure: Option<ReplyError>,
}

redacted_debug!(ReplyCollector);

enum Source {
    /// Events fold into the IR. `reply` encodes the result.
    Cross {
        stream: Box<SseChunkTranslator>,
        reply: Box<ResponseTranslator>,
    },
    Native(Box<NativeSource>),
}

impl ReplyCollector {
    pub(super) fn new(reply: ResponseTranslator, limits: CollectLimits) -> Self {
        let source = if reply.pair.client == reply.pair.upstream {
            Source::Native(Box::new(NativeSource::new(reply, limits.reply_bytes)))
        } else {
            let stream = SseChunkTranslator::folding(reply.duplicate(), limits.reply_bytes);
            Source::Cross {
                stream: Box::new(stream),
                reply: Box::new(reply),
            }
        };
        Self {
            source,
            wire_left: limits.wire_bytes,
            failure: None,
        }
    }

    /// Read the next bytes in order. How they are split does not matter.
    ///
    /// `Break` means that no complete reply is possible any more and that
    /// [`Self::finish`] returns the reason. Further input is ignored. Keep
    /// reading the source only if you need it, for example for accounting.
    pub fn push(&mut self, mut chunk: Bytes) -> ControlFlow<()> {
        if self.failure.is_none() {
            let is_over = chunk.len() > self.wire_left;
            chunk.truncate(self.wire_left);
            self.wire_left -= chunk.len();
            let read = match &mut self.source {
                Source::Cross { stream, reply } => read_cross(stream, reply, chunk),
                Source::Native(source) => source.read(chunk),
            };
            // Evidence inside the limit counts first, for any chunk size.
            self.failure = read
                .err()
                .or_else(|| is_over.then_some(ReplyError::TooLarge(ReplyLimit::WireBytes)));
        }
        if self.failure.is_some() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    /// The complete reply, after the source ended.
    ///
    /// A stop for a token limit or a content filter is a complete reply. Its
    /// unfinished tool calls follow the rules of [`ResponseTranslator::json`].
    /// Counts that the provider did not report stay absent, even where the
    /// client's format declares them as required.
    pub fn finish(self) -> Result<Bytes, ReplyError> {
        if let Some(failure) = self.failure {
            return Err(failure);
        }
        match self.source {
            Source::Cross { mut stream, reply } => {
                let end = stream.finish();
                check_cross(&stream, &reply, end)?;
                let has_usage = stream.source_facts().usage;
                let is_chat = reply.pair.upstream == Dialect::OpenAiChatCompletions;
                let mut whole = stream
                    .into_fold()
                    .map(crate::ir::reply::ReplyFold::into_reply)
                    .ok_or(UNREADABLE)?;
                // Counts from the start of a reply do not describe its end.
                // The Chat decoder already requires both of its counts.
                if !has_usage && !is_chat {
                    whole.usage = None;
                }
                Ok(reply.encode_reply(whole)?)
            }
            Source::Native(source) => source.finish(),
        }
    }
}

const UNREADABLE: DialectError =
    DialectError::UnexpectedShape("upstream stream is inconsistent or exceeds a decoder limit");

/// Convert one frame at a time, so that the first verdict does not depend on
/// how many frames share a chunk.
fn read_cross(
    stream: &mut SseChunkTranslator,
    reply: &ResponseTranslator,
    chunk: Bytes,
) -> Result<(), ReplyError> {
    let mut step = stream.start_chunk(chunk, &mut 1);
    loop {
        if step.outcome.source == SourceOutcome::Failed && step.error.is_none() {
            // Some decoders report the failure at the end of the stream.
            step = stream.finish();
        }
        check_cross(stream, reply, step)?;
        if !stream.has_pending_chunk() {
            return Ok(());
        }
        step = stream.advance(&mut 1);
    }
}

fn check_cross(
    stream: &SseChunkTranslator,
    reply: &ResponseTranslator,
    step: ChunkOutput,
) -> Result<(), ReplyError> {
    let fold = stream.fold();
    if fold.is_some_and(|fold| fold.budget().is_exceeded()) {
        return Err(ReplyError::TooLarge(ReplyLimit::ReplyBytes));
    }
    let source = step.outcome.source;
    if source == SourceOutcome::Truncated {
        return Err(ReplyError::Truncated);
    }
    let Some(error) = fold.and_then(|fold| fold.error()) else {
        return step.error.map_or(Ok(()), |error| Err(error.into()));
    };
    if source == SourceOutcome::Failed || error.code == "empty_response" {
        let failure = stream.failure().cloned();
        let failure = failure.unwrap_or_else(|| Failure::decoded(reply.pair.upstream, error));
        return Err(reply.failed(failure));
    }
    Err(step.error.unwrap_or(UNREADABLE).into())
}

/// Merges the events of a stream that already has the client's format.
struct NativeSource {
    reply: ResponseTranslator,
    decoder: SseDecoder,
    facts: SourceCompletionFacts,
    terminal_output: Option<ResponsesTerminalOutputNormalizer>,
    merge: NativeMerge,
    budget: Budget,
}

impl NativeSource {
    fn new(reply: ResponseTranslator, limit: usize) -> Self {
        Self {
            decoder: SseDecoder::new(MAX_SSE_EVENT_BYTES),
            facts: SourceCompletionFacts::default(),
            terminal_output: reply
                .options
                .reconstruct_responses_terminal_output
                .then(ResponsesTerminalOutputNormalizer::default),
            merge: NativeMerge::new(&reply),
            budget: Budget::new(limit),
            reply,
        }
    }

    fn read(&mut self, mut chunk: Bytes) -> Result<(), ReplyError> {
        while let Some(frame) = self.decoder.next_wire(&mut chunk) {
            self.read_frame(frame)?;
        }
        Ok(())
    }

    fn read_frame(&mut self, frame: WireSseFrame) -> Result<(), ReplyError> {
        let frame = match frame {
            WireSseFrame::Decoded(frame) => frame,
            WireSseFrame::Malformed {
                error: SseDecodeError::FrameTooLarge { max_bytes },
                ..
            } => return Err(DialectError::SseParse(max_bytes).into()),
            _ => return Err(DialectError::InvalidJson("SSE payload").into()),
        };
        let dialect = self.reply.pair.upstream;
        if frame.events.is_empty() {
            self.facts.terminal |= dialect == Dialect::OpenAiChatCompletions
                && std::str::from_utf8(&frame.raw).is_ok_and(is_done_sentinel);
            return Ok(());
        }
        for mut event in frame.events {
            // GenerateContent can send its counts after the finish reason.
            if self.facts.terminal && dialect != Dialect::GeminiGenerateContent {
                return Ok(());
            }
            if let Some(normalizer) = &mut self.terminal_output {
                normalizer.observe(&mut event.data);
            }
            self.facts.observe(dialect, &event);
            if self.facts.failed {
                return Err(self.reply.reported(event.event.as_deref(), &event.data));
            }
            let merged = self.merge.push(event, &mut self.budget);
            if self.budget.is_exceeded() {
                return Err(ReplyError::TooLarge(ReplyLimit::ReplyBytes));
            }
            merged?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Bytes, ReplyError> {
        let rest = self.decoder.take_remainder();
        if !rest.iter().all(u8::is_ascii_whitespace) {
            let read = self.read_frame(WireSseFrame::parse(rest.into()));
            // The connection can close inside an event.
            if let Err(ReplyError::Conversion(DialectError::InvalidJson(_))) = read
                && !self.is_complete()
            {
                return Err(ReplyError::Truncated);
            }
            read?;
        }
        if !self.is_complete() {
            return Err(ReplyError::Truncated);
        }
        let body: Value = self.merge.finish(&mut self.budget)?;
        let body = self.reply.json_value(body)?;
        Ok(Bytes::from(body.to_string()))
    }

    fn is_complete(&self) -> bool {
        self.merge
            .is_complete()
            .unwrap_or_else(|| self.facts.terminal_at_eof())
    }
}
