//! Pull-based response adapters with cooperative frame processing and bounded failure recovery.

use std::{
    error::Error,
    fmt,
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

use bytes::Bytes;
use futures_core::Stream;
use pin_project_lite::pin_project;

use crate::{
    Dialect,
    error::DialectError,
    sse::{RawSseFrame, SseDecodeError, SseDecoder, WireSseFrame},
    terminal::Failure,
};

use super::{
    MAX_SSE_EVENT_BYTES, ReplyError, ReplyLimit, ResponseTranslator, StreamOutcome,
    stream_pipeline::{ChunkOutput, SourceCompletionFacts, SseChunkTranslator},
};

/// A translated stream ends after its first error. Any previously yielded
/// bytes are a valid prefix. Avoid replaying an already delivered request.
/// Formatting omits source error details, which may contain response bytes.
#[non_exhaustive]
pub enum DialectStreamError<E> {
    /// The transport failed. The original error is available for typed handling.
    Source(E),
    /// Conversion failed. No further source evidence was required.
    Translation(DialectError),
    /// Conversion failed and source completion could not be established
    /// within the byte and time limits. Treat partial usage as incomplete.
    TranslationIncomplete(DialectError),
}

impl<E> fmt::Display for DialectStreamError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(_) => formatter.write_str("source stream failed"),
            Self::Translation(error) => error.fmt(formatter),
            Self::TranslationIncomplete(error) => {
                write!(formatter, "{error} (source evidence incomplete)")
            }
        }
    }
}

impl<E> fmt::Debug for DialectStreamError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(_) => formatter.write_str("Source(..)"),
            Self::Translation(error) => formatter.debug_tuple("Translation").field(error).finish(),
            Self::TranslationIncomplete(error) => formatter
                .debug_tuple("TranslationIncomplete")
                .field(error)
                .finish(),
        }
    }
}

impl<E> Error for DialectStreamError<E> {}

/// Why [`ResponseTranslator::json_stream`] has no body. Formatting omits
/// source error details, which may contain response bytes.
pub enum JsonStreamError<E> {
    /// The transport failed. The original error is available for typed handling.
    Source(E),
    /// The body arrived, but there is no reply for the client in it.
    Reply(ReplyError),
}

impl<E> fmt::Display for JsonStreamError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(_) => formatter.write_str("source stream failed"),
            Self::Reply(error) => error.fmt(formatter),
        }
    }
}

impl<E> fmt::Debug for JsonStreamError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(_) => formatter.write_str("Source(..)"),
            Self::Reply(error) => formatter.debug_tuple("Reply").field(error).finish(),
        }
    }
}

impl<E> Error for JsonStreamError<E> {}

const MAX_JSON_RESPONSE_BYTES: usize = 128 * 1024 * 1024;
const TRANSLATION_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
const TRANSLATION_DRAIN_BYTES: usize = MAX_SSE_EVENT_BYTES;
// A ready read may contain zero frames or thousands. Charge both reads and
// frames so neither fragmented nor coalesced streams can monopolize a poll.
const WORK_PER_POLL: usize = 64;

pin_project! {
    /// A converted SSE reply, from [`ResponseTranslator::stream`] or
    /// [`ResponseTranslator::frame_stream`]. Yields the client's bytes.
    ///
    /// The items alone do not tell a finished reply from a failed or cut off
    /// one, because the client's format has its own event for each of them.
    /// Read [`Self::outcome`] after the last item.
    #[must_use = "a stream does nothing unless it is polled"]
    pub struct ReplyStream<S> {
        #[pin]
        inner: Option<S>,
        translator: SseChunkTranslator,
        eof_error: Option<DialectError>,
        drain: Option<TranslationDrain>,
    }
}

impl<S> ReplyStream<S> {
    pub(super) fn new(source: S, reply: ResponseTranslator) -> Self {
        Self {
            inner: Some(source),
            translator: reply.chunks(),
            eof_error: None,
            drain: None,
        }
    }

    /// Source completion and conversion result, as separate facts. Final once
    /// the stream has ended or returned an error. After a transport error the
    /// source stays [`Pending`](super::SourceOutcome::Pending), unless the
    /// provider had already ended the reply.
    #[must_use]
    pub fn outcome(&self) -> StreamOutcome {
        self.translator.outcome()
    }

    /// The failure that the provider reported, once the source is
    /// [`Failed`](super::SourceOutcome::Failed).
    #[must_use]
    pub fn failure(&self) -> Option<&Failure> {
        self.translator.failure()
    }
}

impl<S> fmt::Debug for ReplyStream<S> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = formatter.debug_struct("ReplyStream");
        out.field("outcome", &self.outcome())
            .finish_non_exhaustive()
    }
}

pub struct TranslationDrain {
    error: DialectError,
    deadline: Pin<Box<tokio::time::Sleep>>,
    decoder: SseDecoder,
    pending: Bytes,
    from: Dialect,
    bytes: usize,
    facts: SourceCompletionFacts,
}

impl TranslationDrain {
    fn new(error: DialectError, translator: &mut SseChunkTranslator) -> Self {
        let (decoder, pending) = translator.take_drain_state();
        let bytes = decoder.buffered_len().saturating_add(pending.len());
        Self {
            error,
            deadline: Box::pin(tokio::time::sleep(TRANSLATION_DRAIN_TIMEOUT)),
            decoder,
            pending,
            from: translator.source_dialect(),
            bytes,
            facts: translator.source_facts(),
        }
    }

    fn observe_pending(&mut self, budget: &mut usize) {
        while *budget > 0 && !self.pending.is_empty() && !self.facts.complete() {
            *budget -= 1;
            let Some(frame) = self.decoder.next_wire(&mut self.pending) else {
                break;
            };
            if let WireSseFrame::Decoded(frame) = frame {
                self.observe_frame(frame);
            }
        }
    }

    fn poll<S, C, E>(
        &mut self,
        mut inner: Pin<&mut S>,
        budget: &mut usize,
        cx: &mut Context<'_>,
    ) -> Poll<bool>
    where
        S: Stream<Item = Result<C, E>>,
        C: ProjectionChunk,
    {
        loop {
            if self.bytes > TRANSLATION_DRAIN_BYTES {
                return Poll::Ready(false);
            }
            if self.facts.complete() {
                return Poll::Ready(true);
            }
            if self.deadline.as_mut().poll(cx).is_ready() {
                return Poll::Ready(false);
            }
            if *budget == 0 {
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            if !self.pending.is_empty() {
                self.observe_pending(budget);
                continue;
            }
            // At the exact limit, only already buffered frames may contribute.
            if self.bytes == TRANSLATION_DRAIN_BYTES {
                return Poll::Ready(false);
            }
            *budget -= 1;
            match std::task::ready!(inner.as_mut().poll_next(cx)) {
                Some(Ok(chunk)) => {
                    self.bytes = self.bytes.saturating_add(chunk.wire_len());
                    if self.bytes <= TRANSLATION_DRAIN_BYTES {
                        chunk.observe_drain(self);
                    }
                }
                Some(Err(_)) => return Poll::Ready(false),
                None => {
                    self.flush_at_eof();
                    return Poll::Ready(self.facts.complete_at_eof());
                }
            }
        }
    }

    fn observe_frame(&mut self, frame: RawSseFrame) {
        if self.from == Dialect::OpenAiChatCompletions
            && frame
                .data
                .as_deref()
                .is_some_and(|data| data.trim_ascii() == b"[DONE]")
        {
            self.facts.terminal = true;
        }
        for event in frame.events {
            self.facts.observe(self.from, &event);
        }
    }

    fn flush_at_eof(&mut self) {
        if self.decoder.is_discarding_oversized() {
            return;
        }
        let remainder = self.decoder.take_remainder();
        if let WireSseFrame::Decoded(frame) = WireSseFrame::parse(remainder.into()) {
            self.observe_frame(frame);
        }
    }
}

fn failure<E>(error: DialectError, complete: bool) -> DialectStreamError<E> {
    if complete {
        DialectStreamError::Translation(error)
    } else {
        DialectStreamError::TranslationIncomplete(error)
    }
}

/// Input of a [`ReplyStream`]. Sealed: `Bytes` and `WireSseFrame`.
pub trait ProjectionChunk {
    #[doc(hidden)]
    fn wire_len(&self) -> usize;
    #[doc(hidden)]
    fn project(self, translator: &mut SseChunkTranslator, budget: &mut usize) -> ChunkOutput;
    #[doc(hidden)]
    fn observe_drain(self, drain: &mut TranslationDrain);
}

impl ProjectionChunk for Bytes {
    fn wire_len(&self) -> usize {
        self.len()
    }

    fn project(self, translator: &mut SseChunkTranslator, budget: &mut usize) -> ChunkOutput {
        translator.start_chunk(self, budget)
    }

    fn observe_drain(self, drain: &mut TranslationDrain) {
        drain.pending = self;
    }
}

impl ProjectionChunk for WireSseFrame {
    fn wire_len(&self) -> usize {
        if let Self::Malformed {
            error: SseDecodeError::FrameTooLarge { max_bytes },
            ..
        } = self
        {
            return max_bytes.saturating_add(1);
        }
        self.raw().len()
    }

    fn project(self, translator: &mut SseChunkTranslator, _budget: &mut usize) -> ChunkOutput {
        translator.project_frame(self)
    }

    fn observe_drain(self, drain: &mut TranslationDrain) {
        let frame = match self {
            Self::Raw(raw) => Self::parse(raw),
            frame => frame.decode_deferred(),
        };
        if let Self::Decoded(frame) = frame {
            drain.observe_frame(frame);
        }
    }
}

impl<S, C, E> Stream for ReplyStream<S>
where
    S: Stream<Item = Result<C, E>>,
    C: ProjectionChunk,
{
    type Item = Result<Bytes, DialectStreamError<E>>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();
        let mut budget = WORK_PER_POLL;
        loop {
            let Some(source) = this.inner.as_mut().as_pin_mut() else {
                return Poll::Ready(this.eof_error.take().map(|error| {
                    Err(failure(
                        error,
                        this.translator.source_facts().complete_at_eof(),
                    ))
                }));
            };
            if let Some(drain) = this.drain.as_mut() {
                let complete = std::task::ready!(drain.poll(source, &mut budget, cx));
                let error = this.drain.take().expect("drain in progress").error;
                this.inner.set(None);
                return Poll::Ready(Some(Err(failure(error, complete))));
            }
            if budget == 0 {
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            let output = if this.translator.has_pending_chunk() {
                this.translator.advance(&mut budget)
            } else {
                budget -= 1;
                match std::task::ready!(source.poll_next(cx)) {
                    Some(Err(error)) => {
                        this.inner.set(None);
                        return Poll::Ready(Some(Err(DialectStreamError::Source(error))));
                    }
                    Some(Ok(chunk)) => chunk.project(this.translator, &mut budget),
                    None => {
                        this.inner.set(None);
                        let output = this.translator.finish();
                        *this.eof_error = output.error;
                        if !output.bytes.is_empty() {
                            return Poll::Ready(Some(Ok(output.bytes)));
                        }
                        continue;
                    }
                }
            };
            if let Some(error) = output.error {
                if this.translator.source_facts().complete() {
                    this.inner.set(None);
                    *this.eof_error = Some(error);
                    if !output.bytes.is_empty() {
                        return Poll::Ready(Some(Ok(output.bytes)));
                    }
                    continue;
                }
                let mut drain = TranslationDrain::new(error, this.translator);
                // A slow consumer may hold this prefix past the deadline. Even
                // if the failure used the last work unit, inspect an adjacent
                // usage and stop pair already in memory. The two extra frames
                // are allowed only on this transition, never for a new read.
                if !output.bytes.is_empty() && drain.bytes <= TRANSLATION_DRAIN_BYTES {
                    budget = budget.max(2);
                    drain.observe_pending(&mut budget);
                }
                *this.drain = Some(drain);
            }
            if !output.bytes.is_empty() {
                return Poll::Ready(Some(Ok(output.bytes)));
            }
        }
    }
}

pub(super) fn json_translate_stream<S, E>(
    inner: S,
    reply: ResponseTranslator,
) -> impl Stream<Item = Result<Bytes, JsonStreamError<E>>>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    let from = reply.pair.upstream;
    let translate = from != reply.pair.client
        || from == Dialect::OpenAiResponses
        || reply.options.chat_normalization.applies(from);
    JsonTranslateStream {
        inner: Some(inner),
        reply: translate.then_some(reply),
        first: None,
        buffer: Vec::new(),
    }
}

pin_project! {
    struct JsonTranslateStream<S> {
        #[pin]
        inner: Option<S>,
        reply: Option<ResponseTranslator>,
        first: Option<Bytes>,
        buffer: Vec<u8>,
    }
}

impl<S, E> Stream for JsonTranslateStream<S>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    type Item = Result<Bytes, JsonStreamError<E>>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();
        for _ in 0..WORK_PER_POLL {
            let Some(source) = this.inner.as_mut().as_pin_mut() else {
                return Poll::Ready(None);
            };
            match std::task::ready!(source.poll_next(cx)) {
                Some(Err(error)) => {
                    this.inner.set(None);
                    this.first.take();
                    *this.buffer = Vec::new();
                    return Poll::Ready(Some(Err(JsonStreamError::Source(error))));
                }
                Some(Ok(chunk)) => {
                    if this.reply.is_none() {
                        return Poll::Ready(Some(Ok(chunk)));
                    }
                    if chunk.is_empty() {
                        continue;
                    }
                    let buffered = this.first.as_ref().map_or(this.buffer.len(), Bytes::len);
                    if buffered.saturating_add(chunk.len()) > MAX_JSON_RESPONSE_BYTES {
                        this.inner.set(None);
                        this.first.take();
                        *this.buffer = Vec::new();
                        let error = ReplyError::TooLarge(ReplyLimit::JsonBytes);
                        return Poll::Ready(Some(Err(JsonStreamError::Reply(error))));
                    }
                    if buffered == 0 {
                        *this.first = Some(chunk);
                        continue;
                    }
                    if let Some(first) = this.first.take() {
                        this.buffer.reserve(buffered + chunk.len());
                        this.buffer.extend_from_slice(&first);
                    }
                    this.buffer.extend_from_slice(&chunk);
                }
                None => {
                    this.inner.set(None);
                    let Some(reply) = this.reply.take() else {
                        return Poll::Ready(None);
                    };
                    let body = this
                        .first
                        .take()
                        .unwrap_or_else(|| Bytes::from(std::mem::take(this.buffer)));
                    if body.is_empty() && reply.pair.client == reply.pair.upstream {
                        return Poll::Ready(None);
                    }
                    return Poll::Ready(Some(reply.json(body).map_err(JsonStreamError::Reply)));
                }
            }
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}
