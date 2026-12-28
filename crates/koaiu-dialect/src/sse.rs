//! LLM server-sent event framing and optional JSON decoding.
//!
//! Feed transport chunks to [SseDecoder] in order. The decoder does not
//! reconnect or replay events. Split UTF-8 is reassembled before parsing.
//! [SseDecoder::take_remainder] returns any unfinished tail at EOF.
//!
//! An SSE "event" here is the named-event form Anthropic and OpenAI
//! both use on their streaming endpoints:
//!
//! ```text
//! event: content_block_delta
//! data: {"type":"content_block_delta", ...}
//!
//! ```
//!
//! We model only what the converters need: the `event:` name and the
//! parsed `data:` JSON. Comments, ids, and retry lines are not used by
//! either dialect's streaming protocol and are ignored on parse.

use std::borrow::Cow;

use bytes::{Buf as _, Bytes};
use serde_json::Value;
use thiserror::Error;

use crate::translate::MAX_SSE_EVENT_BYTES;

const MAX_JSON_DOCUMENTS_PER_FRAME: usize = 16;
const IDLE_BUFFER_SHRINK_THRESHOLD: usize = 64 * 1024;

/// A parsed SSE event: its `event:` name (if present) and `data:` JSON.
#[derive(Clone, PartialEq)]
pub struct SseEvent {
    /// The `event:` field. Anthropic always sets it; OpenAI sets it on
    /// Responses streams too. `None` when the block carried only data.
    pub event: Option<String>,
    /// The parsed `data:` payload.
    pub data: Value,
}

/// One complete SSE frame, including the exact bytes and delimiter received.
#[derive(Clone, PartialEq)]
pub struct RawSseFrame {
    /// Exact frame bytes, including the terminating blank line.
    pub raw: Bytes,
    /// Logical JSON events decoded from the frame's joined `data:` payload.
    /// Comments, data-free frames, and frames excluded by
    /// [`SseDecoder::push_filtered`] have no events.
    pub events: Vec<SseEvent>,
    /// Exact joined `data:` payload before JSON parsing.
    pub data: Option<Bytes>,
    /// Whether the frame contains at least one SSE comment line.
    pub is_comment: bool,
}

/// One wire block. [Self::parse] and [SseDecoder] preserve malformed input
/// within their respective limits. Oversized blocks carry no body bytes.
///
/// Constructing a variant directly bypasses these checks. Supply exactly one
/// block, bound its bytes including the separator, and derive any decoded
/// fields from those same bytes. Prefer [SseDecoder] for transport chunks.
///
/// ```
/// use bytes::Bytes;
/// use koaiu_dialect::{sse::WireSseFrame, translate::MAX_SSE_EVENT_BYTES};
///
/// let block = Bytes::from_static(b"data: {}\n\n");
/// assert!(block.len() <= MAX_SSE_EVENT_BYTES);
/// let deferred = WireSseFrame::Raw(block);
/// assert_eq!(deferred.raw(), b"data: {}\n\n".as_slice());
/// ```
pub enum WireSseFrame {
    Decoded(RawSseFrame),
    /// A block with JSON decoding deferred.
    Raw(Bytes),
    Malformed {
        raw: Bytes,
        error: SseDecodeError,
    },
}

impl WireSseFrame {
    // Filtered collection can retain a data field without validating it.
    // Both projection and failure recovery must see its logical events.
    pub(crate) fn decode_deferred(self) -> Self {
        match self {
            Self::Decoded(frame)
                if frame.events.is_empty()
                    && frame
                        .data
                        .as_deref()
                        .is_some_and(|data| data.trim_ascii() != b"[DONE]") =>
            {
                Self::parse(frame.raw)
            }
            frame => frame,
        }
    }

    #[must_use]
    pub fn raw(&self) -> &Bytes {
        match self {
            Self::Decoded(frame) => &frame.raw,
            Self::Raw(raw) | Self::Malformed { raw, .. } => raw,
        }
    }

    #[must_use]
    pub fn into_raw(self) -> Bytes {
        match self {
            Self::Decoded(frame) => frame.raw,
            Self::Raw(raw) | Self::Malformed { raw, .. } => raw,
        }
    }

    /// Parse one complete block or a single unfinished tail at EOF.
    ///
    /// If the input exceeds [`MAX_SSE_EVENT_BYTES`] (8 MiB including any
    /// separator), return [Self::Malformed] with [SseDecodeError::FrameTooLarge]
    /// and empty bytes before inspecting UTF-8 or JSON. Use [SseDecoder] for
    /// fragmented or coalesced input and for a custom frame limit.
    #[must_use]
    pub fn parse(raw: Bytes) -> Self {
        if raw.len() > MAX_SSE_EVENT_BYTES {
            return Self::Malformed {
                raw: Bytes::new(),
                error: SseDecodeError::FrameTooLarge {
                    max_bytes: MAX_SSE_EVENT_BYTES,
                },
            };
        }
        Self::parse_bounded(raw)
    }

    fn parse_bounded(raw: Bytes) -> Self {
        match parse_raw_frame(raw.clone(), true) {
            Ok(frame) => Self::Decoded(frame),
            Err(error) => Self::Malformed { raw, error },
        }
    }
}

enum FrameBytes<'a> {
    Contiguous(&'a [u8]),
    Joined(Bytes),
}

/// Incremental SSE framing failure.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SseDecodeError {
    /// One event exceeded the configured memory bound.
    #[error("SSE frame exceeded {max_bytes} bytes")]
    FrameTooLarge { max_bytes: usize },
    /// A complete frame was not valid UTF-8.
    #[error("SSE frame is not valid UTF-8")]
    InvalidUtf8,
    /// A `data:` payload was present but was not valid JSON.
    #[error("SSE data is not valid JSON")]
    InvalidJson,
    /// A frame contained more concatenated JSON documents than allowed.
    #[error("SSE data exceeded {max_documents} JSON documents")]
    TooManyJsonDocuments { max_documents: usize },
}

/// Bounded incremental decoder that preserves exact frame bytes.
pub struct SseDecoder {
    buffer: Vec<u8>,
    max_frame_bytes: usize,
    discarding_oversized: bool,
}

impl SseDecoder {
    /// Create a decoder with a nonzero per-frame byte cap including the separator.
    /// This cap can be smaller or larger than the limit on [WireSseFrame::parse].
    #[must_use]
    pub fn new(max_frame_bytes: usize) -> Self {
        assert!(max_frame_bytes > 0, "SSE frame cap must be non-zero");
        Self {
            buffer: Vec::new(),
            max_frame_bytes,
            discarding_oversized: false,
        }
    }

    /// Appends bytes and returns every complete frame now available.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Result<RawSseFrame, SseDecodeError>> {
        self.push_filtered(bytes, |_| true)
    }

    /// Borrow the input for this call and copy complete frames into owned
    /// storage. Use [Self::push_filtered_bytes] to share contiguous input.
    /// Decodes JSON only when `decode_json` selects
    /// its complete raw frame. Excluded frames retain their exact bytes and
    /// joined data without JSON validation. Frame-size and UTF-8 checks apply
    /// to every frame; JSON document limits apply to selected frames.
    pub fn push_filtered(
        &mut self,
        bytes: &[u8],
        decode_json: impl FnMut(&[u8]) -> bool,
    ) -> Vec<Result<RawSseFrame, SseDecodeError>> {
        self.collect_frames(bytes, Bytes::copy_from_slice, decode_json)
    }

    /// Share contiguous frames with the supplied [`Bytes`] chunk. A frame
    /// split between chunks is copied into an assembly buffer. Decodes JSON
    /// only when `decode_json` selects the complete raw frame.
    pub fn push_filtered_bytes(
        &mut self,
        chunk: &Bytes,
        decode_json: impl FnMut(&[u8]) -> bool,
    ) -> Vec<Result<RawSseFrame, SseDecodeError>> {
        self.collect_frames(chunk, |block| chunk.slice_ref(block), decode_json)
    }

    fn collect_frames(
        &mut self,
        mut bytes: &[u8],
        contiguous: impl Fn(&[u8]) -> Bytes,
        mut decode_json: impl FnMut(&[u8]) -> bool,
    ) -> Vec<Result<RawSseFrame, SseDecodeError>> {
        let mut frames = Vec::new();
        while let Some(next) = self.next_block(&mut bytes) {
            frames.push(next.and_then(|block| {
                let raw = match block {
                    FrameBytes::Contiguous(block) => contiguous(block),
                    FrameBytes::Joined(raw) => raw,
                };
                let decode = decode_json(&raw);
                parse_raw_frame(raw, decode)
            }));
        }
        frames
    }

    /// Extract at most one raw framed SSE block without JSON parsing, borrowing
    /// its wire bytes from the transport chunk when contiguous.
    pub(crate) fn next_raw_frame(
        &mut self,
        chunk: &mut Bytes,
    ) -> Option<Result<Bytes, SseDecodeError>> {
        let mut remaining = chunk.as_ref();
        let next = self.next_block(&mut remaining);
        let consumed = chunk.len() - remaining.len();
        let frame = next.map(|result| {
            result.map(|block| match block {
                FrameBytes::Contiguous(bytes) => chunk.slice_ref(bytes),
                FrameBytes::Joined(bytes) => bytes,
            })
        });
        chunk.advance(consumed);
        frame
    }

    /// Share a contiguous run of native frames. The caller has already
    /// charged one unit for the first frame. Split frames still go through
    /// the regular decoder so limits include any buffered prefix.
    pub(crate) fn next_raw_batch(
        &mut self,
        chunk: &mut Bytes,
        additional: &mut usize,
    ) -> Option<Result<Bytes, SseDecodeError>> {
        if self.buffer.is_empty() && !self.discarding_oversized {
            let mut used = 0;
            while used < chunk.len() && (used == 0 || *additional > 0) {
                let next = &chunk[used..];
                let Some((_, end)) = event_boundary(&next[..next.len().min(self.max_frame_bytes)])
                else {
                    break;
                };
                if used > 0 {
                    *additional -= 1;
                }
                used += end;
            }
            if used > 0 {
                return Some(Ok(chunk.split_to(used)));
            }
        }
        self.next_raw_frame(chunk)
    }

    /// Decode at most one frame, borrowing its wire bytes from the transport
    /// chunk when contiguous. The caller retains coalesced frames for later polls.
    pub fn next_wire(&mut self, chunk: &mut Bytes) -> Option<WireSseFrame> {
        self.next_wire_filtered(chunk, |_| true)
    }

    /// Read at most one block, sharing contiguous bytes with `chunk`.
    /// The decoder applies its configured cap before calling `decode_json`.
    /// Oversized frames yield [WireSseFrame::Malformed] with empty bytes.
    /// Returning `false` selects [WireSseFrame::Raw] and skips UTF-8 and JSON
    /// decoding. The decoder applies no additional size limit to either path.
    pub fn next_wire_filtered(
        &mut self,
        chunk: &mut Bytes,
        decode_json: impl FnOnce(&[u8]) -> bool,
    ) -> Option<WireSseFrame> {
        self.next_raw_frame(chunk).map(|result| match result {
            Ok(raw) => {
                if decode_json(&raw) {
                    WireSseFrame::parse_bounded(raw)
                } else {
                    WireSseFrame::Raw(raw)
                }
            }
            Err(error) => WireSseFrame::Malformed {
                raw: Bytes::new(),
                error,
            },
        })
    }

    fn next_block<'a>(
        &mut self,
        bytes: &mut &'a [u8],
    ) -> Option<Result<FrameBytes<'a>, SseDecodeError>> {
        while !bytes.is_empty() {
            // Stop scanning at the first byte over the limit. A failed
            // translation must account for the unread suffix during recovery.
            let room = self.max_frame_bytes.saturating_sub(self.buffer.len());
            let inspect = if !self.discarding_oversized && bytes.len() > room {
                room + 1
            } else {
                bytes.len()
            };
            let boundary = boundary_after(&self.buffer, &bytes[..inspect]);
            let (segment, rest) = bytes.split_at(boundary.unwrap_or(inspect));
            *bytes = rest;
            if self.discarding_oversized {
                if boundary.is_some() {
                    self.buffer.clear();
                    self.maybe_shrink_buffer();
                    self.discarding_oversized = false;
                } else {
                    self.retain_boundary_prefix(segment);
                }
                continue;
            }
            if segment.len() > room {
                self.discarding_oversized = boundary.is_none();
                if self.discarding_oversized {
                    self.retain_boundary_prefix(segment);
                } else {
                    self.buffer.clear();
                    self.maybe_shrink_buffer();
                }
                return Some(Err(SseDecodeError::FrameTooLarge {
                    max_bytes: self.max_frame_bytes,
                }));
            }
            if boundary.is_some() && self.buffer.is_empty() {
                return Some(Ok(FrameBytes::Contiguous(segment)));
            }
            self.buffer.extend_from_slice(segment);
            if boundary.is_some() {
                return Some(Ok(FrameBytes::Joined(Bytes::from(std::mem::take(
                    &mut self.buffer,
                )))));
            }
        }
        None
    }

    /// Returns and clears bytes that never formed a complete SSE frame.
    pub fn take_remainder(&mut self) -> Vec<u8> {
        self.discarding_oversized = false;
        std::mem::take(&mut self.buffer)
    }

    /// Number of bytes currently buffered inside the decoder.
    #[must_use]
    #[cfg(feature = "async-stream")]
    pub(crate) fn buffered_len(&self) -> usize {
        self.buffer.len()
    }

    /// Whether the decoder is currently discarding the remainder of an oversized frame.
    #[must_use]
    #[cfg(feature = "async-stream")]
    pub(crate) fn is_discarding_oversized(&self) -> bool {
        self.discarding_oversized
    }

    /// Whether consumed bytes still contain an undecoded frame.
    #[must_use]
    pub fn has_pending_data(&self) -> bool {
        self.discarding_oversized || !self.buffer.iter().all(u8::is_ascii_whitespace)
    }

    fn maybe_shrink_buffer(&mut self) {
        if self.buffer.is_empty() && self.buffer.capacity() > IDLE_BUFFER_SHRINK_THRESHOLD {
            self.buffer = Vec::new();
        }
    }

    fn retain_boundary_prefix(&mut self, segment: &[u8]) {
        let keep = 3usize.saturating_sub(segment.len());
        let from = self.buffer.len().saturating_sub(keep);
        self.buffer.drain(..from);
        self.buffer
            .extend_from_slice(&segment[segment.len().saturating_sub(3)..]);
        if self.buffer.capacity() > IDLE_BUFFER_SHRINK_THRESHOLD {
            let mut shrunk = Vec::with_capacity(self.buffer.len());
            shrunk.extend_from_slice(&self.buffer);
            self.buffer = shrunk;
        }
    }
}

/// End offset in the new chunk, including a delimiter split across reads.
fn boundary_after(buffered: &[u8], chunk: &[u8]) -> Option<usize> {
    // Both supported delimiters consist entirely of CR and LF. Assemble
    // the split window only when a delimiter could cross this join.
    if matches!(buffered.last(), Some(b'\r' | b'\n'))
        && matches!(chunk.first(), Some(b'\r' | b'\n'))
    {
        let prefix = &buffered[buffered.len().saturating_sub(3)..];
        let suffix = &chunk[..chunk.len().min(3)];
        let mut cross = [0; 6];
        cross[..prefix.len()].copy_from_slice(prefix);
        let len = prefix.len() + suffix.len();
        cross[prefix.len()..len].copy_from_slice(suffix);
        if let Some((start, end)) = event_boundary(&cross[..len])
            && start < prefix.len()
            && end > prefix.len()
        {
            return Some(end - prefix.len());
        }
    }
    event_boundary(chunk).map(|(_, end)| end)
}

pub(crate) fn event_boundary(buf: &[u8]) -> Option<(usize, usize)> {
    if buf.len() < 2 {
        return None;
    }
    for newline in memchr::memchr_iter(b'\n', buf) {
        if buf.get(newline + 1) == Some(&b'\n') {
            return Some((newline, newline + 2));
        }
        if newline > 0
            && buf[newline - 1] == b'\r'
            && buf.get(newline + 1..newline + 3) == Some(b"\r\n")
        {
            return Some((newline - 1, newline + 3));
        }
    }
    None
}

struct ParsedSseFields<'a> {
    event_name: Option<&'a str>,
    data: Option<Cow<'a, str>>,
    is_comment: bool,
}

fn parse_sse_fields(text: &str, capture_event_name: bool) -> ParsedSseFields<'_> {
    let mut event_name = None;
    let mut data: Option<Cow<'_, str>> = None;
    let mut is_comment = false;

    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        let payload = line
            .strip_prefix("data:")
            .map(|rest| rest.strip_prefix(' ').unwrap_or(rest))
            .or_else(|| (line == "data").then_some(&line[..0]));
        if let Some(payload) = payload {
            match &mut data {
                None => data = Some(Cow::Borrowed(payload)),
                Some(Cow::Borrowed(first)) => {
                    let mut joined = String::with_capacity(first.len() + 1 + payload.len());
                    joined.push_str(first);
                    joined.push('\n');
                    joined.push_str(payload);
                    data = Some(Cow::Owned(joined));
                }
                Some(Cow::Owned(joined)) => {
                    joined.push('\n');
                    joined.push_str(payload);
                }
            }
        } else if capture_event_name && let Some(rest) = line.strip_prefix("event:") {
            event_name = Some(rest.trim());
        } else if line.starts_with(':') {
            is_comment = true;
        }
    }

    ParsedSseFields {
        event_name,
        data,
        is_comment,
    }
}

fn parse_raw_frame(raw: Bytes, decode_json: bool) -> Result<RawSseFrame, SseDecodeError> {
    let text = std::str::from_utf8(&raw).map_err(|_| SseDecodeError::InvalidUtf8)?;
    let ParsedSseFields {
        event_name,
        data,
        is_comment,
    } = parse_sse_fields(text, decode_json);

    let Some(data) = data else {
        return Ok(RawSseFrame {
            raw,
            events: Vec::new(),
            data: None,
            is_comment,
        });
    };
    // Some relays emit empty `data:` events (optionally with `event: keepalive`,
    // `ping`, or `message`) as heartbeats. Treat those as non-event frames
    // while keeping explicitly typed response/error frames strict.
    let events = if !decode_json {
        Vec::new()
    } else {
        match (data.trim(), event_name) {
            ("[DONE]", _) | ("", None | Some("" | "keepalive" | "ping" | "message")) => Vec::new(),
            _ => parse_data_documents(&data, event_name)?,
        }
    };
    let data = match data {
        Cow::Borrowed(text) => raw.slice_ref(text.as_bytes()),
        Cow::Owned(joined) => Bytes::from(joined),
    };
    Ok(RawSseFrame {
        raw,
        events,
        data: Some(data),
        is_comment,
    })
}

fn parse_data_documents(
    data: &str,
    mut event_name: Option<&str>,
) -> Result<Vec<SseEvent>, SseDecodeError> {
    let mut documents = serde_json::Deserializer::from_str(data).into_iter::<Value>();
    let mut events = Vec::with_capacity(1);
    let mut missing_type = false;
    while let Some(document) = documents.next() {
        if events.len() == MAX_JSON_DOCUMENTS_PER_FRAME {
            return Err(SseDecodeError::TooManyJsonDocuments {
                max_documents: MAX_JSON_DOCUMENTS_PER_FRAME,
            });
        }
        let value = document.map_err(|_| SseDecodeError::InvalidJson)?;
        // A single named event already has its name. Skip the JSON type
        // lookup only when the first document consumed the entire payload.
        if let Some(name) = event_name
            && documents.byte_offset() == data.len()
        {
            events.push(SseEvent::new(name, value));
            return Ok(events);
        }
        let document_type = value
            .get("type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty() && !value.contains(['\r', '\n']));
        missing_type |= document_type.is_none();
        events.push(SseEvent {
            event: event_name.take().or(document_type).map(str::to_owned),
            data: value,
        });
    }
    // A single document can be unnamed. A repaired batch requires a safe
    // type on every document, including the first even with an event line.
    if events.is_empty() || (events.len() > 1 && missing_type) {
        return Err(SseDecodeError::InvalidJson);
    }
    Ok(events)
}

impl SseEvent {
    /// Build a named event from a JSON value.
    #[must_use]
    pub fn new(event: impl Into<String>, data: Value) -> Self {
        Self {
            event: Some(event.into()),
            data,
        }
    }
}

/// Parses one SSE block into all logical JSON events in its `data:` payload.
///
/// Supply a single, already framed UTF-8 block. This helper has no byte limit.
/// Enforce a cap including the separator before decoding text or calling
/// either block helper. For untrusted chunks, use [SseDecoder].
///
/// ```
/// use koaiu_dialect::sse::{parse_sse_block, parse_sse_block_events};
/// use koaiu_dialect::translate::MAX_SSE_EVENT_BYTES;
///
/// let bytes = b"data: {}\n\n";
/// assert!(bytes.len() <= MAX_SSE_EVENT_BYTES);
/// let block = std::str::from_utf8(bytes).unwrap();
/// let events = parse_sse_block_events(block).unwrap();
/// assert_eq!(events, vec![parse_sse_block(block).unwrap()]);
/// ```
///
/// Returns `None` for blocks with no `data:` line (for example, a keepalive
/// comment) or invalid JSON. Multiple concatenated documents are accepted only
/// when each carries a safe string `type` used as the derived event name.
#[must_use]
pub fn parse_sse_block_events(block: &str) -> Option<Vec<SseEvent>> {
    let fields = parse_sse_fields(block, true);
    // The `[DONE]` sentinel (OpenAI) is not JSON; let the caller decide.
    parse_data_documents(fields.data.as_deref()?, fields.event_name).ok()
}

/// Parses a block that is expected to contain exactly one logical SSE event.
///
/// Supply one pre-bounded UTF-8 block, counting the separator against the
/// byte cap. This helper has no byte limit. See [`parse_sse_block_events`]
/// for an example and for blocks containing concatenated Responses documents.
#[must_use]
pub fn parse_sse_block(block: &str) -> Option<SseEvent> {
    let mut events = parse_sse_block_events(block)?;
    (events.len() == 1).then(|| events.remove(0))
}

/// Serialize a typed payload directly into `out`, including the trailing blank
/// line that terminates the block, without materializing a JSON DOM.
pub(crate) fn serialize_sse_payload_into<T: serde::Serialize>(
    event: Option<&str>,
    payload: &T,
    out: &mut Vec<u8>,
) {
    if let Some(name) = event {
        out.extend_from_slice(b"event: ");
        out.extend_from_slice(name.as_bytes());
        out.push(b'\n');
    }
    out.extend_from_slice(b"data: ");
    // Compact form, one line — both protocols emit single-line data.
    serde_json::to_writer(&mut *out, payload).expect("JSON serialization to Vec<u8>");
    out.extend_from_slice(b"\n\n");
}

/// Serialize an [`SseEvent`] directly into `out`, including the trailing blank
/// line that terminates the block.
pub fn serialize_sse_into(event: &SseEvent, out: &mut Vec<u8>) {
    serialize_sse_payload_into(event.event.as_deref(), &event.data, out);
}

/// Serialize an [`SseEvent`] back into wire bytes, including the
/// trailing blank line that terminates the block.
#[must_use]
pub fn serialize_sse(event: &SseEvent) -> String {
    let mut out = Vec::with_capacity(128);
    serialize_sse_into(event, &mut out);
    String::from_utf8(out).expect("serialized SSE frame is valid UTF-8")
}

redacted_debug!(SseEvent, RawSseFrame, WireSseFrame, SseDecoder);
