//! Protocol-neutral events and stream codec dispatch.

use serde::Deserialize;
use serde_json::Value;

use crate::{
    Dialect, Result,
    dialects::{
        anthropic::stream::{AnthropicStreamIn, AnthropicStreamOut},
        chat::stream::{ChatStreamIn, ChatStreamOut},
        gemini::stream::{GeminiStreamIn, GeminiStreamOut},
        responses::stream::{ResponsesStreamIn, ResponsesStreamOut},
    },
    ir::{
        IrAnnotation, IrCallSignature, IrReasoningReplay, IrStopReason, IrUsage, IrWebSearchHit,
        reply::ReplyFold,
    },
    sse::{SseEvent, serialize_sse_into},
};

/// Outbound SSE frame produced by a target dialect stream encoder.
#[derive(Clone, Debug)]
pub(crate) enum OutboundSseFrame {
    Event(SseEvent),
    Comment(String),
    Done,
}

impl OutboundSseFrame {
    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        match self {
            Self::Event(event) => serialize_sse_into(event, out),
            Self::Comment(comment) => {
                out.extend_from_slice(b": ");
                out.extend_from_slice(comment.as_bytes());
                out.extend_from_slice(b"\n\n");
            }
            Self::Done => out.extend_from_slice(b"data: [DONE]\n\n"),
        }
    }
}

/// Protocol-neutral streaming events carried between [`InboundStream`] and
/// [`OutboundStream`].
#[derive(Clone, Debug)]
pub(crate) enum IrStreamEvent {
    Start {
        id: String,
        model: String,
        created_at: Option<u64>,
        service_tier: Option<String>,
    },
    TextStart {
        slot: usize,
    },
    TextDelta {
        slot: usize,
        text: String,
        logprobs: Option<Vec<Value>>,
    },
    TextAnnotation {
        slot: usize,
        content_index: usize,
        annotation: IrAnnotation,
        /// When `true`, `ResponsesStreamOut` emits a live
        /// `response.output_text.annotation.added` frame in addition to
        /// retaining the annotation on the completed text part.
        live_event: bool,
    },
    TextDone {
        slot: usize,
        final_text: Option<String>,
        close_item: bool,
        /// The provider says that this text breaks off.
        is_unfinished: bool,
    },
    RefusalDelta {
        slot: usize,
        text: String,
    },
    ReasoningStart {
        slot: usize,
        replay: Option<IrReasoningReplay>,
    },
    ReasoningDelta {
        slot: usize,
        text: String,
    },
    ReasoningReplay {
        slot: usize,
        replay: IrReasoningReplay,
    },
    ReasoningDone {
        slot: usize,
        final_text: Option<String>,
        replay: Option<IrReasoningReplay>,
        close_item: bool,
    },
    ToolCallStart {
        slot: usize,
        call_id: String,
        name: String,
        thought_signature: Option<IrCallSignature>,
    },
    ToolCallArgsDelta {
        slot: usize,
        delta: String,
    },
    ToolCallDone {
        slot: usize,
        final_arguments: Option<String>,
        close_item: bool,
    },
    /// A truncated call must never be finalized with guessed arguments. Each
    /// call that started gets this or `ToolCallDone` before `Finish`.
    ToolCallIncomplete {
        slot: usize,
    },
    WebSearch {
        slot: usize,
        id: Option<String>,
        query: Option<String>,
        hits: Vec<IrWebSearchHit>,
        failed: bool,
        rendered_text: Option<String>,
    },
    Ping,
    ServiceTier(String),
    Usage(IrUsage),
    Finish {
        reason: IrStopReason,
    },
    Failed {
        source: Dialect,
        code: Option<String>,
        error_type: Option<String>,
        message: String,
        statusless_request_error: bool,
        raw_error: Option<Value>,
    },
}

/// Side-effect facts returned by [`InboundStream::try_push_raw_delta`] so
/// `SseChunkTranslator` updates normalizer and completion trackers without a
/// DOM pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FastDeltaFacts {
    None,
    ResponsesTextDelta {
        non_whitespace: bool,
    },
    ResponsesToolArgsDelta {
        output_index: Option<u64>,
    },
    GeminiTextDelta {
        saw_visible: bool,
        saw_thought: bool,
    },
}

/// Zero-allocation presence marker for fast-path serde structs. Distinguishes
/// an omitted JSON key (`Absent`) from any present value including `null`.
#[derive(Debug, Default)]
pub(crate) enum Presence {
    #[default]
    Absent,
    Present,
}

impl Presence {
    #[must_use]
    pub(crate) fn is_absent(&self) -> bool {
        matches!(self, Self::Absent)
    }
}

impl<'de> Deserialize<'de> for Presence {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        serde::de::IgnoredAny::deserialize(deserializer)?;
        Ok(Self::Present)
    }
}

#[derive(Default)]
pub(crate) struct NonNullU64(pub(crate) Option<u64>);

impl<'de> Deserialize<'de> for NonNullU64 {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        u64::deserialize(deserializer).map(|n| Self(Some(n)))
    }
}

#[derive(Default)]
pub(crate) struct EmptySeqOrNull;

impl<'de> Deserialize<'de> for EmptySeqOrNull {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = EmptySeqOrNull;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("null or empty array")
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(EmptySeqOrNull)
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::custom("non-empty array"));
                }
                Ok(EmptySeqOrNull)
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

pub(crate) struct SingleItem<T>(pub(crate) T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for SingleItem<T> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for Visitor<T> {
            type Value = SingleItem<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("single-element array")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let item = seq
                    .next_element::<T>()?
                    .ok_or_else(|| serde::de::Error::custom("empty array"))?;
                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::custom("multiple elements"));
                }
                Ok(SingleItem(item))
            }
        }

        deserializer.deserialize_seq(Visitor(std::marker::PhantomData))
    }
}

/// Source-dialect streaming decoder producing [`IrStreamEvent`]s.
#[derive(Debug)]
pub(crate) enum InboundStream {
    Responses(ResponsesStreamIn),
    Anthropic(AnthropicStreamIn),
    Chat(ChatStreamIn),
    Gemini(GeminiStreamIn),
}

impl InboundStream {
    pub(crate) fn push(&mut self, event: &SseEvent) -> Result<Vec<IrStreamEvent>> {
        match self {
            Self::Responses(stream) => stream.push(event),
            Self::Anthropic(stream) => stream.push(event),
            Self::Chat(stream) => stream.push(event),
            Self::Gemini(stream) => stream.push(event),
        }
    }

    pub(crate) fn try_push_raw_delta(
        &mut self,
        event_name: Option<&str>,
        json: &str,
        outbound: &mut OutboundStream,
        out: &mut Vec<u8>,
    ) -> Result<Option<FastDeltaFacts>> {
        match self {
            Self::Responses(stream) => stream.try_push_raw_delta(event_name, json, outbound, out),
            Self::Anthropic(stream) => stream.try_push_raw_delta(event_name, json, outbound, out),
            Self::Chat(stream) => stream.try_push_raw_delta(event_name, json, outbound, out),
            Self::Gemini(stream) => stream.try_push_raw_delta(event_name, json, outbound, out),
        }
    }

    pub(crate) fn mark_source_done(&mut self) {
        if let Self::Chat(stream) = self {
            stream.mark_source_done();
        }
    }

    pub(crate) fn finish(&mut self) -> Result<Vec<IrStreamEvent>> {
        match self {
            Self::Responses(stream) => Ok(stream.finish()),
            Self::Anthropic(stream) => Ok(stream.finish()),
            Self::Chat(stream) => stream.finish(),
            Self::Gemini(stream) => stream.finish(),
        }
    }
}

/// Target-dialect streaming encoder consuming [`IrStreamEvent`]s.
#[derive(Debug)]
pub(crate) enum OutboundStream {
    Responses(ResponsesStreamOut),
    Anthropic(AnthropicStreamOut),
    Chat(ChatStreamOut),
    Gemini(GeminiStreamOut),
    /// Collects a whole reply and writes nothing.
    Reply(ReplyFold),
}

impl OutboundStream {
    pub(crate) fn push_into(&mut self, event: IrStreamEvent, out: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Responses(stream) => stream.push_into(event, out),
            Self::Anthropic(stream) => stream.push_into(event, out),
            Self::Chat(stream) => stream.push_into(event, out),
            Self::Gemini(stream) => stream.push_into(event, out),
            Self::Reply(fold) => fold.push(event),
        }
    }

    /// The local stop sequence that ended the visible text. Only a Messages
    /// reply can name it.
    pub(crate) fn set_stop_sequence(&mut self, stop: String) {
        match self {
            Self::Anthropic(stream) => stream.matched_stop = Some(stop),
            Self::Reply(fold) => fold.set_stop_sequence(stop),
            Self::Responses(_) | Self::Chat(_) | Self::Gemini(_) => {}
        }
    }
}
