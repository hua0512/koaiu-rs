#![deny(unsafe_code)]

//! Convert requests, JSON replies and streamed events between Chat
//! Completions, Responses, Messages and GenerateContent.
//!
//! Declare the direction once. Keep the reply handler with the request that
//! created it. This preserves tool names, argument wrappers and call IDs.
//! To prepare another attempt, start from the original request again.
//!
//! ```
//! use bytes::Bytes;
//! use koaiu_dialect::{Dialect, DialectError, DialectPair};
//!
//! let pair = DialectPair {
//!     client: Dialect::OpenAiResponses,
//!     upstream: Dialect::AnthropicMessages,
//! };
//! let request = Bytes::from_static(br#"{"model":"m","input":"hello"}"#);
//! let (outbound, reply) = pair.request(&request).unwrap().into_parts();
//! let messages: serde_json::Value = serde_json::from_slice(&outbound).unwrap();
//! assert_eq!(messages["messages"][0]["role"], "user");
//!
//! let response = Bytes::from_static(br#"{
//!     "id":"msg_1", "type":"message", "role":"assistant", "model":"m",
//!     "content":[{"type":"text","text":"hello"}], "stop_reason":"end_turn",
//!     "usage":{"input_tokens":2,"output_tokens":1}
//! }"#);
//! let converted = reply.json(response).unwrap();
//! let result: serde_json::Value = serde_json::from_slice(&converted).unwrap();
//! assert_eq!(result["output"][0]["content"][0]["text"], "hello");
//!
//! let invalid = Bytes::from_static(br#"{"model":"m","input":"hello","stream":[]}"#);
//! let error = pair.request(&invalid).unwrap_err();
//! assert!(matches!(error, DialectError::InvalidJson(_)));
//! let diagnostic = error.diagnostic(pair.client, pair.upstream);
//! assert_eq!(diagnostic.code, koaiu_dialect::diagnostics::ConversionCode::InvalidRequest);
//! ```
//!
//! A whole reply that failed, broke off or cannot be converted is a
//! [`ReplyError`]. [`Failure`] turns it, a refused request or a decision of
//! your own into a status and a body in the client's error format.
//!
//! For request-only use, take [`RequestTranslation::into_body`]. To edit the
//! result as a JSON value, use [`DialectPair::request_value`].
//! Use [`ResponseTranslator::chunks`] for incremental server-sent events.
//! With the `async-stream` feature, `reply.stream(source)` accepts an owned
//! or borrowed byte stream. Poll with Tokio time enabled for bounded failure
//! recovery. Dropping the stream stops reads. Deliver any prefix before the
//! error and avoid replay after output has reached a consumer. An output
//! without an error is not proof of success, so read the outcome at the end.
//!
//! Native conversions share the original [`bytes::Bytes`] when unchanged.
//! Reasoning replay, Responses metadata repair and optional Chat normalization
//! can rewrite a native body. Converting between formats can discard optional
//! fields and orphaned tool results, and gives each call that has no ID of its
//! own the next free `call_N`. [`RequestTranslation::omissions`] lists the
//! request controls that were not carried, and counts the calls, results and
//! content of the history that were not. [`RequestTranslation::repairs`] counts
//! calls and results that were kept in another way. Strict defaults reject
//! unrepresentable tool schemas and opaque replay material. See
//! [`RequestOptions`] and [`ResponseOptions`] for explicit opt-ins.
//! [`decisions`] handles structured Decisions separately.
//!
//! Two parts work on native replies without a conversion. [`usage`] reads
//! token counts, and
//! [`ResponsesHistory`](dialects::responses::ResponsesHistory) continues a
//! Responses conversation that the upstream did not store.
//!
//! Input, output, replay material and signatures can be sensitive. The
//! translation errors and their diagnostics omit payloads. Treat the
//! original transport error as sensitive even if its wrapper is safe to log.

// These types contain wire payloads, headers or opaque replay material.
// Formatting them must stay safe as fields are added to their definitions.
macro_rules! redacted_debug {
    ($($kind:ty),+ $(,)?) => {$(
        impl std::fmt::Debug for $kind {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($kind)).finish_non_exhaustive()
            }
        }
    )+};
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

pub mod decisions;
pub mod diagnostics;
pub mod dialects;
mod error;
mod ir;
pub mod reasoning;
pub mod sse;
pub mod terminal;
pub mod tools;
pub mod translate;
pub mod usage;
pub mod web_search;

pub use error::{DialectError, Result};
pub use koaiu_protocol::Dialect;
pub use terminal::{Failure, FailureKind};
pub use translate::{
    CollectLimits, DialectPair, ModelFacts, ReplyError, RequestOptions, RequestTranslation,
    ResponseOptions, ResponseTranslator, SourceOutcome,
};

struct CountingWriter(usize);

impl std::io::Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Computes the compact JSON serialized byte length of `value` without
/// allocating an intermediate byte buffer. Serializer errors are redacted.
/// The serializer runs once, so use deterministic inputs for size limits.
pub fn json_serialized_len<T: serde::Serialize + ?Sized>(value: &T) -> Result<usize> {
    let mut writer = CountingWriter(0);
    serde_json::to_writer(&mut writer, value).map_err(|_| DialectError::Serialize)?;
    Ok(writer.0)
}
