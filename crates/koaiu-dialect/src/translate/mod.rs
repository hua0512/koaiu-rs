//! Request and response conversion for Chat Completions, Responses,
//! Messages and GenerateContent. Start with [`DialectPair::request`].

#[cfg(feature = "async-stream")]
mod async_stream;
mod collect;
mod native_merge;
mod native_split;
mod stop;
mod stream_pipeline;

use std::{fmt, sync::Arc};

use bytes::Bytes;
#[cfg(feature = "async-stream")]
use futures_core::Stream;
use serde_json::Value;

use crate::{
    Dialect,
    diagnostics::{ConversionCode, ConversionDiagnostic, Omission, Repair},
    dialects,
    error::{DialectError, Result},
    ir::{IrOutputItem, IrResponse, ReturnContext, controls::CarriesControl, validate},
    terminal::{self, Failure},
};

pub use crate::dialects::responses::normalizer::{
    InstructionsEcho, ResponsesMetadataNormalizer, ResponsesTerminalOutputNormalizer,
};
pub use crate::ir::{RequestOptions, facts::ModelFacts};
#[cfg(feature = "async-stream")]
pub use async_stream::{DialectStreamError, JsonStreamError, ReplyStream};
use native_split::SseOutput;

pub use collect::{CollectLimits, ReplyCollector, ReplyError, ReplyLimit};
pub use stream_pipeline::{
    ChunkOutput, ConversionOutcome, SourceOutcome, SseChunkTranslator, StreamOutcome,
};

/// Upper bound on a single in-progress SSE event held in the translator
/// buffer. Mirrors [`crate::sse::SseDecoder`] so an unterminated frame
/// fails closed instead of growing without bound.
pub const MAX_SSE_EVENT_BYTES: usize = 8 * 1024 * 1024;

type GeminiSignatureRecorderFn = dyn Fn(&str, &str) + Send + Sync;

/// Callback invoked when outbound Chat translation shortens a Gemini thought
/// signature into a `__tsk16__<key>` reference. The callback receives the
/// key and the full signature. Keep both confidential and scope stored
/// signatures to their issuer. Avoid blocking while handling a stream.
#[derive(Clone)]
pub struct GeminiSignatureRecorder(Arc<GeminiSignatureRecorderFn>);

impl GeminiSignatureRecorder {
    /// Register a callback that may be invoked from any thread.
    #[must_use]
    pub fn new(recorder: impl Fn(&str, &str) + Send + Sync + 'static) -> Self {
        Self(Arc::new(recorder))
    }

    pub(crate) fn record(&self, key: &str, signature: &str) {
        (self.0)(key, signature);
    }
}

impl fmt::Debug for GeminiSignatureRecorder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GeminiSignatureRecorder(..)")
    }
}

impl PartialEq for GeminiSignatureRecorder {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for GeminiSignatureRecorder {}

/// Optional response transformations. These cannot change the direction or
/// tool identities established when preparing the request.
#[derive(Clone, Default, Eq, PartialEq)]
pub struct ResponseOptions {
    omit_unrepresentable_replay: bool,
    pub(crate) response_created_at: Option<u64>,
    pub(crate) instructions_echo: InstructionsEcho,
    pub(crate) openai_response_model: Option<String>,
    pub(crate) chat_normalization: ChatResponseNormalization,
    pub(crate) reconstruct_responses_terminal_output: bool,
    pub(crate) chat_include_usage: Option<bool>,
    pub(crate) gemini_signature_recorder: Option<GeminiSignatureRecorder>,
}

impl ResponseOptions {
    /// Allow an otherwise unrepresentable response signature or replay
    /// value to be omitted. This applies to native signatures sent to
    /// Chat, redacted thinking, encrypted tool arguments, foreign replay
    /// sent to Gemini and Gemini text signatures
    /// with no available Messages thinking block. It does not relax
    /// validation of request history.
    #[must_use]
    pub fn omit_unrepresentable_replay(mut self) -> Self {
        self.omit_unrepresentable_replay = true;
        self
    }

    /// Supply request-start Unix seconds for synthesized timestamps. A
    /// timestamp from the response takes precedence, including Unix zero.
    #[must_use]
    pub fn with_created_at(mut self, unix_seconds: u64) -> Self {
        self.response_created_at = Some(unix_seconds);
        self
    }

    /// Restore the original instructions on native Responses output.
    #[must_use]
    pub fn with_instructions_echo(mut self, instructions: InstructionsEcho) -> Self {
        self.instructions_echo = instructions;
        self
    }

    /// Override the model echoed when projecting Chat output to Responses.
    #[must_use]
    pub fn with_response_model(mut self, model: impl Into<String>) -> Self {
        self.openai_response_model = Some(model.into());
        self
    }

    /// Normalize a provider's Chat reasoning fields before conversion.
    #[must_use]
    pub fn with_chat_normalization(mut self, mode: ChatResponseNormalization) -> Self {
        self.chat_normalization = mode;
        self
    }

    /// Repair a deficient Responses terminal output using prior completed
    /// items. Retains the relevant items until the terminal event arrives.
    #[must_use]
    pub fn reconstruct_responses_terminal_output(mut self) -> Self {
        self.reconstruct_responses_terminal_output = true;
        self
    }

    /// Include or suppress a trailing usage-only Chat chunk. By default
    /// native streams retain theirs and translated streams include usage.
    #[must_use]
    pub fn with_chat_usage(mut self, include: bool) -> Self {
        self.chat_include_usage = Some(include);
        self
    }

    /// Use compact Chat references for Gemini signatures. Without a recorder
    /// the complete signatures are carried inline.
    #[must_use]
    pub fn with_gemini_signature_recorder(mut self, recorder: GeminiSignatureRecorder) -> Self {
        self.gemini_signature_recorder = Some(recorder);
        self
    }
}

/// Interpretation of nonstandard reasoning fields on Chat responses.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ChatResponseNormalization {
    /// Preserve the source fields.
    #[default]
    None,
    /// Map `reasoning` and `thinking` to `reasoning_content`.
    ReasoningAliases,
    /// Also separate structured thinking parts from mixed content.
    MistralContent,
}

impl ChatResponseNormalization {
    pub(crate) fn applies(self, dialect: Dialect) -> bool {
        self != Self::None && dialect == Dialect::OpenAiChatCompletions
    }
}

/// The sending direction for one or more independent requests.
///
/// Declare both endpoints once. Each request produces a separate
/// [`ResponseTranslator`] for replies from `upstream` to `client`.
/// Non-text protocols support only unchanged, same-protocol passthrough.
/// For structured Decisions use [`crate::decisions`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DialectPair {
    /// Protocol of the original request and final reply.
    pub client: Dialect,
    /// Protocol of the destination request and its response.
    pub upstream: Dialect,
}

impl DialectPair {
    /// Prepare a request with strict defaults. Does not borrow the body
    /// after returning. Unmodified native bytes share their original buffer.
    ///
    /// Takes `&Bytes`, an owned `Value`, or a request whose history was
    /// checked with [`RequestReplay`](crate::reasoning::RequestReplay).
    ///
    /// On an error nothing can be sent. Answer the client with
    /// [`Failure::from_request_error`].
    pub fn request<'a>(self, body: impl Into<RequestInput<'a>>) -> Result<RequestTranslation> {
        self.request_with_options(body, &RequestOptions::default())
    }

    /// Prepare a wire body and bind the reply to its exact conversion.
    /// Retry by preparing the original request again. Takes the same input
    /// as [`Self::request`].
    pub fn request_with_options<'a>(
        self,
        body: impl Into<RequestInput<'a>>,
        options: &RequestOptions,
    ) -> Result<RequestTranslation> {
        self.prepare(body.into(), options)
    }

    /// Translate into an editable JSON value, retaining unmodified wire
    /// bytes where possible. Takes the same input as
    /// [`Self::request_with_options`]. Duplicate fields or numeric spellings
    /// lost before this call cannot be recovered.
    pub fn request_value<'a>(
        self,
        input: impl Into<RequestInput<'a>>,
        options: &RequestOptions,
    ) -> Result<RequestTranslation<TranslatedRequestBody>> {
        self.prepare(input.into(), options)
    }

    fn prepare<B: RequestOutput>(
        self,
        body: RequestInput<'_>,
        options: &RequestOptions,
    ) -> Result<RequestTranslation<B>> {
        let from = self.client;
        let to = self.upstream;
        let native_passthrough = from == to
            && matches!(
                from,
                Dialect::OpenAiDecisions
                    | Dialect::SystemOne
                    | Dialect::SeedanceTasks
                    | Dialect::AudioSpeech
                    | Dialect::AudioTranscription
                    | Dialect::AudioRealtime
                    | Dialect::WebSearch
            );
        if !(native_passthrough || is_text_dialect(from) && is_text_dialect(to)) {
            return Err(DialectError::UnsupportedPair { from, to });
        }
        let body = body.restore_reasoning(from, options.reasoning_text_limit)?;
        let mut reply = ResponseTranslator {
            pair: self,
            options: ResponseOptions::default(),
            return_context: ReturnContext::new(options.reasoning_text_limit),
        };
        let (body, facts) = if from == to {
            (B::native(body)?, None)
        } else {
            let (body, facts) =
                translate_request(from, to, body, options, &mut reply.return_context)?;
            (body, Some(facts))
        };
        Ok(RequestTranslation { body, reply, facts })
    }
}

/// The protocols that take part in conversion. Others only pass through.
fn is_text_dialect(dialect: Dialect) -> bool {
    matches!(
        dialect,
        Dialect::AnthropicMessages
            | Dialect::OpenAiResponses
            | Dialect::OpenAiChatCompletions
            | Dialect::GeminiGenerateContent
    )
}

/// A prepared body and its single-use reply. Use [`Self::into_parts`] for a
/// round trip, or [`Self::into_body`] to discard the return path.
#[must_use]
pub struct RequestTranslation<B = Bytes> {
    body: B,
    reply: ResponseTranslator,
    facts: Option<RequestFacts>,
}

/// Known only when conversion decoded the request.
struct RequestFacts {
    model: String,
    stream: Option<bool>,
    omissions: Vec<Omission>,
    repairs: Vec<Repair>,
}

impl<B> RequestTranslation<B> {
    /// Inspect the translated body without taking the response handler.
    #[must_use]
    pub fn body(&self) -> &B {
        &self.body
    }

    /// The model sent upstream, after applying any override. GenerateContent
    /// carries it in the URL, so take it from here for that upstream.
    ///
    /// Always known for a request that changed its format. Returns `None` for
    /// a same-format body, which passes through without being inspected and
    /// ignores the override.
    #[must_use]
    pub fn model(&self) -> Option<&str> {
        self.facts.as_ref().map(|facts| facts.model.as_str())
    }

    /// Whether the converted request asks for a stream. An absent `stream`
    /// field means `false`. GenerateContent selects the mode in the URL.
    ///
    /// Returns `None` for a body that passed through uninspected, and for a
    /// GenerateContent client unless [`RequestOptions::with_streaming`] was set.
    #[must_use]
    pub fn is_streaming(&self) -> Option<bool> {
        self.facts.as_ref().and_then(|facts| facts.stream)
    }

    /// Request controls the upstream format or model did not accept, and
    /// calls, results and content of the history that could not be carried.
    ///
    /// `Some` with an empty slice means everything in the scope of
    /// [`Omission`] was carried. `None` means the body passed through
    /// uninspected, so nothing is known about it.
    ///
    /// ```
    /// use bytes::Bytes;
    /// use koaiu_dialect::{Dialect, DialectPair, diagnostics::Omission};
    ///
    /// let pair = DialectPair {
    ///     client: Dialect::OpenAiChatCompletions,
    ///     upstream: Dialect::AnthropicMessages,
    /// };
    /// let body = Bytes::from_static(
    ///     br#"{"model":"m","seed":7,"messages":[{"role":"user","content":"hi"}]}"#,
    /// );
    /// let sent = pair.request(&body).unwrap();
    /// assert_eq!(sent.model(), Some("m"));
    /// assert_eq!(sent.is_streaming(), Some(false));
    /// assert_eq!(sent.omissions(), Some(&[Omission::Control("/seed")][..]));
    /// ```
    #[must_use]
    pub fn omissions(&self) -> Option<&[Omission]> {
        self.facts.as_ref().map(|facts| facts.omissions.as_slice())
    }

    /// Changes that kept calls and results of a broken tool history.
    ///
    /// `Some` with an empty slice means that no [`Repair`] was made. `None`
    /// means the body passed through uninspected, as for [`Self::omissions`].
    ///
    /// ```
    /// use koaiu_dialect::{Dialect, DialectPair, diagnostics::{Omission, Repair}};
    /// use serde_json::json;
    ///
    /// let pair = DialectPair {
    ///     client: Dialect::OpenAiResponses,
    ///     upstream: Dialect::AnthropicMessages,
    /// };
    /// let sent = pair.request(json!({"model":"m","input":[
    ///     {"type":"function_call","call_id":"c1","name":"clock","arguments":"{}"},
    ///     {"role":"user","content":"Hurry up."},
    ///     {"type":"function_call_output","call_id":"c1","output":"noon"},
    ///     {"type":"function_call_output","call_id":"c2","output":"rain"}]}))?;
    /// assert_eq!(sent.repairs(), Some(&[Repair::MovedResults(1)][..]));
    /// assert_eq!(sent.omissions(), Some(&[Omission::UnmatchedResults(1)][..]));
    /// # Ok::<(), koaiu_dialect::DialectError>(())
    /// ```
    #[must_use]
    pub fn repairs(&self) -> Option<&[Repair]> {
        self.facts.as_ref().map(|facts| facts.repairs.as_slice())
    }

    /// Transfer the body and its paired reply to the caller.
    pub fn into_parts(self) -> (B, ResponseTranslator) {
        (self.body, self.reply)
    }

    /// Take only the body. Tool restoration state is discarded.
    #[must_use]
    pub fn into_body(self) -> B {
        self.body
    }
}

impl<B> fmt::Debug for RequestTranslation<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestTranslation").finish_non_exhaustive()
    }
}

/// Output from [`DialectPair::request_value`].
pub enum TranslatedRequestBody {
    /// Original bytes with order, unknown fields and numeric spelling intact.
    Wire(Bytes),
    /// An owned, editable request. No intermediate wire serialization.
    Parsed(Value),
}

trait JsonOutput: Sized {
    fn encode(value: impl serde::Serialize) -> Result<Self>;
    fn value(value: Value) -> Result<Self> {
        Self::encode(value)
    }
}

impl JsonOutput for Bytes {
    fn encode(value: impl serde::Serialize) -> Result<Self> {
        serde_json::to_vec(&value)
            .map(Bytes::from)
            .map_err(|_| DialectError::Serialize)
    }
}

impl JsonOutput for Value {
    fn encode(value: impl serde::Serialize) -> Result<Self> {
        serde_json::to_value(value).map_err(|_| DialectError::Serialize)
    }
    fn value(value: Value) -> Result<Self> {
        Ok(value)
    }
}

impl JsonOutput for TranslatedRequestBody {
    fn encode(value: impl serde::Serialize) -> Result<Self> {
        Value::encode(value).map(Self::Parsed)
    }
}

trait RequestOutput: JsonOutput {
    fn native(body: RequestInput<'_>) -> Result<Self>;
}

impl RequestOutput for Bytes {
    fn native(body: RequestInput<'_>) -> Result<Self> {
        match body {
            RequestInput::Wire(bytes) => Ok(bytes.clone()),
            RequestInput::Parsed(value) => Self::encode(value),
        }
    }
}

impl RequestOutput for TranslatedRequestBody {
    fn native(body: RequestInput<'_>) -> Result<Self> {
        Ok(match body {
            RequestInput::Wire(bytes) => Self::Wire(bytes.clone()),
            RequestInput::Parsed(value) => Self::Parsed(value),
        })
    }
}

fn translate_request<B: RequestOutput>(
    from: Dialect,
    to: Dialect,
    body: RequestInput<'_>,
    options: &RequestOptions,
    return_context: &mut ReturnContext,
) -> Result<(B, RequestFacts)> {
    let mut ir = match from {
        Dialect::AnthropicMessages => dialects::anthropic::codec::decode_request(body)?,
        Dialect::OpenAiResponses => dialects::responses::codec::decode_request(body, options)?,
        Dialect::OpenAiChatCompletions => dialects::chat::codec::decode_request(body, to, options)?,
        Dialect::GeminiGenerateContent => dialects::gemini::codec::decode_request(body)?,
        _ => return Err(DialectError::UnsupportedPair { from, to }),
    };
    let unresolved =
        |path| ConversionDiagnostic::rejected(from, to, path, ConversionCode::UnresolvedHistory);
    let mut history = std::mem::take(&mut ir.tool_history);
    return_context.record_call_ids(&ir.items);
    let new_ids = history.link(&mut ir.items, to).map_err(unresolved)?;
    return_context.add_call_ids(new_ids);
    if let Some(model) = options
        .model_override
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
    {
        model.clone_into(&mut ir.model);
    }
    if ir.model.trim().is_empty() {
        return Err(ConversionDiagnostic::rejected(
            from,
            to,
            "/model",
            ConversionCode::InvalidRequest,
        )
        .into());
    }
    if let Some(stream) = options.stream_override {
        ir.stream = Some(stream);
    }
    let mut facts = RequestFacts {
        model: ir.model.clone(),
        // A GenerateContent body never states the mode, so absence is unknown.
        stream: ir
            .stream
            .or((from != Dialect::GeminiGenerateContent).then_some(false)),
        omissions: Vec::new(),
        repairs: Vec::new(),
    };
    let mut requested = std::mem::take(&mut ir.requested);
    if options.model_facts.reasoning == Some(false) {
        ir.thinking = None;
        requested.reasoning_is_off();
    }
    validate::validate_request(&ir, to, options)?;
    if options.strips_foreign_replay() {
        validate::strip_foreign_reasoning(&mut ir, to);
    }
    history
        .settle(&mut ir.items, to, options)
        .map_err(unresolved)?;
    validate::adapt_controls(&mut ir, to, &options.model_facts, return_context);
    let mut finish = |out: &dyn CarriesControl| facts.omissions = requested.omitted_from(out);
    let body = match to {
        Dialect::OpenAiResponses => {
            let out = dialects::responses::codec::encode_request(ir, options, &mut history)?;
            finish(&out);
            B::encode(out)
        }
        Dialect::AnthropicMessages => {
            let out = dialects::anthropic::codec::encode_request(
                ir,
                options,
                return_context,
                &mut history,
            )?;
            finish(&out);
            B::encode(out)
        }
        Dialect::OpenAiChatCompletions => {
            let out = dialects::chat::codec::encode_request(ir, return_context, &mut history)?;
            finish(&out);
            B::encode(out)
        }
        Dialect::GeminiGenerateContent => {
            let out =
                dialects::gemini::codec::encode_request(ir, options, return_context, &mut history)?;
            finish(&out);
            B::encode(out)
        }
        _ => Err(DialectError::UnsupportedPair { from, to }),
    }?;
    facts.omissions.extend(history.omissions());
    facts.repairs.extend(history.repairs());
    Ok((body, facts))
}

/// Preserve the original wire (including duplicate-field diagnostics) unless
/// the caller already had to edit the JSON object before decoding it.
pub enum RequestInput<'a> {
    /// Preserve duplicate-field diagnostics and native bytes.
    Wire(&'a Bytes),
    /// Take ownership of a previously edited JSON value.
    Parsed(Value),
}

impl<'a> From<&'a Bytes> for RequestInput<'a> {
    fn from(body: &'a Bytes) -> Self {
        Self::Wire(body)
    }
}

impl From<Value> for RequestInput<'_> {
    fn from(body: Value) -> Self {
        Self::Parsed(body)
    }
}

impl RequestInput<'_> {
    pub(crate) fn decode<T: serde::de::DeserializeOwned>(self) -> serde_json::Result<T> {
        match self {
            Self::Wire(bytes) => serde_json::from_slice(bytes),
            Self::Parsed(value) => serde_json::from_value(value),
        }
    }

    fn restore_reasoning(mut self, dialect: Dialect, text_limit: usize) -> Result<Self> {
        if matches!(
            dialect,
            Dialect::OpenAiResponses | Dialect::AnthropicMessages
        ) {
            match &mut self {
                Self::Parsed(value) => {
                    crate::reasoning::restore_request(value, dialect, text_limit)?;
                }
                Self::Wire(bytes)
                    if memchr::memmem::find(bytes, crate::reasoning::REPLAY_PREFIX.as_bytes())
                        .is_some() =>
                {
                    let mut value = serde_json::from_slice(bytes)
                        .map_err(|_| DialectError::InvalidJson("request"))?;
                    if crate::reasoning::restore_request(&mut value, dialect, text_limit)? {
                        return Ok(Self::Parsed(value));
                    }
                }
                _ => {}
            }
        }
        Ok(self)
    }
}

/// Parse a whole reply. The connection can close inside the JSON text.
fn read_whole(body: &[u8]) -> std::result::Result<Value, ReplyError> {
    serde_json::from_slice(body).map_err(|error| {
        if error.is_eof() {
            ReplyError::Truncated
        } else {
            DialectError::InvalidJson("whole reply").into()
        }
    })
}

/// A reply for exactly one prepared request. Each conversion consumes the
/// handler. The caller must route the matching transport response to it.
///
/// ```compile_fail,E0382
/// use bytes::Bytes;
/// use koaiu_dialect::{Dialect, DialectPair};
/// let pair = DialectPair {
///     client: Dialect::OpenAiResponses,
///     upstream: Dialect::AnthropicMessages,
/// };
/// let body = Bytes::from_static(br#"{"model":"m","input":"hello"}"#);
/// let (_, reply) = pair.request(&body).unwrap().into_parts();
/// let _ = reply.json(Bytes::new());
/// let _ = reply.json(Bytes::new());
/// ```
#[must_use]
pub struct ResponseTranslator {
    pair: DialectPair,
    pub(crate) options: ResponseOptions,
    pub(crate) return_context: ReturnContext,
}

/// Only check replay where it would be lost. Common text deltas need
/// no extra traversal, parsing or allocation.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ReplayProjection(Option<DialectPair>);

impl ReplayProjection {
    pub(crate) fn unrepresentable(self, path: impl Into<String>) -> Result<()> {
        if let Some(pair) = self.0 {
            return Err(ConversionDiagnostic::rejected(
                pair.upstream,
                pair.client,
                path,
                ConversionCode::UnresolvedHistory,
            )
            .into());
        }
        Ok(())
    }

    pub(crate) fn is_strict(self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn tool_signature(
        self,
        raw: Option<&Value>,
    ) -> Result<Option<crate::ir::IrCallSignature>> {
        let Some(value) = raw.filter(|v| crate::ir::value_nonempty(v)) else {
            return Ok(None);
        };
        if let Some(signature) = value
            .as_str()
            .and_then(|s| crate::reasoning::decode_gemini_signature(s).ok().flatten())
        {
            return Ok(Some(crate::ir::IrCallSignature::Gemini(signature)));
        }
        if value.as_str() != Some(crate::reasoning::SKIP_THOUGHT_SIGNATURE) {
            self.unrepresentable("/thought_signature")?;
        }
        Ok(None)
    }

    pub(crate) fn validate(self, replay: &crate::ir::IrReasoningReplay) -> Result<()> {
        use crate::ir::IrReasoningReplay;
        let Some(pair) = self.0 else { return Ok(()) };
        match (pair.client, replay) {
            (
                Dialect::GeminiGenerateContent | Dialect::OpenAiChatCompletions,
                IrReasoningReplay::AnthropicSignature(_),
            ) => self.unrepresentable("/content/signature"),
            (
                Dialect::GeminiGenerateContent | Dialect::OpenAiChatCompletions,
                IrReasoningReplay::ResponsesEncrypted(_),
            ) => self.unrepresentable("/output/encrypted_content"),
            (Dialect::GeminiGenerateContent, IrReasoningReplay::ChatDetails(value))
                if crate::ir::value_nonempty(value) =>
            {
                self.unrepresentable("/reasoning_details")
            }
            _ => Ok(()),
        }
    }
}

impl ResponseTranslator {
    pub(crate) fn replay_projection(&self) -> ReplayProjection {
        ReplayProjection((!self.options.omit_unrepresentable_replay).then_some(self.pair))
    }

    /// Set how this response will be projected without replacing the pair
    /// or the request's restoration state.
    pub fn with_options(mut self, options: ResponseOptions) -> Self {
        self.options = options;
        self
    }

    /// Stop sequences enforced on output, in request order. They do not
    /// stop generation. Treat this borrowed slice as request content.
    #[must_use]
    pub fn emulated_stop_sequences(&self) -> &[String] {
        self.return_context
            .local_stops
            .as_deref()
            .unwrap_or_default()
    }

    /// Convert the whole JSON body of a reply with a successful HTTP status.
    /// For any other status use [`Self::error`].
    ///
    /// A body that reports a failure, or does not say how the reply ended, is
    /// a [`ReplyError`] and never looks like an answer. A stop for a token
    /// limit or a content filter is a complete reply.
    ///
    /// Only Responses can mark a single call as unfinished. For any other
    /// client such a call is left out if its arguments look complete.
    ///
    /// A same-format body is not inspected. Its unmodified bytes are returned
    /// in their original allocation. Native Responses can require metadata
    /// repair and native Chat can request reasoning normalization.
    ///
    /// ```
    /// use bytes::Bytes;
    /// use koaiu_dialect::{Dialect, DialectPair, ReplyError};
    ///
    /// let pair = DialectPair {
    ///     client: Dialect::OpenAiChatCompletions,
    ///     upstream: Dialect::AnthropicMessages,
    /// };
    /// let body = Bytes::from_static(
    ///     br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    /// );
    /// let read = |reply: &'static str| {
    ///     let (_, handler) = pair.request(&body).unwrap().into_parts();
    ///     handler.json(Bytes::from_static(reply.as_bytes()))
    /// };
    /// // Some services report errors with a status of 200.
    /// let failed = r#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#;
    /// assert!(matches!(read(failed), Err(ReplyError::Failed { .. })));
    /// assert!(matches!(read(r#"{"id":"msg","type":"mess"#), Err(ReplyError::Truncated)));
    /// ```
    pub fn json(self, body: Bytes) -> std::result::Result<Bytes, ReplyError> {
        let from = self.pair.upstream;
        if from == self.pair.client {
            let is_repaired =
                from == Dialect::OpenAiResponses || self.options.chat_normalization.applies(from);
            if is_repaired && !body.is_empty() {
                let mut value = read_whole(&body)?;
                if self.repair_native(&mut value)? {
                    return Ok(Bytes::encode(value)?);
                }
            }
            return Ok(body);
        }
        let reply = self.decode_whole(read_whole(&body)?)?;
        Ok(self.encode_reply(reply)?)
    }

    /// Convert an already parsed reply by the rules of [`Self::json`]. Takes
    /// ownership without a serialize-and-parse round trip. Exact numeric
    /// spellings and duplicate fields cannot be recovered from a JSON value.
    pub fn json_value(self, mut body: Value) -> std::result::Result<Value, ReplyError> {
        if self.pair.client == self.pair.upstream {
            self.repair_native(&mut body)?;
            return Ok(body);
        }
        let reply = self.decode_whole(body)?;
        Ok(self.encode_reply(reply)?)
    }

    /// Convert the body of an unsuccessful HTTP reply to the client's error
    /// format. Use this instead of [`Self::json`] when the upstream status is
    /// not a success, because error bodies are not valid responses everywhere.
    ///
    /// Always produces a body. A same-format body is returned unchanged. For
    /// other pairs, an empty or unreadable body yields a generic message that
    /// names the status. The class follows `status` first, then the
    /// provider's own code. Messages are limited to 4 KiB and codes to 128
    /// bytes. Provider details, request IDs and headers such as `retry-after`
    /// are not converted. Send the client the status you consider correct.
    ///
    /// ```
    /// use bytes::Bytes;
    /// use koaiu_dialect::{Dialect, DialectPair};
    ///
    /// let pair = DialectPair {
    ///     client: Dialect::OpenAiChatCompletions,
    ///     upstream: Dialect::AnthropicMessages,
    /// };
    /// let body = Bytes::from_static(
    ///     br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    /// );
    /// let (_, reply) = pair.request(&body).unwrap().into_parts();
    /// let failed = Bytes::from_static(
    ///     br#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#,
    /// );
    /// let error: serde_json::Value =
    ///     serde_json::from_slice(&reply.error(429, failed)).unwrap();
    /// assert_eq!(error["error"]["type"], "rate_limit_error");
    /// assert_eq!(error["error"]["message"], "slow down");
    /// ```
    #[must_use]
    pub fn error(self, status: u16, body: Bytes) -> Bytes {
        let DialectPair { client, upstream } = self.pair;
        if client == upstream {
            return body;
        }
        Failure::from_http(upstream, status, &body).to_body(client)
    }

    fn repair_native(&self, value: &mut Value) -> Result<bool> {
        let from = self.pair.upstream;
        if from == Dialect::OpenAiResponses {
            let changed = self.options.reconstruct_responses_terminal_output
                && dialects::responses::terminal::normalize_responses_completion(value, false);
            let repaired = ResponsesMetadataNormalizer::new(self.options.response_created_at)
                .with_instructions_echo(self.options.instructions_echo.clone())
                .repair_response(value, true);
            return Ok(changed || repaired);
        }
        if self.options.chat_normalization.applies(from) {
            let changed = normalize_chat_response(value, self.options.chat_normalization);
            dialects::chat::codec::validate_buffered_details(
                value,
                self.return_context.reasoning_text_limit,
            )?;
            return Ok(changed);
        }
        Ok(false)
    }

    /// The type is single-use for callers. A collector needs one part to
    /// decode the reply and one to encode it.
    fn duplicate(&self) -> Self {
        Self {
            pair: self.pair,
            options: self.options.clone(),
            return_context: self.return_context.clone(),
        }
    }

    fn failed(&self, failure: Failure) -> ReplyError {
        let body = failure.to_body(self.pair.client);
        let failure = Box::new(failure);
        ReplyError::Failed { failure, body }
    }

    /// The error for a native event or reply that [`terminal::reports_failure`].
    /// A same-format value that already is an error body stays unchanged.
    fn reported(&self, name: Option<&str>, value: &Value) -> ReplyError {
        let DialectPair { client, upstream } = self.pair;
        let failure = Failure::reported(upstream, name, value);
        let value = match upstream {
            Dialect::GeminiGenerateContent => value.get("response").unwrap_or(value),
            _ => value,
        };
        if client == upstream
            && value.get("error").is_some_and(Value::is_object)
            && value.get("status").is_none()
        {
            let body = Bytes::from(value.to_string());
            let failure = Box::new(failure);
            return ReplyError::Failed { failure, body };
        }
        self.failed(failure)
    }

    /// Reject a whole reply that failed or does not say how it ended.
    fn check_complete(&self, value: &Value) -> std::result::Result<(), ReplyError> {
        let from = self.pair.upstream;
        if terminal::reports_failure(from, None, value) {
            return Err(self.reported(None, value));
        }
        let is_named = |value: &Value, key: &str| {
            let name = value.get(key).and_then(Value::as_str);
            name.is_some_and(|name| !name.is_empty())
        };
        let is_complete = match from {
            Dialect::OpenAiChatCompletions => value["choices"].as_array().is_some_and(|choices| {
                !choices.is_empty() && choices.iter().all(|c| is_named(c, "finish_reason"))
            }),
            Dialect::OpenAiResponses => {
                matches!(value["status"].as_str(), Some("completed" | "incomplete"))
            }
            Dialect::AnthropicMessages => is_named(value, "stop_reason"),
            Dialect::GeminiGenerateContent => dialects::gemini::response_has_terminal(value),
            from => {
                let to = self.pair.client;
                return Err(DialectError::UnsupportedPair { from, to }.into());
            }
        };
        if is_complete {
            Ok(())
        } else {
            Err(ReplyError::Truncated)
        }
    }

    /// Decode a whole reply of another format, unless it failed or was cut off.
    fn decode_whole(&self, body: Value) -> std::result::Result<IrResponse, ReplyError> {
        self.check_complete(&body)?;
        let reply = self.decode_reply(body)?;
        match &reply.error {
            Some(error) => Err(self.failed(Failure::decoded(self.pair.upstream, error))),
            None => Ok(reply),
        }
    }

    fn decode_reply(&self, mut body: Value) -> Result<IrResponse> {
        let from = self.pair.upstream;
        let to = self.pair.client;
        let mut ir = match from {
            Dialect::AnthropicMessages => {
                dialects::anthropic::codec::decode_response(body, to, self)?
            }
            Dialect::OpenAiResponses => {
                if self.options.reconstruct_responses_terminal_output {
                    let _ = dialects::responses::terminal::normalize_responses_completion(
                        &mut body, false,
                    );
                }
                dialects::responses::codec::decode_response(
                    body,
                    self.return_context.reasoning_text_limit,
                    self.replay_projection(),
                )?
            }
            Dialect::OpenAiChatCompletions => dialects::chat::codec::decode_response(body, self)?,
            Dialect::GeminiGenerateContent => {
                dialects::gemini::codec::decode_response(body, to, self)?
            }
            _ => return Err(DialectError::UnsupportedPair { from, to }),
        };
        let mut call_ids = self.return_context.reply_call_ids();
        for item in &mut ir.outputs {
            if let IrOutputItem::ToolCall(call) = item {
                call.call_id = call_ids.assign(std::mem::take(&mut call.call_id))?;
            }
        }
        if let Some(stops) = &self.return_context.local_stops {
            stop::StopFilter::new(Arc::clone(stops)).apply(&mut ir);
        }
        Ok(ir)
    }

    fn encode_reply<B: JsonOutput>(&self, mut ir: IrResponse) -> Result<B> {
        let DialectPair {
            client: to,
            upstream: from,
        } = self.pair;
        if to != Dialect::OpenAiResponses {
            ir.omit_misleading_calls();
        }
        match to {
            Dialect::OpenAiResponses => {
                B::value(dialects::responses::codec::encode_response(ir, from, self)?)
            }
            Dialect::AnthropicMessages => {
                B::encode(dialects::anthropic::codec::encode_response(ir)?)
            }
            Dialect::OpenAiChatCompletions => {
                B::value(dialects::chat::codec::encode_response(ir, self)?)
            }
            Dialect::GeminiGenerateContent => B::value(dialects::gemini::codec::encode_response(
                ir,
                self.replay_projection(),
            )?),
            _ => Err(DialectError::UnsupportedPair { from, to }),
        }
    }

    /// Collect an SSE reply into one JSON body for a client that did not ask
    /// for a stream. Works without a runtime. The caller reads the source and
    /// chooses the limits.
    pub fn collect(self, limits: CollectLimits) -> ReplyCollector {
        ReplyCollector::new(self, limits)
    }

    /// Write one complete JSON reply as SSE for a client that asked for a
    /// stream. Works without a runtime.
    ///
    /// The events carry the identities, tool order, stop reason and counts of
    /// the reply. Their boundaries are synthetic, because a whole reply does
    /// not record its timing. Fields that exist only in streams, such as
    /// sequence numbers, are new. A Messages stream has zero counts where its
    /// format requires a number that the reply does not have, so read usage
    /// for accounting from `body`.
    ///
    /// `max_bytes` limits the output. No part of it is delivered on an error.
    /// To convert JSON that arrives in chunks, use `json_stream`.
    ///
    /// ```
    /// use bytes::Bytes;
    /// use koaiu_dialect::{Dialect, DialectPair};
    ///
    /// let pair = DialectPair {
    ///     client: Dialect::OpenAiChatCompletions,
    ///     upstream: Dialect::AnthropicMessages,
    /// };
    /// let body = Bytes::from_static(
    ///     br#"{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
    /// );
    /// let (_, reply) = pair.request(&body).unwrap().into_parts();
    /// let whole = Bytes::from_static(
    ///     br#"{"id":"msg","type":"message","role":"assistant","model":"m",
    ///     "content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn",
    ///     "stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}"#,
    /// );
    /// let events = reply.sse_from_json(&whole, 1 << 20).unwrap();
    /// assert!(events.starts_with(b"data: {"));
    /// assert!(events.ends_with(b"data: [DONE]\n\n"));
    /// ```
    pub fn sse_from_json(
        self,
        body: &[u8],
        max_bytes: usize,
    ) -> std::result::Result<Bytes, ReplyError> {
        let DialectPair { client, upstream } = self.pair;
        let mut value = read_whole(body)?;
        let mut out = SseOutput::new(max_bytes);
        if client == upstream {
            let include_usage = self.options.chat_include_usage;
            self.repair_native(&mut value)?;
            self.check_complete(&value)?;
            native_split::split(client, value, include_usage, &mut out)?;
            return Ok(out.bytes.into());
        }
        let mut whole = self.decode_whole(value)?;
        let mut outbound =
            stream_pipeline::client_stream(&self).ok_or(DialectError::UnsupportedPair {
                from: upstream,
                to: client,
            })?;
        if let Some(stop) = whole.stop_sequence.take() {
            outbound.set_stop_sequence(stop);
        }
        if client != Dialect::OpenAiResponses {
            whole.omit_misleading_calls();
        }
        let projection = self.replay_projection();
        for event in whole.into_events() {
            stream_pipeline::project_ir(
                vec![event],
                None,
                projection,
                &mut None,
                &mut outbound,
                &mut out.bytes,
            )?;
            out.check()?;
        }
        Ok(out.bytes.into())
    }

    /// Process SSE bytes synchronously without a runtime or timer.
    pub fn chunks(self) -> SseChunkTranslator {
        SseChunkTranslator::new(self)
    }

    /// Convert SSE as the consumer polls. The stream owns its state and
    /// stops reading immediately on drop. A failed conversion can read up to
    /// 8 MiB for 5 seconds to determine whether the source completed. No
    /// bytes are delivered after an error. Read [`ReplyStream::outcome`] at
    /// the end.
    ///
    /// # Panics
    /// Poll inside a Tokio runtime with time enabled. Failure recovery
    /// creates a timer on its first use.
    #[cfg(feature = "async-stream")]
    pub fn stream<S, E>(self, source: S) -> ReplyStream<S>
    where
        S: Stream<Item = std::result::Result<Bytes, E>>,
    {
        ReplyStream::new(source, self)
    }

    /// Accept complete SSE frames and reuse the producer's decoded events.
    /// Deferred raw frames are decoded only if needed. The time, size and
    /// cancellation rules of [`Self::stream`] also apply here.
    ///
    /// # Panics
    /// Failure recovery requires a Tokio runtime with time enabled.
    #[cfg(feature = "async-stream")]
    pub fn frame_stream<S, E>(self, source: S) -> ReplyStream<S>
    where
        S: Stream<Item = std::result::Result<crate::sse::WireSseFrame, E>>,
    {
        ReplyStream::new(source, self)
    }

    /// Convert a non-SSE JSON body received in chunks, by the rules of
    /// [`Self::json`]. Native passthrough preserves chunk ownership. Repair or
    /// cross conversion buffers up to 128 MiB through EOF, then emits one
    /// body. No task is spawned.
    #[cfg(feature = "async-stream")]
    pub fn json_stream<S, E>(
        self,
        source: S,
    ) -> impl Stream<Item = std::result::Result<Bytes, JsonStreamError<E>>>
    where
        S: Stream<Item = std::result::Result<Bytes, E>>,
    {
        async_stream::json_translate_stream(source, self)
    }

    /// Split a Chat or Messages tool loop at a Responses intermediate.
    ///
    /// Use [`ResponsesRounds::request`] for each physical round of the
    /// same prepared tool set. Convert the final assembled Responses body
    /// with the single returned handler for the original client. This
    /// consumes the direct return path and fixes both directions.
    pub fn into_responses_rounds(self) -> Result<(ResponsesRounds, Self)> {
        let from = self.pair.upstream;
        if !matches!(
            from,
            Dialect::OpenAiChatCompletions | Dialect::AnthropicMessages
        ) {
            return Err(DialectError::UnsupportedPair {
                from,
                to: Dialect::OpenAiResponses,
            });
        }
        let rounds = ResponsesRounds {
            upstream: from,
            options: self.options.clone(),
            return_context: self.return_context.clone(),
        };
        let final_reply = Self {
            pair: DialectPair {
                client: self.pair.client,
                upstream: Dialect::OpenAiResponses,
            },
            options: self.options,
            return_context: self.return_context,
        };
        Ok((rounds, final_reply))
    }
}

/// A sequence of native requests using one unchanged tool declaration set.
/// Construct with [`ResponseTranslator::into_responses_rounds`]. This type
/// does not execute tools or choose when to continue.
pub struct ResponsesRounds {
    upstream: Dialect,
    options: ResponseOptions,
    return_context: ReturnContext,
}

impl ResponsesRounds {
    /// Pair an already encoded Chat or Messages request with its own
    /// single-use Responses projection. The caller must preserve tool
    /// identities when adding results and history to the next request.
    pub fn request(&self, body: Bytes) -> RequestTranslation {
        let mut return_context = self.return_context.clone();
        // Earlier rounds are only in this body.
        if self.upstream == Dialect::OpenAiChatCompletions {
            return_context.add_call_ids(dialects::chat::codec::sent_call_ids(&body));
        }
        RequestTranslation {
            body,
            reply: ResponseTranslator {
                pair: DialectPair {
                    client: Dialect::OpenAiResponses,
                    upstream: self.upstream,
                },
                options: self.options.clone(),
                return_context,
            },
            facts: None,
        }
    }
}

pub(crate) fn normalize_chat_response(
    value: &mut Value,
    normalization: ChatResponseNormalization,
) -> bool {
    let mut changed = false;
    let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut) else {
        return false;
    };
    for choice in choices {
        for field in ["message", "delta"] {
            let Some(message) = choice.get_mut(field).and_then(Value::as_object_mut) else {
                continue;
            };
            let structured_reasoning = if normalization == ChatResponseNormalization::MistralContent
            {
                split_chat_thinking(message, field == "delta", &mut changed)
            } else {
                None
            };
            let existing = message
                .get("reasoning_content")
                .and_then(Value::as_str)
                .is_some_and(|value| !value.is_empty());
            if !existing {
                let alias = structured_reasoning.or_else(|| {
                    ["reasoning", "thinking"].into_iter().find_map(|key| {
                        message
                            .get(key)
                            .and_then(Value::as_str)
                            .filter(|value| !value.is_empty())
                            .map(str::to_owned)
                    })
                });
                if let Some(alias) = alias {
                    message.insert("reasoning_content".to_owned(), Value::String(alias));
                }
            }
            changed |= message.remove("reasoning").is_some();
            changed |= message.remove("thinking").is_some();
        }
    }
    changed
}

fn split_chat_thinking(
    message: &mut serde_json::Map<String, Value>,
    is_delta: bool,
    changed: &mut bool,
) -> Option<String> {
    let parts = message.get_mut("content")?.as_array_mut()?;
    let original_len = parts.len();
    let mut reasoning = String::new();
    parts.retain(|part| {
        if part["type"] != "thinking" {
            return true;
        }
        match &part["thinking"] {
            Value::Array(items) => {
                for item in items {
                    if let Some(text) = item.as_str().or_else(|| item["text"].as_str()) {
                        reasoning.push_str(text);
                    }
                }
                false
            }
            Value::String(text) => {
                reasoning.push_str(text);
                false
            }
            _ => true,
        }
    });
    *changed |= original_len != parts.len();
    if parts.is_empty() {
        *changed = true;
        if is_delta {
            message.remove("content");
        } else {
            message.insert("content".to_owned(), Value::Null);
        }
    } else if let Some(text) = parts
        .iter()
        .map(|part| {
            if part["type"] == "text" {
                part["text"].as_str()
            } else {
                None
            }
        })
        .collect::<Option<String>>()
    {
        *changed = true;
        message.insert("content".to_owned(), Value::String(text));
    }
    (!reasoning.is_empty()).then_some(reasoning)
}

redacted_debug!(
    ResponseOptions,
    ResponseTranslator,
    ResponsesRounds,
    TranslatedRequestBody,
    RequestInput<'_>
);
