//! What a host knows about the upstream model and its name does not tell.

/// Facts about the upstream model, for [`RequestOptions::with_model_facts`].
///
/// A conversion recognizes published models by name and follows their rules.
/// Supply facts for an alias, a deployment name or a model that is newer than
/// this crate. A fact wins over what the name suggests. It never relaxes a
/// rule of the format, and it does not affect same-format requests.
///
/// `None` means unknown and leaves the conversion as it is, so you can pass
/// on a value from a catalog that may not have one. That is not the same as
/// `Some(false)`.
///
/// ```
/// use bytes::Bytes;
/// use koaiu_dialect::{Dialect, DialectPair, ModelFacts, RequestOptions};
/// use koaiu_dialect::diagnostics::Omission;
///
/// let pair = DialectPair {
///     client: Dialect::AnthropicMessages,
///     upstream: Dialect::OpenAiChatCompletions,
/// };
/// let body = Bytes::from_static(br#"{"model":"small-chat","max_tokens":4096,
///     "thinking":{"type":"enabled","budget_tokens":2048},
///     "messages":[{"role":"user","content":"hi"}]}"#);
/// let facts = ModelFacts::default().reasoning(Some(false));
/// let options = RequestOptions::default().with_model_facts(facts);
/// let sent = pair.request_with_options(&body, &options).unwrap();
/// assert!(!std::str::from_utf8(sent.body()).unwrap().contains("reasoning"));
/// assert_eq!(sent.omissions(), Some(&[Omission::Control("/thinking")][..]));
/// ```
///
/// [`RequestOptions::with_model_facts`]: crate::RequestOptions::with_model_facts
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ModelFacts {
    rules_of: Option<String>,
    pub(crate) sampling_controls: Option<bool>,
    pub(crate) reasoning: Option<bool>,
    pub(crate) max_output_tokens: Option<u64>,
}

impl ModelFacts {
    /// Follow the published rules of this model instead of the one in the
    /// request. The request still names its own model. A name that is not
    /// known has no rules.
    ///
    /// The rules include limits that cannot be left out. For example, a
    /// request to switch reasoning off is rejected if the model always reasons.
    #[must_use]
    pub fn rules_of(mut self, model: impl Into<String>) -> Self {
        self.rules_of = Some(model.into());
        self
    }

    /// Whether the model accepts `temperature`, `top_p`, `top_k` and the two
    /// penalties. `Some(false)` leaves them out and reports them in
    /// [`RequestTranslation::omissions`](crate::RequestTranslation::omissions).
    /// `Some(true)` sends them even if the model's published rules exclude
    /// them, as far as the format allows.
    #[must_use]
    pub fn sampling_controls(mut self, accepted: Option<bool>) -> Self {
        self.sampling_controls = accepted;
        self
    }

    /// Whether the model reasons. `Some(false)` leaves out a requested effort
    /// or budget and reports it. A request to switch reasoning off is then
    /// already met. `Some(true)` changes nothing.
    #[must_use]
    pub fn reasoning(mut self, supported: Option<bool>) -> Self {
        self.reasoning = supported;
        self
    }

    /// The largest output of the model. Messages requires `max_tokens`, so
    /// this fills it in for a client that sent no limit. The default is 8192.
    /// A limit from the client is never changed. Zero counts as unknown.
    #[must_use]
    pub fn max_output_tokens(mut self, limit: Option<u64>) -> Self {
        self.max_output_tokens = limit.filter(|limit| *limit > 0);
        self
    }

    /// The model whose published rules apply to a request for `model`.
    pub(crate) fn rules<'a>(&'a self, model: &'a str) -> &'a str {
        self.rules_of.as_deref().unwrap_or(model)
    }
}
