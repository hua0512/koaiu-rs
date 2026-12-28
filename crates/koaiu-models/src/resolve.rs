//! One lookup for the facts about a model at a provider.

use crate::{
    CatalogFacts, anthropic, canonicalize_ingress_model, capabilities, deepseek, google, meta,
    mistral, openai, subq, xai, zhipu,
};

/// A model and the service that offers it.
///
/// ```
/// use koaiu_models::{EffortFit, ModelQuery};
///
/// let model = ModelQuery { provider: "xai", id: "xai/grok-4.5[1m]" }.resolve();
/// assert_eq!(model.id(), "xai/grok-4.5");
/// // Explicit catalog evidence. `None` would mean unknown, not unsupported.
/// assert_eq!(model.catalog().and_then(|facts| facts.tools()), Some(true));
/// // This model stops at `high`.
/// assert_eq!(model.effort("extra-high"), EffortFit::Substituted("high"));
///
/// // A name that only fits the family says nothing about its levels.
/// let unlisted = ModelQuery { provider: "xai", id: "grok-99" }.resolve();
/// assert!(unlisted.catalog().is_none());
/// assert_eq!(unlisted.effort("high"), EffortFit::Unknown);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelQuery<'a> {
    /// The service, for example `anthropic` or `openrouter`. A name without
    /// entries of its own, or an empty one, uses the global catalog.
    pub provider: &'a str,
    /// The model as the caller wrote it. Context markers such as `[1m]` are
    /// removed. Provider prefixes, dates and aliases are recognized.
    pub id: &'a str,
}

impl<'a> ModelQuery<'a> {
    /// Look the model up once. This always succeeds. A model that is not
    /// known has no catalog entry, no limits and unknown effort levels.
    #[must_use]
    pub fn resolve(self) -> ResolvedModel<'a> {
        let id = canonicalize_ingress_model(self.id).unwrap_or_default();
        ResolvedModel {
            id,
            catalog: capabilities::lookup(self.provider, id),
        }
    }
}

/// What is known about one model.
///
/// Two sources stay apart, because they can disagree. [`Self::catalog`] is a
/// snapshot of what providers list. [`Self::limits`] and [`Self::effort`]
/// come from the vendor's own documentation. You decide which one wins.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResolvedModel<'a> {
    id: &'a str,
    catalog: Option<&'static CatalogFacts>,
}

/// Limits from the vendor's documentation. `None` means that this crate does
/// not know the limit, or that it does not apply to the model.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct NativeLimits {
    /// The largest prompt. If the vendor publishes no separate limit for the
    /// input, this is the context window, which the output shares.
    pub input_tokens: Option<u64>,
    /// The largest output.
    pub output_tokens: Option<u64>,
}

impl NativeLimits {
    pub(crate) fn new(input: Option<u64>, output: Option<u64>) -> Self {
        let known = |limit: &u64| *limit > 0;
        Self {
            input_tokens: input.filter(known),
            output_tokens: output.filter(known),
        }
    }
}

/// How a model takes a requested reasoning level.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EffortFit {
    /// The model accepts the level. Send this spelling.
    Accepted(&'static str),
    /// The model does not accept the level. The vendor's nearest one is this.
    Substituted(&'static str),
    /// The model does not accept the level and nothing replaces it.
    Unsupported,
    /// No published rule covers this model and level. The catalog can still
    /// list its levels. Otherwise pass the value on unchanged.
    Unknown,
}

impl EffortFit {
    /// The level to send, if a rule names one.
    #[must_use]
    pub const fn level(self) -> Option<&'static str> {
        match self {
            Self::Accepted(level) | Self::Substituted(level) => Some(level),
            Self::Unsupported | Self::Unknown => None,
        }
    }

    /// `listed` is false if only the family name matched. That is not enough
    /// to claim that the model accepts a level.
    pub(crate) fn from_rule(label: &str, level: &'static str, listed: bool) -> Self {
        if label != level {
            Self::Substituted(level)
        } else if listed {
            Self::Accepted(level)
        } else {
            Self::Unknown
        }
    }

    pub(crate) fn from_levels(label: &str, levels: &[&'static str]) -> Self {
        levels
            .iter()
            .find(|level| **level == label)
            .map_or(Self::Unsupported, |level| Self::Accepted(level))
    }
}

impl<'a> ResolvedModel<'a> {
    /// The model without context markers, for the request and for functions
    /// that ask about one vendor.
    #[must_use]
    pub const fn id(&self) -> &'a str {
        self.id
    }

    /// What the catalog lists. The provider's own entry wins over the global
    /// one, even if only an alias of the model matches there.
    /// [`CatalogFacts::is_provider_scoped`] tells them apart.
    #[must_use]
    pub const fn catalog(&self) -> Option<&'static CatalogFacts> {
        self.catalog
    }

    /// Limits that the vendor documents for this model.
    #[must_use]
    pub fn limits(&self) -> NativeLimits {
        let id = self.id;
        anthropic::limits(id)
            .or_else(|| openai::limits(id))
            .or_else(|| google::limits(id))
            .or_else(|| meta::limits(id))
            .or_else(|| mistral::limits(id))
            .or_else(|| subq::limits(id))
            .or_else(|| deepseek::limits(id))
            .unwrap_or_default()
    }

    /// Fit a reasoning level such as `minimal`, `xhigh` or `extra-high` to
    /// the vendor's API. Case and separators do not matter.
    ///
    /// Gemini 2.5 takes a token budget instead of a level, so it is
    /// [`EffortFit::Unknown`] here. Use [`google::thinking_mode`] for it.
    #[must_use]
    pub fn effort(&self, label: &str) -> EffortFit {
        let label = &normalize_label(label);
        let id = self.id;
        zhipu::effort(id, label)
            .or_else(|| xai::effort(id, label))
            .or_else(|| meta::effort(id, label))
            .or_else(|| subq::effort(id, label))
            .or_else(|| mistral::effort(id, label))
            .or_else(|| anthropic::effort(id, label))
            .or_else(|| openai::effort(id, label))
            .or_else(|| deepseek::effort(id, label))
            .or_else(|| google::effort(id, label))
            .unwrap_or_else(|| {
                if label == "max" && crate::supports_openai_max_effort(id) {
                    EffortFit::Accepted("max")
                } else {
                    EffortFit::Unknown
                }
            })
    }

    /// The same for a vendor's endpoint that speaks Anthropic Messages. Only
    /// Meta's models differ there. They take no `minimal`.
    #[must_use]
    pub fn messages_effort(&self, label: &str) -> EffortFit {
        if meta::is_reasoning_text_model(self.id) && normalize_label(label) == "minimal" {
            return EffortFit::Substituted("low");
        }
        self.effort(label)
    }
}

fn normalize_label(label: &str) -> String {
    let label: String = label
        .trim()
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' '))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if label == "extrahigh" {
        "xhigh".to_owned()
    } else {
        label
    }
}
