//! One lookup for the facts about a model at a service.

use std::borrow::Cow;

use crate::catalog::{self, Listing, Listings, Snapshot};
use crate::facts::{Capabilities, EffortLevels, Fact, FactSource, Modalities, canonical_effort};
use crate::identity::{self, Name};
use crate::{
    anthropic, deepseek, google, infer_model_vendor, kimi, meta, minimax, mistral, openai, qwen,
    subq, xai, zhipu,
};

/// A model and the service that offers it.
///
/// ```
/// use koaiu_models::{EffortFit, FactSource, ModelQuery};
///
/// let model = ModelQuery { provider: "moonshotai", id: "kimi-k3" }.resolve();
/// let window = model.context_window().unwrap();
/// assert_eq!((window.value, window.source), (1_048_576, FactSource::Vendor));
/// assert_eq!(model.effort("high"), EffortFit::Accepted("high"));
///
/// // Another service can differ. The level is listed, but not confirmed for it.
/// let model = ModelQuery { provider: "openrouter", id: "moonshotai/kimi-k3" }.resolve();
/// assert_eq!(model.context_window().unwrap().source, FactSource::Catalog);
/// assert_eq!(model.effort("high"), EffortFit::Listed("high"));
///
/// // `None` means unknown, not unsupported.
/// let unlisted = ModelQuery { provider: "moonshotai", id: "kimi-k99" }.resolve();
/// assert_eq!(unlisted.tools(), None);
/// assert_eq!(unlisted.effort("high"), EffortFit::Unknown);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelQuery<'a> {
    /// The service that gets the request, by its name in models.dev, for
    /// example `anthropic` or `openrouter`. With another name, such as one of
    /// your own, no rule counts as confirmed for the service. Leave it empty to
    /// ask about the model alone.
    pub provider: &'a str,
    /// The model as that service names it. Context markers such as `[1m]` are
    /// removed. This is not the name of a deployment, which can stand for any
    /// model.
    pub id: &'a str,
}

impl<'a> ModelQuery<'a> {
    /// Look the model up once. This always succeeds. Nothing is known about a
    /// model that is not listed anywhere.
    #[must_use]
    pub fn resolve(self) -> ResolvedModel<'a> {
        self.resolve_in(catalog::snapshot())
    }

    fn resolve_in(self, snapshot: &'static Snapshot<'static>) -> ResolvedModel<'a> {
        let name = Name::new(self.provider, self.id);
        let native = NativeRules::new(name.model);
        let listings = snapshot.lookup(self.provider, &name);
        ResolvedModel {
            provider: self.provider,
            id: name.id,
            native,
            foreign: identity::is_foreign(self.provider, name.id, native.vendor),
            listings,
            local: Capabilities::default(),
            discovered: Capabilities::default(),
        }
    }
}

/// How a model takes a requested reasoning level.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EffortFit {
    /// The model accepts the level. You stated it, or the vendor documents it
    /// for its own service. At another service that one has to list it too.
    /// Send this spelling.
    Accepted(&'static str),
    /// The vendor's nearest level, under the same conditions. The model does
    /// not accept the requested one.
    Substituted(&'static str),
    /// Somebody lists the level, but nothing confirms it for this service.
    Listed(&'static str),
    /// The model does not accept the level and nothing replaces it.
    Unsupported,
    /// Somebody lists the model's levels without this one.
    Unlisted,
    /// Nothing is known about this level.
    Unknown,
}

impl EffortFit {
    /// The level to send, if the vendor or you vouch for it. This leaves out
    /// [`Self::Listed`], so that using an unconfirmed level is your decision.
    #[must_use]
    pub const fn level(self) -> Option<&'static str> {
        match self {
            Self::Accepted(level) | Self::Substituted(level) => Some(level),
            Self::Listed(_) | Self::Unsupported | Self::Unlisted | Self::Unknown => None,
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

/// The rules of one vendor module.
struct Rules {
    facts: fn(&str) -> Option<Capabilities>,
    effort: fn(&str, &str) -> Option<EffortFit>,
}

impl Rules {
    fn new(
        facts: fn(&str) -> Option<Capabilities>,
        effort: fn(&str, &str) -> Option<EffortFit>,
    ) -> Self {
        Self { facts, effort }
    }
}

fn rules(vendor: &str) -> Option<Rules> {
    Some(match vendor {
        "anthropic" => Rules::new(anthropic::facts, anthropic::effort),
        "openai" => Rules::new(openai::facts, openai::effort),
        "google" => Rules::new(google::facts, google::effort),
        "zhipu" => Rules::new(zhipu::facts, zhipu::effort),
        "moonshot" => Rules::new(kimi::facts, kimi::effort),
        "minimax" => Rules::new(minimax::facts, minimax::effort),
        "qwen" => Rules::new(qwen::facts, qwen::effort),
        "xai" => Rules::new(xai::facts, xai::effort),
        "deepseek" => Rules::new(deepseek::facts, deepseek::effort),
        "meta" => Rules::new(meta::facts, meta::effort),
        "mistral" => Rules::new(mistral::facts, mistral::effort),
        "subq" => Rules::new(subq::facts, subq::effort),
        _ => return None,
    })
}

/// The vendor's documentation as far as this crate has rules for it, without
/// any catalog. See [`ResolvedModel::native`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeRules<'a> {
    model: Option<&'a str>,
    vendor: &'static str,
    /// The rules know the model with `.` in its version, as in `grok-4.5`.
    respelled: bool,
    facts: Capabilities,
}

impl<'a> NativeRules<'a> {
    fn new(model: Option<&'a str>) -> Self {
        let mut native = Self {
            model,
            vendor: model.map_or("custom", infer_model_vendor),
            respelled: false,
            facts: Capabilities::default(),
        };
        if let (Some(model), Some(rules)) = (model, rules(native.vendor)) {
            let facts = (rules.facts)(model).or_else(|| {
                let Cow::Owned(spelling) = identity::spelling(model) else {
                    return None;
                };
                let facts = (rules.facts)(&spelling);
                native.respelled = facts.is_some();
                facts
            });
            native.facts = facts.unwrap_or_default();
        }
        native
    }

    /// What the vendor documents. `reasoning_efforts` is only set if all levels
    /// of the model are known.
    #[must_use]
    pub const fn facts(&self) -> Capabilities {
        self.facts
    }

    /// Fit a reasoning level such as `minimal`, `xhigh` or `extra-high` to the
    /// vendor's API. Case and separators do not matter. The result is never
    /// [`EffortFit::Listed`] or [`EffortFit::Unlisted`].
    ///
    /// Gemini 2.5 takes a token budget instead of a level, so it is
    /// [`EffortFit::Unknown`] here. Use [`google::thinking_mode`] for it. For
    /// Qwen the answer is about Chat Completions.
    #[must_use]
    pub fn effort(&self, label: &str) -> EffortFit {
        let Some(model) = self.model else {
            return EffortFit::Unknown;
        };
        let model = if self.respelled {
            identity::spelling(model)
        } else {
            Cow::Borrowed(model)
        };
        let label = &*normalize_label(label);
        rules(self.vendor)
            .and_then(|rules| (rules.effort)(&model, label))
            .unwrap_or_else(|| {
                if label == "max" && crate::supports_openai_max_effort(&model) {
                    EffortFit::Accepted("max")
                } else {
                    EffortFit::Unknown
                }
            })
    }

    /// The same for a vendor's endpoint that speaks Anthropic Messages. Meta's
    /// models take no `minimal` there. The rules for Qwen do not cover it.
    #[must_use]
    pub fn messages_effort(&self, label: &str) -> EffortFit {
        if self.model.is_some_and(meta::is_reasoning_text_model)
            && canonical_effort(label) == Some("minimal")
        {
            return EffortFit::Substituted("low");
        }
        if self.vendor == "qwen" {
            return EffortFit::Unknown;
        }
        self.effort(label)
    }
}

/// Statements of one source, see [`ResolvedModel::evidence`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Evidence {
    pub source: FactSource,
    /// The name of the entry in the catalog. Set for models.dev only.
    pub listed_as: Option<&'static str>,
    pub facts: Capabilities,
}

/// What is known about one model at one service.
///
/// Every method returns the value together with its source. `None` means that
/// no source says anything. This is not the same as `false` or an empty set.
///
/// # Precedence
///
/// The first source that states a field wins:
///
/// 1. [`Local`](FactSource::Local) and then
///    [`Discovered`](FactSource::Discovered), if you add them
/// 2. [`Vendor`](FactSource::Vendor), if you ask about the vendor's own service
///    or about no service
/// 3. [`Provider`](FactSource::Provider) and then
///    [`Catalog`](FactSource::Catalog)
/// 4. [`VendorElsewhere`](FactSource::VendorElsewhere), if you ask about another
///    service, because that one can offer the model differently
/// 5. [`Related`](FactSource::Related), if the name is not listed at all
///
/// Token limits have one more rule. If the service states a limit, the vendor's
/// limit still caps it. Only a local fact can exceed the vendor's limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResolvedModel<'a> {
    provider: &'a str,
    id: &'a str,
    native: NativeRules<'a>,
    /// The service is not the vendor's own.
    foreign: bool,
    listings: Listings<'static>,
    local: Capabilities,
    discovered: Capabilities,
}

impl<'a> ResolvedModel<'a> {
    /// The service as you named it.
    #[must_use]
    pub const fn provider(&self) -> &'a str {
        self.provider
    }

    /// The model without context markers, for the request.
    #[must_use]
    pub const fn id(&self) -> &'a str {
        self.id
    }

    /// Add what you know about exactly this model at this service, for example
    /// from your configuration. These facts win over all others.
    #[must_use]
    pub fn with_local(mut self, facts: Capabilities) -> Self {
        self.local = facts.without_zero_limits();
        self
    }

    /// Add what the service reports about this model, for example in its list
    /// of models. These facts are newer than the catalog, so they replace what
    /// it has for the service. They cannot raise a limit of the vendor.
    #[must_use]
    pub fn with_discovered(mut self, facts: Capabilities) -> Self {
        self.discovered = facts.without_zero_limits();
        self
    }

    /// Ask the vendor's documentation alone.
    #[must_use]
    pub const fn native(&self) -> NativeRules<'a> {
        self.native
    }

    /// Every source that says something, in the order of precedence. Compare
    /// their fields to see why a value was chosen and who disagrees.
    pub fn evidence(&self) -> impl Iterator<Item = Evidence> + use<> {
        self.order()
            .map(|source| {
                let listed_as = self.listing(source).map(|listing| listing.id);
                Evidence {
                    source,
                    listed_as,
                    facts: self.facts(source),
                }
            })
            .into_iter()
            .filter(|evidence| {
                evidence.listed_as.is_some() || evidence.facts != Capabilities::default()
            })
    }

    /// Tokens of the prompt and the reply together.
    #[must_use]
    pub fn context_window(&self) -> Option<Fact<u64>> {
        self.limit(|facts| facts.context_window)
    }

    /// The largest prompt, if it has a limit of its own. See
    /// [`Self::prompt_limit`] for the limit that applies.
    #[must_use]
    pub fn max_input_tokens(&self) -> Option<Fact<u64>> {
        self.limit(|facts| facts.max_input_tokens)
    }

    /// The largest reply.
    #[must_use]
    pub fn max_output_tokens(&self) -> Option<Fact<u64>> {
        self.limit(|facts| facts.max_output_tokens)
    }

    /// The largest prompt that can fit: the smaller one of the input limit and
    /// the context window. The reply needs part of the window too. An entry
    /// under a related name does not count here.
    #[must_use]
    pub fn prompt_limit(&self) -> Option<Fact<u64>> {
        [self.max_input_tokens(), self.context_window()]
            .into_iter()
            .flatten()
            .filter(|limit| limit.source != FactSource::Related)
            .min_by_key(|limit| limit.value)
    }

    /// The kinds of input.
    #[must_use]
    pub fn input(&self) -> Option<Fact<Modalities>> {
        self.first(|facts| facts.input)
    }

    /// Whether the model calls tools.
    #[must_use]
    pub fn tools(&self) -> Option<Fact<bool>> {
        self.first(|facts| facts.tools)
    }

    /// Whether the reply can be bound to a schema.
    #[must_use]
    pub fn structured_output(&self) -> Option<Fact<bool>> {
        self.first(|facts| facts.structured_output)
    }

    /// Whether the model can reason before it answers.
    #[must_use]
    pub fn reasoning(&self) -> Option<Fact<bool>> {
        self.first(Capabilities::states_reasoning)
    }

    /// The reasoning levels that a request can name. The set is empty if the
    /// model is known not to reason.
    #[must_use]
    pub fn reasoning_efforts(&self) -> Option<Fact<EffortLevels>> {
        match self.reasoning() {
            Some(Fact {
                value: false,
                source,
            }) => Some(Fact {
                value: EffortLevels::default(),
                source,
            }),
            // A weaker source that denies reasoning lost, and so did its levels.
            _ => self.first(|facts| {
                facts
                    .reasoning_efforts
                    .filter(|_| facts.reasoning != Some(false))
            }),
        }
    }

    /// Fit a reasoning level such as `minimal`, `xhigh` or `extra-high` to
    /// this model. Case and separators do not matter.
    ///
    /// The result keeps what is confirmed for this service apart from what is
    /// only listed. An entry under a related name does not decide anything
    /// here. For Qwen the vendor's rules are those of Chat Completions.
    #[must_use]
    pub fn effort(&self, label: &str) -> EffortFit {
        self.fit(label, self.native.effort(label))
    }

    /// The same for an endpoint that speaks Anthropic Messages. Meta's models
    /// take no `minimal` there. The levels of Qwen are not confirmed for it.
    #[must_use]
    pub fn messages_effort(&self, label: &str) -> EffortFit {
        let rule = self.native.messages_effort(label);
        if let EffortFit::Substituted(level) = rule
            && rule != self.native.effort(label)
        {
            // A list does not tell the endpoints apart, so the rule decides. The
            // replacement can be missing at this service too.
            return match self.effort(level) {
                EffortFit::Accepted(_) => rule,
                EffortFit::Unsupported => EffortFit::Unsupported,
                EffortFit::Unlisted => EffortFit::Unlisted,
                _ if self.foreign => EffortFit::Unlisted,
                _ => rule,
            };
        }
        self.fit(label, rule)
    }

    /// Combine the vendor's rule for its own service with the lists.
    fn fit(&self, label: &str, rule: EffortFit) -> EffortFit {
        use EffortFit::{Accepted, Listed, Substituted, Unknown, Unlisted, Unsupported};
        use FactSource::{Discovered, Local, Provider, Related, Vendor, VendorElsewhere};

        let Some(Fact { value, source }) = self
            .reasoning_efforts()
            .filter(|levels| levels.source != Related)
        else {
            return match rule {
                _ if !self.foreign => rule,
                Accepted(level) => Listed(level),
                Substituted(_) | Unsupported => Unlisted,
                Listed(_) | Unlisted | Unknown => rule,
            };
        };
        // A rule needs the word of the service itself if that is another one.
        let here = !self.foreign || matches!(source, Local | Discovered | Provider);
        if let Some(level) = canonical_effort(label).filter(|label| value.contains(label)) {
            return if source == Local || (here && rule == Accepted(level)) {
                Accepted(level)
            } else {
                Listed(level)
            };
        }
        match rule {
            Substituted(level) if here && value.contains(level) => rule,
            // At the vendor's own service the rule is stronger than the catalog.
            Accepted(_) | Unsupported if !self.foreign && !matches!(source, Local | Discovered) => {
                rule
            }
            // The vendor's list leaves this level open.
            Unknown if matches!(source, Vendor | VendorElsewhere) => Unknown,
            _ if source.is_verified() => Unsupported,
            Accepted(_) | Substituted(_) | Listed(_) | Unsupported | Unlisted | Unknown => Unlisted,
        }
    }

    fn order(&self) -> [FactSource; 6] {
        use FactSource::{Catalog, Discovered, Local, Provider, Related, Vendor, VendorElsewhere};
        if self.foreign {
            [
                Local,
                Discovered,
                Provider,
                Catalog,
                VendorElsewhere,
                Related,
            ]
        } else {
            [Local, Discovered, Vendor, Provider, Catalog, Related]
        }
    }

    fn listing(&self, source: FactSource) -> Option<Listing<'static>> {
        match source {
            FactSource::Provider => self.listings.provider,
            FactSource::Catalog => self.listings.catalog,
            FactSource::Related => self.listings.related,
            _ => None,
        }
    }

    fn facts(&self, source: FactSource) -> Capabilities {
        match source {
            FactSource::Local => self.local,
            FactSource::Discovered => self.discovered,
            FactSource::Vendor | FactSource::VendorElsewhere => self.native.facts,
            _ => self
                .listing(source)
                .map_or_else(Capabilities::default, |listing| *listing.facts),
        }
    }

    fn first<T>(&self, field: impl Fn(&Capabilities) -> Option<T>) -> Option<Fact<T>> {
        self.order().into_iter().find_map(|source| {
            let value = field(&self.facts(source))?;
            Some(Fact { value, source })
        })
    }

    fn limit(&self, field: impl Fn(&Capabilities) -> Option<u64>) -> Option<Fact<u64>> {
        let first = self.first(&field)?;
        if first.source == FactSource::Local {
            return Some(first);
        }
        // What the service states and what the vendor states both apply.
        let source = match first.source {
            FactSource::Vendor => FactSource::Provider,
            _ if self.foreign => FactSource::VendorElsewhere,
            _ => FactSource::Vendor,
        };
        Some(match field(&self.facts(source)) {
            Some(value) if value < first.value => Fact { value, source },
            _ => first,
        })
    }
}

impl EffortLevels {
    /// The levels that every one of these models lists, for a request that can
    /// go to any of them. [`ResolvedModel::effort`] tells what is confirmed at
    /// each. `None` if the levels of one of them are unknown or only estimated
    /// from a related name, or if there are no models.
    ///
    /// ```
    /// use koaiu_models::{EffortLevels, ModelQuery};
    ///
    /// let at = |provider, id| ModelQuery { provider, id }.resolve();
    /// let targets = [at("anthropic", "claude-opus-5-6"), at("zhipuai", "glm-5.3")];
    /// let shared = EffortLevels::shared_by(&targets).unwrap();
    /// assert!(shared.iter().eq(["low", "high", "max"]));
    /// ```
    #[must_use]
    pub fn shared_by<'m, 'a: 'm>(
        models: impl IntoIterator<Item = &'m ResolvedModel<'a>>,
    ) -> Option<Self> {
        models
            .into_iter()
            .map(|model| {
                let levels = model.reasoning_efforts()?;
                (levels.source != FactSource::Related).then_some(levels.value)
            })
            .reduce(|all, levels| Some(all? & levels?))?
    }
}

fn normalize_label(label: &str) -> Cow<'_, str> {
    if let Some(level) = canonical_effort(label) {
        return Cow::Borrowed(level);
    }
    label
        .trim()
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' '))
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use FactSource::{Catalog, Discovered, Local, Provider, Related, Vendor, VendorElsewhere};

    /// One model at its vendor and at two other services. The numbers are
    /// invented. The vendor's rules for the model are real: levels low, high
    /// and max, context 1,000,000.
    fn at<'a>(provider: &'a str, id: &'a str) -> ResolvedModel<'a> {
        static SNAPSHOT: std::sync::OnceLock<Snapshot<'static>> = std::sync::OnceLock::new();
        let snapshot = SNAPSHOT.get_or_init(|| {
            Snapshot::parse(
                r#"{"models": {
                    "deepseek-v4-pro": {"context": 1048576, "output": 384, "tools": true,
                        "reasoning": true, "efforts": ["low", "high", "max"]},
                    "deepseek/deepseek-v4-pro": {"context": 9000000, "efforts": ["none", "high"]},
                    "quiet": {"context": 4096, "reasoning": true, "efforts": ["low"]}
                }, "providers": {
                    "deepseek": {"deepseek-v4-pro": {"context": 2000000, "efforts": ["low", "xhigh"]}},
                    "small-shop": {"deepseek-v4-pro": {"context": 65536, "tools": false,
                        "efforts": ["low", "medium"]}},
                    "plain-shop": {"deepseek-v4-pro": {"reasoning": false, "efforts": ["medium"]},
                        "quiet": {"reasoning": null, "efforts": null}}
                }}"#,
            )
            .unwrap()
        });
        ModelQuery { provider, id }.resolve_in(snapshot)
    }

    fn levels(labels: &[&str]) -> EffortLevels {
        EffortLevels::from_labels(labels).unwrap()
    }

    fn fact<T>(value: T, source: FactSource) -> Option<Fact<T>> {
        Some(Fact { value, source })
    }

    #[test]
    fn the_vendor_decides_at_its_own_service() {
        let model = at("deepseek", "deepseek-v4-pro");
        assert_eq!(model.context_window(), fact(1_000_000, Vendor));
        assert_eq!(model.max_output_tokens(), fact(384, Provider));
        let sources: Vec<_> = model.evidence().map(|evidence| evidence.source).collect();
        assert_eq!(sources, [Vendor, Provider, Catalog]);
        assert_eq!(
            model.reasoning_efforts(),
            fact(levels(&["low", "high", "max"]), Vendor)
        );
        // Its catalog entry lists `xhigh`, which the vendor does not document.
        assert_eq!(model.effort("xhigh"), EffortFit::Unsupported);
        assert_eq!(model.effort("max"), EffortFit::Accepted("max"));
    }

    #[test]
    fn another_service_can_offer_less_or_more() {
        let model = at("small-shop", "deepseek-v4-pro");
        assert_eq!(model.context_window(), fact(65_536, Provider));
        assert_eq!(model.tools(), fact(false, Provider));
        assert_eq!(model.effort("low"), EffortFit::Accepted("low"));
        assert_eq!(model.effort("medium"), EffortFit::Listed("medium"));
        assert_eq!(model.effort("max"), EffortFit::Unlisted);
        // The rules of the vendor can still be asked alone.
        assert_eq!(model.native().effort("max"), EffortFit::Accepted("max"));
        assert_eq!(model.native().effort("medium"), EffortFit::Unsupported);

        // An entry for the name alone does not confirm anything for a service.
        // It cannot raise the vendor's limit either.
        let model = at("openrouter", "deepseek/deepseek-v4-pro");
        assert_eq!(model.context_window(), fact(1_000_000, VendorElsewhere));
        assert_eq!(model.effort("none"), EffortFit::Listed("none"));
        assert_eq!(model.effort("high"), EffortFit::Listed("high"));
        assert_eq!(model.effort("max"), EffortFit::Unlisted);
        // If nothing tells who serves it, the vendor's rules count.
        let model = at("", "deepseek/deepseek-v4-pro");
        assert_eq!(model.effort("max"), EffortFit::Accepted("max"));
        assert_eq!(model.effort("none"), EffortFit::Unsupported);
    }

    #[test]
    fn a_rule_of_the_vendor_is_no_proof_for_another_service() {
        // Only the vendor's documentation knows this model here. It takes low,
        // medium and high, and `max` stands for `high`.
        for (provider, id) in [
            ("mistral", "mistral-large-4"),
            ("", "mistral-large-4"),
            ("", "mistralai/mistral-large-4"),
        ] {
            let model = at(provider, id);
            assert_eq!(model.context_window(), fact(1_048_576, Vendor));
            assert_eq!(model.effort("low"), EffortFit::Accepted("low"));
            assert_eq!(model.effort("max"), EffortFit::Substituted("high"));
        }
        for (provider, id) in [
            ("small-shop", "mistral-large-4"),
            ("azure", "mistral-large-4"),
            ("", "openrouter/mistralai/mistral-large-4"),
        ] {
            let model = at(provider, id);
            assert_eq!(model.context_window(), fact(1_048_576, VendorElsewhere));
            assert!(!model.reasoning_efforts().unwrap().source.is_verified());
            assert_eq!(model.effort("low"), EffortFit::Listed("low"));
            assert_eq!(model.effort("max"), EffortFit::Unlisted);
            assert_eq!(model.effort("turbo"), EffortFit::Unlisted);
            let native = model.native();
            assert_eq!(native.effort("max"), EffortFit::Substituted("high"));
            // The word of the service completes the proof.
            let said = Capabilities {
                reasoning_efforts: Some(levels(&["low", "high"])),
                ..Capabilities::default()
            };
            let model = model.with_discovered(said);
            assert_eq!(model.effort("low"), EffortFit::Accepted("low"));
            assert_eq!(model.effort("max"), EffortFit::Substituted("high"));
            assert_eq!(model.effort("medium"), EffortFit::Unlisted);
        }
        // Without a complete list the rules for single levels are weaker too.
        assert_eq!(
            at("deepinfra", "glm-4.6").effort("low"),
            EffortFit::Unlisted
        );
        assert_eq!(at("", "glm-4.6").effort("none"), EffortFit::Unknown);
        // Meta's Messages endpoint takes no `minimal`.
        let meta = at("azure", "muse-spark-1.3");
        assert_eq!(meta.effort("minimal"), EffortFit::Listed("minimal"));
        assert_eq!(meta.messages_effort("minimal"), EffortFit::Unlisted);
    }

    #[test]
    fn denied_reasoning_leaves_no_levels() {
        let model = at("plain-shop", "deepseek-v4-pro");
        assert_eq!(model.reasoning(), fact(false, Provider));
        assert_eq!(model.reasoning_efforts(), fact(levels(&[]), Provider));
        assert_eq!(model.effort("high"), EffortFit::Unlisted);

        // A list implies reasoning, and a stronger source wins.
        let said = Capabilities {
            reasoning_efforts: Some(levels(&["high"])),
            ..Capabilities::default()
        };
        let model = model.with_discovered(said);
        assert_eq!(model.reasoning(), fact(true, Discovered));
        assert_eq!(model.effort("high"), EffortFit::Accepted("high"));
        let mut said = Capabilities {
            reasoning: Some(true),
            ..Capabilities::default()
        };
        let model = at("plain-shop", "deepseek-v4-pro").with_local(said);
        // The levels of a source that denied reasoning do not count.
        assert_eq!(
            model.reasoning_efforts(),
            fact(levels(&["low", "high", "max"]), Catalog)
        );
        said.reasoning = Some(false);
        let model = at("deepseek", "deepseek-v4-pro").with_local(said);
        assert_eq!(model.reasoning_efforts(), fact(levels(&[]), Local));
        assert_eq!(model.effort("high"), EffortFit::Unsupported);

        // Not stated is not denied.
        let model = at("plain-shop", "quiet");
        assert_eq!(model.reasoning(), fact(true, Catalog));
        assert_eq!(model.effort("low"), EffortFit::Listed("low"));
        assert_eq!(model.effort("high"), EffortFit::Unlisted);
    }

    #[test]
    fn a_level_for_messages_is_replaced_only_if_the_service_takes_it() {
        let model = at("meta", "muse-spark-1.3");
        assert_eq!(model.effort("minimal"), EffortFit::Accepted("minimal"));
        let replaced = EffortFit::Substituted("low");
        assert_eq!(model.messages_effort("minimal"), replaced);
        assert_eq!(model.messages_effort("high"), EffortFit::Accepted("high"));
        for (efforts, expected) in [
            (levels(&["minimal", "low"]), replaced),
            (levels(&["minimal", "high"]), EffortFit::Unsupported),
            (levels(&[]), EffortFit::Unsupported),
        ] {
            let said = Capabilities {
                reasoning_efforts: Some(efforts),
                ..Capabilities::default()
            };
            assert_eq!(
                model.with_local(said).messages_effort("minimal"),
                expected,
                "{efforts:?}"
            );
        }
    }

    #[test]
    fn only_local_facts_exceed_a_documented_limit() {
        let mut said = Capabilities {
            context_window: Some(5_000_000),
            max_output_tokens: Some(0),
            ..Capabilities::default()
        };
        let model = at("deepseek", "deepseek-v4-pro");
        let reported = model.with_discovered(said);
        assert_eq!(reported.context_window(), fact(1_000_000, Vendor));
        assert_eq!(reported.max_output_tokens(), fact(384, Provider));
        let stated = reported.with_local(said);
        assert_eq!(stated.context_window(), fact(5_000_000, Local));
        assert_eq!(stated.prompt_limit(), fact(5_000_000, Local));
        // What the service reports now replaces its catalog entry.
        said.context_window = Some(131_072);
        let shop = at("small-shop", "deepseek-v4-pro").with_discovered(said);
        assert_eq!(shop.context_window(), fact(131_072, Discovered));
        said.max_input_tokens = Some(100_000);
        assert_eq!(shop.with_local(said).prompt_limit(), fact(100_000, Local));
    }

    #[test]
    fn a_related_name_informs_and_does_not_decide() {
        let model = at("shop", "quiet:fast");
        let evidence: Vec<_> = model.evidence().collect();
        assert_eq!(
            (evidence[0].source, evidence[0].listed_as),
            (Related, Some("quiet"))
        );
        assert_eq!(model.context_window(), fact(4_096, Related));
        assert_eq!(model.prompt_limit(), None);
        assert_eq!(model.reasoning_efforts(), fact(levels(&["low"]), Related));
        assert_eq!(model.effort("low"), EffortFit::Unknown);
        assert_eq!(model.effort("high"), EffortFit::Unknown);
        assert_eq!(EffortLevels::shared_by([&model]), None);

        let model = at("shop", "openrouter/deepseek-v4-pro");
        assert_eq!(model.max_output_tokens(), fact(384, Related));
        assert_eq!(model.prompt_limit(), fact(1_000_000, VendorElsewhere));
        assert_eq!(at("", "deepseek-v4-lite").evidence().count(), 0);
        // The prefix can be anybody's, so not even the vendor's rules apply.
        assert_eq!(at("", "acme/deepseek-v4-pro").evidence().count(), 0);
        assert_eq!(
            at("acme", "acme/deepseek-v4-pro").effort("max"),
            EffortFit::Listed("max")
        );
    }

    #[test]
    fn shared_levels_need_every_model() {
        let vendor = at("deepseek", "deepseek-v4-pro");
        let shop = at("small-shop", "deepseek-v4-pro");
        let shared = |models: &[ResolvedModel<'_>]| EffortLevels::shared_by(models);
        assert_eq!(shared(&[vendor]), Some(levels(&["low", "high", "max"])));
        assert_eq!(shared(&[vendor, shop]), Some(levels(&["low"])));
        assert_eq!(
            shared(&[vendor, at("plain-shop", "deepseek-v4-pro")]),
            Some(levels(&[]))
        );
        assert_eq!(shared(&[vendor, at("", "unheard-of")]), None);
        assert_eq!(shared(&[]), None);
    }

    /// A listed level is always answered, and the complete lists agree with
    /// the rules for single levels.
    #[test]
    fn all_answers_agree_for_every_listed_model() {
        let mut lists = 0;
        for (provider, id) in catalog::snapshot().names() {
            let model = ModelQuery { provider, id }.resolve();
            assert_eq!(model.id(), id);
            assert!(
                model.evidence().any(|e| e.listed_as.is_some()),
                "{provider} {id}"
            );
            let levels = model.reasoning_efforts();
            for label in crate::facts::EFFORTS {
                let fit = model.effort(label);
                let rule = model.native().effort(label);
                let context = format!("{provider} {id} {label} {fit:?} {rule:?}");
                assert!(
                    !matches!(rule, EffortFit::Listed(_) | EffortFit::Unlisted),
                    "{context}"
                );
                if let Some(native) = model.native().facts().reasoning_efforts {
                    lists += 1;
                    let accepted = rule == EffortFit::Accepted(label);
                    assert_eq!(accepted, native.contains(label), "{context}");
                    assert!(
                        accepted || rule != EffortFit::Unknown || label == "none",
                        "{context}"
                    );
                }
                match (levels, fit) {
                    (None, _) if !model.foreign => assert_eq!(fit, rule, "{context}"),
                    (None, _) => assert_eq!(fit.level(), None, "{context}"),
                    (Some(levels), EffortFit::Accepted(level) | EffortFit::Listed(level)) => {
                        assert_eq!(level, label, "{context}");
                        assert!(levels.value.contains(label) || fit == rule, "{context}");
                    }
                    (Some(levels), _) => assert!(!levels.value.contains(label), "{context}"),
                }
                if fit.level().is_some() {
                    assert_eq!(rule, fit, "only a rule of the vendor confirms: {context}");
                    let listed = levels.is_some_and(|levels| levels.source == Provider);
                    assert!(!model.foreign || listed, "{context}");
                }
            }
            for (limit, native) in [
                (
                    model.context_window(),
                    model.native().facts().context_window,
                ),
                (
                    model.max_input_tokens(),
                    model.native().facts().max_input_tokens,
                ),
                (
                    model.max_output_tokens(),
                    model.native().facts().max_output_tokens,
                ),
            ] {
                assert!(
                    native.is_none_or(|native| limit.unwrap().value <= native),
                    "{provider} {id}"
                );
            }
        }
        assert!(lists > 2_000, "{lists}");
    }
}
