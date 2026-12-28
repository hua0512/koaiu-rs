//! Values that describe a model, and where each one comes from.

use std::fmt;
use std::ops::BitAnd;

use serde::de::{DeserializeSeed, Deserializer, SeqAccess, Visitor};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};

/// A kind of input.
#[derive(Clone, Copy, Debug, Eq, PartialEq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
}

const MODALITIES: [(&str, Modality); 4] = [
    ("text", Modality::Text),
    ("image", Modality::Image),
    ("audio", Modality::Audio),
    ("video", Modality::Video),
];

/// Reasoning levels from the weakest to the strongest.
pub(crate) const EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// The input kinds of a model. An empty set means that it takes none of them.
#[derive(Clone, Copy, Default, Eq, PartialEq, Hash)]
pub struct Modalities(u8);

/// The reasoning levels of a model, from `none` to `max`. An empty set means
/// that the model takes no level.
///
/// ```
/// use koaiu_models::EffortLevels;
///
/// let levels = EffortLevels::from_labels(["max", "Extra-High", "low"]).unwrap();
/// assert!(levels.iter().eq(["low", "xhigh", "max"]));
/// assert!(levels.contains("max") && !levels.contains("medium"));
///
/// // Nothing in this list is known, so it says nothing about the model.
/// assert_eq!(EffortLevels::from_labels(["turbo"]), None);
/// assert_eq!(EffortLevels::from_labels([""; 0]), Some(EffortLevels::default()));
/// ```
#[derive(Clone, Copy, Default, Eq, PartialEq, Hash)]
pub struct EffortLevels(u8);

/// The set bits of a list of names. `None` if it has names and all of them are
/// unknown.
fn known_bits<S: AsRef<str>>(
    names: impl IntoIterator<Item = S>,
    bit: fn(&str) -> Option<u8>,
) -> Option<u8> {
    let (mut bits, mut unknown) = (0, false);
    for name in names {
        match bit(name.as_ref()) {
            Some(bit) => bits |= bit,
            None => unknown = true,
        }
    }
    (bits != 0 || !unknown).then_some(bits)
}

fn modality_bit(name: &str) -> Option<u8> {
    let name = name.trim();
    MODALITIES
        .iter()
        .position(|(known, _)| known.eq_ignore_ascii_case(name))
        .map(|index| 1 << index)
}

fn effort_bit(label: &str) -> Option<u8> {
    let label = canonical_effort(label)?;
    EFFORTS
        .iter()
        .position(|known| *known == label)
        .map(|index| 1 << index)
}

/// A level in its usual spelling. Case and separators do not matter.
pub(crate) fn canonical_effort(label: &str) -> Option<&'static str> {
    let letters = || {
        label
            .bytes()
            .filter(|byte| !matches!(byte, b'-' | b'_' | b' ' | b'\t'))
            .map(|byte| byte.to_ascii_lowercase())
    };
    if letters().eq(*b"extrahigh") {
        return Some("xhigh");
    }
    EFFORTS
        .into_iter()
        .find(|known| letters().eq(known.bytes()))
}

impl Modalities {
    /// Read a list of names such as `text` and `image`. `None` if the list has
    /// names and none of them is known.
    pub fn from_names<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> Option<Self> {
        known_bits(names, modality_bit).map(Self)
    }

    #[must_use]
    pub const fn contains(self, modality: Modality) -> bool {
        self.0 & (1 << modality as u8) != 0
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn iter(self) -> impl Iterator<Item = Modality> + Clone {
        MODALITIES
            .into_iter()
            .map(|(_, modality)| modality)
            .filter(move |modality| self.contains(*modality))
    }
}

impl EffortLevels {
    /// Read a list of levels. Case and separators do not matter. `None` if the
    /// list has labels and none of them is known.
    pub fn from_labels<S: AsRef<str>>(labels: impl IntoIterator<Item = S>) -> Option<Self> {
        known_bits(labels, effort_bit).map(Self)
    }

    /// Levels that a vendor module spells correctly.
    pub(crate) fn known(labels: &[&str]) -> Self {
        let bits = labels.iter().copied().filter_map(effort_bit);
        Self(bits.fold(0, |all, bit| all | bit))
    }

    #[must_use]
    pub fn contains(self, label: &str) -> bool {
        effort_bit(label).is_some_and(|bit| self.0 & bit != 0)
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn iter(self) -> impl Iterator<Item = &'static str> + Clone {
        EFFORTS
            .into_iter()
            .enumerate()
            .filter(move |(index, _)| self.0 & (1 << index) != 0)
            .map(|(_, label)| label)
    }
}

/// What both sets contain.
impl BitAnd for Modalities {
    type Output = Self;
    fn bitand(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

/// What both sets contain.
impl BitAnd for EffortLevels {
    type Output = Self;
    fn bitand(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

impl fmt::Debug for Modalities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl fmt::Debug for EffortLevels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl Serialize for Modalities {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

impl Serialize for EffortLevels {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

/// Statements about one model. `None` means that nothing is said about it.
///
/// This is one type for every kind of evidence. Your own facts have it too,
/// see [`ResolvedModel::with_local`](crate::ResolvedModel::with_local). It
/// reads and writes JSON, with the field names used here.
///
/// ```
/// use koaiu_models::Capabilities;
///
/// let facts: Capabilities = serde_json::from_str(
///     r#"{"context_window": 32768, "tools": false, "reasoning_efforts": ["low", "high"]}"#,
/// )?;
/// assert_eq!(facts.context_window, Some(32_768));
/// assert_eq!(facts.tools, Some(false));
/// assert_eq!(facts.structured_output, None);
/// # Ok::<_, serde_json::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct Capabilities {
    /// Tokens of the prompt and the reply together.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// The largest prompt, if it has a limit of its own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_input_tokens: Option<u64>,
    /// The largest reply.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    /// The kinds of input.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "read_modalities"
    )]
    pub input: Option<Modalities>,
    /// Whether the model calls tools.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<bool>,
    /// Whether the reply can be bound to a schema.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_output: Option<bool>,
    /// Whether the model can reason before it answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<bool>,
    /// The reasoning levels that a request can name.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "read_efforts"
    )]
    pub reasoning_efforts: Option<EffortLevels>,
}

impl Capabilities {
    /// Token limits. A limit of zero says nothing.
    pub(crate) fn limits(context: Option<u64>, input: Option<u64>, output: Option<u64>) -> Self {
        Self {
            context_window: context,
            max_input_tokens: input,
            max_output_tokens: output,
            ..Self::default()
        }
        .without_zero_limits()
    }

    pub(crate) fn without_zero_limits(mut self) -> Self {
        for limit in [
            &mut self.context_window,
            &mut self.max_input_tokens,
            &mut self.max_output_tokens,
        ] {
            *limit = limit.filter(|tokens| *tokens > 0);
        }
        self
    }

    /// Whether the model reasons. A list of levels implies it.
    pub(crate) fn states_reasoning(&self) -> Option<bool> {
        self.reasoning.or_else(|| {
            self.reasoning_efforts?
                .iter()
                .any(|level| level != "none")
                .then_some(true)
        })
    }
}

/// Where a [`Fact`] comes from.
///
/// [`Self::is_verified`] is true for what the vendor documents about its own
/// service and for what you state yourself. The others are not proof for the
/// service you asked about.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum FactSource {
    /// You stated it for this model.
    Local,
    /// The service reported it and you passed it on.
    Discovered,
    /// The vendor documents it, and this crate has a rule for it. You asked
    /// about the vendor's own service, or about no service.
    Vendor,
    /// models.dev has it for this service and this model.
    Provider,
    /// models.dev has it for this name. It does not say that the service you
    /// asked about agrees.
    Catalog,
    /// The vendor documents it for its own service, and you asked about
    /// another one. That one can offer the model differently.
    VendorElsewhere,
    /// models.dev only lists the model under a related name, for example
    /// without a date or a tag. This is an estimate.
    Related,
}

impl FactSource {
    #[must_use]
    pub const fn is_verified(self) -> bool {
        matches!(self, Self::Local | Self::Vendor)
    }
}

/// A value and its source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fact<T> {
    pub value: T,
    pub source: FactSource,
}

fn read_modalities<'de, D: Deserializer<'de>>(input: D) -> Result<Option<Modalities>, D::Error> {
    Ok(input
        .deserialize_option(Names(modality_bit))?
        .map(Modalities))
}

fn read_efforts<'de, D: Deserializer<'de>>(input: D) -> Result<Option<EffortLevels>, D::Error> {
    Ok(input
        .deserialize_option(Names(effort_bit))?
        .map(EffortLevels))
}

/// The same for a field whose presence matters, even if it is `null`.
pub(crate) mod present {
    use super::*;

    pub(crate) fn value<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
        input: D,
    ) -> Result<Option<T>, D::Error> {
        T::deserialize(input).map(Some)
    }

    pub(crate) fn modalities<'de, D: Deserializer<'de>>(
        input: D,
    ) -> Result<Option<Option<Modalities>>, D::Error> {
        read_modalities(input).map(Some)
    }

    pub(crate) fn efforts<'de, D: Deserializer<'de>>(
        input: D,
    ) -> Result<Option<Option<EffortLevels>>, D::Error> {
        read_efforts(input).map(Some)
    }
}

/// Reads a list of names, or `null`, into bits without collecting it.
#[derive(Clone, Copy)]
struct Names(fn(&str) -> Option<u8>);

impl<'de> Visitor<'de> for Names {
    type Value = Option<u8>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a list of names")
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: Deserializer<'de>>(self, input: D) -> Result<Self::Value, D::Error> {
        input.deserialize_seq(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut names: A) -> Result<Self::Value, A::Error> {
        let (mut bits, mut unknown) = (0, false);
        while let Some(bit) = names.next_element_seed(Name(self.0))? {
            match bit {
                Some(bit) => bits |= bit,
                None => unknown = true,
            }
        }
        Ok((bits != 0 || !unknown).then_some(bits))
    }
}

struct Name(fn(&str) -> Option<u8>);

impl<'de> DeserializeSeed<'de> for Name {
    type Value = Option<u8>;
    fn deserialize<D: Deserializer<'de>>(self, input: D) -> Result<Self::Value, D::Error> {
        input.deserialize_str(self)
    }
}

impl Visitor<'_> for Name {
    type Value = Option<u8>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a name")
    }
    fn visit_str<E>(self, name: &str) -> Result<Self::Value, E> {
        Ok((self.0)(name))
    }
}
