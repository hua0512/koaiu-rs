//! Check the replay state of a request against the host's own records.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    ops::ControlFlow,
};

use bytes::Bytes;
use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

use super::{
    ReplayMaterialRef,
    chat_gemini::{CHAT_GEMINI_SIG_MARK, clean_chat_signatures, is_same_signer_signature},
    gemini_signature_keys, parse_chat_signed_id,
    preflight::{
        clean_chat_details, clean_gemini, clean_messages, clean_responses, drop_item_ids,
        unrecoverable_compaction, visit_required_materials,
    },
    signed_ids::{self, Rename, SignedIds},
    visit_request_replay_materials,
};
use crate::{Dialect, DialectError, Result, translate::RequestInput};

/// Signatures and encrypted state that a client sent back in its history.
///
/// Such material only works with the account that issued it, and a client can
/// send anything. Read a request, look up each material in your records, then
/// remove what you do not vouch for and convert the result.
///
/// ```
/// use std::{collections::HashSet, ops::ControlFlow};
/// use bytes::Bytes;
/// use koaiu_dialect::{
///     Dialect, DialectPair, RequestOptions,
///     reasoning::{ReplayMaterialRef, ReplayTrust, RequestReplay},
/// };
///
/// let body = Bytes::from_static(br#"{"model":"m","max_tokens":9,"messages":[
///     {"role":"user","content":"hi"},
///     {"role":"assistant","content":[
///         {"type":"thinking","thinking":"a","signature":"ours"},
///         {"type":"thinking","thinking":"b","signature":"theirs"},
///         {"type":"text","text":"hello"}]},
///     {"role":"user","content":"go on"}]}"#);
/// let mut replay = RequestReplay::read(&body, Dialect::AnthropicMessages).unwrap();
///
/// // A real host stores a digest of this, with the account that issued it.
/// let record = |material: ReplayMaterialRef<'_>| serde_json::to_string(&material).unwrap();
/// let issued = HashSet::from([record(ReplayMaterialRef::AnthropicThinkingSignature("ours"))]);
///
/// // Collect what to look up.
/// let mut seen = Vec::new();
/// let _ = replay.visit(|material| {
///     seen.push(record(material));
///     ControlFlow::<()>::Continue(())
/// }).unwrap();
/// assert_eq!(seen.len(), 2);
///
/// // Compare the whole record. A part of it proves nothing.
/// let is_ours = |material: ReplayMaterialRef<'_>| issued.contains(&record(material));
/// let report = replay.clean(ReplayTrust::new(is_ours)).unwrap();
/// assert_eq!(report.removed, 1);
///
/// let pair = DialectPair {
///     client: Dialect::AnthropicMessages,
///     upstream: Dialect::AnthropicMessages,
/// };
/// let sent = pair.request_with_options(replay, &RequestOptions::default()).unwrap();
/// assert!(!std::str::from_utf8(sent.body()).unwrap().contains("theirs"));
/// ```
///
/// A body without replay fields is not parsed. An unchanged body keeps its
/// original bytes. There is one exception. If a JSON object repeats a key, the
/// last value counts, and the body is written again with that value alone.
/// Otherwise the upstream could read a value that was never checked. Repeated
/// keys in tool arguments and definitions do not matter here.
pub struct RequestReplay<'a> {
    dialect: Dialect,
    body: Body<'a>,
}

enum Body<'a> {
    /// Holds no replay field, so it was not parsed.
    Wire(&'a Bytes),
    /// `wire` is the same body until the first change.
    Parsed {
        wire: Option<&'a Bytes>,
        value: Value,
        /// An object repeated a key, so `value` replaces the original bytes.
        is_ambiguous: bool,
    },
}

/// What [`RequestReplay::clean`] did.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct ReplayCleaning {
    /// Signatures, encrypted fields and linked blocks that were removed.
    pub removed: usize,
    /// Whether the body differs from the input. It can change without a
    /// removal, for example when a call has a redundant bypass marker or an
    /// object repeated a key.
    pub changed: bool,
}

/// The history cannot continue without state that the host does not vouch
/// for. See [`UnrecoverableReason`].
///
/// Route the request to the issuer of [`Self::material`], or reject it.
#[derive(Clone, thiserror::Error)]
#[error("{reason}")]
pub struct UnrecoverableHistory {
    reason: UnrecoverableReason,
    material: Option<Value>,
}

/// Why foreign state cannot be removed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum UnrecoverableReason {
    /// A Responses compaction without a plaintext summary is the only form of
    /// the history that it replaced.
    #[error("the history depends on encrypted state that this upstream cannot read")]
    Compaction,
    /// An ID carries a signature and refers to a call or item that is not in
    /// the request, or that is not certain. Without the signature it would be
    /// another ID, and the link would be lost.
    #[error("an ID with a signature from elsewhere refers to nothing certain in this request")]
    UnresolvedId,
}

impl UnrecoverableHistory {
    #[must_use]
    pub const fn reason(&self) -> UnrecoverableReason {
        self.reason
    }

    /// The missing state, to look up its issuer. `None` if it is malformed.
    #[must_use]
    pub fn material(&self) -> Option<ReplayMaterialRef<'_>> {
        self.material.as_ref().map(ReplayMaterialRef::Borrowed)
    }
}

/// The host's decision about the replay state of one request. It is used up
/// by [`RequestReplay::clean`], because another attempt can go to an upstream
/// with another set of issued signatures.
pub struct ReplayTrust<'a> {
    keep: Box<dyn FnMut(ReplayMaterialRef<'_>) -> bool + 'a>,
    gemini_signatures: Option<&'a HashMap<String, String>>,
}

impl<'a> ReplayTrust<'a> {
    /// `keep` returns whether the upstream of this attempt issued a material.
    /// It is asked about the materials that [`RequestReplay::visit`] shows. If
    /// one carrier holds several, it stays only if all of them do. An ID that
    /// occurs several times is one carrier.
    ///
    /// Compare a whole material with your records, for example by a digest of
    /// its serialized form. Its fields come from the client.
    #[must_use]
    pub fn new(keep: impl FnMut(ReplayMaterialRef<'_>) -> bool + 'a) -> Self {
        Self {
            keep: Box::new(keep),
            gemini_signatures: None,
        }
    }

    /// Remove all replay state, for an upstream that issued none of it.
    #[must_use]
    pub fn none() -> Self {
        Self::new(|_| false)
    }

    /// Also accept the stored Gemini signatures of this upstream and the
    /// references to them, by the keys from
    /// [`RequestReplay::gemini_signature_keys`]. `keep` is not asked about
    /// those.
    #[must_use]
    pub fn with_gemini_signatures(mut self, signatures: &'a HashMap<String, String>) -> Self {
        self.gemini_signatures = Some(signatures);
        self
    }

    /// Whether the host vouches for everything in one carrier.
    pub(super) fn keeps(&mut self, material: &ReplayMaterialRef<'_>) -> bool {
        material
            .visit_opaque_materials(|entry| {
                let is_stored = self.gemini_signatures.is_some_and(|known| match &entry {
                    ReplayMaterialRef::GeminiSignature(signature) => {
                        is_same_signer_signature(known, signature)
                    }
                    ReplayMaterialRef::GeminiSignatureKey(key) => known.contains_key(*key),
                    _ => false,
                });
                if is_stored || (self.keep)(entry) {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            })
            .is_continue()
    }
}

impl<'a> RequestReplay<'a> {
    /// Read a request in the client's format. Pass `&Bytes`, or an owned
    /// `Value` that you have already parsed or edited.
    ///
    /// Fails only if a body that seems to have replay fields is not JSON.
    pub fn read(body: impl Into<RequestInput<'a>>, dialect: Dialect) -> Result<Self> {
        let body = match body.into() {
            RequestInput::Parsed(value) => Body::Parsed {
                wire: None,
                value,
                is_ambiguous: false,
            },
            RequestInput::Wire(wire) if may_hold_replay(wire, dialect) => parse(wire, dialect)?,
            RequestInput::Wire(wire) => Body::Wire(wire),
        };
        Ok(Self { dialect, body })
    }

    fn value(&self) -> Option<&Value> {
        match &self.body {
            Body::Wire(_) => None,
            Body::Parsed { value, .. } => Some(value),
        }
    }

    /// Visit each material that needs proof of its origin, in wire order.
    /// Return a break value to stop early. Fails if a carrier is malformed.
    /// [`Self::clean`] still works then and removes such a carrier.
    pub fn visit<B>(
        &self,
        mut visit: impl FnMut(ReplayMaterialRef<'_>) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>> {
        let Some(value) = self.value() else {
            return Ok(ControlFlow::Continue(()));
        };
        visit_request_replay_materials(value, self.dialect, &mut |material| {
            Ok(material.visit_opaque_materials(&mut visit))
        })
    }

    /// Visit only the material that the history cannot do without. An
    /// upstream that did not issue it makes [`Self::clean`] fail, so use this
    /// to choose an upstream first.
    pub fn visit_required<B>(
        &self,
        mut visit: impl FnMut(ReplayMaterialRef<'_>) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        let Some(value) = self.value() else {
            return ControlFlow::Continue(());
        };
        if self.dialect == Dialect::OpenAiResponses {
            visit_required_materials(value, &mut visit)?;
        }
        if let Some(ids) = SignedIds::find(value, self.dialect) {
            for id in ids.fixed() {
                if let Some(material) = parse_chat_signed_id(id).material() {
                    visit(material)?;
                }
            }
        }
        ControlFlow::Continue(())
    }

    /// Keys of the stored Gemini signatures that a request refers to, newest
    /// first and without duplicates. A signature sent in full has a key too.
    /// Pass the ones you resolve for the chosen upstream to
    /// [`ReplayTrust::with_gemini_signatures`] and to
    /// [`RequestOptions::with_resolved_gemini_signatures`](crate::RequestOptions::with_resolved_gemini_signatures).
    #[must_use]
    pub fn gemini_signature_keys(&self) -> Vec<String> {
        self.value()
            .map(|value| gemini_signature_keys(value, self.dialect))
            .unwrap_or_default()
    }

    /// Remove everything that `trust` does not accept.
    ///
    /// Visible text, calls, their arguments and order stay. A signature is
    /// removed from its parent where the format allows that. A call ID that
    /// carries one becomes the plain ID, in the call and in its results. If
    /// that ID is taken, it gets a number. Other IDs stay. A Messages
    /// thinking block goes as a whole, because its signature covers its text.
    /// The first call of a GenerateContent turn receives Google's bypass
    /// marker if its signature was removed.
    ///
    /// On an error nothing has changed.
    pub fn clean(
        &mut self,
        mut trust: ReplayTrust<'_>,
    ) -> std::result::Result<ReplayCleaning, UnrecoverableHistory> {
        let Body::Parsed {
            wire,
            value,
            is_ambiguous,
        } = &mut self.body
        else {
            return Ok(ReplayCleaning::default());
        };
        let trust = &mut trust;
        // Everything that can fail comes before the first change.
        if self.dialect == Dialect::OpenAiResponses
            && let Some(material) = unrecoverable_compaction(value, trust)
        {
            return Err(UnrecoverableHistory {
                reason: UnrecoverableReason::Compaction,
                material,
            });
        }
        let (renames, removed_from_ids) = plan_renames(value, self.dialect, trust)?;
        signed_ids::apply(value, renames);
        let (removed, changed) = match self.dialect {
            Dialect::OpenAiResponses => {
                let removed = clean_responses(value, trust);
                (removed, removed > 0)
            }
            Dialect::AnthropicMessages => {
                let removed = clean_messages(value, trust);
                (removed, removed > 0)
            }
            Dialect::OpenAiChatCompletions => {
                let removed =
                    clean_chat_details(value, trust) + clean_chat_signatures(value, trust);
                (removed, removed > 0)
            }
            Dialect::GeminiGenerateContent => {
                let report = clean_gemini(value, trust);
                (report.cleaned, report.mutated)
            }
            _ => (0, false),
        };
        let removed = removed + removed_from_ids;
        let changed = changed || removed_from_ids > 0 || std::mem::take(is_ambiguous);
        if changed {
            *wire = None;
        }
        Ok(ReplayCleaning { removed, changed })
    }

    /// Remove the `id` and `status` of Responses input items, which only the
    /// account that issued them can resolve. Links by `call_id` and the
    /// targets of an `item_reference` stay, and so does the status of a call
    /// that is `incomplete`. Returns how many items changed.
    pub fn drop_item_ids(&mut self) -> Result<usize> {
        if self.dialect != Dialect::OpenAiResponses {
            return Ok(0);
        }
        if let Body::Wire(bytes) = self.body {
            if bytes.is_empty() {
                return Ok(0);
            }
            self.body = parse(bytes, self.dialect)?;
        }
        let Body::Parsed { wire, value, .. } = &mut self.body else {
            return Ok(0);
        };
        let changed = drop_item_ids(value);
        if changed > 0 {
            *wire = None;
        }
        Ok(changed)
    }
}

/// Pass the request on without another parse, or with its original bytes if
/// nothing changed.
impl<'a> From<RequestReplay<'a>> for RequestInput<'a> {
    fn from(replay: RequestReplay<'a>) -> Self {
        match replay.body {
            Body::Wire(wire)
            | Body::Parsed {
                wire: Some(wire), ..
            } => Self::Wire(wire),
            Body::Parsed { value, .. } => Self::Parsed(value),
        }
    }
}

/// Decide about all signed IDs at once, without a change.
fn plan_renames(
    value: &Value,
    dialect: Dialect,
    trust: &mut ReplayTrust<'_>,
) -> std::result::Result<(Vec<Rename>, usize), UnrecoverableHistory> {
    let Some(ids) = SignedIds::find(value, dialect) else {
        return Ok((Vec::new(), 0));
    };
    let is_foreign = |id: &&str| {
        let parsed = parse_chat_signed_id(id);
        let material = parsed.material();
        material.is_some_and(|material| !trust.keeps(&material))
    };
    let foreign: HashSet<&str> = ids.distinct().filter(is_foreign).collect();
    match ids.fixed().iter().find(|id| foreign.contains(**id)) {
        Some(id) => Err(UnrecoverableHistory {
            reason: UnrecoverableReason::UnresolvedId,
            material: signed_ids::material_of(id),
        }),
        None => Ok(ids.rename(|id| foreign.contains(id))),
    }
}

fn parse(wire: &Bytes, dialect: Dialect) -> Result<Body<'_>> {
    let mut is_ambiguous = false;
    let mut json = serde_json::Deserializer::from_slice(wire);
    let seed = UniqueKeys {
        dialect,
        repeats: Some(&mut is_ambiguous),
    };
    let value = seed
        .deserialize(&mut json)
        .and_then(|value| json.end().map(|()| value))
        .map_err(|_| DialectError::InvalidJson("request"))?;
    Ok(Body::Parsed {
        wire: (!is_ambiguous).then_some(wire),
        value,
        is_ambiguous,
    })
}

/// Builds the same [`Value`] as `serde_json` and notices repeated keys.
struct UniqueKeys<'a> {
    dialect: Dialect,
    /// `None` inside of tool arguments and definitions. They hold no replay
    /// state, and a model or client can write anything there.
    repeats: Option<&'a mut bool>,
}

impl UniqueKeys<'_> {
    fn inner(&mut self, key: &str) -> UniqueKeys<'_> {
        let is_payload = matches!(key, "tools" | "arguments" | "args" | "parameters")
            || key == "input" && self.dialect == Dialect::AnthropicMessages;
        UniqueKeys {
            dialect: self.dialect,
            repeats: self.repeats.as_deref_mut().filter(|_| !is_payload),
        }
    }
}

impl<'de> DeserializeSeed<'de> for UniqueKeys<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, json: D) -> std::result::Result<Value, D::Error> {
        json.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for UniqueKeys<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> std::result::Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Value, E> {
        Ok(value.into())
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Value, E> {
        Ok(value.into())
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Value, E> {
        Ok(value.into())
    }

    fn visit_f64<E: serde::de::Error>(self, value: f64) -> std::result::Result<Value, E> {
        let number = Number::from_f64(value);
        number.map(Value::Number).ok_or_else(|| E::custom("number"))
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Value, E> {
        Ok(value.into())
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Value, E> {
        Ok(value.into())
    }

    fn visit_seq<A: SeqAccess<'de>>(
        mut self,
        mut items: A,
    ) -> std::result::Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = items.next_element_seed(self.inner(""))? {
            values.push(value);
        }
        Ok(Value::Array(values))
    }

    fn visit_map<A: MapAccess<'de>>(
        mut self,
        mut fields: A,
    ) -> std::result::Result<Value, A::Error> {
        let mut object = Map::new();
        while let Some(key) = fields.next_key::<String>()? {
            let value = fields.next_value_seed(self.inner(&key))?;
            if object.insert(key, value).is_some()
                && let Some(repeats) = &mut self.repeats
            {
                **repeats = true;
            }
        }
        Ok(Value::Object(object))
    }
}

/// Look for the names of replay fields without parsing. Text that quotes such
/// a name only costs a parse. A name can be spelled with escapes, so an
/// escaped ASCII letter or underscore counts as a possible name.
fn may_hold_replay(body: &[u8], dialect: Dialect) -> bool {
    let names: &[&str] = match dialect {
        Dialect::OpenAiResponses => &[
            "encrypted_content",
            "encrypted_function_args",
            "thought_signature",
            "reasoning_details",
            CHAT_GEMINI_SIG_MARK,
        ],
        Dialect::OpenAiChatCompletions => &[
            "reasoning_details",
            CHAT_GEMINI_SIG_MARK,
            "thought_signature",
        ],
        // `thought_signature` ends with `signature`.
        Dialect::AnthropicMessages => &[
            "signature",
            "redacted_thinking",
            "reasoning_details",
            CHAT_GEMINI_SIG_MARK,
        ],
        Dialect::GeminiGenerateContent => &[
            "thoughtSignature",
            "thought_signature",
            CHAT_GEMINI_SIG_MARK,
        ],
        _ => return false,
    };
    names
        .iter()
        .any(|name| memchr::memmem::find(body, name.as_bytes()).is_some())
        || memchr::memmem::find_iter(body, br"\u00")
            .any(|at| matches!(body.get(at + 4), Some(b'4'..=b'7')))
}

redacted_debug!(RequestReplay<'_>, ReplayTrust<'_>, UnrecoverableHistory);
