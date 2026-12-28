//! Ordered reasoning configuration carried by Responses input history.

use koaiu_protocol::ReasoningEffort;
use serde::{
    Deserialize, Deserializer,
    de::{self, SeqAccess, Visitor},
};
use serde_json::Value;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ResponsesReasoningUpdate {
    #[default]
    Unchanged,
    Clear,
    Set(ReasoningEffort),
    Persistent,
    Invalid,
}

#[derive(Debug, thiserror::Error)]
#[error(
    "configuration_update.reasoning must specify a supported effort, persistent reasoning or a cleared override"
)]
pub struct InvalidResponsesReasoningUpdate;

impl ResponsesReasoningUpdate {
    #[must_use]
    pub fn from_request(body: &Value) -> Self {
        body.get("input")
            .and_then(Value::as_array)
            .and_then(|items| {
                items
                    .iter()
                    .rev()
                    .map(Self::from_item)
                    .find(|update| *update != Self::Unchanged)
            })
            .unwrap_or(Self::Unchanged)
    }

    #[must_use]
    pub fn from_item(item: &Value) -> Self {
        if item.get("type").and_then(Value::as_str) != Some("configuration_update") {
            return Self::Unchanged;
        }
        Self::configuration(item.get("reasoning"), item.get("text"), item.get("tools"))
    }

    fn configuration(
        reasoning: Option<&Value>,
        text: Option<&Value>,
        tools: Option<&Value>,
    ) -> Self {
        if reasoning.is_some() {
            return Self::from_reasoning(reasoning);
        }
        if text.is_some_and(|v| !v.is_null()) || tools.is_some_and(|v| !v.is_null()) {
            return Self::Unchanged;
        }
        Self::Clear
    }

    /// Persistent reasoning has no fixed effort. Codex uses a distinct wire
    /// spelling that must never be treated as the ordinary 'none' level.
    #[must_use]
    pub fn from_reasoning(value: Option<&Value>) -> Self {
        if let Some(settings) = value.and_then(|v| v.pointer("/experimental/persistent"))
            && !settings.is_null()
        {
            return if settings.get("deadline").and_then(Value::as_str) == Some("24h")
                && value
                    .and_then(|v| v.get("effort"))
                    .is_none_or(Value::is_null)
            {
                Self::Persistent
            } else {
                Self::Invalid
            };
        }
        let value = match value {
            None | Some(Value::Null) => return Self::Clear,
            Some(value) if value.is_object() => value.get("effort"),
            _ => return Self::Invalid,
        };
        match value {
            None | Some(Value::Null) => Self::Clear,
            Some(Value::String(value)) if value.trim().is_empty() => Self::Clear,
            Some(Value::String(value)) if value == "disabled" => Self::Persistent,
            Some(Value::String(value)) => {
                ReasoningEffort::from_request_str(value.trim()).map_or(Self::Invalid, Self::Set)
            }
            _ => Self::Invalid,
        }
    }

    #[must_use]
    pub fn active(body: &Value) -> Self {
        match Self::from_request(body) {
            Self::Unchanged | Self::Clear => Self::from_reasoning(body.get("reasoning")),
            update => update,
        }
    }

    pub fn resolve(
        self,
        baseline: Option<ReasoningEffort>,
    ) -> Result<Option<ReasoningEffort>, InvalidResponsesReasoningUpdate> {
        match self {
            Self::Unchanged | Self::Clear => Ok(baseline),
            Self::Set(effort) => Ok(Some(effort)),
            Self::Persistent => Ok(None),
            Self::Invalid => Err(InvalidResponsesReasoningUpdate),
        }
    }
}

/// A validated pair of edits to the nested and legacy effort fields.
/// Compute against an immutable request and apply to that same request only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[must_use]
pub struct EffortEdits {
    nested: Option<ReasoningEffort>,
    flat: Option<ReasoningEffort>,
}

impl EffortEdits {
    /// Visit both recognized fields before any write. Unknown spellings pass through.
    pub fn map_explicit<E>(
        value: &Value,
        mut resolve: impl FnMut(ReasoningEffort) -> Result<ReasoningEffort, E>,
    ) -> Result<Self, E> {
        let mut resolve_field = |field: Option<&Value>| {
            let Some(original) = field.and_then(Value::as_str) else {
                return Ok(None);
            };
            let Some(effort) = ReasoningEffort::from_request_str(original) else {
                return Ok(None);
            };
            let effective = resolve(effort)?;
            Ok::<_, E>((original != effective.as_str()).then_some(effective))
        };
        Ok(Self {
            nested: resolve_field(value.pointer("/reasoning/effort"))?,
            flat: resolve_field(value.get("reasoning_effort"))?,
        })
    }

    /// Set the native field and keep the other spelling in sync if present.
    pub fn for_target(
        value: &Value,
        dialect: crate::Dialect,
        effort: ReasoningEffort,
    ) -> crate::Result<Self> {
        use crate::Dialect;
        let chat = match dialect {
            Dialect::OpenAiChatCompletions => true,
            Dialect::OpenAiResponses => false,
            _ => {
                return Err(crate::DialectError::UnsupportedPair {
                    from: dialect,
                    to: dialect,
                });
            }
        };
        if !value.is_object()
            || (!chat
                && value
                    .get("reasoning")
                    .is_some_and(|v| !v.is_null() && !v.is_object()))
        {
            return Err(crate::DialectError::UnexpectedShape(
                "reasoning must be an object",
            ));
        }
        let edit = |field: Option<&Value>, required| {
            ((required || field.is_some())
                && field.and_then(Value::as_str) != Some(effort.as_str()))
            .then_some(effort)
        };
        Ok(Self {
            nested: edit(value.pointer("/reasoning/effort"), !chat),
            flat: edit(value.get("reasoning_effort"), chat),
        })
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.nested.is_none() && self.flat.is_none()
    }

    pub fn apply(self, value: &mut Value) {
        if let Some(effort) = self.nested {
            value["reasoning"]["effort"] = effort.as_str().into();
        }
        if let Some(effort) = self.flat {
            value["reasoning_effort"] = effort.as_str().into();
        }
    }
}

/// Replace one configuration's effort, retaining unrelated experimental settings.
pub fn set_fixed_effort(item: &mut Value, effort: ReasoningEffort) {
    let Some(reasoning) = item.get_mut("reasoning").and_then(Value::as_object_mut) else {
        return;
    };
    if let Some(settings) = reasoning
        .get_mut("experimental")
        .and_then(Value::as_object_mut)
        && settings
            .get("persistent")
            .is_some_and(|value| !value.is_null())
    {
        settings.remove("persistent");
        if settings.is_empty() {
            reasoning.remove("experimental");
        }
    }
    reasoning.insert("effort".to_owned(), effort.as_str().into());
}

/// Reads only configuration fields; message content and tool payloads are never retained.
/// The borrowed raw items are supplied by the JSON slice deserializer used for wire evidence.
pub fn deserialize_input_update<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<ResponsesReasoningUpdate, D::Error> {
    struct InputVisitor;
    impl<'de> Visitor<'de> for InputVisitor {
        type Value = ResponsesReasoningUpdate;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Responses input")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            fn deserialize_present<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Option<Value>, D::Error> {
                Value::deserialize(deserializer).map(Some)
            }
            #[derive(Deserialize)]
            struct Item {
                #[serde(rename = "type", default)]
                kind: Value,
                #[serde(default, deserialize_with = "deserialize_present")]
                reasoning: Option<Value>,
                #[serde(default)]
                text: Option<Value>,
                #[serde(default)]
                tools: Option<Value>,
            }
            let mut result = ResponsesReasoningUpdate::Unchanged;
            while let Some(raw) = seq.next_element::<&'de serde_json::value::RawValue>()? {
                if let Ok(item) = serde_json::from_str::<Item>(raw.get())
                    && item.kind.as_str() == Some("configuration_update")
                {
                    let update = ResponsesReasoningUpdate::configuration(
                        item.reasoning.as_ref(),
                        item.text.as_ref(),
                        item.tools.as_ref(),
                    );
                    if update != ResponsesReasoningUpdate::Unchanged {
                        result = update;
                    }
                }
            }
            Ok(result)
        }
        fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok(Self::Value::Unchanged)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(Self::Value::Unchanged)
        }
        fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok(Self::Value::Unchanged)
        }
        fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok(Self::Value::Unchanged)
        }
        fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok(Self::Value::Unchanged)
        }
        fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok(Self::Value::Unchanged)
        }
        fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            while map
                .next_entry::<de::IgnoredAny, de::IgnoredAny>()?
                .is_some()
            {}
            Ok(Self::Value::Unchanged)
        }
    }
    deserializer.deserialize_any(InputVisitor)
}
