//! Logical reasoning assembly shared by streaming and buffered Chat conversions.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::{conflict, encoded_len, opaque_reasoning_materials};
use crate::{DialectError, Result};

fn is_plain_text_reasoning_object(value: &Value, text_field: &str) -> bool {
    value.as_object().is_some_and(|object| {
        object.keys().all(|key| {
            matches!(
                key.as_str(),
                "type" | "id" | "index" | "format" | "signature"
            ) || key == text_field
        })
    })
}

fn non_empty_metadata_value<'a>(object: &'a Value, key: &str) -> Option<&'a Value> {
    object
        .get(key)
        .filter(|value| !value.is_null() && !(key == "signature" && value.as_str() == Some("")))
}

#[derive(Debug, Default)]
pub(crate) struct ReasoningAssembler {
    details: Option<Value>,
    retained_bytes: usize,
}

impl ReasoningAssembler {
    pub(crate) fn push(&mut self, details: &Value, text_limit: usize) -> Result<()> {
        match details {
            Value::Array(incoming) => {
                if self.details.is_none() {
                    self.details = Some(Value::Array(Vec::new()));
                }
                for detail in incoming {
                    self.push_one(detail, text_limit)?;
                }
            }
            Value::Null => {}
            value => {
                match &self.details {
                    None => self.details = Some(value.clone()),
                    Some(previous) if previous == value => return Ok(()),
                    Some(_) => return Err(conflict()),
                }
                self.retained_bytes = encoded_len(value);
            }
        }
        check_bounds(self.details.as_ref(), self.retained_bytes, text_limit)
    }

    fn push_one(&mut self, detail: &Value, text_limit: usize) -> Result<()> {
        let Some(Value::Array(values)) = self.details.as_mut() else {
            return Err(conflict());
        };
        let text_field = match detail.get("type").and_then(Value::as_str) {
            Some("reasoning.text") => Some("text"),
            Some("reasoning.summary") => Some("summary"),
            _ => None,
        };
        // Unknown extensions and encrypted blobs remain literal provider values.
        let merge = text_field.and_then(|field| {
            let previous = values.last_mut()?;
            let compatible = previous.get("type") == detail.get("type")
                && ["id", "index", "format"].iter().all(|key| {
                    match (
                        previous.get(key).filter(|v| !v.is_null()),
                        detail.get(key).filter(|v| !v.is_null()),
                    ) {
                        (Some(left), Some(right)) => left == right,
                        _ => true,
                    }
                })
                && is_plain_text_reasoning_object(previous, field)
                && is_plain_text_reasoning_object(detail, field);
            compatible.then_some((previous, field))
        });
        if let Some((previous, field)) = merge {
            let object = previous.as_object_mut().expect("object checked");
            if let Some(text) = detail.get(field).filter(|value| !value.is_null()) {
                let text = text.as_str().ok_or_else(conflict)?;
                if object
                    .get("signature")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
                    && !text.is_empty()
                {
                    return Err(conflict());
                }
                let retained = object
                    .entry(field)
                    .or_insert_with(|| Value::String(String::new()));
                let Value::String(retained) = retained else {
                    return Err(conflict());
                };
                // Escaped JSON overhead is counted without serializing accumulated text.
                self.retained_bytes = self
                    .retained_bytes
                    .saturating_add(encoded_len(text).saturating_sub(2));
                retained.push_str(text);
            }
            for key in ["id", "index", "format", "signature"] {
                if let Some(value) = non_empty_metadata_value(detail, key) {
                    if let Some(existing) = object.get(key).filter(|value| {
                        !value.is_null() && !(key == "signature" && value.as_str() == Some(""))
                    }) {
                        if existing != value {
                            return Err(conflict());
                        }
                    } else {
                        self.retained_bytes = self
                            .retained_bytes
                            .saturating_add(key.len() + encoded_len(value) + 4);
                        object.insert(key.to_owned(), value.clone());
                    }
                }
            }
        } else {
            self.retained_bytes = self.retained_bytes.saturating_add(encoded_len(detail) + 1);
            values.push(detail.clone());
        }
        check_bounds(self.details.as_ref(), self.retained_bytes, text_limit)
    }

    pub(crate) fn finish(self) -> Result<Option<Value>> {
        if let Some(details) = &self.details {
            validate_opaque(details)?;
        }
        Ok(self.details)
    }
}

fn check_bounds(details: Option<&Value>, retained_bytes: usize, text_limit: usize) -> Result<()> {
    if retained_bytes > text_limit {
        return Err(DialectError::ReasoningLimit {
            resource: "retained_bytes",
            observed: retained_bytes,
            limit: text_limit,
        });
    }
    if let Some(Value::Array(values)) = details
        && values.len() > koaiu_protocol::MAX_OPAQUE_REASONING_MATERIALS
    {
        return Err(DialectError::ReasoningLimit {
            resource: "logical_blocks",
            observed: values.len(),
            limit: koaiu_protocol::MAX_OPAQUE_REASONING_MATERIALS,
        });
    }
    Ok(())
}

fn validate_opaque(details: &Value) -> Result<()> {
    let bytes: usize = opaque_reasoning_materials(details).map(encoded_len).sum();
    if bytes > koaiu_protocol::MAX_OPAQUE_REASONING_BYTES {
        return Err(DialectError::ReasoningLimit {
            resource: "replay_bytes",
            observed: bytes,
            limit: koaiu_protocol::MAX_OPAQUE_REASONING_BYTES,
        });
    }
    Ok(())
}

pub(crate) fn validate_reasoning_details(details: &Value, text_limit: usize) -> Result<()> {
    check_bounds(Some(details), encoded_len(details), text_limit)?;
    validate_opaque(details)
}

pub(crate) fn display_text(value: &Value) -> String {
    let values = value
        .as_array()
        .map_or_else(|| std::slice::from_ref(value), Vec::as_slice);
    values
        .iter()
        .filter_map(|detail| match detail.get("type").and_then(Value::as_str) {
            Some("reasoning.text") => detail.get("text")?.as_str(),
            Some("reasoning.summary") => detail.get("summary")?.as_str(),
            _ => None,
        })
        .collect()
}

/// Native Chat retains its wire shape while emitting completed replay units once.
#[derive(Debug, Default)]
pub(crate) struct ChatReasoningStream {
    text_limit: usize,
    choices: BTreeMap<u64, ReasoningAssembler>,
    completed: BTreeSet<u64>,
    retained_bytes: usize,
    template: Value,
    pub(crate) finished: bool,
}

impl ChatReasoningStream {
    pub(crate) fn new(text_limit: usize) -> Self {
        Self {
            text_limit,
            ..Self::default()
        }
    }

    #[must_use]
    pub(crate) fn has_pending(&self) -> bool {
        !self.choices.is_empty()
    }

    pub(crate) fn push(
        &mut self,
        mut event: crate::sse::SseEvent,
    ) -> Result<Vec<crate::sse::SseEvent>> {
        if self.finished {
            return Ok(Vec::new());
        }
        if self.has_pending()
            || event
                .data
                .get("choices")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .any(|choice| choice.pointer("/delta/reasoning_details").is_some())
        {
            self.template = event.data.clone();
        }
        let mut completed = Vec::new();
        for choice in event
            .data
            .get_mut("choices")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            let index = choice.get("index").and_then(Value::as_u64).unwrap_or(0);
            if index >= 128 {
                if choice.pointer("/delta/reasoning_details").is_none() {
                    continue;
                }
                return Err(DialectError::ReasoningLimit {
                    resource: "choice_index",
                    observed: usize::try_from(index).unwrap_or(usize::MAX),
                    limit: 127,
                });
            }
            if let Some(delta) = choice.get_mut("delta").and_then(Value::as_object_mut)
                && let Some(details) = delta.remove("reasoning_details")
            {
                if self.completed.contains(&index) {
                    return Err(conflict());
                }
                let text = display_text(&details);
                if !text.is_empty()
                    && !["reasoning", "reasoning_content"].iter().any(|field| {
                        delta
                            .get(*field)
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.is_empty())
                    })
                {
                    delta.insert("reasoning_content".to_owned(), text.into());
                }
                let assembler = self.choices.entry(index).or_default();
                let before = assembler.retained_bytes;
                assembler.push(&details, self.text_limit)?;
                self.retained_bytes = self
                    .retained_bytes
                    .saturating_add(assembler.retained_bytes.saturating_sub(before));
                if self.retained_bytes > self.text_limit {
                    return Err(DialectError::ReasoningLimit {
                        resource: "retained_bytes",
                        observed: self.retained_bytes,
                        limit: self.text_limit,
                    });
                }
            }
            if choice
                .get("finish_reason")
                .is_some_and(|value| !value.is_null())
            {
                self.completed.insert(index);
                if let Some(assembler) = self.choices.remove(&index) {
                    self.retained_bytes =
                        self.retained_bytes.saturating_sub(assembler.retained_bytes);
                    if let Some(details) = assembler.finish()? {
                        completed.push(json!({"index": index, "delta": {"reasoning_details": details}, "finish_reason": null}));
                    }
                }
            }
        }
        let mut out = Vec::new();
        if !completed.is_empty() {
            let mut metadata = self.template.clone();
            metadata
                .as_object_mut()
                .expect("Chat event object")
                .remove("usage");
            metadata["choices"] = completed.into();
            out.push(crate::sse::SseEvent {
                event: None,
                data: metadata,
            });
        }
        out.push(event);
        Ok(out)
    }

    pub(crate) fn finish(&mut self) -> Result<Vec<crate::sse::SseEvent>> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        let mut choices = Vec::new();
        for (index, assembler) in std::mem::take(&mut self.choices) {
            if let Some(details) = assembler.finish()? {
                choices.push(json!({"index": index, "delta": {"reasoning_details": details}, "finish_reason": null}));
            }
        }
        if choices.is_empty() {
            return Ok(Vec::new());
        }
        self.template
            .as_object_mut()
            .expect("Chat event object")
            .remove("usage");
        self.template["choices"] = choices.into();
        Ok(vec![crate::sse::SseEvent {
            event: None,
            data: std::mem::take(&mut self.template),
        }])
    }
}
