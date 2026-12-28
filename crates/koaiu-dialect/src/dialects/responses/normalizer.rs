//! Native OpenAI Responses envelope and terminal-output normalizers.

use std::collections::BTreeMap;

use serde_json::Value;

use super::terminal::ResponsesTerminalKind;
use crate::sse::SseEvent;

/// Restores caller-supplied `instructions` when an upstream echoes a provider override.
#[derive(Clone, Default, Eq, PartialEq)]
pub enum InstructionsEcho {
    #[default]
    Unchanged,
    Omitted,
    Original(std::sync::Arc<Value>),
}

impl InstructionsEcho {
    fn restore(&self, response: &mut serde_json::Map<String, Value>) -> bool {
        let Some(echo) = response.get_mut("instructions") else {
            return false;
        };
        match self {
            Self::Unchanged => false,
            Self::Original(value) if echo == value.as_ref() => false,
            Self::Original(value) => {
                echo.clone_from(value.as_ref());
                true
            }
            Self::Omitted => {
                response.remove("instructions");
                true
            }
        }
    }
}

/// Fills absent Responses timestamps without replacing provider-owned values.
/// One instance belongs to one response, including every event of a WS turn.
#[derive(Default)]
pub struct ResponsesMetadataNormalizer {
    created_at: Option<u64>,
    fallback_created_at: Option<u64>,
    instructions_echo: InstructionsEcho,
}

impl ResponsesMetadataNormalizer {
    /// Uses the request-start time when the provider supplies no timestamp.
    #[must_use]
    pub fn new(fallback_created_at: Option<u64>) -> Self {
        Self {
            created_at: None,
            fallback_created_at,
            instructions_echo: InstructionsEcho::Unchanged,
        }
    }

    #[must_use]
    pub fn with_instructions_echo(mut self, echo: InstructionsEcho) -> Self {
        self.instructions_echo = echo;
        self
    }

    /// Repairs a lifecycle envelope; non-Responses events are unchanged.
    pub fn observe_event(
        &mut self,
        value: &mut serde_json::Value,
        event_name: Option<&str>,
    ) -> bool {
        let event_type = value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .or(event_name);
        if !event_type.is_some_and(|kind| kind.starts_with("response.")) {
            return false;
        }
        let Some(response) = value.get_mut("response") else {
            return false;
        };
        self.repair_response(response, false)
    }

    pub(crate) fn repair_response(
        &mut self,
        value: &mut serde_json::Value,
        require_object: bool,
    ) -> bool {
        let Some(response) = value.as_object_mut() else {
            return false;
        };
        match response.get("object").and_then(serde_json::Value::as_str) {
            Some("response") => {}
            None if !require_object && !response.contains_key("object") => {}
            _ => return false,
        }
        let changed = self.instructions_echo.restore(response);
        if let Some(timestamp) = response.get("created_at")
            && !timestamp.is_null()
        {
            if self.created_at.is_none() {
                self.created_at = json_timestamp_u64(timestamp);
            }
            return changed;
        }
        let timestamp = *self
            .created_at
            .get_or_insert_with(|| self.fallback_created_at.unwrap_or_else(unix_timestamp));
        response.insert("created_at".to_owned(), timestamp.into());
        true
    }
}

/// Rewrite the legacy `response.done` terminal into the canonical
/// `response.completed` or `response.incomplete` shape before a
/// Responses-aware machine consumes it.
pub(crate) fn normalize_responses_done_terminal(event: &mut SseEvent) {
    let name = event.event.as_deref();
    let kind = event.data.get("type").and_then(Value::as_str).or(name);
    if kind != Some("response.done") {
        return;
    }
    let kind = match ResponsesTerminalKind::read(name, &event.data) {
        Some(ResponsesTerminalKind::Completed) => "response.completed",
        Some(ResponsesTerminalKind::Incomplete) => "response.incomplete",
        // It failed, or it is not the end.
        _ => return,
    };
    event.data["type"] = kind.into();
    event.event = Some(kind.to_owned());
}

pub(crate) fn json_timestamp_u64(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        value
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0 && *v <= u64::MAX as f64)
            .map(|v| v as u64)
    })
}

pub(crate) fn unix_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// The reason on a terminal event whose output cannot be put back in full.
pub(super) const LOST_OUTPUT: &str = "incomplete_output";
const MAX_RESPONSES_DONE_ITEMS: usize = 256;
const MAX_RESPONSES_DONE_ITEM_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
pub struct ResponsesTerminalOutputNormalizer {
    items: BTreeMap<usize, RetainedOutputItem>,
    completed_arguments: BTreeMap<usize, (Option<String>, String)>,
    observed_items: u64,
    retained_bytes: usize,
    emitted_output: bool,
}

#[derive(Debug)]
struct RetainedOutputItem {
    value: Value,
    size: usize,
    complete: bool,
    ambiguous: bool,
}

fn retained_index(event: &Value) -> Option<usize> {
    usize::try_from(event.get("output_index")?.as_u64()?)
        .ok()
        .filter(|index| *index < MAX_RESPONSES_DONE_ITEMS)
}

impl ResponsesTerminalOutputNormalizer {
    /// Whether this normalizer has already observed visible emitted output.
    #[must_use]
    pub(crate) fn has_emitted_output(&self) -> bool {
        self.emitted_output
    }

    /// Mark visible non-whitespace output as emitted (used by the zero-DOM fast path).
    pub(crate) fn mark_emitted_output(&mut self) {
        self.emitted_output = true;
    }

    /// Whether `observed_items` has already saturated at `u64::MAX`.
    #[must_use]
    pub(crate) fn observed_items_saturated(&self) -> bool {
        self.observed_items == u64::MAX
    }

    /// Record the `output_index` of a `response.function_call_arguments.delta`
    /// or `response.custom_tool_call_input.delta` event without allocating a
    /// full `serde_json::Value`.
    pub(crate) fn observe_tool_delta_output_index(&mut self, output_index: Option<u64>) {
        let count = output_index.map_or(u64::MAX, |n| n.saturating_add(1));
        self.observed_items = self.observed_items.max(count);
    }

    /// Retains bounded completed items/arguments and repairs missing terminal output.
    ///
    /// Returns `true` only when the supplied terminal event was changed.
    pub fn observe(&mut self, event: &mut serde_json::Value) -> bool {
        if matches!(
            event.get("type").and_then(serde_json::Value::as_str),
            Some("response.output_text.delta" | "response.refusal.delta")
        ) && event
            .get("delta")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|text| !text.trim().is_empty())
        {
            self.emitted_output = true;
        }
        let kind = event.get("type").and_then(Value::as_str);
        if matches!(
            kind,
            Some(
                "response.output_item.done"
                    | "response.function_call_arguments.done"
                    | "response.function_call_arguments.delta"
                    | "response.custom_tool_call_input.done"
                    | "response.custom_tool_call_input.delta"
            )
        ) || (kind == Some("response.output_item.added")
            && matches!(
                event.pointer("/item/type").and_then(Value::as_str),
                Some("function_call" | "custom_tool_call")
            ))
        {
            let count = event
                .get("output_index")
                .and_then(Value::as_u64)
                .map_or(u64::MAX, |n| n.saturating_add(1));
            self.observed_items = self.observed_items.max(count);
        }
        match event.get("type").and_then(serde_json::Value::as_str) {
            Some("response.output_item.added") => {
                if matches!(
                    event.pointer("/item/type").and_then(Value::as_str),
                    Some("function_call" | "custom_tool_call")
                ) {
                    self.retain_item(event, false);
                }
                false
            }
            Some(
                "response.function_call_arguments.done" | "response.custom_tool_call_input.done",
            ) => {
                let field = if kind == Some("response.custom_tool_call_input.done") {
                    "input"
                } else {
                    "arguments"
                };
                if let Some(index) = retained_index(event)
                    && let Some(payload) = event
                        .get(field)
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                {
                    let id = event.get("item_id").and_then(Value::as_str);
                    let bytes = payload.len().saturating_add(id.map_or(0, str::len));
                    if let Some((prior_id, prior)) = self.completed_arguments.get_mut(&index) {
                        if prior_id.as_deref() != id || prior != payload {
                            prior.clear();
                        }
                    } else if self.retained_bytes.saturating_add(bytes)
                        <= MAX_RESPONSES_DONE_ITEM_BYTES
                    {
                        self.retained_bytes += bytes;
                        self.completed_arguments
                            .insert(index, (id.map(str::to_owned), payload.to_owned()));
                    }
                }
                false
            }
            Some("response.output_item.done") => {
                self.emitted_output |= event
                    .get("item")
                    .is_some_and(super::terminal::responses_item_has_output);
                self.retain_item(event, true);
                false
            }
            Some(
                "response.completed"
                | "response.done"
                | "response.incomplete"
                | "response.cancelled"
                | "response.canceled"
                | "response.failed",
            ) if ResponsesTerminalKind::read(None, event).is_some() => {
                let repaired = self.repair_terminal(event);
                super::terminal::normalize_responses_completion(event, self.emitted_output)
                    || repaired
            }
            _ => false,
        }
    }

    fn retain_item(&mut self, event: &Value, complete: bool) {
        let Some(item) = event.get("item").filter(|item| item.is_object()) else {
            return;
        };
        let Some(index) = retained_index(event) else {
            return;
        };
        let mut old = self.items.get_mut(&index);
        if let Some(old) = old.as_deref_mut() {
            if old.complete == complete {
                // A repeated index is safe to replay only when it identifies the same item.
                old.ambiguous |= old.value.get("id") != item.get("id")
                    || old.value.get("call_id") != item.get("call_id")
                    || (complete && old.value != *item);
                return;
            }
            if old.complete {
                return;
            }
        }
        let Ok(size) = crate::json_serialized_len(item) else {
            return;
        };
        let total = self.retained_bytes - old.map_or(0, |old| old.size);
        if total.saturating_add(size) > MAX_RESPONSES_DONE_ITEM_BYTES {
            return;
        }
        self.retained_bytes = total + size;
        self.items.insert(
            index,
            RetainedOutputItem {
                value: item.clone(),
                size,
                complete,
                ambiguous: false,
            },
        );
    }

    fn arguments_for(&self, index: usize, item: &Value) -> Option<&str> {
        let (id, arguments) = self.completed_arguments.get(&index)?;
        if arguments.is_empty()
            || id
                .as_deref()
                .is_some_and(|id| item.get("id").and_then(Value::as_str) != Some(id))
            || self.items.get(&index).is_some_and(|retained| {
                let added = &retained.value;
                added.get("call_id") != item.get("call_id")
                    || (added.get("id").is_some()
                        && item.get("id").is_some()
                        && added.get("id") != item.get("id"))
            })
        {
            return None;
        }
        Some(arguments)
    }

    fn reconstruct_added_call(&self, index: usize, call: &Value) -> Option<Value> {
        let (id, payload) = self.completed_arguments.get(&index)?;
        if call.get("id")?.as_str()? != id.as_deref()?
            || call.get("name")?.as_str()?.is_empty()
            || call.get("call_id")?.as_str()?.is_empty()
        {
            return None;
        }
        let mut item = call.clone();
        if call.get("type").and_then(Value::as_str) == Some("custom_tool_call") {
            if payload.is_empty() {
                return None;
            }
            item["input"] = payload.as_str().into();
        } else {
            if !payload.trim_start().starts_with('{')
                || serde_json::from_str::<serde::de::IgnoredAny>(payload).is_err()
            {
                return None;
            }
            item["arguments"] = payload.as_str().into();
        }
        item["status"] = "completed".into();
        Some(item)
    }

    fn repair_terminal(&self, event: &mut serde_json::Value) -> bool {
        let nominal_completion =
            ResponsesTerminalKind::read(None, event) == Some(ResponsesTerminalKind::Completed);
        let Some(response) = event
            .get_mut("response")
            .and_then(serde_json::Value::as_object_mut)
        else {
            return false;
        };
        let mut changed = false;
        if response
            .get("output")
            .is_none_or(|output| output.is_null() || output.as_array().is_some_and(Vec::is_empty))
        {
            let mut output = Vec::new();
            let mut incomplete = self.observed_items > self.items.len() as u64;
            for (&index, retained) in &self.items {
                if index != output.len() || retained.ambiguous {
                    incomplete = true;
                    break;
                }
                let call = &retained.value;
                if retained.complete {
                    output.push(call.clone());
                } else if let Some(item) = self.reconstruct_added_call(index, call) {
                    output.push(item);
                } else {
                    incomplete = true;
                    break;
                }
            }
            if incomplete && nominal_completion {
                response.insert("output".to_owned(), output.into());
                response.insert("status".to_owned(), "incomplete".into());
                response.insert(
                    "incomplete_details".to_owned(),
                    serde_json::json!({"reason":LOST_OUTPUT}),
                );
                if event
                    .get("type")
                    .is_some_and(|kind| kind == "response.completed" || kind == "response.done")
                {
                    event["type"] = "response.incomplete".into();
                }
                return true;
            }
            if output.is_empty() {
                return false;
            }
            response.insert("output".to_owned(), serde_json::Value::Array(output));
            changed = true;
        }
        if let Some(output) = response
            .get_mut("output")
            .and_then(serde_json::Value::as_array_mut)
        {
            for (index, item) in output.iter_mut().enumerate() {
                let item_type = item.get("type").and_then(serde_json::Value::as_str);
                if item_type == Some("function_call")
                    && item
                        .get("arguments")
                        .is_none_or(|arguments| arguments.as_str() == Some(""))
                    && let Some(arguments) = self.arguments_for(index, item)
                {
                    item["arguments"] = arguments.into();
                    changed = true;
                } else if item_type == Some("custom_tool_call")
                    && item
                        .get("input")
                        .is_none_or(|input| input.as_str() == Some(""))
                    && let Some(input) = self.arguments_for(index, item)
                {
                    item["input"] = input.into();
                    changed = true;
                }
            }
        }
        changed
    }
}

redacted_debug!(
    InstructionsEcho,
    ResponsesMetadataNormalizer,
    ResponsesTerminalOutputNormalizer
);
