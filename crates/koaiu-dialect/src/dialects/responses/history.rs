//! Replayable history for a provider that does not store responses.

use std::{fmt, mem};

use serde_json::{Value, json};

use super::{
    normalizer::LOST_OUTPUT, terminal::ResponsesOutput, types::is_tool_call_context_item_type,
};
use crate::{
    Dialect,
    terminal::{Failure, Terminal},
    tools::arguments::is_unfinished,
};

/// The items that a following request must repeat if the upstream does not
/// know the response that it continues.
///
/// [`Self::record`] takes them from one finished turn, and [`Self::apply`]
/// puts them in front of the input of the next one:
///
/// ```
/// use koaiu_dialect::dialects::responses::{ResponsesHistory, analyze_tool_output_continuation};
/// use serde_json::json;
///
/// let request = json!({"model":"m","input":"What is the time?","tools":[
///     {"type":"function","name":"clock","parameters":{"type":"object"}}]});
/// let reply = json!({"id":"resp_1","status":"completed","output":[
///     {"type":"function_call","id":"fc_1","call_id":"call_1","name":"clock","arguments":"{}"}]});
/// let history = ResponsesHistory::record(&request, &reply)?;
///
/// let mut next = json!({"model":"m","previous_response_id":"resp_1","input":[
///     {"type":"function_call_output","call_id":"call_1","output":"noon"}]});
/// history.apply(&mut next)?;
/// analyze_tool_output_continuation(&next).validate_inline()?;
///
/// assert_eq!(next["input"][0]["content"], "What is the time?");
/// assert_eq!(next["input"][1]["name"], "clock");
/// assert_eq!(next["input"][2]["output"], "noon");
/// assert!(next.get("previous_response_id").is_none());
/// // Only input continues. The next request sends its own tools, or none.
/// assert!(next.get("tools").is_none());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// All items keep their fields, their IDs and their order. This includes the
/// ones that this crate does not know, and settings inside the input such as
/// `configuration_update`. A provider that stores responses would continue
/// with them as well.
///
/// The library keeps nothing. Store [`Self::response_id`] and
/// [`Self::items`] with the account and the upstream that they belong to,
/// and look them up by the `previous_response_id` of a request from that
/// account. References and encrypted items mean something to their issuer
/// only. To send the history elsewhere, see
/// [`RequestReplay`](crate::reasoning::RequestReplay).
#[derive(Clone, PartialEq)]
pub struct ResponsesHistory {
    response_id: String,
    items: Vec<Value>,
}

impl ResponsesHistory {
    /// Take the input of a request in the Responses format and the output of
    /// its reply. The reply is a whole one or the last event of a stream.
    ///
    /// The request must hold its whole context. If it continues an earlier
    /// response, [`Self::apply`] that history first and record the result.
    /// Messages from a stored `prompt` are not part of the input.
    ///
    /// A reply that was cut short can still continue. Calls that it did not
    /// finish are left out, since nobody could run them, and so is reasoning
    /// that led to nothing else. This can leave only the request. A
    /// `function_call` stays only if its arguments are a text with complete
    /// JSON, even if its own status is `completed`.
    ///
    /// Nothing is left out of a reply with the status `completed`, unless its
    /// event says that it was cut short.
    ///
    /// Some services stream the output but leave it out of the last event,
    /// which is an error here. Pass every event of a stream through
    /// [`ResponsesTerminalOutputNormalizer`], which puts it back.
    ///
    /// [`ResponsesTerminalOutputNormalizer`]: crate::translate::ResponsesTerminalOutputNormalizer
    pub fn record(request: &Value, reply: &Value) -> Result<Self, HistoryError> {
        let request = request
            .as_object()
            .ok_or(HistoryError::Malformed("request"))?;
        if ["previous_response_id", "conversation"]
            .into_iter()
            .any(|field| is_present(request.get(field)))
        {
            return Err(HistoryError::RemoteContext);
        }

        let end = Terminal::read(Dialect::OpenAiResponses, reply);
        let is_cut_short = match end.ok_or(HistoryError::Unfinished)? {
            Terminal::Completed => false,
            // The items that are there would hide the ones that are not.
            Terminal::Incomplete { reason, .. } if reason == LOST_OUTPUT => {
                return Err(HistoryError::NoOutput);
            }
            Terminal::Incomplete { .. } => true,
            Terminal::Failed(failure) => return Err(HistoryError::Failed(Box::new(failure))),
        };
        let response = reply.get("response").unwrap_or(reply);
        let response_id = response.get("id").and_then(Value::as_str);
        let response_id = response_id
            .filter(|id| !id.trim().is_empty())
            .ok_or(HistoryError::MissingResponseId)?;
        let output = match response.get("output") {
            None | Some(Value::Null) => return Err(HistoryError::NoOutput),
            Some(Value::Array(output)) if output.iter().all(Value::is_object) => output,
            Some(_) => return Err(HistoryError::Malformed("output")),
        };
        if output.is_empty()
            || !is_cut_short && ResponsesOutput::read(reply) == ResponsesOutput::Empty
        {
            return Err(HistoryError::NoOutput);
        }

        let mut items = input_items(request.get("input").cloned().as_mut())?;
        let sent = items.len();
        let is_whole = !is_cut_short && response["status"] == "completed";
        for (index, item) in output.iter().enumerate() {
            let is_last = index + 1 == output.len();
            if is_whole || !is_unfinished_call(item, is_cut_short, is_last) {
                items.push(item.clone());
            }
        }
        while !is_whole
            && items.len() > sent
            && items.last().is_some_and(|item| item["type"] == "reasoning")
        {
            // A provider rejects reasoning without the item that it led to.
            items.pop();
        }
        Ok(Self {
            response_id: response_id.to_owned(),
            items,
        })
    }

    /// Continue with this history instead of a stored response.
    ///
    /// The request must name [`Self::response_id`] as its
    /// `previous_response_id`, which is removed. The items go in front of its
    /// input. All its other fields stay as they are, and nothing is added
    /// from the earlier request. On an error the request is unchanged.
    ///
    /// This moves the items. Several requests can continue the same response,
    /// so clone the history first if you still need it.
    ///
    /// Afterwards check that the calls of all tool results are there, with
    /// [`analyze_tool_output_continuation`](super::analyze_tool_output_continuation).
    pub fn apply(self, request: &mut Value) -> Result<(), HistoryError> {
        let request = request
            .as_object_mut()
            .ok_or(HistoryError::Malformed("request"))?;
        if is_present(request.get("conversation")) {
            return Err(HistoryError::RemoteContext);
        }
        match request.get("previous_response_id") {
            None | Some(Value::Null) => return Err(HistoryError::NotContinued),
            Some(Value::String(id)) if id.trim().is_empty() => {
                return Err(HistoryError::NotContinued);
            }
            Some(Value::String(id)) if *id == self.response_id => {}
            Some(Value::String(_)) => return Err(HistoryError::OtherResponse),
            Some(_) => return Err(HistoryError::Malformed("previous_response_id")),
        }
        // This is the last check, and it changes nothing if it fails.
        let new = input_items(request.get_mut("input"))?;
        let mut items = self.items;
        items.extend(new);
        request.insert("input".to_owned(), Value::Array(items));
        request.shift_remove("previous_response_id");
        Ok(())
    }

    /// Restore a history that you stored. Fails without a response ID, or if
    /// an item is not an object.
    pub fn from_parts(response_id: String, items: Vec<Value>) -> Result<Self, HistoryError> {
        if response_id.trim().is_empty() {
            return Err(HistoryError::MissingResponseId);
        }
        if !items.iter().all(Value::is_object) {
            return Err(HistoryError::Malformed("items"));
        }
        Ok(Self { response_id, items })
    }

    /// The ID and the items, to store them.
    #[must_use]
    pub fn into_parts(self) -> (String, Vec<Value>) {
        (self.response_id, self.items)
    }

    /// The ID that a request must name to continue here.
    #[must_use]
    pub fn response_id(&self) -> &str {
        &self.response_id
    }

    /// The whole conversation so far, as input items.
    #[must_use]
    pub fn items(&self) -> &[Value] {
        &self.items
    }
}

/// Shows no content.
impl fmt::Debug for ResponsesHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesHistory")
            .field("items", &self.items.len())
            .finish_non_exhaustive()
    }
}

/// Why a turn cannot be recorded or continued.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum HistoryError {
    /// The request has a `previous_response_id` or a `conversation`, so some
    /// of its context is stored elsewhere.
    #[error("the request continues state that only the provider has")]
    RemoteContext,
    /// The value is no last event, or the reply is still running.
    #[error("the reply has not ended")]
    Unfinished,
    #[error("the reply failed")]
    Failed(Box<Failure>),
    /// The reply has nothing besides reasoning or blank text, or its last
    /// event leaves out what was streamed.
    #[error("the reply has no output to repeat")]
    NoOutput,
    /// The reply, or the stored history, has no ID or a blank one.
    #[error("the response has no ID")]
    MissingResponseId,
    /// The next request has no `previous_response_id`.
    #[error("the request does not continue a response")]
    NotContinued,
    #[error("the request continues another response")]
    OtherResponse,
    /// The named field, or the whole request, has the wrong JSON type.
    #[error("{0} has an unexpected shape")]
    Malformed(&'static str),
}

fn is_present(field: Option<&Value>) -> bool {
    field.is_some_and(|value| {
        !value.is_null() && value.as_str().is_none_or(|text| !text.trim().is_empty())
    })
}

/// Take the items out of an `input`. On an error it stays as it is.
fn input_items(input: Option<&mut Value>) -> Result<Vec<Value>, HistoryError> {
    match input {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(text)) => {
            let text = mem::take(text);
            Ok(vec![json!({"type":"message","role":"user","content":text})])
        }
        Some(Value::Array(items)) if items.iter().all(Value::is_object) => Ok(mem::take(items)),
        Some(_) => Err(HistoryError::Malformed("input")),
    }
}

/// Whether the reply contains this call only in part, or not in a form that
/// can be sent back after the reply was cut short.
fn is_unfinished_call(item: &Value, is_cut_short: bool, is_last: bool) -> bool {
    let text = |field| item.get(field).and_then(Value::as_str);
    let kind = text("type").unwrap_or_default();
    if !is_tool_call_context_item_type(kind) && !kind.ends_with("_call") {
        return false;
    }
    let status = text("status");
    if status.is_some_and(|status| !matches!(status, "completed" | "failed")) {
        return true;
    }
    match item.get("arguments") {
        // The calls of such a reply have to prove that they are whole.
        arguments if is_cut_short && kind == "function_call" => {
            arguments.and_then(Value::as_str).is_none_or(is_unfinished)
        }
        // A completed call without arguments can leave the text empty.
        Some(Value::String(text)) if text.is_empty() => status.is_none(),
        Some(Value::String(text)) => is_unfinished(text),
        None | Some(Value::Null) if matches!(kind, "function_call" | "mcp_call") => true,
        // Free text has no visible end, so only a later item proves it.
        None | Some(Value::Null) => status.is_none() && is_cut_short && is_last,
        Some(_) => false,
    }
}
