//! The calls of a stream for [`super::ResponsesStreamIn`].
//!
//! An event can name its call by the output index, by the item ID or by both.
//! The first event of a call binds them, and all later ones must agree with
//! it. A stream that contradicts itself fails before anything of the event
//! reaches the client, because a client can run what it gets.

use std::collections::HashSet;

use serde_json::Value;

use crate::{
    dialects::responses::{
        is_server_side_custom_tool_call,
        items::{
            CHANGED_IDENTITY, CallText, LATE_ARGUMENTS, known_items, text_field as text, text_key,
        },
    },
    ir::{TOOL_SEARCH_PROXY_NAME, stream::IrStreamEvent},
    tools::arguments::wrap_input,
};

use super::{ResponsesSlotKind as Kind, ResponsesSlotState, ResponsesStreamIn};

const UNKNOWN_CALL: &str = "tool arguments arrived without the call they belong to";
const INVALID_INDEX: &str = "invalid output index";

/// Why the stream cannot go on, as the failure event says it.
pub(super) struct Rejection {
    code: &'static str,
    message: String,
}

impl From<&'static str> for Rejection {
    fn from(message: &'static str) -> Self {
        Self {
            code: "malformed_tool_arguments",
            message: message.to_owned(),
        }
    }
}

type Outcome<T = Vec<IrStreamEvent>> = std::result::Result<T, Rejection>;

/// What is known about one call.
#[derive(Debug, Default)]
pub(super) struct Call {
    /// As the upstream sent it. Empty if it did not, like the name.
    call_id: String,
    name: String,
    namespace: String,
    text: CallText,
    /// The client knows the call, and has this many bytes of its arguments.
    is_started: bool,
    sent: usize,
    /// The text is complete, and the client knows that too.
    pub(super) is_whole: bool,
    /// An event ended the item. If this does not show that the text is whole,
    /// a later copy can still have the rest, so the client only gets the end
    /// with that copy or with the end of the reply.
    is_done: bool,
}

/// The event or the place that shows an item.
#[derive(Clone, Copy)]
pub(super) enum Shown {
    Added,
    Done,
    /// In the output of the last event.
    Last {
        is_cut_short: bool,
    },
}

fn output_index(data: &Value) -> Outcome<Option<usize>> {
    let index = data.get("output_index").filter(|index| !index.is_null());
    let index = index.map(|index| index.as_u64().and_then(|index| index.try_into().ok()));
    Ok(index.map(|index| index.ok_or(INVALID_INDEX)).transpose()?)
}

/// The kind of call that an item is. `None` for any other item.
pub(super) fn call_kind(item: &Value) -> Option<Kind> {
    match item.get("type").and_then(Value::as_str)? {
        "function_call" | "tool_search_call" => Some(Kind::FunctionCall),
        "custom_tool_call" if is_server_side_custom_tool_call(item) => Some(Kind::ServerCall),
        "custom_tool_call" => Some(Kind::CustomToolCall),
        _ => None,
    }
}

impl Kind {
    pub(super) fn is_call(self) -> bool {
        matches!(
            self,
            Self::FunctionCall | Self::CustomToolCall | Self::ServerCall
        )
    }
}

impl ResponsesStreamIn {
    pub(super) fn settle(&mut self, outcome: Outcome) -> Vec<IrStreamEvent> {
        outcome.unwrap_or_else(|rejection| self.fail(rejection.code, rejection.message))
    }

    /// Whether an item event is about a call. The type can be missing where
    /// the item is known.
    pub(super) fn is_call_event(&self, data: &Value, item: &Value) -> bool {
        let known = || {
            let id = text(item, "id").or_else(|| text(data, "item_id"));
            let id = id.and_then(|id| self.item_ids.get(id));
            let index = output_index(data).ok().flatten();
            let is_call = |slot| {
                self.slots
                    .get(&slot)
                    .is_some_and(|slot| slot.kind.is_call())
            };
            id.is_some_and(is_call) || index.is_some_and(is_call)
        };
        call_kind(item).is_some() || known()
    }

    /// The slot of a call if it takes a delta as it is. Anything unusual is
    /// left to [`Self::on_call_delta`], which knows all rules.
    pub(super) fn ready_function(&self, index: Option<u64>, id: Option<&str>) -> Option<usize> {
        let index = index.map(usize::try_from).transpose().ok()?;
        // An ID that is new still has to be bound.
        let known = match id {
            Some(id) => Some(self.item_ids.get(id)?),
            None => None,
        };
        let slot = index.or(known)?;
        if known.is_some_and(|known| known != slot) {
            return None;
        }
        let state = self.slots.get(&slot)?;
        let is_ready = state.kind == Kind::FunctionCall
            && !state.closed
            && !state.call.is_done
            && state.call.is_started
            && !state.call.text.has_ended()
            && state.call.text.is_plain();
        is_ready.then_some(slot)
    }

    /// Add a delta to the call of [`Self::ready_function`].
    pub(super) fn push_ready(&mut self, slot: usize, delta: &str) -> bool {
        if self.charge_arguments_bytes(delta.len()).is_err() {
            return false;
        }
        if let Some(state) = self.slots.get_mut(&slot) {
            state.call.sent += delta.len();
            return state.call.text.push(delta).is_ok();
        }
        false
    }

    /// The slot of an event that shows no item. It belongs to the only open
    /// call that can take it if it does not name one, or to a new one.
    fn slot_of_event(&mut self, kind: Kind, data: &Value) -> Outcome<usize> {
        let index = output_index(data)?;
        let id = text(data, "item_id");
        let open = self.slots.iter().filter(|(_, state)| {
            let is_server = kind == Kind::CustomToolCall && state.kind == Kind::ServerCall;
            !state.closed && !state.call.is_done && (state.kind == kind || is_server)
        });
        let known = self
            .item_ids
            .find_call(index, id, open.map(|(slot, _)| *slot))?;
        let slot = known.map_or_else(|| self.next_slot(), Ok)?;
        if let Some(id) = id {
            self.bind_item(id, slot)?;
        }
        Ok(slot)
    }

    /// The slot of an event that shows the item. Without an index and with a
    /// new ID it is the next one, unless its call ID is known.
    fn slot_of_item(&mut self, data: &Value, item: &Value, kind: Kind) -> Outcome<usize> {
        let index = output_index(data)?;
        let ids = [text(item, "id"), text(data, "item_id")];
        if let [Some(own), Some(other)] = ids
            && own != other
        {
            return Err(CHANGED_IDENTITY.into());
        }
        let id = ids[0].or(ids[1]);
        let call_id = text(item, "call_id").unwrap_or_default();
        let name = text(item, "name").unwrap_or_default();
        let is_same = |state: &ResponsesSlotState| {
            if call_id.is_empty() || !state.is_announced {
                let known = state.call.name.as_str();
                !state.closed && (known.is_empty() || known == name)
            } else {
                state.call.call_id == call_id
            }
        };
        let same = self.slots.iter();
        let same = same.filter(|(_, state)| state.kind == kind && is_same(state));
        let known = self
            .item_ids
            .find_call(index, id, same.map(|(slot, _)| *slot))?;
        let slot = known.map_or_else(|| self.next_slot(), Ok)?;
        if let Some(id) = id {
            self.bind_item(id, slot)?;
        }
        Ok(slot)
    }

    fn next_slot(&self) -> Outcome<usize> {
        let last = self.slots.keys().max();
        let next = last.map_or(Some(0), |last| last.checked_add(1));
        Ok(next.ok_or(INVALID_INDEX)?)
    }

    /// Open the slot of a call. `false` if the provider runs what is there.
    fn open_call(&mut self, slot: usize, kind: Kind, is_item: bool) -> Outcome<bool> {
        self.ensure_slot_capacity(slot)?;
        match self.slots.get(&slot) {
            Some(state) if state.kind == kind => return Ok(kind != Kind::ServerCall),
            Some(state) if state.kind == Kind::ServerCall => return Ok(false),
            Some(state) if state.kind == Kind::Ignored && !is_item => return Ok(false),
            // Text that arrived without any item only assumed its index.
            Some(state) if state.kind == Kind::Message && !state.is_announced => {}
            Some(_) => return Err(CHANGED_IDENTITY.into()),
            None => {}
        }
        let mut state = ResponsesSlotState::new(kind);
        state.call.text = CallText::new(kind == Kind::CustomToolCall);
        self.slots.insert(slot, state);
        Ok(kind != Kind::ServerCall)
    }

    /// Check what an event or its item says about the call against what is
    /// already known.
    fn identify(&mut self, slot: usize, shown: &Value) -> Outcome<()> {
        let is_search = shown.get("type").and_then(Value::as_str) == Some("tool_search_call");
        let name = if is_search {
            Some(TOOL_SEARCH_PROXY_NAME)
        } else {
            text(shown, "name")
        };
        let call_id = text(shown, "call_id");
        let namespace = text(shown, "namespace").filter(|_| !is_search);
        let Some(state) = self.slots.get_mut(&slot) else {
            return Ok(());
        };
        let call = &mut state.call;
        let is_late = call.is_started && call.namespace.is_empty() && namespace.is_some();
        let mut added = 0;
        for (known, shown) in [
            (&mut call.call_id, call_id),
            (&mut call.name, name),
            (&mut call.namespace, namespace),
        ] {
            let shown = shown.unwrap_or_default();
            if known.is_empty() {
                added += shown.len();
                shown.clone_into(known);
            } else if !shown.is_empty() && shown != known {
                return Err(CHANGED_IDENTITY.into());
            }
        }
        if is_late {
            // The client keeps the name that it already has.
            self.tool_names
                .bind(&call.name, &call.namespace, &call.name)?;
        }
        Ok(self.charge_item_bytes(added)?)
    }

    /// Tell the client about the call that the item shows.
    fn start_call(
        &mut self,
        slot: usize,
        item: &Value,
        out: &mut Vec<IrStreamEvent>,
    ) -> Outcome<()> {
        let projection = self.projection;
        let call = self.slots.get_mut(&slot).map(|state| &mut state.call);
        let Some(call) = call.filter(|call| !call.is_started) else {
            return Ok(());
        };
        let name = self.tool_names.flat(&call.namespace, &call.name)?;
        let signature = projection.tool_signature(item.get("thought_signature"));
        let thought_signature = signature.map_err(|error| Rejection {
            code: "invalid_response_text",
            message: error.to_string(),
        })?;
        call.is_started = true;
        let call_id = if call.call_id.is_empty() && item.get("call_id").is_none() {
            item.get("id").and_then(Value::as_str).unwrap_or_default()
        } else {
            &call.call_id
        };
        out.push(IrStreamEvent::ToolCallStart {
            slot,
            call_id: call_id.to_owned(),
            name,
            thought_signature,
        });
        Ok(())
    }

    fn call_mut(&mut self, slot: usize) -> Option<&mut Call> {
        self.slots.get_mut(&slot).map(|state| &mut state.call)
    }

    /// Send what is certain of the arguments of a function. Free-form input
    /// waits for its end, because nothing before shows where it is. Arguments
    /// that would make a broken call look complete are not sent.
    fn send_arguments(&mut self, slot: usize, out: &mut Vec<IrStreamEvent>) {
        if self
            .call_mut(slot)
            .is_some_and(|call| !call.text.hides_cut())
        {
            self.send_rest(slot, out);
        }
    }

    fn send_rest(&mut self, slot: usize, out: &mut Vec<IrStreamEvent>) {
        let call = self.call_mut(slot);
        let Some(call) = call.filter(|call| call.is_started && !call.is_whole) else {
            return;
        };
        let sent = call.sent;
        let rest = call.text.arguments().and_then(|text| text.get(sent..));
        if let Some(rest) = rest.filter(|rest| !rest.is_empty()) {
            let delta = rest.to_owned();
            call.sent += delta.len();
            out.push(IrStreamEvent::ToolCallArgsDelta { slot, delta });
        }
    }

    pub(super) fn on_call_delta(&mut self, kind: Kind, data: &Value) -> Outcome {
        let Some(delta) = text(data, "delta") else {
            return Ok(Vec::new());
        };
        let slot = self.slot_of_event(kind, data)?;
        if !self.open_call(slot, kind, false)? {
            return Ok(Vec::new());
        }
        let Some(state) = self.slots.get_mut(&slot) else {
            return Ok(Vec::new());
        };
        if state.closed || state.call.is_done {
            return Err(LATE_ARGUMENTS.into());
        }
        let added = state.call.text.push(delta)?;
        self.charge_arguments_bytes(added)?;
        let mut out = Vec::new();
        self.send_arguments(slot, &mut out);
        Ok(out)
    }

    /// The end of the text, which is not yet the end of the item.
    pub(super) fn on_call_text_done(&mut self, kind: Kind, data: &Value) -> Outcome {
        let field = text_key(kind != Kind::FunctionCall);
        let item = data.get("item").filter(|item| item.is_object());
        let shown = [Some(data), item].into_iter().flatten();
        let mut shown = shown.filter_map(|fields| fields.get(field));
        let Some(shown) = shown.find(|value| !value.is_null()) else {
            return Ok(Vec::new());
        };
        let slot = self.slot_of_event(kind, data)?;
        if !self.open_call(slot, kind, false)? {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        self.identify(slot, data)?;
        self.merge_text(slot, Some(shown))?;
        let Some(state) = self.slots.get_mut(&slot).filter(|state| !state.closed) else {
            return Ok(out);
        };
        let call = &mut state.call;
        let is_finished = call.text.end(None, None) == Some(true);
        if is_finished && call.text.is_settled() && call.is_started {
            self.finish_call(slot, false, &mut out)?;
        } else {
            self.send_arguments(slot, &mut out);
        }
        Ok(out)
    }

    /// Take over a copy of the whole text.
    fn merge_text(&mut self, slot: usize, shown: Option<&Value>) -> Outcome<()> {
        let Some(state) = self.slots.get_mut(&slot) else {
            return Ok(());
        };
        let added = state.call.text.merge(shown)?;
        Ok(self.charge_arguments_bytes(added)?)
    }

    /// An item that is a call, in any of the places that can show it.
    pub(super) fn on_call_item(&mut self, shown: Shown, data: &Value, item: &Value) -> Outcome {
        let kind = match call_kind(item) {
            Some(kind) => kind,
            // The type is missing, or it is not a call here.
            None if item.get("type").is_none_or(Value::is_null) => {
                let id = text(item, "id").or_else(|| text(data, "item_id"));
                let slot = self.item_ids.find(output_index(data)?, id)?;
                let state = slot.and_then(|slot| self.slots.get(&slot));
                state.map(|state| state.kind).ok_or(CHANGED_IDENTITY)?
            }
            None => return Err(CHANGED_IDENTITY.into()),
        };
        let slot = self.slot_of_item(data, item, kind)?;
        self.on_call_item_at(slot, kind, shown, item)
    }

    fn on_call_item_at(&mut self, slot: usize, kind: Kind, shown: Shown, item: &Value) -> Outcome {
        let mut out = Vec::new();
        if !self.open_call(slot, kind, true)? {
            if let (Some(state), Shown::Done) = (self.slots.get_mut(&slot), shown) {
                state.closed = true;
            }
            return Ok(out);
        }
        self.identify(slot, item)?;
        if let Some(state) = self.slots.get_mut(&slot) {
            state.is_announced = true;
        }
        let copy = item.get(text_key(kind != Kind::FunctionCall));
        let status = item.get("status").and_then(Value::as_str);
        let reply_end = match shown {
            Shown::Added => {
                let Some(state) = self.slots.get_mut(&slot) else {
                    return Ok(out);
                };
                let has_name = !state.call.name.is_empty();
                let added = state.call.text.begin(copy, status)?;
                self.charge_arguments_bytes(added)?;
                // The name can still follow. A call without one is of no use.
                if has_name {
                    self.start_call(slot, item, &mut out)?;
                }
                self.send_arguments(slot, &mut out);
                return Ok(out);
            }
            Shown::Done => None,
            Shown::Last { is_cut_short } => Some(is_cut_short),
        };
        self.merge_text(slot, copy)?;
        let Some(state) = self.slots.get_mut(&slot).filter(|state| !state.closed) else {
            return Ok(out);
        };
        let call = &mut state.call;
        let is_finished = call.text.end(status, reply_end) == Some(true);
        let is_open = reply_end.is_none() && !(is_finished && call.text.is_settled());
        call.is_done |= is_open;
        if !call.text.hides_cut() && !(is_open && call.name.is_empty()) {
            self.start_call(slot, item, &mut out)?;
        }
        if is_open {
            self.send_arguments(slot, &mut out);
        } else if is_finished {
            self.finish_call(slot, true, &mut out)?;
        } else {
            self.cut_call(slot, &mut out);
        }
        Ok(out)
    }

    /// The text of a call is complete, and with `close_item` the item is too.
    fn finish_call(
        &mut self,
        slot: usize,
        close_item: bool,
        out: &mut Vec<IrStreamEvent>,
    ) -> Outcome<()> {
        let Some(call) = self.call_mut(slot) else {
            return Ok(());
        };
        let added = call.text.finish()?;
        let mut final_arguments = None;
        if !std::mem::replace(&mut call.is_whole, true) {
            let arguments = if let Some(arguments) = call.text.arguments() {
                arguments.to_owned()
            } else {
                let delta = wrap_input(call.text.known(), true);
                out.push(IrStreamEvent::ToolCallArgsDelta {
                    slot,
                    delta: delta.clone(),
                });
                delta
            };
            final_arguments = Some(arguments);
        }
        if let Some(state) = self.slots.get_mut(&slot) {
            state.closed = close_item;
        }
        out.push(IrStreamEvent::ToolCallDone {
            slot,
            final_arguments,
            close_item,
        });
        Ok(self.charge_arguments_bytes(added)?)
    }

    /// The reply ended inside the call.
    fn cut_call(&mut self, slot: usize, out: &mut Vec<IrStreamEvent>) {
        let Some(state) = self.slots.get_mut(&slot) else {
            return;
        };
        state.closed = true;
        state.call.text.cut();
        if state.call.text.arguments().is_none() {
            let delta = wrap_input(state.call.text.known(), false);
            out.push(IrStreamEvent::ToolCallArgsDelta { slot, delta });
        }
        self.send_arguments(slot, out);
        if self.call_mut(slot).is_some_and(|call| call.is_started) {
            out.push(IrStreamEvent::ToolCallIncomplete { slot });
        }
        // Clients ignore what follows the end. A collected reply needs it to
        // see that the arguments look complete.
        self.send_rest(slot, out);
    }

    /// End a call that is still open when the reply ends.
    pub(super) fn end_call(&mut self, slot: usize, is_cut_short: bool) -> Outcome {
        let mut out = Vec::new();
        let Some(state) = self.slots.get_mut(&slot) else {
            return Ok(out);
        };
        if !state.is_announced {
            // Without its item there is no name that a client could run.
            if !is_cut_short {
                return Err(UNKNOWN_CALL.into());
            }
            self.slots.remove(&slot);
            return Ok(out);
        }
        let is_finished = state.call.text.end(None, Some(is_cut_short)) == Some(true);
        if !state.call.text.hides_cut() {
            self.start_call(slot, &Value::Null, &mut out)?;
        }
        if is_finished {
            self.finish_call(slot, true, &mut out)?;
        } else {
            self.cut_call(slot, &mut out);
        }
        Ok(out)
    }

    /// The slot of each item in the output of the last event, as far as the
    /// stream already showed it.
    pub(super) fn known_slots(&self, items: &[Value]) -> Vec<Option<usize>> {
        let calls = self.slots.iter();
        let calls = calls.map(|(slot, state)| (*slot, state.call.call_id.as_str()));
        known_items(items, &self.item_ids, calls)
    }

    /// A call in the output of the last event. Where nothing names it, its
    /// place is its index, unless the call there is another item.
    pub(super) fn on_last_call(
        &mut self,
        item: &Value,
        index: usize,
        known: Option<usize>,
        taken: &mut HashSet<usize>,
        is_cut_short: bool,
    ) -> Outcome {
        let Some(kind) = call_kind(item) else {
            return Err(CHANGED_IDENTITY.into());
        };
        let slot = match (known, self.slots.get(&index)) {
            (Some(slot), _) => slot,
            (None, None) => index,
            (None, Some(state)) if state.kind == kind && !taken.contains(&index) => index,
            _ => self.next_slot()?,
        };
        taken.insert(slot);
        if let Some(id) = text(item, "id") {
            self.item_ids.find(Some(slot), Some(id))?;
            self.bind_item(id, slot)?;
        }
        self.on_call_item_at(slot, kind, Shown::Last { is_cut_short }, item)
    }
}
