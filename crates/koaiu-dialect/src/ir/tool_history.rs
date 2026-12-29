//! The calls and results of a history: which belong together, and what a
//! format without a place for them loses or needs repaired.
//!
//! [`ToolHistory::link`] runs before a request is validated and
//! [`ToolHistory::settle`] after it. An encoder then finds a result for every
//! call, except for those it has to mark, and links by ID alone.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::{Map, Value, json};

use super::{
    CallIds, IrInputItem, IrRole, IrToolArguments, IrToolCall, IrToolCallKind, IrToolResult,
    RequestOptions,
};
use crate::{
    Dialect,
    diagnostics::{ConversionCode, ConversionDiagnostic, Omission, Repair},
    tools::arguments::{completed_object, is_unfinished},
};

/// Key of the text that stands in for arguments that are no object.
const INVALID_ARGUMENTS: &str = "invalid_arguments";

/// Counts and paths only. Names, IDs and contents belong to the client.
#[derive(Clone, Debug, Default)]
pub(crate) struct ToolHistory {
    pub unanswered_calls: usize,
    pub malformed_calls: usize,
    pub unmatched_results: usize,
    pub repeated_results: usize,
    pub unsupported_content: usize,
    pub moved_results: usize,
    pub marked_calls: usize,
    pub wrapped_arguments: usize,
    /// Filled by the decoder. See [`retransmissions`].
    pub retransmitted: HashSet<String>,
}

impl ToolHistory {
    pub(crate) fn omissions(&self) -> impl Iterator<Item = Omission> {
        let found = [
            any(self.unanswered_calls).map(Omission::UnansweredCalls),
            any(self.malformed_calls).map(Omission::MalformedCalls),
            any(self.unmatched_results).map(Omission::UnmatchedResults),
            any(self.repeated_results).map(Omission::RepeatedResults),
            any(self.unsupported_content).map(Omission::UnsupportedContent),
        ];
        found.into_iter().flatten()
    }

    pub(crate) fn repairs(&self) -> impl Iterator<Item = Repair> {
        let found = [
            any(self.moved_results).map(Repair::MovedResults),
            any(self.marked_calls).map(Repair::MarkedCalls),
            any(self.wrapped_arguments).map(Repair::WrappedArguments),
        ];
        found.into_iter().flatten()
    }

    /// Count content that the target, or this version, has no form for.
    pub(crate) fn if_supported<T>(&mut self, encoded: Option<T>) -> Option<T> {
        self.unsupported_content += usize::from(encoded.is_none());
        encoded
    }

    /// Give each call an ID of its own and each result the ID of its call.
    /// Leave out results without a call, repeated results and nameless calls.
    /// Nobody could answer an unfinished call, so it has no result either.
    /// [`Self::settle`] then leaves it out.
    ///
    /// Clients keep histories in which an ID repeats, because some upstreams
    /// use the same ones in every reply. A result belongs to the latest call
    /// with its ID, never to an earlier or a later one. The error is the path
    /// of a result that two calls of one turn could claim, or that differs
    /// from the result its call already has. Only Responses can carry both, if
    /// no earlier call with this ID still waits for one.
    ///
    /// Returns the IDs that are new.
    pub(crate) fn link(
        &mut self,
        items: &mut Vec<IrInputItem>,
        target: Dialect,
    ) -> Result<Vec<String>, String> {
        let mut seen = HashSet::new();
        let has_repeated_id = !call_ids(items).all(|id| seen.insert(id));
        let mut ids = has_repeated_id.then(|| CallIds::besides(history_call_ids(items).collect()));
        let mut links = Links::default();
        let mut new_ids = Vec::new();
        let mut refused = None;
        items.retain_mut(|item| match item {
            _ if refused.is_some() => true,
            IrInputItem::ToolCall(call) => {
                let is_kept = links.add(call, || ids.as_mut().map(CallIds::fresh), &mut new_ids);
                self.malformed_calls += usize::from(!is_kept);
                is_kept
            }
            IrInputItem::ToolResult(result) => match links.answer(result) {
                Link::Answer | Link::Server => true,
                Link::Unmatched => {
                    self.unmatched_results += 1;
                    false
                }
                Link::Further { .. } if self.retransmitted.contains(&result.source_path) => {
                    self.repeated_results += 1;
                    false
                }
                Link::Further { is_certain: true } if target == Dialect::OpenAiResponses => true,
                Link::Further { .. } | Link::Ambiguous => {
                    refused = Some(result.source_path.clone());
                    true
                }
            },
            IrInputItem::Message { role, .. } => {
                links.is_answering |= *role != IrRole::Assistant;
                // Output of a tool that does not say which call it answers.
                // As text it would have the authority of the user.
                let is_result = *role == IrRole::Tool;
                self.unmatched_results += usize::from(is_result);
                !is_result
            }
            _ => true,
        });
        match refused {
            Some(path) => Err(path),
            None => Ok(new_ids),
        }
    }

    /// Bring the linked calls into a form that `target` accepts. The error is
    /// the path of a signature that would be lost or no longer fit.
    ///
    /// Responses takes calls without a result, and arguments as any text. No
    /// format gets an unfinished call, because it would look complete there.
    pub(crate) fn settle(
        &mut self,
        items: &mut Vec<IrInputItem>,
        target: Dialect,
        options: &RequestOptions,
    ) -> Result<(), String> {
        self.leave_out_unfinished(items, options)?;
        if target == Dialect::OpenAiResponses {
            return Ok(());
        }
        let is_marked = options.mark_unanswered_calls && target == Dialect::AnthropicMessages;
        if !is_marked {
            self.leave_out_unanswered(items, options)?;
        }
        let needs_object = target != Dialect::OpenAiChatCompletions;
        for item in items {
            if let IrInputItem::ToolCall(call) = item
                && wrap_invalid_arguments(&mut call.arguments, needs_object)
            {
                if call.thought_signature.is_some() {
                    return Err(signature_path(call));
                }
                self.wrapped_arguments += 1;
            }
        }
        Ok(())
    }

    /// Refuse a request if nothing of the conversation is left because of what
    /// was left out. One that the client sent without any is not affected.
    pub(crate) fn check_rest(
        &self,
        is_empty: bool,
        from: Dialect,
        to: Dialect,
    ) -> crate::Result<()> {
        if !is_empty || self.omissions().next().is_none() {
            return Ok(());
        }
        let path = match from {
            Dialect::OpenAiResponses => "/input",
            Dialect::GeminiGenerateContent => "/contents",
            _ => "/messages",
        };
        let code = ConversionCode::UnresolvedHistory;
        Err(ConversionDiagnostic::rejected(from, to, path, code).into())
    }

    fn leave_out_unfinished(
        &mut self,
        items: &mut Vec<IrInputItem>,
        options: &RequestOptions,
    ) -> Result<(), String> {
        let mut unfinished = items.iter().filter_map(|item| match item {
            IrInputItem::ToolCall(call) if call.is_unfinished => Some(call),
            _ => None,
        });
        let count = unfinished.clone().count();
        if count == 0 {
            return Ok(());
        }
        unfinished.try_for_each(|call| may_leave_out(call, options))?;
        self.unanswered_calls += count;
        let mut kept = KeptItems::after(Vec::with_capacity(items.len() - count));
        for item in items.drain(..) {
            let role = match &item {
                IrInputItem::ToolCall(call) if call.is_unfinished => {
                    kept.leave_out_call();
                    continue;
                }
                IrInputItem::Reasoning(_) => Role::Reasoning,
                IrInputItem::ToolResult(_) => Role::Input,
                IrInputItem::Message { role, .. } if *role != IrRole::Assistant => Role::Input,
                _ => Role::Output,
            };
            kept.push(item, role);
        }
        *items = kept.finish();
        Ok(())
    }

    fn leave_out_unanswered(
        &mut self,
        items: &mut Vec<IrInputItem>,
        options: &RequestOptions,
    ) -> Result<(), String> {
        let results = items.iter().filter_map(|item| match item {
            IrInputItem::ToolResult(result) => Some(result.call_id.as_str()),
            _ => None,
        });
        let answered: HashSet<&str> = results.collect();
        let mut is_kept = Vec::with_capacity(items.len());
        for item in &*items {
            let unanswered = match item {
                IrInputItem::ToolCall(call) if !answered.contains(call.call_id.as_str()) => call,
                _ => {
                    is_kept.push(true);
                    continue;
                }
            };
            may_leave_out(unanswered, options)?;
            self.unanswered_calls += 1;
            is_kept.push(false);
        }
        let mut is_kept = is_kept.into_iter();
        items.retain(|_| is_kept.next().unwrap_or(true));
        Ok(())
    }
}

/// What an item of a conversation is to the reasoning before it.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Role {
    Reasoning,
    /// The model went on, so its reasoning led to this.
    Output,
    /// The turn of the model is over.
    Input,
}

/// The items that stay when calls are left out. The reasoning that led to
/// nothing else goes with them, because it would look like the reasoning of
/// what comes next.
pub(crate) struct KeptItems<T> {
    items: Vec<T>,
    /// How much reasoning is at the end.
    reasoning: usize,
    /// It led to a call that is left out.
    is_spent: bool,
}

impl<T> KeptItems<T> {
    /// Continue after these items, which all stay.
    pub(crate) fn after(items: Vec<T>) -> Self {
        Self {
            items,
            reasoning: 0,
            is_spent: false,
        }
    }

    pub(crate) fn leave_out_call(&mut self) {
        self.is_spent = true;
    }

    pub(crate) fn push(&mut self, item: T, role: Role) {
        if role != Role::Output {
            self.drop_spent_reasoning();
        }
        self.is_spent = false;
        self.reasoning = match role {
            Role::Reasoning => self.reasoning + 1,
            Role::Output | Role::Input => 0,
        };
        self.items.push(item);
    }

    pub(crate) fn finish(mut self) -> Vec<T> {
        self.drop_spent_reasoning();
        self.items
    }

    fn drop_spent_reasoning(&mut self) {
        if self.is_spent {
            self.items.truncate(self.items.len() - self.reasoning);
            self.reasoning = 0;
        }
    }
}

/// The error is the path of a signature that would be lost.
fn may_leave_out(call: &IrToolCall, options: &RequestOptions) -> Result<(), String> {
    if call.thought_signature.is_some() && !options.may_omit_signatures() {
        return Err(signature_path(call));
    }
    Ok(())
}

fn any(count: usize) -> Option<usize> {
    (count > 0).then_some(count)
}

fn call_ids(items: &[IrInputItem]) -> impl Iterator<Item = &str> {
    items.iter().filter_map(|item| match item {
        IrInputItem::ToolCall(call) => Some(call.call_id.as_str()),
        _ => None,
    })
}

/// The IDs of all calls and results.
pub(super) fn history_call_ids(items: &[IrInputItem]) -> impl Iterator<Item = String> {
    items.iter().filter_map(|item| match item {
        IrInputItem::ToolCall(call) => Some(call.call_id.clone()),
        IrInputItem::ToolResult(result) => Some(result.call_id.clone()),
        _ => None,
    })
}

fn signature_path(call: &IrToolCall) -> String {
    let path = call.thought_signature_path.as_ref();
    path.unwrap_or(&call.source_path).clone()
}

/// Paths of the results that are exactly what the last one with their ID was,
/// of all with their path, ID and source. Anything that differs counts, even
/// if the target has no place for it. `link` then decides what they answer.
pub(crate) fn retransmissions<'a, T: PartialEq + 'a>(
    results: impl Iterator<Item = (impl Fn() -> String, &'a str, &'a T)>,
) -> HashSet<String> {
    let mut last = HashMap::new();
    results
        .filter_map(|(path, id, result)| (last.insert(id, result) == Some(result)).then(path))
        .collect()
}

/// Replace arguments that are no object, for a format that needs one, or that
/// are no JSON at all. Returns whether they are kept as text.
fn wrap_invalid_arguments(arguments: &mut IrToolArguments, needs_object: bool) -> bool {
    if let IrToolArguments::JsonValue(Value::String(text)) = arguments {
        *arguments = IrToolArguments::JsonString(std::mem::take(text));
    }
    let text = match arguments {
        IrToolArguments::JsonValue(value) if value.is_null() => {
            *value = Value::Object(Map::new());
            return false;
        }
        IrToolArguments::JsonValue(value) if needs_object && !value.is_object() => {
            value.to_string()
        }
        IrToolArguments::JsonString(text) if needs_object => {
            let is_null = text.trim() == "null";
            if let Ok(value) = completed_object(if is_null { "" } else { text }) {
                *arguments = IrToolArguments::JsonValue(value);
                return false;
            }
            std::mem::take(text)
        }
        IrToolArguments::JsonString(text) if !text.trim().is_empty() && is_unfinished(text) => {
            std::mem::take(text)
        }
        _ => return false,
    };
    *arguments = IrToolArguments::JsonValue(json!({ INVALID_ARGUMENTS: text }));
    true
}

/// The latest call with an ID.
struct LatestCall {
    turn: usize,
    kind: IrToolCallKind,
    /// The ID it goes by, if another call had its own one first.
    new_id: Option<String>,
    /// It has no name or is unfinished, so nothing can be its result.
    is_void: bool,
    is_answered: bool,
    /// Another call of this turn has the same ID.
    is_ambiguous: bool,
    /// A call of an earlier turn has the same ID and never got a result.
    has_older: bool,
}

enum Link {
    Answer,
    /// Its call already has a result. It is only certain that this one is for
    /// the same call if no other call with the ID waits.
    Further {
        is_certain: bool,
    },
    Unmatched,
    Ambiguous,
    /// The server made this one. Validation refuses it.
    Server,
}

#[derive(Default)]
struct Links {
    latest: HashMap<String, LatestCall>,
    turn: usize,
    /// Whether the next call starts another turn.
    is_answering: bool,
}

impl Links {
    /// Returns whether the call can be sent. Without a name it cannot, but it
    /// is still the one that a result with its ID belongs to.
    fn add(
        &mut self,
        call: &mut IrToolCall,
        fresh: impl FnOnce() -> Option<String>,
        new_ids: &mut Vec<String>,
    ) -> bool {
        self.turn += usize::from(std::mem::take(&mut self.is_answering));
        // The signature of a call says more than its name, so its loss is
        // left to validation.
        let is_nameless = call.name.trim().is_empty() && call.thought_signature.is_none();
        let earlier = self.latest.get(&call.call_id);
        let is_ambiguous = earlier.is_some_and(|earlier| earlier.turn == self.turn);
        let has_older = earlier.is_some_and(|earlier| earlier.has_older || !earlier.is_answered);
        let own_id = call.call_id.clone();
        let new_id = earlier.and_then(|_| fresh());
        if let Some(id) = &new_id {
            call.call_id.clone_from(id);
            new_ids.push(id.clone());
        }
        let latest = LatestCall {
            turn: self.turn,
            kind: call.kind,
            new_id,
            is_void: is_nameless || call.is_unfinished,
            is_answered: false,
            is_ambiguous,
            has_older,
        };
        self.latest.insert(own_id, latest);
        !is_nameless
    }

    fn answer(&mut self, result: &mut IrToolResult) -> Link {
        self.is_answering = true;
        if !result.execution_is_client {
            return Link::Server;
        }
        let Some(call) = self.latest.get_mut(&result.call_id) else {
            return Link::Unmatched;
        };
        if call.is_ambiguous {
            return Link::Ambiguous;
        }
        if call.is_void {
            return Link::Unmatched;
        }
        result.kind = call.kind;
        if let Some(id) = &call.new_id {
            result.call_id.clone_from(id);
        }
        if std::mem::replace(&mut call.is_answered, true) {
            return Link::Further {
                is_certain: !call.has_older,
            };
        }
        Link::Answer
    }
}

/// Calls that a result without an ID can belong to. Only its place among the
/// results tells which, so that is certain only if all of them get one.
#[derive(Default)]
pub(crate) struct OpenCalls {
    added: usize,
    /// The place of each call that the client gave an ID.
    places: HashMap<String, usize>,
    with_id: BTreeMap<usize, String>,
    without_id: BTreeMap<usize, String>,
    /// The path of a result that went to one of several calls, and whether
    /// the calls with an ID of the client were among them.
    guess: Option<(String, bool)>,
}

impl OpenCalls {
    pub(crate) fn add(&mut self, id: String, has_own_id: bool) {
        self.added += 1;
        if has_own_id {
            self.places.insert(id.clone(), self.added);
            self.with_id.insert(self.added, id);
        } else {
            self.without_id.insert(self.added, id);
        }
    }

    /// A result named this call by its ID.
    pub(crate) fn remove(&mut self, id: &str) {
        if let Some(place) = self.places.get(id) {
            self.with_id.remove(place);
        }
    }

    /// The first open call, or the first one to which the client gave no ID.
    pub(crate) fn next(&mut self, path: &str, any: bool) -> Option<String> {
        let place = |calls: &BTreeMap<usize, String>| calls.keys().next().copied();
        let (named, unnamed) = (place(&self.with_id), place(&self.without_id));
        let is_named = any && named.is_some_and(|at| unnamed.is_none_or(|other| at < other));
        let calls = if is_named {
            &mut self.with_id
        } else {
            &mut self.without_id
        };
        let (_, id) = calls.pop_first()?;
        self.guess = Some((path.to_owned(), any));
        Some(id)
    }

    fn is_empty(&self) -> bool {
        self.with_id.is_empty() && self.without_id.is_empty()
    }

    /// No more results follow. The error is the path of a result that could
    /// also belong to a call that is still open.
    pub(crate) fn close(self) -> Result<(), String> {
        let is_done = |any| self.without_id.is_empty() && (!any || self.with_id.is_empty());
        match self.guess {
            Some((path, any)) if !is_done(any) => Err(path),
            _ => Ok(()),
        }
    }
}

/// Finds the call of a result that has only its name. That is one of the
/// latest turn that called this name.
#[derive(Default)]
pub(crate) struct CallsByName {
    latest: HashMap<String, CallsOfTurn>,
    turn: usize,
    is_answering: bool,
}

#[derive(Default)]
struct CallsOfTurn {
    turn: usize,
    open: OpenCalls,
    /// Whether an earlier turn was interrupted and has a call left.
    has_older: bool,
}

impl CallsByName {
    /// The error is the path of an earlier result that is ambiguous.
    pub(crate) fn add(&mut self, name: &str, id: String) -> Result<(), String> {
        self.turn += usize::from(std::mem::take(&mut self.is_answering));
        let calls = self.latest.entry(name.to_owned()).or_default();
        if calls.turn != self.turn {
            calls.turn = self.turn;
            calls.has_older |= !calls.open.is_empty();
            std::mem::take(&mut calls.open).close()?;
        }
        calls.open.add(id, true);
        Ok(())
    }

    /// The next call starts another turn.
    pub(crate) fn end_turn(&mut self) {
        self.is_answering = true;
    }

    /// A result named this call by its ID.
    pub(crate) fn remove(&mut self, name: &str, id: &str) {
        self.end_turn();
        if let Some(calls) = self.latest.get_mut(name) {
            calls.open.remove(id);
        }
    }

    /// The call that a result with only a name answers, if there is one. The
    /// error is the path of this result, if it could be for an earlier turn.
    pub(crate) fn next(&mut self, name: &str, path: &str) -> Result<Option<String>, String> {
        self.end_turn();
        let Some(calls) = self.latest.get_mut(name) else {
            return Ok(None);
        };
        match calls.open.next(path, true) {
            None if calls.has_older => Err(path.to_owned()),
            id => Ok(id),
        }
    }

    /// No more results follow. The error is the path of an ambiguous one.
    pub(crate) fn close(self) -> Result<(), String> {
        let calls = self.latest.into_values();
        let ambiguous = calls.filter_map(|calls| calls.open.close().err()).min();
        ambiguous.map_or(Ok(()), Err)
    }
}

/// The calls encoded so far, by the message that contains them, each with a
/// place for its result.
pub(crate) struct ToolCalls<R> {
    /// The message of a call, and its position among the calls in there.
    places: HashMap<String, (usize, usize)>,
    results: HashMap<usize, Vec<Option<R>>>,
}

impl<R> ToolCalls<R> {
    pub(crate) fn new() -> Self {
        Self {
            places: HashMap::new(),
            results: HashMap::new(),
        }
    }

    pub(crate) fn add(&mut self, call_id: String, message: usize) {
        let results = self.results.entry(message).or_default();
        self.places.insert(call_id, (message, results.len()));
        results.push(None);
    }

    /// The message of the call that a result answers, and the place for it.
    pub(crate) fn answer(&mut self, call_id: &str) -> Option<(usize, &mut Option<R>)> {
        let &(message, position) = self.places.get(call_id)?;
        let result = self.results.get_mut(&message)?.get_mut(position)?;
        Some((message, result))
    }

    /// The results for the calls of one message, in the order of these calls.
    pub(crate) fn take(&mut self, message: usize) -> Vec<Option<R>> {
        self.results.remove(&message).unwrap_or_default()
    }
}
