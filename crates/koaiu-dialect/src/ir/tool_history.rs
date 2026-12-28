//! Links the calls and results of a history while a request is encoded, and
//! counts what the encoder leaves out or repairs.

use std::collections::HashMap;

use crate::diagnostics::{Omission, Repair};

/// Counts only. Names, IDs and contents belong to the client.
#[derive(Clone, Debug, Default)]
pub(crate) struct ToolHistory {
    pub unanswered_calls: usize,
    pub malformed_calls: usize,
    pub unmatched_results: usize,
    pub repeated_results: usize,
    pub moved_results: usize,
    pub marked_calls: usize,
}

impl ToolHistory {
    pub(crate) fn omissions(&self) -> impl Iterator<Item = Omission> {
        let found = [
            any(self.unanswered_calls).map(Omission::UnansweredCalls),
            any(self.malformed_calls).map(Omission::MalformedCalls),
            any(self.unmatched_results).map(Omission::UnmatchedResults),
            any(self.repeated_results).map(Omission::RepeatedResults),
        ];
        found.into_iter().flatten()
    }

    pub(crate) fn repairs(&self) -> impl Iterator<Item = Repair> {
        let found = [
            any(self.moved_results).map(Repair::MovedResults),
            any(self.marked_calls).map(Repair::MarkedCalls),
        ];
        found.into_iter().flatten()
    }
}

fn any(count: usize) -> Option<usize> {
    (count > 0).then_some(count)
}

/// The calls encoded so far, by the message that contains them, each with a
/// place for its result. A result can only answer a call that came before it.
///
/// Expects the call IDs that [`super::separate_repeated_calls`] leaves, of
/// which no two are the same.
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
