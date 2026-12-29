//! What the items of a Responses reply say about its calls. The decoders of
//! streams and whole replies and the bridges of the format share these rules.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use serde_json::Value;

use crate::{
    ir::flatten_namespace_tool_name,
    tools::arguments::{INCOMPLETE, argument_text, is_unfinished},
};

pub(crate) const CHANGED_IDENTITY: &str = "a tool call changed its identity within the stream";
const SHARED_NAME: &str =
    "two tools of the reply have the same name in a format without namespaces";
const UNCLEAR_CALL: &str = "a tool call event does not say which open call it belongs to";
pub(crate) const LATE_ARGUMENTS: &str = "tool arguments changed after their call had ended";
const CHANGED_TEXT: &str = "tool arguments contradict what was streamed before";
const UNCLEAR_TEXT: &str = "tool arguments either repeat or continue those of their item";

/// What the arguments of a function show about their end.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Arguments {
    Missing,
    BrokenOff,
    Whole,
}

impl Arguments {
    fn of(text: &str) -> Self {
        match text {
            "" => Self::Missing,
            _ if is_unfinished(text) => Self::BrokenOff,
            _ => Self::Whole,
        }
    }
}

/// Whether a call is complete. `None` if only the rest of the reply can tell.
///
/// `arguments` are those of a function. Free-form input has none.
/// `is_cut_short` is how the reply ended, if it already did.
pub(crate) fn is_call_finished(
    status: Option<&str>,
    arguments: Option<&str>,
    is_cut_short: Option<bool>,
) -> Option<bool> {
    is_finished(status, arguments.map(Arguments::of), is_cut_short)
}

fn is_finished(
    status: Option<&str>,
    arguments: Option<Arguments>,
    is_cut_short: Option<bool>,
) -> Option<bool> {
    match (status, is_cut_short) {
        (Some(INCOMPLETE), _) => Some(false),
        (Some("in_progress"), is_cut_short) => is_cut_short.map(|is_cut_short| !is_cut_short),
        // Only without a status do the arguments speak for the call.
        (None, _) if arguments == Some(Arguments::Whole) => Some(true),
        (None, Some(is_cut_short)) => Some(!is_cut_short),
        // The event alone says that the call ended, unless its text denies it.
        (None, None) if arguments == Some(Arguments::BrokenOff) => None,
        _ => Some(true),
    }
}

/// The index of each item that has an ID. An item keeps both for the whole
/// reply, so an event that names a call by both must name the same one twice.
#[derive(Debug, Default)]
pub(crate) struct ItemIds {
    places: HashMap<String, usize>,
    named: HashSet<usize>,
}

impl ItemIds {
    /// The index of the item that an event names by its index, its ID or both.
    /// `None` if it names none, or if the ID is new.
    pub(crate) fn find(
        &self,
        index: Option<usize>,
        id: Option<&str>,
    ) -> Result<Option<usize>, &'static str> {
        let known = id.and_then(|id| self.get(id));
        match index {
            Some(index) if known.is_some_and(|known| known != index) => Err(CHANGED_IDENTITY),
            Some(index) if known.is_none() && id.is_some() && self.has_id(index) => {
                Err(CHANGED_IDENTITY)
            }
            _ => Ok(index.or(known)),
        }
    }

    /// Like [`Self::find`] for an event of a call. One that names no known item
    /// belongs to the only one of `open` that it can mean, or to none of them.
    pub(crate) fn find_call(
        &self,
        index: Option<usize>,
        id: Option<&str>,
        open: impl Iterator<Item = usize>,
    ) -> Result<Option<usize>, &'static str> {
        if let Some(index) = self.find(index, id)? {
            return Ok(Some(index));
        }
        let mut open = open.filter(|index| id.is_none() || !self.has_id(*index));
        match (open.next(), open.next()) {
            (only, None) => Ok(only),
            _ => Err(UNCLEAR_CALL),
        }
    }

    pub(crate) fn get(&self, id: &str) -> Option<usize> {
        self.places.get(id).copied()
    }

    fn has_id(&self, index: usize) -> bool {
        self.named.contains(&index)
    }

    pub(crate) fn len(&self) -> usize {
        self.places.len()
    }

    /// Give an item its ID. Items other than calls can take over one.
    pub(crate) fn bind(&mut self, id: &str, index: usize) {
        self.named.insert(index);
        if let Some(place) = self.places.get_mut(id) {
            *place = index;
        } else {
            self.places.insert(id.to_owned(), index);
        }
    }
}

/// The names of the called tools in a format without namespaces. They are those
/// that the declarations of the tools have there. Each stands for one tool.
#[derive(Debug, Default)]
pub(crate) struct ToolNames(HashMap<String, (String, String)>);

impl ToolNames {
    pub(crate) fn flat(&mut self, namespace: &str, name: &str) -> Result<String, &'static str> {
        let flat = if namespace.is_empty() || name.is_empty() {
            name.to_owned()
        } else {
            flatten_namespace_tool_name(namespace, name)
        };
        self.bind(&flat, namespace, name)?;
        Ok(flat)
    }

    /// Note the tool behind a name that the client has. Its namespace can
    /// still be missing.
    pub(crate) fn bind(
        &mut self,
        flat: &str,
        namespace: &str,
        name: &str,
    ) -> Result<(), &'static str> {
        let Some((known_namespace, known_name)) = self.0.get_mut(flat) else {
            let tool = (namespace.to_owned(), name.to_owned());
            self.0.insert(flat.to_owned(), tool);
            return Ok(());
        };
        if known_namespace.is_empty() {
            namespace.clone_into(known_namespace);
        }
        let is_same = known_name == name && (namespace.is_empty() || known_namespace == namespace);
        is_same.then_some(()).ok_or(SHARED_NAME)
    }
}

/// Where each item of the last event is, as far as its ID or its call ID says.
/// `calls` are the calls that the stream showed.
pub(crate) fn known_items<'a>(
    items: &[Value],
    ids: &ItemIds,
    calls: impl Iterator<Item = (usize, &'a str)>,
) -> Vec<Option<usize>> {
    let mut by_call_id = HashMap::new();
    for (index, call_id) in calls.filter(|(_, call_id)| !call_id.is_empty()) {
        let same = by_call_id.entry(call_id);
        same.and_modify(|index| *index = None)
            .or_insert(Some(index));
    }
    let known = items.iter().map(|item| {
        let by_id = text_field(item, "id").and_then(|id| ids.get(id));
        // A reused call ID names only the first item that has it.
        let same = text_field(item, "call_id").and_then(|id| by_call_id.get_mut(id));
        let same = same.and_then(Option::take);
        by_id.or(same)
    });
    known.collect()
}

/// A field that has a text. An empty one says nothing.
pub(crate) fn text_field<'a>(fields: &'a Value, name: &str) -> Option<&'a str> {
    let text = fields.get(name).and_then(Value::as_str);
    text.filter(|text| !text.is_empty())
}

/// What a finished text adds to what was streamed of it, or `None` if it
/// contradicts that. An empty one only holds its place. If events did not name
/// their part, `known` can be the text of several.
pub(crate) fn added_text<'a>(known: &str, whole: &'a str, is_named: bool) -> Option<&'a str> {
    let rest = whole.strip_prefix(known);
    rest.or_else(|| (whole.is_empty() || !is_named && known.contains(whole)).then_some(""))
}

/// The field of an item or a done event that has the text of the call.
pub(crate) fn text_key(is_custom: bool) -> &'static str {
    if is_custom { "input" } else { "arguments" }
}

/// The arguments of a function or the input of a free-form call. Each method
/// that takes more of it returns the number of new bytes.
#[derive(Debug, Default)]
pub(crate) struct CallText {
    is_custom: bool,
    text: String,
    /// The length of the text that the call started with, while it is unclear
    /// whether the deltas repeat this text or continue it.
    start: usize,
    /// How much of this text the deltas repeated so far.
    repeated: usize,
    /// The last copy of the item said that it still runs.
    is_running: bool,
    /// Whether the call is complete, as far as something said so.
    is_finished: Option<bool>,
    /// What was read from the text since it changed. A stream can repeat small
    /// events for a long text.
    shape: Option<Shape>,
    /// An object that has the same value as the text.
    object: Option<Value>,
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    arguments: Option<Arguments>,
    /// Which text it is does not depend on a later copy.
    is_clear: bool,
}

impl CallText {
    pub(crate) fn new(is_custom: bool) -> Self {
        Self {
            is_custom,
            ..Self::default()
        }
    }

    pub(crate) fn is_custom(&self) -> bool {
        self.is_custom
    }

    /// The field that has the text in an item or a done event.
    pub(crate) fn key(&self) -> &'static str {
        text_key(self.is_custom)
    }

    /// The text up to where it is certain.
    pub(crate) fn known(&self) -> &str {
        match self.start {
            0 => &self.text,
            start => &self.text[..start],
        }
    }

    /// Whether each delta simply adds to the text.
    pub(crate) fn is_plain(&self) -> bool {
        self.start == 0
    }

    /// The arguments of a function, which end visibly.
    pub(crate) fn arguments(&self) -> Option<&str> {
        (!self.is_custom).then(|| self.known())
    }

    /// The text of an item or of a done event. `None` if it shows none.
    fn read<'a>(&self, shown: Option<&'a Value>) -> Option<Cow<'a, str>> {
        argument_text(shown.filter(|value| !self.is_custom || value.is_string()))
            .filter(|text| !text.is_empty())
    }

    /// Take over the text of the event that opens the call. An empty object
    /// only holds the place. A repeated event can be older than the deltas.
    pub(crate) fn begin(
        &mut self,
        shown: Option<&Value>,
        status: Option<&str>,
    ) -> Result<usize, &'static str> {
        self.is_running |= matches!(status, Some("in_progress" | INCOMPLETE));
        let Some(shown) = self.read(shown) else {
            return Ok(0);
        };
        if !self.is_custom && shown == "{}" || self.text.starts_with(&*shown) {
            return Ok(0);
        }
        if !self.text.is_empty() {
            return Err(CHANGED_TEXT);
        }
        if self.has_ended() {
            return Err(LATE_ARGUMENTS);
        }
        self.text = shown.into_owned();
        self.start = self.text.len();
        self.changed();
        Ok(self.start)
    }

    fn changed(&mut self) {
        self.shape = None;
        self.object = None;
    }

    fn shape(&mut self) -> Shape {
        let read = || Shape {
            arguments: self.arguments().map(Arguments::of),
            is_clear: self.continued().is_ok(),
        };
        let shape = self.shape.unwrap_or_else(read);
        self.shape = Some(shape);
        shape
    }

    pub(crate) fn push(&mut self, delta: &str) -> Result<usize, &'static str> {
        if self.has_ended() {
            return Err(LATE_ARGUMENTS);
        }
        self.changed();
        let expected = &self.text[self.repeated..self.start];
        let new = if let Some(new) = delta.strip_prefix(expected) {
            self.repeated = self.start;
            new
        } else if expected.starts_with(delta) {
            self.repeated += delta.len();
            return Ok(0);
        } else if self.arguments().is_some_and(|start| !is_unfinished(start)) {
            return Err(CHANGED_TEXT);
        } else {
            let before = self.text.len();
            self.text.extend_from_within(..self.repeated);
            self.text.push_str(delta);
            self.start = 0;
            self.repeated = 0;
            return Ok(self.text.len() - before);
        };
        self.text.push_str(new);
        Ok(new.len())
    }

    /// Take over a copy of the whole text. An empty one only holds its place.
    /// Any other must have all of the text so far, and nothing more if the
    /// call already ended with it.
    pub(crate) fn merge(&mut self, shown: Option<&Value>) -> Result<usize, &'static str> {
        self.is_running = false;
        let Some(text) = self.read(shown) else {
            return Ok(0);
        };
        let is_over = self.has_ended() && self.is_settled();
        // An object can be spelled in another way than its text.
        if let Some(object) = shown.filter(|value| value.is_object()) {
            if self.object.as_ref() == Some(object) {
                return Ok(0);
            }
            let added = self.finish().unwrap_or_default();
            if serde_json::from_str::<Value>(self.known()).is_ok_and(|known| known == *object) {
                self.object = Some(object.clone());
                return Ok(added);
            }
        }
        let (start, more) = self.text.split_at(self.start);
        let rest = text.strip_prefix(start).ok_or(CHANGED_TEXT)?;
        let continued = rest.strip_prefix(&start[..self.repeated]);
        if !rest.starts_with(more) && !continued.is_some_and(|rest| rest.starts_with(more)) {
            return Err(CHANGED_TEXT);
        }
        let added = text.len() - self.text.len();
        if is_over && added > 0 {
            return Err(LATE_ARGUMENTS);
        }
        if added > 0 || self.start > 0 {
            self.text = text.into_owned();
            self.start = 0;
            self.repeated = 0;
            self.changed();
        }
        Ok(added)
    }

    /// Decide between the two readings of the deltas if no copy of the text
    /// follows. The braces show it for a function. `None` if they repeated it.
    fn continued(&self) -> Result<Option<String>, &'static str> {
        if self.repeated == 0 || !self.is_custom && !is_unfinished(&self.text) {
            return Ok(None);
        }
        let (start, more) = self.text.split_at(self.start);
        let continued = [start, &start[..self.repeated], more].concat();
        if self.is_custom || is_unfinished(&continued) {
            return Err(UNCLEAR_TEXT);
        }
        Ok(Some(continued))
    }

    /// Take over what an event, an item or the end of the reply says about the
    /// end of the call. A complete call stays complete. The result is that of
    /// [`is_call_finished`].
    pub(crate) fn end(&mut self, status: Option<&str>, is_cut_short: Option<bool>) -> Option<bool> {
        if !self.has_ended() {
            self.is_running |= status == Some("in_progress");
            // Only another status takes back that the call broke off.
            let status = status.or(self.is_finished.map(|_| INCOMPLETE));
            let status = status.or(self.is_running.then_some("in_progress"));
            let is_finished = is_finished(status, self.shape().arguments, is_cut_short);
            self.is_finished = is_finished.or(self.is_finished);
        }
        self.is_finished
    }

    /// Whether the call is known to be complete.
    pub(crate) fn has_ended(&self) -> bool {
        self.is_finished == Some(true)
    }

    /// Whether the arguments look complete although the call broke off.
    pub(crate) fn hides_cut(&mut self) -> bool {
        self.is_finished == Some(false) && self.shape().arguments == Some(Arguments::Whole)
    }

    /// Whether a call that ended has its text. Otherwise a later copy can
    /// still bring it.
    pub(crate) fn is_settled(&mut self) -> bool {
        !self.text.is_empty() && self.shape().is_clear
    }

    /// No copy of the text follows.
    pub(crate) fn finish(&mut self) -> Result<usize, &'static str> {
        if self.is_plain() {
            return Ok(0);
        }
        let continued = self.continued()?;
        let added = continued.as_ref().map_or(0, |_| self.repeated);
        self.text = continued.unwrap_or_else(|| std::mem::take(&mut self.text));
        self.start = 0;
        self.repeated = 0;
        self.changed();
        Ok(added)
    }

    /// The call has no end. Only the certain part of its text stays.
    pub(crate) fn cut(&mut self) {
        let known = self.known().len();
        self.text.truncate(known);
        self.start = 0;
        self.repeated = 0;
        self.changed();
    }
}
