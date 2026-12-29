//! IDs that carry a Gemini signature.
//!
//! Chat has no field for the signature of a call, so it travels as a suffix of
//! the call ID. Clients of every format send such an ID back as it is. Taking
//! the suffix off renames the ID, so all its occurrences change together and
//! two IDs never become one.

use std::{
    collections::{HashMap, HashSet},
    fmt,
};

use serde_json::Value;

use super::{
    ParsedChatGeminiSig, ReplayMaterialRef, SKIP_THOUGHT_SIGNATURE, array_items,
    parse_chat_signed_id, strip_chat_signed_id,
};
use crate::Dialect;

impl ParsedChatGeminiSig<'_> {
    /// What needs proof of its origin. Google's bypass marker does not.
    pub(super) fn material(&self) -> Option<ReplayMaterialRef<'_>> {
        match self {
            Self::Unsigned => None,
            Self::Kept { key, .. } => Some(ReplayMaterialRef::GeminiSignatureKey(key)),
            Self::Inline { signature, .. } => (signature != SKIP_THOUGHT_SIGNATURE)
                .then_some(ReplayMaterialRef::GeminiSignature(signature)),
        }
    }
}

/// The path of an ID in its item, and whether the ID is introduced there.
/// Otherwise it refers to an ID that another item introduces.
type Field = (&'static str, bool);

const CHAT_CALL: &[Field] = &[("id", true)];

fn fields(item: &Value, dialect: Dialect) -> &'static [Field] {
    let kind = item.get("type").and_then(Value::as_str).unwrap_or_default();
    match dialect {
        Dialect::OpenAiChatCompletions => &[("tool_call_id", false)],
        // An input item without a type or a role is a reference.
        Dialect::OpenAiResponses
            if kind == "item_reference" || (kind.is_empty() && item.get("role").is_none()) =>
        {
            &[("id", false)]
        }
        Dialect::OpenAiResponses if kind.ends_with("_output") => {
            &[("call_id", false), ("id", true)]
        }
        // An item ID can repeat the call ID after a prefix.
        Dialect::OpenAiResponses => &[
            ("call_id", true),
            ("id", true),
            ("approval_request_id", false),
        ],
        Dialect::AnthropicMessages if kind.ends_with("tool_use") => {
            &[("id", true), ("caller/tool_id", false)]
        }
        Dialect::AnthropicMessages => &[("tool_use_id", false), ("caller/tool_id", false)],
        Dialect::GeminiGenerateContent => &[
            ("functionCall/id", true),
            ("function_call/id", true),
            ("functionResponse/id", false),
            ("function_response/id", false),
        ],
        _ => &[],
    }
}

fn ids_at<'a>(item: &'a Value, fields: &'static [Field]) -> impl Iterator<Item = (Field, &'a str)> {
    fields.iter().filter_map(move |field| {
        let mut keys = field.0.split('/');
        let id = keys.try_fold(item, |value, key| value.get(key))?.as_str()?;
        Some((*field, id))
    })
}

/// The IDs in one message, item, block or part, of a request or a reply.
pub(super) fn ids_of(item: &Value, dialect: Dialect) -> impl Iterator<Item = &str> {
    let calls = item
        .get("tool_calls")
        .filter(|_| dialect == Dialect::OpenAiChatCompletions);
    let calls = array_items(calls).flat_map(|call| ids_at(call, CHAT_CALL));
    ids_at(item, fields(item, dialect))
        .chain(calls)
        .map(|(_, id)| id)
}

/// Visit every ID of a request in wire order, with its JSON pointer.
fn walk<'a>(
    body: &'a Value,
    dialect: Dialect,
    mut visit: impl FnMut(&'a str, bool, fmt::Arguments<'_>),
) {
    let list = |parent: &'a Value, key: &str| array_items(parent.get(key)).enumerate();
    let mut visit_at = |item: &'a Value, fields, path: fmt::Arguments<'_>| {
        for ((field, introduces), id) in ids_at(item, fields) {
            visit(id, introduces, format_args!("{path}/{field}"));
        }
    };
    match dialect {
        Dialect::OpenAiChatCompletions => {
            for (at, message) in list(body, "messages") {
                let path = format_args!("/messages/{at}");
                visit_at(message, fields(message, dialect), path);
                for (index, call) in list(message, "tool_calls") {
                    visit_at(call, CHAT_CALL, format_args!("{path}/tool_calls/{index}"));
                }
            }
        }
        Dialect::OpenAiResponses => {
            for (at, item) in list(body, "input") {
                visit_at(item, fields(item, dialect), format_args!("/input/{at}"));
            }
        }
        Dialect::AnthropicMessages => {
            for (at, message) in list(body, "messages") {
                for (index, block) in list(message, "content") {
                    let path = format_args!("/messages/{at}/content/{index}");
                    visit_at(block, fields(block, dialect), path);
                }
            }
        }
        Dialect::GeminiGenerateContent => {
            for root in ["", "/request"] {
                let Some(request) = body.pointer(root) else {
                    continue;
                };
                for (at, content) in list(request, "contents") {
                    for (index, part) in list(content, "parts") {
                        let path = format_args!("{root}/contents/{at}/parts/{index}");
                        visit_at(part, fields(part, dialect), path);
                    }
                }
            }
        }
        _ => {}
    }
}

struct Occurrence<'a, P> {
    id: &'a str,
    at: P,
    introduces: bool,
    /// The ID that this one stands for. `None` if the request does not say.
    names: Option<&'a str>,
}

/// All IDs of a request in which at least one carries a signature. `P` tells
/// where an ID is, by default as a JSON pointer.
pub(super) struct SignedIds<'a, P = String> {
    all: Vec<Occurrence<'a, P>>,
    /// IDs that cannot change, because a reference would lose its target.
    fixed: Vec<&'a str>,
}

/// A position and the ID to put there.
pub(super) type Rename<P = String> = (P, String);

impl<'a> SignedIds<'a> {
    pub(super) fn find(body: &'a Value, dialect: Dialect) -> Option<Self> {
        let mut is_signed = false;
        walk(body, dialect, |id, _, _| {
            is_signed = is_signed || strip_chat_signed_id(id) != id;
        });
        if !is_signed {
            return None;
        }
        let mut all = Vec::new();
        walk(body, dialect, |id, introduces, path| {
            all.push((path.to_string(), id, introduces));
        });
        Some(Self::link(all, dialect))
    }
}

/// The calls and results of a decoded Chat history without their signatures.
///
/// `ids` holds each ID in wire order, and whether a call introduces it there.
/// Returns the IDs that change, or the position of a result that does not say
/// which of several calls it belongs to. A result without any call is fine.
pub(crate) fn unsigned_chat_ids<P: Copy>(ids: Vec<(P, &str, bool)>) -> Result<Vec<Rename<P>>, P> {
    let is_signed = |id: &str| strip_chat_signed_id(id) != id;
    if !ids.iter().any(|(_, id, _)| is_signed(id)) {
        return Ok(Vec::new());
    }
    let ids = SignedIds::link(ids, Dialect::OpenAiChatCompletions);
    let mut called = HashSet::new();
    for at in &ids.all {
        let own = strip_chat_signed_id(at.id);
        if at.introduces {
            called.insert(own);
        } else if at.names.is_none() && called.contains(own) {
            return Err(at.at);
        }
    }
    Ok(ids.rename(is_signed).0)
}

impl<'a, P: Clone> SignedIds<'a, P> {
    /// Find out which ID each occurrence stands for.
    fn link(ids: Vec<(P, &'a str, bool)>, dialect: Dialect) -> Self {
        let introduced = ids.iter().filter(|(.., introduces)| *introduces);
        let introduced: HashSet<&str> = introduced.map(|(_, id, _)| *id).collect();
        // Chat pairs calls and results by the ID without its signature, so the
        // two can be spelled differently. Like the decoder, look for the one
        // call that still waits for a result.
        let is_chat = dialect == Dialect::OpenAiChatCompletions;
        let mut waiting = HashMap::<&str, HashSet<&str>>::new();
        let mut answered = HashMap::<&str, &str>::new();
        let mut fixed = Vec::new();
        let link = |(at, id, introduces)| {
            let itself = introduced.contains(id).then_some(id);
            let mut names = itself;
            if is_chat {
                let own = strip_chat_signed_id(id);
                let open = waiting.entry(own).or_default();
                if introduces {
                    open.insert(id);
                } else if !open.remove(id) && (own == id || itself.is_none()) {
                    names = match open.len() {
                        // A result can repeat.
                        0 => itself.or_else(|| answered.get(id).copied()),
                        1 => open.drain().next(),
                        _ => None,
                    };
                    match names {
                        Some(call) => answered.insert(id, call),
                        None => {
                            fixed.extend(open.drain());
                            answered.remove(id)
                        }
                    };
                }
            }
            fixed.extend(names.is_none().then_some(id));
            Occurrence {
                id,
                at,
                introduces,
                names,
            }
        };
        let all = ids.into_iter().map(link).collect();
        Self { all, fixed }
    }

    /// Distinct IDs, in wire order.
    pub(super) fn distinct(&self) -> impl Iterator<Item = &'a str> {
        let mut seen = HashSet::new();
        self.all
            .iter()
            .map(|at| at.id)
            .filter(move |id| seen.insert(*id))
    }

    pub(super) fn fixed(&self) -> &[&'a str] {
        &self.fixed
    }

    /// Take the signature off every ID that `loses` it. An ID that is in use
    /// already gets a number, in wire order, so the names stay the same while
    /// a conversation grows. Returns the number of signatures as well.
    pub(super) fn rename(&self, loses: impl Fn(&str) -> bool) -> (Vec<Rename<P>>, usize) {
        let mut used = HashSet::<String>::new();
        for at in &self.all {
            if !loses(at.id) && at.names.is_none_or(|target| !loses(target)) {
                used.insert(at.id.to_owned());
                used.insert(strip_chat_signed_id(at.id).to_owned());
            }
        }
        let mut names = HashMap::<&str, String>::new();
        let mut last_number = HashMap::<&str, usize>::new();
        for at in &self.all {
            if !at.introduces || !loses(at.id) || names.contains_key(at.id) {
                continue;
            }
            // A blank ID would mean that there is none.
            let own = match strip_chat_signed_id(at.id) {
                own if own.trim().is_empty() => "call",
                own => own,
            };
            let mut name = own.to_owned();
            while !used.insert(name.clone()) {
                let number = last_number.entry(own).or_insert(1);
                *number += 1;
                name = format!("{own}_{number}");
            }
            names.insert(at.id, name);
        }
        let mut renames = Vec::new();
        let mut removed = 0;
        for at in &self.all {
            let is_lost = loses(at.id);
            removed += usize::from(is_lost);
            let name = match at.names {
                Some(target) if loses(target) => &names[target],
                Some(target) if is_lost => target,
                None if is_lost => strip_chat_signed_id(at.id),
                _ => continue,
            };
            if name != at.id {
                renames.push((at.at.clone(), name.to_owned()));
            }
        }
        (renames, removed)
    }
}

pub(super) fn apply(body: &mut Value, renames: Vec<Rename>) {
    for (path, name) in renames {
        if let Some(id) = body.pointer_mut(&path) {
            *id = Value::String(name);
        }
    }
}

/// The material that an ID carries.
pub(super) fn material_of(id: &str) -> Option<Value> {
    let parsed = parse_chat_signed_id(id);
    parsed.material().map(ReplayMaterialRef::into_value)
}
