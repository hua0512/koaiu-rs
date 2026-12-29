//! Which call of a Chat stream an entry of `tool_calls` belongs to.

use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

use crate::{DialectError, Result};

const CHANGED_IDENTITY: DialectError =
    DialectError::UnexpectedShape("Chat tool identity changed within a stream slot");
const UNCLEAR_CALL: DialectError =
    DialectError::UnexpectedShape("Chat tool arguments do not say which call they belong to");
const INVALID_INDEX: DialectError = DialectError::UnexpectedShape("Chat tool call index");

/// The calls of one stream by their index. Some upstreams leave the index out.
#[derive(Debug, Default)]
pub(crate) struct CallPlaces {
    calls: BTreeMap<u64, Identity>,
    /// The call with each ID. `None` if several have it, which some upstreams do.
    by_id: HashMap<String, Option<u64>>,
}

#[derive(Debug, Default)]
struct Identity {
    id: String,
    name: String,
    is_custom: Option<bool>,
}

fn text<'a>(fields: Option<&'a Value>, name: &str) -> Option<&'a str> {
    let text = fields?.get(name)?.as_str()?;
    (!text.is_empty()).then_some(text)
}

impl CallPlaces {
    /// The index of the call that an entry starts or continues, and how many
    /// bytes were kept to know it. An entry must agree with the earlier ones.
    pub(crate) fn place(&mut self, entry: &Value) -> Result<(u64, usize)> {
        let kind = |name: &str| {
            entry.get("type").and_then(Value::as_str) == Some(name)
                || entry.get(name).is_some_and(Value::is_object)
        };
        let is_custom = kind("custom").then_some(true);
        let is_custom = is_custom.or_else(|| kind("function").then_some(false));
        let id = text(Some(entry), "id");
        let name = [entry.get("function"), entry.get("custom")];
        let name = name.into_iter().find_map(|payload| text(payload, "name"));
        let known = id.and_then(|id| self.by_id.get(id)).copied();

        let index = entry.get("index").filter(|index| !index.is_null());
        let index = index.map(|index| index.as_u64().ok_or(INVALID_INDEX));
        let index = index.transpose()?;
        let index = match (index, known) {
            (Some(index), _) => index,
            // A name starts another call, also with an ID that is in use.
            (None, Some(known)) if name.is_none() => known.ok_or(UNCLEAR_CALL)?,
            (None, _) if id.is_none() && name.is_none() && !self.calls.is_empty() => {
                let mut open = self.calls.keys();
                match (open.next(), open.next()) {
                    (Some(only), None) => *only,
                    _ => return Err(UNCLEAR_CALL),
                }
            }
            (None, _) => {
                let last = self.calls.keys().next_back();
                let next = last.map_or(Some(0), |last| last.checked_add(1));
                next.ok_or(CHANGED_IDENTITY)?
            }
        };
        if known.is_some() && name.is_none() && !self.calls.contains_key(&index) {
            return Err(CHANGED_IDENTITY);
        }
        let call = self.calls.entry(index).or_default();
        let mut kept = 0;
        for (old, new) in [(&mut call.id, id), (&mut call.name, name)] {
            let new = new.unwrap_or_default();
            if old.is_empty() {
                kept += new.len();
                new.clone_into(old);
            } else if !new.is_empty() && new != old {
                return Err(CHANGED_IDENTITY);
            }
        }
        if is_custom.is_some_and(|new| new != *call.is_custom.get_or_insert(new)) {
            return Err(CHANGED_IDENTITY);
        }
        if let Some(id) = id {
            match self.by_id.get_mut(id) {
                Some(known) if *known != Some(index) => *known = None,
                Some(_) => {}
                None => {
                    kept += id.len();
                    self.by_id.insert(id.to_owned(), Some(index));
                }
            }
        }
        Ok((index, kept))
    }
}
