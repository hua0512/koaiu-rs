//! Blocks of a reply that the provider did not finish.
//!
//! A stream shows such a block like any other and marks its end. A whole reply
//! has it in `incomplete_content`, apart from the complete blocks and with
//! types of its own. It only informs. No client can run it, and no provider
//! takes it back as history.

use std::collections::HashSet;

use serde_json::{Map, Value, json};

use super::types::{ContentBlock, KnownBlock};
use crate::{DialectError, Result, ir::value_nonempty};

type Fields = Map<String, Value>;

pub(crate) const INCOMPLETE_CONTENT: &str = "incomplete_content";
const INCOMPLETE_TEXT: &str = "incomplete_text";
/// Some providers also use this type for a normal block.
const INCOMPLETE_TOOL_USE: &str = "incomplete_tool_use";

fn kind(block: &Fields) -> &str {
    let kind = block.get("type").and_then(Value::as_str);
    kind.unwrap_or_default()
}

/// Whether a block says of itself that it is unfinished. This counts for any
/// input, also if it is complete JSON, and for any stop reason.
pub(crate) fn says_unfinished(block: &Fields) -> bool {
    block.get("incomplete") == Some(&Value::Bool(true)) || kind(block) == INCOMPLETE_TOOL_USE
}

/// Whether the event that opens or closes a block says this about it, with a
/// field of its own or in the block that it contains.
pub(crate) fn event_says_unfinished(event: &Fields) -> bool {
    let block = event.get("content_block").and_then(Value::as_object);
    event.get("incomplete") == Some(&Value::Bool(true)) || block.is_some_and(says_unfinished)
}

fn given_text<'a>(block: &'a Fields, key: &str) -> Option<&'a str> {
    let text = block.get(key).and_then(Value::as_str);
    text.filter(|text| !text.trim().is_empty())
}

/// The ID of a call with the type for unfinished ones. `None` if the block does
/// not show which call it is. Then it stays an unknown block. Two different IDs
/// are an error, because a result for one of them could answer another call.
pub(super) fn unfinished_call_id(block: &Fields) -> Result<Option<&str>> {
    if kind(block) != INCOMPLETE_TOOL_USE {
        return Ok(None);
    }
    let ids = [given_text(block, "tool_use_id"), given_text(block, "id")];
    if let [Some(one), Some(other)] = ids
        && one != other
    {
        return Err(DialectError::UnexpectedShape("anthropic tool identity"));
    }
    let is_missing_or = |key, is_valid: fn(&Value) -> bool| {
        let value = block.get(key);
        value.is_none_or(|value| value.is_null() || is_valid(value))
    };
    let is_call = given_text(block, "name").is_some()
        && is_missing_or("tool_use_id", Value::is_string)
        && is_missing_or("id", Value::is_string)
        && is_missing_or("input", Value::is_object)
        && is_missing_or("partial_json", Value::is_string);
    let [one, other] = ids;
    Ok(one.or(other).filter(|_| is_call))
}

/// Such a call as a normal one that has the mark.
pub(super) fn unfinished_call(block: &mut Fields) -> Result<Option<KnownBlock>> {
    let Some(id) = unfinished_call_id(block)?.map(str::to_owned) else {
        return Ok(None);
    };
    let mut extra = std::mem::take(block);
    for key in ["type", "id", "tool_use_id"] {
        extra.remove(key);
    }
    extra.insert("incomplete".to_owned(), true.into());
    let Some(Value::String(name)) = extra.remove("name") else {
        return Ok(None);
    };
    let input = extra.remove("input").filter(Value::is_object);
    Ok(Some(KnownBlock::ToolUse {
        id,
        name,
        input: input.unwrap_or_else(|| json!({})),
        extra,
    }))
}

/// Take the entries out of `incomplete_content` that can be blocks of a stream.
/// The others stay there and mean nothing for other formats: their form in a
/// stream is not known, or they do not show which call they are. A result for
/// the ID of a complete block must stay the result of that block.
pub(crate) fn take_partial(message: &mut Fields) -> Vec<Fields> {
    let entries = message.get(INCOMPLETE_CONTENT).and_then(Value::as_array);
    if entries.is_none_or(Vec::is_empty) {
        return Vec::new();
    }
    let own_id = |block: &Fields| match kind(block) {
        INCOMPLETE_TOOL_USE => unfinished_call_id(block).ok()?.map(str::to_owned),
        _ => given_text(block, "id").map(str::to_owned),
    };
    let content = message.get("content").and_then(Value::as_array);
    let content = content.into_iter().flatten().filter_map(Value::as_object);
    let mut ids: HashSet<String> = content.filter_map(own_id).collect();
    let Some(Value::Array(entries)) = message.get_mut(INCOMPLETE_CONTENT) else {
        return Vec::new();
    };
    let taken = entries.extract_if(.., |entry| {
        let Value::Object(entry) = entry else {
            return false;
        };
        let id = own_id(entry);
        let is_block = match kind(entry) {
            INCOMPLETE_TEXT => entry.get("text").is_some_and(Value::is_string),
            INCOMPLETE_TOOL_USE => id.is_some(),
            "tool_use" => false,
            _ => says_unfinished(entry),
        };
        is_block && id.is_none_or(|id| ids.insert(id))
    });
    let taken = taken.filter_map(|entry| match entry {
        Value::Object(entry) => Some(entry),
        _ => None,
    });
    taken.collect()
}

/// What other formats can have of these entries, as normal blocks with the
/// mark.
pub(super) fn partial_blocks(message: &mut Fields) -> Result<Vec<ContentBlock>> {
    let mut blocks = Vec::new();
    for mut entry in take_partial(message) {
        if kind(&entry) != INCOMPLETE_TEXT {
            blocks.extend(unfinished_call(&mut entry)?);
        } else if let Some(Value::String(text)) = entry.remove("text") {
            entry.remove("type");
            entry.insert("incomplete".to_owned(), true.into());
            blocks.push(KnownBlock::Text { text, extra: entry });
        }
    }
    Ok(blocks.into_iter().map(ContentBlock::Known).collect())
}

/// The entry of `incomplete_content` for a streamed block. `json` is the input
/// that arrived. A block without a known entry keeps its type and gets the
/// mark, as does a call with two IDs.
pub(crate) fn into_partial(mut block: Fields, json: String) -> Value {
    let id = given_text(&block, "id").map(str::to_owned);
    let other = given_text(&block, "tool_use_id");
    let id = id.filter(|id| other.is_none_or(|other| other == id));
    match (kind(&block), id) {
        ("text", _) => {
            block.insert("type".to_owned(), INCOMPLETE_TEXT.into());
        }
        ("tool_use" | INCOMPLETE_TOOL_USE, Some(id)) => {
            let input = block.remove("input").filter(value_nonempty);
            let json = match input {
                Some(input) if json.is_empty() => input.to_string(),
                _ => json,
            };
            block.remove("id");
            block.insert("type".to_owned(), INCOMPLETE_TOOL_USE.into());
            block.insert("tool_use_id".to_owned(), id.into());
            block.insert("partial_json".to_owned(), json.into());
            block.entry("toolset_name").or_insert(Value::Null);
        }
        _ => {
            block.insert("incomplete".to_owned(), true.into());
            if !json.is_empty() {
                block.insert("partial_json".to_owned(), json.into());
            }
        }
    }
    block.into()
}

/// The opposite of [`into_partial`]: make an entry from [`take_partial`] the
/// block that a stream opens. Returns the input that follows.
pub(crate) fn open_partial(block: &mut Fields) -> Option<String> {
    let mut seed = None;
    match kind(block) {
        INCOMPLETE_TEXT => {
            block.insert("type".to_owned(), "text".into());
            return None;
        }
        INCOMPLETE_TOOL_USE => {
            if let Ok(Some(id)) = unfinished_call_id(block) {
                let id = id.into();
                block.insert("id".to_owned(), id);
            }
            block.remove("tool_use_id");
            block.insert("type".to_owned(), "tool_use".into());
            seed = block.insert("input".to_owned(), json!({}));
        }
        _ => {
            block.remove("incomplete");
        }
    }
    match block.remove("partial_json") {
        Some(Value::String(json)) => Some(json),
        _ => seed.filter(value_nonempty).map(|input| input.to_string()),
    }
}
