//! Tool-argument rules shared by JSON and SSE conversions.

use std::borrow::Cow;

use serde_json::Value;

use crate::{DialectError, Result, ir::IrOutputToolCall};

/// Status of a call that the reply ended before its arguments were complete.
pub(crate) const INCOMPLETE: &str = "incomplete";

/// The text of arguments. Some clients and upstreams give the object itself
/// instead of its text. An empty one says that there are no arguments, like
/// the text `{}`. `None` says nothing.
pub(crate) fn argument_text(arguments: Option<&Value>) -> Option<Cow<'_, str>> {
    match arguments? {
        Value::Null => None,
        Value::String(text) => Some(Cow::Borrowed(text)),
        value => Some(Cow::Owned(value.to_string())),
    }
}

/// Whether the text is not yet a complete JSON value. Only a reply that
/// stopped early makes this normal. It is malformed output otherwise.
pub(crate) fn is_unfinished(arguments: &str) -> bool {
    serde_json::from_str::<serde::de::IgnoredAny>(arguments).is_err()
}

/// A finished call whose arguments a format that needs an object cannot carry.
pub(crate) const NOT_AN_OBJECT: DialectError =
    DialectError::UnexpectedShape("tool arguments are not a JSON object");

/// Whether [`completed_object`] accepts the text, without building the value.
pub(crate) fn is_object(arguments: &str) -> bool {
    let arguments = arguments.trim_start();
    arguments.is_empty() || arguments.starts_with('{') && !is_unfinished(arguments)
}

/// Arguments for the formats that carry them as an object. Returns `None`
/// for an unfinished call, which such a format can only omit.
pub(crate) fn object_arguments(call: &IrOutputToolCall) -> Result<Option<Value>> {
    if call.status.as_deref() == Some(INCOMPLETE) && is_unfinished(&call.arguments) {
        return Ok(None);
    }
    completed_object(&call.arguments).map(Some)
}

/// The object of a completed call. Empty text means a call without arguments.
pub(crate) fn completed_object(arguments: &str) -> Result<Value> {
    if arguments.trim().is_empty() {
        return Ok(Value::Object(serde_json::Map::new()));
    }
    serde_json::from_str(arguments)
        .ok()
        .filter(Value::is_object)
        .ok_or(NOT_AN_OBJECT)
}

pub(crate) const MAX_BUFFERED_READ_ARGUMENT_BYTES: usize = 256 * 1024;

/// Removes the invalid empty `pages` override emitted for the exact `Read`
/// tool. Other tools and non-empty values are unchanged.
pub(crate) fn sanitize_read_input(tool_name: &str, input: &mut Value) -> bool {
    if tool_name != "Read" {
        return false;
    }
    let Some(object) = input.as_object_mut() else {
        return false;
    };
    if object.get("pages").and_then(Value::as_str) != Some("") {
        return false;
    }
    object.remove("pages");
    true
}

/// Parses one bounded `Read` argument object and returns its sanitized JSON.
#[must_use]
pub(crate) fn sanitize_buffered_read_arguments(arguments: &str) -> Option<String> {
    if arguments.len() > MAX_BUFFERED_READ_ARGUMENT_BYTES {
        return None;
    }
    let mut input = if arguments.trim().is_empty() {
        Value::Object(serde_json::Map::new())
    } else {
        serde_json::from_str(arguments).ok()?
    };
    if !input.is_object() {
        return None;
    }
    sanitize_read_input("Read", &mut input);
    serde_json::to_string(&input).ok()
}
