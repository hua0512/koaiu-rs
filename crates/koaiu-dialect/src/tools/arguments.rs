//! Exact tool-argument sanitation shared by JSON and SSE conversions.

use serde_json::Value;

pub const MAX_BUFFERED_READ_ARGUMENT_BYTES: usize = 256 * 1024;

/// Removes the invalid empty `pages` override emitted for the exact `Read`
/// tool. Other tools and non-empty values are unchanged.
pub fn sanitize_read_input(tool_name: &str, input: &mut Value) -> bool {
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
pub fn sanitize_buffered_read_arguments(arguments: &str) -> Option<String> {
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
