//! Tool-argument rules shared by JSON and SSE conversions.

use std::borrow::Cow;

use serde_json::{Value, json};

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

/// Finds the bracket that completes arguments while they arrive in pieces. A
/// tool can also take a plain value, which can be complete at any point. Then
/// this is where the value starts.
#[derive(Debug, Default)]
pub(crate) struct LastBracket {
    depth: usize,
    is_string: bool,
    is_escaped: bool,
    is_found: bool,
}

impl LastBracket {
    /// The length of what the next piece has before that bracket.
    pub(crate) fn before(&mut self, piece: &str) -> usize {
        if self.is_found {
            return 0;
        }
        for (at, byte) in piece.bytes().enumerate() {
            match byte {
                _ if self.is_escaped => self.is_escaped = false,
                b'\\' if self.is_string => self.is_escaped = true,
                b'"' if self.depth > 0 => self.is_string = !self.is_string,
                _ if self.is_string => {}
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' if self.depth > 1 => self.depth -= 1,
                b' ' | b'\t' | b'\n' | b'\r' => {}
                _ if self.depth == 0 || matches!(byte, b'}' | b']') => {
                    self.is_found = true;
                    return at;
                }
                _ => {}
            }
        }
        piece.len()
    }
}

/// Free-form input as an object. An unfinished input keeps its object open,
/// so it cannot pass for a complete call.
pub(crate) fn wrap_input(input: &str, is_finished: bool) -> String {
    let mut arguments = json!({ "input": input }).to_string();
    if !is_finished {
        arguments.truncate(arguments.len() - "\"}".len());
    }
    arguments
}

/// A finished free-form call whose object is broken or ambiguous.
const MALFORMED_INPUT: DialectError =
    DialectError::UnexpectedShape("free-form tool input is in a malformed object");

/// The free-form input in the arguments of a function, which has the form of
/// [`wrap_input`]. A model can also write the input itself without the object
/// around it, and gets exactly that text. An object that has the member
/// `input` is never such a text, also if it is broken.
///
/// An unfinished call has the part of its input that arrived.
pub(crate) fn read_input(arguments: &str, is_finished: bool) -> Result<Cow<'_, str>> {
    let Some(object) = read_object(arguments) else {
        return Ok(Cow::Borrowed(arguments));
    };
    if !is_finished {
        return Ok(match object.inputs {
            Inputs::One(value) => Cow::Owned(string_prefix(value)),
            Inputs::None | Inputs::Several => Cow::Borrowed(""),
        });
    }
    let syntax = serde_json::from_str::<serde::de::IgnoredAny>(arguments);
    match object.inputs {
        // Without a member, `{}` is how a function says that it has no input.
        Inputs::None => match syntax {
            Ok(_) if object.is_empty => Ok(Cow::Borrowed("")),
            Err(error) if error.is_eof() => Err(MALFORMED_INPUT),
            _ => Ok(Cow::Borrowed(arguments)),
        },
        Inputs::One(value) if syntax.is_ok() => {
            let text = string_len(value).ok_or(MALFORMED_INPUT)?;
            let text = serde_json::from_str(&value[..text]).map_err(|_| MALFORMED_INPUT)?;
            Ok(Cow::Owned(text))
        }
        Inputs::One(_) | Inputs::Several => Err(MALFORMED_INPUT),
    }
}

/// The members `input` of an object.
enum Inputs<'a> {
    None,
    /// Its value and all that follows it.
    One(&'a str),
    Several,
}

struct Object<'a> {
    is_empty: bool,
    inputs: Inputs<'a>,
}

const JSON_SPACE: [char; 4] = [' ', '\t', '\n', '\r'];

/// Find the top-level members `input`, also in an object that is broken or
/// has no end. `None` if the text is none, like code in braces.
fn read_object(text: &str) -> Option<Object<'_>> {
    let text = text.trim_start_matches(JSON_SPACE).strip_prefix('{')?;
    let mut rest = text.trim_start_matches(JSON_SPACE);
    let mut object = Object {
        is_empty: rest.starts_with('}'),
        inputs: Inputs::None,
    };
    let mut is_first = !object.is_empty;
    while !rest.is_empty() && !object.is_empty {
        let member = string_len(rest).and_then(|key| {
            let (key, rest) = rest.split_at(key);
            let rest = rest.trim_start_matches(JSON_SPACE);
            // The text can end before the value.
            let value = rest.strip_prefix(':').or(rest.is_empty().then_some(""))?;
            Some((key, value.trim_start_matches(JSON_SPACE)))
        });
        let Some((key, value)) = member else {
            return (!is_first).then_some(object);
        };
        is_first = false;
        if serde_json::from_str::<Cow<'_, str>>(key).is_ok_and(|key| key == "input") {
            object.inputs = match object.inputs {
                Inputs::None => Inputs::One(value),
                _ => Inputs::Several,
            };
        }
        let next = value[value_len(value)..].trim_start_matches(JSON_SPACE);
        match next.strip_prefix(',') {
            Some(next) => rest = next.trim_start_matches(JSON_SPACE),
            None => break,
        }
    }
    Some(object)
}

/// The length of the string at the start with its quotes, or of all the text
/// if the string has no end.
fn string_len(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut at = usize::from(bytes.first() == Some(&b'"'));
    if at == 0 {
        return None;
    }
    while let Some(found) = memchr::memchr2(b'"', b'\\', bytes.get(at..).unwrap_or_default()) {
        at += found;
        if bytes[at] == b'"' {
            return Some(at + 1);
        }
        at += 2;
    }
    Some(bytes.len())
}

/// The length of the value at the start, by its quotes and brackets alone.
fn value_len(text: &str) -> usize {
    if let Some(len) = string_len(text) {
        return len;
    }
    let bytes = text.as_bytes();
    let mut depth = 0_usize;
    let mut at = 0;
    while let Some(byte) = bytes.get(at) {
        match byte {
            b'"' => {
                at += string_len(&text[at..]).unwrap_or(1);
                continue;
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' if depth > 1 => depth -= 1,
            // The end of a list or an object is a part of it.
            b'}' | b']' => return at + depth,
            b',' if depth == 0 => return at,
            _ => {}
        }
        at += 1;
    }
    bytes.len()
}

/// The text of a JSON string up to its end, or up to the first character that
/// is not valid or did not arrive in full.
fn string_prefix(text: &str) -> String {
    let Some(text) = text.strip_prefix('"') else {
        return String::new();
    };
    let bytes = text.as_bytes();
    let unit = |at: usize| {
        let digits = text.get(at..at + 6)?.strip_prefix("\\u")?;
        let is_hex = digits.bytes().all(|digit| digit.is_ascii_hexdigit());
        is_hex.then(|| u32::from_str_radix(digits, 16).ok())?
    };
    let mut at = 0;
    while let Some(byte) = bytes.get(at) {
        at += match (byte, bytes.get(at + 1)) {
            (b'"' | 0..=0x1f, _) => break,
            (b'\\', Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't')) => 2,
            (b'\\', _) => match (unit(at), unit(at + 6)) {
                (Some(0xd800..=0xdbff), Some(0xdc00..=0xdfff)) => 12,
                (Some(0xd800..=0xdfff) | None, _) => break,
                _ => 6,
            },
            _ => 1,
        };
    }
    serde_json::from_str(&format!("\"{}\"", &text[..at])).unwrap_or_default()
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
