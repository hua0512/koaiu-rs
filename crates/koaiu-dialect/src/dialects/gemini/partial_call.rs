//! Incremental `partialArgs` + `willContinue` function-call assembler for
//! Gemini 3+ streaming responses.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use super::FunctionCall;
pub(crate) fn incomplete_partial_call_error(
    target: koaiu_protocol::Dialect,
) -> crate::DialectError {
    crate::diagnostics::ConversionDiagnostic::rejected(
        koaiu_protocol::Dialect::GeminiGenerateContent,
        target,
        "/candidates/0/content/parts/0/functionCall",
        crate::diagnostics::ConversionCode::UnsupportedContent,
    )
    .into()
}

const MAX_PARTIAL_CALL_BYTES: usize = 8 * 1024 * 1024;
const MAX_JSON_PATH_DEPTH: usize = 32;
const MAX_JSON_PATH_ARRAY_INDEX: usize = 4096;

/// Accumulator for a single Gemini 3+ streamed `functionCall` whose arguments
/// arrive incrementally via `partialArgs` + `willContinue`.
#[derive(Debug)]
pub(crate) struct PartialFunctionCall {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) thought_signature: Option<String>,
    args: Value,
    continuing_paths: BTreeSet<String>,
    accumulated_bytes: usize,
}

impl Default for PartialFunctionCall {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            thought_signature: None,
            args: Value::Object(Map::new()),
            continuing_paths: BTreeSet::new(),
            accumulated_bytes: 0,
        }
    }
}

#[derive(Debug)]
enum JsonPathSegment {
    Field(String),
    Index(usize),
}

impl PartialFunctionCall {
    pub(crate) fn apply_chunk(
        &mut self,
        call: &FunctionCall,
        thought_signature: Option<String>,
    ) -> crate::Result<()> {
        if !call.name.is_empty() {
            if self.name.is_empty() {
                self.name = call.name.clone();
            } else if self.name != call.name {
                return Err(crate::DialectError::UnexpectedShape(
                    "streamed Gemini partial functionCall changed name mid-call",
                ));
            }
        }
        if !call.id.is_empty() {
            if self.id.is_empty() {
                self.id = call.id.clone();
            } else if self.id != call.id {
                return Err(crate::DialectError::UnexpectedShape(
                    "streamed Gemini partial functionCall changed id mid-call",
                ));
            }
        }
        if let Some(signature) = thought_signature.filter(|sig| !sig.is_empty()) {
            self.thought_signature = Some(signature);
        }
        if let Some(partial_args) = call.partial_args.as_ref().and_then(Value::as_array) {
            for entry in partial_args {
                self.apply_partial_arg(entry)?;
            }
        }
        Ok(())
    }

    #[must_use]
    pub(crate) fn into_function_call(self) -> (FunctionCall, Option<String>) {
        (
            FunctionCall {
                name: self.name,
                args: Some(self.args),
                partial_args: None,
                will_continue: false,
                id: self.id,
                extra: Map::new(),
            },
            self.thought_signature,
        )
    }

    fn apply_partial_arg(&mut self, entry: &Value) -> crate::Result<()> {
        let Some(object) = entry.as_object() else {
            return Err(crate::DialectError::UnexpectedShape(
                "Gemini partialArgs entry must be a JSON object",
            ));
        };
        let Some(json_path) = object.get("jsonPath").and_then(Value::as_str) else {
            return Err(crate::DialectError::UnexpectedShape(
                "Gemini partialArgs entry is missing jsonPath",
            ));
        };
        let segments = parse_json_path(json_path)?;
        let will_continue = object
            .get("willContinue")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let value_bytes = if let Some(text) = object.get("stringValue").and_then(Value::as_str) {
            text.len()
        } else if object.contains_key("numberValue")
            || object.contains_key("boolValue")
            || object.contains_key("nullValue")
        {
            16
        } else {
            0
        };
        self.accumulated_bytes = self
            .accumulated_bytes
            .saturating_add(value_bytes)
            .saturating_add(json_path.len());
        if self.accumulated_bytes > MAX_PARTIAL_CALL_BYTES {
            return Err(crate::DialectError::UnexpectedShape(
                "streamed Gemini partialArgs exceeded byte cap",
            ));
        }

        if let Some(raw_string) = object.get("stringValue") {
            let Some(text) = raw_string.as_str() else {
                return Err(crate::DialectError::UnexpectedShape(
                    "Gemini partialArgs stringValue must be a JSON string",
                ));
            };
            let slot =
                ensure_json_path_slot(&mut self.args, &segments, &mut self.accumulated_bytes)?;
            if self.continuing_paths.contains(json_path)
                && let Value::String(existing) = slot
            {
                existing.push_str(text);
            } else {
                *slot = Value::String(text.to_owned());
            }
        } else if let Some(number) = object.get("numberValue") {
            if !number.is_number() {
                return Err(crate::DialectError::UnexpectedShape(
                    "Gemini partialArgs numberValue must be a JSON number",
                ));
            }
            let slot =
                ensure_json_path_slot(&mut self.args, &segments, &mut self.accumulated_bytes)?;
            *slot = number.clone();
        } else if let Some(boolean) = object.get("boolValue") {
            if !boolean.is_boolean() {
                return Err(crate::DialectError::UnexpectedShape(
                    "Gemini partialArgs boolValue must be a JSON boolean",
                ));
            }
            let slot =
                ensure_json_path_slot(&mut self.args, &segments, &mut self.accumulated_bytes)?;
            *slot = boolean.clone();
        } else if object.contains_key("nullValue") {
            let slot =
                ensure_json_path_slot(&mut self.args, &segments, &mut self.accumulated_bytes)?;
            *slot = Value::Null;
        }

        if will_continue {
            self.continuing_paths.insert(json_path.to_owned());
        } else {
            self.continuing_paths.remove(json_path);
        }
        Ok(())
    }
}

fn parse_json_path(path: &str) -> crate::Result<Vec<JsonPathSegment>> {
    let Some(mut rest) = path.strip_prefix('$') else {
        return Err(crate::DialectError::UnexpectedShape(
            "Gemini partialArgs jsonPath must start with '$'",
        ));
    };
    let mut segments = Vec::new();
    while !rest.is_empty() {
        if segments.len() >= MAX_JSON_PATH_DEPTH {
            return Err(crate::DialectError::UnexpectedShape(
                "Gemini partialArgs jsonPath exceeded max depth",
            ));
        }
        if let Some(after_dot) = rest.strip_prefix('.') {
            let end = after_dot.find(['.', '[']).unwrap_or(after_dot.len());
            let name = &after_dot[..end];
            if name.is_empty()
                || name
                    .chars()
                    .any(|ch| ch.is_whitespace() || matches!(ch, ']' | '\'' | '"'))
            {
                return Err(crate::DialectError::UnexpectedShape(
                    "invalid field selector in Gemini partialArgs jsonPath",
                ));
            }
            segments.push(JsonPathSegment::Field(name.to_owned()));
            rest = &after_dot[end..];
        } else if let Some(after_open) = rest.strip_prefix('[') {
            if let Some(quote) = after_open
                .chars()
                .next()
                .filter(|c| *c == '\'' || *c == '"')
            {
                let mut key = String::new();
                let mut closed_at = None;
                let mut escaped = false;
                for (idx, ch) in after_open[quote.len_utf8()..].char_indices() {
                    if escaped {
                        match ch {
                            'n' => key.push('\n'),
                            'r' => key.push('\r'),
                            't' => key.push('\t'),
                            other => key.push(other),
                        }
                        escaped = false;
                    } else if ch == '\\' {
                        escaped = true;
                    } else if ch == quote {
                        let next_byte = idx + ch.len_utf8();
                        let tail = &after_open[quote.len_utf8() + next_byte..];
                        if let Some(after_close) = tail.strip_prefix(']') {
                            closed_at = Some(after_close);
                            break;
                        }
                        return Err(crate::DialectError::UnexpectedShape(
                            "missing ']' after quoted key in Gemini partialArgs jsonPath",
                        ));
                    } else {
                        key.push(ch);
                    }
                }
                let Some(remaining) = closed_at else {
                    return Err(crate::DialectError::UnexpectedShape(
                        "unterminated quoted key in Gemini partialArgs jsonPath",
                    ));
                };
                segments.push(JsonPathSegment::Field(key));
                rest = remaining;
            } else {
                let Some(close) = after_open.find(']') else {
                    return Err(crate::DialectError::UnexpectedShape(
                        "unterminated index in Gemini partialArgs jsonPath",
                    ));
                };
                let index_str = &after_open[..close];
                let index: usize = index_str.parse().map_err(|_| {
                    crate::DialectError::UnexpectedShape(
                        "invalid array index in Gemini partialArgs jsonPath",
                    )
                })?;
                if index > MAX_JSON_PATH_ARRAY_INDEX {
                    return Err(crate::DialectError::UnexpectedShape(
                        "Gemini partialArgs array index exceeded cap",
                    ));
                }
                segments.push(JsonPathSegment::Index(index));
                rest = &after_open[close + 1..];
            }
        } else {
            return Err(crate::DialectError::UnexpectedShape(
                "invalid syntax in Gemini partialArgs jsonPath",
            ));
        }
    }
    if segments.is_empty() {
        return Err(crate::DialectError::UnexpectedShape(
            "Gemini partialArgs jsonPath must address a property",
        ));
    }
    Ok(segments)
}

fn ensure_json_path_slot<'a>(
    root: &'a mut Value,
    segments: &[JsonPathSegment],
    accumulated_bytes: &mut usize,
) -> crate::Result<&'a mut Value> {
    let mut current = root;
    for (idx, segment) in segments.iter().enumerate() {
        let next_is_index = matches!(segments.get(idx + 1), Some(JsonPathSegment::Index(_)));
        match segment {
            JsonPathSegment::Field(key) => {
                if !current.is_object() {
                    *current = Value::Object(Map::new());
                }
                let map = current.as_object_mut().expect("object ensured above");
                current = map.entry(key.clone()).or_insert_with(|| {
                    if next_is_index {
                        Value::Array(Vec::new())
                    } else if idx + 1 < segments.len() {
                        Value::Object(Map::new())
                    } else {
                        Value::Null
                    }
                });
            }
            JsonPathSegment::Index(position) => {
                if !current.is_array() {
                    *current = Value::Array(Vec::new());
                }
                let array = current.as_array_mut().expect("array ensured above");
                if array.len() <= *position {
                    let growth = (*position + 1).saturating_sub(array.len());
                    *accumulated_bytes =
                        accumulated_bytes.saturating_add(growth.saturating_mul(16));
                    if *accumulated_bytes > MAX_PARTIAL_CALL_BYTES {
                        return Err(crate::DialectError::UnexpectedShape(
                            "streamed Gemini partialArgs exceeded byte cap",
                        ));
                    }
                    array.resize(*position + 1, Value::Null);
                }
                current = &mut array[*position];
                if idx + 1 < segments.len() && current.is_null() {
                    *current = if next_is_index {
                        Value::Array(Vec::new())
                    } else {
                        Value::Object(Map::new())
                    };
                }
            }
        }
    }
    Ok(current)
}
