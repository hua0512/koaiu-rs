//! Deterministic cleaning of replay fields before encoding.
//!
//! The caller decides which signed material is trusted. The cleaners apply
//! that decision to each carrier and preserve unrelated conversation content.
//! They do not authenticate signatures or decide whether to retry.

use serde_json::{Value, json};

use crate::Dialect;

use super::{
    GEMINI_SIG_KEYS, SKIP_THOUGHT_SIGNATURE, anthropic_redacted_material,
    decode_anthropic_thinking_signature, decode_gemini_signature,
    decode_responses_encrypted_carrier, gemini_material, is_chat_gemini_text_sig_entry,
    needs_origin, nested_responses_encrypted_field, requires_origin,
    responses_encrypted_function_args_value,
};

/// Checks decoded fields that the cleaners can mutate. Escaped keys are already
/// resolved, and large text, image and tool argument values need no byte scan.
#[must_use]
pub fn request_may_need_cleaning(body: &Value, dialect: Dialect, strip_item_ids: bool) -> bool {
    use super::{array_items, gemini_request_parts};

    fn signed_id(id: Option<&Value>) -> bool {
        id.and_then(Value::as_str)
            .is_some_and(|id| id.contains(super::chat_gemini::CHAT_GEMINI_SIG_MARK))
    }

    match dialect {
        Dialect::OpenAiResponses => array_items(body.get("input"))
            .filter_map(Value::as_object)
            .any(|item| {
                item.keys().any(|key| match key.as_str() {
                    "encrypted_content"
                    | "encrypted_function_args"
                    | "thought_signature"
                    | "reasoning_details" => true,
                    "id" | "status" => strip_item_ids,
                    _ => false,
                }) || nested_responses_encrypted_field(item.get("type").and_then(Value::as_str))
                    .is_some_and(|(array_field, _)| {
                        array_items(item.get(array_field)).any(|part| {
                            part.get("type").and_then(Value::as_str) == Some("encrypted_content")
                                && part.get("encrypted_content").is_some()
                        })
                    })
            }),
        Dialect::OpenAiChatCompletions => array_items(body.get("messages")).any(|message| {
            message.get("reasoning_details").is_some()
                || signed_id(message.get("tool_call_id"))
                || array_items(message.get("tool_calls"))
                    .any(|call| signed_id(call.get("id")) || call.get("extra_content").is_some())
        }),
        Dialect::AnthropicMessages => array_items(body.get("messages")).any(|message| {
            message.get("reasoning_details").is_some()
                || array_items(message.get("content")).any(|block| {
                    block.get("reasoning_details").is_some()
                        || block.get("signature").is_some()
                        || block.get("thought_signature").is_some()
                        || block.get("type").and_then(Value::as_str) == Some("redacted_thinking")
                })
        }),
        Dialect::GeminiGenerateContent => gemini_request_parts(body)
            .any(|part| GEMINI_SIG_KEYS.iter().any(|key| part.get(*key).is_some())),
        _ => false,
    }
}

/// Whether a Gemini / Vertex HTTP 400 response rejected a thought signature
/// (`"Invalid thought signature"` or `"Corrupted thought signature"`).
#[must_use]
pub fn is_gemini_thought_signature_refusal(body_text: &str) -> bool {
    let lower = body_text.to_ascii_lowercase();
    lower.contains("invalid thought signature") || lower.contains("corrupted thought signature")
}

fn is_gemini_function_call_part(object: &serde_json::Map<String, Value>) -> bool {
    object.contains_key("functionCall") || object.contains_key("function_call")
}

fn is_empty_thought_shell(object: &serde_json::Map<String, Value>) -> bool {
    !GEMINI_SIG_KEYS.iter().any(|key| object.contains_key(*key))
        && object.get("thought").and_then(Value::as_bool) == Some(true)
        && object
            .get("text")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
        && object.len() <= 2
}

fn for_each_gemini_contents_mut(body: &mut Value, mut visit: impl FnMut(&mut [Value])) {
    if let Some(contents) = body.get_mut("contents").and_then(Value::as_array_mut) {
        visit(contents);
    }
    if let Some(contents) = body
        .get_mut("request")
        .and_then(Value::as_object_mut)
        .and_then(|request| request.get_mut("contents"))
        .and_then(Value::as_array_mut)
    {
        visit(contents);
    }
}

fn set_skip_thought_signature(object: &mut serde_json::Map<String, Value>) -> bool {
    let mut changed = object.remove("thought_signature").is_some();
    if object.get("thoughtSignature").and_then(Value::as_str) != Some(SKIP_THOUGHT_SIGNATURE) {
        object.insert(
            "thoughtSignature".to_owned(),
            Value::String(SKIP_THOUGHT_SIGNATURE.to_owned()),
        );
        changed = true;
    }
    changed
}

fn remove_all_gemini_sig_keys(object: &mut serde_json::Map<String, Value>) -> bool {
    let mut removed = false;
    for key in GEMINI_SIG_KEYS {
        if object.remove(key).is_some() {
            removed = true;
        }
    }
    removed
}

/// Strips Gemini `thoughtSignature` / `thought_signature` fields from both bare
/// Gemini (`contents`) and wrapped Antigravity (`request.contents`) envelopes
/// after a signature refusal, inserting
/// [`SKIP_THOUGHT_SIGNATURE`] on the first `functionCall` / `function_call`
/// part of each model turn.
pub fn strip_gemini_thought_signatures(body: &mut Value) -> bool {
    let mut changed = false;
    for_each_gemini_contents_mut(body, |contents| {
        for content in contents {
            let is_model = content.get("role").and_then(Value::as_str) == Some("model");
            let Some(parts) = content.get_mut("parts").and_then(Value::as_array_mut) else {
                continue;
            };
            let mut first_call_seen = false;
            parts.retain_mut(|part| {
                let Some(obj) = part.as_object_mut() else {
                    return true;
                };
                if is_model && is_gemini_function_call_part(obj) {
                    let is_first_call = !first_call_seen;
                    first_call_seen = true;
                    changed |= if is_first_call {
                        set_skip_thought_signature(obj)
                    } else {
                        remove_all_gemini_sig_keys(obj)
                    };
                    return true;
                }
                let removed = remove_all_gemini_sig_keys(obj);
                changed |= removed;
                !(removed && !is_gemini_function_call_part(obj) && is_empty_thought_shell(obj))
            });
        }
    });
    changed
}

/// Outcome of [`clean_foreign_gemini_thought_signatures`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GeminiCleanReport {
    pub cleaned: usize,
    pub mutated: bool,
}

/// Rewrites or strips every Gemini `thoughtSignature` / `thought_signature`
/// that `keep_material` does not accept across both top-level `contents` and
/// wrapped `request.contents`.
///
/// Per Gemini's parallel function-calling contract only the first
/// `functionCall` / `function_call` of a model turn carries a signature: when
/// foreign call signatures are cleaned and the first call carries no valid
/// signature it receives [`SKIP_THOUGHT_SIGNATURE`], while later parallel calls
/// lose any signature (including redundant bypass sentinels, which mark
/// `mutated` without inflating `cleaned`). Signatures on non-call parts and
/// non-model turns are stripped, and an empty `thought` shell left behind is
/// dropped. Google's bypass sentinel is always allowed on the first call and on
/// non-call parts and never counts as cleaned.
#[must_use]
pub fn clean_foreign_gemini_thought_signatures(
    body: &mut Value,
    keep_material: &mut dyn FnMut(&Value) -> bool,
) -> GeminiCleanReport {
    let mut report = GeminiCleanReport::default();
    let mut keep_signature = |sig: &str| keep_material(&gemini_material(sig));
    for_each_gemini_contents_mut(body, |contents| {
        for content in contents {
            let is_model = content.get("role").and_then(Value::as_str) == Some("model");
            let Some(parts) = content.get_mut("parts").and_then(Value::as_array_mut) else {
                continue;
            };
            let mut first_call_seen = false;
            let mut first_call_has_signature = false;
            let mut any_foreign_call_cleaned = false;
            parts.retain_mut(|part| {
                let Some(object) = part.as_object_mut() else {
                    return true;
                };
                if is_model && is_gemini_function_call_part(object) {
                    let is_first_call = !first_call_seen;
                    first_call_seen = true;
                    if is_first_call {
                        let (has_sig, removed_foreign) = clean_first_model_call_signatures(
                            object,
                            &mut keep_signature,
                            &mut report,
                        );
                        first_call_has_signature = has_sig;
                        any_foreign_call_cleaned |= removed_foreign;
                    } else {
                        any_foreign_call_cleaned |= clean_parallel_model_call_signatures(
                            object,
                            &mut keep_signature,
                            &mut report,
                        );
                    }
                    return true;
                }
                let mut removed_any = false;
                for key in GEMINI_SIG_KEYS {
                    let Some(signature) = object
                        .get(key)
                        .and_then(Value::as_str)
                        .filter(|sig| !sig.is_empty() && *sig != SKIP_THOUGHT_SIGNATURE)
                    else {
                        continue;
                    };
                    if !keep_signature(signature) {
                        object.remove(key);
                        report.cleaned += 1;
                        report.mutated = true;
                        removed_any = true;
                    }
                }
                !(removed_any
                    && !is_gemini_function_call_part(object)
                    && is_empty_thought_shell(object))
            });
            if is_model && any_foreign_call_cleaned && !first_call_has_signature {
                for (call_index, object) in parts
                    .iter_mut()
                    .filter_map(Value::as_object_mut)
                    .filter(|object| is_gemini_function_call_part(object))
                    .enumerate()
                {
                    report.mutated |= if call_index == 0 {
                        set_skip_thought_signature(object)
                    } else {
                        remove_all_gemini_sig_keys(object)
                    };
                }
            }
        }
    });
    report
}

fn clean_first_model_call_signatures(
    object: &mut serde_json::Map<String, Value>,
    keep_signature: &mut impl FnMut(&str) -> bool,
    report: &mut GeminiCleanReport,
) -> (bool, bool) {
    let mut kept_owned_key: Option<&str> = None;
    let mut kept_sentinel_key: Option<&str> = None;
    let mut removed_foreign = false;
    for key in GEMINI_SIG_KEYS {
        let Some(sig) = object
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if sig == SKIP_THOUGHT_SIGNATURE {
            if kept_sentinel_key.is_none() {
                kept_sentinel_key = Some(key);
            } else {
                object.remove(key);
                report.mutated = true;
            }
        } else if keep_signature(sig) {
            if kept_owned_key.is_none() {
                kept_owned_key = Some(key);
            } else {
                object.remove(key);
                report.mutated = true;
            }
        } else {
            object.remove(key);
            report.cleaned += 1;
            report.mutated = true;
            removed_foreign = true;
        }
    }
    if let Some(owned_key) = kept_owned_key {
        if let Some(sentinel_key) = kept_sentinel_key
            && sentinel_key != owned_key
        {
            object.remove(sentinel_key);
            report.mutated = true;
        }
        (true, removed_foreign)
    } else if kept_sentinel_key.is_some() {
        (true, removed_foreign)
    } else if removed_foreign {
        report.mutated |= set_skip_thought_signature(object);
        (true, true)
    } else {
        (false, false)
    }
}

fn clean_parallel_model_call_signatures(
    object: &mut serde_json::Map<String, Value>,
    keep_signature: &mut impl FnMut(&str) -> bool,
    report: &mut GeminiCleanReport,
) -> bool {
    let mut removed_foreign = false;
    for key in GEMINI_SIG_KEYS {
        let Some(sig) = object
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if sig == SKIP_THOUGHT_SIGNATURE {
            object.remove(key);
            report.mutated = true;
        } else if !keep_signature(sig) {
            object.remove(key);
            report.cleaned += 1;
            report.mutated = true;
            removed_foreign = true;
        }
    }
    removed_foreign
}

/// Checks whether an encoded `thought_signature` carried on an Anthropic
/// `tool_use` block or Responses tool-call item should be retained.
fn keep_encoded_gemini_call_signature(
    encoded: &str,
    keep_material: &mut dyn FnMut(&Value) -> bool,
) -> bool {
    if encoded == SKIP_THOUGHT_SIGNATURE {
        return true;
    }
    match decode_gemini_signature(encoded) {
        Ok(Some(signature)) if signature == SKIP_THOUGHT_SIGNATURE => true,
        Ok(Some(signature)) => {
            let material = gemini_material(&signature);
            !needs_origin(&material) || keep_material(&material)
        }
        Ok(None) | Err(_) => false,
    }
}

/// Drops Anthropic thinking carriers that `keep_material` does not accept.
///
/// Scans all `messages[]` regardless of role so foreign `thinking` blocks
/// (native or encoded signature), `redacted_thinking` blocks, and
/// `tool_use.thought_signature` fields are removed while visible text, tool
/// arguments, and the tool calls themselves stay intact. Google's bypass
/// sentinel never needs origin proof and is kept. An empty placeholder text
/// block is inserted only when an `"assistant"` turn becomes empty.
///
/// Returns the number of removed blocks or stripped signatures.
#[must_use]
pub fn clean_foreign_anthropic_thinking(
    body: &mut Value,
    keep_material: &mut dyn FnMut(&Value) -> bool,
) -> usize {
    let mut cleaned = 0;
    for message in body
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        let is_assistant = message.get("role").and_then(Value::as_str) == Some("assistant");
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        let before = blocks.len();
        blocks.retain_mut(|block| match block.get("type").and_then(Value::as_str) {
            Some("thinking") => {
                let Some(signature) = block
                    .get("signature")
                    .and_then(Value::as_str)
                    .filter(|signature| !signature.is_empty())
                else {
                    return true;
                };
                let keep = match decode_anthropic_thinking_signature(signature) {
                    Ok(Some(material)) => !needs_origin(&material) || keep_material(&material),
                    Ok(None) => true,
                    Err(_) => false,
                };
                if keep {
                    true
                } else {
                    cleaned += 1;
                    false
                }
            }
            Some("redacted_thinking") => {
                let data = block
                    .get("data")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if keep_material(&anthropic_redacted_material(data)) {
                    true
                } else {
                    cleaned += 1;
                    false
                }
            }
            Some("tool_use") => {
                let Some(encoded) = block
                    .get("thought_signature")
                    .and_then(Value::as_str)
                    .filter(|encoded| !encoded.is_empty())
                else {
                    return true;
                };
                if !keep_encoded_gemini_call_signature(encoded, keep_material) {
                    block
                        .as_object_mut()
                        .expect("tool_use is an object")
                        .remove("thought_signature");
                    cleaned += 1;
                }
                true
            }
            _ => true,
        });
        // An assistant turn must never reach Anthropic as an empty `content: []`;
        // keep strict user/assistant alternation with a visible placeholder.
        if is_assistant && blocks.len() != before && blocks.is_empty() {
            blocks.push(json!({"type": "text", "text": "(assistant content removed)"}));
        }
    }
    cleaned
}

/// Whether a Responses `summary` / `summary_text` value carries plaintext.
fn has_plaintext_summary(value: Option<&Value>) -> bool {
    match value {
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(Value::Array(items)) => items.iter().any(|item| match item {
            Value::String(text) => !text.trim().is_empty(),
            Value::Object(_) => item
                .get("text")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.trim().is_empty()),
            _ => false,
        }),
        _ => false,
    }
}

/// Outcome of [`clean_foreign_responses_artifacts`].
#[derive(Clone, Default, Eq, PartialEq)]
pub struct ResponsesPreflightCleanReport {
    /// Encrypted carriers or call signatures stripped from the input.
    pub cleaned_encrypted: usize,
    /// Provider-issued `id` / `status` fields stripped from input items.
    pub cleaned_item_ids: usize,
    /// An encrypted compaction item lacks a plaintext summary for reconstruction.
    pub unreconstructable_compaction: bool,
    /// Opaque material retained for the caller to identify the original issuer.
    pub unreconstructable_compaction_material: Option<Value>,
}

/// Cleans Responses replay artifacts that `keep_material` does not accept.
///
/// Foreign `reasoning.encrypted_content` is dropped together with its item when
/// no plaintext summary survives; compaction items are stripped to their
/// plaintext summary or, when none exists, reported as unreconstructable so the
/// caller can fail closed. Foreign call signatures lose only the signature.
/// With `strip_item_ids`, provider-issued item `id` / `status` fields are
/// removed while `call_id` links and `item_reference.id` stay untouched.
///
/// Returns counts of what changed; the body mutation is deterministic.
#[must_use]
pub fn clean_foreign_responses_artifacts(
    body: &mut Value,
    keep_material: &mut dyn FnMut(&Value) -> bool,
    strip_item_ids: bool,
) -> ResponsesPreflightCleanReport {
    let mut report = ResponsesPreflightCleanReport::default();
    let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) else {
        return report;
    };
    // Compact in one pass. Stop inspecting the remaining history at the first
    // unresolvable compaction so its material is the one reported to the caller.
    items.retain_mut(|item| {
        if report.unreconstructable_compaction {
            return true;
        }
        let Some(object) = item.as_object_mut() else {
            return true;
        };
        let kind = object
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let is_reference = kind == "item_reference";
        let remove_signature = matches!(
            kind,
            "function_call" | "custom_tool_call" | "tool_search_call"
        ) && object
            .get("thought_signature")
            .and_then(Value::as_str)
            .is_some_and(|sig| {
                !sig.is_empty() && !keep_encoded_gemini_call_signature(sig, keep_material)
            });
        let mut remove_encrypted = false;
        if let Some(encrypted) = object
            .get("encrypted_content")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            let (keep, material) = match decode_responses_encrypted_carrier(kind, encrypted) {
                Ok(Some(material)) => (
                    !needs_origin(&material) || keep_material(&material),
                    Some(material),
                ),
                Ok(None) => (true, None),
                Err(_) => (false, None),
            };
            if !keep {
                match kind {
                    "compaction" | "compaction_summary" | "context_compaction"
                        if !has_plaintext_summary(
                            object.get("summary").or_else(|| object.get("summary_text")),
                        ) =>
                    {
                        report.unreconstructable_compaction = true;
                        report.unreconstructable_compaction_material = material;
                        return true;
                    }
                    "reasoning" if !has_plaintext_summary(object.get("summary")) => {
                        report.cleaned_encrypted += 1;
                        return false;
                    }
                    _ => remove_encrypted = true,
                }
            }
        }
        let is_agent_message = kind == "agent_message";
        let nested_field = nested_responses_encrypted_field(Some(kind));
        let remove_args = object
            .get("encrypted_function_args")
            .and_then(Value::as_str)
            .is_some_and(|args| {
                !args.is_empty()
                    && !keep_material(&responses_encrypted_function_args_value(kind, args))
            });
        let mut drop_empty_agent_message = false;
        let mut empty_tool_output_field: Option<&'static str> = None;
        if let Some((array_field, part_item_type)) = nested_field
            && let Some(Value::Array(parts)) = object.get_mut(array_field)
        {
            let had_parts = !parts.is_empty();
            let mut removed_any = false;
            parts.retain(|part| {
                if part.get("type").and_then(Value::as_str) != Some("encrypted_content") {
                    return true;
                }
                let Some(encoded) = part
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .filter(|encoded| !encoded.is_empty())
                else {
                    return true;
                };
                let keep = match decode_responses_encrypted_carrier(part_item_type, encoded) {
                    Ok(Some(material)) => !needs_origin(&material) || keep_material(&material),
                    Ok(None) => true,
                    Err(_) => false,
                };
                if keep {
                    true
                } else {
                    report.cleaned_encrypted += 1;
                    removed_any = true;
                    false
                }
            });
            if removed_any && had_parts && parts.is_empty() {
                if is_agent_message {
                    drop_empty_agent_message = true;
                } else {
                    // Tool outputs stay paired with their preceding `call_id`.
                    empty_tool_output_field = Some(array_field);
                }
            }
        }
        if drop_empty_agent_message {
            return false;
        }
        if let Some(array_field) = empty_tool_output_field {
            object.insert(array_field.to_owned(), Value::String(String::new()));
        }
        for (remove, field) in [
            (remove_signature, "thought_signature"),
            (remove_encrypted, "encrypted_content"),
            (remove_args, "encrypted_function_args"),
        ] {
            if remove {
                object.remove(field);
                report.cleaned_encrypted += 1;
            }
        }
        if strip_item_ids {
            let removed_id = !is_reference && object.remove("id").is_some();
            let removed_status = object.remove("status").is_some();
            if removed_id || removed_status {
                report.cleaned_item_ids += 1;
            }
        }
        true
    });
    report
}

/// Visits encrypted compaction items that carry no plaintext summary in a
/// Responses request without allocating a `Vec<Value>`.
pub fn visit_unreconstructable_compaction_materials<B>(
    body: &Value,
    mut visit: impl FnMut(super::ReplayMaterialRef<'_>) -> std::ops::ControlFlow<B>,
) -> std::ops::ControlFlow<B> {
    for item in body
        .get("input")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(item_type) = item.get("type").and_then(Value::as_str).filter(|kind| {
            matches!(
                *kind,
                "compaction" | "compaction_summary" | "context_compaction"
            )
        }) else {
            continue;
        };
        let Some(encrypted) = item
            .get("encrypted_content")
            .and_then(Value::as_str)
            .filter(|encrypted| !encrypted.is_empty())
        else {
            continue;
        };
        if has_plaintext_summary(item.get("summary").or_else(|| item.get("summary_text"))) {
            continue;
        }
        if let Ok(Some(material)) =
            super::decode_responses_encrypted_carrier_ref(item_type, encrypted)
        {
            visit(material)?;
        }
    }
    std::ops::ControlFlow::Continue(())
}

/// Drops Compatible Chat `reasoning_details` entries that carry provider-bound
/// material `keep_material` does not accept, across all `messages[]` regardless
/// of role and for both array and non-array `reasoning_details` shapes.
///
/// Plaintext and `google-gemini-v1` text-signature carriers survive this pass.
/// For Gemini signatures use [`super::clean_foreign_chat_gemini_signatures`].
/// When every entry is removed the `reasoning_details` key is removed too.
///
/// Returns the number of removed entries.
#[must_use]
pub fn clean_foreign_compatible_reasoning(
    body: &mut Value,
    keep_material: &mut dyn FnMut(&Value) -> bool,
) -> usize {
    let mut cleaned = 0;
    for message in body
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        let Some(object) = message.as_object_mut() else {
            continue;
        };
        let mut remove_field = false;
        match object.get_mut("reasoning_details") {
            Some(Value::Array(details)) => {
                let before = details.len();
                details.retain(|entry| {
                    entry.as_object().is_some_and(is_chat_gemini_text_sig_entry)
                        || !requires_origin(entry)
                        || keep_material(entry)
                });
                let removed = before - details.len();
                if removed > 0 {
                    cleaned += removed;
                    remove_field = details.is_empty();
                }
            }
            Some(value) => {
                let drop_value = !value.as_object().is_some_and(is_chat_gemini_text_sig_entry)
                    && requires_origin(value)
                    && !keep_material(value);
                if drop_value {
                    cleaned += 1;
                    remove_field = true;
                }
            }
            None => {}
        }
        if remove_field {
            object.remove("reasoning_details");
        }
    }
    cleaned
}

redacted_debug!(ResponsesPreflightCleanReport);
