//! Remove replay state that the host does not vouch for.
//!
//! Each function applies the host's decision to the carriers of one format
//! and preserves unrelated conversation content. They return how many carriers
//! they removed. A removed signature keeps the call or text it belonged to,
//! except where the format links the two.

use std::ops::ControlFlow;

use serde_json::{Map, Value, json};

use super::{
    GEMINI_SIG_KEYS, ReplayMaterialRef, SKIP_THOUGHT_SIGNATURE,
    decode_anthropic_thinking_signature_ref, decode_gemini_signature,
    decode_responses_encrypted_carrier_ref, nested_responses_encrypted_field, request::ReplayTrust,
};
use crate::{Result, dialects::responses::is_marked_call};

fn is_gemini_function_call_part(object: &Map<String, Value>) -> bool {
    object.contains_key("functionCall") || object.contains_key("function_call")
}

fn is_empty_thought_shell(object: &Map<String, Value>) -> bool {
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

fn set_skip_thought_signature(object: &mut Map<String, Value>) -> bool {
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

fn remove_all_gemini_sig_keys(object: &mut Map<String, Value>) -> bool {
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

/// What [`clean_gemini`] did. Removing a redundant bypass sentinel changes
/// the body without counting as a removed signature.
#[derive(Default)]
pub(super) struct GeminiCleaning {
    pub(super) cleaned: usize,
    pub(super) mutated: bool,
}

/// Remove every `thoughtSignature` / `thought_signature` that the host does
/// not vouch for, in top-level `contents` and wrapped `request.contents`.
///
/// Only the first call of a model turn carries a signature. When a foreign
/// call signature is removed and the first call has no usable one, it receives
/// [`SKIP_THOUGHT_SIGNATURE`], and later parallel calls lose any signature.
/// An empty `thought` shell left behind is dropped. Google's bypass sentinel
/// stays on the first call and on other parts.
pub(super) fn clean_gemini(body: &mut Value, trust: &mut ReplayTrust<'_>) -> GeminiCleaning {
    let mut report = GeminiCleaning::default();
    let mut keep_signature = |sig: &str| trust.keeps(&ReplayMaterialRef::GeminiSignature(sig));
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
    object: &mut Map<String, Value>,
    keep_signature: &mut impl FnMut(&str) -> bool,
    report: &mut GeminiCleaning,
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
    object: &mut Map<String, Value>,
    keep_signature: &mut impl FnMut(&str) -> bool,
    report: &mut GeminiCleaning,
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

/// Whether an encoded signature on a Messages `tool_use` block or a Responses
/// call item can stay.
fn keeps_call_signature(encoded: &str, trust: &mut ReplayTrust<'_>) -> bool {
    if encoded == SKIP_THOUGHT_SIGNATURE {
        return true;
    }
    match decode_gemini_signature(encoded) {
        Ok(Some(signature)) => {
            signature == SKIP_THOUGHT_SIGNATURE
                || trust.keeps(&ReplayMaterialRef::GeminiSignature(&signature))
        }
        Ok(None) | Err(_) => false,
    }
}

/// A malformed carrier belongs to nobody. The bypass sentinel needs no proof.
fn keeps_carrier(
    decoded: Result<Option<ReplayMaterialRef<'_>>>,
    trust: &mut ReplayTrust<'_>,
) -> bool {
    match decoded {
        Ok(Some(material)) => trust.keeps(&material),
        Ok(None) => true,
        Err(_) => false,
    }
}

/// Remove foreign entries of `reasoning_details` and the field once it is
/// empty. Plain text needs no proof and stays.
fn clean_details(object: &mut Map<String, Value>, trust: &mut ReplayTrust<'_>) -> usize {
    let mut keeps = |entry: &Value| trust.keeps(&ReplayMaterialRef::Borrowed(entry));
    let (removed, is_empty) = match object.get_mut("reasoning_details") {
        Some(Value::Array(details)) => {
            let before = details.len();
            details.retain(&mut keeps);
            (before - details.len(), details.is_empty())
        }
        Some(value) => (usize::from(!keeps(value)), true),
        None => (0, false),
    };
    if removed > 0 && is_empty {
        object.remove("reasoning_details");
    }
    removed
}

/// Remove foreign `reasoning_details` entries from Chat messages.
pub(super) fn clean_chat_details(body: &mut Value, trust: &mut ReplayTrust<'_>) -> usize {
    let messages = body.get_mut("messages").and_then(Value::as_array_mut);
    let messages = messages.into_iter().flatten();
    messages
        .filter_map(Value::as_object_mut)
        .map(|message| clean_details(message, trust))
        .sum()
}

/// Remove foreign `thinking` and `redacted_thinking` blocks and the Gemini
/// signatures of `tool_use` blocks. A thinking signature covers its text, so
/// the block goes with it. An assistant turn that becomes empty gets a
/// placeholder, because Messages rejects empty content.
pub(super) fn clean_messages(body: &mut Value, trust: &mut ReplayTrust<'_>) -> usize {
    let mut cleaned = 0;
    let messages = body.get_mut("messages").and_then(Value::as_array_mut);
    for message in messages.into_iter().flatten() {
        let is_assistant = message.get("role").and_then(Value::as_str) == Some("assistant");
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        let before = blocks.len();
        blocks.retain_mut(|block| {
            let Some(object) = block.as_object_mut() else {
                return true;
            };
            let text = |key: &str| object.get(key).and_then(Value::as_str);
            let is_kept = match text("type") {
                Some("thinking") => text("signature")
                    .filter(|signature| !signature.is_empty())
                    .is_none_or(|signature| {
                        keeps_carrier(decode_anthropic_thinking_signature_ref(signature), trust)
                    }),
                Some("redacted_thinking") => {
                    let data = text("data").unwrap_or_default();
                    trust.keeps(&ReplayMaterialRef::AnthropicRedactedThinking(data))
                }
                Some("tool_use") => {
                    let signature = text("thought_signature").filter(|text| !text.is_empty());
                    if signature.is_some_and(|encoded| !keeps_call_signature(encoded, trust)) {
                        object.remove("thought_signature");
                        cleaned += 1;
                    }
                    return true;
                }
                _ => return true,
            };
            if !is_kept {
                cleaned += 1;
                return false;
            }
            cleaned += clean_details(object, trust);
            true
        });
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

/// A compaction without a plaintext summary is the only form of the history
/// that it replaced. Only its issuer can read it.
fn is_only_in_compaction(item: &Map<String, Value>) -> bool {
    matches!(
        item.get("type").and_then(Value::as_str),
        Some("compaction" | "compaction_summary" | "context_compaction")
    ) && !has_plaintext_summary(item.get("summary").or_else(|| item.get("summary_text")))
}

/// The first compaction that the host does not vouch for and that nothing
/// else can replace, with its material if the carrier is readable.
pub(super) fn unrecoverable_compaction(
    body: &Value,
    trust: &mut ReplayTrust<'_>,
) -> Option<Option<Value>> {
    let items = body.get("input").and_then(Value::as_array)?;
    items.iter().find_map(|item| {
        let item = item
            .as_object()
            .filter(|item| is_only_in_compaction(item))?;
        let text = |key: &str| item.get(key).and_then(Value::as_str);
        let encrypted = text("encrypted_content").filter(|text| !text.is_empty())?;
        match decode_responses_encrypted_carrier_ref(text("type")?, encrypted) {
            Ok(Some(material)) => (!trust.keeps(&material)).then(|| Some(material.into_value())),
            Ok(None) => None,
            Err(_) => Some(None),
        }
    })
}

/// Remove foreign encrypted content and call signatures from `input`.
///
/// An item that has a plaintext summary keeps it. A reasoning item without
/// one is dropped. Tool outputs keep their `call_id` even when all of their
/// content was encrypted. Check [`unrecoverable_compaction`] first. This
/// function does not ask about those items again.
pub(super) fn clean_responses(body: &mut Value, trust: &mut ReplayTrust<'_>) -> usize {
    let mut cleaned = 0;
    let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) else {
        return cleaned;
    };
    items.retain_mut(|item| {
        let Some(object) = item.as_object_mut() else {
            return true;
        };
        let kind = object.get("type").and_then(Value::as_str);
        let kind = kind.unwrap_or("unknown").to_owned();
        let text = |key: &str| {
            let text = object.get(key).and_then(Value::as_str);
            text.filter(|text| !text.is_empty())
        };
        let is_call = matches!(
            kind.as_str(),
            "function_call" | "custom_tool_call" | "tool_search_call"
        );
        let remove_signature = is_call
            && text("thought_signature")
                .is_some_and(|signature| !keeps_call_signature(signature, trust));
        let remove_encrypted = !is_only_in_compaction(object)
            && text("encrypted_content").is_some_and(|encrypted| {
                !keeps_carrier(
                    decode_responses_encrypted_carrier_ref(&kind, encrypted),
                    trust,
                )
            });
        if remove_encrypted && kind == "reasoning" && !has_plaintext_summary(object.get("summary"))
        {
            cleaned += 1;
            return false;
        }
        let remove_args = text("encrypted_function_args").is_some_and(|args| {
            !trust.keeps(&ReplayMaterialRef::ResponsesEncryptedFunctionArgs {
                item_type: &kind,
                encrypted_function_args: args,
            })
        });
        if let Some((field, part_type)) = nested_responses_encrypted_field(Some(&kind))
            && let Some(Value::Array(parts)) = object.get_mut(field)
        {
            let before = parts.len();
            parts.retain(|part| {
                let encoded = part.get("encrypted_content").and_then(Value::as_str);
                let is_encrypted =
                    part.get("type").and_then(Value::as_str) == Some("encrypted_content");
                encoded
                    .filter(|encoded| is_encrypted && !encoded.is_empty())
                    .is_none_or(|encoded| {
                        keeps_carrier(
                            decode_responses_encrypted_carrier_ref(part_type, encoded),
                            trust,
                        )
                    })
            });
            let removed = before - parts.len();
            cleaned += removed;
            if removed > 0 && parts.is_empty() {
                if kind == "agent_message" {
                    return false;
                }
                // Tool outputs stay paired with their preceding `call_id`.
                object.insert(field.to_owned(), Value::String(String::new()));
            }
        }
        for (remove, field) in [
            (remove_signature, "thought_signature"),
            (remove_encrypted, "encrypted_content"),
            (remove_args, "encrypted_function_args"),
        ] {
            if remove {
                object.remove(field);
                cleaned += 1;
            }
        }
        if kind == "reasoning" {
            cleaned += clean_details(object, trust);
        }
        true
    });
    cleaned
}

/// Remove the `id` and `status` that a provider issued for input items. The
/// `call_id` links and the target of an `item_reference` stay, and so does the
/// status of an unfinished call, which would look complete without it.
pub(super) fn drop_item_ids(body: &mut Value) -> usize {
    let items = body.get_mut("input").and_then(Value::as_array_mut);
    let items = items.into_iter().flatten().filter_map(Value::as_object_mut);
    items
        .map(|item| {
            let is_reference = item.get("type").and_then(Value::as_str) == Some("item_reference");
            let had_id = !is_reference && item.remove("id").is_some();
            let had_status = !is_marked_call(item) && item.remove("status").is_some();
            usize::from(had_id || had_status)
        })
        .sum()
}

/// Visit the material of every compaction that only its issuer can read.
pub(super) fn visit_required_materials<B>(
    body: &Value,
    mut visit: impl FnMut(ReplayMaterialRef<'_>) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let items = body.get("input").and_then(Value::as_array);
    for item in items.into_iter().flatten().filter_map(Value::as_object) {
        let text = |key: &str| item.get(key).and_then(Value::as_str);
        if is_only_in_compaction(item)
            && let (Some(kind), Some(encrypted)) = (text("type"), text("encrypted_content"))
            && !encrypted.is_empty()
            && let Ok(Some(material)) = decode_responses_encrypted_carrier_ref(kind, encrypted)
        {
            material.visit_opaque_materials(&mut visit)?;
        }
    }
    ControlFlow::Continue(())
}
