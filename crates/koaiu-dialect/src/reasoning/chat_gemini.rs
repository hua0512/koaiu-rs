//! Chat-carried Gemini thought-signature codecs, collectors, and rewriters.

use std::collections::HashMap;

use base64::{
    Engine,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use super::{
    ReplayMaterialRef, SKIP_THOUGHT_SIGNATURE, request::ReplayTrust, signed_ids,
    signed_ids::SignedIds,
};
use crate::Dialect;

/// Marker introducing a Chat-carried Gemini thought signature suffix on tool
/// call IDs and `reasoning_details` carrier entries.
pub(super) const CHAT_GEMINI_SIG_MARK: &str = "__ts";
/// Fixed base64url length of a 12-byte SHA-256 Gemini signature reference key.
const CHAT_GEMINI_SIG_KEY_LEN: usize = 16;
/// `reasoning_details` format tag used when carrying a Gemini text/reasoning
/// signature across OpenAI Chat Completions clients.
const CHAT_GEMINI_TEXT_SIG_FORMAT: &str = "google-gemini-v1";

/// Deterministic 16-character URL-safe reference key for a Gemini thought signature.
#[must_use]
pub fn gemini_sig_key(signature: &str) -> String {
    let digest = Sha256::digest(signature.as_bytes());
    URL_SAFE_NO_PAD.encode(&digest[..12])
}

/// Decoded result of parsing a Chat tool-call ID or `reasoning_details` carrier.
#[derive(Clone, Eq, PartialEq)]
pub(crate) enum ParsedChatGeminiSig<'a> {
    Unsigned,
    Kept { own_id: &'a str, key: &'a str },
    Inline { own_id: &'a str, signature: String },
}

impl<'a> ParsedChatGeminiSig<'a> {
    /// Returns the bare tool-call ID with any `__ts...` suffix stripped, or
    /// `raw` unchanged when unsigned.
    #[must_use]
    pub(crate) fn own_id_or(self, raw: &'a str) -> &'a str {
        match self {
            Self::Kept { own_id, .. } | Self::Inline { own_id, .. } => own_id,
            Self::Unsigned => raw,
        }
    }
}

/// Strips any Chat-carried Gemini signature suffix from a tool-call ID.
#[must_use]
pub fn strip_chat_signed_id(id: &str) -> &str {
    parse_chat_signed_id(id).own_id_or(id)
}

fn encode_sig_ref_suffix(key: &str) -> String {
    format!("{CHAT_GEMINI_SIG_MARK}k{}__{key}", key.len())
}

fn encode_sig_inline_suffix(signature: &str) -> String {
    if let Ok(raw_bytes) = STANDARD.decode(signature)
        && STANDARD.encode(&raw_bytes) == signature
    {
        let enc = URL_SAFE_NO_PAD.encode(&raw_bytes);
        return format!("{CHAT_GEMINI_SIG_MARK}{}__{enc}", enc.len());
    }
    let enc = URL_SAFE_NO_PAD.encode(signature.as_bytes());
    format!("{CHAT_GEMINI_SIG_MARK}r{}__{enc}", enc.len())
}

/// Encodes a short reference to a stored Gemini thought signature onto `id`.
#[must_use]
pub fn encode_chat_signed_id_ref(id: &str, key: &str) -> String {
    format!("{id}{}", encode_sig_ref_suffix(key))
}

/// Encode a Gemini thought signature inline on `id`. Treat the result as sensitive.
#[must_use]
pub fn encode_chat_signed_id_inline(id: &str, signature: &str) -> String {
    format!("{id}{}", encode_sig_inline_suffix(signature))
}

enum SuffixParse<'a> {
    /// The substring after `__ts` does not have the marker delimiter shape, so
    /// scanning may continue for a later `__ts` inside the ID.
    NotAMarker,
    /// The marker syntax matched, but its length prefix or payload was invalid.
    Invalid,
    Parsed(ParsedChatGeminiSig<'a>),
}

fn parse_sig_after_mark<'a>(own_id: &'a str, mut rest: &'a str) -> SuffixParse<'a> {
    let raw = if let Some(after) = rest.strip_prefix('r') {
        rest = after;
        true
    } else {
        false
    };
    let kept = if !raw && let Some(after) = rest.strip_prefix('k') {
        rest = after;
        true
    } else {
        false
    };
    let digit_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    let Some(enc) = rest[digit_len..].strip_prefix("__") else {
        return SuffixParse::NotAMarker;
    };
    if kept && digit_len == 0 {
        return SuffixParse::NotAMarker;
    }
    if digit_len > 0 {
        let Ok(expected) = rest[..digit_len].parse::<usize>() else {
            return SuffixParse::Invalid;
        };
        if expected != enc.len() {
            return SuffixParse::Invalid;
        }
    }
    if kept {
        if enc.len() == CHAT_GEMINI_SIG_KEY_LEN && URL_SAFE_NO_PAD.decode(enc).is_ok() {
            return SuffixParse::Parsed(ParsedChatGeminiSig::Kept { own_id, key: enc });
        }
        return SuffixParse::Invalid;
    }
    let Ok(decoded) = URL_SAFE_NO_PAD.decode(enc) else {
        return SuffixParse::Invalid;
    };
    if decoded.is_empty() {
        return SuffixParse::Invalid;
    }
    if raw {
        let Ok(signature) = String::from_utf8(decoded) else {
            return SuffixParse::Invalid;
        };
        return SuffixParse::Parsed(ParsedChatGeminiSig::Inline { own_id, signature });
    }
    SuffixParse::Parsed(ParsedChatGeminiSig::Inline {
        own_id,
        signature: STANDARD.encode(decoded),
    })
}

/// Parses a Chat tool-call ID carrying a Gemini signature marker.
///
/// The length prefix rejects client-truncated IDs cleanly so partial signatures
/// are never sent back to Google.
#[must_use]
pub(crate) fn parse_chat_signed_id(id: &str) -> ParsedChatGeminiSig<'_> {
    for (i, _) in id.match_indices(CHAT_GEMINI_SIG_MARK) {
        if i == 0 {
            continue;
        }
        match parse_sig_after_mark(&id[..i], &id[i + CHAT_GEMINI_SIG_MARK.len()..]) {
            SuffixParse::NotAMarker => continue,
            SuffixParse::Invalid => return ParsedChatGeminiSig::Unsigned,
            SuffixParse::Parsed(parsed) => return parsed,
        }
    }
    ParsedChatGeminiSig::Unsigned
}

/// Builds a `reasoning_details` carrier entry referencing a stored Gemini signature.
#[must_use]
pub fn chat_text_sig_detail_ref(key: &str, index: usize) -> Value {
    json!({
        "type": "reasoning.encrypted",
        "data": encode_sig_ref_suffix(key),
        "format": CHAT_GEMINI_TEXT_SIG_FORMAT,
        "index": index,
    })
}

/// Builds a `reasoning_details` carrier entry carrying an inline Gemini signature.
#[must_use]
pub(crate) fn chat_text_sig_detail_inline(signature: &str, index: usize) -> Value {
    json!({
        "type": "reasoning.encrypted",
        "data": encode_sig_inline_suffix(signature),
        "format": CHAT_GEMINI_TEXT_SIG_FORMAT,
        "index": index,
    })
}

/// Whether a `reasoning_details` object entry is a Chat-carried Gemini
/// thought-signature carrier (`__ts...`).
#[must_use]
pub(crate) fn is_chat_gemini_text_sig_entry(object: &serde_json::Map<String, Value>) -> bool {
    object.get("type").and_then(Value::as_str) == Some("reasoning.encrypted")
        && object
            .get("data")
            .and_then(Value::as_str)
            .is_some_and(|data| data.starts_with(CHAT_GEMINI_SIG_MARK))
}

/// Parses a `reasoning_details` carrier `data` string (`__tsk16__...` or inline).
#[must_use]
pub(crate) fn parse_chat_text_sig_carrier(data: &str) -> ParsedChatGeminiSig<'_> {
    let Some(rest) = data.strip_prefix(CHAT_GEMINI_SIG_MARK) else {
        return ParsedChatGeminiSig::Unsigned;
    };
    match parse_sig_after_mark("", rest) {
        SuffixParse::Parsed(parsed) => parsed,
        SuffixParse::NotAMarker | SuffixParse::Invalid => ParsedChatGeminiSig::Unsigned,
    }
}

/// Reads `extra_content.google.thought_signature` from a Chat tool call.
#[must_use]
pub(crate) fn extract_google_extra_signature(extra_content: Option<&Value>) -> Option<&str> {
    extra_content?
        .get("google")?
        .get("thought_signature")
        .and_then(Value::as_str)
        .filter(|sig| !sig.is_empty())
}

fn retain_chat_text_sig_carriers(
    msg_obj: &mut serde_json::Map<String, Value>,
    mut keep_data: impl FnMut(&str) -> bool,
) -> usize {
    let mut removed = 0;
    let mut remove_details = false;
    match msg_obj.get_mut("reasoning_details") {
        Some(Value::Array(details)) => {
            let before = details.len();
            details.retain(|entry| {
                let Some(obj) = entry.as_object() else {
                    return true;
                };
                if !is_chat_gemini_text_sig_entry(obj) {
                    return true;
                }
                obj.get("data")
                    .and_then(Value::as_str)
                    .is_some_and(&mut keep_data)
            });
            removed = before - details.len();
            if removed > 0 {
                remove_details = details.is_empty();
            }
        }
        Some(Value::Object(obj)) if is_chat_gemini_text_sig_entry(obj) => {
            let keep = obj
                .get("data")
                .and_then(Value::as_str)
                .is_some_and(&mut keep_data);
            if !keep {
                removed = 1;
                remove_details = true;
            }
        }
        Some(Value::String(data)) if data.starts_with(CHAT_GEMINI_SIG_MARK) && !keep_data(data) => {
            removed = 1;
            remove_details = true;
        }
        _ => {}
    }
    if remove_details {
        msg_obj.remove("reasoning_details");
    }
    removed
}

/// Outcome of [`rewrite_chat_gemini_signatures_for_passthrough`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ChatGeminiRewriteReport {
    pub stripped: usize,
    pub restored: usize,
}

impl ChatGeminiRewriteReport {
    #[must_use]
    pub const fn mutated(self) -> bool {
        self.stripped > 0 || self.restored > 0
    }
}

pub(super) fn is_same_signer_signature(
    same_signer_signatures: &HashMap<String, String>,
    signature: &str,
) -> bool {
    same_signer_signatures
        .get(&gemini_sig_key(signature))
        .is_some_and(|stored| stored == signature)
        || same_signer_signatures
            .values()
            .any(|stored| stored == signature)
}

fn is_same_signer_text_sig_data(
    data: &str,
    same_signer_signatures: &HashMap<String, String>,
) -> bool {
    match parse_chat_text_sig_carrier(data) {
        ParsedChatGeminiSig::Kept { key, .. } => same_signer_signatures.contains_key(key),
        ParsedChatGeminiSig::Inline { signature, .. } => {
            signature == SKIP_THOUGHT_SIGNATURE
                || is_same_signer_signature(same_signer_signatures, &signature)
        }
        ParsedChatGeminiSig::Unsigned => false,
    }
}

fn set_google_extra_signature(call_obj: &mut serde_json::Map<String, Value>, signature: String) {
    let extra = call_obj
        .entry("extra_content".to_owned())
        .or_insert_with(|| json!({}));
    if !extra.is_object() {
        *extra = json!({});
    }
    let extra_obj = extra.as_object_mut().expect("ensured object");
    let google = extra_obj
        .entry("google".to_owned())
        .or_insert_with(|| json!({}));
    if !google.is_object() {
        *google = json!({});
    }
    google
        .as_object_mut()
        .expect("ensured object")
        .insert("thought_signature".to_owned(), Value::String(signature));
}

/// Removes `extra_content.google.thought_signature` and any now-empty wrapper objects.
fn clear_google_extra_content(call_obj: &mut serde_json::Map<String, Value>) {
    let Some(extra) = call_obj
        .get_mut("extra_content")
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    if let Some(google) = extra.get_mut("google").and_then(Value::as_object_mut) {
        google.remove("thought_signature");
        if google.is_empty() {
            extra.remove("google");
        }
    } else {
        extra.remove("google");
    }
    if extra.is_empty() {
        call_obj.remove("extra_content");
    }
}

/// Strips Chat-carried Gemini signature markers from a Chat request destined
/// for a Chat passthrough upstream, preserving same-signer carriers and
/// [`SKIP_THOUGHT_SIGNATURE`] while restoring `extra_content.google.thought_signature`
/// only for signatures belonging to the same upstream signer. Calls whose IDs
/// differ only in the signature stay distinct.
#[must_use]
pub fn rewrite_chat_gemini_signatures_for_passthrough(
    body: &mut Value,
    same_signer_signatures: &HashMap<String, String>,
) -> ChatGeminiRewriteReport {
    let mut report = ChatGeminiRewriteReport::default();
    let renames = SignedIds::find(body, Dialect::OpenAiChatCompletions)
        .map(|ids| ids.rename(|id| strip_chat_signed_id(id) != id).0)
        .unwrap_or_default();
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return report;
    };
    for msg in messages {
        let Some(msg_obj) = msg.as_object_mut() else {
            continue;
        };
        report.stripped += retain_chat_text_sig_carriers(msg_obj, |data| {
            is_same_signer_text_sig_data(data, same_signer_signatures)
        });
        if let Some(id) = msg_obj
            .get("tool_call_id")
            .and_then(Value::as_str)
            .map(str::to_owned)
        {
            match parse_chat_signed_id(&id) {
                ParsedChatGeminiSig::Kept { key, .. } => {
                    if same_signer_signatures.contains_key(key) {
                        report.restored += 1;
                    } else {
                        report.stripped += 1;
                    }
                }
                ParsedChatGeminiSig::Inline { signature, .. } => {
                    if signature == SKIP_THOUGHT_SIGNATURE
                        || is_same_signer_signature(same_signer_signatures, &signature)
                    {
                        report.restored += 1;
                    } else {
                        report.stripped += 1;
                    }
                }
                ParsedChatGeminiSig::Unsigned => {}
            }
        }
        if let Some(Value::Array(calls)) = msg_obj.get_mut("tool_calls") {
            for call in calls {
                let Some(call_obj) = call.as_object_mut() else {
                    continue;
                };
                let mut resolved_sig: Option<String> = None;
                let mut stripped_foreign_id = false;
                if let Some(id) = call_obj
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                {
                    match parse_chat_signed_id(&id) {
                        ParsedChatGeminiSig::Kept { key, .. } => {
                            if let Some(sig) = same_signer_signatures.get(key) {
                                resolved_sig = Some(sig.clone());
                            } else {
                                stripped_foreign_id = true;
                                report.stripped += 1;
                            }
                        }
                        ParsedChatGeminiSig::Inline { signature, .. } => {
                            if signature == SKIP_THOUGHT_SIGNATURE
                                || is_same_signer_signature(same_signer_signatures, &signature)
                            {
                                resolved_sig = Some(signature);
                            } else {
                                stripped_foreign_id = true;
                                report.stripped += 1;
                            }
                        }
                        ParsedChatGeminiSig::Unsigned => {}
                    }
                }
                if let Some(sig) = resolved_sig {
                    let already = extract_google_extra_signature(call_obj.get("extra_content"))
                        == Some(sig.as_str());
                    if !already {
                        set_google_extra_signature(call_obj, sig);
                    }
                    report.restored += 1;
                } else if let Some(extra_sig) =
                    extract_google_extra_signature(call_obj.get("extra_content"))
                {
                    let keep_extra = extra_sig == SKIP_THOUGHT_SIGNATURE
                        || is_same_signer_signature(same_signer_signatures, extra_sig);
                    if !keep_extra {
                        clear_google_extra_content(call_obj);
                        if !stripped_foreign_id {
                            report.stripped += 1;
                        }
                    }
                }
            }
        }
    }
    signed_ids::apply(body, renames);
    report
}

/// Remove the foreign Gemini signatures of calls in `extra_content`. The text
/// carriers and the IDs are cleaned like those of every format.
pub(super) fn clean_chat_signatures(body: &mut Value, trust: &mut ReplayTrust<'_>) -> usize {
    let mut cleaned = 0;
    let messages = body.get_mut("messages").and_then(Value::as_array_mut);
    let calls = messages
        .into_iter()
        .flatten()
        .filter_map(|message| message.get_mut("tool_calls")?.as_array_mut())
        .flatten()
        .filter_map(Value::as_object_mut);
    for call in calls {
        let is_foreign =
            extract_google_extra_signature(call.get("extra_content")).is_some_and(|signature| {
                signature != SKIP_THOUGHT_SIGNATURE
                    && !trust.keeps(&ReplayMaterialRef::GeminiSignature(signature))
            });
        if is_foreign {
            clear_google_extra_content(call);
            cleaned += 1;
        }
    }
    cleaned
}

redacted_debug!(ParsedChatGeminiSig<'_>);
