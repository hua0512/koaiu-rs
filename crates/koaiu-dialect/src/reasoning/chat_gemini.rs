//! Chat-carried Gemini thought-signature codecs, collectors, and rewriters.

use std::collections::{HashMap, HashSet};

use base64::{
    Engine,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use super::{SKIP_THOUGHT_SIGNATURE, gemini_material};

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
    pub fn own_id_or(self, raw: &'a str) -> &'a str {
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

fn visit_chat_text_sig_carriers(
    details: Option<&Value>,
    reverse: bool,
    mut visit: impl FnMut(&str),
) {
    let mut visit_entry = |entry: &Value| {
        if let Some(obj) = entry.as_object()
            && is_chat_gemini_text_sig_entry(obj)
            && let Some(data) = obj.get("data").and_then(Value::as_str)
        {
            visit(data);
        }
    };
    match details {
        Some(Value::Array(entries)) => {
            if reverse {
                entries.iter().rev().for_each(&mut visit_entry);
            } else {
                entries.iter().for_each(&mut visit_entry);
            }
        }
        Some(entry @ Value::Object(_)) => visit_entry(entry),
        Some(Value::String(data)) if data.starts_with(CHAT_GEMINI_SIG_MARK) => visit(data),
        _ => {}
    }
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

/// Collects all deduplicated 16-character stored Gemini signature reference keys
/// referenced anywhere in a Chat request (`tool_calls[].id`, `tool_call_id`,
/// `reasoning_details`, and `extra_content.google.thought_signature`), iterating
/// from newest turns to oldest so recent turns survive under the replay cap.
///
/// Inline signatures and references share the same lookup key.
#[must_use]
pub fn collect_chat_gemini_sig_keys(body: &Value) -> Vec<String> {
    let mut keys = Vec::new();
    let mut seen = HashSet::new();
    let mut push = |key: &str| {
        if keys.len() < koaiu_protocol::MAX_REPLAY_OPAQUE_REASONING_MATERIALS
            && seen.insert(key.to_owned())
        {
            keys.push(key.to_owned());
        }
    };
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return keys;
    };
    for msg in messages.iter().rev() {
        if let Some(id) = msg.get("tool_call_id").and_then(Value::as_str) {
            push_parsed_sig_key(parse_chat_signed_id(id), &mut push);
        }
        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for call in calls.iter().rev() {
                if let Some(id) = call.get("id").and_then(Value::as_str) {
                    push_parsed_sig_key(parse_chat_signed_id(id), &mut push);
                }
                if let Some(signature) = extract_google_extra_signature(call.get("extra_content"))
                    && signature != SKIP_THOUGHT_SIGNATURE
                {
                    push(&gemini_sig_key(signature));
                }
            }
        }
        visit_chat_text_sig_carriers(msg.get("reasoning_details"), true, |data| {
            push_parsed_sig_key(parse_chat_text_sig_carrier(data), &mut push);
        });
    }
    keys
}

fn push_parsed_sig_key(parsed: ParsedChatGeminiSig<'_>, push: &mut impl FnMut(&str)) {
    match parsed {
        ParsedChatGeminiSig::Kept { key, .. } => push(key),
        ParsedChatGeminiSig::Inline { signature, .. } => {
            if signature != SKIP_THOUGHT_SIGNATURE {
                push(&gemini_sig_key(&signature));
            }
        }
        ParsedChatGeminiSig::Unsigned => {}
    }
}

fn push_inline_replay_material(parsed: ParsedChatGeminiSig<'_>, fields: &mut Vec<Value>) {
    if let ParsedChatGeminiSig::Inline { signature, .. } = parsed
        && signature != SKIP_THOUGHT_SIGNATURE
    {
        fields.push(gemini_material(&signature));
    }
}

pub(super) fn collect_chat_gemini_replay_materials(message: &Value, fields: &mut Vec<Value>) {
    if let Some(id) = message.get("tool_call_id").and_then(Value::as_str) {
        push_inline_replay_material(parse_chat_signed_id(id), fields);
    }
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            if let Some(sig) = extract_google_extra_signature(call.get("extra_content"))
                && sig != SKIP_THOUGHT_SIGNATURE
            {
                fields.push(gemini_material(sig));
            }
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                push_inline_replay_material(parse_chat_signed_id(id), fields);
            }
        }
    }
    visit_chat_text_sig_carriers(message.get("reasoning_details"), false, |data| {
        push_inline_replay_material(parse_chat_text_sig_carrier(data), fields);
    });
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

fn is_same_signer_signature(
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
/// only for signatures belonging to the same upstream signer.
#[must_use]
pub fn rewrite_chat_gemini_signatures_for_passthrough(
    body: &mut Value,
    same_signer_signatures: &HashMap<String, String>,
) -> ChatGeminiRewriteReport {
    let mut report = ChatGeminiRewriteReport::default();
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
                ParsedChatGeminiSig::Kept { own_id, key } => {
                    msg_obj.insert("tool_call_id".to_owned(), Value::String(own_id.to_owned()));
                    if same_signer_signatures.contains_key(key) {
                        report.restored += 1;
                    } else {
                        report.stripped += 1;
                    }
                }
                ParsedChatGeminiSig::Inline { own_id, signature } => {
                    msg_obj.insert("tool_call_id".to_owned(), Value::String(own_id.to_owned()));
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
                        ParsedChatGeminiSig::Kept { own_id, key } => {
                            call_obj.insert("id".to_owned(), Value::String(own_id.to_owned()));
                            if let Some(sig) = same_signer_signatures.get(key) {
                                resolved_sig = Some(sig.clone());
                            } else {
                                stripped_foreign_id = true;
                                report.stripped += 1;
                            }
                        }
                        ParsedChatGeminiSig::Inline { own_id, signature } => {
                            call_obj.insert("id".to_owned(), Value::String(own_id.to_owned()));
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
    report
}

/// Remove untrusted Chat carriers and preserve bare call IDs and unrelated
/// fields. The caller supplies reference keys and signatures for a single
/// verified signer. The callback can also accept inline material. Returns
/// the number of removed carriers.
#[must_use]
pub fn clean_foreign_chat_gemini_signatures(
    body: &mut Value,
    same_signer_signatures: &HashMap<String, String>,
    keep_material: &mut dyn FnMut(&Value) -> bool,
) -> usize {
    let mut is_owned_sig = |signature: &str| {
        signature == SKIP_THOUGHT_SIGNATURE
            || is_same_signer_signature(same_signer_signatures, signature)
            || keep_material(&gemini_material(signature))
    };
    let mut cleaned = 0;
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return cleaned;
    };
    for message in messages {
        let Some(message_obj) = message.as_object_mut() else {
            continue;
        };
        cleaned += retain_chat_text_sig_carriers(message_obj, |data| {
            match parse_chat_text_sig_carrier(data) {
                ParsedChatGeminiSig::Kept { key, .. } => same_signer_signatures.contains_key(key),
                ParsedChatGeminiSig::Inline { signature, .. } => is_owned_sig(&signature),
                ParsedChatGeminiSig::Unsigned => false,
            }
        });
        if let Some(id) = message_obj
            .get("tool_call_id")
            .and_then(Value::as_str)
            .map(str::to_owned)
        {
            match parse_chat_signed_id(&id) {
                ParsedChatGeminiSig::Kept { own_id, key }
                    if !same_signer_signatures.contains_key(key) =>
                {
                    message_obj.insert("tool_call_id".to_owned(), Value::String(own_id.to_owned()));
                    cleaned += 1;
                }
                ParsedChatGeminiSig::Inline { own_id, signature } if !is_owned_sig(&signature) => {
                    message_obj.insert("tool_call_id".to_owned(), Value::String(own_id.to_owned()));
                    cleaned += 1;
                }
                _ => {}
            }
        }
        if let Some(Value::Array(calls)) = message_obj.get_mut("tool_calls") {
            for call in calls {
                let Some(call_obj) = call.as_object_mut() else {
                    continue;
                };
                let mut strip_extra = false;
                if let Some(id) = call_obj
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                {
                    match parse_chat_signed_id(&id) {
                        ParsedChatGeminiSig::Kept { own_id, key }
                            if !same_signer_signatures.contains_key(key) =>
                        {
                            call_obj.insert("id".to_owned(), Value::String(own_id.to_owned()));
                            cleaned += 1;
                            strip_extra = true;
                        }
                        ParsedChatGeminiSig::Inline { own_id, signature }
                            if !is_owned_sig(&signature) =>
                        {
                            call_obj.insert("id".to_owned(), Value::String(own_id.to_owned()));
                            cleaned += 1;
                            strip_extra = true;
                        }
                        _ => {}
                    }
                }
                let foreign_extra = extract_google_extra_signature(call_obj.get("extra_content"))
                    .is_some_and(|signature| !is_owned_sig(signature));
                if strip_extra {
                    // A stripped reference never keeps its restored carrier.
                    clear_google_extra_content(call_obj);
                } else if foreign_extra {
                    clear_google_extra_content(call_obj);
                    cleaned += 1;
                }
            }
        }
    }
    cleaned
}

redacted_debug!(ParsedChatGeminiSig<'_>);
