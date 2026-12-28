//! Logical reasoning replay envelopes, origin extraction, pre-flight cleaning,
//! streaming assembly, and cross-dialect effort conversion.

mod chat_gemini;
mod preflight;
mod request;
mod signed_ids;
mod stream;

use std::{collections::HashSet, ops::ControlFlow};

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(crate) use crate::dialects::gemini::SKIP_THOUGHT_SIGNATURE;
use crate::{Dialect, DialectError, Result};

pub(crate) use self::chat_gemini::{
    ParsedChatGeminiSig, chat_text_sig_detail_inline, extract_google_extra_signature,
    is_chat_gemini_text_sig_entry, parse_chat_signed_id, parse_chat_text_sig_carrier,
};
pub(crate) use self::signed_ids::unsigned_chat_ids;
pub(crate) use self::stream::{
    ChatReasoningStream, ReasoningAssembler, display_text, validate_reasoning_details,
};
pub use self::{
    chat_gemini::{
        ChatGeminiRewriteReport, chat_text_sig_detail_ref, encode_chat_signed_id_inline,
        encode_chat_signed_id_ref, gemini_sig_key, rewrite_chat_gemini_signatures_for_passthrough,
        strip_chat_signed_id,
    },
    preflight::strip_gemini_thought_signatures,
    request::{
        ReplayCleaning, ReplayTrust, RequestReplay, UnrecoverableHistory, UnrecoverableReason,
    },
};

/// Upper bound for an individual decoded reasoning envelope.
pub(crate) const DEFAULT_TEXT_LIMIT: usize = 512 * 1024;
/// Version marker for encoded Chat reasoning details.
pub const REPLAY_PREFIX: &str = "koaiu-reasoning-v1:";
/// Gemini replay material is distinct from native Responses encrypted reasoning.
pub const GEMINI_REPLAY_PREFIX: &str = "koaiu-gemini-v1:";

const GEMINI_SIG_KEYS: [&str; 2] = ["thoughtSignature", "thought_signature"];
const ANTHROPIC_THINKING_SIGNATURE: &str = "anthropic_thinking_signature";
const ANTHROPIC_REDACTED_THINKING: &str = "anthropic_redacted_thinking";
const RESPONSES_ENCRYPTED_CONTENT: &str = "responses_encrypted_content";
const RESPONSES_ENCRYPTED_FUNCTION_ARGS: &str = "responses_encrypted_function_args";
const GEMINI_SIGNATURE_KEY: &str = "gemini_signature_key";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GeminiSignature {
    #[serde(rename = "type")]
    kind: String,
    signature: String,
}

/// Opaque entries that count towards the limits. Chat's carriers for Gemini
/// text signatures are not among them, because its decoder resolves them first.
pub(crate) fn opaque_reasoning_materials(value: &Value) -> impl Iterator<Item = &Value> {
    entries_requiring_origin(value).filter(|entry| !is_chat_text_signature(entry))
}

/// Whether an entry of `reasoning_details` carries a Gemini text signature in
/// the form that Chat clients receive.
fn is_chat_text_signature(entry: &Value) -> bool {
    entry.as_object().is_some_and(is_chat_gemini_text_sig_entry)
}

/// The signature that an entry only wraps. `Unsigned` means that the entry is
/// opaque as a whole.
fn wrapped_signature(entry: &Value) -> ParsedChatGeminiSig<'_> {
    let text = |key: &str| entry.get(key).and_then(Value::as_str);
    let is_bare = entry.as_object().is_some_and(|fields| fields.len() == 2);
    match (text("type"), text("signature")) {
        (Some("gemini_signature"), Some(signature)) if is_bare => ParsedChatGeminiSig::Inline {
            own_id: "",
            signature: signature.to_owned(),
        },
        _ if is_chat_text_signature(entry) => {
            parse_chat_text_sig_carrier(text("data").unwrap_or_default())
        }
        _ => ParsedChatGeminiSig::Unsigned,
    }
}

/// Enumerate opaque material that needs origin verification before reuse.
fn entries_requiring_origin(value: &Value) -> impl Iterator<Item = &Value> {
    let values = match value {
        Value::Array(items) => items.as_slice(),
        value => std::slice::from_ref(value),
    };
    values.iter().filter(|value| {
        !value.is_null()
            && requires_origin(value)
            && match value {
                Value::String(text) => !text.is_empty(),
                Value::Array(items) => !items.is_empty(),
                Value::Object(fields) => !fields.is_empty(),
                _ => true,
            }
    })
}

/// Only recognized unsigned text can be moved to another signer freely.
///
/// Provider-signed native carriers (`gemini_signature`,
/// `anthropic_thinking_signature`, `anthropic_redacted_thinking`, and
/// `responses_encrypted_content`) are opaque by construction and require origin
/// proof like any unknown extension.
fn requires_origin(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return !value.is_null();
    };
    let field = match object.get("type").and_then(Value::as_str) {
        Some("reasoning.text") => "text",
        Some("reasoning.summary") => "summary",
        _ => return true,
    };
    object.get("signature").is_some_and(|value| {
        !value.is_null() && value.as_str().is_none_or(|signature| !signature.is_empty())
    }) || object.keys().any(|key| {
        !matches!(
            key.as_str(),
            "type" | "id" | "index" | "format" | "signature"
        ) && key != field
    })
}

/// Client-carried replay data is untrusted until its origin proof is checked.
#[must_use]
pub fn encode_replay(details: &Value) -> String {
    format!(
        "{REPLAY_PREFIX}{}",
        URL_SAFE_NO_PAD.encode(serde_json::to_vec(details).expect("JSON values serialize"))
    )
}

/// Decode a recognized replay carrier, checking text and opaque material
/// limits. Returns `None` for native values. This does not authenticate data.
pub(crate) fn decode_replay(value: &str) -> Result<Option<Value>> {
    decode_replay_with_limit(value, DEFAULT_TEXT_LIMIT)
}

pub(crate) fn decode_replay_with_limit(value: &str, text_limit: usize) -> Result<Option<Value>> {
    let Some(encoded) = value.strip_prefix(REPLAY_PREFIX) else {
        if value.starts_with("koaiu-reasoning-") {
            return Err(conflict());
        }
        return Ok(None);
    };
    let limit = text_limit.div_ceil(3) * 4;
    if encoded.len() > limit {
        return Err(DialectError::ReasoningLimit {
            resource: "encoded_replay_bytes",
            observed: encoded.len(),
            limit,
        });
    }
    let bytes = URL_SAFE_NO_PAD.decode(encoded).map_err(|_| conflict())?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| conflict())?;
    validate_reasoning_details(&value, text_limit)?;
    Ok(Some(value))
}

#[must_use]
pub fn encode_gemini_signature(signature: &str) -> String {
    let material = gemini_material(signature);
    format!(
        "{GEMINI_REPLAY_PREFIX}{}",
        URL_SAFE_NO_PAD.encode(serde_json::to_vec(&material).expect("JSON values serialize"))
    )
}

pub(crate) fn decode_gemini_signature(value: &str) -> Result<Option<String>> {
    let Some(encoded) = value.strip_prefix(GEMINI_REPLAY_PREFIX) else {
        if value.starts_with("koaiu-gemini-") {
            return Err(conflict());
        }
        return Ok(None);
    };
    let limit = koaiu_protocol::MAX_OPAQUE_REASONING_BYTES.div_ceil(3) * 4;
    if encoded.len() > limit {
        return Err(DialectError::ReasoningLimit {
            resource: "encoded_gemini_replay_bytes",
            observed: encoded.len(),
            limit,
        });
    }
    let bytes = URL_SAFE_NO_PAD.decode(encoded).map_err(|_| conflict())?;
    let material: GeminiSignature = serde_json::from_slice(&bytes).map_err(|_| conflict())?;
    if material.kind != "gemini_signature" || material.signature.is_empty() {
        return Err(conflict());
    }
    Ok(Some(material.signature))
}

pub(super) fn gemini_material(signature: &str) -> Value {
    json!({"type": "gemini_signature", "signature": signature})
}

fn anthropic_thinking_material(signature: &str) -> Value {
    json!({"type": ANTHROPIC_THINKING_SIGNATURE, "signature": signature})
}

pub(super) fn anthropic_redacted_material(data: &str) -> Value {
    json!({"type": ANTHROPIC_REDACTED_THINKING, "data": data})
}

fn responses_encrypted_value(item_type: &str, encrypted_content: &str) -> Value {
    json!({
        "type": RESPONSES_ENCRYPTED_CONTENT,
        "item_type": item_type,
        "encrypted_content": encrypted_content,
    })
}

pub(super) fn responses_encrypted_function_args_value(
    item_type: &str,
    encrypted_function_args: &str,
) -> Value {
    json!({
        "type": RESPONSES_ENCRYPTED_FUNCTION_ARGS,
        "item_type": item_type,
        "encrypted_function_args": encrypted_function_args,
    })
}

/// The proof records the actual provider wire, independently of the ingress.
fn replay_material_dialect(material: &Value) -> koaiu_protocol::Dialect {
    match material.get("type").and_then(Value::as_str) {
        Some("gemini_signature" | GEMINI_SIGNATURE_KEY) => {
            koaiu_protocol::Dialect::GeminiGenerateContent
        }
        Some(ANTHROPIC_THINKING_SIGNATURE | ANTHROPIC_REDACTED_THINKING) => {
            koaiu_protocol::Dialect::AnthropicMessages
        }
        Some(RESPONSES_ENCRYPTED_CONTENT | RESPONSES_ENCRYPTED_FUNCTION_ARGS) => {
            koaiu_protocol::Dialect::OpenAiResponses
        }
        _ => koaiu_protocol::Dialect::OpenAiChatCompletions,
    }
}

/// Zero-clone reference to canonical replay material.
///
/// [`Serialize`] emits object keys in strict alphabetical order so streaming
/// SHA-256 digests match `sort_all_objects()` byte-for-byte without allocating
/// an intermediate [`Value`] or `Vec<u8>`.
pub enum ReplayMaterialRef<'a> {
    Borrowed(&'a Value),
    Owned(Value),
    GeminiSignature(&'a str),
    /// A reference to a Gemini signature that the issuer of the reference
    /// stored, by its [`gemini_sig_key`]. Chat clients receive it in call IDs
    /// and `reasoning_details`.
    GeminiSignatureKey(&'a str),
    AnthropicThinkingSignature(&'a str),
    AnthropicRedactedThinking(&'a str),
    ResponsesEncryptedContent {
        item_type: &'a str,
        encrypted_content: &'a str,
    },
    ResponsesEncryptedFunctionArgs {
        item_type: &'a str,
        encrypted_function_args: &'a str,
    },
}

struct CanonicalJson<'a>(&'a Value);

impl Serialize for CanonicalJson<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self.0 {
            Value::Object(map) => {
                let mut ser = serializer.serialize_map(Some(map.len()))?;
                if map.keys().is_sorted() {
                    for (key, value) in map {
                        ser.serialize_entry(key, &CanonicalJson(value))?;
                    }
                } else {
                    let mut entries: Vec<(&String, &Value)> = map.iter().collect();
                    entries.sort_unstable_by_key(|(a, _)| *a);
                    for (key, value) in entries {
                        ser.serialize_entry(key, &CanonicalJson(value))?;
                    }
                }
                ser.end()
            }
            Value::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(&CanonicalJson(item))?;
                }
                seq.end()
            }
            scalar => scalar.serialize(serializer),
        }
    }
}

impl Serialize for ReplayMaterialRef<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::Borrowed(value) => CanonicalJson(value).serialize(serializer),
            Self::Owned(value) => CanonicalJson(value).serialize(serializer),
            Self::GeminiSignature(signature) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("signature", signature)?;
                map.serialize_entry("type", "gemini_signature")?;
                map.end()
            }
            Self::GeminiSignatureKey(key) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("key", key)?;
                map.serialize_entry("type", GEMINI_SIGNATURE_KEY)?;
                map.end()
            }
            Self::AnthropicThinkingSignature(signature) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("signature", signature)?;
                map.serialize_entry("type", ANTHROPIC_THINKING_SIGNATURE)?;
                map.end()
            }
            Self::AnthropicRedactedThinking(data) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("data", data)?;
                map.serialize_entry("type", ANTHROPIC_REDACTED_THINKING)?;
                map.end()
            }
            Self::ResponsesEncryptedContent {
                item_type,
                encrypted_content,
            } => {
                let mut map = serializer.serialize_map(Some(3))?;
                map.serialize_entry("encrypted_content", encrypted_content)?;
                map.serialize_entry("item_type", item_type)?;
                map.serialize_entry("type", RESPONSES_ENCRYPTED_CONTENT)?;
                map.end()
            }
            Self::ResponsesEncryptedFunctionArgs {
                item_type,
                encrypted_function_args,
            } => {
                let mut map = serializer.serialize_map(Some(3))?;
                map.serialize_entry("encrypted_function_args", encrypted_function_args)?;
                map.serialize_entry("item_type", item_type)?;
                map.serialize_entry("type", RESPONSES_ENCRYPTED_FUNCTION_ARGS)?;
                map.end()
            }
        }
    }
}

impl ReplayMaterialRef<'_> {
    /// The format of the upstream that issued the material, which can differ
    /// from the format of the request that carries it.
    #[must_use]
    pub fn dialect(&self) -> Dialect {
        match self {
            Self::Borrowed(value) => replay_material_dialect(value),
            Self::Owned(value) => replay_material_dialect(value),
            Self::GeminiSignature(_) | Self::GeminiSignatureKey(_) => {
                Dialect::GeminiGenerateContent
            }
            Self::AnthropicThinkingSignature(_) | Self::AnthropicRedactedThinking(_) => {
                Dialect::AnthropicMessages
            }
            Self::ResponsesEncryptedContent { .. }
            | Self::ResponsesEncryptedFunctionArgs { .. } => Dialect::OpenAiResponses,
        }
    }

    #[must_use]
    pub fn into_value(self) -> Value {
        match self {
            Self::Borrowed(value) => value.clone(),
            Self::Owned(value) => value,
            Self::GeminiSignature(signature) => gemini_material(signature),
            Self::GeminiSignatureKey(key) => json!({"type": GEMINI_SIGNATURE_KEY, "key": key}),
            Self::AnthropicThinkingSignature(signature) => anthropic_thinking_material(signature),
            Self::AnthropicRedactedThinking(data) => anthropic_redacted_material(data),
            Self::ResponsesEncryptedContent {
                item_type,
                encrypted_content,
            } => responses_encrypted_value(item_type, encrypted_content),
            Self::ResponsesEncryptedFunctionArgs {
                item_type,
                encrypted_function_args,
            } => responses_encrypted_function_args_value(item_type, encrypted_function_args),
        }
    }

    /// Visit each part that needs proof of its origin. One Chat carrier can
    /// hold several, next to plain text that needs none. A Gemini signature or
    /// a reference to one is shown as such, whatever wraps it.
    pub fn visit_opaque_materials<B>(
        &self,
        mut visit: impl FnMut(ReplayMaterialRef<'_>) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        let value = match self {
            Self::Borrowed(value) => value,
            Self::Owned(value) => value,
            Self::GeminiSignature(signature) => {
                return visit(ReplayMaterialRef::GeminiSignature(signature));
            }
            Self::GeminiSignatureKey(key) => {
                return visit(ReplayMaterialRef::GeminiSignatureKey(key));
            }
            Self::AnthropicThinkingSignature(signature) => {
                return visit(ReplayMaterialRef::AnthropicThinkingSignature(signature));
            }
            Self::AnthropicRedactedThinking(data) => {
                return visit(ReplayMaterialRef::AnthropicRedactedThinking(data));
            }
            Self::ResponsesEncryptedContent {
                item_type,
                encrypted_content,
            } => {
                return visit(ReplayMaterialRef::ResponsesEncryptedContent {
                    item_type,
                    encrypted_content,
                });
            }
            Self::ResponsesEncryptedFunctionArgs {
                item_type,
                encrypted_function_args,
            } => {
                return visit(ReplayMaterialRef::ResponsesEncryptedFunctionArgs {
                    item_type,
                    encrypted_function_args,
                });
            }
        };
        for entry in entries_requiring_origin(value) {
            match wrapped_signature(entry) {
                ParsedChatGeminiSig::Unsigned => visit(ReplayMaterialRef::Borrowed(entry))?,
                wrapped => {
                    if let Some(material) = wrapped.material() {
                        visit(material)?;
                    }
                }
            }
        }
        ControlFlow::Continue(())
    }
}

/// Decode replay material or retain the native Anthropic thinking signature.
///
/// Returns `Ok(None)` for Google's bypass sentinel, which never needs origin
/// proof, and `Err` for a malformed replay carrier.
pub fn decode_anthropic_thinking_signature(encoded: &str) -> Result<Option<Value>> {
    Ok(decode_anthropic_thinking_signature_ref(encoded)?.map(ReplayMaterialRef::into_value))
}

fn decode_anthropic_thinking_signature_ref(encoded: &str) -> Result<Option<ReplayMaterialRef<'_>>> {
    if encoded == SKIP_THOUGHT_SIGNATURE {
        return Ok(None);
    }
    if let Some(details) = decode_replay(encoded)? {
        return Ok(Some(ReplayMaterialRef::Owned(details)));
    }
    if let Some(signature) = decode_gemini_signature(encoded)? {
        if signature == SKIP_THOUGHT_SIGNATURE {
            return Ok(None);
        }
        return Ok(Some(ReplayMaterialRef::Owned(gemini_material(&signature))));
    }
    Ok(Some(ReplayMaterialRef::AnthropicThinkingSignature(encoded)))
}

/// Canonical material for a Responses `encrypted_content` carrier.
///
/// Recognized carriers decode to logical material. Other encrypted bytes
/// remain bound to their issuer.
pub(super) fn decode_responses_encrypted_carrier_ref<'a>(
    item_type: &'a str,
    encoded: &'a str,
) -> Result<Option<ReplayMaterialRef<'a>>> {
    if let Some(details) = decode_replay(encoded)? {
        return Ok(Some(ReplayMaterialRef::Owned(details)));
    }
    if let Some(signature) = decode_gemini_signature(encoded)? {
        if signature == SKIP_THOUGHT_SIGNATURE {
            return Ok(None);
        }
        return Ok(Some(ReplayMaterialRef::Owned(gemini_material(&signature))));
    }
    Ok(Some(ReplayMaterialRef::ResponsesEncryptedContent {
        item_type,
        encrypted_content: encoded,
    }))
}

/// Restore only protocol-owned assistant fields, never tool arguments or text.
pub(crate) fn restore_request(
    body: &mut Value,
    dialect: koaiu_protocol::Dialect,
    text_limit: usize,
) -> Result<bool> {
    let mut changed = false;
    match dialect {
        koaiu_protocol::Dialect::OpenAiResponses => {
            for item in body
                .get_mut("input")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                    changed |= restore_item(item, "encrypted_content", text_limit)?;
                }
            }
        }
        koaiu_protocol::Dialect::AnthropicMessages => {
            for message in body
                .get_mut("messages")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                if message.get("role").and_then(Value::as_str) != Some("assistant") {
                    continue;
                }
                for block in message
                    .get_mut("content")
                    .and_then(Value::as_array_mut)
                    .into_iter()
                    .flatten()
                {
                    if block.get("type").and_then(Value::as_str) == Some("thinking") {
                        changed |= restore_item(block, "signature", text_limit)?;
                    }
                }
            }
        }
        _ => {}
    }
    Ok(changed)
}

fn restore_item(item: &mut Value, carrier: &str, text_limit: usize) -> Result<bool> {
    let Some(encoded) = item.get(carrier).and_then(Value::as_str) else {
        return Ok(false);
    };
    let Some(details) = decode_replay_with_limit(encoded, text_limit)? else {
        return Ok(false);
    };
    let object = item.as_object_mut().expect("carrier belongs to an object");
    if object.contains_key("reasoning_details") {
        return Err(conflict());
    }
    object.remove(carrier);
    object.insert("reasoning_details".to_owned(), details);
    Ok(true)
}

fn array_items(value: Option<&Value>) -> impl Iterator<Item = &Value> + Clone {
    value.and_then(Value::as_array).into_iter().flatten()
}

/// Keep explicit details before protocol carriers in the origin ledger. Walking
/// borrowed items twice avoids allocating a candidate list for every SSE frame.
fn visit_replay_items<'a, B>(
    items: impl Iterator<Item = &'a Value> + Clone,
    dialect: Dialect,
    visit: &mut impl FnMut(ReplayMaterialRef<'_>) -> Result<ControlFlow<B>>,
) -> Result<ControlFlow<B>> {
    for item in items.clone() {
        let Some(details) = item.get("reasoning_details") else {
            continue;
        };
        if dialect == Dialect::OpenAiChatCompletions
            || matches!(
                (dialect, item.get("type").and_then(Value::as_str)),
                (Dialect::OpenAiResponses, Some("reasoning"))
                    | (Dialect::AnthropicMessages, Some("thinking"))
            )
        {
            validate_reasoning_details(details, DEFAULT_TEXT_LIMIT)?;
            if let ControlFlow::Break(done) = visit(ReplayMaterialRef::Borrowed(details))? {
                return Ok(ControlFlow::Break(done));
            }
        }
    }
    for item in items {
        if dialect == Dialect::OpenAiChatCompletions {
            for call in array_items(item.get("tool_calls")) {
                if let Some(signature) = extract_google_extra_signature(call.get("extra_content"))
                    && signature != SKIP_THOUGHT_SIGNATURE
                    && let ControlFlow::Break(done) =
                        visit(ReplayMaterialRef::GeminiSignature(signature))?
                {
                    return Ok(ControlFlow::Break(done));
                }
            }
        } else if let ControlFlow::Break(done) = visit_replay_carrier(item, dialect, visit)? {
            return Ok(ControlFlow::Break(done));
        }
        if let ControlFlow::Break(done) = visit_signed_ids(item, dialect, visit)? {
            return Ok(ControlFlow::Break(done));
        }
    }
    Ok(ControlFlow::Continue(()))
}

fn visit_signed_ids<B>(
    item: &Value,
    dialect: Dialect,
    visit: &mut impl FnMut(ReplayMaterialRef<'_>) -> Result<ControlFlow<B>>,
) -> Result<ControlFlow<B>> {
    for id in signed_ids::ids_of(item, dialect) {
        if let Some(material) = parse_chat_signed_id(id).material()
            && let ControlFlow::Break(done) = visit(material)?
        {
            return Ok(ControlFlow::Break(done));
        }
    }
    Ok(ControlFlow::Continue(()))
}

/// Nested array field and canonical `item_type` key for Responses items that
/// carry `{"type": "encrypted_content", "encrypted_content": "..."}` blocks
/// inside a content or output array rather than solely at the item top level.
pub(super) fn nested_responses_encrypted_field(
    item_type: Option<&str>,
) -> Option<(&'static str, &'static str)> {
    match item_type {
        Some("agent_message") => Some(("content", "agent_message.content")),
        Some("function_call_output") => Some(("output", "function_call_output.output")),
        Some("custom_tool_call_output") => Some(("output", "custom_tool_call_output.output")),
        _ => None,
    }
}

fn visit_replay_carrier<B>(
    item: &Value,
    dialect: koaiu_protocol::Dialect,
    visit: &mut impl FnMut(ReplayMaterialRef<'_>) -> Result<ControlFlow<B>>,
) -> Result<ControlFlow<B>> {
    let kind = item.get("type").and_then(Value::as_str);
    let reasoning_carrier = match (dialect, kind) {
        (koaiu_protocol::Dialect::OpenAiResponses, _) => Some("encrypted_content"),
        (koaiu_protocol::Dialect::AnthropicMessages, Some("thinking" | "signature_delta")) => {
            Some("signature")
        }
        _ => None,
    };
    if let Some(encoded) = reasoning_carrier
        .and_then(|carrier| item.get(carrier))
        .and_then(Value::as_str)
        .filter(|encoded| !encoded.is_empty())
    {
        let material = match dialect {
            koaiu_protocol::Dialect::OpenAiResponses => {
                decode_responses_encrypted_carrier_ref(kind.unwrap_or("unknown"), encoded)?
            }
            koaiu_protocol::Dialect::AnthropicMessages => {
                decode_anthropic_thinking_signature_ref(encoded)?
            }
            _ => None,
        };
        if let Some(material) = material {
            if item.get("reasoning_details").is_some() {
                return Err(conflict());
            }
            if let ControlFlow::Break(done) = visit(material)? {
                return Ok(ControlFlow::Break(done));
            }
        }
    }
    if dialect == koaiu_protocol::Dialect::OpenAiResponses
        && let Some((array_field, part_item_type)) = nested_responses_encrypted_field(kind)
        && let Some(parts) = item.get(array_field).and_then(Value::as_array)
    {
        for part in parts {
            if part.get("type").and_then(Value::as_str) == Some("encrypted_content")
                && let Some(encoded) = part
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .filter(|encoded| !encoded.is_empty())
                && let Some(material) =
                    decode_responses_encrypted_carrier_ref(part_item_type, encoded)?
                && let ControlFlow::Break(done) = visit(material)?
            {
                return Ok(ControlFlow::Break(done));
            }
        }
    }
    if dialect == koaiu_protocol::Dialect::OpenAiResponses
        && let Some(encoded) = item
            .get("encrypted_function_args")
            .and_then(Value::as_str)
            .filter(|encoded| !encoded.is_empty())
        && let ControlFlow::Break(done) =
            visit(ReplayMaterialRef::ResponsesEncryptedFunctionArgs {
                item_type: kind.unwrap_or("unknown"),
                encrypted_function_args: encoded,
            })?
    {
        return Ok(ControlFlow::Break(done));
    }
    if dialect == koaiu_protocol::Dialect::AnthropicMessages
        && kind == Some("redacted_thinking")
        && let Some(data) = item
            .get("data")
            .and_then(Value::as_str)
            .filter(|data| !data.is_empty())
        && let ControlFlow::Break(done) = visit(ReplayMaterialRef::AnthropicRedactedThinking(data))?
    {
        return Ok(ControlFlow::Break(done));
    }
    if matches!(
        (dialect, kind),
        (
            koaiu_protocol::Dialect::OpenAiResponses,
            Some("function_call" | "custom_tool_call" | "tool_search_call")
        ) | (koaiu_protocol::Dialect::AnthropicMessages, Some("tool_use"))
    ) && let Some(encoded) = item
        .get("thought_signature")
        .and_then(Value::as_str)
        .filter(|encoded| !encoded.is_empty())
        && encoded != SKIP_THOUGHT_SIGNATURE
    {
        let signature = decode_gemini_signature(encoded)?.ok_or_else(conflict)?;
        if signature != SKIP_THOUGHT_SIGNATURE
            && let ControlFlow::Break(done) =
                visit(ReplayMaterialRef::Owned(gemini_material(&signature)))?
        {
            return Ok(ControlFlow::Break(done));
        }
    }
    Ok(ControlFlow::Continue(()))
}

fn gemini_request_parts(body: &Value) -> impl Iterator<Item = &Value> {
    std::iter::once(body)
        .chain(body.get("request"))
        .flat_map(|request| array_items(request.get("contents")))
        .flat_map(|content| array_items(content.get("parts")))
}

fn visit_gemini_part_signatures<'a, B>(
    parts: impl IntoIterator<Item = &'a Value>,
    visit: &mut impl FnMut(ReplayMaterialRef<'_>) -> Result<ControlFlow<B>>,
) -> Result<ControlFlow<B>> {
    for part in parts {
        for key in GEMINI_SIG_KEYS {
            if let Some(sig) = part
                .get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty() && *s != SKIP_THOUGHT_SIGNATURE)
                && let ControlFlow::Break(done) = visit(ReplayMaterialRef::GeminiSignature(sig))?
            {
                return Ok(ControlFlow::Break(done));
            }
        }
        if let ControlFlow::Break(done) =
            visit_signed_ids(part, Dialect::GeminiGenerateContent, visit)?
        {
            return Ok(ControlFlow::Break(done));
        }
    }
    Ok(ControlFlow::Continue(()))
}

/// Visit request replay material in wire order, borrowing fields where possible.
/// Return a break value to stop early. Treat all visited values as sensitive.
pub fn visit_request_replay_materials<B>(
    body: &Value,
    dialect: Dialect,
    visit: &mut impl FnMut(ReplayMaterialRef<'_>) -> Result<ControlFlow<B>>,
) -> Result<ControlFlow<B>> {
    visit_request_items(&request_items(body, dialect), dialect, visit)
}

/// The items, blocks, messages or parts that can carry replay material.
fn request_items(body: &Value, dialect: Dialect) -> Vec<&Value> {
    match dialect {
        Dialect::OpenAiResponses => array_items(body.get("input")).collect(),
        Dialect::OpenAiChatCompletions => array_items(body.get("messages")).collect(),
        Dialect::GeminiGenerateContent => gemini_request_parts(body).collect(),
        Dialect::AnthropicMessages => {
            let blocks = array_items(body.get("messages"))
                .flat_map(|message| array_items(message.get("content")))
                // Only a reply has this one.
                .filter(|block| {
                    block
                        .get("type")
                        .is_none_or(|kind| kind != "signature_delta")
                });
            blocks.collect()
        }
        _ => Vec::new(),
    }
}

fn visit_request_items<B>(
    items: &[&Value],
    dialect: Dialect,
    visit: &mut impl FnMut(ReplayMaterialRef<'_>) -> Result<ControlFlow<B>>,
) -> Result<ControlFlow<B>> {
    let items = items.iter().copied();
    match dialect {
        Dialect::GeminiGenerateContent => visit_gemini_part_signatures(items, visit),
        _ => visit_replay_items(items, dialect, visit),
    }
}

/// Keys of the Gemini signatures in a request, newest first, up to the limit
/// for replay material. Malformed carriers are left out.
fn gemini_signature_keys(body: &Value, dialect: Dialect) -> Vec<String> {
    let mut keys = Vec::new();
    let mut seen = HashSet::new();
    for item in request_items(body, dialect).into_iter().rev() {
        let mut found = Vec::new();
        let _ = visit_request_items(&[item], dialect, &mut |material| {
            Ok(material.visit_opaque_materials(|material| {
                match material {
                    ReplayMaterialRef::GeminiSignature(signature) => {
                        found.push(gemini_sig_key(signature));
                    }
                    ReplayMaterialRef::GeminiSignatureKey(key) => found.push(key.to_owned()),
                    _ => {}
                }
                ControlFlow::<()>::Continue(())
            }))
        });
        for key in found.into_iter().rev() {
            if keys.len() == koaiu_protocol::MAX_REPLAY_OPAQUE_REASONING_MATERIALS {
                return keys;
            }
            if seen.insert(key.clone()) {
                keys.push(key);
            }
        }
    }
    keys
}

/// Visit response replay material in wire order, borrowing fields where possible.
/// Return a break value to stop early. Treat all visited values as sensitive.
pub fn visit_response_replay_materials<B>(
    body: &Value,
    dialect: Dialect,
    visit: &mut impl FnMut(ReplayMaterialRef<'_>) -> Result<ControlFlow<B>>,
) -> Result<ControlFlow<B>> {
    match dialect {
        Dialect::OpenAiChatCompletions => {
            let messages = array_items(body.get("choices"))
                .flat_map(|choice| choice.get("delta").into_iter().chain(choice.get("message")));
            visit_replay_items(messages, dialect, visit)
        }
        Dialect::OpenAiResponses => {
            let items = body
                .get("item")
                .into_iter()
                .chain(array_items(body.get("output")))
                .chain(array_items(body.pointer("/response/output")));
            visit_replay_items(items, dialect, visit)
        }
        Dialect::AnthropicMessages => {
            let blocks = body
                .get("content_block")
                .into_iter()
                .chain(array_items(body.get("content")));
            if let ControlFlow::Break(done) = visit_replay_items(blocks, dialect, visit)? {
                return Ok(ControlFlow::Break(done));
            }
            if let Some(delta) = body.get("delta") {
                return visit_replay_carrier(delta, dialect, visit);
            }
            Ok(ControlFlow::Continue(()))
        }
        Dialect::GeminiGenerateContent => {
            let parts = std::iter::once(body)
                .chain(body.get("response"))
                .flat_map(|response| array_items(response.get("candidates")))
                .flat_map(|candidate| array_items(candidate.pointer("/content/parts")));
            visit_gemini_part_signatures(parts, visit)
        }
        _ => Ok(ControlFlow::Continue(())),
    }
}

/// Map an explicit effort label to the target wire representation.
/// Other spellings stay available to the target's ordinary validator.
#[must_use]
pub fn translated_effort<'a>(
    source: Dialect,
    target: Dialect,
    model: &str,
    effort: &'a str,
) -> &'a str {
    match (source, target) {
        (Dialect::AnthropicMessages, Dialect::OpenAiResponses | Dialect::OpenAiChatCompletions)
            if effort.eq_ignore_ascii_case("max")
                && !koaiu_models::supports_openai_max_effort(model) =>
        {
            "xhigh"
        }
        (Dialect::OpenAiResponses | Dialect::OpenAiChatCompletions, Dialect::AnthropicMessages)
            if effort == "minimal" && koaiu_models::anthropic::profile(model).is_some() =>
        {
            "low"
        }
        _ => effort,
    }
}

/// Inverse of [`effort_to_thinking_budget`]: pick the effort band whose
/// canonical budget is nearest to `budget`.
#[must_use]
pub fn budget_to_effort(budget: u64) -> &'static str {
    match budget {
        0..=2047 => "low",
        2048..=7167 => "medium",
        7168..=21503 => "high",
        _ => "xhigh",
    }
}

/// Map a reasoning effort level to an Anthropic thinking budget in tokens.
/// Unknown levels yield `None`.
#[must_use]
pub fn effort_to_thinking_budget(effort: &str) -> Option<u32> {
    match effort {
        "low" => Some(1024),
        "medium" => Some(4096),
        "high" => Some(10240),
        "max" | "xhigh" => Some(32768),
        _ => None,
    }
}

pub(super) fn encoded_len<T: serde::Serialize + ?Sized>(value: &T) -> usize {
    crate::json_serialized_len(value).expect("JSON values serialize")
}

pub(super) fn conflict() -> DialectError {
    DialectError::UnexpectedShape("incompatible reasoning fragments")
}
