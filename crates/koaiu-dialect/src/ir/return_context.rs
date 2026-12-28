//! Request-scoped return-path state (`ReturnContext`), tool identity
//! restoration, Gemini protobuf integer-schema coercion, and deterministic
//! cross-dialect tool call ID sanitizers.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, hash_map::Entry},
    sync::Arc,
};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::{IrInputItem, IrRole};
use crate::error::{DialectError, Result};

pub(crate) const CUSTOM_TOOL_INPUT_SCHEMA: &str = r#"{"type":"object","properties":{"input":{"type":"string","description":"The raw input for this tool, passed through verbatim."}},"required":["input"]}"#;
pub(crate) const TOOL_SEARCH_PROXY_NAME: &str = "tool_search";
pub(crate) const TOOL_SEARCH_PROXY_SCHEMA: &str = r#"{"type":"object","properties":{"query":{"type":"string","description":"Search query for tools or connectors to load."},"limit":{"type":"integer","description":"Maximum number of tool groups to return."}},"required":["query"]}"#;
const FALLBACK_TOOL_NAME_MAX_LEN: usize = 64;
const ANTHROPIC_TOOL_ID_MAX_LEN: usize = 64;
const CHAT_TOOL_ID_MAX_LEN: usize = 40;
const MAX_REPLY_CALL_ID_BYTES: usize = 1024 * 1024;
const TOOL_CALL_ITEM_ID_PREFIXES: &[&str] = &["fc_", "ctc_", "tsc_"];
/// Only tools recorded in `anthropic_wrapped_tools` use this envelope.
/// A client tool may also have an ordinary property with this name.
pub(crate) const ARGUMENT_WRAPPER_PROPERTY: &str = "arguments";

/// Normalize a tool call ID to Anthropic's strict `^[a-zA-Z0-9_-]{1,64}$`
/// contract deterministically so paired `tool_use` and `tool_result` IDs
/// always match across stateless multi-turn translations.
#[must_use]
pub(crate) fn sanitize_anthropic_tool_id(raw: &str) -> String {
    if !raw.is_empty()
        && raw.len() <= ANTHROPIC_TOOL_ID_MAX_LEN
        && raw
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
    {
        return raw.to_owned();
    }
    deterministic_sanitized_id(raw, "toolu", ANTHROPIC_TOOL_ID_MAX_LEN)
}

/// Normalize a tool call ID to OpenAI Chat Completions' 40-character ceiling
/// deterministically so paired `tool_calls[].id` and `tool_call_id` always
/// match across stateless multi-turn translations.
#[must_use]
pub(crate) fn sanitize_chat_tool_id(raw: &str) -> String {
    if !raw.is_empty() && raw.len() <= CHAT_TOOL_ID_MAX_LEN {
        return raw.to_owned();
    }
    deterministic_sanitized_id(raw, "call", CHAT_TOOL_ID_MAX_LEN)
}

fn deterministic_sanitized_id(raw: &str, fallback_prefix: &str, max_len: usize) -> String {
    let digest = Sha256::digest(raw.as_bytes());
    let suffix = format!(
        "_{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5]
    );
    let prefix_cap = max_len.saturating_sub(suffix.len());
    let mut prefix: String = raw
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || *ch == '_' || *ch == '-')
        .take(prefix_cap)
        .collect();
    if prefix.is_empty() {
        prefix.push_str(fallback_prefix);
        prefix.truncate(prefix_cap);
    }
    format!("{prefix}{suffix}")
}

/// Original Responses identity for a lowered non-function or namespaced tool.
#[derive(Clone, Eq, PartialEq)]
pub(crate) enum RestoredResponsesTool {
    Function {
        name: String,
        namespace: Option<String>,
    },
    Custom {
        name: String,
    },
    ToolSearch,
}

/// Orthogonal return-path state captured while translating a request.
///
/// Each table has a single writer/reader lifecycle:
/// - `anthropic_wrapped_tools`: written when target is Anthropic; unwrapped on
///   Anthropic response/stream decode for every client dialect.
/// - `gemini_integer_schemas`: written when target is Gemini; coerced on
///   Gemini response/stream decode for every client dialect.
/// - `responses_client_tools`: written when source is Responses (only for
///   `Custom`, `ToolSearch`, and namespaced `Function`); restored on Responses
///   response/stream encode.
#[derive(Clone)]
pub(crate) struct ReturnContext {
    pub(crate) local_stops: Option<Arc<[String]>>,
    pub(crate) reasoning_text_limit: usize,
    // Both halves of a streaming projection can read identities. Share
    // populated tables without allocating anything for requests without tools.
    tools: Option<Arc<ToolState>>,
    /// Calls and results in the history.
    call_ids: Option<Arc<HashSet<String>>>,
}

/// Gives the calls of one reply or history their IDs. Some upstreams leave
/// them out or count from zero in every reply, and the legacy Chat field
/// `function_call` has no place for one. Clients match results by these IDs.
///
/// Decoders pass on what the upstream sent, or an empty ID. The names follow
/// from the calls alone, in the order in which they start, so a stream and a
/// whole reply agree.
#[derive(Debug, Default)]
pub(crate) struct CallIds {
    history: Option<Arc<HashSet<String>>>,
    used: HashSet<String>,
    next: usize,
    /// What the IDs of a reply take up. A stream can go on without an end.
    retained: usize,
}

impl CallIds {
    /// IDs for a history in which `used` are taken, wherever they come.
    pub(crate) fn besides(used: HashSet<String>) -> Self {
        Self {
            used,
            ..Self::default()
        }
    }

    /// The next free ID.
    pub(crate) fn fresh(&mut self) -> String {
        loop {
            let id = format!("call_{}", self.next);
            self.next += 1;
            if self.take(&id) {
                return id;
            }
        }
    }

    /// The ID for the next call of a reply, which is its own one. If it has
    /// none, or another call has the same, it gets the next free ID.
    pub(crate) fn assign(&mut self, own: String) -> Result<String> {
        let id = if !own.is_empty() && self.take(&own) {
            own
        } else {
            self.fresh()
        };
        self.retained += id.len() + size_of::<String>();
        if self.retained > MAX_REPLY_CALL_ID_BYTES {
            return Err(DialectError::UnexpectedShape(
                "the call IDs of a reply exceeded the size limit",
            ));
        }
        Ok(id)
    }

    fn take(&mut self, id: &str) -> bool {
        let is_old = self.history.as_ref().is_some_and(|ids| ids.contains(id));
        !is_old && self.used.insert(id.to_owned())
    }
}

/// Give a call that repeats an earlier ID one of its own, together with its
/// results. An encoder can then link by ID alone. Clients keep histories with
/// such IDs, because some upstreams use the same ones in every reply.
///
/// A result belongs to the latest turn that waits for its ID. If that turn has
/// two calls with this ID, nothing tells which one is meant. The error is the
/// path of such a result.
pub(crate) fn separate_repeated_calls(
    items: &mut [IrInputItem],
) -> std::result::Result<(), String> {
    struct Repeated {
        latest: String,
        /// Calls without a result, each with its turn.
        waiting: Vec<(usize, String)>,
    }

    let mut seen = HashSet::new();
    let mut calls = items.iter().filter_map(|item| match item {
        IrInputItem::ToolCall(call) if !call.call_id.is_empty() => Some(&call.call_id),
        _ => None,
    });
    if calls.all(|id| seen.insert(id)) {
        return Ok(());
    }

    let mut ids = CallIds::besides(history_call_ids(items).collect());
    let mut calls = HashMap::<String, Repeated>::new();
    let mut turn = 0;
    let mut is_answering = false;
    for item in items {
        match item {
            IrInputItem::ToolCall(call) if !call.call_id.is_empty() => {
                if std::mem::take(&mut is_answering) {
                    turn += 1;
                }
                match calls.entry(call.call_id.clone()) {
                    Entry::Vacant(first) => {
                        first.insert(Repeated {
                            latest: call.call_id.clone(),
                            waiting: vec![(turn, call.call_id.clone())],
                        });
                    }
                    Entry::Occupied(mut earlier) => {
                        call.call_id = ids.fresh();
                        let earlier = earlier.get_mut();
                        earlier.latest.clone_from(&call.call_id);
                        earlier.waiting.push((turn, call.call_id.clone()));
                    }
                }
            }
            IrInputItem::ToolResult(result) => {
                is_answering = true;
                let Some(call) = calls.get_mut(&result.call_id) else {
                    continue;
                };
                let answered = call.waiting.pop();
                if let (Some((turn, _)), Some((other, _))) = (&answered, call.waiting.last())
                    && turn == other
                {
                    return Err(result.source_path.clone());
                }
                result.call_id = answered.map_or_else(|| call.latest.clone(), |(_, id)| id);
            }
            IrInputItem::Message { role, .. } if *role != IrRole::Assistant => {
                is_answering = true;
            }
            _ => {}
        }
    }
    Ok(())
}

/// The IDs of all calls and results.
fn history_call_ids(items: &[IrInputItem]) -> impl Iterator<Item = String> {
    items.iter().filter_map(|item| match item {
        IrInputItem::ToolCall(call) => Some(call.call_id.clone()),
        IrInputItem::ToolResult(result) => Some(result.call_id.clone()),
        _ => None,
    })
}

#[derive(Clone, Default)]
struct ToolState {
    anthropic_wrapped_tools: BTreeSet<String>,
    gemini_integer_schemas: BTreeMap<String, IntegerSchema>,
    responses_client_tools: BTreeMap<String, RestoredResponsesTool>,
}

/// Compact, `Eq`-safe projection of a tool JSON Schema that retains only paths
/// declaring `"type": "integer"` (and not `"number"`), so Gemini's protobuf
/// `Struct` float64 serialization (`10.0`) can be coerced back to integer JSON
/// literals (`10`) without altering floating-point schema fields.
#[derive(Clone, Debug, Eq, PartialEq)]
enum IntegerSchema {
    Integer,
    Object {
        properties: BTreeMap<String, IntegerSchema>,
        additional: Option<Box<IntegerSchema>>,
    },
    Array(Box<IntegerSchema>),
    Branches(Vec<IntegerSchema>),
}

const MAX_INTEGER_SCHEMA_DEPTH: usize = 32;

impl IntegerSchema {
    fn from_json_schema(root: &Value, schema: &Value) -> Option<Self> {
        let mut visited_refs = BTreeSet::new();
        Self::build(root, schema, &mut visited_refs, 0)
    }

    fn build(
        root: &Value,
        schema: &Value,
        visited_refs: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<Self> {
        if depth >= MAX_INTEGER_SCHEMA_DEPTH {
            return None;
        }
        let object = schema.as_object()?;
        let mut parts = Vec::new();
        if let Some(reference) = object.get("$ref").and_then(Value::as_str)
            && let Some(pointer) = reference.strip_prefix('#')
            && pointer.starts_with('/')
            && visited_refs.insert(reference.to_owned())
        {
            let target = root.pointer(pointer);
            let resolved = target.and_then(|node| Self::build(root, node, visited_refs, depth + 1));
            visited_refs.remove(reference);
            if let Some(node) = resolved {
                parts.push(node);
            }
        }

        let permits_number = schema_admits_number(root, schema, visited_refs, depth);
        if !permits_number && schema_explicitly_integer(object) {
            return Some(Self::Integer);
        }

        let mut properties = BTreeMap::new();
        if let Some(props) = object.get("properties").and_then(Value::as_object) {
            for (name, child) in props {
                if let Some(node) = Self::build(root, child, visited_refs, depth + 1) {
                    properties.insert(name.clone(), node);
                }
            }
        }
        let additional = object
            .get("additionalProperties")
            .filter(|value| value.is_object())
            .and_then(|child| Self::build(root, child, visited_refs, depth + 1))
            .map(Box::new);
        if !properties.is_empty() || additional.is_some() {
            parts.push(Self::Object {
                properties,
                additional,
            });
        }

        if let Some(items) = object.get("items").filter(|value| value.is_object())
            && let Some(item_schema) = Self::build(root, items, visited_refs, depth + 1)
        {
            parts.push(Self::Array(Box::new(item_schema)));
        }

        for keyword in ["anyOf", "oneOf", "allOf"] {
            let Some(branches) = object.get(keyword).and_then(Value::as_array) else {
                continue;
            };
            let branch_permits_number = keyword != "allOf"
                && branches
                    .iter()
                    .any(|branch| schema_admits_number(root, branch, visited_refs, depth + 1));
            for branch in branches {
                if let Some(node) = Self::build(root, branch, visited_refs, depth + 1) {
                    if branch_permits_number && matches!(node, Self::Integer) {
                        continue;
                    }
                    parts.push(node);
                }
            }
        }

        match parts.len() {
            0 => None,
            1 => parts.into_iter().next(),
            _ => Some(Self::Branches(parts)),
        }
    }

    fn coerce_value(&self, value: &mut Value) {
        match self {
            Self::Integer => {
                if let Value::Number(number) = value
                    && let Some(coerced) = coerce_integer_number(number)
                {
                    *value = Value::Number(coerced);
                }
            }
            Self::Object {
                properties,
                additional,
            } => {
                if let Value::Object(map) = value {
                    for (key, entry) in map.iter_mut() {
                        if let Some(schema) = properties.get(key) {
                            schema.coerce_value(entry);
                        } else if let Some(schema) = additional {
                            schema.coerce_value(entry);
                        }
                    }
                }
            }
            Self::Array(item_schema) => {
                if let Value::Array(items) = value {
                    for item in items {
                        item_schema.coerce_value(item);
                    }
                }
            }
            Self::Branches(branches) => {
                for branch in branches {
                    branch.coerce_value(value);
                }
            }
        }
    }
}

fn schema_explicitly_integer(object: &Map<String, Value>) -> bool {
    match object.get("type") {
        Some(Value::String(kind)) => kind == "integer",
        Some(Value::Array(kinds)) => {
            kinds.iter().any(|kind| kind.as_str() == Some("integer"))
                && !kinds.iter().any(|kind| kind.as_str() == Some("number"))
        }
        _ => false,
    }
}

fn schema_admits_number(
    root: &Value,
    schema: &Value,
    visited_refs: &mut BTreeSet<String>,
    depth: usize,
) -> bool {
    if depth >= MAX_INTEGER_SCHEMA_DEPTH {
        return false;
    }
    let Some(object) = schema.as_object() else {
        return false;
    };
    if let Some(reference) = object.get("$ref").and_then(Value::as_str)
        && let Some(pointer) = reference.strip_prefix('#')
        && pointer.starts_with('/')
        && visited_refs.insert(reference.to_owned())
    {
        let admits = root
            .pointer(pointer)
            .is_some_and(|node| schema_admits_number(root, node, visited_refs, depth + 1));
        visited_refs.remove(reference);
        if admits {
            return true;
        }
    }
    match object.get("type") {
        Some(Value::String(kind)) if kind == "number" => return true,
        Some(Value::Array(kinds)) if kinds.iter().any(|kind| kind.as_str() == Some("number")) => {
            return true;
        }
        _ => {}
    }
    for keyword in ["anyOf", "oneOf"] {
        if let Some(branches) = object.get(keyword).and_then(Value::as_array)
            && branches
                .iter()
                .any(|branch| schema_admits_number(root, branch, visited_refs, depth + 1))
        {
            return true;
        }
    }
    false
}

fn coerce_integer_number(number: &serde_json::Number) -> Option<serde_json::Number> {
    const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_992.0; // 2^53
    if !number.is_f64() {
        return None;
    }
    let value = number.as_f64()?;
    if !value.is_finite()
        || value.fract() != 0.0
        || !(-MAX_SAFE_INTEGER..=MAX_SAFE_INTEGER).contains(&value)
    {
        return None;
    }
    if value == 0.0 {
        return Some(serde_json::Number::from(0_i64));
    }
    let integer = value as i64;
    ((integer as f64) == value).then(|| serde_json::Number::from(integer))
}

impl Default for ReturnContext {
    fn default() -> Self {
        Self::new(crate::reasoning::DEFAULT_TEXT_LIMIT)
    }
}

impl ReturnContext {
    pub(crate) fn new(reasoning_text_limit: usize) -> Self {
        Self {
            local_stops: None,
            reasoning_text_limit,
            tools: None,
            call_ids: None,
        }
    }

    /// Remember the calls of a history, so that a reply does not repeat them.
    pub(crate) fn record_call_ids(&mut self, history: &[IrInputItem]) {
        self.add_call_ids(history_call_ids(history));
    }

    pub(crate) fn add_call_ids(&mut self, ids: impl IntoIterator<Item = String>) {
        let mut ids = ids.into_iter().peekable();
        if ids.peek().is_some() {
            Arc::make_mut(self.call_ids.get_or_insert_default()).extend(ids);
        }
    }

    /// IDs for the calls of the reply.
    pub(crate) fn reply_call_ids(&self) -> CallIds {
        CallIds {
            history: self.call_ids.clone(),
            ..CallIds::default()
        }
    }

    fn tools_mut(&mut self) -> &mut ToolState {
        Arc::make_mut(self.tools.get_or_insert_default())
    }

    pub(crate) fn record_gemini_tool_schema(&mut self, name: String, schema: &Value) {
        if let Some(projected) = IntegerSchema::from_json_schema(schema, schema) {
            self.tools_mut()
                .gemini_integer_schemas
                .insert(name, projected);
        }
    }

    pub(crate) fn coerce_gemini_tool_args(&self, name: &str, args: &mut Value) {
        if let Some(schema) = self
            .tools
            .as_ref()
            .and_then(|tools| tools.gemini_integer_schemas.get(name))
        {
            schema.coerce_value(args);
        }
    }

    #[must_use]
    pub(crate) fn restored_tool(&self, fallback_name: &str) -> Option<&RestoredResponsesTool> {
        self.tools
            .as_ref()?
            .responses_client_tools
            .get(fallback_name)
    }

    pub(crate) fn wrap_function(&mut self, fallback_name: String) {
        self.tools_mut()
            .anthropic_wrapped_tools
            .insert(fallback_name);
    }

    #[must_use]
    pub(crate) fn wraps_arguments(&self, fallback_name: &str) -> bool {
        self.tools
            .as_ref()
            .is_some_and(|tools| tools.anthropic_wrapped_tools.contains(fallback_name))
    }

    pub(crate) fn wrap_arguments(&self, fallback_name: &str, arguments: &mut Value) -> Result<()> {
        if self.wraps_arguments(fallback_name) {
            if !arguments.is_object() {
                return Err(DialectError::ToolSchema(
                    "wrapped tool requires object history arguments",
                ));
            }
            let original = std::mem::take(arguments);
            *arguments = json!({ ARGUMENT_WRAPPER_PROPERTY: original });
        }
        Ok(())
    }

    pub(crate) fn unwrap_arguments(&self, fallback_name: &str, envelope: &Value) -> Result<String> {
        if !self.wraps_arguments(fallback_name) {
            return serde_json::to_string(envelope).map_err(|_| DialectError::Serialize);
        }
        let object = envelope
            .as_object()
            .filter(|object| object.len() == 1)
            .ok_or(DialectError::ToolSchema(
                "wrapped tool requires one argument property",
            ))?;
        let original = object
            .get(ARGUMENT_WRAPPER_PROPERTY)
            .filter(|value| value.is_object())
            .ok_or(DialectError::ToolSchema(
                "wrapped tool is missing its object argument property",
            ))?;
        serde_json::to_string(original).map_err(|_| DialectError::Serialize)
    }

    pub(crate) fn insert_responses_tool(
        &mut self,
        fallback_name: String,
        kind: RestoredResponsesTool,
    ) -> Result<()> {
        if self
            .tools_mut()
            .responses_client_tools
            .insert(fallback_name, kind)
            .is_some()
        {
            return Err(DialectError::UnexpectedShape(
                "Responses tools flatten to a conflicting name",
            ));
        }
        Ok(())
    }
}

#[must_use]
pub(crate) fn flatten_namespace_tool_name(namespace: &str, name: &str) -> String {
    let full = format!("{namespace}__{name}");
    if full.len() <= FALLBACK_TOOL_NAME_MAX_LEN {
        return full;
    }
    let digest = Sha256::digest(full.as_bytes());
    let suffix = format!(
        "__{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    let prefix_len = FALLBACK_TOOL_NAME_MAX_LEN - suffix.len();
    let prefix_end = full
        .char_indices()
        .map(|(index, _)| index)
        .take_while(|index| *index <= prefix_len)
        .last()
        .unwrap_or(0);
    let prefix = if full.is_char_boundary(prefix_len) {
        &full[..prefix_len]
    } else {
        &full[..prefix_end]
    };
    format!("{prefix}{suffix}")
}

#[must_use]
pub(crate) fn restored_tool_output_item(
    bridge: &ReturnContext,
    fallback_name: &str,
    item_id: String,
    call_id: &str,
    arguments: String,
    status: &str,
) -> Value {
    match bridge.restored_tool(fallback_name) {
        Some(RestoredResponsesTool::Custom { name }) => json!({
            "type": "custom_tool_call",
            "id": retyped_tool_call_item_id(&item_id, "custom_tool_call"),
            "call_id": call_id,
            "name": name,
            "input": extract_custom_tool_call_input(&arguments),
            "status": status,
        }),
        Some(RestoredResponsesTool::ToolSearch) => json!({
            "type": "tool_search_call",
            "execution": "client",
            "id": retyped_tool_call_item_id(&item_id, "tool_search_call"),
            "call_id": call_id,
            "arguments": tool_search_arguments(&arguments),
            "status": status,
        }),
        Some(RestoredResponsesTool::Function { name, namespace }) => {
            let mut item = json!({
                "type": "function_call",
                "id": retyped_tool_call_item_id(&item_id, "function_call"),
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
                "status": status,
            });
            if let Some(namespace) = namespace {
                item["namespace"] = Value::String(namespace.clone());
            }
            item
        }
        None => json!({
            "type": "function_call",
            "id": retyped_tool_call_item_id(&item_id, "function_call"),
            "call_id": call_id,
            "name": fallback_name,
            "arguments": arguments,
            "status": status,
        }),
    }
}

fn retyped_tool_call_item_id(id: &str, item_type: &str) -> String {
    let expected = match item_type {
        "function_call" => "fc_",
        "custom_tool_call" => "ctc_",
        "tool_search_call" => "tsc_",
        _ => return id.to_owned(),
    };
    if id.is_empty() || id.starts_with(expected) {
        return id.to_owned();
    }
    for prefix in TOOL_CALL_ITEM_ID_PREFIXES {
        if let Some(suffix) = id.strip_prefix(prefix) {
            return format!("{expected}{suffix}");
        }
    }
    id.to_owned()
}

#[must_use]
pub(crate) fn extract_custom_tool_call_input(arguments: &str) -> String {
    let trimmed = arguments.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    serde_json::from_str::<Value>(trimmed)
        .ok()
        .and_then(|value| {
            value
                .get("input")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| trimmed.to_owned())
}

#[must_use]
pub(crate) fn tool_search_arguments(arguments: &str) -> Value {
    let trimmed = arguments.trim();
    if trimmed.is_empty() {
        return json!({});
    }
    serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(trimmed.to_owned()))
}

redacted_debug!(RestoredResponsesTool, ReturnContext);
