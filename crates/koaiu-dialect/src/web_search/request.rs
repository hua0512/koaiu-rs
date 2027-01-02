//! Parse search declarations and protocol history.

use koaiu_protocol::SearchPortability;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;
use thiserror::Error;

use crate::Dialect;

/// Finite search allowance applied when the caller omits its native limit.
const DEFAULT_SEARCH_CALLS: u64 = 5;

/// Native-only history and the search controls visible on a text request.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TextRequestFacts {
    pub native_dialect: Option<Dialect>,
    pub web_search: Option<WebSearchFacts>,
}

/// Search properties without a copy of the tool declaration or its selection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WebSearchFacts {
    pub portability: SearchPortability,
    pub max_calls: u64,
    pub portable_choice: bool,
    /// Some (possibly empty) filter only when domains fully describe the controls.
    /// A location, unknown version or unrecognized control yields None.
    pub domain_filter: Option<WebSearchFilter>,
}

/// Inspect a request without retaining the request body or cloning its tools.
pub fn text_request_facts(
    dialect: Dialect,
    body: &Value,
) -> Result<TextRequestFacts, WebSearchError> {
    let (native_dialect, search) = inspect_request(dialect, body)?;
    Ok(TextRequestFacts {
        native_dialect,
        web_search: search.map(|s| s.facts()),
    })
}

/// The original tool and its selection, retained for translation and validation.
#[derive(Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WebSearchContract {
    native_dialect: Dialect,
    max_calls: u64,
    tool: Value,
    tool_choice: Option<Value>,
    portable: bool,
}

impl std::fmt::Debug for WebSearchContract {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebSearchContract")
            .field("native_dialect", &self.native_dialect)
            .field("max_calls", &self.max_calls)
            .field("portable", &self.portable)
            .finish_non_exhaustive()
    }
}

/// Domain allow and block lists extracted from a search declaration.
#[derive(Clone, Default, Eq, PartialEq)]
pub struct WebSearchFilter {
    allowed_domains: Vec<String>,
    blocked_domains: Vec<String>,
}

impl std::fmt::Debug for WebSearchFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebSearchFilter")
            .field("allowed", &self.allowed_domains.len())
            .field("blocked", &self.blocked_domains.len())
            .finish()
    }
}

impl WebSearchFilter {
    /// Whether this filter leaves every result eligible.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.allowed_domains.is_empty() && self.blocked_domains.is_empty()
    }

    /// Whether one result host passes the allow and block lists.
    #[must_use]
    pub fn allows_host(&self, host: &str) -> bool {
        let host = host.trim_end_matches('.').to_ascii_lowercase();
        if self
            .blocked_domains
            .iter()
            .any(|domain| domain_matches(&host, domain))
        {
            return false;
        }
        self.allowed_domains.is_empty()
            || self
                .allowed_domains
                .iter()
                .any(|domain| domain_matches(&host, domain))
    }
}

fn domain_matches(host: &str, domain: &str) -> bool {
    host == domain
        || host
            .strip_suffix(domain)
            .is_some_and(|prefix| prefix.ends_with('.'))
}

fn domain_list(value: Option<&Value>) -> Option<Vec<String>> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Some(Vec::new());
    };
    value
        .as_array()?
        .iter()
        .map(|domain| {
            let domain = domain.as_str()?;
            valid_domain(domain).then(|| domain.to_ascii_lowercase())
        })
        .collect()
}

fn valid_domain(domain: &str) -> bool {
    !domain.is_empty()
        && domain.is_ascii()
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && domain
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-'))
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum WebSearchError {
    #[error("{0}")]
    Invalid(&'static str),
    #[error("{0}")]
    UnsupportedTranslation(&'static str),
}

fn domain_filter(dialect: Dialect, tool: &Value) -> Option<WebSearchFilter> {
    let fields = tool.as_object()?;
    match dialect {
        Dialect::AnthropicMessages => {
            if tool["type"].as_str() != Some("web_search_20250305")
                || tool["name"].as_str() != Some("web_search")
                || fields.keys().any(|key| {
                    !matches!(
                        key.as_str(),
                        "type"
                            | "name"
                            | "max_uses"
                            | "allowed_domains"
                            | "blocked_domains"
                            | "cache_control"
                    )
                })
            {
                return None;
            }
            Some(WebSearchFilter {
                allowed_domains: domain_list(fields.get("allowed_domains"))?,
                blocked_domains: domain_list(fields.get("blocked_domains"))?,
            })
        }
        Dialect::OpenAiResponses => {
            if tool["type"].as_str() != Some("web_search")
                || fields
                    .keys()
                    .any(|key| !matches!(key.as_str(), "type" | "filters" | "external_web_access"))
                || fields
                    .get("external_web_access")
                    .is_some_and(|value| value.as_bool() != Some(true))
            {
                return None;
            }
            let allowed_domains = match fields.get("filters").filter(|value| !value.is_null()) {
                None => Vec::new(),
                Some(filters) => {
                    let filters = filters.as_object()?;
                    if filters.keys().any(|key| key != "allowed_domains") {
                        return None;
                    }
                    domain_list(filters.get("allowed_domains"))?
                }
            };
            Some(WebSearchFilter {
                allowed_domains,
                blocked_domains: Vec::new(),
            })
        }
        _ => None,
    }
}

enum SearchSource<'a> {
    Tool(&'a Value),
    ChatOptions(&'a Value),
}

struct SearchDeclaration<'a> {
    dialect: Dialect,
    max_calls: u64,
    tool: SearchSource<'a>,
    tool_choice: Option<&'a Value>,
    portable: bool,
}

impl<'a> SearchDeclaration<'a> {
    fn constrain(&mut self, choice: Option<&'a Value>, native: bool) {
        self.tool_choice = choice.filter(|choice| !choice.is_null());
        self.portable &= !native && portable_tool_choice(self.dialect, self.tool_choice);
    }

    fn facts(&self) -> WebSearchFacts {
        WebSearchFacts {
            portability: SearchPortability {
                native_dialect: self.dialect,
                portable: self.portable,
            },
            max_calls: self.max_calls,
            portable_choice: portable_tool_choice(self.dialect, self.tool_choice),
            domain_filter: match self.tool {
                SearchSource::Tool(tool) => domain_filter(self.dialect, tool),
                SearchSource::ChatOptions(_) => None,
            },
        }
    }

    fn into_owned(self) -> WebSearchContract {
        WebSearchContract {
            native_dialect: self.dialect,
            max_calls: self.max_calls,
            tool: match self.tool {
                SearchSource::Tool(tool) => tool.clone(),
                SearchSource::ChatOptions(opts) => chat_search_tool(opts),
            },
            tool_choice: self.tool_choice.cloned(),
            portable: self.portable,
        }
    }
}

pub(crate) fn chat_options(
    opts: Option<&Value>,
    has_search: bool,
) -> Result<Option<&Value>, WebSearchError> {
    let Some(opts) = opts.filter(|opts| !opts.is_null()) else {
        return Ok(None);
    };
    let fields = opts.as_object().ok_or(WebSearchError::Invalid(
        "Chat web_search_options must be an object",
    ))?;
    if has_search && !fields.is_empty() {
        return Err(WebSearchError::Invalid(
            "conflicting declarations for Chat web search",
        ));
    }
    Ok((!has_search).then_some(opts))
}

pub(crate) fn chat_search_tool(opts: &Value) -> Value {
    let mut tool = opts.clone();
    tool["type"] = Value::from("web_search");
    tool
}

pub(crate) fn portable_chat_search(opts: &Value) -> bool {
    opts.as_object().is_some_and(|options| {
        options.keys().all(|key| key == "user_location") && portable_location(opts)
    })
}

fn inspect_request(
    dialect: Dialect,
    body: &Value,
) -> Result<(Option<Dialect>, Option<SearchDeclaration<'_>>), WebSearchError> {
    let mut native = false;
    let tools = request_tools(body).inspect(|tool| native |= requires_native_tool(dialect, tool));
    let max_tool_calls = call_limit(body.get("max_tool_calls"));
    let mut search = inspect_tools(dialect, tools, max_tool_calls)?;
    native = native || requires_native_history(dialect, body);
    if dialect == Dialect::OpenAiChatCompletions
        && let Some(opts) = chat_options(body.get("web_search_options"), search.is_some())?
    {
        search = Some(SearchDeclaration {
            dialect,
            max_calls: limit(max_tool_calls)?,
            tool: SearchSource::ChatOptions(opts),
            tool_choice: None,
            portable: true,
        });
    }
    if let Some(search) = &mut search {
        search.constrain(body.get("tool_choice"), native);
    }
    Ok((native.then_some(dialect), search))
}

fn inspect_tools<'a>(
    dialect: Dialect,
    tools: impl IntoIterator<Item = &'a Value>,
    max_tool_calls: Option<u64>,
) -> Result<Option<SearchDeclaration<'a>>, WebSearchError> {
    let mut search = None;
    let mut other_hosted = false;
    for tool in tools {
        if is_search_tool(tool) {
            if search.replace(tool).is_some() {
                return Err(WebSearchError::Invalid(
                    "one web search tool is supported per request",
                ));
            }
            if dialect == Dialect::GeminiGenerateContent
                && tool.as_object().is_some_and(|obj| {
                    obj.keys()
                        .any(|k| !matches!(k.as_str(), "googleSearch" | "functionDeclarations"))
                })
            {
                other_hosted = true;
            }
        } else if dialect == Dialect::GeminiGenerateContent
            && tool.as_object().is_some_and(|obj| {
                !obj.is_empty()
                    && obj.keys().all(|k| k == "functionDeclarations")
                    && obj.get("functionDeclarations").is_some_and(Value::is_array)
            })
        {
            // Pure Gemini functionDeclarations container is client-executed.
        } else if is_hosted_tool(dialect, tool) {
            other_hosted = true;
        }
    }
    let Some(tool) = search else {
        return Ok(None);
    };
    if other_hosted {
        return Err(WebSearchError::Invalid(
            "web search requires a separate call limit from other hosted tools",
        ));
    }
    let kind = tool.get("type").and_then(Value::as_str).unwrap_or_default();
    let max_calls = match dialect {
        Dialect::AnthropicMessages => {
            // Unknown versions can remain on their native protocol.
            if !kind.starts_with("web_search_")
                || tool.get("name").and_then(Value::as_str) != Some("web_search")
            {
                return Err(WebSearchError::Invalid(
                    "Claude web search requires a versioned web_search_* tool named web_search",
                ));
            }
            limit(call_limit(tool.get("max_uses")))?
        }
        Dialect::OpenAiResponses => {
            if !matches!(
                kind,
                "web_search"
                    | "web_search_2025_08_26"
                    | "web_search_preview"
                    | "web_search_preview_2025_03_11"
            ) {
                return Err(WebSearchError::Invalid(
                    "Responses web search type is unsupported",
                ));
            }
            limit(max_tool_calls)?
        }
        Dialect::GeminiGenerateContent => {
            if !tool.get("googleSearch").is_some_and(Value::is_object) {
                return Err(WebSearchError::Invalid(
                    "Gemini web search requires a googleSearch object",
                ));
            }
            limit(max_tool_calls)?
        }
        Dialect::OpenAiChatCompletions => {
            let count = limit(max_tool_calls)?;
            if let Some(per_tool) = tool.get("max_uses").filter(|v| !v.is_null())
                && per_tool.as_u64() != Some(count)
            {
                return Err(WebSearchError::Invalid("conflicting Chat search limits"));
            }
            count
        }
        _ => {
            return Err(WebSearchError::Invalid(
                "web search requires Messages, Responses, Chat, or Gemini execution",
            ));
        }
    };
    Ok(Some(SearchDeclaration {
        dialect,
        max_calls,
        tool: SearchSource::Tool(tool),
        tool_choice: None,
        portable: portable_tool(dialect, tool),
    }))
}

/// Only the plain search declaration can be lowered to Google Search.
pub(crate) fn plain_google_search(raw: &Value) -> bool {
    let kind = raw.get("type").and_then(Value::as_str);
    let plain_responses = matches!(kind, Some("web_search" | "web_search_preview"))
        && raw
            .as_object()
            .is_some_and(|obj| obj.keys().all(|key| key == "type"));
    let plain_anthropic = kind == Some("web_search_20250305")
        && raw.as_object().is_some_and(|obj| {
            obj.keys()
                .all(|key| matches!(key.as_str(), "type" | "name" | "max_uses" | "cache_control"))
        });
    plain_responses || plain_anthropic || (raw.get("max_uses").is_none() && plain_google_alias(raw))
}

fn plain_google_alias(tool: &Value) -> bool {
    tool.as_object().is_some_and(|fields| {
        fields.len() == 1 + usize::from(fields.contains_key("max_uses"))
            && (matches!(
                tool["type"].as_str(),
                Some("google_search" | "googleSearch")
            ) || fields
                .get("googleSearch")
                .or_else(|| fields.get("google_search"))
                .and_then(Value::as_object)
                .is_some_and(serde_json::Map::is_empty))
    })
}

pub(crate) struct EncodedSearch {
    pub tool: Value,
    pub choice: Option<Value>,
    pub max_calls: u64,
}

impl crate::ir::IrRequest {
    pub(crate) fn encode_search(&self, target: Dialect) -> crate::Result<Option<EncodedSearch>> {
        let Some(search) = &self.web_search else {
            return Ok(None);
        };
        let invalid = |e| super::search_error(e, self.source, target);
        let Some(mut declaration) =
            inspect_tools(self.source, &search.raw_tools, self.sampling.max_tool_calls)
                .map_err(invalid)?
        else {
            return Ok(None);
        };
        declaration.constrain(search.raw_tool_choice.as_ref(), false);
        let contract = declaration.into_owned();
        Ok(Some(EncodedSearch {
            tool: contract.tool_for_dialect(target).map_err(invalid)?,
            choice: contract.tool_choice_for_dialect(target).map_err(invalid)?,
            max_calls: contract.max_calls,
        }))
    }
}

impl WebSearchContract {
    /// Capture the declaration, including the original tool choice.
    pub fn from_request(dialect: Dialect, body: &Value) -> Result<Option<Self>, WebSearchError> {
        Ok(inspect_request(dialect, body)?
            .1
            .map(SearchDeclaration::into_owned))
    }

    /// The finite call limit, including the default for an omitted limit.
    #[must_use]
    pub fn max_calls(&self) -> u64 {
        self.max_calls
    }

    #[must_use]
    pub fn facts(&self) -> WebSearchFacts {
        SearchDeclaration {
            dialect: self.native_dialect,
            max_calls: self.max_calls,
            tool: SearchSource::Tool(&self.tool),
            tool_choice: self.tool_choice.as_ref(),
            portable: self.portable,
        }
        .facts()
    }

    pub fn tool_choice_for_dialect(
        &self,
        dialect: Dialect,
    ) -> Result<Option<Value>, WebSearchError> {
        if !self.allows_dialect(dialect) {
            return Err(WebSearchError::UnsupportedTranslation(
                "the search tool selection requires its original protocol",
            ));
        }
        let Some(choice) = self.tool_choice.as_ref() else {
            return Ok(None);
        };
        if dialect == self.native_dialect {
            return Ok(Some(choice.clone()));
        }
        let semantic = if self.native_dialect == Dialect::OpenAiResponses && is_search_tool(choice)
        {
            json!({"type":"web_search"})
        } else {
            comparable_tool_choice(self.native_dialect, Some(choice))
        };
        let target = if dialect == Dialect::AnthropicMessages {
            match semantic.as_str() {
                Some("auto" | "none") => json!({"type":semantic}),
                Some("required") => json!({"type":"any"}),
                _ if semantic["type"] == "web_search" => {
                    json!({"type":"tool","name":"web_search"})
                }
                _ if self.native_dialect == Dialect::OpenAiResponses
                    && semantic["type"] == "function"
                    && semantic["name"] == "web_search" =>
                {
                    json!({"type":"tool","name":super::CLIENT_SEARCH_ALIAS})
                }
                _ => json!({"type":"tool","name":semantic["name"]}),
            }
        } else {
            semantic
        };
        Ok(Some(target))
    }

    #[must_use]
    pub fn allows_dialect(&self, dialect: Dialect) -> bool {
        SearchPortability {
            native_dialect: self.native_dialect,
            portable: self.portable,
        }
        .allows_dialect(dialect)
    }

    pub fn tool_for_dialect(&self, dialect: Dialect) -> Result<Value, WebSearchError> {
        if !self.allows_dialect(dialect) {
            return Err(WebSearchError::UnsupportedTranslation(
                "the search controls or native history require their original protocol",
            ));
        }
        if dialect == self.native_dialect {
            let mut tool = self.tool.clone();
            if dialect == Dialect::AnthropicMessages {
                tool.as_object_mut()
                    .ok_or(WebSearchError::Invalid(
                        "search declaration must be an object",
                    ))?
                    .insert("max_uses".to_owned(), Value::from(self.max_calls));
            }
            return Ok(tool);
        }
        let mut target = match dialect {
            Dialect::AnthropicMessages => {
                json!({"type":"web_search_20250305","name":"web_search","max_uses":self.max_calls})
            }
            Dialect::OpenAiResponses => json!({"type":"web_search"}),
            Dialect::GeminiGenerateContent => json!({"googleSearch":{}}),
            _ => {
                return Err(WebSearchError::UnsupportedTranslation(
                    "the target has no native web search tool",
                ));
            }
        };
        if dialect == Dialect::GeminiGenerateContent {
            if !plain_google_search(&self.tool) {
                return Err(WebSearchError::UnsupportedTranslation(
                    "Google Search cannot express these controls",
                ));
            }
            return Ok(target);
        }
        let domains = match self.native_dialect {
            Dialect::AnthropicMessages => self.tool.get("allowed_domains"),
            _ => self.tool.pointer("/filters/allowed_domains"),
        };
        if let Some(domains) = domains.filter(|domains| {
            domains
                .as_array()
                .is_some_and(|domains| !domains.is_empty())
        }) {
            if dialect == Dialect::AnthropicMessages {
                target["allowed_domains"] = domains.clone();
            } else {
                target["filters"] = json!({"allowed_domains":domains});
            }
        }
        if let Some(location) = self
            .tool
            .get("user_location")
            .filter(|value| !value.is_null())
        {
            let mut location = location
                .as_object()
                .ok_or(WebSearchError::Invalid("search location must be an object"))?
                .clone();
            location.insert("type".to_owned(), Value::from("approximate"));
            target["user_location"] = Value::Object(location);
        }
        Ok(target)
    }

    /// Checks the final tool, filters and allowance against the frozen request.
    pub fn validate_final(&self, dialect: Dialect, body: &Value) -> Result<(), WebSearchError> {
        self.validate_final_with_limit(dialect, body, true)
    }

    /// Check the final tool and controls, optionally allowing an omitted `max_tool_calls` and location on Responses.
    pub fn validate_final_with_limit(
        &self,
        dialect: Dialect,
        body: &Value,
        require_explicit_limit: bool,
    ) -> Result<(), WebSearchError> {
        let mut expected = self.tool_for_dialect(dialect)?;
        let actual = Self::from_request(dialect, body)?.ok_or(WebSearchError::Invalid(
            "the provider removed the requested web search tool",
        ))?;
        let explicit_limit = match dialect {
            Dialect::AnthropicMessages => actual.tool.get("max_uses"),
            Dialect::OpenAiResponses => body.get("max_tool_calls"),
            _ => None,
        };
        let omitted_limit_allowed = !require_explicit_limit
            && dialect == Dialect::OpenAiResponses
            && explicit_limit.is_none_or(Value::is_null);
        if matches!(
            dialect,
            Dialect::AnthropicMessages | Dialect::OpenAiResponses
        ) && !omitted_limit_allowed
            && explicit_limit
                .and_then(Value::as_u64)
                .is_none_or(|limit| limit == 0)
        {
            return Err(WebSearchError::Invalid(
                "the provider removed the search call limit",
            ));
        }
        if !omitted_limit_allowed && actual.max_calls > self.max_calls {
            return Err(WebSearchError::Invalid(
                "the final search allowance exceeds the requested limit",
            ));
        }
        if !require_explicit_limit
            && dialect == Dialect::OpenAiResponses
            && actual.tool.get("user_location").is_none()
            && let Some(fields) = expected.as_object_mut()
        {
            fields.remove("user_location");
        }
        if comparable_tool(dialect, expected) != comparable_tool(dialect, actual.tool) {
            return Err(WebSearchError::Invalid(
                "the final search controls differ from the original request",
            ));
        }
        let expected_choice = self.tool_choice_for_dialect(dialect)?;
        if comparable_tool_choice(dialect, expected_choice.as_ref())
            != comparable_tool_choice(dialect, actual.tool_choice.as_ref())
        {
            return Err(WebSearchError::Invalid(
                "the final search tool selection differs from the original request",
            ));
        }
        Ok(())
    }
}

/// Reads root declarations and tools discovered in client-owned history.
pub fn request_tools(body: &Value) -> impl Iterator<Item = &Value> {
    body.get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .chain(
            body.get("input")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|item| {
                    item["type"] == "additional_tools"
                        || (item["type"] == "tool_search_output"
                            && item.get("execution").is_none_or(|exec| {
                                exec.is_null() || exec.as_str() == Some("client")
                            })
                            && item
                                .get("status")
                                .is_none_or(|status| status.as_str() == Some("completed")))
                })
                .filter_map(|item| item.get("tools").and_then(Value::as_array))
                .flatten(),
        )
        .chain(
            body.get("input")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|item| item["type"] == "configuration_update")
                .flat_map(configuration_update_tools),
        )
        .chain(crate::tools::client::anthropic_definitions(body))
}

fn configuration_update_tools(item: &Value) -> impl Iterator<Item = &Value> {
    let tools = item.get("tools").and_then(Value::as_object);
    let replace = tools
        .and_then(|object| object.get("replace").and_then(Value::as_array))
        .into_iter()
        .flatten();
    let add = tools
        .and_then(|object| object.get("add").and_then(Value::as_array))
        .into_iter()
        .flatten();
    replace.chain(add)
}

#[must_use]
pub fn is_search_tool(tool: &Value) -> bool {
    tool.get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| {
            kind == "web_search"
                || kind.starts_with("web_search_")
                || matches!(kind, "google_search" | "googleSearch")
        })
        || tool
            .get("googleSearch")
            .or_else(|| tool.get("google_search"))
            .is_some_and(|value| !value.is_null())
}

fn is_anthropic_client_builtin(tool: &Value) -> bool {
    match tool.get("type").and_then(Value::as_str) {
        Some("str_replace_based_edit_tool") => true,
        Some(kind)
            if kind.starts_with("bash_")
                || kind.starts_with("text_editor_")
                || kind.starts_with("memory_")
                || kind.starts_with("computer_") =>
        {
            true
        }
        _ => false,
    }
}

/// Does this declaration require hosted execution? Client-side tool discovery
/// and clock declarations are recognized only on Responses.
#[must_use]
pub fn is_hosted_tool(dialect: Dialect, tool: &Value) -> bool {
    !is_client_tool(tool)
        && !is_responses_client_tool_search(dialect, tool)
        && !is_responses_clock_tool(dialect, tool)
}

#[must_use]
pub(crate) fn is_client_tool(tool: &Value) -> bool {
    // Untagged Google Search is a hosted tool even though untagged function
    // declarations normally describe client execution.
    if is_anthropic_client_builtin(tool) {
        return true;
    }
    match tool.get("type").and_then(Value::as_str) {
        None => !is_search_tool(tool),
        Some("function" | "custom" | "custom_tool") => true,
        Some("namespace") => tool
            .get("tools")
            .or_else(|| tool.get("children"))
            .and_then(Value::as_array)
            .is_some_and(|tools| tools.iter().all(is_client_tool)),
        _ => false,
    }
}

/// Make native search limits explicit and return the resulting declaration.
/// An unchanged request keeps its original allocation. The flag tells callers
/// whether to re-encode a previously serialized body.
pub fn normalize_request(
    dialect: Dialect,
    body: &mut Arc<Value>,
) -> Result<(Option<WebSearchContract>, bool), WebSearchError> {
    let Some(mut contract) = WebSearchContract::from_request(dialect, body)? else {
        return Ok((None, false));
    };
    if dialect == Dialect::GeminiGenerateContent {
        return Err(WebSearchError::Invalid(
            "Google Search cannot express a per-tool call limit",
        ));
    }
    let max_calls = Value::from(contract.max_calls);
    let mut dirty = false;
    if dialect == Dialect::OpenAiResponses {
        if body.get("max_tool_calls") != Some(&max_calls) {
            Arc::make_mut(body)["max_tool_calls"] = max_calls;
            dirty = true;
        }
    } else if let Some(index) = body
        .get("tools")
        .and_then(Value::as_array)
        .and_then(|tools| {
            tools
                .iter()
                .position(|tool| is_search_tool(tool) && tool.get("max_uses") != Some(&max_calls))
        })
    {
        // Inspection proved that at most one search declaration exists.
        Arc::make_mut(body)["tools"][index]["max_uses"] = max_calls.clone();
        contract.tool["max_uses"] = max_calls;
        dirty = true;
    }
    Ok((Some(contract), dirty))
}

/// Keep malformed and zero limits present so neither can fall back to the
/// default or be mistaken for an omitted control during conversion.
pub(crate) fn call_limit(value: Option<&Value>) -> Option<u64> {
    value
        .filter(|v| !v.is_null())
        .map(|v| v.as_u64().unwrap_or(0))
}

fn limit(value: Option<u64>) -> Result<u64, WebSearchError> {
    match value {
        None => Ok(DEFAULT_SEARCH_CALLS),
        Some(count) if (1..=i32::MAX as u64).contains(&count) => Ok(count),
        _ => Err(WebSearchError::Invalid(
            "search allowance must be a positive int32",
        )),
    }
}

fn portable_tool(dialect: Dialect, tool: &Value) -> bool {
    let Some(fields) = tool.as_object() else {
        return false;
    };
    let allowed_keys: &[&str] = match dialect {
        Dialect::AnthropicMessages if tool["type"] == "web_search_20250305" => &[
            "type",
            "name",
            "max_uses",
            "allowed_domains",
            "user_location",
            "cache_control",
        ],
        Dialect::OpenAiResponses => &["type", "filters", "user_location", "external_web_access"],
        Dialect::GeminiGenerateContent => {
            return fields
                .keys()
                .all(|key| matches!(key.as_str(), "googleSearch" | "functionDeclarations"))
                && tool
                    .get("googleSearch")
                    .and_then(Value::as_object)
                    .is_some_and(serde_json::Map::is_empty);
        }
        Dialect::OpenAiChatCompletions => match tool["type"].as_str() {
            Some("web_search" | "web_search_preview") => &["type", "user_location", "max_uses"],
            _ => return plain_google_alias(tool),
        },
        _ => return false,
    };
    if fields
        .keys()
        .any(|key| !allowed_keys.contains(&key.as_str()))
    {
        return false;
    }
    // On Responses, explicit `external_web_access: true` matches the default
    // live-search contract, while `false` (cached/replay-only) must stay native.
    if dialect == Dialect::OpenAiResponses
        && fields
            .get("external_web_access")
            .is_some_and(|value| value.as_bool() != Some(true))
    {
        return false;
    }
    if let Some(filters) = tool.get("filters").filter(|value| !value.is_null())
        && filters
            .as_object()
            .is_none_or(|fields| fields.keys().any(|key| key != "allowed_domains"))
    {
        return false;
    }
    let domains = tool
        .get("allowed_domains")
        .or_else(|| tool.pointer("/filters/allowed_domains"));
    if let Some(domains) = domains.filter(|value| !value.is_null())
        && domains.as_array().is_none_or(|domains| {
            domains
                .iter()
                .any(|domain| !domain.as_str().is_some_and(valid_domain))
        })
    {
        return false;
    }
    portable_location(tool)
}

fn portable_location(tool: &Value) -> bool {
    if let Some(location) = tool.get("user_location").filter(|value| !value.is_null())
        && location.as_object().is_none_or(|fields| {
            fields.iter().any(|(key, value)| {
                !matches!(
                    key.as_str(),
                    "type" | "city" | "country" | "region" | "timezone"
                ) || !value.is_string()
                    || (key == "type" && value.as_str() != Some("approximate"))
            })
        })
    {
        return false;
    }
    true
}

fn comparable_tool(dialect: Dialect, mut tool: Value) -> Value {
    if let Some(object) = tool.as_object_mut() {
        object.remove("max_uses");
        object.remove("cache_control");

        // On Responses, omitting `external_web_access` defaults to live search
        // (`true`). Normalizing explicit `true` lets providers that reject the
        // field strip it when live search was already reserved, while keeping
        // `false` intact so cached/replay-only search fails closed if stripped.
        if dialect == Dialect::OpenAiResponses
            && object.get("external_web_access").and_then(Value::as_bool) == Some(true)
        {
            object.remove("external_web_access");
        }
    }
    tool
}

fn portable_tool_choice(dialect: Dialect, choice: Option<&Value>) -> bool {
    let Some(choice) = choice else {
        return true;
    };
    if matches!(
        dialect,
        Dialect::OpenAiResponses | Dialect::GeminiGenerateContent
    ) && choice.is_string()
    {
        return matches!(choice.as_str(), Some("auto" | "none" | "required"));
    }
    let Some(fields) = choice.as_object() else {
        return false;
    };
    let kind = fields.get("type").and_then(Value::as_str);
    let allowed: &[&str] = match (dialect, kind) {
        (Dialect::AnthropicMessages, Some("auto" | "any")) => {
            &["type", "disable_parallel_tool_use"]
        }
        (Dialect::AnthropicMessages, Some("none")) => &["type"],
        (Dialect::AnthropicMessages, Some("tool")) => {
            &["type", "name", "disable_parallel_tool_use"]
        }
        (Dialect::OpenAiResponses | Dialect::GeminiGenerateContent, Some("function")) => {
            &["type", "name"]
        }
        (
            Dialect::OpenAiResponses,
            Some(
                "web_search"
                | "web_search_preview"
                | "web_search_2025_08_26"
                | "web_search_preview_2025_03_11",
            ),
        ) => &["type"],
        _ => return false,
    };
    fields.keys().all(|key| allowed.contains(&key.as_str()))
        && (!matches!(kind, Some("tool" | "function"))
            || fields
                .get("name")
                .and_then(Value::as_str)
                .is_some_and(|name| !name.is_empty()))
        && fields
            .get("disable_parallel_tool_use")
            .is_none_or(Value::is_boolean)
}

fn comparable_tool_choice(dialect: Dialect, choice: Option<&Value>) -> Value {
    let Some(choice) = choice.filter(|choice| !choice.is_null()) else {
        return json!("auto");
    };
    if dialect != Dialect::AnthropicMessages {
        return choice.clone();
    }
    if !portable_tool_choice(dialect, Some(choice)) {
        return choice.clone();
    }
    let mut choice = choice.clone();
    if let Some(fields) = choice.as_object_mut() {
        fields.remove("disable_parallel_tool_use");
    }
    match choice.get("type").and_then(Value::as_str) {
        Some("auto" | "none") => choice["type"].clone(),
        Some("any") => json!("required"),
        Some("tool") if choice["name"] == "web_search" => json!({"type":"web_search"}),
        Some("tool") => json!({"type":"function","name":choice["name"]}),
        _ => choice,
    }
}

fn is_responses_client_tool_search(dialect: Dialect, tool: &Value) -> bool {
    dialect == Dialect::OpenAiResponses
        && tool.get("type").and_then(Value::as_str) == Some("tool_search")
        && tool.get("execution").and_then(Value::as_str) == Some("client")
}

fn is_responses_clock_tool(dialect: Dialect, tool: &Value) -> bool {
    dialect == Dialect::OpenAiResponses
        && tool.as_object().is_some_and(|object| {
            object.len() == 1 && object.get("type").and_then(Value::as_str) == Some("clock")
        })
}

fn requires_native_tool(dialect: Dialect, tool: &Value) -> bool {
    let controls = crate::tools::client::has_server_callers(tool);
    let own = controls
        || (matches!(tool["type"].as_str(), Some("custom" | "custom_tool"))
            && tool.get("format").is_some_and(|format| {
                !format.is_null()
                    && format["type"].as_str() != Some("text")
                    && !(dialect == Dialect::OpenAiResponses
                        && crate::tools::client::custom_grammar(tool).is_some())
            }))
        || is_anthropic_client_builtin(tool)
        || (!is_search_tool(tool)
            && !is_client_tool(tool)
            && !is_responses_client_tool_search(dialect, tool));
    own || (tool["type"] == "namespace"
        && tool
            .get("tools")
            .or_else(|| tool.get("children"))
            .and_then(Value::as_array)
            .is_some_and(|children| {
                children
                    .iter()
                    .any(|child| requires_native_tool(dialect, child))
            }))
}

fn requires_native_history(dialect: Dialect, body: &Value) -> bool {
    match dialect {
        Dialect::OpenAiChatCompletions => body
            .as_object()
            .and_then(crate::dialects::chat::codec::unsupported_chat_control)
            .is_some(),
        Dialect::GeminiGenerateContent => crate::dialects::gemini::native_control(
            body.get("cachedContent"),
            body.get("safetySettings")
                .and_then(Value::as_array)
                .is_some_and(|s| !s.is_empty()),
            body.pointer("/toolConfig/functionCallingConfig/mode")
                .and_then(Value::as_str),
        )
        .is_some(),
        Dialect::AnthropicMessages => {
            body.get("mcp_servers")
                .is_some_and(|value| !value.is_null())
                || body.get("container").is_some_and(|value| !value.is_null())
                || body
                    .pointer("/context_management/edits")
                    .and_then(Value::as_array)
                    .is_some_and(|edits| {
                        edits.iter().any(|edit| {
                            edit.get("type")
                                .and_then(Value::as_str)
                                .is_some_and(|kind| kind.starts_with("compact_"))
                        })
                    })
                || body
                    .get("messages")
                    .and_then(Value::as_array)
                    .is_some_and(|messages| {
                        messages
                            .iter()
                            .any(|message| native_anthropic_content(message.get("content")))
                    })
        }
        Dialect::OpenAiResponses => {
            use crate::dialects::responses::ResponsesInputItemKind as Kind;
            body.get("conversation")
                .is_some_and(|value| !value.is_null())
                || body.get("prompt").is_some_and(|value| !value.is_null())
                || body
                    .get("input")
                    .and_then(Value::as_array)
                    .is_some_and(|items| {
                        items.iter().any(|item| match Kind::classify(item) {
                            Kind::Reasoning
                            | Kind::ToolCall
                            | Kind::AdditionalTools
                            | Kind::ConfigurationUpdate => false,
                            Kind::Message | Kind::AgentMessage => {
                                native_responses_parts(item.get("content"))
                            }
                            Kind::ContentPart => native_responses_part(item),
                            Kind::ToolOutput => native_responses_parts(item.get("output")),
                            Kind::ToolSearchCall | Kind::ToolSearchOutput => {
                                item["execution"] != "client"
                            }
                            Kind::WebSearchCall => !super::is_portable_search_item(item),
                            Kind::ClockCall
                            | Kind::ClockCallOutput
                            | Kind::ReasoningDeadline
                            | Kind::CurrentTimeReminder
                            | Kind::ItemReference
                            | Kind::Compaction
                            | Kind::Unknown => true,
                        })
                    })
        }
        _ => false,
    }
}

fn native_responses_part(part: &Value) -> bool {
    matches!(
        part["type"].as_str(),
        Some("input_file" | "input_image" | "input_audio" | "file" | "image_url")
    ) && part
        .get("file")
        .filter(|value| value.is_object())
        .unwrap_or(part)
        .get("file_id")
        .is_some_and(|value| !value.is_null())
}

fn native_responses_parts(parts: Option<&Value>) -> bool {
    parts
        .and_then(Value::as_array)
        .is_some_and(|parts| parts.iter().any(native_responses_part))
}

fn native_anthropic_content(content: Option<&Value>) -> bool {
    content.and_then(Value::as_array).is_some_and(|blocks| {
        blocks.iter().any(|block| {
            let kind = block.get("type").and_then(Value::as_str);
            matches!(
                kind,
                Some(
                    "document"
                        | "redacted_thinking"
                        | "web_fetch_tool_result"
                        | "code_execution_tool_result"
                        | "bash_code_execution_tool_result"
                        | "text_editor_code_execution_tool_result"
                        | "tool_search_tool_result"
                        | "compaction"
                        | "mcp_tool_use"
                        | "mcp_tool_result"
                        | "container_upload"
                )
            ) || (kind == Some("server_tool_use") && !is_web_search_server_call(block))
                || (kind == Some("web_search_tool_result") && search_result_is_opaque(block))
                || (kind == Some("image")
                    && (block.pointer("/source/type").and_then(Value::as_str) == Some("file")
                        || block
                            .pointer("/source/file_id")
                            .is_some_and(|value| !value.is_null())))
                || (kind == Some("tool_result") && native_anthropic_content(block.get("content")))
        })
    })
}

/// Whether a request's declared web-search tool is optional and can be stripped
/// safely when no available upstream target supports web search.
///
/// Fails closed when `tool_choice` forces web search (or leaves no callable
/// tools under a required selection) or when conversation history contains
/// prior native web-search calls/results that require replay compatibility.
#[must_use]
pub fn can_strip_optional_web_search(dialect: Dialect, body: &Value) -> bool {
    if !matches!(
        dialect,
        Dialect::OpenAiResponses
            | Dialect::AnthropicMessages
            | Dialect::OpenAiChatCompletions
            | Dialect::GeminiGenerateContent
    ) {
        return false;
    }
    let Ok(Some(_)) = WebSearchContract::from_request(dialect, body) else {
        return false;
    };
    if has_web_search_history(dialect, body) {
        return false;
    }
    let has_other_tool = request_tools(body).any(|tool| {
        if dialect == Dialect::GeminiGenerateContent {
            tool.as_object().is_some_and(|obj| {
                obj.keys()
                    .any(|k| !matches!(k.as_str(), "googleSearch" | "google_search"))
            })
        } else {
            !is_search_tool(tool)
        }
    });
    tool_choice_allows_stripping_web_search(dialect, body.get("tool_choice"), has_other_tool)
}

/// Removes optional web-search tool declarations (and Chat `web_search_options`)
/// from a request body so it can run on targets without web search.
///
/// Returns `true` when `body` was mutated. Returns `false` without mutating
/// `body` if web search is absent, invalid, forced by `tool_choice`, or
/// referenced by native search history.
pub fn strip_optional_web_search(dialect: Dialect, body: &mut Value) -> bool {
    if !can_strip_optional_web_search(dialect, body) {
        return false;
    }
    let Some(root) = body.as_object_mut() else {
        return false;
    };
    if dialect == Dialect::OpenAiChatCompletions {
        root.remove("web_search_options");
    }
    if let Some(tools) = root.get_mut("tools").and_then(Value::as_array_mut) {
        if dialect == Dialect::GeminiGenerateContent {
            for tool in tools.iter_mut() {
                if let Some(obj) = tool.as_object_mut() {
                    obj.remove("googleSearch");
                    obj.remove("google_search");
                }
            }
            tools.retain(|tool| tool.as_object().is_none_or(|obj| !obj.is_empty()));
        } else {
            tools.retain(|tool| !is_search_tool(tool));
        }
        if tools.is_empty() {
            root.remove("tools");
        }
    }
    if dialect == Dialect::OpenAiResponses
        && let Some(items) = root.get_mut("input").and_then(Value::as_array_mut)
    {
        for item in items.iter_mut() {
            match item.get("type").and_then(Value::as_str) {
                Some("additional_tools") => {
                    if let Some(tools) = item.get_mut("tools").and_then(Value::as_array_mut) {
                        tools.retain(|tool| !is_search_tool(tool));
                    }
                }
                Some("configuration_update") => {
                    if let Some(tools) = item.get_mut("tools").and_then(Value::as_object_mut) {
                        for key in ["add", "replace"] {
                            if let Some(list) = tools.get_mut(key).and_then(Value::as_array_mut) {
                                list.retain(|tool| !is_search_tool(tool));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        items.retain(|item| {
            !(item.get("type").and_then(Value::as_str) == Some("additional_tools")
                && item
                    .get("tools")
                    .and_then(Value::as_array)
                    .is_some_and(Vec::is_empty))
        });
    }
    if let Some(choice) = root.get_mut("tool_choice").and_then(Value::as_object_mut)
        && choice.get("type").and_then(Value::as_str) == Some("allowed_tools")
        && let Some(tools) = choice.get_mut("tools").and_then(Value::as_array_mut)
    {
        tools.retain(|tool| !is_search_tool(tool));
    }
    if request_tools(body).next().is_none()
        && let Some(root) = body.as_object_mut()
    {
        let is_auto_choice = root.get("tool_choice").is_some_and(|choice| {
            choice.as_str() == Some("auto")
                || choice
                    .as_object()
                    .and_then(|obj| obj.get("type"))
                    .and_then(Value::as_str)
                    == Some("auto")
        });
        if is_auto_choice {
            root.remove("tool_choice");
        }
    }
    true
}

fn has_web_search_history(dialect: Dialect, body: &Value) -> bool {
    match dialect {
        Dialect::OpenAiResponses => {
            use crate::dialects::responses::ResponsesInputItemKind as Kind;
            body.get("input")
                .and_then(Value::as_array)
                .is_some_and(|items| {
                    items
                        .iter()
                        .any(|item| Kind::classify(item) == Kind::WebSearchCall)
                })
        }
        Dialect::AnthropicMessages => {
            body.get("messages")
                .and_then(Value::as_array)
                .is_some_and(|messages| {
                    messages
                        .iter()
                        .any(|message| anthropic_content_has_web_search(message.get("content")))
                })
        }
        _ => false,
    }
}

fn anthropic_content_has_web_search(content: Option<&Value>) -> bool {
    content.and_then(Value::as_array).is_some_and(|blocks| {
        blocks.iter().any(|block| {
            let kind = block.get("type").and_then(Value::as_str);
            kind == Some("web_search_tool_result")
                || is_web_search_server_call(block)
                || (kind == Some("tool_result")
                    && anthropic_content_has_web_search(block.get("content")))
        })
    })
}

fn tool_choice_allows_stripping_web_search(
    dialect: Dialect,
    choice: Option<&Value>,
    has_other_tool: bool,
) -> bool {
    let Some(choice) = choice.filter(|value| !value.is_null()) else {
        return true;
    };
    if let Some(mode) = choice.as_str() {
        return match mode {
            "auto" | "none" => true,
            "required" => has_other_tool,
            _ => false,
        };
    }
    let Some(obj) = choice.as_object() else {
        return false;
    };
    if is_search_tool(choice) {
        return false;
    }
    let kind = obj.get("type").and_then(Value::as_str);
    match (dialect, kind) {
        (Dialect::OpenAiResponses, Some("auto" | "none" | "function" | "custom")) => true,
        (Dialect::OpenAiResponses, Some("required")) => has_other_tool,
        (Dialect::OpenAiResponses, Some("allowed_tools")) => {
            let mode = obj.get("mode").and_then(Value::as_str);
            let remaining = obj
                .get("tools")
                .and_then(Value::as_array)
                .is_some_and(|tools| tools.iter().any(|tool| !is_search_tool(tool)));
            remaining || mode == Some("none")
        }
        (Dialect::AnthropicMessages, Some("auto" | "none")) => true,
        (Dialect::AnthropicMessages, Some("any")) => has_other_tool,
        (Dialect::AnthropicMessages, Some("tool")) => {
            obj.get("name").and_then(Value::as_str) != Some("web_search")
        }
        (Dialect::OpenAiChatCompletions, Some("auto" | "none")) => true,
        (Dialect::OpenAiChatCompletions, Some("required")) => has_other_tool,
        (Dialect::OpenAiChatCompletions, Some("function")) => {
            choice.pointer("/function/name").and_then(Value::as_str) != Some("web_search")
        }
        _ => false,
    }
}

/// Whether a history block is a search call the text renderer can preserve.
#[must_use]
pub fn is_web_search_server_call(block: &Value) -> bool {
    block.get("type").and_then(Value::as_str) == Some("server_tool_use")
        && block
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|name| matches!(name, "web_search" | "web_search_preview"))
}

/// Whether a search result block carries provider-opaque payloads.
#[must_use]
pub fn search_result_is_opaque(block: &Value) -> bool {
    block.get("type").and_then(Value::as_str) == Some("web_search_tool_result")
        && block
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|results| {
                results.iter().any(|result| {
                    result.get("encrypted_content").is_some_and(|value| {
                        value
                            .as_str()
                            .map_or(!value.is_null(), |encrypted| !encrypted.is_empty())
                    })
                })
            })
}
