//! Search tool semantics and cross-format restrictions.

mod request;

// Messages selects by name alone. Keep the provider's name for hosted search.
pub(crate) const CLIENT_SEARCH_ALIAS: &str = "client_web_search";
pub(crate) use request::{
    call_limit, chat_options, chat_search_tool, is_client_tool, plain_google_search,
    portable_chat_search,
};

pub use request::{
    TextRequestFacts, WebSearchContract, WebSearchError, WebSearchFacts, WebSearchFilter,
    can_strip_optional_web_search, is_hosted_tool, is_search_tool, is_web_search_server_call,
    normalize_request, request_tools, search_result_is_opaque, strip_optional_web_search,
    text_request_facts,
};

use serde_json::Value;

use crate::diagnostics::{ConversionCode, ConversionDiagnostic};
use crate::ir::IrWebSearchHit;
use crate::{Dialect, DialectError};

pub(crate) fn search_error(error: WebSearchError, from: Dialect, to: Dialect) -> DialectError {
    let code = match error {
        WebSearchError::UnsupportedTranslation(_) => ConversionCode::UnsupportedControl,
        WebSearchError::Invalid(_) => ConversionCode::InvalidRequest,
    };
    ConversionDiagnostic::rejected(from, to, "/tools", code).into()
}

/// A search of a Messages reply with its result.
pub(crate) struct MessagesSearch {
    pub(crate) id: String,
    pub(crate) query: String,
    pub(crate) hits: Vec<IrWebSearchHit>,
    pub(crate) failed: bool,
}

/// Pairs the searches of a Messages reply with their results, which come in
/// blocks of their own.
#[derive(Debug, Default)]
pub(crate) struct MessagesSearches {
    /// The ID and the query of each search that has no result yet.
    open: Vec<(String, String)>,
}

impl MessagesSearches {
    pub(crate) fn open_count(&self) -> usize {
        self.open.len()
    }

    pub(crate) fn call(&mut self, id: &str, query: &str) {
        self.open.push((id.to_owned(), query.to_owned()));
    }

    /// The search that a `web_search_tool_result` block completes.
    pub(crate) fn result(&mut self, block: &Value) -> MessagesSearch {
        let id = block.get("tool_use_id").and_then(Value::as_str);
        let id = id.unwrap_or_default();
        let call = self.open.iter().position(|(open, _)| open == id);
        let query = call.map(|at| self.open.remove(at).1).unwrap_or_default();
        // An error is an object in place of the list.
        let results = block.get("content").and_then(Value::as_array);
        MessagesSearch {
            id: messages_search_id(id),
            query,
            failed: results.is_none(),
            hits: source_hits(results.into_iter().flatten()),
        }
    }

    /// The searches that are still without a result when the reply ends.
    pub(crate) fn unfinished(&mut self) -> impl Iterator<Item = MessagesSearch> + use<> {
        let open = std::mem::take(&mut self.open);
        open.into_iter().map(|(id, query)| MessagesSearch {
            id: messages_search_id(&id),
            query,
            hits: Vec::new(),
            failed: true,
        })
    }
}

pub(crate) fn messages_search_query(input: &Value) -> &str {
    let query = input.get("query").and_then(Value::as_str);
    query.unwrap_or_default()
}

/// Responses clients can send the ID to a native upstream, which checks the
/// prefix.
fn messages_search_id(id: &str) -> String {
    format!("ws_{id}")
}

/// Whether text can show all that a Responses history says about a search.
/// Results that only the provider has were never part of it.
pub(crate) fn is_portable_search_item(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str) == Some("web_search_call")
        && item.pointer("/action/type").and_then(Value::as_str) == Some("search")
}

pub(crate) fn responses_search_failed(item: &Value) -> bool {
    item.get("status").and_then(Value::as_str) == Some("failed")
}

/// The public part of a list of sources. The first entry of a URL counts.
fn source_hits<'a>(sources: impl Iterator<Item = &'a Value>) -> Vec<IrWebSearchHit> {
    let mut seen = std::collections::HashSet::new();
    let hits = sources.filter_map(|source| {
        let field = |key| {
            let text = source.get(key).and_then(Value::as_str).map(str::trim);
            text.filter(|text| !text.is_empty())
        };
        let url = field("url")?;
        seen.insert(url).then(|| IrWebSearchHit {
            title: field("title").unwrap_or(url).to_owned(),
            url: url.to_owned(),
            page_age: field("page_age").map(str::to_owned),
        })
    });
    hits.collect()
}

#[must_use]
pub(crate) fn responses_search_text(item: &Value) -> Option<String> {
    if item.get("type").and_then(Value::as_str) != Some("web_search_call") {
        return None;
    }
    let action = item.get("action")?;
    let heading = match action.get("type").and_then(Value::as_str)? {
        "search" => {
            let queries = action
                .get("queries")
                .and_then(Value::as_array)
                .map(|queries| {
                    queries
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join("; ")
                })
                .filter(|queries| !queries.is_empty())
                .or_else(|| {
                    action
                        .get("query")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                });
            let label = if responses_search_failed(item) {
                "Web search without a result"
            } else {
                "Web search"
            };
            queries.map_or_else(
                || format!("[{label}]"),
                |queries| format!("[{label}: {queries}]"),
            )
        }
        "open_page" => format!(
            "[Opened web page: {}]",
            action
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or_default()
        ),
        "find_in_page" => format!(
            "[Searched web page: {}]",
            action
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or_default()
        ),
        _ => return None,
    };
    let sources = action
        .get("sources")
        .and_then(Value::as_array)
        .map(|sources| source_lines(sources.iter()))
        .unwrap_or_default();
    Some(if sources.is_empty() {
        heading
    } else {
        format!("{heading}\n{}", sources.join("\n"))
    })
}

fn source_lines<'a>(sources: impl Iterator<Item = &'a Value>) -> Vec<String> {
    sources
        .filter_map(public_source_link)
        .map(|link| format!("- {link}"))
        .collect()
}

pub(crate) fn public_source_link(source: &Value) -> Option<String> {
    let url = source.get("url").and_then(Value::as_str)?;
    if url.trim().is_empty() {
        return None;
    }
    let title = source
        .get("title")
        .and_then(Value::as_str)
        .filter(|title| !title.trim().is_empty())
        .unwrap_or(url);
    Some(format!("[{title}]({url})"))
}

#[must_use]
pub(crate) fn responses_search_id(item: &Value) -> Option<&str> {
    is_portable_search_item(item)
        .then(|| item.get("id").and_then(Value::as_str))
        .flatten()
}

/// Extracts structured query and source hits from a Responses `web_search_call`
/// search action. Returns `None` for non-search actions (e.g. `open_page`).
#[must_use]
pub(crate) fn responses_search_structured(
    item: &Value,
) -> Option<(Option<String>, Vec<IrWebSearchHit>)> {
    if item.get("type").and_then(Value::as_str) != Some("web_search_call") {
        return None;
    }
    let action = item.get("action")?;
    if action.get("type").and_then(Value::as_str) != Some("search") {
        return None;
    }
    let query = action
        .get("queries")
        .and_then(Value::as_array)
        .map(|queries| {
            queries
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|q| !q.is_empty())
                .collect::<Vec<_>>()
                .join("; ")
        })
        .filter(|queries| !queries.is_empty())
        .or_else(|| {
            action
                .get("query")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|q| !q.is_empty())
                .map(str::to_owned)
        });
    let sources = action.get("sources").and_then(Value::as_array);
    Some((query, source_hits(sources.into_iter().flatten())))
}
