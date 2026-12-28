//! Search tool semantics and cross-format restrictions.

mod request;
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
use crate::{Dialect, DialectError};

pub(crate) fn search_error(error: WebSearchError, from: Dialect, to: Dialect) -> DialectError {
    let code = match error {
        WebSearchError::UnsupportedTranslation(_) => ConversionCode::UnsupportedControl,
        WebSearchError::Invalid(_) => ConversionCode::InvalidRequest,
    };
    ConversionDiagnostic::rejected(from, to, "/tools", code).into()
}

#[must_use]
pub(crate) fn anthropic_search_text(block: &Value) -> Option<String> {
    if block.get("type").and_then(Value::as_str) != Some("server_tool_use")
        || block.get("name").and_then(Value::as_str) != Some("web_search")
    {
        return None;
    }
    Some(
        block
            .pointer("/input/query")
            .and_then(Value::as_str)
            .map_or_else(
                || "[Web search]".to_owned(),
                |query| format!("[Web search: {query}]"),
            ),
    )
}

#[must_use]
pub(crate) fn anthropic_search_result_text(block: &Value) -> Option<String> {
    if block.get("type").and_then(Value::as_str) != Some("web_search_tool_result") {
        return None;
    }
    let content = block.get("content")?;
    if let Some(error) = content.get("error_code").and_then(Value::as_str) {
        return Some(format!("[Web search error: {error}]"));
    }
    let sources = source_lines(content.as_array()?.iter());
    (!sources.is_empty()).then(|| format!("[Web search results]\n{}", sources.join("\n")))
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
            queries.map_or_else(
                || "[Web search]".to_owned(),
                |queries| format!("[Web search: {queries}]"),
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
    (item.get("type").and_then(Value::as_str) == Some("web_search_call")
        && item.pointer("/action/type").and_then(Value::as_str) == Some("search"))
    .then(|| item.get("id").and_then(Value::as_str))
    .flatten()
}

/// Extracts structured query and source hits from a Responses `web_search_call`
/// search action. Returns `None` for non-search actions (e.g. `open_page`).
#[must_use]
pub(crate) fn responses_search_structured(
    item: &Value,
) -> Option<(Option<String>, Vec<crate::ir::IrWebSearchHit>)> {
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
    let mut hits = Vec::new();
    let mut seen = std::collections::HashSet::new();
    if let Some(sources) = action.get("sources").and_then(Value::as_array) {
        for source in sources {
            let Some(url) = source
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|u| !u.is_empty())
            else {
                continue;
            };
            if !seen.insert(url.to_owned()) {
                continue;
            }
            let title = source
                .get("title")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .unwrap_or(url)
                .to_owned();
            hits.push(crate::ir::IrWebSearchHit {
                title,
                url: url.to_owned(),
                page_age: None,
            });
        }
    }
    Some((query, hits))
}
