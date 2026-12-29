//! Google Gemini `groundingMetadata` citation extraction and annotation mapping.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use crate::ir::{
    IrAnnotation, IrOutputItem, IrOutputPart, IrWebSearchHit, joined_text::char_range,
};

/// Builds the `groundingMetadata` of a candidate. Citations and search results
/// refer to one list of sources by their position.
#[derive(Debug, Default)]
pub(crate) struct GroundingMetadata {
    queries: Vec<String>,
    chunks: Vec<Value>,
    supports: Vec<Value>,
    chunk_indices: HashMap<(String, String), usize>,
}

impl GroundingMetadata {
    pub(crate) fn add_search(&mut self, query: Option<&str>, hits: &[IrWebSearchHit]) {
        for query in query.into_iter().flat_map(|query| query.split("; ")) {
            let query = query.trim();
            if !query.is_empty() && !self.queries.iter().any(|seen| seen == query) {
                self.queries.push(query.to_owned());
            }
        }
        for hit in hits {
            self.chunk_index(&hit.url, &hit.title);
        }
    }

    /// Add a citation of `text`, which is one part or all text of a stream.
    pub(crate) fn add_citation(
        &mut self,
        annotation: &Value,
        text: &str,
        part_index: Option<usize>,
    ) {
        let nested = annotation.get("url_citation");
        let kind = annotation.get("type").and_then(Value::as_str);
        if nested.is_none() && kind.is_some_and(|kind| kind != "url_citation") {
            return;
        }
        let source = nested.unwrap_or(annotation);
        let field = |key| source.get(key).and_then(Value::as_str).unwrap_or_default();
        let url = field("url");
        if url.is_empty() {
            return;
        }
        let chunk_index = self.chunk_index(url, field("title"));
        let Some((start, end)) = char_range(annotation) else {
            return;
        };
        let start = char_offset_to_byte(text, start);
        let end = char_offset_to_byte(text, end);
        if start < end {
            let mut segment = json!({ "startIndex": start, "endIndex": end });
            if let Some(part_index) = part_index {
                segment["partIndex"] = json!(part_index);
            }
            self.supports.push(json!({
                "segment": segment,
                "groundingChunkIndices": [chunk_index],
            }));
        }
    }

    fn chunk_index(&mut self, url: &str, title: &str) -> usize {
        let key = (url.to_owned(), title.to_owned());
        *self.chunk_indices.entry(key).or_insert_with(|| {
            self.chunks
                .push(json!({ "web": { "uri": url, "title": title } }));
            self.chunks.len() - 1
        })
    }

    /// The metadata, or `None` without any search or source.
    pub(crate) fn into_value(self) -> Option<Value> {
        if self.chunks.is_empty() && self.queries.is_empty() {
            return None;
        }
        let mut metadata = Map::new();
        if !self.queries.is_empty() {
            metadata.insert("webSearchQueries".to_owned(), json!(self.queries));
        }
        metadata.insert("groundingChunks".to_owned(), Value::Array(self.chunks));
        if !self.supports.is_empty() {
            metadata.insert("groundingSupports".to_owned(), Value::Array(self.supports));
        }
        Some(Value::Object(metadata))
    }
}

fn char_offset_to_byte(text: &str, char_offset: usize) -> usize {
    text.char_indices()
        .nth(char_offset)
        .map_or(text.len(), |(byte_idx, _)| byte_idx)
}

// ---------------------------------------------------------------------------
// Grounding citations (shared with streaming Gemini decoder)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct GroundingCitation {
    pub(crate) part_index: Option<usize>,
    pub(crate) start_byte: usize,
    pub(crate) end_byte: usize,
    pub(crate) url: String,
    pub(crate) title: String,
}

impl GroundingCitation {
    pub(crate) fn annotation(&self, start_index: usize, end_index: usize) -> Value {
        json!({
            "type": "url_citation",
            "url": self.url,
            "title": self.title,
            "start_index": start_index,
            "end_index": end_index,
        })
    }
}

pub(crate) fn citation_char_range(
    text: &str,
    start_byte: usize,
    end_byte: usize,
) -> Option<(usize, usize)> {
    if start_byte >= end_byte
        || end_byte > text.len()
        || !text.is_char_boundary(start_byte)
        || !text.is_char_boundary(end_byte)
    {
        return None;
    }
    let start_index = text[..start_byte].chars().count();
    let end_index = text[..end_byte].chars().count();
    (start_index < end_index).then_some((start_index, end_index))
}

pub(crate) const MAX_GROUNDING_CITATIONS: usize = 1024;
pub(crate) const MAX_GROUNDING_CITATION_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug)]
pub(crate) struct GroundingSearch {
    pub(crate) query: Option<String>,
    pub(crate) hits: Vec<IrWebSearchHit>,
}

/// Extracts search queries and deduplicated web source hits from Gemini
/// `groundingMetadata` (merging streamed chunks/queries when provided).
pub(crate) fn grounding_search(
    extra: &Map<String, Value>,
    stream_chunks: &[Value],
    stream_queries: &[String],
) -> Option<GroundingSearch> {
    let metadata = extra.get("groundingMetadata");
    let mut queries: Vec<String> = Vec::new();
    let mut seen_queries: HashSet<String> = HashSet::new();
    for query in stream_queries {
        let trimmed = query.trim();
        if !trimmed.is_empty() && seen_queries.insert(trimmed.to_owned()) {
            queries.push(trimmed.to_owned());
        }
    }
    if let Some(raw_queries) = metadata
        .and_then(|m| m.get("webSearchQueries"))
        .and_then(Value::as_array)
    {
        for query in raw_queries.iter().filter_map(Value::as_str) {
            let trimmed = query.trim();
            if !trimmed.is_empty()
                && queries.len() < MAX_GROUNDING_CITATIONS
                && seen_queries.insert(trimmed.to_owned())
            {
                queries.push(trimmed.to_owned());
            }
        }
    }

    let local_chunks = metadata
        .and_then(|m| m.get("groundingChunks"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let chunks = if stream_chunks.is_empty() {
        local_chunks
    } else {
        stream_chunks
    };
    let mut hits: Vec<IrWebSearchHit> = Vec::new();
    let mut seen_urls: HashSet<String> = HashSet::new();
    for chunk in chunks {
        if hits.len() >= MAX_GROUNDING_CITATIONS {
            break;
        }
        let Some(web) = chunk.get("web") else {
            continue;
        };
        let Some(url) = web
            .get("uri")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|u| !u.is_empty())
        else {
            continue;
        };
        if !seen_urls.insert(url.to_owned()) {
            continue;
        }
        let title = web
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .unwrap_or(url)
            .to_owned();
        hits.push(IrWebSearchHit {
            title,
            url: url.to_owned(),
            page_age: None,
        });
    }

    if queries.is_empty() && hits.is_empty() {
        return None;
    }
    let query = (!queries.is_empty()).then(|| queries.join("; "));
    Some(GroundingSearch { query, hits })
}

pub(crate) fn grounding_citations(extra: &Map<String, Value>) -> Vec<GroundingCitation> {
    grounding_citations_with_chunks(extra, &[])
}

pub(crate) fn grounding_citations_with_chunks(
    extra: &Map<String, Value>,
    stream_chunks: &[Value],
) -> Vec<GroundingCitation> {
    let mut citations = Vec::new();
    let mut seen: HashSet<(Option<usize>, usize, usize, &str, &str)> = HashSet::new();
    let mut total_bytes: usize = 0;

    if let Some(metadata) = extra.get("groundingMetadata") {
        let local_chunks = metadata
            .get("groundingChunks")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let chunks = if stream_chunks.is_empty() {
            local_chunks
        } else {
            stream_chunks
        };
        if let Some(supports) = metadata.get("groundingSupports").and_then(Value::as_array) {
            'supports: for support in supports {
                let segment = support.get("segment").unwrap_or(&Value::Null);
                let start_byte = segment
                    .get("startIndex")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let Some(end_byte) = segment.get("endIndex").and_then(Value::as_u64) else {
                    continue;
                };
                if start_byte >= end_byte {
                    continue;
                }
                let (Ok(start_byte), Ok(end_byte)) =
                    (usize::try_from(start_byte), usize::try_from(end_byte))
                else {
                    continue;
                };
                let part_index = segment
                    .get("partIndex")
                    .and_then(Value::as_u64)
                    .and_then(|index| usize::try_from(index).ok());
                let indices = support
                    .get("groundingChunkIndices")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                for index in indices {
                    if citations.len() >= MAX_GROUNDING_CITATIONS {
                        break 'supports;
                    }
                    let Some(web) = index
                        .as_u64()
                        .and_then(|index| usize::try_from(index).ok())
                        .and_then(|index| chunks.get(index))
                        .and_then(|chunk| chunk.get("web"))
                    else {
                        continue;
                    };
                    let Some(url) = web
                        .get("uri")
                        .and_then(Value::as_str)
                        .filter(|url| !url.is_empty())
                    else {
                        continue;
                    };
                    let title = web.get("title").and_then(Value::as_str).unwrap_or_default();
                    if !seen.insert((part_index, start_byte, end_byte, url, title)) {
                        continue;
                    }
                    let entry_bytes = url.len().saturating_add(title.len());
                    if total_bytes.saturating_add(entry_bytes) > MAX_GROUNDING_CITATION_BYTES {
                        break 'supports;
                    }
                    total_bytes += entry_bytes;
                    citations.push(GroundingCitation {
                        part_index,
                        start_byte,
                        end_byte,
                        url: url.to_owned(),
                        title: title.to_owned(),
                    });
                }
            }
        }
    }
    if citations.len() < MAX_GROUNDING_CITATIONS
        && let Some(sources) = extra
            .get("citationMetadata")
            .and_then(|metadata| metadata.get("citationSources"))
            .and_then(Value::as_array)
    {
        for source in sources {
            if citations.len() >= MAX_GROUNDING_CITATIONS {
                break;
            }
            let Some(url) = source
                .get("uri")
                .and_then(Value::as_str)
                .filter(|url| !url.is_empty())
            else {
                continue;
            };
            let start_byte = source
                .get("startIndex")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let end_byte = source.get("endIndex").and_then(Value::as_u64).unwrap_or(0);
            if start_byte >= end_byte {
                continue;
            }
            let (Ok(start_byte), Ok(end_byte)) =
                (usize::try_from(start_byte), usize::try_from(end_byte))
            else {
                continue;
            };
            let title = source
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if !seen.insert((None, start_byte, end_byte, url, title)) {
                continue;
            }
            let entry_bytes = url.len().saturating_add(title.len());
            if total_bytes.saturating_add(entry_bytes) > MAX_GROUNDING_CITATION_BYTES {
                break;
            }
            total_bytes += entry_bytes;
            citations.push(GroundingCitation {
                part_index: None,
                start_byte,
                end_byte,
                url: url.to_owned(),
                title: title.to_owned(),
            });
        }
    }
    citations
}

pub(crate) fn attach_grounding_annotations(
    outputs: &mut [IrOutputItem],
    citations: &[GroundingCitation],
    part_index_to_text_ordinal: &HashMap<usize, usize>,
) {
    if citations.is_empty() {
        return;
    }
    let mut text_parts: Vec<(usize, usize, String)> = Vec::new();
    let mut part_spans: Vec<(usize, usize)> = Vec::new();
    let mut concatenated = String::new();
    for (item_index, item) in outputs.iter().enumerate() {
        let IrOutputItem::Message { parts, .. } = item else {
            continue;
        };
        for (part_index, part) in parts.iter().enumerate() {
            let IrOutputPart::Text { text, .. } = part else {
                continue;
            };
            part_spans.push((concatenated.len(), concatenated.len() + text.len()));
            concatenated.push_str(text);
            text_parts.push((item_index, part_index, text.clone()));
        }
    }
    for citation in citations {
        let (ordinal, start_byte, end_byte) = match citation.part_index {
            Some(part_index) => {
                let Some(ordinal) = part_index_to_text_ordinal.get(&part_index) else {
                    continue;
                };
                (*ordinal, citation.start_byte, citation.end_byte)
            }
            None => {
                let Some(ordinal) = part_spans.iter().position(|(start, end)| {
                    citation.start_byte >= *start && citation.start_byte < *end
                }) else {
                    continue;
                };
                let (part_start, part_end) = part_spans[ordinal];
                (
                    ordinal,
                    citation.start_byte - part_start,
                    citation.end_byte.min(part_end) - part_start,
                )
            }
        };
        let Some((item_index, part_index, text)) = text_parts.get(ordinal) else {
            continue;
        };
        let Some((start_index, end_index)) = citation_char_range(text, start_byte, end_byte) else {
            continue;
        };
        if let IrOutputItem::Message { parts, .. } = &mut outputs[*item_index]
            && let Some(IrOutputPart::Text { annotations, .. }) = parts.get_mut(*part_index)
        {
            annotations.push(IrAnnotation {
                raw: citation.annotation(start_index, end_index),
            });
        }
    }
}
