//! Anthropic Messages ↔ Neutral IR request & buffered response codec.

mod content_in;
mod request_in;
mod request_out;
mod response;

pub(crate) use request_in::decode_request;
pub(crate) use request_out::encode_request;
pub(crate) use response::{
    annotation_to_anthropic_citation, annotation_to_source_link,
    anthropic_citations_to_annotations, decode_response, encode_response, search_result_block,
};
