//! OpenAI Chat Completions wire types, IR codec/stream, and response helpers.

pub(crate) mod calls;
pub(crate) mod codec;
mod response;
pub(crate) mod stream;
mod types;

pub(crate) use response::{
    ThinkTagSplitter, chat_choice_error, finish_reason, reports_failure, split_leading_think_tag,
    unknown_finish_error,
};
pub(crate) use types::{ChatContent, Message, Request, part_text};
