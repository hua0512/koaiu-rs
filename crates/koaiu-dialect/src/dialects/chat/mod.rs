//! OpenAI Chat Completions wire types, IR codec/stream, and response helpers.

pub(crate) mod codec;
mod response;
pub(crate) mod stream;
mod types;

pub use response::chat_choice_error;
pub(crate) use response::{ThinkTagSplitter, split_leading_think_tag};
pub(crate) use types::{ChatContent, Message, Request};
