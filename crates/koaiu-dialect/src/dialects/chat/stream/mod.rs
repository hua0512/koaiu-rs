//! OpenAI Chat Completions streaming inbound decoder (`ChatStreamIn`) and
//! outbound encoder (`ChatStreamOut`).

mod inbound;
mod outbound;

pub(super) const MAX_CHAT_STREAM_SLOTS: usize = 1024;

pub(crate) use inbound::ChatStreamIn;
pub(crate) use outbound::ChatStreamOut;
