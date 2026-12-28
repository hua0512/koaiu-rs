//! OpenAI Responses API streaming inbound decoder (`ResponsesStreamIn`) and
//! outbound encoder (`ResponsesStreamOut`).

mod inbound;
mod outbound;

pub(super) const MAX_RECOVERED_PARTS: usize = 1024;

pub(crate) use inbound::ResponsesStreamIn;
pub(crate) use outbound::ResponsesStreamOut;
