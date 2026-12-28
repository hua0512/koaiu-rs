//! Google Generative Language (`streamGenerateContent?alt=sse`) streaming
//! inbound decoder (`GeminiStreamIn`) and outbound encoder (`GeminiStreamOut`).

mod inbound;
mod outbound;

pub(crate) use inbound::GeminiStreamIn;
pub(crate) use outbound::GeminiStreamOut;
