//! OpenAI Responses wire types, IR codec/stream, tool-search discovery,
//! terminal classifiers, and helpers.

use serde_json::Value;

pub(crate) mod codec;
pub(crate) mod normalizer;
mod reasoning_update;
pub(crate) mod stream;
pub mod terminal;
pub(crate) mod tool_search;
mod types;

pub use reasoning_update::{
    EffortEdits, InvalidResponsesReasoningUpdate, ResponsesReasoningUpdate,
    deserialize_input_update, set_fixed_effort,
};
pub use tool_search::effective_responses_tools;
pub(crate) use types::{
    Input, Item, KnownItem, MessageContent, Reasoning, Request, Response, Usage,
    lower_bootstrap_item, normalize_metadata, visible_reasoning_parts,
};
pub use types::{
    ResponsesInputItemKind, ToolOutputContinuationError, ToolOutputContinuationValidation,
    agent_message_text, analyze_tool_output_continuation, is_named_standalone_input,
    lower_standalone_inputs_for_translation, observe_cache_write_tiers,
};

/// Preserve missing counters across partial events. An explicit zero is a reading.
#[derive(Debug, Default)]
struct ReportedTokens {
    input: Option<u64>,
    output: Option<u64>,
}

impl ReportedTokens {
    fn observe(&mut self, usage: &Value) {
        self.input = usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .or(self.input);
        self.output = usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .or(self.output);
    }

    fn complete(&self) -> Option<(u64, u64)> {
        self.input.zip(self.output)
    }
}

/// Returns whether a Responses `custom_tool_call` item represents an xAI
/// server-side search invocation (`xs_` for X search, `as_` for web/agent
/// search) that must not be emitted as a client tool call.
#[must_use]
fn is_server_side_custom_tool_call(item: &Value) -> bool {
    item.get("call_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .or_else(|| {
            item.get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
        })
        .is_some_and(|id| id.starts_with("xs_") || id.starts_with("as_"))
}
