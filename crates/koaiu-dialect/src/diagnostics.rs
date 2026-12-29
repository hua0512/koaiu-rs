//! Bounded, payload-free evidence about cross-protocol conversion failures.

use serde::{Deserialize, Serialize};

use crate::Dialect;

const MAX_DIAGNOSTIC_PATH_BYTES: usize = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ConversionCode {
    UnsupportedToolSelection,
    UnsupportedTool,
    UnsupportedContent,
    UnsupportedControl,
    UnresolvedHistory,
    InvalidRequest,
    UnsupportedProtocol,
    StreamTerminalMissing,
}

impl ConversionCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedToolSelection => "unsupported_tool_selection",
            Self::UnsupportedTool => "unsupported_tool",
            Self::UnsupportedContent => "unsupported_content",
            Self::UnsupportedControl => "unsupported_control",
            Self::UnresolvedHistory => "unresolved_history",
            Self::InvalidRequest => "invalid_request",
            Self::UnsupportedProtocol => "unsupported_protocol",
            Self::StreamTerminalMissing => "stream_terminal_missing",
        }
    }

    pub(crate) const fn reason(self) -> &'static str {
        match self {
            Self::UnsupportedToolSelection => "the choice of tools has no equivalent",
            Self::UnsupportedTool => "the tool has no equivalent",
            Self::UnsupportedContent => "the content has no equivalent",
            Self::UnsupportedControl => "the setting has no equivalent",
            Self::UnresolvedHistory => "the history cannot be carried over",
            Self::InvalidRequest => "the value is missing or invalid",
            Self::UnsupportedProtocol => "the format takes no part in conversion",
            Self::StreamTerminalMissing => "the reply does not say how it ended",
        }
    }
}

impl std::fmt::Display for ConversionCode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Paths identify protocol fields and array indices, never request values.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[error("{path}: {} ({code}, {from} to {to})", .code.reason())]
#[non_exhaustive]
pub struct ConversionDiagnostic {
    pub code: ConversionCode,
    #[serde(deserialize_with = "read_path")]
    pub path: String,
    pub from: Dialect,
    pub to: Dialect,
}

impl ConversionDiagnostic {
    /// Build a diagnostic using only protocol field names and array indices.
    /// The caller must omit user-controlled keys and values. The stored path
    /// is limited to 256 UTF-8 bytes.
    #[must_use]
    pub fn rejected(
        from: Dialect,
        to: Dialect,
        path: impl Into<String>,
        code: ConversionCode,
    ) -> Self {
        Self {
            code,
            path: bounded_path(path.into()),
            from,
            to,
        }
    }
}

/// Something in the client's request that a converted request leaves out.
///
/// Conversion rejects unsupported controls that change what a request means.
/// The remaining preferences are omitted and reported here, and so are tool
/// calls and results of a broken history. The report covers request-level
/// controls. It excludes options nested in tools or content blocks, values
/// adjusted to a supported level and settings that only shape the reply.
///
/// Each kind of loss in the history has a count, and each call or result is
/// in at most one of them. What was changed but kept is a [`Repair`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Omission {
    /// JSON Pointer to a recognized control in the client's request. For an
    /// object such as `/metadata`, some of its entries may have survived.
    Control(&'static str),
    /// Number of fields this version does not recognize. Their names are
    /// withheld because the client chooses them.
    Unrecognized(usize),
    /// Number of tool calls without a result after them. Messages, Chat
    /// Completions and GenerateContent require one for every call. For any
    /// upstream, this includes calls that the history marks as unfinished.
    UnansweredCalls(usize),
    /// Number of tool calls that have no name.
    MalformedCalls(usize),
    /// Number of tool results without a call before them. This includes the
    /// results of malformed and of unfinished calls, and messages with the
    /// role of a tool that do not say which call they answer.
    UnmatchedResults(usize),
    /// Number of results that repeat, in every detail, the one that their call
    /// already has. A result that differs from it is an error instead.
    RepeatedResults(usize),
    /// Number of items and content parts, in the history or the system prompt,
    /// that the upstream format or this version has no form for.
    UnsupportedContent(usize),
}

/// A change to the tool history that keeps it usable for the upstream.
///
/// Unlike with an [`Omission`], the call or result is still in the request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Repair {
    /// Number of tool results that moved back to their call, over a message
    /// or later calls. The upstream format requires them there. In Chat
    /// Completions and GenerateContent this includes text of the assistant
    /// between two parallel calls.
    MovedResults(usize),
    /// Number of tool calls that had no result and got one that says so. See
    /// [`RequestOptions::mark_unanswered_calls`](crate::RequestOptions::mark_unanswered_calls).
    MarkedCalls(usize),
    /// Number of tool calls whose arguments were no JSON object. Their text is
    /// now in an object, under the key `invalid_arguments`. Chat Completions
    /// only needs this if they are not JSON at all.
    WrappedArguments(usize),
}

fn read_path<'de, D: serde::Deserializer<'de>>(input: D) -> Result<String, D::Error> {
    String::deserialize(input).map(bounded_path)
}

fn bounded_path(mut path: String) -> String {
    let mut end = path.len().min(MAX_DIAGNOSTIC_PATH_BYTES);
    while !path.is_char_boundary(end) {
        end -= 1;
    }
    path.truncate(end);
    if path.capacity() > MAX_DIAGNOSTIC_PATH_BYTES {
        path.shrink_to_fit();
    }
    path
}
