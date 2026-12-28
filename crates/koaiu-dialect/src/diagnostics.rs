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

/// A client control that did not reach a converted request.
///
/// Conversion rejects losses that change what a request means. The remaining
/// preferences are omitted and reported here. The report covers request-level
/// controls. It excludes options nested in tools or content blocks, values
/// adjusted to a supported level and settings that only shape the reply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Omission {
    /// JSON Pointer to a recognized control in the client's request. For an
    /// object such as `/metadata`, some of its entries may have survived.
    Control(&'static str),
    /// Number of fields this version does not recognize. Their names are
    /// withheld because the client chooses them.
    Unrecognized(usize),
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
