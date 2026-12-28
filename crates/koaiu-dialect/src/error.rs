//! Translation failures are safe to format without including the input.

/// Errors from preparing a request or translating a response.
///
/// Request errors precede delivery. Correct the request or select another
/// supported pair. Response errors may follow an already delivered prefix.
/// A failed translation cannot be resumed. Use [`Self::diagnostic`] for a
/// bounded field path and a stable code. Diagnostic text can change.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DialectError {
    /// The target wire cannot preserve a requested execution constraint.
    #[error(transparent)]
    SemanticLoss(#[from] crate::diagnostics::ConversionDiagnostic),
    /// At least one endpoint is outside the text conversion matrix.
    #[error("unsupported dialect translation from {from:?} to {to:?}")]
    UnsupportedPair {
        from: koaiu_protocol::Dialect,
        to: koaiu_protocol::Dialect,
    },
    /// JSON syntax or a typed field in the indicated envelope is invalid.
    #[error("dialect body is not valid JSON: {0}")]
    InvalidJson(&'static str),

    /// The body parsed as JSON but didn't have the shape the
    /// converter required (e.g. `input` was not an array, a message
    /// block was missing its `type`).
    #[error("dialect body has unexpected shape: {0}")]
    UnexpectedShape(&'static str),

    /// A function schema or its lowered argument envelope cannot preserve
    /// the client tool contract on the selected provider.
    #[error("tool schema cannot be represented: {0}")]
    ToolSchema(&'static str),

    /// A structured-output schema does not meet the selected provider contract.
    #[error("Anthropic output schema is invalid: {0}")]
    OutputSchema(&'static str),

    /// The selected dialect cannot execute a requested native server tool.
    #[error("requested tool is not supported by {dialect:?}")]
    UnsupportedTool { dialect: koaiu_protocol::Dialect },

    /// Retained reasoning material or replay history exceeded a limit.
    #[error("reasoning {resource} limit exceeded: {observed} > {limit}")]
    ReasoningLimit {
        resource: &'static str,
        observed: usize,
        limit: usize,
    },

    /// One framed event exceeded the byte limit. A stream prefix may exist.
    #[error("SSE event exceeded {0} byte cap")]
    SseParse(usize),

    /// The translated payload could not be serialized.
    #[error("failed to serialize the translated value")]
    Serialize,
}

impl DialectError {
    /// Classify a failure in the specified conversion direction.
    #[must_use]
    pub fn diagnostic(
        &self,
        from: koaiu_protocol::Dialect,
        to: koaiu_protocol::Dialect,
    ) -> crate::diagnostics::ConversionDiagnostic {
        use crate::diagnostics::{ConversionCode, ConversionDiagnostic};
        match self {
            Self::SemanticLoss(diagnostic) => diagnostic.clone(),
            Self::UnsupportedPair { .. } => {
                ConversionDiagnostic::rejected(from, to, "$", ConversionCode::UnsupportedProtocol)
            }
            Self::UnsupportedTool { .. } => {
                ConversionDiagnostic::rejected(from, to, "tools", ConversionCode::UnsupportedTool)
            }
            Self::ToolSchema(_) => {
                ConversionDiagnostic::rejected(from, to, "/tools", ConversionCode::UnsupportedTool)
            }
            Self::OutputSchema(_) => ConversionDiagnostic::rejected(
                from,
                to,
                "/text/format",
                ConversionCode::UnsupportedControl,
            ),
            _ => ConversionDiagnostic::rejected(from, to, "$", ConversionCode::InvalidRequest),
        }
    }
}

/// Convenience alias for translation results.
pub type Result<T> = std::result::Result<T, DialectError>;
