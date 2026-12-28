//! Canonical ingress model identities.

use std::borrow::Cow;

#[must_use]
pub(crate) fn lowercase(value: &str) -> Cow<'_, str> {
    if value.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(value.to_ascii_lowercase())
    } else {
        Cow::Borrowed(value)
    }
}

/// Canonicalizes caller-facing model syntax before any model-dependent policy.
///
/// Claude Code treats a trailing `[1m]` as a client-side context selector, not
/// as part of the provider model identifier. Repeated mixed-case suffixes are
/// removed so every ingress surface observes the same model identity. The
/// long-context beta header remains an independent policy input.
#[must_use]
pub fn canonicalize_ingress_model(mut model: &str) -> Option<&str> {
    model = model.trim();
    while let Some(suffix) = model.get(model.len().saturating_sub(4)..) {
        if !suffix.eq_ignore_ascii_case("[1m]") {
            break;
        }
        model = model[..model.len() - 4].trim_end();
    }
    (!model.is_empty()).then_some(model)
}

#[must_use]
pub(crate) fn final_model_segment(model: &str) -> Option<&str> {
    model
        .trim()
        .rsplit('/')
        .next()
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
}

/// Whether an OpenAI-dialect target preserves the native `"max"` reasoning
/// effort level instead of down-mapping it to `"xhigh"`.
#[must_use]
pub fn supports_openai_max_effort(model: &str) -> bool {
    crate::openai::canonical_gpt56(model).is_some()
        || crate::openai::canonical_gpt6(model).is_some()
        || crate::mistral::supports_max_effort(model)
        || final_model_segment(model)
            .is_some_and(|segment| segment.eq_ignore_ascii_case("minimax-m4"))
}

/// Resolve a recognized alias to its canonical model family identifier.
#[must_use]
pub fn canonical_model(model: &str) -> Option<&'static str> {
    crate::openai::canonical_gpt6(model)
        .or_else(|| crate::anthropic::canonical_model(model))
        .or_else(|| crate::google::canonical_model(model))
        .or_else(|| crate::openai::canonical_gpt56(model))
        .or_else(|| crate::kimi::canonical_k3(model))
        .or_else(|| crate::xai::canonical_model(model))
        .or_else(|| crate::bytedance::canonical_model(model))
        .or_else(|| crate::subq::canonical_reference_model(model))
        .or_else(|| crate::meta::canonical_reference_model(model))
        .or_else(|| crate::mistral::canonical_reference_model(model))
}
