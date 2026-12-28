//! Kimi model identities.

use crate::ingress::final_model_segment;

/// Canonical Kimi K3 model identity.
pub const KIMI_K3_MODEL: &str = "kimi-k3";

/// Returns the canonical Kimi K3 identity for official platform and
/// Kimi Code aliases. Provider-qualified paths are matched by their final
/// segment; similar names such as `kimi-k30` deliberately do not match.
#[must_use]
pub fn canonical_k3(model: &str) -> Option<&'static str> {
    let segment = final_model_segment(model)?;
    [KIMI_K3_MODEL, "k3", "k3-256k"]
        .iter()
        .any(|alias| segment.eq_ignore_ascii_case(alias))
        .then_some(KIMI_K3_MODEL)
}
