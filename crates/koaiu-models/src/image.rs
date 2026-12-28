//! Classification and canonical identities for image models.

use std::borrow::Cow;

/// Image operation used to select a supported model identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageAction {
    Generate,
    Edit,
}

/// Whether a model name is reserved for image operations.
#[must_use]
pub fn is_image_only_model(model: &str) -> bool {
    let model = crate::ingress::lowercase(model.trim());
    model.starts_with("gpt-image-")
        || crate::xai::is_image_model(&model)
        || crate::bytedance::is_seedream_model(&model)
}

/// Returns the canonical model name when the image action is supported.
#[must_use]
pub fn normalize_supported_image_model(model: &str, action: ImageAction) -> Option<Cow<'_, str>> {
    let model = model.trim();
    let lower = crate::ingress::lowercase(model);
    if crate::openai::image_profile(&lower).is_some()
        || crate::google::supports_image_actions(&lower)
    {
        return Some(lower);
    }

    if crate::bytedance::canonical_image_model(&lower, action).is_some() {
        return Some(lower);
    }

    if let Some(meta_image) = crate::meta::canonical_image_model(model) {
        return Some(Cow::Borrowed(meta_image));
    }

    crate::xai::canonical_image_model(&lower, action).map(Cow::Borrowed)
}
