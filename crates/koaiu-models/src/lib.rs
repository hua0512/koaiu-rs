#![deny(unsafe_code)]

//! Offline model profiles, identifiers and capability facts.
//!
//! [`capability_facts`] checks the provider first, then the global catalog.
//! [`CatalogFacts`] borrows from the process-wide snapshot. A missing model,
//! a missing field and explicit lack of support are distinct outcomes.
//!
//! ```
//! use koaiu_models::{capability_facts, normalize_model_vendor, ModelVendorError};
//!
//! let model = capability_facts("anthropic", "claude-sonnet-4-5").unwrap();
//! assert_eq!(model.tools(), Some(true));
//! assert!(capability_facts("example", "unlisted-demo").is_none());
//! assert_eq!(normalize_model_vendor("Grok").unwrap(), "xai");
//! assert!(matches!(normalize_model_vendor(""), Err(ModelVendorError::Blank)));
//! ```
//!
//! A vendor identifies the model creator. A provider identifies the service
//! publishing a catalog. Call [`canonicalize_ingress_model`] for a borrowed
//! identifier with context markers removed, or [`canonical_model`] to
//! recognize known aliases. Profiles describe native limits and capabilities.
//! Availability and costs can vary by service.

pub mod anthropic;
pub mod bytedance;
mod capabilities;
pub mod deepseek;
pub mod google;
mod image;
mod ingress;
pub mod kimi;
pub mod meta;
pub mod mistral;
pub mod openai;
pub mod subq;
pub mod tts;
mod vendor;
pub mod xai;
pub mod zhipu;

pub use capabilities::{CatalogFacts, CatalogModality, capability_facts};
pub use image::{ImageAction, is_image_only_model, normalize_supported_image_model};
pub use ingress::{canonical_model, canonicalize_ingress_model, supports_openai_max_effort};
pub use vendor::{
    ModelVendorError, infer_model_vendor, is_native_model_provider, normalize_model_vendor,
};
