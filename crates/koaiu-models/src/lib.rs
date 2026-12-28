#![deny(unsafe_code)]

//! Offline model profiles, identifiers and capability facts.
//!
//! [`ModelQuery::resolve`] looks a model up once. The result has the catalog
//! entry, the limits that the vendor documents and the fit of a reasoning
//! level. A missing model, a missing field and explicit lack of support are
//! distinct outcomes. The first call loads the embedded catalog.
//!
//! ```
//! use koaiu_models::{ModelQuery, ModelVendorError, normalize_model_vendor};
//!
//! let model = ModelQuery { provider: "anthropic", id: "claude-sonnet-4-5" }.resolve();
//! assert_eq!(model.catalog().unwrap().tools(), Some(true));
//! let unlisted = ModelQuery { provider: "example", id: "unlisted-demo" }.resolve();
//! assert!(unlisted.catalog().is_none());
//! assert_eq!(normalize_model_vendor("Grok").unwrap(), "xai");
//! assert!(matches!(normalize_model_vendor(""), Err(ModelVendorError::Blank)));
//! ```
//!
//! A vendor identifies the model creator. A provider identifies the service
//! publishing a catalog. Call [`canonicalize_ingress_model`] for a borrowed
//! identifier with context markers removed, or [`canonical_model`] to
//! recognize known aliases. The vendor modules hold profiles with facts that
//! only make sense for one vendor. Availability and costs can vary by service.

/// Compile the README and migration examples with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
#[doc = include_str!("../MIGRATION.md")]
struct Guides;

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
mod resolve;
pub mod subq;
pub mod tts;
mod vendor;
pub mod xai;
pub mod zhipu;

pub use capabilities::{CatalogFacts, CatalogModality};
pub use image::{ImageAction, is_image_only_model, normalize_supported_image_model};
pub use ingress::{canonical_model, canonicalize_ingress_model, supports_openai_max_effort};
pub use resolve::{EffortFit, ModelQuery, NativeLimits, ResolvedModel};
pub use vendor::{
    ModelVendorError, infer_model_vendor, is_native_model_provider, normalize_model_vendor,
};
