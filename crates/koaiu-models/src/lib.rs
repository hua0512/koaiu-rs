#![deny(unsafe_code)]

//! Offline facts about models, with the source of each one.
//!
//! [`ModelQuery::resolve`] looks a model up once. The [`ResolvedModel`] answers
//! questions about limits, input, tools and reasoning levels. Each answer is a
//! [`Fact`] that names its [`FactSource`], and `None` means unknown. What the
//! vendor documents and what models.dev lists stay distinguishable, see
//! [`ResolvedModel::evidence`] and [`ResolvedModel::native`]. The first call
//! loads the embedded catalog.
//!
//! ```
//! use koaiu_models::{FactSource, ModelQuery, ModelVendorError, normalize_model_vendor};
//!
//! let model = ModelQuery { provider: "anthropic", id: "claude-opus-4-7" }.resolve();
//! let reply = model.max_output_tokens().unwrap();
//! assert_eq!((reply.value, reply.source), (128_000, FactSource::Vendor));
//! assert_eq!(model.tools().unwrap().source, FactSource::Provider);
//! assert_eq!(normalize_model_vendor("Grok").unwrap(), "xai");
//! assert!(matches!(normalize_model_vendor(""), Err(ModelVendorError::Blank)));
//! ```
//!
//! A vendor identifies the model creator. A provider identifies the service
//! that offers a model. Call [`canonicalize_ingress_model`] for a borrowed
//! identifier with context markers removed, or [`canonical_model`] to
//! recognize known aliases. The vendor modules hold profiles with facts that
//! only make sense for one vendor. Availability and costs are not covered.

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

pub mod anthropic;
pub mod bytedance;
mod catalog;
pub mod deepseek;
mod facts;
pub mod google;
mod identity;
mod image;
mod ingress;
pub mod kimi;
pub mod meta;
pub mod minimax;
pub mod mistral;
pub mod openai;
pub mod qwen;
mod resolve;
pub mod subq;
pub mod tts;
mod vendor;
pub mod xai;
pub mod zhipu;

pub use facts::{Capabilities, EffortLevels, Fact, FactSource, Modalities, Modality};
pub use image::{ImageAction, is_image_only_model, normalize_supported_image_model};
pub use ingress::{canonical_model, canonicalize_ingress_model, supports_openai_max_effort};
pub use resolve::{EffortFit, Evidence, ModelQuery, NativeRules, ResolvedModel};
pub use vendor::{
    ModelVendorError, infer_model_vendor, is_native_model_provider, normalize_model_vendor,
};
