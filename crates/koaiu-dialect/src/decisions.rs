//! Validate and translate structured questions and answers.
//!
//! Use [parse_request] to reject invalid payloads and duplicate keys before
//! choosing a target. Encoding validates the selected wire limits. Native
//! System One preserves raw state and question values and normalizes image
//! carriers. OpenAI Decisions and cross-format projections use ordered
//! [serde_json::Value] objects. The default number representation preserves
//! 64-bit integers. Large or fractional numbers can round when projected.
//! Use the native System One path for arbitrary-precision state.
//!
//! ```
//! use bytes::Bytes;
//! use koaiu_dialect::decisions::{
//!     DecisionDialect, DecisionErrorShape, DecisionUpstreamWire,
//!     DecisionWireCapabilities, parse_request,
//! };
//!
//! let request = parse_request(DecisionDialect::SystemOne, br#"{
//!     "model":"demo", "state":"sky", "questions":{"blue":{"type":"noul"}}
//! }"#).unwrap();
//! let target = DecisionWireCapabilities {
//!     wire_format: DecisionUpstreamWire::OpenAiDecisions,
//!     supports_images: false, supports_image_urls: false, supports_box_questions: false,
//!     max_images: 0, max_questions: 8, max_choice_options: 4,
//!     error_shape: DecisionErrorShape::OpenAi,
//! };
//! let (_, reply) = request.encode_for_upstream("example", target).unwrap();
//! let bytes = Bytes::from_static(br#"{
//!     "model":"example",
//!     "answers":[{"type":"predicate","name":"blue","probability":0.8}],
//!     "usage":{"input_tokens":3,"output_tokens":0,"total_tokens":3}
//! }"#);
//! let answer = reply.inspect(200, &bytes, "demo");
//! assert!(answer.valid_answers && answer.response_body.is_some());
//! assert_eq!(answer.usage.unwrap().total(), 3);
//! ```

use std::{
    collections::{BTreeMap, HashSet},
    fmt,
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use bytes::Bytes;
use koaiu_protocol::{InputTokens, TokenUsage};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, MapAccess, SeqAccess, Visitor},
};
use serde_json::{Map, Value, json, value::RawValue};
use thiserror::Error;

/// Maximum decoded byte size of a single inline decision image (4 MiB).
pub const MAX_DECISION_IMAGE_DECODED_BYTES: usize = 4 * 1024 * 1024;

/// Maximum total decoded byte size across all inline images in one decision request (8 MiB).
pub const MAX_DECISION_IMAGES_TOTAL_DECODED_BYTES: usize = 8 * 1024 * 1024;

/// Maximum serialized request payload accepted for decision endpoints (13 MiB).
pub const MAX_DECISION_REQUEST_BYTES: usize = 13 * 1024 * 1024;

/// Default non-empty instructions supplied when translating omitted/blank System One
/// instructions onto the OpenAI Decisions API (which rejects empty `instructions`).
const DEFAULT_OPENAI_INSTRUCTIONS: &str =
    "Answer this question using the supplied input and criteria.";

/// Wire dialect spoken by a Decision API client or upstream endpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DecisionDialect {
    /// OpenAI Decisions API (`POST /v1/decisions`).
    OpenAiDecisions,
    /// System One Decisions API (`POST /v1/systemone`, TypeSafe / SubQ / Ark).
    SystemOne,
}

impl DecisionDialect {
    #[must_use]
    pub fn from_path(path: &str) -> Option<Self> {
        match path {
            "/v1/decisions" => Some(Self::OpenAiDecisions),
            "/v1/systemone" => Some(Self::SystemOne),
            _ => None,
        }
    }
}

/// Concrete upstream wire protocol spoken by one Decision provider target.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DecisionUpstreamWire {
    /// OpenAI Decisions API (`POST /v1/decisions` or Azure `/openai/v1/decisions`).
    OpenAiDecisions,
    /// Native System One API (`POST /v1/systemone`: TypeSafe, SubQ, Volcengine Ark).
    SystemOne,
    /// Google Gemini Developer API Decisions (`POST /v1beta/decisions`, `gemini-decision-1`).
    GoogleDecisions,
    /// Cloudflare Workers AI Decisions (`@cf/cloudflare/clef*` or `typesafe/jev` inside `{"result": ...}`).
    CloudflareWorkersAi { is_clef: bool },
}

/// Wire shape of upstream pre-execution 400/422 validation rejections.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DecisionErrorShape {
    /// OpenAI error envelope `{"error": {"type": "invalid_request_error", ...}}`.
    OpenAi,
    /// FastAPI array envelope `{"detail": [{"loc": [...], "type": "...", "msg": "..."}]}`.
    FastApiArray,
    /// Structured object envelope `{"detail": {"error_type": "...", "message": "..."}}`.
    DetailObject,
    /// Google API error envelope `{"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "..."}}`.
    Google,
    /// Cloudflare Workers AI envelope `{"success": false, "errors": [{"code": ..., "message": "..."}]}`.
    Cloudflare,
}

/// Capability profile of one concrete Decision upstream target.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DecisionWireCapabilities {
    pub wire_format: DecisionUpstreamWire,
    pub supports_images: bool,
    pub supports_image_urls: bool,
    pub supports_box_questions: bool,
    pub max_images: usize,
    pub max_questions: usize,
    pub max_choice_options: usize,
    pub error_shape: DecisionErrorShape,
}

/// A request failed before transmission. Correct invalid input or choose
/// a target that supports the feature. Encoding indicates a serialization
/// failure. Diagnostics omit all supplied values.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub enum DecisionError {
    #[error("{0}")]
    InvalidRequest(&'static str),
    #[error("{0}")]
    UnsupportedTargetFeature(&'static str),
    #[error("failed to encode decision request")]
    Encoding,
}

/// Sizes and constraints determined once while validating both wire formats.
#[derive(Clone, Copy)]
struct DecisionShape {
    non_image_bytes: u64,
    image_count: u64,
    question_count: usize,
    largest_choice: usize,
    has_remote_images: bool,
    has_box_questions: bool,
}

/// A validated request that can be encoded independently for each target.
/// Retains input data and may contain images. Reuse by reference.
pub struct ParsedDecisionRequest {
    dialect: DecisionDialect,
    model: String,
    shape: DecisionShape,
    payload: ParsedDecisionPayload,
}

enum ParsedDecisionPayload {
    SystemOne(SystemOneWire),
    OpenAi(OpenAiDecisionsWire),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SystemOneInput {
    model: String,
    state: Box<RawValue>,
    images: Option<Vec<SystemOneImageWire>>,
    questions: Box<RawValue>,
}

// Data URLs are validated and split during parsing. Retain the original
// state and questions so native encoding never rounds their numbers.
#[derive(Serialize)]
struct SystemOneWire {
    state: Box<RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    images: Option<Vec<SystemOneImageObject>>,
    questions: Box<RawValue>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SystemOneImageObject {
    #[serde(rename = "mediaType")]
    media_type: String,
    base64: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SystemOneImageWire {
    Object(SystemOneImageObject),
    DataUrl(String),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SystemOneQuestionWire {
    r#type: String,
    instructions: Option<Box<RawValue>>,
    criteria: Option<Box<RawValue>>,
}

#[derive(Clone, Debug)]
struct OpenAiDecisionsWire {
    raw_object: Map<String, Value>,
    questions: Vec<OpenAiQuestionPlan>,
    extracted_images: Vec<NormalizedDecisionImage>,
    has_unsupported_top_level_fields: bool,
    has_non_message_input_items: bool,
    has_instruction_images: bool,
}

#[derive(Clone, Debug)]
enum NormalizedDecisionImage {
    Base64 { media_type: String, base64: String },
    RemoteUrl(String),
}

#[derive(Clone, Debug)]
struct OpenAiQuestionPlan {
    /// Caller-supplied question name, or `None` when omitted / `null`.
    name: Option<String>,
    /// Non-empty unique key used when translating into System One `questions` maps.
    systemone_key: String,
    kind: QuestionKind,
    instructions: Option<Value>,
    predicate_criteria: Option<Value>,
    /// `(systemone_key, original_json_value, optional_description)` preserving request order.
    choices: Vec<(String, Value, Option<Value>)>,
    levels: Vec<(String, Option<Value>)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum QuestionKind {
    Boolean,
    Choice,
    Score,
    Box,
}

/// Single-use response inspector bound to one encoded request. Its
/// question order, client dialect and target capabilities cannot be replaced.
/// Encode the original request again for a new attempt.
///
/// ```compile_fail,E0382
/// use bytes::Bytes;
/// use koaiu_dialect::decisions::DecisionReply;
///
/// fn inspect_twice(reply: DecisionReply, body: &Bytes) {
///     let _ = reply.inspect(200, body, "demo");
///     let _ = reply.inspect(200, body, "demo");
/// }
/// ```
#[must_use]
pub struct DecisionReply {
    dialect: DecisionDialect,
    caps: DecisionWireCapabilities,
    context: DecisionReturnContext,
}

struct DecisionReturnContext {
    ordered_questions: Vec<QuestionExpectation>,
}

#[derive(Clone, Debug)]
struct QuestionExpectation {
    client_name: Option<String>,
    systemone_key: String,
    kind: QuestionKind,
    /// `(systemone_key, original_json_value)` in request order.
    choice_values: Vec<(String, Value)>,
    /// Ordered score labels (0-based index -> label) for OpenAI array probability encoding.
    score_labels: Vec<String>,
    score_legend: BTreeMap<String, Value>,
}

/// Result of inspecting an upstream response. Validate the HTTP status
/// separately. Answer validity and usage evidence are independent.
#[derive(Clone)]
pub struct DecisionResponseInspection {
    /// Complete usage evidence when present and valid.
    pub usage: Option<TokenUsage>,
    /// Whether the upstream returned a proven pre-execution validation rejection (400/422, no usage/answers).
    pub validation_rejection: bool,
    /// Untrusted provider text for the client, bounded to 512 characters.
    /// Keep this value out of diagnostics and logs.
    pub rejection_message: Option<String>,
    /// Whether every expected answer matched its question type and probability invariants.
    pub valid_answers: bool,
    /// Encoded body when translation was possible. Valid answers can lack
    /// usage required for the destination format, leaving this field empty.
    pub response_body: Option<Bytes>,
}

/// Returns `true` when a JSON Decision request body carries images in either
/// System One (`images` array) or OpenAI Decisions (`input` image parts) wire shape.
///
/// Inspects only protocol image carriers and skips arbitrary user JSON evidence
/// (`state`, `questions`, and `input_json.data`) so domain fields never trigger
/// false modality requirements.
#[must_use]
pub fn request_has_images(body: &Value) -> bool {
    if body
        .get("images")
        .and_then(Value::as_array)
        .is_some_and(|images| !images.is_empty())
    {
        return true;
    }
    if body.get("input").is_some_and(openai_input_has_images) {
        return true;
    }
    body.get("questions")
        .and_then(Value::as_array)
        .is_some_and(|questions| {
            questions.iter().any(|question| {
                question
                    .get("instructions")
                    .or_else(|| question.get("prompt"))
                    .is_some_and(openai_input_has_images)
            })
        })
}

fn openai_input_has_images(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            if let Some(kind) = map.get("type").and_then(Value::as_str) {
                if kind == "input_json" {
                    return false;
                }
                if matches!(kind, "input_image" | "image_url") {
                    return true;
                }
            }
            ["content", "output"].into_iter().any(|field| {
                map.get(field).is_some_and(|nested| {
                    matches!(nested, Value::Object(_) | Value::Array(_))
                        && openai_input_has_images(nested)
                })
            })
        }
        Value::Array(items) => items.iter().any(openai_input_has_images),
        _ => false,
    }
}

/// Parses and validates a Decision request in either OpenAI Decisions or System One wire format.
pub fn parse_request(
    dialect: DecisionDialect,
    body: &[u8],
) -> Result<ParsedDecisionRequest, DecisionError> {
    if body.len() > MAX_DECISION_REQUEST_BYTES {
        return Err(DecisionError::InvalidRequest(
            "decision request exceeds maximum size of 13 MiB",
        ));
    }
    unique_json(body).map_err(|_| {
        DecisionError::InvalidRequest("request must be valid JSON without duplicate object keys")
    })?;
    match dialect {
        DecisionDialect::SystemOne => parse_systemone(body),
        DecisionDialect::OpenAiDecisions => parse_openai_decisions(body),
    }
}

impl ParsedDecisionRequest {
    #[must_use]
    pub fn dialect(&self) -> DecisionDialect {
        self.dialect
    }

    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Number of original request bytes outside image payloads and image URLs.
    #[must_use]
    pub fn non_image_bytes(&self) -> u64 {
        self.shape.non_image_bytes
    }

    /// Questions in the parsed request, including spatial questions.
    #[must_use]
    pub fn question_count(&self) -> usize {
        self.shape.question_count
    }

    /// Images in the input and question instructions.
    #[must_use]
    pub fn image_count(&self) -> u64 {
        self.shape.image_count
    }

    /// True if at least one image is a remote URL with unknown payload size.
    #[must_use]
    pub fn has_remote_images(&self) -> bool {
        self.shape.has_remote_images
    }

    /// Encodes this request for a selected upstream target, validating capability
    /// limits and translating across dialects/provider wire formats when needed.
    pub fn encode_for_upstream(
        &self,
        target_model: &str,
        caps: DecisionWireCapabilities,
    ) -> Result<(Bytes, DecisionReply), DecisionError> {
        self.validate_against_target(caps)?;
        let (body, context) = match (&self.payload, caps.wire_format) {
            (ParsedDecisionPayload::SystemOne(wire), DecisionUpstreamWire::SystemOne) => {
                #[derive(Serialize)]
                struct Envelope<'a> {
                    model: &'a str,
                    #[serde(flatten)]
                    request: &'a SystemOneWire,
                }
                let context = build_systemone_return_context(wire)?;
                let encoded = serde_json::to_vec(&Envelope {
                    model: target_model,
                    request: wire,
                })
                .map(Bytes::from)
                .map_err(|_| DecisionError::Encoding)?;
                Ok((encoded, context))
            }
            (ParsedDecisionPayload::OpenAi(wire), DecisionUpstreamWire::OpenAiDecisions) => {
                use serde::Serializer as _;
                // Replace the selector in place in iteration order. The validated
                // input always has a model and can be reused for another target.
                let model = Value::String(target_model.to_owned());
                let fields = wire
                    .raw_object
                    .iter()
                    .map(|(key, value)| (key, if key == "model" { &model } else { value }));
                let mut encoded = Vec::new();
                serde_json::Serializer::new(&mut encoded)
                    .collect_map(fields)
                    .map_err(|_| DecisionError::Encoding)?;
                Ok((
                    Bytes::from(encoded),
                    build_openai_return_context(&wire.questions),
                ))
            }
            (ParsedDecisionPayload::SystemOne(wire), DecisionUpstreamWire::OpenAiDecisions) => {
                translate_systemone_to_openai(wire, target_model)
            }
            (ParsedDecisionPayload::OpenAi(wire), DecisionUpstreamWire::SystemOne) => {
                let (state, images, questions, ctx) = build_systemone_from_openai(wire, caps)?;
                encode_native_systemone(target_model, state, images, questions, ctx)
            }
            (ParsedDecisionPayload::SystemOne(wire), DecisionUpstreamWire::GoogleDecisions) => {
                let (state, images, questions, ctx) = build_systemone_from_systemone(wire)?;
                encode_google_decisions(target_model, state, images, questions, ctx)
            }
            (ParsedDecisionPayload::OpenAi(wire), DecisionUpstreamWire::GoogleDecisions) => {
                let (state, images, questions, ctx) = build_systemone_from_openai(wire, caps)?;
                encode_google_decisions(target_model, state, images, questions, ctx)
            }
            (
                ParsedDecisionPayload::SystemOne(wire),
                DecisionUpstreamWire::CloudflareWorkersAi { is_clef },
            ) => {
                let (state, images, questions, ctx) = build_systemone_from_systemone(wire)?;
                encode_cloudflare_decisions(target_model, is_clef, state, images, questions, ctx)
            }
            (
                ParsedDecisionPayload::OpenAi(wire),
                DecisionUpstreamWire::CloudflareWorkersAi { is_clef },
            ) => {
                let (state, images, questions, ctx) = build_systemone_from_openai(wire, caps)?;
                encode_cloudflare_decisions(target_model, is_clef, state, images, questions, ctx)
            }
        }?;
        Ok((
            body,
            DecisionReply {
                dialect: self.dialect,
                caps,
                context,
            },
        ))
    }

    fn validate_against_target(&self, caps: DecisionWireCapabilities) -> Result<(), DecisionError> {
        if self.shape.has_box_questions && !caps.supports_box_questions {
            return Err(DecisionError::UnsupportedTargetFeature(
                "box questions require a native System One target that supports spatial grounding",
            ));
        }
        if self.image_count() != 0 && !caps.supports_images {
            return Err(DecisionError::UnsupportedTargetFeature(
                "selected decision target does not support image inputs",
            ));
        }
        if self.has_remote_images() && !caps.supports_image_urls {
            return Err(DecisionError::UnsupportedTargetFeature(
                "selected decision target requires inline base64 PNG, JPEG, or WebP images and does not accept remote image URLs",
            ));
        }
        if self.image_count() > caps.max_images as u64 {
            return Err(DecisionError::UnsupportedTargetFeature(
                "request exceeds the selected decision target's maximum image count",
            ));
        }
        if let ParsedDecisionPayload::OpenAi(wire) = &self.payload
            && caps.wire_format != DecisionUpstreamWire::OpenAiDecisions
        {
            if wire.has_unsupported_top_level_fields {
                return Err(DecisionError::UnsupportedTargetFeature(
                    "request contains OpenAI-only top-level fields that the selected decision target cannot represent",
                ));
            }
            if wire.has_non_message_input_items {
                return Err(DecisionError::UnsupportedTargetFeature(
                    "request contains non-message input items that the selected decision target cannot represent",
                ));
            }
            if wire.has_instruction_images {
                return Err(DecisionError::UnsupportedTargetFeature(
                    "images inside question instructions are only supported on native OpenAI Decisions targets",
                ));
            }
        }
        if self.shape.question_count > caps.max_questions {
            return Err(DecisionError::UnsupportedTargetFeature(
                "request exceeds the selected decision target's maximum question count",
            ));
        }
        if self.shape.largest_choice > caps.max_choice_options {
            return Err(DecisionError::UnsupportedTargetFeature(
                "choice question exceeds the selected decision target's option limit",
            ));
        }
        Ok(())
    }
}

impl DecisionReply {
    /// Consume the reply once to check the HTTP status, usage and ordered
    /// answers. The client sees the provided logical model name. The original
    /// buffer is shared if no response rewrite is needed.
    /// Treat the returned body and any provider message as sensitive.
    #[must_use]
    pub fn inspect(
        self,
        upstream_status: u16,
        upstream_body: &Bytes,
        logical_model: &str,
    ) -> DecisionResponseInspection {
        let upstream_caps = self.caps;
        let return_ctx = &self.context;
        let outer_envelope = unique_json(upstream_body).ok().and_then(|()| {
            serde_json::from_slice::<BTreeMap<String, Box<RawValue>>>(upstream_body).ok()
        });

        let (validation_rejection, rejection_message) = outer_envelope
            .as_ref()
            .filter(|_| matches!(upstream_status, 400 | 422))
            .map_or((false, None), |obj| {
                detect_validation_rejection(obj, upstream_caps.error_shape)
            });

        let inner_envelope = match (outer_envelope, upstream_caps.wire_format) {
            (Some(outer), DecisionUpstreamWire::CloudflareWorkersAi { .. }) => {
                let is_failed = outer
                    .get("success")
                    .and_then(|raw| serde_json::from_str::<bool>(raw.get()).ok())
                    == Some(false);
                if is_failed {
                    None
                } else {
                    outer.get("result").and_then(|raw| {
                        serde_json::from_str::<BTreeMap<String, Box<RawValue>>>(raw.get()).ok()
                    })
                }
            }
            (Some(outer), _) => Some(outer),
            (None, _) => None,
        };

        let allow_implicit_zero_output =
            upstream_caps.wire_format == DecisionUpstreamWire::GoogleDecisions;
        let usage = inner_envelope
            .as_ref()
            .and_then(|object| object.get("usage"))
            .and_then(|raw| extract_usage(raw, allow_implicit_zero_output));

        if upstream_caps.wire_format == DecisionUpstreamWire::GoogleDecisions
            && upstream_status < 300
            && let Some(object) = inner_envelope.as_ref()
            && let Some(block_message) = detect_google_prompt_block(object)
            && usage.is_none_or(|u| u.total() == 0)
        {
            return DecisionResponseInspection {
                usage: None,
                validation_rejection: true,
                rejection_message: Some(block_message),
                valid_answers: false,
                response_body: None,
            };
        }

        let Some(object) = inner_envelope.as_ref() else {
            return DecisionResponseInspection {
                usage,
                validation_rejection,
                rejection_message,
                valid_answers: false,
                response_body: None,
            };
        };

        let validated = match upstream_caps.wire_format {
            DecisionUpstreamWire::OpenAiDecisions => validate_openai_answers(object, return_ctx),
            DecisionUpstreamWire::SystemOne => validate_systemone_answers(object, return_ctx, true),
            DecisionUpstreamWire::GoogleDecisions
            | DecisionUpstreamWire::CloudflareWorkersAi { .. } => {
                validate_systemone_answers(object, return_ctx, false)
            }
        };
        let Some(normalized_answers) = validated else {
            return DecisionResponseInspection {
                usage,
                validation_rejection,
                rejection_message,
                valid_answers: false,
                response_body: None,
            };
        };

        let can_passthrough = matches!(
            (self.dialect, upstream_caps.wire_format),
            (
                DecisionDialect::OpenAiDecisions,
                DecisionUpstreamWire::OpenAiDecisions
            ) | (DecisionDialect::SystemOne, DecisionUpstreamWire::SystemOne)
        );

        let response_body = if can_passthrough {
            rewrite_response_model_if_needed(upstream_body, object, logical_model)
        } else {
            let Some(usage_data) = usage.as_ref() else {
                return DecisionResponseInspection {
                    usage,
                    validation_rejection,
                    rejection_message,
                    valid_answers: true,
                    response_body: None,
                };
            };
            match self.dialect {
                DecisionDialect::OpenAiDecisions => encode_openai_response(
                    logical_model,
                    &normalized_answers,
                    return_ctx,
                    usage_data,
                ),
                DecisionDialect::SystemOne => {
                    encode_systemone_response(logical_model, &normalized_answers, usage_data)
                }
            }
        };

        DecisionResponseInspection {
            usage,
            validation_rejection,
            rejection_message,
            valid_answers: true,
            response_body,
        }
    }
}

/// Validates and parses a System One (`POST /v1/systemone`) request body.
fn parse_systemone(body: &[u8]) -> Result<ParsedDecisionRequest, DecisionError> {
    let wire: SystemOneInput = serde_json::from_slice(body).map_err(|_| {
        DecisionError::InvalidRequest(
            "request requires only model, state, questions, and optional images",
        )
    })?;
    validate_model_name(&wire.model)?;
    if !description_kind(&wire.state, false) {
        return Err(DecisionError::InvalidRequest(
            "state must be a string, object, or array",
        ));
    }

    let mut image_payload_bytes = 0_u64;
    let images = if let Some(images) = wire.images {
        if images.len() > 16 {
            return Err(DecisionError::InvalidRequest(
                "images may contain at most 16 entries",
            ));
        }
        let mut total_decoded = 0_usize;
        let mut validated = Vec::with_capacity(images.len());
        for image in images {
            let (decoded_len, payload_bytes, object) = match image {
                SystemOneImageWire::Object(obj) => (
                    validate_inline_image(&obj.media_type, &obj.base64)?,
                    obj.base64.len() as u64,
                    obj,
                ),
                SystemOneImageWire::DataUrl(url) => {
                    let (media_type, base64, decoded) = parse_data_url_image(&url)?;
                    (
                        decoded,
                        url.len() as u64,
                        SystemOneImageObject { media_type, base64 },
                    )
                }
            };
            validated.push(object);
            total_decoded = total_decoded
                .checked_add(decoded_len)
                .ok_or(DecisionError::InvalidRequest("total image size overflow"))?;
            if total_decoded > MAX_DECISION_IMAGES_TOTAL_DECODED_BYTES {
                return Err(DecisionError::InvalidRequest(
                    "total decoded image size must not exceed 8 MiB",
                ));
            }
            image_payload_bytes = image_payload_bytes.saturating_add(payload_bytes);
        }
        Some(validated)
    } else {
        None
    };
    let image_count = images.as_ref().map_or(0, |v| v.len() as u64);

    let questions: BTreeMap<String, Box<RawValue>> = serde_json::from_str(wire.questions.get())
        .map_err(|_| DecisionError::InvalidRequest("questions must be a non-empty object"))?;
    if questions.is_empty() || questions.len() > 256 {
        return Err(DecisionError::InvalidRequest(
            "questions must contain between 1 and 256 entries",
        ));
    }
    let mut has_box_questions = false;
    let mut largest_choice = 0;
    for (name, raw) in &questions {
        if name.is_empty() || name.len() > 100 || name.chars().any(char::is_control) {
            return Err(DecisionError::InvalidRequest(
                "question names must be 1 to 100 non-control characters",
            ));
        }
        let (kind, width) = validate_systemone_question(raw)?;
        largest_choice = largest_choice.max(width);
        if kind == QuestionKind::Box {
            has_box_questions = true;
        }
    }

    let text_bytes = (body.len() as u64).saturating_sub(image_payload_bytes);
    Ok(ParsedDecisionRequest {
        dialect: DecisionDialect::SystemOne,
        model: wire.model,
        shape: DecisionShape {
            non_image_bytes: text_bytes,
            question_count: questions.len(),
            largest_choice,
            image_count,
            has_remote_images: false,
            has_box_questions,
        },
        payload: ParsedDecisionPayload::SystemOne(SystemOneWire {
            state: wire.state,
            images,
            questions: wire.questions,
        }),
    })
}

fn validate_systemone_question(raw: &RawValue) -> Result<(QuestionKind, usize), DecisionError> {
    let question: SystemOneQuestionWire = serde_json::from_str(raw.get()).map_err(|_| {
        DecisionError::InvalidRequest(
            "each question requires type and supports only instructions and criteria",
        )
    })?;
    if question
        .instructions
        .as_deref()
        .is_some_and(|value| !description_kind(value, true))
    {
        return Err(DecisionError::InvalidRequest(
            "instructions must be null, a string, object, or array",
        ));
    }
    match question.r#type.as_str() {
        "noul" => {
            if let Some(raw) = question.criteria
                && raw.get() != "null"
            {
                let criteria: BTreeMap<String, Box<RawValue>> = serde_json::from_str(raw.get())
                    .map_err(|_| {
                        DecisionError::InvalidRequest("noul criteria must be null or an object")
                    })?;
                if criteria.iter().any(|(key, value)| {
                    !matches!(key.as_str(), "true" | "false") || !description_kind(value, true)
                }) {
                    return Err(DecisionError::InvalidRequest(
                        "noul criteria supports only nullable true and false descriptions",
                    ));
                }
            }
            Ok((QuestionKind::Boolean, 0))
        }
        "choice" => {
            let criteria: BTreeMap<String, Box<RawValue>> = question
                .criteria
                .as_ref()
                .and_then(|raw| serde_json::from_str(raw.get()).ok())
                .ok_or(DecisionError::InvalidRequest(
                    "choice criteria must be an object",
                ))?;
            if criteria.is_empty()
                || criteria
                    .values()
                    .any(|value| !description_kind(value, true))
            {
                return Err(DecisionError::InvalidRequest(
                    "choice criteria must be a non-empty object of nullable string, object, or array descriptions",
                ));
            }
            Ok((QuestionKind::Choice, criteria.len()))
        }
        "score" => {
            let criteria: Vec<Box<RawValue>> = question
                .criteria
                .as_ref()
                .and_then(|raw| serde_json::from_str(raw.get()).ok())
                .ok_or(DecisionError::InvalidRequest(
                    "score criteria must be a non-empty array",
                ))?;
            if criteria.is_empty()
                || criteria.len() > 10
                || criteria.iter().any(|value| !description_kind(value, false))
            {
                return Err(DecisionError::InvalidRequest(
                    "score criteria needs 1 to 10 non-null string, object, or array levels",
                ));
            }
            Ok((QuestionKind::Score, 0))
        }
        "box" => {
            if question
                .criteria
                .as_deref()
                .is_some_and(|value| !description_kind(value, true))
            {
                return Err(DecisionError::InvalidRequest(
                    "box criteria must be null, a string, object, or array",
                ));
            }
            Ok((QuestionKind::Box, 0))
        }
        _ => Err(DecisionError::InvalidRequest(
            "question type must be noul, choice, score, or box",
        )),
    }
}

/// Validates and parses an OpenAI Decisions (`POST /v1/decisions`) request body.
fn parse_openai_decisions(body: &[u8]) -> Result<ParsedDecisionRequest, DecisionError> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|_| DecisionError::InvalidRequest("request body must be valid JSON"))?;
    let Value::Object(object) = value else {
        return Err(DecisionError::InvalidRequest(
            "request body must be a JSON object",
        ));
    };

    let model = object
        .get("model")
        .and_then(Value::as_str)
        .ok_or(DecisionError::InvalidRequest(
            "model must be a non-empty string",
        ))?
        .to_owned();
    validate_model_name(&model)?;

    if object
        .get("stream")
        .is_some_and(|value| !value.is_null() && value.as_bool() != Some(false))
    {
        return Err(DecisionError::InvalidRequest(
            "stream is not supported on decisions endpoints",
        ));
    }

    if object
        .get("service_tier")
        .is_some_and(|value| !value.is_null() && value.as_str() != Some("default"))
    {
        return Err(DecisionError::InvalidRequest(
            "service_tier other than 'default' is not supported on decisions endpoints",
        ));
    }

    if ["previous_response_id", "conversation", "session_id"]
        .into_iter()
        .any(|field| object.get(field).is_some_and(|value| !value.is_null()))
    {
        return Err(DecisionError::InvalidRequest(
            "stateful conversation and session references are not supported on decisions endpoints",
        ));
    }

    if let Some(safety) = object.get("safety_identifier")
        && !safety.is_null()
        && !safety.as_str().is_some_and(|value| value.len() <= 128)
    {
        return Err(DecisionError::InvalidRequest(
            "safety_identifier must be a string of at most 128 characters",
        ));
    }

    let has_unsupported_top_level_fields = object.keys().any(|key| {
        !matches!(
            key.as_str(),
            "model"
                | "input"
                | "questions"
                | "stream"
                | "prompt_cache_key"
                | "prompt_cache_options"
                | "safety_identifier"
        )
    });

    let input = object
        .get("input")
        .ok_or(DecisionError::InvalidRequest("input is required"))?;
    let mut extracted_images = Vec::new();
    let mut image_payload_bytes = 0_u64;
    let mut total_decoded_image_bytes = 0_usize;
    let mut has_non_message_input_items = false;
    inspect_openai_input(
        input,
        &mut extracted_images,
        &mut image_payload_bytes,
        &mut total_decoded_image_bytes,
        &mut has_non_message_input_items,
    )?;

    let raw_questions =
        object
            .get("questions")
            .and_then(Value::as_array)
            .ok_or(DecisionError::InvalidRequest(
                "questions must be a non-empty array",
            ))?;
    if raw_questions.is_empty() || raw_questions.len() > 400 {
        return Err(DecisionError::InvalidRequest(
            "questions must contain between 1 and 400 entries",
        ));
    }

    let mut seen_names = HashSet::with_capacity(raw_questions.len());
    let mut parsed_questions = Vec::with_capacity(raw_questions.len());
    let mut largest_choice = 0;
    let mut instruction_images = Vec::new();
    for item in raw_questions {
        let plan = parse_openai_question(item)?;
        if let Some(name) = &plan.name
            && !seen_names.insert(name.clone())
        {
            return Err(DecisionError::InvalidRequest(
                "question names must be unique",
            ));
        }
        if let Some(instructions) = &plan.instructions {
            let mut unused_non_message = false;
            inspect_openai_input(
                instructions,
                &mut instruction_images,
                &mut image_payload_bytes,
                &mut total_decoded_image_bytes,
                &mut unused_non_message,
            )?;
        }
        if plan.kind == QuestionKind::Choice {
            largest_choice = largest_choice.max(plan.choices.len());
        }
        parsed_questions.push(plan);
    }

    // Assign collision-free System One keys to anonymous questions while preserving
    // original `name: None` for OpenAI response encoding.
    let mut synth_index = 0_usize;
    for plan in &mut parsed_questions {
        if let Some(name) = &plan.name {
            plan.systemone_key = name.clone();
        } else {
            loop {
                let candidate = format!("question_{synth_index}");
                synth_index += 1;
                if seen_names.insert(candidate.clone()) {
                    plan.systemone_key = candidate;
                    break;
                }
            }
        }
    }

    let has_instruction_images = !instruction_images.is_empty();
    let image_count = (extracted_images.len() + instruction_images.len()) as u64;
    let has_remote_images = extracted_images
        .iter()
        .chain(instruction_images.iter())
        .any(|img| matches!(img, NormalizedDecisionImage::RemoteUrl(_)));
    let text_bytes = (body.len() as u64).saturating_sub(image_payload_bytes);

    Ok(ParsedDecisionRequest {
        dialect: DecisionDialect::OpenAiDecisions,
        model,
        shape: DecisionShape {
            non_image_bytes: text_bytes,
            question_count: parsed_questions.len(),
            largest_choice,
            image_count,
            has_remote_images,
            has_box_questions: false,
        },
        payload: ParsedDecisionPayload::OpenAi(OpenAiDecisionsWire {
            raw_object: object,
            questions: parsed_questions,
            extracted_images,
            has_unsupported_top_level_fields,
            has_non_message_input_items,
            has_instruction_images,
        }),
    })
}

fn inspect_openai_input(
    input: &Value,
    images: &mut Vec<NormalizedDecisionImage>,
    image_payload_bytes: &mut u64,
    total_decoded_bytes: &mut usize,
    has_non_message_items: &mut bool,
) -> Result<(), DecisionError> {
    match input {
        Value::String(_) => Ok(()),
        Value::Object(map) => inspect_openai_input_object(
            map,
            images,
            image_payload_bytes,
            total_decoded_bytes,
            has_non_message_items,
        ),
        Value::Array(items) => {
            if items.is_empty() {
                return Err(DecisionError::InvalidRequest(
                    "input array must not be empty",
                ));
            }
            for item in items {
                inspect_openai_input_item(
                    item,
                    images,
                    image_payload_bytes,
                    total_decoded_bytes,
                    has_non_message_items,
                )?;
            }
            Ok(())
        }
        _ => Err(DecisionError::InvalidRequest(
            "input must be a string, object, or non-empty array",
        )),
    }
}

fn inspect_openai_input_item(
    item: &Value,
    images: &mut Vec<NormalizedDecisionImage>,
    image_payload_bytes: &mut u64,
    total_decoded_bytes: &mut usize,
    has_non_message_items: &mut bool,
) -> Result<(), DecisionError> {
    match item {
        Value::Object(map) => inspect_openai_input_object(
            map,
            images,
            image_payload_bytes,
            total_decoded_bytes,
            has_non_message_items,
        ),
        Value::Array(parts) => {
            for part in parts {
                inspect_openai_input_item(
                    part,
                    images,
                    image_payload_bytes,
                    total_decoded_bytes,
                    has_non_message_items,
                )?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn inspect_openai_input_object(
    map: &Map<String, Value>,
    images: &mut Vec<NormalizedDecisionImage>,
    image_payload_bytes: &mut u64,
    total_decoded_bytes: &mut usize,
    has_non_message_items: &mut bool,
) -> Result<(), DecisionError> {
    if let Some(raw_type) = map.get("type") {
        let Some(kind) = raw_type.as_str() else {
            *has_non_message_items = true;
            return Ok(());
        };
        if kind == "input_json" {
            return Ok(());
        }
        if matches!(kind, "item_reference" | "input_file" | "file") {
            return Err(DecisionError::InvalidRequest(
                "external item and file references are not supported on decisions endpoints",
            ));
        }
        if !matches!(
            kind,
            "message"
                | "input_text"
                | "output_text"
                | "text"
                | "input_image"
                | "image_url"
                | "refusal"
        ) {
            *has_non_message_items = true;
        }
    }
    if let Some((image, url_bytes, decoded_bytes)) = try_extract_openai_image_part(map)? {
        if decoded_bytes > 0 {
            *total_decoded_bytes = total_decoded_bytes
                .checked_add(decoded_bytes)
                .ok_or(DecisionError::InvalidRequest("total image size overflow"))?;
            if *total_decoded_bytes > MAX_DECISION_IMAGES_TOTAL_DECODED_BYTES {
                return Err(DecisionError::InvalidRequest(
                    "total decoded image size must not exceed 8 MiB",
                ));
            }
        }
        *image_payload_bytes = image_payload_bytes.saturating_add(url_bytes);
        images.push(image);
        return Ok(());
    }
    for field in ["content", "output"] {
        if let Some(nested) = map.get(field)
            && matches!(nested, Value::Object(_) | Value::Array(_))
        {
            inspect_openai_input_item(
                nested,
                images,
                image_payload_bytes,
                total_decoded_bytes,
                has_non_message_items,
            )?;
        }
    }
    Ok(())
}

fn try_extract_openai_image_part(
    map: &Map<String, Value>,
) -> Result<Option<(NormalizedDecisionImage, u64, usize)>, DecisionError> {
    let Some(part_type) = map.get("type").and_then(Value::as_str) else {
        return Ok(None);
    };
    if !matches!(part_type, "input_image" | "image_url") {
        return Ok(None);
    }
    if map.get("file_id").is_some_and(|value| !value.is_null()) {
        return Err(DecisionError::InvalidRequest(
            "file_id image references are not supported on decisions endpoints",
        ));
    }
    let url = match map.get("image_url") {
        Some(Value::String(url)) => url.as_str(),
        Some(Value::Object(obj)) => {
            obj.get("url")
                .and_then(Value::as_str)
                .ok_or(DecisionError::InvalidRequest(
                    "image_url object must contain a string url",
                ))?
        }
        _ => {
            return Err(DecisionError::InvalidRequest(
                "image input part requires an image_url string or object",
            ));
        }
    };
    let url_bytes = url.len() as u64;
    if url.starts_with("data:") {
        let (media_type, base64, decoded_len) = parse_data_url_image(url)?;
        Ok(Some((
            NormalizedDecisionImage::Base64 { media_type, base64 },
            url_bytes,
            decoded_len,
        )))
    } else if url.starts_with("https://") || url.starts_with("http://") {
        Ok(Some((
            NormalizedDecisionImage::RemoteUrl(url.to_owned()),
            url_bytes,
            0,
        )))
    } else {
        Err(DecisionError::InvalidRequest(
            "image_url must be a base64 data: URL or an http(s) URL",
        ))
    }
}

fn parse_data_url_image(url: &str) -> Result<(String, String, usize), DecisionError> {
    let rest = url
        .strip_prefix("data:")
        .ok_or(DecisionError::InvalidRequest(
            "image data URL must start with data:",
        ))?;
    let (meta, b64) = rest.split_once(',').ok_or(DecisionError::InvalidRequest(
        "image data URL must contain a comma separator",
    ))?;
    let media_type = meta
        .strip_suffix(";base64")
        .ok_or(DecisionError::InvalidRequest(
            "image data URL must be base64-encoded",
        ))?;
    let decoded_len = validate_inline_image(media_type, b64)?;
    Ok((media_type.to_owned(), b64.to_owned(), decoded_len))
}

fn is_description_value(value: &Value) -> bool {
    matches!(value, Value::String(_) | Value::Object(_) | Value::Array(_))
}

fn parse_openai_choice_value(value: &Value) -> Option<(String, Value)> {
    match value {
        Value::String(s) if !s.is_empty() => Some((s.clone(), Value::String(s.clone()))),
        Value::Bool(b) => Some((b.to_string(), Value::Bool(*b))),
        _ => None,
    }
}

fn parse_openai_question(item: &Value) -> Result<OpenAiQuestionPlan, DecisionError> {
    let obj = item.as_object().ok_or(DecisionError::InvalidRequest(
        "each question must be a JSON object",
    ))?;
    let name = match obj.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(value))
            if !value.is_empty() && value.len() <= 100 && !value.chars().any(char::is_control) =>
        {
            Some(value.clone())
        }
        _ => {
            return Err(DecisionError::InvalidRequest(
                "question name must be null or a string of 1 to 100 non-control characters",
            ));
        }
    };
    let kind_str = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or(DecisionError::InvalidRequest(
            "each question requires a string type",
        ))?;
    let instructions = obj
        .get("instructions")
        .or_else(|| obj.get("prompt"))
        .filter(|value| !value.is_null())
        .cloned();
    if instructions
        .as_ref()
        .is_some_and(|value| !is_description_value(value))
    {
        return Err(DecisionError::InvalidRequest(
            "instructions must be null, a string, object, or array",
        ));
    }

    match kind_str {
        "predicate" => {
            let predicate_criteria = obj
                .get("criteria")
                .filter(|value| !value.is_null())
                .cloned();
            if let Some(criteria) = &predicate_criteria {
                let map = criteria.as_object().ok_or(DecisionError::InvalidRequest(
                    "predicate criteria must be an object or null",
                ))?;
                if map.iter().any(|(key, value)| {
                    !matches!(key.as_str(), "true" | "false")
                        || (!value.is_null() && !is_description_value(value))
                }) {
                    return Err(DecisionError::InvalidRequest(
                        "predicate criteria supports only nullable true and false string, object, or array descriptions",
                    ));
                }
            }
            Ok(OpenAiQuestionPlan {
                name,
                systemone_key: String::new(),
                kind: QuestionKind::Boolean,
                instructions,
                predicate_criteria,
                choices: Vec::new(),
                levels: Vec::new(),
            })
        }
        "choice" => {
            let raw_choices = obj.get("choices").and_then(Value::as_array).ok_or(
                DecisionError::InvalidRequest("choice question requires a non-empty choices array"),
            )?;
            if raw_choices.is_empty() {
                return Err(DecisionError::InvalidRequest(
                    "choice question requires at least one choice",
                ));
            }
            let mut seen = HashSet::with_capacity(raw_choices.len());
            let mut choices = Vec::with_capacity(raw_choices.len());
            for entry in raw_choices {
                let (key, orig_val, desc) = match entry {
                    Value::String(_) | Value::Bool(_) => {
                        let (k, v) = parse_openai_choice_value(entry).ok_or(
                            DecisionError::InvalidRequest(
                                "each choice entry requires a non-empty string or boolean value",
                            ),
                        )?;
                        (k, v, None)
                    }
                    Value::Object(map) => {
                        let raw_val = map.get("value").or_else(|| map.get("label")).ok_or(
                            DecisionError::InvalidRequest(
                                "each choice entry requires a non-empty string or boolean value",
                            ),
                        )?;
                        let (k, v) = parse_openai_choice_value(raw_val).ok_or(
                            DecisionError::InvalidRequest(
                                "each choice entry requires a non-empty string or boolean value",
                            ),
                        )?;
                        let desc = map.get("description").filter(|v| !v.is_null()).cloned();
                        if desc.as_ref().is_some_and(|v| !is_description_value(v)) {
                            return Err(DecisionError::InvalidRequest(
                                "choice description must be null, a string, object, or array",
                            ));
                        }
                        (k, v, desc)
                    }
                    _ => {
                        return Err(DecisionError::InvalidRequest(
                            "each choice entry must be a string, boolean, or an object with value",
                        ));
                    }
                };
                if !seen.insert(key.clone()) {
                    return Err(DecisionError::InvalidRequest(
                        "choice values within a question must be unique",
                    ));
                }
                choices.push((key, orig_val, desc));
            }
            Ok(OpenAiQuestionPlan {
                name,
                systemone_key: String::new(),
                kind: QuestionKind::Choice,
                instructions,
                predicate_criteria: None,
                choices,
                levels: Vec::new(),
            })
        }
        "score" => {
            let raw_levels = obj.get("levels").and_then(Value::as_array).ok_or(
                DecisionError::InvalidRequest("score question requires a non-empty levels array"),
            )?;
            if raw_levels.is_empty() || raw_levels.len() > 10 {
                return Err(DecisionError::InvalidRequest(
                    "score question requires between 1 and 10 ordered levels",
                ));
            }
            let mut levels = Vec::with_capacity(raw_levels.len());
            for entry in raw_levels {
                let (label, desc) = match entry {
                    Value::String(s) if !s.is_empty() => (s.clone(), None),
                    Value::Object(map) => {
                        let label = map
                            .get("label")
                            .or_else(|| map.get("value"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .ok_or(DecisionError::InvalidRequest(
                                "each score level requires a non-empty string label",
                            ))?
                            .to_owned();
                        let desc = map.get("description").filter(|v| !v.is_null()).cloned();
                        if desc.as_ref().is_some_and(|v| !is_description_value(v)) {
                            return Err(DecisionError::InvalidRequest(
                                "score level description must be null, a string, object, or array",
                            ));
                        }
                        (label, desc)
                    }
                    _ => {
                        return Err(DecisionError::InvalidRequest(
                            "each score level must be a string or an object with label",
                        ));
                    }
                };
                levels.push((label, desc));
            }
            Ok(OpenAiQuestionPlan {
                name,
                systemone_key: String::new(),
                kind: QuestionKind::Score,
                instructions,
                predicate_criteria: None,
                choices: Vec::new(),
                levels,
            })
        }
        _ => Err(DecisionError::InvalidRequest(
            "question type must be predicate, choice, or score",
        )),
    }
}

type SystemOneParts = (
    Value,
    Vec<NormalizedDecisionImage>,
    Map<String, Value>,
    DecisionReturnContext,
);

fn build_systemone_from_systemone(wire: &SystemOneWire) -> Result<SystemOneParts, DecisionError> {
    let state: Value = serde_json::from_str(wire.state.get())
        .map_err(|_| DecisionError::InvalidRequest("invalid state JSON"))?;
    let images = wire
        .images
        .iter()
        .flatten()
        .map(|image| NormalizedDecisionImage::Base64 {
            media_type: image.media_type.clone(),
            base64: image.base64.clone(),
        })
        .collect();
    let questions: Map<String, Value> = serde_json::from_str(wire.questions.get())
        .map_err(|_| DecisionError::InvalidRequest("invalid questions object"))?;
    let ctx = build_systemone_return_context(wire)?;
    Ok((state, images, questions, ctx))
}

fn build_systemone_from_openai(
    wire: &OpenAiDecisionsWire,
    caps: DecisionWireCapabilities,
) -> Result<SystemOneParts, DecisionError> {
    if wire.extracted_images.len() > caps.max_images && !wire.extracted_images.is_empty() {
        return Err(DecisionError::UnsupportedTargetFeature(
            "request exceeds the selected decision target's maximum image count",
        ));
    }
    if !caps.supports_image_urls
        && wire
            .extracted_images
            .iter()
            .any(|img| matches!(img, NormalizedDecisionImage::RemoteUrl(_)))
    {
        return Err(DecisionError::UnsupportedTargetFeature(
            "selected decision target requires inline base64 PNG, JPEG, or WebP images and does not accept remote image URLs",
        ));
    }

    let input = wire
        .raw_object
        .get("input")
        .ok_or(DecisionError::InvalidRequest("input is required"))?;
    let state = extract_state_without_images(input);

    let mut questions_map = Map::with_capacity(wire.questions.len());
    for q in &wire.questions {
        let mut q_obj = Map::new();
        match q.kind {
            QuestionKind::Boolean => {
                q_obj.insert("type".to_owned(), Value::String("noul".to_owned()));
                if let Some(instructions) = &q.instructions {
                    q_obj.insert("instructions".to_owned(), instructions.clone());
                }
                if let Some(criteria) = &q.predicate_criteria {
                    q_obj.insert("criteria".to_owned(), criteria.clone());
                }
            }
            QuestionKind::Choice => {
                q_obj.insert("type".to_owned(), Value::String("choice".to_owned()));
                if let Some(instructions) = &q.instructions {
                    q_obj.insert("instructions".to_owned(), instructions.clone());
                }
                let mut criteria = Map::with_capacity(q.choices.len());
                for (key, _, desc) in &q.choices {
                    criteria.insert(key.clone(), desc.clone().unwrap_or(Value::Null));
                }
                q_obj.insert("criteria".to_owned(), Value::Object(criteria));
            }
            QuestionKind::Score => {
                q_obj.insert("type".to_owned(), Value::String("score".to_owned()));
                if let Some(instructions) = &q.instructions {
                    q_obj.insert("instructions".to_owned(), instructions.clone());
                }
                let criteria: Vec<Value> = q
                    .levels
                    .iter()
                    .map(|(label, desc)| match desc {
                        Some(description) => json!({
                            "label": label,
                            "description": description,
                        }),
                        None => Value::String(label.clone()),
                    })
                    .collect();
                q_obj.insert("criteria".to_owned(), Value::Array(criteria));
            }
            QuestionKind::Box => {
                return Err(DecisionError::UnsupportedTargetFeature(
                    "box questions are not supported on this translation path",
                ));
            }
        }
        questions_map.insert(q.systemone_key.clone(), Value::Object(q_obj));
    }

    let ctx = build_openai_return_context(&wire.questions);
    Ok((state, wire.extracted_images.clone(), questions_map, ctx))
}

fn encode_native_systemone(
    target_model: &str,
    state: Value,
    images: Vec<NormalizedDecisionImage>,
    questions: Map<String, Value>,
    ctx: DecisionReturnContext,
) -> Result<(Bytes, DecisionReturnContext), DecisionError> {
    let mut wire_images = Vec::with_capacity(images.len());
    for img in images {
        match img {
            NormalizedDecisionImage::Base64 { media_type, base64 } => {
                wire_images.push(json!({
                    "mediaType": media_type,
                    "base64": base64,
                }));
            }
            NormalizedDecisionImage::RemoteUrl(_) => {
                return Err(DecisionError::UnsupportedTargetFeature(
                    "selected decision target requires inline base64 PNG, JPEG, or WebP images and does not accept remote image URLs",
                ));
            }
        }
    }
    let mut out = Map::new();
    out.insert("model".to_owned(), Value::String(target_model.to_owned()));
    out.insert("state".to_owned(), state);
    if !wire_images.is_empty() {
        out.insert("images".to_owned(), Value::Array(wire_images));
    }
    out.insert("questions".to_owned(), Value::Object(questions));
    let encoded = serde_json::to_vec(&Value::Object(out))
        .map(Bytes::from)
        .map_err(|_| DecisionError::Encoding)?;
    Ok((encoded, ctx))
}

fn encode_google_decisions(
    target_model: &str,
    state: Value,
    images: Vec<NormalizedDecisionImage>,
    mut questions: Map<String, Value>,
    ctx: DecisionReturnContext,
) -> Result<(Bytes, DecisionReturnContext), DecisionError> {
    let text = match state {
        Value::String(s) => s,
        other => serde_json::to_string(&other).map_err(|_| DecisionError::Encoding)?,
    };
    let input = if images.is_empty() {
        Value::String(text)
    } else {
        let mut blocks = Vec::with_capacity(images.len() + 1);
        blocks.push(json!({ "type": "text", "text": text }));
        for img in images {
            match img {
                NormalizedDecisionImage::Base64 { media_type, base64 } => {
                    blocks.push(json!({
                        "type": "image",
                        "data": base64,
                        "mime_type": media_type,
                    }));
                }
                NormalizedDecisionImage::RemoteUrl(uri) => {
                    blocks.push(json!({
                        "type": "image",
                        "uri": uri,
                    }));
                }
            }
        }
        Value::Array(blocks)
    };

    for q_val in questions.values_mut() {
        let Some(q_obj) = q_val.as_object_mut() else {
            continue;
        };
        if let Some(instructions) = q_obj.get_mut("instructions") {
            if instructions.is_null() {
                q_obj.remove("instructions");
            } else if !instructions.is_string() {
                *instructions = Value::String(stringify_description(instructions));
            }
        }
        let q_type = q_obj
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        match q_type.as_str() {
            "choice" => {
                if let Some(criteria) = q_obj.get_mut("criteria").and_then(Value::as_object_mut) {
                    for desc in criteria.values_mut() {
                        if desc.is_null() {
                            *desc = Value::String(String::new());
                        } else if !desc.is_string() {
                            *desc = Value::String(stringify_description(desc));
                        }
                    }
                }
            }
            "noul" => {
                let mut remove_criteria = false;
                if let Some(criteria_val) = q_obj.get_mut("criteria") {
                    match criteria_val {
                        Value::Null => remove_criteria = true,
                        Value::String(s) => {
                            let text = s.trim().to_owned();
                            if text.is_empty() {
                                remove_criteria = true;
                            } else {
                                *criteria_val = json!({ "true_description": text });
                            }
                        }
                        Value::Object(criteria) => {
                            for (from, to) in
                                [("true", "true_description"), ("false", "false_description")]
                            {
                                if let Some(val) = criteria.remove(from)
                                    && !val.is_null()
                                    && !criteria.contains_key(to)
                                {
                                    criteria.insert(to.to_owned(), val);
                                }
                            }
                            criteria.retain(|k, v| {
                                matches!(k.as_str(), "true_description" | "false_description")
                                    && !v.is_null()
                            });
                            for val in criteria.values_mut() {
                                if !val.is_string() {
                                    *val = Value::String(stringify_description(val));
                                }
                            }
                            remove_criteria = criteria.is_empty();
                        }
                        other => {
                            let text = stringify_description(other);
                            if text.is_empty() {
                                remove_criteria = true;
                            } else {
                                *other = json!({ "true_description": text });
                            }
                        }
                    }
                }
                if remove_criteria {
                    q_obj.remove("criteria");
                }
            }
            "score" => {
                // Google Decisions accepts `score.criteria` only as a rubric
                // string or `string[]`, rejecting object level descriptors.
                let mut remove_criteria = false;
                if let Some(criteria_val) = q_obj.get_mut("criteria") {
                    match criteria_val {
                        Value::Null => remove_criteria = true,
                        Value::String(_) => {}
                        Value::Array(items) => {
                            let flattened: Vec<Value> = items
                                .iter()
                                .map(|item| Value::String(google_score_criterion_string(item)))
                                .collect();
                            *criteria_val = Value::Array(flattened);
                        }
                        Value::Object(map) => {
                            let flattened: Vec<Value> = map
                                .iter()
                                .map(|(key, desc)| {
                                    if desc.is_null() {
                                        Value::String(key.clone())
                                    } else {
                                        let desc_str = stringify_description(desc);
                                        if desc_str.trim().is_empty() {
                                            Value::String(key.clone())
                                        } else {
                                            Value::String(format!("{key}: {desc_str}"))
                                        }
                                    }
                                })
                                .collect();
                            if flattened.is_empty() {
                                remove_criteria = true;
                            } else {
                                *criteria_val = Value::Array(flattened);
                            }
                        }
                        other => {
                            let text = stringify_description(other);
                            *other = Value::String(text);
                        }
                    }
                }
                if remove_criteria {
                    q_obj.remove("criteria");
                }
            }
            _ => {}
        }
    }

    let out = json!({
        "model": target_model,
        "input": input,
        "questions": Value::Object(questions),
    });
    let encoded = serde_json::to_vec(&out)
        .map(Bytes::from)
        .map_err(|_| DecisionError::Encoding)?;
    Ok((encoded, ctx))
}

fn encode_cloudflare_decisions(
    target_model: &str,
    is_clef: bool,
    state: Value,
    images: Vec<NormalizedDecisionImage>,
    questions: Map<String, Value>,
    ctx: DecisionReturnContext,
) -> Result<(Bytes, DecisionReturnContext), DecisionError> {
    if is_clef {
        let clef_model = target_model
            .strip_prefix("@cf/cloudflare/")
            .unwrap_or(target_model);
        let mut data_urls = Vec::with_capacity(images.len());
        for img in images {
            match img {
                NormalizedDecisionImage::Base64 { media_type, base64 } => {
                    data_urls.push(Value::String(format!("data:{media_type};base64,{base64}")));
                }
                NormalizedDecisionImage::RemoteUrl(_) => {
                    return Err(DecisionError::UnsupportedTargetFeature(
                        "Cloudflare Clef requires inline base64 data: URL images and does not accept remote image URLs",
                    ));
                }
            }
        }
        let mut out = Map::new();
        out.insert("model".to_owned(), Value::String(clef_model.to_owned()));
        out.insert("state".to_owned(), state);
        if !data_urls.is_empty() {
            out.insert("images".to_owned(), Value::Array(data_urls));
        }
        out.insert("questions".to_owned(), Value::Object(questions));
        let encoded = serde_json::to_vec(&Value::Object(out))
            .map(Bytes::from)
            .map_err(|_| DecisionError::Encoding)?;
        return Ok((encoded, ctx));
    }

    let out = json!({
        "model": target_model,
        "input": {
            "state": state,
            "questions": Value::Object(questions),
        }
    });
    let encoded = serde_json::to_vec(&out)
        .map(Bytes::from)
        .map_err(|_| DecisionError::Encoding)?;
    Ok((encoded, ctx))
}

fn extract_state_without_images(input: &Value) -> Value {
    match input {
        Value::String(_) => input.clone(),
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) == Some("input_json")
                && let Some(data) = map.get("data")
            {
                return match data {
                    Value::String(_) | Value::Object(_) | Value::Array(_) => data.clone(),
                    other => json!({ "data": other }),
                };
            }
            if map
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| matches!(t, "input_image" | "image_url"))
            {
                return Value::String(String::new());
            }
            strip_image_parts(input).unwrap_or_else(|| Value::String(String::new()))
        }
        Value::Array(items) => {
            let mut kept = Vec::new();
            for item in items {
                if let Some(cleaned) = strip_image_parts(item) {
                    kept.push(cleaned);
                }
            }
            if kept.is_empty() {
                Value::String(String::new())
            } else if kept.len() == 1 {
                let single = kept.pop().expect("single item");
                unwrap_single_input_part(single)
            } else {
                Value::Array(kept)
            }
        }
        other => json!({ "input": other }),
    }
}

fn unwrap_single_input_part(part: Value) -> Value {
    if let Value::Object(mut map) = part {
        match map.get("type").and_then(Value::as_str) {
            Some("input_text" | "text") => {
                if let Some(Value::String(text)) = map.remove("text") {
                    return Value::String(text);
                }
            }
            Some("input_json") => {
                if let Some(data) = map.remove("data") {
                    return match data {
                        Value::String(_) | Value::Object(_) | Value::Array(_) => data,
                        other => json!({ "data": other }),
                    };
                }
            }
            _ => {}
        }
        return Value::Object(map);
    }
    part
}

fn strip_image_parts(item: &Value) -> Option<Value> {
    match item {
        Value::Object(map) => {
            if let Some(kind) = map.get("type").and_then(Value::as_str) {
                if kind == "input_json" {
                    return Some(item.clone());
                }
                if matches!(kind, "input_image" | "image_url") {
                    return None;
                }
            }
            if let Some(content) = map.get("content") {
                match content {
                    Value::Array(parts) => {
                        let kept: Vec<Value> = parts.iter().filter_map(strip_image_parts).collect();
                        let mut cloned = map.clone();
                        if kept.is_empty() {
                            cloned.remove("content");
                            if cloned.keys().all(|k| matches!(k.as_str(), "role" | "type")) {
                                return None;
                            }
                        } else {
                            cloned.insert("content".to_owned(), Value::Array(kept));
                        }
                        return Some(Value::Object(cloned));
                    }
                    Value::Object(_) => {
                        let mut cloned = map.clone();
                        match strip_image_parts(content) {
                            Some(cleaned) => {
                                cloned.insert("content".to_owned(), cleaned);
                            }
                            None => {
                                cloned.remove("content");
                                if cloned.keys().all(|k| matches!(k.as_str(), "role" | "type")) {
                                    return None;
                                }
                            }
                        }
                        return Some(Value::Object(cloned));
                    }
                    _ => {}
                }
            }
            Some(item.clone())
        }
        Value::Array(parts) => {
            let kept: Vec<Value> = parts.iter().filter_map(strip_image_parts).collect();
            (!kept.is_empty()).then_some(Value::Array(kept))
        }
        _ => Some(item.clone()),
    }
}

fn is_openai_input_json_eligible(value: &Value) -> bool {
    match value {
        Value::Object(_) => true,
        Value::Array(items) => !items.is_empty() && items.iter().all(Value::is_object),
        _ => false,
    }
}

fn non_empty_openai_instructions(raw: Option<String>) -> String {
    match raw {
        Some(text) if !text.trim().is_empty() => text,
        _ => DEFAULT_OPENAI_INSTRUCTIONS.to_owned(),
    }
}

fn translate_systemone_to_openai(
    wire: &SystemOneWire,
    target_model: &str,
) -> Result<(Bytes, DecisionReturnContext), DecisionError> {
    let state_value: Value = serde_json::from_str(wire.state.get())
        .map_err(|_| DecisionError::InvalidRequest("invalid state JSON"))?;
    let has_images = wire.images.as_ref().is_some_and(|imgs| !imgs.is_empty());

    let input = if !has_images && let Value::String(text) = state_value {
        Value::String(text)
    } else {
        let mut parts = Vec::new();
        match state_value {
            Value::String(text) if !text.is_empty() => {
                parts.push(json!({ "type": "input_text", "text": text }));
            }
            Value::String(_) => {}
            other if is_openai_input_json_eligible(&other) => {
                parts.push(json!({ "type": "input_json", "data": other }));
            }
            other => {
                parts.push(json!({
                    "type": "input_text",
                    "text": stringify_description(&other),
                }));
            }
        }
        if let Some(images) = &wire.images {
            for img in images {
                let image_url = format!("data:{};base64,{}", img.media_type, img.base64);
                parts.push(json!({
                    "type": "input_image",
                    "image_url": image_url,
                }));
            }
        }
        json!([{
            "type": "message",
            "role": "user",
            "content": parts,
        }])
    };

    let questions_map: BTreeMap<String, Value> = serde_json::from_str(wire.questions.get())
        .map_err(|_| DecisionError::InvalidRequest("invalid questions object"))?;
    let mut out_questions = Vec::with_capacity(questions_map.len());

    for (name, q_val) in &questions_map {
        let q_obj = q_val.as_object().ok_or(DecisionError::InvalidRequest(
            "question entry must be an object",
        ))?;
        let q_type = q_obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or(DecisionError::InvalidRequest("question missing type"))?;
        let base_instructions = q_obj
            .get("instructions")
            .filter(|v| !v.is_null())
            .map(stringify_description)
            .filter(|text| !text.trim().is_empty());

        match q_type {
            "noul" => {
                let mut instruction_parts = Vec::new();
                if let Some(inst) = base_instructions {
                    instruction_parts.push(inst);
                }
                if let Some(criteria) = q_obj.get("criteria").and_then(Value::as_object) {
                    if let Some(true_desc) = criteria.get("true").filter(|v| !v.is_null()) {
                        instruction_parts.push(format!(
                            "True criteria: {}",
                            stringify_description(true_desc)
                        ));
                    }
                    if let Some(false_desc) = criteria.get("false").filter(|v| !v.is_null()) {
                        instruction_parts.push(format!(
                            "False criteria: {}",
                            stringify_description(false_desc)
                        ));
                    }
                }
                let instructions = if instruction_parts.is_empty() {
                    DEFAULT_OPENAI_INSTRUCTIONS.to_owned()
                } else {
                    instruction_parts.join("\n")
                };
                out_questions.push(json!({
                    "type": "predicate",
                    "name": name,
                    "instructions": instructions,
                }));
            }
            "choice" => {
                let criteria = q_obj.get("criteria").and_then(Value::as_object).ok_or(
                    DecisionError::InvalidRequest("choice criteria must be an object"),
                )?;
                let choices: Vec<Value> = criteria
                    .iter()
                    .map(|(opt, desc)| {
                        let mut entry = Map::new();
                        entry.insert("value".to_owned(), Value::String(opt.clone()));
                        if !desc.is_null() {
                            entry.insert(
                                "description".to_owned(),
                                Value::String(stringify_description(desc)),
                            );
                        }
                        Value::Object(entry)
                    })
                    .collect();
                let mut item = Map::new();
                item.insert("type".to_owned(), Value::String("choice".to_owned()));
                item.insert("name".to_owned(), Value::String(name.clone()));
                item.insert(
                    "instructions".to_owned(),
                    Value::String(non_empty_openai_instructions(base_instructions)),
                );
                item.insert("choices".to_owned(), Value::Array(choices));
                out_questions.push(Value::Object(item));
            }
            "score" => {
                let criteria = q_obj.get("criteria").and_then(Value::as_array).ok_or(
                    DecisionError::InvalidRequest("score criteria must be an array"),
                )?;
                let levels: Vec<Value> = criteria
                    .iter()
                    .enumerate()
                    .map(|(idx, level)| {
                        json!({
                            "label": idx.to_string(),
                            "description": stringify_description(level),
                        })
                    })
                    .collect();
                let mut item = Map::new();
                item.insert("type".to_owned(), Value::String("score".to_owned()));
                item.insert("name".to_owned(), Value::String(name.clone()));
                item.insert(
                    "instructions".to_owned(),
                    Value::String(non_empty_openai_instructions(base_instructions)),
                );
                item.insert("levels".to_owned(), Value::Array(levels));
                out_questions.push(Value::Object(item));
            }
            "box" => {
                return Err(DecisionError::UnsupportedTargetFeature(
                    "box questions require a native System One target that supports spatial grounding",
                ));
            }
            _ => {
                return Err(DecisionError::InvalidRequest("unsupported question type"));
            }
        }
    }

    let ctx = build_systemone_return_context(wire)?;
    let out = json!({
        "model": target_model,
        "input": input,
        "questions": out_questions,
    });
    let encoded = serde_json::to_vec(&out)
        .map(Bytes::from)
        .map_err(|_| DecisionError::Encoding)?;
    Ok((encoded, ctx))
}

fn stringify_description(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn google_score_criterion_string(item: &Value) -> String {
    match item {
        Value::String(s) => s.clone(),
        Value::Object(map) => {
            if let Some(label) = map
                .get("label")
                .or_else(|| map.get("value"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                if let Some(desc) = map
                    .get("description")
                    .filter(|v| !v.is_null())
                    .map(stringify_description)
                    .filter(|s| !s.trim().is_empty())
                {
                    format!("{label}: {desc}")
                } else {
                    label.to_owned()
                }
            } else {
                stringify_description(item)
            }
        }
        other => stringify_description(other),
    }
}

fn build_systemone_return_context(
    wire: &SystemOneWire,
) -> Result<DecisionReturnContext, DecisionError> {
    let questions: BTreeMap<String, Value> = serde_json::from_str(wire.questions.get())
        .map_err(|_| DecisionError::InvalidRequest("invalid questions object"))?;
    let mut ordered_questions = Vec::with_capacity(questions.len());
    for (name, value) in questions {
        let q_type = value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let (kind, choice_values, score_labels, score_legend) = match q_type {
            "noul" => (
                QuestionKind::Boolean,
                Vec::new(),
                Vec::new(),
                BTreeMap::new(),
            ),
            "choice" => {
                let values = value
                    .get("criteria")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.keys()
                            .map(|key| (key.clone(), Value::String(key.clone())))
                            .collect()
                    })
                    .unwrap_or_default();
                (QuestionKind::Choice, values, Vec::new(), BTreeMap::new())
            }
            "score" => {
                let (labels, legend) = value
                    .get("criteria")
                    .and_then(Value::as_array)
                    .map(|levels| {
                        let labels = (0..levels.len()).map(|idx| idx.to_string()).collect();
                        let legend = levels
                            .iter()
                            .enumerate()
                            .map(|(idx, level)| (idx.to_string(), level.clone()))
                            .collect();
                        (labels, legend)
                    })
                    .unwrap_or_default();
                (QuestionKind::Score, Vec::new(), labels, legend)
            }
            "box" => (QuestionKind::Box, Vec::new(), Vec::new(), BTreeMap::new()),
            _ => continue,
        };
        ordered_questions.push(QuestionExpectation {
            client_name: Some(name.clone()),
            systemone_key: name,
            kind,
            choice_values,
            score_labels,
            score_legend,
        });
    }
    Ok(DecisionReturnContext { ordered_questions })
}

fn build_openai_return_context(questions: &[OpenAiQuestionPlan]) -> DecisionReturnContext {
    let ordered_questions = questions
        .iter()
        .map(|q| {
            let choice_values = q
                .choices
                .iter()
                .map(|(key, orig_val, _)| (key.clone(), orig_val.clone()))
                .collect();
            let score_labels = q.levels.iter().map(|(label, _)| label.clone()).collect();
            let score_legend = q
                .levels
                .iter()
                .enumerate()
                .map(|(idx, (label, desc))| {
                    let val = match desc {
                        Some(description) => json!({
                            "label": label,
                            "description": description,
                        }),
                        None => Value::String(label.clone()),
                    };
                    (idx.to_string(), val)
                })
                .collect();
            QuestionExpectation {
                client_name: q.name.clone(),
                systemone_key: q.systemone_key.clone(),
                kind: q.kind,
                choice_values,
                score_labels,
                score_legend,
            }
        })
        .collect();
    DecisionReturnContext { ordered_questions }
}

/// Canonical answer representation shared across all Decision response dialects.
#[derive(Clone, Debug)]
enum NormalizedAnswer {
    Boolean {
        client_name: Option<String>,
        systemone_key: String,
        probability: f64,
    },
    Choice {
        client_name: Option<String>,
        systemone_key: String,
        selection_key: String,
        selection_value: Value,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
    },
    Score {
        client_name: Option<String>,
        systemone_key: String,
        score: f64,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
        legend: BTreeMap<String, Value>,
    },
    Refusal {
        client_name: Option<String>,
    },
    Box,
}

fn derive_confidence(probabilities: &BTreeMap<String, f64>) -> f64 {
    let n = probabilities.len();
    if n < 2 {
        return 1.0;
    }
    let top = probabilities.values().copied().fold(0.0_f64, f64::max);
    let uniform = 1.0 / (n as f64);
    ((top - uniform) / (1.0 - uniform)).clamp(0.0, 1.0)
}

fn extract_choice_key(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(s) => Some(s.clone()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn validate_systemone_answers(
    envelope: &BTreeMap<String, Box<RawValue>>,
    ctx: &DecisionReturnContext,
    require_model: bool,
) -> Option<Vec<NormalizedAnswer>> {
    if require_model || envelope.contains_key("model") {
        validate_response_model_field(envelope)?;
    }
    let answers: BTreeMap<String, Value> =
        serde_json::from_str(envelope.get("answers")?.get()).ok()?;
    if answers.len() != ctx.ordered_questions.len() {
        return None;
    }
    let mut normalized = Vec::with_capacity(ctx.ordered_questions.len());
    for expected in &ctx.ordered_questions {
        let answer = answers.get(&expected.systemone_key)?;
        match expected.kind {
            QuestionKind::Boolean => {
                if answer.get("type").and_then(Value::as_str) != Some("noul") {
                    return None;
                }
                let p =
                    valid_probability(answer.get("noul").or_else(|| answer.get("probability")))?;
                normalized.push(NormalizedAnswer::Boolean {
                    client_name: expected.client_name.clone(),
                    systemone_key: expected.systemone_key.clone(),
                    probability: p,
                });
            }
            QuestionKind::Choice => {
                if answer.get("type").and_then(Value::as_str) != Some("choice") {
                    return None;
                }
                let selection_key = extract_choice_key(answer.get("choice"))?;
                let (_, selection_value) = expected
                    .choice_values
                    .iter()
                    .find(|(key, _)| *key == selection_key)?;
                let probabilities = parse_probability_map(answer.get("probabilities"))?;
                let confidence = match answer.get("confidence") {
                    Some(raw) => valid_probability(Some(raw))?,
                    None => derive_confidence(&probabilities),
                };
                normalized.push(NormalizedAnswer::Choice {
                    client_name: expected.client_name.clone(),
                    systemone_key: expected.systemone_key.clone(),
                    selection_key,
                    selection_value: selection_value.clone(),
                    confidence,
                    probabilities,
                });
            }
            QuestionKind::Score => {
                if answer.get("type").and_then(Value::as_str) != Some("score") {
                    return None;
                }
                let score = answer
                    .get("score")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())?;
                let probabilities = parse_probability_map(answer.get("probabilities"))?;
                let confidence = match answer.get("confidence") {
                    Some(raw) => valid_probability(Some(raw))?,
                    None => derive_confidence(&probabilities),
                };
                let legend = match answer.get("legend") {
                    Some(raw) => parse_legend_map(Some(raw))?,
                    None => expected.score_legend.clone(),
                };
                normalized.push(NormalizedAnswer::Score {
                    client_name: expected.client_name.clone(),
                    systemone_key: expected.systemone_key.clone(),
                    score,
                    confidence,
                    probabilities,
                    legend,
                });
            }
            QuestionKind::Box => {
                if answer.get("type").and_then(Value::as_str) != Some("box") {
                    return None;
                }
                let _ = valid_probability(answer.get("confidence"))?;
                let bbox = answer.get("box")?.as_object()?;
                for side in ["top", "bottom", "left", "right"] {
                    let _ = bbox
                        .get(side)
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite())?;
                }
                normalized.push(NormalizedAnswer::Box);
            }
        }
    }
    Some(normalized)
}

fn validate_openai_answers(
    envelope: &BTreeMap<String, Box<RawValue>>,
    ctx: &DecisionReturnContext,
) -> Option<Vec<NormalizedAnswer>> {
    validate_response_model_field(envelope)?;
    let answers_arr: Vec<Value> = serde_json::from_str(envelope.get("answers")?.get()).ok()?;
    if answers_arr.len() != ctx.ordered_questions.len() {
        return None;
    }

    let all_expected_named = ctx
        .ordered_questions
        .iter()
        .all(|q| q.client_name.is_some());
    let all_answers_named = answers_arr
        .iter()
        .all(|a| a.get("name").and_then(Value::as_str).is_some());

    let matched_answers: Vec<&Value> = if all_expected_named && all_answers_named {
        let mut by_name: BTreeMap<&str, &Value> = BTreeMap::new();
        for answer in &answers_arr {
            let name = answer.get("name").and_then(Value::as_str)?;
            if by_name.insert(name, answer).is_some() {
                return None;
            }
        }
        let mut ordered = Vec::with_capacity(ctx.ordered_questions.len());
        for expected in &ctx.ordered_questions {
            let name = expected.client_name.as_deref()?;
            ordered.push(*by_name.get(name)?);
        }
        ordered
    } else {
        // Positional matching when any question is anonymous or answers omit `name`.
        // Named entries still enforce exact name equality when both sides supply a name.
        for (expected, answer) in ctx.ordered_questions.iter().zip(answers_arr.iter()) {
            match (expected.client_name.as_deref(), answer.get("name")) {
                (Some(exp), Some(Value::String(got))) if exp != got => return None,
                (None, Some(Value::String(_))) => return None,
                (_, Some(v)) if !v.is_null() && !v.is_string() => return None,
                _ => {}
            }
        }
        answers_arr.iter().collect()
    };

    let mut normalized = Vec::with_capacity(ctx.ordered_questions.len());
    for (expected, answer) in ctx.ordered_questions.iter().zip(matched_answers) {
        let answer_type = answer.get("type").and_then(Value::as_str)?;
        if answer_type == "refusal" {
            normalized.push(NormalizedAnswer::Refusal {
                client_name: expected.client_name.clone(),
            });
            continue;
        }
        match expected.kind {
            QuestionKind::Boolean => {
                if answer_type != "predicate" {
                    return None;
                }
                let p = valid_probability(answer.get("probability"))?;
                normalized.push(NormalizedAnswer::Boolean {
                    client_name: expected.client_name.clone(),
                    systemone_key: expected.systemone_key.clone(),
                    probability: p,
                });
            }
            QuestionKind::Choice => {
                if answer_type != "choice" {
                    return None;
                }
                let selection_key =
                    extract_choice_key(answer.get("choice").or_else(|| answer.get("selection")))?;
                let (_, selection_value) = expected
                    .choice_values
                    .iter()
                    .find(|(key, _)| *key == selection_key)?;
                let choice_keys: Vec<String> = expected
                    .choice_values
                    .iter()
                    .map(|(k, _)| k.clone())
                    .collect();
                let probabilities = match answer.get("probabilities") {
                    Some(raw) => parse_openai_probabilities(raw, Some(&choice_keys))?,
                    None => {
                        let fallback = valid_probability(
                            answer
                                .get("confidence")
                                .or_else(|| answer.get("probability")),
                        )?;
                        BTreeMap::from([(selection_key.clone(), fallback)])
                    }
                };
                let confidence = match answer
                    .get("confidence")
                    .or_else(|| answer.get("probability"))
                {
                    Some(raw) => valid_probability(Some(raw))?,
                    None => derive_confidence(&probabilities),
                };
                normalized.push(NormalizedAnswer::Choice {
                    client_name: expected.client_name.clone(),
                    systemone_key: expected.systemone_key.clone(),
                    selection_key,
                    selection_value: selection_value.clone(),
                    confidence,
                    probabilities,
                });
            }
            QuestionKind::Score => {
                if answer_type != "score" {
                    return None;
                }
                let score = answer
                    .get("score")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())?;
                let probabilities = match answer.get("probabilities") {
                    Some(raw) => parse_openai_probabilities(raw, None)?,
                    None => BTreeMap::new(),
                };
                let confidence = match answer
                    .get("confidence")
                    .or_else(|| answer.get("probability"))
                {
                    Some(val) => valid_probability(Some(val))?,
                    None => derive_confidence(&probabilities),
                };
                let legend = match answer.get("legend") {
                    Some(raw) => parse_legend_map(Some(raw))?,
                    None => expected.score_legend.clone(),
                };
                normalized.push(NormalizedAnswer::Score {
                    client_name: expected.client_name.clone(),
                    systemone_key: expected.systemone_key.clone(),
                    score,
                    confidence,
                    probabilities,
                    legend,
                });
            }
            QuestionKind::Box => return None,
        }
    }
    Some(normalized)
}

fn validate_response_model_field(envelope: &BTreeMap<String, Box<RawValue>>) -> Option<()> {
    let model: String = serde_json::from_str(envelope.get("model")?.get()).ok()?;
    (!model.is_empty() && model.len() <= 256).then_some(())
}

fn rewrite_response_model_if_needed(
    upstream_body: &Bytes,
    envelope: &BTreeMap<String, Box<RawValue>>,
    logical_model: &str,
) -> Option<Bytes> {
    let echoed_model: String = envelope
        .get("model")
        .and_then(|raw| serde_json::from_str(raw.get()).ok())?;
    if echoed_model == logical_model {
        return Some(upstream_body.clone());
    }
    let mut value: Value = serde_json::from_slice(upstream_body).ok()?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert("model".to_owned(), Value::String(logical_model.to_owned()));
    }
    serde_json::to_vec(&value).ok().map(Bytes::from)
}

fn client_name_json(name: &Option<String>) -> Value {
    match name {
        Some(n) => Value::String(n.clone()),
        None => Value::Null,
    }
}

fn encode_openai_response(
    logical_model: &str,
    answers: &[NormalizedAnswer],
    ctx: &DecisionReturnContext,
    usage: &TokenUsage,
) -> Option<Bytes> {
    if answers.len() != ctx.ordered_questions.len() {
        return None;
    }
    let items: Vec<Value> = answers
        .iter()
        .zip(ctx.ordered_questions.iter())
        .filter_map(|(answer, expected)| match answer {
            NormalizedAnswer::Boolean {
                client_name,
                probability,
                ..
            } => Some(json!({
                "type": "predicate",
                "name": client_name_json(client_name),
                "probability": probability,
            })),
            NormalizedAnswer::Choice {
                client_name,
                selection_value,
                confidence,
                probabilities,
                ..
            } => {
                let probs: Vec<Value> = expected
                    .choice_values
                    .iter()
                    .filter_map(|(key, orig_val)| {
                        probabilities.get(key).map(|p| {
                            json!({
                                "value": orig_val,
                                "probability": p,
                            })
                        })
                    })
                    .collect();
                Some(json!({
                    "type": "choice",
                    "name": client_name_json(client_name),
                    "choice": selection_value,
                    "confidence": confidence,
                    "probabilities": probs,
                }))
            }
            NormalizedAnswer::Score {
                client_name,
                score,
                confidence,
                probabilities,
                ..
            } => {
                let probs: Vec<Value> = expected
                    .score_labels
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, label)| {
                        let idx_key = idx.to_string();
                        probabilities
                            .get(&idx_key)
                            .or_else(|| probabilities.get(label))
                            .map(|p| {
                                json!({
                                    "label": label,
                                    "value": idx,
                                    "probability": p,
                                })
                            })
                    })
                    .collect();
                Some(json!({
                    "type": "score",
                    "name": client_name_json(client_name),
                    "score": score,
                    "confidence": confidence,
                    "probabilities": probs,
                }))
            }
            NormalizedAnswer::Refusal { client_name } => Some(json!({
                "type": "refusal",
                "name": client_name_json(client_name),
            })),
            NormalizedAnswer::Box => None,
        })
        .collect();
    if items.len() != answers.len() {
        return None;
    }
    let wire_input_tokens = usage.input().total();
    let total_tokens = usage.total();
    let body = json!({
        "model": logical_model,
        "answers": items,
        "usage": {
            "input_tokens": wire_input_tokens,
            "input_tokens_details": {
                "cached_tokens": usage.input().cache_read(),
                "cache_write_tokens": usage.input().cache_creation(),
            },
            "output_tokens": usage.output(),
            "output_tokens_details": {
                "reasoning_tokens": 0,
            },
            "total_tokens": total_tokens,
        }
    });
    serde_json::to_vec(&body).ok().map(Bytes::from)
}

fn encode_systemone_response(
    logical_model: &str,
    answers: &[NormalizedAnswer],
    usage: &TokenUsage,
) -> Option<Bytes> {
    let mut map = Map::with_capacity(answers.len());
    for answer in answers {
        match answer {
            NormalizedAnswer::Boolean {
                systemone_key,
                probability,
                ..
            } => {
                map.insert(
                    systemone_key.clone(),
                    json!({
                        "type": "noul",
                        "noul": probability,
                    }),
                );
            }
            NormalizedAnswer::Choice {
                systemone_key,
                selection_key,
                confidence,
                probabilities,
                ..
            } => {
                map.insert(
                    systemone_key.clone(),
                    json!({
                        "type": "choice",
                        "choice": selection_key,
                        "confidence": confidence,
                        "probabilities": probabilities,
                    }),
                );
            }
            NormalizedAnswer::Score {
                systemone_key,
                score,
                confidence,
                probabilities,
                legend,
                ..
            } => {
                map.insert(
                    systemone_key.clone(),
                    json!({
                        "type": "score",
                        "score": score,
                        "confidence": confidence,
                        "probabilities": probabilities,
                        "legend": legend,
                    }),
                );
            }
            // Refused questions are omitted cleanly from System One's answers object.
            NormalizedAnswer::Refusal { .. } => {}
            NormalizedAnswer::Box => return None,
        }
    }
    let body = json!({
        "model": logical_model,
        "answers": Value::Object(map),
        "usage": {
            "input_tokens": usage.input().total(),
            "output_tokens": usage.output(),
        }
    });
    serde_json::to_vec(&body).ok().map(Bytes::from)
}

/// Decisions requires both parent counters and a signed 64-bit total.
fn extract_usage(raw: &RawValue, allow_implicit_zero_output: bool) -> Option<TokenUsage> {
    let value: Value = serde_json::from_str(raw.get()).ok()?;
    let obj = value.as_object()?;
    let raw_input_tokens = obj
        .get("input_tokens")
        .or_else(|| obj.get("total_input_tokens"))
        .or_else(|| obj.get("inputTokens"))
        .or_else(|| obj.get("totalInputTokens"))?
        .as_u64()?;
    let explicit_output = obj
        .get("output_tokens")
        .or_else(|| obj.get("total_output_tokens"))
        .or_else(|| obj.get("outputTokens"))
        .or_else(|| obj.get("totalOutputTokens"));
    let output_tokens = match explicit_output {
        Some(v) => v.as_u64()?,
        None if allow_implicit_zero_output => {
            // Proto3 JSON omits default-zero scalar fields on zero-output
            // Google Decisions responses; verify `total_tokens`/`totalTokens`
            // does not contradict zero output when present.
            if let Some(total) = obj.get("total_tokens").or_else(|| obj.get("totalTokens"))
                && total.as_u64() != Some(raw_input_tokens)
            {
                return None;
            }
            0
        }
        None => return None,
    };

    let details = obj
        .get("input_tokens_details")
        .or_else(|| obj.get("inputTokensDetails"))
        .and_then(Value::as_object);
    let cache_read_input_tokens = details
        .and_then(|d| d.get("cached_tokens").or_else(|| d.get("cachedTokens")))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_creation_input_tokens = details
        .and_then(|d| {
            d.get("cache_write_tokens")
                .or_else(|| d.get("cacheWriteTokens"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let input = InputTokens::from_inclusive(
        raw_input_tokens,
        cache_read_input_tokens,
        cache_creation_input_tokens,
    );
    let counts = TokenUsage::new(input, output_tokens)?;
    i64::try_from(counts.total()).ok()?;
    let input_image_tokens = details
        .and_then(|d| {
            d.get("image_tokens")
                .or_else(|| d.get("imageTokens"))
                .or_else(|| {
                    d.get("multimodal_tokens")
                        .or_else(|| d.get("multimodalTokens"))
                        .and_then(Value::as_object)
                        .and_then(|m| m.get("image"))
                })
        })
        .and_then(Value::as_u64)
        .or_else(|| {
            obj.get("input_tokens_by_modality")
                .or_else(|| obj.get("inputTokensByModality"))
                .and_then(Value::as_array)
                .map(|entries| {
                    entries
                        .iter()
                        .filter(|entry| {
                            entry
                                .get("modality")
                                .and_then(Value::as_str)
                                .is_some_and(|m| m.eq_ignore_ascii_case("image"))
                        })
                        .filter_map(|entry| {
                            entry
                                .get("tokens")
                                .or_else(|| entry.get("token_count"))
                                .or_else(|| entry.get("tokenCount"))
                                .and_then(Value::as_u64)
                        })
                        .fold(0, u64::saturating_add)
                })
        });
    Some(counts.with_input_images(input_image_tokens, None))
}

fn detect_google_prompt_block(envelope: &BTreeMap<String, Box<RawValue>>) -> Option<String> {
    let feedback: Value = envelope
        .get("prompt_feedback")
        .or_else(|| envelope.get("promptFeedback"))
        .and_then(|raw| serde_json::from_str(raw.get()).ok())?;
    let reason = feedback
        .get("block_reason")
        .or_else(|| feedback.get("blockReason"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    let answers_empty = envelope.get("answers").is_none_or(|raw| {
        serde_json::from_str::<Value>(raw.get()).is_ok_and(|val| match val {
            Value::Null => true,
            Value::Object(map) => map.is_empty(),
            Value::Array(arr) => arr.is_empty(),
            _ => false,
        })
    });
    if !answers_empty {
        return None;
    }
    let mut msg = format!("Google blocked the input ({reason})");
    if let Some(detail) = feedback
        .get("block_reason_message")
        .or_else(|| feedback.get("blockReasonMessage"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        msg.push_str(": ");
        msg.push_str(detail);
    }
    Some(msg.chars().take(512).collect())
}

fn detect_validation_rejection(
    envelope: &BTreeMap<String, Box<RawValue>>,
    shape: DecisionErrorShape,
) -> (bool, Option<String>) {
    if envelope.contains_key("answers") || envelope.contains_key("usage") {
        return (false, None);
    }
    match shape {
        DecisionErrorShape::FastApiArray => {
            let matched = envelope
                .get("detail")
                .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok())
                .is_some_and(|detail| {
                    detail.as_array().is_some_and(|errors| {
                        !errors.is_empty()
                            && errors.iter().all(|error| {
                                error.get("loc").is_some_and(Value::is_array)
                                    && error.get("type").is_some_and(Value::is_string)
                                    && error.get("msg").is_some_and(Value::is_string)
                            })
                    })
                });
            (
                matched,
                matched.then(|| "Upstream rejected the decision evaluation schema".to_owned()),
            )
        }
        DecisionErrorShape::DetailObject => {
            let detail = envelope
                .get("detail")
                .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok());
            if let Some(obj) = detail.as_ref().and_then(Value::as_object)
                && let Some(err_type) = obj.get("error_type").and_then(Value::as_str)
                && let Some(msg) = obj.get("message").and_then(Value::as_str)
                && matches!(
                    err_type,
                    "validation_error" | "invalid_request_error" | "context_length_exceeded"
                )
            {
                return (true, Some(msg.chars().take(512).collect()));
            }
            (false, None)
        }
        DecisionErrorShape::OpenAi => {
            let error = envelope
                .get("error")
                .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok());
            if let Some(obj) = error.as_ref().and_then(Value::as_object)
                && obj.get("type").and_then(Value::as_str) == Some("invalid_request_error")
                && let Some(msg) = obj.get("message").and_then(Value::as_str)
            {
                return (true, Some(msg.chars().take(512).collect()));
            }
            (false, None)
        }
        DecisionErrorShape::Google => {
            let error = envelope
                .get("error")
                .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok());
            if let Some(obj) = error.as_ref().and_then(Value::as_object)
                && (obj.get("status").and_then(Value::as_str) == Some("INVALID_ARGUMENT")
                    || obj.get("code").and_then(Value::as_u64) == Some(400)
                    || obj.get("code").and_then(Value::as_str) == Some("invalid_request"))
                && let Some(msg) = obj
                    .get("message")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            {
                return (true, Some(msg.chars().take(512).collect()));
            }
            (false, None)
        }
        DecisionErrorShape::Cloudflare => {
            let failed = envelope
                .get("success")
                .and_then(|raw| serde_json::from_str::<bool>(raw.get()).ok())
                == Some(false);
            let errors = envelope
                .get("errors")
                .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok());
            if failed
                && let Some(arr) = errors.as_ref().and_then(Value::as_array)
                && !arr.is_empty()
                && let Some(msg) = arr.iter().find_map(|entry| {
                    entry
                        .get("message")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                })
            {
                return (true, Some(msg.chars().take(512).collect()));
            }
            (false, None)
        }
    }
}

fn validate_model_name(model: &str) -> Result<(), DecisionError> {
    if model.is_empty()
        || model.len() > 256
        || model.trim() != model
        || model.contains(['*', '?'])
        || model.chars().any(char::is_control)
    {
        return Err(DecisionError::InvalidRequest(
            "model must be an exact non-empty model name",
        ));
    }
    Ok(())
}

fn validate_inline_image(media_type: &str, base64_data: &str) -> Result<usize, DecisionError> {
    if !matches!(media_type, "image/png" | "image/jpeg" | "image/webp") {
        return Err(DecisionError::InvalidRequest(
            "image mediaType must be image/png, image/jpeg, or image/webp",
        ));
    }
    if base64_data.is_empty()
        || base64_data.starts_with("data:")
        || base64_data.bytes().any(|b| b.is_ascii_whitespace())
    {
        return Err(DecisionError::InvalidRequest(
            "image base64 must be single-line raw base64 without a data: prefix",
        ));
    }
    let decoded = BASE64_STANDARD
        .decode(base64_data.as_bytes())
        .map_err(|_| DecisionError::InvalidRequest("image base64 is not valid base64"))?;
    if decoded.is_empty() || decoded.len() > MAX_DECISION_IMAGE_DECODED_BYTES {
        return Err(DecisionError::InvalidRequest(
            "decoded image must be between 1 byte and 4 MiB",
        ));
    }
    Ok(decoded.len())
}

fn valid_probability(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
}

fn parse_probability_map(value: Option<&Value>) -> Option<BTreeMap<String, f64>> {
    match value? {
        Value::Object(obj) => {
            let mut out = BTreeMap::new();
            for (k, v) in obj {
                out.insert(k.clone(), valid_probability(Some(v))?);
            }
            Some(out)
        }
        Value::Array(items) => {
            let mut out = BTreeMap::new();
            for (idx, item) in items.iter().enumerate() {
                out.insert(idx.to_string(), valid_probability(Some(item))?);
            }
            Some(out)
        }
        _ => None,
    }
}

fn parse_openai_probabilities(
    value: &Value,
    expected_keys: Option<&[String]>,
) -> Option<BTreeMap<String, f64>> {
    match value {
        Value::Object(_) => parse_probability_map(Some(value)),
        Value::Array(items) => {
            let mut out = BTreeMap::new();
            if items.iter().all(Value::is_number) {
                for (idx, item) in items.iter().enumerate() {
                    let prob = valid_probability(Some(item))?;
                    let key = expected_keys
                        .and_then(|keys| keys.get(idx))
                        .cloned()
                        .unwrap_or_else(|| (idx + 1).to_string());
                    out.insert(key, prob);
                }
                return Some(out);
            }
            for item in items {
                let obj = item.as_object()?;
                let key = obj
                    .get("value")
                    .or_else(|| obj.get("label"))
                    .or_else(|| obj.get("choice"))
                    .or_else(|| obj.get("level"))
                    .and_then(|v| match v {
                        Value::String(s) => Some(s.clone()),
                        Value::Bool(b) => Some(b.to_string()),
                        Value::Number(n) => Some(n.to_string()),
                        _ => None,
                    })?;
                let prob = valid_probability(obj.get("probability"))?;
                out.insert(key, prob);
            }
            Some(out)
        }
        _ => None,
    }
}

fn parse_legend_map(value: Option<&Value>) -> Option<BTreeMap<String, Value>> {
    match value? {
        Value::Object(obj) => {
            let mut out = BTreeMap::new();
            for (k, v) in obj {
                if !matches!(v, Value::String(_) | Value::Object(_) | Value::Array(_)) {
                    return None;
                }
                out.insert(k.clone(), v.clone());
            }
            Some(out)
        }
        Value::Array(items) => {
            let mut out = BTreeMap::new();
            for (idx, v) in items.iter().enumerate() {
                if !matches!(v, Value::String(_) | Value::Object(_) | Value::Array(_)) {
                    return None;
                }
                out.insert(idx.to_string(), v.clone());
            }
            Some(out)
        }
        _ => None,
    }
}

fn description_kind(value: &RawValue, nullable: bool) -> bool {
    matches!(
        value.get().trim_start().as_bytes().first(),
        Some(b'"' | b'{' | b'[')
    ) || (nullable && value.get() == "null")
}

// Parsing into RawValue preserves structured values, while this pass rejects
// duplicate keys at every depth before any policy reader can choose a different value.
struct UniqueJson;

impl<'de> Deserialize<'de> for UniqueJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct JsonVisitor;
        impl<'de> Visitor<'de> for JsonVisitor {
            type Value = UniqueJson;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("JSON without duplicate keys")
            }
            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(UniqueJson)
            }
            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(UniqueJson)
            }
            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(UniqueJson)
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(UniqueJson)
            }
            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(UniqueJson)
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(UniqueJson)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
                while values.next_element::<UniqueJson>()?.is_some() {}
                Ok(UniqueJson)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
                let mut keys = HashSet::new();
                while let Some(key) = values.next_key::<String>()? {
                    if !keys.insert(key) {
                        return Err(de::Error::custom("duplicate JSON key"));
                    }
                    values.next_value::<UniqueJson>()?;
                }
                Ok(UniqueJson)
            }
        }
        deserializer.deserialize_any(JsonVisitor)
    }
}

fn unique_json(body: &[u8]) -> Result<(), serde_json::Error> {
    serde_json::from_slice::<UniqueJson>(body).map(|_| ())
}

redacted_debug!(
    ParsedDecisionRequest,
    DecisionReply,
    DecisionResponseInspection
);
