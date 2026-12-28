//! Track which client controls reach a converted request.
//!
//! A decoder lists the controls the client set, using the client's spelling.
//! The finished target request then answers whether it carries each one. The
//! report follows the encoded output, so encoder policy lives in one place.

use serde_json::{Map, Value};

use crate::{
    diagnostics::Omission,
    dialects::{anthropic, chat, gemini, responses},
    ir::value_nonempty,
};

/// A control in neutral terms. Tools, history, stop sequences and token limits
/// are absent because conversion either carries or rejects them.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Control {
    Temperature,
    TopP,
    TopK,
    PresencePenalty,
    FrequencyPenalty,
    /// `off` marks an explicit request to disable reasoning.
    Reasoning {
        off: bool,
    },
    OutputFormat,
    ServiceTier,
    /// Number of non-null entries, so partial loss is visible.
    Metadata {
        entries: usize,
    },
    Verbosity,
    Logprobs,
    TopLogprobs,
    Store(bool),
    MaxToolCalls,
    /// Carried only under the same name, the last segment of the path.
    Field,
    /// A name chosen by the client. Never expose it in a report.
    Unrecognized(String),
}

/// Whether an encoded request carries a control from another format.
pub(crate) trait CarriesControl {
    fn carries(&self, path: &'static str, control: &Control) -> bool;
}

#[derive(Clone, Debug, Default)]
pub(crate) struct RequestedControls(Vec<(&'static str, Control)>);

impl RequestedControls {
    pub(crate) fn omitted_from(&self, request: &dyn CarriesControl) -> Vec<Omission> {
        let mut omissions = Vec::new();
        let mut unrecognized = 0;
        for &(path, ref control) in &self.0 {
            if request.carries(path, control) {
                continue;
            }
            if matches!(control, Control::Unrecognized(_)) {
                unrecognized += 1;
            } else {
                omissions.push(Omission::Control(path));
            }
        }
        if unrecognized > 0 {
            omissions.push(Omission::Unrecognized(unrecognized));
        }
        omissions
    }

    /// The model cannot reason, so a request to switch it off is met.
    pub(crate) fn reasoning_is_off(&mut self) {
        self.0
            .retain(|(_, control)| *control != Control::Reasoning { off: true });
    }

    fn add(&mut self, present: bool, path: &'static str, control: Control) {
        if present {
            self.0.push((path, control));
        }
    }

    fn unrecognized(&mut self, name: &str, value: &Value) {
        self.add(!value.is_null(), "", Control::Unrecognized(name.to_owned()));
    }

    fn metadata(&mut self, metadata: Option<&Value>) {
        if let Some(value) = metadata.filter(|value| value_nonempty(value)) {
            let entries = value.as_object().map_or(1, metadata_entries);
            self.add(entries > 0, "/metadata", Control::Metadata { entries });
        }
    }

    fn service_tier(&mut self, tier: Option<&str>) {
        // Omitting `auto` leaves the same default in effect.
        self.add(
            tier.is_some_and(|tier| !matches!(tier.trim(), "" | "auto")),
            "/service_tier",
            Control::ServiceTier,
        );
    }

    pub(crate) fn from_chat(request: &chat::Request) -> Self {
        let mut out = Self::default();
        out.add(
            request.temperature.is_some(),
            "/temperature",
            Control::Temperature,
        );
        out.add(request.top_p.is_some(), "/top_p", Control::TopP);
        if let Some(effort) = &request.reasoning_effort {
            let off = effort == "none";
            out.add(true, "/reasoning_effort", Control::Reasoning { off });
        }
        out.add(
            sets_output_format(request.response_format.as_ref()),
            "/response_format",
            Control::OutputFormat,
        );
        out.service_tier(request.service_tier.as_deref());
        out.metadata(request.metadata.as_ref());
        for (name, value) in &request.extra {
            let set = value_nonempty(value);
            let enabled = set && *value != Value::Bool(false);
            match name.as_str() {
                // Carried, rejected or controlled by the response options.
                "stop" | "n" | "modalities" | "audio" | "web_search_options" => {}
                "presence_penalty" => {
                    out.add(
                        nonzero(value),
                        "/presence_penalty",
                        Control::PresencePenalty,
                    );
                }
                "frequency_penalty" => out.add(
                    nonzero(value),
                    "/frequency_penalty",
                    Control::FrequencyPenalty,
                ),
                "top_k" => out.add(positive(value), "/top_k", Control::TopK),
                "logprobs" => out.add(enabled, "/logprobs", Control::Logprobs),
                "top_logprobs" => out.add(nonzero(value), "/top_logprobs", Control::TopLogprobs),
                "verbosity" => out.add(set, "/verbosity", Control::Verbosity),
                "store" => {
                    if let Some(store) = value.as_bool() {
                        out.add(true, "/store", Control::Store(store));
                    }
                }
                "reasoning" => {
                    let off = value["effort"] == "none";
                    out.add(
                        set && request.reasoning_effort.is_none(),
                        "/reasoning",
                        Control::Reasoning { off },
                    );
                }
                "max_tool_calls" => out.add(set, "/max_tool_calls", Control::MaxToolCalls),
                "seed" => out.add(set, "/seed", Control::Field),
                "logit_bias" => out.add(set, "/logit_bias", Control::Field),
                "user" => out.add(set, "/user", Control::Field),
                "safety_identifier" => out.add(set, "/safety_identifier", Control::Field),
                "prompt_cache_key" => out.add(set, "/prompt_cache_key", Control::Field),
                "prompt_cache_retention" => {
                    out.add(set, "/prompt_cache_retention", Control::Field);
                }
                "prediction" => out.add(set, "/prediction", Control::Field),
                _ => out.unrecognized(name, value),
            }
        }
        out
    }

    pub(crate) fn from_responses(request: &responses::Request) -> Self {
        let mut out = Self::default();
        out.add(
            request.temperature.is_some(),
            "/temperature",
            Control::Temperature,
        );
        out.add(request.top_p.is_some(), "/top_p", Control::TopP);
        if let Some(effort) = request
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.effort.as_deref())
            .filter(|effort| !effort.is_empty())
        {
            let off = effort == "none";
            out.add(true, "/reasoning/effort", Control::Reasoning { off });
        }
        if let Some(store) = request.store {
            out.add(true, "/store", Control::Store(store));
        }
        out.metadata(request.metadata.as_ref());
        for (name, value) in &request.extra {
            let set = value_nonempty(value);
            match name.as_str() {
                // Carried, rejected or controlled by the response options.
                "parallel_tool_calls" | "conversation" | "prompt" | "stream_options" => {}
                "service_tier" => out.service_tier(value.as_str()),
                "text" => {
                    out.add(
                        sets_output_format(value.get("format")),
                        "/text/format",
                        Control::OutputFormat,
                    );
                    out.add(
                        value.get("verbosity").is_some_and(value_nonempty),
                        "/text/verbosity",
                        Control::Verbosity,
                    );
                }
                "include" => {
                    let entries = value.as_array().map_or(&[][..], Vec::as_slice);
                    let logprobs = |entry: &Value| entry == "message.output_text.logprobs";
                    if entries.iter().all(logprobs) {
                        out.add(!entries.is_empty(), "/include", Control::Logprobs);
                    } else {
                        out.add(true, "/include", Control::Field);
                    }
                }
                "top_logprobs" => out.add(nonzero(value), "/top_logprobs", Control::TopLogprobs),
                "max_tool_calls" => out.add(set, "/max_tool_calls", Control::MaxToolCalls),
                "background" => out.add(
                    set && *value != Value::Bool(false),
                    "/background",
                    Control::Field,
                ),
                "truncation" => {
                    out.add(set && value != "disabled", "/truncation", Control::Field);
                }
                "context_management" => out.add(set, "/context_management", Control::Field),
                "user" => out.add(set, "/user", Control::Field),
                "safety_identifier" => out.add(set, "/safety_identifier", Control::Field),
                "prompt_cache_key" => out.add(set, "/prompt_cache_key", Control::Field),
                "prompt_cache_retention" => {
                    out.add(set, "/prompt_cache_retention", Control::Field);
                }
                _ => out.unrecognized(name, value),
            }
        }
        out
    }

    pub(crate) fn from_anthropic(request: &anthropic::Request) -> Self {
        let mut out = Self::default();
        out.add(
            request.temperature.is_some(),
            "/temperature",
            Control::Temperature,
        );
        out.add(request.top_p.is_some(), "/top_p", Control::TopP);
        out.add(
            request.top_k.is_some_and(|k| k > 0),
            "/top_k",
            Control::TopK,
        );
        let config = request.extra.get("output_config");
        if let Some(thinking) = request.thinking.as_ref().filter(|v| value_nonempty(v)) {
            let off = thinking["type"] == "disabled";
            out.add(true, "/thinking", Control::Reasoning { off });
        } else if config.is_some_and(|config| value_nonempty(&config["effort"])) {
            let control = Control::Reasoning { off: false };
            out.add(true, "/output_config/effort", control);
        }
        out.add(
            sets_output_format(config.and_then(|config| config.get("format"))),
            "/output_config/format",
            Control::OutputFormat,
        );
        out.metadata(request.metadata.as_ref());
        for (name, value) in &request.extra {
            let set = value_nonempty(value);
            match name.as_str() {
                // Carried, rejected, handled above or part of the transport.
                "output_config"
                | "parallel_tool_calls"
                | "mcp_servers"
                | "container"
                | "anthropic_version" => {}
                "service_tier" => out.service_tier(value.as_str()),
                "output_format" => out.add(
                    sets_output_format(Some(value)),
                    "/output_format",
                    Control::OutputFormat,
                ),
                "cache_control" => out.add(set, "/cache_control", Control::Field),
                "context_management" => out.add(set, "/context_management", Control::Field),
                "inference_geo" => out.add(set, "/inference_geo", Control::Field),
                "speed" => out.add(set, "/speed", Control::Field),
                _ => out.unrecognized(name, value),
            }
        }
        out
    }

    pub(crate) fn from_gemini(request: &gemini::Request) -> Self {
        let mut out = Self::default();
        for (name, value) in &request.extra {
            match name.as_str() {
                // The model is resolved separately. Cached content is rejected.
                "model" | "cachedContent" => {}
                "labels" => out.add(value_nonempty(value), "/labels", Control::Field),
                _ => out.unrecognized(name, value),
            }
        }
        let Some(config) = &request.generation_config else {
            return out;
        };
        out.add(
            config.temperature.is_some(),
            "/generationConfig/temperature",
            Control::Temperature,
        );
        out.add(
            config.top_p.is_some(),
            "/generationConfig/topP",
            Control::TopP,
        );
        out.add(
            config.top_k.is_some_and(|k| k > 0),
            "/generationConfig/topK",
            Control::TopK,
        );
        if let Some(thinking) = &config.thinking_config {
            let off = thinking.thinking_budget == Some(0) && thinking.thinking_level.is_none();
            let control = Control::Reasoning { off };
            out.add(true, "/generationConfig/thinkingConfig", control);
        }
        out.add(
            config
                .response_mime_type
                .as_deref()
                .is_some_and(|mime| !matches!(mime.trim(), "" | "text/plain")),
            "/generationConfig/responseMimeType",
            Control::OutputFormat,
        );
        for (name, value) in &config.extra {
            let set = value_nonempty(value);
            match name.as_str() {
                "presencePenalty" => out.add(
                    nonzero(value),
                    "/generationConfig/presencePenalty",
                    Control::PresencePenalty,
                ),
                "frequencyPenalty" => out.add(
                    nonzero(value),
                    "/generationConfig/frequencyPenalty",
                    Control::FrequencyPenalty,
                ),
                "seed" => out.add(set, "/generationConfig/seed", Control::Field),
                "logprobs" => out.add(set, "/generationConfig/logprobs", Control::Field),
                "responseLogprobs" => out.add(
                    set && *value != Value::Bool(false),
                    "/generationConfig/responseLogprobs",
                    Control::Field,
                ),
                "responseModalities" => out.add(
                    value
                        .as_array()
                        .is_some_and(|modes| modes.iter().any(|mode| mode != "TEXT")),
                    "/generationConfig/responseModalities",
                    Control::Field,
                ),
                "mediaResolution" => {
                    out.add(set, "/generationConfig/mediaResolution", Control::Field);
                }
                "speechConfig" => out.add(set, "/generationConfig/speechConfig", Control::Field),
                "imageConfig" => out.add(set, "/generationConfig/imageConfig", Control::Field),
                _ => out.unrecognized(name, value),
            }
        }
        out
    }
}

/// The last pointer segment, which is the field's name on its own wire.
pub(crate) fn field_name(path: &'static str) -> &'static str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Compare the surviving metadata with the count the client supplied.
pub(crate) fn carries_metadata(metadata: Option<&Value>, entries: usize) -> bool {
    metadata
        .and_then(Value::as_object)
        .is_some_and(|metadata| metadata_entries(metadata) == entries)
}

fn metadata_entries(metadata: &Map<String, Value>) -> usize {
    metadata.values().filter(|value| !value.is_null()).count()
}

fn sets_output_format(format: Option<&Value>) -> bool {
    format.is_some_and(|format| value_nonempty(format) && format["type"] != "text")
}

fn nonzero(value: &Value) -> bool {
    value_nonempty(value) && value.as_f64() != Some(0.0)
}

fn positive(value: &Value) -> bool {
    value.as_i64().is_some_and(|value| value > 0)
}
