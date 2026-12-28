//! Shared tool-catalog lowering and `tool_choice` resolution over
//! [`super::IrRequest`].

use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde_json::{Value, json};

use crate::{
    Dialect, DialectError, Result,
    diagnostics::ConversionCode,
    ir::{
        CUSTOM_TOOL_INPUT_SCHEMA, IrAllowedToolsMode, IrCustomToolFormat, IrRequest,
        IrToolCallKind, IrToolChoice, IrToolKind, IrToolSelector, RestoredResponsesTool,
        ReturnContext, TOOL_SEARCH_PROXY_NAME, TOOL_SEARCH_PROXY_SCHEMA,
        flatten_namespace_tool_name, validate::rejected,
    },
};
/// Lowered function-level declaration ready for target encoding.
#[derive(Clone, Debug)]
pub(crate) struct LoweredTool {
    pub flat_name: String,
    pub kind: LoweredToolKind,
    pub description: Option<String>,
    pub parameters: Option<Value>,
    pub strict: Option<bool>,
    pub cache_control: Option<Value>,
}

#[derive(Clone, Debug)]
pub(crate) enum LoweredToolKind {
    Function,
    WebSearch,
}

/// Resolved outbound tool choice after validating selectors against the full
/// materialized catalog and computing any `AllowedTools` declaration filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedToolChoice {
    Auto,
    None,
    Required,
    Function(String),
}

#[derive(Clone, Debug)]
struct CatalogEntry {
    kind: IrToolCallKind,
    name: String,
    namespace: Option<String>,
}

/// Lower the full materialized `ir.tools` catalog to flat function tools,
/// populate `ReturnContext.responses_client_tools` when `ir.source ==
/// OpenAiResponses`, and prepare a validator for `tool_choice`.
pub(crate) struct ToolCatalog {
    pub tools: Vec<LoweredTool>,
    entries: BTreeMap<String, CatalogEntry>,
}

impl ToolCatalog {
    pub(crate) fn lower(
        ir: &IrRequest,
        preserve_web_search: bool,
        return_context: &mut ReturnContext,
    ) -> Result<Self> {
        let mut declared_names = HashSet::new();
        for tool in &ir.tools {
            match &tool.kind {
                IrToolKind::Function {
                    name,
                    namespace: None,
                    ..
                }
                | IrToolKind::Custom { name, .. } => {
                    let trimmed = name.trim();
                    if !trimmed.is_empty() && !declared_names.insert(trimmed.to_owned()) {
                        return Err(DialectError::UnexpectedShape(
                            "duplicate Responses tool name cannot be represented by the fallback",
                        ));
                    }
                }
                _ => {}
            }
        }

        let record_responses = ir.source == Dialect::OpenAiResponses;
        let mut lowered = Vec::new();
        let mut entries = BTreeMap::new();
        let mut tool_search_declared = false;

        for tool in &ir.tools {
            let cache_control = tool.cache_control.clone();
            match &tool.kind {
                IrToolKind::Function {
                    name,
                    namespace,
                    description,
                    parameters,
                    strict,
                } => {
                    let trimmed = name.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let flat_name = match namespace.as_deref() {
                        Some(ns) => {
                            let flat = flatten_namespace_tool_name(ns, trimmed);
                            if declared_names.contains(&flat) || entries.contains_key(&flat) {
                                return Err(DialectError::UnexpectedShape(
                                    "namespace tool flattens to a conflicting name",
                                ));
                            }
                            if record_responses {
                                return_context.insert_responses_tool(
                                    flat.clone(),
                                    RestoredResponsesTool::Function {
                                        name: trimmed.to_owned(),
                                        namespace: Some(ns.to_owned()),
                                    },
                                )?;
                            }
                            flat
                        }
                        None => {
                            if entries.contains_key(trimmed) {
                                return Err(DialectError::UnexpectedShape(
                                    "Responses tools flatten to a conflicting name",
                                ));
                            }
                            trimmed.to_owned()
                        }
                    };
                    entries.insert(
                        flat_name.clone(),
                        CatalogEntry {
                            kind: IrToolCallKind::Function,
                            name: trimmed.to_owned(),
                            namespace: namespace.clone(),
                        },
                    );
                    lowered.push(LoweredTool {
                        flat_name,
                        kind: LoweredToolKind::Function,
                        description: description.clone(),
                        parameters: parameters.clone(),
                        strict: *strict,
                        cache_control,
                    });
                }
                IrToolKind::Custom {
                    name,
                    description,
                    format,
                    strict,
                } => {
                    let trimmed = name.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if entries.contains_key(trimmed) {
                        return Err(DialectError::UnexpectedShape(
                            "Responses tools flatten to a conflicting name",
                        ));
                    }
                    let effective_description = match format {
                        IrCustomToolFormat::Grammar { syntax, definition } => {
                            let base = description.as_deref().unwrap_or_default();
                            Some(format!(
                                "{base}\n\nSupply the complete tool input as the input string. Follow this {syntax} grammar:\n{definition}"
                            ))
                        }
                        _ => description.clone(),
                    };
                    let parameters: Value = serde_json::from_str(CUSTOM_TOOL_INPUT_SCHEMA)
                        .map_err(|_| DialectError::Serialize)?;
                    if record_responses {
                        return_context.insert_responses_tool(
                            trimmed.to_owned(),
                            RestoredResponsesTool::Custom {
                                name: trimmed.to_owned(),
                            },
                        )?;
                    }
                    entries.insert(
                        trimmed.to_owned(),
                        CatalogEntry {
                            kind: IrToolCallKind::Custom,
                            name: trimmed.to_owned(),
                            namespace: None,
                        },
                    );
                    lowered.push(LoweredTool {
                        flat_name: trimmed.to_owned(),
                        kind: LoweredToolKind::Function,
                        description: effective_description,
                        parameters: Some(parameters),
                        strict: *strict,
                        cache_control,
                    });
                }
                IrToolKind::ToolSearch { .. } => {
                    if declared_names.contains(TOOL_SEARCH_PROXY_NAME) {
                        return Err(DialectError::UnexpectedShape(
                            "tool_search conflicts with a declared tool",
                        ));
                    }
                    if tool_search_declared {
                        continue;
                    }
                    tool_search_declared = true;
                    let parameters: Value = serde_json::from_str(TOOL_SEARCH_PROXY_SCHEMA)
                        .map_err(|_| DialectError::Serialize)?;
                    if record_responses {
                        return_context.insert_responses_tool(
                            TOOL_SEARCH_PROXY_NAME.to_owned(),
                            RestoredResponsesTool::ToolSearch,
                        )?;
                    }
                    entries.insert(
                        TOOL_SEARCH_PROXY_NAME.to_owned(),
                        CatalogEntry {
                            kind: IrToolCallKind::ToolSearch,
                            name: TOOL_SEARCH_PROXY_NAME.to_owned(),
                            namespace: None,
                        },
                    );
                    lowered.push(LoweredTool {
                        flat_name: TOOL_SEARCH_PROXY_NAME.to_owned(),
                        kind: LoweredToolKind::Function,
                        description: Some(
                            "Search and load Codex tools, plugins, connectors, and MCP namespaces for the current task."
                                .to_owned(),
                        ),
                        parameters: Some(parameters),
                        strict: None,
                        cache_control,
                    });
                }
                IrToolKind::WebSearch { .. } if preserve_web_search => {
                    lowered.push(LoweredTool {
                        flat_name: String::new(),
                        kind: LoweredToolKind::WebSearch,
                        description: None,
                        parameters: None,
                        strict: None,
                        cache_control,
                    });
                }
                IrToolKind::WebSearch { .. } | IrToolKind::Unsupported { .. } => {}
            }
        }

        Ok(Self {
            tools: lowered,
            entries,
        })
    }

    /// Resolve `choice` against the full catalog and return `(allowed_filter,
    /// resolved_choice)`. Callers MUST apply `allowed_filter` to outbound tool
    /// declarations only AFTER history calls/arguments have used the full
    /// catalog and `ReturnContext`.
    pub(crate) fn resolve_choice(
        &self,
        choice: Option<&IrToolChoice>,
        from: Dialect,
        target: Dialect,
    ) -> Result<(Option<BTreeSet<String>>, Option<ResolvedToolChoice>)> {
        let Some(choice) = choice else {
            return Ok((None, None));
        };
        let invalid =
            |path: &str| rejected(from, target, path, ConversionCode::UnsupportedToolSelection);
        match choice {
            IrToolChoice::Invalid { source_path } => Err(invalid(source_path)),
            IrToolChoice::WebSearch => Err(invalid("tool_choice")),
            IrToolChoice::Auto => {
                let has_any = !self.tools.is_empty();
                Ok((None, has_any.then_some(ResolvedToolChoice::Auto)))
            }
            IrToolChoice::None => Ok((None, Some(ResolvedToolChoice::None))),
            IrToolChoice::Required => {
                if self.entries.is_empty() {
                    return Err(invalid("tool_choice"));
                }
                Ok((None, Some(ResolvedToolChoice::Required)))
            }
            IrToolChoice::Specific(selector) => {
                let flat = self.match_selector(selector, from, target)?;
                Ok((None, Some(ResolvedToolChoice::Function(flat))))
            }
            IrToolChoice::AllowedTools {
                mode, selectors, ..
            } => {
                let mut allowed = BTreeSet::new();
                for selector in selectors {
                    allowed.insert(self.match_selector(selector, from, target)?);
                }
                let has_callable = self.tools.iter().any(|tool| {
                    matches!(tool.kind, LoweredToolKind::Function)
                        && allowed.contains(&tool.flat_name)
                });
                if *mode == IrAllowedToolsMode::Required && !has_callable {
                    return Err(invalid("tool_choice"));
                }
                let resolved = match mode {
                    IrAllowedToolsMode::Required => Some(ResolvedToolChoice::Required),
                    IrAllowedToolsMode::Auto => has_callable.then_some(ResolvedToolChoice::Auto),
                };
                Ok((Some(allowed), resolved))
            }
        }
    }

    fn match_selector(
        &self,
        selector: &IrToolSelector,
        from: Dialect,
        target: Dialect,
    ) -> Result<String> {
        let flat = match selector.namespace.as_deref() {
            Some(ns) => flatten_namespace_tool_name(ns, &selector.name),
            None => selector.name.clone(),
        };
        let matches = self.entries.get(&flat).is_some_and(|entry| {
            entry.kind == selector.kind
                && entry.name == selector.name
                && entry.namespace == selector.namespace
        });
        if !matches {
            return Err(rejected(
                from,
                target,
                &selector.source_path,
                ConversionCode::UnsupportedToolSelection,
            ));
        }
        Ok(flat)
    }
}

pub(crate) fn parse_tool_arguments(arguments: &str) -> Result<Value> {
    if arguments.trim().is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(arguments)
        .map_err(|_| DialectError::UnexpectedShape("function_call.arguments are invalid JSON"))
}
