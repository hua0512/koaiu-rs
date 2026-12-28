//! Target-capability semantic loss validation over [`super::IrRequest`].

use std::collections::HashSet;

use crate::{
    Dialect, DialectError, Result,
    diagnostics::{ConversionCode, ConversionDiagnostic},
    ir::{
        IrCallSignature, IrContentPart, IrCustomToolFormat, IrInputItem, IrMedia, IrMediaKind,
        IrMediaSource, IrNativeHistoryKind, IrOutputFormat, IrReasoningReplay, IrRequest, IrRole,
        IrTool, IrToolCallKind, IrToolKind, IrToolResultContent, value_nonempty,
    },
};
/// Validate `ir` against `target`'s execution capabilities, failing closed
/// with a typed [`DialectError::SemanticLoss`] when semantic fidelity would be
/// lost. Presentation-only fields unsupported by `target` are silently omitted.
pub(crate) fn validate_request(
    ir: &IrRequest,
    target: Dialect,
    options: &crate::ir::RequestOptions,
) -> Result<()> {
    let from = ir.source;

    if let Some((path, code)) = &ir.extra_controls.deferred_rejection {
        return Err(rejected(from, target, path, *code));
    }
    if ir.extra_controls.conversation {
        return Err(rejected(
            from,
            target,
            "/conversation",
            ConversionCode::UnresolvedHistory,
        ));
    }
    if ir.extra_controls.mcp_servers {
        return Err(rejected(
            from,
            target,
            "/mcp_servers",
            ConversionCode::UnsupportedTool,
        ));
    }
    if ir.extra_controls.container {
        return Err(rejected(
            from,
            target,
            "/container",
            ConversionCode::UnsupportedControl,
        ));
    }
    if ir.extra_controls.prompt_template {
        return Err(rejected(
            from,
            target,
            "/prompt",
            ConversionCode::UnsupportedControl,
        ));
    }
    if let Some(stops) = &ir.sampling.stop_sequences
        && !accepts_stops(target, stops.len())
        && !(options.emulate_stop_sequences
            && ir.tools.is_empty()
            && ir.web_search.is_none()
            && matches!(ir.output_format, None | Some(IrOutputFormat::Text))
            && !ir.openai_controls.include_output_logprobs
            && ir.sampling.candidate_count.unwrap_or(1) == 1
            && stops.len() <= 16
            && stops.iter().all(|s| !s.is_empty() && s.len() <= 256))
    {
        let path = match from {
            Dialect::GeminiGenerateContent => "/generationConfig/stopSequences",
            Dialect::AnthropicMessages => "/stop_sequences",
            _ => "/stop",
        };
        return Err(rejected(
            from,
            target,
            path,
            ConversionCode::UnsupportedControl,
        ));
    }
    if matches!(
        target,
        Dialect::AnthropicMessages | Dialect::OpenAiResponses
    ) && ir.sampling.candidate_count.is_some_and(|n| n > 1)
    {
        return Err(rejected(
            from,
            target,
            "/generationConfig/candidateCount",
            ConversionCode::UnsupportedControl,
        ));
    }

    if target == Dialect::GeminiGenerateContent {
        if ir.sampling.max_tool_calls.is_some() {
            return Err(rejected(
                from,
                target,
                "/max_tool_calls",
                ConversionCode::UnsupportedControl,
            ));
        }
        if ir.sampling.parallel_tool_calls == Some(false) {
            return Err(rejected(
                from,
                target,
                "/parallel_tool_calls",
                ConversionCode::UnsupportedControl,
            ));
        }
    }

    validate_output_format(ir.output_format.as_ref(), from, target)?;

    for tool in &ir.tools {
        validate_tool(tool, from, target)?;
    }

    let mut gemini_calls = HashSet::new();
    for item in &ir.items {
        validate_item(item, from, target, options, &mut gemini_calls)?;
    }

    Ok(())
}

fn accepts_stops(target: Dialect, count: usize) -> bool {
    match target {
        Dialect::OpenAiResponses => false,
        Dialect::OpenAiChatCompletions => count <= 4,
        Dialect::GeminiGenerateContent => count <= 5,
        _ => true,
    }
}

/// Called after validation. Never weaken a control whose loss was rejected.
pub(crate) fn adapt_controls(
    ir: &mut IrRequest,
    target: Dialect,
    facts: &super::facts::ModelFacts,
    context: &mut super::ReturnContext,
) {
    let source = ir.source;
    if ir
        .sampling
        .stop_sequences
        .as_ref()
        .is_some_and(|stops| !accepts_stops(target, stops.len()))
    {
        context.local_stops = ir.sampling.stop_sequences.take().map(Into::into);
        tracing::debug!(
            ?source,
            ?target,
            "enforcing stop sequences on translated output"
        );
    }
    let omitted = |field: &'static str| {
        tracing::debug!(
            ?source,
            ?target,
            field,
            "omitted unsupported sampling preference"
        );
    };
    if facts.sampling_controls == Some(false) {
        let sampling = &mut ir.sampling;
        sampling.temperature = None;
        sampling.top_p = None;
        sampling.top_k = None;
        sampling.presence_penalty = None;
        sampling.frequency_penalty = None;
    }
    if target == Dialect::AnthropicMessages && ir.sampling.max_tokens.is_none() {
        ir.sampling.max_tokens = facts
            .max_output_tokens
            .map(|limit| u32::try_from(limit).unwrap_or(u32::MAX));
    }
    if matches!(
        target,
        Dialect::OpenAiChatCompletions | Dialect::OpenAiResponses
    ) && ir.sampling.top_k.take().is_some()
    {
        omitted("top_k");
    }
    if !matches!(
        target,
        Dialect::OpenAiChatCompletions | Dialect::GeminiGenerateContent
    ) {
        for (field, value) in [
            ("presence_penalty", ir.sampling.presence_penalty.take()),
            ("frequency_penalty", ir.sampling.frequency_penalty.take()),
        ] {
            if value.is_some_and(|v| v != 0.0) {
                omitted(field);
            }
        }
    }
    if source == Dialect::OpenAiChatCompletions
        && ir
            .openai_controls
            .passthrough_extra
            .remove("logit_bias")
            .as_ref()
            .is_some_and(value_nonempty)
    {
        omitted("logit_bias");
    }
}

fn validate_output_format(
    format: Option<&IrOutputFormat>,
    from: Dialect,
    target: Dialect,
) -> Result<()> {
    let Some(format) = format else {
        return Ok(());
    };
    match format {
        IrOutputFormat::Text => Ok(()),
        IrOutputFormat::JsonObject => {
            if target == Dialect::AnthropicMessages {
                return Err(rejected(
                    from,
                    target,
                    "/text/format",
                    ConversionCode::UnsupportedControl,
                ));
            }
            Ok(())
        }
        IrOutputFormat::JsonSchema { schema, .. } => {
            if matches!(
                target,
                Dialect::AnthropicMessages | Dialect::GeminiGenerateContent
            ) && !schema.is_object()
            {
                return Err(rejected(
                    from,
                    target,
                    "/text/format/schema",
                    ConversionCode::InvalidRequest,
                ));
            }
            Ok(())
        }
        IrOutputFormat::Invalid { source_path, code } => {
            if matches!(
                target,
                Dialect::AnthropicMessages | Dialect::GeminiGenerateContent
            ) {
                return Err(rejected(from, target, source_path, *code));
            }
            Ok(())
        }
    }
}

fn validate_tool(tool: &IrTool, from: Dialect, target: Dialect) -> Result<()> {
    let path = tool.source_path.as_str();
    if tool.invalid_strict {
        return Err(rejected(
            from,
            target,
            format!("{path}/strict"),
            ConversionCode::InvalidRequest,
        ));
    }
    if tool.has_server_callers {
        return Err(rejected(
            from,
            target,
            format!("{path}/allowed_callers"),
            ConversionCode::UnsupportedControl,
        ));
    }

    match &tool.kind {
        IrToolKind::Function { name, strict, .. } => {
            if name.trim().is_empty() {
                return Err(rejected(
                    from,
                    target,
                    format!("{path}/name"),
                    ConversionCode::InvalidRequest,
                ));
            }
            if target == Dialect::GeminiGenerateContent && *strict == Some(true) {
                return Err(rejected(
                    from,
                    target,
                    format!("{path}/strict"),
                    ConversionCode::UnsupportedControl,
                ));
            }
            Ok(())
        }
        IrToolKind::Custom {
            name,
            format,
            strict,
            ..
        } => {
            if name.trim().is_empty() {
                return Err(rejected(
                    from,
                    target,
                    format!("{path}/name"),
                    ConversionCode::InvalidRequest,
                ));
            }
            if target == Dialect::GeminiGenerateContent && *strict == Some(true) {
                return Err(rejected(
                    from,
                    target,
                    format!("{path}/strict"),
                    ConversionCode::UnsupportedControl,
                ));
            }
            if *format == IrCustomToolFormat::Unsupported {
                return Err(rejected(
                    from,
                    target,
                    format!("{path}/format"),
                    ConversionCode::UnsupportedControl,
                ));
            }
            Ok(())
        }
        IrToolKind::ToolSearch {
            execution_is_client,
        } => {
            if *execution_is_client {
                Ok(())
            } else {
                Err(rejected(
                    from,
                    target,
                    path,
                    ConversionCode::UnsupportedTool,
                ))
            }
        }
        IrToolKind::WebSearch { raw } => match target {
            Dialect::AnthropicMessages | Dialect::OpenAiResponses => Ok(()),
            Dialect::GeminiGenerateContent => {
                if crate::web_search::plain_google_search(raw) {
                    Ok(())
                } else {
                    Err(rejected(
                        from,
                        target,
                        path,
                        ConversionCode::UnsupportedTool,
                    ))
                }
            }
            Dialect::OpenAiChatCompletions => {
                Err(DialectError::UnsupportedTool { dialect: target })
            }
            _ => Err(rejected(
                from,
                target,
                path,
                ConversionCode::UnsupportedTool,
            )),
        },
        IrToolKind::Unsupported {
            invalid_shape,
            invalid_field,
            ..
        } => {
            let err_path = match invalid_field {
                Some(field) => format!("{path}/{field}"),
                None => path.to_owned(),
            };
            let code = if *invalid_shape {
                ConversionCode::InvalidRequest
            } else {
                ConversionCode::UnsupportedTool
            };
            Err(rejected(from, target, err_path, code))
        }
    }
}

fn validate_item(
    item: &IrInputItem,
    from: Dialect,
    target: Dialect,
    options: &crate::ir::RequestOptions,
    gemini_calls: &mut HashSet<String>,
) -> Result<()> {
    match item {
        IrInputItem::NativeHistory { kind, source_path } => match kind {
            IrNativeHistoryKind::ItemReference
            | IrNativeHistoryKind::WebSearchCall
            | IrNativeHistoryKind::Compaction => Err(rejected(
                from,
                target,
                source_path,
                ConversionCode::UnresolvedHistory,
            )),
            IrNativeHistoryKind::CompactionBlock
            | IrNativeHistoryKind::McpToolUse
            | IrNativeHistoryKind::McpToolResult
            | IrNativeHistoryKind::ContainerUpload => Err(rejected(
                from,
                target,
                source_path,
                ConversionCode::UnresolvedHistory,
            )),
            IrNativeHistoryKind::ServerToolUse
            | IrNativeHistoryKind::WebSearchToolResult
            | IrNativeHistoryKind::RedactedThinking => Err(rejected(
                from,
                target,
                "/messages",
                ConversionCode::UnresolvedHistory,
            )),
            IrNativeHistoryKind::UnsupportedResponsesItem => {
                if target == Dialect::GeminiGenerateContent {
                    Err(rejected(
                        from,
                        target,
                        source_path,
                        ConversionCode::UnsupportedContent,
                    ))
                } else {
                    Ok(())
                }
            }
        },
        IrInputItem::Reasoning(reasoning) => {
            use super::ReplayIssue;
            if let Some(issue) = &reasoning.replay_issue {
                let field = match issue {
                    ReplayIssue::Native(_) if options.may_omit_signatures() => None,
                    ReplayIssue::Native(field) | ReplayIssue::Invalid(field) => Some(field),
                };
                if let Some(field) = field {
                    return Err(rejected(
                        from,
                        target,
                        format!("{}/{field}", reasoning.source_path),
                        ConversionCode::UnresolvedHistory,
                    ));
                }
            }
            if let Some(replay) = &reasoning.replay {
                let path = reasoning
                    .replay_path
                    .as_deref()
                    .unwrap_or(&reasoning.source_path);
                match replay {
                    IrReasoningReplay::GeminiSignature(_) => {
                        if target != Dialect::GeminiGenerateContent
                            && !options.strips_foreign_replay()
                        {
                            return Err(rejected(
                                from,
                                target,
                                path,
                                ConversionCode::UnresolvedHistory,
                            ));
                        }
                    }
                    IrReasoningReplay::ChatDetails(details) => {
                        if target != Dialect::OpenAiChatCompletions
                            && !options.strips_foreign_replay()
                        {
                            crate::reasoning::validate_reasoning_details(
                                details,
                                options.reasoning_text_limit,
                            )?;
                        }
                        if target == Dialect::GeminiGenerateContent
                            && value_nonempty(details)
                            && !options.strips_foreign_replay()
                        {
                            return Err(rejected(
                                from,
                                target,
                                path,
                                ConversionCode::UnresolvedHistory,
                            ));
                        }
                    }
                    IrReasoningReplay::AnthropicSignature(_)
                    | IrReasoningReplay::ResponsesEncrypted(_) => {}
                }
            }
            Ok(())
        }
        IrInputItem::ToolCall(call) => {
            if call.kind == IrToolCallKind::ToolSearch && !call.execution_is_client {
                return Err(rejected(
                    from,
                    target,
                    format!("{}/execution", call.source_path),
                    ConversionCode::UnresolvedHistory,
                ));
            }
            match &call.thought_signature {
                Some(IrCallSignature::InvalidCarrier { source_path }) => {
                    return Err(rejected(
                        from,
                        target,
                        source_path,
                        ConversionCode::UnresolvedHistory,
                    ));
                }
                Some(IrCallSignature::Gemini(_))
                    if target != Dialect::GeminiGenerateContent
                        && !options.strips_foreign_replay() =>
                {
                    let path = call
                        .thought_signature_path
                        .clone()
                        .unwrap_or_else(|| format!("{}/thought_signature", call.source_path));
                    return Err(rejected(
                        from,
                        target,
                        path,
                        ConversionCode::UnresolvedHistory,
                    ));
                }
                _ => {}
            }
            if target == Dialect::GeminiGenerateContent {
                if call.call_id.is_empty() {
                    let path = if call.kind == IrToolCallKind::Function {
                        call.source_path.clone()
                    } else {
                        format!("{}/call_id", call.source_path)
                    };
                    return Err(rejected(from, target, path, ConversionCode::InvalidRequest));
                }
                if call.kind == IrToolCallKind::Function && call.name.is_empty() {
                    return Err(rejected(
                        from,
                        target,
                        &call.source_path,
                        ConversionCode::InvalidRequest,
                    ));
                }
                if !gemini_calls.insert(call.call_id.clone()) {
                    return Err(rejected(
                        from,
                        target,
                        format!("{}/call_id", call.source_path),
                        ConversionCode::UnresolvedHistory,
                    ));
                }
            }
            Ok(())
        }
        IrInputItem::ToolResult(result) => {
            if result.kind == IrToolCallKind::ToolSearch && !result.execution_is_client {
                return Err(rejected(
                    from,
                    target,
                    format!("{}/execution", result.source_path),
                    ConversionCode::UnresolvedHistory,
                ));
            }
            if target == Dialect::GeminiGenerateContent {
                if result.call_id.is_empty() {
                    return Err(rejected(
                        from,
                        target,
                        format!("{}/call_id", result.source_path),
                        ConversionCode::InvalidRequest,
                    ));
                }
                if !gemini_calls.remove(result.call_id.as_str()) {
                    return Err(rejected(
                        from,
                        target,
                        format!("{}/call_id", result.source_path),
                        ConversionCode::UnresolvedHistory,
                    ));
                }
            }
            if let IrToolResultContent::Parts { parts, .. } = &result.content {
                validate_parts(parts, false, false, from, target)?;
            }
            Ok(())
        }
        IrInputItem::Message {
            role,
            parts,
            source_path,
            ..
        } => {
            if target == Dialect::GeminiGenerateContent && *role == IrRole::Other {
                return Err(rejected(
                    from,
                    target,
                    format!("{source_path}/role"),
                    ConversionCode::UnsupportedContent,
                ));
            }
            let is_system = matches!(role, IrRole::System | IrRole::Developer);
            let role_forbids_media = *role != IrRole::User
                && matches!(
                    target,
                    Dialect::OpenAiChatCompletions | Dialect::AnthropicMessages
                );
            validate_parts(parts, is_system, role_forbids_media, from, target)
        }
    }
}

/// Remove provider-bound reasoning replay material that cannot be consumed by
/// `target` when `RequestOptions::strip_foreign_reasoning` is enabled.
/// Visible message parts and text summaries are retained.
pub(crate) fn strip_foreign_reasoning(ir: &mut IrRequest, target: Dialect) {
    ir.items.retain_mut(|item| match item {
        IrInputItem::Reasoning(reasoning) => {
            let strip = match &reasoning.replay {
                Some(IrReasoningReplay::GeminiSignature(_)) => {
                    target != Dialect::GeminiGenerateContent
                }
                Some(IrReasoningReplay::ChatDetails(_)) => target == Dialect::GeminiGenerateContent,
                _ => false,
            };
            if strip {
                reasoning.replay = None;
                reasoning.replay_path = None;
            }
            reasoning.replay.is_some()
                || reasoning
                    .summary
                    .as_deref()
                    .is_some_and(|text| !text.is_empty())
        }
        IrInputItem::ToolCall(call) => {
            if target != Dialect::GeminiGenerateContent
                && matches!(call.thought_signature, Some(IrCallSignature::Gemini(_)))
            {
                call.thought_signature = None;
                call.thought_signature_path = None;
            }
            true
        }
        _ => true,
    });
}

fn validate_parts(
    parts: &[IrContentPart],
    is_system: bool,
    role_forbids_media: bool,
    from: Dialect,
    target: Dialect,
) -> Result<()> {
    for part in parts {
        match part {
            IrContentPart::Text { .. } => {}
            IrContentPart::Media(media) => {
                if role_forbids_media {
                    return Err(rejected(
                        from,
                        target,
                        &media.source_path,
                        ConversionCode::UnsupportedContent,
                    ));
                }
                validate_media(media, is_system, from, target)?;
            }
            IrContentPart::Unsupported { source_path } => {
                if target == Dialect::GeminiGenerateContent {
                    return Err(rejected(
                        from,
                        target,
                        source_path,
                        ConversionCode::UnsupportedContent,
                    ));
                }
            }
        }
    }
    Ok(())
}

fn validate_media(media: &IrMedia, is_system: bool, from: Dialect, target: Dialect) -> Result<()> {
    match target {
        Dialect::AnthropicMessages => {
            if matches!(media.source, IrMediaSource::ProviderFileId { .. }) {
                return Err(rejected(
                    from,
                    target,
                    format!("{}/file_id", media.source_path),
                    ConversionCode::UnsupportedContent,
                ));
            }
            if matches!(media.kind, IrMediaKind::Audio { .. } | IrMediaKind::Video) {
                return Err(rejected(
                    from,
                    target,
                    &media.source_path,
                    ConversionCode::UnsupportedContent,
                ));
            }
            Ok(())
        }
        Dialect::OpenAiChatCompletions => {
            if matches!(media.source, IrMediaSource::ProviderFileId { .. })
                && !(from == Dialect::OpenAiResponses
                    && matches!(media.kind, IrMediaKind::Document { .. }))
            {
                return Err(rejected(
                    from,
                    target,
                    format!("{}/file_id", media.source_path),
                    ConversionCode::UnsupportedContent,
                ));
            }
            if matches!(media.kind, IrMediaKind::Video)
                || matches!(
                    (&media.kind, &media.source),
                    (IrMediaKind::Audio { .. }, IrMediaSource::RemoteUrl { .. })
                )
            {
                return Err(rejected(
                    from,
                    target,
                    &media.source_path,
                    ConversionCode::UnsupportedContent,
                ));
            }
            Ok(())
        }
        Dialect::OpenAiResponses => {
            if matches!(media.source, IrMediaSource::ProviderFileId { .. })
                && from != Dialect::OpenAiChatCompletions
            {
                return Err(rejected(
                    from,
                    target,
                    format!("{}/file_id", media.source_path),
                    ConversionCode::UnsupportedContent,
                ));
            }
            if matches!(media.kind, IrMediaKind::Audio { .. } | IrMediaKind::Video) {
                return Err(rejected(
                    from,
                    target,
                    &media.source_path,
                    ConversionCode::UnsupportedContent,
                ));
            }
            Ok(())
        }
        Dialect::GeminiGenerateContent => {
            if is_system {
                return Err(rejected(
                    from,
                    target,
                    &media.source_path,
                    ConversionCode::UnsupportedContent,
                ));
            }
            let supported = match (&media.kind, &media.source) {
                (
                    IrMediaKind::Image { .. } | IrMediaKind::Audio { .. } | IrMediaKind::Video,
                    IrMediaSource::InlineBase64 { media_type, data },
                ) => {
                    !crate::dialects::gemini::codec::normalize_gemini_inline_mime(media_type)
                        .is_empty()
                        && !data.is_empty()
                }
                (
                    IrMediaKind::Document { .. },
                    IrMediaSource::InlineBase64 { media_type, data },
                ) => {
                    !data.is_empty()
                        && crate::dialects::gemini::codec::is_gemini_supported_document_mime(
                            media_type,
                        )
                }
                (_, IrMediaSource::RemoteUrl { url }) => {
                    crate::dialects::gemini::codec::remote_media_uri_is_supported(url)
                }
                (_, IrMediaSource::ProviderFileId { .. } | IrMediaSource::Invalid { .. }) => false,
            };
            if !supported {
                return Err(rejected(
                    from,
                    target,
                    &media.source_path,
                    ConversionCode::UnsupportedContent,
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

pub(super) fn rejected(
    from: Dialect,
    to: Dialect,
    path: impl Into<String>,
    code: ConversionCode,
) -> DialectError {
    ConversionDiagnostic::rejected(from, to, path, code).into()
}
