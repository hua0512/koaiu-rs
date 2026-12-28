//! Google Generative Language (`generateContent`) ↔ Neutral IR request &
//! buffered response codec.

mod request_in;
mod request_out;
mod response;

use std::borrow::Cow;

use crate::{dialects::gemini, ir::IrUsage};

pub(crate) use request_in::decode_request;
pub(crate) use request_out::encode_request;
pub(crate) use response::{
    decode_response, encode_gemini_usage, encode_response, format_server_side_part,
    gemini_failed_finish_message, gemini_finish_reason_to_status, ir_stop_reason_to_gemini,
};

/// Normalize a media MIME type for Gemini `inlineData.mimeType`.
///
/// Container MIME types reject trailing RFC 2045 parameters such as
/// `;codecs=opus` or `;charset=utf-8`, while raw PCM (`audio/L16`, `audio/pcm`)
/// requires its parameters (`codec=pcm`, `rate=...`) verbatim.
pub(crate) fn normalize_gemini_inline_mime(media_type: &str) -> Cow<'_, str> {
    let trimmed = media_type.trim();
    let Some((raw_base, _params)) = trimmed.split_once(';') else {
        return if trimmed.bytes().any(|byte| byte.is_ascii_uppercase())
            && !trimmed.eq_ignore_ascii_case("audio/l16")
        {
            Cow::Owned(trimmed.to_ascii_lowercase())
        } else {
            Cow::Borrowed(trimmed)
        };
    };
    let base = raw_base.trim();
    if base.eq_ignore_ascii_case("audio/l16") || base.eq_ignore_ascii_case("audio/pcm") {
        return Cow::Borrowed(trimmed);
    }
    if base.bytes().any(|byte| byte.is_ascii_uppercase()) {
        Cow::Owned(base.to_ascii_lowercase())
    } else {
        Cow::Borrowed(base)
    }
}

/// Whether `media_type` is a document MIME type accepted by Gemini `inlineData`.
pub(crate) fn is_gemini_supported_document_mime(media_type: &str) -> bool {
    matches!(
        normalize_gemini_inline_mime(media_type).as_ref(),
        "application/pdf"
            | "text/plain"
            | "text/csv"
            | "text/markdown"
            | "text/html"
            | "application/json"
            | "text/xml"
            | "application/xml"
    )
}
pub(super) fn is_gemini_files_or_youtube_uri(uri: &str) -> bool {
    uri.starts_with("https://generativelanguage.googleapis.com/v1beta/files/")
        || uri.starts_with("https://generativelanguage.googleapis.com/v1/files/")
        || uri.starts_with("https://www.youtube.com/watch")
        || uri.starts_with("https://youtube.com/watch")
        || uri.starts_with("https://www.youtube.com/shorts/")
        || uri.starts_with("https://youtube.com/shorts/")
        || uri.starts_with("https://youtu.be/")
}

/// Whether a URI is accepted by Gemini `fileData` (`http(s)` with known
/// extension, `gs://` with known extension, YouTube URL, or Gemini Files API URI).
pub(crate) fn remote_media_uri_is_supported(uri: &str) -> bool {
    let uri = uri.trim();
    if is_gemini_files_or_youtube_uri(uri) {
        return true;
    }
    (uri.starts_with("https://") || uri.starts_with("http://") || uri.starts_with("gs://"))
        && mime_type_for_uri(uri).is_some()
}

pub(super) fn mime_type_for_uri(uri: &str) -> Option<&'static str> {
    let path = uri.split(['?', '#']).next().unwrap_or(uri);
    let extension = path.rsplit_once('.')?.1.to_ascii_lowercase();
    Some(match extension.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "heic" => "image/heic",
        "heif" => "image/heif",
        "pdf" => "application/pdf",
        "txt" => "text/plain",
        "csv" => "text/csv",
        "md" => "text/markdown",
        "html" | "htm" => "text/html",
        "json" => "application/json",
        "xml" => "application/xml",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "ogg" | "opus" => "audio/ogg",
        "flac" => "audio/flac",
        "aac" => "audio/aac",
        "m4a" => "audio/mp4",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "avi" => "video/x-msvideo",
        "mpeg" | "mpg" => "video/mpeg",
        "mkv" => "video/x-matroska",
        _ => return None,
    })
}
/// Convert Gemini `usageMetadata` into Neutral IR usage counters.
///
/// When `compute_total_fallback` is true (streaming chunks), a missing/zero
/// `totalTokenCount` falls back to `input_tokens + output_tokens`.
pub(in crate::dialects::gemini) fn decode_gemini_usage(
    usage: &gemini::UsageMetadata,
    compute_total_fallback: bool,
) -> IrUsage {
    let input_tokens = usage
        .prompt_token_count
        .saturating_add(usage.tool_use_prompt_token_count);
    let output_tokens = usage
        .candidates_token_count
        .saturating_add(usage.thoughts_token_count);
    let input_image = usage
        .prompt_tokens_details
        .iter()
        .filter(|detail| detail.modality == "IMAGE")
        .fold(0u64, |acc, detail| acc.saturating_add(detail.token_count))
        .min(input_tokens);
    let output_image = usage
        .candidates_tokens_details
        .iter()
        .filter(|detail| detail.modality == "IMAGE")
        .fold(0u64, |acc, detail| acc.saturating_add(detail.token_count))
        .min(usage.candidates_token_count);
    let audio_in = usage
        .prompt_tokens_details
        .iter()
        .filter(|detail| detail.modality == "AUDIO")
        .fold(0u64, |acc, detail| acc.saturating_add(detail.token_count));
    let audio_out = usage
        .candidates_tokens_details
        .iter()
        .filter(|detail| detail.modality == "AUDIO")
        .fold(0u64, |acc, detail| acc.saturating_add(detail.token_count));
    let total_tokens = if usage.total_token_count > 0 {
        Some(usage.total_token_count)
    } else if compute_total_fallback {
        Some(input_tokens.saturating_add(output_tokens))
    } else {
        None
    };
    IrUsage {
        input_tokens,
        output_tokens,
        total_tokens,
        cache_read_tokens: Some(usage.cached_content_token_count),
        cache_creation_tokens: None,
        cache_creation_5m_tokens: 0,
        cache_creation_1h_tokens: 0,
        cache_write_tiers: None,
        reasoning_tokens: Some(usage.thoughts_token_count),
        input_image_tokens: Some(input_image),
        output_image_tokens: Some(output_image),
        audio_input_tokens: (audio_in > 0).then_some(audio_in),
        audio_output_tokens: (audio_out > 0).then_some(audio_out),
        tool_use_prompt_tokens: (usage.tool_use_prompt_token_count > 0)
            .then_some(usage.tool_use_prompt_token_count),
        web_search_requests: None,
        web_fetch_requests: None,
    }
}
