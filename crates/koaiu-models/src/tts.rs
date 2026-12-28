//! Speech synthesis, transcription and realtime audio model recognition.

/// Whether `model` is a Gemini / Vertex AI text-to-speech SKU.
#[must_use]
pub fn is_gemini_tts_model(model: &str) -> bool {
    let lower = crate::ingress::lowercase(model.trim());
    let segment = lower.rsplit('/').next().unwrap_or(&lower);
    segment.starts_with("gemini-") && (segment.ends_with("-tts") || segment.contains("-tts-"))
}

/// Whether `model` is a MiniMax text-to-speech SKU (`speech-02-*`, `speech-2.*`).
#[must_use]
fn is_minimax_tts_model(segment: &str) -> bool {
    segment.starts_with("speech-01")
        || segment.starts_with("speech-02")
        || segment.starts_with("speech-2.")
}

/// Whether `model` is a DashScope REST Qwen-Audio / Qwen-TTS SKU.
#[must_use]
fn is_dashscope_tts_model(segment: &str) -> bool {
    segment == "qwen-tts"
        || segment.starts_with("qwen-tts-")
        || segment.starts_with("qwen3-tts")
        || (segment.starts_with("qwen-audio") && segment.contains("-tts"))
}

/// Whether `model` is a Volcengine Doubao Speech TTS SKU.
#[must_use]
fn is_volcengine_tts_model(segment: &str) -> bool {
    segment.starts_with("seed-tts-")
        || segment.starts_with("seed-icl-")
        || segment.starts_with("volc-tts")
        || segment.starts_with("doubao-tts")
}

/// Models whose sole public operation is text-to-speech.
#[must_use]
pub fn is_tts_only_model(model: &str) -> bool {
    let lower = crate::ingress::lowercase(model.trim());
    let segment = lower.rsplit('/').next().unwrap_or(&lower);
    crate::openai::is_tts_model(segment)
        || segment.starts_with("breeze-tts-")
        || segment.starts_with("eleven_")
        || segment.starts_with("eleven-")
        || is_gemini_tts_model(segment)
        || is_minimax_tts_model(segment.trim())
        || is_dashscope_tts_model(segment.trim())
        || is_volcengine_tts_model(segment.trim())
}

/// Whether `model` is an OpenAI speech-to-text SKU.
#[must_use]
pub fn is_openai_stt_model(model: &str) -> bool {
    let lower = crate::ingress::lowercase(model.trim());
    let segment = lower.rsplit('/').next().unwrap_or(&lower);
    segment.starts_with("whisper-")
        || segment == "codex-transcribe"
        || segment == "gpt-4o-transcribe"
        || segment.starts_with("gpt-4o-transcribe-")
        || segment == "gpt-4o-mini-transcribe"
        || segment.starts_with("gpt-4o-mini-transcribe-")
}

/// Whether `model` is an ElevenLabs Scribe speech-to-text SKU.
#[must_use]
pub fn is_elevenlabs_stt_model(model: &str) -> bool {
    let lower = crate::ingress::lowercase(model.trim());
    let segment = lower.rsplit('/').next().unwrap_or(&lower);
    segment.starts_with("scribe_v")
}

/// Whether `model` is a DashScope Qwen-Audio ASR SKU.
#[must_use]
pub fn is_dashscope_stt_model(model: &str) -> bool {
    let lower = crate::ingress::lowercase(model.trim());
    let segment = lower.rsplit('/').next().unwrap_or(&lower);
    segment == "qwen-audio-asr"
        || segment.starts_with("qwen-audio-asr-")
        || segment.starts_with("qwen3-asr")
        || (segment.starts_with("qwen-audio") && segment.contains("-asr"))
        || segment.starts_with("paraformer-")
        || segment.starts_with("fun-asr")
}

/// Models whose sole public operation is speech-to-text transcription/translation.
#[must_use]
pub fn is_stt_only_model(model: &str) -> bool {
    let lower = crate::ingress::lowercase(model.trim());
    let segment = lower.rsplit('/').next().unwrap_or(&lower);
    is_openai_stt_model(segment)
        || is_elevenlabs_stt_model(segment)
        || is_dashscope_stt_model(segment)
        || crate::meta::is_stt_model(segment)
        || segment.contains("whisper")
        || segment.starts_with("voxtral-mini-transcribe")
}

/// Whether `model` is an OpenAI Realtime speech WebSocket model.
#[must_use]
pub fn is_realtime_audio_model(model: &str) -> bool {
    let lower = crate::ingress::lowercase(model.trim());
    let segment = lower.rsplit('/').next().unwrap_or(&lower);
    segment == "gpt-realtime"
        || segment.starts_with("gpt-realtime-")
        || segment == "gpt-live-1-codex"
        || segment.starts_with("gpt-live-")
        || segment.contains("-realtime-")
        || segment.ends_with("-realtime")
}
