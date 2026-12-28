//! Forward one request and decide what the client should receive.
//!
//! The upstream here is a fixed set of bytes. A real host sends `outbound`
//! and reads the status and body from its own HTTP client.
use std::error::Error;

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, RequestOptions,
    diagnostics::Omission,
    translate::{ConversionOutcome, SourceOutcome},
};

struct Delivered {
    status: u16,
    body: Vec<u8>,
    /// The provider finished the reply and all of it was converted. This does
    /// not show that usage was reported. Bill from usage you have seen.
    complete: bool,
}

fn forward(
    client_body: &Bytes,
    status: u16,
    upstream: &[&str],
) -> Result<Delivered, Box<dyn Error>> {
    let pair = DialectPair {
        client: Dialect::OpenAiChatCompletions,
        upstream: Dialect::GeminiGenerateContent,
    };
    let sent = pair.request_with_options(client_body, &RequestOptions::default())?;

    // An empty body passes through uninspected, so there may be no model.
    let Some(model) = sent.model() else {
        return Err("the request has no body to forward".into());
    };
    // GenerateContent takes the model and the streaming mode from the URL.
    let method = match sent.is_streaming() {
        Some(true) => "streamGenerateContent?alt=sse",
        _ => "generateContent",
    };
    let url = format!("/v1beta/models/{model}:{method}");
    assert_eq!(
        url,
        "/v1beta/models/gemini-3-pro:streamGenerateContent?alt=sse"
    );

    // Decide which losses matter. An empty list means nothing was dropped.
    match sent.omissions() {
        Some(dropped) => assert_eq!(dropped, [Omission::Control("/seed")]),
        None => eprintln!("the body was not inspected, so losses are unknown"),
    }

    let (_outbound, reply) = sent.into_parts();
    if status != 200 {
        let body = Bytes::from(upstream.concat());
        return Ok(Delivered {
            status,
            body: reply.error(status, body).into(),
            complete: false,
        });
    }

    let mut chunks = reply.chunks();
    let mut body = Vec::new();
    for chunk in upstream {
        let output = chunks.push(Bytes::copy_from_slice(chunk.as_bytes()));
        // Deliver valid bytes before looking at the error.
        body.extend_from_slice(&output.bytes);
        if output.error.is_some() {
            break;
        }
    }
    let end = chunks.finish();
    body.extend_from_slice(&end.bytes);
    match end.outcome.source {
        SourceOutcome::Completed => {}
        SourceOutcome::Truncated => eprintln!("the upstream closed the stream early"),
        SourceOutcome::Failed => {
            let kind = chunks.failure().map(|failure| failure.kind);
            eprintln!("the provider reported a failure: {kind:?}");
        }
        other => eprintln!("completion is not known: {other:?}"),
    }
    if end.outcome.conversion == ConversionOutcome::Failed {
        eprintln!("the reply could not be converted completely");
    }
    Ok(Delivered {
        status,
        body,
        complete: end.outcome.succeeded(),
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let request = Bytes::from_static(
        br#"{"model":"gemini-3-pro","stream":true,"seed":7,
            "messages":[{"role":"user","content":"hello"}]}"#,
    );
    let text = "data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\
                \"parts\":[{\"text\":\"hello\"}]}}]}\n\n";
    let stop = "data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\
                \"parts\":[]},\"finishReason\":\"STOP\"}]}\n\n";

    let finished = forward(&request, 200, &[text, stop])?;
    assert!(finished.complete);
    assert!(finished.body.ends_with(b"data: [DONE]\n\n"));

    // Rejected before a URL is built.
    assert!(forward(&Bytes::new(), 200, &[]).is_err());

    // The same text without a terminal is delivered but not complete.
    let cut_short = forward(&request, 200, &[text])?;
    assert!(!cut_short.complete);
    assert!(String::from_utf8_lossy(&cut_short.body).contains("hello"));

    let limited = r#"{"error":{"code":429,"message":"slow down","status":"RESOURCE_EXHAUSTED"}}"#;
    let refused = forward(&request, 429, &[limited])?;
    let error: serde_json::Value = serde_json::from_slice(&refused.body).unwrap();
    assert_eq!(refused.status, 429);
    assert_eq!(error["error"]["type"], "rate_limit_error");
    Ok(())
}
