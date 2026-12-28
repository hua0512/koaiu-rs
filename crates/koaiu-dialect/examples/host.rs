//! Forward one streamed request and decide what the client should receive.
//!
//! The upstream here is a fixed set of bytes. A real host sends `outbound`
//! and reads the status and body from its own HTTP client.
use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, Failure, FailureKind, SourceOutcome, diagnostics::Omission,
    translate::ConversionOutcome,
};

const PAIR: DialectPair = DialectPair {
    client: Dialect::OpenAiChatCompletions,
    upstream: Dialect::GeminiGenerateContent,
};

/// What came back from the HTTP client. `Err` stands for no answer in time.
type Upstream<'a> = Result<(u16, &'a [&'a str]), ()>;

struct Delivered {
    status: u16,
    body: Vec<u8>,
    /// The provider finished the reply and all of it was converted. This does
    /// not show that usage was reported. Bill from usage you have seen.
    complete: bool,
}

/// Every refusal reaches the client in its own error format.
fn refuse(failure: &Failure) -> Delivered {
    Delivered {
        status: failure.http_status(),
        body: failure.to_body(PAIR.client).into(),
        complete: false,
    }
}

fn forward(client_body: &Bytes, upstream: Upstream<'_>) -> Delivered {
    let sent = match PAIR.request(client_body) {
        Ok(sent) => sent,
        Err(error) => return refuse(&Failure::from_request_error(&error)),
    };

    // GenerateContent takes the model and the streaming mode from the URL.
    let model = sent.model().expect("the request changed its format");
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
    assert_eq!(sent.omissions(), Some(&[Omission::Control("/seed")][..]));

    let (_outbound, reply) = sent.into_parts();
    let (status, chunks) = match upstream {
        Ok(received) => received,
        Err(()) => {
            let message = "The upstream did not answer in time.";
            return refuse(&Failure::new(FailureKind::Timeout, message));
        }
    };
    if status != 200 {
        return Delivered {
            status,
            body: reply.error(status, chunks.concat().into()).into(),
            complete: false,
        };
    }

    let mut reply = reply.chunks();
    let mut body = Vec::new();
    for chunk in chunks {
        let output = reply.push(Bytes::copy_from_slice(chunk.as_bytes()));
        // Deliver valid bytes before looking at the error.
        body.extend_from_slice(&output.bytes);
        if output.error.is_some() {
            break;
        }
    }
    let end = reply.finish();
    body.extend_from_slice(&end.bytes);
    match end.outcome.source {
        SourceOutcome::Completed => {}
        SourceOutcome::Truncated => eprintln!("the upstream closed the stream early"),
        SourceOutcome::Failed => {
            let kind = reply.failure().map(|failure| failure.kind);
            eprintln!("the provider reported a failure: {kind:?}");
        }
        other => eprintln!("completion is not known: {other:?}"),
    }
    if end.outcome.conversion == ConversionOutcome::Failed {
        eprintln!("the reply could not be converted completely");
    }
    Delivered {
        status,
        body,
        complete: end.outcome.succeeded(),
    }
}

fn main() {
    let request = Bytes::from_static(
        br#"{"model":"gemini-3-pro","stream":true,"seed":7,
            "messages":[{"role":"user","content":"hello"}]}"#,
    );
    let text = "data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\
                \"parts\":[{\"text\":\"hello\"}]}}]}\n\n";
    let stop = "data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\
                \"parts\":[]},\"finishReason\":\"STOP\"}]}\n\n";

    let finished = forward(&request, Ok((200, &[text, stop])));
    assert!(finished.complete);
    assert!(finished.body.ends_with(b"data: [DONE]\n\n"));

    // The same text without a terminal is delivered but not complete.
    let cut_short = forward(&request, Ok((200, &[text])));
    assert!(!cut_short.complete);
    assert!(String::from_utf8_lossy(&cut_short.body).contains("hello"));

    let limited = r#"{"error":{"code":429,"message":"slow down","status":"RESOURCE_EXHAUSTED"}}"#;
    let refusals = [
        // Nothing was sent, because the request has no model.
        (
            forward(&Bytes::from_static(br#"{"messages":[]}"#), Err(())),
            400,
            "invalid_request_error",
        ),
        (forward(&request, Err(())), 504, "server_error"),
        (
            forward(&request, Ok((429, &[limited]))),
            429,
            "rate_limit_error",
        ),
    ];
    for (refused, status, kind) in refusals {
        let error: serde_json::Value = serde_json::from_slice(&refused.body).unwrap();
        assert_eq!(refused.status, status, "{error}");
        assert_eq!(error["error"]["type"], kind);
    }
}
