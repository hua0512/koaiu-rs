//! Serve a client that wants one form of reply from an upstream that only
//! has the other: SSE to one JSON body, and one JSON body to SSE.
//!
//! The upstream here is a fixed set of bytes.
use std::error::Error;

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, RequestOptions,
    translate::{CollectLimits, ReplyError},
};
use serde_json::{Value, json};

const PAIR: DialectPair = DialectPair {
    client: Dialect::OpenAiChatCompletions,
    upstream: Dialect::OpenAiResponses,
};

/// The status and the body that the client receives.
type Answer = (u16, Bytes);

fn answer(result: Result<Bytes, ReplyError>) -> Answer {
    // Nothing was sent yet, so every failure can still have its own status.
    match result {
        Ok(body) => (200, body),
        Err(ReplyError::Failed { failure, body }) => (failure.http_status(), body),
        // A cut connection, a limit or a reply that cannot be converted. The
        // host decides which of them are worth another attempt.
        Err(error) => {
            let body = json!({"error": {"type": "server_error", "message": error.to_string()}});
            (502, Bytes::from(body.to_string()))
        }
    }
}

fn collect(client_body: &Bytes, upstream: &[&str]) -> Result<Answer, Box<dyn Error>> {
    // Ask the upstream for a stream, although the client did not.
    let options = RequestOptions::default().with_streaming(true);
    let sent = PAIR.request_with_options(client_body, &options)?;
    assert_eq!(sent.is_streaming(), Some(true));
    let (_outbound, reply) = sent.into_parts();

    let mut reply = reply.collect(CollectLimits {
        wire_bytes: 16 << 20,
        reply_bytes: 4 << 20,
    });
    for chunk in upstream {
        if reply
            .push(Bytes::copy_from_slice(chunk.as_bytes()))
            .is_break()
        {
            break;
        }
    }
    Ok(answer(reply.finish()))
}

fn split(client_body: &Bytes, upstream: &str) -> Result<Answer, Box<dyn Error>> {
    let options = RequestOptions::default().with_streaming(false);
    let (_outbound, reply) = PAIR
        .request_with_options(client_body, &options)?
        .into_parts();
    Ok(answer(reply.sse_from_json(upstream.as_bytes(), 16 << 20)))
}

fn main() -> Result<(), Box<dyn Error>> {
    let request =
        Bytes::from_static(br#"{"model":"demo","messages":[{"role":"user","content":"hello"}]}"#);
    let created = "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\
                   \"model\":\"demo\",\"status\":\"in_progress\",\"output\":[]}}\n\n";
    let whole = json!({"id":"r1","object":"response","created_at":1,"model":"demo",
        "status":"completed","output":[{"id":"m1","type":"message","role":"assistant",
            "status":"completed",
            "content":[{"type":"output_text","text":"hello","annotations":[]}]}],
        "usage":{"input_tokens":3,"output_tokens":1,"total_tokens":4}});
    let completed = json!({"type":"response.completed","response":whole});
    let completed = format!("data: {completed}\n\n");

    let (status, body) = collect(&request, &[created, &completed])?;
    let body: Value = serde_json::from_slice(&body)?;
    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["message"]["content"], "hello");
    assert_eq!(body["usage"]["completion_tokens"], 1);

    // Without the terminal event there is no reply to return.
    let (status, _) = collect(&request, &[created])?;
    assert_eq!(status, 502);

    // A failure inside a successful HTTP response gets its own status.
    let failed = "data: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\
                  \"error\":{\"code\":\"rate_limit_exceeded\",\"message\":\"slow down\"}}}\n\n";
    let (status, body) = collect(&request, &[created, failed])?;
    let body: Value = serde_json::from_slice(&body)?;
    assert_eq!(status, 429);
    assert_eq!(body["error"]["message"], "slow down");

    let (status, body) = split(&request, &whole.to_string())?;
    assert_eq!(status, 200);
    assert!(body.ends_with(b"data: [DONE]\n\n"));
    Ok(())
}
