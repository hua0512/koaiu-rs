//! Measure replies while you forward them, and keep a ledger by your own rule.
//!
//! The upstream here is a fixed set of bytes. The asynchronous part needs
//! `--features async-stream`.
use std::error::Error;

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair,
    sse::{SseDecoder, WireSseFrame},
    translate::MAX_SSE_EVENT_BYTES,
    usage::{Count, Counter, TokenUsage, Usage, UsageError},
};
use serde_json::{Value, json};

/// What this host writes down. The library has no opinion on any of this.
#[derive(Debug, PartialEq)]
enum Entry {
    /// Counts of the whole reply.
    Final(TokenUsage),
    /// The reply broke off, so there can be more than this.
    AtLeast(TokenUsage),
    /// Somebody should look at the counts.
    Review(UsageError),
}

fn entry(usage: &Usage) -> Entry {
    match usage.tokens() {
        Ok(tokens) if usage.is_final() => Entry::Final(tokens),
        Ok(tokens) => Entry::AtLeast(tokens),
        Err(error) => Entry::Review(error),
    }
}

/// Forward a stream byte for byte. Each event is decoded once.
fn forward(upstream: Dialect, chunks: &[&str]) -> (Vec<u8>, Usage) {
    let mut usage = Usage::new(upstream);
    let mut decoder = SseDecoder::new(MAX_SSE_EVENT_BYTES);
    let mut client = Vec::new();
    for chunk in chunks {
        let mut chunk = Bytes::copy_from_slice(chunk.as_bytes());
        while let Some(frame) = decoder.next_wire(&mut chunk) {
            if let WireSseFrame::Decoded(frame) = &frame {
                frame
                    .events
                    .iter()
                    .for_each(|event| usage.observe(&event.data));
            }
            client.extend_from_slice(frame.raw());
        }
    }
    (client, usage)
}

/// Measure a whole reply and convert the same parsed value.
fn convert(received: &[u8]) -> Result<(Value, Usage), Box<dyn Error>> {
    let pair = DialectPair {
        client: Dialect::OpenAiChatCompletions,
        upstream: Dialect::GeminiGenerateContent,
    };
    let request = json!({"model":"demo","messages":[{"role":"user","content":"draw a cat"}]});
    let request = Bytes::from(request.to_string());
    let (_outbound, reply) = pair.request(&request)?.into_parts();

    let received: Value = serde_json::from_slice(received)?;
    let usage = Usage::read(pair.upstream, &received);
    Ok((reply.json_value(received)?, usage))
}

fn main() -> Result<(), Box<dyn Error>> {
    let start = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\
                 \"usage\":{\"input_tokens\":5,\"cache_read_input_tokens\":90,\
                 \"output_tokens\":1}}}\n\n";
    let end = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\
               \"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":40}}\n\n";
    let (client, usage) = forward(Dialect::AnthropicMessages, &[start, end]);
    assert_eq!(client, [start, end].concat().as_bytes());
    let Entry::Final(tokens) = entry(&usage) else {
        panic!("{usage:?}");
    };
    assert_eq!(tokens.input().uncached(), 5);
    assert_eq!(tokens.input().cache_read(), 90);
    assert_eq!(tokens.output(), 40);

    // The connection closed early. One output token is only a placeholder.
    let (_, usage) = forward(Dialect::AnthropicMessages, &[start]);
    assert!(matches!(entry(&usage), Entry::AtLeast(tokens) if tokens.output() == 1));

    // A service that counts reasoning next to the output, not as a part of it.
    let odd = json!({"choices":[{"index":0,"message":{"content":"x"},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":19,
            "completion_tokens_details":{"reasoning_tokens":7}}});
    let usage = Usage::read(Dialect::OpenAiChatCompletions, &odd);
    let error = UsageError::Contradictory(Counter::Reasoning);
    assert_eq!(entry(&usage), Entry::Review(error));
    // The evidence is there for a rule that knows this service.
    assert_eq!(usage.count(Counter::Total), Count::Reported(19));

    // Image counts are tokens. This reply has one picture.
    let picture = br#"{"responseId":"g","modelVersion":"demo","candidates":[{"index":0,
        "finishReason":"STOP","content":{"role":"model","parts":[{"text":"a cat"}]}}],
        "usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":1292,"totalTokenCount":1296,
            "candidatesTokensDetails":[{"modality":"IMAGE","tokenCount":1290}]}}"#;
    let (reply, usage) = convert(picture)?;
    assert_eq!(reply["choices"][0]["message"]["content"], "a cat");
    assert_eq!(usage.tokens()?.output_images(), Some(1290));

    #[cfg(feature = "async-stream")]
    asynchronous()?;
    Ok(())
}

/// Convert a stream and measure the original. Both use the same events.
#[cfg(feature = "async-stream")]
fn asynchronous() -> Result<(), Box<dyn Error>> {
    use futures::{StreamExt, stream};

    let pair = DialectPair {
        client: Dialect::AnthropicMessages,
        upstream: Dialect::OpenAiChatCompletions,
    };
    let request = json!({"model":"demo","max_tokens":9,"stream":true,
        "messages":[{"role":"user","content":"hello"}]});
    let request = Bytes::from(request.to_string());
    let (_outbound, reply) = pair.request(&request)?.into_parts();
    let frames = [
        "data: {\"id\":\"c\",\"model\":\"demo\",\"choices\":[{\"index\":0,\
         \"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"c\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n",
        "data: [DONE]\n\n",
    ];

    let mut usage = Usage::new(pair.upstream);
    // A real host gets the frames from `SseDecoder`, as above.
    let frames = frames.map(|frame| WireSseFrame::parse(Bytes::from_static(frame.as_bytes())));
    let source = stream::iter(frames.map(Ok::<_, std::io::Error>)).inspect(|frame| {
        if let Ok(WireSseFrame::Decoded(frame)) = frame {
            for event in &frame.events {
                usage.observe(&event.data);
            }
        }
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()?;
    let client = runtime.block_on(async {
        let mut converted = std::pin::pin!(reply.frame_stream(source));
        let mut client = Vec::new();
        while let Some(part) = converted.next().await {
            client.extend(part.expect("a fixed reply"));
        }
        client
    });
    assert!(String::from_utf8(client)?.contains("event: message_stop"));
    assert!(matches!(entry(&usage), Entry::Final(tokens) if tokens.total() == 5));
    Ok(())
}
