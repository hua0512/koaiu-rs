use bytes::Bytes;
use futures::{StreamExt, stream};
use koaiu_dialect::{Dialect, DialectPair};
use tokio::runtime::Builder;

fn main() {
    Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(run());
}

async fn run() {
    let pair = DialectPair {
        client: Dialect::OpenAiResponses,
        upstream: Dialect::AnthropicMessages,
    };
    let input = Bytes::from_static(br#"{"model":"demo","input":"hello","stream":true}"#);
    let (_, reply) = pair.request(&input).unwrap().into_parts();
    let chunks = [
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"example\",\"model\":\"demo\",\"role\":\"assistant\",\"type\":\"message\",\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    ];
    let source =
        stream::iter(chunks.map(|chunk| Ok::<_, ()>(Bytes::from_static(chunk.as_bytes()))));
    let mut translated = std::pin::pin!(reply.stream(source));
    let mut output = Vec::new();
    while let Some(part) = translated.next().await {
        output.extend(part.unwrap());
    }
    assert!(
        std::str::from_utf8(&output)
            .unwrap()
            .contains("response.completed")
    );
    // Every item was `Ok`, which would also be so for a reply that failed.
    assert!(translated.outcome().succeeded());
}
