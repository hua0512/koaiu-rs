use bytes::Bytes;
use koaiu_dialect::{Dialect, DialectError, DialectPair, ReplyError, ResponseOptions};
use serde_json::Value;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pair = DialectPair {
        client: Dialect::OpenAiResponses,
        upstream: Dialect::AnthropicMessages,
    };
    let input = Bytes::from_static(br#"{"model":"demo","input":"hello"}"#);
    let (outbound, reply) = pair.request(&input)?.into_parts();
    let message: Value = serde_json::from_slice(&outbound).unwrap();
    assert_eq!(message["messages"][0]["role"], "user");

    let received = Bytes::from_static(
        br#"{
            "id":"msg_demo","role":"assistant","type":"message","model":"demo",
            "content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn",
            "usage":{"input_tokens":2,"output_tokens":1}
        }"#,
    );
    let converted = reply
        .with_options(ResponseOptions::default().with_created_at(117))
        .json(received)?;
    let response: Value = serde_json::from_slice(&converted).unwrap();
    assert_eq!(response["output"][0]["content"][0]["text"], "hello");
    assert_eq!(response["created_at"], 117);

    // Without an end the text could be cut off, so it is not a reply.
    let (_, reply) = pair.request(&input)?.into_parts();
    let open = Bytes::from_static(
        br#"{"id":"msg_demo","role":"assistant","type":"message","model":"demo",
            "content":[{"type":"text","text":"hel"}],"stop_reason":null}"#,
    );
    assert!(matches!(reply.json(open), Err(ReplyError::Truncated)));

    let bad = Bytes::from_static(br#"{"model":"demo","input":"hello","tools":true}"#);
    assert!(matches!(
        pair.request(&bad),
        Err(DialectError::InvalidJson(_))
    ));
    Ok(())
}
