//! A small gateway for Chat Completions clients in front of a Messages
//! upstream. The upstream is a set of fixed replies, so it runs offline.
//!
//! Everything here goes through the public API. Run it with `cargo run`, and
//! with `--features async` for the asynchronous stream.
use bytes::Bytes;
use koaiu_dialect::{
    CollectLimits, DialectPair, Failure, FailureKind, ModelFacts, RequestOptions,
    ResponseTranslator, SourceOutcome,
};
use koaiu_models::{EffortFit, ModelQuery};
use serde_json::{Value, json};

const MODEL: &str = "claude-sonnet-4-5";
const LIMITS: CollectLimits = CollectLimits {
    wire_bytes: 16 << 20,
    reply_bytes: 4 << 20,
};

/// The status and the body that the client receives.
type Answer = (u16, Bytes);

fn refuse(pair: DialectPair, failure: &Failure) -> Answer {
    (failure.http_status(), failure.to_body(pair.client))
}

/// Convert the request and hand the upstream's reply to `read`.
fn serve(
    pair: DialectPair,
    request: &Value,
    read: impl FnOnce(ResponseTranslator) -> Result<Bytes, Failure>,
) -> Answer {
    // The offline catalog knows this model better than its name does.
    let model = ModelQuery {
        provider: "anthropic",
        id: MODEL,
    }
    .resolve();
    let facts =
        ModelFacts::default().reasoning(model.catalog().and_then(|facts| facts.reasoning()));
    let options = RequestOptions::default()
        .with_model(MODEL)
        .with_model_facts(facts);

    let body = Bytes::from(request.to_string());
    let sent = match pair.request_with_options(&body, &options) {
        Ok(sent) => sent,
        Err(error) => return refuse(pair, &Failure::from_request_error(&error)),
    };
    assert_eq!(sent.model(), Some(MODEL));
    let (_outbound, reply) = sent.into_parts();
    match read(reply) {
        Ok(body) => (200, body),
        Err(failure) => refuse(pair, &failure),
    }
}

fn parse(body: &[u8]) -> Value {
    serde_json::from_slice(body).expect("valid JSON")
}

fn sse(events: &[Value]) -> Bytes {
    let lines = events.iter().map(|event| format!("data: {event}\n\n"));
    lines.collect::<String>().into()
}

/// The payloads that a Chat client reads, up to `[DONE]`.
fn chat_chunks(wire: &[u8]) -> Vec<Value> {
    let text = std::str::from_utf8(wire).expect("UTF-8");
    let data = text.lines().filter_map(|line| line.strip_prefix("data: "));
    data.filter(|data| *data != "[DONE]")
        .map(|data| parse(data.as_bytes()))
        .collect()
}

/// Two calls at once. Their arguments arrive interleaved.
fn parallel_calls() -> Vec<Value> {
    let open = |index: u64, id: &str| {
        json!({"type":"content_block_start","index":index,
            "content_block":{"type":"tool_use","id":id,"name":"forecast","input":{}}})
    };
    let piece = |index: u64, json: &str| {
        json!({"type":"content_block_delta","index":index,
            "delta":{"type":"input_json_delta","partial_json":json}})
    };
    let close = |index: u64| json!({"type":"content_block_stop","index":index});
    vec![
        json!({"type":"message_start","message":{"id":"msg_1","type":"message",
            "role":"assistant","model":MODEL,"content":[],
            "usage":{"input_tokens":12,"output_tokens":1}}}),
        open(0, "toolu_a"),
        open(1, "toolu_b"),
        piece(0, "{\"city\":"),
        piece(1, "{\"city\":\"Oslo\"}"),
        piece(0, "\"Bern\"}"),
        close(1),
        close(0),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},
            "usage":{"output_tokens":20}}),
        json!({"type":"message_stop"}),
    ]
}

fn main() {
    // Names from a configuration file.
    let pair = DialectPair {
        client: "openai_chat_completions".parse().expect("a known name"),
        upstream: "anthropic_messages".parse().expect("a known name"),
    };
    let tools = json!([{"type":"function","function":{"name":"forecast","parameters":
        {"type":"object","properties":{"city":{"type":"string"}}}}}]);
    let request = json!({"messages":[{"role":"user","content":"Bern and Oslo?"}],"tools":tools});

    whole_reply(pair, &request);
    let calls = streamed_reply(pair, &request);
    follow_up(pair, &request, &calls);
    replies_without_an_end(pair, &request);
    refusals(pair, &request);
    model_queries();
    #[cfg(feature = "async")]
    asynchronous(pair, &request);
    println!("all checks passed");
}

fn whole_reply(pair: DialectPair, request: &Value) {
    let upstream = json!({"id":"msg_1","type":"message","role":"assistant","model":MODEL,
        "content":[{"type":"text","text":"Sunny."}],"stop_reason":"end_turn",
        "usage":{"input_tokens":12,"output_tokens":3}});
    let body = Bytes::from(upstream.to_string());
    let (status, answer) = serve(pair, request, |reply| Ok(reply.json(body.clone())?));
    let answer = parse(&answer);
    assert_eq!(status, 200);
    assert_eq!(answer["choices"][0]["message"]["content"], "Sunny.");
    assert_eq!(answer["usage"]["total_tokens"], 15);

    // The same reply for a client that asked for a stream.
    let (status, stream) = serve(pair, request, |reply| {
        Ok(reply.sse_from_json(&body, 1 << 20)?)
    });
    assert_eq!(status, 200);
    assert!(stream.ends_with(b"data: [DONE]\n\n"));
}

/// Returns the calls as the client collected them.
fn streamed_reply(pair: DialectPair, request: &Value) -> Vec<Value> {
    let wire = sse(&parallel_calls());
    let mut out = Vec::new();
    let (status, _) = serve(pair, request, |reply| {
        let mut chunks = reply.chunks();
        for chunk in wire.chunks(10) {
            let step = chunks.push(Bytes::copy_from_slice(chunk));
            out.extend_from_slice(&step.bytes);
            assert!(step.error.is_none());
        }
        let end = chunks.finish();
        out.extend_from_slice(&end.bytes);
        assert!(end.outcome.succeeded());
        Ok(Bytes::new())
    });
    assert_eq!(status, 200);

    let mut calls = vec![(String::new(), String::new()); 2];
    for chunk in chat_chunks(&out) {
        let deltas = chunk["choices"][0]["delta"]["tool_calls"].as_array();
        for delta in deltas.into_iter().flatten() {
            let index = usize::try_from(delta["index"].as_u64().expect("an index"));
            let (id, arguments) = &mut calls[index.expect("a small index")];
            id.push_str(delta["id"].as_str().unwrap_or_default());
            arguments.push_str(delta["function"]["arguments"].as_str().unwrap_or_default());
        }
    }
    assert_eq!(calls[0], ("toolu_a".into(), r#"{"city":"Bern"}"#.into()));
    assert_eq!(calls[1], ("toolu_b".into(), r#"{"city":"Oslo"}"#.into()));

    // One JSON body from the same stream has the same calls.
    let (_, body) = serve(pair, request, |reply| {
        let mut reply = reply.collect(LIMITS);
        for chunk in wire.chunks(10) {
            if reply.push(Bytes::copy_from_slice(chunk)).is_break() {
                break;
            }
        }
        Ok(reply.finish()?)
    });
    let collected = parse(&body)["choices"][0]["message"]["tool_calls"].take();
    let collected = collected.as_array().expect("calls").clone();
    for (call, (id, arguments)) in collected.iter().zip(&calls) {
        assert_eq!(call["id"], **id);
        assert_eq!(call["function"]["arguments"], **arguments);
    }
    collected
}

/// The client runs both tools and answers in any order.
fn follow_up(pair: DialectPair, request: &Value, calls: &[Value]) {
    let mut request = request.clone();
    let messages = request["messages"].as_array_mut().expect("messages");
    messages.push(json!({"role":"assistant","content":null,"tool_calls":calls}));
    for call in calls.iter().rev() {
        messages.push(json!({"role":"tool","tool_call_id":call["id"],
            "content":call["function"]["arguments"]}));
    }
    let options = RequestOptions::default().with_model(MODEL);
    let sent = pair
        .request_with_options(request, &options)
        .expect("a valid history");
    let turns = parse(sent.body())["messages"].take();
    let made = turns[1]["content"].as_array().expect("calls");
    let results = turns[2]["content"].as_array().expect("results");
    assert_eq!((made.len(), results.len()), (2, 2));
    for call in made {
        let mut results = results.iter();
        let result = results.find(|result| result["tool_use_id"] == call["id"]);
        let content = result.expect("a result for each call")["content"].as_str();
        assert_eq!(call["input"], parse(content.expect("text").as_bytes()));
    }
}

fn replies_without_an_end(pair: DialectPair, request: &Value) {
    let events = parallel_calls();
    // The connection closes while the arguments of a call arrive.
    let cut = sse(&events[..5]);
    let (status, answer) = serve(pair, request, |reply| {
        let mut chunks = reply.chunks();
        let step = chunks.push(cut.clone());
        assert!(!step.bytes.is_empty());
        let end = chunks.finish();
        assert_eq!(end.outcome.source, SourceOutcome::Truncated);
        assert!(!end.outcome.succeeded());
        Ok(end.bytes)
    });
    assert_eq!(status, 200);
    // The status was already sent, so the stream itself has to say it.
    assert!(String::from_utf8_lossy(&answer).contains("error"));

    let open = json!({"id":"msg_1","type":"message","role":"assistant","model":MODEL,
        "content":[{"type":"text","text":"Sun"}],"stop_reason":null});
    for body in [open.to_string(), "{\"id\":\"msg".to_owned(), String::new()] {
        let (status, answer) = serve(pair, request, |reply| Ok(reply.json(body.clone().into())?));
        assert_eq!(status, 502, "{body}");
        assert_eq!(parse(&answer)["error"]["type"], "server_error");
    }
}

fn refusals(pair: DialectPair, request: &Value) {
    let never = |_: ResponseTranslator| -> Result<Bytes, Failure> { panic!("nothing was sent") };
    // A field with the wrong type, and a tool that this upstream cannot run.
    let mut wrong = request.clone();
    wrong["messages"] = json!("Bern");
    let mut hosted = request.clone();
    hosted["tools"] = json!([{"type":"code_interpreter"}]);
    for refused in [&wrong, &hosted] {
        let (status, answer) = serve(pair, refused, never);
        let answer = parse(&answer);
        assert_eq!(status, 400, "{answer}");
        assert_eq!(answer["error"]["type"], "invalid_request_error", "{answer}");
    }

    let busy = r#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#;
    let busy = Bytes::from_static(busy.as_bytes());
    let answers = [
        // With an error status.
        serve(pair, request, |_| {
            Err(Failure::from_http(pair.upstream, 529, &busy))
        }),
        // Inside a reply that claims success.
        serve(pair, request, |reply| Ok(reply.json(busy.clone())?)),
        // The host gives up.
        serve(pair, request, |_| {
            Err(Failure::new(FailureKind::Overloaded, "busy"))
        }),
    ];
    for ((status, answer), expected) in answers.into_iter().zip([529, 503, 503]) {
        assert_eq!(status, expected);
        assert_eq!(parse(&answer)["error"]["message"], "busy");
    }
}

fn model_queries() {
    let resolve = |id| {
        ModelQuery {
            provider: "openai",
            id,
        }
        .resolve()
    };
    let known = resolve("gpt-6-sol");
    assert_eq!(known.catalog().and_then(|facts| facts.tools()), Some(true));
    assert_eq!(known.effort("minimal"), EffortFit::Unsupported);
    // Unknown is not the same as unsupported.
    let unknown = resolve("my-own-model");
    assert!(unknown.catalog().is_none());
    assert_eq!(unknown.effort("high"), EffortFit::Unknown);
}

#[cfg(feature = "async")]
fn asynchronous(pair: DialectPair, request: &Value) {
    use futures::{StreamExt, stream};

    let wire = sse(&parallel_calls());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("a runtime");
    let (_, answer) = serve(pair, request, |reply| {
        let source: Vec<_> = wire
            .chunks(10)
            .map(|chunk| Ok::<_, std::io::Error>(Bytes::copy_from_slice(chunk)))
            .collect();
        runtime.block_on(async {
            let mut stream = std::pin::pin!(reply.stream(stream::iter(source)));
            let mut out = Vec::new();
            while let Some(part) = stream.next().await {
                out.extend_from_slice(&part.expect("a valid stream"));
            }
            assert!(stream.outcome().succeeded());
            Ok(out.into())
        })
    });
    assert_eq!(
        chat_chunks(&answer).last().expect("chunks")["usage"]["total_tokens"],
        32
    );
}
