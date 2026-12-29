# Koaiu protocol libraries

Accept requests in one LLM API format and send them to a service that speaks another. These Rust libraries convert the request, and then the matching reply, between Chat Completions, Responses, Messages and GenerateContent. Whole JSON replies and SSE streams both work, and tool calls keep their identity in each direction.

The libraries only convert data. They open no connections and need no async runtime. Your application keeps its own HTTP client, credentials, retries and timeouts.

| Package | Use it to |
| --- | --- |
| [koaiu-dialect](crates/koaiu-dialect/README.md) | Convert requests and their matching JSON or SSE replies |
| [koaiu-models](crates/koaiu-models/README.md) | Look up model capabilities, limits, reasoning levels and aliases offline |
| [koaiu-protocol](crates/koaiu-protocol/README.md) | Name the formats, parse reasoning effort and check token counts |

## Add it to your project

The packages are not on crates.io. Take them from this repository. They need Rust 1.101.0 or newer.

```toml
[dependencies]
bytes = "1"
koaiu-dialect = { git = "https://github.com/hua0512/koaiu-rs" }
serde_json = "1"
```

All three libraries stay at `0.1.0` during development. Pin a Git revision for reproducible builds. Cargo writes the commit into your `Cargo.lock` and stays on it until you run `cargo update`. To choose the commit yourself, add `rev = "<commit>"`. If you add more of these packages, give them the same `git` and `rev`, so that their types match.

## Convert a request and its reply

This is a complete `main.rs`. The closure stands for your HTTP client.

```rust
use bytes::Bytes;
use koaiu_dialect::{Dialect, DialectPair, Failure};

/// Clients use Chat Completions. The upstream speaks Messages.
const PAIR: DialectPair = DialectPair {
    client: Dialect::OpenAiChatCompletions,
    upstream: Dialect::AnthropicMessages,
};

/// Returns the status and the body for the client.
fn answer(request: &Bytes, send: impl FnOnce(Bytes) -> (u16, Bytes)) -> (u16, Bytes) {
    let refuse = |failure: Failure| (failure.http_status(), failure.to_body(PAIR.client));

    let (outbound, reply) = match PAIR.request(request) {
        Ok(sent) => sent.into_parts(),
        Err(error) => return refuse(Failure::from_request_error(&error)),
    };
    let (status, body) = send(outbound);
    if !(200..300).contains(&status) {
        return (status, reply.error(status, body));
    }
    match reply.json(body) {
        Ok(body) => (200, body),
        Err(error) => refuse(error.into()),
    }
}

fn main() {
    let request = r#"{"model":"claude-sonnet-4-5",
        "messages":[{"role":"user","content":"Hello"}]}"#;
    let (status, body) = answer(&request.into(), |outbound| {
        println!("to the upstream: {}", String::from_utf8_lossy(&outbound));
        let reply = r#"{"id":"msg_1","type":"message","role":"assistant",
            "model":"claude-sonnet-4-5","content":[{"type":"text","text":"Hi!"}],
            "stop_reason":"end_turn","usage":{"input_tokens":8,"output_tokens":2}}"#;
        (200, reply.into())
    });

    assert_eq!(status, 200);
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "Hi!");
}
```

`reply` belongs to the request that created it. It remembers tool names, argument wrappers and call IDs, and it can be used once. Every refusal has a body in the client's own error format. A reply that failed, broke off or cannot be converted is an error and never looks like an answer.

## Convert a stream

`chunks()` takes SSE bytes in pieces of any size.

```rust
use bytes::Bytes;
use koaiu_dialect::ResponseTranslator;

/// Returns whether the provider finished the reply and all of it was converted.
fn forward(
    reply: ResponseTranslator,
    upstream: impl Iterator<Item = Bytes>,
    mut deliver: impl FnMut(Bytes),
) -> bool {
    let mut chunks = reply.chunks();
    for chunk in upstream {
        let step = chunks.push(chunk);
        // What was converted before an error is still valid.
        deliver(step.bytes);
        if step.error.is_some() {
            break;
        }
    }
    let end = chunks.finish();
    deliver(end.bytes);
    end.outcome.succeeded()
}
```

With the feature `async-stream`, `reply.stream(source)` does the same for a `futures` stream of bytes, inside a Tokio runtime with time enabled. There are no default features, and without this one neither Tokio nor futures is a runtime dependency.

## Ask about a model

Add `koaiu-models` from the same source. The answers come from data in the package.

```rust
use koaiu_models::{EffortFit, FactSource, ModelQuery};

let model = ModelQuery { provider: "openai", id: "gpt-6-sol" }.resolve();
let window = model.context_window().unwrap();
assert_eq!((window.value, window.source), (1_050_000, FactSource::Vendor));
assert_eq!(model.tools().map(|tools| tools.value), Some(true));
assert_eq!(model.effort("minimal"), EffortFit::Unsupported);
```

Each answer names its source: the vendor's documentation, or an entry of models.dev that nobody verified. [Its README](crates/koaiu-models/README.md) explains which one wins and how to add what you know yourself.

## Where to go next

| You want to | See |
| --- | --- |
| Read a whole small gateway in its own Cargo project, with parallel tools, a second turn, broken replies and refusals | [standalone](standalone/src/main.rs) |
| Forward a stream and handle each way it can end | [host.rs](crates/koaiu-dialect/examples/host.rs) |
| Answer with JSON when the upstream streams, or the other way round | [bridge.rs](crates/koaiu-dialect/examples/bridge.rs) |
| Check signatures in the history before you try another account | [attempts.rs](crates/koaiu-dialect/examples/attempts.rs) |
| Go on with a conversation that broke off while tools were running | [interrupted.rs](crates/koaiu-dialect/examples/interrupted.rs) |
| Count the tokens of a reply without converting it | [usage.rs](crates/koaiu-dialect/examples/usage.rs) |
| Continue Responses conversations that the upstream does not store | [history.rs](crates/koaiu-dialect/examples/history.rs) |
| Use asynchronous streams | [stream.rs](crates/koaiu-dialect/examples/stream.rs) |
| Change these libraries | [CONTRIBUTING.md](CONTRIBUTING.md) |

To run the gateway, clone the repository and use `cargo run` in the `standalone` directory.

## Limits to know

- The formats differ, so a conversion can lose something. `omissions()` lists request controls that the upstream did not take, and counts tool calls, results and content of the history that it could not get. Tool schemas, encrypted history and hosted tools that have no equivalent are refused by default. [Fidelity and limits](crates/koaiu-dialect/README.md#fidelity-and-limits) has the details.
- If both sides use the same format, the body passes through and is not checked.
- One SSE event can have up to 8 MiB. The length, duration and total memory of a stream are not limited. Set those limits where you read the source.
- Signatures and encrypted reasoning from a client are untrusted. Your application decides which ones it issued.
- The model catalog is a snapshot of models.dev from December 2026. It can be wrong or out of date. [Provenance](crates/koaiu-models/PROVENANCE.md) says what is known about it.

## License

The code uses the [MIT license](LICENSE). The catalog data comes from models.dev under its own [MIT notice](crates/koaiu-models/LICENSE.models.dev).
