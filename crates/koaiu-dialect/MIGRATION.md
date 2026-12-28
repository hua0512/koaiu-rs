# Migration guide

- [From 0.2 to 0.3](#from-02-to-03)
- [From 0.1 to 0.2](#from-01-to-02)

If you come from 0.1, begin with the older section. Its code already uses the names of 0.3.

# From 0.2 to 0.3

In 0.2 a whole reply was checked less than a collected stream. Some broken replies became answers. This release applies one rule to all forms of a reply, gives you a body for each refusal and makes sure that no two calls of a conversation share an ID.

It needs `koaiu-protocol` 0.2, which changes [stored dialect names](../koaiu-protocol/MIGRATION.md). `koaiu-models` has no changes.

## What the compiler reports

| 0.2 | 0.3 |
| --- | --- |
| `json` and `json_value` return `DialectError` | They return `ReplyError`. The old error is inside `ReplyError::Conversion`. |
| Items of `json_stream` have the error `DialectStreamError<E>` | `JsonStreamError<E>`, with `Source` and `Reply` |
| A `match` on `DialectStreamError` covers all variants | Add a wildcard |
| `Dialect::default()`, a complete `match` on `ReasoningEffort` | See the [protocol guide](../koaiu-protocol/MIGRATION.md) |
| `pair.request(&body)` with a `&&Bytes` that is dereferenced for you | Pass a `&Bytes`. `request` now takes the same input as `request_with_options`. |

`stream` and `frame_stream` return the type `ReplyStream<S>`, which you can name in a struct. It implements the same `Stream`.

`Failure`, `FailureKind`, `ReplyError`, `CollectLimits` and `SourceOutcome` are also available at the root of the crate. The old paths still work.

## Read a whole reply

Before, an error only said that the conversion failed, and an answer could be incomplete:

```rust,ignore
// 0.2
match reply.json(body) {
    Ok(body) => (200, body),
    // Also a provider error that arrived with a status of 200.
    Err(error) => (502, my_error_body(&error.to_string())),
}
```

Now the error says what went wrong, and `Failure` turns it into a status and a body in the client's format:

```rust
use bytes::Bytes;
use koaiu_dialect::{Dialect, Failure, ResponseTranslator};

fn finish(client: Dialect, reply: ResponseTranslator, body: Bytes) -> (u16, Bytes) {
    match reply.json(body) {
        Ok(body) => (200, body),
        Err(error) => {
            // `ReplyError::Truncated`, for example, may be worth another attempt.
            let failure = Failure::from(error);
            (failure.http_status(), failure.to_body(client))
        }
    }
}
```

## Refuse a request

In 0.2 there was no body for a request that could not be converted, or for a decision of your own:

```rust,ignore
// 0.2
let error = pair.request(&body).unwrap_err();
let body = json!({"error": {"type": "invalid_request_error", "message": error.to_string()}});
```

```rust
use bytes::Bytes;
use koaiu_dialect::{Dialect, DialectPair, Failure, FailureKind};

let pair = DialectPair {
    client: Dialect::GeminiGenerateContent,
    upstream: Dialect::AnthropicMessages,
};
// This client carries the model in its URL, and nobody passed it on.
let body = Bytes::from_static(br#"{"contents":[{"parts":[{"text":"hi"}]}]}"#);
let error = pair.request(&body).unwrap_err();
let refused = Failure::from_request_error(&error);
assert_eq!(refused.http_status(), 400);
assert!(refused.to_body(pair.client).starts_with(br#"{"error":"#));

let late = Failure::new(FailureKind::Timeout, "The upstream did not answer in time.");
assert_eq!(late.http_status(), 504);
```

The message names the field, but not the upstream you chose. For your log, use `error.diagnostic(client, upstream)`.

## See how an asynchronous stream ended

The items of `stream` did not show if the provider had finished. For that you had to use `chunks()` or read the output again. `ReplyStream` has the same facts as `ChunkOutput::outcome` and `SseChunkTranslator::failure`:

```rust,ignore
// 0.3, with the feature `async-stream`
let mut stream = std::pin::pin!(reply.stream(source));
while let Some(part) = stream.next().await {
    deliver(part?).await;
}
if !stream.outcome().succeeded() {
    log(stream.failure());
}
```

[examples/stream.rs](examples/stream.rs) is a complete program.

## Changed behavior

| Situation | 0.2 | 0.3 |
| --- | --- | --- |
| Whole reply, other format, that does not say how it ended: `{}`, nothing, JSON that breaks off, a Chat choice without `finish_reason` | An empty body stayed empty. A Chat or Messages reply without a stop reason became a finished answer. Others were `UnexpectedShape` or `SemanticLoss`. | `ReplyError::Truncated` |
| Whole reply, other format, that reports an error with a status of 200 | `UnexpectedShape`, or an answer with the error in it, by upstream | `ReplyError::Failed`, with the provider's failure and a body for the client |
| `json_stream` above 128 MiB | `UnexpectedShape` | `ReplyError::TooLarge(ReplyLimit::JsonBytes)` |
| Empty request body, other format | Sent as an empty body, and `model()` was `None` | `DialectError::InvalidJson`. `model()` is always known for another format. |
| Optional list, text or switch of a request that is `null`, such as `"tools": null` | `InvalidJson` in most places | Counts as absent |
| Upstream leaves out the ID of a call | A fixed name such as `call_legacy_0`, `call_unknown` or `toolu_0`, the same in each reply. A whole Responses reply lost the call. | The next `call_N` that the conversation does not have. See [below](#call-ids). |
| Upstream gives a call an ID that another call of the conversation has | Passed on, except for GenerateContent | The later call gets the next free `call_N`. Two equal IDs in one Messages reply are an error, as before. |
| Request history with the same ID in several turns | The IDs stayed. A Chat upstream got the last result for all of these calls. | Later calls get their own ID, together with their results |
| Request history with two calls of one turn that share an ID, and results for them | Depended on the pair | Refused, with `UnresolvedHistory` at the result or `UnexpectedShape` |
| Chat stream with `function_call` and an empty `tool_calls` list | The call was lost | The call is delivered |
| Chat stream that sends a call in `tool_calls` and then again in `function_call` | `UnexpectedShape` | The repetition is ignored. The other order is still `UnexpectedShape`, because the client already has the first form. |
| Chat history: a call was interrupted, and a `role: "function"` message answers a later call of the same function | The result went to the interrupted call, and the later call was left out | The result belongs to the latest turn that waits for this function |
| Texts of errors | With Rust names such as `OpenAiResponses` | With the names from `Dialect::as_str`, and the field first. Test codes and paths, not texts. |

### Call IDs

The rule from 0.2 for GenerateContent now holds for all upstreams. A call keeps the ID it comes with, unless another call of the conversation has it. If it has none or a taken one, it gets the first free name of `call_0`, `call_1` and so on. The history in the request counts as part of the conversation. Whole, streamed and bridged replies give the same IDs.

```text
                    0.2                 0.3
turn 1   function_call -> call_legacy_0    call_0
turn 2   function_call -> call_legacy_0    call_1
```

What to do:

- Do not look for the names `call_legacy_0`, `call_unknown` or `toolu_0` any longer.
- Stored conversations can stay as they are. If an ID occurs in several turns, the conversion now separates them, and always in the same way. This works only for requests to another format. A same-format body is not touched.
- If a stored turn has two calls with the same ID, which `call_unknown` could cause, the results in it cannot be assigned. Such a request is refused. Rename one of the calls and its result in your storage.
- If you shorten a conversation before you send it, a new call can get the ID of one that you left out.
- A `ResponsesRounds` conversation takes the IDs from the Chat body of each round. There is nothing to pass.
# From 0.1 to 0.2

This release replaces groups of helper functions by a few operations and has no deprecated forwarders. It also adds evidence that callers previously had to work out themselves. Read [Changed behavior](#changed-behavior-1) even if your code compiles. `koaiu-models` has [its own guide](../koaiu-models/MIGRATION.md). `koaiu-protocol` did not change in this release.

## Single functions

| 0.1 | 0.2 |
| --- | --- |
| `sse::parse_sse_block` | `sse::parse_sse_block_events`, accepting exactly one event |
| `reasoning::request_replay_fields` | `reasoning::visit_request_replay_materials` |
| `reasoning::response_replay_fields` | `reasoning::visit_response_replay_materials` |
| `tools::schema::lower_antigravity_tools_permissive` | No equivalent. See below. |

### One SSE event

The old function returned `None` unless the block held exactly one event. Keep that check. Taking the first of several events silently drops the others.

```rust
use koaiu_dialect::sse::{SseEvent, parse_sse_block_events};

fn single_event(block: &str) -> Option<SseEvent> {
    let [event] = <[SseEvent; 1]>::try_from(parse_sse_block_events(block)?).ok()?;
    Some(event)
}

assert!(single_event("data: {\"type\":\"a\"}\n\n").is_some());
assert!(single_event("data: {\"type\":\"a\"}{\"type\":\"b\"}\n\n").is_none());
```

### Replay fields

The old functions collected every value from the matching visitor, in order, and returned its errors. Use the visitor directly. It borrows where possible and can stop early.

```rust
use std::ops::ControlFlow;
use koaiu_dialect::{Dialect, Result, reasoning::visit_request_replay_materials};
use serde_json::{Value, json};

fn replay_fields(body: &Value, dialect: Dialect) -> Result<Vec<Value>> {
    let mut fields = Vec::new();
    let _ = visit_request_replay_materials(body, dialect, &mut |material| {
        fields.push(material.into_value());
        Ok(ControlFlow::<()>::Continue(()))
    })?;
    Ok(fields)
}

let body = json!({"messages":[{"role":"assistant","content":[
    {"type":"thinking","thinking":"t","signature":"c2ln"}]}]});
assert_eq!(replay_fields(&body, Dialect::AnthropicMessages).unwrap().len(), 1);
```

For replies, call `visit_response_replay_materials` the same way. To compare what a reply issued with what `RequestReplay` shows later, record each entry that `visit_opaque_materials` finds in these materials.

### Permissive Code Assist schemas

This behavior is gone. The permissive function deleted schema constraints that Code Assist cannot express, so a model could return arguments the original schema forbids. `lower_antigravity_tools` remains and returns `DialectError::ToolSchema` for those schemas. Switching to it can turn requests that used to be accepted into errors.

If you accept weaker validation, remove the constraints yourself before calling it, and check the arguments against the original schema before running the tool. `RequestOptions::permissive_tool_schema` is unchanged. It affects conversion between formats and does not replace the removed function.

## Replay state in requests

`reasoning::RequestReplay` replaces the scan, the parse, the five cleaning functions and the conversion of the result back into a request.

| 0.1 | 0.2 |
| --- | --- |
| `request_may_need_cleaning` | `RequestReplay::read`, which parses only if needed |
| `clean_foreign_anthropic_thinking`, `clean_foreign_gemini_thought_signatures`, `clean_foreign_responses_artifacts`, `clean_foreign_compatible_reasoning`, `clean_foreign_chat_gemini_signatures` | `RequestReplay::clean` for every format |
| `GeminiCleanReport`, `ResponsesPreflightCleanReport` | `ReplayCleaning` |
| The option of `clean_foreign_responses_artifacts` that removed item IDs | `RequestReplay::drop_item_ids` |
| `visit_unreconstructable_compaction_materials` | `RequestReplay::visit_required`, or the `UnrecoverableHistory` error of `clean` |
| `collect_chat_gemini_sig_keys` | `RequestReplay::gemini_signature_keys` |
| `opaque_reasoning_materials(value)` | `ReplayMaterialRef::Borrowed(value).visit_opaque_materials(visit)`, which also shows Gemini signatures in Chat's text form |
| `replay_material_dialect(value)` | `ReplayMaterialRef::Borrowed(value).dialect()` |

`strip_gemini_thought_signatures` and the functions that encode a carrier stay as they were. The visitors over a `Value` keep their signatures and now also show the materials in call IDs. `rewrite_chat_gemini_signatures_for_passthrough` no longer gives two calls the same ID.

```rust
use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, RequestOptions, RequestTranslation,
    reasoning::{ReplayMaterialRef, ReplayTrust, RequestReplay},
};

fn send(
    pair: DialectPair,
    body: &Bytes,
    issued: impl Fn(ReplayMaterialRef<'_>) -> bool,
) -> Result<RequestTranslation, Box<dyn std::error::Error>> {
    let mut replay = RequestReplay::read(body, pair.client)?;
    replay.clean(ReplayTrust::new(issued))?;
    Ok(pair.request_with_options(replay, &RequestOptions::default())?)
}

let pair = DialectPair {
    client: Dialect::AnthropicMessages,
    upstream: Dialect::AnthropicMessages,
};
let body = Bytes::from_static(br#"{"model":"m","max_tokens":9,"messages":[]}"#);
assert_eq!(send(pair, &body, |_| false).unwrap().body(), &body);
```

These things differ:

- `keep` is asked about each material on its own. Before, a carrier with several entries was passed as one array. The carrier still stays only if every entry is accepted.
- If a compaction cannot be recovered, the request does not change. Before, other items could already have been cleaned.
- `reasoning_details` that a client puts on Messages thinking blocks or Responses reasoning items are cleaned too. Before, only Chat requests were covered.
- A Gemini signature in Chat's text form is shown and cleaned in Messages and Responses requests too, also inside an encoded carrier. Before, it was passed on without a check. Hosts see it as `ReplayMaterialRef::GeminiSignature`, the same record as in a Chat request.
- `clean` removes a malformed carrier. `visit` reports it as an error.
- IDs that carry a Gemini signature are read in every format, not only in Chat, and in results and item references too. A Chat client can hand its history to another client, so such an ID can arrive anywhere.
- A reference to a stored signature is shown as `ReplayMaterialRef::GeminiSignatureKey`, and `keep` is asked about it. Before, only the map of resolved signatures decided. `ReplayTrust::with_gemini_signatures` still accepts by that map first, now in every format, and `gemini_signature_keys` reads every format.
- When a signature leaves an ID, two different IDs stay different. Before, two calls `call_0__ts...` with different signatures both became `call_0`, and their results could not be told apart. Now the second becomes `call_0_2`, together with its results. This also holds for a Chat request that is converted without `clean`.
- `UnrecoverableHistory::reason` can be `UnresolvedId`. A signed ID without its call, or with more than one possible call, is an error. Before, it was renamed or passed on.
- If a JSON object in a body with replay fields repeats a key, the last value counts and the others are removed from the body. Before, a body without other changes was sent as it was, so a signature under a repeated key could reach the upstream unseen. Tool arguments and definitions are not affected.

If your `keep` searches the serialized material for a known signature, compare the whole record instead. The client controls the rest of it. [examples/attempts.rs](examples/attempts.rs) shows how.

## Failures and terminals

`terminal::Failure` and `terminal::Terminal` replace the separate checks for each code. Both state facts and leave retries to you.

| 0.1 | 0.2 |
| --- | --- |
| `responses::terminal::{parse_responses_terminal, classify_responses_terminal, ResponsesTerminal, ResponsesTerminalKind, RESPONSE_CANCELLED_CODE}` | `Terminal::read` |
| `chat::chat_choice_error` | `Terminal::read` |
| `responses::terminal::classify_responses_completion` | `responses::terminal::ResponsesOutput::read` |
| `responses::terminal::{responses_error_object, responses_error_code, responses_error_message}` | The fields of `Failure` |
| `is_openai_spend_limit_code` | `kind == FailureKind::Billing` |
| `is_openai_tool_rate_limit_code` | `kind == FailureKind::ToolRateLimit` |
| `is_safety_trigger_code` | `kind == FailureKind::ContentPolicy` |
| `is_openai_request_rejection_code`, `is_statusless_request_error` | `kind == FailureKind::InvalidRequest`, or the more specific kind |
| `classify_openai_transient_capacity`, `is_openai_capacity_shed_message` | `kind == FailureKind::Overloaded` |
| `reasoning::is_gemini_thought_signature_refusal` | `kind == FailureKind::UnusableReplay` |

Get a `Failure` from `Failure::from_http` for an HTTP error, from `Terminal::Failed` for an event or reply, from `chunks.failure()` for a converted stream, and from `ReplyError::Failed` for a collected one. If you only have a code, `FailureKind::from_code` returns its kind, or `None` for a code it does not know.

```rust
use koaiu_dialect::{Dialect, terminal::{FailureKind, Terminal}};
use serde_json::json;

let event = json!({"type":"response.failed","response":{"status":"failed",
    "error":{"code":"tool_rate_limit_exceeded","message":"wait"}}});
let Some(Terminal::Failed(failure)) = Terminal::read(Dialect::OpenAiResponses, &event) else {
    panic!("the event reports a failure");
};
assert_eq!(failure.kind, FailureKind::ToolRateLimit);
```

The kind is one value, so test the kinds you care about instead of combining predicates. Match with a wildcard, because kinds can be added.

## Changed behavior

| Situation | 0.1 | 0.2 |
| --- | --- | --- |
| Cross-format request, no model in the body or options | Rejected as `InvalidJson` if the field was missing. Otherwise sent with an empty model. | `DialectError::SemanticLoss` with path `/model` and code `InvalidRequest` |
| Cross-format request, `model` field missing, `with_model` set | Rejected as `InvalidJson` | Accepted with the override |
| Messages stream, a search result arrives while several blocks are open | Every block closed, in an order that varied between runs. Later arguments of an open tool call and the signature of an open thought were lost. | Only text blocks close, in index order. Tool calls and thoughts stay open until they are complete. |
| Messages stream, a `Read` call ends without a complete JSON object | The arguments were dropped | Sent as they arrived if the reply was cut off. Otherwise rejected, see the next row. |
| Messages or GenerateContent client, a finished call has arguments that are not a JSON object | Replaced by `{}` or `{"input": ...}`, or streamed as if the call were valid | `DialectError::UnexpectedShape`. A stream first delivers what came before. Chat and Responses clients still receive the text the model wrote. |
| A token limit or content filter ends the reply inside a tool call | An error or guessed arguments for some pairs | A partial stop. Clients that can show an unfinished call do. For GenerateContent and whole Messages replies the call is left out. |
| Messages stream encoder exceeds a limit or receives contradictory arguments | Reported only as an `error` event in the stream | `ChunkOutput::error` is set and `outcome` reports a failed conversion |
| GenerateContent stream with too many tools or too large arguments | Tools or arguments were dropped | A typed error |
| GenerateContent stream with parallel calls | Listed in the order they finished | Listed in the order the model made them |
| Responses stream that has reasoning only in a finished item | The reasoning was lost | Delivered to every client |
| Chat stream that returns to reasoning after its answer or a call began | The later reasoning was dropped | A new reasoning item or block at that point |
| Responses stream, converted, that names its sources live and again at the end | Clients received every citation twice, a Messages client in an empty text block | Every citation arrives once |
| Reply with several text parts or messages, streamed to Chat or GenerateContent | Citation positions counted in their own part, so they marked other text | Positions count in all text the client received |
| Chat stream, the Responses upstream searched the web | `[Web search: ...]` was added to `content`. A whole reply did not have it. | No added text in either form. Cited sources are annotations. |
| Reply of a Messages upstream that searched the web | `[Web search: ...]` and `[Web search results]` were added to the answer | `web_search_call` items for Responses, `groundingMetadata` for GenerateContent, cited sources for Chat. No added text. |
| Messages stream that is cut off inside the query of a search | Rejected | A partial stop. The search has no result. |
| Responses upstream, a search failed, Messages client | An empty list of results | `web_search_tool_result_error` with the code `unavailable` |
| Responses history with a `web_search_call`, other upstream | Rejected with `UnresolvedHistory`. `text_request_facts` reported a native history. | A search becomes text with its query and sources and is no native history. Other actions, such as a page visit, are still rejected. |
| GenerateContent reply without call IDs | Every reply began again at `call_0`. A stream also counted text and thoughts, so its numbers differed from a whole reply. | The next `call_N` that the history does not have, the same in every form. An ID from the upstream is replaced only if another call of the conversation has it. |
| GenerateContent history in which some calls have no ID | An added `call_N` could equal the ID of another call | Added IDs skip every ID in the request |
| Chat request with call IDs that differ only in their signature, converted without `clean` | Calls of different turns got the same ID. Two open calls were rejected. | Every call has its own ID and its own results. A result that does not say which call it belongs to is rejected with `UnresolvedHistory` at its `tool_call_id`. |
| Whole Chat reply with sources that are not URLs | An annotation of a type that Chat does not have | Left out, as in a stream |
| GenerateContent stream with a search and citations | Queries in one chunk, citations with their own list of sources in the last one | One complete `groundingMetadata` in the last chunk |
| Messages stream, a citation of text after a search | `cited_text` was empty | The cited text, as in a whole reply |
| GenerateContent reply with a search but no usage | Usage with zero tokens | No usage, except in a Messages stream, which requires counts |

Call IDs can therefore differ from 0.1 for the same reply. Treat them as opaque. If you store search text from Messages replies, read the items instead. A Responses history now holds a `web_search_call` where it held text, so `can_strip_optional_web_search` returns `false` for it, as it does for a Messages history with a search.

GenerateContent clients carry the model in the URL. Pass it with `RequestOptions::with_model`. Same-format requests still pass through without a model and without being parsed.

## Added

| API | Use |
| --- | --- |
| `RequestTranslation::model` | The model sent upstream, after overrides |
| `RequestTranslation::is_streaming` | Whether the converted request asks for a stream |
| `RequestTranslation::omissions` | Controls the upstream did not accept |
| `ChunkOutput::outcome` | Source completion and conversion result, as separate facts |
| `ResponseTranslator::error` | An HTTP error body in the client's format |
| `ResponseTranslator::collect` | One JSON body from an SSE reply, within limits you set |
| `ResponseTranslator::sse_from_json` | SSE from one JSON body |
| `SseChunkTranslator::failure` | Why the provider failed, for a converted stream |
| `reasoning::RequestReplay` | Checking and cleaning the history before a conversion |
| `terminal::{Failure, Terminal}` | What an upstream says about a failure or the end of a reply |
| `RequestOptions::with_model_facts` | Facts about an upstream model whose name does not tell them |

`request_with_options` and `request_value` accept `&Bytes`, a `Value`, a `RequestInput` or a `RequestReplay`. Calls with the types from 0.1 compile unchanged, except where a `&&Bytes` relied on automatic dereferencing.

The first three return `None` for a same-format body, which passes through uninspected. That means unknown. Do not replace it with an empty list, which means that nothing was dropped.

`ChunkOutput::error` keeps its meaning. It can still be empty when the provider fails or the connection closes early, depending on the format pair. Read `outcome` from `finish` to tell those cases from a completed reply. Same-format Messages and GenerateContent streams are not inspected and report `SourceOutcome::Unverified`. `Completed` means the provider ended the reply. It does not mean that usage was reported, so do not bill from it alone.

Call `error` when the HTTP status is not a success, not `json`.

If you turned a converted stream into JSON by parsing it again, use `collect` instead. It reads the upstream once, and returns a typed `ReplyError` for a failed, truncated or oversized reply. `json_stream` is a different tool. It converts a JSON body that arrives in chunks into another JSON body.

See [examples/host.rs](examples/host.rs), [examples/bridge.rs](examples/bridge.rs) and [examples/attempts.rs](examples/attempts.rs) for these calls together.
