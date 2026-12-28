# Moving from koaiu-dialect 0.1 to 0.2

This release replaces groups of helper functions by a few operations and has no deprecated forwarders. It also adds evidence that callers previously had to work out themselves. Read [Changed behavior](#changed-behavior) even if your code compiles. `koaiu-models` has [its own guide](../koaiu-models/MIGRATION.md). `koaiu-protocol` is unchanged.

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

An empty cross-format body still passes through as before. It has no model, so handle `RequestTranslation::model` returning `None` before you build a URL.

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

The first three return `None` for a body that passed through uninspected, which includes an empty one. That means unknown. Do not replace it with an empty list, which means that nothing was dropped.

`ChunkOutput::error` keeps its meaning. It can still be empty when the provider fails or the connection closes early, depending on the format pair. Read `outcome` from `finish` to tell those cases from a completed reply. Same-format Messages and GenerateContent streams are not inspected and report `SourceOutcome::Unverified`. `Completed` means the provider ended the reply. It does not mean that usage was reported, so do not bill from it alone.

`ResponseTranslator::json` still rejects Messages and Responses error bodies. Call `error` when the HTTP status is not a success.

If you turned a converted stream into JSON by parsing it again, use `collect` instead. It reads the upstream once, and returns a typed `ReplyError` for a failed, truncated or oversized reply. `json_stream` is a different tool. It converts a JSON body that arrives in chunks into another JSON body.

See [examples/host.rs](examples/host.rs), [examples/bridge.rs](examples/bridge.rs) and [examples/attempts.rs](examples/attempts.rs) for these calls together.
