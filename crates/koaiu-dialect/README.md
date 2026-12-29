# koaiu-dialect

Convert a request and its matching response between supported model protocols.
The default build works synchronously and needs no runtime.

The package is not on crates.io. The [repository](https://github.com/hua0512/koaiu-rs#add-it-to-your-project) shows how to add it to your project.

## One request, one reply

Create a `DialectPair` with the client's format and the upstream format. Call `pair.request(&body)` before sending anything. Keep the two values from `into_parts()` together. The first is the outbound `Bytes`. The second remembers how to restore tool names, argument wrappers and call IDs. Use `into_body()` for a one-way conversion.

Consume the reply with `json(bytes)` for a complete response or `chunks()` for incremental SSE. `json` returns a `ReplyError` if a body in another format reports a failure, does not say how the reply ended or cannot be converted. It never turns such a body into an answer. For a parsed object use `request_value(value, &options)` and `json_value(value)`. Pass `ResponseOptions::default().with_created_at(seconds)` to `reply.with_options(...)` to supply a timestamp when the upstream omits it. An explicit upstream timestamp takes precedence.

Before sending, `model()` and `is_streaming()` give the effective values, which GenerateContent needs for its URL. `omissions()` lists request controls the upstream format or model did not accept, such as `/seed`. It also counts tool calls, results and other content of the history that were left out, and `repairs()` counts calls and results that were kept in another way. [Broken tool histories](#broken-tool-histories) explains both. All four return `None` for a request that keeps its format, because it passes through uninspected. That means unknown. For a request that changes its format the model is always known.

### When the client gets no answer

Each refusal has a status and a body in the client's own error format.

| What happened | Use |
| --- | --- |
| The request cannot be converted | `Failure::from_request_error(&error)` |
| The upstream answered with an error status | `reply.error(status, body)`, also if a proxy sent HTML or nothing |
| A whole reply failed, ended early or cannot be converted | `Failure::from(reply_error)` |
| You decide it, for example after a timeout | `Failure::new(FailureKind::Timeout, message)` |

Call `http_status()` and `to_body(client)` on a `Failure`. Headers such as `retry-after` remain yours to forward. A stream that already began cannot change its status. There the converted events tell the client, and `outcome` tells you.

```rust
use bytes::Bytes;
use koaiu_dialect::{Dialect, DialectPair, Failure};

let pair = DialectPair {
    client: Dialect::AnthropicMessages,
    upstream: Dialect::OpenAiChatCompletions,
};
let request = Bytes::from_static(
    br#"{"model":"m","max_tokens":9,"messages":[{"role":"user","content":"hi"}]}"#,
);
let (_outbound, reply) = pair.request(&request).unwrap().into_parts();

// The connection closed inside the JSON text.
let error = reply.json(Bytes::from_static(br#"{"id":"r","choices":[{"#)).unwrap_err();
let failure = Failure::from(error);
assert_eq!(failure.http_status(), 502);
assert!(failure.to_body(pair.client).starts_with(br#"{"type":"error""#));
```

### When the client and the upstream disagree about streaming

Set the upstream's mode with `RequestOptions::with_streaming`. Then use one of these on the same handler. Both work without a runtime and return a `ReplyError` before anything is delivered.

| Upstream sends | Client wants | Call |
| --- | --- | --- |
| SSE | One JSON body | `collect(CollectLimits { wire_bytes, reply_bytes })`, then `push` and `finish` |
| One JSON body | SSE | `sse_from_json(&body, max_bytes)` |

`ReplyError` separates a provider failure, which has a status and an error body for the client, from a reply that ended early, a limit that was exceeded and content that cannot be converted. A stop for a token limit or a content filter is a complete reply with that stop reason. The limits are required because no default fits every host. `reply_bytes` counts retained content. The JSON body can be larger by its syntax and escapes.

Both work for same-format pairs too, where they keep fields that this crate does not know. `sse_from_json` cannot recover the original timing, so each piece of content arrives in one delta. `collect` leaves out usage that the provider did not report. A cross-format Messages stream always reports counts, with zero for unknown ones, so [measure the upstream reply](#counting-tokens) for accounting.

Each response consumes one handler. Start a new attempt from the original bytes, not from a parsed copy. Copying a parsed body usually costs more than decoding it again, and nothing has to stay in memory while you wait for the first upstream. The caller must associate the correct transport with each handler.

A handler reads one connection. If you connect again and the provider repeats or resumes the reply, use a new handler. It knows nothing of the first connection, so it needs the reply from the start. A resumed Messages reply numbers its blocks from the start again and marks the deltas that it repeats with `replayed: true`. They are a part of its blocks like any other delta, so this field is not read, and nothing is removed because it looks the same. Only you know what your client already has. A display that still has the first part can skip these deltas, but nothing that builds the blocks can. A Messages reply that starts again in the same handler cannot be converted or collected, and events after its end are ignored.

### Checking the history

Signatures and encrypted reasoning only work with the account that issued them, and a client can send back anything. Verify their origin before you pass them on.

| Step | Call |
| --- | --- |
| Read the request | `RequestReplay::read(&body, client)` |
| Collect what to look up | `visit`, or `visit_required` for state that the history cannot do without |
| Remove what the chosen upstream did not issue | `clean(ReplayTrust::new(keep))` |
| Convert | `pair.request_with_options(replay, &options)` |

A body without replay fields is not parsed, and an unchanged body keeps its bytes. The one exception is a JSON object that repeats a key. The last value counts and the body is written again without the others, so that the upstream cannot read a value you never saw. `ReplayTrust` is used up by one `clean`, because the next attempt can go to another account. Cleaning keeps visible text and calls with their arguments and order.

Compare a whole material with your records, for example by a digest of its serialized form. Finding a known signature somewhere inside it proves nothing, because the client writes everything around it. To record what a reply issues, call `visit_opaque_materials` on each material from `visit_response_replay_materials`. The records then match what `clean` asks about.

Chat has no field for the signature of a Gemini call, so the call ID carries it, and clients of every format send such an ID back. Only IDs in that exact form are read as signed. If `clean` removes the signature, the call and all its results change to the plain ID together. A plain ID that is already taken gets a number, so two calls never share one ID. All other IDs stay as they are. A conversion of a Chat request that was not cleaned names its calls by the same rule. It says nothing about the origin of the signatures.

`clean` returns `UnrecoverableHistory` and changes nothing if state from another issuer cannot be removed safely. `reason()` is `Compaction` for a Responses compaction without a readable summary, and `UnresolvedId` for a signed ID whose call or item is missing or not certain. `material()` names the state. Route such a request to the issuer or reject it.

For requests that refer to stored Gemini signatures, look up `gemini_signature_keys` and pass the result both to `ReplayTrust::with_gemini_signatures` and to `RequestOptions::with_resolved_gemini_signatures`. `drop_item_ids` is a separate choice for Responses items whose IDs belong to another account.

### Broken tool histories

A user can go on before a tool has answered, and a client can lose or repeat a result. Messages, Chat Completions and GenerateContent accept no such history. They require one result for every call, directly after it. A converted request is brought into the form that its upstream needs, by the same rules for every client, and it reports how:

| In the history | What the upstream gets | Report |
| --- | --- | --- |
| A result comes after another message or a later call | The result, directly after its call | `Repair::MovedResults` |
| A call has no result | Nothing. With `mark_unanswered_calls`, Messages gets the call and an error result | `Omission::UnansweredCalls` or `Repair::MarkedCalls` |
| The arguments of a call are no JSON object | An object with their text as `invalid_arguments`. Chat Completions gets this only if they are not JSON | `Repair::WrappedArguments` |
| A call has no name | Neither the call nor its result | `Omission::MalformedCalls` and `UnmatchedResults` |
| A call is marked as unfinished | Neither the call nor its result, nor reasoning that led only to it | `Omission::UnansweredCalls` and `UnmatchedResults` |
| A result has no call before it | Nothing | `Omission::UnmatchedResults` |
| A result repeats the last one of its call in every detail | The result once | `Omission::RepeatedResults` |
| A call has two results that differ | Refused | `ConversionCode::UnresolvedHistory` |
| An item or content part has no form there | Nothing. GenerateContent can refuse the request instead | `Omission::UnsupportedContent` |

Responses has a place for most of this. It gets late results, calls without a result, invalid arguments and results that differ as they are.

```rust
use koaiu_dialect::{Dialect, DialectPair, RequestOptions, diagnostics::Repair};
use serde_json::json;

let pair = DialectPair {
    client: Dialect::OpenAiResponses,
    upstream: Dialect::AnthropicMessages,
};
let options = RequestOptions::default().mark_unanswered_calls();
let sent = pair.request_with_options(json!({"model":"m","input":[
    {"type":"function_call","call_id":"c1","name":"clock","arguments":"{}"},
    {"role":"user","content":"Never mind."}]}), &options)?;
assert_eq!(sent.repairs(), Some(&[Repair::MarkedCalls(1)][..]));
# Ok::<(), koaiu_dialect::DialectError>(())
```

`mark_unanswered_calls` applies only to requests that are converted to Messages. The error has a fixed text. It says that the conversation has no result for the call and that it is not known whether the tool ran. The tool may have done its work, so this is no reason to run it again.

- A result never answers a later call. One without a call is not sent as text either, because nobody asked for what it says. The same holds for a message with the role of a tool that names no call.
- Two results differ if anything in them does, also an image, an error flag or a field that the upstream has no place for. Nothing tells which one is right, so the choice is yours.
- A request is refused if a result could belong to several calls. That is so if two calls of one turn have its ID, or if an earlier call with this ID still waits after the latest one got its result. In a Responses request, an empty ID is one that can repeat.
- A call whose signature the upstream can check is left out only with `omit_unusable_signatures`. It never gets other arguments, because the signature would not fit them. Such a request is refused.
- The reports contain counts and no names, IDs or contents. Each converted request has its own, so an attempt with another upstream starts again from the client's bytes.
- `Some(&[])` means that nothing was left out or repaired.
- If nothing of the conversation is left, the request is refused with `ConversionCode::UnresolvedHistory` and the path of the client's list, such as `/messages`.
- After a repair or an omission, the last message can be one of the assistant. Check this if your upstream needs one of the user there.

### Models that the name does not describe

A cross-format conversion follows the published rules of models it knows by name, for example which Claude models take a temperature. Supply `ModelFacts` for an alias, a deployment name or a newer model.

```rust
use koaiu_dialect::{ModelFacts, RequestOptions};
use koaiu_models::ModelQuery;

// `prod-chat` is this host's name for a published model.
let behind = ModelQuery { provider: "openai", id: "gpt-6-sol" }.resolve();
let facts = ModelFacts::default()
    .rules_of(behind.id())
    .reasoning(behind.reasoning().map(|fact| fact.value))
    .max_output_tokens(behind.max_output_tokens().map(|fact| fact.value));
let options = RequestOptions::default()
    .with_model("prod-chat")
    .with_model_facts(facts);
```

`None` means unknown and changes nothing. `Some(false)` leaves the control out and reports it in `omissions()`. A fact never relaxes a rule of the format. A request that needs what the model cannot do is still rejected.

### Reading failures and terminals

`terminal::Failure::from_http(upstream, status, &body)` reads an error once. Its `kind` tells billing from an ordinary rate limit even if both arrive as 429, and it names tool rate limits, content policy, overload and unusable replay state. The provider's code, type and message are there for your own rules. A converted stream keeps the same value in `chunks.failure()`, and `ReplyError::Failed` carries it for whole replies.

`terminal::Terminal::read(upstream, &value)` reads one native event or whole reply that you already parsed. It returns the end as completed, incomplete with its reason, or failed, and `None` if the reply has not ended. Neither type says whether to retry.

For Messages, only `stop_reason` decides, here and in conversions. The token limits, `schema_enforcement_failed` and `server_timeout` are incomplete, and `refusal` is filtered. A reason that is not known counts as completed. The provider's `stop_details` stay in the native value, because other formats have no place for them. Other formats have no names for the two causes that are not token limits either, so Chat clients get `length` and Responses clients `max_output_tokens`.

### Counting tokens

`usage::Usage` reads the counts of a native reply. It takes values that you already parsed, keeps only numbers and needs no conversion.

```rust
use koaiu_dialect::{Dialect, usage::{Counter, Usage}};
use serde_json::json;

let upstream = Dialect::OpenAiChatCompletions;
// Pass each event of a stream. For a whole reply, use `Usage::read`.
let mut usage = Usage::new(upstream);
usage.observe(&json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}));
usage.observe(&json!({"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":7,
    "prompt_tokens_details":{"cached_tokens":64}}}));

assert!(usage.is_final());
let tokens = usage.tokens().unwrap();
assert_eq!((tokens.input().uncached(), tokens.input().cache_read()), (36, 64));
// Not reported is not zero.
assert_eq!(usage.count(Counter::Reasoning).reported(), None);
```

| Question | Call |
| --- | --- |
| What did the provider report? | `count(counter)` is `Missing`, `Reported` or `Invalid`. `null` is missing. |
| Were they reported at the end of the reply? | `is_final()`. It is false for a stream that broke off and for the placeholder at the start of a Messages stream. It does not show that the counts are complete or right. |
| How many tokens are that? | `tokens()` puts each token in one bucket, or fails with the counter that is missing, invalid or contradicts the others. |

A counter means the same for every format. `Input` includes both cache buckets and `Output` includes reasoning. All image counts are tokens and never the number of pictures. Later reports replace earlier ones and keep what they do not mention. A new input or output count without a total makes the old total void.

`tokens()` treats a cache count that is missing as no use of the cache. It leaves out audio and the cache lifetimes of Messages, which only `count` has. If a service counts reasoning next to the output, its total contradicts the sum. Then decide by the counts what that service means. A reply that failed can have final counts, and final counts do not say that a reply is good.

### Continuing a Responses conversation

A client can send `previous_response_id` and only the new input. If the upstream does not store responses, `ResponsesHistory` supplies the rest.

| Step | Call |
| --- | --- |
| Record a finished turn | `ResponsesHistory::record(&request, &reply)` with the request that was sent, and a whole reply or the last event of a stream |
| Store it | `response_id()` and `items()`, or `into_parts()` and later `from_parts(id, items)` |
| Continue | `history.apply(&mut next)`. The IDs must match. On an error `next` is unchanged. |
| Check the tool results | `analyze_tool_output_continuation(&next).validate_inline()` |
| Check encrypted items if another account can get them | `RequestReplay`, as [above](#checking-the-history) |

Items are copied as they are, in their order. Instructions, tools and all other controls are those of the next request. Settings inside the input, such as `additional_tools` and `configuration_update`, are items and stay in the history, so a client that sends its `additional_tools` again has them twice. Failed and unfinished replies are refused. If the event type and the status contradict each other, a failure in either one counts, and a status that is still running or unknown means that the reply is unfinished. A reply that was cut short loses the calls that it did not finish, and every `function_call` whose arguments are not a text with complete JSON. A completed reply loses only the calls that have the status `incomplete` themselves. Either way, reasoning that led to nothing else goes with them. An unfinished call stays if another one has the same ID, because a result for it could otherwise pass for one of that call. It then gets the status `incomplete` if it does not have it, and nothing else in it changes. Until a new call has this ID, no result for it is accepted, not even one that was meant for the other call, because nothing tells them apart. The provider can still refuse a request with such an item. A history that you stored comes back as it was, so store whole items in their order. `type`, `call_id` and `status` decide which call can have a result. If you drop the `status` of an `incomplete` call, it looks like a complete one, and nothing can detect that. For Messages blocks, the same holds for `type` and `incomplete`. The check of the tool results refuses a result for an `incomplete` call, and a conversion leaves out both, also if the client sent them itself.

`apply` uses the history up and moves its items. Clone it if several requests can continue the same response. Who may continue a response, and for how long, is up to you.

See the [round trip and typed failure](examples/round_trip.rs), [host with a failing upstream](examples/host.rs), [bridge between SSE and JSON](examples/bridge.rs), [two accounts with their own history](examples/attempts.rs), [interrupted conversation](examples/interrupted.rs), [ledger](examples/usage.rs), [conversation without stored responses](examples/history.rs) and [asynchronous stream](examples/stream.rs) examples. A [whole small gateway](https://github.com/hua0512/koaiu-rs/blob/main/standalone/src/main.rs) uses them together.

## Text conversion

All pairs among Chat Completions, Responses, Messages and GenerateContent support plain text in each operation below. For requests the destination is upstream. For replies it is the client. A provider can impose additional rules.

| Destination | Request | Complete JSON response | SSE response |
| --- | --- | --- | --- |
| Chat Completions | Messages and tool history | Choices and finish reason | Choice deltas and a final `[DONE]` |
| Responses | Input items, instructions and tools | Ordered output items | Indexed lifecycle events and a terminal response |
| Messages | Content blocks and tool results | Message with stop reason | Block events followed by `message_stop` on success |
| GenerateContent | Contents and parts, model supplied separately | Candidates and finish reason | Candidate chunks with a final finish reason |

Decisions uses `decisions::parse_request`, followed by `encode_for_upstream` and a single `inspect` on the reply. It supports the OpenAI Decisions and System One request formats, including capability checks for the selected target. Native System One preserves raw state and question numbers. Cross-format conversion uses the JSON value representation.

Other identifiers, including speech, transcription, realtime, video and standalone search, have no cross-format text conversion. Their same-format path passes the body through.

## Fidelity and limits

- An unchanged native body shares its original `Bytes`, preserving unknown fields, key order and number spelling. Native reasoning restoration, Responses metadata or terminal repair, and requested Chat normalization can rewrite bodies.
- Cross-format conversion needs a model. `with_model` takes precedence over the body and supplies the one a GenerateContent client carries in its URL. Without either, the request is rejected at `/model`. Same-format requests have no such requirement.
- Cross-format mapping can omit optional presentation fields and reorder content blocks. Of the controls, `omissions()` covers those of the request only. It does not list options nested in tools or content, or values adjusted to a supported level. A hosted tool that the destination cannot execute is rejected before sending.
- Citation positions count in the text that the client receives, also if it joins several parts. They are characters, or bytes for GenerateContent. A position that is not known is left out. A Messages reply cites only next to a search it contains, and a Messages stream only while that text is still open. Other sources follow the text as links. Source types other than URLs do not reach Chat clients.
- The query and the results of a search are not added to the text of an answer. Responses clients get `web_search_call` items, Messages clients search blocks and GenerateContent clients `groundingMetadata`. A Chat reply has no field for a search. Chat clients get the cited sources as annotations, but neither the query nor other results.
- Of a Messages search, other formats get the query and the URLs of the results. Encrypted contents, page ages and error codes are lost, for Responses clients the titles as well. A search that failed, or whose result is not in the reply, has the status `failed` in Responses and looks like one without results in GenerateContent. Other server tools of a Messages upstream, such as page fetches and code execution, are left out.
- Page visits of a Responses reply have no form elsewhere. Chat clients do not get them. Messages and GenerateContent clients get text such as `[Opened web page: ...]`, which can break an answer in a requested JSON format.
- A search in a Responses history is sent to other formats as text with its query and sources, like a Messages search without encrypted results. Page visits in a history are rejected, because only the provider knows what the model read.
- Each call of a conversation has its own ID. A call keeps the one it comes with. If it has none, or another call has the same, it becomes the first free name of `call_0`, `call_1` and so on. GenerateContent can leave IDs out, the old Chat field `function_call` has no place for one, and some servers count from zero in every reply. The names depend only on the request and the order of the calls, so whole, streamed and bridged replies agree. Turns that the client leaves out of the request cannot be considered. A Messages reply in which a call has no ID, or two have the same, is refused, because that format requires them.
- The same holds for a history that has one ID in several turns. A result belongs to the latest call with its ID.
- Chat clients that send `functions` get calls in `tool_calls`, not in `function_call`. In their history, a `role: "function"` message has only a name. It answers the latest turn that called this function, in the order of the calls. The same holds for GenerateContent results without an ID. If such a turn has more calls than results, the request is refused, because nothing tells which call has none.
- A GenerateContent stream reports searches and citations together in its last chunk, up to 1,024 entries and 1 MiB.
- A Chat stream can return to reasoning after a part of the answer or between calls. Each return becomes a new reasoning item or block at that point. After 128 of them the last one takes the rest. A whole Chat reply has one field for reasoning, so it comes first there.
- Other formats than Responses have no namespaces for tools. There, the tool `read` in the namespace `files` is `files__read`, in replies as in requests. Long names are shortened with a hash. If that gives two tools the same name, the conversion fails. A stream that shows the namespace only after the call has started leaves a live client with the name `read`.
- The raw reasoning and the summary of a Responses item are separate texts, but other formats have one field for both. A stream fills it with the deltas as they come, and a whole reply with the summary if there is one.
- A Responses stream repeats finished texts and calls. A copy can add to what was streamed, but a contradiction is an error. This also holds for `collect` in the same format, while a native stream passes through unchanged.
- Unrepresentable tool schemas and opaque replay are rejected by default. Choose `permissive_tool_schema` only if dropping unsupported annotations is acceptable. For history, `omit_unusable_signatures` allows loss of native signatures and encrypted state. `strip_foreign_reasoning` additionally permits removal of foreign replay envelopes. The independent reply setting `omit_unrepresentable_replay` permits omission on the return path.
- JSON objects preserve insertion order. Do not rely on duplicate keys. Typed duplicate fields and duplicate Decisions object keys are rejected. Parsing an already constructed JSON value cannot recover duplicates. Fractional and large numbers may round with default JSON features. Enabling arbitrary precision downstream can change number formatting.
- Synchronous `push` and `finish` can return both bytes and an error. Process the bytes first. Stop at the first error. Call `finish` at EOF for incomplete trailing frames.
- An empty `error` does not prove success. A provider failure or an early disconnect can be converted without one. Check `finish().outcome`, where `source` and `conversion` are separate facts and `succeeded()` requires both. Same-format Messages and GenerateContent streams are not inspected and report `Unverified`.

A body that changes its format must be complete. An empty request is an error, and so is an empty reply. Optional lists, texts and switches that are `null` count as absent. A body that keeps its format is not checked, and an empty one stays empty.

Treat replay data as untrusted until the host verifies its issuer and intended destination. Both history loss options can keep a visible summary as a Messages thinking block with an empty signature. Some compatible services require this history. For strict endpoints, filter unsigned or unusable history before sending, or reject the request if it cannot be preserved safely. Never supply a placeholder as proof of authenticity.

## Reading SSE

The translator accepts frames up to 8 MiB including the separator. For a single complete block or an unfinished tail at EOF, `WireSseFrame::parse` checks the same limit before UTF-8 or JSON decoding. Larger inputs return `Malformed` with `FrameTooLarge` and empty raw bytes. Other malformed inputs retain their original bytes.

Cross-format conversion rejects malformed data, including invalid UTF-8 or JSON at EOF. A final valid JSON event can omit the blank separator. Complete comments and keepalives are preserved. Native paths can retain malformed wire bytes. A successful read, or even an error-free conversion, can carry a provider failure such as `response.failed` or an `error` event. Inspect the terminal status and incomplete reason. Missing usage is unknown, even when output was delivered.

Treat tool deltas as provisional. Validate call identity, authorization, schema and arguments before execution and require a successful terminal. Never execute a partial call. A Messages token cutoff can leave incomplete arguments, including an empty fragment when a wrapper could not be decoded. Messages translation tracks up to 1,024 distinct tool IDs per stream and counts retained ID bytes against its 8 MiB block storage budget.

A converted Responses stream sends `response.output_item.done` only for a complete call. An unfinished one is only in the output of the last event, with the status `incomplete`. The reply around it can still be `completed`, so read the status of each call. Other formats cannot mark a single call. Their whole replies leave it out if its arguments are empty or look complete. A Chat stream holds back the last bracket until the call has ended, so an unfinished one never looks complete. If the arguments are a plain value and no object or list, it holds back all of it. A Messages stream closes the block with `incomplete: true`, which this library reads. A client that does not know this field sees a normal block. It cannot tell the call from one that it should run, because all of the arguments may be there and `stop_reason` can be `tool_use` for another call. Converting or collecting a Responses or Chat stream fails if its events disagree about the identity or the text of a call, before the client gets that event.

A Messages provider can say itself that it did not finish a block, with `incomplete: true` or the type `incomplete_tool_use`. The block can have this, or the event that opens or closes it. A whole reply has such a block in `incomplete_content`, apart from the complete ones. A call is then unfinished whatever its arguments and the stop reason are, and the other calls of the reply stay complete. A text gets the status `incomplete` in Responses. Whole replies in other formats contain it only if they say that the reply was cut short. A live client has already received it.

`incomplete_content` only informs. Never run a call from it, and do not send its blocks back. If a client does, a conversion leaves them out of the history, as well as a result for such a call. A call with the type `incomplete_tool_use` that has both `tool_use_id` and `id`, with different values, is an error in a history or in the content of a reply, because a result could then answer the wrong call.

For a Messages client, `collect` and `sse_from_json` change between the two forms, so a block with a mark is never in the `content` of a collected reply. A block that has no type of its own for this, such as a thought or a search, keeps its type there and has `incomplete: true`. An entry that cannot be a block of a stream stays in the list on `message_start`, and other formats ignore it. This is one without a known form, a call that does not show one clear ID, or one with the ID of a complete block. A native request, or a reply that stays in its form, is not changed. There the client has to read the mark.

A free-form tool becomes a function with the member `input` for upstreams without such tools. The reply returns exactly this text, or all of the arguments if they are plain text. A broken object with this member, or one that has it twice, is an error.

Feed fragmented or coalesced chunks to `SseDecoder::new(max_frame_bytes)`. A blank line ends a frame. It and the line before it can each end with LF or CRLF. The configured cap includes the blank line and can be smaller or larger than 8 MiB. `next_wire_filtered` checks this cap before the filter runs, even if the filter skips decoding. A larger decoder cap leaves the translator limit unchanged. `push_filtered` takes borrowed bytes. `push_filtered_bytes` can share a contiguous owned frame. Split frames require assembly. Limit the transport chunk size too. The caller controls reconnection and replay.

`parse_sse_block_events` expects one framed UTF-8 block and has no byte cap. One block can hold several events. If you need exactly one, check the count instead of taking the first. Manually constructing a frame also bypasses size checks. Enforce a limit before decoding or constructing the frame. Derive all decoded fields from the same raw block.

```rust
use bytes::Bytes;
use koaiu_dialect::sse::{WireSseFrame, parse_sse_block_events};
use koaiu_dialect::translate::MAX_SSE_EVENT_BYTES;

let block = Bytes::from_static(b"data: {}\n\n");
assert!(block.len() <= MAX_SSE_EVENT_BYTES);
let text = std::str::from_utf8(&block).unwrap();
assert_eq!(parse_sse_block_events(text).unwrap().len(), 1);
let deferred = WireSseFrame::Raw(block);
assert_eq!(deferred.raw(), b"data: {}\n\n".as_slice());
```

## Stream memory and cancellation

**Per-frame and failure recovery limits do not bound total stream memory.** A conversion can retain unfinished text, tool arguments and signatures across frames. Reconstructing the terminal response can keep earlier content in memory even after you consume the deltas.

When converting into Responses, the encoder separately limits tracked output to 1,024 items and 8 MiB of accumulated content, including text and argument deltas. Closing an item does not replenish that budget. Optional native Responses terminal reconstruction tracks up to 256 indexed items with a 4 MiB retention budget. These limits do not bound total allocations or the size of the transport stream.

For both synchronous and asynchronous conversion, cap cumulative response bytes, stream duration and active work, including concurrent streams and open tool calls. Count bytes at the input and enforce an overall deadline that includes recovery. When a budget is exhausted, stop reading and drop the stream or chunk translator. If a required terminal event is missing, treat the response as incomplete.

## Asynchronous streams

Enable `async-stream` and poll inside a Tokio runtime **with time enabled**. Failure recovery creates a timer and can panic without a time driver. `stream` accepts byte chunks. `frame_stream` accepts complete frames, including already decoded events. `json_stream` buffers at most 128 MiB when conversion or repair needs a full body.

The items do not show how the reply ended, because each format has its own event for that. Read `outcome()` and `failure()` of the stream after the last item.

Work advances on demand. Dropping the stream stops reads. After a conversion error, the translator may read up to 8 MiB for up to five seconds to establish source completion. Already buffered tails count toward the byte limit.

| Failure | Caller action |
| --- | --- |
| Request error | Inspect the typed error and its bounded diagnostic. Correct the input before sending. |
| Source | Handle the transport error as sensitive. Output may have reached the client. |
| Translation | Deliver any valid prefix first. No additional source evidence is required by the converter. |
| TranslationIncomplete | Treat source completion as unknown. Do not infer success from a delivered prefix. |

`json_stream` has only two kinds of error, `Source` and `Reply`. The second holds a `ReplyError`.

Avoid automatic replay once output has been delivered. Keep bodies, tool arguments, signatures and transport errors out of logs.

## Licensing

See [LICENSE](LICENSE) for the MIT terms.
