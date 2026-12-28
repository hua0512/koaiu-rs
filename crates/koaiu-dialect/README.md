# koaiu-dialect

Convert a request and its matching response between supported model protocols.
The default build works synchronously and needs no runtime.

## One request, one reply

Create a `DialectPair` with the client's format and the upstream format. Call `pair.request(&body)` before sending anything. Keep the two values from `into_parts()` together. The first is the outbound `Bytes`. The second remembers how to restore tool names, argument wrappers and call IDs. Use `into_body()` for a one-way conversion.

Consume the reply with `json(bytes)` for a complete response or `chunks()` for incremental SSE. For a parsed object use `request_value(RequestInput::Parsed(value), &options)` and `json_value(value)`. Pass `ResponseOptions::default().with_created_at(seconds)` to `reply.with_options(...)` to supply a timestamp when the upstream omits it. An explicit upstream timestamp takes precedence.

Each response consumes one handler. Start a new attempt from the original input. The caller must associate the correct transport with each handler. Verify the origin of replay material before passing it on, including inline signatures and resolved reference maps.

See the [round trip and typed failure](examples/round_trip.rs) and [asynchronous stream](examples/stream.rs) examples.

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
- Cross-format mapping can omit optional presentation fields and reorder content blocks. An unmatched Responses tool result is omitted for Chat and Messages. GenerateContent rejects it. A hosted tool that the destination cannot execute is rejected before sending.
- Unrepresentable tool schemas and opaque replay are rejected by default. Choose `permissive_tool_schema` only if dropping unsupported annotations is acceptable. For history, `omit_unusable_signatures` allows loss of native signatures and encrypted state. `strip_foreign_reasoning` additionally permits removal of foreign replay envelopes. The independent reply setting `omit_unrepresentable_replay` permits omission on the return path.
- JSON objects preserve insertion order. Do not rely on duplicate keys. Typed duplicate fields and duplicate Decisions object keys are rejected. Parsing an already constructed JSON value cannot recover duplicates. Fractional and large numbers may round with default JSON features. Enabling arbitrary precision downstream can change number formatting.
- Synchronous `push` and `finish` can return both bytes and an error. Process the bytes first. Stop at the first error. Call `finish` at EOF for incomplete trailing frames.

Empty byte bodies pass through request and complete JSON translation, even across formats. Check for a required body and validate the transport status separately. Native pass-through does not validate the provider payload.

Treat replay data as untrusted until the host verifies its issuer and intended destination. Both history loss options can keep a visible summary as a Messages thinking block with an empty signature. Some compatible services require this history. For strict endpoints, filter unsigned or unusable history before sending, or reject the request if it cannot be preserved safely. Never supply a placeholder as proof of authenticity.

## Reading SSE

The translator accepts frames up to 8 MiB including the separator. For a single complete block or an unfinished tail at EOF, `WireSseFrame::parse` checks the same limit before UTF-8 or JSON decoding. Larger inputs return `Malformed` with `FrameTooLarge` and empty raw bytes. Other malformed inputs retain their original bytes.

Cross-format conversion rejects malformed data, including invalid UTF-8 or JSON at EOF. A final valid JSON event can omit the blank separator. Complete comments and keepalives are preserved. Native paths can retain malformed wire bytes. A successful read, or even an error-free conversion, can carry a provider failure such as `response.failed` or an `error` event. Inspect the terminal status and incomplete reason. Missing usage is unknown, even when output was delivered.

Treat tool deltas as provisional. Validate call identity, authorization, schema and arguments before execution and require a successful terminal. Never execute a partial call. A Messages token cutoff can leave incomplete arguments, including an empty fragment when a wrapper could not be decoded. Messages translation tracks up to 1,024 distinct tool IDs per stream and counts retained ID bytes against its 8 MiB block storage budget.

Feed fragmented or coalesced chunks to `SseDecoder::new(max_frame_bytes)`. Its configured cap includes the separator and can be smaller or larger than 8 MiB. `next_wire_filtered` checks this cap before the filter runs, even if the filter skips decoding. A larger decoder cap leaves the translator limit unchanged. `push_filtered` takes borrowed bytes. `push_filtered_bytes` can share a contiguous owned frame. Split frames require assembly. Limit the transport chunk size too. The caller controls reconnection and replay.

`parse_sse_block` and `parse_sse_block_events` expect one framed UTF-8 block and have no byte cap. Manually constructing a frame also bypasses size checks. Enforce a limit before decoding or constructing the frame. Derive all decoded fields from the same raw block.

```rust
use bytes::Bytes;
use koaiu_dialect::sse::{WireSseFrame, parse_sse_block, parse_sse_block_events};
use koaiu_dialect::translate::MAX_SSE_EVENT_BYTES;

let block = Bytes::from_static(b"data: {}\n\n");
assert!(block.len() <= MAX_SSE_EVENT_BYTES);
let text = std::str::from_utf8(&block).unwrap();
let single = parse_sse_block(text).unwrap();
assert_eq!(parse_sse_block_events(text).unwrap(), vec![single]);
let deferred = WireSseFrame::Raw(block);
assert_eq!(deferred.raw(), b"data: {}\n\n".as_slice());
```

## Stream memory and cancellation

**Per-frame and failure recovery limits do not bound total stream memory.** A conversion can retain unfinished text, tool arguments and signatures across frames. Reconstructing the terminal response can keep earlier content in memory even after you consume the deltas.

When converting into Responses, the encoder separately limits tracked output to 1,024 items and 8 MiB of accumulated content, including text and argument deltas. Closing an item does not replenish that budget. Optional native Responses terminal reconstruction tracks up to 256 indexed items with a 4 MiB retention budget. These limits do not bound total allocations or the size of the transport stream.

For both synchronous and asynchronous conversion, cap cumulative response bytes, stream duration and active work, including concurrent streams and open tool calls. Count bytes at the input and enforce an overall deadline that includes recovery. When a budget is exhausted, stop reading and drop the stream or chunk translator. If a required terminal event is missing, treat the response as incomplete.

## Asynchronous streams

Enable `async-stream` and poll inside a Tokio runtime **with time enabled**. Failure recovery creates a timer and can panic without a time driver. `stream` accepts byte chunks. `frame_stream` accepts complete frames, including already decoded events. `json_stream` buffers at most 128 MiB when conversion or repair needs a full body.

Work advances on demand. Dropping the stream stops reads. After a conversion error, the translator may read up to 8 MiB for up to five seconds to establish source completion. Already buffered tails count toward the byte limit.

| Failure | Caller action |
| --- | --- |
| Request error | Inspect the typed error and its bounded diagnostic. Correct the input before sending. |
| Source | Handle the transport error as sensitive. Output may have reached the client. |
| Translation | Deliver any valid prefix first. No additional source evidence is required by the converter. |
| TranslationIncomplete | Treat source completion as unknown. Do not infer success from a delivered prefix. |

Avoid automatic replay once output has been delivered. Keep bodies, tool arguments, signatures and transport errors out of logs.

## Licensing

See [LICENSE](LICENSE) for the MIT terms.

## Versions and upgrades

Version 0.1.0 uses Edition 2024 and targets current stable Rust. Pre-1.0 minor upgrades can change the API. Review the conversion matrix, default options, loss diagnostics, limits and stream completion behavior. Match typed errors with a wildcard for future variants. Replay representative request and response pairs with your application's JSON features and transport chunk sizes before upgrading.
