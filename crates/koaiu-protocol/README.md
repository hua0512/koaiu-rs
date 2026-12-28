# koaiu-protocol

Wire identifiers, reasoning limits and checked usage counts for Rust.
This library depends only on Serde.

Use `ReasoningEffort::from_request_str` on a supplied string. Keep an absent field separate from the recognized value `ReasoningEffort::None`. Unrecognized strings return `None`. Use the protocol's Serde spelling for serialization. For example, `Dialect::OpenAiResponses` serializes as `"open_ai_responses"` and its `as_str()` identifier is `"openai_responses"`.

## Counting tokens

Use `InputTokens::from_inclusive` when the input total already includes cache reads and writes. It limits reads first and writes to what remains. Use `InputTokens::from_buckets` for disjoint counts. That constructor and `TokenUsage::new` reject integer overflow. Reasoning and image counts are subsets. Adding them to the total would double count them.

See the [counts example](examples/counts.rs) for a complete calculation. Run it with `cargo run --example counts` from this package.

The code uses the MIT license. See [LICENSE](LICENSE).

## Versions and upgrades

Version 0.1.0 uses Edition 2024 and targets current stable Rust. On pre-1.0 upgrades, review minor-version changes to enum variants, names, aliases, limits and the handling of missing counts. Include a wildcard in matches on non-exhaustive types. Compare the spelling used by each wire format before changing stored identifiers.
