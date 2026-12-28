# koaiu-protocol

Wire identifiers, reasoning limits and checked usage counts for Rust.
This library depends only on Serde.

The package is not on crates.io. The [repository](https://github.com/hua0512/koaiu-rs#add-it-to-your-project) shows how to add it to your project.

```rust
use koaiu_protocol::{Dialect, ReasoningEffort};

let format: Dialect = "openai_responses".parse().unwrap();
assert_eq!(format, Dialect::OpenAiResponses);
assert_eq!(ReasoningEffort::from_request_str("extra-high"), Some(ReasoningEffort::Xhigh));
```

## Names

A `Dialect` has one name. `as_str`, `Display`, `FromStr` and Serde all use it, so you can write it to a configuration file and read it back. The error for an unknown name lists the known ones.

Use `ReasoningEffort::from_request_str` on a supplied string. Keep an absent field separate from the recognized value `ReasoningEffort::None`. Unrecognized strings return `None`.

Both enums are `#[non_exhaustive]`. Include a wildcard arm when matching them.

## Counting tokens

Use `InputTokens::from_inclusive` when the input total already includes cache reads and writes. It limits reads first and writes to what remains. Use `InputTokens::from_buckets` for disjoint counts. That constructor and `TokenUsage::new` reject integer overflow. Reasoning and image counts are subsets. Adding them to the total would double count them. All of them are tokens. An image count is never the number of pictures.

See the [counts example](examples/counts.rs) for a complete calculation. Run it with `cargo run --example counts` from this package.

## License

See [LICENSE](LICENSE) for the MIT terms.
