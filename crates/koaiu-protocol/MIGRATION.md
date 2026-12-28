# Moving from koaiu-protocol 0.1 to 0.2

## Stored names of a dialect

Serde wrote two dialects differently from `as_str`. Now both use the name from `as_str`.

| Variant | Serde in 0.1 | Serde in 0.2, `as_str` in both |
| --- | --- | --- |
| `Dialect::OpenAiResponses` | `open_ai_responses` | `openai_responses` |
| `Dialect::OpenAiChatCompletions` | `open_ai_chat_completions` | `openai_chat_completions` |

The other names are the same. The old ones are no longer read, so replace them in configuration files, databases and queues. If you cannot change all data at once, map the names where you read them:

```rust
use koaiu_protocol::Dialect;
use serde::{Deserialize, Deserializer, de::Error};

#[derive(Deserialize)]
struct Route {
    #[serde(deserialize_with = "stored_dialect")]
    upstream: Dialect,
}

fn stored_dialect<'de, D: Deserializer<'de>>(source: D) -> Result<Dialect, D::Error> {
    let name = String::deserialize(source)?;
    let name = match name.as_str() {
        "open_ai_responses" => "openai_responses",
        "open_ai_chat_completions" => "openai_chat_completions",
        name => name,
    };
    name.parse().map_err(D::Error::custom)
}
```

`Dialect` also has `Display` and `FromStr`. A table of your own from names to variants is no longer needed.

## No default dialect

`Dialect::default()` was `AnthropicMessages`. A missing setting became a real format this way. Name the format, or keep an `Option<Dialect>`.

```rust
use koaiu_protocol::Dialect;
use serde::Deserialize;

// 0.1
// #[derive(Default, Deserialize)]
// struct Route { #[serde(default)] upstream: Dialect }

// 0.2
#[derive(Default, Deserialize)]
struct Route { upstream: Option<Dialect> }
```

## More reasoning levels can follow

`ReasoningEffort` is `#[non_exhaustive]`. Add a wildcard to each `match`.

```rust
use koaiu_protocol::ReasoningEffort;

fn budget(effort: ReasoningEffort) -> Option<u32> {
    match effort {
        ReasoningEffort::None => Some(0),
        ReasoningEffort::Low => Some(4_096),
        ReasoningEffort::High => Some(32_768),
        // 0.1 accepted a list of the remaining levels here.
        _ => None,
    }
}
```
