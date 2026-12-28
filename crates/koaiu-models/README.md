# koaiu-models

Ask what a model can do at the service you use: its context window, limits, input kinds, tools, structured output and reasoning levels. The answers come from data in the package. There is no client and no network access.

The package is not on crates.io. The [repository](https://github.com/hua0512/koaiu-rs#add-it-to-your-project) shows how to add it to your project.

```rust
use koaiu_models::{EffortFit, FactSource, ModelQuery};

let model = ModelQuery { provider: "openai", id: "gpt-6.2-sol" }.resolve();
let limit = model.prompt_limit().unwrap();
assert_eq!((limit.value, limit.source), (922_000, FactSource::Vendor));
assert_eq!(model.tools().map(|tools| tools.value), Some(true));
assert_eq!(model.effort("minimal"), EffortFit::Unsupported);

let model = ModelQuery { provider: "openrouter", id: "qwen/qwen3.8-max" }.resolve();
assert_eq!(model.context_window().unwrap().source, FactSource::Catalog);
assert_eq!(model.effort("xhigh"), EffortFit::Listed("xhigh"));

// `None` means that nobody states it. It does not mean no.
let model = ModelQuery { provider: "openrouter", id: "acme/qwen3.8-max" }.resolve();
assert_eq!(model.tools(), None);
```

`provider` is the service that gets the request, by its name in models.dev, and `id` is the model as that service names it. Names of your own, such as `prod-1`, work too, but then nothing counts as confirmed for the service. Leave `provider` empty to ask about the model alone. `resolve()` always succeeds. The first call reads the embedded data, which takes a few milliseconds.

## Every answer has a source

| Source | Who says it | Verified |
| --- | --- | --- |
| `Local` | You, for exactly this model | yes |
| `Discovered` | The service, and you passed it on | no |
| `Vendor` | The vendor's documentation, and you asked about its own service or about none | yes |
| `Provider` | models.dev, for this service and this model | no |
| `Catalog` | models.dev, for this name at some service | no |
| `VendorElsewhere` | The vendor's documentation, and you asked about another service | no |
| `Related` | models.dev, for the name without a date, a tag or the prefix of a service | no, an estimate |

For each field the first source in this order wins. `Related` is only used if the catalog does not have the name at all.

A limit that the vendor documents also caps what any service states. Only a local fact can exceed it.

What a vendor documents is no proof for a reseller, another region or a plan for coding tools. Kimi's own API takes low, high and max for `kimi-k3.1-pro`, and Alibaba documents medium too. So `moonshotai` and `alibaba` get different answers, and `moonshotai-cn` and `kimi-code-plan-global` are services of their own.

`evidence()` returns what each source says, so you can show why a value was chosen and who disagrees. The [conflict example](examples/conflict.rs) does that. `native()` asks the vendor's rules alone.

## Limits

| Method | Meaning |
| --- | --- |
| `context_window()` | Tokens of the prompt and the reply together |
| `max_input_tokens()` | The largest prompt, if it has a limit of its own |
| `max_output_tokens()` | The largest reply |
| `prompt_limit()` | The smaller one of the first two. It ignores estimates. |

If a limit depends on a setting, the answer is the one that is always safe. `qwen4-max` can write 262,144 tokens with thinking and 131,072 without. `qwen::limits` has the numbers for each mode, and `with_local` applies them.

## Reasoning levels

`reasoning_efforts()` returns the levels of the model. The set is empty if the model is known not to reason, and `None` if nobody lists its levels. `effort(label)` fits one level to the model. Case and separators do not matter.

| Result | Meaning |
| --- | --- |
| `Accepted(level)` | The model takes it. You stated it, or the vendor documents it. At another service, that one has to list it too. |
| `Substituted(level)` | The model does not take it. The vendor's nearest level is this, under the same conditions. |
| `Listed(level)` | Somebody lists it, but nothing confirms it for this service |
| `Unsupported` | The model does not take it and nothing replaces it |
| `Unlisted` | Somebody lists other levels, but not this one |
| `Unknown` | Nothing is known, or there is only an estimate |

To try a listed level is your decision, so `EffortFit::level()` returns only accepted and substituted ones. Use `EffortLevels::shared_by` for a request that can go to several models. It keeps the levels that all of them list, and returns `None` if the levels of one are unknown.

`messages_effort` answers for endpoints that speak Anthropic Messages. The rules for Qwen are about Chat Completions, so nothing is confirmed there.

A switch for thinking is not a level. `MiniMax-M3` reasons and has an empty set, see `minimax::profile`. The level that a model uses if you name none is in the profiles too, for example `kimi::profile("kimi-k3").default_effort`.

## Add your own facts

A deployment name says nothing about the model behind it. State what you know, for example from a configuration file, or pass on what the service reports in its list of models.

```rust
use koaiu_models::{Capabilities, EffortFit, ModelQuery};

let stated: Capabilities = serde_json::from_str(
    r#"{"context_window": 200000, "tools": true, "reasoning_efforts": ["low", "high"]}"#,
)?;
let model = ModelQuery { provider: "azure", id: "team-chat-2" }
    .resolve()
    .with_local(stated);
assert_eq!(model.prompt_limit().unwrap().value, 200_000);
assert_eq!(model.effort("high"), EffortFit::Accepted("high"));
# Ok::<_, serde_json::Error>(())
```

`with_local` wins over everything. `with_discovered` replaces what the catalog has for the service, but cannot raise a documented limit. In both, a missing field says nothing, and neither does a list with only unknown levels.

## Which names count as the same model

- Case does not matter, and `4-5` can stand for `4.5`. The markers `[1m]` are removed.
- The prefixes of known vendors and services are recognized: `moonshotai/kimi-k3`, `openrouter/z-ai/glm-5.3`, `publishers/google/models/…`, `us.anthropic.claude-…-v1:0`, Bedrock ARNs of foundation models and inference profiles, and `@default` at Vertex.
- Dates and tags such as `:free` can change the model. The catalog's entry without them is an estimate. The vendor's rules know the dated names that the vendor publishes.
- Any other prefix can belong to a fine-tune or a customer's own model, so `acme/kimi-k3` is unknown. Remove prefixes of your own first, or use them as the `provider`. `kimi/…` is not recognized either, because Alibaba uses it for an offering with other levels.
- A smaller version is another model: `k3-256k` never gets the window of `kimi-k3`.
- `-latest`, `-turbo`, a region such as `@eu` and everything else stay part of the name.

Use `canonicalize_ingress_model` to remove context markers and `canonical_model` for known aliases. A provider identifies the service offering a model. Its vendor identifies the creator, see `infer_model_vendor`.

The vendor modules hold profiles and questions about one vendor, such as regions, dates and image contracts. Family predicates like `zhipu::is_glm53_flash` match a prefix. Profiles and `canonical_` functions match published names. Their documentation says which spellings count.

## Examples

| Example | Shows |
| --- | --- |
| [lookup](examples/lookup.rs) | The usual questions before a request |
| [conflict](examples/conflict.rs) | Why a value was chosen and who says something else |
| [unknown](examples/unknown.rs) | Unknown, denied and empty, your own facts, and levels shared by several models |

[PROVENANCE.md](PROVENANCE.md) describes the snapshot, how complete it is, how often its entries disagree, and where the rules for Kimi, MiniMax and Qwen come from. See [LICENSE](LICENSE) for the code and [LICENSE.models.dev](LICENSE.models.dev) for the catalog.
