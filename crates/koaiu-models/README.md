# koaiu-models

Look up offline model capabilities and normalize model identifiers without creating a client.

The package is not on crates.io. The [repository](https://github.com/hua0512/koaiu-rs#add-it-to-your-project) shows how to add it to your project.

```rust
use koaiu_models::{EffortFit, ModelQuery};

let model = ModelQuery { provider: "openai", id: "gpt-6-sol" }.resolve();
assert_eq!(model.catalog().and_then(|facts| facts.tools()), Some(true));
assert_eq!(model.limits().output_tokens, Some(128_000));
assert_eq!(model.effort("minimal"), EffortFit::Unsupported);
```

The first call loads the embedded data. Later lookups borrow immutable facts from it.

## Two sources

`catalog()` is a snapshot of what providers list. It takes the entry of the provider first and falls back to the global one. `is_provider_scoped()` tells which one you got. `limits()` and `effort()` follow the vendor's own documentation. The two can disagree, so they stay apart and you decide which one wins. The [lookup example](examples/capabilities.rs) shows one way.

A provider identifies the service offering a model. Its vendor identifies the creator. Use the spelling accepted by a provider when applying that provider's overrides.

| Lookup | Meaning |
| --- | --- |
| `catalog()` is `None` | This snapshot has no entry |
| Field is `None` | The capability is unknown |
| Field is `Some(false)` | The capability is explicitly disabled |
| Field is `Some(true)` | The capability is explicitly supported |

## Reasoning levels

`effort(label)` fits a requested level to the model's API.

| Result | Meaning |
| --- | --- |
| `Accepted(level)` | Send this spelling |
| `Substituted(level)` | The model does not take the requested level. The vendor's nearest one is this. |
| `Unsupported` | The model does not take it and nothing replaces it |
| `Unknown` | No published rule. Pass the value on or look at `catalog()`. |

If only the family name matches, such as `grok-99`, the model is never reported to accept a level. Substitutions that hold for the whole family still apply. Use `messages_effort` for a vendor's Anthropic-compatible endpoint.

## Identifiers

Use `canonicalize_ingress_model` to remove context markers and `canonical_model` for known aliases. The library describes native capabilities. Availability and costs can vary by service.

The vendor modules hold profiles and questions about one vendor, such as regions, dates and image contracts. Family predicates like `zhipu::is_glm53_flash` match a prefix. Profiles and `canonical_` functions match published names. Their documentation says which spellings count.

See [PROVENANCE.md](PROVENANCE.md) for snapshot coverage and limitations, [LICENSE](LICENSE) for the code and [LICENSE.models.dev](LICENSE.models.dev) for the catalog.

## Versions and upgrades

Version 0.2.0 uses Edition 2024 and targets current stable Rust. See [MIGRATION.md](MIGRATION.md) for the changes from 0.1. The catalog is part of the compiled package. Review capability changes separately from Rust API changes, including in patch updates. Compare provider overrides, aliases, default models and native reasoning limits for the models you use. Consult the snapshot dates and output digests before replacing your catalog.
