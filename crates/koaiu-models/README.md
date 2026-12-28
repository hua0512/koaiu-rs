# koaiu-models

Look up offline model capabilities and normalize model identifiers without creating a client. The first call loads the embedded data. Later lookups borrow immutable facts and slices from that data.

`capability_facts(provider, model)` tries provider-specific facts first and falls back to global entries. A provider identifies the service offering a model. Its vendor identifies the creator. Use the spelling accepted by a provider when applying that provider's overrides.

| Lookup | Meaning |
| --- | --- |
| No matching model | This snapshot has no entry |
| Model found, field missing | The capability is unknown |
| Field is false | The capability is explicitly disabled |
| Field is true | The capability is explicitly supported |

Use `canonicalize_ingress_model` to remove context markers and `canonical_model` for known aliases. The library describes native capabilities. Availability and costs can vary by service.

Run `cargo run --example capabilities` for a [lookup example](examples/capabilities.rs).
See [PROVENANCE.md](PROVENANCE.md) for snapshot coverage and limitations, [LICENSE](LICENSE) for the code and [LICENSE.models.dev](LICENSE.models.dev) for the catalog.

## Versions and upgrades

Version 0.1.0 uses Edition 2024 and targets current stable Rust. The catalog is part of the compiled package. Review capability changes separately from Rust API changes, including in patch updates. Compare provider overrides, aliases, default models and native reasoning limits for the models you use. Consult the snapshot dates and output digests before replacing your catalog.
