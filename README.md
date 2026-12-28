# Koaiu protocol libraries

These Rust libraries work offline. Choose just the layers you need.

| Package | Use it to |
| --- | --- |
| [koaiu-protocol](crates/koaiu-protocol/README.md) | Read dialect names, parse reasoning effort and check token counts |
| [koaiu-models](crates/koaiu-models/README.md) | Query model capabilities, limits, reasoning levels and aliases |
| [koaiu-dialect](crates/koaiu-dialect/README.md) | Convert requests and their matching JSON or SSE replies |

There are no default features. Enable `koaiu-dialect/async-stream` for pull-based response streams. The application supplies transport and a Tokio runtime with time enabled.

## Local setup

Use an installed current stable Rust toolchain with rustfmt and Clippy. These packages use Edition 2024, resolver 3 and a declared Rust version of 1.101.0. Select your installed stable toolchain before running the commands below. With rustup, `rustup run stable cargo` can replace `cargo`. For an offline run, have the locked registry dependencies for your platform and cargo-nextest available locally. Catalog generation needs Python 3.11 or newer and only its standard library.

The lockfile fixes the tested workspace resolution. `--frozen` prevents dependency updates and network access. The examples, tests and benchmark use local data. Run from this directory.

```sh
rustc -Vv
cargo -V
cargo run --frozen -p koaiu-protocol --example counts
cargo run --frozen -p koaiu-models --example capabilities
cargo run --frozen -p koaiu-dialect --example round_trip
cargo run --frozen -p koaiu-dialect --example host
cargo run --frozen -p koaiu-dialect --example bridge
cargo run --frozen -p koaiu-dialect --example attempts
cargo run --frozen -p koaiu-dialect --features async-stream --example stream
```

## Verification

The non-publishable `protocol-checks` member uses only public APIs. Its [sample](protocol-checks/sample.rs) models two weather stations. Each exposes a function called `read`. The two calls alternate argument fragments, then close in reverse order. The [tests](protocol-checks/behavior.rs) compare complete and streamed replies, including a split degree sign. They also cover invalid inputs, checked counts, catalog queries and, with the feature enabled, asynchronous output and source failure. The [translation tests](protocol-checks/translation.rs) check all twelve format pairs for reported omissions, the required model, stream outcomes and error conversion.

The [semantic matrix](protocol-checks/matrix.rs) describes replies without a protocol, writes them in every text format and reads the converted result back with [strict readers](protocol-checks/wire/mod.rs). It covers all sixteen pairs, whole and streamed, several equivalent event shapes and SSE spellings, and chunk widths from one byte. Text, reasoning, interleaved tools, usage, stop reasons, failures and outcomes must agree. The [bridge tests](protocol-checks/bridges.rs) apply it to replies that change between SSE and JSON. Deliberate differences between formats are written down in `expected` and `cut_off_arguments`. The [citation tests](protocol-checks/citations.rs) read every quote back through its position, in all four combinations of SSE and JSON. They also keep searches out of a JSON answer. The [round tests](protocol-checks/rounds.rs) run conversations of several turns with an upstream that leaves out call IDs. The [replay tests](protocol-checks/replay.rs), [signed ID tests](protocol-checks/signed_ids.rs) and [terminal tests](protocol-checks/terminal.rs) cover the checks a host makes on history and on failures. The [model tests](protocol-checks/models.rs) check lookups and the facts a host hands to a conversion.

```sh
cargo fmt --all -- --check
cargo check --frozen --workspace --all-targets --no-default-features
cargo tree --frozen -p koaiu-dialect --no-default-features --edges normal,build
cargo nextest run --frozen -p protocol-checks --no-default-features
cargo nextest run --frozen -p protocol-checks --features async-stream
cargo clippy --frozen --workspace --all-targets --all-features -- -D warnings
cargo test --frozen --workspace --all-features --doc
cargo doc --frozen --workspace --all-features --no-deps
python3 -I catalog/test_generate.py
```

The synchronous runtime tree should contain neither Tokio nor futures. Check for these dependencies with development edges excluded. Only the optional stream adapter needs them at runtime.

## Local benchmark

```sh
cargo bench --frozen -p protocol-checks --bench conversion
```

The [benchmark](protocol-checks/conversion.rs) measures the first catalog lookup once per process, then exercises hot hits, normalized hits and misses. Native Messages requests are exactly 1 KiB, 64 KiB and 1 MiB. The paired workloads start a new request per reply and measure complete JSON or SSE delivered one byte, 64 bytes or all at once. Input construction precedes timing. The SSE measurements include collecting the output. The `prepare` rows convert one tool history for one and for three upstreams, each time from the original bytes.

After warmup each case reports the median and range of seven rounds of mean nanoseconds per operation. Record the compiler, target, CPU, lockfile, feature set and command. Use the same quiet machine for comparisons and repeat in fresh processes to compare cold lookups. Round averages do not measure tail latency.

## Rebuild the catalog offline

See [data provenance](crates/koaiu-models/PROVENANCE.md) and the [models.dev notice](crates/koaiu-models/LICENSE.models.dev). The exact historical upstream inputs are unavailable. The included [synthetic example](catalog/example.json) demonstrates the transformation independently. It contains invented entries and must stay separate from the embedded catalog.

```sh
python3 -I catalog/generate.py catalog/example.json --source-version synthetic-v1 --input-sha256 258fde02a890f11a1a43dd90a593d2c83d515902462021d9d5e0fc914b173c33 --output-dir sample-output
```

The generated `models_dev_capabilities.json` has LF line endings and SHA-256 `d644c74fb76183e1eae8bf5ba35b311182a3c1137cea8655b14910ef0764da9d`. Each run requires a new output directory. The generator leaves existing files untouched.

For a real update supply a local UTF-8 models.dev API JSON file, its independently recorded raw SHA-256 and its immutable source revision or release. The root maps provider IDs to objects with a `models` map keyed by model ID. Entries can include `modalities.input`, `tool_call`, `structured_output`, `reasoning`, `reasoning_options` with effort values, `limit.context`, `limit.output` and `canonical_model_id`. Duplicate keys are rejected.

Add `--previous crates/koaiu-models/data/models_dev_capabilities.json` to compare with the current catalog. Check `changes.json` for additions, removals and changed facts in both global and provider scopes. Retain the raw data and revision for reproduction. Review licensing, attribution, provenance and capability changes before replacing the catalog. Run the checks again with the resulting data.

## Version policy

The libraries start at 0.1.0 and can be versioned separately. The dialect and models crates are at 0.2.0, with a migration guide [for the first](crates/koaiu-dialect/MIGRATION.md) and [for the second](crates/koaiu-models/MIGRATION.md). Update protocol and models before a dialect version that needs them. Use a new minor version for incompatible pre-1.0 changes. Check public types, enum variants, errors, defaults, feature behavior, lossy conversions and resource limits for compatibility. Document changes to aliases, capabilities and reasoning limits with the catalog diff. Track current stable Rust and record compiler requirement changes with each release. All manifests disable publication.
