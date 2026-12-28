# Working on these libraries

This page is for people who change the libraries. To use them, start with the [README](README.md).

## Setup

You need current stable Rust with rustfmt and Clippy, and Python 3.11 or newer for the catalog tests. The packages use Edition 2024 and declare Rust 1.101.0 in the workspace manifest. The lockfile fixes the versions that the tests use.

```sh
cargo fetch --locked
sh check.sh
```

`cargo fetch` needs the network once. [check.sh](check.sh) then runs every check offline. Name one or more parts to run only these, such as `sh check.sh lint tests`. On Windows, use the shell that comes with Git.

| Part | What it covers |
| --- | --- |
| `lint` | Formatting, Clippy with and without optional features, and that the default build of the dialect needs neither Tokio nor futures |
| `tests` | All tests and the Rust code in the documentation, with and without optional features |
| `docs` | The API documentation, without warnings |
| `examples` | Runs each example |
| `standalone` | Builds and runs [an application](standalone/src/main.rs) that is not part of the workspace |
| `catalog` | The catalog generator, with invented data |
| `packages` | Builds each package from only the files it would contain |

[The workflow](.github/workflows/check.yml) runs the same script on Linux and Windows, and a type check with the declared Rust version. It can only read the repository.

## Tests

The package `protocol-checks` tests the public API and nothing else. All data is invented.

| File | Subject |
| --- | --- |
| [matrix.rs](protocol-checks/matrix.rs) | Replies described without a protocol, written in every format and read back with [strict readers](protocol-checks/wire/mod.rs). All sixteen pairs, whole and streamed, in chunks from one byte. |
| [bridges.rs](protocol-checks/bridges.rs) | The same for replies that change between SSE and JSON |
| [citations.rs](protocol-checks/citations.rs) | Quotes read back through their positions |
| [rounds.rs](protocol-checks/rounds.rs) | Conversations of several turns, with upstreams that leave out or repeat call IDs |
| [translation.rs](protocol-checks/translation.rs) | Reported omissions, the required model, stream outcomes and errors for each pair |
| [replay.rs](protocol-checks/replay.rs), [signed_ids.rs](protocol-checks/signed_ids.rs) | What a host checks in the history |
| [terminal.rs](protocol-checks/terminal.rs) | How failures and ends of replies are read |
| [behavior.rs](protocol-checks/behavior.rs) | Interleaved tools, asynchronous streams, dialect names and token counts |
| [models.rs](protocol-checks/models.rs) | Model lookups and the facts a host passes to a conversion |

Where two formats differ on purpose, `expected` and `cut_off_arguments` in `matrix.rs` say so. Add a case there if you add a difference.

## Benchmark

```sh
cargo bench --frozen -p protocol-checks --bench conversion
```

[It](protocol-checks/conversion.rs) measures catalog lookups, native requests of 1 KiB, 64 KiB and 1 MiB, and converted replies as JSON and as SSE in chunks of one byte, 64 bytes and all at once. The `prepare` rows convert one history for one and for three upstreams.

Each case reports the median and range of seven rounds, in nanoseconds per operation. The first catalog lookup is measured once per process. Compare results only from the same quiet machine, compiler and lockfile. The averages say nothing about tail latency.

## Catalog

[PROVENANCE.md](crates/koaiu-models/PROVENANCE.md) records where the embedded catalog comes from. The original input files are not available, so the current file cannot be reproduced. The generator can be tried with invented data:

```sh
python3 -I catalog/generate.py catalog/example.json --source-version synthetic-v1 --input-sha256 258fde02a890f11a1a43dd90a593d2c83d515902462021d9d5e0fc914b173c33 --output-dir sample-output
```

The result `models_dev_capabilities.json` has the SHA-256 `d644c74fb76183e1eae8bf5ba35b311182a3c1137cea8655b14910ef0764da9d`. The output directory must be new.

For a real update you need a models.dev API file as UTF-8 JSON, its SHA-256 from an independent source and its revision or release. The root maps provider IDs to objects with a `models` map, keyed by model ID. An entry can have `modalities.input`, `tool_call`, `structured_output`, `reasoning`, `reasoning_options` with effort values, `limit.context`, `limit.output` and `canonical_model_id`. Duplicate keys are rejected.

Add `--previous crates/koaiu-models/data/models_dev_capabilities.json` and read `changes.json`. It lists what was added, removed and changed, for all providers and for each one. Keep the input file. Before you replace the catalog, review the license, the provenance and each capability change, then run all checks.

## Versions

Each package has its own version. While it is below 1.0, an incompatible change needs a new minor version. These changes count as incompatible:

- a public name, type or error that is removed or changed, or a new variant of an enum without `#[non_exhaustive]`
- another default, another result for the same input or a lower limit
- something that a conversion now loses or refuses
- another name in serialized values
- a higher minimum Rust version

A new catalog can change what an application does without any change in the API. List the changed models, aliases and reasoning levels with the version that contains it.

Each incompatible change goes into the `MIGRATION.md` of its package, with the call before and after. There are no deprecated forwarders.

### Before a release

No package is on crates.io, and `publish = false` in the workspace manifest keeps it that way. A release is a decision of the maintainer, and nothing here automates it. These points make a state ready for one:

1. The version of each changed package follows the rules above, and so do the requirements on it in the other manifests.
2. The migration guides cover all incompatible changes. The versions named in the README files are right.
3. `sh check.sh` passes on a clean checkout, and the workflow has passed on the same commit.
4. If the catalog changed, `PROVENANCE.md` has its source, digests and date.

A registry needs `koaiu-protocol` and `koaiu-models` before `koaiu-dialect`, which depends on both. Until it has them, `cargo package -p koaiu-dialect` works only with the patches in `check.sh`.
