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
| `catalog` | The catalog generator, with invented data, and that the embedded catalog is the documented one |
| `packages` | Builds each package from only the files it would contain |

[The workflow](.github/workflows/check.yml) runs the same script on Linux and Windows, and a type check with the declared Rust version. It can only read the repository.

## Tests

The package `protocol-checks` tests the public API and nothing else. All data is invented. The order of the sources of a model fact and the matching of names have unit tests in `koaiu-models`, because the embedded catalog does not contain every case.

| File | Subject |
| --- | --- |
| [matrix.rs](protocol-checks/matrix.rs) | Replies described without a protocol, written in every format and read back with [strict readers](protocol-checks/wire/mod.rs). All sixteen pairs, whole and streamed, in chunks from one byte. |
| [bridges.rs](protocol-checks/bridges.rs) | The same for replies that change between SSE and JSON |
| [citations.rs](protocol-checks/citations.rs) | Quotes read back through their positions |
| [rounds.rs](protocol-checks/rounds.rs) | Conversations of several turns, with upstreams that leave out or repeat call IDs |
| [translation.rs](protocol-checks/translation.rs) | Reported omissions and repairs, broken tool histories, the required model, stream outcomes and errors for each pair |
| [replay.rs](protocol-checks/replay.rs), [signed_ids.rs](protocol-checks/signed_ids.rs) | What a host checks in the history |
| [terminal.rs](protocol-checks/terminal.rs) | How failures and ends of replies are read |
| [usage.rs](protocol-checks/usage.rs) | Token counts of native replies, and what makes them doubtful |
| [history.rs](protocol-checks/history.rs) | Responses conversations that continue without a stored response |
| [behavior.rs](protocol-checks/behavior.rs) | Interleaved tools, asynchronous streams, dialect names and token counts |
| [models.rs](protocol-checks/models.rs) | Model lookups, one model at several services, similar names, and the facts a host passes to a conversion |

Where two formats differ on purpose, `expected` and `cut_off_arguments` in `matrix.rs` say so. Add a case there if you add a difference.

## Benchmark

```sh
cargo bench --frozen -p protocol-checks --bench conversion
```

[It](protocol-checks/conversion.rs) measures the questions of a host about one model, native requests of 1 KiB, 64 KiB and 1 MiB, and converted replies as JSON and as SSE in chunks of one byte, 64 bytes and all at once. The `prepare` rows convert one history for one and for three upstreams.

Each case reports the median and range of seven rounds, in nanoseconds per operation. The first model lookup is measured once per process. Compare results only from the same quiet machine, compiler and lockfile. The averages say nothing about tail latency.

## Catalog

[PROVENANCE.md](crates/koaiu-models/PROVENANCE.md) records where the embedded catalog comes from and what its entries mean. The original input files are not available, so the current file cannot be reproduced. Try the generator with invented data:

```sh
python3 -I catalog/generate.py catalog/example.json --source-version synthetic-v3 --input-sha256 3ea850965effa8422bb55e039e899aa5a32e085ebd4d785d9686247b87b1dee1 --output-dir sample-output
python3 -I catalog/generate.py catalog/example.json --reproduce sample-output/source.json
```

The catalog has the SHA-256 `3fb4559aba90b47bc11f380e82462f900d037366e7c2c740a7983dd49eba0a6d`. The second command makes it again and compares. The output directory must be new.

For a real update you need a models.dev API file as UTF-8 JSON, its SHA-256 from an independent source and its revision or release. The root maps provider IDs to objects with a `models` map, keyed by model ID. An entry can have `modalities.input`, `tool_call`, `structured_output`, `reasoning`, `reasoning_options` with effort values, `limit.context`, `limit.input`, `limit.output` and `canonical_model_id`. Duplicate keys are rejected.

1. Run the generator with `--previous crates/koaiu-models/data/models_dev_capabilities.json`. Without it, lost data is not noticed.
2. If a provider is gone, or lost more than 5% of its models or of the values of one field, there is no new catalog, only `changes.json`. Look at the losses. Accept them with `--allow-loss PROVIDER`, or `--allow-loss "(common)"` for the entries that belong to no provider, or change the limit with `--max-loss`. Up to two lost values are always accepted.
3. Read `changes.json`. `changes` lists every added, removed and changed capability of the common entries and of the providers that the previous catalog has. `new_providers` names the others. `coverage` counts what is stated before and after for each provider, and `ignored` counts what the catalog cannot hold, such as an unknown level. `missing_creators` names creators of models without a provider in the input. Correct `CREATORS` in the generator if one has another name now.
4. Keep the input file and `source.json`. Review the license and update PROVENANCE.md. The tests compare it with the digest and the number of entries.
5. Replace the catalog and run all checks.

The common entry of a model has the statements of its creator. `canonical_model_id` tells who that is, or else the beginning of the name. A provider that also creates models counts like any reseller for the models of others.

Every provider keeps what it states differently, so a new provider needs no change in the generator. The lookup finds it under its models.dev name. Other names for it go into `SERVICES` in [identity.rs](crates/koaiu-models/src/identity.rs), which also decides which prefixes only name a service.

### Rules of a vendor

A rule in a vendor module needs a page of that vendor. Put its address next to the rule, use only the model IDs that the page names, and leave open what it does not say. If the page is about one endpoint, `messages_effort` must not confirm it for another one. What another service documents is not a rule of the vendor.

## Before a release

Consumers [depend on these packages through Git](README.md#add-it-to-your-project). The workspace disables registry publishing with `publish = false`.

1. Check each package version and its dependency requirements in the manifests.
2. Keep the README examples and API documentation in sync with the implementation.
3. Run `sh check.sh` on a clean checkout and confirm that CI passes on the same commit.
4. For catalog updates, record the source, digests and date in [PROVENANCE.md](crates/koaiu-models/PROVENANCE.md). List changes to model capabilities, aliases and reasoning limits.

A registry needs `koaiu-protocol` and `koaiu-models` before `koaiu-dialect`, which depends on both. Until it has them, `cargo package -p koaiu-dialect` works only with the patches in `check.sh`.
