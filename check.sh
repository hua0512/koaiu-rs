#!/bin/sh
# Every check of this repository, for developers and for CI.
#
#     sh check.sh                  all parts
#     sh check.sh lint tests       only these parts
#
# Works offline. If crates are missing, run `cargo fetch --locked` once.
# Set PYTHON if Python 3.11 or newer is not `python3` or `python`.
set -eu
cd "$(dirname "$0")"

check_lint() {
    cargo fmt --all --check
    cargo clippy --frozen --workspace --all-targets -- -D warnings
    cargo clippy --frozen --workspace --all-targets --all-features -- -D warnings

    tree=$(cargo tree --frozen -p koaiu-dialect --edges normal,build --prefix none)
    if printf '%s\n' "$tree" | grep -E '^(tokio|futures)'; then
        echo "The default build must not need the packages above." >&2
        return 1
    fi
}

# Includes the Rust code in the documentation.
check_tests() {
    cargo test --frozen --quiet --workspace
    cargo test --frozen --quiet --workspace --all-features
}

check_docs() {
    RUSTDOCFLAGS="-D warnings" cargo doc --frozen --workspace --all-features --no-deps
}

check_examples() {
    cargo run --frozen --quiet -p koaiu-protocol --example counts
    for example in lookup conflict unknown; do
        cargo run --frozen --quiet -p koaiu-models --example "$example"
    done
    for example in round_trip host bridge attempts interrupted usage history; do
        cargo run --frozen --quiet -p koaiu-dialect --example "$example"
    done
    for example in stream usage; do
        cargo run --frozen --quiet -p koaiu-dialect --features async-stream --example "$example"
    done
}

# An application with its own dependencies, features and target directory.
check_standalone() {
    (
        cd standalone
        cargo fmt --check
        cargo clippy --offline --quiet --all-features -- -D warnings
        cargo run --offline --quiet
        cargo run --offline --quiet --all-features
    )
}

check_catalog() {
    "${PYTHON:-$(command -v python3 || command -v python)}" -I catalog/test_generate.py
}

# Builds each package from only the files it would contain. The dialect needs
# its two siblings, which no registry has, so they come from this directory.
check_packages() {
    cargo package --frozen --quiet --allow-dirty -p koaiu-protocol -p koaiu-models
    cargo package --frozen --quiet --allow-dirty -p koaiu-dialect \
        --config 'patch.crates-io.koaiu-models.path="crates/koaiu-models"' \
        --config 'patch.crates-io.koaiu-protocol.path="crates/koaiu-protocol"'
}

if [ $# -eq 0 ]; then
    set -- lint tests docs examples standalone catalog packages
fi
for part in "$@"; do
    printf '\n== %s\n' "$part"
    "check_$part"
done
printf '\nPassed: %s\n' "$*"
