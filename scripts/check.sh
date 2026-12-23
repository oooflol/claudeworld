#!/usr/bin/env bash
# Runs the full quality gate: formatting, clippy (warnings are errors) and tests.
set -euo pipefail
cd "$(dirname "$0")/.."

export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
if command -v sccache >/dev/null 2>&1; then
    export RUSTC_WRAPPER="${RUSTC_WRAPPER:-sccache}"
fi

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
if command -v cargo-nextest >/dev/null 2>&1; then
    cargo nextest run --workspace --no-tests=pass
    cargo test --workspace --doc
else
    cargo test --workspace
fi
