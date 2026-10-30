#!/usr/bin/env bash
# Runs the full quality gate: formatting, clippy (warnings are errors) and tests.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
