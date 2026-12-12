#!/usr/bin/env bash
# Fast pre-commit quality gate: formatting, clippy (-D warnings), and workspace tests minus the
# three multi-minute soak tests (which still run in full `scripts/check.sh` before merging to main).
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- \
    --skip a_fire_in_a_sealed_box_goes_out_below_the_oxygen_limit_and_leaves_the_predicted_co2 \
    --skip a_short_flood_on_a_small_reach_conserves_and_repeats \
    --skip ledger_is_exact_over_ten_thousand_ticks
