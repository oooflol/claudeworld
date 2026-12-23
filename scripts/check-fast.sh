#!/usr/bin/env bash
# Fast pre-commit quality gate: formatting, clippy (-D warnings), and diff-scoped tests minus the
# three multi-minute soak tests (full `scripts/check.sh` still runs before merging to main).
set -euo pipefail
cd "$(dirname "$0")/.."

export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
if command -v sccache >/dev/null 2>&1; then
    export RUSTC_WRAPPER="${RUSTC_WRAPPER:-sccache}"
fi

cargo fmt --all -- --check

# Scope clippy + tests to staged crates (+ cw_app) when only crate sources changed.
STAGED="$(git diff --cached --name-only 2>/dev/null || true)"
PKG_FLAGS=()
FULL_WORKSPACE=0

if [ -z "$STAGED" ]; then
    FULL_WORKSPACE=1
else
    HAS_RUST_OR_ASSET=0
    SEEN_PKGS=()
    while IFS= read -r f; do
        [ -z "$f" ] && continue
        case "$f" in
            crates/*/*)
                HAS_RUST_OR_ASSET=1
                pkg="$(echo "$f" | cut -d/ -f2)"
                if [[ ! " ${SEEN_PKGS[*]:-} " =~ " ${pkg} " ]]; then
                    SEEN_PKGS+=("$pkg")
                fi
                ;;
            Cargo.toml|Cargo.lock|assets/*)
                HAS_RUST_OR_ASSET=1
                FULL_WORKSPACE=1
                ;;
            *.rs)
                HAS_RUST_OR_ASSET=1
                FULL_WORKSPACE=1
                ;;
        esac
    done <<< "$STAGED"

    # Docs/scripts-only commits: fmt check is enough.
    if [ "$HAS_RUST_OR_ASSET" -eq 0 ]; then
        exit 0
    fi

    if [ "$FULL_WORKSPACE" -eq 0 ] && [ "${#SEEN_PKGS[@]}" -gt 0 ]; then
        for p in "${SEEN_PKGS[@]}"; do
            PKG_FLAGS+=(-p "$p")
        done
        if [[ ! " ${SEEN_PKGS[*]} " =~ " cw_app " ]]; then
            PKG_FLAGS+=(-p cw_app)
        fi
    fi
fi

SOAK_FILTER="not test(a_fire_in_a_sealed_box_goes_out_below_the_oxygen_limit_and_leaves_the_predicted_co2) and not test(a_short_flood_on_a_small_reach_conserves_and_repeats) and not test(ledger_is_exact_over_ten_thousand_ticks)"

if [ "$FULL_WORKSPACE" -eq 1 ] || [ "${#PKG_FLAGS[@]}" -eq 0 ]; then
    cargo clippy --workspace --all-targets -- -D warnings
    if command -v cargo-nextest >/dev/null 2>&1; then
        cargo nextest run --workspace --no-tests=pass -E "$SOAK_FILTER"
    else
        cargo test --workspace -- \
            --skip a_fire_in_a_sealed_box_goes_out_below_the_oxygen_limit_and_leaves_the_predicted_co2 \
            --skip a_short_flood_on_a_small_reach_conserves_and_repeats \
            --skip ledger_is_exact_over_ten_thousand_ticks
    fi
else
    echo "[check-fast] diff-scoped packages: ${PKG_FLAGS[*]}"
    cargo clippy "${PKG_FLAGS[@]}" --all-targets -- -D warnings
    if command -v cargo-nextest >/dev/null 2>&1; then
        cargo nextest run "${PKG_FLAGS[@]}" --no-tests=pass -E "$SOAK_FILTER"
    else
        cargo test "${PKG_FLAGS[@]}" -- \
            --skip a_fire_in_a_sealed_box_goes_out_below_the_oxygen_limit_and_leaves_the_predicted_co2 \
            --skip a_short_flood_on_a_small_reach_conserves_and_repeats \
            --skip ledger_is_exact_over_ten_thousand_ticks
    fi
fi
