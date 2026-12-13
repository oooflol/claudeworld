#!/usr/bin/env bash
# Runs the M7b acceptance demos and writes their outputs to target/demo/m7b/ of this checkout.
#
#   scripts/demo_m7b.sh ecosystem|cascade|all [--m7b-quick] [extra cw_headless args ...]
#
# ecosystem  grass, herbivores and predators on a meadow over a fast-forwarded game year: CSV
#            (game day, plant biomass, animals and biomass per species, grazed / predated / born /
#            died, exact ledger residual) and summary; C, N, P, K of plants + animals exact
# cascade    a balanced meadow against one whose predators are removed on day 5: side-by-side CSV
#            and summary (overgrazing, herd collapse), exact books in both runs
# all        ecosystem, cascade
#
# Environment: CW_HEADLESS (default target/release/cw_headless), CW_OUT (output root, default
# target/demo/m7b). --m7b-quick runs the short smoke variants.
set -euo pipefail
cd "$(dirname "$0")/.."
demo="${1:?usage: demo_m7b.sh ecosystem|cascade|all [--m7b-quick]}"
shift || true
headless="${CW_HEADLESS:-target/release/cw_headless}"
out="${CW_OUT:-target/demo/m7b}"
mkdir -p "$out"

if pgrep -f 'release/claudeworld --world|release/cw_headless' >/dev/null; then
  echo "warning: another claudeworld or cw_headless is running" >&2
fi

if [[ -z "${CW_HEADLESS:-}" ]]; then
  cargo build --release -p cw_headless >/dev/null
fi

run_sim() {
  local flag="$1" name="$2"
  shift 2
  mkdir -p "$out/$name"
  "$headless" "$flag" --m7b-out "$out/$name" "$@" 2>&1 | tee "$out/$name/run.log"
}

case "$demo" in
  ecosystem) run_sim --m7b-ecosystem ecosystem "$@" ;;
  cascade) run_sim --m7b-trophic-cascade cascade "$@" ;;
  all)
    run_sim --m7b-ecosystem ecosystem "$@"
    run_sim --m7b-trophic-cascade cascade "$@"
    ;;
  *) echo "usage: demo_m7b.sh ecosystem|cascade|all [--m7b-quick]" >&2; exit 2 ;;
esac
echo "outputs: $out"
