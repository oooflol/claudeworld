#!/usr/bin/env bash
# Runs the M8 acceptance demos and writes their outputs to target/demo/m8/ of this checkout.
#
#   scripts/demo_m8.sh smelting|steam|pollution|all [--m8-quick] [extra cw_headless args ...]
#
# smelting   oak pyrolysed to charcoal in a kiln, hematite + charcoal smelted to iron and slag in a
#            bloomery: CSV (temperatures, solids, vented gas) and summary, exact mass / gas books
# steam      boiler -> steam pipe -> turbine -> electrolyzer -> tank, and a sealed tank overfilled
#            until it ruptures: CSV, exact gas and energy checks
# pollution  a meadow beside smoking furnaces against a clean control: CSV of grass biomass, soot
#            posted, exact industry and plant books
# all        smelting, steam, pollution
#
# Environment: CW_HEADLESS (default target/release/cw_headless), CW_OUT (output root, default
# target/demo/m8). --m8-quick runs the short smoke variants.
set -euo pipefail
cd "$(dirname "$0")/.."
demo="${1:?usage: demo_m8.sh smelting|steam|pollution|all [--m8-quick]}"
shift || true
headless="${CW_HEADLESS:-target/release/cw_headless}"
out="${CW_OUT:-target/demo/m8}"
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
  "$headless" "$flag" --m8-out "$out/$name" "$@" 2>&1 | tee "$out/$name/run.log"
}

case "$demo" in
  smelting) run_sim --m8-smelting smelting "$@" ;;
  steam) run_sim --m8-steam-power steam "$@" ;;
  pollution) run_sim --m8-pollution pollution "$@" ;;
  all)
    run_sim --m8-smelting smelting "$@"
    run_sim --m8-steam-power steam "$@"
    run_sim --m8-pollution pollution "$@"
    ;;
  *) echo "usage: demo_m8.sh smelting|steam|pollution|all [--m8-quick]" >&2; exit 2 ;;
esac
echo "outputs: $out"
