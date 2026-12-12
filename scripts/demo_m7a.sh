#!/usr/bin/env bash
# Runs the M7a acceptance demos and writes their outputs to target/demo/m7a/ of this checkout.
#
#   scripts/demo_m7a.sh water|greening|erosion|forest|all [extra cw_headless args ...]
#
# water      a scripted game year of climate + hydro + plants (seasons, snow, storms, transpiration
#            debited from the soil): CSV + summary, exact water books
# greening   a bare fertile valley fast-forwarded through a season, wet against a dry control: CSV,
#            summary, top-down cover maps before / after
# erosion    the same storm on a forested, a deforested and a root-blind forested loam slope: CSV,
#            summary, exact water / sediment / nutrient books
# forest     a screenshot of the worldgen forest (trees with unclipped crowns) with the app renderer
#            to target/demo/m7a/forest_fixed.png (generates a world in target/demo/m7a/world on the
#            first run; needs the display awake)
# all        water, greening, erosion, forest
#
# Environment: CW_HEADLESS (default target/release/cw_headless), CW_BIN (default
# target/release/claudeworld), CW_OUT (output root, default target/demo/m7a). Pass --m7-quick for
# the short smoke variants of the three simulation demos.
set -euo pipefail
cd "$(dirname "$0")/.."
demo="${1:?usage: demo_m7a.sh water|greening|erosion|forest|all [--m7-quick]}"
shift || true
headless="${CW_HEADLESS:-target/release/cw_headless}"
bin="${CW_BIN:-target/release/claudeworld}"
out="${CW_OUT:-target/demo/m7a}"
mkdir -p "$out"

if pgrep -f 'release/claudeworld --world|release/cw_headless' >/dev/null; then
  echo "warning: another claudeworld or cw_headless is running" >&2
fi

build() {
  cargo build --release -p cw_headless -p cw_app >/dev/null
}

run_sim() {
  local flag="$1" name="$2"
  shift 2
  mkdir -p "$out/$name"
  "$headless" "$flag" --m7-out "$out/$name" "$@" 2>&1 | tee "$out/$name/run.log"
}

forest() {
  # Seed 1 world, a camera among the oaks of a forest biome (see docs/milestones/M7a.md).
  local world="$out/world"
  "$bin" --world "$world" --seed 1 --camera "${CW_FOREST_CAMERA:-1200,60,1200,90,-8}" \
    --set hydro_off=1 --set fluid_off=1 --screenshot-after-frames 120 \
    --screenshot "$out/forest_fixed.png" > "$out/forest.log" 2>&1
  echo "screenshot: $out/forest_fixed.png"
}

build
case "$demo" in
  water)    run_sim --m7-water-year water "$@" ;;
  greening) run_sim --m7-greening greening "$@" ;;
  erosion)  run_sim --m7-erosion erosion "$@" ;;
  forest)   forest ;;
  all)
    run_sim --m7-water-year water "$@"
    run_sim --m7-greening greening "$@"
    run_sim --m7-erosion erosion "$@"
    forest
    ;;
  *) echo "unknown demo $demo" >&2; exit 2 ;;
esac
