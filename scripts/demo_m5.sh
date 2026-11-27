#!/usr/bin/env bash
# Runs one of the M5 demos on a fresh copy of target/demo/world_base (the copy is deleted afterwards)
# and writes screenshots, CSV and books to target/demo/m5/<demo>/ of the main checkout.
#
#   scripts/demo_m5.sh cave|grove|melt [extra --set key=value ...]
#
# Environment: CW_CAMERA (start camera x,y,z,yaw,pitch), CW_BIN (the release binary, default target/release/claudeworld), CW_OUT (output
# directory), CW_BASE (the world to copy), CW_LOG (log file).
set -euo pipefail
cd "$(dirname "$0")/.."
demo="${1:?usage: demo_m5.sh cave|grove|melt [--set key=value ...]}"
shift || true
base="${CW_BASE:-/Users/johannes/dev/claudeworld/target/demo/world_base}"
bin="${CW_BIN:-target/release/claudeworld}"
out="${CW_OUT:-/Users/johannes/dev/claudeworld/target/demo/m5/$demo}"
log="${CW_LOG:-$out/run.log}"
work="$(mktemp -d /Users/johannes/dev/claudeworld/target/demo/m5/work/${demo}.XXXXXX)"
mkdir -p "$out"
cp -R "$base" "$work/world"
trap 'rm -rf "$work"' EXIT
if pgrep -f 'release/claudeworld --world|release/cw_headless' >/dev/null; then
  echo "warning: another claudeworld or cw_headless is running" >&2
fi
case "$demo" in
  cave)
    n=1
    camera="2150,176.9,2753,0,-2"
    # The tunnel of the demo: mouth at the foot of the slope, 12 m long, 2.4 m x 2.4 m, sealed by a plug 7 m from the mouth.
    scene=(--set cave_x=2150 --set cave_y=175.4 --set cave_z=2760 --set cave_dir=2 --set cave_len_m=12)
    ;;
  grove)
    n=2
    # Upland, 60 m from the river, with the hydro off: crowns are overhangs for the 2D water of the
    # hydro (see the M5 outcome, "Water under the crowns").
    camera="2000,176,2515,48,8"
    scene=(--set demo_x=2030 --set demo_z=2540 --set burn_rate_scale=10 --set hydro_off=1)
    ;;
  melt)
    n=3
    camera="2084,160,2634,45,-14"
    scene=(--set demo_x=2090 --set demo_z=2640 --set burn_rate_scale=10 --set rain_mm_h=0)
    ;;
  *) echo "unknown demo $demo" >&2; exit 2 ;;
esac
"$bin" --world "$work/world" --seed 1 --camera "${CW_CAMERA:-$camera}" --demo-out "$out" \
  --set m5_demo=$n --set sim_speed=16 "${scene[@]}" "$@" 2>&1 | tee "$log" >/dev/null
