#!/usr/bin/env bash
# Interleaved A/B pairs of an M5 demo against `--set atmos=0` (M5.md, task E): A = atmosphere off
# (the demo still builds its scene), B = atmosphere on with the fire. Each run uses a fresh copy of
# target/demo/world_base and a perf span of the demo (tick time, atmos subsystem time, speed).
#
#   scripts/budget_m5.sh cave|grove|melt PAIRS FROM_S TO_S [extra --set key=value ...]
#
# Logs go to target/demo/m5/budget/<demo>_{A,B}<i>.log; summarise with scripts/budget_summary.py.
set -euo pipefail
cd "$(dirname "$0")/.."
demo="${1:?usage: budget_m5.sh cave|grove|melt PAIRS FROM_S TO_S}"
pairs="${2:?pairs}"
from="${3:?from}"
to="${4:?to}"
shift 4 || true
out=/Users/johannes/dev/claudeworld/target/demo/m5/budget
mkdir -p "$out"
for i in $(seq 1 "$pairs"); do
  for variant in A B; do
    # Check before every run (someone may start a game in between): the pair is void otherwise.
    if pgrep -f 'release/claudeworld --world|release/cw_headless' >/dev/null; then
      echo "another claudeworld or cw_headless is running: stopping before ${demo}_${variant}${i}" >&2
      exit 1
    fi
    extra=()
    [ "$variant" = A ] && extra=(--set atmos=0)
    CW_OUT="$out/${demo}_${variant}${i}_out" CW_LOG="$out/${demo}_${variant}${i}.log" \
      scripts/demo_m5.sh "$demo" --set demo_shots=0 --set demo_snapshot=0 --set demo_sample_ticks=40 \
      --set demo_perf_from_s="$from" --set demo_perf_to_s="$to" --set demo_end_s="$to" \
      ${extra[@]+"${extra[@]}"} "$@"
    rm -rf "$out/${demo}_${variant}${i}_out"
  done
done
