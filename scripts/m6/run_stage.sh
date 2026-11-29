#!/usr/bin/env bash
# Developer helper: runs a player script on a fresh copy of world_base. Usage: run_stage.sh NAME SCRIPT [extra args]
set -euo pipefail
cd "$(dirname "$0")/../.."
name="$1"; script="$2"; shift 2
rm -rf "target/demo/m6/work/$name"; mkdir -p "target/demo/m6/out_$name"
cp -R /Users/johannes/dev/claudeworld/target/demo/world_base "target/demo/m6/work/$name"
target/release/claudeworld --world "target/demo/m6/work/$name" --seed 1 --survival --player-script "$script" \
  --demo-out "target/demo/m6/out_$name" --set sim_speed=16 "$@" > "target/demo/m6/out_$name/run.log" 2>&1
