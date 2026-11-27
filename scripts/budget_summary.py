#!/usr/bin/env python3
"""Summarises the logs of scripts/budget_m5.sh: per pair the tick time, the atmos subsystem time
and the speed of A (atmos=0) and B (atmos on), and the median of the differences B - A.

    scripts/budget_summary.py DEMO [LOG_DIR]
"""
import glob
import re
import statistics
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def span(path):
    for line in open(path, errors="replace"):
        line = ANSI.sub("", line)
        if "perf span" in line:
            f = dict(re.findall(r'(\w+)="?([^"\s]+)"?', line))
            sub = re.search(r"subsystems=(.*?) sim_ms_per_frame", line)
            atmos = re.search(r"atmos=([0-9.]+)", sub.group(1)) if sub else None
            return {
                "tick_ms": float(f["tick_ms"]),
                "speed": float(f["achieved_speed"]),
                "atmos_ms": float(atmos.group(1)) if atmos else 0.0,
                "ticks": int(f["ticks"]),
            }
    return None


def gpu(path):
    for line in open(path, errors="replace"):
        line = ANSI.sub("", line)
        if "budget summary" in line:
            return line.strip()
    return None


def main():
    demo = sys.argv[1]
    d = sys.argv[2] if len(sys.argv) > 2 else "/Users/johannes/dev/claudeworld/target/demo/m5/budget"
    pairs = sorted(int(re.search(r"_A(\d+)\.log", p).group(1)) for p in glob.glob(f"{d}/{demo}_A*.log"))
    rows = []
    for i in pairs:
        a, b = span(f"{d}/{demo}_A{i}.log"), span(f"{d}/{demo}_B{i}.log")
        if not a or not b:
            print(f"pair {i}: incomplete")
            continue
        rows.append((i, a, b))
        print(
            f"pair {i}: tick ms A {a['tick_ms']:.2f} B {b['tick_ms']:.2f} ({b['tick_ms'] - a['tick_ms']:+.2f}); "
            f"atmos ms A {a['atmos_ms']:.2f} B {b['atmos_ms']:.2f}; speed A {a['speed']:.3f} B {b['speed']:.3f}; ticks {a['ticks']} / {b['ticks']}"
        )
        g = gpu(f"{d}/{demo}_B{i}.log")
        if g:
            print("   ", g[g.find("atmos_gpu_ms"):][:600])
    if rows:
        med = lambda key, k: statistics.median(r[2][k] - r[1][k] for r in rows)
        print(
            f"median of the differences B - A: tick {med(0, 'tick_ms'):+.2f} ms, atmos subsystem {med(0, 'atmos_ms'):+.2f} ms, speed {med(0, 'speed'):+.3f}"
        )


main()
