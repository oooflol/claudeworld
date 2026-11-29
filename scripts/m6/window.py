#!/usr/bin/env python3
"""Developer helper: prints the rows of a demo CSV between two times.

    scripts/m6/window.py CSV T0 T1 [col,col,...]
"""
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
cols = sys.argv[4].split(",") if len(sys.argv) > 4 else ["health_hp", "deaths", "stash_kg", "loose_kg", "tools_kg", "damage_hp_s"]
for r in rows:
    if t0 <= float(r["t_s"]) <= t1:
        print(r["t_s"], {c: r[c] for c in cols})
