#!/usr/bin/env python3
"""Developer helper: prints every Nth row of a demo CSV with the position, tool and inventory.

    scripts/m6/peek.py CSV [every]
"""
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
every = int(sys.argv[2]) if len(sys.argv) > 2 else 20
for r in rows[::every] + [rows[-1]]:
    inv = {k[4:-3]: round(float(v), 2) for k, v in r.items() if k.startswith("inv_") and float(v) > 0}
    print(r["t_s"], r["x_m"], r["y_m"], r["z_m"], "hp", r["health_hp"], "water", r["water_kg"],
          "E", r["energy_mj"], "core", r["core_c"], "O2%", r["head_o2_pct"], "CO2%", r["head_co2_pct"],
          r["tool"], r["craft"], inv)
