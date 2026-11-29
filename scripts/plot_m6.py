#!/usr/bin/env python3
"""Plots of the M6 demos from their CSV time series (Pillow only), on top of plot_demo.py.

    scripts/plot_m6.py survival|survival_idle|shelter|cold_fire|cold_nofire OUT_DIR
    scripts/plot_m6.py compare_survival OUT_DIR_PLAY OUT_DIR_IDLE OUT_PNG
    scripts/plot_m6.py compare_cold OUT_DIR_FIRE OUT_DIR_NOFIRE OUT_PNG

Writes OUT_DIR/<demo>.png (the marks of the script are the vertical lines).
"""
import csv
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_demo as pd  # noqa: E402

NEEDS = [
    ("Health", "hp", [("health_hp", "health")]),
    ("Water of the body, energy store", "kg  /  MJ",
     [("water_kg", "water, kg"), ("energy_mj", "energy store, MJ"), ("gut_g", "gut, g (x0.01 scale: g)")]),
    ("Core temperature", "C", [("core_c", "core temperature")]),
    ("Oxygen store of the body", "L (STP)", [("o2_store_l", "O2 store")]),
    ("Inventory", "kg", [("loose_kg", "loose material"), ("tools_kg", "tool parts")]),
]
pd.PANELS["survival"] = NEEDS
pd.PANELS["survival_idle"] = NEEDS
AIR = [
    ("Air at the head: oxygen and carbon dioxide (mole fraction, %)", "%",
     [("head_o2_pct", "O2"), ("head_co2_pct", "CO2")]),
    ("Oxygen partial pressure at the head", "kPa", [("head_o2_kpa", "p(O2)")]),
    ("Oxygen taken from and CO2 given to the air by the player (cumulative)", "mol",
     [("o2_taken_mol", "O2 taken"), ("co2_given_mol", "CO2 given")]),
    ("Health and the oxygen store of the body", "hp  /  L",
     [("health_hp", "health"), ("o2_store_l", "O2 store, L")]),
    ("Core temperature and air temperature at the head", "C",
     [("core_c", "core"), ("head_temp_c", "air at the head")]),
]
pd.PANELS["shelter"] = AIR
COLD = [
    ("Core temperature of the player", "C", [("core_c", "core temperature")]),
    ("Air at the head", "C", [("head_temp_c", "air temperature at the head")]),
    ("Fire: fuel burnt (cumulative) and oxygen at the head", "kg  /  %",
     [("fire_fuel_kg", "fuel burnt, kg"), ("head_o2_pct", "O2, %")]),
    ("Health", "hp", [("health_hp", "health")]),
]
pd.PANELS["cold_fire"] = COLD
pd.PANELS["cold_nofire"] = COLD
pd.PANELS["compare_cold"] = [
    ("Core temperature: fire in the shelter against no fire", "C",
     [("core_c_fire", "with the fire"), ("core_c_nofire", "without")]),
    ("Air at the head", "C", [("head_temp_c_fire", "with the fire"), ("head_temp_c_nofire", "without")]),
]
pd.PANELS["compare_survival"] = [
    ("Water of the body: playing against doing nothing", "kg",
     [("water_kg_play", "playing"), ("water_kg_idle", "doing nothing")]),
    ("Energy store", "MJ", [("energy_mj_play", "playing"), ("energy_mj_idle", "doing nothing")]),
    ("Health", "hp", [("health_hp_play", "playing"), ("health_hp_idle", "doing nothing")]),
]


def marks_of(out_dir):
    for f in os.listdir(out_dir):
        if f.endswith("_marks.txt"):
            txt = open(os.path.join(out_dir, f)).read().split()
            return txt
    return []


def merge(dir_a, dir_b, sa, sb, cols):
    def load(d):
        for f in os.listdir(d):
            if f.endswith(".csv"):
                return list(csv.DictReader(open(os.path.join(d, f))))
        raise SystemExit(f"no CSV in {d}")
    ra, rb = load(dir_a), load(dir_b)
    # Align by time: for every row of A the latest row of B at or before it.
    j, aligned = 0, []
    for r in ra:
        while j + 1 < len(rb) and float(rb[j + 1]["t_s"]) <= float(r["t_s"]):
            j += 1
        aligned.append(rb[j])
    rb = aligned
    n = min(len(ra), len(rb))
    out = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="")
    w = csv.writer(out)
    w.writerow(["t_s"] + [f"{c}_{sa}" for c in cols] + [f"{c}_{sb}" for c in cols])
    for i in range(n):
        w.writerow([ra[i]["t_s"]] + [ra[i][c] for c in cols] + [rb[i][c] for c in cols])
    out.close()
    return out.name


def main():
    kind = sys.argv[1]
    if kind == "compare_cold":
        csv_path = merge(sys.argv[2], sys.argv[3], "fire", "nofire", ["core_c", "head_temp_c"])
        out, events = sys.argv[4], marks_of(sys.argv[2])
    elif kind == "compare_survival":
        csv_path = merge(sys.argv[2], sys.argv[3], "play", "idle", ["water_kg", "energy_mj", "health_hp"])
        out, events = sys.argv[4], marks_of(sys.argv[2])
    else:
        d = sys.argv[2]
        csv_path = next(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".csv"))
        out, events = os.path.join(d, kind + ".png"), marks_of(d)
    sys.argv = ["plot_demo.py", kind, csv_path, out] + events
    pd.main()


if __name__ == "__main__":
    main()
