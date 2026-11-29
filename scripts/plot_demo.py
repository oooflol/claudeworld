#!/usr/bin/env python3
"""Plots of the M5 demos from their CSV time series (Pillow only; no matplotlib needed).

    scripts/plot_demo.py cave|grove|melt CSV OUT_PNG [event_name=t_s ...]

Events (vertical dashed lines, e.g. `lit=40 sealed=100`) are given as name=seconds.
"""
import csv
import math
import sys

from PIL import Image, ImageDraw, ImageFont

W, PANEL_H, LEFT, RIGHT, TOP, BOTTOM = 1500, 420, 130, 40, 50, 60
COLORS = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14), (148, 103, 189), (80, 80, 80)]

PANELS = {
    "cave": [
        ("Oxygen and carbon dioxide in the cave (mole fraction of the gas, %)", "% of the gas",
         [("region_o2_pct", "O2"), ("region_co2_pct", "CO2")]),
        ("Gas and rock temperature in and around the cave", "K",
         [("gas_t_mean_k", "gas, mean"), ("gas_t_max_k", "gas, hottest cell"),
          ("wall_t_max_k", "rock of the wall cells (also hold gas), hottest"),
          ("rock_t_max_k", "rock behind the wall (rock-only cells), hottest")]),
        ("Fire power", "kW", [("fire_kw", "fire power, kW")]),
        ("Soot in the window", "mol", [("window_soot_mol", "soot, mol")]),
        ("Pressure in the cave (mean over the gas cells)", "Pa", [("pressure_mean_pa", "pressure")]),
    ],
    "grove": [
        ("The fire in the grove", "voxels",
         [("burning_voxels", "burning voxels"), ("burnt_voxels", "voxels turned to ash")]),
        ("Heat release and plume", "kW  /  m",
         [("fire_kw", "fire power, kW"), ("plume_top_m", "plume top above its base, m")]),
        ("Gases of the window", "mol",
         [("window_CO2_mol", "CO2"), ("window_soot_mol", "soot"), ("window_CO_mol", "CO")]),
    ],
    "melt": [
        ("Ice in the block and meltwater still in voxels", "kg",
         [("ice_kg", "ice in the block"), ("liquid_kg_region", "liquid water in the voxels of the region")]),
        ("Voxels of ice melted (cumulative)", "voxels", [("melted_voxels", "melted")]),
        ("The fire", "kW  /  voxels",
         [("fire_kw", "fire power, kW"), ("burning_voxels", "burning voxels")]),
        ("Temperature around the ice", "K",
         [("gas_t_max_k", "gas, hottest cell"), ("gas_t_mean_k", "gas, mean"),
          ("wall_t_max_k", "matter in cells with gas, hottest")]),
    ],
}


def nice_ticks(lo, hi, n=6):
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=mag)
    start = math.ceil(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-9:
        ticks.append(v)
        v += step
    return ticks, step


def fmt(v, step):
    if step >= 1:
        return f"{v:.0f}"
    return f"{v:.{max(1, -int(math.floor(math.log10(step))))}f}"


def main():
    kind, path, out = sys.argv[1:4]
    events = [(a.split("=")[0], float(a.split("=")[1])) for a in sys.argv[4:]]
    rows = list(csv.DictReader(open(path)))
    def num(v):
        try:
            return float(v)
        except ValueError:
            return float("nan")

    cols = {k: [num(r[k]) for r in rows] for k in rows[0]}
    t = cols["t_s"]
    panels = [p for p in PANELS[kind] if any(c in cols for c, _ in p[2])]
    img = Image.new("RGB", (W, PANEL_H * len(panels) + 20), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_small = ImageFont.load_default(size=14)
    f_title = ImageFont.load_default(size=18)
    for pi, (title, ylabel, series) in enumerate(panels):
        y0 = pi * PANEL_H
        x_l, x_r = LEFT, W - RIGHT
        y_t, y_b = y0 + TOP, y0 + PANEL_H - BOTTOM
        series = [(c, l) for c, l in series if c in cols]
        vals = [v for c, _ in series for v in cols[c] if not math.isnan(v)]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        pad = (hi - lo) * 0.06 or 0.5
        lo, hi = (0.0 if lo >= 0 and lo < 0.4 * hi else lo - pad), hi + pad
        t0, t1 = t[0], t[-1] if t[-1] > t[0] else t[0] + 1
        ticks, step = nice_ticks(lo, hi)
        d.text((x_l, y0 + 14), title, fill=(0, 0, 0), font=f_title)
        d.rectangle([x_l, y_t, x_r, y_b], outline=(0, 0, 0))
        sx = lambda v: x_l + (v - t0) / (t1 - t0) * (x_r - x_l)
        sy = lambda v: y_b - (v - lo) / (hi - lo) * (y_b - y_t)
        for v in ticks:
            d.line([x_l, sy(v), x_r, sy(v)], fill=(225, 225, 225))
            d.text((x_l - 8, sy(v)), fmt(v, step), fill=(0, 0, 0), font=f_small, anchor="rm")
        xt, xs = nice_ticks(t0, t1, 10)
        for v in xt:
            d.line([sx(v), y_t, sx(v), y_b], fill=(235, 235, 235))
            d.text((sx(v), y_b + 6), fmt(v, xs), fill=(0, 0, 0), font=f_small, anchor="mt")
        d.text((x_l + (x_r - x_l) / 2, y_b + 28), "simulated time, s", fill=(0, 0, 0), font=f_small, anchor="mt")
        d.text((14, (y_t + y_b) / 2), ylabel, fill=(0, 0, 0), font=f_small, anchor="lm")
        for name, ts in events:
            x = sx(ts)
            if x_l <= x <= x_r:
                for yy in range(int(y_t), int(y_b), 10):
                    d.line([x, yy, x, yy + 5], fill=(120, 120, 120))
                d.text((x + 4, y_t + 4), name, fill=(90, 90, 90), font=f_small)
        for i, (c, label) in enumerate(series):
            pts = [(sx(a), sy(b)) for a, b in zip(t, cols[c]) if not math.isnan(b)]
            if len(pts) > 1:
                d.line(pts, fill=COLORS[i % len(COLORS)], width=3)
            ly = y_t + 24 + i * 20
            d.line([x_r - 330, ly, x_r - 300, ly], fill=COLORS[i % len(COLORS)], width=3)
            d.text((x_r - 292, ly), label, fill=(0, 0, 0), font=f_small, anchor="lm")
    img.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
