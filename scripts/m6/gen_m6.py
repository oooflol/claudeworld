#!/usr/bin/env python3
"""Generates the player scripts of the M6 demos (format: crates/cw_game/src/script.rs).

    scripts/m6/gen_m6.py OUT_DIR

Writes survival.txt, survival_idle.txt (the control run: the player does nothing), shelter.txt,
cold_fire.txt and cold_nofire.txt. All coordinates are world metres of the real world_base,
read from the generator's own map (the site: a stream with a gravel bank, a limestone bank and
berry bushes 70 m east of the M5 spawn, see the M6 outcome of task E).

The scripts are long because digging is by hand: the player aims at one voxel after the other
(`look=`) and holds the dig button for the time the data says one voxel takes.
"""
import os
import sys

TPS = 20
# --- the site -------------------------------------------------------------------------------
START = (2121.0, 190.0, 2060.0)           # the gravel patch is 2 m north of it
GRAVEL = (2121.5, 189.45, 2059.5)
GRAVEL_STAND = (2121.0, 2060.6)
WOOD = (2122.25, 189.6, 2063.3)           # the woodpile (placed by the demo, wood_x=2122 wood_z=2063)
WOOD_STAND = (2122.25, 2063.95)
DRINK_STAND = (2112.0, 2056.0)   # in the stream, knee deep
DRINK_AT = (2111.5, 187.8, 2056.0)
# The shaft: 9 x 7 cells (0.9 m x 0.7 m), voxel indices; the player stands in its middle.
SX0, SX1 = 21186, 21194                    # inclusive
SZ0, SZ1 = 20542, 20548
TOP_Y = 1891                                # first layer dug (voxel index)
LAYERS = int(os.environ.get("GEN_LAYERS", "26"))   # layers dug (tests use fewer)
FLOOR_Y = TOP_Y - LAYERS + 1                # last layer dug
FLOOR_M = FLOOR_Y / 10.0                    # top of the floor, metres
SHAFT_C = ((SX0 + SX1 + 1) / 2 / 10.0, (SZ0 + SZ1 + 1) / 2 / 10.0)
# The player stands at the west end of the pit (the body, 0.3 m half width, touches the west wall):
# 0.3 m stay clear at the east end for a fire, which burns a body within 5 cm.
STAND = (SX0 / 10.0 + 0.32, SHAFT_C[1])
NIGHT_S = int(os.environ.get("GEN_NIGHT_S", "1800"))  # length of the cold night, simulated seconds
DIG_TICKS = 20                              # one voxel of limestone with the stone axe (about 18)


def cell_c(i):
    return (i + 0.5) / 10.0


class Script:
    def __init__(self):
        self.axe_t = 0
        self.lines = [f"start {START[0]} {START[1]} {START[2]}"]
        self.t = 0

    def at(self, text, dt=0):
        self.t += dt
        self.lines.append(f"{self.t} {text}")

    def wait(self, ticks):
        self.t += ticks

    def save(self, path):
        open(path, "w").write("\n".join(self.lines) + "\n")


def look(p):
    return f"look={p[0]},{p[1]},{p[2]}"


ROUTE_OUT = [(2123.0, 2068.0), (2133.0, 2066.0), (2140.0, 2056.0), (2142.0, 2046.0)]
BUSH_STAND = (2143.0, 2044.5)
BUSH = (2143.85, 195.0, 2043.4)
WOOD_DIG_TICKS = 30


def walk(s, points, per=170):
    for (x, z) in points:
        s.at(f"goto={x},{z}")
        s.wait(per)


def forage(s, full=True):
    """Gravel, soil, wood by hand; the axe is crafted while berries, water and the shaft site."""
    s.wait(100)  # the chunks around the start are still streaming in the first seconds
    s.at(f"{look(GRAVEL)} goto={GRAVEL_STAND[0]},{GRAVEL_STAND[1]}")
    s.wait(60)
    s.at(f"{look(GRAVEL)} dig=1")
    s.wait(140)
    s.at(f"{look(GRAVEL)}")
    s.wait(10)
    s.at(f"{look(GRAVEL)} dig=1")  # a second pass, in case the first found the ground not loaded
    s.wait(100)
    s.at("look=2122.6,189.65,2060.8 dig=1")
    s.wait(25)
    s.at(f"{look(WOOD)} goto={WOOD_STAND[0]},{WOOD_STAND[1]}")
    s.wait(60)
    # The pile is 5 x 5 voxels, two layers (40 voxels): dig the top layer cell by cell.
    for dy in (1, 0):
        for k in range(5):
            for i in range(5):
                if dy == 1 and (i + 5 * k) >= 10:
                    continue
                if dy == 0:
                    continue
                s.at(f"look={2122.05 + 0.1 * i:.2f},{189.55 + 0.1 * dy:.2f},{2063.05 + 0.1 * k:.2f} dig=1")
                s.wait(WOOD_DIG_TICKS)
    s.at(f"{look(WOOD)}")
    s.at("craft stone_axe", 5)
    s.at("mark axe_started")
    s.axe_t = s.t
    if not full:
        # Demos 2 and 3 only need the axe: walk to the shaft site and wait for it.
        s.at(f"goto={STAND[0]},{STAND[1]} look={SHAFT_C[0]},{FLOOR_M},{SHAFT_C[1]}", 5)
        s.wait(300)
        return
    # While the axe is made (100 s of play): berries on the upper terrace, back, a drink.
    walk(s, ROUTE_OUT)
    s.at(f"goto={BUSH_STAND[0]},{BUSH_STAND[1]} {look(BUSH)}")
    s.wait(150)
    s.at(f"{look(BUSH)} dig=1")
    s.wait(250)
    s.at(f"{look(BUSH)}")
    s.at("eat berries", 5)
    s.at("mark ate", 5)
    walk(s, ROUTE_OUT[::-1][1:] + [(2121.8, 2058.0)])
    s.at(f"{look(DRINK_AT)} goto={DRINK_STAND[0]},{DRINK_STAND[1]}")
    s.wait(150)
    s.at(f"{look(DRINK_AT)} drink=1")
    s.wait(200)
    s.at(f"{look(DRINK_AT)}")
    s.at("mark drank")
    s.at(f"goto={STAND[0]},{STAND[1]} look={SHAFT_C[0]},{FLOOR_M},{SHAFT_C[1]}", 5)
    s.wait(120)


def pad_until(s, tick):
    if s.t < tick:
        s.t = tick


def fire_starter(s):
    s.at("craft fire_starter")
    s.at("mark starter_started")
    s.wait(int(600 / 36 * TPS) + 20)
    s.at("tool stone_axe")


def dig_shaft(s):
    s.at("tool stone_axe")
    s.at("mark shaft_started")
    for y in range(TOP_Y, FLOOR_Y - 1, -1):
        for iz in range(SZ0, SZ1 + 1):
            for ix in range(SX0, SX1 + 1):
                s.at(f"look={cell_c(ix)},{cell_c(y)},{cell_c(iz)} dig=1")
                s.wait(DIG_TICKS)
        if (TOP_Y - y) % 5 == 4:
            s.at("mark layer_%d" % (TOP_Y - y + 1))
    s.at("look=%s,%s,%s" % (SHAFT_C[0], FLOOR_M, SHAFT_C[1]))
    s.at("mark shaft_done")




def around(outer, inner):
    """The four boxes (x0, z0, x1, z1) that make up `outer` minus `inner`."""
    ox0, oz0, ox1, oz1 = outer
    ix0, iz0, ix1, iz1 = inner
    return [(ox0, oz0, ox1, iz0), (ox0, iz1, ox1, oz1), (ox0, iz0, ix0, iz1), (ix1, iz0, ox1, iz1)]


# The atmosphere has cells of 8 x 8 x 8 voxels and mixes the gas of a cell: a plug thinner than a
# cell leaks round its edge. The room is closed by filling every gas voxel of the cell columns
# that hold it, from the top of the highest cell of the pit (voxel 1887) down, so that no cell of
# the room shares a cell with outside air.
WIDE = (21184, 20536, 21200, 20552)  # x0, z0, x1, z1 of the 2 x 2 cell columns of the pit
# Every gas voxel of those columns outside the shaft, from the bottom of the lowest cell of the
# pit up to the top of the highest one: wherever the ground dips below the top of a cell of the
# room, outside air would share that cell with the room's air and mix with it.
WIDE_Y = ((FLOOR_Y // 8) * 8, 1888)


def cap(s, vent):
    f = lambda v: v / 10.0
    foot = (SX0 - 1, SZ0 - 1, SX1 + 2, SZ1 + 2)
    cx, cz = (SX0 + SX1) // 2, (SZ0 + SZ1) // 2
    hole = (cx, cz, cx + 2, cz + 2)
    boxes = []  # (x0, z0, x1, z1, y0, y1)
    for b in around(WIDE, foot):
        boxes.append(b + WIDE_Y)
    y_lo, y_hi = 1886, 1893
    if vent:
        parts = around(foot, hole)
    else:
        parts = [foot]
    for b in parts:
        boxes.append(b + (y_lo, y_hi))
    s.at("select limestone")
    for (a, b, c, d, y0, y1) in boxes:
        s.at(f"build {f(a)} {f(y0)} {f(b)} {f(c)} {f(y1)} {f(d)} limestone")
    s.at("mark roof_built" if vent else "mark sealed")


def fire(s, wood_voxels=2):
    """Places oak on the floor at the east end of the pit and lights it with the fire starter.

    The player first steps to the west end: a fuel voxel within 5 cm of the body burns it (contact
    burn), and a pit 0.9 m wide leaves 0.3 m beside a body of 0.6 m at one end only.
    """
    cx, cz = SHAFT_C
    west = (SX0 / 10.0) + 0.32  # the body (0.3 m half width) touches the west wall
    fx = (SX1 + 0.5) / 10.0 - 0.0  # centre of the easternmost column
    s.at("select oak_wood")
    # One voxel per floor cell of the east column: a second placement at the same aim would stack
    # towards the player along the ray, into the margin of the contact burn.
    for i in range(wood_voxels):
        z = cz - 0.25 + 0.15 * i
        s.at(f"look={fx},{FLOOR_M},{z:.2f} place=1")
        s.wait(8)
        s.at(f"look={fx},{FLOOR_M},{z:.2f}")
        s.wait(2)
    s.at("tool fire_starter")
    s.at(f"look={fx},{FLOOR_M + 0.15},{cz} dig=1")
    s.wait(60)
    s.at("mark fire_lit")
    s.at(f"look={fx},{FLOOR_M + 0.15},{cz}")


def survival(play=True):
    s = Script()
    if not play:
        s.at("yaw=0")  # no end: the run ends at the death or at demo_end_s
        return s
    forage(s)
    pad_until(s, s.axe_t + 2000 + 20)  # the axe takes 3600 s / 36 = 100 s
    fire_starter(s)
    s.at("shot before_dig")
    dig_shaft(s)
    s.at("shot shaft")
    cap(s, vent=True)
    s.wait(20)
    fire(s)
    s.wait(100)
    s.at("shot fire")
    pad_until(s, 47500)
    s.at("shot evening")
    s.at("end", 400)
    return s


def prefix_until_shaft(s):
    forage(s)
    pad_until(s, s.axe_t + 2020)
    s.at("craft fire_starter")
    s.wait(380)


def shelter():
    s = Script()
    forage(s, full=False)
    pad_until(s, s.axe_t + 2020)
    s.at("tool stone_axe")
    dig_shaft(s)
    s.at("shot shaft")
    cap(s, vent=False)
    s.wait(40)
    s.at("shot sealed")
    # Rest: the predicted rates are checked at the resting metabolic rate.
    s.wait(600 * TPS)
    s.at("mark exertion")
    # Then the player works against the wall (sprinting on the spot): 8 times the rate.
    s.at(f"look={SHAFT_C[0] + 1},188.0,{SHAFT_C[1]} forward=1 sprint=1")
    s.wait(150 * TPS)
    s.at("shot late")
    s.wait(250000)
    s.at("end")
    return s


def cold(with_fire):
    s = Script()
    forage(s, full=False)
    pad_until(s, s.axe_t + 2020)
    fire_starter(s)
    dig_shaft(s)
    cap(s, vent=True)
    s.wait(20)
    if with_fire:
        fire(s, 4)
    s.at("mark night_begins")
    s.at("shot night_start")
    s.wait(NIGHT_S * TPS)
    s.at("shot night_end")
    s.at("end", 20)
    return s


if __name__ == "__main__":
    out = sys.argv[1]
    survival(True).save(f"{out}/survival.txt")
    survival(False).save(f"{out}/survival_idle.txt")
    shelter().save(f"{out}/shelter.txt")
    cold(True).save(f"{out}/cold_fire.txt")
    cold(False).save(f"{out}/cold_nofire.txt")
