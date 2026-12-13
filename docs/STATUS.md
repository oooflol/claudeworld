# Status and handoff

Where the project stands, for a new session. Read `CLAUDE.md` and `docs/PLAN.md` first; milestone specs and outcomes live in `docs/milestones/`.

## Where we are (2026-12-13)

- **Done:**
  - **M0–M3** (`v0.0-m0`..`v0.3.1`), **M4** (`v0.4.0`, water/erosion/banks/3D fluid), **M5** (`v0.5.0`, atmosphere/heat/fire/smoke).
  - **M6 (survival):** all tasks merged (player body, debris impacts, mass-based inventory, hardness tools, needs, crafting, demos, and Task P: simulation on its own thread, ADR 0004). Only deferred item: 15-minute manual play test + deep-water swimming (`docs/milestones/M6.md`).
  - **M7a Task A (`m7/climate`):** merged into `main` (climate grid, seasons, weather events, closed water cycle, hydro rain field, atmosphere ambient coupling, ADR 0007, plus 4 review fixes).
  - **M7a** is merged and tagged `v0.7a-m7a`.
  - **M7b (living world: animals) is complete** (tasks A to D): data and ports, `cw_sim_animals` core with exact C/N/P/K ledgers, rendering/Lab/harvest, and the two acceptance demos (`scripts/demo_m7b.sh ecosystem|cascade|all`, `cw_headless --m7b-ecosystem|--m7b-trophic-cascade`). Verdicts in `docs/milestones/M7b.md` "M7b acceptance outcome": ledgers exact (0 violations, 0 ug residual over 12 000 checks per run); cascade **met** (without wolves the herd peaks at 1998 against 832, the grass falls to 0.47 kg and the herd starves out on day 60); ecosystem **met with limits** (coexist over a game year, but the wolf count stays at 3, so no predator numerical response, and the grass is still falling at day 119). Not measured: the 200-agent tick budget in the demos.
  - **M8 (industry) is complete** (tasks A to D): data and ports, `cw_sim_chem` (reaction engine, machines, pipes with rupture, power, exact integer ledgers), rendering/Lab/hot reload, and the three acceptance demos (`scripts/demo_m8.sh smelting|steam|pollution|all`, `cw_headless --m8-smelting|--m8-steam-power|--m8-pollution`). Verdicts in `docs/milestones/M8.md` "M8 acceptance outcome": all three **met**, 0 ledger violations in about 1000 checks. Oak gives 0.294 charcoal per unit; hematite and charcoal give 0.635 iron and 0.106 slag per unit of ore; boiler to turbine to electrolyzer makes 80 mmol H2 in 120 s with the energy and gas books closed; a sealed tank ruptures at 5.12 MPa and releases exactly the 42 mol loaded; five smoking furnaces cut the grass to 37 % of a clean control. Limits: no per-element ledger (mass closes to +0.024 %), no wind (one polluted cell), a rupture is booked as vented and not released into the atmosphere, the 100-machine budget was not re-measured (Task B bench: about 0.04 ms). **Next: M9** (zone promotion of machines, logistics).
  - **M7a Task E (`m7/demos`):** headless fast-forward and the three acceptance demos (`scripts/demo_m7a.sh water|greening|erosion|forest|all`, `cw_headless --m7-water-year|--m7-greening|--m7-erosion`); verdicts and numbers in `docs/milestones/M7a.md` "Task E outcome". Water year **met** (closed cycle exact in integer HU, 200 of 200 coupling checks, seasonal swing 22.5 K, snow); erosion **met** (deforested x1.66 the soil loss of the forested slope, a root-blind forest x1.00 of the deforested one); greening **partly met** (wet 11.1 kg and 374 plant voxels against dry 1.5 kg and 0, but no colonisation of bare soil). The crown clipping of Task C was the streamer's air line, not the generator (`cw_stream` now adds the tallest tree); trees got 2 x 2 feet and lobed crowns (surface-sample hash re-recorded). Found: the hydro publishes soil moisture only with erosion on.
  - **Look direction (2026-12-12):** smooth value-noise R1 (`m7/surface-detail`) was dropped in favour of **Option B** (crisp `4x4` quantized 2.5 cm sub-voxels + richer lighting + macro variation, recorded in `docs/milestones/M7a.md` decision 10).
  - **Agent orchestration:** `scripts/dispatch_claude.py` dispatches and resumes headless Claude Code workers (`claude -p --strict-mcp-config`) in isolated git worktrees.

## Priorities (in progress)

1. **`m7/look-b`:** ship Option B look (data-driven per material), fix far-mountain strata aliasing & chalky river water, add headless offscreen GPU timestamp benchmark in `cw_render`.
2. **`m7/sim-headroom`:** canopy-safe 2D hydro heightfield (so overhanging trees do not spawn fake 2D–3D water interfaces) and CPU/GPU sim overlap to reclaim tick headroom before plants/animals/industry.
3. **`m7/lab` (M7a Task L):** fast-booting Flora & Fauna Lab with fixed cameras, screenshot capture, fast time, and RON/WGSL hot reload.
4. **M7a Tasks R2, B, C, D** (E: see above; open for M7a: a greening tune so that the valley colonises bare soil, soil evaporation, river freezing) (micro-voxel plants prototype, soil nutrients & plant layer, trees, roots, demos) + deferred M6 manual play test.

---

## Archive (2026-11-28 notes)

- **Done:** M0-M3 (tags up to `v0.3.1`). M4 tasks A (hydro), A2, A3, B (water rendering), C (sediment, bed edits, soil moisture), C follow-up (wake policies), D (voxel water, coupling), E (worldgen stability), F (bank failure and lateral erosion). All merged into `main`; outcomes and measurements are in `docs/milestones/M4.md`.
- **M4 acceptance** (M4.md, "M4 acceptance"):
  - Trench diversion: met (reviewer demo, 2026-11-13).
  - Freshly generated worlds stable when digging near soil: met (task E).
  - Headless fast-forward with exact conservation: met on synthetic scenes (`cw_headless --erosion-years`, `--bank-scenario`); not run on a window of the real world.
  - Storm demo in the real world (bank collapse, channel shift): partly met; banks fail, the channel does not shift within one storm. See "Storm demo" below.
  - Budgets: partly missed, see "Known issues".
  - Not started: worldgen pre-ageing of terrain with the erosion model (PLAN section 8, M4 row).
- **M5 (air and heat): done, accepted with limits, tagged `v0.5.0`** (spec `docs/milestones/M5.md`; the verdict per acceptance sentence is under "M5 acceptance" there, the evidence in "Task E outcome"). Tasks A (atmosphere core), B (heat and phase changes), C (combustion), D (smoke and fire rendering), the fire plume and E (demos and acceptance) are merged. The three demos run from one command line each (`scripts/demo_m5.sh cave|grove|melt`, output in `target/demo/m5/<demo>/`: screenshots, CSV, plots, books):
  - **Sealed cave: met.** O2 20.9 % to 14.1 %, the fire dies at the data's limit, CO2 6 % and the soot stay; the rock warms by 5 K and does not cool within the demo (a 0.8 m cell takes days).
  - **Burning grove: met with limits.** Needs `--set burn_rate_scale=10` (an explicit, logged demo option; without it the fire does not spread, task C finding 4); the smoke is a column to the 40 m cap, no drift (no wind before M7); 0.13 % of the voxels turned to ash in 1000 s; runs with `hydro_off=1` because overhanging crowns make water (open issue for the M7 plants: the hydro takes crown tops as ground and the space under a crown becomes a 2D-3D interface).
  - **Melt: met, slowly** (16 of 32 ice voxels in 44 minutes).
  - **Ledgers** exact in all three (10 860 checks); the fire's element books agree to 7e-7..2e-5. **Budgets partly missed:** the awake-tile GPU cost of a fire (2.4x the design floor), 53 % of the tiles awake with a 40 m plume (the spec said whole-window awake should not happen), burning voxels CPU 5 ms per 10 000 against 2, smoke 1.1 to 1.9 ms against 1; met: quiet air, conduction in the cave, the whole-tick cost of the cave fire. Numbers in M5.md.
  - Performance tasks before M5, in `docs/milestones/M5-perf.md`:
  - P1, simulation off the main thread: measured, not built. The sim is about 90 % of the frame even in the wet storm, so overlap gains at most about 1.1x. The implementation is kept in main's history as commit 133cb1d (reverted in e567f28). Merged: perf harness (`perf window` logs, `--set perf_from_tick/perf_to_tick` spans).
  - P2, granular scan: merged. Exact-input memo per chunk plus cheaper wedge scan; wet storm 0.63-0.77x → 1.03-1.07x real time, granular 22-27 → 8-9 ms per tick (floor 3-4 ms), proposals unchanged.
  - PLAN section 7 budgets re-baselined with M4 and P1/P2 numbers.
- **Water fixes after M5** (found in play testing, merged before `v0.5.0`):
  - Edits keep the water surface: ground raised by a placed block no longer lifts the water onto it; the overflow moves to the nearest lower cells (`Hydro::rescan` / `displace`). Placing into voxel water pushes the water up its column or to the nearest free voxel (`cw_sim_structural::displace_liquid`).
  - No water sheets across tall dry steps: the water renderer cuts the bilinear blend at steps over 0.3 m unless water flows across (`water_grid.wgsl`). Costs about 0.8 ms of lighting pass at 3200x1800 (about 0.2 ms at render scale 0.5) from register pressure; a separate water pass would win it back.
  - Sealed soil: a solid block placed on wet soil keeps the soil water buried (held soil capacity per cell, `Hydro::sealed`, saved in the hydro checkpoint) instead of the capacity clamp pushing it onto the block. Released when the ground falls back to its base.

## Storm demo

Close camera on the east bank looking down a bend: `--camera 2150,182,2650,-56,-25`, seed 1, world regenerated into `target/demo/world_base` (deterministic from the seed; `target/` survives reboots, `/tmp` does not). Storm `--set storm_at=100 storm_mm_h=100 storm_s=7200 sim_speed=16`, screenshot at frame 85000 (tick 124929, about 1 h 44 min into the storm). Run 2026-11-24/25: 2 h 50 min wall time, about 0.5x real time once the whole window was wet (tick 39 ms, granular scan 11 ms of it); 147 capped-substep warnings; peak depth 5.0 m, speed 4.8 m/s.

Result: **partly met.**

- Bank failure: yes. Comparing hill-shaded ground maps of `world_base` and the saved world (inside the area loaded in both, 30,200 m²), 1.6 % of the ground changed, nearly all of it in a strip along both banks of the main channel over the whole reach, median 3 m wide, up to 10 m. Elsewhere it changed only in isolated spots. Rubble is visible on the banks in the close-up.
- Channel shift: no. The channel follows the same line; the change is the banks being cut and slumping, not the river moving. Consistent with the bank scenario (0.3-0.5 m retreat in 2 h at bankfull).
- Readability: poor. The flooded river renders white and rough, which hides the banks in the screenshot; the change only shows in the ground maps. Fixing the water look is the cheapest way to make the demo convincing.
- Files: `target/demo/bend_before.png`, `bend_after.png`, `map_before.png`, `map_after.png`, `map_diff_interior.png` (not in git).

## Priorities for the next session

1. **M6** (survival, PLAN section 8): spec `docs/milestones/M6.md` (task P, frame pacing, is built on `m6/pacing`: the simulation runs on its own thread in interactive play, frame p95 18.4 ms against a p50 of 18.2 ms on the play-world walk; see "Task P outcome" there and ADR 0004). What M5 leaves open, in M5.md: the awake-tile cost of the atmosphere kernels (3 us per awake tile; a fire keeps 10 to 50 % of the tiles awake), a flame model so that fire spreads at the data's burn rates, plants without the water of the crowns (M7), wind (M7), a sealed cave that leaked once in three runs (not reproduced), the unique burned area of the grove (not counted).
2. **Water and terrain look** (rendering only, can run beside task A): river water renders white and rough, lake ring bands, tone change at the hydro window edge; the terrain looks noisy (speckle and banding). A first idea for the water (untested): tint from suspended sediment concentration.
3. ~~Before task B: move the coupling types between `cw_sim_fluid3d` and `cw_sim_hydro` into `cw_sim`~~ done (`cw_sim::coupling`, `cw_sim::units`; `cw_sim_fluid3d` depends on `cw_sim` only).
4. **Later, when long storms matter again**: P3 voxel water interface cost (about 20 ms of a 42 ms wet-storm tick, now the largest item); capped-substep (CFL) warnings in storms (a face-velocity limiter, about 0.5 dx/dt); fresh worlds show 20-40 % more granular failures since task F (part unexplained, M4.md task F outcome); sediment state (`S`, `P`) is not saved and diverted rivers are re-fed at the old plan crossing.

## Known issues and budgets

- Granular scan 8-9 ms per tick in the wet storm after P2 (floor 3-4 ms); the rest is wedge analysis on chunks whose inputs change every tick.
- Sediment kernels over budget when the whole window is wet: 2.6 ms (floor 1.9 ms, budget 1 ms); the task F face kernel adds 1.2-2.5 ms there (2.5-4x its floor). Fine for normal storms (about 0.45 ms).

## How we work (lessons from M4)

- Opus specs, reviews and verifies (screenshots, benchmarks, diffs); Sonnet agents implement in worktrees. One agent per area at a time: parallel agents on the same crates caused merge pain.
- Verify agent claims against images and numbers. In task F the test passed for the wrong reason (floodplain stripping counted as bank retreat; a mean that let deposits cancel lowering).
- Measure before blaming: two plausible causes of slowness were wrong; the real "slow phases" were macOS App Nap (fixed: `cw_app::power`).
- Interleaved benchmark pairs, napkin bound first, check for other running instances (`pgrep -fl 'claudeworld --|cw_headless'`).
- Scripted demos and screenshots must not wait for the world to go quiet while erosion runs (both have a timeout now).
- The commit hook runs the workspace tests (several minutes): run long git commands in the background.
- Housekeeping: delete merged branches and agent worktrees after each merge (cleaned 2026-11-28; `m4/wet-slip-cost` and its worktree are kept: not merged).
