# Status and handoff

Where the project stands, for a new session. Read `CLAUDE.md` and `docs/PLAN.md` first; milestone specs and outcomes live in `docs/milestones/`.

## Where we are (2026-11-25)

- **Done:** M0-M3 (tags up to `v0.3.1`). M4 tasks A (hydro), A2, A3, B (water rendering), C (sediment, bed edits, soil moisture), C follow-up (wake policies), D (voxel water, coupling), E (worldgen stability), F (bank failure and lateral erosion). All merged into `main`; outcomes and measurements are in `docs/milestones/M4.md`.
- **M4 acceptance** (M4.md, "M4 acceptance"):
  - Trench diversion: met (reviewer demo, 2026-11-13).
  - Freshly generated worlds stable when digging near soil: met (task E).
  - Headless fast-forward with exact conservation: met on synthetic scenes (`cw_headless --erosion-years`, `--bank-scenario`); not run on a window of the real world.
  - Storm demo in the real world (bank collapse, channel shift): partly met; banks fail, the channel does not shift within one storm. See "Storm demo" below.
  - Budgets: partly missed, see "Known issues".
  - Not started: worldgen pre-ageing of terrain with the erosion model (PLAN section 8, M4 row).
- **M5 (air and heat) started:** spec `docs/milestones/M5.md` accepted (decisions recorded there). Task A (atmosphere core) is merged; task B (heat and phase changes, branch `m5/heat`) is built and awaits review: outcome in M5.md. Performance tasks before it, in `docs/milestones/M5-perf.md`:
  - P1, simulation off the main thread: measured, not built. The sim is about 90 % of the frame even in the wet storm, so overlap gains at most about 1.1x. The implementation is kept in main's history as commit 133cb1d (reverted in e567f28). Merged: perf harness (`perf window` logs, `--set perf_from_tick/perf_to_tick` spans).
  - P2, granular scan: merged. Exact-input memo per chunk plus cheaper wedge scan; wet storm 0.63-0.77x → 1.03-1.07x real time, granular 22-27 → 8-9 ms per tick (floor 3-4 ms), proposals unchanged.
  - PLAN section 7 budgets re-baselined with M4 and P1/P2 numbers.

## Storm demo

Close camera on the east bank looking down a bend: `--camera 2150,182,2650,-56,-25`, seed 1, world regenerated into `target/demo/world_base` (deterministic from the seed; `target/` survives reboots, `/tmp` does not). Storm `--set storm_at=100 storm_mm_h=100 storm_s=7200 sim_speed=16`, screenshot at frame 85000 (tick 124929, about 1 h 44 min into the storm). Run 2026-11-24/25: 2 h 50 min wall time, about 0.5x real time once the whole window was wet (tick 39 ms, granular scan 11 ms of it); 147 capped-substep warnings; peak depth 5.0 m, speed 4.8 m/s.

Result: **partly met.**

- Bank failure: yes. Comparing hill-shaded ground maps of `world_base` and the saved world (inside the area loaded in both, 30,200 m²), 1.6 % of the ground changed, nearly all of it in a strip along both banks of the main channel over the whole reach, median 3 m wide, up to 10 m. Elsewhere it changed only in isolated spots. Rubble is visible on the banks in the close-up.
- Channel shift: no. The channel follows the same line; the change is the banks being cut and slumping, not the river moving. Consistent with the bank scenario (0.3-0.5 m retreat in 2 h at bankfull).
- Readability: poor. The flooded river renders white and rough, which hides the banks in the screenshot; the change only shows in the ground maps. Fixing the water look is the cheapest way to make the demo convincing.
- Files: `target/demo/bend_before.png`, `bend_after.png`, `map_before.png`, `map_after.png`, `map_diff_interior.png` (not in git).

## Priorities for the next session

1. **M5 tasks in order** (M5.md, "Tasks"): A atmosphere core, then B heat, then C fire; D rendering may run beside B and C (`cw_render` only).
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
- Housekeeping: delete merged branches and agent worktrees after each merge (cleaned 2026-11-25; `m4/wet-slip-cost` and its worktree are kept: not merged).
