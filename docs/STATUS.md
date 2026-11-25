# Status and handoff

Where the project stands, for a new session. Read `CLAUDE.md` and `docs/PLAN.md` first; milestone specs and outcomes live in `docs/milestones/`.

## Where we are (2026-11-24)

- **Done:** M0-M3 (tags up to `v0.3.1`). M4 tasks A (hydro), A2, A3, B (water rendering), C (sediment, bed edits, soil moisture), C follow-up (wake policies), D (voxel water, coupling), E (worldgen stability), F (bank failure and lateral erosion). All merged into `main`; outcomes and measurements are in `docs/milestones/M4.md`.
- **M4 acceptance** (M4.md, "M4 acceptance"):
  - Trench diversion: met (reviewer demo, 2026-11-13).
  - Freshly generated worlds stable when digging near soil: met (task E).
  - Headless fast-forward with exact conservation: met on synthetic scenes (`cw_headless --erosion-years`, `--bank-scenario`); not run on a window of the real world.
  - Storm demo in the real world (bank collapse, channel shift): partly met; banks fail, the channel does not shift within one storm. See "Storm demo" below.
  - Budgets: partly missed, see "Known issues".
  - Not started: worldgen pre-ageing of terrain with the erosion model (PLAN section 8, M4 row).
- **Next milestone:** M5, air and heat (PLAN section 8).

## Storm demo

Close camera on the east bank looking down a bend: `--camera 2150,182,2650,-56,-25`, seed 1, world regenerated into `target/demo/world_base` (deterministic from the seed; `target/` survives reboots, `/tmp` does not). Storm `--set storm_at=100 storm_mm_h=100 storm_s=7200 sim_speed=16`, screenshot at frame 85000 (tick 124929, about 1 h 44 min into the storm). Run 2026-11-24/25: 2 h 50 min wall time, about 0.5x real time once the whole window was wet (tick 39 ms, granular scan 11 ms of it); 147 capped-substep warnings; peak depth 5.0 m, speed 4.8 m/s.

Result: **partly met.**

- Bank failure: yes. Comparing hill-shaded ground maps of `world_base` and the saved world (inside the area loaded in both, 30,200 m²), 1.6 % of the ground changed, nearly all of it in a strip along both banks of the main channel over the whole reach, median 3 m wide, up to 10 m. Elsewhere it changed only in isolated spots. Rubble is visible on the banks in the close-up.
- Channel shift: no. The channel follows the same line; the change is the banks being cut and slumping, not the river moving. Consistent with the bank scenario (0.3-0.5 m retreat in 2 h at bankfull).
- Readability: poor. The flooded river renders white and rough, which hides the banks in the screenshot; the change only shows in the ground maps. Fixing the water look is the cheapest way to make the demo convincing.
- Files: `target/demo/bend_before.png`, `bend_after.png`, `map_before.png`, `map_after.png`, `map_diff_interior.png` (not in git).

## Priorities for the next session

1. **Simulation off the main thread** (ADR 0002 "later option"). Today `sim_host.rs` allows 40 ms of simulation per frame, so fast-forward reaches about 1.4x real time with the window open. Do this before M5 adds atmosphere cells.
2. **M5 spec** (air and heat), written as tasks like M4.md. Reuse the patterns that worked: coarse grid on the GPU with an exact ledger, wake policies per subsystem, budgets with a napkin bound.
3. **Carry-over from M4** (pick up as small tasks when they block something):
   - River water renders white and rough; lake ring bands; tone change at the hydro window edge. A first idea (untested): tint water from suspended sediment concentration.
   - Fresh worlds show 20-40 % more granular failures since task F, mostly wet-slope slips near water; part of the increase is unexplained (M4.md, task F outcome).
   - Capped-substep (CFL) warnings in storms; a face-velocity limiter (about 0.5 dx/dt) is the usual fix.
   - Sediment state (`S`, `P`) is not saved; diverted or migrated rivers are re-fed at the old plan crossing at the window edge (far hydrology does not learn from the window).
   - `cw_sim_fluid3d` depends on `cw_sim_hydro` directly; move the coupling types into `cw_sim` as was done for soil moisture.

## Known issues and budgets

- Granular scan 7-18 ms per tick in storms (floor about 0.33 ms): compute-bound on exposed voxels. Cheap wins first (no `Vec` allocation in `find_wedge`, one moisture lookup per column), then a per-chunk "stable at version V" cache or a per-column height map.
- Sediment kernels over budget when the whole window is wet: 2.6 ms (floor 1.9 ms, budget 1 ms); the task F face kernel adds 1.2-2.5 ms there (2.5-4x its floor). Fine for normal storms (about 0.45 ms).
- PLAN section 7 budgets were never re-baselined after M4 (hydro GPU 2 ms, water render 0.8 ms, sediment 1 ms all missed). Update them with real numbers when M5 starts.

## How we work (lessons from M4)

- Opus specs, reviews and verifies (screenshots, benchmarks, diffs); Sonnet agents implement in worktrees. One agent per area at a time: parallel agents on the same crates caused merge pain.
- Verify agent claims against images and numbers. In task F the test passed for the wrong reason (floodplain stripping counted as bank retreat; a mean that let deposits cancel lowering).
- Measure before blaming: two plausible causes of slowness were wrong; the real "slow phases" were macOS App Nap (fixed: `cw_app::power`).
- Interleaved benchmark pairs, napkin bound first, check for other running instances (`pgrep -fl 'claudeworld --|cw_headless'`).
- Scripted demos and screenshots must not wait for the world to go quiet while erosion runs (both have a timeout now).
- The commit hook runs the workspace tests (several minutes): run long git commands in the background.
- Housekeeping: about 47 local branches and 4 agent worktrees are merged leftovers; clean them up.
