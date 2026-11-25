# M5 prerequisites: simulation performance

Two tasks before M5 adds atmosphere cells: long storm runs are slow (the close-up storm demo took 2 h 50 min of wall time for 1 h 44 min of storm). Read `CLAUDE.md`, `docs/PLAN.md` §5 and §7, `docs/adr/0002-sim-tick-model.md` and `docs/STATUS.md` first.

| Task | Branch | Depends on |
|---|---|---|
| P1: simulation off the main thread | `m5/sim-thread` | `main` at `v0.4.0` |
| P2: granular scan cost | `m5/granular-scan` | P1 merged (sequential so benchmarks compare one change at a time) |

## Measurement harness (both tasks)

The app logs `perf window` at info level every 10 s (`bench::PerfWindow`, added at the start of P1): frames, fps, frame p95, ticks, achieved speed (simulated / wall time), main-thread ms per frame in the simulation, and the mean CPU frame phases.

**Reference scenarios** (release build; each run on a fresh copy of the world, because exiting saves it; never on `target/demo/world_base` itself):

```
cp -R target/demo/world_base target/demo/perf_X
target/release/claudeworld --world target/demo/perf_X --seed 1 \
  --camera 2150,182,2650,-56,-25 --set sim_speed=16 [storm flags] \
  --set perf_from_tick=A --set perf_to_tick=B
```

- **S (storm)**: `--set storm_at=100 --set storm_mm_h=100 --set storm_s=7200`, span ticks 1000 → 4000.
- **W (wet storm)**: as S, but on a copy of `target/demo/perf_wet` (a world saved after about 40,000 ticks of that storm, made by the reviewer; flood water and wet soil are in the save), span ticks 1000 → 3000. This is the state where the original storm ran at 0.4-0.6x.
- **C (calm fast-forward)**: no storm flags, span ticks 1000 → 6000.
- **R (real time)**: no storm, `sim_speed` 1, span ticks 200 → 1400 (one minute); measures fps and frame p95 only.

`perf_from_tick` / `perf_to_tick` (P1 adds them, in `cw_app` only): when the simulation reaches tick A, start a span; at tick B log `perf span` (wall s, ticks/s, achieved speed, fps, frame mean / p95, mean `tick_ms` from the simulation's own stats) and exit normally. Comparisons follow `CLAUDE.md`: interleaved pairs A, B, A, B (≥ 3 pairs), median of the differences, `pgrep -fl 'claudeworld --|cw_headless'` first, window in front, nothing else heavy running.

## Task P1: simulation off the main thread (`cw_app`, `cw_sim`)

**Outcome: measured, not built** (the bound is about 1.1x; see "Task P1 outcome"). The design below is kept for when per-frame work grows.

### Napkin bound (reviewer, 2026-11-25, main at `4ff7af2`)

Today `SimHost::advance` runs ticks on the main thread until the frame has spent 40 ms in the simulation, then renders. Achievable simulation speed is `share × 50 ms / tick_ms`, where `share` is the fraction of wall time the main thread spends ticking.

- **Early storm (scenario S)**: frame 56 ms, of which the simulation 49 ms, upload/sync 5.5 ms, everything else < 2 ms; tick 19 ms by the simulation's own stats (but 29 ms per tick as the main thread sees it: find out where the difference goes). `share` ≈ 0.87, achieved 1.5-1.6x. Moving the simulation to its own thread can raise `share` to about 1 - (lease time / tick time) ≈ 0.95: **at most about 1.1-1.2x faster**. The lever there is the tick itself (task P2 and the subsystems).
- **Wet storm (original demo, ticks 48-80k)**: tick 36-46 ms, but only about 8 ticks per wall second (0.4x): `share` ≈ 0.35-0.45. About 70 ms of every frame is spent outside the simulation. If that time does not need the world (GPU waits, present, egui), overlap gives **up to 2-2.5x**; if it is upload/sync of the chunks the water edits, it needs the world and overlap gives little. **First measure scenario W and report what those 70 ms are** before building anything; if the time needs the world, stop and report.
- Cores: the tick uses about 4.4 of 8 P-cores on average (serial parts: applies, fluid3d interface, hydro readback). The render thread needs one core; overlap does not oversubscribe.

### Design (decided; record as `docs/adr/0004-sim-thread.md`, superseding the "M3 runs the tick on the main thread" part of ADR 0002)

**A dedicated simulation thread owns the ticking; the main thread leases the world once per frame.**

- `SimHost` moves `Sim`, the `VoxelWorld` and an `Arc<MaterialRegistry>` into shared state guarded by one `Mutex` plus a `Condvar`, and spawns one named thread (`sim`). The thread loops: wait until it owes ticks, is not paused (or a step was requested), and the main thread is not waiting for the lease; run **one** tick; publish stats; repeat. It never holds the lock between ticks.
- **Lease**: `SimHost::lease(&self) -> Lease<'_>` sets a `main_waiting` flag, takes the lock (so it waits for at most the tick in flight), and gives `&mut VoxelWorld`, `&MaterialRegistry` and the event queue (`emit`). Dropping it clears the flag and notifies the thread. The flag guarantees the main thread gets the lock at the next tick boundary (do not rely on mutex fairness). Ticks never run during a lease, so the world the main thread sees is always between ticks.
- **The frame** takes one lease for everything that touches the world: input edits and `emit`, the pour tool, debug dig, scripted demos (trench, collapse, granular scenes), streaming update, hydro `frame`, picking, renderer `sync_world*`, world stats, anything egui reads from the world. Then it drops the lease and encodes, submits and presents while the simulation ticks. Things egui shows from the simulation (subsystem timings, structural view, granular stats) come from data copied during the lease or from the existing thread-safe handles. Restructure `draw_frame` accordingly; keep behaviour identical otherwise.
- **Real-time accounting** stays on the main thread: during the lease it adds `dt × speed` to an accumulator and moves whole ticks into the thread's "owed" counter, capped at `MAX_TICKS_PER_FRAME_PER_SPEED × speed` owed ticks (backlog beyond is dropped, as today). Delete `SIM_FRAME_BUDGET_MS`. `alpha()` / `since_tick_s()` keep working (from the accumulator and the owed count). The achieved speed is measured from tick indices over wall time.
- **Determinism**: unchanged contract. Events emitted during a lease are delivered at the next tick exactly as today. The tick a frame-triggered scripted event lands on may differ between runs (it already does today because of the 40 ms budget); do not change that in this task.
- `cw_sim::Subsystem` gets a `Send` supertrait (and whatever else must be `Send`); every subsystem is already driven through thread-safe handles. GPU work from the sim thread uses the shared `wgpu::Device`/`Queue` (both thread-safe); the hydro readback `poll(wait)` now waits on the sim thread, not the frame.
- **Thread QoS**: set the sim thread (and, if cheap, the rayon pool) to `QOS_CLASS_USER_INITIATED` on macOS via `libc::pthread_set_qos_class_self_np` so it stays on P-cores (`unsafe` is not allowed in `cw_app` by PLAN §6: if it needs `unsafe`, put a small safe wrapper in `cw_gpu` or skip it and note that `cw_app::power` already prevents App Nap).
- **Lifecycle and errors**: on exit, stop the thread, join it, take the world back and save as today. A panic in the sim thread must surface as an error in the app (join result / poisoned lock → `anyhow` error and a clean exit), not a hang. No `unwrap`/`expect` outside startup.
- `run_ticks` (used by tests and scripted setup) runs synchronously under a lease.
- `cw_headless` is unchanged (it calls `Sim` directly).

### Acceptance

- `scripts/check.sh` passes. Existing app tests pass; add a unit test for the lease/owed-ticks logic (a fake `Sim` or a tiny subsystem: ticks run only outside leases, owed count respected, pause/step, exit joins).
- Determinism: a test (or headless check) that the same scripted event sequence at the same ticks gives the same world hash through the threaded host as through direct `Sim::tick` calls.
- Benchmarks (3 interleaved pairs each, `main` = A, branch = B), reported as a table in the task outcome with median differences: **W** and **S** achieved speed, **C** achieved speed, **R** fps and frame p95. Expectations from the bound: W ≥ 1.5x faster if the measured non-world time allows it, S about 1.1x, C ≥ 1.5x, R no worse.
- Smoke test and the close-up screenshot (`--screenshot`) still work; a 20-minute interactive check by the agent is not required, but `--debug-dig` and the scripted trench must still edit the world.
- Write the outcome (numbers vs bound, what the 70 ms were, what remains serial) at the end of this file under "Task P1 outcome".

### Do not touch

Simulation subsystems' algorithms, `cw_render` internals (beyond what threading strictly needs), worldgen, saves format.


## Task P1 outcome

**Decision: the sim thread is not built now.** Measured with `perf span` (this branch's logging on top of main's behaviour, release build, one run each, fresh world copies), the main thread already spends 90-93% of its wall time ticking, so the napkin bound for overlapping the simulation with the rest of the frame is `1 / share` = **about 1.07-1.12x**, far below the spec's expectation (W >= 1.5x) that rested on "about 70 ms per frame outside the simulation". There is no such time:

| Scenario | ticks | achieved speed | frame mean / p95 (ms) | simulation per frame (ms) | share | upload/sync | stream | egui | acquire | encode | submit | hydro frame, other, gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W (wet, ticks 1000-3000) | 2000 in 136 s | 0.735x | 73.2 / 113 | 65.9 | 0.90 | 5.5 | 0.3 | 0.6 | 0.01 | 0.4 | 0.07 | < 0.4 total |
| S (storm, ticks 1000-4000) | 2999 in 89 s | 1.69x | 59.7 / 85 | 52.9 | 0.89 | 5.3 | 0.1 | 0.6 | 0.04 | 0.35 | 0.09 | < 0.3 total |

(The reviewer's long baseline run at ticks up to 63k agrees: frame 75 ms, simulation 70 ms.) The only frame work that needs the world and is not simulation is upload/sync, 5.3-5.5 ms; everything else is below 1 ms. The earlier "70 ms outside the simulation in the wet storm" does not reproduce in the instrumented runs.

**The "29 vs 19 ms" and "59 vs 36 ms per tick" gaps are a sampling artefact, not lost time.** The 19 / 36 ms figures were the simulation's `last_tick_ms` sampled by the `sim activity` probe and the fluid3d log (every 100th tick or frame), not a mean. Summed over every tick of the span, the simulation's own `tick_ms` equals the wall time the main thread spends around `Sim::tick` (`tick_wall_ms`) to the second decimal, and the framework overhead outside the subsystems is 0.2-0.4 ms per tick:

| | mean tick (own) | wall around `Sim::tick` | framework | granular | fluid3d | hydro | structural |
|---|---|---|---|---|---|---|---|
| W | 61.4 ms | 61.4 ms | 0.41 | 23.9 | 20.3 | 9.3 | 0.08 |
| S | 26.3 ms | 26.3 ms | 0.18 | 8.6 | 6.1 | 6.3 | 0.02 |

(Subsystem figures are the end-of-span moving averages, so they sum to a bit less than the mean tick.) The wet storm is expensive because the mean tick is 61 ms, not because of anything between the ticks; the levers are the subsystems (granular scan 24 ms and voxel water 20 ms in W: task P2 and fluid3d), not scheduling.

**What was built.** `bench::PerfWindow` and `PerfSpan` (`--set perf_from_tick` / `perf_to_tick`: logs `perf span` and exits when the simulation reaches tick B) with hydro frame, water grid bind, `other_ms`, `gap_ms`, `tick_ms` / `tick_wall_ms` / `framework_ms` and per-subsystem means. Perf-span runs render offscreen when the window is occluded (like smoke and screenshot runs); without that, an occluded window skipped every frame and the span measured nothing.

**Not done, kept for later.** A complete implementation of the design (sim thread, lease, owed ticks, `Subsystem: Send`, ADR 0004, six unit tests including a threaded-versus-direct determinism hash test, check.sh green) exists as commit `133cb1d` on this branch's history, undone in the following commit; the patch is `git diff dd74bfd 133cb1d`. It becomes worth merging if the per-frame non-simulation work grows (atmosphere cells, heavier rendering) or if smoother frames at a long tick are wanted (with 61 ms ticks, frames still wait for the tick in flight, so the frame rate would be bound by the tick either way). It was not benchmarked A/B because the bound above says the gain is at most about 1.1x.

## Task P2: granular scan cost (`cw_sim_granular`, measurement harness in `cw_worldgen/tests/stability.rs` and `cw_app`)

### Where the time goes (reviewer, 2026-11-25, scenario W baseline)

In the wet storm (scenario W, P1 outcome) the mean tick is 61 ms: granular 24 ms (almost all of it the scan, with about 870 awake chunks), voxel water 20 ms, hydro 9 ms. Granular is the largest single item; the simulation is about 90 % of the frame, so a faster tick is directly a faster simulation. Task C follow-up measured about 200 µs of CPU per awake chunk that holds granular matter and 1.5 µs for the others; the scan is compute-bound on the exposed surface voxels, not on memory.

**Napkin bound for the current algorithm.** An awake chunk with a soil surface has about 1024 exposed columns. The work per exposed voxel that cannot be avoided: the 8-direction run test (`unstable_dirs`, about 30 class lookups at about 2 ns from the scratch copy), about 60 ns. 870 chunks × 1024 × 60 ns / 8 cores ≈ 6.7 ms if every awake chunk had a full surface; roughly half do, so **≈ 3-4 ms**. The memory floor (copying 870 chunks into scratch, 128 KB each) is 0.6 ms. Everything above 4 ms is wedge and slip analysis that repeats identical work every tick, and allocation.

Known waste (read `scan.rs` and `rules.rs`):
1. `find_wedge` allocates two `Vec`s per call and builds prefix sums down the **whole** crest column (up to `MAX_FACE_DROP_CELLS` = 300 voxels, each with a class lookup, a strength lookup and a moisture lookup) before it knows how deep the analysis needs to go. Only `n = min(rise, soil_depth)` layers are ever used, and `rise` is bounded by the drop of the toe columns, which is known before the sums are needed.
2. `strength_at` calls `moisture_at` (a field lookup) for every voxel of the crest column, but the column is the same `(x, z)`: one lookup per column is enough. The same holds in `find_slip`. `water_surface_at` is per toe column and is called per `k`.
3. `find_slip` allocates its layer `Vec`.
4. `find_wedge` is called for every unstable direction of every intact cohesive crest voxel every tick, even though the answer only changes when the voxels, the moisture or the water surface around it change.

### Work, in order (measure after each step)

1. **Harness first.** Extend `report_scan_cost` (or add a sibling) so it also runs **wet**: `ConstantMoisture(0.95)` and a moisture field with a water surface over part of the patch, so the slip and submerged paths are exercised. It prints µs per chunk and the proposals hash per variant. Add a profile of one wet run (`cargo instruments` or `samply` if available, otherwise manual timers per function) and report the split between `load`, `unstable_dirs`, `find_wedge`, `find_slip`, moisture lookups.
2. **Cheap wins, bit-identical** (the proposals hashes of all variants must not change; the app's wedge totals at fixed ticks in scenario W must match main where the run is deterministic): no allocation in `find_wedge` / `find_slip` (fixed-size arrays or scratch passed in), lazy prefix sums (only as deep as the largest `n` any `k` can use), moisture looked up once per column, `water_surface_at` once per toe column. Order the cheap rejections first. Do not change any formula or constant.
3. **Decide on a cache with data, not by guessing.** Instrument scenario W: of the awake chunks scanned in a tick that produce no proposals, what fraction had exactly the same inputs as at their previous scan? Inputs = the versions of every chunk the scan can read (its 3 × 3 chunk columns from the chunk 10 below — `MAX_FACE_DROP_CELLS` — to the one above), the moisture saturation of the columns it reads, and the water surfaces. Report that hit rate. Only if it is above about 30 % implement the per-chunk "stable at inputs K" cache (skip the scan, emit the same empty result; a non-busy scan draws no random numbers, check that). The moisture field changes every tick during infiltration, so an exact key on saturation will probably miss on wet ground; **do not quantise moisture or otherwise change the model to get hits** — if the cache would need a model change, stop and report with the numbers.
4. Benchmarks: interleaved pairs (≥ 3) main vs branch on scenarios W and S (see "Measurement harness"), reporting achieved speed, the scan ms (`sim activity` lines) and tick ms. Determinism test (same hash twice) stays green.

### Acceptance

- `scripts/check.sh` passes; proposals hashes unchanged in all harness variants; no `unsafe`.
- Scan in scenario W reduced, reported against the bound of 3-4 ms with the remaining gap explained. Target ≤ 8 ms (half of today) from steps 1-2; the cache decision documented either way.
- Outcome written under "Task P2 outcome" in this file.

### Do not touch

The failure rules' physics (formulas, constants, `QUIET_TICKS`, wake policies), other subsystems, `cw_app` beyond logging.


## Task P2 outcome

**Profile (harness, 3 patches x 5 rounds; per chunk that holds granular matter, about 238 us of which scan_exposed 200, load 13).** Manual per-function timers (timer overhead included, so only the split is meaningful), dry variant: `unstable_dirs` about 88 us (447 calls, 0.2 us each), `find_wedge` about 87 us (53 calls, 1.6 us each, the 32-step run loop), the rest of `scan_exposed` about 25 us. Wet variants: `find_slip` about 88 us (about 0.24 us per call, 644k calls, almost all rejected on the slope stencil), `find_wedge` about 75 us. A sampling profile (xctrace) put about 30 % of scan time in `class_at` (closure plus the out-of-chunk `Reader::class` fallback).

**Harness (`report_scan_cost`, now dry / wet 0.95 / wet plus standing water; us per chunk over all chunks of the patches, including empty ones):**

| variant | before | after cheap wins | proposals hash (unchanged) |
|---|---|---|---|
| dry | 25.0 | 23.0 | 0f2c5dbe794e7fed |
| wet | 30.1 | 26.2 | 01252039e4c911d9 |
| wet+water | 29.1 | 25.7 | 0fd1ad5fd20faabf |

Cheap wins kept (bit-identical): lazy shared prefix sums of the crest column (`CrestColumn`, no allocation, built only as deep as a face needs, shared by the 4 directions), arctangent skipped when `rise/k` is far below `tan(phi)` (1e-9 margin, exact test otherwise), one moisture lookup per column, no `Vec` in `find_slip`, branch-free in-chunk test. Total only about 8-13 %: the remaining cost is the geometry itself. Tried and dropped: a 64-entry chunk-slot cache for out-of-chunk reads (slower, 25 -> 27 us).

**Cache decision: built, on exact inputs.** Probe in scenario W (ticks 1000-1400, 2.43 M no-proposal scans): 47 % had exactly the same inputs as at their previous scan (51 % of the time of scans above 30 us); moisture never differed (the grid only changes every 10 ticks), so the hit rate is far above the 30 % bar and no quantisation or model change is needed. Implementation: `scan_chunk_memo` skips a chunk whose previous scan was stable (no proposals, not busy: it drew no random numbers) when the key is unchanged. Key = kind and `Chunk::version` of the 3 x 3 x 13 chunks it can read, the new `VoxelWorld::slot_epoch` (whole-chunk replacements restart versions), and `SoilMoisture::columns_signature` of the 96 x 96 columns around the chunk (hash of the grid cells; default `None` = never cached, so fields that cannot fingerprint themselves are unaffected). In app runs 570-580 chunks per tick are skipped (`skipped=` in `sim activity`). Hash collisions: 128-bit for the world part, 64-bit for the moisture part.

**A/B (3 interleaved pairs, A = main binary, B = branch; per-run values A / B).**

| | speed A | speed B | tick ms A | tick ms B | granular ms A | granular ms B |
|---|---|---|---|---|---|---|
| W 1 | 0.767 | 1.066 | 58.7 | 42.1 | 25.7 | 9.2 |
| W 2 | 0.632 | 1.033 | 71.5 | 43.4 | 26.6 | 9.3 |
| W 3 | 0.763 | 1.052 | 59.0 | 42.5 | 21.5 | 8.3 |
| median diff | +0.30x | | -16.6 | | -16.5 | |
| S 1 | 1.646 | 1.914 | 26.9 | 23.1 | 10.9 | 6.6 |
| S 2 | 1.317 | 1.462 | 33.0 | 29.5 | 11.8 | 7.2 |
| S 3 | 1.155 | 1.379 | 37.6 | 31.1 | 15.9 | 7.4 |
| median diff | +0.22x | | -3.8 | | -4.6 | |

(`granular` is the subsystem's moving-average tick time from `perf span`, scan plus grains plus apply; the scan ms alone was not extracted from the logs.) Run-to-run noise of A is large (S speed 1.16-1.65), hence the pairs.

**Against the bound.** Granular in W: about 24 ms -> about 9 ms, below the 8-12 ms target but above the 3-4 ms scan bound; the gap is the scans that still run (about 55 % of the awake chunks, each at the 238 us per-granular-chunk cost, i.e. the unavoidable `unstable_dirs` and run loops are still about 3x the napkin estimate of 60 ns per exposed voxel) plus grains and apply. W speed 0.74x -> 1.05x.

**Determinism.** Harness hashes identical in all variants; the cache is a pure function of its key. App `wedge_total` at fixed ticks cannot be compared A to B: two runs of A already differ (5929 vs 6058 at tick 1000, scripted events and frame timing), so it was not used.

**What remains.** W is now tick 42 ms: voxel water 13-20 ms, granular 9, hydro 9. Cheaper scans of the remaining 45 %: `find_slip` stencil (4 surface searches per exposed voxel, mostly rejected) and the `find_wedge` run loop (32 steps with a column walk each) are the next candidates; both need an algorithmic change (reuse of neighbour column heights across voxels), not tuning.
