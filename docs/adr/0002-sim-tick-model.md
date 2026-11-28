# ADR 0002: Simulation tick model

Status: accepted (2026-10-31, M3 task A). The part "the tick runs on the main thread" is superseded by ADR 0004 (2026-11-28): in interactive play the tick runs on its own thread; scripted runs still tick inline.

## Context

PLAN section 5 describes a fixed 20 Hz tick, simulation on worker threads and rendering on the main thread communicating through double-buffered snapshots. M3 adds the first real subsystems (granular matter, structural connectivity, rigid bodies). They edit the same `VoxelWorld` the renderer uploads from and the picking code reads, and their results must be deterministic (same seed + same edits = same world, independent of thread count).

## Decision

**M3 runs the tick synchronously on the main thread** (`cw_sim::Sim::tick`, called from the app's fixed-timestep accumulator). Parallelism lives *inside* subsystems with rayon:

- Subsystems run in registration order, each with a rate divisor.
- A parallel pass computes per-chunk results from a read-only world and applies them in sorted `ChunkPos` order. When chunks may write to their neighbours, chunks are processed in the 8 checkerboard phases of `checkerboard_phases` (chunks of one phase are at least 32 voxels apart; reach is limited to 15 voxels).
- Randomness only through `SimContext::rng` / `chunk_rng`, seeded from (world seed, subsystem name, tick, key parts) with `cw_core::rng::derive_seed`.
- Events emitted in tick `t` are delivered in emission order in tick `t + 1`.
- Chunk activity (`ActiveSet`) is woken by a log of changed chunks kept by `VoxelWorld` (`take_edited_chunks`) and sleeps when every subsystem settled it.
- Edits go through `VoxelWorld`, so renderer dirty tracking and save tracking keep working. The simulation only iterates loaded chunks. An edit into an unloaded chunk of a streamed world is *blocked* (`set` returns `false`), never deferred silently: the subsystem keeps the voxel or particle and retries.

## Reasons

- No synchronisation between sim and renderer: edits and uploads see one consistent world, and picking, digging and the sim never race. This is the simplest correct thing for the first subsystems.
- A tick budget of 40 ms (PLAN section 7) at 20 Hz leaves the frame loop room when most chunks sleep, which is the main performance lever anyway.
- Determinism is much easier to establish and test on one thread with ordered application.

## Later option

When a tick no longer fits next to a frame (large active zones, hydrology, atmosphere), move `Sim` to a dedicated thread that owns the authoritative world and publishes dirty chunks to the render thread through double-buffered snapshots (PLAN section 5). The `Subsystem`/`SimContext` API is already independent of who calls `tick`: input edits would become a command queue drained at the start of a tick, and `ChunkDelta`s the output. The determinism contract above does not change.

## Consequences

- A slow subsystem stalls the frame. The app caps ticks per frame and the debug UI shows per-subsystem times so regressions are visible.
- Fast-forward (4x, 16x) executes more ticks per frame on the main thread, bounded by a wall-clock budget.
