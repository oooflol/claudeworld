# ADR 0004: The simulation runs on its own thread

Status: accepted (2026-11-25, M5 prerequisite P1). Supersedes the "M3 runs the tick on the main thread" part of ADR 0002; everything else in ADR 0002 (tick model, ordered application, event delivery, determinism contract) stands.

## Context

ADR 0002 ran `Sim::tick` on the main thread, inside the frame, until the frame had spent 40 ms in the simulation. With hydrology, voxel water and erosion a tick costs 20-45 ms, so the render frame and the simulation take turns: the main thread spends the time it does not tick on upload, egui, present and GPU waits, and the achieved simulation speed is `share of wall time spent ticking * 50 ms / tick time`. Long storm runs were slow (see `docs/milestones/M5-perf.md`).

## Decision

**A dedicated thread (`sim`) owns the ticking; the main thread leases the world once per frame.**

- `SimHost` (`cw_app::sim_host`) moves the `Sim`, the `VoxelWorld`, an `Arc<MaterialRegistry>` and the real-time controls into one `State` behind one `Mutex`, plus a `Condvar`, and spawns the thread. The thread loops: wait until it owes ticks (or a step was requested while paused), is not failed, and the main thread is not waiting; run one tick; publish counters; repeat. It never holds the lock while it waits.
- `SimHost::lease()` returns a `Lease`: it sets `main_waiting`, then takes the lock (so it waits for at most the tick in flight). The flag makes the sim thread yield at the next tick boundary instead of relying on mutex fairness. The lease gives `&mut VoxelWorld`, the event queue (`emit`), the real-time accounting (`advance`) and the debug panel. Dropping it clears the flag and notifies the thread. **No tick runs during a lease**, so the world the main thread sees is always between ticks.
- The frame takes one lease for everything that touches the world (input edits and events, streaming, hydro frame, scripted demos, picking, renderer `sync_world*`, world stats, the egui build), then drops it and encodes, submits and presents while the simulation ticks.
- **Real-time accounting** stays on the main thread, inside the lease: `advance(dt)` adds `dt * speed` to the accumulator and moves whole ticks into the *owed* counter, capped at `MAX_TICKS_PER_FRAME_PER_SPEED * speed` (a backlog beyond the cap is dropped, as before). The 40 ms per-frame budget is gone. The achieved speed is measured from tick indices over wall time.
- **Determinism**: unchanged. Events emitted during a lease queue into the `Sim` and are delivered at the next tick, as before. Which tick a frame-triggered scripted event lands on may differ between runs (it already did with the 40 ms budget). `cw_headless` calls `Sim` directly and is unaffected.
- `cw_sim::Subsystem` requires `Send`. GPU work from the sim thread uses the shared `wgpu::Device`/`Queue`; the hydro readback `poll(wait)` now blocks the sim thread, not the frame.
- **Lifecycle and errors**: a panic inside a tick is caught on the sim thread, stored, and the thread stops ticking; the next `lease()` (and `stop()`) returns an error, so the app exits cleanly with that error instead of hanging. A world after a panic may be half-ticked, so it is not saved (the autosaves stay). On a normal exit the app stops and joins the thread, then runs the two hand-back ticks synchronously under a lease (`Lease::run_ticks`) and saves.

## Consequences

- Frame and tick overlap; the main thread loses only the wait for the tick in flight when a frame starts (`lease_wait_ms` in the debug panel and the perf logs). If a tick is longer than the frame interval, every frame waits for the rest of it: the frame rate is then bounded by the tick time, as long as the world is needed once per frame.
- Anything that needs the world must be done under the lease. Things shown from the simulation without it (structural view, granular handle) use their existing thread-safe handles.
- The two large serial costs inside a tick (applies, the hydro readback) stay serial; this ADR changes who waits for them, not their length.
