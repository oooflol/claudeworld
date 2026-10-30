# cw_stream

Keeps the chunks around the camera loaded in a `cw_voxel::VoxelWorld`, from the save (edited chunks) or the generator (everything else), and writes edits back.

**Public API**
- `Streamer::new(StreamConfig, Arc<dyn ChunkSource>, &dyn SurfaceQuery, Arc<WorldSave>)`.
- `Streamer::update(&mut world, camera_m, forward) -> UpdateReport`: call once per frame. Queues chunks that entered the load region, dispatches them to a dedicated rayon pool, inserts finished chunks and unloads distant ones within `insert_budget_ms`, polls the background flush and autosaves when due.
- `Streamer::shutdown(&mut world)`: stores every modified chunk and flushes the save (call on exit). Errors are returned and logged, never swallowed; chunks that failed stay marked modified.
- `Streamer::stats() -> &StreamStats` (loaded mixed/uniform/air, in flight, queued, inserts/unloads per second, memory, last save), `is_idle()`, `desired_chunks(camera_chunk)` (for tests and tools).
- `SurfaceQuery` (world size in chunks, per chunk column min/max surface and water level), implemented for `cw_worldgen::PlanChunkSource`. `StreamConfig` (serde, defaults from the M2 spec).

**Behaviour**
- Desired set, two tiers plus a box. **Surface tier**: every chunk column whose centre is within `horizontal_radius_m` gets the chunks from `min_surface - surface_shell_below_m` (default 4 m) to `max(max_surface, water) + shell_above_surface_m`, a thin shell around the visible surface (deep rock is never seen; unloaded chunks render from the plan). **Near tier**: columns within `near_radius_m` (default 64 m) reach down `shell_below_surface_m` (32 m) below their lowest surface point (editing, later simulation). Plus every chunk within `camera_box_half_m` of the camera so caves and deep digs load. `StreamConfig::tier_chunk_ranges` gives the per-column ranges (used by the tests that check the surface tier against the real generator). Chunks the source reports as air are marked loaded air.
- Sky chunks (entirely above the highest surface or water point of their column) never go to a worker: if the save has no edit there they are marked loaded air on the spot.
- Work is incremental: only columns/boxes that entered or left the regions when the camera crosses a chunk border are scanned. Loads are ordered nearest first, chunks behind the camera count 1.7x farther. The queue's keys go stale when the camera moves; once it moved 4 chunks (or turned ~45 degrees) the queue is re-prioritised 4096 entries per frame (no full rebuilds, entries that are no longer desired are dropped on the way).
- Unloading uses a hysteresis band (`unload_hysteresis_m`). A modified chunk is stored (`WorldSave::store_chunk`) before it is removed; if that fails it is put back and stays modified.
- A chunk that fails to load (corrupt region, ...) is logged as an error, counted in `load_errors`, never replaced by generated terrain, and not retried.
- Autosave: `autosave_interval_s`, modified chunks are stored on the main thread (they are few), the region files are flushed on a worker thread.

**Depends on:** `cw_core`, `cw_voxel`, `cw_persist`, `cw_worldgen` (only for the `SurfaceQuery` impl), `crossbeam-channel`, `rayon`, `rustc-hash`, `serde`, `thiserror`, `tracing`.
