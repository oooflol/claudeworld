# cw_sim_hydro

Surface hydrology (PLAN section 5, subsystem 3; ADR 0003): GPU shallow water on a scrolling window of 0.4 m cells, rain, infiltration, soil moisture, river inflow, and the exact hand-over of water to and from voxels.

**Public API**
- `Hydro::new(device, queue, HydroConfig, seed) -> (Hydro, HydroHandle)`: a `cw_sim::Subsystem` (name `hydro`, rate 1; register it after granular). `set_inflow_source(Arc<dyn InflowSource>)`, `load_store(&[StoreEntry])`.
- `HydroHandle` (thread safe): `set_focus(x_m, z_m)` every frame, `trigger_storm(peak_mm_h, duration_s)`, `set_rain_override_mm_h`, `set_minimap_mode(0 depth | 1 speed | 2 moisture | 3 ground)`, `minimap()`, `stats() -> HydroStats`, `ledger()`, `gpu_timing()`, `cpu_timing()`, `grid_view() -> Option<GridView>`, `snapshot()` (blocking copy), `flush_and_stop()` + `flushed()` (write the window back into voxels, call before saving), `store()` (water held outside the voxels, goes into the save).
- `GridView { buffers: GridBuffers, origin_cell, origin_slot, cells, cell_size_m }` for renderers and for erosion (tasks B, C). `GridBuffers` (storage buffers, one entry per slot, slot of local cell (x, z) = `((z + origin_slot.1) % cells) * cells + (x + origin_slot.0) % cells`): `ground_depth: array<vec2<i32>>` (ground um, water depth um = HU), `flux: array<vec4<i32>>` (qx, qz as f32 bits in m^2/s, positive to +x / +z, east and south face of the cell; then the HU moved across them in the last substep), `soil_water: array<u32>` (HU), `soil_params: array<vec4<u32>>` (capacity HU, K_s bits um/s, K_b bits um/s, flags; bit 0 blocked).
- `columns` (scan of voxel columns, `pour_cell`, `MaterialTables`), `inflow` (`InflowSource`, `RiverCrossing`, SCS unit hydrograph), `weather` (storm schedule), `units`, `config`, `gpu` (`HydroGpu` without a voxel world, used by the numerical tests).

**Units**: ground in um, water volume in HU (1 um of depth over one cell = 1.6e-7 m^3), voxel exchange in W = 1/255 HU (a voxel of fill f = 6250 f W). Liquid voxels with `aux == 0` count as full.

**Behaviour**
- Pipe model with discharge per unit width on the cell faces, momentum-conserving upwind advection and Manning friction, three passes per substep (proposals, limit to what the sender holds, apply). Every volume is computed once and applied to both neighbours, so conservation is exact; no atomics. Dam break matches Ritter (depth rms 0.7 % of h0), a lake at rest stays exactly still.
- Substeps from the CFL condition on the fastest wave + flow of the previous tick (cap 4, logged warning). Depth in the pressure term is capped at 3 m (deep lakes would otherwise force tiny steps; waves in deep water are slower than real ones).
- Tiles of 16 x 16 cells run only when they or a neighbour hold moving water (surface differences above 10 um, momentum, flux); sleeping tiles are cleared so neighbours see no stale outflow.
- Rain (deterministic storm schedule from the seed, or the debug trigger), evaporation, infiltration limited by K_s and the free soil capacity, drainage to the groundwater sink with K_b and a water table gradient of 0.02. Fractional rates are rounded with a deterministic hash dither (unbiased, exact in the ledger).
- Window: scrolls in whole chunk widths with hysteresis; entering columns are scanned (ground, soil, sky-exposed liquid), their liquid voxels removed and added to the cells; leaving cells are gathered on the GPU and demoted one tick later (full voxels plus a partial top voxel per column; sub-voxel remainders and water over unloaded chunks stay in the store). Unloaded columns are walls. Open (transmissive) border; plan rivers enter at the border (`InflowSource`).
- Ledger (`Ledger`, `HydroStats::ledger_ok`): `surface + soil` changes only by rain, inflow, evaporation, drainage, border outflow and the exchange with voxels; checked exactly every tick (violations listed in `invariants()`).

**Limits**: results are bit-exact per GPU only; a crash loses the grid water of chunks that were already modified before promotion; soil moisture is not carried across scrolls (new cells start at half capacity); water against unloaded columns dams up.

**Depends on:** `cw_core`, `cw_data`, `cw_sim`, `cw_voxel`, `wgpu`, `bytemuck`, `rayon`, `rustc-hash`, `serde`, `thiserror`, `tracing` (dev: `cw_gpu`, `cw_worldgen`).

**Tests**: `tests/shallow_water.rs` (Ritter, lake at rest, ledger with rain / infiltration / border, determinism, ignored benchmark `bench_window_cost`), `tests/world.rs` (round trip, cave water untouched, trench drains a pond, scrolling returns all water, 10 000 tick ledger, determinism).
