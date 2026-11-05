# cw_sim_fluid3d

Voxel water (PLAN section 5, subsystem 4; ADR 0003): a cellular automaton on liquid voxels with fill levels, and the exchange with the hydro grid at cave mouths.

**Public API**
- `Fluid3d::new(Fluid3dConfig) -> (Fluid3d, Fluid3dHandle)`: a `cw_sim::Subsystem` (name `fluid3d`, rate 1). `with_port(CouplingPort)` connects a hydro grid (give the same port to `cw_sim_hydro::Hydro::set_coupling`). **Register it before the hydro.**
- `Fluid3dHandle`: `stats() -> Fluid3dStats`, `flush()` / `flushed()` / `flush_lost_w()` (hand the interface water back to the grid, run one tick, then flush the hydro), `water_in_transit_w()` (accounting), `tick_timing_ms()`.
- `Fluid3dConfig { sweeps_per_tick (2), check_conservation }`.
- `Interface`, `Face`, `Account`, `DISCHARGE_COEFFICIENT`, `Props`, `GroundCache`: the parts, public for tools and tests.

**Automaton** (`ca`)
- Liquid voxels carry their fill (1..=255, `aux` 0 = full) in `aux`. Per awake chunk that holds liquid, `sweeps_per_tick` in-place sweeps run on a padded 34^3 copy of the chunk: **fall** (gas below: all of it; the same liquid below: as much as fits; a lighter liquid below: the voxels swap, density from the registry), then **spread** (share with the horizontal neighbours that are gas or hold at least two fill steps less, ending with equal fill). Moves transfer fill between two cells, so fill is conserved exactly (`check_conservation` verifies it per chunk).
- Chunks of one checkerboard phase never touch, run in parallel and are applied serially in chunk order: the result does not depend on the thread count. Changed bricks are written back as bricks, the halo cells as single voxels. A chunk sleeps when nothing moved in it.
- Not modelled: hydrostatic pressure (water never rises above its source level: U-tubes and communicating vessels stay at different levels), viscosity (a flat film relaxes slowly: a resting surface can keep a slope of one fill step per voxel), liquids of different density mixing.

**Domains and the interface** (`interface`, `ground`)
- With a port, only chunk columns inside the hydro window run, and everything above the first solid or granular voxel of a column (the sky-exposed part, which the hydro grid owns) is a wall. Voxel water that becomes sky-exposed (a roof dug away) is promoted by the hydro's own rescan. Without a port every liquid voxel runs.
- A **face** joins a cave voxel (open, below the ground of its column) with the neighbouring sky column. The faces of every chunk column that has an awake chunk are recomputed each tick (ground maps are cached per chunk column and invalidated by foreign edits only). Each face moves its voxel towards the level of the grid cell: target fill from the cell's surface (mean ground + depth), at most the orifice discharge `Cd 0.6 * 0.1 m * min(0.1 m, dh) * sqrt(2 g dh)` per tick, at least one fill step.
- Water is counted in W = 1/255 HU. Every cell has an account (a pool): outflow moves fill into the pool at once and the pool is given to the grid as whole HU (a positive `Exchange`); inflow takes HU from the grid with a negative `Exchange` (the hydro takes what the cell holds and answers), the pool becomes fill steps. Latency is one tick in each direction, accounting is exact (voxels + pools + requests in flight + grid = constant).
- Caves from an earlier session are found when one of their chunks is edited or woken (the faces are not saved).

**Depends on:** `cw_core`, `cw_data`, `cw_sim`, `cw_sim_hydro` (the `CouplingPort` types and units), `cw_voxel`, `rayon`, `rustc-hash`, `thiserror`, `tracing` (dev: `cw_gpu`, `cw_sim_granular`, `cw_sim_structural`, `cw_worldgen`).

**Tests**: `tests/ca.rs` (basin levels out with exact fill, settled pond sleeps, drop falls, chunk borders, identical hashes for 1, 3, 8 threads), unit test of the density layering, `tests/coupling.rs` (needs a GPU: cave fills when a pond floods and drains when it is let out, exact accounting every few ticks, roof dug away promotes the cave water), `tests/debris.rs` (sand poured into a pond: water and sand conserved).
