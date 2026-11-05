# cw_sim_granular

Granular matter (PLAN section 5, subsystem 1): sand, gravel, soils and snow settle at their angle of repose, unsupported matter falls as grains, and cohesive soil faces that exceed their critical height fail as a wedge. Reads only material properties (phase, density, the `granular` block); never matches on a material.

**Public API**
- `Granular` (`cw_sim::Subsystem`, rate divisor 1): `new()`, `handle()` (take before boxing), `stats()`, `grain_count()`, `grain_counts()`, `poured_counts()`.
- `GranularHandle` (cheap, thread-safe): `stats() -> GranularStats` (grains, moved / released / landed voxels, wedge failures, chunks scanned and busy, phase times), `grains() -> Arc<Vec<GrainView>>` (position, velocity, material of every grain at the end of the last tick; the first call enables publishing).
- Pouring is driven by `cw_sim::SimEvent::PourStream { x_mm, y_mm, z_mm, material, rate_g_s, duration_ticks }` (player tool, scripts): grains are released at the mass flow, jittered inside one voxel and at a random moment of the tick.
- `props` (material classes, `Culmann` and Rankine critical heights), `rules` (slope test, slide target, wedge), `grain` (`step_grain`), `scan` (`scan_chunk`): public so tests and tools can use the pure parts.

**Model** (details and sources in the crate docs)
- **Settling.** An exposed voxel slides when, for some run `k <= 10` voxels in one of 8 directions, the surface falls by more than `ceil(k * run * tan(phi))` voxels. Discrete error below one voxel over the reach: measured pile angles are 33.8 deg (data 34, sand) and 36.5 deg (data 38, gravel). An unstable voxel moves one voxel with probability `sqrt(g h) dt / d` = 0.7 per tick (`h` = 2 voxels, thin-layer granular front speed), so a 4 m sand column collapses in about 8 s.
- **Grains.** Unsupported voxels (gas below, or a column of such voxels) become particles: gravity, 40 m/s cap, swept per cell (no tunnelling), Coulomb friction `tan(phi) g` when sliding on a floor. They land as exactly the same voxel, rolling down the surface by the repose rule (<= 3 voxels per tick). A grain above a lighter liquid swaps with it.
- **Cohesion.** Intact cohesive soil (cohesion > 0 and not remolded) holds steep faces up to the Culmann critical height `H_c = 4c/gamma sin(beta) cos(phi) / (1 - cos(beta - phi))` (Rankine `4c/gamma tan(45 + phi/2)` for a vertical cut). The soil of a layered face is replaced by its depth average (a thin weak topsoil does not govern a loam face). Above it the Culmann wedge (failure plane at `(beta + phi) / 2` through the toe) detaches and its grains start with the speed of a block sliding on the plane against friction. Voxels moved by the simulation are *remolded* (`Voxel::state` bit 0), have no cohesion and rest at the angle of repose.
- **Parallelism.** Per-chunk scans and per-grain steps run in parallel from the read-only world; all writes are serial in sorted chunk / grain order. The state hash is identical for 1, 3 and 8 threads.

**Limits.** Displaced gas is not tracked. Cohesion does not hold overhangs (a voxel over nothing falls). A vertical face is measured between column centres (87 degrees for 2 m), which raises the critical height by about 10 %. Grains over a chunk that is unloaded stay put. Edits into unloaded chunks are blocked by the world and the grain or voxel is retried.

**Water (M4 task D).** Grains and sliding voxels only ever enter gas cells (a grain stops on liquid, rests in the first free cell above it and sinks by swapping places with the liquid voxel below), so they never overwrite water: poured sand and the water of a pond are both conserved with the voxel water running (`cw_sim_fluid3d/tests/debris.rs`). Debris re-voxelised by the structural subsystem is the part that used to delete water (fixed there).

**Depends on:** `cw_core`, `cw_data`, `cw_sim`, `cw_voxel`, `rayon`.

**Tests:** pile angle of sand and gravel against the data, cohesion cut (loam, silt, topsoil) below and above `H_c`, per-tick conservation of voxels plus grains for pour, fall and slide, collapse takes seconds, determinism across 1, 3 and 8 threads, grain physics (free fall, no tunnelling, friction stop), Culmann/Rankine consistency.
