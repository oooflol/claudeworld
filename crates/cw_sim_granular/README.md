# cw_sim_granular

Granular matter (PLAN section 5, subsystem 1): sand, gravel, soils and snow settle at their angle of repose, unsupported matter falls as grains, and cohesive soil faces that exceed their critical height fail as a wedge. Reads only material properties (phase, density, the `granular` block); never matches on a material.

**Public API**
- `Granular` (`cw_sim::Subsystem`, rate divisor 1): `new()`, `handle()` (take before boxing), `stats()`, `grain_count()`, `grain_counts()`, `poured_counts()`.
- `GranularHandle` (cheap, thread-safe): `stats() -> GranularStats` (grains, moved / released / landed voxels, wedge failures, chunks scanned and busy, phase times), `grains() -> Arc<Vec<GrainView>>` (position, velocity, material of every grain at the end of the last tick; the first call enables publishing).
- Pouring is driven by `cw_sim::SimEvent::PourStream { x_mm, y_mm, z_mm, material, rate_g_s, duration_ticks }` (player tool, scripts): grains are released at the mass flow, jittered inside one voxel and at a random moment of the tick.
- `props` (material classes, `Culmann` and Rankine critical heights), `rules` (slope test, slide target, wedge), `grain` (`step_grain`), `scan` (`scan_chunk`, `scan_chunk_memo`): public so tests and tools can use the pure parts.

**Model** (details and sources in the crate docs)
- **Settling.** An exposed voxel slides when, for some run `k <= 10` voxels in one of 8 directions, the surface falls by more than `ceil(k * run * tan(phi))` voxels. Discrete error below one voxel over the reach: measured pile angles are 33.8 deg (data 34, sand) and 36.5 deg (data 38, gravel). An unstable voxel moves one voxel with probability `sqrt(g h) dt / d` = 0.7 per tick (`h` = 2 voxels, thin-layer granular front speed), so a 4 m sand column collapses in about 8 s.
- **Grains.** Unsupported voxels (gas below, or a column of such voxels) become particles: gravity, 40 m/s cap, swept per cell (no tunnelling), Coulomb friction `tan(phi) g` when sliding on a floor. They land as exactly the same voxel, rolling down the surface by the repose rule (<= 3 voxels per tick). A grain above a lighter liquid swaps with it.
- **Cohesion.** Intact cohesive soil (cohesion > 0 and not remolded) holds steep faces up to the Culmann critical height `H_c = 4c/gamma sin(beta) cos(phi) / (1 - cos(beta - phi))` (Rankine `4c/gamma tan(45 + phi/2)` for a vertical cut). The soil of a layered face is replaced by its depth average (a thin weak topsoil does not govern a loam face). Above it the Culmann wedge (failure plane at `(beta + phi) / 2` through the toe) detaches and its grains start with the speed of a block sliding on the plane against friction. Voxels moved by the simulation are *remolded* (`Voxel::state` bit 0), have no cohesion and rest at the angle of repose.
- **Parallelism.** Per-chunk scans and per-grain steps run in parallel from the read-only world; all writes are serial in sorted chunk / grain order. The state hash is identical for 1, 3 and 8 threads.

**Limits.** Displaced gas is not tracked. Cohesion does not hold overhangs (a voxel over nothing falls). A vertical face is measured between column centres (87 degrees for 2 m), which raises the critical height by about 10 %. Grains over a chunk that is unloaded stay put. Edits into unloaded chunks are blocked by the world and the grain or voxel is retried.

**Water (M4 task D).** Grains and sliding voxels only ever enter gas cells (a grain stops on liquid, rests in the first free cell above it and sinks by swapping places with the liquid voxel below), so they never overwrite water: poured sand and the water of a pond are both conserved with the voxel water running (`cw_sim_fluid3d/tests/debris.rs`). Debris re-voxelised by the structural subsystem is the part that used to delete water (fixed there).

**Depends on:** `cw_core`, `cw_data`, `cw_sim`, `cw_voxel`, `rayon`.

**Tests:** pile angle of sand and gravel against the data, cohesion cut (loam, silt, topsoil) below and above `H_c`, per-tick conservation of voxels plus grains for pour, fall and slide, collapse takes seconds, determinism across 1, 3 and 8 threads, grain physics (free fall, no tunnelling, friction stop), Culmann/Rankine consistency.

## M4 task C: wet slopes

With a moisture field (`GranularHandle::set_soil_moisture`, normally the hydro window's) cohesion follows the saturation `s`: linear from the dry value to the damp value `cohesion_wet_pa` at field capacity (`s = 0.5`), then down to `cohesion_saturated_pa` at `s = 1`; the unit weight includes the water of the pores (`gamma_dry + s n gamma_w`). Soil wetter than field capacity is tested for a **shallow slip** (`rules::find_slip`): the infinite-slope factor of safety with pore pressure

`FS = [c + (gamma - m gamma_w) z cos^2(beta) tan(phi)] / (gamma z sin(beta) cos(beta))`

on the layer under an exposed voxel (at most 1 m, depth averages as for wedges), the slope from central differences over 4 voxels and `m = (s - 0.5) / 0.5` (the part of the layer under the water table; zero up to field capacity, so damp soil has suction instead of pore pressure). If `FS < 1` the layer detaches along the steepest axis direction with the speed it gains over 1 m against the friction the pore pressure leaves. Chunks whose moisture changes a lot are woken by the hydro. Without a field every soil is dry and nothing changes.

## M4 task F: soaked strength and drawdown

- Cohesion and unit weight follow the true saturation (soil at field capacity or drier still counts as dry, see above) whether or not water stands over it; a **submerged** slope (surface water over the voxel) has no pore-pressure slip test (hydrostatic: buoyancy acts on the driving and the resisting weight alike), only the friction rules and the face test.
- `rules::find_wedge` takes the water surface over a column. When water stands over the toe column at elevation `W`, the layers of the crest column whose centre lies below `W` use the saturated cohesion and the **buoyant unit weight** `gamma - gamma_w` (`VoxelStrength::{submerged_cohesion_pa, buoyant_unit_weight_n_m3}`), the others their own moisture strength; the depth averages feed the Culmann critical height as before. Formula: `H_c = 4 c_avg / gamma_avg * sin(beta) cos(phi) / (1 - cos(beta - phi))` with `c_avg = (sum_dry c_i + sum_wet c'_sat) / n`, `gamma_avg = (sum_dry gamma_i + sum_wet (gamma_sat - gamma_w)) / n` over the `n` layers of the face. The water thrust on the face and the pore pressure on the failure plane below `W` are hydrostatic, so their resultant on the submerged part of the wedge is the buoyancy `gamma_w V` (Archimedes) and nothing else: the buoyant weight contains both, a separate thrust term would count it twice. Pore pressure on the plane above `W` is not modelled except through the lower cohesion of soaked soil. When the water drops, `W` falls, the same layers go back to their own (soaked) strength and full weight, and the face can fail: the rapid drawdown case needs no special rule (`tests/banks.rs`: a 1 m loam face stands dry, fails saturated, stands with 0.8 m of water in front and fails after the water has gone; thread-count independent).

## M5 task P2: scan cost

`rules::CrestColumn` shares lazily built strength sums between the directions tested at a crest voxel (no allocation). `scan::scan_chunk_memo` skips a chunk whose last scan was stable when nothing it reads has changed: the key is the kind, `Chunk::version` and `VoxelWorld::slot_epoch` of the 3 x 3 x 13 chunks around it plus `SoilMoisture::columns_signature` of the columns within 32 voxels (a field without a signature is never cached). It is a pure memo: results are identical with and without it (`GranularStats::skipped_chunks` counts the skips).

## M7a task D: root cohesion

`GranularHandle::set_root_cohesion` / `Granular::set_root_cohesion` take a `RootCohesion`. The scan adds its cohesion to the intact cohesive soil voxels (dry and submerged) when they lie within the root depth of the surface (depth <= 0: every depth); cohesionless grains and already failed voxels get nothing. `columns_signature` of the field is part of the scan memo key (a field without one is never cached), so the memo stays a pure memo. Settled chunks never rescan by themselves, so a `root_watch` list (checked every 20 ticks) wakes a chunk whose root sum dropped by 10 % or more: a rooted slope that holds comes down once the roots have decayed (`tests/granular.rs`, `roots_hold_a_saturated_slope_until_they_decay`). The public `scan_chunk` and `scan_chunk_memo` take an extra `roots: Option<&dyn RootCohesion>`.
