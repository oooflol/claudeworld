# cw_sim

Simulation framework (PLAN section 5, ADR 0002). Subsystem crates implement `Subsystem`; the app registers them on a `Sim` and calls `Sim::tick` at `TICK_RATE_HZ`.

**Public API**
- `Subsystem: Send` (the app ticks on its own thread; ADR 0004) `{ name, tick(&mut SimContext), invariants(world) -> InvariantReport, state_hash() }`.
- `Sim`: `new(world_seed)`, `add_subsystem(Box<dyn Subsystem>, rate_divisor) -> SubsystemId`, `tick(&mut VoxelWorld, &MaterialRegistry)`, `emit(SimEvent)`, `wake_around(ChunkPos)`, `active()`, `stats()` (`SimStats`: tick/overhead ms, active chunks, events, per-subsystem last/avg/max ms), `state_hash(world)`, `check_invariants(world)`, `tick_index()`.
- `SimContext` (per subsystem call): `world: &mut VoxelWorld`, `registry`, `tick`, `dt_s` (tick length times rate divisor), `active_chunks()` (sorted snapshot of loaded awake chunks), `settle(chunk)`, `wake(chunk)`, `events()`, `emit(event)`, `rng(&[u64])`, `chunk_rng(chunk)` (`Pcg32` seeded from world seed, subsystem name, tick and key).
- `Subsystem::wake_policy() -> WakePolicy` (`reach_voxels`, `own_reach_voxels`, `on_value_changes`; default `WakePolicy::ALL`): which edits wake chunks for that subsystem. The scheduler drains `VoxelWorld::take_edit_log` after every subsystem and at tick start and wakes, per subsystem bit, the edited chunk and the neighbours within its reach of the changed voxels; material-unchanged edits wake only subsystems with `on_value_changes`. `SimStats::wake_sources` counts edit-log chunks, material changes, wake targets and direct wakes per source.
- `ActiveSet`: awake chunks with one unsettled bit per subsystem. Edits wake chunks according to the policies above (`SimContext::wake` and `Sim::wake_around` still wake everything for all subsystems); a chunk sleeps when all subsystems settled it; unloaded chunks are dropped.
- `SimEvent` (`VoxelsRemoved`, `VoxelsAdded`, `ClusterDetached`, with a `VoxelBox` region, min inclusive / max exclusive): emitted in tick `t` or by the app between ticks, delivered in order in tick `t + 1`. Tasks add variants as they need them.
- `checkerboard_phases(chunks)` and `CHECKERBOARD_MAX_REACH_VOXELS` (15): the 8 parity phases for parallel passes where chunks write near their borders.

**Rules for subsystems**
- Edit only through the `VoxelWorld` edit APIs. In a streamed world an edit into an unloaded chunk returns `false` and does nothing (blocked, not lost): keep the voxel or particle and retry.
- Parallel code computes from a read-only world and applies results in sorted chunk order; randomness only from `ctx.rng` / `ctx.chunk_rng`; no `HashMap` iteration order may leak into results.
- A subsystem that never calls `settle` keeps its chunks awake forever.

**Depends on:** `cw_core`, `cw_data`, `cw_voxel` (`rayon` in tests).

- `SimEvent` variants: `VoxelsRemoved`, `VoxelsAdded`, `PourStream`, `ClusterDetached`, `DigBody` (a body-local sphere dug out of a moving rigid body; a non-zero `request` asks for a report of the removed voxels), and from Round-5 Stage 3 (ADR 0009) `BodyDetached { body, source_cells }` (a cluster became body `body`), `KeepBody { body }` (keep it as an object, never re-voxelise) and `TakeBody { body, request, max_mass_g }` (remove the whole body if light enough, for an inventory).

**Tests:** same seed and scripted edits give the same state hash for 1, 3 and 8 rayon threads; wake/sleep rules; unloaded chunks; event order and delivery tick; rate divisors; RNG stream independence.

**M3 task C addition:** `Subsystem::summary()` (optional statistics line) and `Sim::summaries()`, printed by `cw_headless`.

**M4 task C addition:** `SoilMoisture` (saturation 0..1 per voxel column, `None` where unknown) and `ConstantMoisture`: the hydro window publishes its soil moisture, granular matter reads it (`GranularHandle::set_soil_moisture`).

**M4 task F addition:** `SoilMoisture::water_surface_at_voxel` (elevation of the standing water over a column in voxel heights, `None` where the column is not submerged: more than 1 cm of water over its ground). Granular matter uses it for the buoyancy and thrust of the water on a bank face.

**Coupling types and units** (moved from `cw_sim_hydro`): `coupling` (`CouplingPort`, `Exchange`, `ExchangeResult`, `CellState`, `WindowInfo`: the mailbox between the hydro grid and the voxel water) and `units` (hydro units, voxel and cell sizes, `W` accounting), so `cw_sim_fluid3d` depends on `cw_sim` only and not on `cw_sim_hydro` (which is a dev-dependency for its tests).

**M6 task C addition (`body`):** `AirPort`, `AirRequest`, `AirOutcome`, `AirView`: the mailbox between the player and the atmosphere. The player says where its head is and posts one request (takes, gives, energy); the atmosphere reads the head cell with its probe mechanism, publishes its state and applies the request exactly in integers in the same tick, then publishes what it did. `CouplingPort` gains the player's lane (`submit_body`, `take_body_results`, `pending_body`, `cell_state`): requests of the body are applied by the hydro after the voxel side's, results come back split by lane.

**M7a task A addition (`climate`, ADR 0007):** `ClimatePort` and its plain-data types (`SourceField`, `BlockFlow`, `ClimateWindow`, `AmbientAir`, `StormRequest`, `BLOCK_CELLS` = 32, `WINDOW_ALIGN_CELLS` = 16): the mailbox between `cw_sim_climate`, the hydro window and the atmosphere. The climate publishes the rain-and-snowmelt and evaporation field per block of 32 x 32 hydro cells and the ambient air; the hydro posts the water that really fell and evaporated per block (HU, from its per-tile GPU counters) and the window it owns; the debug UI requests storms. No crate depends on another through it.

**M7a task D addition (`roots`):** `RootCohesion` (the `SoilMoisture` of roots: `cohesion_pa_at_voxel` extra apparent cohesion in Pa, `root_depth_m_at_voxel` depth of the root zone, default 0 = unspecified and applies at every depth, `columns_signature` for memo keys, `frozen`) and `ConstantRootCohesion(pa, depth_m)`. Plants publish it, granular matter and the hydro erosion read it. `ClimatePort` gains the transpiration loop: `post_transpiration(block, hu)` is the plants' demand (with a hydro attached it is held for the hydro, otherwise booked as `BlockFlow::transpired_hu`), `take_transpiration_demand()` is what the hydro drains each tick; the hydro then posts what it really debited from the soil as `transpired_hu`.

**M7b task A addition (`forage`):** `ForagePort` and its plain-data types (`ForageMap`, `GrazeRequest`, `GrazeResult`, `FORAGE_ELEMENTS`): the mailbox between the plants and the animals. The plants publish the edible living biomass per hydro cell once per period; the animals post `request_graze(cell, max_mg)` and `deposit_organic(cell, [C, N, P, K] ug)` and take the `GrazeResult`s (biomass and exact element micrograms) back. Everything is merged per cell in sorted maps, so posting order never matters. `cw_sim_animals` and `cw_sim_plants` do not depend on each other.

**M8 task A addition (`pollution`):** `PollutionPort` and its plain-data types (`PollutionDeposit { cell, soot_ug }`, `PollutionCell`): the mailbox from industry to the plants. Machines `post` deposits of soot in exact micrograms; the plants `take_deposits` (sorted by cell, merged per cell, saturating) at their next tick. Posting order and threads never change the outcome. Neither side depends on the other.

**R11 stage 3.** `ForagePort::pending_deposits()` lists the deposits still in the mailbox, so that the animals can save what is on its way to the soil.
