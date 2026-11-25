# cw_sim_atmos

Atmosphere (PLAN section 5, subsystem 5; ADR 0005): gas mixtures, pressure and buoyant convection on a scrolling GPU window of 0.8 m cells (one brick each), default 160 x 120 x 160 cells = 128 x 96 x 128 m.

**Public API**
- `Atmos::new(device, queue, AtmosConfig, &GasRegistry, &MaterialRegistry) -> (Atmos, AtmosHandle)`: a `cw_sim::Subsystem` (name `atmos`, rate 1; register it after the others, it only reads voxels). `load_state(bytes)` restores the air held outside the window.
- `AtmosHandle` (thread safe): `set_focus(x_m, y_m, z_m)` every frame, `set_minimap(MinimapSetting)` / `minimap()` (O2 fraction, temperature or pressure slice), `stats() -> AtmosStats`, `ledger() -> AtmosLedger`, `gpu_timing()`, `cpu_timing()`, `add_source(cell, delta_umol, energy_mj)` (signed source term applied once; the interface of fire and machines), `request_checkpoint()` / `take_checkpoint()` (serialised `persist::AtmosState`, the app writes it as `atmos_state.bin`), `flush_and_stop()` + `flushed()`, `snapshot()` (blocking copy for tests).
- `AtmosGpu` (`gpu`): the grid without a voxel world, used by the numerical tests (`CellRecord`, `StepInput`, `snapshot`, `scan_non_ambient`).
- `scan` (`scan_chunk`, `GasMaterials`): gas volume and open face areas of the cells of a chunk from the voxels (a material is gas by its phase; no material is named). `gas` (`GasTables`, `Ambient`): per species constants and the standard atmosphere. `config`, `units`, `persist`.

**Units** (ADR 0005): amounts in umol (`u32` per species, 8 slots), gas energy in mJ (`u32`), pressure from `n R T / V`. A full cell holds 2.2e7 umol and 1.3e8 mJ at 1 atm; 0-3000 K at 10 atm fits; fluxes that would pass the range are cut and counted, never wrapped.

**Behaviour**
- Orifice flow through each open face driven by the pressure difference without its hydrostatic part, with a dead band and an equalisation limiter; species move in proportion, energy as enthalpy. Isothermal and standard atmospheres are exactly at rest; sealed regions exchange nothing; warm gas rises.
- Diffusion of species (Fick, molecular plus 0.01 m2/s eddy) and of the deviation of the temperature from the ambient profile.
- Six pair phases per substep update both cells of a pair in place (Gauss-Seidel), so conservation is exact and results do not depend on thread order. Substeps from the CFL fraction (cap 8, logged).
- Tiles of 8^3 cells sleep when they and their neighbours were quiet for 3 substeps; running tiles are listed on the GPU and dispatched indirectly.
- Pressure relaxation is a rate per tick split among the substeps, so the convection speed does not depend on the substep count (ADR 0005). A cell with an open face keeps its density when its gas volume changes.
- Window: scrolls in whole tiles with hysteresis on all axes; cells that leave go to a sparse store when they differ from ambient (else back to the reservoir); cells that enter take their stored state or ambient air. Edited chunks are rescanned (wake policy: material edits wake their own chunk only; the work is `SimContext::pending_chunks`).
- Ledger per species and energy: `window + store + exported - imported = 0` every 10 ticks (`AtmosStats::ledger_ok`, `invariants()`).

**Depends on:** `cw_core`, `cw_data`, `cw_sim`, `cw_voxel`, `wgpu`, `bytemuck`, `rayon`, `rustc-hash`, `thiserror`, `tracing` (dev: `cw_gpu`).

**Tests** (GPU tests skip without a GPU): `tests/core.rs` (hydrostatic column exactly at rest, isothermal and standard; sealed box keeps every mole for 10 000 ticks; two rooms end at the analytic pressure), `tests/convection.rs` (plume speed within 2x of `sqrt(2 g h dT / T)`), `tests/ledger.rs` (exact ledger with border exchange and source terms, determinism, removal and solids), `tests/world.rs` (statics from voxels, scroll round trip restores a sealed cave's air, checkpoint, digging an entrance, determinism).
