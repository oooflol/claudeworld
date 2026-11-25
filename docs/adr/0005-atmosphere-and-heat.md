# ADR 0005: Atmosphere and heat

Status: accepted (2026-11-25, M5 task A; heat and fire follow in tasks B and C)

## Context

PLAN section 5 gives the air three jobs: gas mixtures and pressure in cells, sealed rooms without a room concept, and convection from heat. M5 adds fire and smoke on top. The window must scroll with the camera, conserve every species and the energy exactly (PLAN pillar 2), be deterministic (ADR 0002) and cost almost nothing where the air is calm.

## Decision

### One window, integer state

A toroidal **window of 160 x 120 x 160 cells of 0.8 m** (128 x 96 x 128 m, configurable in multiples of 8) centred on the camera, in GPU buffers on the shared device like the hydro window (ADR 0003). One cell is one brick. It scrolls in whole tiles (8 cells = 6.4 m) with a 16 cell hysteresis, on all three axes (the world is 512 m tall).

Per cell (44 bytes): the amount of each of up to 8 gas species in **umol** (`u32`), the internal energy of the gas in **mJ** (`u32`), and two static words from the voxels: the gas volume (voxels with a gas phase, 1 dm3 each, 0 to 512) and the open area of all six faces (voxel pairs gas-gas across the face, 0.01 m2 each). Ranges: a full cell at 1 atm and 288 K holds 2.2e7 umol and 1.3e5 J (1.3e8 mJ); the energy of a cell is `P V / (gamma - 1)`, so the `u32` energy binds at about 33 atm and the amounts at about 190 atm. 0 to 3000 K at 10 atm fits. A flux that would pass the range is cut (counted and logged), never wrapped. Pressure `P = n R T / V` over the species with a partial pressure (soot is an aerosol: no pressure, `cv = cp`), `T = U / sum(n cv)` with constant `cp` per species from `gases.ron` (error below 3 % up to 500 K for the diatomics; larger in a fire, noted for task C).

Unloaded chunks count as solid; edited chunks are rescanned: the atmosphere wakes only the chunk of a material edit and works on the chunks woken for it (`SimContext::pending_chunks`), because every awake chunk is handed to every subsystem and waking neighbours made the others scan more. The face areas of a chunk read its +x, +y, +z neighbours; a fingerprint of the chunk and those three (versions and the streaming epoch) tells whether a scan is needed, and scans run in round-robin order with a small deterministic budget per tick. Gas volume that appears in a cell that was solid starts with ambient air (counted as imported); changing the volume of a live cell with an open face keeps its density (water rising in it, a dug voxel: the displaced or missing gas goes to or comes from the surroundings, counted as export / import, found necessary because voxel water edits otherwise stirred half of the window), a cell without open faces keeps its moles (a sealed room changes its pressure); a cell filled completely with solid hands its gas to the reservoir (exported).

### Ambient reservoir

Outside the window: the standard atmosphere (ISA barometric formula with the mean molar mass of `air.ron`, 288 K at sea level, 6.5 K/km), hydrostatic. Each of the six border faces of the window is an orifice to a virtual cell of that atmosphere at the altitude of the face, so cells at the border and the open top exchange with it; no wind (M7). Everything that crosses is counted (`exported` / `imported` per species and energy).

### Flow: orifice law with the hydrostatic correction

Per face between cells `a` and `b`: `dP* = (P_a - P_b) - rho_face g dz` (`dz = 0.8 m` on vertical faces, 0 on horizontal ones), a dead band of 0.1 Pa plus the pressure of one amount unit in each cell (the resolution of the state), and the volume `dV = C_d A dt sqrt(2 |dP*| / rho_sender)` leaves the sender, capped so that a face relieves at most the whole pressure difference of the pair (the equalisation limiter) and takes at most 40 % of the sender's gas per phase. Species leave in proportion to the sender (`floor(n_i phi)`), energy as **enthalpy** (`cp T` per mole moved, which makes a draining cell cool). With the hydrostatic term an isothermal or standard atmosphere is exactly at rest (tested bit for bit), a warm cell has a smaller `rho g dz` and rises, and a closed region exchanges nothing.

Diffusion per face: Fick on the mole fractions and conduction on the deviation of the temperature from the ambient profile (so the standard lapse rate is not mixed away), with the molecular diffusivity of `gases.ron` plus an eddy diffusivity of 0.01 m2/s (Awbi 2003) and the thermal diffusivity of air; rounded to whole units, so equal air moves nothing and tiles can sleep.

### Time stepping: pair phases

One substep is six phases (x even, x odd, y even, y odd, z even, z odd; the order alternates between substeps). In a phase each thread owns one pair of neighbouring cells, computes the flux through their face from their current state and updates **both in place**: pairs never overlap, nothing is atomic except counters, conservation is exact by construction (the same integer is subtracted and added), and the result does not depend on the order of threads or tiles. The pair of the last and the first cell of an axis is the window border: both exchange with the reservoir in the same thread. This is a Gauss-Seidel sweep instead of two buffers and a flux array (state 44 B per cell, no flux buffers).

Substeps come from the largest fraction of a sender's gas that any face wanted (target 0.25, cap 8, logged when capped).

**Pressure relaxation is a rate, not a per-phase constant.** The explicit pressure coupling is stiff (sound crosses a cell 20 times per tick), so a face may relieve only part of its pressure difference per phase (the equalisation limiter), and for a circulation such as a plume that relaxation, not the orifice law, sets the speed. Taken as a constant per phase the speed was proportional to the number of phases per second (0.8 to 15 m/s for 1 to 8 substeps), a numerical knob. Now the share a face may relieve per phase is `min(1.5, R / substeps)` with `R = 8` per tick (`config::EQUALISATION_FRACTION`): the relaxation rate per second is fixed, the phases only discretise it, and the speed converges as the substeps grow (continuum limit about 2.7 m/s for the 100 K, 1.6 m block of the test against the estimate 3.3 m/s). The 1.5 is a Gauss-Seidel over-relaxation (2 is unstable) that lets a single substep reach the converged speed; tested at 1, 2, 4 and 8 substeps within 25 % of each other and inside the factor 2 band (`tests/convection.rs`). Rest, sealed box, two rooms and the ledger are unchanged (exact). A real pressure solve is still the way to faster plumes than the relaxation rate allows.

### Activity

Tiles of 8 x 8 x 8 cells. A tile runs while it or one of its six neighbours changed in the last 3 substeps (a flux or an upload from the CPU changed it); the running tiles are listed on the GPU and dispatched indirectly, so calm air costs a few tiny dispatches. Sums for the ledger are kept per tile and recomputed only for tiles that changed.

### Persistence and ledger

Cells that leave the window, and the non-ambient cells of the window at a checkpoint or flush, are kept in a sparse store (`atmos_state.bin`, magic `ATM1`) when they differ from ambient air by more than 2e-4 of their moles or energy; cells at ambient are regenerated when they enter. Cells entering take their stored state, so a sealed cave keeps its air while you are away (tested).

The ledger is checked every 10 ticks, per species and energy, to the last unit: `window + store + exported - imported = 0`. Sources (fire, machines) enter as signed integer terms applied once (`AtmosHandle::add_source`); a removal takes at most what the cell holds and the difference is not invented.

## Consequences

- Heat in solids, phase changes and the radiation of hot sources (task B) add matter energy per cell next to the gas energy and use the same face geometry and tiles.
- Fire (task C) writes source terms and reads the cell state through the readback with the usual one tick latency.
- Wind and weather (M7) replace the still reservoir at the border; the border exchange is the only place that needs it.
- Open: a pressure solve if plumes need to be faster than the relaxation allows; sub-cell detail of partly filled cells (hydrostatic offset of up to 4 Pa in cells that are half rock); a vertical window that does not cover the whole world.
