# ADR 0005: Atmosphere and heat

Status: accepted (2026-11-25, M5 task A; heat of matter and phase changes in task B; fire follows in task C)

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

## Heat of matter and phase changes (M5 task B)

### State: one enthalpy per cell

The matter of a cell (every voxel that is not gas: rock, soil, ice, liquid water; the cell is one brick) has **one temperature**. Its state is one `u32`, the **enthalpy** `E` in joules (`me` buffer), next to eight static words per cell (`ms`, written by the CPU scan like the gas statics): heat capacity `C` (J/K), enthalpy offset `H0` (J), the temperature `T_up` and latent heat `L_up` of the next phase change, the mean conductivity and emissivity, and the voxel-face contacts of the cell (gas-matter inside it; towards each +face neighbour: matter-matter, gas-matter, matter-gas). A full cell of granite is 1.1e6 J/K and holds 3.1e8 J at 288 K; the `u32` binds at 3.9e9 J, 3900 K for granite, and a flux that would pass it is cut.

```
E = C T + H0,   C = sum(m cp),   H0 = sum(m eps)
T = (E - H0) / C                       below the plateau
T = T_up                               for C T_up + H0 < E < C T_up + H0 + L_up
T = T_up + (E - H0 - C T_up - L_up)/C  above it (the conversion is due)
```

`eps` is the enthalpy offset of a material relative to the root of its melting chain (`ice` is the root, offset 0): for a material that `melts_to` a product at `T_m` with latent heat `L`, `eps_product = eps + L - (cp_product - cp) T_m`, so that the enthalpy of the product at `T_m` exceeds that of the material by exactly `L` (checked against the data; two materials melting into one product must agree). A phase change changes `C` and `H0` but **not `E`**: the latent heat is the energy the matter takes in between `C T_m + H0` and `C T_m + H0 + L` while its temperature stays at `T_m`, and it needs no bookkeeping of its own. The rejected alternative was sensible energy `C T` with the latent heat booked at each conversion: the jump of `C` at constant `T` (water has twice the heat capacity of ice) then creates more energy than the latent heat itself (525 kJ against 306 kJ for one voxel of ice).

The phase transition of a cell is the lowest one among its materials (`melts_to` at the melting point, a liquid with `boils_to` at its boiling point; at most 8 such materials, validated). Rock has a melting point but no product: it does not melt. Voxel `temp_delta` stays unused.

### The heat pass

Every `HEAT_INTERVAL_TICKS` = 20 ticks (1 s) one pass runs over the **tiles that were not quiet**: a tile runs while it or a neighbour changed in the last 3 runs (a heat flux, a gas change by anything including the gas passes, an upload from the CPU). A world at rest costs nothing (tested: rock and air on the ambient profile do not move by one joule and the pass goes to sleep). Six pair phases (the same pairs and ordering as the gas, the window border is adiabatic for matter) then one pass over the cells:

- **Conduction** through the solid contact: `G = n 0.01 m2 k_h / 0.8 m` with `k_h` the harmonic mean of the mean conductivities of the two cells; `Q = G dt` of the difference of the temperatures **from the ambient profile** (so the lapse rate does not conduct), limited to half the equalising amount, rounded to whole joules and moved from one `E` to the other. Rock has `alpha` about 1.4e-6 m2/s, so a cell needs `dx^2 / (6 alpha)` = 8e4 s for an explicit step to be unstable: 1 s is far inside.
- **Convection** between gas and matter: `Q = h A dt (T_m - T_g)` with `h` = 10 W/(m2 K) (`CONVECTIVE_COEFFICIENT_W_M2K`, natural convection at a wall, 2 to 25), `A` the gas-matter contact of the voxel faces, inside the cell and across each face (the gas of one cell against the matter of its neighbour, both ways), same limit and rounding. Joules of matter become 1000 mJ of gas.
- **Radiation** of matter above `RADIATION_THRESHOLD_K` = 500 K: `emissivity sigma A (T^4 - T_n^4) dt` into the face neighbour across the matter-gas contact (to its matter, else to its gas: the sky above the surface is the gas of the cell above it, which exchanges with the reservoir).
- **Phase changes**: a cell whose `E` passed `C T_up + H0 + L_up` is listed (at most 256 per run, the rest at the next).
- **Condensation**: vapour in a gas cell above the saturation pressure (below).

### Phase changes are edits of the voxels

- **Melting** (CPU, one voxel per cell per run): the listed cell is rescanned, the transition identified from its statics, and the topmost voxel of the material with a gas neighbour becomes the product, a liquid voxel filled to `255 rho / rho_product` steps (234 for ice to water: the ice voxel is worth 234 fill steps of water in the water ledger), which the voxel water lets flow. The statics of the cell are uploaded with `KEEP_ENERGY` in the same tick, so the energy is unchanged and the temperature continues from the plateau.
- **Boiling** (CPU): fill steps (1/255 of a dm3) are taken from the voxel, as many as the excess energy pays for (`L_up` is the latent heat of one step, 8.8 kJ for water). The vapour of a step is `rho dV / M` = 217 270 umol of the species named by `boils_to`; the matter loses the step's enthalpy at the boiling point plus its latent heat (14.0 kJ), the gas gains the vapour's `n cv T_b` (2.05 kJ). The difference is the **latent heat held by the vapour**, an account (`AtmosLedger::latent_bound_mj`): gas + matter + that account is conserved. One signed `ADD` record carries it (counted as import / export like every source term); the condensing side gives back what it books.
- **Condensation** (GPU, in the heat pass, so exact): when the partial pressure of the vapour exceeds `p_sat(T)` (Magnus form of Alduchov and Eskridge 1996, constants in the data of the liquid, 0.4 % error from -40 to 50 C) a whole number of fill steps leaves the gas with its share of the gas energy; the heat it releases goes to the matter of the cell, or to the gas where the cell has none. The events are read back with the usual one tick latency; the CPU books them in the ledger and owes the liquid to the world (`water_debt`, settled a few cells per tick into the topmost gas voxel of the cell, from where the voxel water lets it fall). Water is conserved exactly in every form: liquid voxels, ice at 234 steps per voxel, vapour in the window and the debt (tested in a sealed room to the micromole). The granularity is a fill step, 0.22 mol: a cell holds about that much vapour at 18 C, so vapour condenses once it exceeds saturation by one step.
- The rule of task A that a cell with an open face keeps its density when its gas volume changes does not apply to the vapour species (it would create vapour when a liquid voxel empties).

### Matter that changes its content keeps its temperature

When an edit or the flow of voxel water changes `C` or `H0` of a cell, the upload **keeps the temperature** (`E' = C' T + H0'`) and counts what appears or disappears as import or export; the part of `E` that is progress towards a phase change (above `C T_up + H0`) is carried over when the same change is still the next one (water that leaves an ice cell does not reset its melting). The fill levels of liquid change without waking the atmosphere (aux-only edits), so the chunks that hold liquid are looked at every 20 ticks and rescanned when they changed. New matter (a cell entering the window, matter that appears) starts at the ambient temperature of its height, ice at its melting point at most; matter that leaves the window takes its heat with it (exported), it is not stored.

### Ledger

Per species as before; **the energy of the gas (mJ) and of the matter (J) are one quantity** (`window + store + exported - imported = 0` with the matter counted at 1000 mJ per J), because heat moves between them inside the window. The matter has its own tile sums and border counters (10 quantities). Heat that is added (`AtmosHandle::add_heat`) or removed counts as import / export, like the phase changes and the rescaling of cells.

### Limits

Water that flows from one cell to another takes the temperature of the cell it arrives in (the heat of warming it is not taken from the room): up to `cp dT` per kg of moved water (226 kJ for a voxel from 273 K to 340 K) appears in the ledger as an import. Hydro water (sky-exposed) has no heat. Freezing and sublimation are not modelled (rivers freezing is M7). Only one vapour is condensable (the first liquid that boils: water). Matter heat is not persisted for cells that leave the window.

## Fire and smoke (M5 task C)

Reactions are data (`assets/data/reactions.ron`, `cw_data::reaction`): the fuel material, gas reactants and products in mol per kg of fuel, the solids left (the first is what a used-up voxel becomes), the heat of reaction (J/kg), the ignition temperature, the oxidiser and the lowest mole fraction that sustains the burning, a reference burn rate per exposed face area (kg/m2/s) and two piecewise linear factors (oxidiser fraction, gas temperature). A reaction must balance in mass (1 %) and in every element (1.5 %) against the `elements` (ultimate analysis, mass fractions) of its fuel material. Nothing in the code names a material or a species.

**Where it lives.** `cw_sim_atmos::fire`, driven from the atmosphere tick (not a separate subsystem behind `AtmosHandle::add_source`): the oxygen a fire takes must be in the cell when the term is applied, otherwise the GPU clamps the removal ("a removal takes at most what the cell holds") and atoms appear from nowhere. The GPU reads back the state of the cells fire asks for (burning cells, their neighbours, two cells above: `probe_cells`, one `probe_cells` kernel and one staging copy per tick, nothing when nothing burns) at the end of tick t; tick t+1 starts with that state, nothing changes it before the source terms are applied except the records in the same upload, and a cell with another record pending is left alone for that tick. So the fixed one-tick latency of the coupling costs no exactness.

**Burning voxel.** A sparse `BTreeMap` of voxel coordinates (order is deterministic). Voxel `state` bit 3 (`BURNING_STATE_BIT`) marks it for the renderer; `aux` counts burn steps consumed (0..254 of 255), written when the number changes; the CPU holds the progress in 4096 micro steps per step and the fraction carried to the next tick (not saved: a reload restores whole steps; the set itself is not rebuilt after a reload). Per tick and exposed face (a face to a gas voxel; its cell gives temperature and oxidiser fraction) the burn rate is `r(x_ox, T)` kg/m2/s over 0.01 m2; the progress advances by the mass over the voxel mass. The amounts released up to progress `C` are `floor(C N_s / TOTAL)` per species with `N_s` the whole micromoles of the species in a whole voxel, so a tick releases the difference of two such numbers (telescoping: a used-up voxel has released exactly `N_s`). Heat is `rate x mass` to the cells of the faces (shares by integer weights, the remainder to the first), plus the sensible energy of what is added or removed at the cell's temperature (`n cv T`), so the products appear at the temperature of the cell and the reaction heat is added on top. Oxygen is taken from the cell of each face at most to half of what it holds (less a margin); a cell without enough oxygen limits the voxel. Ignition: every 4 ticks the bricks of the hot cells (above the lowest ignition temperature) and their face neighbours are looked at; a fuel voxel with a face to a gas voxel whose cell is above the ignition temperature of its reaction and holds enough oxidiser starts to burn (at its aux progress). A burning voxel with no oxidiser at any face for 5 s goes out (its bit is cleared and its cells stay probed for 20 s, so a fuel next to still hot gas lights again when air returns: the burning of a ventilation-limited fire hovers at the data limit). Spread and going out are not coded.

**Element ledger.** The element inventory of a voxel of fuel is the atoms of the products less the atoms of the oxygen taken, an integer per element (`ReactionTable::fuel_atoms_umol`), checked at load against the analysis of the fuel material within 2 %. Burning therefore conserves C, H, O, N and Ar exactly (tested: three voxels of oak burn to ash and the gas of the window gains exactly their inventory in every element).

**Smoke.** Soot is an aerosol species (`kind: Aerosol` with a `particle` group: diameter and effective density). Stokes settling `v = (rho_p - rho_air) g d^2 / (18 mu)` (1 um, 1000 kg/m3: 3.0e-5 m/s). In the heat pass (every 20 ticks, over the heat tiles) each cell with the species sends `floor(n v dt / h)` down: the part through the open fraction of the face below goes to the cell below, the rest (and everything in the bottom row of the window) is deposited on the surface: it leaves the window, booked as exported and in a third border counter, `deposited` (`AtmosLedger::deposited`), with the energy it carried. No voxel edits. Settling is applied in the two y pair phases, so a particle may fall up to two cells in one pass (documented, v is uncertain by far more).

**Limits.** The flame is not resolved: the gas of a 0.8 m cell is the temperature a fire sees, so a single burning voxel in the open (a few kW) heats its cell by tens of kelvin and does not light its neighbours; a fire the size of a camp fire does. The ignition temperature in the data (500 K) is at the bottom of the range for wood for that reason. A cell with an open face keeps its density when its gas volume changes (task A): water that condenses on the walls of a sealed room displaces a little gas, which counts as exported (0.13 % of the CO2 in the sealed-box test); the element ledger is exact where nothing condenses.

## Consequences

- Fire (task C) adds its heat as gas energy (`add_source`) or matter heat (`add_heat`); the heat pass spreads it. Hot matter radiates above 500 K.
- Fire (task C) writes source terms and reads the cell state through the readback with the usual one tick latency.
- Wind and weather (M7) replace the still reservoir at the border; the border exchange is the only place that needs it.
- Open: a pressure solve if plumes need to be faster than the relaxation allows; sub-cell detail of partly filled cells (hydrostatic offset of up to 4 Pa in cells that are half rock); a vertical window that does not cover the whole world.

## Smoke and fire rendering (task D)

- The renderer reads the atmosphere's buffers on the shared device and turns them into its own density buffer (extinction coefficient in 1/m per cell, slot order) with a rolling sweep (1/8 of the blocks of 4^3 cells per frame, about 12 MB of reads), because the amounts are integer micromoles of 8 interleaved species and a march that reads them directly would fetch 32 bytes per tap. Optical density comes from the gas data (`mass_extinction_m2_kg` of the aerosol, times the molar mass, per micromole, divided by the gas volume of the cell); every species with a non-zero value is drawn and no shader names a species.
- Empty air costs nothing: the app hands the renderer no grid while the window holds less than 1 m2 of extinction cross-section (the ledger sums of the stats), and within a drawn window a block map lets the march skip blocks with no aerosol. The activity tiles of the simulation were not used: a quiet smoke layer sleeps, so tile activity says nothing about where smoke is.
- Burning voxels reach the renderer through the palette key (fill code 15 of a non-liquid voxel), no new material and no material name.
