# ADR 0003: Water domains, units and the hydro window

Status: accepted (2026-11-01, M4 task A)

## Context

PLAN section 5 gives water three jobs: surface hydrology (rivers, floods, runoff, GPU), 3D fluids (caves, tanks, overhangs) and far water (plan). M4 builds all three and the hand-over between them. The hand-over must conserve water exactly (PLAN pillar 2), be deterministic (ADR 0002) and work next to a streamed, edited voxel world.

## Decision

### Three representations, one owner at a time

1. **Surface water** (2D, GPU, `cw_sim_hydro`): a scrolling **hydro window** centred on the camera, default 384 m x 384 m of **0.4 m cells** (4 x 4 voxel columns, 960 x 960 cells). Inside the window this grid is the only owner of sky-exposed liquid water.
2. **Voxel water** (3D, CPU, task D): liquid voxels with a fill level in `aux`, for water that is not sky-exposed (caves, under overhangs, tanks). Outside the window loaded liquid voxels are static (near-zone fidelity for M4).
3. **Plan water** (worldgen, 4 m): rivers and lakes beyond the loaded area. Static, rendered by the far terrain; provides boundary inflow at the window edge.

"Sky-exposed" is defined per voxel column from the top: the column's **ground** is the first solid or granular voxel found when scanning down from the world top; every liquid voxel above that ground (with only gas in between or inside) belongs to the surface domain. Liquid below the first solid (a cave pond under a roof) stays voxel water.

### Units (all integer on the GPU)

| Quantity | Unit |
|---|---|
| Length of a voxel | 100 000 um |
| Ground height | `i32` um above y = 0 (world is 512 m = 5.12e8 um) |
| **Water volume** `HU` ("hydro unit") | 1 um of depth over one cell = 0.16 m^2 x 1e-6 m = **1.6e-7 m^3** |
| Face flux (rate state) | `i32` HU/s, positive towards +x / +z |
| Volume moved in one substep | `i32` HU, computed once on the face |
| Soil water, soil capacity | `u32` HU (um of water over the cell) |

A full voxel of water is 1e-3 m^3 = 6250 HU; one fill step of the 8-bit `aux` (1/255) is 24.51 HU, not an integer. Promotion and demotion therefore count in **W = 1/255 HU**: a voxel of fill `f` is exactly `6250 f` W. A cell holds `u32` HU on the GPU plus a CPU-side remainder (0..254 W, in the save): nothing is rounded away.

Liquid voxels written by worldgen have `aux = 0`; for liquids `aux = 0` means **full** (255). The hydro always writes explicit fill levels 1..=255.

### Shallow water: the pipe model with a physical pipe area

Each cell face is a virtual pipe (O'Brien & Hapuarachchi 1993; Mei, Decaudin & Hu 2007) with cross-section `l x h_flow`, `h_flow = max(eta_i, eta_j) - max(z_i, z_j)`. The state is the discharge per unit width `q` of the east and south face of each cell:

```
dq/dt = -d(q u)/dx - g min(h_flow, 3 m) (eta_j - eta_i) / l - g n^2 |q| q / h_flow^(7/3)
```

with momentum-conserving first-order upwind advection (Stelling & Duinmeijer 2003) and semi-implicit Manning friction (Bates, Horritt & Fewtrell 2010). The advection term is needed: the local-inertial form without it (de Almeida et al. 2012) runs a dry-bed dam-break front at 0.6 of the Ritter speed in our tests. The pressure depth is capped at 3 m so that deep lakes and the sea do not force tiny substeps (waves there are slower than real ones; rivers and floods are exact).

Per substep: (1) every face proposes a volume `q l dt` (HU); (2) every cell limits what it sends (4 faces) to what it holds, scaling its outflows and keeping the sum exact with a sequential minimum; (3) the limited volumes are applied to both ends and the face discharge is rescaled where it was limited. Each directed volume is computed once, by its sender, so conservation is exact. The border is open (transmissive): what arrives through the last interior face leaves; standing water does not drain. Cells over unloaded chunks are walls. Tiles that hold no moving water sleep.

Substeps come from `dt <= 0.5 l / (c + 1.25 u_max)` with `c = sqrt(g min(h_max, 3 m))` from the previous tick's statistics, capped at 4 with a logged warning.

### Determinism

No atomics in the state update. Statistics are per-workgroup partial sums (16-bit digit lanes) written to a buffer and added up on the CPU in `u64`; maxima are per-workgroup too. All fractional rates (rain, infiltration, evaporation, drainage) are rounded to integers with a deterministic hash dither of (cell, tick, stream), which is unbiased and exactly accounted. Same inputs give bit-identical state on a given GPU; cross-GPU equality is not required (no multiplayer).

### Readbacks and the tick

The hydro is a `cw_sim::Subsystem` that owns clones of the shared `wgpu::Device` / `Queue` and submits its own compute work each tick. Everything read back (statistics, ledger counters, strips of cells leaving the window) is copied to a staging buffer in tick `t` and **applied at the start of tick `t + 1`**, so timing never changes results. CPU-side effects on the voxel world (demotion, ground updates) happen in the tick that applies them.

### Window

The window scrolls in whole chunk widths (8 cells) with the camera, toroidal addressing. Cells entering get their ground, soil properties and promoted water from the voxel world (liquid voxels in their columns are removed, fill levels included). Cells leaving are copied out and written back as voxel columns (full voxels plus one partial top voxel per column, found by a water-level fill so the volume is conserved); what does not fit (the sub-voxel remainder, water over unloaded chunks) goes into a sparse **store** keyed by cell that is carried in the save and re-promoted when the cell comes back. Cells over chunks that are not loaded are inactive walls. Edited chunks re-scan their columns (version-checked), so digging a trench lowers the ground of the cells it passes through immediately.

### Soil and groundwater

Per cell: soil store capacity `n x Z` (porosity times the granular depth above rock, capped at 2 m), surface `K_s` and the conductivity `K_b` of what lies below the store. Infiltration is limited by `K_s` (the long-time Green-Ampt / Horton limit, no suction transient), by the surface water available and by the free store capacity. Drainage to the groundwater sink is `K_b x saturation`. Water leaving the soil that way is a ledger term; water in soil is not carried across window scrolls (cells entering start at a configurable baseline saturation, accounted as an input).

### Ledger

`total = surface + soil + store` changes only by rain, boundary inflow, evaporation, groundwater drainage, boundary outflow, soil baseline at entry and the voxel exchange of promotion / demotion; all terms are exact integers and the identity is checked every tick in tests.

### Voxel water and the coupling (task D)

`cw_sim_fluid3d` simulates liquid voxels (fill 1..=255 in `aux`) with a cellular automaton (fall, then share with the horizontal neighbours that hold at least two fill steps less; a lighter liquid below a denser one swaps places). Moves transfer fill between two cells, so fill is conserved exactly; checkerboard phases run in parallel and are applied in chunk order (thread-count independent); settled chunks sleep. No hydrostatic pressure (communicating vessels stay at different levels), no viscosity.

Domains are decided per voxel column by its **ground** (first solid or granular voxel from the top, the same definition the hydro scan uses). Inside the window the part above the ground belongs to the grid and is a wall for the automaton; cave voxels below it belong to the automaton. Outside the window loaded water stays as generated. Voxel water that becomes sky-exposed (a roof dug away) is promoted by the hydro's own rescan.

At a **face** (a cave voxel next to a sky column) the voxel is moved towards the surface of the neighbouring grid cell with an orifice discharge (`Cd 0.6`, Torricelli) inside a dead band of 8 fill steps (the river surface ripples). `cw_sim_hydro::CouplingPort` carries the exchange: the voxel side watches cells and posts `Exchange` requests (add / take HU); the hydro applies them at the start of its next tick from the exact depth of the cell (the GPU is idle after the previous tick was collected, one small readback), takes at most what the cell holds, and reports what it did. Each interface cell has an account in W; every W is in a voxel, an account, a request in flight, or the grid, so conservation is exact across the interface. The voxel side runs before the hydro in the tick order.

## Alternatives rejected

- **Heightfield only (no voxel water)**: caves and tanks would need a second system anyway, and nothing could be poured or trapped.
- **Floating-point volumes**: conservation would be approximate and results thread-order dependent on GPU atomics.
- **Replicating the voxel water in the grid** instead of removing it: two owners of the same water double count and fight; exact hand-over is simpler to reason about and test.
- **Local-inertial form (no advection)** and **Mei's outflow-only pipes**: both fail the dam-break test (front too slow).

## Consequences

- Surface water in the window is invisible to the voxel renderer until task B draws the grid; until then it can be seen through the debug minimap or after demotion.
- Voxel chunks that held promoted water are edited (and woken); a crash would lose the in-grid water, so the hydro writes a checkpoint (water per cell, columns whose voxel water is stale, soil moisture) next to every autosave and on exit (A2). A clean exit flushes the grid to voxels first.
- The hydro window needs about 80 MB of GPU buffers at 960 x 960 cells; its cost per tick is in the M4 outcome.

## Sediment (M4 task C)

The hydro window carries sediment with the same discipline as water: integer state, exact hand-over, one-tick readbacks.

- **Channels and units.** One channel per granular material (at most 8). Sediment and bed change are counted in BU, 1 um of bulk bed material over one cell (1.6e-7 m3, the unit of ground height and of water depth), a voxel being 6250 BU. Suspended sediment `S` is advected with the water volumes of the pipe model (the fraction `a / D` of a cell's load follows the `a` HU it sends); `P` is the pending bed change of a cell. `S + P` changes only by transport, so conservation is exact without atomics (the border and exit sums use digit lanes that add up commutatively).
- **Exchange.** Per tick, Shields parameter from the Manning shear and the surface material of the cell, Meyer-Peter and Mueller equilibrium transport, erosion at `w_s C*` against deposition of `w_s dt / h` of the load (the non-equilibrium transport of Phillips 1987 / Wu 2004 written as an exchange rate; its adaptation length is `u h / w_s`). Constants and formulas are in `sediment.rs` and `hydro_sediment.wgsl`; nothing is tuned.
- **Bed edits.** The GPU ground height stays continuous. Whole voxels of `P` become commit words read back with the tick; the CPU owes them to the world and settles the debts in rounds (deterministic column choice, budgeted queue of chunk columns). The ground height written for a rescanned cell is the voxel mean plus the debts plus the pending bed of the GPU, so the three never disagree. Rounds are spaced (20 ticks) because every edit wakes 27 chunks for the granular simulation.
- **Alternatives rejected.** Writing sub-voxel bed changes into the voxels (not representable); settling every voxel in the tick it is reached (keeps hundreds of chunks awake); one sediment state of fixed grain size (the materials differ by orders of magnitude in settling velocity); deposits as grains (the bed then rises only when the granular rules let it).
- **Moisture.** The saturation of the soil store is published to other subsystems through `cw_sim::SoilMoisture` (a byte per cell, every 10 ticks, one-tick latency); granular matter uses it for cohesion and pore pressure (task F: the true saturation, also under water, plus the elevation of the standing water of submerged cells).

### Banks (M4 task F)

Banks fail mostly by toe erosion and by the loss of strength of soaked soil, often while the flood recedes. Three pieces, none with a tuning constant:

- **Soaked strength and drawdown.** The mirror reports the true saturation (capillary cohesion is lost in soaked soil whether or not water stands over it) and the elevation of the surface water of every submerged cell (more than a tenth of a voxel deep). A face whose toe column is under water is evaluated with the saturated cohesion and the buoyant unit weight for the layers below the water surface, the soil's own moisture strength above it (Culmann with a partly submerged face, `rules::find_wedge`). The water thrust on the face and the pore pressure on the failure plane below the surface are hydrostatic, so their resultant on the submerged part of the wedge is the buoyancy of Archimedes; the buoyant weight contains both and no separate thrust term is added. When the water drops the same layers return to their soaked strength and full weight and the face fails if it is too high: drawdown falls out of the rules. A slope under water has no seepage pore pressure (hydrostatic). The hydro wakes the granular chunks at the ground and 1.6 m above it where the surface water fell by half a voxel or left.
- **Lateral seepage.** A cell with standing water feeds the soil store of each non-submerged neighbour at the Darcy rate `K_s (eta_w - h_s) t` (the cell width cancels), in integer HU with the hash dither; senders write their volumes, then every cell takes its own out and its neighbours' in (pull form, no atomics, surface to soil so the ledger needs no term). At real conductivities this is slow (a loam bank gains a few percent of saturation in two hours): banks do not soak during a flood, they are soaked by rain and by long floods.
- **Toe erosion.** A soil cell next to lower water erodes its face at the excess-shear rate `E = k_d (tau - tau_c)`, `k_d = 0.2 tau_c^-0.5` cm3/(N s) (Hanson and Simon 2001), with the Manning shear of the wet neighbour, over the submerged height of the face. `tau_c` is the new `critical_shear_stress_pa` of every granular material (Shields for sand and gravel, Julian and Torres 2006 for cohesive soils). The soil cell's pending bed pays and the neighbour's suspended load of that channel receives the same integer amount, computed by both cells from the same unwritten inputs, so `S + P` stays exact. The voxels that follow are removed from the toe of the face (`apply_bed_debt`); the granular simulation drops what is left unsupported, remolded, and the bank collapses to its repose slope: no new failure code.
- **Alternatives rejected.** An acceleration factor on the erosion rate (PLAN 10.1: never fudged); one pending bed per direction (the CPU finds the face in the voxels); a thrust term on top of buoyancy (double counting); face debts as a separate commit stream (extra readback, the bed debts already carry the mass exactly).
- **Limits.** Pore pressure above the water surface is only represented through the lower cohesion of soaked soil. The entrainment threshold of the bed is `max(theta_c, tau_c / ((rho_s - rho) g d))`, so cohesive soil resists the bed as it resists the face (this fixed the stripping of the floodplain at silt Shields stress); loose debris of the same material is held by the same value. The strength curve between field capacity and saturation is the one of task C (damp cohesion above the dry value), so soil that wets from field capacity first gains strength.
