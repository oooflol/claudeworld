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

Each cell face is a virtual pipe (O'Brien & Hapuarachchi 1993; Mei, Decaudin & Hu 2007) whose cross-section is `l x h_flow` with `h_flow = max(eta_i, eta_j) - max(z_i, z_j)` (water surface minus the higher bed), the local-inertial form of de Almeida, Bates et al. (2012) with semi-implicit Manning friction (Bates, Horritt & Fewtrell 2010). Per substep and face (width `l` = 0.4 m, signed `q` in m^2/s):

```
q' = (q - g h_flow dt (eta_j - eta_i) / l) / (1 + g dt n^2 |q| / h_flow^(7/3))
```

The volume `V = trunc(q' l dt)` (HU) is computed **once**, by the cell that owns the face (the west / north cell), stored, and subtracted from the sender and added to the receiver by the apply pass: conservation is exact by construction. Outflow of a cell is limited to a quarter of its water per face per substep (a cell has 4 faces, so it can never go negative); a limited flux also resets the stored rate so momentum cannot build up behind the cap. Faces with `h_flow` below a wet/dry threshold carry nothing.

The substep count comes from the CFL condition `dt <= 0.4 l / sqrt(g h_max)` on the maximum depth of the previous tick (one-tick latency), rounded to a divisor of the tick so that `dt` is an exact number of microseconds; it is capped at 8 with a logged warning.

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

## Alternatives rejected

- **Heightfield only (no voxel water)**: caves and tanks would need a second system anyway, and nothing could be poured or trapped.
- **Floating-point volumes**: conservation would be approximate and results thread-order dependent on GPU atomics.
- **Replicating the voxel water in the grid** instead of removing it: two owners of the same water double count and fight; exact hand-over is simpler to reason about and test.
- **Mei's outflow-only pipes with a global scaling pass**: needs a third pass per substep; the quarter-volume cap is conservative but enough with CFL-limited substeps.

## Consequences

- Surface water in the window is invisible to the voxel renderer until task B draws the grid; until then it can be seen through the debug minimap or after demotion.
- Voxel chunks that held promoted water are edited (and woken); a crash loses the in-grid water of chunks that were already modified before promotion (autosave does not know the grid). A clean exit flushes the grid to voxels first.
- The hydro window needs about 20 MB of GPU buffers at the default size and adds roughly 1 ms per tick (see the M4 outcome).
