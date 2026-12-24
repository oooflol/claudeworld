# ADR 0010: Micro-voxel components live in local 32^3 grids and run as compiled black boxes

Status: accepted (2026-12-24, Round-5 Stage 5).

## Context

Circuits, filaments and fuses are millimetre things; the world voxel is 10 cm. The player should
be able to build a component out of real micro-voxels (a copper busbar with a thin neck, a carbon
filament between two leads) and have the physics follow from the geometry: a thinner neck blows at
a lower current, a longer filament has more resistance. At the same time the industry ticks many
machines per frame and the renderer must not pay for millimetre voxels in the world.

## Decision

### 1. Local grids, never a finer world grid

A component is a `MicroGrid`: 32 x 32 x 32 cells of edge `cell_m` (1 mm for circuits, 1 cm for
larger parts), `Option<MaterialId>` per cell, plus up to 8 ports. It is a separate object owned by
whatever places it, not a subdivision of the 10 cm grid. Subdividing world voxels would multiply
the memory, streaming, meshing and simulation cost of every brick near a component, for detail that
only matters inside it. A local grid costs 32 768 cells per component, only while it is edited.

### 2. Compile on zoom-out

When the player leaves the workbench, `compile_blackbox` reduces the grid to a model whose size
does not depend on the cell count:

- **Electrical.** Conductive cells (material with `electrical`) reachable from a port form a
  resistor network of face links, `G_ab = cell_m / (0.5 (rho_a + rho_b))` (two half cells in
  series). A port is an ideal contact that holds the centres of its terminal cells at the port
  voltage, so a bar of `n` cells between end-layer ports has a conducting length of `n - 1` cells.
  Kirchhoff nodal analysis eliminates every internal node: one Jacobi-preconditioned conjugate
  gradient solve on the 7-point stencil per port but the last gives the basis potentials `phi_k`
  (port `k` at 1 V, the others at 0 V); the last basis is `1 - sum(others)`, because all ports at
  1 V hold every reachable cell at 1 V. This is the Schur complement onto the ports, computed
  without forming it.
- **Power as quadratic forms.** A link's Joule power is `G (sum_k V_k d_k)^2` with
  `d_k = phi_k(a) - phi_k(b)`. It is split between the two half cells in proportion to their
  resistance and summed per thermal node into a `P x P` Joule matrix `Q_n` (and, weighted by the
  material's luminous efficacy, a luminous matrix `M_n`). The port conductance matrix is
  `Y = sum_n Q_n`, so `V^T Y V` (the electrical power) is exactly the sum of the nodes' Joule
  powers. `Y` is symmetric by construction.
- **Thermal nodes.** Under the reference excitation (port 0 at 1 V) the cells at or above half the
  peak power density are the hot spot. Thermal nodes are the connected regions of one material and
  one hot-spot flag (more than 32 regions fall back to one node per class). Each node has a heat
  capacity, an open surface area and emissivity, a melt temperature (the lowest `melt_temp_k` of
  its cells on the current network; regions off the network never open the circuit), and
  conductances to its neighbours (`2 cell_m k_a k_b / (k_a + k_b)` per shared face).
- **Fuse rating.** `fuse_current_a` is the steady current from port 0 at which the first network
  conductor reaches its melt temperature at 293.15 K: bisection on the current around a Newton
  solve of the steady node balance. `bottleneck_max_power_w` is the hot spot's Joule power then.
- **Mesh.** `bake_micro_mesh` keeps only faces open to an empty cell or the grid edge and merges
  them greedily per material: a bar is 12 triangles, the starter blueprints are a few hundred.

A component then costs, per tick, `P^2` multiply-adds for the currents and an `N x N` backward
Euler step of its thermal nodes: 0.3-0.7 us for the starter blueprints. Compiling a solid 32^3
copper block takes about 17.5 ms on an M1 Pro (137 CG iterations over 30 720 unknowns at about
110 us each; the floor at L2 bandwidth is about 40 us per iteration, so about 6-8 ms).

### 3. Runtime model and conservation

Each node obeys `C dT/dt = J - L - sum G (T - T_m) - A (h (T - T_amb) + eps sigma (T^4 - T_amb^4))`,
stepped by backward Euler with the surface loss linearised per sub-step (stable at any `dt`).
Visible light `L` is `glow(T) V^T M V / 683` W, with `glow` ramping linearly from the Draper point
(798 K) to full efficacy at 1800 K.

Invariants, checked by tests and by `BlackBoxNode::invariants`:

- **Energy.** `P_elec = sum_i V_i I_i = P_heat + P_light` every step (heat is defined as the
  remainder, and `Y = sum Q_n` makes the node heating add up to it). Over a run, electrical energy
  in = light out + heat given to the surroundings + change of stored heat, to 1e-9 relative.
- **Mass.** `total_mass_kg = sum over occupied cells of cell_m^3 x density`, exactly the
  `MicroGrid::total_mass_kg` sum.
- **Determinism.** Every loop runs in a fixed order on one thread (dot products use four
  interleaved partial sums in a fixed order); identical grids give bit-identical matrices, hashes
  and meshes.

Once a network conductor reaches its melt temperature the component is open-circuit (`blown`)
until reset. v1 opens the whole component, even if a parallel path survives.

## Consequences

- The workbench edits cells and the world only ever sees a matrix, a few thermal nodes and a mesh.
- Material behaviour stays in the data: resistivity, melt temperature and efficacy come from
  `ElectricalProps`; the blueprints pick materials by property.
- Lumping a region at one temperature is accurate for metals (small Biot number) and optimistic
  for poor conductors heated hard (a carbon block next to copper leaks more heat into the copper
  than a resolved gradient would). Resistance does not change with temperature yet.
- The M8 power networks of `cw_sim_chem` carry energy, not voltage, so black boxes are not wired
  into them yet; `BlackBoxNode` and the bench supply are the interface a voltage network will use.
