//! The black-box compiler: reduces a [`MicroGrid`] to a `P x P` port conductance matrix and a
//! small lumped thermal network (ADR 0010).
//!
//! 1. Conductive cells reachable from a port form a resistor network of face links with
//!    `G_ab = cell_m / (0.5 (rho_a + rho_b))`; port terminals pin their cell centres.
//! 2. Kirchhoff nodal analysis: one sparse conjugate gradient solve per port but the last
//!    gives the basis potentials `phi_k` (port `k` at 1 V, the others at 0 V); the last is
//!    `1 - sum(others)`, because all ports at 1 V hold every reachable cell at 1 V.
//! 3. Every link's Joule power is a quadratic form in the port voltages,
//!    `G (sum_k V_k d_k)^2` with `d_k = phi_k(a) - phi_k(b)`, split between its two half cells
//!    in proportion to their resistance. Summed per thermal node it gives the node's Joule
//!    matrix; summed over all nodes, the port conductance matrix `Y` (so `P = V^T Y V` exactly).
//! 4. Thermal nodes are the connected regions of equal material, with the hot spot (cells
//!    above half the peak power density) split off into its own regions.

use crate::error::CompileError;
use crate::fnv::Fnv;
use crate::micro_grid::{MICRO_CELLS, MICRO_DIM, MicroGrid, cell_index, cell_pos};
use crate::micro_solve::GridSystem;
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;

/// Cells whose Joule power density reaches this share of the peak (under the reference
/// excitation) form the hot spot: the half-power region of the bottleneck.
pub const HOT_SPOT_POWER_FRACTION: f64 = 0.5;
/// Most thermal nodes kept as connected regions; beyond this the regions of one material (and
/// hot-spot flag) are merged into a single node.
pub const MAX_THERMAL_NODES: usize = 32;

/// One lumped thermal node: a connected region of one material.
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalNode {
    /// Material of the region.
    pub material: MaterialId,
    /// Number of cells.
    pub cells: u32,
    /// Whether the region is part of the hot spot.
    pub hot_spot: bool,
    /// Heat capacity in J/K (`sum density x specific heat x cell volume`).
    pub capacity_j_per_k: f64,
    /// Area of the faces open to the surroundings, m^2.
    pub surface_area_m2: f64,
    /// Emissivity of that surface.
    pub emissivity: f64,
    /// Temperature at which the region fails open, K: the lowest melt temperature of its cells
    /// on the current network (`None`: it carries no current, so it never opens the circuit).
    pub melt_temp_k: Option<f64>,
    /// `P x P` row-major: Joule power dissipated in the node is `V^T Q V` W.
    pub joule_matrix_s: Vec<f64>,
    /// `P x P` row-major: luminous flux of the node at full glow is `V^T M V` lm.
    pub luminous_matrix_lm_per_v2: Vec<f64>,
}

/// Size and cost figures of a compilation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileStats {
    /// Occupied cells.
    pub occupied_cells: usize,
    /// Conductive cells connected to a port.
    pub network_cells: usize,
    /// Unknowns of the nodal system (network cells that are not terminals).
    pub unknowns: usize,
    /// Resistor links.
    pub links: usize,
    /// Conjugate gradient solves and their total iterations.
    pub solves: usize,
    /// Total conjugate gradient iterations.
    pub cg_iterations: usize,
}

/// The reduced-order model of a component: everything the industry needs per tick, nothing
/// per cell.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledBlackBox {
    /// Port names in port order.
    pub port_names: Vec<String>,
    /// `P x P` symmetric port conductance matrix in siemens, row-major: `I = Y V`.
    pub conductance_matrix_s: Vec<f64>,
    /// The lumped thermal nodes.
    pub nodes: Vec<ThermalNode>,
    /// `N x N` symmetric heat conductance between nodes in W/K, row-major, zero diagonal.
    pub node_coupling_w_per_k: Vec<f64>,
    /// Node holding the peak power density cell (`None` without a current path).
    pub hot_spot_node: Option<usize>,
    /// Steady current from port 0 to the others at which the first conductor reaches its melt
    /// temperature at 293.15 K ambient (`None`: no current path, or it never fails).
    pub fuse_current_a: Option<f64>,
    /// Node that melts first at the fuse current.
    pub fuse_node: Option<usize>,
    /// Joule power of the hot spot at the fuse current, W.
    pub bottleneck_max_power_w: f64,
    /// Heat capacity of the whole component, J/K.
    pub thermal_capacity_j_per_k: f64,
    /// Heat capacity of the hot spot (the active filament or resistor cells), J/K.
    pub hot_spot_capacity_j_per_k: f64,
    /// Share of the electrical power leaving as visible light at full glow (reference
    /// excitation).
    pub luminous_fraction: f64,
    /// Exact mass, kg.
    pub total_mass_kg: f64,
    /// [`MicroGrid::content_hash`] of the source grid.
    pub source_hash: u64,
    /// Hash of every number of the model.
    pub compiled_hash: u64,
    /// Size and cost of the compilation.
    pub stats: CompileStats,
}

/// Per-material constants the compiler reads.
#[derive(Clone, Copy)]
struct Props {
    resistivity_ohm_m: Option<f64>,
    conductivity_w_mk: f64,
    heat_j_per_k_m3: f64,
    emissivity: f64,
    melt_temp_k: Option<f64>,
    efficacy_lm_per_w: f64,
}

const NEIGHBOURS: [(i32, i32, i32); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

fn neighbour(i: usize, d: (i32, i32, i32)) -> Option<usize> {
    let (x, y, z) = cell_pos(i);
    let step = |v: u8, s: i32| {
        let n = i32::from(v) + s;
        (0..MICRO_DIM as i32).contains(&n).then_some(n as u8)
    };
    Some(cell_index((step(x, d.0)?, step(y, d.1)?, step(z, d.2)?)))
}

/// Compiles `grid` against the materials of `registry`.
pub fn compile_blackbox(
    grid: &MicroGrid,
    registry: &MaterialRegistry,
) -> Result<CompiledBlackBox, CompileError> {
    let cell_m = f64::from(grid.cell_m());
    let cell_v = grid.cell_volume_m3();
    let props = cell_props(grid, registry)?;
    let ports = grid.ports();
    let p_count = ports.len();

    // Terminals.
    let mut terminal = vec![u8::MAX; MICRO_CELLS];
    for (k, port) in ports.iter().enumerate() {
        if port.cells.is_empty() {
            return Err(CompileError::EmptyPort(port.name.clone()));
        }
        for &c in &port.cells {
            let i = cell_index(c);
            if props[i].and_then(|p| p.resistivity_ohm_m).is_none() {
                return Err(CompileError::InsulatingTerminal {
                    port: port.name.clone(),
                    cell: c,
                });
            }
            terminal[i] = k as u8;
        }
    }
    let rho = |i: usize| props[i].and_then(|p| p.resistivity_ohm_m);

    // Network: conductive cells reachable from a terminal.
    let mut in_net = vec![false; MICRO_CELLS];
    let mut stack: Vec<usize> = (0..MICRO_CELLS)
        .filter(|&i| terminal[i] != u8::MAX)
        .collect();
    for &i in &stack {
        in_net[i] = true;
    }
    while let Some(i) = stack.pop() {
        for d in NEIGHBOURS {
            if let Some(j) = neighbour(i, d)
                && !in_net[j]
                && rho(j).is_some()
            {
                in_net[j] = true;
                stack.push(j);
            }
        }
    }
    let is_unknown: Vec<bool> = (0..MICRO_CELLS)
        .map(|i| in_net[i] && terminal[i] == u8::MAX)
        .collect();
    let n_unknowns = is_unknown.iter().filter(|u| **u).count();
    // Links (each once, towards +x, +y, +z).
    let mut system = GridSystem::new();
    for (i, _) in is_unknown.iter().enumerate().filter(|(_, u)| **u) {
        system.set_unknown(i);
    }
    let mut links: Vec<(usize, usize, f64)> = Vec::new();
    for a in 0..MICRO_CELLS {
        if !in_net[a] {
            continue;
        }
        for (axis, d) in [NEIGHBOURS[0], NEIGHBOURS[2], NEIGHBOURS[4]]
            .into_iter()
            .enumerate()
        {
            if let Some(b) = neighbour(a, d)
                && in_net[b]
                && let (Some(ra), Some(rb)) = (rho(a), rho(b))
            {
                let g = cell_m / (0.5 * (ra + rb));
                system.add_link(a, axis, g, is_unknown[a], is_unknown[b]);
                links.push((a, b, g));
            }
        }
    }

    // Basis potentials.
    let mut stats = CompileStats {
        occupied_cells: grid.occupied(),
        network_cells: in_net.iter().filter(|v| **v).count(),
        unknowns: n_unknowns,
        links: links.len(),
        ..CompileStats::default()
    };
    let mut phi: Vec<Vec<f64>> = Vec::with_capacity(p_count);
    for k in 0..p_count.saturating_sub(1) {
        let mut b = vec![0.0; MICRO_CELLS];
        for &(a, c, g) in &links {
            for (free, fixed) in [(a, c), (c, a)] {
                if is_unknown[free] && terminal[fixed] == k as u8 {
                    b[free] += g;
                }
            }
        }
        let (mut x, iterations) = system.solve(&b)?;
        stats.solves += 1;
        stats.cg_iterations += iterations;
        for (i, t) in terminal.iter().enumerate() {
            if *t == k as u8 {
                x[i] = 1.0;
            }
        }
        phi.push(x);
    }
    if p_count > 0 {
        let mut last = vec![0.0; MICRO_CELLS];
        for i in (0..MICRO_CELLS).filter(|&i| in_net[i]) {
            last[i] = 1.0 - phi.iter().map(|p| p[i]).sum::<f64>();
        }
        phi.push(last);
    }

    // Peak power density under the reference excitation (port 0 at 1 V) and the hot spot.
    let mut cell_power = vec![0.0; MICRO_CELLS];
    if p_count >= 2 {
        for &(a, b, g) in &links {
            let (ra, rb) = (rho(a).unwrap_or(0.0), rho(b).unwrap_or(0.0));
            let p = g * (phi[0][a] - phi[0][b]).powi(2);
            cell_power[a] += p * ra / (ra + rb);
            cell_power[b] += p * rb / (ra + rb);
        }
    }
    let peak = cell_power.iter().copied().fold(0.0, f64::max);
    let peak_cell = (peak > 0.0)
        .then(|| cell_power.iter().position(|p| *p == peak))
        .flatten();
    let hot: Vec<bool> = cell_power
        .iter()
        .map(|p| peak > 0.0 && *p >= HOT_SPOT_POWER_FRACTION * peak)
        .collect();

    // Thermal nodes.
    let node_of = label_nodes(grid, &hot);
    let n_nodes = node_of.iter().filter_map(|n| *n).max().map_or(0, |m| m + 1);
    let mut nodes: Vec<ThermalNode> = Vec::with_capacity(n_nodes);
    let mut area_emissivity = vec![0.0; n_nodes];
    let mut coupling = vec![0.0; n_nodes * n_nodes];
    let face_m2 = cell_m * cell_m;
    for i in 0..MICRO_CELLS {
        let (Some(n), Some(p), Some(m)) = (node_of[i], props[i], grid.cells()[i]) else {
            continue;
        };
        if n == nodes.len() {
            nodes.push(ThermalNode {
                material: m,
                cells: 0,
                hot_spot: hot[i],
                capacity_j_per_k: 0.0,
                surface_area_m2: 0.0,
                emissivity: p.emissivity,
                melt_temp_k: None,
                joule_matrix_s: vec![0.0; p_count * p_count],
                luminous_matrix_lm_per_v2: vec![0.0; p_count * p_count],
            });
        }
        let node = &mut nodes[n];
        node.cells += 1;
        node.capacity_j_per_k += p.heat_j_per_k_m3 * cell_v;
        if in_net[i] {
            node.melt_temp_k = match (node.melt_temp_k, p.melt_temp_k) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
        }
        for d in NEIGHBOURS {
            match neighbour(i, d).and_then(|j| node_of[j].map(|nj| (j, nj))) {
                None => {
                    node.surface_area_m2 += face_m2;
                    area_emissivity[n] += face_m2 * p.emissivity;
                }
                Some((j, nj)) if nj != n => {
                    let (ka, kb) = (
                        p.conductivity_w_mk,
                        props[j].map_or(0.0, |q| q.conductivity_w_mk),
                    );
                    if ka + kb > 0.0 {
                        // Two half cells in series; each face is visited from both sides.
                        coupling[n * n_nodes + nj] += 0.5 * 2.0 * cell_m * ka * kb / (ka + kb);
                    }
                }
                Some(_) => {}
            }
        }
    }
    for (node, ae) in nodes.iter_mut().zip(&area_emissivity) {
        if node.surface_area_m2 > 0.0 {
            node.emissivity = ae / node.surface_area_m2;
        }
    }
    for a in 0..n_nodes {
        for b in a + 1..n_nodes {
            let g = coupling[a * n_nodes + b] + coupling[b * n_nodes + a];
            coupling[a * n_nodes + b] = g;
            coupling[b * n_nodes + a] = g;
        }
    }

    // Joule and luminous quadratic forms per node, then Y as their sum.
    let mut d = vec![0.0; p_count];
    for &(a, b, g) in &links {
        for (k, dk) in d.iter_mut().enumerate() {
            *dk = phi[k][a] - phi[k][b];
        }
        let (ra, rb) = (rho(a).unwrap_or(0.0), rho(b).unwrap_or(0.0));
        for (cell, share) in [(a, ra / (ra + rb)), (b, rb / (ra + rb))] {
            let (Some(n), Some(p)) = (node_of[cell], props[cell]) else {
                continue;
            };
            let w = g * share;
            let node = &mut nodes[n];
            for i in 0..p_count {
                for j in i..p_count {
                    let q = w * d[i] * d[j];
                    node.joule_matrix_s[i * p_count + j] += q;
                    node.luminous_matrix_lm_per_v2[i * p_count + j] += q * p.efficacy_lm_per_w;
                }
            }
        }
    }
    let mut y = vec![0.0; p_count * p_count];
    for node in &mut nodes {
        for m in [
            &mut node.joule_matrix_s,
            &mut node.luminous_matrix_lm_per_v2,
        ] {
            for i in 0..p_count {
                for j in 0..i {
                    m[i * p_count + j] = m[j * p_count + i];
                }
            }
        }
        for (yv, q) in y.iter_mut().zip(&node.joule_matrix_s) {
            *yv += q;
        }
    }

    let hot_spot_node = peak_cell.and_then(|c| node_of[c]);
    let total_mass_kg = grid.total_mass_kg(registry);
    let mut model = CompiledBlackBox {
        port_names: ports.iter().map(|p| p.name.clone()).collect(),
        conductance_matrix_s: y,
        thermal_capacity_j_per_k: nodes.iter().map(|n| n.capacity_j_per_k).sum(),
        hot_spot_capacity_j_per_k: nodes
            .iter()
            .filter(|n| n.hot_spot)
            .map(|n| n.capacity_j_per_k)
            .sum(),
        nodes,
        node_coupling_w_per_k: coupling,
        hot_spot_node,
        fuse_current_a: None,
        fuse_node: None,
        bottleneck_max_power_w: 0.0,
        luminous_fraction: 0.0,
        total_mass_kg,
        source_hash: grid.content_hash(),
        compiled_hash: 0,
        stats,
    };
    model.luminous_fraction = model.reference_luminous_fraction();
    if let Some((current_a, hot_w, failed)) = model.fuse_limit() {
        model.fuse_current_a = Some(current_a);
        model.bottleneck_max_power_w = hot_w;
        model.fuse_node = Some(failed);
    }
    model.compiled_hash = model.hash();
    Ok(model)
}

/// Compiles `grid`; a component whose ports cannot be used yet (no terminal, a terminal on an
/// insulator, no solution) becomes an inert body instead: exact mass and heat, no terminals. The
/// second value says why.
pub fn compile_or_inert(
    grid: &MicroGrid,
    registry: &MaterialRegistry,
) -> Result<(CompiledBlackBox, Option<CompileError>), CompileError> {
    match compile_blackbox(grid, registry) {
        Ok(model) => Ok((model, None)),
        Err(e @ CompileError::UnknownMaterial(_)) => Err(e),
        Err(e) => Ok((compile_blackbox(&grid.without_ports(), registry)?, Some(e))),
    }
}

/// Material constants per cell (`None` for empty cells).
fn cell_props(
    grid: &MicroGrid,
    registry: &MaterialRegistry,
) -> Result<Vec<Option<Props>>, CompileError> {
    let table: Vec<Props> = registry
        .iter()
        .map(|(_, m)| Props {
            resistivity_ohm_m: m.electrical.map(|e| f64::from(e.resistivity_ohm_m)),
            conductivity_w_mk: f64::from(m.thermal.conductivity_w_mk),
            heat_j_per_k_m3: f64::from(m.density_kg_m3) * f64::from(m.thermal.specific_heat_j_kgk),
            emissivity: f64::from(m.thermal.emissivity),
            melt_temp_k: m.electrical.map(|e| f64::from(e.melt_temp_k)),
            efficacy_lm_per_w: m
                .electrical
                .map_or(0.0, |e| f64::from(e.luminous_efficacy_lm_per_w)),
        })
        .collect();
    grid.cells()
        .iter()
        .enumerate()
        .map(|(i, c)| match c {
            None => Ok(None),
            Some(id) => table
                .get(id.index())
                .copied()
                .map(Some)
                .ok_or(CompileError::UnknownMaterial(cell_pos(i))),
        })
        .collect()
}

/// Thermal node of every occupied cell: connected regions of equal (material, hot) found in
/// cell order; past [`MAX_THERMAL_NODES`] regions, one node per (material, hot) class.
fn label_nodes(grid: &MicroGrid, hot: &[bool]) -> Vec<Option<usize>> {
    let cells = grid.cells();
    let class = |i: usize| cells[i].map(|m| (m, hot[i]));
    let mut node = vec![None; MICRO_CELLS];
    let mut count = 0;
    let mut stack = Vec::new();
    for seed in 0..MICRO_CELLS {
        if node[seed].is_some() || class(seed).is_none() {
            continue;
        }
        node[seed] = Some(count);
        stack.push(seed);
        while let Some(i) = stack.pop() {
            for d in NEIGHBOURS {
                if let Some(j) = neighbour(i, d)
                    && node[j].is_none()
                    && class(j) == class(seed)
                {
                    node[j] = Some(count);
                    stack.push(j);
                }
            }
        }
        count += 1;
    }
    if count <= MAX_THERMAL_NODES {
        return node;
    }
    let mut classes: Vec<(MaterialId, bool)> = Vec::new();
    (0..MICRO_CELLS)
        .map(|i| {
            class(i).map(|c| {
                classes.iter().position(|k| *k == c).unwrap_or_else(|| {
                    classes.push(c);
                    classes.len() - 1
                })
            })
        })
        .collect()
}

impl CompiledBlackBox {
    /// Number of ports.
    pub fn port_count(&self) -> usize {
        self.port_names.len()
    }

    /// Entry `(i, j)` of the conductance matrix in siemens (0 outside it).
    pub fn conductance_s(&self, i: usize, j: usize) -> f64 {
        let p = self.port_count();
        if i < p && j < p {
            self.conductance_matrix_s[i * p + j]
        } else {
            0.0
        }
    }

    /// Resistance in ohms between ports `a` and `b` with every other port left open
    /// (infinite if they are not connected, 0 for `a == b`).
    pub fn port_to_port_resistance_ohm(&self, a: usize, b: usize) -> f64 {
        let p = self.port_count();
        if a == b || a >= p || b >= p {
            return 0.0;
        }
        // Ground b, open every other port: inject 1 A at a and solve the reduced Y for the
        // voltages of the remaining ports.
        let keep: Vec<usize> = (0..p).filter(|&k| k != b).collect();
        let n = keep.len();
        let mut m = vec![0.0; n * n];
        for (r, &i) in keep.iter().enumerate() {
            for (c, &j) in keep.iter().enumerate() {
                m[r * n + c] = self.conductance_s(i, j);
            }
        }
        let mut rhs: Vec<f64> = keep.iter().map(|&k| f64::from(u8::from(k == a))).collect();
        let row_a = keep.iter().position(|&k| k == a).unwrap_or(0);
        if self.conductance_s(a, a) <= 0.0 {
            return f64::INFINITY;
        }
        crate::micro_solve::solve_dense(&mut m, &mut rhs);
        let v = rhs[row_a];
        if v.is_finite() && v > 0.0 {
            v
        } else {
            f64::INFINITY
        }
    }

    fn hash(&self) -> u64 {
        let mut h = Fnv::new();
        h.u64(self.source_hash);
        for v in &self.conductance_matrix_s {
            h.f64(*v);
        }
        for n in &self.nodes {
            h.u16(n.material.0);
            h.u32(n.cells);
            h.u32(u32::from(n.hot_spot));
            for v in [
                n.capacity_j_per_k,
                n.surface_area_m2,
                n.emissivity,
                n.melt_temp_k.unwrap_or(-1.0),
            ] {
                h.f64(v);
            }
            for v in n.joule_matrix_s.iter().chain(&n.luminous_matrix_lm_per_v2) {
                h.f64(*v);
            }
        }
        for v in &self.node_coupling_w_per_k {
            h.f64(*v);
        }
        h.f64(self.fuse_current_a.unwrap_or(-1.0));
        h.u64(self.fuse_node.map_or(u64::MAX, |n| n as u64));
        h.f64(self.bottleneck_max_power_w);
        h.f64(self.total_mass_kg);
        h.finish()
    }
}
