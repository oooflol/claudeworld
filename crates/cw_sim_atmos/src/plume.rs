//! Sub-cell fire plume (ADR 0005, "Fire plume").
//!
//! The gas model has no momentum: it relaxes pressure at a fixed rate, so the heat a fire puts
//! into the cells next to its voxels expands outward and makes a dome. A real plume is a buoyant,
//! entraining column that rises at several m/s and is far narrower than a 0.8 m cell near its
//! source (McCaffrey 1979; Heskestad, SFPE Handbook 5th ed., ch. 2-1). This module places the
//! products and the convective part of the heat of each burning cell column up the column above
//! it instead, the way coarse-grid fire and smoke models inject a plume.
//!
//! # Model
//!
//! Per tick the fire groups its source terms by vertical cell column `(x, z)`. A column with
//! fire has a heat release rate `Q` (W, smoothed over [`SMOOTHING_S`]) and a plume state: the
//! height of its top, which grows at the McCaffrey centreline velocity (so the column builds up
//! over time instead of appearing at once) and is capped by the Briggs calm-stable rise, a fixed
//! maximum ([`MAX_PLUME_HEIGHT_M`]) and the first closed face above the fire.
//!
//! The cumulative air entrained by the plume up to a height above the base of the fire,
//! `m(z)`, is Heskestad's mass flux: in the flame, `0.0056 Q z / L`; above it
//! `0.071 Q_c^(1/3) (z - z0)^(5/3) + 0.0018 Q_c` (kg/s, kW, m), made continuous at the flame
//! tip. The products of the fire and the convective share of its heat are placed on the cells
//! of the column in proportion to the increase of `m` across each cell, widened to the plume
//! radius `b = 0.12 (z - z0)` where that exceeds a cell. The radiative share of the heat stays
//! in the cells it was released in. Oxygen is never moved: the part of a source term that
//! removes gas stays where fire takes it.
//!
//! Everything is an integer source term: the amounts are split by integer weights whose sum is
//! exact, so the plume moves products and heat and creates nothing (every element, the energy
//! and the water stay exact).

use crate::config::AmbientConfig;
use crate::gas::SLOTS;
use crate::units::{CELL_SIZE_M, GRAVITY_M_S2, TICK_DT_S};
use std::collections::BTreeMap;

/// Share of the heat released that the plume carries (convective fraction `Q_c / Q`). Heskestad
/// (SFPE Handbook, ch. 2-1) uses 0.7 for the mass entrainment; the rest, the radiative share
/// (0.2 to 0.4 for wood fires, Tewarson in the SFPE Handbook), stays in the cells around the
/// burning faces where the heat warms them and the fuel next to them.
pub const CONVECTIVE_FRACTION: f64 = 0.7;
/// Coefficient of the mean flame height `L = 0.235 Q^(2/5) - 1.02 D` (Heskestad 1983, `Q` in kW,
/// `L` and `D` in m).
pub const FLAME_HEIGHT_COEFFICIENT: f64 = 0.235;
/// The footprint term of the flame height and of the virtual origin (Heskestad 1983).
pub const FLAME_HEIGHT_DIAMETER_COEFFICIENT: f64 = 1.02;
/// Coefficient of the virtual origin `z0 = 0.083 Q^(2/5) - 1.02 D` (Heskestad 1983).
pub const VIRTUAL_ORIGIN_COEFFICIENT: f64 = 0.083;
/// Entrainment in the flame: `m = 0.0056 Q z / L` kg/s (Heskestad, SFPE ch. 2-1, eq. 2-16, `Q`
/// in kW).
pub const FLAME_ENTRAINMENT: f64 = 0.0056;
/// Entrainment above the flame: `m = 0.071 Q_c^(1/3) (z - z0)^(5/3) + 0.0018 Q_c` kg/s
/// (Heskestad; Q_c in kW). First coefficient.
pub const PLUME_ENTRAINMENT: f64 = 0.071;
/// Second coefficient of the entrainment above the flame.
pub const PLUME_ENTRAINMENT_OFFSET: f64 = 0.0018;
/// Plume radius `b = 0.12 (z - z0)` (Heskestad; the factor `sqrt(T0 / T_inf)` of the original
/// is 1.1 to 1.5 and is left out: the weights are a top hat, not a Gaussian).
pub const PLUME_RADIUS_COEFFICIENT: f64 = 0.12;
/// McCaffrey (1979) centreline velocity `u = k Q^(1/5) (z / Q^(2/5))^eta` (m/s, kW, m): the
/// three regions are the persistent flame (`k = 6.84`, `eta = 1/2`, up to `z / Q^(2/5) = 0.08`),
/// the intermittent flame (`k = 1.93`, `eta = 0`, up to 0.20) and the plume (`k = 1.12`,
/// `eta = -1/3`).
pub const MCCAFFREY: [(f64, f64, f64); 3] = [
    (0.08, 6.84, 0.5),
    (0.20, 1.93, 0.0),
    (f64::MAX, 1.12, -1.0 / 3.0),
];
/// Coefficient of the Briggs calm-stable plume rise `5.0 F^(1/4) s^(-3/8)` (Briggs 1975, "Plume
/// rise predictions"), `F = g Q_c / (pi c_p rho T)` the buoyancy flux and `s = (g / T) (d theta
/// / dz)` the stability parameter of the ambient profile.
pub const BRIGGS_COEFFICIENT: f64 = 5.0;
/// Specific heat of air in J/(kg K) for the buoyancy flux.
pub const AIR_CP_J_KGK: f64 = 1005.0;
/// Time constant of the smoothing of the heat release rate of a column in seconds (the burn
/// rate of single voxels fluctuates from tick to tick).
pub const SMOOTHING_S: f64 = 1.0;
/// Smallest footprint diameter `D` of a fire in m: the width of one cell column. The diameter of
/// a fire is that of the circle with the area of the columns of its connected group of burning
/// columns (8-connected), never below this floor.
pub const FOOTPRINT_DIAMETER_M: f64 = CELL_SIZE_M;
/// Smallest height of the top of a new plume above the base of the fire in m (half a cell).
pub const MIN_TOP_M: f64 = 0.4;
/// Highest the plume is carried in m above the base of the fire, whatever the stratification
/// allows (Briggs gives 260 m for 1 MW in the standard atmosphere): the cost of the source terms
/// grows with the volume of the plume.
pub const MAX_PLUME_HEIGHT_M: f64 = 40.0;
/// Widest the plume gets in cells from its axis (a cell has 0.8 m: 4 cells reach `b = 3.2 m`,
/// `z = 27 m`).
pub const MAX_RADIUS_CELLS: i32 = 4;
/// Ticks after which the cells of a plume are laid out again (the top grows, the fire moves).
pub const REBUILD_TICKS: u64 = 4;
/// Ticks without fire after which the state of a column is dropped (2 s).
pub const IDLE_TICKS: u64 = 40;
/// Smallest heat release rate of a column that has a plume in W.
pub const MIN_HEAT_RELEASE_W: f64 = 20.0;
/// Bits of the integer weights of the cells of a plume (the weights of a plume sum to 2^24).
const WEIGHT_BITS: u32 = 24;

/// Window statics as the CPU keeps them: gas voxels and open face areas per cell.
#[derive(Clone, Copy)]
pub struct Statics<'a> {
    /// Per slot the two static words (gas voxels and the open areas of the -x, -y, -z faces;
    /// the open areas of the +x, +y, +z faces).
    pub words: &'a [[u32; 2]],
    /// Window size in cells.
    pub dims: [i32; 3],
    /// Absolute coordinates of the first cell of the window.
    pub origin: [i32; 3],
}

impl Statics<'_> {
    fn slot(&self, c: [i32; 3]) -> Option<usize> {
        if !(0..3).all(|a| c[a] >= self.origin[a] && c[a] < self.origin[a] + self.dims[a]) {
            return None;
        }
        let g = [0, 1, 2].map(|a| c[a].rem_euclid(self.dims[a]) as usize);
        Some((g[2] * self.dims[1] as usize + g[1]) * self.dims[0] as usize + g[0])
    }

    /// Gas voxels of a cell (0 outside the window).
    pub fn gas_voxels(&self, c: [i32; 3]) -> u32 {
        self.slot(c).map_or(0, |s| self.words[s][0] & 1023)
    }

    /// Open area of the face of `c` towards `c + d` (`d` a unit step along one axis), in voxel
    /// face pairs; 0 when either cell holds no gas or `c + d` is outside the window.
    pub fn open(&self, c: [i32; 3], d: [i32; 3]) -> u32 {
        let n = [c[0] + d[0], c[1] + d[1], c[2] + d[2]];
        if self.gas_voxels(c) == 0 || self.gas_voxels(n) == 0 {
            return 0;
        }
        let axis = (0..3).find(|&a| d[a] != 0).unwrap_or(0);
        let from = if d[axis] > 0 { c } else { n };
        self.slot(from)
            .map_or(0, |s| (self.words[s][1] >> (8 * axis)) & 0xff)
    }
}

/// What the plume needs to know about the window.
pub struct PlumeEnv<'a> {
    /// Statics of the window.
    pub statics: Statics<'a>,
    /// Whether a cell has another write pending this tick (then the plume leaves it alone).
    pub pending: &'a dyn Fn([i32; 3]) -> bool,
    /// The ambient atmosphere (for the stratification).
    pub ambient: &'a AmbientConfig,
}

impl PlumeEnv<'_> {
    /// Whether the plume or the radiation may add to the cell this tick (it holds gas and no other
    /// write is pending).
    pub fn writable(&self, c: [i32; 3]) -> bool {
        self.statics.gas_voxels(c) > 0 && !(self.pending)(c)
    }
}

/// The source terms of one cell that the fire made, as the plume sees them.
#[derive(Clone, Debug)]
pub struct Source {
    /// Absolute cell coordinates.
    pub cell: [i32; 3],
    /// Products released into the cell in micromoles per species.
    pub prod: [i64; SLOTS],
    /// Heat of the reaction in mJ.
    pub heat_mj: f64,
    /// Sensible energy of the products at the temperature of the cell in mJ.
    pub sens_prod_mj: f64,
    /// Set by the plume when it took the products and the convective heat of this cell.
    pub moved: bool,
}

/// What the plume placed in one cell.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    /// Absolute cell coordinates.
    pub cell: [i32; 3],
    /// Micromoles added per species.
    pub delta: [i64; SLOTS],
    /// Energy added in mJ.
    pub energy_mj: i64,
}

/// Counters of one tick of the plume.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlumeStats {
    /// Columns with a plume.
    pub columns: u32,
    /// Cells the plume wrote to.
    pub cells: u32,
    /// Highest top of any plume above its base in m.
    pub top_m: f32,
}

/// Parameters of the correlations for one column.
#[derive(Clone, Copy, Debug)]
struct Params {
    /// Heat release rate in kW.
    q_kw: f64,
    /// Convective part in kW.
    qc_kw: f64,
    /// Mean flame height in m (may be negative: no flame).
    flame_m: f64,
    /// Virtual origin in m.
    z0_m: f64,
    /// Half the footprint diameter of the fire in m.
    source_radius_m: f64,
}

impl Params {
    fn new(q_w: f64, d: f64) -> Self {
        let q_kw = q_w * 1.0e-3;
        let q25 = q_kw.powf(0.4);
        Self {
            q_kw,
            qc_kw: q_kw * CONVECTIVE_FRACTION,
            flame_m: FLAME_HEIGHT_COEFFICIENT * q25 - FLAME_HEIGHT_DIAMETER_COEFFICIENT * d,
            z0_m: VIRTUAL_ORIGIN_COEFFICIENT * q25 - FLAME_HEIGHT_DIAMETER_COEFFICIENT * d,
            source_radius_m: d / 2.0,
        }
    }

    /// Air entrained between the base of the fire and the height `z` in kg/s.
    fn entrained(&self, z: f64) -> f64 {
        let z = z.max(0.0);
        let plume = |z: f64| {
            PLUME_ENTRAINMENT * self.qc_kw.cbrt() * (z - self.z0_m).max(0.0).powf(5.0 / 3.0)
                + PLUME_ENTRAINMENT_OFFSET * self.qc_kw
        };
        if self.flame_m > 0.0 {
            if z <= self.flame_m {
                FLAME_ENTRAINMENT * self.q_kw * z / self.flame_m
            } else {
                FLAME_ENTRAINMENT * self.q_kw + plume(z) - plume(self.flame_m)
            }
        } else {
            plume(z) - plume(0.0)
        }
    }

    /// Radius in m that the plume of one column widens to at the height `z`. Heskestad's `b`
    /// already includes the size of the source (through the virtual origin), and the columns of
    /// a fire are spread over its footprint, so the radius around each column is `b` less the
    /// part of the footprint that lies beyond the column itself; at least half a cell.
    fn radius(&self, z: f64) -> f64 {
        let b = PLUME_RADIUS_COEFFICIENT * (z - self.z0_m);
        (b - (self.source_radius_m - CELL_SIZE_M / 2.0)).max(CELL_SIZE_M / 2.0)
    }

    /// McCaffrey centreline velocity at the height `z` in m/s.
    fn velocity(&self, z: f64) -> f64 {
        let q = self.q_kw.max(1.0e-3);
        let x = z.max(1.0e-3) / q.powf(0.4);
        let (_, k, eta) = MCCAFFREY
            .iter()
            .copied()
            .find(|&(upper, _, _)| x < upper)
            .unwrap_or(MCCAFFREY[2]);
        k * q.powf(0.2) * x.powf(eta)
    }
}

/// Plume rise of the calm stable atmosphere (Briggs) in m: `5 F^(1/4) s^(-3/8)` for the
/// buoyancy flux of the convective heat `qc_w` at the altitude `alt_m`.
pub fn briggs_rise_m(ambient: &AmbientConfig, qc_w: f64, alt_m: f64) -> f64 {
    let t = (ambient.sea_level_temperature_k - ambient.lapse_k_m * alt_m).max(150.0);
    let rho = ambient.sea_level_pressure_pa / (287.05 * t);
    let f = GRAVITY_M_S2 * qc_w / (std::f64::consts::PI * AIR_CP_J_KGK * rho * t);
    // Potential temperature gradient: the lapse rate against the adiabatic one.
    let dtheta_dz = -ambient.lapse_k_m + GRAVITY_M_S2 / AIR_CP_J_KGK;
    let s = GRAVITY_M_S2 / t * dtheta_dz;
    if s <= 0.0 {
        return f64::INFINITY;
    }
    BRIGGS_COEFFICIENT * f.powf(0.25) * s.powf(-0.375)
}

/// The cells of a plume and their integer weights.
#[derive(Clone, Debug, Default)]
struct Layout {
    /// Cells in order of their coordinates and their weights (sum 2^24).
    cells: Vec<([i32; 3], u32)>,
    /// Levels of the central column that the plume reaches (0 when not built).
    levels: i32,
    /// Base cell the layout was built for.
    base_y: i32,
    /// Tick of the build.
    built: u64,
    /// Levels (cells of height) up to the top the layout was built for.
    top_levels: i32,
}

/// State of the plume of one column.
#[derive(Clone, Debug)]
struct Column {
    /// Smoothed heat release rate in W.
    q_w: f64,
    /// Height of the top in m above the base of the fire.
    top_m: f64,
    /// Last tick with fire.
    seen: u64,
    layout: Layout,
}

/// The plumes of all columns with fire (CPU state, not saved).
#[derive(Default)]
pub struct Plume {
    columns: BTreeMap<[i32; 2], Column>,
    placed: Vec<Placed>,
    scratch: Vec<([i32; 3], f64)>,
}

/// The cells of a level of the plume: the axis and the neighbours the plume widens to, reached
/// through open faces only, each with the share of the cell it covers.
fn level_cells(
    env: &PlumeEnv,
    p: &Params,
    z_mid: f64,
    axis: [i32; 3],
    out: &mut Vec<([i32; 3], f64)>,
) {
    out.clear();
    out.push((axis, 1.0));
    let r = p.radius(z_mid);
    let reach = ((r / CELL_SIZE_M).ceil() as i32 + 1).clamp(1, MAX_RADIUS_CELLS);
    if r <= CELL_SIZE_M / 2.0 {
        return;
    }
    let side = (2 * reach + 1) as usize;
    let share = |dx: i32, dz: i32| -> f64 {
        let d = f64::from(dx * dx + dz * dz).sqrt() * CELL_SIZE_M;
        ((r - d) / CELL_SIZE_M + 0.5).clamp(0.0, 1.0)
    };
    let mut seen = vec![false; side * side];
    let at = |dx: i32, dz: i32| ((dz + reach) as usize) * side + (dx + reach) as usize;
    seen[at(0, 0)] = true;
    let mut stack = vec![(0i32, 0i32)];
    while let Some((dx, dz)) = stack.pop() {
        for (sx, sz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let (nx, nz) = (dx + sx, dz + sz);
            if nx.abs() > reach || nz.abs() > reach || seen[at(nx, nz)] {
                continue;
            }
            let f = share(nx, nz);
            if f <= 0.0 {
                continue;
            }
            let from = [axis[0] + dx, axis[1], axis[2] + dz];
            if env.statics.open(from, [sx, 0, sz]) == 0 {
                continue;
            }
            seen[at(nx, nz)] = true;
            stack.push((nx, nz));
            out.push(([axis[0] + nx, axis[1], axis[2] + nz], f));
        }
    }
}

impl Plume {
    /// Plumes of columns with fire.
    pub fn columns(&self) -> usize {
        self.columns.len()
    }

    /// Forgets every plume.
    pub fn clear(&mut self) {
        self.columns.clear();
    }

    /// Takes the products and the convective heat of the sources that sit in a column with a
    /// plume and places them along the column. Returns what was placed; the sources that gave
    /// their products away are marked `moved`. `sources` is sorted by cell.
    pub fn distribute(
        &mut self,
        env: &PlumeEnv,
        tick: u64,
        sources: &mut [Source],
    ) -> (&[Placed], PlumeStats) {
        self.placed.clear();
        let mut stats = PlumeStats::default();
        let mut groups: BTreeMap<[i32; 2], Vec<usize>> = BTreeMap::new();
        for (i, s) in sources.iter().enumerate() {
            groups.entry([s.cell[0], s.cell[2]]).or_default().push(i);
        }
        // Pass 1: the heat release rate of every column with fire. A fire that burns only in
        // some ticks (it waits for air) is seen at longer intervals: its rate is what it
        // released over the time since the last tick it was seen.
        let mut elapsed: BTreeMap<[i32; 2], f64> = BTreeMap::new();
        let mut active: BTreeMap<[i32; 2], f64> = BTreeMap::new();
        for (&col, idxs) in &groups {
            let state = self.columns.entry(col).or_insert_with(|| Column {
                q_w: sources[idxs[0]].heat_mj * 1.0e-3 / TICK_DT_S,
                top_m: MIN_TOP_M,
                seen: tick.saturating_sub(1),
                layout: Layout::default(),
            });
            let elapsed_s = tick.saturating_sub(state.seen).clamp(1, IDLE_TICKS) as f64 * TICK_DT_S;
            let q_now = idxs.iter().map(|&i| sources[i].heat_mj).sum::<f64>() * 1.0e-3 / elapsed_s;
            state.seen = tick;
            state.q_w += (q_now - state.q_w) * (elapsed_s / SMOOTHING_S).min(1.0);
            elapsed.insert(col, elapsed_s);
            if state.q_w >= MIN_HEAT_RELEASE_W {
                active.insert(col, state.q_w);
            }
        }
        // The columns that touch (8-connected) are one fire: its heat release rate and the
        // diameter of the circle of its footprint set the flame height and the rise speed of
        // every column in it.
        let mut fire_of: BTreeMap<[i32; 2], (f64, f64)> = BTreeMap::new();
        for &start in active.keys() {
            if fire_of.contains_key(&start) {
                continue;
            }
            let mut members = vec![start];
            let mut stack = vec![start];
            let mut seen_here: Vec<[i32; 2]> = vec![start];
            let mut q_total = 0.0;
            while let Some(c) = stack.pop() {
                q_total += active[&c];
                for dx in -1..=1 {
                    for dz in -1..=1 {
                        let n = [c[0] + dx, c[1] + dz];
                        if active.contains_key(&n) && !seen_here.contains(&n) {
                            seen_here.push(n);
                            members.push(n);
                            stack.push(n);
                        }
                    }
                }
            }
            let area = members.len() as f64 * CELL_SIZE_M * CELL_SIZE_M;
            let d = (2.0 * (area / std::f64::consts::PI).sqrt()).max(FOOTPRINT_DIAMETER_M);
            for m in members {
                fire_of.insert(m, (q_total, d));
            }
        }
        // Pass 2: grow the plumes and place what the columns released.
        for (col, idxs) in groups {
            let Some(&(q_fire, d_fire)) = fire_of.get(&col) else {
                continue;
            };
            let elapsed_s = elapsed[&col];
            // The base of the plume is the lowest source cell that has an open face above it: a
            // cell that is closed on top (the pocket inside a pile of fuel) keeps what it got.
            let Some(first) = idxs.iter().position(|&i| {
                let c = sources[i].cell;
                env.statics.open(c, [0, 1, 0]) > 0
            }) else {
                continue;
            };
            let idxs = &idxs[first..];
            let base_cell_y = sources[idxs[0]].cell[1];
            let top_acc_level = sources[idxs[idxs.len() - 1]].cell[1] - base_cell_y;
            let base_m = f64::from(base_cell_y) * CELL_SIZE_M;
            let Some(state) = self.columns.get_mut(&col) else {
                continue;
            };
            let p = Params::new(q_fire, d_fire);
            // The top grows at the centreline velocity and never ends below the fire itself.
            let alt = base_m - env.ambient.sea_level_y_m;
            let cap = briggs_rise_m(env.ambient, p.qc_kw * 1.0e3, alt).min(MAX_PLUME_HEIGHT_M);
            let floor = (f64::from(top_acc_level) + 1.0) * CELL_SIZE_M;
            state.top_m = (state.top_m.max(floor).max(MIN_TOP_M)
                + p.velocity(state.top_m.max(MIN_TOP_M)) * elapsed_s)
                .min(cap.max(floor));
            let top_levels = (state.top_m / CELL_SIZE_M).ceil() as i32;
            let stale = state.layout.levels == 0
                || state.layout.base_y != base_cell_y
                || state.layout.top_levels != top_levels
                || tick.saturating_sub(state.layout.built) >= REBUILD_TICKS;
            if stale {
                state.layout = build_layout(
                    env,
                    &p,
                    [col[0], base_cell_y, col[1]],
                    state.top_m,
                    tick,
                    &mut self.scratch,
                );
            }
            let layout = &state.layout;
            stats.columns += 1;
            stats.top_m = stats.top_m.max(state.top_m as f32);
            if layout.cells.len() <= 1 {
                continue;
            }
            // What the sources that the plume reaches give.
            let mut prod = [0i64; SLOTS];
            let mut heat = 0.0f64;
            let mut any = false;
            for &i in idxs {
                let s = &mut sources[i];
                if s.cell[1] - base_cell_y >= layout.levels {
                    continue;
                }
                for (t, &v) in prod.iter_mut().zip(&s.prod) {
                    *t += v;
                }
                heat += CONVECTIVE_FRACTION * s.heat_mj + s.sens_prod_mj;
                s.moved = true;
                any = true;
            }
            if !any {
                continue;
            }
            let energy = heat.round() as i64;
            let base = layout.cells[0].0;
            // Share out along the cumulative integer weights. The rounding of each cumulative
            // share is dithered by a hash of the tick and the column (deterministic), so that
            // a small amount lands on the cells in proportion to their weights instead of all
            // in the first cell; the shares still add up to the amount exactly.
            let seed = (tick << 20) ^ ((col[0] as u64 & 0x3ff) << 10) ^ (col[1] as u64 & 0x3ff);
            let mut dither = [0u64; SLOTS + 1];
            for (k, d) in dither.iter_mut().enumerate() {
                *d = splitmix(seed.wrapping_add((k as u64) << 40)) >> (64 - WEIGHT_BITS);
            }
            let mut cum_w = 0u64;
            let mut prev = [0i64; SLOTS + 1];
            let mut base_share = ([0i64; SLOTS], 0i64);
            let first = self.placed.len();
            for &(cell, w) in &layout.cells {
                cum_w += u64::from(w);
                let mut d = [0i64; SLOTS];
                let mut e = 0i64;
                let mut nonzero = false;
                for k in 0..=SLOTS {
                    let total = if k < SLOTS { prod[k] } else { energy };
                    if total == 0 {
                        continue;
                    }
                    // Small totals (nearly always) fit 64 bits: `total` below 2^38 times a weight
                    // of at most 2^24.
                    let cum = if total.unsigned_abs() < (1 << 38) {
                        (total * cum_w as i64 + dither[k] as i64) >> WEIGHT_BITS
                    } else {
                        ((i128::from(total) * i128::from(cum_w) + i128::from(dither[k]))
                            >> WEIGHT_BITS) as i64
                    };
                    let part = cum - prev[k];
                    prev[k] = cum;
                    if k < SLOTS {
                        d[k] = part;
                    } else {
                        e = part;
                    }
                    nonzero |= part != 0;
                }
                if cell == base || !env.writable(cell) {
                    for (b, &v) in base_share.0.iter_mut().zip(&d) {
                        *b += v;
                    }
                    base_share.1 += e;
                } else if nonzero {
                    self.placed.push(Placed {
                        cell,
                        delta: d,
                        energy_mj: e,
                    });
                }
            }
            self.placed.push(Placed {
                cell: base,
                delta: base_share.0,
                energy_mj: base_share.1,
            });
            stats.cells += (self.placed.len() - first) as u32;
        }
        self.columns
            .retain(|_, c| tick.saturating_sub(c.seen) <= IDLE_TICKS);
        (&self.placed, stats)
    }
}

/// SplitMix64: a fixed integer hash for the dither of the shares.
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Lays out the cells of a plume: the levels of the axis that the top reaches without crossing a
/// closed face, the cells each level widens to, and integer weights from the entrained air.
fn build_layout(
    env: &PlumeEnv,
    p: &Params,
    base: [i32; 3],
    top_m: f64,
    tick: u64,
    scratch: &mut Vec<([i32; 3], f64)>,
) -> Layout {
    let mut cells: Vec<([i32; 3], f64)> = Vec::new();
    let mut levels = 0;
    loop {
        let z_lo = f64::from(levels) * CELL_SIZE_M;
        if z_lo >= top_m {
            break;
        }
        let axis = [base[0], base[1] + levels, base[2]];
        if levels > 0 {
            // The plume goes up through open faces only (a ceiling stops it).
            let below = [axis[0], axis[1] - 1, axis[2]];
            if env.statics.open(below, [0, 1, 0]) == 0 {
                break;
            }
        } else if env.statics.gas_voxels(axis) == 0 {
            break;
        }
        let z_hi = (z_lo + CELL_SIZE_M).min(top_m);
        let w = p.entrained(z_hi) - p.entrained(z_lo);
        level_cells(env, p, 0.5 * (z_lo + z_hi), axis, scratch);
        let total: f64 = scratch.iter().map(|c| c.1).sum();
        for &(c, f) in scratch.iter() {
            cells.push((c, w * f / total));
        }
        levels += 1;
    }
    // Several levels never share a cell, but keep the order deterministic.
    cells.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let sum: f64 = cells.iter().map(|c| c.1).sum();
    let mut out: Vec<([i32; 3], u32)> = Vec::with_capacity(cells.len());
    let one = f64::from(1u32 << WEIGHT_BITS);
    let mut given = 0u64;
    if sum > 0.0 {
        for &(c, w) in &cells {
            let v = (w / sum * one).floor() as u32;
            given += u64::from(v);
            out.push((c, v));
        }
    } else {
        out.extend(cells.iter().map(|&(c, _)| (c, 0)));
    }
    // The base cell comes first and takes the remainder of the rounding.
    if let Some(i) = out.iter().position(|c| c.0 == base) {
        let rest = (1u64 << WEIGHT_BITS) - given;
        out[i].1 += rest as u32;
        out.swap(0, i);
    }
    Layout {
        cells: out,
        levels,
        base_y: base[1],
        built: tick,
        top_levels: (top_m / CELL_SIZE_M).ceil() as i32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flame_height_and_velocity_of_one_megawatt() {
        let p = Params::new(1.0e6, 0.8);
        // 0.235 * 1000^0.4 - 1.02 * 0.8 = 2.9 m
        assert!((p.flame_m - 2.90).abs() < 0.05, "{}", p.flame_m);
        // McCaffrey at 5 m: x = 5 / 1000^0.4 = 0.316, 1.12 * 3.98 * 0.316^(-1/3) = 6.5 m/s
        assert!((p.velocity(5.0) - 6.5).abs() < 0.2, "{}", p.velocity(5.0));
        // continuity of the three regions
        let q25 = p.q_kw.powf(0.4);
        let a = p.velocity(0.08 * q25 * 0.999);
        let b = p.velocity(0.08 * q25 * 1.001);
        assert!((a - b).abs() < 0.05 * a);
        // the entrained air grows with height and is continuous at the flame tip
        let m = |z: f64| p.entrained(z);
        assert!(m(1.0) < m(2.0) && m(2.0) < p.entrained(5.0));
        assert!((m(p.flame_m - 1e-6) - m(p.flame_m + 1e-6)).abs() < 1e-3);
    }

    #[test]
    fn briggs_rise_of_one_megawatt_in_the_standard_atmosphere() {
        let a = AmbientConfig::default();
        let h = briggs_rise_m(&a, 0.7e6, 0.0);
        assert!(h > 100.0 && h < 400.0, "{h}");
        // an isothermal atmosphere is more stable than the standard one only by the lapse term
        let iso = AmbientConfig {
            lapse_k_m: 0.0,
            ..AmbientConfig::default()
        };
        assert!(briggs_rise_m(&iso, 0.7e6, 0.0) < h);
    }

    /// A window of 16 x 16 x 16 cells, all gas, all faces open, except a closed ceiling above
    /// level `ceiling` (a face of 0 area between `ceiling` and `ceiling + 1`, no gas above).
    fn room(ceiling: i32) -> Vec<[u32; 2]> {
        let mut words = Vec::new();
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    let _ = (x, z);
                    let gas = if y <= ceiling { 512 } else { 0 };
                    let up = if y < ceiling { 64 } else { 0 };
                    words.push([gas, 64 | (up << 8) | (64 << 16)]);
                }
            }
        }
        words
    }

    #[test]
    fn the_plume_conserves_what_it_moves_and_stays_under_the_ceiling() {
        let words = room(9);
        let ambient = AmbientConfig::default();
        let pending = |_: [i32; 3]| false;
        let env = PlumeEnv {
            statics: Statics {
                words: &words,
                dims: [16, 16, 16],
                origin: [0, 0, 0],
            },
            pending: &pending,
            ambient: &ambient,
        };
        let mut plume = Plume::default();
        let mut soot_by_level = [0i64; 16];
        let mut total_in = 0i64;
        let mut total_out = 0i64;
        let mut energy_in = 0i64;
        let mut energy_out = 0i64;
        for tick in 0..400u64 {
            let mut prod = [0i64; SLOTS];
            prod[2] = 1_000;
            let mut sources = vec![Source {
                cell: [8, 2, 8],
                prod,
                heat_mj: 1.0e6 * 20.0e3 * TICK_DT_S * 1.0e-3,
                sens_prod_mj: 5.0e3,
                moved: false,
            }];
            total_in += 1_000;
            energy_in += (CONVECTIVE_FRACTION * sources[0].heat_mj + 5.0e3).round() as i64;
            let (placed, _) = plume.distribute(&env, tick, &mut sources);
            assert!(sources[0].moved);
            for p in placed {
                assert!(
                    p.cell[1] >= 2 && p.cell[1] <= 9,
                    "placed in level {}",
                    p.cell[1]
                );
                soot_by_level[p.cell[1] as usize] += p.delta[2];
                total_out += p.delta[2];
                energy_out += p.energy_mj;
            }
        }
        assert_eq!(total_in, total_out);
        assert!(
            (energy_in - energy_out).abs() <= 1,
            "{energy_in} {energy_out}"
        );
        // Most of it is in the upper half of the column that it can reach.
        let upper: i64 = soot_by_level[6..=9].iter().sum();
        assert!(upper * 10 > total_out * 5, "{soot_by_level:?}");
        eprintln!("{soot_by_level:?}");
    }

    #[test]
    fn the_injection_of_a_square_fire_is_not_hollow() {
        let words = room(15);
        let ambient = AmbientConfig::default();
        let pending = |_: [i32; 3]| false;
        let env = PlumeEnv {
            statics: Statics {
                words: &words,
                dims: [16, 16, 16],
                origin: [0, 0, 0],
            },
            pending: &pending,
            ambient: &ambient,
        };
        let mut plume = Plume::default();
        let mut by_column = std::collections::BTreeMap::<[i32; 2], i64>::new();
        for tick in 0..200u64 {
            let mut sources = Vec::new();
            for x in 7..10 {
                for z in 7..10 {
                    let mut prod = [0i64; SLOTS];
                    prod[2] = 1_000;
                    sources.push(Source {
                        cell: [x, 2, z],
                        prod,
                        heat_mj: 7.0e4,
                        sens_prod_mj: 0.0,
                        moved: false,
                    });
                }
            }
            let (placed, _) = plume.distribute(&env, tick, &mut sources);
            for p in placed.iter().filter(|p| (4..8).contains(&(p.cell[1] - 2))) {
                *by_column.entry([p.cell[0], p.cell[2]]).or_default() += p.delta[2];
            }
        }
        let centre = by_column[&[8, 8]];
        let edge = by_column[&[7, 8]];
        eprintln!("soot per column at levels 2 to 5 above the base: centre {centre}, edge {edge}");
        assert!(centre >= edge);
    }
}
