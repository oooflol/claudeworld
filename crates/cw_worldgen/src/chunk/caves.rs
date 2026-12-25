//! The cave network: winding tunnels, chambers and cliff grottoes carved into the rock of a chunk.
//!
//! A tunnel runs along the line where the zero surfaces of two smooth 3D noise fields `n1`, `n2`
//! cross, both sampled at a horizontally domain-warped, vertically squashed and slowly
//! wandering position, so the passages wind through hillsides and bedrock. A voxel is inside
//! when its distance to that line is below the radius. The distance comes from the two fields
//! linearised with their gradients `g1`, `g2` (the offset `d = a g1 + b g2` from the line with
//! `G (a, b) = (n1, n2)`, `G` the Gram matrix of the gradients), so passages are round tubes of
//! the configured radius wherever the surfaces cross, not the thin ribbons `n1^2 + n2^2 < r^2`
//! gives where they meet at a shallow angle. Distances are measured with vertical offsets scaled
//! by `1 / height_ratio`, so the tubes are wider than high, and the offset gives the height of a
//! voxel above the axis directly: below `(1 - 2 floor_fill)` of the vertical radius the rock
//! stays, so every passage has a flat, walkable floor. A third field widens the passages into
//! chambers and the host rock scales the radius (by material and tag, from `geology.ron`).
//!
//! Every field is sampled on a lattice at absolute world positions (gradients by central
//! differences between lattice nodes) and interpolated, so each voxel is a pure function of its
//! position and neighbouring chunks agree on their borders.
//!
//! Where caves may go is decided per column: under flat ground a cave stays `roof_m` below the
//! lowest ground within two plan cells and closes in a rounded dome over `taper_m`; on steep
//! rocky slopes and cliff faces the limit relaxes to the base of the soil (plus a little rock
//! under any soil), so tunnels break out as cave mouths. Near open water a band from below the
//! bed to above the water surface stays solid, and caves below the water table are flooded
//! (except in mouth columns, where the water would hang in the face).

use super::{CS, Column};
use crate::data::CaveConfig;
use crate::noise::{Fractal, simplex, smoothstep, stream};
use crate::plan::WorldPlan;
use cw_core::consts::{BRICK_SIZE, CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::Voxel;
use fastnoise_lite::FastNoiseLite;
use rayon::prelude::*;

/// Lattice spacing of the cave fields in voxels (one brick, 0.8 m).
const STEP: usize = BRICK_SIZE as usize;
/// Lattice nodes per axis: the chunk including its far border plus one node on each side for
/// the central differences.
const NL: usize = CS / STEP + 3;
/// Smallest sine of the crossing angle of the two zero surfaces used in the distance: where they
/// run nearly parallel the passage narrows instead of spreading into a wide slab.
const MIN_CROSSING_SINE: f32 = 0.35;

/// Where caves may be carved in one voxel column.
#[derive(Clone, Copy, Debug)]
pub(super) struct CaveColumn {
    /// Highest point (m) a cave may reach.
    top_m: f32,
    /// Height (m) below `top_m` over which passages close in a dome (0: cut flat).
    taper_m: f32,
    /// Heights (m) kept solid near open water, `(low, high)`; empty when `low >= high`.
    water_band: (f32, f32),
    /// Highest voxel index of the water table (caves up to it are flooded).
    groundwater_j: i32,
    /// A cave mouth column: flooded voxels are left solid (the water would hang in the face).
    mouth: bool,
}

impl CaveColumn {
    /// The highest voxel index a cave may reach in this column.
    pub(super) fn top_j(&self) -> i32 {
        (self.top_m / VOXEL_SIZE_M - 0.5).floor() as i32
    }
}

/// The resolved cave network of a world.
pub(super) struct Caves {
    tunnel_a: FastNoiseLite,
    tunnel_b: FastNoiseLite,
    chamber: FastNoiseLite,
    warp_x: FastNoiseLite,
    warp_z: FastNoiseLite,
    wander: FastNoiseLite,
    /// Nominal horizontal passage radius (m).
    radius_m: f32,
    vertical_scale: f32,
    /// Vertical metric scale of the cross section (`1 / height_ratio`).
    section_scale: f32,
    vertical_amplitude_m: f32,
    warp_m: f32,
    chamber_threshold: f32,
    chamber_scale: f32,
    /// Height of the floor below the axis as a share of the (vertically scaled) radius.
    floor_drop: f32,
    /// Radius factor by material index (0: never carved).
    factor: Vec<f32>,
    /// Largest radius scale of any voxel (material factor times chamber scale).
    max_scale: f32,
    /// Per plan cell: roof limit under flat ground, water band and water table (m).
    ceiling_m: Vec<f32>,
    water_band: Vec<(f32, f32)>,
    groundwater_m: Vec<f32>,
    cells: (usize, usize),
    cell_m: f32,
    taper_m: f32,
    mouth_slope: (f32, f32),
    mouth_cliff_mask: (f32, f32),
    mouth_soil_rock_m: f32,
}

impl Caves {
    /// Resolves the configuration against the registry and derives the per plan cell limits.
    pub(super) fn new(plan: &WorldPlan, cfg: &CaveConfig, registry: &MaterialRegistry) -> Self {
        let seed = plan.config().seed;
        let noise = |s: u64, f: f32| simplex(seed, s, f, Fractal::None, 1);
        let factor: Vec<f32> = registry
            .iter()
            .map(|(_, m)| {
                if m.phase != Phase::Solid {
                    return 0.0;
                }
                if let Some((_, f)) = cfg.factors.iter().find(|(n, _)| *n == m.name) {
                    return *f;
                }
                cfg.tag_factors
                    .iter()
                    .filter(|(t, _)| m.tags.contains(t))
                    .map(|(_, f)| *f)
                    .reduce(f32::max)
                    .unwrap_or(cfg.default_factor)
            })
            .collect();
        let max_factor = factor.iter().copied().fold(0.0f32, f32::max);
        Self {
            tunnel_a: noise(stream::CAVE_A, cfg.frequency_per_m),
            tunnel_b: noise(stream::CAVE_B, cfg.frequency_per_m),
            chamber: noise(stream::CAVE_WIDTH, cfg.chamber_frequency_per_m),
            warp_x: noise(stream::CAVE_WARP_X, cfg.warp_frequency_per_m),
            warp_z: noise(stream::CAVE_WARP_Z, cfg.warp_frequency_per_m),
            wander: noise(stream::CAVE_WANDER, cfg.vertical_frequency_per_m),
            radius_m: cfg.radius_m,
            vertical_scale: cfg.vertical_scale,
            section_scale: 1.0 / cfg.height_ratio,
            vertical_amplitude_m: cfg.vertical_amplitude_m,
            warp_m: cfg.warp_m,
            chamber_threshold: cfg.chamber_threshold,
            chamber_scale: cfg.chamber_scale,
            floor_drop: 1.0 - 2.0 * cfg.floor_fill,
            factor,
            max_scale: max_factor * cfg.chamber_scale,
            ceiling_m: cover_ceiling(plan, cfg.roof_m),
            water_band: water_band(plan, cfg),
            groundwater_m: groundwater_table(plan, cfg.groundwater.gradient),
            cells: plan.cells(),
            cell_m: plan.config().plan_cell_m,
            taper_m: cfg.taper_m,
            mouth_slope: cfg.mouth_slope,
            mouth_cliff_mask: cfg.mouth_cliff_mask,
            mouth_soil_rock_m: cfg.mouth_soil_rock_m,
        }
    }

    /// The cave limits of the column at `(x_m, z_m)` with surface `h_m`, `soil_m` of soil on top
    /// of the rock, plan `slope` and cliff `mask`; `wet` columns lie under open water.
    pub(super) fn column(&self, at: ColumnSite) -> CaveColumn {
        let (w, h) = self.cells;
        let ci = ((at.x_m / self.cell_m).max(0.0) as usize).min(w - 1);
        let cj = ((at.z_m / self.cell_m).max(0.0) as usize).min(h - 1);
        let c = cj * w + ci;
        let cover = self.ceiling_m[c];
        let steep = if at.wet {
            0.0
        } else {
            smoothstep(self.mouth_slope.0, self.mouth_slope.1, at.slope).max(smoothstep(
                self.mouth_cliff_mask.0,
                self.mouth_cliff_mask.1,
                at.cliff_mask,
            ))
        };
        let soil_rock = if at.soil_m > 0.02 {
            self.mouth_soil_rock_m
        } else {
            0.0
        };
        let relaxed = at.h_m - at.soil_m - soil_rock;
        CaveColumn {
            top_m: cover + (relaxed - cover).max(0.0) * steep,
            taper_m: self.taper_m * (1.0 - steep),
            water_band: self.water_band[c],
            groundwater_j: (self.groundwater_m[c] / VOXEL_SIZE_M - 0.5).floor() as i32,
            mouth: steep > 0.0,
        }
    }

    /// Carves the caves of the chunk at `pos` into `buf` (laid out `[z][x][y]`), flooding them
    /// with `water` below the water table. Only voxels whose material has a radius factor are
    /// touched (rock and ore, never soil, water or air).
    pub(super) fn carve(&self, pos: ChunkPos, columns: &[Column], buf: &mut [Voxel], water: Voxel) {
        let lat = Lattice::fill(self, pos);
        let base_j = pos.0.y * CHUNK_SIZE;
        let max_r = self.radius_m * self.max_scale;
        let nb = CS / STEP;
        for bz in 0..nb {
            for by in 0..nb {
                for bx in 0..nb {
                    if !lat.may_hold_passage(bx, by, bz, max_r) {
                        continue;
                    }
                    self.carve_brick(&lat, (bx, by, bz), base_j, columns, buf, water);
                }
            }
        }
    }

    fn carve_brick(
        &self,
        lat: &Lattice,
        (bx, by, bz): (usize, usize, usize),
        base_j: i32,
        columns: &[Column],
        buf: &mut [Voxel],
        water: Voxel,
    ) {
        // Per voxel, both fields must come within `|g| r` of zero before the full sample (the
        // gradients only shrink in the scaled metric when `section_scale >= 1`).
        let (g1_max, g2_max, w_max) = lat.brick_bounds(bx, by, bz);
        let metric = 1.0f32.max(1.0 / self.section_scale);
        let (k1, k2) = (
            g1_max * metric * self.radius_m * w_max,
            g2_max * metric * self.radius_m * w_max,
        );
        for lz in bz * STEP..(bz + 1) * STEP {
            for lx in bx * STEP..(bx + 1) * STEP {
                let cc = &columns[lz * CS + lx].cave;
                for ly in by * STEP..(by + 1) * STEP {
                    let j = base_j + ly as i32;
                    let y_m = (j as f32 + 0.5) * VOXEL_SIZE_M;
                    if y_m > cc.top_m {
                        break;
                    }
                    if cc.water_band.0 < y_m && y_m < cc.water_band.1 {
                        continue;
                    }
                    let slot = &mut buf[(lz * CS + lx) * CS + ly];
                    let f = self
                        .factor
                        .get(slot.material().index())
                        .copied()
                        .unwrap_or(0.0);
                    if f <= 0.0 {
                        continue;
                    }
                    let c = lat.corners(lx, ly, lz);
                    let n1 = lat.field(&lat.a, &c);
                    if n1 * n1 >= (k1 * f) * (k1 * f) {
                        continue;
                    }
                    let n2 = lat.field(&lat.b, &c);
                    if n2 * n2 >= (k2 * f) * (k2 * f) {
                        continue;
                    }
                    let s = lat.sample(&c, n1, n2);
                    let r = self.radius_m * s.w * f;
                    let Some((d2, dy)) = s.offset(self.section_scale, r) else {
                        continue;
                    };
                    let taper = if cc.taper_m > 0.0 {
                        let t = ((cc.top_m - y_m) / cc.taper_m).min(1.0);
                        t * (2.0 - t)
                    } else {
                        1.0
                    };
                    // Inside the (tapered) tube and above its flat floor.
                    if d2 >= r * r * taper || dy < -self.floor_drop * r {
                        continue;
                    }
                    if j <= cc.groundwater_j {
                        if !cc.mouth {
                            *slot = water;
                        }
                    } else {
                        *slot = Voxel::AIR;
                    }
                }
            }
        }
    }
}

/// What [`Caves::column`] needs to know about a column.
pub(super) struct ColumnSite {
    /// Column centre (m).
    pub x_m: f32,
    /// Column centre (m).
    pub z_m: f32,
    /// Surface height (m).
    pub h_m: f32,
    /// Soil depth on top of the rock (m).
    pub soil_m: f32,
    /// Plan slope.
    pub slope: f32,
    /// Cliff mask in `[0, 1]`.
    pub cliff_mask: f32,
    /// Under open water.
    pub wet: bool,
}

/// The cave fields of one chunk at the lattice nodes (`NL^3`, node `(i, j, k)` at chunk voxel
/// `((i - 1) STEP, (j - 1) STEP, (k - 1) STEP)`): the two tunnel fields, the chamber radius scale
/// and the gradients of the tunnel fields (per metre, central differences; zero on the outer
/// ring, which only feeds the differences).
struct Lattice {
    a: Vec<f32>,
    b: Vec<f32>,
    w: Vec<f32>,
    ga: Vec<[f32; 3]>,
    gb: Vec<[f32; 3]>,
}

/// The cave fields interpolated at one voxel.
struct Sample {
    n1: f32,
    n2: f32,
    w: f32,
    g1: [f32; 3],
    g2: [f32; 3],
}

impl Sample {
    /// Squared distance (m^2, vertical offsets scaled by `vs`) from the tunnel axis and the
    /// scaled height above it, of the two fields linearised here, if the voxel lies within `r`
    /// of both zero surfaces (where the surfaces run nearly parallel, the linearised crossing
    /// line is far away and the distance formula alone would carve slabs wherever `n1 = n2`).
    fn offset(&self, vs: f32, r: f32) -> Option<(f32, f32)> {
        // Gradients in the scaled space (y' = vs y).
        let g1 = [self.g1[0], self.g1[1] / vs, self.g1[2]];
        let g2 = [self.g2[0], self.g2[1] / vs, self.g2[2]];
        let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let (g11, g22, g12) = (dot(g1, g1), dot(g2, g2), dot(g1, g2));
        if self.n1 * self.n1 >= g11 * r * r || self.n2 * self.n2 >= g22 * r * r {
            return None;
        }
        let det = (g11 * g22 - g12 * g12).max(MIN_CROSSING_SINE * MIN_CROSSING_SINE * g11 * g22);
        if det <= 0.0 {
            return None;
        }
        // Offset d = a g1 + b g2 with g1.d = n1 and g2.d = n2.
        let a = (g22 * self.n1 - g12 * self.n2) / det;
        let b = (g11 * self.n2 - g12 * self.n1) / det;
        let d2 = a * self.n1 + b * self.n2;
        Some((d2, a * g1[1] + b * g2[1]))
    }
}

impl Lattice {
    fn fill(c: &Caves, pos: ChunkPos) -> Self {
        let len = NL * NL * NL;
        let mut lat = Self {
            a: vec![0.0; len],
            b: vec![0.0; len],
            w: vec![1.0; len],
            ga: vec![[0.0; 3]; len],
            gb: vec![[0.0; 3]; len],
        };
        let o = pos.0 * CHUNK_SIZE;
        let node_m =
            |o: i32, k: usize| (o as f32 + ((k as f32) - 1.0) * STEP as f32) * VOXEL_SIZE_M;
        for k in 0..NL {
            let z = node_m(o.z, k);
            for i in 0..NL {
                let x = node_m(o.x, i);
                let lift = c.vertical_amplitude_m * c.wander.get_noise_2d(x, z);
                for jy in 0..NL {
                    let y = node_m(o.y, jy);
                    let wx = x + c.warp_m * c.warp_x.get_noise_3d(x, y, z);
                    let wz = z + c.warp_m * c.warp_z.get_noise_3d(x, y, z);
                    let wy = (y + lift) * c.vertical_scale;
                    let n = idx(i, jy, k);
                    lat.a[n] = c.tunnel_a.get_noise_3d(wx, wy, wz);
                    lat.b[n] = c.tunnel_b.get_noise_3d(wx, wy, wz);
                    let ch = c.chamber.get_noise_3d(x, y, z);
                    lat.w[n] =
                        1.0 + (c.chamber_scale - 1.0) * smoothstep(c.chamber_threshold, 1.0, ch);
                }
            }
        }
        let inv = 1.0 / (2.0 * STEP as f32 * VOXEL_SIZE_M);
        for k in 1..NL - 1 {
            for j in 1..NL - 1 {
                for i in 1..NL - 1 {
                    let grad = |f: &[f32]| {
                        [
                            (f[idx(i + 1, j, k)] - f[idx(i - 1, j, k)]) * inv,
                            (f[idx(i, j + 1, k)] - f[idx(i, j - 1, k)]) * inv,
                            (f[idx(i, j, k + 1)] - f[idx(i, j, k - 1)]) * inv,
                        ]
                    };
                    lat.ga[idx(i, j, k)] = grad(&lat.a);
                    lat.gb[idx(i, j, k)] = grad(&lat.b);
                }
            }
        }
        lat
    }

    /// Whether any voxel of lattice cell `(i, j, k)` (chunk brick coordinates) can lie within
    /// `r` metres of a tunnel axis: each field must come within `|g| r` of zero somewhere in the
    /// cell (trilinear values stay within the range of the corner nodes).
    fn may_hold_passage(&self, i: usize, j: usize, k: usize, r: f32) -> bool {
        let reach = |f: &[f32], g: &[[f32; 3]]| {
            let (mut lo, mut hi, mut gmax) = (f32::MAX, f32::MIN, 0.0f32);
            for c in 0..8 {
                let n = idx(i + 1 + (c & 1), j + 1 + ((c >> 1) & 1), k + 1 + (c >> 2));
                lo = lo.min(f[n]);
                hi = hi.max(f[n]);
                let v = g[n];
                gmax = gmax.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
            }
            let gap = if lo > 0.0 {
                lo
            } else if hi < 0.0 {
                -hi
            } else {
                0.0
            };
            gap < gmax * r
        };
        reach(&self.a, &self.ga) && reach(&self.b, &self.gb)
    }

    /// Largest gradient magnitude of each tunnel field and largest chamber scale over the corner
    /// nodes of lattice cell `(i, j, k)` (chunk brick coordinates); trilinear values stay below.
    fn brick_bounds(&self, i: usize, j: usize, k: usize) -> (f32, f32, f32) {
        let (mut g1, mut g2, mut w) = (0.0f32, 0.0f32, 0.0f32);
        let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        for c in 0..8 {
            let n = idx(i + 1 + (c & 1), j + 1 + ((c >> 1) & 1), k + 1 + (c >> 2));
            g1 = g1.max(len(self.ga[n]));
            g2 = g2.max(len(self.gb[n]));
            w = w.max(self.w[n]);
        }
        (g1, g2, w)
    }

    /// The corner nodes and trilinear weights of chunk voxel `(x, y, z)`.
    #[inline]
    fn corners(&self, x: usize, y: usize, z: usize) -> Corners {
        let w = |l: usize| (l / STEP + 1, ((l % STEP) as f32 + 0.5) / STEP as f32);
        let ((xi, xt), (yi, yt), (zi, zt)) = (w(x), w(y), w(z));
        let mut out = Corners {
            node: [0; 8],
            weight: [0.0; 8],
        };
        for c in 0..8 {
            let (a, b, k) = (c & 1, (c >> 1) & 1, c >> 2);
            out.node[c] = idx(xi + a, yi + b, zi + k);
            out.weight[c] = (if a == 0 { 1.0 - xt } else { xt })
                * (if b == 0 { 1.0 - yt } else { yt })
                * (if k == 0 { 1.0 - zt } else { zt });
        }
        out
    }

    /// Field `f` interpolated at the corners `c`.
    #[inline]
    fn field(&self, f: &[f32], c: &Corners) -> f32 {
        (0..8).map(|k| c.weight[k] * f[c.node[k]]).sum()
    }

    /// All fields at the corners `c`, with the tunnel fields `n1`, `n2` already interpolated.
    fn sample(&self, c: &Corners, n1: f32, n2: f32) -> Sample {
        let mut s = Sample {
            n1,
            n2,
            w: 0.0,
            g1: [0.0; 3],
            g2: [0.0; 3],
        };
        for k in 0..8 {
            let (n, wt) = (c.node[k], c.weight[k]);
            s.w += wt * self.w[n];
            for d in 0..3 {
                s.g1[d] += wt * self.ga[n][d];
                s.g2[d] += wt * self.gb[n][d];
            }
        }
        s
    }
}

/// Corner nodes and trilinear weights of one voxel.
struct Corners {
    node: [usize; 8],
    weight: [f32; 8],
}

#[inline]
fn idx(i: usize, j: usize, k: usize) -> usize {
    (k * NL + j) * NL + i
}

/// Highest elevation (m) a cave may reach under flat ground in each plan cell: the lowest
/// terrain in the 5 x 5 neighbourhood minus the roof.
fn cover_ceiling(plan: &WorldPlan, roof_m: f32) -> Vec<f32> {
    let (w, h) = plan.cells();
    let hg = plan.height_grid();
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        for (i, o) in row.iter_mut().enumerate() {
            let mut m = f32::MAX;
            for dj in -2i64..=2 {
                for di in -2i64..=2 {
                    m = m.min(hg.at_clamped(i as i64 + di, j as i64 + dj));
                }
            }
            *o = m - roof_m;
        }
    });
    out
}

/// Per plan cell, the heights kept solid because open water lies within the reach: from the
/// lowest bed minus the water roof to the highest water surface plus the clearance (empty,
/// `(MAX, MIN)`, where no water is near).
fn water_band(plan: &WorldPlan, cfg: &CaveConfig) -> Vec<(f32, f32)> {
    let (w, h) = plan.cells();
    let (hg, wg) = (plan.height_grid(), plan.water_grid());
    let reach = (cfg.water_reach_m / plan.config().plan_cell_m).ceil() as i64;
    let mut out = vec![(f32::MAX, f32::MIN); w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        for (i, o) in row.iter_mut().enumerate() {
            for dj in -reach..=reach {
                for di in -reach..=reach {
                    let (ii, jj) = (i as i64 + di, j as i64 + dj);
                    let wl = wg.at_clamped(ii, jj);
                    if wl.is_nan() {
                        continue;
                    }
                    let bed = hg.at_clamped(ii, jj);
                    o.0 = o.0.min(bed - cfg.water_roof_m);
                    o.1 = o.1.max(wl + cfg.water_clearance_m);
                }
            }
        }
    });
    out
}

/// Water table per plan cell: the water surface itself under open water; elsewhere the lowest
/// water surface nearby plus `gradient` per metre of distance (the table rises under hills and
/// stays at the level of the valley the ground drains to; two chamfer sweeps). `f32::MIN` (no
/// table) where no water reaches, and away from open water with a zero gradient.
fn groundwater_table(plan: &WorldPlan, gradient: f32) -> Vec<f32> {
    let (w, h) = plan.cells();
    let wg = plan.water_grid();
    let wet: Vec<bool> = (0..w * h).map(|c| !wg.at(c % w, c / w).is_nan()).collect();
    let mut g: Vec<f32> = (0..w * h)
        .map(|c| {
            if wet[c] {
                wg.at(c % w, c / w)
            } else {
                f32::MAX
            }
        })
        .collect();
    if gradient > 0.0 {
        let cell = plan.config().plan_cell_m;
        let (straight, diagonal) = (gradient * cell, gradient * cell * std::f32::consts::SQRT_2);
        let relax = |g: &mut Vec<f32>, c: usize, i: i64, j: i64, rise: f32| {
            if i >= 0 && j >= 0 && (i as usize) < w && (j as usize) < h {
                let n = g[j as usize * w + i as usize];
                if n < f32::MAX {
                    g[c] = g[c].min(n + rise);
                }
            }
        };
        for j in 0..h as i64 {
            for i in 0..w as i64 {
                let c = j as usize * w + i as usize;
                if wet[c] {
                    continue;
                }
                relax(&mut g, c, i - 1, j, straight);
                relax(&mut g, c, i - 1, j - 1, diagonal);
                relax(&mut g, c, i, j - 1, straight);
                relax(&mut g, c, i + 1, j - 1, diagonal);
            }
        }
        for j in (0..h as i64).rev() {
            for i in (0..w as i64).rev() {
                let c = j as usize * w + i as usize;
                if wet[c] {
                    continue;
                }
                relax(&mut g, c, i + 1, j, straight);
                relax(&mut g, c, i + 1, j + 1, diagonal);
                relax(&mut g, c, i, j + 1, straight);
                relax(&mut g, c, i - 1, j + 1, diagonal);
            }
        }
    }
    for v in &mut g {
        if *v == f32::MAX {
            *v = f32::MIN;
        }
    }
    g
}
