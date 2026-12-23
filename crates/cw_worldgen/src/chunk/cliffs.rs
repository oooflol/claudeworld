//! Cliffs, ledges, overhangs and cut banks.
//!
//! Where the plan slope of a rock province is steep, and on the valley walls beside rivers, the
//! smooth surface `h` is remapped onto a staircase
//!
//! ```text
//! h' = L (floor(u) + S(frac(u))),     u = (h + a L n(x, z)) / L
//! ```
//!
//! with the constant step height `L` of the province (per-step variety comes from the jitter
//! `J(k)` of each step index, never from a horizontally varying `L`: `u = h / L(x, z)` would turn
//! the risers by `h grad L / L^2` off the contours and grow fins at high elevation), a noise `n` that bends the
//! riser lines, and a sharp smoothstep `S` that jumps from 0 to 1 around `frac(u) = 1/2`: flat
//! treads joined by near-vertical risers, like resistant beds standing out between weak ones.
//! The remap is blended in with a mask that grows with the slope, so gentle ground is untouched.
//!
//! The foot of each riser is undercut by a notch, a shallow recess of a metre or so in the face
//! (ledge and overhang). Its depth is limited to a fraction of the cantilever limit
//! `L_max = sqrt(sigma_t h / (3 rho g))` of the weakest rock of the province (the formula the
//! structural simulation applies, `cw_sim_structural::cantilever_l_max_m`), so the rock above
//! it carries its own weight and nothing falls when the area is first simulated.
//!
//! Everything is a pure function of the absolute position and the plan.

use crate::data::{CliffsData, GeologyData, Range};
use crate::error::WorldgenError;
use crate::grid::Grid;
use crate::noise::{Fractal, cellular, simplex, smoothstep, stream};
use crate::plan::{FLAG_RIVER, WorldPlan};
use cw_data::MaterialRegistry;
use fastnoise_lite::{CellularReturnType, FastNoiseLite};

use super::stability::GRAVITY_M_S2;

/// Distance value of cells beyond the reach of any river (keeps interpolation finite).
const FAR_M: f32 = 1.0e4;

/// A mask above which notches are carved and soil is gone.
const NOTCH_MASK: f32 = 0.85;

/// No notch is carved this close (metres) to a joint line between blocks.
const NOTCH_JOINT_CLEARANCE_M: f32 = 0.8;

/// Cliff parameters of one province, resolved.
struct ProvinceCliff {
    strength: f32,
    step_m: Range,
    /// Deepest notch the province's weakest rock allows.
    notch_cap_m: f32,
}

/// The cliff generator.
pub struct Cliffs {
    cfg: CliffsData,
    provinces: Vec<ProvinceCliff>,
    bank_notch_cap_m: f32,
    warp: FastNoiseLite,
    notch: FastNoiseLite,
    patch: FastNoiseLite,
    /// 3D noise of the per-step jitter (the y axis carries the step index).
    step_jitter: FastNoiseLite,
    /// Cellular joint blocks (value per block) and their edge distance.
    joints: FastNoiseLite,
    cracks: FastNoiseLite,
    /// Distance to the nearest wet river cell in metres.
    river_dist: Grid<f32>,
    /// Water surface height of that cell.
    river_level: Grid<f32>,
    cell_m: f32,
    sea_level_m: f32,
    max_rise_m: f32,
}

/// Result of terracing one column.
#[derive(Clone, Copy, Debug)]
pub struct Terraced {
    /// Remapped base height in metres.
    pub height_m: f32,
    /// Cliff mask in `[0, 1]`: 0 is natural ground, 1 a fully terraced face.
    pub mask: f32,
    /// The undercut under the overhang of this column (bottom, top in metres), if any.
    pub notch: Option<(f32, f32)>,
}

impl Terraced {
    /// No cliffs here.
    pub fn none(height_m: f32) -> Self {
        Self {
            height_m,
            mask: 0.0,
            notch: None,
        }
    }
}

/// `k + S(frac)`: a staircase of unit steps with risers around the half step.
#[cfg(test)]
#[inline]
fn stair(u: f32, half_width: f32) -> (f32, f32) {
    let k = u.floor();
    let f = u - k;
    (k + smoothstep(0.5 - half_width, 0.5 + half_width, f), f)
}

/// `k + J(k) + S_c(frac) (1 + J(k+1) - J(k))`: continuous at integer u (both sides equal
/// k + J(k)), monotone while |J| < 0.5, riser centred at `c` instead of 1/2. Returns the stair
/// value and the fractional part of `u`.
#[inline]
fn stair_irregular(u: f32, half_width: f32, jk: f32, jk1: f32, c: f32) -> (f32, f32) {
    let k = u.floor();
    let f = u - k;
    (
        k + jk + smoothstep(c - half_width, c + half_width, f) * (1.0 + jk1 - jk),
        f,
    )
}

/// The irregular stair of one step index: jitters and riser centre.
struct StepShape {
    jk: f32,
    jk1: f32,
    centre: f32,
}

/// Cantilever limit in metres, `sqrt(sigma_t h / (3 rho g))`.
fn cantilever_limit_m(tensile_pa: f32, thickness_m: f32, density_kg_m3: f32) -> f32 {
    (tensile_pa * thickness_m / (3.0 * density_kg_m3 * GRAVITY_M_S2)).sqrt()
}

impl Cliffs {
    /// Resolves the data, derives the river distance maps and the notch limits.
    pub fn new(
        plan: &WorldPlan,
        geology: &GeologyData,
        registry: &MaterialRegistry,
        seed: u64,
    ) -> Result<Self, WorldgenError> {
        let cfg = geology.cliffs.clone();
        let mut provinces = Vec::new();
        for prov in &geology.provinces {
            let params = cfg
                .provinces
                .iter()
                .find(|p| p.name == prov.name)
                .map_or(cfg.default, |p| p.params());
            // Weakest tensile strength / lowest density among the province's rocks.
            let mut limit = f32::MAX;
            // The thinnest step of the irregular staircase is `1 - 2 step_jitter` of the nominal one.
            let thin = 1.0 - 2.0 * cfg.step_jitter;
            let roof_m = (params.step_m.0 * thin - cfg.notch_height_m.1).max(cfg.min_roof_m);
            for (name, _) in prov.top.iter().chain(&prov.cycle) {
                limit = limit.min(Self::rock_limit(registry, name, roof_m));
            }
            limit = limit.min(Self::rock_limit(registry, &prov.basement, roof_m));
            provinces.push(ProvinceCliff {
                strength: params.strength,
                step_m: params.step_m,
                notch_cap_m: limit * cfg.overhang_safety,
            });
        }
        // Banks are cut into whatever rock the valley wall holds: use the weakest of all.
        let roof_m = (cfg.banks.step_m.0 * (1.0 - 2.0 * cfg.step_jitter) - cfg.notch_height_m.1)
            .max(cfg.min_roof_m);
        let bank_notch_cap_m = cfg.overhang_safety
            * geology
                .provinces
                .iter()
                .flat_map(|p| {
                    p.top
                        .iter()
                        .chain(&p.cycle)
                        .map(|l| l.0.as_str())
                        .chain(std::iter::once(p.basement.as_str()))
                })
                .map(|n| Self::rock_limit(registry, n, roof_m))
                .fold(f32::MAX, f32::min);

        let (river_dist, river_level) = river_maps(plan);
        let f = cfg.warp_frequency_per_m;
        Ok(Self {
            provinces,
            bank_notch_cap_m,
            warp: simplex(seed, stream::CLIFF_WARP, f, Fractal::Fbm, 2),
            notch: simplex(seed, stream::CLIFF_NOTCH, 0.35, Fractal::Fbm, 2),
            patch: simplex(
                seed,
                stream::CLIFF_PATCH,
                cfg.patch_frequency_per_m,
                Fractal::Fbm,
                2,
            ),
            step_jitter: simplex(
                seed,
                stream::CLIFF_STEP_JITTER,
                cfg.step_jitter_frequency_per_m,
                Fractal::None,
                1,
            ),
            joints: cellular(
                seed,
                stream::CLIFF_JOINTS,
                1.0 / cfg.joints.cell_m.max(0.1),
                CellularReturnType::CellValue,
                cfg.joints.cell_jitter,
            ),
            cracks: cellular(
                seed,
                stream::CLIFF_JOINT_CRACKS,
                1.0 / cfg.joints.cell_m.max(0.1),
                CellularReturnType::Distance2Sub,
                cfg.joints.cell_jitter,
            ),
            river_dist,
            river_level,
            cell_m: plan.config().plan_cell_m,
            sea_level_m: plan.config().sea_level_m,
            max_rise_m: 1.5
                * cfg
                    .provinces
                    .iter()
                    .map(|p| p.step_m.1)
                    .chain([cfg.default.step_m.1, cfg.banks.step_m.1])
                    .fold(0.0, f32::max)
                + cfg.warp_amplitude * 2.0 * cfg.default.step_m.1.max(cfg.banks.step_m.1)
                + cfg.step_jitter
                    * cfg
                        .provinces
                        .iter()
                        .map(|p| p.step_m.1)
                        .chain([cfg.default.step_m.1, cfg.banks.step_m.1])
                        .fold(0.0, f32::max)
                + cfg.joints.face_shift_m
                + cfg.joints.tread_relief_m,
            cfg,
        })
    }

    /// Jitters and riser centre of step `k` at `(x, z)`.
    fn step_shape(&self, x: f32, z: f32, k: f32) -> StepShape {
        let c = &self.cfg;
        let j = |kk: f32| {
            if c.step_jitter == 0.0 {
                0.0
            } else {
                c.step_jitter * self.step_jitter.get_noise_3d(x, kk * 97.0, z)
            }
        };
        let centre = if c.riser_jitter == 0.0 {
            0.5
        } else {
            0.5 + 0.5 * c.riser_jitter * self.step_jitter.get_noise_3d(x, k * 97.0 + 41.0, z)
        };
        StepShape {
            jk: j(k),
            jk1: j(k + 1.0),
            centre,
        }
    }

    fn rock_limit(registry: &MaterialRegistry, name: &str, roof_m: f32) -> f32 {
        let Some(m) = registry.id_of(name).and_then(|id| registry.get(id)) else {
            return 0.0;
        };
        match m.strength {
            Some(s) => cantilever_limit_m(s.tensile_pa, roof_m, m.density_kg_m3),
            None => 0.0,
        }
    }

    /// Largest distance a column can be pushed up or down by terracing (metres).
    pub fn max_rise_m(&self) -> f32 {
        self.max_rise_m
    }

    /// Steepest notch depth allowed for province `p` in metres (for tests).
    pub fn notch_cap_m(&self, province: usize) -> f32 {
        self.provinces.get(province).map_or(0.0, |p| p.notch_cap_m)
    }

    /// Terraces the smooth height `base` at `(x, z)`. `slope` is the plan slope, `near_water`
    /// in `[0, 1]` fades the effect to nothing at the water line, `province` is evaluated only
    /// when needed.
    pub fn apply(
        &self,
        x: f32,
        z: f32,
        base: f32,
        slope: f32,
        near_water: f32,
        province: impl FnOnce() -> usize,
    ) -> Terraced {
        let c = &self.cfg;
        let bank_possible = c.banks.strength > 0.0 && slope >= c.banks.slope_start;
        let cliff_possible = slope >= c.slope_start;
        if (!cliff_possible && !bank_possible) || near_water <= 0.0 {
            return Terraced::none(base);
        }
        let mut out = Terraced::none(base);
        let height_ok = smoothstep(0.0, 6.0, base - self.sea_level_m - c.min_height_above_sea_m);
        if cliff_possible && height_ok > 0.0 {
            let p = &self.provinces[province().min(self.provinces.len() - 1)];
            let patch = smoothstep(
                c.patch_threshold.0,
                c.patch_threshold.1,
                self.patch.get_noise_2d(x, z),
            );
            let mask = p.strength
                * smoothstep(c.slope_start, c.slope_full, slope)
                * height_ok
                * near_water
                * patch;
            if mask > 0.0 {
                // The stair input must not depend on a horizontally varying step height:
                // u = base / L(x, z) turns the risers by base * grad L / L^2 off the contours
                // (fins). Steps vary per index via J(k).
                let l = 0.5 * (p.step_m.0 + p.step_m.1);
                let w = self.warp.get_noise_2d(x, z);
                // Joint blocks push the riser line (in the stair input) and lift their treads.
                let joints = c.joints.enabled() && mask > c.joints.min_mask;
                let ramp = smoothstep(c.joints.min_mask, 1.0, mask);
                let block = if joints {
                    self.joints.get_noise_2d(x, z)
                } else {
                    0.0
                };
                let u =
                    (base + c.warp_amplitude * l * w + c.joints.face_shift_m * block * ramp) / l;
                let shape = self.step_shape(x, z, u.floor());
                let (s, frac) =
                    stair_irregular(u, c.riser_half_width, shape.jk, shape.jk1, shape.centre);
                let target = l * s;
                out.height_m = base + mask * (target - base);
                // Joint relief and cracks also move the tread the notch roof hangs from.
                let mut joint_delta = 0.0;
                // Distance to the nearest joint line, metres (Distance2Sub is `d2 - d1 - 1` in cells).
                let mut edge_m = f32::MAX;
                if joints {
                    edge_m = (self.cracks.get_noise_2d(x, z) + 1.0) * c.joints.cell_m;
                    let crack = (1.0 - edge_m / c.joints.crack_width_m.max(1.0e-3)).max(0.0);
                    joint_delta =
                        ramp * (c.joints.tread_relief_m * block - c.joints.crack_depth_m * crack);
                    out.height_m += joint_delta;
                }
                out.mask = mask;
                // Blocks shift the riser line abruptly across a joint: no undercut right at one.
                if mask >= NOTCH_MASK && edge_m > NOTCH_JOINT_CLEARANCE_M {
                    out.notch = self.notch_for(
                        x,
                        z,
                        frac,
                        shape.centre,
                        l * (1.0 + shape.jk1 - shape.jk),
                        slope.max(c.slope_start),
                        l * (u.floor() + shape.jk),
                        target + joint_delta.min(0.0),
                        p.notch_cap_m,
                    );
                }
            }
        }
        if bank_possible {
            let (fx, fz) = (x / self.cell_m - 0.5, z / self.cell_m - 0.5);
            let dist = self.river_dist.bilinear(fx, fz);
            if dist < c.banks.reach_m {
                let mask = c.banks.strength
                    * smoothstep(c.banks.reach_m, 0.4 * c.banks.reach_m, dist)
                    * smoothstep(c.banks.slope_start, c.banks.slope_full, slope)
                    * near_water;
                let ref_m = self.river_level.bilinear(fx, fz) + c.banks.freeboard_m;
                if mask > 0.0 && out.height_m > ref_m {
                    // Province-constant step, as for cliffs: (h - ref) grad L / L^2 bends risers.
                    let l = 0.5 * (c.banks.step_m.0 + c.banks.step_m.1);
                    let w = self.warp.get_noise_2d(x - 53.0, z + 29.0);
                    let u = (out.height_m - ref_m + c.warp_amplitude * l * w) / l;
                    let u = u.max(0.0);
                    let mut shape = self.step_shape(x + 311.0, z - 97.0, u.floor());
                    if u < 1.0 {
                        // The lowest tread stands on the freeboard, never below the water.
                        shape.jk = 0.0;
                    }
                    let (s, frac) =
                        stair_irregular(u, c.riser_half_width, shape.jk, shape.jk1, shape.centre);
                    let target = ref_m + l * s;
                    let mask_total = mask.max(out.mask);
                    out.height_m += mask * (target - out.height_m);
                    out.mask = mask_total;
                    if mask >= NOTCH_MASK {
                        out.notch = self.notch_for(
                            x,
                            z,
                            frac,
                            shape.centre,
                            l * (1.0 + shape.jk1 - shape.jk),
                            slope.max(c.banks.slope_start),
                            ref_m + l * (u.floor() + shape.jk),
                            target,
                            self.bank_notch_cap_m,
                        );
                    }
                }
            }
        }
        out
    }

    /// The notch under the upper tread at fractional position `frac` of a step.
    #[allow(clippy::too_many_arguments)]
    fn notch_for(
        &self,
        x: f32,
        z: f32,
        frac: f32,
        centre: f32,
        step_m: f32,
        slope: f32,
        floor_m: f32,
        tread_m: f32,
        cap_m: f32,
    ) -> Option<(f32, f32)> {
        let c = &self.cfg;
        if frac <= centre + c.riser_half_width {
            return None;
        }
        // Horizontal distance behind the face, along the fall line.
        let behind_m = (frac - centre) * step_m / slope;
        let n = 0.5 + 0.5 * self.notch.get_noise_2d(x, z);
        let depth_m = (c.notch_depth_m.0 + (c.notch_depth_m.1 - c.notch_depth_m.0) * n).min(cap_m);
        if behind_m >= depth_m {
            return None;
        }
        let n2 = 0.5 + 0.5 * self.notch.get_noise_2d(x + 71.0, z - 43.0);
        let height_m = (c.notch_height_m.0 + (c.notch_height_m.1 - c.notch_height_m.0) * n2)
            * (1.0 - (behind_m / depth_m).powi(2)).sqrt();
        let top_m = (floor_m + height_m).min(tread_m - c.min_roof_m);
        (top_m > floor_m + 0.05).then_some((floor_m, top_m))
    }
}

/// Distance to the nearest wet river cell and its water level, by two chamfer sweeps.
fn river_maps(plan: &WorldPlan) -> (Grid<f32>, Grid<f32>) {
    let (w, h) = plan.cells();
    let cell = plan.config().plan_cell_m;
    let flags = plan.flags_grid();
    let water = plan.water_grid();
    let mut dist = Grid::new(w, h, FAR_M);
    let mut level = Grid::new(w, h, 0.0f32);
    for j in 0..h {
        for i in 0..w {
            let wl = water.at(i, j);
            if flags.at(i, j) & FLAG_RIVER != 0 && !wl.is_nan() {
                let k = dist.idx(i, j);
                dist.data[k] = 0.0;
                level.data[k] = wl;
            }
        }
    }
    let straight = cell;
    let diagonal = cell * std::f32::consts::SQRT_2;
    let relax = |dist: &mut Grid<f32>,
                 level: &mut Grid<f32>,
                 i: usize,
                 j: usize,
                 di: i64,
                 dj: i64,
                 d: f32| {
        let (ni, nj) = (i as i64 + di, j as i64 + dj);
        if ni < 0 || nj < 0 || ni >= w as i64 || nj >= h as i64 {
            return;
        }
        let n = dist.idx(ni as usize, nj as usize);
        let c = dist.idx(i, j);
        if dist.data[n] + d < dist.data[c] {
            dist.data[c] = dist.data[n] + d;
            level.data[c] = level.data[n];
        }
    };
    for j in 0..h {
        for i in 0..w {
            relax(&mut dist, &mut level, i, j, -1, 0, straight);
            relax(&mut dist, &mut level, i, j, -1, -1, diagonal);
            relax(&mut dist, &mut level, i, j, 0, -1, straight);
            relax(&mut dist, &mut level, i, j, 1, -1, diagonal);
        }
    }
    for j in (0..h).rev() {
        for i in (0..w).rev() {
            relax(&mut dist, &mut level, i, j, 1, 0, straight);
            relax(&mut dist, &mut level, i, j, 1, 1, diagonal);
            relax(&mut dist, &mut level, i, j, 0, 1, straight);
            relax(&mut dist, &mut level, i, j, -1, 1, diagonal);
        }
    }
    (dist, level)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stair_has_flat_treads_and_a_steep_riser() {
        let hw = 0.004;
        assert_eq!(stair(3.1, hw).0, 3.0);
        assert_eq!(stair(3.9, hw).0, 4.0);
        let (a, b) = (stair(3.5 - hw, hw).0, stair(3.5 + hw, hw).0);
        assert!((b - a - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cantilever_limit_matches_the_structural_example() {
        // 1 m of granite, 10 MPa, 2700 kg/m^3: 11.2 m.
        assert!((cantilever_limit_m(10.0e6, 1.0, 2700.0) - 11.2).abs() < 0.05);
    }

    #[test]
    fn irregular_stair_without_jitter_is_the_even_stair() {
        let hw = 0.004;
        for i in 0..2000 {
            let u = i as f32 * 0.0137 - 3.0;
            let (a, fa) = stair(u, hw);
            let (b, fb) = stair_irregular(u, hw, 0.0, 0.0, 0.5);
            assert_eq!((a, fa), (b, fb), "u = {u}");
        }
    }

    #[test]
    fn irregular_stair_is_monotone_and_continuous() {
        // Deterministic pseudo-random J in [-0.45, 0.45] per step index, centre in [0.3, 0.7].
        let j = |k: i32| {
            let h = (k as u32).wrapping_mul(2_654_435_761) ^ 0x9e37_79b9;
            let h = h ^ (h >> 15);
            (h % 1000) as f32 / 1000.0 * 0.9 - 0.45
        };
        let c = |k: i32| 0.3 + 0.4 * (((k as u32).wrapping_mul(40_503) >> 4) % 100) as f32 / 100.0;
        let hw = 0.004;
        let eval = |u: f32| {
            let k = u.floor() as i32;
            stair_irregular(u, hw, j(k), j(k + 1), c(k)).0
        };
        let mut prev = eval(0.0);
        let n = 500_000;
        for i in 1..=n {
            let u = i as f32 * 50.0 / n as f32;
            let v = eval(u);
            assert!(v >= prev - 1.0e-5, "decreases at u = {u}: {prev} -> {v}");
            prev = v;
        }
        for k in 1..50 {
            let below = eval(k as f32 - 1.0e-4);
            let above = eval(k as f32 + 1.0e-4);
            assert!(
                (above - below).abs() < 1.0e-3,
                "jump at {k}: {below} {above}"
            );
            let exact = eval(k as f32);
            assert!((exact - (k as f32 + j(k))).abs() < 1.0e-5);
        }
    }

    fn fixture() -> (Cliffs, crate::data::WorldgenData) {
        use crate::config::WorldConfig;
        use crate::plan::WorldPlan;
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let data = crate::data::WorldgenData::load_bundled(&registry).expect("data");
        let config = WorldConfig {
            seed: 5,
            size_m: (512.0, 512.0),
            ..WorldConfig::default()
        };
        let plan = WorldPlan::generate(&config, &registry, &data).expect("plan");
        let cliffs = Cliffs::new(&plan, &data.geology, &registry, 5).expect("cliffs");
        (cliffs, data)
    }

    /// A rising plane of slope 0.9 along x, evaluated at `(x, z)`.
    fn plane(c: &Cliffs, x: f32, z: f32) -> Terraced {
        c.apply(x, z, 120.0 + 0.9 * x, 0.9, 1.0, || 0)
    }

    #[test]
    fn joint_cliffs_are_deterministic_and_stay_within_the_rise_bound() {
        let (a, _) = fixture();
        let (b, _) = fixture();
        let mut terraced = 0;
        for i in 0..4000 {
            let (x, z) = (i as f32 * 0.37 % 200.0, i as f32 * 0.91 % 200.0);
            let (t1, t2) = (plane(&a, x, z), plane(&b, x, z));
            assert_eq!(t1.height_m.to_bits(), t2.height_m.to_bits());
            assert_eq!(t1.notch, t2.notch);
            if t1.mask > 0.5 {
                terraced += 1;
            }
            assert!(
                (t1.height_m - (120.0 + 0.9 * x)).abs() <= a.max_rise_m(),
                "{}",
                t1.height_m
            );
        }
        assert!(terraced > 100, "only {terraced} terraced samples");
    }

    #[test]
    fn risers_follow_contours_at_any_elevation() {
        let (mut c, _) = fixture();
        // Joints off: their block faces are meant to cross the contours.
        c.cfg.joints.face_shift_m = 0.0;
        c.cfg.joints.crack_depth_m = 0.0;
        c.cfg.joints.tread_relief_m = 0.0;
        let l = 0.5 * (c.provinces[0].step_m.0 + c.provinces[0].step_m.1);
        for b0 in [20.0f32, 400.0] {
            // Along z at fixed x the plane h = b0 + 0.9 x is a contour: risers must not cross it.
            // Jumps per 50 m contour, one per column x. The old L(x, z) gave up to 16 (b0 = 20)
            // and 50 (b0 = 400); the warp noise may still bend a riser line across one contour.
            let mut per_column: Vec<u32> = (0..40)
                .map(|xi| {
                    let x = 10.0 + xi as f32 * 3.7;
                    let h = |z: f32| c.apply(x, z, b0 + 0.9 * x, 0.9, 1.0, || 0).height_m;
                    (1..=500)
                        .map(|zi| zi as f32 * 0.1)
                        .filter(|&z| (h(z) - h(z - 0.1)).abs() > 0.5 * l)
                        .count() as u32
                })
                .collect();
            per_column.sort_unstable();
            let (p90, max) = (per_column[36], per_column[39]);
            assert!(
                p90 <= 2 && max <= 4,
                "risers cross the contours at b0 = {b0}: {per_column:?}"
            );
        }
    }

    #[test]
    fn riser_plan_line_is_jagged_on_a_steep_cliff() {
        let (c, _) = fixture();
        // Find a 10 m stretch along z with a full cliff mask, then trace one riser along it.
        let mut found = 0;
        for z0 in (0..200).step_by(10) {
            for x0 in (0..200).step_by(10) {
                let z0 = z0 as f32;
                let x0 = x0 as f32;
                if (0..40).any(|i| plane(&c, x0 + 5.0, z0 + i as f32 * 0.25).mask < 0.9) {
                    continue;
                }
                let mut offsets = std::collections::BTreeSet::new();
                for i in 0..40 {
                    let z = z0 + i as f32 * 0.25;
                    // The first riser at least 2 m above the start: where the height jumps.
                    let mut prev = plane(&c, x0, z).height_m;
                    for j in 1..800 {
                        let x = x0 + j as f32 * 0.02;
                        let h = plane(&c, x, z).height_m;
                        if h - prev > 0.15 {
                            offsets.insert(((x - x0) / 0.25).round() as i32);
                            break;
                        }
                        prev = h;
                    }
                }
                found += 1;
                assert!(
                    offsets.len() >= 3,
                    "riser offsets {offsets:?} at ({x0}, {z0})"
                );
            }
        }
        assert!(found > 0, "no steep cliff stretch found");
    }
}
