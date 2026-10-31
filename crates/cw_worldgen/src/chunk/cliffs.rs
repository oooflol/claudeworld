//! Cliffs, ledges, overhangs and cut banks.
//!
//! Where the plan slope of a rock province is steep, and on the valley walls beside rivers, the
//! smooth surface `h` is remapped onto a staircase
//!
//! ```text
//! h' = L (floor(u) + S(frac(u))),     u = (h + a L n(x, z)) / L
//! ```
//!
//! with the step height `L` of the province (varied slowly along it), a noise `n` that bends the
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
use crate::noise::{Fractal, simplex, smoothstep, stream};
use crate::plan::{FLAG_RIVER, WorldPlan};
use cw_data::MaterialRegistry;
use fastnoise_lite::FastNoiseLite;

use super::stability::GRAVITY_M_S2;

/// Distance value of cells beyond the reach of any river (keeps interpolation finite).
const FAR_M: f32 = 1.0e4;

/// A mask above which notches are carved and soil is gone.
const NOTCH_MASK: f32 = 0.85;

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
    step: FastNoiseLite,
    notch: FastNoiseLite,
    patch: FastNoiseLite,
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
#[inline]
fn stair(u: f32, half_width: f32) -> (f32, f32) {
    let k = u.floor();
    let f = u - k;
    (k + smoothstep(0.5 - half_width, 0.5 + half_width, f), f)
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
            let roof_m = (params.step_m.0 - cfg.notch_height_m.1).max(cfg.min_roof_m);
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
        let roof_m = (cfg.banks.step_m.0 - cfg.notch_height_m.1).max(cfg.min_roof_m);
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
            step: simplex(
                seed,
                stream::CLIFF_STEP,
                cfg.step_frequency_per_m,
                Fractal::None,
                1,
            ),
            notch: simplex(seed, stream::CLIFF_NOTCH, 0.35, Fractal::Fbm, 2),
            patch: simplex(
                seed,
                stream::CLIFF_PATCH,
                cfg.patch_frequency_per_m,
                Fractal::Fbm,
                2,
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
                + cfg.warp_amplitude * 2.0 * cfg.default.step_m.1.max(cfg.banks.step_m.1),
            cfg,
        })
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
                let t = self.step.get_noise_2d(x, z);
                let l = p.step_m.0 + (p.step_m.1 - p.step_m.0) * (0.5 + 0.5 * t);
                let w = self.warp.get_noise_2d(x, z);
                let u = (base + c.warp_amplitude * l * w) / l;
                let (s, frac) = stair(u, c.riser_half_width);
                let target = l * s;
                out.height_m = base + mask * (target - base);
                out.mask = mask;
                if mask >= NOTCH_MASK {
                    out.notch = self.notch_for(
                        x,
                        z,
                        frac,
                        l,
                        slope.max(c.slope_start),
                        l * u.floor(),
                        target,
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
                    let t = self.step.get_noise_2d(x + 311.0, z - 97.0);
                    let l =
                        c.banks.step_m.0 + (c.banks.step_m.1 - c.banks.step_m.0) * (0.5 + 0.5 * t);
                    let w = self.warp.get_noise_2d(x - 53.0, z + 29.0);
                    let u = (out.height_m - ref_m + c.warp_amplitude * l * w) / l;
                    let (s, frac) = stair(u.max(0.0), c.riser_half_width);
                    let target = ref_m + l * s;
                    let mask_total = mask.max(out.mask);
                    out.height_m += mask * (target - out.height_m);
                    out.mask = mask_total;
                    if mask >= NOTCH_MASK {
                        out.notch = self.notch_for(
                            x,
                            z,
                            frac,
                            l,
                            slope.max(c.banks.slope_start),
                            ref_m + l * u.max(0.0).floor(),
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
        step_m: f32,
        slope: f32,
        floor_m: f32,
        tread_m: f32,
        cap_m: f32,
    ) -> Option<(f32, f32)> {
        let c = &self.cfg;
        if frac <= 0.5 + c.riser_half_width {
            return None;
        }
        // Horizontal distance behind the face, along the fall line.
        let behind_m = (frac - 0.5) * step_m / slope;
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
}
