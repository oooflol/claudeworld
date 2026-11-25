//! The settling rules as pure functions of a cell classifier: the discrete angle-of-repose slope
//! test (B1) and the Culmann wedge of a failing cohesive face (B3).

use crate::props::{
    Class, GRAVITY_M_S2, GranularProps, REACH_CELLS, WATER_UNIT_WEIGHT_N_M3,
    culmann_critical_height_m, infinite_slope_factor_of_safety, saturated_depth_fraction,
};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::glam::IVec3;

/// The eight horizontal neighbour directions `(dx, dz)`: four axis directions, then four
/// diagonals. Bit `i` of a direction mask refers to entry `i`.
pub const DIRS: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

const UP: IVec3 = IVec3::Y;

/// Thickest layer (voxels) that a shallow slip of a wet slope takes along: 1 m, the typical
/// depth of soil slips (Sidle and Ochiai 2006).
pub const SLIP_MAX_DEPTH_CELLS: i32 = 10;
/// Half width (voxels) of the stencil that measures the local slope for the infinite-slope test:
/// central differences over 4 voxels (0.4 m) average the voxel noise of the surface.
pub const SLOPE_STENCIL_CELLS: i32 = 2;
/// Vertical search range (voxels) when looking for the surface in a neighbouring column.
const SURFACE_SEARCH_CELLS: i32 = 8;
/// Smallest fraction of the layer under the water table for which the slip test runs (soil at
/// field capacity, within the rounding of the saturation, is not tested).
pub const MIN_WATER_FRACTION: f64 = 0.02;
/// Slope (tangent) below which no shallow slip is evaluated (about 3 degrees).
pub const SLIP_MIN_TAN_BETA: f64 = 0.05;
/// Length in metres of the slab that slips, the run over which it accelerates to its initial
/// speed.
pub const SLIP_RUN_M: f64 = 1.0;

/// Furthest horizontal reach (voxels) of a Culmann face evaluation.
pub const WEDGE_REACH_CELLS: i32 = 32;
/// Largest drop (voxels) scanned below a crest when measuring a face.
pub const MAX_FACE_DROP_CELLS: i32 = 300;

/// Directions in which the exposed granular voxel at `p` (the cell above it must be gas) is
/// unstable under the angle-of-repose rule, as a bit mask over [`DIRS`].
///
/// Direction `d` is unstable when, for some run `k` in `1..=REACH_CELLS`, the column `k` voxels
/// away (`k sqrt 2` along a diagonal) has its surface more than `allowed[k]` voxels below the
/// top of `p`, where `allowed[k] = ceil(k * run * tan(phi))` (see [`crate::props::SlopeRule`]).
/// The neighbour cell beside `p` must be free (it receives the voxel, see [`slide_target`]); a
/// run is cut short by the first column that is blocked at the height of `p`.
pub fn unstable_dirs(class_at: &impl Fn(IVec3) -> Class, p: IVec3, g: &GranularProps) -> u8 {
    let mut mask = 0u8;
    for (i, &(dx, dz)) in DIRS.iter().enumerate() {
        let n = p + IVec3::new(dx, 0, dz);
        if class_at(n) != Class::Gas {
            continue;
        }
        let diag = usize::from(i >= 4);
        for k in 1..=REACH_CELLS as i32 {
            let q = p + IVec3::new(dx * k, 0, dz * k);
            if class_at(q) != Class::Gas {
                break;
            }
            let allowed = g.rule.allowed[diag][k as usize];
            if (1..=allowed).all(|j| class_at(q - UP * j) == Class::Gas) {
                mask |= 1 << i;
                break;
            }
        }
    }
    mask
}

/// Where the voxel at `p` goes when it slides in direction `d` (an entry of [`DIRS`]): onto the
/// surface of the neighbouring column, which means one voxel diagonally down when that cell is
/// free (the voxel keeps falling next tick if the column is lower still) and the cell beside it
/// when the neighbour column is exactly one voxel lower. Requires the cell beside `p` to be free.
pub fn slide_target(class_at: &impl Fn(IVec3) -> Class, p: IVec3, d: (i32, i32)) -> IVec3 {
    let n = p + IVec3::new(d.0, 0, d.1);
    if class_at(n - UP) == Class::Gas {
        n - UP
    } else {
        n
    }
}

/// One voxel released by a failing wedge.
#[derive(Clone, Copy, Debug)]
pub struct WedgeCell {
    /// Its cell.
    pub pos: IVec3,
    /// Initial speed along the failure direction in m/s.
    pub speed_m_s: f32,
}

/// A failing wedge cut out of one vertical slice through a crest voxel.
#[derive(Clone, Debug)]
pub struct Wedge {
    /// Horizontal direction the mass moves (`(dx, dz)` of an axis direction).
    pub dir: (i32, i32),
    /// The voxels that detach.
    pub cells: Vec<WedgeCell>,
}

/// The number of consecutive gas cells below the (gas) cell at `q`, `None` if the cell at `q`
/// is not gas. If `q` is in the column beside a crest voxel `p`, the surface of that column
/// lies `drop + 1` voxels below the top of the crest voxel.
fn drop_at(class_at: &impl Fn(IVec3) -> Class, q: IVec3) -> Option<i32> {
    if class_at(q) != Class::Gas {
        return None;
    }
    let mut d = 0;
    while d < MAX_FACE_DROP_CELLS && class_at(q - UP * (d + 1)) == Class::Gas {
        d += 1;
    }
    Some(d)
}

/// Strength parameters of one granular voxel as seen by the face analysis.
#[derive(Clone, Copy, Debug)]
pub struct VoxelStrength {
    /// Cohesion in pascals (zero for remolded soil).
    pub cohesion_pa: f32,
    /// Unit weight in N/m3.
    pub unit_weight_n_m3: f32,
    /// Friction angle proxy (angle of repose) in radians.
    pub repose_rad: f32,
    /// Cohesion in pascals when the voxel lies below the surface water (saturated; zero for
    /// remolded soil).
    pub submerged_cohesion_pa: f32,
    /// Buoyant unit weight in N/m3 when the voxel lies below the surface water.
    pub buoyant_unit_weight_n_m3: f32,
}

/// Evaluates the cut face seen from the crest voxel `p` towards the axis direction `dir`
/// and returns the failing Culmann wedge if the face is higher than its critical height.
///
/// For each run `k` (voxels from the crest column to the column at the toe) the face has height
/// `H` (crest top to toe surface, in voxels times 0.1 m) and inclination `beta = atan(H / k
/// voxels)`, measured between column centres: a vertical wall of `n` voxels is seen as
/// `atan(n)`, 87 degrees for 2 m, so its critical height comes out about 10 % above the exact
/// vertical-cut value (on the safe side of stability, never below it). The soil of a layered
/// face is replaced by the depth average of cohesion, unit weight and friction angle over the
/// face height under the crest. If `beta > phi` and `H > H_c(beta)`
/// ([`culmann_critical_height_m`]) the face fails. The failure plane runs through the toe at
/// the Culmann angle `theta = (beta + phi) / 2`; the voxels of the slice above the plane and
/// below the ground surface form the wedge. Each wedge voxel starts with the speed a block
/// would reach after sliding the distance `L` along the plane to the toe against Coulomb
/// friction `tan(phi)`: `v = sqrt(2 g L (sin theta - tan(phi) cos theta))` (`theta > phi`
/// always holds, so the radicand is positive). Only granular voxels are released; rigid cells
/// inside the wedge stay.
///
/// **Water at the toe.** `water_surface_at` gives the elevation of the surface water over a
/// column (voxel heights, `None` when dry). When water stands over the toe column at elevation
/// `W`, the layers of the crest column whose centre lies below `W` are in the water: they use
/// the saturated cohesion and the buoyant unit weight `gamma - gamma_w` instead of their own
/// moisture values. The water pressure on the face and on the failure plane below `W` is
/// hydrostatic, so its resultant on the part of the wedge below `W` is the buoyancy
/// `gamma_w V` (Archimedes) and nothing else: the buoyant weight of the submerged layers
/// contains the thrust on the face and the pore pressure on the plane together, and the
/// critical height needs no separate thrust term. When the water drops, `W` falls with it, the
/// same layers go back to their own (saturated, soaked) strength and full weight, and the face
/// can fail: the rapid drawdown case needs no special rule.
pub fn find_wedge(
    class_at: &impl Fn(IVec3) -> Class,
    strength_at: &impl Fn(IVec3) -> Option<VoxelStrength>,
    water_surface_at: &impl Fn(IVec3) -> Option<f32>,
    p: IVec3,
    dir: (i32, i32),
) -> Option<Wedge> {
    let mut column = CrestColumn::default();
    column.reset();
    find_wedge_in(&mut column, class_at, strength_at, water_surface_at, p, dir)
}

/// Prefix sums of the strength parameters down the column of one crest voxel, built on demand
/// and shared by the directions tested at the same voxel. A column is reused between voxels
/// to avoid allocating: call [`CrestColumn::reset`] when the voxel changes.
#[derive(Default)]
pub struct CrestColumn {
    /// `[cohesion, unit weight, friction angle]` summed over the first `i` layers, with the
    /// layers' own moisture.
    sums: Vec<[f64; 3]>,
    /// The same as if every layer were submerged.
    sub_sums: Vec<[f64; 3]>,
    /// `tan` of the mean friction angle over the first `i` layers (`NAN` until computed).
    tan_phi: Vec<f64>,
    /// The column ends (not granular, or [`MAX_FACE_DROP_CELLS`] layers) at `sums.len() - 1`.
    complete: bool,
}

impl CrestColumn {
    /// Starts a new column: no layers summed yet.
    pub fn reset(&mut self) {
        self.sums.clear();
        self.sums.push([0.0; 3]);
        self.sub_sums.clear();
        self.sub_sums.push([0.0; 3]);
        self.tan_phi.clear();
        self.complete = false;
    }

    /// Extends the sums down the column of `p` until they cover `depth` layers (at most
    /// [`MAX_FACE_DROP_CELLS`]) or the soil ends.
    fn extend_to(
        &mut self,
        depth: i32,
        class_at: &impl Fn(IVec3) -> Class,
        strength_at: &impl Fn(IVec3) -> Option<VoxelStrength>,
        p: IVec3,
    ) {
        let target = depth.min(MAX_FACE_DROP_CELLS);
        while !self.complete && (self.sums.len() as i32) <= target {
            let d = self.sums.len() as i32 - 1;
            let layer = p - UP * d;
            let Some(s) = (class_at(layer) == Class::Granular)
                .then(|| strength_at(layer))
                .flatten()
            else {
                self.complete = true;
                break;
            };
            let last = self.sums[self.sums.len() - 1];
            self.sums.push([
                last[0] + f64::from(s.cohesion_pa),
                last[1] + f64::from(s.unit_weight_n_m3),
                last[2] + f64::from(s.repose_rad),
            ]);
            let last = self.sub_sums[self.sub_sums.len() - 1];
            self.sub_sums.push([
                last[0] + f64::from(s.submerged_cohesion_pa),
                last[1] + f64::from(s.buoyant_unit_weight_n_m3),
                last[2] + f64::from(s.repose_rad),
            ]);
            if d + 1 >= MAX_FACE_DROP_CELLS {
                self.complete = true;
            }
        }
    }
}

/// [`find_wedge`] with the prefix sums of the crest column kept in `column`, which must have
/// been [reset](CrestColumn::reset) for `p`: the sums are only built as deep as the faces
/// need.
pub fn find_wedge_in(
    column: &mut CrestColumn,
    class_at: &impl Fn(IVec3) -> Class,
    strength_at: &impl Fn(IVec3) -> Option<VoxelStrength>,
    water_surface_at: &impl Fn(IVec3) -> Option<f32>,
    p: IVec3,
    dir: (i32, i32),
) -> Option<Wedge> {
    let step = IVec3::new(dir.0, 0, dir.1);
    for k in 1..=WEDGE_REACH_CELLS {
        let q = p + step * k;
        let Some(drop) = drop_at(class_at, q) else {
            break;
        };
        // Surface to surface: the crest voxel's top to the toe column's top, but the soil face
        // only reaches down to the bottom of the soil under the crest (a soil mantle on a rock
        // cliff has a face as high as the mantle is thick, not as high as the cliff).
        column.extend_to(drop + 1, class_at, strength_at, p);
        let (sums, sub_sums) = (&column.sums, &column.sub_sums);
        let soil_depth = sums.len() as i32 - 1;
        let rise = (f64::from(drop) + 1.0).min(f64::from(soil_depth));
        let height_m = rise * f64::from(VOXEL_SIZE_M);
        let n = rise as usize;
        let n = n.min(sums.len() - 1);
        // The friction angle does not depend on the water.
        let phi = sums[n][2] / n as f64;
        // Most runs are far below the friction angle: decide that from `tan(phi)` (cached per
        // depth) with a margin far above rounding, without the arctangent. Anything close to
        // the angle takes the exact test below.
        if phi < 1.5 {
            if column.tan_phi.len() <= n {
                column.tan_phi.resize(n + 1, f64::NAN);
            }
            if column.tan_phi[n].is_nan() {
                column.tan_phi[n] = phi.tan();
            }
            if rise / f64::from(k) < column.tan_phi[n] * (1.0 - 1e-9) {
                continue;
            }
        }
        let beta = (rise / f64::from(k)).atan();
        if beta <= phi {
            continue;
        }
        // Layers above the water keep their own strength, the rest is submerged.
        let dry_layers = water_surface_at(q).map_or(n, |w| {
            ((f64::from(p.y) + 0.5 - f64::from(w)).floor() as i64 + 1).clamp(0, n as i64) as usize
        });
        let mix = |i: usize| sums[dry_layers][i] + sub_sums[n][i] - sub_sums[dry_layers][i];
        let (cohesion, gamma) = (mix(0) / n as f64, mix(1) / n as f64);
        let h_c = culmann_critical_height_m(cohesion, gamma, phi, beta);
        if height_m <= h_c {
            continue;
        }
        let theta = (beta + phi) / 2.0;
        let tan_theta = theta.tan();
        let toe_y = p.y + 1 - rise as i32;
        let w_max = (rise / tan_theta).ceil() as i32 + 1;
        let mut cells = Vec::new();
        for w in 1..=w_max {
            let col = p + step * (k - w);
            let plane_y = f64::from(toe_y) + f64::from(w) * tan_theta;
            let y0 = (plane_y - 0.5).ceil() as i32;
            let run_m = f64::from(w) * f64::from(VOXEL_SIZE_M);
            let along_m = run_m / theta.cos();
            let accel = theta.sin() - phi.tan() * theta.cos();
            let speed = (2.0 * GRAVITY_M_S2 * along_m * accel.max(0.0)).sqrt() as f32;
            let mut y = y0;
            while y <= p.y + MAX_FACE_DROP_CELLS
                && class_at(IVec3::new(col.x, y, col.z)) == Class::Granular
            {
                cells.push(WedgeCell {
                    pos: IVec3::new(col.x, y, col.z),
                    speed_m_s: speed,
                });
                y += 1;
            }
        }
        if cells.is_empty() {
            return None;
        }
        return Some(Wedge { dir, cells });
    }
    None
}

/// Height in voxels of the surface of the column `(x, z)`: one above the highest non-gas cell
/// found within [`SURFACE_SEARCH_CELLS`] of `y_ref` that has gas above it, `None` if the column
/// is gas or non-gas over that whole range.
fn surface_height(class_at: &impl Fn(IVec3) -> Class, x: i32, z: i32, y_ref: i32) -> Option<i32> {
    let mut y = y_ref + SURFACE_SEARCH_CELLS;
    if class_at(IVec3::new(x, y, z)) != Class::Gas {
        return None;
    }
    while y > y_ref - SURFACE_SEARCH_CELLS {
        if class_at(IVec3::new(x, y - 1, z)) != Class::Gas {
            return Some(y);
        }
        y -= 1;
    }
    None
}

/// Shallow slip of a wet slope: the infinite-slope factor of safety with pore pressure
/// ([`infinite_slope_factor_of_safety`]) of the granular layer under the exposed voxel `p`
/// (at most [`SLIP_MAX_DEPTH_CELLS`] voxels thick), on the local slope measured with central
/// differences over [`SLOPE_STENCIL_CELLS`] voxels. `saturation` is the relative saturation of
/// the soil store under the column; the fraction of the layer under the water table is
/// [`saturated_depth_fraction`], the cohesion and unit weight come from `strength_at` (which
/// knows the moisture and whether the voxel is intact). The layer fails when `FS < 1`; the
/// slab then starts to move down the slope with the speed it gains over [`SLIP_RUN_M`] against
/// the friction that the pore pressure leaves, `sqrt(2 g L (sin beta - mu_eff cos beta))` with
/// `mu_eff = (1 - m gamma_w / gamma) tan(phi)` (positive exactly when `FS < 1` without
/// cohesion). Depth, slope and layer averages as in [`find_wedge`]; returns the voxels of the
/// layer as a wedge moving along the axis direction of steepest descent.
pub fn find_slip(
    class_at: &impl Fn(IVec3) -> Class,
    strength_at: &impl Fn(IVec3) -> Option<VoxelStrength>,
    p: IVec3,
    saturation: f32,
) -> Option<Wedge> {
    let m = saturated_depth_fraction(saturation);
    if m < MIN_WATER_FRACTION {
        return None;
    }
    let k = SLOPE_STENCIL_CELLS;
    let h = |dx: i32, dz: i32| surface_height(class_at, p.x + dx, p.z + dz, p.y + 1);
    let (h_e, h_w, h_s, h_n) = (h(k, 0)?, h(-k, 0)?, h(0, k)?, h(0, -k)?);
    let gx = f64::from(h_e - h_w) / f64::from(2 * k);
    let gz = f64::from(h_s - h_n) / f64::from(2 * k);
    let tan_beta = gx.hypot(gz);
    if tan_beta < SLIP_MIN_TAN_BETA {
        return None;
    }
    let beta = tan_beta.atan();
    let mut depth_cells = 0usize;
    let (mut c_sum, mut w_sum, mut phi_sum) = (0.0, 0.0, 0.0);
    for i in 0..SLIP_MAX_DEPTH_CELLS {
        let q = p - UP * i;
        if class_at(q) != Class::Granular {
            break;
        }
        let Some(s) = strength_at(q) else {
            break;
        };
        c_sum += f64::from(s.cohesion_pa);
        w_sum += f64::from(s.unit_weight_n_m3);
        phi_sum += f64::from(s.repose_rad);
        depth_cells += 1;
    }
    if depth_cells == 0 {
        return None;
    }
    let n = depth_cells as f64;
    let (cohesion, gamma, phi) = (c_sum / n, w_sum / n, phi_sum / n);
    let depth_m = n * f64::from(VOXEL_SIZE_M);
    let fs = infinite_slope_factor_of_safety(cohesion, gamma, m, depth_m, beta, phi);
    if fs >= 1.0 {
        return None;
    }
    let mu_eff = (1.0 - m * WATER_UNIT_WEIGHT_N_M3 / gamma).max(0.0) * phi.tan();
    let accel = (beta.sin() - mu_eff * beta.cos()).max(0.0);
    let speed = ((2.0 * GRAVITY_M_S2 * SLIP_RUN_M * accel).sqrt() * beta.cos()) as f32;
    let dir = if gx.abs() >= gz.abs() {
        (if gx > 0.0 { -1 } else { 1 }, 0)
    } else {
        (0, if gz > 0.0 { -1 } else { 1 })
    };
    Some(Wedge {
        dir,
        cells: (0..depth_cells as i32)
            .map(|i| WedgeCell {
                pos: p - UP * i,
                speed_m_s: speed,
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props::SlopeRule;
    use std::collections::HashSet;

    fn props(phi_deg: f32, cohesion_pa: f32, density: f32) -> GranularProps {
        let repose_rad = phi_deg.to_radians();
        let friction = repose_rad.tan();
        GranularProps {
            repose_rad,
            friction,
            cohesion_pa,
            cohesion_wet_pa: cohesion_pa,
            cohesion_saturated_pa: cohesion_pa,
            porosity: 0.4,
            density_kg_m3: density,
            rule: SlopeRule::new(friction),
        }
    }

    fn strength(
        phi_deg: f32,
        cohesion_pa: f32,
        density: f32,
    ) -> impl Fn(IVec3) -> Option<VoxelStrength> {
        move |_| {
            Some(VoxelStrength {
                cohesion_pa,
                unit_weight_n_m3: density * 9.81,
                repose_rad: phi_deg.to_radians(),
                submerged_cohesion_pa: cohesion_pa,
                buoyant_unit_weight_n_m3: density * 9.81 - 9810.0,
            })
        }
    }

    /// Solid ground for y < 0 plus the given extra solid-ish cells.
    fn world(granular: HashSet<IVec3>) -> impl Fn(IVec3) -> Class {
        move |p| {
            if p.y < 0 {
                Class::Solid
            } else if granular.contains(&p) {
                Class::Granular
            } else {
                Class::Gas
            }
        }
    }

    #[test]
    fn flat_ground_and_low_steps_are_stable_tall_towers_are_not() {
        let g = props(34.0, 0.0, 1600.0);
        let tower = |h: i32| -> HashSet<IVec3> { (0..h).map(|y| IVec3::new(0, y, 0)).collect() };
        let w = world(tower(1));
        assert_eq!(
            unstable_dirs(&w, IVec3::new(0, 0, 0), &g),
            0,
            "a lone grain rests"
        );
        for h in 2..=4 {
            let w = world(tower(h));
            assert_ne!(
                unstable_dirs(&w, IVec3::new(0, h - 1, 0), &g),
                0,
                "tower {h}"
            );
        }
        // A staircase close to 34 degrees (heights 3, 2, 2, 1, 1, 0) is stable, a 45 degree one
        // (4, 3, 2, 1, 0) is not.
        let stairs = |heights: &[i32]| -> HashSet<IVec3> {
            heights
                .iter()
                .enumerate()
                .flat_map(|(x, &h)| (0..h).map(move |y| IVec3::new(x as i32, y, 0)))
                .collect()
        };
        let w = world(stairs(&[3, 2, 2, 1, 1, 0]));
        assert_eq!(
            unstable_dirs(&w, IVec3::new(0, 2, 0), &g) & 1,
            0,
            "34 degrees holds"
        );
        let w = world(stairs(&[4, 3, 2, 1, 0]));
        assert_eq!(
            unstable_dirs(&w, IVec3::new(0, 3, 0), &g) & 1,
            1,
            "45 degrees slides"
        );
    }

    #[test]
    fn a_vertical_wall_of_cohesionless_material_is_unstable_along_its_normal_only() {
        let g = props(34.0, 0.0, 1600.0);
        let mut cells = HashSet::new();
        for x in -20..=0 {
            for z in -20..=20 {
                for y in 0..10 {
                    cells.insert(IVec3::new(x, y, z));
                }
            }
        }
        let w = world(cells);
        let m = unstable_dirs(&w, IVec3::new(0, 9, 0), &g);
        assert_ne!(m & 1, 0, "+x is the open side");
        assert_eq!(m & 0b10, 0, "-x is the solid mass");
    }

    #[test]
    fn a_cut_above_the_critical_height_forms_a_wedge_a_lower_one_does_not() {
        // Loam-like: c = 3 kPa, rho = 1400, phi = 36 deg -> vertical H_c about 1.7 m.
        let st = strength(36.0, 3000.0, 1400.0);
        let block = |height: i32| -> HashSet<IVec3> {
            let mut cells = HashSet::new();
            for x in -40..=0 {
                for y in 0..height {
                    cells.insert(IVec3::new(x, y, 0));
                }
            }
            cells
        };
        let low = world(block(14));
        assert!(find_wedge(&low, &st, &|_| None, IVec3::new(0, 13, 0), (1, 0)).is_none());
        let high = world(block(25));
        let wedge = find_wedge(&high, &st, &|_| None, IVec3::new(0, 24, 0), (1, 0));
        let wedge = wedge.expect("a 2.5 m cut fails");
        assert!(wedge.cells.len() > 50);
        assert!(
            wedge
                .cells
                .iter()
                .all(|c| c.speed_m_s >= 0.0 && c.pos.x <= 0)
        );
    }
}
