//! Material classes and per-material granular properties, read once from the registry.
//!
//! Nothing in this crate matches on a material name or id: behaviour comes from the phase and
//! the `granular` block of the material definition.

use cw_core::coords::ChunkPos;
use cw_core::glam::IVec3;
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::{ChunkSlot, Voxel, VoxelWorld};
use std::cell::Cell;

/// Standard gravity in m/s^2.
pub const GRAVITY_M_S2: f64 = 9.81;

/// Bit of `Voxel::state` that marks granular voxels that have been **remolded**: moved by the
/// simulation (fallen, slid, poured). Remolding destroys the cohesion of the intact soil
/// fabric, so remolded voxels use zero cohesion and only the angle of repose. Voxels placed by
/// worldgen or by the player are intact (bit clear).
pub const REMOLDED_STATE_BIT: u8 = 1;

/// Neighbourhood reach of the slope test, in voxels.
pub const REACH_CELLS: usize = 10;

/// How a cell behaves for the granular simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Gas phase: grains fall through it and deposit into it (the displaced gas is not tracked).
    Gas,
    /// Liquid phase: supports a grain that is denser than itself only by swapping places.
    Liquid,
    /// Loose granular matter.
    Granular,
    /// Anything else: rigid, supports grains, never moves here. Also used for out-of-bounds
    /// and unloaded space.
    Solid,
}

/// Slope test thresholds for one angle of repose (see [`SlopeRule::new`]).
#[derive(Clone, Copy, Debug)]
pub struct SlopeRule {
    /// `allowed[diagonal][k]`: the largest height drop (voxels) over a horizontal run of `k`
    /// voxels (`k * sqrt 2` for diagonals) that is still stable.
    pub allowed: [[i32; REACH_CELLS + 1]; 2],
}

impl SlopeRule {
    /// Builds the discrete slope rule for a repose angle with tangent `tan_repose`.
    ///
    /// A surface at the repose angle is a staircase whose height drop over any run of `k`
    /// voxels is `ceil(k * tan(phi))` at most, so a drop of `ceil(k * run * tan(phi)) + 1` or
    /// more within reach is unstable. Testing several `k` (not only the 45 degree step of a
    /// single neighbour) is what allows angles below 45 degrees. The residual error of the
    /// discretisation is below one voxel over `REACH_CELLS` voxels.
    pub fn new(tan_repose: f32) -> Self {
        let mut allowed = [[0; REACH_CELLS + 1]; 2];
        for (diag, row) in allowed.iter_mut().enumerate() {
            let run = if diag == 1 {
                std::f32::consts::SQRT_2
            } else {
                1.0
            };
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = ((k as f32) * run * tan_repose - 1e-4).ceil().max(1.0) as i32;
            }
        }
        Self { allowed }
    }
}

/// The granular parameters of one material.
#[derive(Clone, Copy, Debug)]
pub struct GranularProps {
    /// Angle of repose (friction angle proxy) in radians.
    pub repose_rad: f32,
    /// `tan(repose)`: the friction coefficient of grains sliding on a surface.
    pub friction: f32,
    /// Cohesion of intact material in pascals (dry value).
    pub cohesion_pa: f32,
    /// Bulk density in kg/m3.
    pub density_kg_m3: f32,
    /// Discrete slope thresholds.
    pub rule: SlopeRule,
}

impl GranularProps {
    /// Unit weight in N/m3.
    pub fn unit_weight_n_m3(&self) -> f64 {
        f64::from(self.density_kg_m3) * GRAVITY_M_S2
    }

    /// Whether a voxel of this material with the given state bits holds a steep face by cohesion.
    pub fn is_cohesive(&self, state: u8) -> bool {
        self.cohesion_pa > 0.0 && state & REMOLDED_STATE_BIT == 0
    }
}

/// Per-material tables, built once from the registry.
#[derive(Clone, Debug)]
pub struct Props {
    class: Vec<Class>,
    density: Vec<f32>,
    granular: Vec<Option<GranularProps>>,
}

impl Props {
    /// Reads the tables from the registry.
    pub fn new(registry: &MaterialRegistry) -> Self {
        let n = registry
            .iter()
            .map(|(id, _)| id.index() + 1)
            .max()
            .unwrap_or(1);
        let mut class = vec![Class::Solid; n];
        let mut density = vec![0.0; n];
        let mut granular = vec![None; n];
        for (id, m) in registry.iter() {
            let i = id.index();
            density[i] = m.density_kg_m3;
            class[i] = match m.phase {
                Phase::Gas => Class::Gas,
                Phase::Liquid => Class::Liquid,
                Phase::Solid => Class::Solid,
                Phase::Granular => Class::Granular,
            };
            if let (Phase::Granular, Some(g)) = (m.phase, &m.granular) {
                let repose_rad = g.angle_of_repose_deg.to_radians();
                let friction = repose_rad.tan();
                granular[i] = Some(GranularProps {
                    repose_rad,
                    friction,
                    cohesion_pa: g.cohesion_dry_pa,
                    density_kg_m3: m.density_kg_m3,
                    rule: SlopeRule::new(friction),
                });
            } else if m.phase == Phase::Granular {
                // Validation guarantees a granular block; fall back to rigid behaviour.
                class[i] = Class::Solid;
            }
        }
        Self {
            class,
            density,
            granular,
        }
    }

    /// The class of a voxel (ids outside the registry are solid).
    #[inline]
    pub fn class_of(&self, v: Voxel) -> Class {
        self.class
            .get(v.material().index())
            .copied()
            .unwrap_or(Class::Solid)
    }

    /// Bulk density of a material in kg/m3 (0 for unknown ids).
    #[inline]
    pub fn density_of(&self, m: MaterialId) -> f32 {
        self.density.get(m.index()).copied().unwrap_or(0.0)
    }

    /// The granular parameters of a material, `None` for non-granular materials.
    #[inline]
    pub fn granular(&self, m: MaterialId) -> Option<&GranularProps> {
        self.granular.get(m.index()).and_then(Option::as_ref)
    }

    /// The class of the world cell at `p`: out of bounds and, in a streamed world, unloaded
    /// chunks are [`Class::Solid`], so nothing falls into the void and nothing is deposited
    /// there. In a world that is not streamed a missing chunk is air.
    #[inline]
    pub fn cell_class(&self, world: &VoxelWorld, p: IVec3) -> Class {
        let vp = cw_core::coords::VoxelPos(p);
        if !world.bounds().contains(vp) {
            return Class::Solid;
        }
        match world.slot(vp.chunk()) {
            None if world.edits_need_loaded() => Class::Solid,
            None => Class::Gas,
            Some(ChunkSlot::Uniform(v)) => self.class_of(*v),
            Some(ChunkSlot::Mixed(c)) => self.class_of(c.get(vp.local_in_chunk())),
        }
    }
}

/// Cell classifier over a world that remembers the last chunk it looked up: neighbourhood
/// queries (slope tests, sweeps) hit the same chunk many times in a row. One per thread and
/// task; not `Sync`.
pub struct Reader<'a> {
    world: &'a VoxelWorld,
    props: &'a Props,
    last: Cell<Option<(ChunkPos, Option<&'a ChunkSlot>)>>,
}

impl<'a> Reader<'a> {
    /// A reader over `world`.
    pub fn new(world: &'a VoxelWorld, props: &'a Props) -> Self {
        Self {
            world,
            props,
            last: Cell::new(None),
        }
    }

    /// Same result as [`Props::cell_class`].
    #[inline]
    pub fn class(&self, p: IVec3) -> Class {
        let vp = cw_core::coords::VoxelPos(p);
        if !self.world.bounds().contains(vp) {
            return Class::Solid;
        }
        let cp = vp.chunk();
        let slot = match self.last.get() {
            Some((c, slot)) if c == cp => slot,
            _ => {
                let slot = self.world.slot(cp);
                self.last.set(Some((cp, slot)));
                slot
            }
        };
        match slot {
            None if self.world.edits_need_loaded() => Class::Solid,
            None => Class::Gas,
            Some(ChunkSlot::Uniform(v)) => self.props.class_of(*v),
            Some(ChunkSlot::Mixed(c)) => self.props.class_of(c.get(vp.local_in_chunk())),
        }
    }
}

/// Critical height in metres of a cut slope of inclination `beta_rad` in a cohesive soil
/// (Culmann's wedge analysis, e.g. Das, *Principles of Geotechnical Engineering*; Terzaghi
/// and Peck):
///
/// `H_c = 4 c / gamma * sin(beta) cos(phi) / (1 - cos(beta - phi))`
///
/// `c` cohesion, `gamma = rho g` unit weight, `phi` friction angle (the angle of repose is
/// used as its proxy), valid for `beta > phi`. For `beta <= phi` a slope is stable at any
/// height (returns infinity). For a vertical cut (`beta = 90 deg`) it reduces to the Rankine
/// result `H_c = 4 c / gamma * tan(45 deg + phi / 2)`. Cohesion zero gives zero: a cohesionless
/// soil cannot stand on a slope steeper than its friction angle.
pub fn culmann_critical_height_m(
    cohesion_pa: f64,
    unit_weight_n_m3: f64,
    repose_rad: f64,
    beta_rad: f64,
) -> f64 {
    if beta_rad <= repose_rad {
        return f64::INFINITY;
    }
    let denom = 1.0 - (beta_rad - repose_rad).cos();
    if denom <= 0.0 {
        return f64::INFINITY;
    }
    4.0 * cohesion_pa / unit_weight_n_m3 * beta_rad.sin() * repose_rad.cos() / denom
}

/// Rankine critical height of a vertical cut in a `c`-`phi` soil:
/// `H_c = 4 c / gamma * tan(45 deg + phi / 2)` (metres).
pub fn rankine_vertical_cut_height_m(
    cohesion_pa: f64,
    unit_weight_n_m3: f64,
    repose_rad: f64,
) -> f64 {
    4.0 * cohesion_pa / unit_weight_n_m3 * (std::f64::consts::FRAC_PI_4 + repose_rad / 2.0).tan()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn culmann_reduces_to_rankine_for_a_vertical_cut() {
        for phi_deg in [20.0_f64, 30.0, 35.0, 40.0] {
            let phi = phi_deg.to_radians();
            let culmann =
                culmann_critical_height_m(5000.0, 15_000.0, phi, std::f64::consts::FRAC_PI_2);
            let rankine = rankine_vertical_cut_height_m(5000.0, 15_000.0, phi);
            assert!(
                (culmann - rankine).abs() < 1e-9 * rankine,
                "{phi_deg}: {culmann} {rankine}"
            );
        }
    }

    #[test]
    fn culmann_grows_towards_the_friction_angle_and_vanishes_without_cohesion() {
        let phi = 35.0_f64.to_radians();
        let steep = culmann_critical_height_m(3000.0, 13_000.0, phi, 80.0_f64.to_radians());
        let gentle = culmann_critical_height_m(3000.0, 13_000.0, phi, 50.0_f64.to_radians());
        assert!(gentle > steep && steep > 0.0);
        assert!(culmann_critical_height_m(3000.0, 13_000.0, phi, phi).is_infinite());
        assert_eq!(
            culmann_critical_height_m(0.0, 13_000.0, phi, 60.0_f64.to_radians()),
            0.0
        );
    }

    #[test]
    fn slope_rule_follows_the_tangent() {
        let r = SlopeRule::new(34.0_f32.to_radians().tan());
        assert_eq!(r.allowed[0][1], 1);
        assert_eq!(r.allowed[0][2], 2);
        assert_eq!(r.allowed[0][4], 3);
        assert_eq!(r.allowed[0][8], 6);
        assert!(r.allowed[1][8] > r.allowed[0][8]);
    }
}
