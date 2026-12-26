//! The character controller: a swept axis-aligned box against the voxels (PLAN section 5,
//! M6 task A). Not rapier: the player is the one body that must never tunnel, stick or fall
//! through the world, and the voxel grid makes the exact sweep cheap.
//!
//! **Model**
//! - The body is a box of `width x height x width` metres whose feet are at `position_m`.
//! - Solid for the controller are voxels of phase Solid or Granular ([`MaterialClasses`]).
//!   Liquids and gases are not. Outside the world bounds the sides and the floor are solid.
//!   In a streamed world (one whose edits need loaded chunks, `VoxelWorld::edits_need_loaded`)
//!   a voxel in an unloaded chunk is solid too, so the body never enters ground that has not
//!   arrived. A world that is fully resident (the generated test scene, which stores no air
//!   chunks) reads a missing chunk as air and never freezes the body.
//! - One call of [`step_character`] is one 20 Hz tick. It is split into substeps that move no
//!   axis by more than [`MAX_SUBSTEP_M`]; in each substep the body moves along y, then x, then z.
//!   A move enters at most one new layer of voxels, which is tested as a slab; a blocked move is
//!   clamped to the face of the layer, exactly (the box is shrunk by [`SKIN_M`] when it is
//!   mapped onto voxels, so a body resting on a face does not read the neighbour).
//! - Step-up: while the body stands on the ground (or treads water at the edge of a bank), a
//!   horizontal move that is blocked tries to put the feet on the first voxel layer boundaries
//!   up to the step height (3 voxels by default) and moves on if the box is free there, also
//!   above the starting point.
//! - On the ground the speed follows the wish with the acceleration and deceleration of the data.
//!   A corner that catches only the edge of the box (`corner_slide_m`) does not stop a walk: the
//!   body slides sideways past it.
//! - Vertical motion is exact for constant acceleration inside a substep (the jump apex is that
//!   of the continuous parabola). Water adds buoyancy `g f rho_liquid / rho_body` (`f` is the
//!   immersed fraction of the body, which is treated as a prism of uniform density) and a linear
//!   drag [`WATER_DRAG_PER_S`] towards the velocity the swimmer's own effort asks for.
//! - While the chunks around the body are not loaded the body is frozen: no gravity, no move.
//!
//! **Bodies (task A2).** The rigid bodies of the physics world heavier than the push limit of
//! the data (`debris.max_push_mass_kg`) are obstacles of the same sweep ([`crate::obstacle`]:
//! their greedy boxes in world space, tested with the separating axis theorem). Lighter bodies
//! are ignored: the kinematic capsule of the physics world pushes them aside. Bodies are static
//! during the tick (they were stepped just before). Then
//! - a body that moved into the box pushes the player out along the shortest free way; if none
//!   is free the player is *pinned*: it stops and the tick reports the crush energy
//!   `m g depth` ([`Crush`]);
//! - standing on a body is standing on ground; the body is remembered with the feet in its
//!   frame ([`Support`]) and the next tick carries the feet along with the body's motion
//!   (position and rotation of the body; its velocity is not inherited by a jump).
//!
//! **Cost.** A tick reads about 250 voxels in the quiet case (the penetration check of the box
//! and the immersion samples); every substep of a fall adds three slabs of 36 voxels. Bodies
//! add 15 axes per box within reach (a few per body near the player).

use crate::obstacle::{BodyObstacle, Obstacles, Push, to_local, to_world};
use crate::world::GRAVITY_M_S2;
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DVec3, IVec3, Vec2, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase, PlayerData};
use cw_voxel::{ChunkSlot, VoxelWorld};

/// Largest distance a substep moves the body along one axis, in metres (half a voxel, so a move
/// enters at most one new layer of voxels).
pub const MAX_SUBSTEP_M: f64 = 0.05;
/// Tolerance of the box against the voxel faces, in metres. The box is shrunk by this on every
/// side when it is mapped onto voxels; it is far above the rounding error of `f64` positions
/// (about 1e-12 m at 10 km) and far below anything visible.
pub const SKIN_M: f64 = 1e-5;
/// A body whose feet are at most this far above solid ground counts as grounded, in metres.
pub const GROUND_PROBE_M: f64 = 1e-3;
/// Linear drag of the water in 1/s: the swimmer's velocity relaxes to the velocity of its own
/// effort with this rate, scaled by the immersed fraction. A design constant, chosen so that
/// floating up from a dive is damped (the buoyancy spring `g rho_l / (rho_b h)` is about
/// 6 1/s^2, critical damping needs about 5 1/s; a swimmer is not a smooth prism, so 3 1/s).
pub const WATER_DRAG_PER_S: f32 = 3.0;
/// Horizontal acceleration the body can apply in the air, in m/s^2 (a design constant:
/// a little control of a jump, none while no key is held).
pub const AIR_ACCEL_M_S2: f32 = 8.0;
/// Speed a fall does not exceed, in m/s: terminal velocity of a falling person, about 55 m/s
/// belly-down and 70 m/s head-down (the model has no air drag, this is the cap).
pub const MAX_FALL_SPEED_M_S: f32 = 55.0;
/// Immersed fraction from which the body swims instead of walking.
pub const SWIM_FRACTION: f32 = 0.5;
/// Immersed fraction from which the swimmer can tread water up or down (feet at least 0.27 m
/// below the surface for a 1.8 m body), so the step-up reaches a bank at the water level.
pub const TREAD_FRACTION: f32 = 0.15;
/// The highest the body is lifted out of ground it is found inside of, in metres.
pub const MAX_DEPENETRATION_M: f64 = 2.0;
/// The farthest a body carries the feet in one tick, in metres (a larger jump is a teleport).
const MAX_CARRY_M: f64 = 2.0;
/// Most substeps of one tick (a fall at the terminal speed needs 55).
const MAX_SUBSTEPS: usize = 64;
/// Samples per horizontal axis of the immersion query of [`VoxelWater`].
const WATER_SAMPLES_PER_AXIS: usize = 3;

/// What a voxel material is to the controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaterialClass {
    /// Gas or empty: the body moves through.
    Free,
    /// Solid or granular: blocks the body.
    Solid,
    /// Liquid with its density in kg/m3: the body moves through and floats in it.
    Liquid {
        /// Density of the liquid in kg/m3.
        density_kg_m3: f32,
    },
}

/// The class of every material, built once from the registry (the controller never names a
/// material: it reads the phase).
#[derive(Clone, Debug)]
pub struct MaterialClasses {
    classes: Vec<MaterialClass>,
}

impl MaterialClasses {
    /// Classifies every material of the registry by its phase.
    pub fn from_registry(registry: &MaterialRegistry) -> Self {
        let mut classes = vec![MaterialClass::Free; registry.len().max(1)];
        for (id, material) in registry.iter() {
            classes[id.index()] = match material.phase {
                Phase::Solid | Phase::Granular => MaterialClass::Solid,
                Phase::Liquid => MaterialClass::Liquid {
                    density_kg_m3: material.density_kg_m3,
                },
                Phase::Gas => MaterialClass::Free,
            };
        }
        Self { classes }
    }

    /// The class of a material (unknown ids are free).
    #[inline]
    pub fn class(&self, id: MaterialId) -> MaterialClass {
        self.classes
            .get(id.index())
            .copied()
            .unwrap_or(MaterialClass::Free)
    }
}

/// Dimensions, mass and speeds of the body, from `player.ron`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterParams {
    /// Half of the width and depth of the box in metres.
    pub half_width_m: f64,
    /// Height of the box in metres.
    pub height_m: f64,
    /// Eye height above the feet in metres.
    pub eye_height_m: f64,
    /// Mass in kg.
    pub mass_kg: f32,
    /// Effective density for buoyancy in kg/m3.
    pub density_kg_m3: f32,
    /// Walking speed in m/s.
    pub walk_speed_m_s: f32,
    /// Sprinting speed in m/s.
    pub sprint_speed_m_s: f32,
    /// Acceleration on the ground in m/s^2.
    pub ground_accel_m_s2: f32,
    /// Deceleration on the ground in m/s^2.
    pub ground_decel_m_s2: f32,
    /// A corner that overlaps the box by at most this is slid past, in metres.
    pub corner_slide_m: f64,
    /// Take-off speed of a jump in m/s, `sqrt(2 g h)`.
    pub jump_speed_m_s: f32,
    /// Highest step climbed automatically, in metres.
    pub step_up_m: f64,
    /// Swimming speed in m/s.
    pub swim_speed_m_s: f32,
    /// Speed of swimming up or down in m/s.
    pub swim_vertical_speed_m_s: f32,
    /// Bodies up to this mass in kg are pushed aside by the player; heavier ones are obstacles.
    pub max_push_mass_kg: f32,
}

impl CharacterParams {
    /// The parameters of the data file.
    pub fn from_data(data: &PlayerData) -> Self {
        Self {
            half_width_m: f64::from(data.body.width_m) * 0.5,
            height_m: f64::from(data.body.height_m),
            eye_height_m: f64::from(data.body.eye_height_m),
            mass_kg: data.body.mass_kg,
            density_kg_m3: data.body.density_kg_m3,
            walk_speed_m_s: data.movement.walk_speed_m_s,
            sprint_speed_m_s: data.movement.sprint_speed_m_s(),
            ground_accel_m_s2: data.movement.ground_accel_m_s2,
            ground_decel_m_s2: data.movement.ground_decel_m_s2,
            corner_slide_m: f64::from(data.movement.corner_slide_m),
            jump_speed_m_s: (2.0 * GRAVITY_M_S2 * data.movement.jump_height_m).sqrt(),
            step_up_m: f64::from(data.movement.step_up_height_m),
            swim_speed_m_s: data.movement.swim_speed_m_s,
            swim_vertical_speed_m_s: data.movement.swim_vertical_speed_m_s,
            max_push_mass_kg: data.debris.max_push_mass_kg,
        }
    }
}

/// The body the feet stand on: the feet in the body's frame, so that the next tick can carry the
/// player along with the body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Support {
    /// The body (`BodyId.0`).
    pub body: u32,
    /// Centre of the feet in body-local metres (origin at the body's pivot).
    pub local_feet_m: DVec3,
}

/// The dynamic state of the body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterState {
    /// Centre of the feet in world metres (the box stands on `y`).
    pub position_m: DVec3,
    /// Velocity in m/s.
    pub velocity_m_s: Vec3,
    /// Whether the feet rest on solid ground.
    pub grounded: bool,
    /// The body the feet stand on, if the ground is a body and not the voxels.
    pub support: Option<Support>,
}

impl CharacterState {
    /// A body at rest with its feet at `position_m`, not yet known to be grounded.
    pub fn new(position_m: DVec3) -> Self {
        Self {
            position_m,
            velocity_m_s: Vec3::ZERO,
            grounded: false,
            support: None,
        }
    }

    /// The eye position in world metres.
    pub fn eye_m(&self, params: &CharacterParams) -> DVec3 {
        self.position_m + DVec3::new(0.0, params.eye_height_m, 0.0)
    }

    /// A hash of the exact pose (position and velocity bits, grounded), for determinism tests.
    pub fn pose_hash(&self) -> u64 {
        let h = cw_core::rng::derive_seed(
            0x706c_6179_6572,
            &[
                self.position_m.x.to_bits(),
                self.position_m.y.to_bits(),
                self.position_m.z.to_bits(),
                u64::from(self.velocity_m_s.x.to_bits()),
                u64::from(self.velocity_m_s.y.to_bits()),
                u64::from(self.velocity_m_s.z.to_bits()),
                u64::from(self.grounded),
            ],
        );
        match self.support {
            None => h,
            Some(s) => cw_core::rng::derive_seed(
                h,
                &[
                    u64::from(s.body),
                    s.local_feet_m.x.to_bits(),
                    s.local_feet_m.y.to_bits(),
                    s.local_feet_m.z.to_bits(),
                ],
            ),
        }
    }
}

/// What the player asks of the body for one tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterInput {
    /// Desired horizontal direction in world axes (x, z); its length (at most 1) scales the
    /// speed.
    pub wish: Vec2,
    /// Move at sprint speed.
    pub sprint: bool,
    /// Jump, or swim up.
    pub jump: bool,
    /// Swim down.
    pub swim_down: bool,
}

/// How much of a box is under a liquid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Immersion {
    /// Fraction of the box volume that is liquid, in `[0, 1]`.
    pub fraction: f32,
    /// Mean density of that liquid in kg/m3 (0 when `fraction` is 0).
    pub density_kg_m3: f32,
}

/// The water port: how much of a box of world space is under a liquid. [`VoxelWater`] answers
/// from the voxels; the hydro window (water that is not in voxels) gets its answer from the
/// coupling of `cw_app` once the survival needs land (task C). A closure with the same
/// signature also works.
pub trait WaterPort {
    /// The immersion of the box `min_m..max_m` (world metres).
    fn immersion(&self, min_m: DVec3, max_m: DVec3) -> Immersion;
}

impl<F: Fn(DVec3, DVec3) -> Immersion> WaterPort for F {
    fn immersion(&self, min_m: DVec3, max_m: DVec3) -> Immersion {
        self(min_m, max_m)
    }
}

/// No water anywhere.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoWater;

impl WaterPort for NoWater {
    fn immersion(&self, _min_m: DVec3, _max_m: DVec3) -> Immersion {
        Immersion::default()
    }
}

/// The water of the voxels: liquid voxels (the voxel water of `cw_sim_fluid3d`, ice melt, a
/// poured bucket). Samples a grid of 3 x 3 columns through the box, one point per voxel layer,
/// and weights each layer by the height of the box inside it, so the answer is continuous in the
/// height of the box.
pub struct VoxelWater<'a> {
    world: &'a VoxelWorld,
    classes: &'a MaterialClasses,
}

impl<'a> VoxelWater<'a> {
    /// The voxel water of `world`.
    pub fn new(world: &'a VoxelWorld, classes: &'a MaterialClasses) -> Self {
        Self { world, classes }
    }
}

impl WaterPort for VoxelWater<'_> {
    fn immersion(&self, min_m: DVec3, max_m: DVec3) -> Immersion {
        let vs = f64::from(VOXEL_SIZE_M);
        let height = max_m.y - min_m.y;
        let n = WATER_SAMPLES_PER_AXIS;
        let samples = (n * n) as f64;
        let first = (min_m.y / vs).floor() as i32;
        let last = if height > 0.0 {
            (max_m.y / vs - 1e-9).floor() as i32
        } else {
            first
        };
        let mut liquid_volume = 0.0;
        let mut density_weighted = 0.0;
        for layer in first..=last {
            let lo = (f64::from(layer) * vs).max(min_m.y);
            let hi = (f64::from(layer + 1) * vs).min(max_m.y);
            let overlap = if height > 0.0 {
                (hi - lo).max(0.0)
            } else {
                1.0
            };
            let (mut count, mut density) = (0.0, 0.0);
            for iz in 0..n {
                for ix in 0..n {
                    let fx = (ix as f64 + 0.5) / n as f64;
                    let fz = (iz as f64 + 0.5) / n as f64;
                    let x = min_m.x + (max_m.x - min_m.x) * fx;
                    let z = min_m.z + (max_m.z - min_m.z) * fz;
                    let p = VoxelPos::new((x / vs).floor() as i32, layer, (z / vs).floor() as i32);
                    if let MaterialClass::Liquid { density_kg_m3 } =
                        self.classes.class(self.world.get(p).material())
                    {
                        count += 1.0;
                        density += f64::from(density_kg_m3);
                    }
                }
            }
            liquid_volume += overlap * count / samples;
            density_weighted += overlap * density / samples;
        }
        let total = if height > 0.0 { height } else { 1.0 };
        if liquid_volume <= 0.0 {
            return Immersion::default();
        }
        Immersion {
            fraction: (liquid_volume / total).clamp(0.0, 1.0) as f32,
            density_kg_m3: (density_weighted / liquid_volume) as f32,
        }
    }
}

/// A body that pins the player: there is no free place to be pushed to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crush {
    /// The body (`BodyId.0`).
    pub body: u32,
    /// Its mass in kg.
    pub mass_kg: f32,
    /// The work the body's weight does on the player's box this tick, `m g d` for the overlap
    /// `d` it demands, in joules.
    pub energy_j: f32,
}

/// What happened during a tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepReport {
    /// The chunks around the body were not loaded: nothing moved.
    pub frozen: bool,
    /// Speed in m/s of a landing during this tick (the vertical speed at contact), if the body
    /// landed from the air. Walking off a ledge and landing again reports a small number; the
    /// caller applies its injury threshold.
    pub impact_speed_m_s: Option<f32>,
    /// The material the feet stand on, when grounded (the voxel under the middle of the feet,
    /// else the first solid voxel under them).
    pub ground_material: Option<MaterialId>,
    /// Immersed fraction of the body at the start of the tick (the one the water forces of the
    /// tick use).
    pub immersion: f32,
    /// The eye is under a liquid.
    pub eye_submerged: bool,
    /// The body swims (immersed beyond [`SWIM_FRACTION`]).
    pub swimming: bool,
    /// The body climbed a step during this tick.
    pub stepped_up: bool,
    /// The body walked down a drop no higher than a step during this tick, keeping its feet on
    /// the ground (no fall, no landing).
    pub stepped_down: bool,
    /// The body was found inside solid ground and lifted out of it (a block placed on it).
    pub lifted_out: bool,
    /// A body moved into the player's box and pushed the player out of it.
    pub pushed_out: bool,
    /// The player is pinned between a body and the world (see [`Crush`]); nothing moved.
    pub crush: Option<Crush>,
    /// The body the feet stand on, when the ground is a body (`BodyId.0`).
    pub riding: Option<u32>,
}

/// Axis-aligned box in metres.
#[derive(Clone, Copy)]
pub(crate) struct Box3 {
    pub(crate) min: [f64; 3],
    pub(crate) max: [f64; 3],
}

impl Box3 {
    fn of(position_m: DVec3, p: &CharacterParams) -> Self {
        Self {
            min: [
                position_m.x - p.half_width_m,
                position_m.y,
                position_m.z - p.half_width_m,
            ],
            max: [
                position_m.x + p.half_width_m,
                position_m.y + p.height_m,
                position_m.z + p.half_width_m,
            ],
        }
    }
}

/// The voxels as the controller sees them.
struct Grid<'a> {
    world: &'a VoxelWorld,
    classes: &'a MaterialClasses,
    /// Chunks that are not loaded are unknown ground (solid, and the body freezes next to them),
    /// not air.
    streamed: bool,
}

/// The two axes other than `axis`.
const fn others(axis: usize) -> (usize, usize) {
    match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

fn voxel_range(lo_m: f64, hi_m: f64) -> (i32, i32) {
    let vs = f64::from(VOXEL_SIZE_M);
    (
        ((lo_m + SKIN_M) / vs).floor() as i32,
        ((hi_m - SKIN_M) / vs).floor() as i32,
    )
}

impl Grid<'_> {
    /// Whether the voxel blocks the body (see the module documentation).
    #[inline]
    fn solid(&self, p: IVec3) -> bool {
        let bounds = self.world.bounds();
        let pos = VoxelPos(p);
        if !bounds.contains(pos) {
            // The sides and the floor of the world are walls; above it is open sky.
            return p.y < bounds.max.0.y;
        }
        match self.world.slot(pos.chunk()) {
            None => self.streamed,
            Some(ChunkSlot::Uniform(v)) => self.classes.class(v.material()) == MaterialClass::Solid,
            Some(ChunkSlot::Mixed(c)) => {
                self.classes.class(c.get(pos.local_in_chunk()).material()) == MaterialClass::Solid
            }
        }
    }

    /// The first solid voxel of the slab `layer` along `axis` under the box, with the middle
    /// column preferred; `None` if the slab is free.
    fn slab_hit(&self, axis: usize, layer: i32, b: &Box3) -> Option<IVec3> {
        let (a, c) = others(axis);
        let (a0, a1) = voxel_range(b.min[a], b.max[a]);
        let (c0, c1) = voxel_range(b.min[c], b.max[c]);
        let at = |i: i32, j: i32| {
            let mut p = [0; 3];
            p[axis] = layer;
            p[a] = i;
            p[c] = j;
            let p = IVec3::from_array(p);
            self.solid(p).then_some(p)
        };
        // The middle column first, so the ground material is the one under the feet.
        let (mi, mj) = ((a0 + a1) / 2, (c0 + c1) / 2);
        if let Some(p) = at(mi, mj) {
            return Some(p);
        }
        for j in c0..=c1 {
            for i in a0..=a1 {
                if let Some(p) = at(i, j) {
                    return Some(p);
                }
            }
        }
        None
    }

    fn slab_blocked(&self, axis: usize, layer: i32, b: &Box3) -> bool {
        self.slab_hit(axis, layer, b).is_some()
    }

    /// Whether no voxel overlaps the box.
    fn box_free(&self, b: &Box3) -> bool {
        let (y0, y1) = voxel_range(b.min[1], b.max[1]);
        (y0..=y1).all(|y| !self.slab_blocked(1, y, b))
    }

    /// Whether the chunks the box (grown by `margin_m`) touches are loaded. Chunks entirely
    /// outside the world bounds count as loaded (they are walls).
    fn chunks_loaded(&self, b: &Box3, margin_m: f64) -> bool {
        if !self.streamed {
            return true;
        }
        let vs = f64::from(VOXEL_SIZE_M);
        let lo = IVec3::new(
            ((b.min[0] - margin_m) / vs).floor() as i32,
            ((b.min[1] - margin_m) / vs).floor() as i32,
            ((b.min[2] - margin_m) / vs).floor() as i32,
        );
        let hi = IVec3::new(
            ((b.max[0] + margin_m) / vs).floor() as i32,
            ((b.max[1] + margin_m) / vs).floor() as i32,
            ((b.max[2] + margin_m) / vs).floor() as i32,
        );
        let (c_lo, c_hi) = (VoxelPos(lo).chunk().0, VoxelPos(hi).chunk().0);
        let bounds = self.world.bounds();
        for z in c_lo.z..=c_hi.z {
            for y in c_lo.y..=c_hi.y {
                for x in c_lo.x..=c_hi.x {
                    let cp = ChunkPos::new(x, y, z);
                    let o = cp.origin().0;
                    let inside = o.cmpge(bounds.min.0).all()
                        && (o + IVec3::splat(CHUNK_SIZE)).cmple(bounds.max.0).all();
                    let partly = o.cmplt(bounds.max.0).all()
                        && (o + IVec3::splat(CHUNK_SIZE)).cmpgt(bounds.min.0).all();
                    if (inside || partly) && !self.world.is_loaded(cp) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Moves the box by `delta_m` along `axis`; returns the distance moved (the move is clamped
    /// to the face of the first blocking layer).
    fn sweep(&self, axis: usize, delta_m: f64, b: &Box3) -> (f64, bool) {
        if delta_m == 0.0 {
            return (0.0, false);
        }
        let vs = f64::from(VOXEL_SIZE_M);
        if delta_m > 0.0 {
            let old = ((b.max[axis] - SKIN_M) / vs).floor() as i32;
            let new = ((b.max[axis] + delta_m - SKIN_M) / vs).floor() as i32;
            if new > old && self.slab_blocked(axis, new, b) {
                let clamp = (f64::from(new) * vs - b.max[axis]).max(0.0);
                return (clamp.min(delta_m), true);
            }
        } else {
            let old = ((b.min[axis] + SKIN_M) / vs).floor() as i32;
            let new = ((b.min[axis] + delta_m + SKIN_M) / vs).floor() as i32;
            if new < old && self.slab_blocked(axis, new, b) {
                let clamp = (f64::from(new + 1) * vs - b.min[axis]).min(0.0);
                return (clamp.max(delta_m), true);
            }
        }
        (delta_m, false)
    }

    /// The solid voxel just under the feet (within [`GROUND_PROBE_M`]), if any.
    fn ground_under(&self, b: &Box3) -> Option<IVec3> {
        let vs = f64::from(VOXEL_SIZE_M);
        let layer = ((b.min[1] - GROUND_PROBE_M + SKIN_M) / vs).floor() as i32;
        self.slab_hit(1, layer, b)
    }
}

/// Moves the body one tick (`dt_s`, 0.05 s at 20 Hz). See the module documentation. `bodies` are
/// the rigid bodies of the physics world near the player in their poses after the last step
/// (empty without debris); only those heavier than the push limit block the player.
// The state, the input, the data and the four views of the world (voxels, classes, water,
// bodies) are what a tick reads; a struct that bundled the world would only move the count.
#[allow(clippy::too_many_arguments)]
pub fn step_character(
    state: &mut CharacterState,
    input: &CharacterInput,
    params: &CharacterParams,
    world: &VoxelWorld,
    classes: &MaterialClasses,
    water: &dyn WaterPort,
    bodies: &[BodyObstacle],
    dt_s: f32,
) -> StepReport {
    let grid = Grid {
        world,
        classes,
        streamed: world.edits_need_loaded(),
    };
    let mut report = StepReport::default();
    let dt = f64::from(dt_s);
    let vs = f64::from(VOXEL_SIZE_M);

    // Frozen while the world around the body has not arrived: the margin covers the longest
    // move of this tick, a step up and the voxels the substeps read.
    let b = Box3::of(state.position_m, params);
    let travel = f64::from(state.velocity_m_s.abs().max_element()) * dt;
    if !grid.chunks_loaded(&b, travel + params.step_up_m + 4.0 * vs) {
        report.frozen = true;
        state.velocity_m_s = Vec3::ZERO;
        return report;
    }

    // The heavy bodies the box can meet this tick (a fall can move it 3 m, plus a push-out).
    let vy_end = state.velocity_m_s.y - GRAVITY_M_S2 * dt_s;
    let reach = travel.max(f64::from(vy_end.abs()) * dt) + params.step_up_m + 2.0;
    let obs = Obstacles::build(bodies, &b, reach, params.max_push_mass_kg);

    // Standing on a body: it carried the feet since the last tick.
    if let Some(sup) = state.support.take()
        && let Some(pose) = obs.pose_of(sup.body)
    {
        let delta = to_world(&pose, sup.local_feet_m) - state.position_m;
        if delta.length() < MAX_CARRY_M {
            let mut pos = state.position_m;
            for axis in [1usize, 0, 2] {
                let b = Box3::of(pos, params);
                pos[axis] += sweep_all(&grid, &obs, axis, delta[axis], &b).0;
            }
            state.position_m = pos;
        }
    }

    // Inside ground (a block was placed on the body): lift out of it.
    if !grid.box_free(&b) {
        let base = ((state.position_m.y + SKIN_M) / vs).floor() * vs;
        let free = (1..=(MAX_DEPENETRATION_M / vs).round() as i32).find_map(|i| {
            let mut lifted = state.position_m;
            lifted.y = base + f64::from(i) * vs;
            grid.box_free(&Box3::of(lifted, params)).then_some(lifted)
        });
        let Some(lifted) = free else {
            state.velocity_m_s = Vec3::ZERO;
            return report;
        };
        state.position_m = lifted;
        state.velocity_m_s.y = state.velocity_m_s.y.max(0.0);
        report.lifted_out = true;
    }

    // A body moved into the box: out along the shortest free way, or pinned.
    if !obs.is_empty() {
        let b = Box3::of(state.position_m, params);
        if let Some((index, pushes)) = obs.deepest_penetration(&b) {
            let free_at = |p: DVec3| {
                let nb = Box3::of(p, params);
                grid.box_free(&nb) && !obs.penetrates(&nb)
            };
            let way_out = pushes.iter().find_map(|&Push { dir, depth_m }| {
                let p = state.position_m + dir * (depth_m + 2.0 * SKIN_M);
                free_at(p).then_some((p, dir.as_vec3()))
            });
            let Some((p, dir)) = way_out else {
                let mass_kg = obs.mass_of(index);
                report.crush = mass_kg.is_finite().then(|| Crush {
                    body: obs.body_of(index),
                    mass_kg,
                    energy_j: mass_kg * GRAVITY_M_S2 * pushes[0].depth_m as f32,
                });
                state.velocity_m_s = Vec3::ZERO;
                return report;
            };
            state.position_m = p;
            let into = state.velocity_m_s.dot(dir);
            if into < 0.0 {
                state.velocity_m_s -= dir * into;
            }
            report.pushed_out = true;
        }
    }

    // Water at the start of the tick.
    let b = Box3::of(state.position_m, params);
    let body = water.immersion(DVec3::from_array(b.min), DVec3::from_array(b.max));
    let eye = state.eye_m(params);
    let eye_box = water.immersion(eye - DVec3::splat(0.05), eye + DVec3::splat(0.05));
    report.eye_submerged = eye_box.fraction > 0.5;
    let f = body.fraction.clamp(0.0, 1.0);
    let swimming = f >= SWIM_FRACTION;
    report.swimming = swimming;
    report.immersion = f;

    // Horizontal velocity: quick but not instant on the ground, a little control in the air, drag
    // towards the swimmer's own velocity in water.
    let wish = if input.wish.length_squared() > 1.0 {
        input.wish.normalize()
    } else {
        input.wish
    };
    let speed = if swimming {
        params.swim_speed_m_s
    } else if input.sprint {
        params.sprint_speed_m_s
    } else {
        params.walk_speed_m_s
    };
    let target = wish * speed;
    let mut vh = Vec2::new(state.velocity_m_s.x, state.velocity_m_s.z);
    if swimming {
        let k = 1.0 - (-WATER_DRAG_PER_S * dt_s).exp();
        vh += (target - vh) * k;
    } else if state.grounded {
        let rate = if target.length_squared() < vh.length_squared() {
            params.ground_decel_m_s2
        } else {
            params.ground_accel_m_s2
        };
        vh = vh.move_towards(target, rate * dt_s);
    } else if wish != Vec2::ZERO {
        vh = vh.move_towards(target, AIR_ACCEL_M_S2 * dt_s);
    }
    state.velocity_m_s.x = vh.x;
    state.velocity_m_s.z = vh.y;

    // Jump from the ground; swim up or down in water.
    let tread = f >= TREAD_FRACTION && !(state.grounded && f < SWIM_FRACTION);
    let swim_target = if tread && input.jump {
        Some(params.swim_vertical_speed_m_s)
    } else if f >= TREAD_FRACTION && input.swim_down {
        Some(-params.swim_vertical_speed_m_s)
    } else {
        None
    };
    if state.grounded && input.jump && f < SWIM_FRACTION && state.velocity_m_s.y <= 0.0 {
        state.velocity_m_s.y = params.jump_speed_m_s;
        state.grounded = false;
    }
    let buoyancy = if f > 0.0 {
        GRAVITY_M_S2 * f * body.density_kg_m3 / params.density_kg_m3
    } else {
        0.0
    };
    let drag = WATER_DRAG_PER_S * f;
    // Climbing a bank from the water: the step-up also works while treading water upwards.
    let can_step = state.grounded || (tread && input.jump);

    // Substeps.
    let max_move = f64::from(
        state
            .velocity_m_s
            .x
            .abs()
            .max(state.velocity_m_s.z.abs())
            .max(state.velocity_m_s.y.abs())
            .max(vy_end.abs()),
    ) * dt;
    let n = ((max_move / MAX_SUBSTEP_M).ceil() as usize).clamp(1, MAX_SUBSTEPS);
    let sub_dt = dt / n as f64;
    let sub_dt_f = sub_dt as f32;
    let mut pos = state.position_m;
    let mut vel = state.velocity_m_s;
    let mut grounded = state.grounded;
    let mut impact: Option<f32> = None;
    // The box of `obs` the feet stand on (only when no voxel does).
    let mut ground_body: Option<usize> = None;
    for _ in 0..n {
        // Vertical: exact for constant acceleration, with drag towards the swimmer's effort.
        let v0 = vel.y;
        let accel = match swim_target {
            Some(vt) => -WATER_DRAG_PER_S * (v0 - vt),
            None => buoyancy - GRAVITY_M_S2 - drag * v0,
        };
        let v1 = (v0 + accel * sub_dt_f).clamp(-MAX_FALL_SPEED_M_S, MAX_FALL_SPEED_M_S);
        let dy = f64::from(v0 + v1) * 0.5 * sub_dt;
        let was_airborne = !grounded;
        let (moved, blocked) = sweep_all(&grid, &obs, 1, dy, &Box3::of(pos, params));
        pos.y += moved;
        vel.y = v1;
        if blocked {
            if dy < 0.0 {
                if was_airborne {
                    // Speed at contact from `v^2 = v0^2 + 2 a d` over the part of the substep
                    // that was free.
                    let a = f64::from(accel);
                    let v_contact = (f64::from(v0) * f64::from(v0) + 2.0 * a * moved)
                        .max(0.0)
                        .sqrt() as f32;
                    impact = Some(impact.map_or(v_contact, |i| i.max(v_contact)));
                }
                grounded = true;
            }
            vel.y = 0.0;
        } else if dy != 0.0 {
            grounded = false;
            ground_body = None;
        }
        let grounded_before = grounded;
        let mut stepped = false;
        // Horizontal, with the step-up.
        for axis in [0usize, 2] {
            let delta = f64::from(if axis == 0 { vel.x } else { vel.z }) * sub_dt;
            if delta == 0.0 {
                continue;
            }
            let b = Box3::of(pos, params);
            let (moved, blocked) = sweep_all(&grid, &obs, axis, delta, &b);
            if blocked
                && can_step
                && let Some(y) = step_up(&grid, &obs, params, &b, axis, delta)
            {
                pos.y = y;
                add_axis(&mut pos, axis, delta);
                report.stepped_up = true;
                stepped = true;
                grounded = true;
                continue;
            }
            add_axis(&mut pos, axis, moved);
            if blocked
                && grounded
                && let Some((side, shift)) = corner_slide(
                    &grid,
                    &obs,
                    params,
                    &Box3::of(pos, params),
                    axis,
                    delta,
                    vel,
                )
            {
                // Sideways no faster than the walk that was stopped, which goes on.
                let shift = shift.clamp(-delta.abs(), delta.abs());
                let b = Box3::of(pos, params);
                add_axis(&mut pos, side, sweep_all(&grid, &obs, side, shift, &b).0);
                continue;
            }
            if blocked {
                if axis == 0 {
                    vel.x = 0.0;
                } else {
                    vel.z = 0.0;
                }
            }
        }
        // Step-down: a body that walks off a drop no higher than a step keeps its feet on the
        // ground (the mirror of the step-up) instead of falling and landing again; a deeper
        // drop is a fall. Not while swimming or rising.
        if grounded_before && !stepped && vel.y <= 0.0 && f < SWIM_FRACTION {
            let b = Box3::of(pos, params);
            let unsupported =
                grid.ground_under(&b).is_none() && (obs.is_empty() || obs.support(&b).is_none());
            if unsupported {
                let (moved, blocked) =
                    sweep_all(&grid, &obs, 1, -(params.step_up_m + GROUND_PROBE_M), &b);
                if blocked {
                    pos.y += moved;
                    vel.y = 0.0;
                    report.stepped_down = true;
                }
            }
        }
        // Standing on the ground, within a millimetre.
        if vel.y <= 0.0 {
            let b = Box3::of(pos, params);
            let on_voxels = grid.ground_under(&b).is_some();
            ground_body = if on_voxels || obs.is_empty() {
                None
            } else {
                obs.support(&b)
            };
            grounded = on_voxels || ground_body.is_some();
        }
    }
    state.position_m = pos;
    state.velocity_m_s = vel;
    state.grounded = grounded;
    report.impact_speed_m_s = impact;
    if grounded {
        report.ground_material = match grid.ground_under(&Box3::of(pos, params)) {
            Some(p) => Some(world.get(VoxelPos(p)).material()),
            None => ground_body.map(|i| obs.material_of(i)),
        };
    }
    state.support = ground_body.filter(|_| grounded).and_then(|i| {
        let body = obs.body_of(i);
        let pose = obs.pose_of(body)?;
        Some(Support {
            body,
            local_feet_m: to_local(&pose, pos),
        })
    });
    report.riding = state.support.map(|s| s.body);
    report
}

/// Moves the box by `delta_m` along `axis` through voxels and bodies; returns the distance moved
/// and whether something blocked the move.
fn sweep_all(grid: &Grid, obs: &Obstacles, axis: usize, delta_m: f64, b: &Box3) -> (f64, bool) {
    let (moved, blocked) = grid.sweep(axis, delta_m, b);
    if obs.is_empty() {
        return (moved, blocked);
    }
    let hit = obs.sweep(axis, moved, b);
    (hit.moved, blocked || hit.blocked)
}

fn add_axis(p: &mut DVec3, axis: usize, v: f64) {
    match axis {
        0 => p.x += v,
        1 => p.y += v,
        _ => p.z += v,
    }
}

/// The way past a corner that catches the edge of the box moving by `delta_m` along `axis`: the
/// side axis and the signed distance along it, at most `corner_slide_m`, from which the move is
/// free or a step. `None` for a wall, and when the body already moves the other way.
fn corner_slide(
    grid: &Grid,
    obs: &Obstacles,
    p: &CharacterParams,
    b: &Box3,
    axis: usize,
    delta_m: f64,
    vel: Vec3,
) -> Option<(usize, f64)> {
    let vs = f64::from(VOXEL_SIZE_M);
    let side = 2 - axis;
    // Distances that put an edge of the box on a voxel face, so it leaves whole columns.
    let to_face = [
        b.max[side] - ((b.max[side] - SKIN_M) / vs).floor() * vs,
        ((b.min[side] + SKIN_M) / vs).floor() * vs + vs - b.min[side],
    ];
    let passable = |shift: f64| {
        let mut to = *b;
        to.min[side] += shift;
        to.max[side] += shift;
        grid.box_free(&to)
            && (obs.is_empty() || !obs.penetrates(&to))
            && (!sweep_all(grid, obs, axis, delta_m, &to).1
                || step_up(grid, obs, p, &to, axis, delta_m).is_some())
    };
    [-1.0, 1.0]
        .into_iter()
        .zip(to_face)
        .filter(|(sign, _)| f64::from(vel[side]) * sign >= 0.0)
        .filter_map(|(sign, first)| {
            (0..)
                .map(|column| first + f64::from(column) * vs)
                .take_while(|d| *d <= p.corner_slide_m)
                .find(|d| passable(sign * d))
                .map(|d| (sign, d))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(sign, d)| (side, sign * d))
}

/// The feet height of the first voxel layer boundary within the step height at which the box,
/// moved by `delta_m` along `axis`, is free and the way up at the old position is free;
/// `None` if the obstacle is too high or the head would hit. The box is free of solids before
/// the move, so only the layers it newly enters are read: the top layers of the rise and the
/// layer entered along `axis`.
fn step_up(
    grid: &Grid,
    obs: &Obstacles,
    p: &CharacterParams,
    b: &Box3,
    axis: usize,
    delta_m: f64,
) -> Option<f64> {
    let vs = f64::from(VOXEL_SIZE_M);
    let base = ((b.min[1] + SKIN_M) / vs).floor();
    let top_layer = |max_y: f64| ((max_y - SKIN_M) / vs).floor() as i32;
    for j in 1.. {
        let y = (base + f64::from(j)) * vs;
        let dy = y - b.min[1];
        if dy > p.step_up_m + GROUND_PROBE_M {
            break;
        }
        let mut up = *b;
        up.min[1] += dy;
        up.max[1] += dy;
        let head_free = ((top_layer(b.max[1]) + 1)..=top_layer(up.max[1]))
            .all(|layer| !grid.slab_blocked(1, layer, &up));
        if !head_free {
            continue;
        }
        // Bodies: the way up, the raised box and the layer ahead must be free as well.
        if !obs.is_empty() && (obs.sweep(1, dy, b).blocked || obs.penetrates(&up)) {
            continue;
        }
        // The layer entered along the axis, over the whole height of the raised box.
        let (old, new) = if delta_m > 0.0 {
            (
                ((up.max[axis] - SKIN_M) / vs).floor() as i32,
                ((up.max[axis] + delta_m - SKIN_M) / vs).floor() as i32,
            )
        } else {
            (
                ((up.min[axis] + SKIN_M) / vs).floor() as i32,
                ((up.min[axis] + delta_m + SKIN_M) / vs).floor() as i32,
            )
        };
        let ahead_free = new == old || !grid.slab_blocked(axis, new, &up);
        if ahead_free && (obs.is_empty() || !obs.sweep(axis, delta_m, &up).blocked) {
            return Some(y);
        }
    }
    None
}
