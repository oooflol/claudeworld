//! The physics world: voxel-cluster rigid bodies and cached terrain colliders on rapier.

use crate::error::PhysicsError;
use crate::greedy::greedy_boxes;
use crate::grid::{BodyGrid, BodyRayHit};
use crate::placement::{Placement, place_voxels};
use crate::terrain::{chunk_boxes, chunk_signature};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DQuat, DVec3, IVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_voxel::{Voxel, VoxelWorld};
use rapier3d::math::{Pose, Vector};
use rapier3d::pipeline::PhysicsWorld as Rapier;
use rapier3d::prelude::{
    ColliderBuilder, ColliderHandle, MassProperties, RigidBodyBuilder, RigidBodyHandle, SharedShape,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

/// Gravitational acceleration in m/s^2 (standard gravity, rounded as in the plan).
pub const GRAVITY_M_S2: f32 = 9.81;
/// Rapier steps per simulation tick. At 20 Hz a tick is 50 ms; two steps of 25 ms keep a body
/// at 15 m/s (a 11 m fall) below 0.4 m of travel per step, and continuous collision detection
/// covers the rest.
pub const SUBSTEPS_PER_TICK: u32 = 2;
/// Largest body: more voxels than this are rejected (the structural system treats larger
/// clusters as anchored).
pub const MAX_BODY_VOXELS: usize = 200_000;
/// Largest bounding box edge of a body in voxels.
pub const MAX_BODY_EXTENT_VOXELS: i32 = 512;
/// A body whose greedy-merged boxes exceed this number uses the convex hull of its voxels as
/// collider instead of the exact compound (the hull is a superset of the body, so voxels never
/// end up inside terrain when it rests on the hull). Mass and inertia always come from the
/// exact boxes.
pub const MAX_COLLIDER_BOXES: usize = 64;
/// Coulomb friction coefficient of rock and soil against rock and soil. Dry rock-on-rock is
/// 0.5 to 0.8 (Byerlee's law: about 0.6 to 0.85 for most rocks), loose soil on rock 0.4 to 0.6.
pub const FRICTION_COEFFICIENT: f32 = 0.6;
/// Coefficient of restitution of tumbling rock debris: a rock rebounds very little because the
/// contact crushes and the energy goes into the ground (typical measured values 0.05 to 0.2).
pub const RESTITUTION_COEFFICIENT: f32 = 0.05;
/// Angular damping in 1/s, a proxy for rolling resistance: real rocks are angular and crush
/// the ground they roll over, so they stop rolling much sooner than the smooth convex hull used
/// as collider would (rolling resistance coefficients of rock on soil are 0.02 to 0.1).
pub const ANGULAR_DAMPING_PER_S: f32 = 3.0;
/// Speed in m/s of the fastest point of a body below which it counts as at rest for the sleep
/// timer (rapier's default 0.05 m/s is meant for stacks, not for debris creeping over a stair-
/// stepped voxel surface; 0.5 m/s is a slow walk).
pub const SLEEP_SPEED_M_S: f32 = 0.5;
/// Seconds a body must stay below rapier's sleep thresholds before it is asleep (and gets
/// re-voxelised by the structural system).
pub const SLEEP_AFTER_S: f32 = 0.6;
/// Terrain colliders not requested for this many ticks are dropped.
pub const TERRAIN_KEEP_TICKS: u64 = 100;
/// Anchor re-centring granularity in metres (the physics origin is a multiple of this).
const ANCHOR_GRID_M: f64 = 64.0;
/// `user_data` marker of terrain colliders.
const TERRAIN_MARK: u128 = 1;
/// `user_data` marker of the collider of the player's capsule.
const PLAYER_MARK: u128 = 2;
/// A capsule that has to move farther than this in one tick is put there instead of moved, in
/// metres (a respawn, a switch of mode).
const CAPSULE_TELEPORT_M: f64 = 5.0;

/// Identifier of a body (monotonic, never reused).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BodyId(pub u32);

/// One voxel of a body, in body-local cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyVoxel {
    /// Cell relative to the body's minimum corner cell.
    pub cell: IVec3,
    /// The voxel, kept exactly for re-voxelising.
    pub voxel: Voxel,
}

/// A box of a body in body-local metres (origin at the body's pivot), for drawing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalBox {
    /// Box centre.
    pub center_m: Vec3,
    /// Half extents along the body axes.
    pub half_extents_m: Vec3,
    /// Material of every voxel in the box.
    pub material: MaterialId,
}

/// Position and orientation of a body in world metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyPose {
    /// World position of the body origin (the pivot: centre of the original bounding box).
    pub translation_m: DVec3,
    /// Orientation.
    pub rotation: Quat,
}

impl BodyPose {
    /// The pose between `self` and `other` (linear position, normalised quaternion lerp).
    pub fn lerp(&self, other: &BodyPose, t: f32) -> BodyPose {
        BodyPose {
            translation_m: self.translation_m.lerp(other.translation_m, f64::from(t)),
            rotation: self.rotation.slerp(other.rotation, t),
        }
    }

    /// Transforms a body-local point (metres) to world metres.
    pub fn transform_point(&self, local: Vec3) -> DVec3 {
        self.translation_m + (self.rotation * local).as_dvec3()
    }
}

/// A snapshot of a body for the application and the structural system.
#[derive(Clone, Debug)]
pub struct BodyState {
    /// The body.
    pub id: BodyId,
    /// Current pose.
    pub pose: BodyPose,
    /// Pose at the start of the last step (for interpolation).
    pub prev_pose: BodyPose,
    /// Linear velocity of the centre of mass in m/s.
    pub linvel_m_s: Vec3,
    /// Angular velocity in rad/s (axis times speed).
    pub angvel_rad_s: Vec3,
    /// Whether rapier put the body to sleep.
    pub sleeping: bool,
    /// Whether the body takes part in the simulation (see [`PhysicsWorld::set_body_enabled`]).
    pub enabled: bool,
    /// Total mass in kilograms.
    pub mass_kg: f32,
    /// Number of voxels.
    pub voxel_count: usize,
    /// Radius of the bounding sphere around the pivot in metres.
    pub radius_m: f32,
    /// Seconds since the body was created.
    pub age_s: f32,
    /// Cheap fingerprint of the body's voxels (cells and exact values), recomputed whenever they
    /// change: render caches and proxies key on it (ADR 0009).
    pub voxel_signature: u64,
}

/// FNV-style hash of a body's voxels in their stored order ((y, z, x) sorted cells).
pub fn voxel_signature(voxels: &[BodyVoxel]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in voxels {
        let cell = (v.cell.x as u32 as u64)
            | ((v.cell.y as u32 as u64) << 21)
            | ((v.cell.z as u32 as u64) << 42);
        for w in [cell, u64::from(v.voxel.raw())] {
            h = (h ^ w).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h ^ voxels.len() as u64
}

/// A hard contact of a body with terrain during the last tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    /// The body that hit.
    pub body: BodyId,
    /// World position of the deepest contact in metres.
    pub point_m: DVec3,
    /// Kinetic energy the body lost in the worst single step of the tick, in joules.
    pub energy_j: f32,
}

/// The player's body in the physics world: a kinematic capsule standing on `feet_m`
/// (M6 task A2). It has infinite mass for rapier, so it pushes the bodies it meets and nothing
/// pushes it; the character controller (`cw_physics::character`) is what moves it out of the
/// way of heavy bodies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerCapsule {
    /// Centre of the feet in world metres.
    pub feet_m: DVec3,
    /// Radius of the capsule in metres (half the width of the player's box).
    pub radius_m: f32,
    /// Height of the capsule in metres, feet to top.
    pub height_m: f32,
    /// The speed at which the capsule's motion is handed to the bodies, in m/s. A larger move
    /// (a step-up, a push-out) is spread over more ticks so that it cannot fling a body; falling
    /// is not capped.
    pub max_speed_m_s: f32,
}

/// A body that hit the player's capsule during the last tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerHit {
    /// The body that hit.
    pub body: BodyId,
    /// World position of the deepest contact in metres.
    pub point_m: DVec3,
    /// Mechanical energy (kinetic and potential, of the centre of mass) the body lost in its
    /// contacts with the capsule during the tick, in joules: what the contact absorbed.
    pub energy_j: f32,
    /// Mass of the body in kg.
    pub mass_kg: f32,
}

/// Counters for the debug overlay and benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhysicsStats {
    /// Bodies in the world.
    pub bodies: usize,
    /// Bodies rapier considers asleep.
    pub sleeping: usize,
    /// Terrain chunks that currently have a collider.
    pub terrain_chunks: usize,
    /// Boxes in all terrain colliders.
    pub terrain_boxes: usize,
    /// Colliders in total (bodies plus terrain).
    pub colliders: usize,
    /// Terrain colliders (re)built during the last [`PhysicsWorld::sync_terrain`].
    pub terrain_rebuilt: usize,
    /// Wall time of the last [`PhysicsWorld::sync_terrain`] in milliseconds.
    pub last_sync_ms: f64,
    /// Wall time of the last [`PhysicsWorld::step`] in milliseconds.
    pub last_step_ms: f64,
}

/// A ray hit on a body (see [`PhysicsWorld::raycast_bodies`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyPick {
    /// The body that was hit.
    pub body: BodyId,
    /// Where on the body (distance, body-local entry point and direction).
    pub hit: BodyRayHit,
}

/// One body that came out of a dig (see [`PhysicsWorld::dig_sphere`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyPiece {
    /// The piece's body id (the dug body's own id when it stayed in one piece).
    pub id: BodyId,
    /// Position of the piece's pivot relative to the dug body's pivot, in the dug body's frame
    /// (metres): a body-local point `p` of the dug body is `p - shift_m` in the piece.
    pub shift_m: Vec3,
    /// Voxels in the piece.
    pub voxel_count: usize,
}

/// The outcome of digging a body.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyDig {
    /// The voxels that were removed, ascending by (y, z, x) cell of the dug body.
    pub removed: Vec<Voxel>,
    /// The bodies that now hold the remaining voxels, in deterministic order (components are
    /// ordered by their lowest voxel in (y, z, x) order). Empty when everything was removed.
    /// If nothing was removed this is the dug body itself with zero shift.
    pub pieces: Vec<BodyPiece>,
}

struct Body {
    handle: RigidBodyHandle,
    collider: ColliderHandle,
    origin_cell: IVec3,
    pivot_cells: Vec3,
    voxels: Arc<[BodyVoxel]>,
    signature: u64,
    boxes: Arc<[LocalBox]>,
    grid: Arc<BodyGrid>,
    /// Centre of mass in body-local metres (origin at the pivot).
    com_local_m: Vec3,
    mass_kg: f32,
    radius_m: f32,
    prev_pose: BodyPose,
    age_s: f32,
}

/// Shape, mass and collider of a set of body voxels.
struct Built {
    boxes: Arc<[LocalBox]>,
    total: MassProperties,
    shape: SharedShape,
    radius_m: f32,
    pivot_cells: Vec3,
}

/// Everything needed to put a body into rapier.
struct NewBody {
    id: BodyId,
    built: Built,
    local: Vec<BodyVoxel>,
    dims: IVec3,
    origin_cell: IVec3,
    pose: BodyPose,
    prev_pose: BodyPose,
    linvel_m_s: Vec3,
    angvel_rad_s: Vec3,
    age_s: f32,
}

/// Greedy boxes, mass properties and collider for voxels in cells `0..dims`.
fn build_shape(local: &[BodyVoxel], dims: IVec3, registry: &MaterialRegistry) -> Built {
    let n = dims.as_uvec3();
    let mut labels = vec![0u16; (n.x * n.y * n.z) as usize];
    for b in local {
        let c = b.cell.as_uvec3();
        labels[(c.x + n.x * (c.y + n.y * c.z)) as usize] = b.voxel.material().0 + 1;
    }
    let cell_boxes = greedy_boxes(n, &labels);
    let pivot_cells = dims.as_vec3() * 0.5;
    let boxes: Arc<[LocalBox]> = cell_boxes
        .iter()
        .map(|b| LocalBox {
            center_m: ((b.min + b.max).as_vec3() * 0.5 - pivot_cells) * VOXEL_SIZE_M,
            half_extents_m: (b.max - b.min).as_vec3() * 0.5 * VOXEL_SIZE_M,
            material: MaterialId(b.label - 1),
        })
        .collect();

    // Mass properties from the exact boxes.
    let mut mass_props: Vec<MassProperties> = Vec::with_capacity(boxes.len());
    for b in boxes.iter() {
        let density = registry.get(b.material).map_or(0.0, |m| m.density_kg_m3);
        mass_props.push(
            MassProperties::from_cuboid(density, to_r(b.half_extents_m))
                .transform_by(&Pose::from_translation(to_r(b.center_m))),
        );
    }
    let total: MassProperties = mass_props.into_iter().sum();

    // Collider.
    let shape = if boxes.len() <= MAX_COLLIDER_BOXES {
        SharedShape::compound(
            boxes
                .iter()
                .map(|b| {
                    (
                        Pose::from_translation(to_r(b.center_m)),
                        SharedShape::cuboid(
                            b.half_extents_m.x,
                            b.half_extents_m.y,
                            b.half_extents_m.z,
                        ),
                    )
                })
                .collect(),
        )
    } else {
        let mut pts = Vec::with_capacity(boxes.len() * 8);
        for b in boxes.iter() {
            for i in 0..8 {
                let s = Vec3::new(
                    if i & 1 == 0 { -1.0 } else { 1.0 },
                    if i & 2 == 0 { -1.0 } else { 1.0 },
                    if i & 4 == 0 { -1.0 } else { 1.0 },
                );
                pts.push(to_r(b.center_m + s * b.half_extents_m));
            }
        }
        SharedShape::convex_hull(&pts).unwrap_or_else(|| {
            let h = dims.as_vec3() * 0.5 * VOXEL_SIZE_M;
            SharedShape::cuboid(h.x, h.y, h.z)
        })
    };
    let radius_m = boxes
        .iter()
        .map(|b| (b.center_m.abs() + b.half_extents_m).length())
        .fold(0.0f32, f32::max);
    Built {
        boxes,
        total,
        shape,
        radius_m,
        pivot_cells,
    }
}

struct TerrainEntry {
    handle: Option<ColliderHandle>,
    signature: u64,
    last_used: u64,
    boxes: usize,
}

/// Rigid bodies made of voxels and the terrain they collide with. All rapier types stay inside
/// this struct. Single-threaded and deterministic: the same calls in the same order give
/// bit-identical results.
pub struct PhysicsWorld {
    rapier: Rapier,
    /// World position (metres) that maps to the rapier origin. Positions are kept relative to
    /// it so f32 precision stays high far from the world origin.
    anchor_m: DVec3,
    bodies: BTreeMap<BodyId, Body>,
    next_id: u32,
    terrain: BTreeMap<ChunkPos, TerrainEntry>,
    impacts: Vec<Impact>,
    stats: PhysicsStats,
    /// The world's hard edge (min, max in metres), if set.
    world_bounds_m: Option<(DVec3, DVec3)>,
    bounds_colliders: Vec<ColliderHandle>,
    /// The capsule the player asks for.
    player_goal: Option<PlayerCapsule>,
    /// The capsule in rapier.
    player: Option<PlayerBody>,
    player_hits: Vec<PlayerHit>,
    /// Mechanical energy a body gained in the last substep without touching the capsule, in
    /// joules. When continuous collision detection stops a fast body at the time of impact, the
    /// substep moves it less than its velocity says, so it gains more kinetic energy than it
    /// loses potential energy; the next substep's contact takes that surplus away again and
    /// would count it as absorbed. The surplus is netted against that loss (a 3 m drop of a
    /// 583 kg block reported 4.4 % too much without it, 0.9 % too little with it).
    capsule_credit_j: BTreeMap<BodyId, f64>,
}

/// The kinematic capsule in rapier.
struct PlayerBody {
    handle: RigidBodyHandle,
    radius_m: f32,
    height_m: f32,
    /// Where the feet were put at the end of the last step, in world metres.
    feet_m: DVec3,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

fn to_r(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}

fn from_r(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn quat_from_r(q: rapier3d::math::Rotation) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}

impl PhysicsWorld {
    /// An empty world with gravity [`GRAVITY_M_S2`] downwards (-y).
    pub fn new() -> Self {
        let mut rapier = Rapier::new();
        rapier.gravity = Vector::new(0.0, -GRAVITY_M_S2, 0.0);
        Self {
            rapier,
            anchor_m: DVec3::ZERO,
            bodies: BTreeMap::new(),
            next_id: 0,
            terrain: BTreeMap::new(),
            impacts: Vec::new(),
            stats: PhysicsStats::default(),
            world_bounds_m: None,
            bounds_colliders: Vec::new(),
            player_goal: None,
            player: None,
            player_hits: Vec::new(),
            capsule_credit_j: BTreeMap::new(),
        }
    }

    /// Sets (or, with `None`, removes) the player's capsule. The capsule enters rapier at the
    /// next [`PhysicsWorld::step`], which moves it from where it was to the pose given here
    /// over the step, so bodies in its way are pushed along (M6 task A2).
    pub fn set_player_capsule(&mut self, capsule: Option<PlayerCapsule>) {
        self.player_goal = capsule;
        let stale = match (&self.player, &capsule) {
            (Some(p), Some(c)) => p.radius_m != c.radius_m || p.height_m != c.height_m,
            (Some(_), None) => true,
            _ => false,
        };
        if stale {
            self.remove_player_body();
        }
    }

    fn remove_player_body(&mut self) {
        if let Some(p) = self.player.take() {
            self.rapier.remove_body(p.handle);
        }
    }

    /// The hits of bodies on the player's capsule recorded since the last call (ascending by
    /// body id, at most one per body and tick).
    pub fn take_player_hits(&mut self) -> Vec<PlayerHit> {
        std::mem::take(&mut self.player_hits)
    }

    /// Moves the capsule towards its goal over one step, creating it where the goal is the first
    /// time. Returns the poses (feet, world) for each of `sub` substeps, or nothing without one.
    fn aim_capsule(&mut self, dt_s: f64, sub: u32) -> Vec<DVec3> {
        let Some(goal) = self.player_goal else {
            return Vec::new();
        };
        let centre_up = DVec3::new(0.0, f64::from(goal.height_m) * 0.5, 0.0);
        let pose_at = |anchor: DVec3, feet: DVec3| {
            let rel = (feet + centre_up - anchor).as_vec3();
            Pose::from_translation(to_r(rel))
        };
        if self.player.is_none() {
            let half_cyl = ((goal.height_m - 2.0 * goal.radius_m) * 0.5).max(0.0);
            let handle = self.rapier.bodies.insert(
                RigidBodyBuilder::kinematic_position_based()
                    .pose(pose_at(self.anchor_m, goal.feet_m))
                    .build(),
            );
            self.rapier.colliders.insert_with_parent(
                ColliderBuilder::capsule_y(half_cyl, goal.radius_m)
                    .friction(FRICTION_COEFFICIENT)
                    .restitution(RESTITUTION_COEFFICIENT)
                    .user_data(PLAYER_MARK),
                handle,
                &mut self.rapier.bodies,
            );
            self.player = Some(PlayerBody {
                handle,
                radius_m: goal.radius_m,
                height_m: goal.height_m,
                feet_m: goal.feet_m,
            });
        }
        let anchor = self.anchor_m;
        let Some(p) = self.player.as_mut() else {
            return Vec::new();
        };
        let mut d = goal.feet_m - p.feet_m;
        let teleport = d.length() > CAPSULE_TELEPORT_M;
        if !teleport {
            // Hand on at most `max_speed` sideways and upwards; falling is not capped.
            let max = f64::from(goal.max_speed_m_s) * dt_s;
            let horizontal = (d.x * d.x + d.z * d.z).sqrt();
            if horizontal > max {
                d.x *= max / horizontal;
                d.z *= max / horizontal;
            }
            d.y = d.y.min(max);
        }
        let start = p.feet_m;
        let end = if teleport { goal.feet_m } else { start + d };
        p.feet_m = end;
        let handle = p.handle;
        if teleport && let Some(r) = self.rapier.bodies.get_mut(handle) {
            r.set_position(pose_at(anchor, end), true);
        }
        (1..=sub)
            .map(|i| start.lerp(end, f64::from(i) / f64::from(sub)))
            .collect()
    }

    /// Sets the world's hard edge in metres: bodies are kept inside by a floor at `min.y` and
    /// walls on the four sides (open at the top). Idempotent.
    pub fn set_world_bounds(&mut self, min_m: DVec3, max_m: DVec3) {
        if self.world_bounds_m != Some((min_m, max_m)) {
            self.world_bounds_m = Some((min_m, max_m));
            self.rebuild_bounds_colliders();
        }
    }

    fn rebuild_bounds_colliders(&mut self) {
        for h in std::mem::take(&mut self.bounds_colliders) {
            self.rapier.remove_collider(h);
        }
        let Some((lo, hi)) = self.world_bounds_m else {
            return;
        };
        const T: f64 = 20.0; // wall half thickness in metres
        const H: f64 = 1000.0; // wall height above the floor in metres
        let c = (lo + hi) * 0.5;
        let e = (hi - lo) * 0.5;
        // (centre, half extents) of the floor and the four walls.
        let slabs = [
            (
                DVec3::new(c.x, lo.y - T, c.z),
                DVec3::new(e.x + 2.0 * T, T, e.z + 2.0 * T),
            ),
            (
                DVec3::new(lo.x - T, lo.y + H, c.z),
                DVec3::new(T, H, e.z + 2.0 * T),
            ),
            (
                DVec3::new(hi.x + T, lo.y + H, c.z),
                DVec3::new(T, H, e.z + 2.0 * T),
            ),
            (
                DVec3::new(c.x, lo.y + H, lo.z - T),
                DVec3::new(e.x + 2.0 * T, H, T),
            ),
            (
                DVec3::new(c.x, lo.y + H, hi.z + T),
                DVec3::new(e.x + 2.0 * T, H, T),
            ),
        ];
        for (centre, half) in slabs {
            let rel = (centre - self.anchor_m).as_vec3();
            let h = half.as_vec3();
            let handle = self.rapier.insert_collider(
                ColliderBuilder::cuboid(h.x, h.y, h.z)
                    .translation(to_r(rel))
                    .friction(FRICTION_COEFFICIENT)
                    .restitution(RESTITUTION_COEFFICIENT),
                None,
            );
            self.bounds_colliders.push(handle);
        }
    }

    /// Counters (see [`PhysicsStats`]).
    pub fn stats(&self) -> PhysicsStats {
        let mut s = self.stats;
        s.bodies = self.bodies.len();
        s.sleeping = self
            .bodies
            .values()
            .filter(|b| {
                self.rapier
                    .bodies
                    .get(b.handle)
                    .is_some_and(|r| r.is_sleeping())
            })
            .count();
        s.terrain_chunks = self.terrain.values().filter(|t| t.handle.is_some()).count();
        s.terrain_boxes = self.terrain.values().map(|t| t.boxes).sum();
        s.colliders = self.rapier.colliders.len();
        s
    }

    /// Ids of all bodies, ascending.
    pub fn body_ids(&self) -> Vec<BodyId> {
        self.bodies.keys().copied().collect()
    }

    /// Number of bodies.
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Creates a body from a cluster of voxels (world positions, any order) with the given
    /// initial velocities. Mass, centre of mass and inertia come from the voxel densities
    /// (exact greedy boxes, one density per box), the collider is the compound of those boxes
    /// or, beyond [`MAX_COLLIDER_BOXES`], their convex hull.
    ///
    /// # Errors
    /// Fails for an empty or too large cluster and for unknown materials.
    pub fn add_body(
        &mut self,
        voxels: &[(VoxelPos, Voxel)],
        linvel_m_s: Vec3,
        angvel_rad_s: Vec3,
        registry: &MaterialRegistry,
    ) -> Result<BodyId, PhysicsError> {
        if voxels.is_empty() {
            return Err(PhysicsError::EmptyBody);
        }
        let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
        for (p, _) in voxels {
            lo = lo.min(p.0);
            hi = hi.max(p.0 + IVec3::ONE);
        }
        let dims = hi - lo;
        if voxels.len() > MAX_BODY_VOXELS || dims.max_element() > MAX_BODY_EXTENT_VOXELS {
            return Err(PhysicsError::TooLarge {
                voxels: voxels.len(),
                dims: dims.to_array(),
            });
        }
        let mut local: Vec<BodyVoxel> = voxels
            .iter()
            .map(|(p, v)| BodyVoxel {
                cell: p.0 - lo,
                voxel: *v,
            })
            .collect();
        local.sort_by_key(|b| (b.cell.y, b.cell.z, b.cell.x));
        for b in &local {
            if registry.get(b.voxel.material()).is_none() {
                return Err(PhysicsError::UnknownMaterial(b.voxel.material().0));
            }
        }

        let built = build_shape(&local, dims, registry);
        if self.bodies.is_empty() && self.terrain.is_empty() {
            let c = (lo.as_dvec3() + dims.as_dvec3() * 0.5) * f64::from(VOXEL_SIZE_M);
            self.anchor_m = (c / ANCHOR_GRID_M).floor() * ANCHOR_GRID_M;
            // The capsule is positioned relative to the anchor: it is recreated at the next step.
            self.remove_player_body();
            self.rebuild_bounds_colliders();
        }
        let translation_m =
            (lo.as_dvec3() + built.pivot_cells.as_dvec3()) * f64::from(VOXEL_SIZE_M);
        let pose = BodyPose {
            translation_m,
            rotation: Quat::IDENTITY,
        };
        let com_velocity = linvel_m_s;
        let id = BodyId(self.next_id);
        self.next_id += 1;
        self.insert_built(NewBody {
            id,
            built,
            local,
            dims,
            origin_cell: lo,
            pose,
            prev_pose: pose,
            linvel_m_s: com_velocity,
            angvel_rad_s,
            age_s: 0.0,
        });
        Ok(id)
    }

    fn insert_built(&mut self, nb: NewBody) {
        let NewBody {
            id,
            built,
            local,
            dims,
            origin_cell,
            pose,
            prev_pose,
            linvel_m_s,
            angvel_rad_s,
            age_s,
        } = nb;
        let rel = (pose.translation_m - self.anchor_m).as_vec3();
        let q = pose.rotation;
        let mut rb = RigidBodyBuilder::dynamic()
            .pose(Pose::from_parts(
                to_r(rel),
                rapier3d::math::Rotation::from_xyzw(q.x, q.y, q.z, q.w),
            ))
            .linvel(to_r(linvel_m_s))
            .angvel(to_r(angvel_rad_s))
            .additional_mass_properties(built.total)
            .angular_damping(ANGULAR_DAMPING_PER_S)
            .ccd_enabled(true)
            .can_sleep(true)
            .build();
        rb.activation_mut().time_until_sleep = SLEEP_AFTER_S;
        rb.activation_mut().normalized_linear_threshold = SLEEP_SPEED_M_S;
        let handle = self.rapier.bodies.insert(rb);
        let collider = self.rapier.colliders.insert_with_parent(
            ColliderBuilder::new(built.shape)
                .density(0.0)
                .friction(FRICTION_COEFFICIENT)
                .restitution(RESTITUTION_COEFFICIENT),
            handle,
            &mut self.rapier.bodies,
        );
        let grid = Arc::new(BodyGrid::new(dims, built.pivot_cells, &local));
        let signature = voxel_signature(&local);
        self.bodies.insert(
            id,
            Body {
                handle,
                collider,
                origin_cell,
                pivot_cells: built.pivot_cells,
                voxels: local.into(),
                signature,
                boxes: built.boxes,
                grid,
                com_local_m: from_r(built.total.local_com),
                mass_kg: built.total.mass(),
                radius_m: built.radius_m,
                prev_pose,
                age_s,
            },
        );
    }

    fn pose_of(&self, body: &Body) -> BodyPose {
        match self.rapier.bodies.get(body.handle) {
            Some(r) => {
                let p = r.position();
                BodyPose {
                    translation_m: self.anchor_m + from_r(p.translation).as_dvec3(),
                    rotation: quat_from_r(p.rotation),
                }
            }
            None => body.prev_pose,
        }
    }

    fn state_of(&self, id: BodyId, body: &Body) -> BodyState {
        let (linvel, angvel, sleeping, enabled) = match self.rapier.bodies.get(body.handle) {
            Some(r) => (
                from_r(r.linvel()),
                from_r(r.angvel()),
                r.is_sleeping(),
                r.is_enabled(),
            ),
            None => (Vec3::ZERO, Vec3::ZERO, true, false),
        };
        BodyState {
            id,
            pose: self.pose_of(body),
            prev_pose: body.prev_pose,
            linvel_m_s: linvel,
            angvel_rad_s: angvel,
            sleeping,
            enabled,
            mass_kg: body.mass_kg,
            voxel_count: body.voxels.len(),
            radius_m: body.radius_m,
            age_s: body.age_s,
            voxel_signature: body.signature,
        }
    }

    /// The state of one body.
    pub fn state(&self, id: BodyId) -> Option<BodyState> {
        self.bodies.get(&id).map(|b| self.state_of(id, b))
    }

    /// The states of all bodies, ascending by id.
    pub fn states(&self) -> Vec<BodyState> {
        self.bodies
            .iter()
            .map(|(&id, b)| self.state_of(id, b))
            .collect()
    }

    /// The body's boxes in body-local metres (shared, built once per body).
    pub fn local_boxes(&self, id: BodyId) -> Option<Arc<[LocalBox]>> {
        self.bodies.get(&id).map(|b| Arc::clone(&b.boxes))
    }

    /// The voxels of a body (body-local cells with exact values).
    pub fn body_voxels(&self, id: BodyId) -> Option<&[BodyVoxel]> {
        self.bodies.get(&id).map(|b| &*b.voxels)
    }

    /// The voxels of a body, shared (cheap to hand to other threads; replaced, never mutated,
    /// when the body is edited).
    pub fn shared_voxels(&self, id: BodyId) -> Option<Arc<[BodyVoxel]>> {
        self.bodies.get(&id).map(|b| Arc::clone(&b.voxels))
    }

    /// Enables or disables a body. A disabled body is frozen and ignored by the simulation
    /// (used while the terrain under it is not loaded).
    pub fn set_body_enabled(&mut self, id: BodyId, enabled: bool) {
        if let Some(b) = self.bodies.get(&id)
            && let Some(r) = self.rapier.bodies.get_mut(b.handle)
            && r.is_enabled() != enabled
        {
            r.set_enabled(enabled);
        }
    }

    /// Overrides the velocities of a body (and wakes it).
    pub fn set_velocity(&mut self, id: BodyId, linvel_m_s: Vec3, angvel_rad_s: Vec3) {
        if let Some(b) = self.bodies.get(&id)
            && let Some(r) = self.rapier.bodies.get_mut(b.handle)
        {
            r.set_linvel(to_r(linvel_m_s), true);
            r.set_angvel(to_r(angvel_rad_s), true);
        }
    }

    /// The chunks a body may touch during the next `lookahead_s` seconds: its bounding sphere,
    /// grown by the distance it can travel and `margin_m`. Ascending order.
    pub fn footprint_chunks(&self, id: BodyId, lookahead_s: f32, margin_m: f32) -> Vec<ChunkPos> {
        let Some(s) = self.state(id) else {
            return Vec::new();
        };
        let r = f64::from(s.radius_m + margin_m + s.linvel_m_s.length() * lookahead_s);
        let lo = (s.pose.translation_m - DVec3::splat(r)) / f64::from(VOXEL_SIZE_M);
        let hi = (s.pose.translation_m + DVec3::splat(r)) / f64::from(VOXEL_SIZE_M);
        let lo = VoxelPos(lo.floor().as_ivec3()).chunk();
        let hi = VoxelPos(hi.floor().as_ivec3()).chunk();
        let mut v = Vec::new();
        for z in lo.0.z..=hi.0.z {
            for y in lo.0.y..=hi.0.y {
                for x in lo.0.x..=hi.0.x {
                    v.push(ChunkPos::new(x, y, z));
                }
            }
        }
        v.sort_unstable();
        v
    }

    /// Makes sure the chunks in `wanted` (ascending, unique) have an up-to-date terrain
    /// collider and drops colliders unused for [`TERRAIN_KEEP_TICKS`]. A chunk collider is
    /// rebuilt when the chunk's content signature changed (edits invalidate it). `is_solid`
    /// decides which voxels collide. Unloaded chunks get no collider.
    ///
    /// At most `max_builds` colliders of chunks that contain solids are built per call (empty
    /// and unloaded chunks are free). The chunks that were not built because of the budget and
    /// have no (even outdated) collider yet are returned: bodies near them must not be stepped
    /// this tick, or they could fall through terrain that has no collider.
    pub fn sync_terrain(
        &mut self,
        world: &VoxelWorld,
        is_solid: &dyn Fn(Voxel) -> bool,
        wanted: &[ChunkPos],
        tick: u64,
        max_builds: usize,
    ) -> Vec<ChunkPos> {
        let t0 = Instant::now();
        let mut rebuilt = 0;
        let mut deferred = Vec::new();
        for &chunk in wanted {
            let Some(sig) = chunk_signature(world, chunk) else {
                continue;
            };
            if let Some(e) = self.terrain.get_mut(&chunk)
                && e.signature == sig
            {
                e.last_used = tick;
                continue;
            }
            let cheap = world
                .slot(chunk)
                .and_then(|s| s.uniform_value())
                .is_some_and(|v| !is_solid(v));
            if !cheap && rebuilt >= max_builds {
                if let Some(e) = self.terrain.get_mut(&chunk) {
                    e.last_used = tick;
                } else {
                    deferred.push(chunk);
                }
                continue;
            }
            if let Some(old) = self.terrain.remove(&chunk)
                && let Some(h) = old.handle
            {
                self.rapier.remove_collider(h);
            }
            let boxes = chunk_boxes(world, chunk, is_solid);
            let handle = if boxes.is_empty() {
                None
            } else {
                let origin_m = chunk.origin().0.as_dvec3() * f64::from(VOXEL_SIZE_M);
                let rel = (origin_m - self.anchor_m).as_vec3();
                let shapes: Vec<(Pose, SharedShape)> = boxes
                    .iter()
                    .map(|b| {
                        let half = (b.max - b.min).as_vec3() * 0.5 * VOXEL_SIZE_M;
                        let center = (b.min + b.max).as_vec3() * 0.5 * VOXEL_SIZE_M;
                        (
                            Pose::from_translation(to_r(center)),
                            SharedShape::cuboid(half.x, half.y, half.z),
                        )
                    })
                    .collect();
                Some(
                    self.rapier.insert_collider(
                        ColliderBuilder::new(SharedShape::compound(shapes))
                            .translation(to_r(rel))
                            .friction(FRICTION_COEFFICIENT)
                            .restitution(RESTITUTION_COEFFICIENT)
                            .user_data(TERRAIN_MARK),
                        None,
                    ),
                )
            };
            if !cheap {
                rebuilt += 1;
            }
            self.terrain.insert(
                chunk,
                TerrainEntry {
                    handle,
                    signature: sig,
                    last_used: tick,
                    boxes: boxes.len(),
                },
            );
        }
        let stale: Vec<ChunkPos> = self
            .terrain
            .iter()
            .filter(|(_, e)| e.last_used + TERRAIN_KEEP_TICKS < tick)
            .map(|(&c, _)| c)
            .collect();
        for c in stale {
            if let Some(e) = self.terrain.remove(&c)
                && let Some(h) = e.handle
            {
                self.rapier.remove_collider(h);
            }
        }
        self.stats.terrain_rebuilt = rebuilt;
        self.stats.last_sync_ms = t0.elapsed().as_secs_f64() * 1e3;
        deferred
    }

    /// Advances the world by `dt_s` seconds ([`SUBSTEPS_PER_TICK`] rapier steps) and records
    /// impacts (see [`PhysicsWorld::take_impacts`]) and hits on the player's capsule (see
    /// [`PhysicsWorld::take_player_hits`]).
    pub fn step(&mut self, dt_s: f64) {
        let t0 = Instant::now();
        let sub = SUBSTEPS_PER_TICK;
        let h = (dt_s / f64::from(sub)) as f32;
        self.rapier.integration_parameters.dt = h;
        let ids: Vec<BodyId> = self.bodies.keys().copied().collect();
        for id in &ids {
            let pose = self.bodies.get(id).map(|b| self.pose_of(b));
            if let (Some(pose), Some(b)) = (pose, self.bodies.get_mut(id)) {
                b.prev_pose = pose;
                b.age_s += dt_s as f32;
            }
        }
        let capsule_path = self.aim_capsule(dt_s, sub);
        let mut worst: BTreeMap<BodyId, (f32, DVec3)> = BTreeMap::new();
        let mut absorbed: BTreeMap<BodyId, (f64, DVec3)> = BTreeMap::new();
        for step in 0..sub as usize {
            if let (Some(p), Some(feet)) = (&self.player, capsule_path.get(step))
                && let Some(r) = self.rapier.bodies.get_mut(p.handle)
            {
                let rel = (*feet + DVec3::new(0.0, f64::from(p.height_m) * 0.5, 0.0)
                    - self.anchor_m)
                    .as_vec3();
                r.set_next_kinematic_position(Pose::from_translation(to_r(rel)));
            }
            // Only bodies near the capsule are checked for hits on it.
            let capsule_reach = self.player.as_ref().map(|p| {
                let h = f64::from(p.height_m);
                (p.feet_m + DVec3::new(0.0, 0.5 * h, 0.0), h + 1.0)
            });
            let mut next_credit: BTreeMap<BodyId, f64> = BTreeMap::new();
            let before: Vec<(BodyId, f32, Option<f64>)> = ids
                .iter()
                .filter_map(|id| {
                    let b = self.bodies.get(id)?;
                    let r = self.rapier.bodies.get(b.handle)?;
                    (r.is_enabled() && !r.is_sleeping()).then(|| {
                        let near = capsule_reach.is_some_and(|(c, reach)| {
                            let p = self.anchor_m + from_r(r.position().translation).as_dvec3();
                            (p - c).length() <= f64::from(b.radius_m) + reach
                        });
                        (
                            *id,
                            0.5 * b.mass_kg * r.linvel().length_squared(),
                            near.then(|| self.mechanical_energy_j(b)),
                        )
                    })
                })
                .collect();
            self.rapier.step();
            for (id, e0, m0) in before {
                let Some(b) = self.bodies.get(&id) else {
                    continue;
                };
                let Some(r) = self.rapier.bodies.get(b.handle) else {
                    continue;
                };
                let e1 = 0.5 * b.mass_kg * r.linvel().length_squared();
                let lost = e0 - e1;
                if lost > 0.0
                    && let Some(point) = self.contact_point(b, TERRAIN_MARK)
                {
                    let entry = worst.entry(id).or_insert((0.0, point));
                    if lost > entry.0 {
                        *entry = (lost, point);
                    }
                }
                if let Some(m0) = m0 {
                    let dissipated = m0 - self.mechanical_energy_j(b);
                    match self.contact_point(b, PLAYER_MARK) {
                        Some(point) => {
                            // The gain of the substep before (see `capsule_credit_j`) is
                            // netted against the loss of this one.
                            let credit = self.capsule_credit_j.get(&id).copied().unwrap_or(0.0);
                            let net = dissipated - credit;
                            if net > 0.0 {
                                let entry = absorbed.entry(id).or_insert((0.0, point));
                                entry.0 += net;
                                entry.1 = point;
                            }
                        }
                        None if dissipated < 0.0 => {
                            next_credit.insert(id, -dissipated);
                        }
                        None => {}
                    }
                }
            }
            self.capsule_credit_j = next_credit;
        }
        for (body, (energy_j, point_m)) in worst {
            self.impacts.push(Impact {
                body,
                point_m,
                energy_j,
            });
        }
        for (body, (energy_j, point_m)) in absorbed {
            if let Some(b) = self.bodies.get(&body) {
                self.player_hits.push(PlayerHit {
                    body,
                    point_m,
                    energy_j: energy_j as f32,
                    mass_kg: b.mass_kg,
                });
            }
        }
        // Nobody drains the hits of a world without a player.
        if self.player_goal.is_none() {
            self.player_hits.clear();
        }
        self.stats.last_step_ms = t0.elapsed().as_secs_f64() * 1e3;
    }

    /// Kinetic plus potential energy of the body's centre of mass in joules (rotation is not
    /// counted: a body that tumbles after a hit keeps that part, so the loss is an upper bound
    /// only by the spin it gained).
    fn mechanical_energy_j(&self, body: &Body) -> f64 {
        let Some(r) = self.rapier.bodies.get(body.handle) else {
            return 0.0;
        };
        let m = f64::from(body.mass_kg);
        let v2 = f64::from(r.linvel().length_squared());
        let y = self.anchor_m.y + f64::from(r.center_of_mass().y);
        0.5 * m * v2 + m * f64::from(GRAVITY_M_S2) * y
    }

    /// World position of the deepest contact between `body` and any collider marked `mark`
    /// (terrain or the player's capsule).
    fn contact_point(&self, body: &Body, mark: u128) -> Option<DVec3> {
        let mut best: Option<(f32, Vector)> = None;
        for pair in self.rapier.narrow_phase.contact_pairs_with(body.collider) {
            let other = if pair.collider1 == body.collider {
                pair.collider2
            } else {
                pair.collider1
            };
            if self.rapier.colliders.get(other)?.user_data != mark {
                continue;
            }
            if mark == PLAYER_MARK && !pair.has_any_active_contact() {
                continue;
            }
            let Some((_, contact)) = pair.find_deepest_contact() else {
                continue;
            };
            let local = if pair.collider1 == body.collider {
                contact.local_p1
            } else {
                contact.local_p2
            };
            let world = self
                .rapier
                .colliders
                .get(body.collider)?
                .position()
                .transform_point(local);
            if best.is_none_or(|(d, _)| contact.dist < d) {
                best = Some((contact.dist, world));
            }
        }
        best.map(|(_, p)| self.anchor_m + from_r(p).as_dvec3())
    }

    /// The impacts recorded since the last call (ascending by body id).
    pub fn take_impacts(&mut self) -> Vec<Impact> {
        std::mem::take(&mut self.impacts)
    }

    /// Where the voxels of `id` would land if it were written back now: rotated by the body's
    /// pose, rounded to the grid, with taken cells resolved by [`place_voxels`]. `is_free`
    /// says whether a cell may receive a voxel (empty and loaded). `None` when the body does
    /// not exist or no placement was possible.
    pub fn plan_revoxelise(
        &self,
        id: BodyId,
        is_free: &mut dyn FnMut(VoxelPos) -> bool,
    ) -> Option<Placement> {
        let body = self.bodies.get(&id)?;
        let pose = self.pose_of(body);
        let voxels: Vec<Voxel> = body.voxels.iter().map(|b| b.voxel).collect();
        let centers: Vec<DVec3> = body
            .voxels
            .iter()
            .map(|b| {
                ((b.cell.as_vec3() + Vec3::splat(0.5) - body.pivot_cells) * VOXEL_SIZE_M).as_dvec3()
            })
            .collect();
        let rot = DQuat::from_xyzw(
            f64::from(pose.rotation.x),
            f64::from(pose.rotation.y),
            f64::from(pose.rotation.z),
            f64::from(pose.rotation.w),
        )
        .normalize();
        place_voxels(&voxels, &centers, pose.translation_m, rot, is_free)
    }

    /// The occupancy grid of a body (shareable, for picking from other threads).
    pub fn grid(&self, id: BodyId) -> Option<Arc<BodyGrid>> {
        self.bodies.get(&id).map(|b| Arc::clone(&b.grid))
    }

    /// Casts a world ray against all bodies in their current poses and returns the nearest hit
    /// within `max_m` (`dir` need not be normalised; ties go to the lower id).
    pub fn raycast_bodies(&self, origin_m: DVec3, dir: Vec3, max_m: f32) -> Option<BodyPick> {
        let mut best: Option<BodyPick> = None;
        for (&id, b) in &self.bodies {
            let pose = self.pose_of(b);
            if let Some(hit) = b.grid.raycast(&pose, origin_m, dir, max_m)
                && best.is_none_or(|p| hit.distance_m < p.hit.distance_m)
            {
                best = Some(BodyPick { body: id, hit });
            }
        }
        best
    }

    /// Removes the voxels of body `id` whose centres lie within `radius_m` of the body-local
    /// point `local_centre_m` (metres, origin at the pivot), then rebuilds mass, inertia and
    /// collider. The remaining voxels are split into 6-connected components, each becoming its
    /// own body with the parent's orientation, the parent's angular velocity and the linear
    /// velocity of the rigid motion at its own centre of mass. A body that stays in one piece
    /// keeps its id; otherwise the id is retired and the pieces get fresh ascending ids.
    /// Bodies are woken. Components of any size stay bodies: bodies only hold rigid voxels, so
    /// there is no granular material to turn into grains.
    ///
    /// Returns `None` if the body does not exist.
    pub fn dig_sphere(
        &mut self,
        id: BodyId,
        local_centre_m: Vec3,
        radius_m: f32,
        registry: &MaterialRegistry,
    ) -> Option<BodyDig> {
        let body = self.bodies.get(&id)?;
        let c = local_centre_m / VOXEL_SIZE_M + body.pivot_cells;
        let r2 = (radius_m / VOXEL_SIZE_M).powi(2);
        let mut removed = Vec::new();
        let mut kept: Vec<BodyVoxel> = Vec::with_capacity(body.voxels.len());
        for v in body.voxels.iter() {
            let d = v.cell.as_vec3() + Vec3::splat(0.5) - c;
            if d.length_squared() <= r2 {
                removed.push(v.voxel);
            } else {
                kept.push(*v);
            }
        }
        if removed.is_empty() {
            return Some(BodyDig {
                removed,
                pieces: vec![BodyPiece {
                    id,
                    shift_m: Vec3::ZERO,
                    voxel_count: kept.len(),
                }],
            });
        }

        // 6-connected components of the kept voxels (kept is sorted by (y, z, x)).
        let index: rustc_hash::FxHashMap<IVec3, usize> =
            kept.iter().enumerate().map(|(i, v)| (v.cell, i)).collect();
        let mut comp: Vec<u32> = vec![u32::MAX; kept.len()];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for start in 0..kept.len() {
            if comp[start] != u32::MAX {
                continue;
            }
            let cid = comps.len() as u32;
            let mut members = vec![start];
            comp[start] = cid;
            let mut head = 0;
            while head < members.len() {
                let cell = kept[members[head]].cell;
                head += 1;
                for d in [
                    IVec3::X,
                    IVec3::NEG_X,
                    IVec3::Y,
                    IVec3::NEG_Y,
                    IVec3::Z,
                    IVec3::NEG_Z,
                ] {
                    if let Some(&j) = index.get(&(cell + d))
                        && comp[j] == u32::MAX
                    {
                        comp[j] = cid;
                        members.push(j);
                    }
                }
            }
            comps.push(members);
        }

        let state = self.state(id)?;
        let (parent_origin, parent_pivot, parent_com) = {
            let b = self.bodies.get(&id)?;
            (b.origin_cell, b.pivot_cells, b.com_local_m)
        };
        let parent_prev = state.prev_pose;
        let rot = state.pose.rotation;
        let (lin, ang) = (state.linvel_m_s, state.angvel_rad_s);
        let age_s = state.age_s;
        let parent_translation = state.pose.translation_m;
        if let Some(old) = self.bodies.remove(&id) {
            self.rapier.remove_body(old.handle);
        }
        let single = comps.len() == 1;
        let mut pieces = Vec::with_capacity(comps.len());
        for members in comps {
            let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
            for &i in &members {
                lo = lo.min(kept[i].cell);
                hi = hi.max(kept[i].cell + IVec3::ONE);
            }
            let dims = hi - lo;
            let mut local: Vec<BodyVoxel> = members
                .iter()
                .map(|&i| BodyVoxel {
                    cell: kept[i].cell - lo,
                    voxel: kept[i].voxel,
                })
                .collect();
            local.sort_by_key(|b| (b.cell.y, b.cell.z, b.cell.x));
            let built = build_shape(&local, dims, registry);
            let shift_m = (lo.as_vec3() + built.pivot_cells - parent_pivot) * VOXEL_SIZE_M;
            let com_c = from_r(built.total.local_com);
            // Rigid-body velocity at the piece's centre of mass.
            let arm_world = rot * (shift_m + com_c - parent_com);
            let linvel = lin + ang.cross(arm_world);
            let new_id = if single {
                id
            } else {
                let n = BodyId(self.next_id);
                self.next_id += 1;
                n
            };
            let pose = BodyPose {
                translation_m: parent_translation + (rot * shift_m).as_dvec3(),
                rotation: rot,
            };
            let prev_pose = BodyPose {
                translation_m: parent_prev.translation_m
                    + (parent_prev.rotation * shift_m).as_dvec3(),
                rotation: parent_prev.rotation,
            };
            let voxel_count = local.len();
            self.insert_built(NewBody {
                id: new_id,
                built,
                local,
                dims,
                origin_cell: parent_origin + lo,
                pose,
                prev_pose,
                linvel_m_s: linvel,
                angvel_rad_s: ang,
                age_s,
            });
            pieces.push(BodyPiece {
                id: new_id,
                shift_m,
                voxel_count,
            });
        }
        Some(BodyDig { removed, pieces })
    }

    /// Removes a body and its collider, returning its voxels as world cells at the body's
    /// original (detach-time) position, for callers that must put them back unchanged.
    pub fn remove_body(&mut self, id: BodyId) -> Option<Vec<(VoxelPos, Voxel)>> {
        let body = self.bodies.remove(&id)?;
        self.rapier.remove_body(body.handle);
        Some(
            body.voxels
                .iter()
                .map(|b| (VoxelPos(body.origin_cell + b.cell), b.voxel))
                .collect(),
        )
    }

    /// A hash of all body states (poses, velocities, sleep flags, voxel content), for
    /// determinism tests.
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |x: u64| {
            h = (h.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
        };
        if let Some(p) = &self.player {
            mix(p.feet_m.x.to_bits());
            mix(p.feet_m.y.to_bits());
            mix(p.feet_m.z.to_bits());
        }
        for (id, b) in &self.bodies {
            mix(u64::from(id.0));
            let s = self.state_of(*id, b);
            mix(s.pose.translation_m.x.to_bits());
            mix(s.pose.translation_m.y.to_bits());
            mix(s.pose.translation_m.z.to_bits());
            for f in s.pose.rotation.to_array() {
                mix(u64::from(f.to_bits()));
            }
            for f in s.linvel_m_s.to_array() {
                mix(u64::from(f.to_bits()));
            }
            for f in s.angvel_rad_s.to_array() {
                mix(u64::from(f.to_bits()));
            }
            mix(u64::from(s.sleeping));
            mix(b.voxels.len() as u64);
            for v in b.voxels.iter() {
                mix((v.cell.x as u32 as u64)
                    | ((v.cell.y as u32 as u64) << 16)
                    | ((v.cell.z as u32 as u64) << 32));
                mix(u64::from(v.voxel.raw()));
            }
        }
        h
    }
}
