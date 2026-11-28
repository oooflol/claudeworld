//! Read-only handle for the application: bodies to draw and counters.

use cw_core::glam::{DVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_physics::{BodyGrid, BodyId, BodyObstacle, BodyPose, LocalBox, PlayerCapsule, PlayerHit};
use std::sync::{Arc, Mutex};

/// One axis-aligned (in body space) box of a debris body, in world space, ready to draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyBox {
    /// Box centre in world metres.
    pub center_m: DVec3,
    /// Half extents along the box axes in metres.
    pub half_extents_m: Vec3,
    /// Orientation.
    pub rotation: Quat,
    /// Material of the box.
    pub material: MaterialId,
    /// Stable identifier of the box (body id and box index), for per-box colour variation.
    pub id: u32,
    /// World linear velocity in m/s.
    pub linear_velocity_m_s: Vec3,
    /// World angular velocity (axis times rad/s).
    pub angular_velocity_rad_s: Vec3,
}

/// Where a pick ray hit a moving body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyPick {
    /// The body (`BodyId.0`), to put into [`cw_sim::SimEvent::DigBody`].
    pub body: u32,
    /// Distance from the ray origin in metres.
    pub distance_m: f32,
    /// Entry point in body-local metres.
    pub local_point_m: Vec3,
    /// Ray direction in body-local space (unit).
    pub local_dir: Vec3,
}

/// Size of a body, for scripted edits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyInfo {
    /// The body id.
    pub body: u32,
    /// Voxels in the body.
    pub voxel_count: usize,
    /// Bounding box size in body-local metres.
    pub dims_m: Vec3,
}

/// Counters of the structural subsystem for the debug overlay and benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StructuralStats {
    /// Bodies alive.
    pub bodies: usize,
    /// Of those, asleep in rapier (about to be re-voxelised).
    pub sleeping: usize,
    /// Terrain chunks with a collider.
    pub collider_chunks: usize,
    /// Boxes in all terrain colliders.
    pub collider_boxes: usize,
    /// Voxels currently held by bodies.
    pub in_flight_voxels: u64,
    /// Voxels cut out of the world since the start.
    pub detached_voxels_total: u64,
    /// Voxels written back into the world since the start.
    pub revoxelised_voxels_total: u64,
    /// Clusters detached by the connectivity analysis.
    pub disconnected_clusters: u64,
    /// Overhangs detached by the load model.
    pub overload_clusters: u64,
    /// Hard impacts (energy above the crushing threshold of the terrain).
    pub hard_impacts: u64,
    /// Span of the most recent overhang cut by the load model, in metres.
    pub last_overload_span_m: f32,
    /// Root thickness of that overhang in metres.
    pub last_overload_thickness_m: f32,
    /// The cantilever limit it exceeded in metres.
    pub last_overload_limit_m: f32,
    /// Analyses skipped because of the size caps.
    pub capped: u64,
    /// Runs visited by the load model's overhang searches since the start (their cost).
    pub overhang_runs_visited_total: u64,
    /// Re-voxelisation attempts that found no room (retried every tick).
    pub revoxelise_blocked: u64,
    /// Fill steps (1/255 of a voxel) of liquid pushed aside by re-voxelised debris.
    pub displaced_fill_total: u64,
    /// Voxels removed from moving bodies by digging.
    pub dug_voxels_total: u64,
    /// Digs that cut a body into several.
    pub body_splits: u64,
    /// Digs aimed at a body that no longer existed.
    pub dropped_digs: u64,
    /// Seeds waiting for the per-tick analysis budget.
    pub pending_seeds: usize,
    /// Wall time of the last tick's detection phase in milliseconds.
    pub detect_ms: f64,
    /// Wall time of the last rapier step in milliseconds.
    pub physics_step_ms: f64,
    /// Wall time of the last whole subsystem tick in milliseconds.
    pub tick_ms: f64,
}

pub(crate) struct BodySnapshot {
    pub id: BodyId,
    pub grid: Arc<BodyGrid>,
    pub voxel_count: usize,
    pub pose: BodyPose,
    pub prev_pose: BodyPose,
    pub linvel: Vec3,
    pub angvel: Vec3,
    pub boxes: Arc<[LocalBox]>,
    pub mass_kg: f32,
    pub radius_m: f32,
}

/// Most hits of bodies on the player kept while nobody takes them.
const MAX_PENDING_HITS: usize = 64;

/// What flows between the structural subsystem and the player (M6 task A2): the capsule the
/// player published after its last tick, and the hits of bodies on it since the last take.
#[derive(Default)]
pub(crate) struct PlayerLink {
    pub capsule: Option<PlayerCapsule>,
    pub hits: Vec<PlayerHit>,
}

impl PlayerLink {
    /// Appends hits, dropping the oldest beyond [`MAX_PENDING_HITS`].
    pub fn push_hits(&mut self, hits: Vec<PlayerHit>) {
        self.hits.extend(hits);
        let excess = self.hits.len().saturating_sub(MAX_PENDING_HITS);
        self.hits.drain(..excess);
    }
}

#[derive(Default)]
pub(crate) struct Snapshot {
    pub bodies: Vec<BodySnapshot>,
    pub stats: StructuralStats,
}

/// A cloneable handle to the structural subsystem's published state. The subsystem itself is
/// owned by the scheduler; the application keeps this handle to draw bodies and show counters.
#[derive(Clone, Default)]
pub struct StructuralView {
    pub(crate) shared: Arc<Mutex<Snapshot>>,
    pub(crate) player: Arc<Mutex<PlayerLink>>,
}

impl StructuralView {
    /// Publishes the player's capsule (or, with `None`, takes it away: fly mode). The physics
    /// world puts it into rapier in its next tick: the pose resolved at the end of tick N
    /// collides with the bodies in tick N + 1, one tick late (M6 task A2, ADR 0006).
    pub fn set_player_capsule(&self, capsule: Option<PlayerCapsule>) {
        if let Ok(mut link) = self.player.lock() {
            link.capsule = capsule;
        }
    }

    /// The hits of bodies on the player's capsule since the last call (the energy the contact
    /// absorbed, see [`PlayerHit`]).
    pub fn take_player_hits(&self) -> Vec<PlayerHit> {
        self.player
            .lock()
            .map(|mut link| std::mem::take(&mut link.hits))
            .unwrap_or_default()
    }

    /// Replaces the contents of `out` with the bodies whose bounding sphere comes within
    /// `radius_m` of `centre_m`, ascending by id, in their poses after the last tick: the
    /// obstacles of the character controller.
    pub fn bodies_near(&self, centre_m: DVec3, radius_m: f64, out: &mut Vec<BodyObstacle>) {
        out.clear();
        let Ok(snap) = self.shared.lock() else {
            return;
        };
        for b in &snap.bodies {
            if (b.pose.translation_m - centre_m).length() <= radius_m + f64::from(b.radius_m) {
                out.push(BodyObstacle {
                    id: b.id.0,
                    pose: b.pose,
                    mass_kg: b.mass_kg,
                    radius_m: b.radius_m,
                    boxes: Arc::clone(&b.boxes),
                });
            }
        }
    }

    /// The latest counters.
    pub fn stats(&self) -> StructuralStats {
        self.shared.lock().map(|s| s.stats).unwrap_or_default()
    }

    /// Casts a world ray against the bodies as drawn (poses interpolated by `alpha` as in
    /// [`StructuralView::boxes`]) and returns the nearest hit within `max_m`.
    pub fn pick(&self, origin_m: DVec3, dir: Vec3, max_m: f32, alpha: f32) -> Option<BodyPick> {
        let snap = self.shared.lock().ok()?;
        let alpha = alpha.clamp(0.0, 1.0);
        let mut best: Option<BodyPick> = None;
        for b in &snap.bodies {
            let pose = b.prev_pose.lerp(&b.pose, alpha);
            if let Some(h) = b.grid.raycast(&pose, origin_m, dir, max_m)
                && best.is_none_or(|p| h.distance_m < p.distance_m)
            {
                best = Some(BodyPick {
                    body: b.id.0,
                    distance_m: h.distance_m,
                    local_point_m: h.local_point_m,
                    local_dir: h.local_dir,
                });
            }
        }
        best
    }

    /// Size of every body, ascending by id.
    pub fn bodies(&self) -> Vec<BodyInfo> {
        let Ok(snap) = self.shared.lock() else {
            return Vec::new();
        };
        snap.bodies
            .iter()
            .map(|b| BodyInfo {
                body: b.id.0,
                voxel_count: b.voxel_count,
                dims_m: b.grid.dims().as_vec3() * cw_core::consts::VOXEL_SIZE_M,
            })
            .collect()
    }

    /// Replaces the contents of `out` with the world-space boxes of all bodies, interpolated
    /// between the last two simulation ticks (`alpha` in `0..=1`: 0 = previous tick, 1 = now).
    pub fn boxes(&self, alpha: f32, out: &mut Vec<BodyBox>) {
        out.clear();
        let Ok(snap) = self.shared.lock() else {
            return;
        };
        let alpha = alpha.clamp(0.0, 1.0);
        for b in &snap.bodies {
            let pose = b.prev_pose.lerp(&b.pose, alpha);
            for (i, lb) in b.boxes.iter().enumerate() {
                out.push(BodyBox {
                    center_m: pose.transform_point(lb.center_m),
                    half_extents_m: lb.half_extents_m,
                    rotation: pose.rotation,
                    material: lb.material,
                    id: (b.id.0 << 12) | (i as u32 & 0xfff),
                    linear_velocity_m_s: b.linvel,
                    angular_velocity_rad_s: b.angvel,
                });
            }
        }
    }
}
