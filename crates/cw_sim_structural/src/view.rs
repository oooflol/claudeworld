//! Read-only handle for the application: bodies to draw and counters.

use cw_core::glam::{DVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_physics::{
    BodyGrid, BodyId, BodyObstacle, BodyPose, BodyVoxel, LocalBox, PlayerCapsule, PlayerHit,
};
use cw_sim::VoxelBox;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, Weak};

/// Something the structural subsystem did that the application may need to follow up (draw a
/// proxy, credit an inventory). Published in tick order; see [`StructuralView::take_reports`].
#[derive(Clone, Debug, PartialEq)]
pub enum StructuralReport {
    /// A cluster was cut out of the world and became a body (as `SimEvent::BodyDetached`).
    Detached {
        /// The new body.
        body: u32,
        /// The world cells its voxels came from (bounds, max exclusive).
        source_cells: VoxelBox,
        /// Voxels in the body.
        voxel_count: u32,
    },
    /// A dig cut a body into pieces (or replaced it by one piece with a new id).
    Split {
        /// The body that no longer exists.
        parent: u32,
        /// The pieces with their shift (`cw_physics::BodyPiece::shift_m`): a body-local point
        /// `p` of the parent is `p - shift` in the piece.
        pieces: Vec<(u32, Vec3)>,
    },
    /// The voxels a `DigBody` with a non-zero `request` removed (empty when it hit nothing).
    Dug {
        /// The request id of the event.
        request: u32,
        /// The body it was aimed at.
        body: u32,
        /// Removed voxels per material, ascending by material id.
        removed: Vec<(MaterialId, u32)>,
    },
    /// The outcome of a `TakeBody`.
    Taken {
        /// The request id of the event.
        request: u32,
        /// The body.
        body: u32,
        /// Its voxels per material (ascending by id), or `None` when it was not taken (gone, or
        /// heavier than the limit).
        voxels: Option<Vec<(MaterialId, u32)>>,
    },
    /// The body came to rest and was written back into the voxel grid.
    Returned {
        /// The body.
        body: u32,
    },
}

/// Reports kept while nobody takes them; the oldest beyond this are dropped.
const MAX_PENDING_REPORTS: usize = 4096;

type ReportBuffer = Arc<Mutex<VecDeque<StructuralReport>>>;
/// The subscribers' queues, held weakly so that dropping a [`ReportQueue`] unsubscribes.
type Subscribers = Arc<Mutex<Vec<Weak<Mutex<VecDeque<StructuralReport>>>>>>;

fn push_bounded(q: &Mutex<VecDeque<StructuralReport>>, new: &[StructuralReport]) {
    if let Ok(mut q) = q.lock() {
        q.extend(new.iter().cloned());
        while q.len() > MAX_PENDING_REPORTS {
            q.pop_front();
        }
    }
}

/// A consumer's own queue of the structural reports (see [`StructuralView::subscribe_reports`]):
/// every subscriber sees every report published after it subscribed, in tick order.
pub struct ReportQueue {
    queue: ReportBuffer,
}

impl ReportQueue {
    /// The reports published since the last call, in tick order.
    pub fn take(&self) -> Vec<StructuralReport> {
        self.queue
            .lock()
            .map(|mut q| q.drain(..).collect())
            .unwrap_or_default()
    }
}

/// Voxel counts per material of `voxels`, ascending by material id.
pub(crate) fn material_counts<'a>(
    voxels: impl IntoIterator<Item = &'a cw_voxel::Voxel>,
) -> Vec<(MaterialId, u32)> {
    let mut m: BTreeMap<u16, u32> = BTreeMap::new();
    for v in voxels {
        *m.entry(v.material().0).or_insert(0) += 1;
    }
    m.into_iter().map(|(k, n)| (MaterialId(k), n)).collect()
}

/// A body as the application draws it: pose interpolated between the last two ticks, its
/// voxels (shared) and their signature.
#[derive(Clone, Debug)]
pub struct BodyView {
    /// The body id.
    pub id: u32,
    /// Pose interpolated by the `alpha` given to [`StructuralView::body_views`].
    pub pose: BodyPose,
    /// The body's voxels in body-local cells (origin at the bounding box's minimum corner).
    pub voxels: Arc<[BodyVoxel]>,
    /// Occupancy and pivot of the body (body-local metres are cells minus the pivot, times the
    /// voxel size).
    pub grid: Arc<BodyGrid>,
    /// Fingerprint of the voxels (ADR 0009).
    pub voxel_signature: u64,
    /// Total mass in kg.
    pub mass_kg: f32,
    /// Greedy boxes in body-local metres (a fallback drawing).
    pub boxes: Arc<[LocalBox]>,
    /// Whether the body is kept as an object (`SimEvent::KeepBody`).
    pub kept: bool,
}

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
    /// Voxels taken out of the simulation with whole bodies (`SimEvent::TakeBody`).
    pub taken_voxels_total: u64,
    /// Bodies kept as objects (`SimEvent::KeepBody`), never re-voxelised while kept.
    pub kept_bodies: usize,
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
    pub voxels: Arc<[BodyVoxel]>,
    pub voxel_signature: u64,
    pub kept: bool,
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
    pub(crate) reports: ReportBuffer,
    pub(crate) subscribers: Subscribers,
}

impl StructuralView {
    /// Appends reports, dropping the oldest beyond the bound.
    pub(crate) fn push_reports(&self, new: Vec<StructuralReport>) {
        if new.is_empty() {
            return;
        }
        push_bounded(&self.reports, &new);
        if let Ok(mut subs) = self.subscribers.lock() {
            subs.retain(|w| match w.upgrade() {
                Some(q) => {
                    push_bounded(&q, &new);
                    true
                }
                None => false,
            });
        }
    }

    /// A queue of its own for one more consumer of the reports (the player's inventory, the
    /// renderer's proxies), independent of [`StructuralView::take_reports`] and of the other
    /// subscribers. Dropping it unsubscribes.
    pub fn subscribe_reports(&self) -> ReportQueue {
        let queue: ReportBuffer = Arc::default();
        if let Ok(mut subs) = self.subscribers.lock() {
            subs.push(Arc::downgrade(&queue));
        }
        ReportQueue { queue }
    }

    /// The material of the body voxel at body-local `local_m` (a pick's entry point, nudged
    /// `0.02 m` along `local_dir` into the body).
    pub fn material_at(&self, body: u32, local_m: Vec3, local_dir: Vec3) -> Option<MaterialId> {
        let snap = self.shared.lock().ok()?;
        let b = snap.bodies.iter().find(|b| b.id.0 == body)?;
        let p = (local_m + local_dir * 0.02) / cw_core::consts::VOXEL_SIZE_M + b.grid.pivot_cells();
        let cell = p.floor().as_ivec3();
        b.voxels
            .iter()
            .find(|v| v.cell == cell)
            .map(|v| v.voxel.material())
    }

    /// The mass of a body in kg.
    pub fn body_mass_kg(&self, body: u32) -> Option<f32> {
        let snap = self.shared.lock().ok()?;
        snap.bodies
            .iter()
            .find(|b| b.id.0 == body)
            .map(|b| b.mass_kg)
    }

    /// The reports published since the last call, in tick order.
    pub fn take_reports(&self) -> Vec<StructuralReport> {
        self.reports
            .lock()
            .map(|mut q| q.drain(..).collect())
            .unwrap_or_default()
    }

    /// The voxels per material of a body (ascending by id; empty if it does not exist).
    pub fn body_materials(&self, body: u32) -> Vec<(MaterialId, u32)> {
        let Ok(snap) = self.shared.lock() else {
            return Vec::new();
        };
        snap.bodies
            .iter()
            .find(|b| b.id.0 == body)
            .map(|b| material_counts(b.voxels.iter().map(|v| &v.voxel)))
            .unwrap_or_default()
    }

    /// The pose of a body after the last tick.
    pub fn body_pose(&self, body: u32) -> Option<BodyPose> {
        let snap = self.shared.lock().ok()?;
        snap.bodies.iter().find(|b| b.id.0 == body).map(|b| b.pose)
    }

    /// Replaces the contents of `out` with every body as drawn (ascending by id), poses
    /// interpolated by `alpha` as in [`StructuralView::boxes`].
    pub fn body_views(&self, alpha: f32, out: &mut Vec<BodyView>) {
        out.clear();
        let Ok(snap) = self.shared.lock() else {
            return;
        };
        let alpha = alpha.clamp(0.0, 1.0);
        out.extend(snap.bodies.iter().map(|b| BodyView {
            id: b.id.0,
            pose: b.prev_pose.lerp(&b.pose, alpha),
            voxels: Arc::clone(&b.voxels),
            grid: Arc::clone(&b.grid),
            voxel_signature: b.voxel_signature,
            mass_kg: b.mass_kg,
            boxes: Arc::clone(&b.boxes),
            kept: b.kept,
        }));
    }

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
