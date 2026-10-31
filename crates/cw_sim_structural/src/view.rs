//! Read-only handle for the application: bodies to draw and counters.

use cw_core::glam::{DVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_physics::{BodyId, BodyPose, LocalBox};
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
    /// Re-voxelisation attempts that found no room (retried every tick).
    pub revoxelise_blocked: u64,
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
    pub pose: BodyPose,
    pub prev_pose: BodyPose,
    pub linvel: Vec3,
    pub angvel: Vec3,
    pub boxes: Arc<[LocalBox]>,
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
}

impl StructuralView {
    /// The latest counters.
    pub fn stats(&self) -> StructuralStats {
        self.shared.lock().map(|s| s.stats).unwrap_or_default()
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
