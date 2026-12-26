//! Rigid bodies as obstacles of the character controller (M6 task A2).
//!
//! The controller's body is an axis-aligned box; a body of the physics world is a set of boxes
//! (the greedy boxes of [`PhysicsWorld::local_boxes`](crate::PhysicsWorld::local_boxes)) that
//! share the rotation of the body. Against such an oriented box the controller needs three
//! things, all done with the separating axis theorem (15 axes: the 3 of the player's box, the 3
//! of the oriented box and the 9 cross products of their edges):
//!
//! - **sweep:** how far the box moves along a world axis before it touches an oriented box
//!   (the first time of overlap of the intervals of all 15 axes: exact for a translation);
//! - **penetration:** the shortest way out of an oriented box the player's box is inside of (a
//!   body moved into the player), and the other ways out when that one is blocked;
//! - **support:** which box the feet stand on.
//!
//! Only bodies heavier than the push limit of the data are obstacles: lighter ones are pushed
//! aside by the kinematic capsule of the physics world and the controller moves through them.
//! The bodies are static during the controller's tick (they have been stepped before it).

use crate::character::{Box3, GROUND_PROBE_M, SKIN_M};
use crate::world::{BodyPose, LocalBox};
use cw_core::glam::{DMat3, DQuat, DVec3};
use cw_core::ids::MaterialId;
use std::sync::Arc;

/// Tolerance of the sweep: an overlap shallower than this along the move is touching, in
/// metres. Far above the rounding error of `f64` positions and below [`SKIN_M`].
const TOUCH_EPS_M: f64 = 1e-7;
/// An overlap shallower than this is a resting contact, in metres: the capsule of the physics
/// world is rounder than the player's box and lags it by a tick, and rapier lets bodies sink by
/// a few millimetres into what they rest on. Such an overlap is not pushed out of, does not
/// block moves along other axes and does not crush. A body resting on the player's head is
/// carried by the capsule, not by the player.
const REST_OVERLAP_M: f64 = 0.01;
/// Cross products of edges shorter than this (parallel edges) are not separating axes.
const PARALLEL_EPS: f64 = 1e-9;

/// A rigid body of the physics world as the controller sees it: its pose and its boxes.
#[derive(Clone, Debug)]
pub struct BodyObstacle {
    /// The body id (`BodyId.0`).
    pub id: u32,
    /// World pose at the end of the last physics step.
    pub pose: BodyPose,
    /// Mass in kg. Infinite: a thing fixed to the ground (a machine), which stops the player and
    /// pushes it out like a heavy body, but has no weight to crush it with.
    pub mass_kg: f32,
    /// Radius of the bounding sphere around the pivot in metres.
    pub radius_m: f32,
    /// The boxes of the body in body-local metres (shared with the physics world).
    pub boxes: Arc<[LocalBox]>,
}

/// One box of a body in world space.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Obb {
    c: DVec3,
    u: [DVec3; 3],
    e: [f64; 3],
    body: u32,
    mass_kg: f32,
    material: MaterialId,
    /// Radius of the bounding sphere of the box.
    radius: f64,
}

/// A way out of a penetration: move the player's box by `dir * depth`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Push {
    pub dir: DVec3,
    pub depth_m: f64,
}

/// The result of a sweep against the oriented boxes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SweepHit {
    /// Distance moved along the axis, signed like the move.
    pub moved: f64,
    /// The move was cut short by a box.
    pub blocked: bool,
}

/// The heavy bodies near the player as oriented boxes, built once per tick.
#[derive(Default)]
pub(crate) struct Obstacles {
    obbs: Vec<Obb>,
    /// `(body id, pose)` of every heavy body that contributed a box.
    poses: Vec<(u32, BodyPose)>,
}

fn rotation_of(pose: &BodyPose) -> DMat3 {
    let q = pose.rotation;
    DMat3::from_quat(
        DQuat::from_xyzw(
            f64::from(q.x),
            f64::from(q.y),
            f64::from(q.z),
            f64::from(q.w),
        )
        .normalize(),
    )
}

/// Calls `f(axis, radius_sum)` for each of the 15 separating axes of the box with half extents
/// `h` and the oriented box `o`, until it returns `false`. `radius_sum` is the sum of the
/// projected radii of both boxes on the unit `axis`.
fn for_axes(h: [f64; 3], o: &Obb, mut f: impl FnMut(DVec3, f64) -> bool) {
    let world = [DVec3::X, DVec3::Y, DVec3::Z];
    for (i, &l) in world.iter().enumerate() {
        let r_b = o.e[0] * o.u[0][i].abs() + o.e[1] * o.u[1][i].abs() + o.e[2] * o.u[2][i].abs();
        if !f(l, h[i] + r_b) {
            return;
        }
    }
    for (j, &l) in o.u.iter().enumerate() {
        let r_a = h[0] * l.x.abs() + h[1] * l.y.abs() + h[2] * l.z.abs();
        if !f(l, r_a + o.e[j]) {
            return;
        }
    }
    for &a in &world {
        for &b in &o.u {
            let l = a.cross(b);
            let n = l.length();
            if n < PARALLEL_EPS {
                continue;
            }
            let l = l / n;
            let r_a = h[0] * l.x.abs() + h[1] * l.y.abs() + h[2] * l.z.abs();
            let r_b = o.e[0] * l.dot(o.u[0]).abs()
                + o.e[1] * l.dot(o.u[1]).abs()
                + o.e[2] * l.dot(o.u[2]).abs();
            if !f(l, r_a + r_b) {
                return;
            }
        }
    }
}

fn centre_and_half(b: &Box3) -> (DVec3, [f64; 3]) {
    let c = DVec3::new(
        0.5 * (b.min[0] + b.max[0]),
        0.5 * (b.min[1] + b.max[1]),
        0.5 * (b.min[2] + b.max[2]),
    );
    let h = [
        0.5 * (b.max[0] - b.min[0]),
        0.5 * (b.max[1] - b.min[1]),
        0.5 * (b.max[2] - b.min[2]),
    ];
    (c, h)
}

/// The fraction `t` of the move `delta_m` along `axis` at which the box first touches `o`
/// (leaving [`SKIN_M`] between them), `None` if it does not within the move.
fn time_of_impact(b: &Box3, axis: usize, delta_m: f64, o: &Obb) -> Option<f64> {
    let (c, h) = centre_and_half(b);
    let w = o.c - c;
    let mut d = DVec3::ZERO;
    d[axis] = delta_m;
    let len = delta_m.abs();
    let (mut enter, mut exit) = (f64::NEG_INFINITY, f64::INFINITY);
    let mut separated = false;
    for_axes(h, o, |l, r| {
        let r = r - SKIN_M;
        let s0 = w.dot(l);
        let vl = d.dot(l);
        if vl.abs() < 1e-12 {
            // The projections do not move relative to each other: separated for good, or
            // overlapping for the whole move.
            separated = s0.abs() >= r - REST_OVERLAP_M;
            return !separated;
        }
        let (t1, t2) = ((s0 - r) / vl, (s0 + r) / vl);
        enter = enter.max(t1.min(t2));
        exit = exit.min(t1.max(t2));
        // Stop as soon as the move cannot meet the box.
        exit * len > TOUCH_EPS_M && enter < 1.0
    });
    if separated || exit * len <= TOUCH_EPS_M || enter >= 1.0 || enter >= exit {
        return None;
    }
    Some(enter.max(0.0))
}

/// Every way out of the penetration of the box by `o`, shortest first: the player's box moved
/// by `dir * depth_m` no longer overlaps `o`. Empty if the boxes do not overlap by more than
/// [`REST_OVERLAP_M`].
fn pushes_out(b: &Box3, o: &Obb) -> Vec<Push> {
    let (c, h) = centre_and_half(b);
    let w = o.c - c;
    let mut out = Vec::new();
    let mut overlapping = true;
    for_axes(h, o, |l, r| {
        let s0 = w.dot(l);
        let overlap = r - s0.abs();
        if overlap <= REST_OVERLAP_M {
            overlapping = false;
            return false;
        }
        // Move the box away from the other box's centre along the axis.
        let dir = if s0 >= 0.0 { -l } else { l };
        out.push(Push {
            dir,
            depth_m: overlap,
        });
        true
    });
    if !overlapping {
        return Vec::new();
    }
    out.sort_by(|a, b| a.depth_m.total_cmp(&b.depth_m));
    out
}

impl Obstacles {
    /// The boxes of the bodies heavier than `max_push_mass_kg` that the box `b`, moving at most
    /// `reach_m` in any direction, can meet.
    pub fn build(bodies: &[BodyObstacle], b: &Box3, reach_m: f64, max_push_mass_kg: f32) -> Self {
        let mut out = Self::default();
        let (c, h) = centre_and_half(b);
        let player_radius = DVec3::new(h[0], h[1], h[2]).length();
        for body in bodies {
            if body.mass_kg <= max_push_mass_kg {
                continue;
            }
            let near = (body.pose.translation_m - c).length()
                <= f64::from(body.radius_m) + player_radius + reach_m;
            if !near {
                continue;
            }
            let rot = rotation_of(&body.pose);
            let u = [rot.x_axis, rot.y_axis, rot.z_axis];
            let before = out.obbs.len();
            for lb in body.boxes.iter() {
                let centre = body.pose.translation_m + rot * lb.center_m.as_dvec3();
                let e = lb.half_extents_m.as_dvec3();
                let radius = e.length();
                if (centre - c).length() > radius + player_radius + reach_m {
                    continue;
                }
                out.obbs.push(Obb {
                    c: centre,
                    u,
                    e: [e.x, e.y, e.z],
                    body: body.id,
                    mass_kg: body.mass_kg,
                    material: lb.material,
                    radius,
                });
            }
            if out.obbs.len() > before {
                out.poses.push((body.id, body.pose));
            }
        }
        out
    }

    /// No heavy body is near.
    pub fn is_empty(&self) -> bool {
        self.obbs.is_empty()
    }

    /// The pose of the heavy body `id`, if it is among the obstacles.
    pub fn pose_of(&self, id: u32) -> Option<BodyPose> {
        self.poses.iter().find(|(i, _)| *i == id).map(|(_, p)| *p)
    }

    /// Moves the box by `delta_m` along `axis`, stopping at the first body box.
    pub fn sweep(&self, axis: usize, delta_m: f64, b: &Box3) -> SweepHit {
        let mut t_min = 1.0;
        let mut blocked = false;
        if delta_m != 0.0 {
            for o in &self.obbs {
                if let Some(t) = time_of_impact(b, axis, delta_m, o)
                    && t < t_min
                {
                    t_min = t;
                    blocked = true;
                }
            }
        }
        SweepHit {
            moved: delta_m * t_min,
            blocked,
        }
    }

    /// Whether the box penetrates any body box.
    pub fn penetrates(&self, b: &Box3) -> bool {
        self.obbs
            .iter()
            .any(|o| near(b, o) && !pushes_out(b, o).is_empty())
    }

    /// The body the box penetrates most, with the ways out of it (shortest first): `(index of
    /// the body box, pushes)`.
    pub fn deepest_penetration(&self, b: &Box3) -> Option<(usize, Vec<Push>)> {
        let mut best: Option<(usize, Vec<Push>)> = None;
        for (i, o) in self.obbs.iter().enumerate() {
            if !near(b, o) {
                continue;
            }
            let pushes = pushes_out(b, o);
            let Some(shortest) = pushes.first() else {
                continue;
            };
            let deeper = best
                .as_ref()
                .is_none_or(|(_, p)| shortest.depth_m > p[0].depth_m);
            if deeper {
                best = Some((i, pushes));
            }
        }
        best
    }

    /// The body box the feet stand on (within [`GROUND_PROBE_M`] below the box), if any: the
    /// first one the box meets moving down, the lowest index on ties.
    pub fn support(&self, b: &Box3) -> Option<usize> {
        let mut best: Option<(f64, usize)> = None;
        for (i, o) in self.obbs.iter().enumerate() {
            if let Some(t) = time_of_impact(b, 1, -GROUND_PROBE_M, o)
                && best.is_none_or(|(bt, _)| t < bt)
            {
                best = Some((t, i));
            }
        }
        best.map(|(_, i)| i)
    }

    /// The body id of a box.
    pub fn body_of(&self, index: usize) -> u32 {
        self.obbs[index].body
    }

    /// The mass in kg of the body a box belongs to.
    pub fn mass_of(&self, index: usize) -> f32 {
        self.obbs[index].mass_kg
    }

    /// The material of a box.
    pub fn material_of(&self, index: usize) -> MaterialId {
        self.obbs[index].material
    }
}

/// Cheap bounding-sphere test before the 15 axes.
fn near(b: &Box3, o: &Obb) -> bool {
    let (c, h) = centre_and_half(b);
    (o.c - c).length() <= o.radius + DVec3::new(h[0], h[1], h[2]).length()
}

/// The body-local point (metres, origin at the pivot) of a world point under `pose`.
pub(crate) fn to_local(pose: &BodyPose, world_m: DVec3) -> DVec3 {
    rotation_of(pose).transpose() * (world_m - pose.translation_m)
}

/// The world point of a body-local point under `pose`.
pub(crate) fn to_world(pose: &BodyPose, local_m: DVec3) -> DVec3 {
    pose.translation_m + rotation_of(pose) * local_m
}
