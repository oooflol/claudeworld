//! Procedural quadruped fauna of the smooth renderer: articulated, smoothly shaded animals built
//! from the `anatomy` group of `animals.ron` and walked with an analytical 2-bone IK.
//!
//! - [`Rig`] turns a [`QuadrupedAnatomy`] into bind-pose joints, leg segment lengths and
//!   colours. Nothing here knows a species: every difference comes from the data.
//! - [`mesh::build_mesh`] lofts the closed body parts around the rig (see `fauna/mesh.rs`).
//! - [`pose`] places the [`BONES`] bones of one animal for a gait phase, speed and ground slope:
//!   foot targets follow the species' footfall pattern ([`GaitKind`]) with planted stance and a
//!   lifted swing, [`solve_2bone_ik`] bends each leg onto its target, and the spine, neck, head
//!   and tail add bob, flex, breathing and an idle head turn.
//! - `fauna/gpu.rs` uploads the bone palettes of the visible animals and draws every species
//!   mesh in instanced draws into the G-buffer and the two nearest shadow cascades.

pub mod gpu;
pub mod mesh;

use cw_core::glam::{Affine3A, DVec3, Mat3, Quat, Vec3};
use cw_data::{GaitKind, QuadrupedAnatomy};

/// Bones per animal.
pub const BONES: usize = 18;

/// Bone indices. Legs are numbered front left, front right, hind left, hind right (left is
/// `+x`; the animal faces `+z`).
pub mod bone {
    /// Pelvis, loins and buttocks.
    pub const PELVIS: usize = 0;
    /// Ribcage, chest and shoulders.
    pub const CHEST: usize = 1;
    /// Neck.
    pub const NECK: usize = 2;
    /// Head, ears, eyes and antlers.
    pub const HEAD: usize = 3;
    /// Root half of the tail.
    pub const TAIL: usize = 4;
    /// Tip half of the tail.
    pub const TAIL_TIP: usize = 5;
    /// Upper leg segment of leg 0 (add the leg index).
    pub const UPPER: usize = 6;
    /// Lower leg segment of leg 0 (add the leg index).
    pub const LOWER: usize = 10;
    /// Paw or hoof of leg 0 (add the leg index).
    pub const FOOT: usize = 14;
}

/// Whether leg `leg` is a front leg.
pub(crate) fn is_front(leg: usize) -> bool {
    leg < 2
}

/// `+1` for the left legs (`+x`), `-1` for the right ones.
pub(crate) fn side(leg: usize) -> f32 {
    if leg.is_multiple_of(2) { 1.0 } else { -1.0 }
}

/// Gravity for the Froude-number gait choice, m/s^2.
const G_M_S2: f32 = 9.81;

/// One animal handed to the smooth renderer for a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaunaInstance {
    /// Stable identity (keeps the gait phase and the previous pose for motion vectors).
    pub id: u64,
    /// Index of the species in the list given to [`crate::SmoothRenderer::set_fauna`].
    pub species: u32,
    /// World position of the ground under the middle of the body, m.
    pub pos_m: DVec3,
    /// Heading about `+y`: the animal faces `(sin yaw, 0, cos yaw)`.
    pub yaw_rad: f32,
    /// Horizontal speed over the ground, m/s.
    pub speed_m_s: f32,
    /// Linear size relative to the adult (young animals are smaller).
    pub scale: f32,
    /// Ground slope under the animal: height gained per metre along world `x` and `z`.
    pub ground_slope: [f32; 2],
    /// Grazing or drinking: the head goes down to the ground.
    pub head_down: bool,
}

/// Linear colours of a coat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Colors {
    /// Back and flanks.
    pub coat: Vec3,
    /// Belly, throat and inner legs.
    pub belly: Vec3,
    /// Tail marking and rump patch.
    pub accent: Vec3,
    /// Nose, hooves or paws, ear rims and tail tip.
    pub extremity: Vec3,
}

fn linear(c: [u8; 3]) -> Vec3 {
    let f = |v: u8| {
        let s = f32::from(v) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    Vec3::new(f(c[0]), f(c[1]), f(c[2]))
}

/// The skeleton and measurements of an adult of one species in its bind pose (metres, `+z`
/// forward, `+y` up, origin on the ground under the middle of the trunk). Legs are modelled
/// straight down from their sockets; [`pose`] bends them onto the ground.
#[derive(Clone, Debug, PartialEq)]
pub struct Rig {
    /// Trunk length (buttock to point of shoulder), m.
    pub length_m: f32,
    /// Height of the withers, m.
    pub shoulder_m: f32,
    /// Half width of the ribcage, m.
    pub torso_r_m: f32,
    /// Half depth of the chest, m.
    pub chest_d_m: f32,
    /// Height of the centre of the chest, m.
    pub chest_y_m: f32,
    /// Height of the top of the rump, m.
    pub rump_top_m: f32,
    /// Half depth of the rump, m.
    pub rump_d_m: f32,
    /// Height of the centre of the rump, m.
    pub rump_y_m: f32,
    /// Bind-pose pivot of every bone, m.
    pub joints: [Vec3; BONES],
    /// Upper leg segment length (socket to middle joint) per leg, m.
    pub leg_l1_m: [f32; 4],
    /// Lower leg segment length (middle joint to ankle) per leg, m.
    pub leg_l2_m: [f32; 4],
    /// Diameter of the cannon bone, m.
    pub leg_t_m: f32,
    /// Radius of the top of each leg (shoulder and thigh muscles), m.
    pub leg_top_r_m: [f32; 4],
    /// How far the trunk's underside lies below each socket, m.
    pub socket_below_body_m: [f32; 4],
    /// Height of the ankle above the ground with the foot planted, m.
    pub ankle_m: [f32; 4],
    /// Length of each paw or hoof, m.
    pub foot_len_m: [f32; 4],
    /// How far in front of its socket each foot stands (folded legs tuck under the body), m.
    pub foot_forward_m: [f32; 4],
    /// Height of the body pivot (the mean socket height), m.
    pub root_y_m: f32,
    /// Front leg length (the gait's reference), m.
    pub leg_ref_m: f32,
    /// Head length, m.
    pub head_len_m: f32,
    /// Skull radius, m.
    pub cranium_r_m: f32,
    /// Muzzle tip radius, m.
    pub snout_r_m: f32,
    /// Eye radius, m.
    pub eye_r_m: f32,
    /// Unit direction of the head from skull to nose.
    pub head_dir: Vec3,
    /// Unit "up" of the head (perpendicular to `head_dir` in the mid plane).
    pub head_up: Vec3,
    /// Angle of the neck above horizontal, rad.
    pub neck_pitch_rad: f32,
    /// Ear length, m.
    pub ear_len_m: f32,
    /// Ear width, m.
    pub ear_w_m: f32,
    /// Ear tilt back from vertical and splay sideways, rad.
    pub ear_pitch_rad: f32,
    /// Ear splay, rad.
    pub ear_spread_rad: f32,
    /// Tail length, m.
    pub tail_len_m: f32,
    /// Tail root radius, m.
    pub tail_r_m: f32,
    /// Tail angle above horizontal at the root, rad.
    pub tail_pitch_rad: f32,
    /// Extra bend of the tail from root to tip, rad.
    pub tail_curl_rad: f32,
    /// Share of the tail in the accent colour.
    pub tail_accent: f32,
    /// Size of the rump patch.
    pub rump_patch: f32,
    /// Antler beam length (0: none), m.
    pub antler_len_m: f32,
    /// Coat colours.
    pub colors: Colors,
    /// Surface roughness of the coat.
    pub roughness: f32,
    /// Footfall pattern.
    pub gait: GaitKind,
}

impl Rig {
    /// Derives the rig of an adult from its anatomy.
    pub fn new(a: &QuadrupedAnatomy) -> Self {
        let l = a.body_length_m;
        let h = a.shoulder_height_m;
        let r = a.torso_radius_ratio * l;
        let d = a.chest_depth_ratio * l;
        let hind_s = a.hind_leg_scale;
        let chest_y = h - d;
        let rump_top = h * (0.97 + 0.2 * (hind_s - 1.0));
        let rump_d = 0.82 * d;
        let rump_y = rump_top - rump_d;
        let t = a.leg_thickness_ratio * h;
        let neck_pitch = a.neck_pitch_deg.to_radians();
        let neck_base = Vec3::new(0.0, chest_y + 0.35 * d, 0.4 * l);
        let neck_dir = Vec3::new(0.0, neck_pitch.sin(), neck_pitch.cos());
        let neck_top = neck_base + neck_dir * (a.neck_length_ratio * l + 0.2 * d);
        let head_pitch = -(0.55 * a.neck_pitch_deg + 8.0).to_radians();
        let head_dir = Vec3::new(0.0, head_pitch.sin(), head_pitch.cos());
        let head_up = Vec3::new(0.0, head_pitch.cos(), -head_pitch.sin());
        let head_len = a.head_length_ratio * l;
        let cranium = 0.27 * head_len * (1.0 + 0.6 * (a.snout_taper - 0.4));
        let tail_root = Vec3::new(0.0, rump_top - 0.25 * rump_d, -0.47 * l);
        let tail_pitch = a.tail_pitch_deg.to_radians();
        let tail_curl = if tail_pitch < -0.35 { -0.3 } else { 0.0 };
        let tail_len = a.tail_length_ratio * l;
        let tail_mid = {
            // The tail's centre line at 45 % of its length (see `mesh::tail`).
            let mut p = tail_root;
            let n = 6;
            for k in 0..n {
                let tk = k as f32 / n as f32;
                if tk >= 0.45 {
                    break;
                }
                let ang = tail_pitch + tail_curl * tk;
                p += Vec3::new(0.0, ang.sin(), -ang.cos()) * (tail_len / n as f32);
            }
            p
        };
        let mut joints = [Vec3::ZERO; BONES];
        joints[bone::PELVIS] = Vec3::new(0.0, rump_y, -0.1 * l);
        joints[bone::CHEST] = Vec3::new(0.0, chest_y, -0.05 * l);
        joints[bone::NECK] = neck_base;
        joints[bone::HEAD] = neck_top;
        joints[bone::TAIL] = tail_root;
        joints[bone::TAIL_TIP] = tail_mid;
        let data_len = (a.leg_upper_ratio + a.leg_lower_ratio) * h;
        let upper_share = a.leg_upper_ratio / (a.leg_upper_ratio + a.leg_lower_ratio);
        let mut leg_l1 = [0.0; 4];
        let mut leg_l2 = [0.0; 4];
        let mut leg_top = [0.0; 4];
        let mut below = [0.0; 4];
        let mut ankle = [0.0; 4];
        let mut foot_len = [0.0; 4];
        let mut foot_forward = [0.0; 4];
        for leg in 0..4 {
            let front = is_front(leg);
            let socket = if front {
                Vec3::new(side(leg) * 0.55 * r, chest_y - 0.2 * d, 0.3 * l)
            } else {
                Vec3::new(side(leg) * 0.5 * r, rump_y - 0.15 * rump_d, -0.33 * l)
            };
            ankle[leg] = 0.6 * t;
            // The legs always reach the ground: between nearly straight and well folded (the
            // hind legs of hopping species fold the most).
            let need = socket.y - ankle[leg];
            let (want, fold) = if front {
                (data_len, 0.8)
            } else {
                (data_len * hind_s, 0.55)
            };
            let len = want.clamp(need / 0.95, need / fold);
            foot_forward[leg] = 1.2 * (0.85 - need / len).max(0.0) * len;
            leg_l1[leg] = len * upper_share;
            leg_l2[leg] = len * (1.0 - upper_share);
            leg_top[leg] = if front {
                0.42 * r
            } else {
                0.5 * r * (1.0 + 0.15 * (hind_s - 1.0).max(0.0))
            }
            .max(t);
            below[leg] = if front {
                socket.y - (chest_y - d)
            } else {
                socket.y - (rump_y - 0.96 * rump_d)
            };
            foot_len[leg] = 1.3
                * t
                * if front {
                    1.0
                } else {
                    1.0 + 2.0 * (hind_s - 1.0).max(0.0)
                };
            joints[bone::UPPER + leg] = socket;
            joints[bone::LOWER + leg] = socket - Vec3::Y * leg_l1[leg];
            joints[bone::FOOT + leg] = socket - Vec3::Y * len;
        }
        let root_y = (0..4).map(|i| joints[bone::UPPER + i].y).sum::<f32>() / 4.0;
        Self {
            length_m: l,
            shoulder_m: h,
            torso_r_m: r,
            chest_d_m: d,
            chest_y_m: chest_y,
            rump_top_m: rump_top,
            rump_d_m: rump_d,
            rump_y_m: rump_y,
            joints,
            leg_l1_m: leg_l1,
            leg_l2_m: leg_l2,
            leg_t_m: t,
            leg_top_r_m: leg_top,
            socket_below_body_m: below,
            ankle_m: ankle,
            foot_len_m: foot_len,
            foot_forward_m: foot_forward,
            root_y_m: root_y,
            leg_ref_m: leg_l1[0] + leg_l2[0],
            head_len_m: head_len,
            cranium_r_m: cranium,
            snout_r_m: a.snout_taper * cranium * 0.75,
            eye_r_m: cranium * (0.13 + 0.12 * (a.snout_taper - 0.4)),
            head_dir,
            head_up,
            neck_pitch_rad: neck_pitch,
            ear_len_m: a.ear_length_ratio * head_len,
            ear_w_m: a.ear_width_ratio * a.ear_length_ratio * head_len,
            ear_pitch_rad: a.ear_pitch_deg.to_radians(),
            ear_spread_rad: a.ear_spread_deg.to_radians(),
            tail_len_m: tail_len,
            tail_r_m: a.tail_radius_ratio * l,
            tail_pitch_rad: tail_pitch,
            tail_curl_rad: tail_curl,
            tail_accent: a.tail_accent,
            rump_patch: a.rump_patch,
            antler_len_m: a.antler_scale * head_len * 0.9,
            colors: Colors {
                coat: linear(a.coat_srgb),
                belly: linear(a.belly_srgb),
                accent: linear(a.accent_srgb),
                extremity: linear(a.extremity_srgb),
            },
            roughness: a.coat_roughness,
            gait: a.gait,
        }
    }

    /// Root of the ear on side `s` (`+1` left) on the skull.
    pub(crate) fn ear_base(&self, s: f32) -> Vec3 {
        let cr = self.cranium_r_m;
        self.joints[bone::HEAD] - self.head_dir * (0.08 * self.head_len_m)
            + self.head_up * (0.78 * cr)
            + Vec3::X * (s * 0.5 * cr)
    }

    /// The ear's long axis and its width axis on side `s`: upright, tilted back by the ear
    /// pitch, splayed out by the ear spread, with the opening turned a little outwards.
    pub(crate) fn ear_axes(&self, s: f32) -> (Vec3, Vec3) {
        let rot = Quat::from_rotation_z(-s * self.ear_spread_rad)
            * Quat::from_rotation_x(-self.ear_pitch_rad)
            * Quat::from_rotation_y(s * 0.45);
        (rot * Vec3::Y, rot * Vec3::X)
    }

    /// Root of the antler on side `s`.
    pub(crate) fn antler_base(&self, s: f32) -> Vec3 {
        let cr = self.cranium_r_m;
        self.joints[bone::HEAD]
            + self.head_dir * (0.02 * self.head_len_m)
            + self.head_up * (0.8 * cr)
            + Vec3::X * (s * 0.32 * cr)
    }
}

/// Solves a two-segment limb analytically. The limb starts at `hip` with segments `l1` and
/// `l2` and should end at `target`; the middle joint bends towards `bend_dir`. Returns the
/// middle joint and the end point. A target beyond reach is clamped onto the fully stretched
/// limb (pointing at the target), one too close onto the folded limb.
pub fn solve_2bone_ik(hip: Vec3, target: Vec3, l1: f32, l2: f32, bend_dir: Vec3) -> (Vec3, Vec3) {
    let to = target - hip;
    let dir = to.normalize_or(Vec3::NEG_Y);
    let lo = (l1 - l2).abs() + 1.0e-4 * (l1 + l2);
    let hi = (l1 + l2) * (1.0 - 1.0e-5);
    let dist = to.length().clamp(lo, hi);
    let end = hip + dir * dist;
    // Law of cosines: distance of the middle joint along `dir` and off it.
    let along = (l1 * l1 + dist * dist - l2 * l2) / (2.0 * dist);
    let off = (l1 * l1 - along * along).max(0.0).sqrt();
    let perp = (bend_dir - dir * bend_dir.dot(dir)).normalize_or(dir.any_orthonormal_vector());
    (hip + dir * along + perp * off, end)
}

/// Footfall pattern: phase offset of each leg in cycles and the share of the cycle a foot is on
/// the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pattern {
    offset: [f32; 4],
    duty: f32,
}

/// Lateral-sequence walk: hind left, front left, hind right, front right.
const WALK: Pattern = Pattern {
    offset: [0.25, 0.75, 0.0, 0.5],
    duty: 0.65,
};
/// Trot: diagonal pairs together.
const TROT: Pattern = Pattern {
    offset: [0.0, 0.5, 0.5, 0.0],
    duty: 0.45,
};
/// Bound or gallop: the hind pair pushes, the front pair lands a half cycle later.
const BOUND: Pattern = Pattern {
    offset: [0.55, 0.62, 0.0, 0.07],
    duty: 0.3,
};
/// Hop: both hind feet together, the front feet one after the other.
const HOP: Pattern = Pattern {
    offset: [0.45, 0.52, 0.0, 0.0],
    duty: 0.38,
};

/// Speed in leg lengths: `v / sqrt(g l)` (square root of the Froude number).
fn speed_hat(v_m_s: f32, leg_m: f32) -> f32 {
    v_m_s / (G_M_S2 * leg_m.max(1.0e-3)).sqrt()
}

/// The two footfall patterns of the species at relative speed `vh`, the blend between them and
/// how much the gait is a bound (spine flex, body arc).
fn gait_mix(gait: GaitKind, vh: f32) -> (Pattern, Pattern, f32, f32) {
    match gait {
        GaitKind::Trot => (WALK, TROT, ss(0.7, 1.2, vh), 0.0),
        GaitKind::Bound if vh < 1.6 => (WALK, TROT, ss(0.7, 1.2, vh), 0.0),
        GaitKind::Bound => {
            let w = ss(1.8, 2.6, vh);
            (TROT, BOUND, w, w)
        }
        GaitKind::BoundHop => (HOP, HOP, 0.0, 1.0),
    }
}

fn ss(e0: f32, e1: f32, x: f32) -> f32 {
    mesh::ss(e0, e1, x)
}

/// Distance the body covers in one gait cycle at `speed_m_s`, m: longer strides at higher
/// speed, and never more cycles per second than a fast gallop of that leg length.
pub fn stride_m(rig: &Rig, scale: f32, speed_m_s: f32) -> f32 {
    let leg = rig.leg_ref_m * scale;
    let s = leg * (0.9 + 0.75 * speed_hat(speed_m_s, leg));
    let f_max = 4.5 * (G_M_S2 / leg.max(1.0e-3)).sqrt() / std::f32::consts::TAU;
    s.max(speed_m_s / f_max)
}

/// Position of a foot along its step: `(forward offset, lift 0..1, toe angle 0..1)`.
fn step(p: Pattern, leg: usize, cycle: f32, stance_m: f32) -> (f32, f32, f32) {
    let ph = (cycle + p.offset[leg]).rem_euclid(1.0);
    let d = p.duty;
    if ph < d {
        (stance_m * (0.5 - ph / d), 0.0, 0.0)
    } else {
        let u = (ph - d) / (1.0 - d);
        let su = u * u * (3.0 - 2.0 * u);
        let lift = (std::f32::consts::PI * u).sin();
        (stance_m * (su - 0.5), lift, lift)
    }
}

/// What drives one animal's pose this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseInput {
    /// Horizontal speed, m/s.
    pub speed_m_s: f32,
    /// Gait cycle, `0..1` (advanced by distance over [`stride_m`]).
    pub cycle: f32,
    /// Animation clock for breathing and idle motion, s.
    pub time_s: f32,
    /// 0 head up .. 1 head on the ground (grazing).
    pub head_down: f32,
    /// Ground slope in the animal's frame: height per metre to its left (`+x`) and ahead (`+z`).
    pub slope: [f32; 2],
    /// Size relative to the adult.
    pub scale: f32,
    /// Per-animal phase offset of the idle motion, rad.
    pub seed_rad: f32,
}

/// Rotation that takes a bind-pose leg segment (pointing down, bending in the `yz` plane) onto
/// the segment `seg`, keeping its side axis close to `side_axis`.
fn segment_frame(seg: Vec3, side_axis: Vec3) -> Mat3 {
    let d = seg.normalize_or(Vec3::NEG_Y);
    let f = d.cross(side_axis).normalize_or(Vec3::Z);
    Mat3::from_cols((-d).cross(f), -d, f)
}

/// Skinning transform of a bone posed with rotation `rot` at `pivot` (scaled by `s` about its
/// bind pivot `joint`).
fn skin(rot: Mat3, pivot: Vec3, joint: Vec3, s: f32) -> Affine3A {
    let lin = rot * s;
    Affine3A::from_mat3_translation(lin, pivot - lin * joint)
}

/// Poses one animal: the skinning transform of every bone, from bind-pose mesh space to the
/// animal's frame (origin on the ground under the body, `+z` along its heading).
pub fn pose(rig: &Rig, p: &PoseInput) -> [Affine3A; BONES] {
    use std::f32::consts::TAU;
    let s = p.scale;
    let leg = rig.leg_ref_m * s;
    let v = p.speed_m_s.max(0.0);
    let vh = speed_hat(v, leg);
    let mv = ss(0.03, 0.25, v);
    let fast = ss(0.8, 2.5, vh);
    let (pa, pb, w, bound) = gait_mix(rig.gait, vh);
    let stride = stride_m(rig, s, v);
    let c = p.cycle;
    let t = p.time_s;
    let seed = p.seed_rad;

    // Trunk: bob (two dips a cycle when walking or trotting, one arc a cycle when bounding),
    // crouch at speed, spine flex and pitch of a bound, then the ground slope.
    let bob = -leg * (0.012 + 0.02 * fast) * mv * (1.0 - bound) * (2.0 * TAU * c).cos();
    let arc = leg * 0.1 * bound * mv * (TAU * (c - 0.42)).cos().max(0.0).powi(2);
    let crouch = 0.03 * leg * fast;
    let flex = 0.14 * bound * mv * (TAU * c).sin();
    let pitch_osc = 0.06 * bound * mv * (TAU * c + 1.2).sin();
    let [sx, sz] = p.slope;
    let slope_pitch = -sz.atan();
    let slope_roll = sx.atan();
    let r_root = Mat3::from_quat(
        Quat::from_rotation_z(0.3 * slope_roll)
            * Quat::from_rotation_x(0.7 * slope_pitch + pitch_osc),
    );
    let r_ground =
        Mat3::from_quat(Quat::from_rotation_z(slope_roll) * Quat::from_rotation_x(slope_pitch));
    let ground = |x: f32, z: f32| sx * x + sz * z;
    let j_root = Vec3::new(0.0, rig.root_y_m, 0.0);
    let p_root = Vec3::new(0.0, s * rig.root_y_m + bob + arc - crouch, 0.0);
    let at_root = |j: Vec3| p_root + r_root * ((j - j_root) * s);

    let mut rots = [Mat3::IDENTITY; BONES];
    let mut pivots = [Vec3::ZERO; BONES];
    let j = &rig.joints;
    let r0 = r_root * Mat3::from_rotation_x(flex);
    rots[bone::PELVIS] = r0;
    pivots[bone::PELVIS] = at_root(j[bone::PELVIS]);
    let breath = 0.004 * rig.shoulder_m * s * (TAU * 0.3 * t + seed).sin() * (1.0 - 0.5 * mv);
    let r1 = r_root * Mat3::from_rotation_x(-flex);
    let p1 = at_root(j[bone::CHEST]) + Vec3::Y * breath;
    rots[bone::CHEST] = r1;
    pivots[bone::CHEST] = p1;
    // Neck and head: graze, counter-bob and an idle look around.
    let turn = (1.0 - mv) * 0.45 * (0.21 * t + seed).sin() * (0.13 * t + 2.3 * seed).sin();
    let nod = 0.04 * mv * (2.0 * TAU * c + 0.5).sin();
    let p2 = p1 + r1 * ((j[bone::NECK] - j[bone::CHEST]) * s);
    let head_tilt = 0.25 * p.head_down;
    let neck_rot = |down: f32| r1 * Mat3::from_rotation_x(down) * Mat3::from_rotation_y(0.4 * turn);
    // The head tilts down further as the neck bends (short necks need it to reach the grass).
    let head_rot = |r2: Mat3, down: f32| {
        r2 * Mat3::from_rotation_x(head_tilt + 0.35 * down - 0.8 * nod)
            * Mat3::from_rotation_y(0.6 * turn)
    };
    // Grazing: bend the neck down until the muzzle reaches the grass. The muzzle height is not
    // monotonic in the angle (a head bent far enough swings back up), so a coarse scan finds
    // the first angle at the grass (or the lowest one) and a bisection refines it.
    let graze = if p.head_down > 0.0 {
        let nose_y = |down: f32| {
            let r2 = neck_rot(down);
            let head = p2 + r2 * ((j[bone::HEAD] - j[bone::NECK]) * s);
            (head + head_rot(r2, down) * (rig.head_dir * (0.9 * rig.head_len_m * s))).y
        };
        let goal = ground(0.0, 0.0) + 0.04 * rig.shoulder_m * s;
        let max = rig.neck_pitch_rad + 1.2;
        let steps = 24;
        let at = |k: usize| max * k as f32 / steps as f32;
        let hit = (1..=steps).find(|&k| nose_y(at(k)) <= goal);
        let (mut lo, mut hi) = match hit {
            Some(k) => (at(k - 1), at(k)),
            None => {
                let low = (0..=steps)
                    .min_by(|&a, &b| nose_y(at(a)).total_cmp(&nose_y(at(b))))
                    .unwrap_or(steps);
                (at(low), at(low))
            }
        };
        for _ in 0..8 {
            let mid = 0.5 * (lo + hi);
            if nose_y(mid) > goal {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    } else {
        0.0
    };
    let neck_down = p.head_down * graze;
    let r2 = neck_rot(neck_down + nod);
    rots[bone::NECK] = r2;
    pivots[bone::NECK] = p2;
    rots[bone::HEAD] = head_rot(r2, neck_down);
    pivots[bone::HEAD] = p2 + r2 * ((j[bone::HEAD] - j[bone::NECK]) * s);
    // Tail: raised at speed, swinging with the gait, a lazy sway when idle.
    let sway = 0.12 * mv * (TAU * c).sin() + 0.08 * (1.0 - mv) * (1.1 * t + seed).sin();
    let r4 = r0 * Mat3::from_rotation_x(0.5 * fast * mv) * Mat3::from_rotation_y(sway);
    let p4 = pivots[bone::PELVIS] + r0 * ((j[bone::TAIL] - j[bone::PELVIS]) * s);
    rots[bone::TAIL] = r4;
    pivots[bone::TAIL] = p4;
    let curl = 0.1 * (1.7 * t + seed).sin();
    rots[bone::TAIL_TIP] = r4 * Mat3::from_rotation_x(curl) * Mat3::from_rotation_y(1.5 * sway);
    pivots[bone::TAIL_TIP] = p4 + r4 * ((j[bone::TAIL_TIP] - j[bone::TAIL]) * s);

    // Foot targets from the footfall patterns (each with its own stance length, so the feet
    // stay planted while two patterns blend).
    let lift_m = leg * (0.12 + 0.15 * fast) * mv;
    let mut sockets = [Vec3::ZERO; 4];
    let mut targets = [Vec3::ZERO; 4];
    let mut toes = [0.0; 4];
    let mut drop = 0.0f32;
    for i in 0..4 {
        let parent = if is_front(i) {
            bone::CHEST
        } else {
            bone::PELVIS
        };
        sockets[i] = pivots[parent] + rots[parent] * ((j[bone::UPPER + i] - j[parent]) * s);
        let (za, la, ta) = step(pa, i, c, (pa.duty * stride).min(leg));
        let (zb, lb, tb) = step(pb, i, c, (pb.duty * stride).min(leg));
        let dz = (za + (zb - za) * w) * mv;
        let lift = (la + (lb - la) * w) * lift_m;
        toes[i] = (ta + (tb - ta) * w) * mv;
        let fx = s * 0.9 * j[bone::UPPER + i].x;
        let fz = s * (j[bone::UPPER + i].z + rig.foot_forward_m[i]) + dz;
        targets[i] = Vec3::new(fx, ground(fx, fz) + s * rig.ankle_m[i] + lift, fz);
        // A planted foot must stay within reach: lower the trunk as far as that needs (this is
        // also what makes a walking body dip between steps).
        let reach = 0.995 * s * (rig.leg_l1_m[i] + rig.leg_l2_m[i]);
        let off = targets[i] - sockets[i];
        let q2 = off.x * off.x + off.z * off.z;
        let h_max = (reach * reach - q2).max(0.0).sqrt();
        if lift <= 1.0e-4 {
            drop = drop.max(-off.y - h_max);
        }
    }
    let drop = drop.clamp(0.0, 0.15 * leg);
    for b in [
        bone::PELVIS,
        bone::CHEST,
        bone::NECK,
        bone::HEAD,
        bone::TAIL,
        bone::TAIL_TIP,
    ] {
        pivots[b].y -= drop;
    }
    // Legs: the IK onto the targets.
    for i in 0..4 {
        let front = is_front(i);
        let r_par = if front { r1 } else { r0 };
        let socket = sockets[i] - Vec3::Y * drop;
        let bend = r_root * if front { Vec3::Z } else { Vec3::NEG_Z };
        let (l1, l2) = (s * rig.leg_l1_m[i], s * rig.leg_l2_m[i]);
        let (knee, end) = solve_2bone_ik(socket, targets[i], l1, l2, bend);
        let side_axis = r_par * Vec3::X;
        rots[bone::UPPER + i] = segment_frame(knee - socket, side_axis);
        pivots[bone::UPPER + i] = socket;
        rots[bone::LOWER + i] = segment_frame(end - knee, side_axis);
        pivots[bone::LOWER + i] = knee;
        rots[bone::FOOT + i] = r_ground * Mat3::from_rotation_x(0.7 * toes[i]);
        pivots[bone::FOOT + i] = end;
    }
    std::array::from_fn(|b| skin(rots[b], pivots[b], j[b], s))
}

#[cfg(test)]
mod tests {
    use super::mesh::{Detail, build_mesh, unpack_skin};
    use super::*;

    fn bundled() -> Vec<QuadrupedAnatomy> {
        cw_data::AnimalRegistry::load_bundled()
            .map(|r| r.species().iter().map(|s| s.anatomy.clone()).collect())
            .unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn ik_reaches_reachable_targets_with_exact_segment_lengths() {
        let hip = Vec3::new(0.1, 1.0, -0.2);
        for target in [
            Vec3::new(0.1, 0.2, 0.0),
            Vec3::new(0.3, 0.35, -0.4),
            Vec3::new(0.1, 0.9, 0.1),
        ] {
            let (knee, end) = solve_2bone_ik(hip, target, 0.5, 0.45, Vec3::Z);
            assert!((end - target).length() < 1.0e-4, "{end} vs {target}");
            assert!(((knee - hip).length() - 0.5).abs() < 1.0e-4);
            assert!(((end - knee).length() - 0.45).abs() < 1.0e-4);
        }
    }

    #[test]
    fn ik_clamps_out_of_reach_targets_onto_the_stretched_limb() {
        let hip = Vec3::new(0.0, 2.0, 0.0);
        let target = Vec3::new(0.0, -3.0, 1.0);
        let (knee, end) = solve_2bone_ik(hip, target, 0.6, 0.4, Vec3::Z);
        assert!(((end - hip).length() - 1.0).abs() < 1.0e-3);
        // Pointing straight at the target, the knee on the line.
        let dir = (target - hip).normalize();
        assert!((end - hip).normalize().dot(dir) > 0.9999);
        assert!(((knee - hip).length() - 0.6).abs() < 1.0e-3);
        assert!((knee - hip).normalize().dot(dir) > 0.999);
        // A target on the hip folds the limb completely without NaNs.
        let (k, e) = solve_2bone_ik(hip, hip, 0.6, 0.4, Vec3::Z);
        assert!(k.is_finite() && e.is_finite());
        assert!(((e - hip).length() - 0.2).abs() < 1.0e-3);
    }

    #[test]
    fn ik_bends_the_middle_joint_towards_the_bend_direction() {
        let hip = Vec3::new(0.0, 1.0, 0.0);
        let target = Vec3::new(0.0, 0.2, 0.0);
        for bend in [Vec3::Z, Vec3::NEG_Z, Vec3::X] {
            let (knee, _) = solve_2bone_ik(hip, target, 0.5, 0.5, bend);
            // Off the hip-target line, on the side of `bend`.
            assert!(knee.dot(bend) > 0.2, "{knee} bend {bend}");
            // A bend direction with a component along the limb still bends sideways only.
            let (k2, _) = solve_2bone_ik(hip, target, 0.5, 0.5, bend + Vec3::NEG_Y * 3.0);
            assert!((k2 - knee).length() < 1.0e-4);
        }
    }

    fn standing(scale: f32) -> PoseInput {
        PoseInput {
            speed_m_s: 0.0,
            cycle: 0.0,
            time_s: 0.0,
            head_down: 0.0,
            slope: [0.0, 0.0],
            scale,
            seed_rad: 0.0,
        }
    }

    fn posed_vertices(rig: &Rig, bones: &[Affine3A; BONES], antlers: bool) -> Vec<(Vec3, usize)> {
        let m = build_mesh(rig, antlers, Detail::Near);
        m.vertices
            .iter()
            .map(|v| {
                let (b0, b1, w, _) = unpack_skin(v.skin);
                let p = Vec3::from(v.pos);
                let q =
                    bones[b0].transform_point3(p) * (1.0 - w) + bones[b1].transform_point3(p) * w;
                (q, b0)
            })
            .collect()
    }

    #[test]
    fn meshes_are_closed_outward_and_finite() {
        for a in bundled() {
            let rig = Rig::new(&a);
            for detail in [Detail::Near, Detail::Far] {
                let m = build_mesh(&rig, true, detail);
                assert!(m.indices.len().is_multiple_of(3) && !m.parts.is_empty());
                assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
                for v in &m.vertices {
                    let n = Vec3::from(v.normal);
                    assert!(Vec3::from(v.pos).is_finite());
                    assert!((n.length() - 1.0).abs() < 1.0e-3, "normal {n}");
                    let (b0, b1, w, f) = unpack_skin(v.skin);
                    assert!(b0 < BONES && b1 < BONES && (0.0..=1.0).contains(&w));
                    assert!((0.0..=1.0).contains(&f));
                    assert!(v.color.iter().all(|c| (0.0..=1.0).contains(c)));
                }
                for &(i0, i1) in &m.parts {
                    let tris = &m.indices[i0 as usize..i1 as usize];
                    // Watertight: every edge is used once in each direction.
                    let mut edges = std::collections::BTreeMap::new();
                    for t in tris.chunks_exact(3) {
                        for k in 0..3 {
                            *edges.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
                        }
                    }
                    for (&(a, b), &n) in &edges {
                        assert_eq!(n, 1, "edge {a}-{b} used {n} times");
                        assert_eq!(edges.get(&(b, a)), Some(&1), "open edge {a}-{b}");
                    }
                    // Outward: positive volume, and vertex normals agree with their faces.
                    let p = |i: u32| Vec3::from(m.vertices[i as usize].pos);
                    let vol: f32 = tris
                        .chunks_exact(3)
                        .map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))))
                        .sum();
                    assert!(vol > 0.0);
                    let mut agree = 0;
                    for t in tris.chunks_exact(3) {
                        let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
                        let vn = Vec3::from(m.vertices[t[0] as usize].normal);
                        agree += usize::from(n.dot(vn) >= 0.0);
                    }
                    assert!(
                        agree * 100 >= tris.len() / 3 * 97,
                        "{agree} of {}",
                        tris.len() / 3
                    );
                }
            }
            let near = build_mesh(&rig, false, Detail::Near).indices.len() / 3;
            let far = build_mesh(&rig, false, Detail::Far).indices.len() / 3;
            assert!((2000..9000).contains(&near), "near {near}");
            assert!(far * 3 < near, "far {far} near {near}");
        }
    }

    #[test]
    fn a_standing_animal_has_its_feet_on_the_ground_and_fits_its_size() {
        for a in bundled() {
            let rig = Rig::new(&a);
            for scale in [1.0, 0.4] {
                let bones = pose(&rig, &standing(scale));
                let verts = posed_vertices(&rig, &bones, a.antler_scale > 0.0);
                for leg in 0..4 {
                    let low = verts
                        .iter()
                        .filter(|(_, b)| *b == bone::FOOT + leg)
                        .map(|(p, _)| p.y)
                        .fold(f32::INFINITY, f32::min);
                    let tol = 0.25 * rig.ankle_m[leg] * scale;
                    assert!(
                        low.abs() <= tol,
                        "leg {leg}: lowest point {low} (tol {tol})"
                    );
                }
                let (min, max) = verts.iter().fold(
                    (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                    |(lo, hi), (p, _)| (lo.min(*p), hi.max(*p)),
                );
                // Nothing under the ground, the withers near the shoulder height.
                assert!(min.y > -0.1 * rig.ankle_m[0] * scale - 1.0e-3, "min {min}");
                let body_top = verts
                    .iter()
                    .filter(|(p, b)| *b == bone::CHEST && p.z.abs() < 0.4 * rig.length_m * scale)
                    .map(|(p, _)| p.y)
                    .fold(0.0, f32::max);
                let h = a.shoulder_height_m * scale;
                assert!((body_top - h).abs() < 0.15 * h, "withers {body_top} vs {h}");
                // Head in front, tail behind, about the body length long.
                assert!(max.z > 0.5 * a.body_length_m * scale);
                assert!(min.z < -0.5 * a.body_length_m * scale);
                assert!((max.x - min.x) < 2.5 * a.body_length_m * scale);
            }
        }
    }

    #[test]
    fn walking_feet_stay_planted_during_stance_and_lift_in_swing() {
        for a in bundled() {
            let rig = Rig::new(&a);
            let v = 0.6 * (G_M_S2 * rig.leg_ref_m).sqrt();
            let stride = stride_m(&rig, 1.0, v);
            let ankle = |c: f32| {
                let b = pose(
                    &rig,
                    &PoseInput {
                        speed_m_s: v,
                        cycle: c,
                        ..standing(1.0)
                    },
                );
                // Ankles in the world: the body has moved `c * stride` forward.
                (0..4)
                    .map(|i| {
                        b[bone::FOOT + i].transform_point3(rig.joints[bone::FOOT + i])
                            + Vec3::Z * (c * stride)
                    })
                    .collect::<Vec<_>>()
            };
            let mut lifted = [false; 4];
            let n = 40;
            let mut prev = ankle(0.0);
            for k in 1..=n {
                let c = k as f32 / n as f32;
                let now = ankle(c);
                for i in 0..4 {
                    let on_ground =
                        prev[i].y < rig.ankle_m[i] + 1.0e-3 && now[i].y < rig.ankle_m[i] + 1.0e-3;
                    if on_ground {
                        // Planted: the foot does not slide over the ground.
                        let slide = (now[i] - prev[i]).length();
                        assert!(
                            slide < 0.02 * stride,
                            "{} leg {i} slid {slide}",
                            a.gait_name()
                        );
                    }
                    lifted[i] |= now[i].y > rig.ankle_m[i] + 0.03 * rig.leg_ref_m;
                }
                prev = now;
            }
            assert!(lifted.iter().all(|&l| l), "every foot swings");
        }
    }

    #[test]
    fn grazing_lowers_the_head_and_slopes_tilt_the_feet() {
        for a in bundled() {
            let rig = Rig::new(&a);
            let up = pose(&rig, &standing(1.0));
            let down = pose(
                &rig,
                &PoseInput {
                    head_down: 1.0,
                    ..standing(1.0)
                },
            );
            let nose = |b: &[Affine3A; BONES]| {
                b[bone::HEAD]
                    .transform_point3(rig.joints[bone::HEAD] + rig.head_dir * rig.head_len_m)
            };
            assert!(
                nose(&down).y < nose(&up).y - 0.3 * rig.shoulder_m,
                "{:?} up {} down {} h {}",
                a.gait,
                nose(&up).y,
                nose(&down).y,
                rig.shoulder_m
            );
            // On a slope rising ahead the front feet stand higher than the hind feet.
            let slope = pose(
                &rig,
                &PoseInput {
                    slope: [0.0, 0.3],
                    ..standing(1.0)
                },
            );
            let foot_y = |i: usize| {
                slope[bone::FOOT + i]
                    .transform_point3(rig.joints[bone::FOOT + i])
                    .y
            };
            let foot_z = |i: usize| rig.joints[bone::UPPER + i].z + rig.foot_forward_m[i];
            let rise = 0.3 * (foot_z(0) - foot_z(2));
            assert!((foot_y(0) - foot_y(2) - rise).abs() < 0.2 * rise + 1.0e-3);
        }
    }

    trait GaitName {
        fn gait_name(&self) -> String;
    }

    impl GaitName for QuadrupedAnatomy {
        fn gait_name(&self) -> String {
            format!("{:?}", self.gait)
        }
    }
}
