//! Ambient woodland particles: sunlit pollen and dust motes, leaves falling from the crowns and
//! warm blinking fireflies at dusk, recycled in a volume around the camera and drawn in one
//! instanced, depth-tested draw (`smooth_ambient_particles.wgsl`, see [`gpu`]).
//!
//! The particles are render-only and fully deterministic: every slot lives through a sequence of
//! generations whose lengths, spawn points and motion all come from a hash of the slot and the
//! generation number, and a generation ends on a fixed schedule (`born + life`), not on a frame.
//! The same animation time, camera, wind and anchors give the same particles.
//!
//! Spawn points come from [`AmbientAnchors`]: the feet of the scatter items near the camera (what
//! grows there, so fireflies hover over meadow plumes, shrubs and banks) and the crowns of the
//! trees (leaves fall from under them). The wind is the Stage 3 surface wind.

pub(crate) mod gpu;

use cw_core::glam::{DVec3, Vec2, Vec3};
use std::collections::BTreeMap;

/// Pollen and dust slots.
pub const POLLEN_COUNT: usize = 320;
/// Falling-leaf slots.
pub const LEAF_COUNT: usize = 192;
/// Firefly slots.
pub const FIREFLY_COUNT: usize = 160;
/// All slots: the most particles drawn in a frame.
pub const PARTICLE_COUNT: usize = POLLEN_COUNT + LEAF_COUNT + FIREFLY_COUNT;
/// Particles spawn within this horizontal distance of the camera, m.
pub const VOLUME_RADIUS_M: f32 = 30.0;
/// Pollen spawns within this distance of the camera, m: a 2 cm speck is under a pixel beyond.
pub const POLLEN_RADIUS_M: f32 = 12.0;
/// A particle that drifted (or was left) farther than this from the camera respawns, m.
const RESPAWN_RADIUS_M: f32 = VOLUME_RADIUS_M * 1.25;

/// The respawn distance of a role, m.
fn respawn_radius(role: Role) -> f32 {
    match role {
        Role::Pollen => POLLEN_RADIUS_M * 1.5,
        Role::Leaf | Role::Firefly => RESPAWN_RADIUS_M,
    }
}
/// Edge of a cell of the ground-height grid built from the anchors, m.
const HEIGHT_CELL_M: f32 = 4.0;
/// At most this many generations are stepped through in one update (a long pause restarts).
const MAX_CATCH_UP: u32 = 8;

/// What a particle is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A sunlit speck of pollen or dust.
    Pollen = 0,
    /// A leaf tumbling down from a crown.
    Leaf = 1,
    /// A blinking firefly.
    Firefly = 2,
}

/// The role of slot `slot`.
pub fn role_of(slot: usize) -> Role {
    if slot < POLLEN_COUNT {
        Role::Pollen
    } else if slot < POLLEN_COUNT + LEAF_COUNT {
        Role::Leaf
    } else {
        Role::Firefly
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Share of the pollen shown at a sun elevation (degrees): all of it in daylight, fading out as
/// the sun sets (0 below 1 degree under the horizon).
pub fn pollen_weight(sun_elevation_deg: f32) -> f32 {
    smoothstep(-1.0, 8.0, sun_elevation_deg)
}

/// Share of the fireflies shown at a sun elevation (degrees): none above 10 degrees, all from
/// 4 degrees down (dusk, twilight and night).
pub fn firefly_weight(sun_elevation_deg: f32) -> f32 {
    1.0 - smoothstep(4.0, 10.0, sun_elevation_deg)
}

/// Share of the leaf slots that release a leaf at a wind speed (m/s): a few in a breeze, all in
/// a strong wind.
pub fn leaf_weight(wind_m_s: f32) -> f32 {
    0.6 + 0.4 * smoothstep(2.0, 9.0, wind_m_s)
}

/// A tree crown leaves fall from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crown {
    /// Centre of the crown, world m.
    pub centre_m: Vec3,
    /// Horizontal radius, m.
    pub radius_m: f32,
    /// Height of the ground at the trunk, m.
    pub ground_y_m: f32,
}

/// Where particles may spawn: ground points (scatter feet) and tree crowns near the camera, plus
/// a coarse ground-height grid built from both.
#[derive(Clone, Debug, Default)]
pub struct AmbientAnchors {
    ground: Vec<Vec3>,
    crowns: Vec<Crown>,
    heights: BTreeMap<(i32, i32), f32>,
}

fn height_cell(x: f32, z: f32) -> (i32, i32) {
    (
        (x / HEIGHT_CELL_M).floor() as i32,
        (z / HEIGHT_CELL_M).floor() as i32,
    )
}

impl AmbientAnchors {
    /// Anchors from ground points and crowns (in a deterministic order: as given).
    pub fn new(ground: Vec<Vec3>, crowns: Vec<Crown>) -> Self {
        let ground: Vec<Vec3> = ground.into_iter().filter(|p| p.is_finite()).collect();
        let crowns: Vec<Crown> = crowns
            .into_iter()
            .filter(|c| c.centre_m.is_finite() && c.ground_y_m.is_finite() && c.radius_m > 0.0)
            .collect();
        // The lowest ground of each cell (tree anchors and scatter feet both sit on it).
        let mut heights: BTreeMap<(i32, i32), f32> = BTreeMap::new();
        let feet = ground.iter().copied().chain(
            crowns
                .iter()
                .map(|c| Vec3::new(c.centre_m.x, c.ground_y_m, c.centre_m.z)),
        );
        for p in feet {
            let h = heights.entry(height_cell(p.x, p.z)).or_insert(p.y);
            *h = h.min(p.y);
        }
        Self {
            ground,
            crowns,
            heights,
        }
    }

    /// Whether there is nothing to spawn on.
    pub fn is_empty(&self) -> bool {
        self.ground.is_empty() && self.crowns.is_empty()
    }

    /// Height of the ground near (`x`, `z`): the cell's, else the nearest filled neighbour's.
    pub fn ground_at(&self, x: f32, z: f32) -> Option<f32> {
        let (cx, cz) = height_cell(x, z);
        if let Some(&h) = self.heights.get(&(cx, cz)) {
            return Some(h);
        }
        (-1..=1)
            .flat_map(|dz| (-1..=1).map(move |dx| (cx + dx, cz + dz)))
            .find_map(|k| self.heights.get(&k).copied())
    }
}

/// One particle as the GPU draws it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleInstance {
    /// Position relative to the camera, m.
    pub rel_m: Vec3,
    /// Half size of the quad, m.
    pub half_size_m: f32,
    /// Linear colour: albedo of a leaf or mote, emission colour of a firefly.
    pub color: [f32; 3],
    /// Opacity of a leaf, brightness of a mote or a firefly, in `[0, 1]`.
    pub alpha: f32,
    /// Unit normal of a leaf's blade (unused by the round billboards).
    pub normal: Vec3,
    /// Rotation of a leaf within its plane, rad.
    pub angle_rad: f32,
    /// What it is.
    pub role: Role,
    /// How far it moved since the previous update, m (zero when it just spawned): the motion
    /// vector the temporal upscaler reprojects it with.
    pub step_m: Vec3,
}

/// What the sky and the weather do to the particles this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientConditions {
    /// Animation time, s (any monotonic clock).
    pub time_s: f64,
    /// Camera position, world m.
    pub camera_m: DVec3,
    /// Surface wind velocity (x, z), m/s.
    pub wind_m_s: Vec2,
    /// Elevation of the sun above the horizon, degrees.
    pub sun_elevation_deg: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    started: bool,
    generation: u32,
    born_s: f64,
    life_s: f32,
    /// Spawn point, world m (f64: worlds are kilometres wide).
    origin_m: DVec3,
    /// Distance the wind has carried it since it spawned, m.
    drift_m: Vec3,
    /// Whether this generation found an anchor (and passed its role's weight lottery).
    alive: bool,
    /// Ground under the spawn point, m (where a leaf lands).
    ground_y_m: f32,
}

fn hash(a: u32, b: u32, c: u32) -> u32 {
    let mut h =
        a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA6B) ^ c.wrapping_mul(0xC2B2_AE35);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

/// A number in `[0, 1)` from slot, generation and salt.
fn unit(slot: usize, generation: u32, salt: u32) -> f32 {
    (hash(slot as u32, generation, salt) >> 8) as f32 / (1u32 << 24) as f32
}

/// Leaf colours (linear albedo): olive, yellow-green, gold and russet.
const LEAF_PALETTE: [[f32; 3]; 4] = [
    [0.26, 0.30, 0.07],
    [0.40, 0.44, 0.10],
    [0.62, 0.42, 0.07],
    [0.50, 0.18, 0.05],
];
/// Pollen and dust (linear albedo): warm cream.
const POLLEN_COLOR: [f32; 3] = [1.0, 0.90, 0.66];
/// Firefly glow (linear): chartreuse gold.
const FIREFLY_COLOR: [f32; 3] = [0.78, 1.0, 0.22];

/// The particles and their recycling state.
#[derive(Clone, Debug)]
pub struct AmbientParticles {
    slots: Vec<Slot>,
    /// Generation and world position of each slot's particle at the previous update.
    prev: Vec<Option<(u32, DVec3)>>,
    last_s: Option<f64>,
    out: Vec<ParticleInstance>,
}

impl Default for AmbientParticles {
    fn default() -> Self {
        Self {
            slots: vec![Slot::default(); PARTICLE_COUNT],
            prev: vec![None; PARTICLE_COUNT],
            last_s: None,
            out: Vec::with_capacity(PARTICLE_COUNT),
        }
    }
}

impl AmbientParticles {
    /// Advances every slot to `c.time_s` and returns the visible particles (at most
    /// [`PARTICLE_COUNT`], in slot order).
    pub fn update(
        &mut self,
        c: &AmbientConditions,
        anchors: &AmbientAnchors,
    ) -> &[ParticleInstance] {
        let dt = self.last_s.map_or(0.0, |t| (c.time_s - t).clamp(0.0, 0.25)) as f32;
        self.last_s = Some(c.time_s);
        let weights = [
            pollen_weight(c.sun_elevation_deg),
            leaf_weight(c.wind_m_s.length()),
            firefly_weight(c.sun_elevation_deg),
        ];
        let wind = Vec3::new(c.wind_m_s.x, 0.0, c.wind_m_s.y);
        self.out.clear();
        for i in 0..PARTICLE_COUNT {
            let role = role_of(i);
            let mut s = self.slots[i];
            advance_slot(&mut s, i, c, anchors);
            // Only the time since it spawned carries it (frame-rate independent).
            let lived = dt.min((c.time_s - s.born_s).max(0.0) as f32);
            s.drift_m += wind * (lived * wind_share(role));
            self.slots[i] = s;
            let w = weights[role as usize];
            // Each slot shows only while its lottery number is under the role's weight, so the
            // count follows the weight smoothly without moving anybody.
            let shown = (s.alive && unit(i, s.generation, 7) < w)
                .then(|| particle(&s, i, role, c))
                .flatten();
            let Some(mut p) = shown else {
                self.prev[i] = None;
                continue;
            };
            let world = c.camera_m + p.rel_m.as_dvec3();
            if let Some((g, before)) = self.prev[i]
                && g == s.generation
            {
                p.step_m = (world - before).as_vec3();
            }
            self.prev[i] = Some((s.generation, world));
            self.out.push(p);
        }
        &self.out
    }
}

/// How strongly the wind carries a role.
fn wind_share(role: Role) -> f32 {
    match role {
        Role::Pollen => 0.7,
        Role::Leaf => 0.8,
        Role::Firefly => 0.1,
    }
}

/// Steps slot `i` through the generations that ended by `c.time_s`, respawning it when it ended
/// or strayed out of the volume.
fn advance_slot(s: &mut Slot, i: usize, c: &AmbientConditions, anchors: &AmbientAnchors) {
    let t = c.time_s;
    if !s.started || t < s.born_s {
        // A fresh start is staggered over a lifetime so the slots do not all turn over at once.
        s.started = true;
        s.generation = 0;
        s.life_s = life_of(role_of(i), i, 0);
        spawn(s, i, c.camera_m, anchors);
        s.born_s = t - f64::from(s.life_s * unit(i, 0, 11));
        return;
    }
    // Generations end on their own schedule (`born + life`), not on a frame.
    for step in 0..=MAX_CATCH_UP {
        if t < s.born_s + f64::from(s.life_s) {
            break;
        }
        s.generation = s.generation.wrapping_add(1);
        s.born_s = if step == MAX_CATCH_UP {
            t
        } else {
            s.born_s + f64::from(s.life_s)
        };
        s.life_s = life_of(role_of(i), i, s.generation);
        // A leaf's life is the length of its fall, known once it has spawned.
        spawn(s, i, c.camera_m, anchors);
    }
    let at = s.origin_m + s.drift_m.as_dvec3() - c.camera_m;
    if s.alive && at.x.hypot(at.z) > f64::from(respawn_radius(role_of(i))) {
        s.generation = s.generation.wrapping_add(1);
        s.born_s = t;
        s.life_s = life_of(role_of(i), i, s.generation);
        spawn(s, i, c.camera_m, anchors);
    }
}

/// Length of generation `g` of slot `i`, s.
fn life_of(role: Role, i: usize, g: u32) -> f32 {
    let u = unit(i, g, 1);
    match role {
        Role::Pollen => 7.0 + 7.0 * u,
        Role::Leaf => 6.0 + 8.0 * u,
        Role::Firefly => 6.0 + 6.0 * u,
    }
}

/// Picks the spawn point of the slot's current generation.
fn spawn(s: &mut Slot, i: usize, cam: DVec3, anchors: &AmbientAnchors) {
    let g = s.generation;
    let u = |salt| unit(i, g, salt);
    s.drift_m = Vec3::ZERO;
    s.alive = false;
    match role_of(i) {
        Role::Pollen => {
            // Near the camera (denser close by, where they are seen), 0.3 to 4 m above the
            // ground (or around the eyes).
            let r = POLLEN_RADIUS_M * u(2).powf(0.75);
            let a = u(3) * std::f32::consts::TAU;
            let x = cam.x + f64::from(r * a.cos());
            let z = cam.z + f64::from(r * a.sin());
            let ground = anchors
                .ground_at(x as f32, z as f32)
                .map_or(cam.y - 1.7, f64::from);
            s.origin_m = DVec3::new(x, ground + f64::from(0.3 + 3.7 * u(4)), z);
            s.ground_y_m = ground as f32;
            s.alive = true;
        }
        Role::Leaf => {
            let near: Vec<&Crown> = anchors
                .crowns
                .iter()
                .filter(|c| {
                    let d = c.centre_m.as_dvec3() - cam;
                    d.x.hypot(d.z) <= f64::from(VOLUME_RADIUS_M)
                })
                .collect();
            if near.is_empty() {
                return;
            }
            let c = near[((u(2) * near.len() as f32) as usize).min(near.len() - 1)];
            // In the lower half of the crown, where leaves break off and fall clear.
            let r = c.radius_m * 0.85 * u(3).sqrt();
            let a = u(4) * std::f32::consts::TAU;
            let y = c.centre_m.y - c.radius_m * 0.5 * u(5);
            s.origin_m =
                Vec3::new(c.centre_m.x + r * a.cos(), y, c.centre_m.z + r * a.sin()).as_dvec3();
            s.ground_y_m = c.ground_y_m;
            // The leaf lives as long as its fall takes (at 0.5 to 1.1 m/s, see `particle`).
            let fall_m_s = 0.5 + 0.6 * u(6);
            s.life_s = ((y - c.ground_y_m).max(0.5) / fall_m_s + 1.0).clamp(2.0, 40.0);
            s.alive = y > c.ground_y_m + 0.5;
        }
        Role::Firefly => {
            let near: Vec<Vec3> = anchors
                .ground
                .iter()
                .copied()
                .filter(|p| {
                    let d = p.as_dvec3() - cam;
                    d.x.hypot(d.z) <= f64::from(VOLUME_RADIUS_M)
                })
                .collect();
            if near.is_empty() {
                return;
            }
            let p = near[((u(2) * near.len() as f32) as usize).min(near.len() - 1)];
            let a = u(3) * std::f32::consts::TAU;
            let r = 1.5 * u(4);
            s.origin_m = DVec3::new(
                f64::from(p.x + r * a.cos()),
                f64::from(p.y + 0.3 + 2.2 * u(5) * u(5)),
                f64::from(p.z + r * a.sin()),
            );
            s.ground_y_m = p.y;
            s.alive = true;
        }
    }
}

/// The particle of slot `i` at `c.time_s`, or `None` when it is invisible.
fn particle(s: &Slot, i: usize, role: Role, c: &AmbientConditions) -> Option<ParticleInstance> {
    let g = s.generation;
    let u = |salt| unit(i, g, salt);
    let tau = (c.time_s - s.born_s).max(0.0) as f32;
    let life = s.life_s;
    let fade = smoothstep(0.0, 1.2, tau) * (1.0 - smoothstep(life - 1.5, life, tau));
    let phase = |salt| u(salt) * std::f32::consts::TAU;
    let base = (s.origin_m - c.camera_m).as_vec3() + s.drift_m;
    let mut p = ParticleInstance {
        rel_m: base,
        half_size_m: 0.0,
        color: POLLEN_COLOR,
        alpha: fade,
        normal: Vec3::Y,
        angle_rad: 0.0,
        role,
        step_m: Vec3::ZERO,
    };
    match role {
        Role::Pollen => {
            // A lazy curl and a slow rise in the warm air.
            let (w1, w2, w3) = (0.6 + 0.5 * u(20), 0.4 + 0.4 * u(21), 0.5 + 0.5 * u(22));
            p.rel_m += Vec3::new(
                0.35 * (tau * w1 + phase(23)).sin(),
                0.04 * tau + 0.15 * (tau * w2 + phase(24)).sin(),
                0.35 * (tau * w3 + phase(25)).cos(),
            );
            p.half_size_m = 0.01 + 0.005 * u(26);
        }
        Role::Leaf => {
            let fall_m_s = 0.5 + 0.6 * u(6);
            let drop = fall_m_s * tau;
            // A figure-eight sway across a heading of its own, rocking the blade with it.
            let w = 1.6 + 1.2 * u(20);
            let head = phase(21);
            let (sway, side) = ((tau * w).sin() * 0.45, (2.0 * tau * w).sin() * 0.18);
            let (hs, hc) = head.sin_cos();
            p.rel_m += Vec3::new(sway * hc - side * hs, -drop, sway * hs + side * hc);
            let y_abs = s.origin_m.y as f32 - drop;
            // It fades as it settles on the ground.
            p.alpha *= smoothstep(s.ground_y_m + 0.05, s.ground_y_m + 0.6, y_abs);
            let tilt = 1.1 * (tau * w + 0.6).cos() + 0.3 * (tau * 0.7 + phase(22)).sin();
            let az = head + tau * (0.8 + 1.6 * u(23));
            let (ts, tc) = tilt.sin_cos();
            p.normal = Vec3::new(ts * az.cos(), tc, ts * az.sin()).normalize_or(Vec3::Y);
            p.angle_rad = phase(24) + tau * (1.5 * u(25) - 0.75);
            p.half_size_m = 0.03 + 0.02 * u(26);
            p.color = LEAF_PALETTE[((u(27) * 4.0) as usize).min(3)];
        }
        Role::Firefly => {
            p.rel_m += Vec3::new(
                0.8 * (0.55 * tau + phase(20)).sin(),
                0.3 * (0.9 * tau + phase(21)).sin(),
                0.8 * (0.45 * tau + phase(22)).cos(),
            );
            // A soft glow between short bright flashes, each firefly at its own rhythm.
            let period = 1.4 + 2.2 * u(23);
            let flash = (std::f32::consts::TAU * tau / period + phase(24))
                .sin()
                .max(0.0);
            p.alpha *= 0.12 + 0.88 * flash.powi(6);
            p.half_size_m = 0.02 + 0.015 * u(25);
            p.color = FIREFLY_COLOR;
        }
    }
    (p.alpha > 1.0e-3 && p.rel_m.is_finite()).then_some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conditions(t: f64, sun: f32) -> AmbientConditions {
        AmbientConditions {
            time_s: t,
            camera_m: DVec3::new(1000.0, 52.0, -300.0),
            wind_m_s: Vec2::new(2.0, 0.5),
            sun_elevation_deg: sun,
        }
    }

    fn anchors() -> AmbientAnchors {
        let ground = (0..200)
            .map(|k| {
                let a = k as f32 * 0.7;
                let r = (k % 25) as f32;
                Vec3::new(1000.0 + r * a.cos(), 50.0, -300.0 + r * a.sin())
            })
            .collect();
        let crowns = (0..6)
            .map(|k| Crown {
                centre_m: Vec3::new(990.0 + 4.0 * k as f32, 58.0, -305.0),
                radius_m: 3.0,
                ground_y_m: 50.0,
            })
            .collect();
        AmbientAnchors::new(ground, crowns)
    }

    fn count(ps: &[ParticleInstance], role: Role) -> usize {
        ps.iter().filter(|p| p.role == role).count()
    }

    #[test]
    fn pollen_belongs_to_the_day_and_fireflies_to_dusk_and_night() {
        assert_eq!(pollen_weight(40.0), 1.0);
        assert_eq!(pollen_weight(-3.0), 0.0);
        assert!(pollen_weight(3.0) > 0.0 && pollen_weight(3.0) < 1.0);
        assert_eq!(firefly_weight(40.0), 0.0);
        assert_eq!(firefly_weight(10.0), 0.0);
        assert_eq!(firefly_weight(4.0), 1.0);
        assert_eq!(firefly_weight(-20.0), 1.0);
        // Both fall monotonically from night to noon and back.
        let e: Vec<f32> = (-10..40).map(|d| d as f32).collect();
        assert!(
            e.windows(2)
                .all(|w| pollen_weight(w[1]) >= pollen_weight(w[0]))
        );
        assert!(
            e.windows(2)
                .all(|w| firefly_weight(w[1]) <= firefly_weight(w[0]))
        );
        assert!(leaf_weight(12.0) > leaf_weight(1.0));
    }

    #[test]
    fn day_shows_motes_and_leaves_and_dusk_shows_fireflies() {
        let a = anchors();
        let mut p = AmbientParticles::default();
        let day = p.update(&conditions(100.0, 40.0), &a).to_vec();
        assert!(count(&day, Role::Pollen) > POLLEN_COUNT / 2);
        assert!(count(&day, Role::Leaf) > 20);
        assert_eq!(count(&day, Role::Firefly), 0);
        let mut p = AmbientParticles::default();
        let dusk = p.update(&conditions(100.0, 2.0), &a).to_vec();
        assert!(count(&dusk, Role::Firefly) > FIREFLY_COUNT / 2);
        assert!(count(&dusk, Role::Pollen) < count(&day, Role::Pollen) / 2);
        for f in dusk.iter().filter(|p| p.role == Role::Firefly) {
            // Above the ground of the anchors (y = 50, camera at 52) by 0.3 to about 3 m.
            let y = f.rel_m.y + 52.0;
            assert!((49.9..54.0).contains(&y), "{y}");
        }
    }

    #[test]
    fn placement_is_deterministic_bounded_and_independent_of_the_frame_rate() {
        let a = anchors();
        let (mut fast, mut slow) = (AmbientParticles::default(), AmbientParticles::default());
        let mut last = Vec::new();
        for k in 0..=240 {
            let c = conditions(50.0 + f64::from(k) / 60.0, 30.0);
            let f = fast.update(&c, &a).to_vec();
            assert!(f.len() <= PARTICLE_COUNT);
            for q in &f {
                assert!(q.rel_m.is_finite() && (0.0..=1.0).contains(&q.alpha));
                assert!(q.rel_m.x.hypot(q.rel_m.z) < RESPAWN_RADIUS_M + 2.0);
            }
            if k % 4 == 0 {
                last = slow.update(&c, &a).to_vec();
                assert_eq!(f.len(), last.len());
            }
        }
        // Same time, same spawn points and generations; only the wind drift integrates the
        // steps, so positions agree closely.
        let f = fast.update(&conditions(54.0, 30.0), &a).to_vec();
        assert_eq!(f.len(), last.len());
        for (x, y) in f.iter().zip(&last) {
            assert_eq!(x.role, y.role);
            assert!((x.rel_m - y.rel_m).length() < 0.05, "{x:?} {y:?}");
        }
        // A second run reproduces the first exactly.
        let mut again = AmbientParticles::default();
        for k in 0..=240 {
            again.update(&conditions(50.0 + f64::from(k) / 60.0, 30.0), &a);
        }
        assert_eq!(again.update(&conditions(54.0, 30.0), &a), &f[..]);
    }

    #[test]
    fn leaves_fall_from_the_crowns_and_fireflies_need_ground() {
        let mut p = AmbientParticles::default();
        let only_crowns = AmbientAnchors::new(Vec::new(), anchors().crowns.clone());
        let ps = p.update(&conditions(10.0, 1.0), &only_crowns).to_vec();
        for l in ps.iter().filter(|q| q.role == Role::Leaf) {
            let y = l.rel_m.y + 52.0;
            assert!(y > 50.0 && y < 59.5, "below the crown tops: {y}");
        }
        assert_eq!(
            count(&ps, Role::Firefly),
            0,
            "no ground anchors, no fireflies"
        );
        let mut p = AmbientParticles::default();
        let none = AmbientAnchors::default();
        let ps = p.update(&conditions(10.0, 30.0), &none).to_vec();
        assert_eq!(count(&ps, Role::Leaf), 0);
        assert!(count(&ps, Role::Pollen) > 0, "motes need no anchors");
    }

    #[test]
    fn a_teleported_camera_pulls_the_particles_along() {
        let a = anchors();
        let mut p = AmbientParticles::default();
        p.update(&conditions(10.0, 30.0), &a);
        let mut far = conditions(10.1, 30.0);
        far.camera_m.x += 500.0;
        let ps = p.update(&far, &a).to_vec();
        assert!(!ps.is_empty());
        for q in ps.iter().filter(|q| q.role == Role::Pollen) {
            assert!(q.rel_m.x.hypot(q.rel_m.z) <= POLLEN_RADIUS_M + 1.0);
        }
    }

    #[test]
    fn the_ground_grid_finds_neighbouring_cells() {
        let a = AmbientAnchors::new(vec![Vec3::new(1.0, 7.0, 1.0)], Vec::new());
        assert_eq!(a.ground_at(2.0, 2.0), Some(7.0));
        assert_eq!(a.ground_at(5.0, 2.0), Some(7.0));
        assert_eq!(a.ground_at(20.0, 2.0), None);
    }
}
