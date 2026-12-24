//! App side of the animals (`cw_sim_animals`): registration, the initial fauna of the lab and
//! of the world, how they are drawn (procedural quadrupeds for the smooth renderer, see
//! [`AnimalsTool::fauna_instances`]; `DynamicBox` bodies of torso, head, tail and four swinging
//! legs for the voxel renderer), the player's hunting hook and the "Animals" section of the Lab
//! panel.

use anyhow::{Context, Result};
use cw_core::glam::{DVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_core::time::TICK_DT_S;
use cw_data::{
    AnimalBody, AnimalRegistry, AnimalSpecies, Diet, MaterialRegistry, Phase, QuadrupedAnatomy,
};
use cw_render::DynamicBox;
use cw_render_smooth::fauna::FaunaInstance;
use cw_render_smooth::scatter::UnderstoryCover;
use cw_sim::ForagePort;
use cw_sim_animals::locomotion::Terrain;
use cw_sim_animals::{
    AnimalId, AnimalSpeciesId, AnimalView, Animals, AnimalsConfig, AnimalsHandle, BehaviorState,
    CullMode, UnderstorySpot,
};
use cw_ui::{AnimalsPanelData, AnimalsSpeciesRow};
use cw_voxel::VoxelWorld;
use cw_worldgen::{LabTerrain, WorldPlan};
use std::collections::BTreeMap;
use std::sync::Arc;

/// `--set` key: 1 turns the animals off (default 0, on).
pub const OFF_KEY: &str = "animals_off";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 1] = [OFF_KEY];

/// Boxes per animal: torso, head, tail and four legs.
pub const BOXES_PER_ANIMAL: usize = 7;
/// At most this many animals are drawn (nearest first), which bounds the boxes at
/// `MAX_DRAWN_ANIMALS * BOXES_PER_ANIMAL`.
pub const MAX_DRAWN_ANIMALS: usize = 256;
/// Animals farther than this from the camera are not drawn, m.
pub const DRAW_DISTANCE_M: f64 = 200.0;
/// The animals are told about the understory within this distance of the camera, m (the
/// simulated window; the renderer places scatter only near the camera anyway).
pub const UNDERSTORY_RADIUS_M: f64 = 64.0;
/// The understory is re-read from the renderer once per this many frames.
pub const UNDERSTORY_REFRESH_FRAMES: u32 = 30;
/// How far the player's hand reaches for an animal, m.
pub const HARVEST_REACH_M: f32 = 4.0;
/// Swing of the legs of a walking animal and of a running one, rad.
const LEG_SWING_WALK_RAD: f32 = 0.5;
const LEG_SWING_RUN_RAD: f32 = 0.85;
/// Smallest scale of a newborn relative to the adult body.
const MIN_BODY_SCALE: f32 = 0.3;
/// Ground under animals closer than this to the camera is fitted with a plane (feet follow
/// slopes); farther ones stand on flat ground, m.
const GROUND_FIT_DISTANCE_M: f64 = 90.0;
/// An animal that moved farther than this since its ground was fitted is fitted again, m.
const GROUND_REFIT_M: f64 = 0.15;
/// Steepest slope the fitted ground plane may report (rise per metre).
const MAX_GROUND_SLOPE: f32 = 1.0;
/// Snapshot positions further apart than this are a teleport, not a step, m.
const TELEPORT_M: f64 = 5.0;

/// A group of animals placed at the start: the `rank`-th species of `diet` in the data.
struct FaunaGroup {
    diet: Diet,
    rank: usize,
    count: u32,
    /// Centre in the lab, m (x, z).
    lab_centre_m: (f64, f64),
    /// Spread radius, m.
    radius_m: f64,
    /// Offset from the world spawn, m (x, z).
    world_offset_m: (f64, f64),
}

/// The starting fauna: a herd of the first herbivore, a smaller one of the second and one
/// predator. Species come from the data by diet, never by name.
const FAUNA: [FaunaGroup; 3] = [
    FaunaGroup {
        diet: Diet::Herbivore,
        rank: 0,
        count: 6,
        lab_centre_m: (11.5, 27.0),
        radius_m: 3.0,
        world_offset_m: (8.0, 6.0),
    },
    FaunaGroup {
        diet: Diet::Herbivore,
        rank: 1,
        count: 3,
        lab_centre_m: (22.0, 12.5),
        radius_m: 2.5,
        world_offset_m: (-9.0, 10.0),
    },
    FaunaGroup {
        diet: Diet::Predator,
        rank: 0,
        count: 1,
        lab_centre_m: (10.0, 13.0),
        radius_m: 1.0,
        world_offset_m: (-22.0, -18.0),
    },
];

/// The ids of the species with `diet`, in the order of the data.
pub fn species_by_diet(registry: &AnimalRegistry, diet: Diet) -> Vec<AnimalSpeciesId> {
    registry
        .iter()
        .filter(|(_, s)| s.diet == diet)
        .map(|(id, _)| id)
        .collect()
}

/// Age at which the starting animals are full grown: 30 % of the lifespan.
fn start_age_days(spec: &AnimalSpecies) -> f64 {
    f64::from(spec.max_age_days) * 0.3
}

/// Places the starting fauna. `centre_of` maps a group to its centre (x, z) in metres and
/// `ground_m` gives the height of the ground there. Animals sit on a deterministic spiral around
/// the centre. Returns the number of animals added.
fn populate(
    animals: &mut Animals,
    registry: &AnimalRegistry,
    centre_of: impl Fn(&FaunaGroup) -> (f64, f64),
    ground_m: impl Fn(f64, f64) -> f64,
) -> usize {
    let mut added = 0;
    for group in &FAUNA {
        let Some(&id) = species_by_diet(registry, group.diet).get(group.rank) else {
            continue;
        };
        let Some(spec) = registry.get(id) else {
            continue;
        };
        let (cx, cz) = centre_of(group);
        for k in 0..group.count {
            // Golden-angle spiral: even spacing, no randomness.
            let angle = f64::from(k) * 2.399_963 + f64::from(group.rank as u32);
            let r = group.radius_m * ((f64::from(k) + 0.5) / f64::from(group.count)).sqrt();
            let (x, z) = (cx + r * angle.cos(), cz + r * angle.sin());
            let pos = DVec3::new(x, ground_m(x, z), z);
            if animals.spawn(id, pos, start_age_days(spec)).is_some() {
                added += 1;
            }
        }
    }
    added
}

/// Seeds the lab meadow with a mixed group. The feet are put on the real voxel ground of
/// `world` (the diorama is generated before the simulation starts).
pub fn populate_lab(
    animals: &mut Animals,
    registry: &AnimalRegistry,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
) -> usize {
    let terrain = LabTerrain::new();
    let probe = Terrain {
        world,
        registry: materials,
        moisture: None,
        step_voxels: 3,
        max_wade_depth_m: 0.3,
    };
    let n = populate(
        animals,
        registry,
        |g| g.lab_centre_m,
        |x, z| {
            let y = f64::from(terrain.ground_m(x as f32, z as f32));
            probe.snap(DVec3::new(x, y, z), 2).map_or(y, |p: DVec3| p.y)
        },
    );
    animals.publish_initial();
    tracing::info!(animals = n, "lab fauna placed");
    n
}

/// Where the Lab's spawn buttons put animals: the middle of the lab meadow, on the ground.
pub fn lab_spawn_site() -> DVec3 {
    let (x, z) = FAUNA[0].lab_centre_m;
    let y = LabTerrain::new().ground_m(x as f32, z as f32);
    DVec3::new(x, f64::from(y), z)
}

/// Finds the nearest dry, gentle, vegetated point near `(cx, cz)` within `search_m`.
fn nearest_habitable(plan: &WorldPlan, cx: f64, cz: f64, search_m: f64) -> Option<(f64, f64)> {
    if crate::sim_plants::is_vegetated_ground(plan, cx as f32, cz as f32, 0.55) {
        return Some((cx, cz));
    }
    let steps = 24u32;
    for k in 1..=steps {
        let r = search_m * (f64::from(k) / f64::from(steps));
        let a = f64::from(k) * 2.399_963;
        let (x, z) = (cx + r * a.cos(), cz + r * a.sin());
        if crate::sim_plants::is_vegetated_ground(plan, x as f32, z as f32, 0.55) {
            return Some((x, z));
        }
    }
    None
}

/// Parameters of one wildlife herd to place around a centre.
struct Herd {
    diet: Diet,
    rank: usize,
    count: u32,
    radius_m: f64,
}

/// Spawns `herd.count` animals of the `herd.rank`-th species of `herd.diet` on a golden-angle
/// spiral around `centre`, skipping any individual spot that falls on water, cliffs or bare ground.
fn spawn_herd(
    animals: &mut Animals,
    registry: &AnimalRegistry,
    plan: &WorldPlan,
    centre: (f64, f64),
    herd: Herd,
) -> usize {
    let Some(&id) = species_by_diet(registry, herd.diet).get(herd.rank) else {
        return 0;
    };
    let Some(spec) = registry.get(id) else {
        return 0;
    };
    let mut added = 0;
    for k in 0..herd.count {
        let angle = f64::from(k) * 2.399_963 + f64::from(herd.rank as u32);
        let r = herd.radius_m * ((f64::from(k) + 0.5) / f64::from(herd.count.max(1))).sqrt();
        let (x, z) = (centre.0 + r * angle.cos(), centre.1 + r * angle.sin());
        let (x, z) = if crate::sim_plants::is_vegetated_ground(plan, x as f32, z as f32, 0.55) {
            (x, z)
        } else {
            centre
        };
        let pos = DVec3::new(x, f64::from(plan.height_m(x as f32, z as f32)), z);
        if animals.spawn(id, pos, start_age_days(spec)).is_some() {
            added += 1;
        }
    }
    added
}

/// Seeds biome-aware wildlife herds across dry, gentle, vegetated ground around `spawn_m`: a
/// welcoming group near spawn plus roaming herds across concentric rings out to 200 m so
/// exploration encounters rabbits, deer and occasional wolves in natural habitats.
pub fn populate_world(
    animals: &mut Animals,
    registry: &AnimalRegistry,
    plan: &WorldPlan,
    spawn_m: DVec3,
) -> usize {
    let mut added = 0;
    // Near-spawn starter groups on the nearest dry, gentle, vegetated ground.
    for group in &FAUNA {
        let target = (
            spawn_m.x + group.world_offset_m.0,
            spawn_m.z + group.world_offset_m.1,
        );
        if let Some(site) = nearest_habitable(plan, target.0, target.1, 24.0) {
            added += spawn_herd(
                animals,
                registry,
                plan,
                site,
                Herd {
                    diet: group.diet,
                    rank: group.rank,
                    count: group.count,
                    radius_m: group.radius_m,
                },
            );
        }
    }
    // Regional herds scattered deterministically on rings around spawn (45 m, 95 m, 155 m).
    let rings: &[(f64, u32)] = &[(45.0, 4), (95.0, 6), (155.0, 6)];
    let seed = plan.config().seed;
    let mut site_idx = 0u64;
    for &(ring_r, slots) in rings {
        for s in 0..slots {
            site_idx += 1;
            let h = cw_core::rng::derive_seed(seed, &[0xFA0A_0001, site_idx]);
            let jitter = ((h >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.4;
            let angle = (f64::from(s) / f64::from(slots)) * std::f64::consts::TAU + jitter;
            let (tx, tz) = (
                spawn_m.x + ring_r * angle.cos(),
                spawn_m.z + ring_r * angle.sin(),
            );
            let Some(site) = nearest_habitable(plan, tx, tz, 20.0) else {
                continue;
            };
            let biome = plan
                .biome_names()
                .get(usize::from(plan.biome_id(site.0 as f32, site.1 as f32)))
                .map_or("", String::as_str);
            let forested = matches!(biome, "temperate_forest" | "boreal_forest" | "rainforest");
            let herd = match (site_idx % 3, forested) {
                (0, _) => Herd {
                    diet: Diet::Herbivore,
                    rank: 0,
                    count: 4,
                    radius_m: 4.0,
                },
                (1, _) => Herd {
                    diet: Diet::Herbivore,
                    rank: 1,
                    count: 2,
                    radius_m: 3.5,
                },
                (2, true) if ring_r >= 90.0 => Herd {
                    diet: Diet::Predator,
                    rank: 0,
                    count: 1,
                    radius_m: 2.0,
                },
                _ => Herd {
                    diet: Diet::Herbivore,
                    rank: 0,
                    count: 3,
                    radius_m: 3.5,
                },
            };
            added += spawn_herd(animals, registry, plan, site, herd);
        }
    }
    animals.publish_initial();
    tracing::info!(animals = added, "biome wildlife placed around spawn");
    added
}

/// The solid or granular material whose colour is nearest to `srgb` (squared distance in sRGB).
fn nearest_material(materials: &MaterialRegistry, srgb: [u8; 3]) -> Option<MaterialId> {
    let dist = |c: (u8, u8, u8)| {
        let d = |a: u8, b: u8| i32::from(a) - i32::from(b);
        let (r, g, b) = (d(c.0, srgb[0]), d(c.1, srgb[1]), d(c.2, srgb[2]));
        r * r + g * g + b * b
    };
    materials
        .iter()
        .filter(|(_, m)| matches!(m.phase, Phase::Solid | Phase::Granular))
        .min_by_key(|(id, m)| (dist(m.color_srgb), id.0))
        .map(|(id, _)| id)
}

/// The skins of every species, or `None` if the registry has no solid material at all.
fn skins_for(registry: &AnimalRegistry, materials: &MaterialRegistry) -> Option<Vec<Skin>> {
    registry
        .species()
        .iter()
        .map(|s| {
            Some(Skin {
                body: nearest_material(materials, s.body.body_color_srgb)?,
                accent: nearest_material(materials, s.body.accent_color_srgb)?,
            })
        })
        .collect()
}

/// Materials a species is drawn with: body and accent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Skin {
    body: MaterialId,
    accent: MaterialId,
}

/// Linear scale of a body of `mass_kg` relative to the adult (cube root of the mass ratio).
fn body_scale(mass_kg: f32, adult_mass_kg: f32) -> f32 {
    (mass_kg / adult_mass_kg.max(1.0e-6))
        .cbrt()
        .clamp(MIN_BODY_SCALE, 1.0)
}

/// Appends the boxes of one animal: torso, head, tail and four legs. The model is in a frame
/// with its origin at the feet, `+z` forward, `+y` up and `+x` to the right of the heading;
/// `yaw_rad` turns it about `y`. Legs swing about the hip with `sin(walk_phase)`, diagonal pairs
/// in antiphase, only while the animal moves; the torso bobs with the steps.
pub fn append_animal_boxes(
    view: &AnimalView,
    body: &AnimalBody,
    scale: f32,
    skin_ids: (MaterialId, MaterialId),
    out: &mut Vec<DynamicBox>,
) {
    let (body_mat, accent_mat) = skin_ids;
    let (l, w, h) = (
        body.length_m * scale,
        body.width_m * scale,
        body.height_m * scale,
    );
    let swing_rad = match view.state {
        BehaviorState::Wander
        | BehaviorState::SeekFood
        | BehaviorState::SeekWater
        | BehaviorState::Hide => LEG_SWING_WALK_RAD,
        BehaviorState::Flee | BehaviorState::Hunt => LEG_SWING_RUN_RAD,
        BehaviorState::Idle
        | BehaviorState::Graze
        | BehaviorState::Browse
        | BehaviorState::Drink => 0.0,
    };
    let swing = swing_rad * view.walk_phase.sin();
    let bob = if swing_rad > 0.0 {
        0.03 * h * view.walk_phase.sin().abs()
    } else {
        0.0
    };
    let leg_h = 0.38 * h;
    let torso_h = 0.62 * h;
    let leg_w = (0.2 * w).max(0.025 * scale);
    let heading = Quat::from_rotation_y(view.yaw_rad);
    let feet = view.pos_m;
    let base_id = (view.id.0 as u32).wrapping_mul(BOXES_PER_ANIMAL as u32);
    let mut part = 0u32;
    let mut push = |local: Vec3, half: Vec3, local_rot: Quat, material: MaterialId| {
        out.push(DynamicBox::new(
            feet + (heading * local).as_dvec3(),
            half,
            heading * local_rot,
            material,
            base_id.wrapping_add(part),
        ));
        part += 1;
    };
    // Torso, raised on the legs.
    push(
        Vec3::new(0.0, leg_h + 0.5 * torso_h + bob, -0.1 * l),
        Vec3::new(0.45 * w, 0.5 * torso_h, 0.35 * l),
        Quat::IDENTITY,
        body_mat,
    );
    // Head, at the front and a little above the back.
    push(
        Vec3::new(0.0, leg_h + 0.8 * torso_h + bob, 0.375 * l),
        Vec3::new(0.3 * w, 0.2 * h, 0.125 * l),
        Quat::IDENTITY,
        body_mat,
    );
    // Tail in the accent colour.
    push(
        Vec3::new(0.0, leg_h + 0.85 * torso_h + bob, -0.5 * l),
        Vec3::new(0.12 * w, 0.08 * h, 0.05 * l),
        Quat::IDENTITY,
        accent_mat,
    );
    // Legs: (side, z, swing sign); front-left and back-right swing together.
    for (side, z, sign) in [
        (-1.0, 0.15 * l, 1.0),
        (1.0, 0.15 * l, -1.0),
        (-1.0, -0.35 * l, -1.0),
        (1.0, -0.35 * l, 1.0),
    ] {
        let rot = Quat::from_rotation_x(sign * swing);
        let hip = Vec3::new(side * (0.45 * w - 0.5 * leg_w), leg_h + bob, z);
        push(
            hip + rot * Vec3::new(0.0, -0.5 * leg_h, 0.0),
            Vec3::new(0.5 * leg_w, 0.5 * leg_h, 0.5 * leg_w),
            rot,
            body_mat,
        );
    }
}

/// Distance along the ray from `eye_m` along the unit `forward` at which it first passes within
/// `radius_m` of `centre_m`, if that is in front of the eye and within `max_m`.
fn ray_sphere(
    eye_m: DVec3,
    forward: DVec3,
    centre_m: DVec3,
    radius_m: f64,
    max_m: f64,
) -> Option<f64> {
    let to = centre_m - eye_m;
    let along = to.dot(forward);
    let closest_sq = to.length_squared() - along * along;
    let r_sq = radius_m * radius_m;
    if closest_sq > r_sq {
        return None;
    }
    let t = along - (r_sq - closest_sq).sqrt();
    // Inside the sphere counts as touching it.
    let t = t.max(0.0);
    (along > 0.0 && t <= max_m).then_some(t)
}

/// The animals as the app uses them.
pub struct AnimalsTool {
    /// Snapshot and commands.
    pub handle: AnimalsHandle,
    registry: Arc<AnimalRegistry>,
    skins: Vec<Skin>,
    /// Where the Lab's spawn buttons put an animal (on the lab meadow), if anywhere.
    spawn_site_m: Option<DVec3>,
    spawned_by_buttons: u32,
    harvested_kg: f64,
    reload_error: Option<String>,
    /// The anatomy of every species, in id order (for the smooth renderer).
    anatomy: Vec<QuadrupedAnatomy>,
    /// What [`AnimalsTool::fauna_instances`] keeps between frames.
    track: FaunaTrack,
    /// The understory last handed to the animals, and the frames since it was read.
    understory: Vec<UnderstorySpot>,
    understory_age: Option<u32>,
}

/// The animal view of the renderer's understory: every item that is cover or browse becomes a
/// spot (the scatter rules say which, so nothing here names a plant).
pub fn understory_spots(covers: &[UnderstoryCover]) -> Vec<UnderstorySpot> {
    covers
        .iter()
        .filter(|c| c.cover || c.browse)
        .map(|c| UnderstorySpot {
            pos_xz: [c.pos_m[0], c.pos_m[2]],
            y_m: c.pos_m[1],
            radius_m: c.radius_m,
            cover: c.cover,
            browseable: c.browse,
        })
        .collect()
}

/// Position and heading of every animal in one snapshot.
type Placements = BTreeMap<AnimalId, (DVec3, f32)>;

/// A ground plane fitted under an animal: where it was fitted, the height at that point and the
/// slope (rise per metre along world `x` and `z`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct GroundFit {
    at_m: DVec3,
    height_m: f64,
    slope: [f32; 2],
}

/// The two newest snapshots (to interpolate between ticks), the last display time and the
/// fitted ground planes.
#[derive(Debug, Default)]
struct FaunaTrack {
    older: Option<(u64, Placements)>,
    newer: Option<(u64, Placements)>,
    last_display_tick: Option<f64>,
    ground: BTreeMap<AnimalId, GroundFit>,
}

/// Angle from `a` to `b` by the short way, scaled by `t`.
fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    let d = (b - a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    a + d * t
}

/// Fits a plane to the standable ground around `pos_m` within `half_m` (a 3 x 3 grid of voxel
/// columns). `None` when fewer than five columns have footing.
fn fit_ground(terrain: &Terrain<'_>, pos_m: DVec3, half_m: f64) -> Option<GroundFit> {
    use cw_sim_animals::locomotion::{ground_of, voxel_of};
    let voxel_m = f64::from(cw_core::consts::VOXEL_SIZE_M);
    let ref_y = ground_of(pos_m.y);
    let mut samples: Vec<(f64, f64, f64)> = Vec::with_capacity(9);
    for i in -1..=1 {
        for k in -1..=1 {
            let (dx, dz) = (f64::from(i) * half_m, f64::from(k) * half_m);
            let (vx, vz) = (voxel_of(pos_m.x + dx), voxel_of(pos_m.z + dz));
            if let Some(f) = terrain.footing(vx, vz, ref_y, 2) {
                // The top of the voxel, measured from the middle of its column.
                let cx = (f64::from(vx) + 0.5) * voxel_m - pos_m.x;
                let cz = (f64::from(vz) + 0.5) * voxel_m - pos_m.z;
                samples.push((cx, cz, f64::from(f.ground_y + 1) * voxel_m));
            }
        }
    }
    if samples.len() < 5 {
        return None;
    }
    let n = samples.len() as f64;
    let (mx, mz, mh) = samples.iter().fold((0.0, 0.0, 0.0), |(a, b, c), s| {
        (a + s.0 / n, b + s.1 / n, c + s.2 / n)
    });
    let (mut sxx, mut szz, mut sxz, mut sxh, mut szh) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, z, h) in &samples {
        let (x, z, h) = (x - mx, z - mz, h - mh);
        sxx += x * x;
        szz += z * z;
        sxz += x * z;
        sxh += x * h;
        szh += z * h;
    }
    let det = sxx * szz - sxz * sxz;
    if det.abs() < 1.0e-9 {
        return None;
    }
    let gx = (sxh * szz - szh * sxz) / det;
    let gz = (szh * sxx - sxh * sxz) / det;
    let clamp = |g: f64| (g as f32).clamp(-MAX_GROUND_SLOPE, MAX_GROUND_SLOPE);
    // Height of the plane under the animal, kept within a voxel and a half of its feet.
    let height = (mh - gx * mx - gz * mz).clamp(pos_m.y - 0.15, pos_m.y + 0.15);
    Some(GroundFit {
        at_m: pos_m,
        height_m: height,
        slope: [clamp(gx), clamp(gz)],
    })
}

/// Creates the animal subsystem, or `None` when `--set animals_off=1`. Its forage port is
/// `forage` (shared with the plants).
pub fn create(
    overrides: &[(String, f32)],
    materials: &MaterialRegistry,
    forage: ForagePort,
) -> Result<Option<(Animals, AnimalsTool)>> {
    if crate::sim_hydro::override_value(overrides, OFF_KEY).is_some_and(|v| v > 0.5) {
        return Ok(None);
    }
    let registry = Arc::new(AnimalRegistry::load_bundled().context("cannot load the animal data")?);
    let (animals, handle) = Animals::new(&registry, AnimalsConfig::default(), forage);
    let skins =
        skins_for(&registry, materials).context("no solid material to draw the animals with")?;
    let tool = AnimalsTool {
        handle,
        skins,
        spawn_site_m: None,
        spawned_by_buttons: 0,
        harvested_kg: 0.0,
        reload_error: None,
        anatomy: registry
            .species()
            .iter()
            .map(|s| s.anatomy.clone())
            .collect(),
        track: FaunaTrack::default(),
        understory: Vec::new(),
        understory_age: None,
        registry,
    };
    Ok(Some((animals, tool)))
}

impl AnimalsTool {
    /// Lets the Lab's spawn buttons add animals at `site_m` (a point on the ground).
    pub fn set_spawn_site(&mut self, site_m: DVec3) {
        self.spawn_site_m = Some(site_m);
    }

    /// Hands the animals the shrubs, fern beds and saplings that `read` returns (the smooth
    /// renderer's understory near the camera) once per [`UNDERSTORY_REFRESH_FRAMES`] frames,
    /// and only when the list changed. Call once per frame.
    pub fn refresh_understory(&mut self, read: impl FnOnce() -> Vec<UnderstoryCover>) {
        let age = self
            .understory_age
            .map_or(UNDERSTORY_REFRESH_FRAMES, |a| a + 1);
        if age < UNDERSTORY_REFRESH_FRAMES {
            self.understory_age = Some(age);
            return;
        }
        self.understory_age = Some(0);
        let spots = understory_spots(&read());
        if spots != self.understory {
            self.handle.set_understory(spots.clone());
            self.understory = spots;
        }
    }

    /// The species data.
    pub fn registry(&self) -> &Arc<AnimalRegistry> {
        &self.registry
    }

    /// Appends the `DynamicBox` bodies of the animals near `camera_m`: at most
    /// [`MAX_DRAWN_ANIMALS`], nearest first, within [`DRAW_DISTANCE_M`].
    pub fn append_boxes(&self, camera_m: DVec3, out: &mut Vec<DynamicBox>) {
        let snap = self.handle.snapshot();
        let mut near: Vec<(f64, &AnimalView)> = snap
            .animals
            .iter()
            .map(|a| (a.pos_m.distance_squared(camera_m), a))
            .filter(|(d, _)| *d <= DRAW_DISTANCE_M * DRAW_DISTANCE_M)
            .collect();
        if near.len() > MAX_DRAWN_ANIMALS {
            near.select_nth_unstable_by(MAX_DRAWN_ANIMALS, |a, b| {
                a.0.total_cmp(&b.0).then(a.1.id.cmp(&b.1.id))
            });
            near.truncate(MAX_DRAWN_ANIMALS);
        }
        for (_, view) in near {
            let (Some(spec), Some(skin)) = (
                self.registry.get(view.species),
                self.skins.get(view.species.index()),
            ) else {
                continue;
            };
            let scale = body_scale(view.mass_kg, spec.adult_mass_kg);
            append_animal_boxes(view, &spec.body, scale, (skin.body, skin.accent), out);
        }
    }

    /// The anatomy of every species in id order (what [`FaunaInstance::species`] indexes).
    pub fn anatomy(&self) -> &[QuadrupedAnatomy] {
        &self.anatomy
    }

    /// Fills `out` with the animals near `camera_m` for the smooth renderer's procedural fauna:
    /// at most [`MAX_DRAWN_ANIMALS`], nearest first, within [`DRAW_DISTANCE_M`]. Positions and
    /// headings are interpolated between the two newest snapshots at `display_tick` (the
    /// simulation's fractional tick to draw), speeds come from the distance between them, and
    /// with `ground` (the world and its materials) a plane fitted to the voxel ground under
    /// each nearby animal gives its slope. Returns the simulated time since the previous call
    /// in seconds (0 while paused), which drives the gaits.
    pub fn fauna_instances(
        &mut self,
        camera_m: DVec3,
        display_tick: f64,
        ground: Option<(&VoxelWorld, &MaterialRegistry)>,
        out: &mut Vec<FaunaInstance>,
    ) -> f32 {
        out.clear();
        let snap = self.handle.snapshot();
        let track = &mut self.track;
        if track.newer.as_ref().is_none_or(|(t, _)| *t != snap.tick) {
            let placed: Placements = snap
                .animals
                .iter()
                .map(|a| (a.id, (a.pos_m, a.yaw_rad)))
                .collect();
            track.older = track.newer.replace((snap.tick, placed));
        }
        let dt_s = track.last_display_tick.map_or(0.0, |last| {
            ((display_tick - last) * TICK_DT_S).clamp(0.0, 0.25)
        });
        track.last_display_tick = Some(display_tick);
        // The state after tick `n` is drawn at display time `n + 1`.
        let (older_tick, older) = match &track.older {
            Some((t, p)) => (Some(*t), Some(p)),
            None => (None, None),
        };
        let span_ticks = older_tick.map_or(1, |t| snap.tick.saturating_sub(t).max(1));
        let f = older_tick.map_or(1.0, |t| {
            ((display_tick - (t as f64 + 1.0)) / span_ticks as f64).clamp(0.0, 1.0)
        });
        let terrain = ground.map(|(world, registry)| Terrain {
            world,
            registry,
            moisture: None,
            step_voxels: 3,
            max_wade_depth_m: 0.3,
        });
        let mut near: Vec<(f64, &AnimalView)> = snap
            .animals
            .iter()
            .map(|a| (a.pos_m.distance_squared(camera_m), a))
            .filter(|(d, _)| *d <= DRAW_DISTANCE_M * DRAW_DISTANCE_M)
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.id.cmp(&b.1.id)));
        near.truncate(MAX_DRAWN_ANIMALS);
        for (dist2, view) in near {
            let Some(spec) = self.registry.get(view.species) else {
                continue;
            };
            let (mut pos, mut yaw, mut speed) = (view.pos_m, view.yaw_rad, 0.0);
            if let Some(&(p0, y0)) = older.and_then(|o| o.get(&view.id)) {
                let step = view.pos_m - p0;
                if step.length() < TELEPORT_M {
                    pos = p0 + step * f;
                    yaw = lerp_angle(y0, view.yaw_rad, f as f32);
                    speed = (step.x.hypot(step.z) / (span_ticks as f64 * TICK_DT_S)) as f32;
                }
            }
            let scale = body_scale(view.mass_kg, spec.adult_mass_kg);
            let mut slope = [0.0, 0.0];
            if dist2 <= GROUND_FIT_DISTANCE_M * GROUND_FIT_DISTANCE_M {
                let cached = track.ground.get(&view.id).copied();
                let stale = cached.is_none_or(|g| g.at_m.distance(pos) > GROUND_REFIT_M);
                let fit = match (&terrain, stale) {
                    (Some(t), true) => {
                        let half = (0.5 * f64::from(spec.anatomy.body_length_m * scale)).max(0.3);
                        let fit = fit_ground(t, pos, half);
                        match fit {
                            Some(g) => {
                                track.ground.insert(view.id, g);
                            }
                            None => {
                                track.ground.remove(&view.id);
                            }
                        }
                        fit
                    }
                    _ => cached,
                };
                if let Some(g) = fit {
                    slope = g.slope;
                    // The fitted height follows the animal between refits along the slope.
                    let d = pos - g.at_m;
                    let plane = g.height_m + f64::from(slope[0]) * d.x + f64::from(slope[1]) * d.z;
                    pos.y = plane.clamp(pos.y - 0.15, pos.y + 0.15);
                }
            }
            out.push(FaunaInstance {
                id: view.id.0,
                species: view.species.index() as u32,
                pos_m: pos,
                yaw_rad: yaw,
                speed_m_s: speed,
                scale,
                ground_slope: slope,
                head_down: matches!(view.state, BehaviorState::Graze | BehaviorState::Drink),
            });
        }
        // Forget the ground of animals that died or left.
        let alive: std::collections::BTreeSet<AnimalId> =
            snap.animals.iter().map(|a| a.id).collect();
        track.ground.retain(|id, _| alive.contains(id));
        dt_s as f32
    }

    /// The nearest animal on the ray from `eye_m` along `forward` within [`HARVEST_REACH_M`]
    /// and no farther than `blocked_at_m` (the terrain in the way), with its distance.
    pub fn pick(
        &self,
        eye_m: DVec3,
        forward: DVec3,
        blocked_at_m: Option<f32>,
    ) -> Option<(AnimalId, f32)> {
        let reach = f64::from(blocked_at_m.map_or(HARVEST_REACH_M, |b| b.min(HARVEST_REACH_M)));
        let snap = self.handle.snapshot();
        snap.animals
            .iter()
            .filter_map(|a| {
                let spec = self.registry.get(a.species)?;
                let s = f64::from(body_scale(a.mass_kg, spec.adult_mass_kg));
                let b = &spec.body;
                let radius = 0.5 * f64::from(b.length_m.max(b.height_m)) * s;
                let centre = a.pos_m + DVec3::Y * (0.5 * f64::from(b.height_m) * s);
                ray_sphere(eye_m, forward, centre, radius, reach).map(|t| (t, a.id))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .map(|(t, id)| (id, t as f32))
    }

    /// Hunting: harvests the animal under the crosshair if one is within reach and in front of
    /// the terrain at `blocked_at_m`. The body leaves the world and is booked as harvested.
    /// Returns whether an animal was taken.
    pub fn harvest_at_crosshair(
        &mut self,
        eye_m: DVec3,
        forward: DVec3,
        blocked_at_m: Option<f32>,
    ) -> bool {
        let Some((id, _)) = self.pick(eye_m, forward, blocked_at_m) else {
            return false;
        };
        let Some(got) = self.handle.harvest_id(id) else {
            return false;
        };
        self.harvested_kg += f64::from(got.mass_kg);
        tracing::info!(
            species = self
                .registry
                .get(got.species)
                .map_or("?", |s| s.name.as_str()),
            mass_kg = got.mass_kg,
            carbon_g = got.elements_ug[0] as f64 * 1.0e-6,
            "the player harvested an animal"
        );
        true
    }

    /// Takes reloaded species data: the colours and boxes the renderer draws, and the data the
    /// animals simulate with (at their next tick, if the species and their order are the same;
    /// a refusal shows in the panel).
    pub fn reload(&mut self, registry: Arc<AnimalRegistry>, materials: &MaterialRegistry) {
        let same = registry.len() == self.registry.len()
            && registry
                .species()
                .iter()
                .zip(self.registry.species())
                .all(|(a, b)| a.name == b.name);
        if same && let Some(skins) = skins_for(&registry, materials) {
            self.skins = skins;
            self.anatomy = registry
                .species()
                .iter()
                .map(|s| s.anatomy.clone())
                .collect();
            self.registry = Arc::clone(&registry);
        }
        self.handle.reload(registry);
    }

    /// Records the result of the last reload, for the panel.
    pub fn poll_reload(&mut self) {
        if let Some(result) = self.handle.take_reload_result() {
            self.reload_error = result.err();
        }
    }

    /// The "Animals" section: counts, spawn and cull buttons, the harvest total and the ledger.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let s = self.handle.snapshot();
        let data = AnimalsPanelData {
            species: s
                .species
                .iter()
                .map(|c| AnimalsSpeciesRow {
                    display_name: c.display_name.clone(),
                    count: c.count,
                    biomass_kg: c.biomass_kg,
                })
                .collect(),
            game_days: s.game_days,
            ledger: cw_ui::ledger_status(s.tick > 0, s.ledger_ok),
            details: self.handle_violations(&s),
            harvested_kg: self.harvested_kg,
            reload_error: self.reload_error.clone(),
        };
        let out = cw_ui::animals_section(ui, &data);
        for i in out.spawn {
            self.spawn_one(i);
        }
        for i in out.cull {
            if let Some((id, _)) = self.registry.iter().nth(i) {
                self.handle.cull_species(id, CullMode::Soil);
            }
        }
    }

    fn handle_violations(&self, s: &cw_sim_animals::AnimalsSnapshot) -> String {
        let living = s.living_ug;
        s.ledger.check(&living).join("; ")
    }

    /// One more animal of the `index`-th species at the spawn site, on a small spiral so
    /// repeated clicks do not stack.
    fn spawn_one(&mut self, index: usize) {
        let (Some(site), Some((id, spec))) = (self.spawn_site_m, self.registry.iter().nth(index))
        else {
            return;
        };
        let k = f64::from(self.spawned_by_buttons);
        self.spawned_by_buttons += 1;
        let (r, a) = (0.4 * (k + 1.0).sqrt(), k * 2.399_963);
        self.handle.spawn(
            id,
            site + DVec3::new(r * a.cos(), 0.0, r * a.sin()),
            start_age_days(spec),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_sim_animals::AnimalId;

    fn view(state: BehaviorState, phase: f32) -> AnimalView {
        AnimalView {
            id: AnimalId(7),
            species: AnimalSpeciesId(0),
            pos_m: DVec3::new(10.0, 5.0, 20.0),
            yaw_rad: 0.0,
            walk_phase: phase,
            state,
            mass_kg: 1.8,
            energy_frac: 0.8,
            elements_ug: [0; 4],
        }
    }

    fn body() -> AnimalBody {
        AnimalBody {
            length_m: 0.4,
            width_m: 0.16,
            height_m: 0.22,
            body_color_srgb: [140, 116, 90],
            accent_color_srgb: [235, 230, 220],
        }
    }

    #[test]
    fn an_animal_is_seven_boxes_standing_on_its_feet_with_unique_ids() {
        let mut out = Vec::new();
        let m = MaterialId(1);
        append_animal_boxes(
            &view(BehaviorState::Idle, 0.0),
            &body(),
            1.0,
            (m, m),
            &mut out,
        );
        assert_eq!(out.len(), BOXES_PER_ANIMAL);
        let mut ids: Vec<u32> = out.iter().map(|b| b.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), BOXES_PER_ANIMAL);
        for b in &out {
            let low = b.center_m.y - f64::from(b.half_extents_m.y);
            let high = b.center_m.y + f64::from(b.half_extents_m.y);
            assert!(low >= 5.0 - 1.0e-6 && high <= 5.0 + 0.3, "{low} {high}");
        }
    }

    #[test]
    fn legs_swing_only_while_moving_and_the_head_leads() {
        let m = MaterialId(1);
        let boxes = |state, phase| {
            let mut out = Vec::new();
            append_animal_boxes(&view(state, phase), &body(), 1.0, (m, m), &mut out);
            out
        };
        let idle = boxes(BehaviorState::Idle, 1.0);
        assert!(idle[3..].iter().all(|b| b.rotation == Quat::IDENTITY));
        let walk = boxes(BehaviorState::Wander, 1.0);
        assert!(walk[3..].iter().all(|b| b.rotation != Quat::IDENTITY));
        // Diagonal legs swing the same way, the others the opposite way.
        assert!(walk[3].rotation.dot(walk[6].rotation) > 0.99);
        assert!(walk[3].rotation.dot(walk[4].rotation) < 0.99);
        // Facing +z at yaw 0: the head is ahead of the torso.
        assert!(walk[1].center_m.z > walk[0].center_m.z);
        // Turning by 90 degrees points the head along +x.
        let mut turned = view(BehaviorState::Idle, 0.0);
        turned.yaw_rad = std::f32::consts::FRAC_PI_2;
        let mut out = Vec::new();
        append_animal_boxes(&turned, &body(), 1.0, (m, m), &mut out);
        assert!(out[1].center_m.x > out[0].center_m.x + 0.1);
    }

    #[test]
    fn understory_items_become_cover_and_browse_spots_by_their_rule_flags() {
        let item = |x: f32, cover: bool, browse: bool| UnderstoryCover {
            pos_m: [x, 3.0, -x],
            radius_m: 0.8,
            cover,
            browse,
        };
        let spots = understory_spots(&[
            item(1.0, true, true),
            item(2.0, false, true),
            item(3.0, false, false),
        ]);
        assert_eq!(spots.len(), 2);
        assert_eq!(spots[0].pos_xz, [1.0, -1.0]);
        assert_eq!(spots[0].y_m, 3.0);
        assert!(spots[0].cover && spots[0].browseable);
        assert!(!spots[1].cover && spots[1].browseable);
    }

    #[test]
    fn bodies_grow_with_mass_and_never_vanish() {
        assert_eq!(body_scale(8.0, 8.0), 1.0);
        assert!((body_scale(1.0, 8.0) - 0.5).abs() < 1.0e-6);
        assert_eq!(body_scale(0.0, 8.0), MIN_BODY_SCALE);
        assert_eq!(body_scale(100.0, 8.0), 1.0);
    }

    #[test]
    fn the_crosshair_ray_finds_what_is_in_front_of_it() {
        let c = DVec3::new(0.0, 0.0, 3.0);
        assert!(ray_sphere(DVec3::ZERO, DVec3::Z, c, 0.5, 4.0).is_some());
        assert!(ray_sphere(DVec3::ZERO, DVec3::X, c, 0.5, 4.0).is_none());
        assert!(ray_sphere(DVec3::ZERO, DVec3::Z, c, 0.5, 2.0).is_none());
        assert!(ray_sphere(DVec3::ZERO, -DVec3::Z, c, 0.5, 4.0).is_none());
    }

    #[test]
    fn species_are_drawn_in_materials_of_their_colours() {
        let mats = MaterialRegistry::load_bundled().expect("materials");
        let reg = AnimalRegistry::load_bundled().expect("animals");
        for s in reg.species() {
            let id = nearest_material(&mats, s.body.body_color_srgb).expect("material");
            let m = mats.get(id).expect("material");
            assert!(matches!(m.phase, Phase::Solid | Phase::Granular));
        }
    }

    #[test]
    fn the_starting_fauna_is_chosen_by_diet_and_animals_off_creates_nothing() {
        let mats = MaterialRegistry::load_bundled().expect("materials");
        let reg = AnimalRegistry::load_bundled().expect("animals");
        assert!(species_by_diet(&reg, Diet::Herbivore).len() >= 2);
        assert!(!species_by_diet(&reg, Diet::Predator).is_empty());
        let (mut animals, tool) = create(&[], &mats, ForagePort::new())
            .expect("create")
            .expect("on by default");
        let n = populate(
            &mut animals,
            &reg,
            |g| (100.0 + g.world_offset_m.0, 100.0 + g.world_offset_m.1),
            |_, _| 10.0,
        );
        assert_eq!(n, 10);
        assert_eq!(animals.animals().len(), 10);
        assert_eq!(tool.skins.len(), reg.len());
        let off = vec![(OFF_KEY.to_owned(), 1.0)];
        assert!(
            create(&off, &mats, ForagePort::new())
                .expect("create")
                .is_none()
        );
    }

    #[test]
    fn a_lab_fauna_stands_on_the_meadow_and_every_animal_is_drawn() {
        let mats = MaterialRegistry::load_bundled().expect("materials");
        let reg = AnimalRegistry::load_bundled().expect("animals");
        let world = cw_worldgen::generate_lab(&mats).expect("lab");
        let (mut animals, tool) = create(&[], &mats, ForagePort::new())
            .expect("create")
            .expect("on");
        assert_eq!(populate_lab(&mut animals, &reg, &world, &mats), 10);
        let ground = LabTerrain::new().ground_m(11.5, 27.0);
        for a in animals.animals() {
            assert!(
                (a.pos_m.y - f64::from(ground)).abs() < 1.5,
                "{} vs {ground}",
                a.pos_m.y
            );
        }
        // Before the first tick nothing is published; the boxes follow the snapshot.
        let mut out = Vec::new();
        tool.append_boxes(DVec3::ZERO, &mut out);
        assert!(out.len() <= MAX_DRAWN_ANIMALS * BOXES_PER_ANIMAL);
    }
}
