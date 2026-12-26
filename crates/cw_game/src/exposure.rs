//! What reaches the body from around it (R11 stage 3): shelter from roofs and walls, the wind and
//! the rain that are left, and the glow of fires.
//!
//! Shelter and glow come from the voxels alone, so a hut, an overhang and a cave count alike.
//! Fires that are no voxels (the hot machines) are handed in as [`HeatSource`]s.

use cw_core::consts::{BRICK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::BrickPos;
use cw_core::glam::{DVec3, IVec3, Vec3};
use cw_data::{ExposureData, MaterialRegistry, Phase};
use cw_voxel::{UnloadedPolicy, Voxel, VoxelWorld, raycast_with};

/// Ticks between two looks at the roofs, walls and fires around the body.
pub const LOOK_AROUND_INTERVAL_TICKS: u64 = 10;
/// Shelter above which one is under cover: no rain falls there.
pub const UNDER_COVER: f32 = 0.5;
/// Share of the shelter that a closed roof gives; closed walls give the rest. A roof alone is
/// cover, walls alone are not.
const ROOF_SHARE: f32 = 0.6;
/// Rays to the roof: how many at which angle from the zenith, degrees.
const ROOF_RAYS: [(u32, f32); 2] = [(1, 0.0), (8, 35.0)];
/// Level rays to the walls.
const WALL_RAYS: u32 = 12;
/// Stefan-Boltzmann constant, W/(m2 K4).
const STEFAN_BOLTZMANN: f64 = 5.670_374e-8;
/// Glowing area of the burning voxels of one brick at most: a face of the brick, m2.
const MAX_BRICK_GLOW_M2: f64 = 0.64;

/// The weather in the open where the player is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Weather {
    /// Wind near the ground, m/s.
    pub wind_m_s: f32,
    /// Rain (no snow, which brushes off), mm/h.
    pub rain_mm_h: f32,
}

/// Something hot that is not made of voxels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatSource {
    /// Middle of the glowing face, world metres.
    pub at_m: DVec3,
    /// Its temperature, K.
    pub temperature_k: f64,
    /// Its area, m2.
    pub area_m2: f64,
}

/// What the body is exposed to in a tick, with the shelter already taken off.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Exposure {
    /// Wind on the body, m/s.
    pub wind_m_s: f64,
    /// Rain on the body, mm/h.
    pub rain_mm_h: f64,
    /// Glow of the fires around it, W per m2 of the side that faces them.
    pub glow_w_m2: f64,
    /// Share of the body under water.
    pub immersion: f64,
}

impl Exposure {
    /// The `weather` that gets past a `shelter` of 0 to 1: under cover no rain, and wind in
    /// proportion to the openness.
    pub fn new(weather: Weather, shelter: f32, glow_w_m2: f64, immersion: f32) -> Self {
        let rain = if shelter > UNDER_COVER {
            0.0
        } else {
            weather.rain_mm_h.max(0.0)
        };
        let open = 1.0 - shelter.clamp(0.0, 1.0);
        Self {
            wind_m_s: f64::from(weather.wind_m_s.max(0.0) * open),
            rain_mm_h: f64::from(rain),
            glow_w_m2,
            immersion: f64::from(immersion.clamp(0.0, 1.0)),
        }
    }
}

/// Whether a voxel keeps the weather out: anything solid but leaves.
fn shelters(registry: &MaterialRegistry, v: Voxel) -> bool {
    registry
        .get(v.material())
        .is_some_and(|m| matches!(m.phase, Phase::Solid | Phase::Granular) && !m.canopy_permeable)
}

/// How sheltered `eye_m` is, 0 (open country) to 1 (a closed room, deep in a cave): roof over the
/// head and walls around, seen by a few rays.
pub fn shelter(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    x: &ExposureData,
    eye_m: DVec3,
) -> f32 {
    let blocked = |dir: Vec3, reach_m: f32| {
        let solid = |v| shelters(registry, v);
        let open = UnloadedPolicy::Air;
        raycast_with(world, eye_m.as_vec3(), dir, reach_m, solid, open).is_some()
    };
    let share = |count: u32, from_zenith_deg: f32, reach_m: f32| {
        let (out, up) = from_zenith_deg.to_radians().sin_cos();
        let hits = (0..count).filter(|i| {
            let (sin, cos) = (std::f32::consts::TAU * *i as f32 / count as f32).sin_cos();
            blocked(Vec3::new(out * cos, up, out * sin), reach_m)
        });
        hits.count() as f32
    };
    let rays: u32 = ROOF_RAYS.iter().map(|(count, _)| count).sum();
    let roof = ROOF_RAYS
        .iter()
        .map(|&(count, angle_deg)| share(count, angle_deg, x.roof_reach_m))
        .sum::<f32>()
        / rays as f32;
    let walls = share(WALL_RAYS, 90.0, x.wall_reach_m) / WALL_RAYS as f32;
    ROOF_SHARE * roof + (1.0 - ROOF_SHARE) * walls
}

/// The glow (W per m2 facing it) on a body with its middle at `at_m`: the burning voxels of the
/// world and `others`, as far as nothing solid stands between.
pub fn glow_w_m2(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    x: &ExposureData,
    others: &[HeatSource],
    at_m: DVec3,
) -> f64 {
    let mut sum = 0.0;
    let mut add = |s: &HeatSource| {
        let w_m2 = irradiance_w_m2(x, s, (s.at_m - at_m).length());
        if w_m2 > 0.0 && is_in_sight(world, registry, at_m, s) {
            sum += w_m2;
        }
    };
    for s in burning_near(world, x, at_m).iter().chain(others) {
        add(s);
    }
    sum
}

/// Irradiance of a source seen face on from `distance_m`: `sigma T^4` times the view factor
/// `A / (pi d^2 + A)`, faded out towards the reach of a fire.
fn irradiance_w_m2(x: &ExposureData, s: &HeatSource, distance_m: f64) -> f64 {
    let reach_m = f64::from(x.fire_reach_m);
    if s.temperature_k < f64::from(x.fire_min_k) || distance_m >= reach_m {
        return 0.0;
    }
    let view = s.area_m2 / (std::f64::consts::PI * distance_m * distance_m + s.area_m2);
    let fade = (1.0 - (distance_m / reach_m).powi(2)).powi(2);
    STEFAN_BOLTZMANN * s.temperature_k.powi(4) * view * fade
}

fn is_in_sight(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    from_m: DVec3,
    s: &HeatSource,
) -> bool {
    let to = s.at_m - from_m;
    // The source is not a point: what is this near to its middle belongs to it.
    let clear_m = to.length() - s.area_m2.sqrt().max(f64::from(VOXEL_SIZE_M));
    if clear_m <= 0.0 {
        return true;
    }
    let burning = |v: Voxel| v.state() & cw_voxel::BURNING_STATE_BIT != 0;
    let solid = |v: Voxel| !burning(v) && shelters(registry, v);
    let (from, dir) = (from_m.as_vec3(), to.as_vec3());
    raycast_with(world, from, dir, clear_m as f32, solid, UnloadedPolicy::Air).is_none()
}

/// The burning voxels within the reach of a fire, brick by brick.
fn burning_near(world: &VoxelWorld, x: &ExposureData, at_m: DVec3) -> Vec<HeatSource> {
    let voxel_m = f64::from(VOXEL_SIZE_M);
    let brick_m = voxel_m * f64::from(BRICK_SIZE);
    let reach = DVec3::splat(f64::from(x.fire_reach_m));
    let lo = ((at_m - reach) / brick_m).floor().as_ivec3();
    let hi = ((at_m + reach) / brick_m).floor().as_ivec3();
    let mut out = Vec::new();
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for bx in lo.x..=hi.x {
                let pos = BrickPos(IVec3::new(bx, y, z));
                let Some(brick) = world.brick_loaded(pos) else {
                    continue;
                };
                // Fire goes from voxel to voxel: a uniform brick (air, rock) does not burn.
                if brick.is_uniform().is_some() {
                    continue;
                }
                let (mut count, mut sum) = (0u32, IVec3::ZERO);
                for (local, v) in brick.iter() {
                    if !v.is_air() && v.state() & cw_voxel::BURNING_STATE_BIT != 0 {
                        count += 1;
                        sum += local.as_ivec3();
                    }
                }
                if count > 0 {
                    let middle = sum.as_dvec3() / f64::from(count) + 0.5;
                    let area_m2 = f64::from(count) * f64::from(x.burning_voxel_area_m2);
                    out.push(HeatSource {
                        at_m: (pos.origin().0.as_dvec3() + middle) * voxel_m,
                        temperature_k: f64::from(x.burning_voxel_k),
                        area_m2: area_m2.min(MAX_BRICK_GLOW_M2),
                    });
                }
            }
        }
    }
    out
}
