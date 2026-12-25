//! Opening or creating a world save, the cached world plan, spawn and benchmark flight paths.

use anyhow::{Context, Result, anyhow};
use cw_core::glam::DVec3;
use cw_data::MaterialRegistry;
use cw_persist::{SaveMeta, WorldSave};
use cw_render::FarTerrainData;
use cw_worldgen::{PlanChunkSource, WorldConfig, WorldPlan, WorldgenData};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Default save directory.
pub const DEFAULT_WORLD_DIR: &str = "saves/default";
/// File name of the cached plan inside a save directory.
const PLAN_FILE: &str = "plan.bin";
/// Radius around the world centre searched for the spawn point, in metres.
const SPAWN_SEARCH_RADIUS_M: f32 = 200.0;
/// Height above the highest point of the spawn area, in metres.
const SPAWN_HEIGHT_M: f64 = 20.0;
/// Length of the benchmark flight in metres.
pub const FLIGHT_LENGTH_M: f64 = 2000.0;
/// Cruise speed of the benchmark flight in m/s.
pub const FLIGHT_SPEED_M_S: f64 = 50.0;
/// Height above the terrain during the benchmark flight in metres.
pub const FLIGHT_HEIGHT_M: f64 = 40.0;
/// Fixed time step of the benchmark flight in seconds (the flight is a function of the frame
/// number, not of wall time, so runs are comparable).
pub const FLIGHT_DT_S: f64 = 1.0 / 60.0;

/// Everything needed to run in a persistent world.
pub struct WorldSetup {
    /// The world configuration (from `meta.ron`).
    pub config: WorldConfig,
    /// The cached plan.
    pub plan: Arc<WorldPlan>,
    /// The chunk generator.
    pub source: Arc<PlanChunkSource>,
    /// The open save.
    pub save: Arc<WorldSave>,
    /// Whether the save was created by this call.
    pub created: bool,
    /// Seconds spent obtaining the plan (load or generate).
    pub plan_s: f64,
    /// Whether the plan was generated (not loaded from the cache).
    pub plan_generated: bool,
    /// Seconds spent building the chunk generator.
    pub source_s: f64,
}

fn config_to_value(config: &WorldConfig) -> Result<ron::Value> {
    let text = ron::to_string(config).context("cannot serialise the world config")?;
    ron::from_str::<ron::Value>(&text).context("cannot parse the world config as a RON value")
}

/// Opens the save in `dir`, or creates it (with `seed`, default 1) if it does not exist yet.
/// The plan is cached at `<dir>/plan.bin` and regenerated if it is missing, unreadable or was
/// made for a different configuration.
pub fn open_or_create(
    dir: &Path,
    seed: Option<u64>,
    registry: &MaterialRegistry,
    base_config: WorldConfig,
) -> Result<WorldSetup> {
    let data = WorldgenData::load_bundled(registry).context("cannot load worldgen data")?;
    let (save, config, created) = if dir.join("meta.ron").exists() {
        let save = WorldSave::open(dir, registry)
            .with_context(|| format!("cannot open the world in {}", dir.display()))?;
        let config: WorldConfig = save.meta().world_config.into_rust().map_err(|e| {
            anyhow!(
                "{}: world config in meta.ron is invalid: {e}",
                dir.display()
            )
        })?;
        if let Some(seed) = seed
            && seed != config.seed
        {
            tracing::warn!(
                requested = seed,
                existing = config.seed,
                "--seed is ignored: the world already exists"
            );
        }
        (save, config, false)
    } else {
        let config = WorldConfig {
            seed: seed.unwrap_or(base_config.seed),
            ..base_config
        };
        config.validate().context("invalid world config")?;
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        let save = WorldSave::create(dir, SaveMeta::new(config_to_value(&config)?), registry)
            .with_context(|| format!("cannot create the world in {}", dir.display()))?;
        tracing::info!(dir = %dir.display(), seed = config.seed, "created a new world");
        (save, config, true)
    };

    let plan_path = dir.join(PLAN_FILE);
    let started = Instant::now();
    let cached = plan_path
        .exists()
        .then(|| WorldPlan::load(&plan_path))
        .and_then(|r| {
            r.map_err(|e| tracing::warn!(error = %e, "cannot read the cached plan; regenerating"))
                .ok()
        })
        .filter(|p| {
            let ok = p.config().hash() == config.hash();
            if !ok {
                tracing::warn!("the cached plan belongs to another configuration; regenerating");
            }
            ok
        });
    let (plan, plan_generated) = match cached {
        Some(plan) => (plan, false),
        None => {
            tracing::info!("generating the world plan (cached afterwards)");
            let plan = WorldPlan::generate(&config, registry, &data)
                .context("cannot generate the world plan")?;
            plan.save(&plan_path)
                .with_context(|| format!("cannot write {}", plan_path.display()))?;
            (plan, true)
        }
    };
    let plan_s = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let plan = Arc::new(plan);
    let source = Arc::new(
        PlanChunkSource::new(plan.clone(), registry, &data)
            .context("cannot build the chunk generator")?,
    );
    Ok(WorldSetup {
        config,
        plan,
        source,
        save: Arc::new(save),
        created,
        plan_s,
        plan_generated,
        source_s: started.elapsed().as_secs_f64(),
    })
}

/// The height-field maps the renderer draws unloaded and distant terrain from.
pub fn far_terrain(setup: &WorldSetup) -> FarTerrainData {
    let plan = &setup.plan;
    let grids = setup.source.far_grids();
    FarTerrainData {
        cells: plan.cells(),
        cell_m: plan.config().plan_cell_m,
        height_m: plan.height_grid().data.clone(),
        water_level_m: plan.water_grid().data.clone(),
        surface_material: grids.surface_material,
        ground_material: grids.ground_material,
        water_material: setup.source.water_material().0,
        canopy_height_m: grids.canopy_height_m,
    }
}

/// The chunk generator's ground surface (plan height, cliff terraces and detail), which the
/// smooth renderer's finest far ring follows so the distant silhouette matches the voxels.
pub struct GeneratorSurface(pub Arc<PlanChunkSource>);

impl std::fmt::Debug for GeneratorSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GeneratorSurface")
    }
}

impl cw_render_smooth::SurfaceSampler for GeneratorSurface {
    fn surface_height_m(&self, x_m: f32, z_m: f32) -> f32 {
        self.0.surface_height_m(x_m, z_m)
    }
}

/// Terrain or water surface height in metres at world (x, z).
pub fn surface_m(plan: &WorldPlan, x: f64, z: f64) -> f64 {
    let (x, z) = (x as f32, z as f32);
    let h = plan.height_m(x, z);
    let w = plan.water_level_m(x, z);
    f64::from(if w.is_nan() { h } else { h.max(w) })
}

/// Where a new world is entered: [`find_spawn_ground`], 20 m up (the free camera).
pub fn find_spawn(plan: &WorldPlan) -> DVec3 {
    find_spawn_ground(plan) + DVec3::new(0.0, SPAWN_HEIGHT_M, 0.0)
}

/// The spawn point of a player on the ground: the highest land within 200 m of the world centre
/// (the search widens until it finds land above sea level). Dry (above the sea by more than
/// 2 m in the plan's height field), solid and open to the sky by construction, and
/// deterministic: it depends on the plan only. The body settles on the real surface once the
/// chunks have loaded.
pub fn find_spawn_ground(plan: &WorldPlan) -> DVec3 {
    let cfg = plan.config();
    let (cx, cz) = (cfg.size_m.0 * 0.5, cfg.size_m.1 * 0.5);
    let step = (cfg.plan_cell_m * 2.0).max(1.0);
    let mut radius = SPAWN_SEARCH_RADIUS_M;
    loop {
        let mut best = (f32::MIN, cx, cz);
        let n = (radius / step) as i32;
        for j in -n..=n {
            for i in -n..=n {
                let (dx, dz) = (i as f32 * step, j as f32 * step);
                if dx * dx + dz * dz > radius * radius {
                    continue;
                }
                let (x, z) = (cx + dx, cz + dz);
                if x < 0.0 || z < 0.0 || x >= cfg.size_m.0 || z >= cfg.size_m.1 {
                    continue;
                }
                let h = plan.height_m(x, z);
                if h > best.0 {
                    best = (h, x, z);
                }
            }
        }
        let land = best.0 > cfg.sea_level_m + 2.0;
        if land || radius > cfg.size_m.0.max(cfg.size_m.1) {
            let ground = f64::from(best.0.max(cfg.sea_level_m));
            return DVec3::new(f64::from(best.1), ground, f64::from(best.2));
        }
        radius *= 2.0;
    }
}

/// A straight benchmark flight.
#[derive(Clone, Copy, Debug)]
pub struct Flight {
    /// Start (x, z) in metres.
    pub start_xz: (f64, f64),
    /// Unit direction in the xz plane.
    pub dir_xz: (f64, f64),
}

/// Picks a 2 km straight line through `spawn` (the best of the four axis directions by land
/// fraction), kept inside the world.
pub fn plan_flight(plan: &WorldPlan, spawn: DVec3) -> Flight {
    let cfg = plan.config();
    let (sx, sz) = (f64::from(cfg.size_m.0), f64::from(cfg.size_m.1));
    let margin = 100.0;
    let mut best = (
        -1.0,
        Flight {
            start_xz: (spawn.x, spawn.z),
            dir_xz: (1.0, 0.0),
        },
    );
    for dir in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        // Centre the line on the spawn, then shift it into the world.
        let mut start = (
            spawn.x - dir.0 * FLIGHT_LENGTH_M * 0.5,
            spawn.z - dir.1 * FLIGHT_LENGTH_M * 0.5,
        );
        let end = (
            start.0 + dir.0 * FLIGHT_LENGTH_M,
            start.1 + dir.1 * FLIGHT_LENGTH_M,
        );
        // Clamp each axis independently.
        for (s, e, size, d) in [
            (&mut start.0, end.0, sx, dir.0),
            (&mut start.1, end.1, sz, dir.1),
        ] {
            let (lo, hi) = (s.min(e), s.max(e));
            if d != 0.0 {
                if lo < margin {
                    *s += margin - lo;
                } else if hi > size - margin {
                    *s -= hi - (size - margin);
                }
            }
        }
        let n = 100;
        let land = (0..n)
            .filter(|i| {
                let t = f64::from(*i) / f64::from(n) * FLIGHT_LENGTH_M;
                let (x, z) = (start.0 + dir.0 * t, start.1 + dir.1 * t);
                plan.height_m(x as f32, z as f32) > cfg.sea_level_m
            })
            .count() as f64
            / f64::from(n);
        if land > best.0 {
            best = (
                land,
                Flight {
                    start_xz: start,
                    dir_xz: dir,
                },
            );
        }
    }
    best.1
}

/// Camera pose `(position, yaw degrees, pitch degrees)` at flight frame `frame`: constant speed
/// along the path, [`FLIGHT_HEIGHT_M`] above the terrain (the terrain height is averaged over
/// +-30 m along the path so the camera does not jerk over cliffs), looking slightly down.
pub fn flight_pose(
    flight: &Flight,
    frame: u32,
    ground_m: impl Fn(f64, f64) -> f64,
) -> (DVec3, f32, f32) {
    let travelled = (f64::from(frame) * FLIGHT_SPEED_M_S * FLIGHT_DT_S).min(FLIGHT_LENGTH_M);
    let at = |d: f64| {
        (
            flight.start_xz.0 + flight.dir_xz.0 * d,
            flight.start_xz.1 + flight.dir_xz.1 * d,
        )
    };
    let samples = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0];
    let mean = samples
        .iter()
        .map(|o| {
            let (x, z) = at((travelled + o).clamp(0.0, FLIGHT_LENGTH_M));
            ground_m(x, z)
        })
        .sum::<f64>()
        / samples.len() as f64;
    let (x, z) = at(travelled);
    let y = (mean + FLIGHT_HEIGHT_M).max(ground_m(x, z) + FLIGHT_HEIGHT_M * 0.5);
    let yaw = flight.dir_xz.0.atan2(flight.dir_xz.1).to_degrees() as f32;
    (DVec3::new(x, y, z), yaw, -8.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn small_config() -> WorldConfig {
        WorldConfig {
            seed: 3,
            size_m: (384.0, 384.0),
            ..WorldConfig::default()
        }
    }

    struct Temp(PathBuf);

    impl Temp {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("cw_app_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            Temp(dir)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn creates_then_reopens_a_world_and_reuses_the_plan_cache() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let dir = Temp::new("world");
        let first = open_or_create(&dir.0, Some(5), &registry, small_config()).expect("create");
        assert!(first.created && first.plan_generated);
        assert_eq!(first.config.seed, 5);
        assert!(dir.0.join("plan.bin").exists());
        let hash = first.plan.content_hash();
        drop(first);

        // Reopening reads the seed from meta.ron (a different --seed is ignored) and loads the
        // cached plan instead of generating it.
        let second = open_or_create(&dir.0, Some(9), &registry, small_config()).expect("reopen");
        assert!(!second.created && !second.plan_generated);
        assert_eq!(second.config.seed, 5);
        assert_eq!(second.plan.content_hash(), hash);
        drop(second);

        // A plan for another configuration is regenerated.
        let other = WorldConfig {
            seed: 77,
            ..small_config()
        };
        let data = WorldgenData::load_bundled(&registry).expect("data");
        WorldPlan::generate(&other, &registry, &data)
            .expect("plan")
            .save(&dir.0.join("plan.bin"))
            .expect("save");
        let third = open_or_create(&dir.0, None, &registry, small_config()).expect("third");
        assert!(third.plan_generated, "the stale cache must be replaced");
        assert_eq!(third.plan.content_hash(), hash);
    }

    #[test]
    fn spawn_is_above_land_near_the_centre() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let data = WorldgenData::load_bundled(&registry).expect("data");
        let plan = WorldPlan::generate(&small_config(), &registry, &data).expect("plan");
        let spawn = find_spawn(&plan);
        let ground = surface_m(&plan, spawn.x, spawn.z);
        assert!(
            spawn.y >= ground + SPAWN_HEIGHT_M - 1.0,
            "{spawn:?} vs {ground}"
        );
        assert!(spawn.x > 0.0 && spawn.x < 384.0 && spawn.z > 0.0 && spawn.z < 384.0);
    }

    #[test]
    fn flight_stays_inside_the_world_and_above_the_ground() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let data = WorldgenData::load_bundled(&registry).expect("data");
        let config = WorldConfig {
            seed: 4,
            size_m: (4096.0, 4096.0),
            plan_cell_m: 16.0,
            ..WorldConfig::default()
        };
        let plan = WorldPlan::generate(&config, &registry, &data).expect("plan");
        let spawn = find_spawn(&plan);
        let flight = plan_flight(&plan, spawn);
        let ground = |x: f64, z: f64| surface_m(&plan, x, z);
        let frames = (FLIGHT_LENGTH_M / (FLIGHT_SPEED_M_S * FLIGHT_DT_S)) as u32;
        let mut prev = None;
        for f in (0..=frames + 60).step_by(30) {
            let (p, _, pitch) = flight_pose(&flight, f, ground);
            assert!(
                p.x > 0.0 && p.x < 4096.0 && p.z > 0.0 && p.z < 4096.0,
                "{p:?}"
            );
            assert!(p.y >= ground(p.x, p.z) + FLIGHT_HEIGHT_M * 0.5 - 1e-6);
            assert!(pitch < 0.0);
            if let Some(q) = prev {
                let moved: DVec3 = p - q;
                assert!(moved.length() < 400.0, "no teleports");
            }
            prev = Some(p);
        }
        // The flight ends after 2 km and then hovers.
        let (end, _, _) = flight_pose(&flight, frames + 10, ground);
        let (end2, _, _) = flight_pose(&flight, frames + 50, ground);
        assert!((end - end2).length() < 1e-9);
        let (start, _, _) = flight_pose(&flight, 0, ground);
        let d = ((end.x - start.x).powi(2) + (end.z - start.z).powi(2)).sqrt();
        assert!((d - FLIGHT_LENGTH_M).abs() < 1.0, "flew {d} m");
    }
}
