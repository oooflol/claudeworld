//! Headless streamer tests on a small synthetic world.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DVec3, IVec3, UVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_persist::{SaveMeta, WorldSave};
use cw_stream::{ColumnSurface, StreamConfig, Streamer, SurfaceQuery};
use cw_voxel::{Brick, Chunk, ChunkSource, Voxel, VoxelBounds, VoxelWorld};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

const SIZE: (i32, i32, i32) = (16, 12, 16);

/// Flat-ish world: every chunk column has a constant surface height of 14, 17, 20 or 23 m.
struct Synthetic;

fn surface_m(cx: i32, cz: i32) -> f32 {
    14.0 + 3.0 * ((cx * 7 + cz * 3).rem_euclid(4)) as f32
}

fn stone() -> Voxel {
    Voxel::from_material(MaterialId(2))
}

impl SurfaceQuery for Synthetic {
    fn size_chunks(&self) -> (i32, i32, i32) {
        SIZE
    }

    fn column(&self, cx: i32, cz: i32) -> Option<ColumnSurface> {
        if cx < 0 || cz < 0 || cx >= SIZE.0 || cz >= SIZE.2 {
            return None;
        }
        let h = surface_m(cx, cz);
        Some(ColumnSurface {
            min_surface_m: h,
            max_surface_m: h,
            water_level_m: f32::NAN,
        })
    }
}

impl ChunkSource for Synthetic {
    fn generate_chunk(&self, pos: ChunkPos) -> Option<Chunk> {
        let h_vox = (surface_m(pos.0.x, pos.0.z) * 10.0) as i32;
        let base = pos.0.y * 32;
        if base >= h_vox {
            return None;
        }
        if base + 32 <= h_vox {
            return Some(Chunk::from_bricks(std::array::from_fn(|_| {
                Brick::Uniform(stone())
            })));
        }
        let mut chunk = Chunk::new();
        for z in 0..32 {
            for y in 0..(h_vox - base) {
                for x in 0..32 {
                    chunk.set(UVec3::new(x, y as u32, z), stone());
                }
            }
        }
        chunk.take_dirty();
        Some(chunk)
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "stream_{tag}_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn config() -> StreamConfig {
    StreamConfig {
        horizontal_radius_m: 20.0,
        surface_shell_below_m: 3.2,
        shell_below_surface_m: 9.6,
        shell_above_surface_m: 3.2,
        near_radius_m: 9.0,
        camera_box_half_m: 6.4,
        unload_hysteresis_m: 6.4,
        max_in_flight: 32,
        insert_budget_ms: 50.0,
        autosave_interval_s: 3600.0,
        worker_threads: 2,
    }
}

struct Rig {
    _dir: TempDir,
    registry: MaterialRegistry,
    world: VoxelWorld,
    streamer: Streamer,
}

impl Rig {
    fn new(tag: &str) -> Self {
        let dir = TempDir::new(tag);
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let save = Arc::new(
            WorldSave::create(&dir.0, SaveMeta::new(ron::Value::Unit), &registry).expect("create"),
        );
        Self::with_save(dir, registry, save)
    }

    fn with_save(dir: TempDir, registry: MaterialRegistry, save: Arc<WorldSave>) -> Self {
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(SIZE.0 * 32, SIZE.1 * 32, SIZE.2 * 32),
        ));
        world.set_edits_need_loaded(true);
        let streamer =
            Streamer::new(config(), Arc::new(Synthetic), &Synthetic, save).expect("streamer");
        Rig {
            _dir: dir,
            registry,
            world,
            streamer,
        }
    }

    fn settle(&mut self, camera: DVec3) {
        let started = Instant::now();
        loop {
            self.streamer.update(&mut self.world, camera, Vec3::Z);
            if self.streamer.is_idle() {
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(30),
                "streaming stuck"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

fn pos_m(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

#[test]
fn desired_set_geometry() {
    let rig = Rig::new("geometry");
    let cam = IVec3::new(8, 4, 8);
    let desired = rig.streamer.desired_chunks(cam);
    assert!(!desired.is_empty());
    let cfg = config();
    let chunk_m = 3.2f32;
    let mut expected = Vec::new();
    for z in 0..SIZE.2 {
        for y in 0..SIZE.1 {
            for x in 0..SIZE.0 {
                let d = IVec3::new(x, y, z) - cam;
                let in_box =
                    d.abs().max_element() <= (cfg.camera_box_half_m / chunk_m).ceil() as i32;
                let d2 = ((d.x * d.x + d.z * d.z) as f32).max(0.0);
                let in_surface_disc = d2 <= (cfg.horizontal_radius_m / chunk_m).powi(2);
                let in_near_disc = d2 <= (cfg.near_radius_m / chunk_m).powi(2);
                let h = surface_m(x, z);
                let below = if in_near_disc {
                    cfg.shell_below_surface_m
                } else {
                    cfg.surface_shell_below_m
                };
                let lo = (((h - below) / chunk_m).floor() as i32).max(0);
                let hi =
                    (((h + cfg.shell_above_surface_m) / chunk_m).floor() as i32).min(SIZE.1 - 1);
                if in_box || ((in_near_disc || in_surface_disc) && y >= lo && y <= hi) {
                    expected.push(ChunkPos::new(x, y, z));
                }
            }
        }
    }
    expected.sort_unstable();
    assert!(
        desired == expected,
        "desired set differs from the brute-force set"
    );
    // Two tiers: a far column holds only the thin surface shell, a near column the deep shell.
    // (The synthetic surface of column (x, 8) is 14 m + 3 m * ((7 x + 24) mod 4); the camera
    // box reaches 2 chunks around (8, 4, 8), so the probes are outside it.)
    let (far_x, near_x) = (8 + 5, 8 + 1);
    let surface_lo =
        |x: i32| (((surface_m(x, 8) - cfg.surface_shell_below_m) / chunk_m).floor() as i32).max(0);
    let near_lo =
        |x: i32| (((surface_m(x, 8) - cfg.shell_below_surface_m) / chunk_m).floor() as i32).max(0);
    assert!(desired.contains(&ChunkPos::new(far_x, surface_lo(far_x), 8)));
    assert!(near_lo(near_x) < surface_lo(near_x));
    assert!(desired.contains(&ChunkPos::new(near_x, near_lo(near_x), 8)));
    if surface_lo(far_x) > 0 {
        assert!(!desired.contains(&ChunkPos::new(far_x, surface_lo(far_x) - 1, 8)));
    }
    // The shell hugs the surface: nothing 20 m above it in a far column, but the camera box
    // reaches up to the camera.
    assert!(!desired.contains(&ChunkPos::new(8 + 5, 11, 8)));
    assert!(desired.contains(&ChunkPos::new(8, 6, 8)));
    assert!(desired.contains(&ChunkPos::new(8, 4, 8)));
    // Never outside the world.
    let edge = rig.streamer.desired_chunks(IVec3::new(0, 2, 0));
    assert!(edge.iter().all(
        |p| p.0.cmpge(IVec3::ZERO).all() && p.0.cmplt(IVec3::new(SIZE.0, SIZE.1, SIZE.2)).all()
    ));
}

#[test]
fn streams_in_the_desired_set_and_reports_kinds() {
    let mut rig = Rig::new("load");
    let cam = pos_m(26.0, 24.0, 26.0);
    rig.settle(cam);
    let desired = rig.streamer.desired_chunks(IVec3::new(8, 7, 8));
    assert!(!desired.is_empty());
    for p in &desired {
        assert!(rig.world.is_loaded(*p), "{p:?} should be loaded");
    }
    // Deep chunks are single-value rock, sky chunks inside the camera box are loaded air.
    let s = rig.world.stats();
    assert!(s.uniform_chunks > 0 && s.air_chunks > 0 && s.chunks > s.uniform_chunks);
    assert_eq!(rig.world.get(VoxelPos::new(256, 100, 256)), stone());
    assert!(rig.world.get(VoxelPos::new(256, 235, 256)).is_air());
    // Streaming does not touch the modified set.
    assert_eq!(rig.world.modified_count(), 0);
    assert!(rig.streamer.stats().total_inserted as usize >= desired.len());
}

#[test]
fn edit_unload_reload_returns_the_edit() {
    let mut rig = Rig::new("reload");
    let home = pos_m(26.0, 24.0, 26.0);
    rig.settle(home);
    // Dig a hole in the surface chunk under the camera.
    let target = VoxelPos::new(256, 130, 256);
    assert_eq!(rig.world.get(target), stone());
    assert!(rig.world.set(target, Voxel::AIR));
    let cp = target.chunk();
    assert!(rig.world.is_modified(cp));
    let before = rig.world.chunk(cp).expect("mixed").clone();

    // Fly away: everything near home unloads, the modified chunk is saved first.
    rig.settle(pos_m(48.0, 24.0, 48.0));
    rig.settle(pos_m(150.0, 24.0, 150.0));
    assert!(
        !rig.world.is_loaded(cp),
        "the chunk should have been unloaded"
    );
    assert!(!rig.world.is_modified(cp));
    assert!(rig.streamer.save().has_chunk(cp).expect("has_chunk"));
    assert!(rig.streamer.stats().total_unloaded > 0);

    // Come back: the edit is there, the rest of the chunk is untouched.
    rig.settle(home);
    assert!(rig.world.is_loaded(cp));
    assert!(rig.world.get(target).is_air());
    let after = rig.world.chunk(cp).expect("mixed");
    for i in 0..64 {
        let (mut a, mut b) = ([Voxel::AIR; 512], [Voxel::AIR; 512]);
        before.brick_at(i).write_to(&mut a);
        after.brick_at(i).write_to(&mut b);
        assert_eq!(a, b, "brick {i}");
    }
    assert!(!rig.world.is_modified(cp), "a loaded chunk is not modified");
    assert!(rig.streamer.stats().total_from_save > 0);
}

#[test]
fn nothing_modified_is_lost_across_unload() {
    let mut rig = Rig::new("nolost");
    let home = pos_m(26.0, 24.0, 26.0);
    rig.settle(home);
    let mut edits = Vec::new();
    for i in 0..12 {
        let p = VoxelPos::new(180 + (i % 4) * 20, 130, 180 + (i / 4) * 20);
        if rig.world.get(p) == stone() {
            assert!(rig.world.set(p, Voxel::AIR));
            edits.push(p);
        }
    }
    assert!(edits.len() >= 6);
    let hash_before: Vec<_> = edits.iter().map(|p| p.chunk()).collect();
    rig.settle(pos_m(200.0, 24.0, 200.0));
    rig.settle(pos_m(400.0, 24.0, 400.0));
    for cp in &hash_before {
        assert!(!rig.world.is_loaded(*cp));
    }
    assert_eq!(rig.world.modified_count(), 0);
    rig.streamer.shutdown(&mut rig.world).expect("shutdown");

    let save = WorldSave::open(rig.streamer.save().dir(), &rig.registry).expect("reopen");
    for p in &edits {
        let chunk = save
            .load_chunk(p.chunk())
            .expect("load")
            .expect("stored because it was modified");
        assert!(chunk.get(p.local_in_chunk()).is_air(), "{p:?}");
    }
}

#[test]
fn shutdown_persists_loaded_modified_chunks() {
    let mut rig = Rig::new("shutdown");
    rig.settle(pos_m(26.0, 24.0, 26.0));
    let p = VoxelPos::new(250, 170, 250);
    assert_eq!(rig.world.get(p), stone());
    rig.world.set(p, Voxel::AIR);
    // Placing is an edit too, in a different chunk.
    let q = VoxelPos::new(200, 200, 200);
    assert!(rig.world.get(q).is_air());
    assert!(rig.world.set(q, stone()));
    assert_eq!(rig.world.modified_count(), 2);
    rig.streamer.shutdown(&mut rig.world).expect("shutdown");
    assert_eq!(rig.world.modified_count(), 0);

    let save = WorldSave::open(rig.streamer.save().dir(), &rig.registry).expect("reopen");
    let c = save.load_chunk(p.chunk()).expect("load").expect("stored");
    assert!(c.get(p.local_in_chunk()).is_air());
    let c = save.load_chunk(q.chunk()).expect("load").expect("stored");
    assert_eq!(c.get(q.local_in_chunk()), stone());
    // Unedited chunks are not stored: they regenerate from the seed.
    assert!(
        save.load_chunk(ChunkPos::new(1, 1, 1))
            .expect("load")
            .is_none()
    );
}

#[test]
fn autosave_stores_and_flushes() {
    let mut rig = Rig::new("autosave");
    rig.settle(pos_m(26.0, 24.0, 26.0));
    rig.world.set(VoxelPos::new(250, 170, 250), Voxel::AIR);
    // Force the autosave interval to elapse.
    let mut cfg = config();
    cfg.autosave_interval_s = 0.0;
    let save = rig.streamer.save().clone();
    let mut streamer = Streamer::new(cfg, Arc::new(Synthetic), &Synthetic, save).expect("s");
    streamer.update(&mut rig.world, pos_m(26.0, 24.0, 26.0), Vec3::Z);
    assert_eq!(
        rig.world.modified_count(),
        0,
        "autosave took the modified chunks"
    );
    let started = Instant::now();
    while streamer.stats().last_save.is_none() {
        streamer.update(&mut rig.world, pos_m(26.0, 24.0, 26.0), Vec3::Z);
        assert!(started.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(2));
    }
    let status = streamer.stats().last_save.clone().expect("status");
    assert!(status.error.is_none());
    assert_eq!(status.chunks, 1);
    let save = WorldSave::open(rig.streamer.save().dir(), &rig.registry).expect("reopen");
    assert!(
        save.has_chunk(VoxelPos::new(250, 170, 250).chunk())
            .expect("has")
    );
}

#[test]
fn streaming_the_same_path_twice_gives_identical_content() {
    let path = [
        pos_m(26.0, 24.0, 26.0),
        pos_m(60.0, 30.0, 40.0),
        pos_m(120.0, 30.0, 100.0),
        pos_m(200.0, 40.0, 220.0),
        pos_m(60.0, 30.0, 40.0),
    ];
    let run = |tag: &str| {
        let mut rig = Rig::new(tag);
        path.iter()
            .map(|&c| {
                rig.settle(c);
                (rig.world.content_hash(), rig.world.loaded_chunk_count())
            })
            .collect::<Vec<_>>()
    };
    let a = run("det_a");
    let b = run("det_b");
    assert_eq!(a, b);
    assert!(
        a.windows(2).any(|w| w[0] != w[1]),
        "the path actually moves"
    );
}

#[test]
fn deep_chunks_leave_with_the_near_tier_but_the_surface_shell_stays() {
    let mut rig = Rig::new("tiers");
    // Camera chunk (8, 5, 8): column (8, 8) has surface 14 m, near tier from chunk 1, surface
    // tier from chunk 3.
    rig.settle(pos_m(26.0, 17.0, 26.0));
    for y in 1..=3 {
        assert!(rig.world.is_loaded(ChunkPos::new(8, y, 8)), "near, y={y}");
    }
    // Six chunks east: column (8, 8) is inside the surface radius but outside the near radius.
    rig.settle(pos_m(8.5 * 3.2 + 6.0 * 3.2, 17.0, 26.0));
    assert!(rig.world.is_loaded(ChunkPos::new(8, 3, 8)), "surface shell");
    for y in 1..=2 {
        assert!(!rig.world.is_loaded(ChunkPos::new(8, y, 8)), "deep y={y}");
    }
    // And back: the deep chunks load again.
    rig.settle(pos_m(26.0, 17.0, 26.0));
    for y in 1..=3 {
        assert!(rig.world.is_loaded(ChunkPos::new(8, y, 8)), "again y={y}");
    }
}

#[test]
fn a_saved_edit_in_the_sky_is_loaded_instead_of_fast_pathed_air() {
    let dir = TempDir::new("sky");
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let save = Arc::new(
        WorldSave::create(&dir.0, SaveMeta::new(ron::Value::Unit), &registry).expect("create"),
    );
    // A floating stone brick high above the terrain of column (8, 8): chunk y = 9 is certainly
    // air for the generator, so only the save knows about it.
    let sky = ChunkPos::new(8, 9, 8);
    let mut chunk = Chunk::new();
    chunk.set(UVec3::new(3, 4, 5), stone());
    chunk.take_dirty();
    save.store_chunk(sky, &chunk).expect("store");
    let mut rig = Rig::with_save(dir, registry, save);
    rig.settle(pos_m(26.0, 24.0, 26.0));
    let voxel = VoxelPos::new(8 * 32 + 3, 9 * 32 + 4, 8 * 32 + 5);
    assert_eq!(rig.world.get(voxel), stone());
    // Its neighbour below is plain loaded air.
    assert!(rig.world.is_loaded(ChunkPos::new(8, 8, 8)));
    assert!(
        rig.world
            .get(VoxelPos::new(8 * 32, 8 * 32, 8 * 32))
            .is_air()
    );
}
