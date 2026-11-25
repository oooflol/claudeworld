//! GPU cost of a tick on the default window (160 x 120 x 160 cells): calm, with a slab of tiles
//! awake, and with all of them awake. Run with
//! `cargo test --release -p cw_sim_atmos --test bench -- --ignored --nocapture`.

#![allow(clippy::expect_used)]

mod common;

use common::{Rig, RigCell, headless};
use cw_sim_atmos::CellState;

fn hash(x: u32, y: u32, z: u32) -> u32 {
    let mut h =
        x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ z.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^ (h >> 13)
}

/// `(tiles awake, gpu ms)` of ticks 2 to 5 for a window in which the first `slab_tiles` of the 20
/// tile columns along x carry random energy noise of 0.5 % (one substep per tick, so the noise
/// has not spread far yet).
fn run(slab_tiles: u32) -> Option<Vec<(u32, f32)>> {
    let gpu = headless()?;
    let n = [160u32, 120, 160];
    let mut rig = Rig::new(gpu, n, 0.0065, 80.0);
    let amb: Vec<CellState> = (0..n[1]).map(|y| rig.ambient_state(y, 512)).collect();
    rig.init(|c| {
        let mut state = amb[c[1] as usize];
        if c[0] / 8 < slab_tiles {
            let noise = 1.0 + 0.005 * (f64::from(hash(c[0], c[1], c[2]) % 2001) / 1000.0 - 1.0);
            state.energy = (f64::from(state.energy) * noise) as u32;
        }
        RigCell::open(state)
    });
    rig.fixed_substeps = Some(1);
    let mut out = Vec::new();
    for t in 0..6 {
        let o = rig.step(false);
        if t >= 2 {
            out.push((o.awake_tiles, o.gpu_ms.unwrap_or(0.0)));
        }
    }
    Some(out)
}

#[test]
#[ignore = "benchmark"]
fn bench_window_cost() {
    for slab in [0u32, 1, 2, 4, 20] {
        if let Some(ticks) = run(slab) {
            let line: Vec<String> = ticks
                .iter()
                .map(|(a, ms)| format!("{a} tiles {ms:.3} ms"))
                .collect();
            println!(
                "noise in {slab:>2} of 20 tile columns: {}",
                line.join(" | ")
            );
        }
    }
}

/// GPU time of one heat pass over the default window with every tile awake: rock below y = 60,
/// air above it, noise of 2 K in the temperature of the rock (so that conduction moves heat and
/// convection moves it into the air). Bound: the pairs of 6 phases read and write 2 cells of
/// 36 B each, `3.07e6 x 36 B x 6 / 2 x 2` about 660 MB at 200 GB/s = 3.3 ms; the quiet world
/// costs nothing (the tiles sleep).
#[test]
#[ignore = "benchmark"]
fn bench_heat_pass() {
    use common::Kind;
    let Some(gpu) = headless() else { return };
    let n = [160u32, 120, 160];
    let reg = cw_data::MaterialRegistry::load_bundled().expect("materials");
    let gases = cw_data::GasRegistry::load_bundled().expect("gases");
    let heat = cw_sim_atmos::HeatTables::new(&reg, &gases).expect("heat");
    let m = heat.materials[reg.id_of("granite").expect("granite").index()];
    let rock = cw_sim_atmos::MatterStatics {
        capacity_j_k: (512.0 * f64::from(m.capacity_j_k)) as u32,
        conductivity_w_mk: m.conductivity_w_mk,
        emissivity_u8: 230,
        ..cw_sim_atmos::MatterStatics::default()
    };
    let mut rig = Rig::new(gpu, n, 0.0065, 80.0);
    let amb: Vec<CellState> = (0..n[1]).map(|y| rig.ambient_state(y, 512)).collect();
    rig.init_scene(|c| {
        if c[1] < 60 {
            let noise = 2.0
                * (f64::from(hash(c[0] as u32, c[1] as u32, c[2] as u32) % 2001) / 1000.0 - 1.0);
            Kind::Matter(rock, 288.0 + noise)
        } else {
            Kind::Gas(amb[c[1] as usize])
        }
    });
    rig.heat = Some((1, 1.0));
    for t in 0..6 {
        let o = rig.step(false);
        println!(
            "heat pass {t}: {} tiles, {:?} ms (gas substeps {:?} ms)",
            o.heat_tiles, o.heat_gpu_ms, o.gpu_ms
        );
    }
}

/// Cost of scanning chunks of a surface-like world (granite below, a layer of soil and sand,
/// some water with different fill levels, air above): microseconds per chunk for a chunk of
/// all rock, of all air and of the mixed surface.
#[test]
#[ignore = "benchmark"]
fn bench_scan_cost() {
    use cw_core::coords::{ChunkPos, VoxelPos};
    use cw_sim_atmos::scan::{ScanTables, scan_chunk};
    use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
    let reg = cw_data::MaterialRegistry::load_bundled().expect("materials");
    let gases = cw_data::GasRegistry::load_bundled().expect("gases");
    let tables = ScanTables::new(&reg, &gases).expect("tables");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(256, 256, 256),
    ));
    let mat = |n: &str| Voxel::from_material(reg.id_of(n).expect("material"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(256, 170, 256),
        mat("granite"),
    );
    let (soil, sand, water) = (mat("topsoil"), mat("sand"), mat("water"));
    for z in 0..256 {
        for x in 0..256 {
            // A rolling surface of soil over rock, with sand patches and puddles.
            let h = 168 + ((hash(x as u32, 0, z as u32) % 7) as i32);
            for y in 170..h {
                let v = if hash(x as u32, y as u32, z as u32).is_multiple_of(5) {
                    sand
                } else {
                    soil
                };
                world.set(VoxelPos::new(x, y, z), v);
            }
            if hash(x as u32 / 4, 1, z as u32 / 4).is_multiple_of(6) {
                let fill = 1 + (hash(x as u32, 2, z as u32) % 255) as u8;
                world.set(VoxelPos::new(x, h, z), water.with_aux(fill));
            }
        }
    }
    world.compact();
    for (name, chunk) in [
        ("rock", ChunkPos::new(2, 1, 2)),
        ("air", ChunkPos::new(2, 7, 2)),
        ("surface", ChunkPos::new(2, 5, 2)),
    ] {
        let runs: u32 = std::env::var("SCAN_RUNS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(400);
        let started = std::time::Instant::now();
        let mut sum = 0u64;
        for _ in 0..runs {
            let s = scan_chunk(&world, &tables, chunk);
            sum += u64::from(s[0].volume_voxels) + u64::from(s[21].matter.capacity_j_k);
        }
        println!(
            "scan of a {name} chunk: {:.1} us (checksum {sum})",
            started.elapsed().as_secs_f64() * 1.0e6 / f64::from(runs)
        );
    }
}
