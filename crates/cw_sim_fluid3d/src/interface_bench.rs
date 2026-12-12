//! Cost of the interface exchange in a wet storm (ignored; run with
//! `cargo test --release -p cw_sim_fluid3d bench_interface_wet_storm -- --ignored --nocapture`).
//!
//! Terrain: 16-voxel stripes of granite alternating between 8.0 m and 9.0 m ground, every
//! cliff undercut by a notch 3 voxels deep and 6 voxels high, over 512 x 512 voxels (a 128-cell hydro window). Most
//! cells of the low stripes carry a thin sheet of water, the hydro is emulated (every request
//! is applied in full), and the ledger of water is checked every tick.
//!
//! Napkin bound: a face costs one voxel read (2 B out of a brick that is in cache after the
//! first touch, ~2 ns), a few integer operations (~3 ns) and a push into a Vec of 12 B (~1 ns),
//! so about 6 ns per face and tick on one P-core; memory traffic is negligible (faces x 14 B
//! is a few hundred kB, in L2). With the face count printed by the run that is the floor the
//! design has; per-face hash lookups (`VoxelWorld::get`) and map lookups of pending writes
//! (`BTreeMap`) are what put the old design far above it.
#![allow(clippy::expect_used)]

use crate::Fluid3d;
use crate::ground::GroundCache;
use crate::interface::Interface;
use crate::props::Props;
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::units::{CELL_VOXELS, VOXEL_UM, W_PER_FILL, W_PER_HU};
use cw_sim::{CellState, CouplingPort, ExchangeResult, WindowInfo};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::time::Instant;

const SIZE_XZ: i32 = 512;
const SIZE_Y: i32 = 160;
const LOW: i32 = 80;
const HIGH: i32 = 90;
const STRIPE: i32 = 16;
const NOTCH_DEPTH: i32 = 3;
const NOTCH_HEIGHT: i32 = 6;
const TICKS: u64 = 300;
const WARMUP: u64 = 60;

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

fn cell_hash(c: (i32, i32)) -> u64 {
    (c.0 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (c.1 as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
}

/// State of a cell in tick `tick`: 70 % of the cells are wet with a few mm of ripple.
fn state_of(cell: (i32, i32), tick: u64) -> CellState {
    let h = cell_hash(cell) >> 33;
    let wet = h % 10 < 7;
    let depth_hu = if wet {
        30_000 + ((tick.wrapping_mul(7) + h) % 5) as i64 * 1_000
    } else {
        0
    };
    CellState {
        cell,
        ground_um: LOW * VOXEL_UM,
        depth_hu,
    }
}

fn build_world(reg: &MaterialRegistry) -> VoxelWorld {
    let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(SIZE_XZ, SIZE_Y, SIZE_XZ)));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    for s in 0..SIZE_XZ / STRIPE {
        let h = if s % 2 == 0 { LOW } else { HIGH };
        world.fill_box(
            p(s * STRIPE, 0, 0),
            p((s + 1) * STRIPE, h, SIZE_XZ),
            granite,
        );
        if s % 2 == 1 {
            // Notches at both cliffs of a high stripe.
            let (x0, x1) = (s * STRIPE, (s + 1) * STRIPE);
            world.fill_box(
                p(x0, LOW, 0),
                p(x0 + NOTCH_DEPTH, LOW + NOTCH_HEIGHT, SIZE_XZ),
                Voxel::AIR,
            );
            world.fill_box(
                p(x1 - NOTCH_DEPTH, LOW, 0),
                p(x1, LOW + NOTCH_HEIGHT, SIZE_XZ),
                Voxel::AIR,
            );
        }
    }
    world
}

fn voxel_w(world: &VoxelWorld, water: cw_core::ids::MaterialId) -> u64 {
    let mut w = 0;
    for z in 0..SIZE_XZ {
        for y in LOW..LOW + NOTCH_HEIGHT {
            for x in 0..SIZE_XZ {
                let v = world.get(p(x, y, z));
                if v.material() == water {
                    w += u64::from(if v.aux() == 0 { 255 } else { v.aux() }) * W_PER_FILL;
                }
            }
        }
    }
    w
}

#[test]
#[ignore = "benchmark"]
fn bench_interface_wet_storm() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut world = build_world(&reg);
    let props = Props::new(&reg).expect("props");
    let water = props.water();
    let port = CouplingPort::new();
    let cells = SIZE_XZ / CELL_VOXELS;
    let window = WindowInfo {
        origin_cell: (0, 0),
        cells,
    };
    let mut all: Vec<CellState> = Vec::new();
    for cz in 0..cells {
        for cx in 0..cells {
            all.push(state_of((cx, cz), 0));
        }
    }
    port.publish(0, Some(window), all, Vec::new());
    let mut grounds = GroundCache::default();
    let mut iface = Interface::default();
    let mut grid_net_w: i128 = 0;
    let mut ms: Vec<f64> = Vec::new();
    let mut refresh_ms: Vec<f64> = Vec::new();
    let mut exchange_ms: Vec<f64> = Vec::new();
    let mut fingerprint: u64 = 0xcbf2_9ce4_8422_2325;
    let ccs = SIZE_XZ / cw_core::consts::CHUNK_SIZE;
    for tick in 0..TICKS {
        let t0 = Instant::now();
        for cz in 0..ccs {
            for cx in 0..ccs {
                iface.refresh_column(&world, &props, &mut grounds, &window, (cx, cz), tick);
            }
        }
        let t_ref = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let mut edits = Vec::new();
        iface.exchange(&world, &props, &port, tick, 0.05, &mut edits);
        let t_ex = t1.elapsed().as_secs_f64() * 1e3;
        Fluid3d::write(&mut grounds, &mut iface, &mut world, &edits, Vec::new());
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        if tick >= WARMUP {
            ms.push(dt);
            refresh_ms.push(t_ref);
            exchange_ms.push(t_ex);
        }
        // Ledger: voxels + pools + adds in flight + what the grid has net received is zero
        // (the voxels started dry).
        if tick % 30 == 29 {
            let total = i128::from(voxel_w(&world, water))
                + i128::from(iface.pool_total_w())
                + i128::from(iface.in_flight_hu() * W_PER_HU)
                + grid_net_w;
            assert_eq!(total, 0, "water not conserved at tick {tick}");
        }
        for e in &edits {
            fingerprint = (fingerprint
                ^ (e.0.x as u64
                    ^ (e.0.y as u64) << 20
                    ^ (e.0.z as u64) << 40
                    ^ u64::from(e.1.raw()) << 52))
                .wrapping_mul(0x100_0000_01b3);
        }
        // Emulated hydro: applies every request in full and reports the watched cells.
        let (watch, requests) = port.drain_for_tick();
        let results: Vec<ExchangeResult> = requests
            .iter()
            .map(|r| {
                grid_net_w += i128::from(r.delta_hu) * i128::from(W_PER_HU);
                ExchangeResult {
                    cell: r.cell,
                    requested_hu: r.delta_hu,
                    applied_hu: r.delta_hu,
                }
            })
            .collect();
        let states: Vec<CellState> = watch
            .iter()
            .filter(|&&c| window.contains(c))
            .map(|&c| state_of(c, tick + 1))
            .collect();
        port.publish(tick + 1, Some(window), states, results);
    }
    refresh_ms.sort_by(f64::total_cmp);
    exchange_ms.sort_by(f64::total_cmp);
    println!(
        "  phases (median): refresh {:.3} ms, exchange {:.3} ms",
        refresh_ms[refresh_ms.len() / 2],
        exchange_ms[exchange_ms.len() / 2]
    );
    ms.sort_by(f64::total_cmp);
    let median = ms[ms.len() / 2];
    let s = iface.stats();
    println!(
        "interface wet storm: faces {} cells {} median {:.3} ms/tick (min {:.3}, max {:.3}) \
         ns/face {:.1} fill_out {} fill_in {} fingerprint {:016x}",
        s.faces,
        s.cells,
        median,
        ms[0],
        ms[ms.len() - 1],
        median * 1e6 / s.faces.max(1) as f64,
        s.fill_out,
        s.fill_in,
        fingerprint ^ voxel_w(&world, water) ^ iface.pool_total_w()
    );
}
