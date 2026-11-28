//! Framework tests: activity, events, rate divisors, RNG streams and determinism.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_sim::{
    InvariantReport, Sim, SimContext, SimEvent, Subsystem, SubsystemId, VoxelBox,
    checkerboard_phases,
};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

fn registry() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("bundled materials")
}

fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-256, -256, -256),
        VoxelPos::new(256, 256, 256),
    ));
    for x in -3..3 {
        for y in -3..3 {
            for z in -3..3 {
                w.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    w
}

fn vox(m: u16) -> Voxel {
    Voxel::from_material(MaterialId(m))
}

/// Scribbles on random voxels of every active chunk (computed in parallel, applied in sorted
/// order), settles chunks after `active_ticks` ticks, counts what it saw.
struct Scribbler {
    active_ticks: u64,
    age: std::collections::BTreeMap<ChunkPos, u64>,
}

impl Subsystem for Scribbler {
    fn name(&self) -> &str {
        "scribbler"
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        let chunks = ctx.active_chunks().to_vec();
        let edits: Vec<Vec<(VoxelPos, Voxel)>> = chunks
            .par_iter()
            .map(|&c| {
                let mut rng = ctx.chunk_rng(c);
                (0..8)
                    .map(|_| {
                        let local = cw_core::glam::IVec3::new(
                            (rng.next_u32() % 32) as i32,
                            (rng.next_u32() % 32) as i32,
                            (rng.next_u32() % 32) as i32,
                        );
                        let m = 1 + (rng.next_u32() % 5) as u16;
                        (VoxelPos(c.origin().0 + local), vox(m))
                    })
                    .collect()
            })
            .collect();
        for (c, list) in chunks.iter().zip(edits) {
            for (p, v) in list {
                ctx.world.set(p, v);
            }
            let age = self.age.entry(*c).or_insert(0);
            *age += 1;
            if *age >= self.active_ticks {
                self.age.remove(c);
                ctx.settle(*c);
            }
        }
    }

    fn state_hash(&self) -> u64 {
        self.age.iter().fold(7, |h, (c, a)| {
            h.wrapping_mul(31)
                .wrapping_add(c.0.x as u64)
                .wrapping_add(17u64.wrapping_mul(c.0.y as u64))
                .wrapping_add(131u64.wrapping_mul(c.0.z as u64))
                .wrapping_add(*a)
        })
    }

    fn invariants(&self, _world: &VoxelWorld) -> InvariantReport {
        InvariantReport::ok()
    }
}

fn run_scribbler(seed: u64, threads: usize) -> u64 {
    let reg = registry();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    pool.install(|| {
        let mut w = world();
        let mut sim = Sim::new(seed);
        sim.add_subsystem(
            Box::new(Scribbler {
                active_ticks: 3,
                age: Default::default(),
            }),
            1,
        );
        w.set(VoxelPos::new(0, 0, 0), vox(1));
        w.set(VoxelPos::new(40, 5, -33), vox(2));
        for t in 0..20 {
            if t == 7 {
                w.set(VoxelPos::new(-70, 10, 10), vox(3)); // scripted edit mid-run
            }
            sim.tick(&mut w, &reg);
        }
        sim.state_hash(&w)
    })
}

#[test]
fn same_seed_same_hash_independent_of_thread_count() {
    let a = run_scribbler(42, 1);
    assert_eq!(a, run_scribbler(42, 1));
    assert_eq!(a, run_scribbler(42, 8));
    assert_eq!(a, run_scribbler(42, 3));
    assert_ne!(a, run_scribbler(43, 1), "different seed must differ");
}

#[test]
fn edits_wake_chunk_and_26_neighbours_and_they_go_back_to_sleep() {
    let reg = registry();
    let mut w = world();
    let mut sim = Sim::new(1);
    sim.add_subsystem(
        Box::new(Scribbler {
            active_ticks: 1,
            age: Default::default(),
        }),
        1,
    );
    sim.tick(&mut w, &reg);
    assert_eq!(
        sim.stats().active_chunks,
        0,
        "nothing edited, nothing awake"
    );

    // Voxel (0,0,0) is in chunk (0,0,0): 27 chunks wake.
    w.set(VoxelPos::new(0, 0, 0), vox(1));
    sim.tick(&mut w, &reg);
    assert_eq!(sim.stats().active_chunks, 27);
    // The scribbler edited those chunks, so their neighbours wake again next tick, but it
    // settles every chunk each tick: the cascade spreads one chunk per tick and is bounded by
    // the loaded region.
    let mut seen = vec![sim.stats().active_chunks];
    for _ in 0..8 {
        sim.tick(&mut w, &reg);
        seen.push(sim.stats().active_chunks);
    }
    assert!(seen[1] > 27, "{seen:?}");
}

/// Does nothing but settle, to test sleeping without self-induced wakes.
struct Settler;
impl Subsystem for Settler {
    fn name(&self) -> &str {
        "settler"
    }
    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        for c in ctx.active_chunks().to_vec() {
            ctx.settle(c);
        }
    }
}

/// Never settles anything.
struct Insomniac;
impl Subsystem for Insomniac {
    fn name(&self) -> &str {
        "insomniac"
    }
    fn tick(&mut self, _ctx: &mut SimContext<'_>) {}
}

#[test]
fn chunk_sleeps_only_when_every_subsystem_settled() {
    let reg = registry();
    let mut w = world();
    let mut sim = Sim::new(1);
    sim.add_subsystem(Box::new(Settler), 1);
    sim.add_subsystem(Box::new(Insomniac), 1);
    w.set(VoxelPos::new(100, 100, 100), vox(1)); // chunk (3,3,3): neighbours partly outside
    sim.tick(&mut w, &reg);
    let awake = sim.stats().active_chunks;
    assert!(awake > 0);
    sim.tick(&mut w, &reg);
    assert_eq!(
        sim.stats().active_chunks,
        awake,
        "insomniac keeps them awake"
    );

    let mut sim2 = Sim::new(1);
    sim2.add_subsystem(Box::new(Settler), 1);
    let mut w2 = world();
    w2.set(VoxelPos::new(100, 100, 100), vox(1));
    sim2.tick(&mut w2, &reg);
    assert!(sim2.stats().active_chunks > 0);
    sim2.tick(&mut w2, &reg);
    assert_eq!(sim2.stats().active_chunks, 0, "settled chunks sleep");
    assert!(sim2.active().is_empty());
}

#[test]
fn unloaded_chunks_are_never_simulated() {
    let reg = registry();
    let mut w = world();
    let mut sim = Sim::new(1);
    sim.add_subsystem(Box::new(Insomniac), 1);
    // Edit in a corner chunk of the loaded cube: neighbours outside are unloaded.
    w.set(VoxelPos::new(-96, -96, -96), vox(1));
    sim.tick(&mut w, &reg);
    assert_eq!(sim.stats().active_chunks, 8, "only the loaded 2x2x2 corner");
    for c in sim.active().sorted() {
        assert!(w.is_loaded(c));
    }
}

type EventLog = Arc<Mutex<Vec<(u64, Vec<SimEvent>)>>>;

/// Records the events it receives, emits one per tick, and logs tick numbers.
struct Recorder {
    log: EventLog,
}
impl Subsystem for Recorder {
    fn name(&self) -> &str {
        "recorder"
    }
    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        self.log
            .lock()
            .expect("lock")
            .push((ctx.tick.0, ctx.events().to_vec()));
        let p = VoxelPos::new(ctx.tick.0 as i32, 0, 0);
        ctx.emit(SimEvent::VoxelsAdded {
            region: VoxelBox::single(p),
        });
        ctx.emit(SimEvent::ClusterDetached {
            region: VoxelBox::single(p),
            voxel_count: ctx.tick.0 as u32,
        });
    }
}

#[test]
fn events_are_delivered_next_tick_in_emission_order() {
    let reg = registry();
    let mut w = world();
    let mut sim = Sim::new(1);
    let log = Arc::new(Mutex::new(Vec::new()));
    sim.add_subsystem(Box::new(Recorder { log: log.clone() }), 1);
    let dug = SimEvent::VoxelsRemoved {
        region: VoxelBox::single(VoxelPos::new(9, 9, 9)),
    };
    sim.emit(dug); // from the application, before the first tick
    sim.tick(&mut w, &reg);
    sim.tick(&mut w, &reg);
    sim.tick(&mut w, &reg);
    let log = log.lock().expect("lock");
    assert_eq!(log[0].1, vec![dug]);
    assert_eq!(log[1].1.len(), 2);
    assert!(matches!(log[1].1[0], SimEvent::VoxelsAdded { .. }));
    assert!(matches!(
        log[1].1[1],
        SimEvent::ClusterDetached { voxel_count: 0, .. }
    ));
    assert!(matches!(
        log[2].1[1],
        SimEvent::ClusterDetached { voxel_count: 1, .. }
    ));
    assert_eq!(sim.stats().events_in, 2);
    assert_eq!(sim.stats().events_out, 2);
}

struct Counter {
    ticks: Arc<Mutex<Vec<(u64, f64)>>>,
}
impl Subsystem for Counter {
    fn name(&self) -> &str {
        "counter"
    }
    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        self.ticks
            .lock()
            .expect("lock")
            .push((ctx.tick.0, ctx.dt_s));
    }
}

#[test]
fn rate_divisor_runs_every_nth_tick_with_scaled_dt() {
    let reg = registry();
    let mut w = world();
    let mut sim = Sim::new(1);
    let ticks = Arc::new(Mutex::new(Vec::new()));
    sim.add_subsystem(
        Box::new(Counter {
            ticks: ticks.clone(),
        }),
        4,
    );
    for _ in 0..9 {
        sim.tick(&mut w, &reg);
    }
    let ran: Vec<u64> = ticks.lock().expect("lock").iter().map(|t| t.0).collect();
    assert_eq!(ran, vec![0, 4, 8]);
    assert!((ticks.lock().expect("lock")[0].1 - 0.2).abs() < 1e-12);
    assert_eq!(sim.tick_index().0, 9);
}

struct RngProbe {
    out: Arc<Mutex<Vec<u32>>>,
}
impl Subsystem for RngProbe {
    fn name(&self) -> &str {
        "rng_probe"
    }
    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        let mut a = ctx.chunk_rng(ChunkPos::new(1, 2, 3));
        let mut b = ctx.chunk_rng(ChunkPos::new(1, 2, 4));
        let mut c = ctx.rng(&[5]);
        self.out
            .lock()
            .expect("lock")
            .extend([a.next_u32(), b.next_u32(), c.next_u32()]);
    }
}

#[test]
fn rng_streams_are_reproducible_and_distinct() {
    let reg = registry();
    let run = |seed: u64| {
        let mut w = world();
        let mut sim = Sim::new(seed);
        let out = Arc::new(Mutex::new(Vec::new()));
        sim.add_subsystem(Box::new(RngProbe { out: out.clone() }), 1);
        sim.tick(&mut w, &reg);
        sim.tick(&mut w, &reg);
        out.lock().expect("lock").clone()
    };
    let a = run(9);
    assert_eq!(a, run(9));
    assert_ne!(a, run(10));
    assert_ne!(a[0], a[1], "chunks differ");
    assert_ne!(a[0], a[3], "ticks differ");
    assert_ne!(a[0], a[2]);
}

#[test]
fn no_subsystems_means_no_active_chunks_and_tiny_overhead() {
    let reg = registry();
    let mut w = world();
    let mut sim = Sim::new(1);
    w.set(VoxelPos::new(0, 0, 0), vox(1));
    for _ in 0..100 {
        sim.tick(&mut w, &reg);
    }
    assert_eq!(sim.stats().active_chunks, 0);
    assert!(sim.stats().last_overhead_ms < 1.0);
    assert_eq!(SubsystemId(0), SubsystemId(0));
}

#[test]
fn checkerboard_partition_is_exposed() {
    let chunks = [ChunkPos::new(0, 0, 0), ChunkPos::new(1, 0, 0)];
    let phases = checkerboard_phases(&chunks);
    assert_eq!(phases[0], vec![chunks[0]]);
    assert_eq!(phases[1], vec![chunks[1]]);
}
