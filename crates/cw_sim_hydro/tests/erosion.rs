//! Tests of the sediment kernels and of the bed edits that follow them: the Shields threshold,
//! the Meyer-Peter and Mueller transport, exact conservation of every sediment material from
//! erosion through transport and deposition to voxels, deterministic column choice and
//! determinism of the whole pipeline.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::headless;
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use cw_sim_hydro::columns::{MaterialTables, apply_bed_debt, scan_column};
use cw_sim_hydro::sediment::{MAX_CHANNELS, SedimentParams, root_flag_bits};
use cw_sim_hydro::{
    CellUpdate, Edge, Hydro, HydroConfig, HydroGpu, HydroHandle, InflowSource, RiverCrossing,
    TickInput,
};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

fn registry() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

// ------------------------------------------------------------------------------------------
// The kernel alone: a flat bed of sand under water that flows at a given discharge.

/// Cells per side of the bare grid and the block in the middle that is measured (the border
/// is open and drains, which disturbs the flow near it within the few ticks of the test).
const N: u32 = 48;

struct Bare {
    gpu: HydroGpu,
    params: SedimentParams,
    sand: usize,
    tick: u32,
    /// Sediment of the sand channel that left through the border so far, in BU.
    border_out: u64,
    /// Sediment fed in at the margin so far, in BU.
    border_in: u64,
    /// Voxels of the sand channel that cells have committed so far (the CPU would owe them to
    /// the world), as BU.
    committed_bu: i64,
    _keep: cw_gpu::HeadlessGpu,
}

impl Bare {
    /// Flat bed of the material `name` under `depth_m` of water flowing east at `q_m2_s`.
    fn new(name: &str, depth_m: f64, q_m2_s: f32) -> Option<Self> {
        Self::with_roots(name, depth_m, q_m2_s, 0.0)
    }

    /// Like [`Bare::new`] with `root_pa` Pa of root cohesion in the bed soil.
    fn with_roots(name: &str, depth_m: f64, q_m2_s: f32, root_pa: f32) -> Option<Self> {
        let gpu = headless()?;
        let reg = registry();
        let params = SedimentParams::new(&reg).expect("params");
        let sand = params
            .channel_of(reg.id_of(name).expect("material"))
            .expect("channel");
        let mut hg = HydroGpu::new(gpu.device.clone(), gpu.queue.clone(), N);
        hg.enable_sediment(&params).expect("sediment");
        let updates: Vec<CellUpdate> = (0..N * N)
            .map(|slot| CellUpdate {
                slot,
                mode: CellUpdate::INIT | CellUpdate::STATIC | CellUpdate::FLUX,
                ground_um: 0,
                depth_hu: (depth_m * 1.0e6) as i32,
                flags: ((sand as u32) + 1) << cw_sim_hydro::sediment::SURFACE_CHANNEL_SHIFT
                    | root_flag_bits(root_pa),
                pad: [q_m2_s.to_bits(), 0.0f32.to_bits()],
                ..CellUpdate::default()
            })
            .collect();
        hg.apply_updates(&updates);
        Some(Self {
            gpu: hg,
            params,
            sand,
            tick: 0,
            border_out: 0,
            border_in: 0,
            committed_bu: 0,
            _keep: gpu,
        })
    }

    fn step(&mut self) -> cw_sim_hydro::TickOutput {
        let pending = self.gpu.step(&TickInput {
            tick: self.tick,
            seed: 99,
            origin: (0, 0),
            substeps: 1,
            tick_dt_s: 0.05,
            rain_um: 0.0,
            evap_um: 0.0,
            manning_n: 0.035,
            min_flow_depth_um: 100,
            minimap_mode: None,
            all_tiles_active: true,
            wave_depth_cap_m: 1000.0,
        });
        self.tick += 1;
        let out = self.gpu.finish(pending).expect("tick results");
        if let Some(sed) = &out.sediment {
            self.border_out += sed.border_out_bu[self.sand];
            self.border_in += sed.border_in_bu[self.sand];
            self.committed_bu += sed
                .commits
                .iter()
                .map(|c| i64::from(c.voxels(self.sand)) * 6250)
                .sum::<i64>();
        }
        out
    }

    /// Sum over the central block of the pending bed (BU) of the sand channel.
    fn block_pending(&self) -> i64 {
        let snap = self.gpu.snapshot_sediment().expect("snapshot");
        let mut sum = 0i64;
        for z in 12..N - 12 {
            for x in 12..N - 12 {
                sum +=
                    i64::from(snap.pending_bu[((z * N + x) as usize) * MAX_CHANNELS + self.sand]);
            }
        }
        sum
    }
}

/// Below the critical Shields parameter nothing moves; above it, the bed loses sediment at the
/// rate of the equilibrium transport (Meyer-Peter and Mueller) over the adaptation length.
#[test]
fn shields_threshold_and_mpm_transport() {
    let n_manning = 0.035;
    let depth = 0.5;
    // Below: theta = 0.0034 of a critical 0.035 or so.
    let Some(mut calm) = Bare::new("sand", depth, 0.02) else {
        return;
    };
    let ch = calm.params.channels()[calm.sand];
    let theta_calm = ch.shields(n_manning, depth, 0.02);
    assert!(theta_calm < ch.theta_c, "{theta_calm} vs {}", ch.theta_c);
    calm.step();
    assert_eq!(calm.block_pending(), 0, "nothing erodes below theta_c");
    let snap = calm.gpu.snapshot_sediment().expect("snapshot");
    assert!(snap.suspended_bu.iter().all(|&s| s == 0));

    // Above: the first tick finds no suspended sediment, so the pending bed is exactly minus
    // the erosion of that tick, which has the expectation of the transport formula.
    for q in [0.12f32, 0.4, 1.0] {
        let Some(mut flow) = Bare::new("sand", depth, q) else {
            return;
        };
        let theta = ch.shields(n_manning, depth, f64::from(q));
        assert!(theta > 2.0 * ch.theta_c, "q {q}: theta {theta}");
        flow.step();
        let eroded = -flow.block_pending() as f64;
        let cells = f64::from((N - 24) * (N - 24));
        let qs = ch.mpm_transport_m2_s(theta);
        let cstar = (qs / f64::from(q)).min(0.1);
        let expected_per_cell = ch.settling_m_s * cstar * 0.05 * 1.0e6 / (1.0 - ch.porosity);
        let expected = expected_per_cell * cells;
        eprintln!(
            "q {q}: theta {theta:.3} (critical {:.3}), eroded {eroded:.0} BU, expected {expected:.0}",
            ch.theta_c
        );
        assert!(
            (eroded - expected).abs() < 0.03 * expected + 20.0,
            "q {q}: eroded {eroded} vs expected {expected}"
        );
    }
}

/// Gravel (d = 1 cm) needs a stronger flow than sand to move at all: the same discharge that
/// shifts sand leaves gravel in place.
#[test]
fn gravel_needs_a_stronger_flow_than_sand() {
    let q = 0.1f32;
    let (Some(mut sand), Some(mut gravel)) =
        (Bare::new("sand", 0.5, q), Bare::new("gravel", 0.5, q))
    else {
        return;
    };
    sand.step();
    gravel.step();
    assert!(sand.block_pending() < 0, "sand moves at q = {q}");
    assert_eq!(gravel.block_pending(), 0, "gravel stays at q = {q}");
}

/// Roots raise the critical shear stress of a loam bed: in the same flow the bare bed loses
/// measurably more sediment than the rooted one, exactly nothing when the roots lift the
/// threshold above the shear of the flow, and the books of the water and of the sediment close
/// in integers either way.
#[test]
fn a_rooted_bed_erodes_less_than_a_bare_one_in_the_same_flow() {
    let depth = 0.3;
    // Manning shear 12 q^2 / h^(7/3) = 20 Pa at q = 0.32 (bare loam 12 Pa, with 10 kPa of roots
    // 22 Pa) and 31 Pa at q = 0.4.
    let run = |q: f32, root_pa: f32| -> Option<(i64, i64, u64)> {
        let mut flow = Bare::with_roots("loam", depth, q, root_pa)?;
        let mut prev = None;
        for _ in 0..40 {
            let out = flow.step();
            let now = out.totals.surface_hu + out.totals.soil_hu;
            if let Some(p) = prev {
                // No rain, no evaporation, no soil: the grid only loses what crosses the border.
                assert_eq!(now + out.counters.boundary_out_hu, p, "water books");
            }
            prev = Some(now);
        }
        let snap = flow.gpu.snapshot_sediment().expect("snapshot");
        let (susp, pend) = snap.totals();
        assert_eq!(
            susp[flow.sand] as i64 + pend[flow.sand] + flow.committed_bu + flow.border_out as i64
                - flow.border_in as i64,
            0,
            "sediment books, q {q}, roots {root_pa}"
        );
        Some((-flow.block_pending(), -pend[flow.sand], flow.border_out))
    };
    let (Some(bare), Some(rooted)) = (run(0.32, 0.0), run(0.32, 10_000.0)) else {
        return;
    };
    assert!(bare.0 > 0, "the bare bed erodes below the rooted threshold");
    assert_eq!(rooted.0, 0, "the rooted bed holds at 20 Pa");

    let (Some(bare), Some(rooted)) = (run(0.4, 0.0), run(0.4, 10_000.0)) else {
        return;
    };
    eprintln!(
        "eroded from the block: bare {} BU, rooted {} BU",
        bare.0, rooted.0
    );
    assert!(rooted.0 > 0, "31 Pa is above the rooted threshold too");
    assert!(
        bare.0 as f64 > 1.5 * rooted.0 as f64,
        "bare {} BU against rooted {} BU",
        bare.0,
        rooted.0
    );
}

/// Sediment that is suspended settles at the settling velocity once the bed stops supplying
/// more: after a while nearly everything is on the bed again, and nothing was created or lost.
#[test]
fn suspended_sediment_settles_when_the_bed_stops_eroding() {
    let Some(mut flow) = Bare::new("sand", 0.1, 0.5) else {
        return;
    };
    for _ in 0..4 {
        flow.step();
    }
    let snap = flow.gpu.snapshot_sediment().expect("snapshot");
    let (susp, pend) = snap.totals();
    let peak = susp[flow.sand];
    assert!(peak > 0 && pend[flow.sand] < 0);
    assert_eq!(
        peak as i64 + pend[flow.sand] + flow.committed_bu + flow.border_out as i64
            - flow.border_in as i64,
        0,
        "suspended plus pending plus what left is conserved by erosion"
    );
    // The bed becomes non-erodible (paved) and the water loses its momentum.
    let paved: Vec<CellUpdate> = (0..N * N)
        .map(|slot| CellUpdate {
            slot,
            mode: CellUpdate::STATIC | CellUpdate::FLUX,
            ..CellUpdate::default()
        })
        .collect();
    flow.gpu.apply_updates(&paved);
    for _ in 0..300 {
        flow.step();
    }
    let snap = flow.gpu.snapshot_sediment().expect("snapshot");
    let (susp, pend) = snap.totals();
    let left = susp[flow.sand];
    eprintln!(
        "peak {peak} BU suspended, after 15 s of settling {left} BU; pending {}",
        pend[flow.sand]
    );
    assert!(
        (left as f64) < 0.03 * peak as f64,
        "most sediment has settled: {left} of {peak}"
    );
    assert_eq!(
        left as i64 + pend[flow.sand] + flow.committed_bu + flow.border_out as i64
            - flow.border_in as i64,
        0,
        "nothing was created or lost"
    );
}

// ------------------------------------------------------------------------------------------
// The whole pipeline over a voxel world.

const SIZE_XZ: i32 = 512;
const SIZE_Y: i32 = 192;
const PLATEAU: i32 = 100;

struct River;

impl InflowSource for River {
    fn crossings(&self, min_m: (f64, f64), _max_m: (f64, f64)) -> Vec<RiverCrossing> {
        vec![RiverCrossing {
            edge: Edge::West,
            along_m: min_m.1 + 12.8,
            half_width_m: 1.0,
            discharge_m3_s: 1.5,
            surface_m: 9.2,
            catchment_area_m2: 5.0e5,
        }]
    }
}

struct Scene {
    reg: MaterialRegistry,
    world: VoxelWorld,
    sim: Sim,
    hydro: HydroHandle,
    _gpu: cw_gpu::HeadlessGpu,
}

fn config() -> HydroConfig {
    let mut cfg = HydroConfig {
        window_cells: 64,
        evaporation_mm_per_day: 0.0,
        ..HydroConfig::default()
    };
    cfg.weather.storm_interval_mean_days = 1.0e9;
    cfg
}

/// A tilted (3 %) plateau of granite under 7 to 15 voxels of sand with a channel 2 m wide and
/// 0.8 m deep cut along x through the middle of the window, fed by a river at the west border.
fn scene() -> Option<Scene> {
    scene_with(cw_gpu::SimSubmitQueue::immediate())
}

/// [`scene`] with the hydro tick routed through `submit`.
fn scene_with(submit: cw_gpu::SimSubmitQueue) -> Option<Scene> {
    let gpu = headless()?;
    let reg = registry();
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE_XZ, SIZE_Y, SIZE_XZ),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let sand = Voxel::from_material(reg.id_of("sand").expect("sand"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE_XZ, PLATEAU - 20, SIZE_XZ),
        granite,
    );
    for b in 0..(SIZE_XZ / 32) {
        let top = PLATEAU - b;
        world.fill_box(
            VoxelPos::new(b * 32, PLATEAU - 20, 0),
            VoxelPos::new((b + 1) * 32, top, SIZE_XZ),
            sand,
        );
        world.fill_box(
            VoxelPos::new(b * 32, top - 8, 214),
            VoxelPos::new((b + 1) * 32, PLATEAU + 5, 234),
            Voxel::AIR,
        );
    }
    let (mut hydro, handle) =
        Hydro::new(gpu.device.clone(), gpu.queue.clone(), config(), 7).expect("hydro");
    hydro.set_inflow_source(Arc::new(River));
    hydro.set_submit_queue(submit);
    let mut sim = Sim::new(7);
    sim.add_subsystem(Box::new(hydro), 1);
    handle.set_focus(24.0, 24.0);
    Some(Scene {
        reg,
        world,
        sim,
        hydro: handle,
        _gpu: gpu,
    })
}

impl Scene {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

    fn count(&self, name: &str) -> u64 {
        let id = self.reg.id_of(name).expect("material");
        let b = self.world.bounds();
        let mut n = 0;
        for z in b.min.0.z..b.max.0.z {
            for y in b.min.0.y..b.max.0.y {
                for x in b.min.0.x..b.max.0.x {
                    if self.world.get(VoxelPos::new(x, y, z)).material() == id {
                        n += 1;
                    }
                }
            }
        }
        n
    }
}

/// Sediment of channel `c` unaccounted for by the books (0 when conserved, bu).
fn sediment_identity(l: &cw_sim_hydro::SedimentLedger, c: usize) -> i128 {
    let voxel_bu = 6250i128;
    i128::from(l.grid_suspended_bu[c])
        + i128::from(l.grid_pending_bu[c])
        + voxel_bu
            * (i128::from(l.debt_voxels[c]) + i128::from(l.added_voxels[c])
                - i128::from(l.removed_voxels[c]))
        + i128::from(l.border_out_bu[c])
        - i128::from(l.border_in_bu[c])
        + i128::from(l.exited_suspended_bu[c])
        + i128::from(l.exited_pending_bu[c])
        + i128::from(l.abandoned_bu[c])
}

/// Every sediment material is conserved exactly through erosion, transport, deposition and the
/// edits of the voxel world: suspended plus pending sediment in the grid, voxels owed, voxels
/// added minus removed, sediment that left through the border and what cells took with them
/// add up to zero, and the world's voxel count changes by exactly the edits.
#[test]
fn every_sediment_material_is_conserved_through_the_voxels() {
    let Some(mut s) = scene() else {
        return;
    };
    let sand_before = s.count("sand");
    s.run(1500);
    s.hydro.request_sediment_totals();
    s.run(1);
    let l = s.hydro.sediment();
    let reg = registry();
    let params = SedimentParams::new(&reg).expect("params");
    let ch = params
        .channel_of(reg.id_of("sand").expect("sand"))
        .expect("channel");
    let identity = |c: usize| sediment_identity(&l, c);
    eprintln!(
        "sand: suspended {} pending {} debt {} added {} removed {} out {} abandoned {}",
        l.grid_suspended_bu[ch],
        l.grid_pending_bu[ch],
        l.debt_voxels[ch],
        l.added_voxels[ch],
        l.removed_voxels[ch],
        l.border_out_bu[ch],
        l.abandoned_bu[ch]
    );
    assert!(
        l.removed_voxels[ch] > 50,
        "the river must have cut the bed: {} voxels removed",
        l.removed_voxels[ch]
    );
    for c in 0..MAX_CHANNELS {
        assert_eq!(identity(c), 0, "channel {c} is not conserved: {l:?}");
    }
    let sand_after = s.count("sand");
    assert_eq!(
        i128::from(sand_after) - i128::from(sand_before),
        i128::from(l.added_voxels[ch]) - i128::from(l.removed_voxels[ch]),
        "the voxels of the world change by exactly the edits"
    );
    assert!(s.hydro.stats().ledger_ok, "the water ledger stays exact");
    // Closing the books: flush settles every debt.
    s.hydro.flush_and_stop();
    s.run(1);
    let sand_final = s.count("sand");
    let l = s.hydro.sediment();
    assert_eq!(l.debt_voxels[ch], 0, "the flush settled all debts");
    assert_eq!(
        i128::from(sand_final) - i128::from(sand_before),
        i128::from(l.added_voxels[ch]) - i128::from(l.removed_voxels[ch])
    );
}

/// The same inputs give the same world and the same state, sediment and bed edits included.
#[test]
fn erosion_is_deterministic() {
    let run = || -> Option<(u64, u64)> {
        let mut s = scene()?;
        s.run(600);
        Some((s.sim.state_hash(&s.world), s.world.content_hash()))
    };
    let (Some(a), Some(b)) = (run(), run()) else {
        return;
    };
    assert_eq!(a, b);
}

/// A deferred submit queue that the "render thread" drains one buffer at a time, some ticks
/// not at all, gives exactly the state of immediate submission, and the books still close.
#[test]
fn a_deferred_submit_queue_changes_nothing() {
    let run = |deferred: bool| -> Option<(u64, u64, bool)> {
        let submit = if deferred {
            cw_gpu::SimSubmitQueue::deferred()
        } else {
            cw_gpu::SimSubmitQueue::immediate()
        };
        let mut s = scene_with(submit.clone())?;
        let queue = s._gpu.queue.clone();
        for tick in 0..300u32 {
            s.run(1);
            // 0, 1 or 2 render frames between ticks, each draining one buffer (budget 0).
            for _ in 0..tick % 3 {
                submit.drain(&queue, 0.0, std::time::Duration::MAX);
            }
        }
        s.hydro.request_sediment_totals();
        s.run(1);
        let closed = (0..MAX_CHANNELS).all(|c| sediment_identity(&s.hydro.sediment(), c) == 0);
        Some((
            s.sim.state_hash(&s.world),
            s.world.content_hash(),
            s.hydro.stats().ledger_ok && closed,
        ))
    };
    let (Some(a), Some(b)) = (run(false), run(true)) else {
        return;
    };
    assert!(a.2 && b.2, "ledgers: {a:?} {b:?}");
    assert_eq!((a.0, a.1), (b.0, b.1));
}

// ------------------------------------------------------------------------------------------
// Column choice of the bed edits.

/// Removal takes the highest column with the wanted material on top (the lowest index of equal
/// ones); deposition fills the lowest column; both are the same on every run and the voxel
/// counts change by exactly the applied amounts.
#[test]
fn bed_edits_choose_columns_deterministically() {
    let reg = registry();
    let tables = MaterialTables::new(&reg).expect("tables");
    let params = SedimentParams::new(&reg).expect("params");
    let sand = reg.id_of("sand").expect("sand");
    let loam = reg.id_of("loam").expect("loam");
    let ch_sand = params.channel_of(sand).expect("channel");
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let build = || {
        let mut w = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-8, 0, -8),
            VoxelPos::new(64, 64, 64),
        ));
        w.fill_box(VoxelPos::new(-8, 0, -8), VoxelPos::new(64, 20, 64), granite);
        // A flat sand bed around the cell (no faces: the steps below are within what the
        // bed erosion itself leaves).
        w.fill_box(
            VoxelPos::new(-8, 20, -8),
            VoxelPos::new(12, 30, 12),
            Voxel::from_material(sand),
        );
        // The 16 columns of cell (0, 0): sand of heights 30 + (x + 2 z) % 3, but one loam column.
        for z in 0..4 {
            for x in 0..4 {
                let h = 30 + (x + 2 * z) % 3;
                let m = if (x, z) == (1, 1) { loam } else { sand };
                w.fill_box(
                    VoxelPos::new(x, 20, z),
                    VoxelPos::new(x + 1, h, z + 1),
                    Voxel::from_material(m),
                );
            }
        }
        w
    };
    let height = |w: &VoxelWorld, x: i32, z: i32| -> i32 {
        (0..64)
            .rev()
            .find(|&y| !w.get(VoxelPos::new(x, y, z)).is_air())
            .map_or(0, |y| y + 1)
    };
    let mut debt = [0i32; MAX_CHANNELS];
    debt[ch_sand] = -3;
    let run = || {
        let mut w = build();
        let mut profile = scan_column(&w, &tables, 0, 0, 0);
        let applied = apply_bed_debt(&mut w, &tables, &params, &mut profile, 0, 0, &debt);
        (w, applied)
    };
    let (w1, applied) = run();
    assert_eq!(applied[ch_sand], -3);
    // Heights were 30 + (x + 2z) % 3: 32 at (2,0) and (0,1) -> idx 2 (x=2,z=0), (x=0,z=1) idx 4,
    // (3,2)... the highest columns lose a voxel first; the loam column is never touched.
    let before = build();
    let mut lowered: Vec<(i32, i32, i32)> = Vec::new();
    for z in 0..4 {
        for x in 0..4 {
            let d = height(&before, x, z) - height(&w1, x, z);
            if d != 0 {
                lowered.push((x, z, d));
            }
        }
    }
    eprintln!("lowered columns {lowered:?}");
    assert_eq!(lowered.iter().map(|c| c.2).sum::<i32>(), 3);
    assert!(
        !lowered.iter().any(|c| (c.0, c.1) == (1, 1)),
        "loam is not sand"
    );
    // Same result twice.
    let (w2, _) = run();
    assert_eq!(w1.content_hash(), w2.content_hash());
    // Removals come from columns of the maximal height (32) first, the start among equals
    // depends on the cell by a hash (no stripes), the same on every run.
    assert!(
        lowered.iter().all(|c| height(&before, c.0, c.1) == 32),
        "{lowered:?}"
    );

    // Deposition lands on the lowest columns, lowest index first.
    let mut debt = [0i32; MAX_CHANNELS];
    debt[ch_sand] = 2;
    let mut w = build();
    let mut profile = scan_column(&w, &tables, 0, 0, 0);
    let applied = apply_bed_debt(&mut w, &tables, &params, &mut profile, 0, 0, &debt);
    assert_eq!(applied[ch_sand], 2);
    // Two voxels landed, each on a column of the lowest height (30).
    let raised: Vec<(i32, i32)> = (0..4)
        .flat_map(|z| (0..4).map(move |x| (x, z)))
        .filter(|&(x, z)| height(&w, x, z) != height(&before, x, z))
        .collect();
    assert_eq!(raised.len(), 2, "{raised:?}");
    assert!(raised.iter().all(|&(x, z)| height(&before, x, z) == 30));
    let first_low = raised[0];
    let v = w.get(VoxelPos::new(first_low.0, 30, first_low.1));
    assert_eq!(v.material(), sand);
    assert_eq!(
        v.state() & cw_sim_hydro::columns::REMOLDED_STATE_BIT,
        cw_sim_hydro::columns::REMOLDED_STATE_BIT,
        "deposits are remolded"
    );
}

/// The remolded flag that deposits carry is the one granular matter reads.
#[test]
fn remolded_bit_matches_granular() {
    assert_eq!(
        cw_sim_hydro::columns::REMOLDED_STATE_BIT,
        cw_sim_granular::props::REMOLDED_STATE_BIT
    );
}

/// The channels follow the data: a channel for every granular material, heavier-than-water
/// materials only are active.
#[test]
fn channel_parameters_come_from_the_data() {
    let reg = registry();
    let params = SedimentParams::new(&reg).expect("params");
    let sand = params.channels()[params
        .channel_of(reg.id_of("sand").expect("sand"))
        .expect("channel")];
    let d = f64::from(
        reg.get(sand.material)
            .and_then(|m| m.granular.as_ref())
            .map(|g| g.grain_diameter_m)
            .expect("granular"),
    );
    assert_eq!(sand.diameter_m, d);
    let snow = params.channels()[params
        .channel_of(reg.id_of("snow").expect("snow"))
        .expect("channel")];
    assert!(!snow.active, "snow floats");
}

/// The soil moisture of the window is published to other subsystems: it is the saturation of
/// the soil store of every cell (within the few ticks of the fixed latency), inside the window
/// only.
#[test]
fn soil_moisture_is_published_for_the_window() {
    let Some(mut s) = scene() else {
        return;
    };
    let source = s.hydro.moisture_source();
    assert_eq!(
        source.saturation_at_voxel(200, 100),
        None,
        "nothing before the window exists"
    );
    s.hydro.set_rain_override_mm_h(Some(150.0));
    s.run(300);
    let grid = s.hydro.moisture_grid();
    assert_eq!(grid.cells, 64);
    let snap = s.hydro.snapshot().expect("snapshot");
    let mut compared = 0;
    for slot in 0..64 * 64usize {
        let cap = snap.soil_params[slot][0];
        if cap == 0 {
            continue;
        }
        let now = f64::from(snap.soil_w_hu[slot]) / f64::from(cap) * 255.0;
        let published = f64::from(grid.saturation[slot]);
        // The mirror reports the true saturation, under surface water too.
        assert!(
            (now - published).abs() < 6.0,
            "slot {slot}: soil {now:.1}, published {published}"
        );
        compared += 1;
    }
    assert!(compared > 2000, "{compared} cells compared");
    // The elevation of the surface water of the submerged cells (more than 1 cm deep).
    assert_eq!(grid.water_surface_um.len(), 64 * 64);
    let (mut submerged, mut close) = (0, 0);
    for slot in 0..64 * 64usize {
        let published = grid.water_surface_um[slot];
        let depth = snap.depth_hu[slot];
        if depth > 50_000 && published != cw_sim_hydro::moisture::NO_SURFACE_WATER {
            submerged += 1;
            // the grid is up to 11 ticks old and 150 mm/h of rain raise the water by 2 mm per tick
            let now = snap.ground_um[slot] + depth;
            if (published - now).abs() < 60_000 {
                close += 1;
            }
        }
        if depth < 5_000 && published != cw_sim_hydro::moisture::NO_SURFACE_WATER {
            // shallower than half a centimetre now: it was submerged a moment ago at most
            assert!(
                (published - snap.ground_um[slot]).abs() < 100_000,
                "slot {slot}"
            );
        }
    }
    assert!(submerged > 20, "{submerged} submerged cells");
    assert!(close * 10 >= submerged * 6, "{close} of {submerged} close");
    // and the voxel-column lookup of the trait agrees
    let any = (0..64 * 64usize)
        .find(|&i| grid.water_surface_um[i] != cw_sim_hydro::moisture::NO_SURFACE_WATER);
    assert!(any.is_some());
    // A cell inside the window answers, one outside does not.
    assert!(source.saturation_at_voxel(150, 150).is_some());
    assert!(source.saturation_at_voxel(0, 0).is_none());
}

/// Cost of the sediment kernels at the full window (960 x 960 cells), interleaved pairs of
/// runs with and without sediment (`cargo test --release -p cw_sim_hydro --test erosion
/// bench_sediment_cost -- --ignored --nocapture`). The first rows of the window hold 0.3 m of
/// water over a sand bed flowing at 0.5 m^2/s (a flood over that fraction of the window).
#[test]
#[ignore = "benchmark"]
fn bench_sediment_cost() {
    const BN: u32 = 960;
    let Some(gpu) = headless() else {
        return;
    };
    let reg = registry();
    let params = SedimentParams::new(&reg).expect("params");
    let sand = params
        .channel_of(reg.id_of("sand").expect("sand"))
        .expect("channel");
    let run = |with_sediment: bool, wet_fraction: f64, substeps: u32| -> (f64, f64) {
        let mut hg = HydroGpu::new(gpu.device.clone(), gpu.queue.clone(), BN);
        if with_sediment {
            hg.enable_sediment(&params).expect("sediment");
        }
        let wet_rows = (f64::from(BN) * wet_fraction) as u32;
        let updates: Vec<CellUpdate> = (0..BN * BN)
            .map(|slot| {
                let wet = slot / BN < wet_rows;
                CellUpdate {
                    slot,
                    mode: CellUpdate::INIT | CellUpdate::STATIC | CellUpdate::FLUX,
                    ground_um: 0,
                    depth_hu: if wet { 300_000 } else { 0 },
                    flags: ((sand as u32) + 1) << cw_sim_hydro::sediment::SURFACE_CHANNEL_SHIFT,
                    pad: [if wet { 0.5f32 } else { 0.0 }.to_bits(), 0],
                    ..CellUpdate::default()
                }
            })
            .collect();
        hg.apply_updates(&updates);
        let (mut total, mut sed_ms, mut n) = (0.0f64, 0.0f64, 0u32);
        for tick in 0..60u32 {
            let pending = hg.step(&TickInput {
                tick,
                seed: 5,
                origin: (0, 0),
                substeps,
                tick_dt_s: 0.05,
                rain_um: 0.0,
                evap_um: 0.0,
                manning_n: 0.035,
                min_flow_depth_um: 100,
                minimap_mode: None,
                all_tiles_active: tick == 0,
                wave_depth_cap_m: 3.0,
            });
            let out = hg.finish(pending).expect("tick");
            if tick >= 20 {
                total += f64::from(out.gpu_ms.unwrap_or(0.0));
                if let Some([a, e]) = out.sediment_ms {
                    sed_ms += f64::from(a) * f64::from(substeps) + f64::from(e);
                }
                n += 1;
            }
        }
        (total / f64::from(n), sed_ms / f64::from(n))
    };
    for (label, frac) in [("10 % wet", 0.1), ("50 % wet", 0.5), ("all wet", 1.0)] {
        let mut diffs = Vec::new();
        let mut sed_only = Vec::new();
        let mut offs = Vec::new();
        for _ in 0..4 {
            let a = run(true, frac, 2);
            let b = run(false, frac, 2);
            diffs.push(a.0 - b.0);
            sed_only.push(a.1);
            offs.push(b.0);
        }
        diffs.sort_by(f64::total_cmp);
        sed_only.sort_by(f64::total_cmp);
        offs.sort_by(f64::total_cmp);
        println!(
            "{label}: sediment adds {:.2} ms per tick (median of 4 interleaved pair differences; range {:.2} to {:.2}); kernel timestamps {:.2} ms",
            (diffs[1] + diffs[2]) / 2.0,
            diffs[0],
            diffs[3],
            (sed_only[1] + sed_only[2]) / 2.0
        );
        println!(
            "{label}: tick without sediment {:.2} ms (median of 4)",
            (offs[1] + offs[2]) / 2.0
        );
    }
}

/// A removal in a cell that has a face (a cut bank) takes the voxel at the toe of the face, the
/// lowest one with free gas beside it, not the top of the column.
#[test]
fn bed_edits_take_the_toe_of_a_face() {
    let reg = registry();
    let tables = MaterialTables::new(&reg).expect("tables");
    let params = SedimentParams::new(&reg).expect("params");
    let loam = reg.id_of("loam").expect("loam");
    let ch = params.channel_of(loam).expect("channel");
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(64, 64, 64),
    ));
    w.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(64, 20, 64), granite);
    // A slab of loam 12 voxels high over x < 12, the bed of granite beyond it: cell (2, 1)
    // (voxels x 8..12, z 4..8) holds the east face of the slab.
    w.fill_box(
        VoxelPos::new(0, 20, 0),
        VoxelPos::new(12, 32, 64),
        Voxel::from_material(loam),
    );
    let mut debt = [0i32; MAX_CHANNELS];
    debt[ch] = -1;
    let mut profile = scan_column(&w, &tables, 0, 0, 0);
    let applied = apply_bed_debt(&mut w, &tables, &params, &mut profile, 2, 1, &debt);
    assert_eq!(applied[ch], -1);
    // the toe voxel of one of the four columns of the east face is gone; the column above it
    // still stands (it is unsupported now, the granular simulation drops it)
    let z = (4..8)
        .find(|&z| w.get(VoxelPos::new(11, 20, z)).is_air())
        .expect("a toe voxel was removed");
    assert!(
        !w.get(VoxelPos::new(11, 31, z)).is_air(),
        "the top is intact"
    );
    let removed = (8..12)
        .flat_map(|x| (4..8).flat_map(move |z| (20..32).map(move |y| (x, y, z))))
        .filter(|&(x, y, z)| w.get(VoxelPos::new(x, y, z)).is_air())
        .count();
    assert_eq!(removed, 1, "exactly one voxel");
    // the profile follows: the column drops by one voxel (what is above it falls)
    assert_eq!(profile.ground_y(11, z), 31);
}
