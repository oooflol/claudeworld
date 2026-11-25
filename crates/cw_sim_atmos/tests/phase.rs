//! Phase changes in a voxel world: ice that melts in a warm sealed room and its water that
//! flows, water that boils next to a hot source and vapour that condenses on a cold ceiling.
//! The water is counted in every form (voxels, vapour, liquid the world still owes) and the
//! energy ledger must stay exact.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::{Kind, Rig, headless};
use cw_core::coords::VoxelPos;
use cw_data::{GasRegistry, MaterialRegistry};
use cw_sim::Sim;
use cw_sim_atmos::config::AmbientConfig;
use cw_sim_atmos::{Atmos, AtmosConfig, AtmosHandle, HeatTables, MatterStatics, SLOTS};
use cw_sim_fluid3d::{Fluid3d, Fluid3dConfig};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

const GROUND: i32 = 160;
/// The warm room: interior cells 4..10 x 8..12 x 4..10, in voxels 32..80 x 64..96 x 32..80.
const ROOM_MIN: [i32; 3] = [4, 8, 4];
const ROOM_MAX: [i32; 3] = [10, 12, 10];

struct Room {
    reg: MaterialRegistry,
    heat: HeatTables,
    world: VoxelWorld,
    sim: Sim,
    handle: AtmosHandle,
    ticks: u64,
    _gpu: cw_gpu::HeadlessGpu,
}

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

impl Room {
    fn new() -> Option<Self> {
        let gpu = headless()?;
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let gases = GasRegistry::load_bundled().expect("gases");
        let heat = HeatTables::new(&reg, &gases).expect("heat");
        let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(1024, 320, 1024)));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(p(0, 0, 0), p(1024, GROUND, 1024), granite);
        world.fill_box(
            p(ROOM_MIN[0] * 8, ROOM_MIN[1] * 8, ROOM_MIN[2] * 8),
            p(ROOM_MAX[0] * 8, ROOM_MAX[1] * 8, ROOM_MAX[2] * 8),
            Voxel::AIR,
        );
        let cfg = AtmosConfig {
            window_cells: [32, 24, 32],
            ambient: AmbientConfig {
                sea_level_y_m: 0.0,
                ..AmbientConfig::default()
            },
            ..AtmosConfig::default()
        };
        let (atmos, handle) =
            Atmos::new(gpu.device.clone(), gpu.queue.clone(), cfg, &gases, &reg).expect("atmos");
        let (fluid, _) = Fluid3d::new(Fluid3dConfig {
            check_conservation: true,
            ..Fluid3dConfig::default()
        });
        let mut sim = Sim::new(3);
        // The voxel water first: the atmosphere only reads the voxels and edits phase changes.
        sim.add_subsystem(Box::new(fluid), 1);
        sim.add_subsystem(Box::new(atmos), 1);
        Some(Self {
            reg,
            heat,
            world,
            sim,
            handle,
            ticks: 0,
            _gpu: gpu,
        })
    }

    fn id(&self, name: &str) -> cw_core::ids::MaterialId {
        self.reg.id_of(name).expect("material")
    }

    fn run(&mut self, n: u64) {
        self.handle.set_focus(5.2, 9.0, 5.2);
        for _ in 0..n {
            self.sim.tick(&mut self.world, &self.reg);
        }
        self.ticks += n;
    }

    /// Runs until the last executed tick is the one after a heat run: then the GPU state, the
    /// voxels and the books of the phase changes describe the same moment.
    fn run_to_checkpoint(&mut self) {
        let mut n = 0;
        while !(self.ticks > 2 && (self.ticks - 1) % 20 == 1) {
            self.run(1);
            n += 1;
            assert!(n < 100);
        }
    }

    /// The statics of a whole cell of granite (without contacts).
    fn rock_capacity_j_k(&self) -> f64 {
        let i = self.id("granite").index();
        512.0 * f64::from(self.heat.materials[i].capacity_j_k)
    }

    /// Fill steps of water voxels and ice voxels in the region around the room.
    fn voxel_water(&self) -> (u64, u64) {
        let (water, ice) = (self.id("water"), self.id("ice"));
        let (mut steps, mut ice_voxels) = (0u64, 0u64);
        for z in 24..104 {
            for y in 56..112 {
                for x in 24..104 {
                    let v = self.world.get(p(x, y, z));
                    if v.material() == water {
                        steps += u64::from(if v.aux() == 0 { 255 } else { v.aux() });
                    } else if v.material() == ice {
                        ice_voxels += 1;
                    }
                }
            }
        }
        (steps, ice_voxels)
    }

    /// All the water in micromoles: liquid voxels, ice (as the liquid it melts to), vapour in the
    /// window and the liquid that the world still owes.
    fn water_umol(&self) -> u128 {
        let v = self.heat.vapour.as_ref().expect("vapour");
        let (steps, ice_voxels) = self.voxel_water();
        let melt_steps = {
            let ice = self.id("ice").index();
            let tr = &self.heat.transitions[usize::from(self.heat.materials[ice].transition)];
            u64::from(tr.product_fill)
        };
        let snap = self.handle.snapshot().expect("snapshot").expect("window");
        let vapour: u128 = (0..snap.grid.moles.len() / SLOTS)
            .map(|c| u128::from(snap.grid.moles[c * SLOTS + v.species]))
            .sum();
        let owed = self.handle.stats().water_debt_steps;
        let liquid = steps + owed + ice_voxels * melt_steps;
        u128::from(liquid) * u128::from(v.step_umol) + vapour
    }
}

#[test]
fn ice_block_in_a_warm_sealed_room_melts_at_the_energy_balance_rate_and_the_water_flows() {
    let Some(mut room) = Room::new() else { return };
    // An ice block of 2 x 2 x 2 cells floats in the room (nothing here lets it fall).
    let ice = Voxel::from_material(room.id("ice"));
    let block_lo = [6, 9, 6];
    room.world.fill_box(
        p(block_lo[0] * 8, block_lo[1] * 8, block_lo[2] * 8),
        p(
            (block_lo[0] + 2) * 8,
            (block_lo[1] + 2) * 8,
            (block_lo[2] + 2) * 8,
        ),
        ice,
    );
    room.run(60);
    // Warm the room: walls and air at 340 K, the ice stays at its melting point.
    let t_room = 340.0;
    let t_amb = 288.0;
    let dj = (room.rock_capacity_j_k() * (t_room - t_amb)) as i32;
    for z in ROOM_MIN[2] - 1..=ROOM_MAX[2] {
        for y in ROOM_MIN[1] - 1..=ROOM_MAX[1] {
            for x in ROOM_MIN[0] - 1..=ROOM_MAX[0] {
                let inside = (ROOM_MIN[0]..ROOM_MAX[0]).contains(&x)
                    && (ROOM_MIN[1]..ROOM_MAX[1]).contains(&y)
                    && (ROOM_MIN[2]..ROOM_MAX[2]).contains(&z);
                if inside {
                    // 21.7 mol of air x 20.8 J/(mol K) x 52 K, in mJ.
                    room.handle.add_source([x, y, z], [0; SLOTS], 23_400_000);
                } else {
                    room.handle.add_heat([x, y, z], dj);
                }
            }
        }
    }
    room.run_to_checkpoint();
    let water_before = room.water_umol();
    // Integrate the convective inflow into the block from the air temperature next to it.
    let h = f64::from(cw_sim_atmos::heat::CONVECTIVE_COEFFICIENT_W_M2K);
    let area_m2 = 24.0 * 0.64;
    let mut inflow_j = 0.0;
    let mut last = room.ticks;
    for _ in 0..40 {
        room.run(200);
        let snap = room.handle.snapshot().expect("snapshot").expect("window");
        let mut t_air = 0.0;
        for c in [[5, 10, 7], [8, 10, 7], [7, 8, 7], [7, 11, 7]] {
            let (cell, _) = snap.cell(c).expect("cell");
            let cv: f64 = (0..SLOTS)
                .map(|i| f64::from(cell.moles[i]) * 1.0e-6 * 20.8)
                .sum();
            t_air += f64::from(cell.energy) * 1.0e-3 / cv / 4.0;
        }
        inflow_j += h * area_m2 * (t_air - 273.15) * (room.ticks - last) as f64 * 0.05;
        last = room.ticks;
    }
    let stats = room.handle.stats();
    let melted = stats.melted_voxels;
    assert!(melted >= 6, "only {melted} voxels melted");
    // Energy balance: the latent heat of the melted voxels plus what the cells hold towards the
    // next one is the heat that came in.
    let ice_id = room.id("ice").index();
    let tr = room.heat.transitions[usize::from(room.heat.materials[ice_id].transition)].clone();
    let snap = room.handle.snapshot().expect("snapshot").expect("window");
    let mut progress_j = 0.0;
    for z in 0..2usize {
        for y in 0..2usize {
            for x in 0..2usize {
                let cell = [
                    block_lo[0] + x as i32,
                    block_lo[1] + y as i32,
                    block_lo[2] + z as i32,
                ];
                let g = [
                    cell[0].rem_euclid(32),
                    cell[1].rem_euclid(24),
                    cell[2].rem_euclid(32),
                ];
                let slot = (g[2] as usize * 24 + g[1] as usize) * 32 + g[0] as usize;
                let m = MatterStatics::from_words(&snap.grid.matter_stat[slot * 8..slot * 8 + 8]);
                if m.l_up_j > 0 {
                    let over = f64::from(snap.grid.matter[slot]) - m.plateau_start_j();
                    progress_j += over.max(0.0);
                }
            }
        }
    }
    let absorbed_j = melted as f64 * tr.latent_event_j + progress_j;
    let ratio = absorbed_j / inflow_j;
    eprintln!(
        "ice: {melted} voxels melted, latent heat absorbed {absorbed_j:.3e} J, convective inflow {inflow_j:.3e} J (ratio {ratio:.3})"
    );
    assert!(
        (0.7..1.3).contains(&ratio),
        "latent heat absorbed {absorbed_j:.3e} J, convective inflow {inflow_j:.3e} J (ratio {ratio:.2})"
    );
    // The water went down: after the run it lies on the floor of the room, not in the block.
    room.run_to_checkpoint();
    let (steps, ice_left) = room.voxel_water();
    assert!(ice_left < 8 * 512, "no ice melted");
    let mut low = 0u64;
    let water = room.id("water");
    for z in 24..104 {
        for x in 24..104 {
            for y in 56..72 {
                let v = room.world.get(p(x, y, z));
                if v.material() == water {
                    low += u64::from(if v.aux() == 0 { 255 } else { v.aux() });
                }
            }
        }
    }
    assert!(
        low as f64 > 0.8 * steps as f64,
        "{low} of {steps} fill steps on the floor"
    );
    // Water is exact in every form, and so is the energy ledger.
    assert_eq!(room.water_umol(), water_before, "water changed");
    let ledger = room.handle.ledger();
    assert!(ledger.is_exact(), "{:?}", ledger.violations);
    assert!(ledger.checks > 10);
}

#[test]
fn water_next_to_a_hot_source_boils_and_vapour_condenses_on_a_cold_ceiling() {
    let Some(mut room) = Room::new() else { return };
    let granite = Voxel::from_material(room.id("granite"));
    let water = Voxel::from_material(room.id("water"));
    // A cup of granite on the floor of the room with a pool of 4 x 4 voxels of water in it,
    // in the cell (4, 8, 6) next to the west wall (cell (3, 8, 6)), which is a hot source.
    room.world.fill_box(p(32, 64, 48), p(38, 65, 54), granite);
    room.world.fill_box(p(33, 64, 49), p(37, 65, 53), water);
    room.run(60);
    // The hot cell, and a ceiling of the room cooled to its freezing point.
    let hot_j = (room.rock_capacity_j_k() * (1400.0 - 288.0)) as i32;
    room.handle.add_heat([3, 8, 6], hot_j);
    let cold_j = (room.rock_capacity_j_k() * (273.0 - 288.0)) as i32;
    for z in ROOM_MIN[2]..ROOM_MAX[2] {
        for x in ROOM_MIN[0]..ROOM_MAX[0] {
            room.handle.add_heat([x, ROOM_MAX[1], z], cold_j);
        }
    }
    room.run_to_checkpoint();
    let total = room.water_umol();
    assert!(total > 0);
    let mut checked = 0;
    for _ in 0..30 {
        room.run(200);
        room.run_to_checkpoint();
        assert_eq!(
            room.water_umol(),
            total,
            "water changed at tick {}",
            room.ticks
        );
        checked += 1;
    }
    assert!(checked > 0);
    let stats = room.handle.stats();
    eprintln!(
        "boil: {} steps boiled, {} condensed, {} owed to the world, water {} umol",
        stats.boiled_steps, stats.condensed_steps, stats.water_debt_steps, total
    );
    assert!(
        stats.boiled_steps > 100,
        "{} steps boiled",
        stats.boiled_steps
    );
    assert!(
        stats.condensed_steps > 20,
        "{} steps condensed",
        stats.condensed_steps
    );
    let ledger = room.handle.ledger();
    assert!(ledger.is_exact(), "{:?}", ledger.violations);
}

/// Vapour above saturation condenses where the gas is cold, takes its heat to the cell, and
/// every joule and every micromole of it is booked: the cold ceiling cools the gas under it.
#[test]
fn vapour_condenses_under_a_cold_ceiling_with_exact_books() {
    let Some(gpu) = headless() else { return };
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let heat = HeatTables::new(&reg, &gases).expect("heat");
    let vapour = heat.vapour.clone().expect("vapour");
    let granite = reg.id_of("granite").expect("granite").index();
    let m = heat.materials[granite];
    let rock = MatterStatics {
        capacity_j_k: (512.0 * f64::from(m.capacity_j_k)).round() as u32,
        conductivity_w_mk: m.conductivity_w_mk,
        emissivity_u8: 230,
        ..MatterStatics::default()
    };
    let mut rig = Rig::new(gpu, [16, 16, 16], 0.0, 0.0);
    rig.set_vapour(&vapour);
    // The gas of the room at 300 K with 3 kPa of vapour (the saturation pressure is 3.5 kPa).
    let t_gas: f64 = 300.0;
    let base = rig.ambient_state(8, 512);
    let mut room_gas = base;
    let n_total: f64 = base.moles.iter().map(|&n| f64::from(n)).sum();
    let n_vapour = (3000.0 * 0.512 / (8.314_462_618 * t_gas) * 1.0e6).round();
    room_gas.moles[vapour.species] = n_vapour as u32;
    let cv: f64 = (0..SLOTS)
        .map(|i| f64::from(room_gas.moles[i]) * 1.0e-6 * rig.gases.cv_j_molk[i])
        .sum();
    room_gas.energy = (t_gas * cv * 1000.0) as u32;
    assert!(n_total > 0.0);
    let in_room = |c: [i32; 3]| c.iter().all(|&v| (5..11).contains(&v));
    rig.init_scene(|c| {
        if in_room(c) {
            Kind::Gas(room_gas)
        } else if c[1] == 11 && (5..11).contains(&c[0]) && (5..11).contains(&c[2]) {
            // The cold ceiling.
            Kind::Matter(rock, 270.0)
        } else {
            Kind::Matter(rock, 300.0)
        }
    });
    rig.heat = Some((20, 1.0));
    let h2o = vapour.species;
    let first = rig.snapshot();
    let total0: u64 = (0..16 * 16 * 16)
        .map(|c| u64::from(first.moles[c * SLOTS + h2o]))
        .sum();
    let mut condensed = 0u64;
    let mut bound_mj: i128 = 0;
    for t in 0..6000 {
        rig.step(t % 500 == 499);
    }
    for events in &rig.heat_events {
        for c in &events.condensed {
            condensed += u64::from(c.steps);
            bound_mj -= i128::from(c.released_j) * 1000 - i128::from(c.gas_mj);
            // It happens in the row of gas cells under the ceiling, never lower.
            let y = (c.slot / 16) % 16;
            assert_eq!(y, 10, "condensation in row {y}");
            assert!(c.to_gas, "cells of gas hold no matter");
        }
    }
    eprintln!(
        "rig: {condensed} steps condensed in {} events",
        rig.heat_events
            .iter()
            .map(|e| e.condensed.len())
            .sum::<usize>()
    );
    assert!(condensed > 5, "{condensed} steps condensed");
    let end = rig.snapshot();
    let total1: u64 = (0..16 * 16 * 16)
        .map(|c| u64::from(end.moles[c * SLOTS + h2o]))
        .sum();
    // Every micromole of vapour that left the gas became fill steps of liquid.
    assert_eq!(
        total0 - total1,
        condensed * u64::from(vapour.step_umol),
        "vapour and liquid do not add up"
    );
    // Energy: gas (mJ) + matter (1000 x J) + the latent account does not change. The cells of
    // gas pass the heat the vapour released to the gas, the ceiling gave its heat by convection.
    let before = Rig::totals(&first);
    let after = Rig::totals(&end);
    let e = |t: &[u64; cw_sim_atmos::QUANTITIES]| {
        i128::from(t[SLOTS]) + 1000 * i128::from(t[cw_sim_atmos::MATTER_ENERGY])
    };
    assert_eq!(e(&after) - e(&before), -bound_mj);
}
