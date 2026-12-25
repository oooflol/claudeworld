//! Industry acceptance (M8 task B): the reaction engine, pipes and tanks, rupture, power and
//! pollution, with the exact ledgers closed after every run.

#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::ids::MaterialId;
use cw_data::{GasRegistry, MachineRegistry, MaterialRegistry, PlantRegistry, ReactionRegistry};
use cw_sim::{PollutionPort, Sim};
use cw_sim_chem::{Industry, IndustryConfig, IndustryHandle, IndustrySnapshot, MachineId};
use cw_voxel::{VoxelBounds, VoxelWorld};
use std::sync::Arc;

fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(64, 64, 64),
    ));
    for x in -2..2 {
        for y in -2..2 {
            for z in -2..2 {
                w.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    w
}

struct Rig {
    sim: Sim,
    world: VoxelWorld,
    mats: Arc<MaterialRegistry>,
    gases: GasRegistry,
    h: IndustryHandle,
    port: PollutionPort,
}

impl Rig {
    fn new() -> Self {
        Self::with(|_| {})
    }

    /// A rig whose `Industry` is adjusted by `f` before it is registered.
    fn with(f: impl FnOnce(&mut Industry)) -> Self {
        let mats = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let gases = GasRegistry::load_bundled().expect("gases");
        let machines = MachineRegistry::load_bundled().expect("machines");
        let reactions = ReactionRegistry::load_bundled(&mats, &gases).expect("reactions");
        let (mut industry, h) = Industry::new(
            Arc::clone(&mats),
            Arc::new(gases.clone()),
            Arc::new(machines),
            &reactions,
            IndustryConfig::default(),
        )
        .expect("industry");
        let port = PollutionPort::new();
        industry.set_pollution(port.clone());
        f(&mut industry);
        let mut sim = Sim::new(7);
        sim.add_subsystem(Box::new(industry), 1);
        Self {
            sim,
            world: world(),
            mats,
            gases,
            h,
            port,
        }
    }

    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.mats);
        }
    }

    fn snap(&self) -> Arc<IndustrySnapshot> {
        self.h.snapshot()
    }

    fn mat(&self, name: &str) -> MaterialId {
        self.h.material_id(name).expect("material")
    }

    fn gas(&self, name: &str) -> usize {
        self.h.gas_index(name).expect("gas")
    }

    fn place(&self, def: &str, x: i32) -> MachineId {
        self.h
            .place_machine(def, VoxelPos::new(x, 0, 1))
            .expect("machine")
    }

    /// Solid of a material in one machine, in mg (after the last tick).
    fn solid_mg(&self, id: MachineId, name: &str) -> u64 {
        let mat = self.mat(name);
        self.snap()
            .machine(id)
            .expect("machine")
            .solids_mg
            .iter()
            .find(|(m, _)| *m == mat)
            .map_or(0, |(_, mg)| *mg)
    }

    /// Gas of a species in one machine, in µmol.
    fn gas_umol(&self, id: MachineId, name: &str) -> u64 {
        self.snap().machine(id).expect("machine").gases_umol[self.gas(name)]
    }

    /// Gas of a species released to the atmosphere so far, in µmol.
    fn vented(&self, name: &str) -> u128 {
        self.snap().ledger.vented_umol[self.gas(name)]
    }

    /// Total gas of a species in all machines, in µmol.
    fn total_gas(&self, name: &str) -> u64 {
        let g = self.gas(name);
        self.snap().machines.iter().map(|m| m.gases_umol[g]).sum()
    }

    fn assert_exact(&self) {
        let r = self.sim.check_invariants(&self.world);
        assert!(r.iter().all(|(_, r)| r.is_ok()), "{r:?}");
        let s = self.snap();
        assert!(s.ledger_ok, "{:?}", s.violations);
    }

    /// Mass of everything the industry has loaded minus what was extracted, against the mass in
    /// the machines and in the atmosphere, in mg: (initial, final).
    fn mass_mg(&self) -> (f64, f64) {
        let s = self.snap();
        let gas_mg = |umol: &[u128]| -> f64 {
            umol.iter()
                .enumerate()
                .map(|(i, n)| {
                    let g = self
                        .gases
                        .get(cw_data::GasId(i as u8))
                        .expect("species")
                        .molar_mass_g_mol;
                    *n as f64 * f64::from(g) * 1.0e-3
                })
                .sum()
        };
        let initial: f64 = s
            .ledger
            .loaded_solid_mg
            .values()
            .map(|v| *v as f64)
            .sum::<f64>()
            + gas_mg(&s.ledger.loaded_gas_umol);
        let in_machines: f64 = s
            .machines
            .iter()
            .map(|m| m.solid_total_mg as f64)
            .sum::<f64>()
            + gas_mg(
                &(0..self.gases.len())
                    .map(|g| u128::from(self.total_gas_index(g)))
                    .collect::<Vec<_>>(),
            );
        let extracted: f64 = s
            .ledger
            .extracted_solid_mg
            .values()
            .map(|v| *v as f64)
            .sum();
        (
            initial,
            in_machines + extracted + gas_mg(&s.ledger.vented_umol),
        )
    }

    fn total_gas_index(&self, g: usize) -> u64 {
        self.snap().machines.iter().map(|m| m.gases_umol[g]).sum()
    }
}

#[test]
fn charcoal_pyrolysis_needs_the_air_shut_out() {
    // Closed vent, no air: oak turns into charcoal and gas.
    let mut r = Rig::new();
    let kiln = r.place("kiln", 0);
    r.h.load_solid(kiln, r.mat("oak_wood"), 20_000);
    r.h.set_vent(kiln, true);
    r.h.add_heat_j(kiln, 1.5e7);
    r.run(400);
    assert_eq!(
        r.solid_mg(kiln, "oak_wood"),
        0,
        "all the wood was processed"
    );
    let charcoal = r.solid_mg(kiln, "charcoal");
    assert!(
        charcoal.abs_diff(6_000) <= 20,
        "0.30 kg of charcoal per kg of oak, got {charcoal} mg"
    );
    for gas in ["CO", "CO2", "H2O", "H2", "N2"] {
        let total = r.gas_umol(kiln, gas) + r.vented(gas) as u64;
        assert!(total > 0, "pyrolysis makes {gas}");
    }
    r.assert_exact();
    let (m0, m1) = r.mass_mg();
    assert!(
        ((m0 - m1) / m0).abs() < 0.02,
        "mass closes within the data: {m0} -> {m1}"
    );

    // Air blown in all the time (more than 5 % oxygen): the wood burns, nothing is pyrolysed.
    let mut air = Rig::new();
    let kiln = air.place("kiln", 0);
    air.h.load_solid(kiln, air.mat("oak_wood"), 20_000);
    air.h.set_vent(kiln, true);
    air.h.add_heat_j(kiln, 1.5e7);
    let o2 = air.gas("O2");
    for _ in 0..100 {
        air.h.load_gas(kiln, o2, 20_000);
        air.run(1);
        assert_eq!(
            air.solid_mg(kiln, "charcoal"),
            0,
            "no charcoal with air in the kiln"
        );
    }
    assert!(
        air.solid_mg(kiln, "oak_wood") < 20_000,
        "the wood burns instead"
    );
    air.assert_exact();
}

#[test]
fn iron_smelting_in_the_bloomery_closes_the_books() {
    let mut r = Rig::new();
    let furnace = r.place("bloomery_furnace", 0);
    r.h.load_solid(furnace, r.mat("hematite"), 50_000);
    r.h.load_solid(furnace, r.mat("charcoal"), 11_000);
    r.h.set_vent(furnace, true);
    r.h.add_heat_j(furnace, 1.5e8);
    r.run(600);
    let iron = r.solid_mg(furnace, "iron_ingot");
    let slag = r.solid_mg(furnace, "slag");
    assert!(
        iron.abs_diff(31_795) <= 60,
        "0.6359 kg per kg of ore: {iron} mg"
    );
    assert!(
        slag.abs_diff(5_285) <= 20,
        "0.1057 kg per kg of ore: {slag} mg"
    );
    assert_eq!(r.solid_mg(furnace, "hematite"), 0);
    assert_eq!(r.solid_mg(furnace, "charcoal"), 0);
    assert!(
        r.vented("CO") > 0 && r.vented("CO2") > 0,
        "reduction gas leaves"
    );
    r.assert_exact();
    let (m0, m1) = r.mass_mg();
    assert!(
        ((m0 - m1) / m0).abs() < 0.02,
        "mass closes within the data: {m0} -> {m1}"
    );
}

#[test]
fn limestone_calcines_to_quicklime_and_co2() {
    let mut r = Rig::new();
    let kiln = r.place("kiln", 0);
    r.h.load_solid(kiln, r.mat("limestone"), 50_000);
    r.h.set_vent(kiln, true);
    r.h.add_heat_j(kiln, 3.6e7);
    r.run(300);
    let lime = r.solid_mg(kiln, "quicklime");
    assert!(
        lime.abs_diff(28_585) <= 40,
        "0.5717 kg per kg of stone: {lime} mg"
    );
    assert_eq!(r.solid_mg(kiln, "limestone"), 0);
    let co2 = r.vented("CO2") as u64 + r.gas_umol(kiln, "CO2");
    assert!(
        co2.abs_diff(486_635) <= 700,
        "9.7327 mol per kg: {co2} umol"
    );
    r.assert_exact();
}

/// A boiler with two branches: steam through a turbine into an open exhaust pipe, and steam into
/// an electrolyser that fills a tank. The turbine is wired to the electrolyser.
struct Chain {
    boiler: MachineId,
    turbine: MachineId,
    electrolyzer: MachineId,
    tank: MachineId,
    exhaust: MachineId,
}

fn build_chain(r: &Rig) -> Chain {
    let boiler = r.place("boiler", 0);
    let turbine = r.place("steam_turbine", 4);
    let electrolyzer = r.place("electrolyzer", 8);
    let tank = r.place("pressure_tank", 12);
    let exhaust = r.place("gas_pipe", 16);
    r.h.connect_pipe(boiler, turbine, 5.0e-6);
    r.h.connect_pipe(turbine, exhaust, 5.0e-6);
    r.h.connect_pipe(boiler, electrolyzer, 5.0e-6);
    r.h.connect_pipe(electrolyzer, tank, 5.0e-6);
    r.h.connect_power(turbine, electrolyzer);
    r.h.set_vent(exhaust, true);
    r.h.load_solid(boiler, r.mat("water"), 2_000_000);
    r.h.set_firebox_w(boiler, 20_000.0);
    // The plant is pre-warmed (the boiler walls alone are 120 kJ/K, heating them from cold takes
    // minutes), and the pipework is hot too: steam condenses on cold walls, as it should.
    r.h.add_heat_j(boiler, 1.7e7);
    r.h.add_heat_j(turbine, 2.0e6);
    r.h.add_heat_j(electrolyzer, 1.0e6);
    r.h.add_heat_j(tank, 2.6e6);
    Chain {
        boiler,
        turbine,
        electrolyzer,
        tank,
        exhaust,
    }
}

#[test]
fn steam_drives_a_turbine_that_powers_the_electrolyzer() {
    let mut r = Rig::new();
    let c = build_chain(&r);
    let mut peak_pa = 0.0f64;
    for _ in 0..24 {
        r.run(100);
        let s = r.snap();
        let b = s.machine(c.boiler).expect("boiler");
        peak_pa = peak_pa.max(b.pressure_pa);
    }
    let s = r.snap();
    assert!(s.ruptures.is_empty(), "{:?}", s.ruptures);
    assert!(
        peak_pa > 2.0e5,
        "the boiler builds steam pressure: peak {peak_pa} Pa"
    );
    let e = s.energy;
    assert!(e.shaft_generated_j > 1.0e3, "the turbine runs: {e:?}");
    assert!(e.work_done_j > 1.0e3, "the electrolyzer works: {e:?}");
    assert!(
        e.work_done_j <= e.power_allocated_j * (1.0 + 1e-9) + 1e-6
            && e.power_allocated_j <= e.shaft_generated_j * (1.0 + 1e-9) + 1e-6,
        "consumed never exceeds generated: {e:?}"
    );
    assert!(
        r.total_gas("H2") > 0 && r.total_gas("O2") > 0,
        "water was split"
    );
    let _ = (c.turbine, c.electrolyzer, c.tank, c.exhaust);
    r.assert_exact();
    // The gas books: the hydrogen and the oxygen come from the electrolysis only; the steam is
    // the water that left the boiler as liquid.
    let l = &s.ledger;
    let h2 = r.gas("H2");
    assert_eq!(
        l.reacted_gas_umol[h2] as u64,
        r.total_gas("H2") + l.vented_umol[h2] as u64
    );
}

#[test]
fn a_power_tap_never_gets_more_than_the_turbine_makes_and_is_booked() {
    let mut r = Rig::new();
    let c = build_chain(&r);
    // Far more than the 12 kW turbine can give: the tap takes all of it, the electrolyzer none.
    r.h.set_power_tap_w(c.electrolyzer, 1.0e9);
    r.run(600);
    let s = r.snap();
    let t = s.machine(c.turbine).expect("turbine");
    let el = s.machine(c.electrolyzer).expect("electrolyzer");
    assert!(t.power_out_w > 0.0, "the turbine runs");
    assert!(
        (el.power_exported_w - t.power_out_w).abs() <= 1e-9 * t.power_out_w,
        "the tap gets exactly what the network made: {} of {} W",
        el.power_exported_w,
        t.power_out_w
    );
    assert_eq!(el.power_in_w, 0.0, "taps are served first");
    let e = s.energy;
    assert!(e.power_exported_j > 0.0);
    assert!((e.power_exported_j - el.exported_j).abs() <= 1e-9 * e.power_exported_j);
    assert!(e.power_allocated_j + e.power_exported_j <= e.shaft_generated_j * (1.0 + 1e-9) + 1e-6);
    // A small tap leaves the rest to the electrolyzer.
    r.h.set_power_tap_w(c.electrolyzer, 25.0);
    r.run(200);
    let s = r.snap();
    let el = s.machine(c.electrolyzer).expect("electrolyzer");
    assert_eq!(el.power_exported_w, 25.0);
    assert!(el.power_in_w > 0.0, "the electrolyzer takes the rest");
    r.assert_exact();
}

#[test]
fn overpressure_ruptures_a_sealed_tank_and_vents_exactly() {
    let mut r = Rig::new();
    let tank = r.place("pressure_tank", 0);
    let h2 = r.gas("H2");
    // 40 mol in 20 L at 293 K: 4.87 MPa, below the 5 MPa rating.
    r.h.load_gas(tank, h2, 40_000_000);
    r.run(3);
    assert!(
        !r.snap().machine(tank).expect("tank").ruptured,
        "within the rating"
    );
    assert!(r.snap().ruptures.is_empty());
    // Heating it past the rating ruptures it.
    r.h.add_heat_j(tank, 2.1e5);
    r.run(2);
    let s = r.snap();
    let m = s.machine(tank).expect("tank");
    assert!(m.ruptured && m.gas_total_umol == 0);
    assert_eq!(s.ruptures.len(), 1);
    let ev = &s.ruptures[0];
    assert_eq!(ev.machine, tank);
    assert_eq!(ev.def_name, "pressure_tank");
    assert_eq!(ev.cause, cw_sim_chem::RuptureCause::Overpressure);
    assert_eq!(ev.released_umol, 40_000_000, "not a micromole lost");
    assert_eq!(s.ledger.vented_umol[h2], 40_000_000);
    r.assert_exact();
    // Nothing more happens to a ruptured vessel.
    r.run(10);
    assert_eq!(r.snap().ruptures.len(), 1);
}

/// A bloomery pre-fired to 800 K burning oak with a blower: the smoke of an open vent.
fn smoking_furnace(r: &Rig) -> MachineId {
    let furnace = r.place("bloomery_furnace", 1);
    r.h.load_solid(furnace, r.mat("oak_wood"), 300_000);
    r.h.set_vent(furnace, true);
    r.h.add_heat_j(furnace, 7.5e7);
    furnace
}

#[test]
fn a_smoking_furnace_posts_its_soot_to_the_pollution_port() {
    let mut r = Rig::new();
    let furnace = smoking_furnace(&r);
    let o2 = r.gas("O2");
    for _ in 0..600 {
        r.h.load_gas(furnace, o2, 8_000);
        r.run(1);
    }
    let s = r.snap();
    assert!(s.ledger.pollution_ug > 0, "the furnace smokes");
    assert_eq!(
        r.port.pending_ug(),
        s.ledger.pollution_ug,
        "what the books release is what the port got"
    );
    let soot = r.gas("soot");
    assert!(s.ledger.vented_umol[soot] > 0);
    r.assert_exact();
}

mod plants_effect {
    use super::*;
    use cw_sim_plants::{Plants, PlantsConfig, PlantsHandle, SoilColumn};

    const PERIOD: u32 = 4;
    const DT_DAYS: f64 = 0.1;
    /// Furnaces on the cell: together they smoke well above the tolerance of the plants.
    const FURNACES: usize = 5;

    struct Pair {
        r: Rig,
        plants: PlantsHandle,
        furnaces: Vec<MachineId>,
    }

    /// A meadow on cell (0, 0), a furnace at voxel x = 1 (the same cell) that burns or not.
    fn pair() -> Pair {
        let mats = MaterialRegistry::load_bundled().expect("materials");
        let reg = Arc::new(PlantRegistry::load_bundled(&mats).expect("plants"));
        let cfg = PlantsConfig {
            period_ticks: PERIOD,
            time_factor: DT_DAYS * 86_400.0 / (0.05 * f64::from(PERIOD)),
            check_every_periods: 1,
            ..PlantsConfig::default()
        };
        let (mut plants, handle) = Plants::new(Arc::clone(&reg), cfg);
        let mut rig = Rig::with(|_| {});
        plants.set_pollution(rig.port.clone());
        plants.layer_mut().add_column(
            (0, 0),
            SoilColumn {
                available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
                organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
            },
        );
        plants
            .layer_mut()
            .plant((0, 0), reg.id_of("meadow_grass").expect("grass"), 100_000);
        rig.sim.add_subsystem(Box::new(plants), 1);
        let furnaces = (0..FURNACES).map(|_| smoking_furnace(&rig)).collect();
        Pair {
            r: rig,
            plants: handle,
            furnaces,
        }
    }

    fn grass_kg(h: &PlantsHandle) -> f64 {
        h.snapshot()
            .species
            .iter()
            .find(|s| s.name == "meadow_grass")
            .expect("grass")
            .biomass_kg
    }

    #[test]
    fn industrial_soot_stresses_the_plants_downwind() {
        let mut sooty = pair();
        let mut clean = pair();
        // The control's furnace is the same, but it is given no air: nothing burns, no smoke.
        let o2 = sooty.r.gas("O2");
        for _ in 0..800 {
            for f in &sooty.furnaces {
                sooty.r.h.load_gas(*f, o2, 8_000);
            }
            sooty.r.run(1);
            clean.r.run(1);
        }
        let soot_ug = sooty.r.snap().ledger.pollution_ug;
        assert!(soot_ug > 0);
        assert_eq!(clean.r.snap().ledger.pollution_ug, 0);
        let (s, c) = (grass_kg(&sooty.plants), grass_kg(&clean.plants));
        assert!(c > 0.1 * 1.05, "the control meadow grows: 0.1 -> {c} kg");
        assert!(
            s < 0.8 * c,
            "the sooty meadow grows measurably less: {s} kg against {c} kg"
        );
        // The nutrient ledger stays exact, and so do the industry books.
        for p in [&sooty, &clean] {
            p.r.assert_exact();
            let snap = p.plants.snapshot();
            assert!(
                snap.ledger_checked && snap.ledger_ok,
                "{:?}",
                snap.violations
            );
        }
    }
}

#[test]
fn identical_runs_hash_alike_and_the_chunks_go_back_to_sleep() {
    let run = || {
        let mut r = Rig::new();
        build_chain(&r);
        r.sim.wake_around(ChunkPos::new(0, 0, 0));
        r.run(600);
        assert_eq!(
            r.sim.stats().active_chunks,
            0,
            "the industry settles every chunk"
        );
        r.assert_exact();
        r.sim.state_hash(&r.world)
    };
    assert_eq!(run(), run());

    // A rupture wakes the chunks around the vessel for a tick; then they sleep again.
    let mut r = Rig::new();
    let tank = r.place("pressure_tank", 0);
    r.h.load_gas(tank, r.gas("H2"), 60_000_000);
    r.run(1);
    assert!(r.snap().machine(tank).expect("tank").ruptured);
    r.run(1);
    assert!(
        r.sim.stats().active_chunks > 0,
        "the rupture woke the neighbourhood"
    );
    r.run(3);
    assert_eq!(r.sim.stats().active_chunks, 0);
    r.assert_exact();
}

#[test]
#[ignore = "benchmark: cargo test -p cw_sim_chem --release -- --ignored --nocapture"]
fn bench_industry_tick() {
    let mut r = Rig::new();
    let (o2, n_machines) = (r.gas("O2"), 100usize);
    let mut ids = Vec::new();
    for i in 0..n_machines {
        let x = (i as i32) * 8;
        let id = match i % 4 {
            0 => {
                let id = r.place("kiln", x);
                r.h.load_solid(id, r.mat("oak_wood"), 5_000_000);
                r.h.set_vent(id, true);
                r.h.add_heat_j(id, 1.5e7);
                id
            }
            1 => {
                let id = r.place("bloomery_furnace", x);
                r.h.load_solid(id, r.mat("hematite"), 5_000_000);
                r.h.load_solid(id, r.mat("charcoal"), 1_100_000);
                r.h.set_vent(id, true);
                r.h.add_heat_j(id, 1.5e8);
                id
            }
            2 => {
                let id = r.place("boiler", x);
                r.h.load_solid(id, r.mat("water"), 50_000);
                r.h.set_firebox_w(id, 20_000.0);
                id
            }
            _ => {
                let id = r.place("pressure_tank", x);
                r.h.load_gas(id, o2, 5_000_000);
                id
            }
        };
        ids.push(id);
    }
    // 500 links with a spread of neighbours (a ring plus chords).
    for i in 0..500usize {
        let a = i % n_machines;
        let mut b = (i * 7 + 13) % n_machines;
        if b == a {
            b = (b + 1) % n_machines;
        }
        r.h.connect_pipe(ids[a], ids[b], 1.0e-6);
    }
    r.run(200);
    let ticks = 2000u32;
    let t0 = std::time::Instant::now();
    r.run(ticks);
    let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(ticks);
    let s = r.snap();
    let ruptured = s.machines.iter().filter(|m| m.ruptured).count();
    let stats = r.sim.stats();
    let industry_ms = stats
        .subsystems
        .first()
        .map_or(0.0, |x| x.total_ms / x.runs as f64);
    println!(
        "bench_industry_tick: {ms:.4} ms/tick whole tick, {industry_ms:.4} ms/tick industry (100 machines, 500 links, {ruptured} ruptured); napkin bound ~0.02 ms, budget 0.5 ms"
    );
    r.assert_exact();
    assert!(ms <= 0.5, "over budget: {ms} ms/tick");
}
