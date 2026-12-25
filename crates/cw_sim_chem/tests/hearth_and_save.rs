//! The tended fire, charging and collecting, taking machines apart, and the save file.

#![allow(clippy::expect_used)]

use cw_core::coords::VoxelPos;
use cw_core::ids::MaterialId;
use cw_data::{GasRegistry, MachineRegistry, MaterialRegistry, ReactionRegistry};
use cw_sim_chem::{
    ChemTables, Factory, IndustryConfig, IndustrySave, Machine, MachineId, StepOutput,
};
use std::collections::BTreeMap;
use std::sync::Arc;

const DT_S: f64 = 0.05;

fn tables() -> Arc<ChemTables> {
    let mats = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
    let gases = Arc::new(GasRegistry::load_bundled().expect("gases"));
    let machines = Arc::new(MachineRegistry::load_bundled().expect("machines"));
    let reactions = ReactionRegistry::load_bundled(&mats, &gases).expect("reactions");
    let config = IndustryConfig {
        fire_time_factor: 36.0,
        ..IndustryConfig::default()
    };
    Arc::new(ChemTables::new(mats, gases, machines, &reactions, config).expect("tables"))
}

struct Rig {
    f: Factory,
    t: Arc<ChemTables>,
}

impl Rig {
    fn new() -> Self {
        let t = tables();
        let f = Factory::new(Arc::clone(&t));
        Self { f, t }
    }

    fn place(&mut self, kind: &str, x: i32) -> MachineId {
        let def = self.t.def_id_of(kind).expect("kind");
        self.f.place(def, VoxelPos::new(x, 0, 0)).expect("placed")
    }

    fn mat(&self, name: &str) -> MaterialId {
        self.t.materials.id_of(name).expect("material")
    }

    fn m(&self, id: MachineId) -> &Machine {
        self.f.machine(id).expect("machine")
    }

    /// Charges a machine out of `purse`.
    fn charge(&mut self, id: MachineId, purse: &mut BTreeMap<MaterialId, u64>) {
        let have = |m: MaterialId| purse.get(&m).copied().unwrap_or(0);
        let c = self.t.plan_charge(self.m(id), &have, None);
        for (m, mg) in c.masses() {
            let held = purse.get_mut(&m).expect("held");
            *held = held.checked_sub(mg).expect("no more than there is");
        }
        assert!(self.f.charge(id, &c));
    }

    fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            let StepOutput { ruptures, .. } = self.f.step(DT_S);
            assert!(ruptures.is_empty(), "{ruptures:?}");
        }
        assert_eq!(self.f.invariants(), Vec::<String>::new());
    }
}

#[test]
fn a_charged_bloomery_fires_itself_up_and_smelts_all_its_ore() {
    let mut r = Rig::new();
    let id = r.place("bloomery_furnace", 0);
    r.f.set_vent(id, true);
    let (ore, coal, iron) = (r.mat("hematite"), r.mat("charcoal"), r.mat("iron_ingot"));
    let mut purse = BTreeMap::from([(ore, 5_000_000), (coal, 30_000_000)]);
    r.charge(id, &mut purse);
    assert_eq!(purse[&ore], 0, "all the ore is in");
    assert!(purse[&coal] > 0, "only the fuel it takes");
    assert!(r.m(id).hearth.lit);
    let mut peak_k = 0.0f64;
    let mut steps = 0;
    while r.m(id).solids_mg.contains_key(&ore) {
        r.run(200);
        steps += 200;
        peak_k = peak_k.max(r.m(id).temp_k);
        assert!(steps < 12_000, "{:?}", r.m(id));
    }
    assert!((1200.0..1400.0).contains(&peak_k), "{peak_k} K");
    // The fire is banked: it keeps what fuel is left.
    r.run(1);
    assert_eq!(r.m(id).hearth.burn_w, 0.0);
    let out = r.f.collect(id);
    assert!(out[&iron].abs_diff(3_179_500) < 2_000, "{out:?}");
    assert!(out.contains_key(&r.mat("slag")) && out.contains_key(&r.mat("ash")));
    assert_eq!(r.f.invariants(), Vec::<String>::new());
    // The books know every milligram that came out.
    let books = &r.f.books().ledger.extracted_solid_mg;
    assert!(out.iter().all(|(m, mg)| books[m] == u128::from(*mg)));
    // Heat came from fuel alone, and no more than it holds.
    let e = r.f.books().energy;
    assert_eq!(e.external_heat_j, 0.0);
    assert!(e.fuel_heat_j > e.wall_loss_j);
}

#[test]
fn a_bloomery_smelts_copper_ore_to_copper_and_the_books_close() {
    let mut r = Rig::new();
    let id = r.place("bloomery_furnace", 0);
    r.f.set_vent(id, true);
    let (ore, coal, copper) = (r.mat("malachite"), r.mat("charcoal"), r.mat("copper"));
    // 50 g of ore (0.05 of a batch) and the 4.66 g of charcoal the rule takes for it, a little
    // over; heat from a fire lit around the furnace stands in for a hearth, as in the iron test
    // of the industry suite.
    const ORE_MG: u64 = 50_000;
    const COAL_MG: u64 = 6_000;
    assert!(r.f.load_solid(id, ore, ORE_MG));
    assert!(r.f.load_solid(id, coal, COAL_MG));
    assert!(r.f.add_heat_j(id, 1.8e8));
    r.run(600);
    assert_eq!(
        r.m(id).solids_mg.get(&ore).copied().unwrap_or(0),
        0,
        "all the ore is smelted"
    );
    let out = r.f.collect(id);
    // The copper is the copper of the ore's ultimate analysis (51.73 %), which the rule takes
    // whole. The engine works in whole milligrams per milli-batch, hence the few mg of slack.
    let cu: f32 =
        r.t.materials
            .get(ore)
            .expect("ore")
            .elements
            .iter()
            .filter(|(e, _)| e == "Cu")
            .map(|(_, f)| *f)
            .sum();
    let made = out[&copper];
    let expected = (f64::from(cu) * ORE_MG as f64).round() as u64;
    assert!(made.abs_diff(expected) <= 60, "{made} mg of copper");
    // The slag is the gangue of the ore and the ash of the charcoal: 0.1058 kg per kg of ore.
    assert!(out[&r.mat("slag")].abs_diff(5_290) <= 60, "{out:?}");
    // The carbon of the carbonate left as CO2 and that of the charcoal as CO, the hydrogen as
    // steam: the carbothermic path of the rule, read back from the vent.
    for gas in ["CO2", "CO", "H2O"] {
        let g = r.t.gases.id_of(gas).expect("gas");
        assert!(r.f.books().ledger.vented_umol[g.index()] > 0, "{gas}");
    }
    // The books hold every milligram that came out.
    assert_eq!(r.f.invariants(), Vec::<String>::new());
    let books = &r.f.books().ledger.extracted_solid_mg;
    assert!(out.iter().all(|(m, mg)| books[m] == u128::from(*mg)));
    // Mass closes: the ore and the charcoal burnt are the copper, the slag and the gas that
    // left or is still in the chamber (the mineral matter of the charcoal is the data's 0.3 %).
    let burnt = COAL_MG - r.m(id).solids_mg.get(&coal).copied().unwrap_or(0);
    let in_mg = (ORE_MG + burnt) as f64;
    let ledger = &r.f.books().ledger;
    let held = &r.m(id).gases_umol;
    let gas_mg: f64 =
        r.t.gases
            .iter()
            .map(|(g, d)| {
                let umol = ledger.vented_umol[g.index()] + u128::from(held[g.index()]);
                umol as f64 * 1.0e-3 * f64::from(d.molar_mass_g_mol)
            })
            .sum();
    let out_mg = out.values().sum::<u64>() as f64 + gas_mg;
    assert!(
        ((in_mg - out_mg) / in_mg).abs() < 0.01,
        "{in_mg} in, {out_mg} out"
    );
}

#[test]
fn a_kiln_shares_the_wood_between_charge_and_fire() {
    let mut r = Rig::new();
    let id = r.place("kiln", 0);
    r.f.set_vent(id, true);
    let (oak, coal) = (r.mat("oak_wood"), r.mat("charcoal"));
    let mut purse = BTreeMap::from([(oak, 8_000_000)]);
    r.charge(id, &mut purse);
    assert!(r.m(id).solids_mg[&oak] >= 2_000_000 && r.m(id).hearth.lit);
    r.run(4_000);
    let out = r.f.collect(id);
    assert!(out[&coal] >= 600_000, "{out:?}");
}

#[test]
fn a_boiler_with_a_shut_vent_is_damped_below_its_rating() {
    let mut r = Rig::new();
    let id = r.place("boiler", 0);
    let mut purse = BTreeMap::from([(r.mat("water"), 5_000_000), (r.mat("oak_wood"), 9_000_000)]);
    r.charge(id, &mut purse);
    let mut peak_pa = 0.0f64;
    for _ in 0..60 {
        r.run(200);
        peak_pa = peak_pa.max(r.t.pressure_pa(r.m(id)));
    }
    assert!((4.0e5..8.0e5).contains(&peak_pa), "{peak_pa} Pa");
}

#[test]
fn a_turbine_runs_on_a_fired_boiler_and_exhausts_through_its_vent() {
    let mut r = Rig::new();
    let (boiler, turbine) = (r.place("boiler", 0), r.place("steam_turbine", 8));
    assert!(r.f.connect_pipe(boiler, turbine, 5.0e-6));
    r.f.set_vent(turbine, true);
    let mut purse = BTreeMap::from([(r.mat("water"), 10_000_000), (r.mat("charcoal"), 9_000_000)]);
    r.charge(boiler, &mut purse);
    r.run(6_000);
    let t = r.m(turbine);
    assert!(t.power_out_w > 200.0, "{} W", t.power_out_w);
    assert!(t.vent_steam_mol_s > 0.1, "{}", t.vent_steam_mol_s);
}

#[test]
fn nothing_is_charged_that_does_not_help() {
    let r = {
        let mut r = Rig::new();
        r.place("steam_turbine", 0);
        r.place("bloomery_furnace", 8);
        r
    };
    let all = |_| u64::MAX / 4;
    let none = |_| 0;
    let ms = r.f.machines();
    assert!(r.t.plan_charge(&ms[0], &all, None).is_empty());
    assert!(r.t.plan_charge(&ms[1], &none, None).is_empty());
    // The material in hand picks the process: either ore charges the rule that smelts it, and
    // with none in hand the hottest rule the vessel reaches wins (copper above iron).
    let (lime, ore, cu_ore) = (r.mat("limestone"), r.mat("hematite"), r.mat("malachite"));
    let first = |prefer| r.t.plan_charge(&ms[1], &all, prefer).chamber[0].0;
    assert_eq!((first(Some(ore)), first(Some(lime))), (ore, lime));
    assert_eq!((first(Some(cu_ore)), first(None)), (cu_ore, cu_ore));
    // A process it cannot reach is left out: a kiln does not get hot enough to smelt.
    let mut r = Rig::new();
    let kiln = r.place("kiln", 0);
    let c = r.t.plan_charge(r.m(kiln), &all, Some(ore));
    assert!(!c.chamber.iter().any(|(m, _)| *m == ore || *m == cu_ore));
}

#[test]
fn taking_a_machine_apart_returns_every_solid_and_keeps_the_other_links() {
    let mut r = Rig::new();
    let ids: Vec<_> = (["boiler", "gas_pipe", "steam_turbine", "electrolyzer"]
        .iter()
        .enumerate())
    .map(|(i, k)| r.place(k, 6 * i as i32))
    .collect();
    assert!(r.f.connect_pipe(ids[0], ids[1], 5.0e-6));
    assert!(r.f.connect_pipe(ids[0], ids[2], 5.0e-6));
    assert!(r.f.connect_power(ids[2], ids[3]));
    let (water, iron, oak) = (r.mat("water"), r.mat("iron_ingot"), r.mat("oak_wood"));
    r.f.load_solid(ids[1], water, 700);
    r.f.load_gas(ids[1], 0, 5_000);
    r.f.set_built_of(ids[1], vec![(iron, 2_000_000)]);
    let mut purse = BTreeMap::from([(water, 100_000), (oak, 5_000_000)]);
    r.charge(ids[0], &mut purse);
    let got = r.f.remove(ids[1]).expect("there");
    assert_eq!(got, BTreeMap::from([(water, 700), (iron, 2_000_000)]));
    assert_eq!(r.f.invariants(), Vec::<String>::new());
    assert_eq!(r.f.pipes().len(), 1);
    assert_eq!((r.f.pipes()[0].a, r.f.pipes()[0].b), (ids[0], ids[2]));
    assert_eq!(r.f.power().links(), &[(1, 2)]);
    r.run(20);
    assert!(r.f.disconnect(ids[2], ids[3]) && !r.f.disconnect(ids[2], ids[3]));
    // The fuel in the hearth comes back, too, and no id is used twice.
    let last = r.place("kiln", 40);
    assert!(r.f.remove(last).expect("there").is_empty());
    assert!(r.place("kiln", 40) > last);
    let left = r.m(ids[0]).hearth.solids_mg[&oak];
    assert_eq!(r.f.remove(ids[0]).expect("there")[&oak], left);
    assert_eq!(r.f.invariants(), Vec::<String>::new());
}

/// A running plant with something in every field a save has.
fn plant() -> Rig {
    let mut r = Rig::new();
    let furnace = r.place("bloomery_furnace", 0);
    let boiler = r.place("boiler", 8);
    let turbine = r.place("steam_turbine", 16);
    let cell = r.place("electrolyzer", 24);
    let gone = r.place("gas_pipe", 32);
    r.f.connect_pipe(boiler, turbine, 5.0e-6);
    r.f.connect_pipe(boiler, cell, 4.0e-6);
    r.f.connect_power(turbine, cell);
    r.f.set_vent(furnace, true);
    r.f.set_vent(turbine, true);
    r.f.set_built_of(furnace, vec![(r.mat("clay"), 35_000_000)]);
    let mut purse = BTreeMap::from([
        (r.mat("hematite"), 9_000_000),
        (r.mat("charcoal"), 90_000_000),
        (r.mat("water"), 20_000_000),
    ]);
    r.charge(furnace, &mut purse);
    r.charge(boiler, &mut purse);
    r.f.add_heat_j(cell, 1.0e6);
    r.f.set_power_tap_w(turbine, 20.0);
    r.run(5_000);
    r.f.set_power_tap_w(turbine, 0.0);
    r.f.remove(gone);
    r.run(1);
    r
}

#[test]
fn a_loaded_factory_goes_on_exactly_as_the_saved_one() {
    let mut a = plant();
    assert!(a.m(MachineId(2)).power_out_w > 0.0 && a.m(MachineId(3)).power_in_w > 0.0);
    let text = a.f.to_save().to_ron().expect("ron");
    let save = IndustrySave::from_ron(&text).expect("parses");
    assert_eq!(save, a.f.to_save());
    let mut b = Factory::from_save(Arc::clone(&a.t), &save).expect("loads");
    assert_eq!(b.invariants(), Vec::<String>::new());
    assert_eq!(
        (b.pipes(), b.power().links()),
        (a.f.pipes(), a.f.power().links())
    );
    assert_eq!(b.next_id(), a.f.next_id(), "removed ids stay used");
    for _ in 0..500 {
        a.f.step(DT_S);
        b.step(DT_S);
    }
    assert_eq!(a.f.machines(), b.machines());
    assert_eq!(b.invariants(), Vec::<String>::new());
    assert_eq!(
        b.to_save().to_ron().expect("ron"),
        a.f.to_save().to_ron().expect("ron")
    );
}

#[test]
fn a_save_with_the_least_in_it_loads_and_a_bad_one_does_not() {
    let load =
        |text: &str| IndustrySave::from_ron(text).and_then(|s| Factory::from_save(tables(), &s));
    let bare = r#"(version: 1, machines: [(id: 4, kind: "kiln", pos_voxel: (1, 2, 3))])"#;
    let f = load(bare).expect("defaults");
    assert_eq!(f.machines()[0].temp_k, 293.15);
    assert_eq!(f.next_id(), MachineId(5));
    for bad in [
        r#"(version: 99, machines: [])"#,
        r#"(version: 1, machines: [(id: 0, kind: "nope", pos_voxel: (1, 2, 3))])"#,
        r#"(version: 1, machines: [(id: 0, kind: "kiln", pos_voxel: (1, 2, 3), solids_mg: {"nope": 4})])"#,
        r#"(version: 1, machines: [], pipes: [(0, 1, 1.0)])"#,
        r#"(version: 1, machines: [(id: 0, kind: "kiln", pos_voxel: (1, 2, 3), temp_k: NaN)])"#,
    ] {
        assert!(load(bad).is_err(), "{bad}");
    }
}
