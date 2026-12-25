//! Placed micro-devices: the generator bridge, the bench battery, the fuse and the save.

use cw_core::glam::DVec3;
use cw_data::MaterialRegistry;
use cw_sim_industry::{
    BenchSupply, Blueprint, DEFAULT_DEVICE_SCALE_M, DevicePose, Feed, Generator, MicroDeviceWorld,
    MicroWorldSave, REFERENCE_AMBIENT_K, WIRING_RANGE_M, bake_micro_mesh, compile_blackbox,
    compile_or_inert,
};
use std::sync::Arc;

const AMBIENT_K: f32 = REFERENCE_AMBIENT_K as f32;
const DT_S: f32 = 1.0 / 60.0;

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
fn registry() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
fn place(
    world: &mut MicroDeviceWorld,
    reg: &MaterialRegistry,
    bp: Blueprint,
    x: f64,
    v: f64,
) -> u32 {
    let grid = bp.build(reg).expect("blueprint");
    let compiled = Arc::new(compile_blackbox(&grid, reg).expect("compile"));
    let mesh = Arc::new(bake_micro_mesh(&grid, reg));
    world.place(
        Arc::new(grid),
        compiled,
        mesh,
        DevicePose {
            pos_m: DVec3::new(x, 10.0, 0.0),
            yaw_rad: 0.3,
            scale_m: DEFAULT_DEVICE_SCALE_M,
        },
        BenchSupply {
            emf_v: v,
            source_resistance_ohm: 0.02,
        },
    )
}

/// A generator whose tap delivers `min(demand, output)` each step, as the industry does.
struct FakeTurbine {
    generator: Generator,
    demand_w: f64,
    made_j: f64,
}

impl FakeTurbine {
    fn new(output_w: f64) -> Self {
        Self {
            generator: Generator {
                id: 7,
                pos_m: DVec3::new(3.0, 10.0, 4.0),
                output_w,
                delivered_j: 0.0,
            },
            demand_w: 0.0,
            made_j: 0.0,
        }
    }

    fn tick(&mut self, world: &mut MicroDeviceWorld) {
        let given = self.demand_w.min(self.generator.output_w);
        self.generator.delivered_j += given * f64::from(DT_S);
        self.made_j += self.generator.output_w * f64::from(DT_S);
        let taps = world.step(&[self.generator], DT_S);
        self.demand_w = taps
            .iter()
            .find(|t| t.generator == self.generator.id)
            .map_or(0.0, |t| t.demand_w);
    }
}

#[test]
fn a_weak_turbine_dims_the_lamp_and_never_gives_more_than_it_makes() {
    let reg = registry();
    let mut world = MicroDeviceWorld::new(AMBIENT_K);
    let lamp = place(&mut world, &reg, Blueprint::MicroLamp, 0.0, 12.0);
    // Full power first: what does the lamp take at 12 V?
    let mut strong = FakeTurbine::new(1.0e6);
    for _ in 0..240 {
        strong.tick(&mut world);
        world.invariants().expect("books");
    }
    let full = *world.device(lamp).expect("lamp").reading();
    assert_eq!(full.feed, Feed::Generator(7));
    assert!(full.power_w > 1.0 && full.light_lm > 0.0, "{full:?}");
    assert!((full.terminal_v - 12.0 / (1.0 + 0.02 * full.current_a / full.terminal_v)).abs() < 0.5);

    // A turbine giving a third of that: the bus voltage drops so the draw fits.
    let mut world = MicroDeviceWorld::new(AMBIENT_K);
    let lamp = place(&mut world, &reg, Blueprint::MicroLamp, 0.0, 12.0);
    let available_w = full.power_w / 3.0;
    let mut weak = FakeTurbine::new(available_w);
    for _ in 0..600 {
        weak.tick(&mut world);
        world.invariants().expect("books");
    }
    let r = *world.device(lamp).expect("lamp").reading();
    assert_eq!(r.feed, Feed::Generator(7));
    assert!(
        r.power_w > 0.0 && r.power_w <= available_w * 1.001,
        "{r:?} of {available_w} W"
    );
    assert!(r.terminal_v < full.terminal_v * 0.75);
    let l = world.ledger();
    assert!(l.generator_in_j <= weak.made_j * (1.0 + 1e-12), "{l:?}");
    assert!(l.device_in_j + l.source_loss_j <= l.generator_in_j * (1.0 + 1e-12));
    assert!(l.buffered_j >= 0.0 && l.bench_in_j == 0.0);
    assert!(l.balanced(), "{l:?} residual {}", l.residual_j());
}

#[test]
fn devices_out_of_reach_run_on_the_bench_battery_or_not_at_all() {
    let reg = registry();
    let mut world = MicroDeviceWorld::new(AMBIENT_K);
    let far = place(
        &mut world,
        &reg,
        Blueprint::FuseHeater,
        WIRING_RANGE_M + 20.0,
        1.0,
    );
    let mut turbine = FakeTurbine::new(1.0e4);
    for _ in 0..30 {
        turbine.tick(&mut world);
    }
    let r = *world.device(far).expect("heater").reading();
    assert_eq!(r.feed, Feed::None);
    assert_eq!(r.power_w, 0.0);
    world.bench_on = true;
    for _ in 0..30 {
        turbine.tick(&mut world);
    }
    let r = *world.device(far).expect("heater").reading();
    assert_eq!(r.feed, Feed::Bench);
    assert!(r.power_w > 0.0);
    assert!(world.ledger().bench_in_j > 0.0);
    world.set_powered_all(false);
    turbine.tick(&mut world);
    assert_eq!(world.device(far).expect("heater").reading().power_w, 0.0);
    world.invariants().expect("books");
}

#[test]
fn an_overloaded_lamp_blows_and_goes_dark_at_once() {
    let reg = registry();
    let mut world = MicroDeviceWorld::new(AMBIENT_K);
    world.bench_on = true;
    let lamp = place(&mut world, &reg, Blueprint::MicroLamp, 0.0, 12.0);
    for _ in 0..240 {
        world.step(&[], DT_S);
    }
    assert!(world.device(lamp).expect("lamp").reading().light_lm > 0.0);
    // Far over-voltage: something on the current path melts within seconds.
    let mut blew = None;
    world.device_mut(lamp).expect("lamp").supply_v = 120.0;
    for _ in 0..3000 {
        world.step(&[], DT_S);
        let r = *world.device(lamp).expect("lamp").reading();
        if r.blown {
            blew = Some(r);
            break;
        }
        assert!(r.light_lm > 0.0, "it glows until it blows");
    }
    let r = blew.expect("the lamp blew");
    assert!(r.just_blew);
    assert_eq!(r.light_lm, 0.0, "dark in the very step it blew");
    assert_eq!(r.terminal_v, 0.0);
    world.step(&[], DT_S);
    let r = world.device(lamp).expect("lamp").reading();
    assert!(r.blown && r.light_lm == 0.0 && r.power_w == 0.0 && r.feed == Feed::None);
    world.invariants().expect("books");
    world.set_supply_all(12.0);
    world.reset_all();
    world.step(&[], DT_S);
    assert!(!world.device(lamp).expect("lamp").reading().blown);
}

#[test]
fn save_and_load_round_trip_exactly() {
    let reg = registry();
    let mut world = MicroDeviceWorld::new(AMBIENT_K);
    world.bench_on = true;
    place(&mut world, &reg, Blueprint::MicroLamp, 0.0, 12.0);
    let heater = place(&mut world, &reg, Blueprint::FuseHeater, 0.5, 0.4);
    place(&mut world, &reg, Blueprint::ResistorBar, 1.0, 0.1);
    assert!(world.remove(heater));
    place(&mut world, &reg, Blueprint::FuseHeater, 1.5, 0.4);
    for _ in 0..90 {
        world.step(&[], DT_S);
    }
    let text = world.to_save(&reg).to_ron().expect("ron");
    let save = MicroWorldSave::from_ron(&text).expect("parse");
    let mut loaded = MicroDeviceWorld::from_save(&save, &reg, AMBIENT_K).expect("load");
    assert_eq!(
        loaded.to_save(&reg).to_ron().expect("ron"),
        text,
        "stable text"
    );
    assert_eq!(
        loaded.next_id(),
        world.next_id(),
        "removed ids are not reused"
    );
    assert_eq!(loaded.bench_on, world.bench_on);
    for (a, b) in world.devices().iter().zip(loaded.devices()) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.pose, b.pose);
        assert_eq!(a.state(), b.state());
        assert_eq!(a.compiled.compiled_hash, b.compiled.compiled_hash);
        assert_eq!(a.mesh, b.mesh);
    }
    // Both run on identically.
    for _ in 0..60 {
        world.step(&[], DT_S);
        loaded.step(&[], DT_S);
    }
    for (a, b) in world.devices().iter().zip(loaded.devices()) {
        assert_eq!(a.reading(), b.reading());
        assert_eq!(a.state(), b.state());
    }
    // Garbage is an error, not a panic.
    assert!(MicroWorldSave::from_ron("(version: 1").is_err());
    let mut bad = save.clone();
    bad.devices[0].grid.runs.pop();
    assert!(MicroDeviceWorld::from_save(&bad, &reg, AMBIENT_K).is_err());
    let mut bad = save;
    bad.devices[0].grid.materials[0] = "unobtainium".into();
    assert!(MicroDeviceWorld::from_save(&bad, &reg, AMBIENT_K).is_err());
}

#[test]
fn a_half_finished_component_is_inert_and_survives_a_save_and_a_replacement() {
    let reg = registry();
    let mut world = MicroDeviceWorld::new(AMBIENT_K);
    let id = place(&mut world, &reg, Blueprint::MicroLamp, 0.0, 12.0);
    world.bench_on = true;
    world.step(&[], DT_S);
    assert!(world.devices()[0].reading().power_w > 1.0);
    // Take the terminals of port B away: the ports are unusable, the mass is not.
    let mut grid = Blueprint::MicroLamp.build(&reg).expect("lamp");
    let b = grid.ports()[1].clone();
    for c in &b.cells {
        grid.set_port_cell(b.id, *c, false).expect("terminal off");
    }
    assert!(compile_blackbox(&grid, &reg).is_err());
    let (model, why) = compile_or_inert(&grid, &reg).expect("inert");
    assert!(why.is_some() && model.port_names.is_empty());
    assert_eq!(model.total_mass_kg, grid.total_mass_kg(&reg));
    let mesh = Arc::new(bake_micro_mesh(&grid, &reg));
    let pose = world.devices()[0].pose;
    let part = (Arc::new(grid.clone()), Arc::new(model), mesh);
    assert!(!world.replace(id + 1, part.clone(), pose));
    assert!(world.replace(id, part, pose));
    world.step(&[], DT_S);
    let d = &world.devices()[0];
    assert!((d.id, d.supply_v, d.powered) == (id, 12.0, true) && d.reading().power_w == 0.0);
    world.invariants().expect("books");
    let text = world.to_save(&reg).to_ron().expect("ron");
    let save = MicroWorldSave::from_ron(&text).expect("parse");
    let loaded = MicroDeviceWorld::from_save(&save, &reg, AMBIENT_K).expect("load");
    assert_eq!(*loaded.devices()[0].grid, grid);
}
