//! Wired circuits against the textbook: series, parallel, rings, switches, fuses, the books, the
//! save and a thermal relay.

use cw_core::glam::DVec3;
use cw_data::MaterialRegistry;
use cw_sim_industry::{
    BenchSupply, Blueprint, DEFAULT_DEVICE_SCALE_M, DevicePose, DeviceReading, Feed, Generator,
    MAX_DEVICE_STEP_S, MicroDeviceWorld, MicroWorldSave, Pin, PinRef, REFERENCE_AMBIENT_K,
    THERMAL_RELAY_TRIP_TEMP_K, TRIP_HYSTERESIS_K, WIRE_CROSS_SECTION_M2, WIRE_SLACK, WireError,
    WireStock, bake_micro_mesh, best_conductor, compile_blackbox,
};
use std::sync::Arc;

const AMBIENT_K: f32 = REFERENCE_AMBIENT_K as f32;
const DT_S: f32 = 1.0 / 60.0;
const SOURCE_OHM: f64 = 0.02;
const VOLTS: f64 = 12.0;
/// What the thermal relay promises: it opens at 420 K and closes again 30 K below. Written out
/// here rather than read from the crate, so that the tests hold it to exactly that.
const TRIP_K: f64 = 420.0;
const RESET_K: f64 = TRIP_K - 30.0;

struct Rig {
    reg: MaterialRegistry,
    stock: WireStock,
    world: MicroDeviceWorld,
}

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
impl Rig {
    fn new() -> Self {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let mut world = MicroDeviceWorld::new(AMBIENT_K);
        world.bench_on = true;
        Self {
            stock: WireStock::from_registry(&reg).expect("copper"),
            reg,
            world,
        }
    }

    /// Places the blueprints half a metre apart.
    fn with(parts: &[Blueprint]) -> (Self, Vec<u32>) {
        let mut r = Self::new();
        let ids = (0..).zip(parts).map(|(k, bp)| r.place(*bp, k)).collect();
        (r, ids)
    }

    fn place(&mut self, bp: Blueprint, k: u32) -> u32 {
        let grid = bp.build(&self.reg).expect("blueprint");
        let compiled = Arc::new(compile_blackbox(&grid, &self.reg).expect("compile"));
        let mesh = Arc::new(bake_micro_mesh(&grid, &self.reg));
        let pose = DevicePose {
            pos_m: DVec3::new(0.5 * f64::from(k), 10.0, 0.0),
            yaw_rad: 0.3,
            scale_m: DEFAULT_DEVICE_SCALE_M,
        };
        let supply = BenchSupply {
            emf_v: VOLTS,
            source_resistance_ohm: SOURCE_OHM,
        };
        self.world
            .place(Arc::new(grid), compiled, mesh, pose, supply)
    }

    /// Joins two pins; returns the resistance of the wire.
    fn wire(&mut self, from: (u32, Pin), to: (u32, Pin)) -> f64 {
        let pin = |(device, pin)| PinRef { device, pin };
        let w = self.world.connect(pin(from), pin(to), &self.stock);
        f64::from(w.expect("wire").resistance_ohm)
    }

    /// Joins the devices B to A in order.
    fn chain(&mut self, ids: &[u32]) -> f64 {
        ids.windows(2)
            .map(|w| self.wire((w[0], Pin::B), (w[1], Pin::A)))
            .sum()
    }

    fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.world.step(&[], DT_S);
            self.world.invariants().expect("books");
        }
    }

    fn ohm(&self, id: u32) -> f64 {
        let d = self.world.device(id).expect("device");
        d.compiled.port_to_port_resistance_ohm(0, 1)
    }

    fn reading(&self, id: u32) -> DeviceReading {
        *self.world.device(id).expect("device").reading()
    }

    fn flip(&mut self, id: u32, open: bool) {
        self.world.device_mut(id).expect("device").switch_open = open;
    }

    /// One step at the longest step the world takes (a thermal relay needs about a minute of its
    /// own current to trip), then the books.
    fn long_step(&mut self) {
        self.world.step(&[], MAX_DEVICE_STEP_S);
        self.world.invariants().expect("books");
    }

    /// A thermal relay in series with a lamp, on the bench battery with its trip point set:
    /// `(relay, lamp)`.
    fn relay_and_lamp() -> (Self, [u32; 2]) {
        let (mut r, ids) = Rig::with(&[Blueprint::ThermalRelay, Blueprint::MicroLamp]);
        r.chain(&ids);
        r.world.device_mut(ids[0]).expect("relay").trip_temp_k = Some(THERMAL_RELAY_TRIP_TEMP_K);
        (r, [ids[0], ids[1]])
    }

    fn tripped(&self, id: u32) -> bool {
        self.world.device(id).expect("device").tripped
    }

    /// Energy the device has taken so far, J.
    fn taken_j(&self, id: u32) -> f64 {
        self.world
            .device(id)
            .expect("device")
            .ledger()
            .electrical_in_j
    }

    /// Steps slowly until the thermal trip of device `id` leaves `open` (at most `limit` steps).
    /// On the way it must hold that state exactly while its hot spot is beyond `edge_k`: the trip
    /// point while closed, the reset point while open. Returns the steps it took.
    fn until_trip_changes(&mut self, id: u32, open: bool, edge_k: f64, limit: usize) -> usize {
        let state = |r: &Self| {
            let d = r.world.device(id).expect("device");
            (d.tripped, d.reading().hot_k)
        };
        let mut steps = 0;
        while state(self).0 == open {
            let hot_k = state(self).1;
            let holds = if open { hot_k > edge_k } else { hot_k < edge_k };
            assert!(
                holds,
                "{} at {hot_k} K, past {edge_k} K",
                if open { "open" } else { "closed" }
            );
            self.long_step();
            steps += 1;
            assert!(
                steps < limit,
                "the relay stays {}",
                if open { "open" } else { "closed" }
            );
        }
        steps
    }
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs())
}

#[test]
fn a_wire_is_rho_l_over_a_between_the_pins() {
    let (mut r, ids) = Rig::with(&[Blueprint::MicroLamp, Blueprint::KnifeSwitch]);
    let ohm = r.wire((ids[0], Pin::B), (ids[1], Pin::A));
    let at = |id: u32, pin| r.world.device(id).expect("d").pin_position_m(pin);
    let (from, to) = (
        at(ids[0], Pin::B).expect("pin"),
        at(ids[1], Pin::A).expect("pin"),
    );
    // Port A of the switch: cells x = 2, y 3..9, z 13..19 on a foot at (16, 0, 16), 1 cm each,
    // turned by 0.3 rad.
    let (s, c) = 0.3f64.sin_cos();
    let expected = DVec3::new(0.5 - 0.135 * c, 10.06, 0.135 * s);
    assert!(to.distance(expected) < 1e-6, "{to} vs {expected}");
    let copper = r
        .reg
        .get(best_conductor(&r.reg).expect("copper"))
        .expect("m");
    let rho = f64::from(copper.electrical.expect("conducts").resistivity_ohm_m);
    let length = from.distance(to) * WIRE_SLACK;
    assert!(close(ohm, rho * length / WIRE_CROSS_SECTION_M2, 1e-6));
    let kg = length * WIRE_CROSS_SECTION_M2 * f64::from(copper.density_kg_m3);
    let mg = r.stock.mass_mg(r.world.wires()[0].length_m);
    assert!((mg as f64 - kg * 1e6).abs() <= 1.0, "{mg} mg");
}

#[test]
fn two_lamps_in_series_share_the_voltage() {
    let (mut single, one) = Rig::with(&[Blueprint::MicroLamp]);
    single.run(300);
    let (mut r, ids) = Rig::with(&[Blueprint::MicroLamp; 2]);
    let wires = r.chain(&ids);
    r.run(300);
    let expected = VOLTS / (r.ohm(ids[0]) + r.ohm(ids[1]) + wires + SOURCE_OHM);
    let full = single.reading(one[0]).light_lm;
    for id in ids {
        let d = r.reading(id);
        assert!(close(d.current_a, expected, 1e-6), "{d:?} for {expected} A");
        assert_eq!(d.feed, Feed::Bench);
        assert!(d.light_lm < 0.5 * full, "{} of {full} lm", d.light_lm);
    }
    let w = r.world.wire_readings()[0];
    assert!(close(w.current_a, expected, 1e-6) && w.temp_k > REFERENCE_AMBIENT_K);
    assert!(close(w.loss_w, expected * expected * wires, 1e-6));
}

#[test]
fn two_lamps_in_parallel_see_the_bus_less_the_wire_drop() {
    let (mut r, ids) = Rig::with(&[Blueprint::MicroLamp; 2]);
    let wires =
        r.wire((ids[0], Pin::A), (ids[1], Pin::A)) + r.wire((ids[0], Pin::B), (ids[1], Pin::B));
    r.run(300);
    let lamp = r.ohm(ids[0]);
    let far = lamp + wires;
    let total = VOLTS / (SOURCE_OHM + lamp * far / (lamp + far));
    let bus = VOLTS - total * SOURCE_OHM;
    let (a, b) = (r.reading(ids[0]), r.reading(ids[1]));
    assert!(close(a.terminal_v, bus, 1e-6), "{a:?} on {bus} V");
    assert!(close(b.terminal_v, bus * lamp / far, 1e-6), "{b:?}");
    assert!(close(a.current_a + b.current_a, total, 1e-6));
    assert!(a.light_lm > 0.0 && b.light_lm > 0.0);
}

#[test]
fn a_ring_carries_the_same_current_as_the_open_chain() {
    let parts = [
        Blueprint::KnifeSwitch,
        Blueprint::FuseHeater,
        Blueprint::MicroLamp,
    ];
    let (mut r, ids) = Rig::with(&parts);
    let mut wires = r.chain(&ids);
    wires += r.wire((ids[2], Pin::B), (ids[0], Pin::A));
    r.run(60);
    let parts_ohm: f64 = ids.iter().map(|id| r.ohm(*id)).sum();
    let expected = VOLTS / (parts_ohm + wires + SOURCE_OHM);
    for id in &ids {
        assert!(close(r.reading(*id).current_a, expected, 1e-6));
    }
    // Another device's supply takes over when the first is switched off.
    r.world.device_mut(ids[0]).expect("switch").powered = false;
    r.world.device_mut(ids[1]).expect("heater").supply_v = 6.0;
    r.run(1);
    assert!(close(r.reading(ids[2]).current_a, 0.5 * expected, 1e-6));
}

#[test]
fn a_knife_switch_cuts_and_restores_the_lamp() {
    let (mut r, ids) = Rig::with(&[Blueprint::KnifeSwitch, Blueprint::MicroLamp]);
    r.chain(&ids);
    r.run(600);
    let lit = r.reading(ids[1]);
    assert!(lit.light_lm > 100.0, "{lit:?}");
    r.flip(ids[0], true);
    r.run(1);
    let dark = r.reading(ids[1]);
    assert_eq!(
        (dark.current_a, dark.light_lm, dark.power_w),
        (0.0, 0.0, 0.0)
    );
    let open = r.reading(ids[0]);
    assert!(open.current_a == 0.0 && close(open.terminal_v, VOLTS, 1e-9));
    r.run(60);
    r.flip(ids[0], false);
    r.run(600);
    assert!(close(r.reading(ids[1]).light_lm, lit.light_lm, 1e-3));
    // Alone it switches itself as well.
    let (mut alone, id) = Rig::with(&[Blueprint::MicroLamp]);
    alone.flip(id[0], true);
    alone.run(1);
    assert_eq!(alone.reading(id[0]).power_w, 0.0);
}

#[test]
fn a_blown_fuse_puts_the_lamp_in_its_branch_out() {
    // A bar beside the lamp draws the current that melts the fuse's neck.
    let parts = [
        Blueprint::FuseHeater,
        Blueprint::MicroLamp,
        Blueprint::ResistorBar,
    ];
    let (mut r, ids) = Rig::with(&parts);
    r.chain(&ids[..2]);
    r.wire((ids[1], Pin::A), (ids[2], Pin::A));
    r.wire((ids[1], Pin::B), (ids[2], Pin::B));
    for id in &ids {
        r.world.device_mut(*id).expect("device").source_r_ohm = 1.0e-3;
    }
    r.run(2);
    let before = r.reading(ids[1]);
    assert!(before.current_a > 0.0, "{before:?}");
    r.world.device_mut(ids[0]).expect("fuse").supply_v = 40.0;
    let mut steps = 0;
    while !r.reading(ids[0]).blown {
        r.run(1);
        steps += 1;
        assert!(steps < 6000, "the fuse holds: {:?}", r.reading(ids[0]));
    }
    assert!(!r.reading(ids[1]).blown);
    r.run(1);
    let after = r.reading(ids[1]);
    assert_eq!((after.current_a, after.light_lm), (0.0, 0.0));
}

#[test]
fn the_books_close_with_the_wire_losses_in_them() {
    let (mut r, ids) = Rig::with(&[Blueprint::MicroLamp; 3]);
    let first = r.chain(&ids[..2]);
    r.wire((ids[1], Pin::A), (ids[2], Pin::A));
    r.wire((ids[1], Pin::B), (ids[2], Pin::B));
    assert!(first > 0.0);
    let steps = 300;
    r.run(steps);
    let l = *r.world.ledger();
    assert!(l.wire_loss_j > 0.0 && l.source_loss_j > 0.0);
    // The energy the battery gives is E I t, measured where the current enters.
    let supplied = VOLTS * r.reading(ids[0]).current_a * steps as f64 * f64::from(DT_S);
    assert!(close(l.bench_in_j, supplied, 1e-9), "{l:?} vs {supplied}");
    let spent = l.device_in_j + l.wire_loss_j + l.source_loss_j;
    assert!(close(supplied, spent, 1e-9));
    let devices: f64 = (r.world.devices().iter())
        .map(|d| d.ledger().electrical_in_j)
        .sum();
    assert!(close(l.device_in_j, devices, 1e-12));
}

#[test]
fn a_weak_turbine_dims_the_whole_circuit() {
    let (mut r, ids) = Rig::with(&[Blueprint::MicroLamp; 2]);
    r.chain(&ids);
    r.world.bench_on = false;
    // Only the second lamp is in reach: the wire brings the power to the first.
    let mut turbine = Generator {
        id: 7,
        pos_m: DVec3::new(12.3, 10.0, 0.0),
        output_w: 1.0e6,
        delivered_j: 0.0,
    };
    let mut drive = |r: &mut Rig, output_w: f64| {
        turbine.output_w = output_w;
        let mut demand_w = 0.0f64;
        for _ in 0..600 {
            turbine.delivered_j += demand_w.min(output_w) * f64::from(DT_S);
            demand_w = r.world.step(&[turbine], DT_S)[0].demand_w;
            r.world.invariants().expect("books");
        }
        r.reading(ids[0])
    };
    let full = drive(&mut r, 1.0e6);
    assert_eq!(full.feed, Feed::Generator(7));
    let expected = VOLTS / (r.ohm(ids[0]) + r.ohm(ids[1]) + SOURCE_OHM);
    assert!(close(full.current_a, expected, 0.01), "{full:?}");
    let taken_w = VOLTS * full.current_a;
    let weak = drive(&mut r, taken_w / 4.0);
    assert!(
        close(weak.current_a, 0.5 * full.current_a, 0.01),
        "{weak:?}"
    );
}

#[test]
fn wires_are_refused_removed_and_kept_through_a_replacement() {
    let (mut r, ids) = Rig::with(&[Blueprint::MicroLamp; 3]);
    r.chain(&ids);
    let pin = |device, pin| PinRef { device, pin };
    let mut join = |a, b| r.world.connect(a, b, &r.stock).map(|w| w.id);
    let (a, b) = (pin(ids[0], Pin::A), pin(ids[0], Pin::B));
    assert_eq!(join(a, b), Err(WireError::SameDevice));
    let next = pin(ids[1], Pin::A);
    assert_eq!(join(next, b), Err(WireError::AlreadyWired));
    assert_eq!(join(pin(99, Pin::A), b), Err(WireError::NoPin(99, Pin::A)));
    let far = r.place(Blueprint::MicroLamp, 100);
    let too_far = r.world.connect(b, pin(far, Pin::A), &r.stock);
    assert!(matches!(too_far, Err(WireError::TooFar(_))));
    // Sculpting a device keeps its wires, taking it away does not.
    let kept = r.world.wires().to_vec();
    let d = r.world.device(ids[1]).expect("lamp");
    let part = (
        Arc::clone(&d.grid),
        Arc::clone(&d.compiled),
        Arc::clone(&d.mesh),
    );
    let pose = d.pose;
    assert!(r.world.replace(ids[1], part, pose));
    assert_eq!(r.world.wires(), kept);
    r.run(1);
    assert_eq!(r.world.wires_on(ids[1]).count(), 2);
    assert_eq!(r.world.disconnect(ids[0]), kept[..1]);
    assert_eq!(r.world.wire_readings().len(), 1);
    assert!(r.world.remove(ids[1]));
    assert!(r.world.wires().is_empty() && r.world.wire_readings().is_empty());
    r.run(1);
    assert_eq!(r.reading(ids[0]).feed, Feed::Bench, "on its own again");
}

#[test]
fn the_save_keeps_wires_and_switches() {
    let parts = [
        Blueprint::KnifeSwitch,
        Blueprint::FuseHeater,
        Blueprint::MicroLamp,
    ];
    let (mut r, ids) = Rig::with(&parts);
    r.chain(&ids);
    r.run(30);
    r.world.disconnect(ids[0]);
    r.wire((ids[0], Pin::B), (ids[1], Pin::A));
    r.flip(ids[0], true);
    r.run(30);
    let save = r.world.to_save(&r.reg);
    let text = save.to_ron().expect("ron");
    let parsed = MicroWorldSave::from_ron(&text).expect("parse");
    let mut loaded = MicroDeviceWorld::from_save(&parsed, &r.reg, AMBIENT_K).expect("load");
    assert_eq!(loaded.to_save(&r.reg).to_ron().expect("ron"), text);
    assert_eq!(loaded.wires(), r.world.wires());
    assert!(loaded.device(ids[0]).expect("switch").switch_open);
    // Both go on alike.
    r.flip(ids[0], false);
    loaded.device_mut(ids[0]).expect("switch").switch_open = false;
    for _ in 0..60 {
        r.world.step(&[], DT_S);
        loaded.step(&[], DT_S);
    }
    assert!(r.reading(ids[2]).current_a > 0.0);
    for (a, b) in r.world.devices().iter().zip(loaded.devices()) {
        assert_eq!((a.reading(), a.state()), (b.reading(), b.state()));
    }
    // A wire to nowhere is an error; a save from before there were wires still loads.
    let mut bad = save.clone();
    bad.wires[0].to.device = 99;
    assert!(MicroDeviceWorld::from_save(&bad, &r.reg, AMBIENT_K).is_err());
    let mut plain = save;
    plain.wires.clear();
    plain.next_wire_id = 0;
    plain.devices[0].switch_open = false;
    let old: String = (plain.to_ron().expect("ron").lines())
        .filter(|l| {
            !["wires:", "next_wire_id:", "switch_open:"]
                .iter()
                .any(|k| l.contains(k))
        })
        .collect();
    assert_eq!(MicroWorldSave::from_ron(&old).expect("old save"), plain);
}

#[test]
fn a_thermal_relay_opens_when_hot_and_closes_again_when_cool() {
    let (mut r, [relay, lamp]) = Rig::relay_and_lamp();
    let wires: f64 = r
        .world
        .wires()
        .iter()
        .map(|w| f64::from(w.resistance_ohm))
        .sum();
    let current = VOLTS / (r.ohm(relay) + r.ohm(lamp) + wires + SOURCE_OHM);
    // Only the relay comes with a trip point, 420 K, and the device closes it again 30 K below.
    for bp in Blueprint::ALL {
        assert_eq!(
            bp.trip_temp_k(),
            (bp == Blueprint::ThermalRelay).then_some(THERMAL_RELAY_TRIP_TEMP_K),
            "{bp:?}"
        );
    }
    assert_eq!(
        (THERMAL_RELAY_TRIP_TEMP_K, TRIP_HYSTERESIS_K),
        (420.0, 30.0)
    );
    // Cool, the relay is a bar of 20 mOhm in series with the lamp: it conducts and the lamp burns.
    r.run(60);
    let lit = r.reading(lamp);
    assert!(lit.light_lm > 100.0, "{lit:?}");
    assert!(
        close(lit.current_a, current, 1e-6) && close(r.reading(relay).current_a, current, 1e-6),
        "{lit:?} for {current} A"
    );
    // Its own current warms the strip. Below the trip point the relay stays closed; there it opens.
    let heating = r.until_trip_changes(relay, false, TRIP_K, 1500);
    let hot = r.reading(relay);
    assert!(
        (TRIP_K..TRIP_K + 1.0).contains(&hot.hot_k),
        "{hot:?} after {heating} steps"
    );
    // From the next step on the circuit is open: the lamp is dark, and the relay holds the whole
    // supply across its bridge like a knife switch. Nothing blew.
    r.long_step();
    assert_eq!(
        (r.reading(lamp).current_a, r.reading(lamp).light_lm),
        (0.0, 0.0)
    );
    let open = r.reading(relay);
    assert!(
        open.current_a == 0.0 && close(open.terminal_v, VOLTS, 1e-9) && !open.blown,
        "{open:?}"
    );
    // With the lamp off it cools, and stays open until the hot spot is back at the reset point.
    let cooling = r.until_trip_changes(relay, true, RESET_K, 400);
    let cool = r.reading(relay);
    assert!(
        (RESET_K - 1.0..=RESET_K).contains(&cool.hot_k),
        "{cool:?} after {cooling} steps"
    );
    // Closed again: the lamp burns as before, and the relay warms up to open a second time,
    // sooner now that it starts warm.
    r.run(60);
    let relit = r.reading(lamp);
    assert!(
        close(relit.light_lm, lit.light_lm, 1e-3) && close(relit.current_a, current, 1e-6),
        "{relit:?}"
    );
    let again = r.until_trip_changes(relay, false, TRIP_K, 1500);
    assert!(again < heating, "{again} steps against {heating}");
    // With its trip point taken away while it is open, it closes again and stays closed.
    r.world.device_mut(relay).expect("relay").trip_temp_k = None;
    r.run(2);
    assert!(!r.tripped(relay) && r.reading(lamp).light_lm > 0.0);
}

#[test]
fn the_books_stay_closed_across_relay_cycles() {
    let (mut r, [relay, lamp]) = Rig::relay_and_lamp();
    // Every step checks the world's books and both devices' own.
    for _ in 0..3 {
        r.until_trip_changes(relay, false, TRIP_K, 1500);
        // Open, the circuit takes nothing at all: not even rounding.
        let dark = (
            r.taken_j(relay),
            r.taken_j(lamp),
            r.world.ledger().bench_in_j,
        );
        r.long_step();
        r.until_trip_changes(relay, true, RESET_K, 400);
        assert_eq!(
            (
                r.taken_j(relay),
                r.taken_j(lamp),
                r.world.ledger().bench_in_j
            ),
            dark
        );
    }
    // What the battery gave is in the devices, the wires and the source.
    let l = *r.world.ledger();
    assert!(l.generator_in_j == 0.0 && l.dumped_j == 0.0 && l.buffered_j == 0.0);
    assert!(l.device_in_j > 0.0 && l.wire_loss_j > 0.0 && l.source_loss_j > 0.0);
    let spent = l.device_in_j + l.wire_loss_j + l.source_loss_j;
    assert!(close(l.bench_in_j, spent, 1e-9), "{l:?}");
    let taken: f64 = (r.world.devices().iter())
        .map(|d| d.ledger().electrical_in_j)
        .sum();
    assert!(close(taken, l.device_in_j, 1e-12));
    for d in r.world.devices() {
        let b = d.ledger();
        assert!(close(
            b.electrical_in_j,
            b.light_out_j + b.heat_to_ambient_j + b.stored_heat_j,
            1e-9
        ));
        // A trip is not a fuse: the relay came through three cycles intact.
        assert!(!d.state().blown, "device {}", d.id);
    }
}

#[test]
fn the_save_keeps_the_relay_s_trip_point_and_state() {
    let (mut r, [relay, lamp]) = Rig::relay_and_lamp();
    r.until_trip_changes(relay, false, TRIP_K, 1500);
    // Open, it saves with its set point and its heat, text and all.
    let text = r.world.to_save(&r.reg).to_ron().expect("ron");
    let parsed = MicroWorldSave::from_ron(&text).expect("parse");
    let mut loaded = MicroDeviceWorld::from_save(&parsed, &r.reg, AMBIENT_K).expect("load");
    assert_eq!(loaded.to_save(&r.reg).to_ron().expect("ron"), text);
    let d = loaded.device(relay).expect("relay");
    assert_eq!(
        (d.trip_temp_k, d.tripped),
        (Some(THERMAL_RELAY_TRIP_TEMP_K), true)
    );
    // Both now go on alike: the relay closes on the same step and opens again on the same step.
    let together = |r: &mut Rig, loaded: &mut MicroDeviceWorld, open: bool| {
        let mut steps = 0;
        while r.tripped(relay) != open {
            r.long_step();
            loaded.step(&[], MAX_DEVICE_STEP_S);
            loaded.invariants().expect("books");
            for (a, b) in r.world.devices().iter().zip(loaded.devices()) {
                assert_eq!(
                    (a.trip_temp_k, a.tripped, a.reading(), a.state()),
                    (b.trip_temp_k, b.tripped, b.reading(), b.state())
                );
            }
            steps += 1;
            assert!(
                steps < 1500,
                "the relay never becomes {}",
                if open { "open" } else { "closed" }
            );
        }
        assert_eq!(loaded.device(relay).expect("relay").tripped, open);
    };
    together(&mut r, &mut loaded, false);
    // Closed, it saves as closed, the set point still on it.
    let closed = r.world.to_save(&r.reg);
    let closed_text = closed.to_ron().expect("ron");
    let again = MicroWorldSave::from_ron(&closed_text).expect("parse");
    let again = MicroDeviceWorld::from_save(&again, &r.reg, AMBIENT_K).expect("load");
    assert_eq!(again.to_save(&r.reg).to_ron().expect("ron"), closed_text);
    let d = again.device(relay).expect("relay");
    assert_eq!(
        (d.trip_temp_k, d.tripped),
        (Some(THERMAL_RELAY_TRIP_TEMP_K), false)
    );
    together(&mut r, &mut loaded, true);
    // A save from before there were trip points still loads, and its relay never opens: it
    // takes its heat past the trip point of its twin above.
    let mut plain = closed.clone();
    for d in &mut plain.devices {
        d.trip_temp_k = None;
        d.tripped = false;
    }
    let old: String = (closed_text.lines())
        .filter(|l| !["trip_temp_k:", "tripped:"].iter().any(|k| l.contains(k)))
        .collect();
    assert_eq!(MicroWorldSave::from_ron(&old).expect("old save"), plain);
    let mut unarmed = MicroDeviceWorld::from_save(&plain, &r.reg, AMBIENT_K).expect("load");
    for _ in 0..700 {
        unarmed.step(&[], MAX_DEVICE_STEP_S);
        unarmed.invariants().expect("books");
    }
    let d = unarmed.device(relay).expect("relay");
    assert_eq!((d.trip_temp_k, d.tripped), (None, false));
    assert!(
        d.reading().hot_k > TRIP_K
            && unarmed.device(lamp).expect("lamp").reading().light_lm > 100.0,
        "{:?}",
        d.reading()
    );
}
