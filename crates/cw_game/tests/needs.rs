//! Needs, health and death on a synthetic world with a mock atmosphere (M6 task C). The mock
//! applies requests with the same rules as `cw_sim_atmos` (takes limited to the cell and carrying
//! their sensible energy, gives in full, energy clamped) and keeps an exact ledger. The real
//! atmosphere and hydro are tested in `cw_app` (needs a GPU).
#![allow(clippy::expect_used, clippy::needless_range_loop)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::DVec3;
use cw_core::ids::MaterialId;
use cw_data::{GasRegistry, MaterialRegistry, PlayerData};
use cw_game::{
    Hazard, LiveEnv, Mode, NeedsParams, Player, PlayerEvent, PlayerInput, PlayerSave, ToolItem,
};
use cw_physics::{MaterialClasses, NoWater};
use cw_sim::{AIR_SLOTS, AirOutcome, AirPort, AirRequest, AirView};
use cw_voxel::{UnloadedPolicy, Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

const DT_S: f32 = 0.05;
const FLOOR_TOP: i32 = 50;

/// One atmosphere cell with the semantics of the real one.
struct MockAir {
    port: AirPort,
    umol: [u64; AIR_SLOTS],
    energy_mj: i64,
    gas_voxels: u32,
    cv: [f64; AIR_SLOTS],
    /// Reset to this state after every tick (an open field or a heat reservoir).
    reservoir: Option<([u64; AIR_SLOTS], i64)>,
    imported: [i64; AIR_SLOTS + 1],
    tick: u64,
}

impl MockAir {
    fn temperature_k(&self) -> f64 {
        let cv: f64 = (0..AIR_SLOTS)
            .map(|i| self.umol[i] as f64 * 1e-6 * self.cv[i])
            .sum();
        self.energy_mj as f64 * 1e-3 / cv
    }

    fn tick(&mut self) {
        let t = self.temperature_k();
        self.port.publish_view(Some(AirView {
            tick: self.tick,
            cell: [0, 0, 0],
            gas_voxels: self.gas_voxels,
            umol: self.umol.map(|v| v as u32),
            energy_mj: self.energy_mj as u32,
            temperature_k: t as f32,
        }));
        if let Some(req) = self.port.take_request() {
            let mut out = AirOutcome {
                tick: self.tick,
                applied: true,
                ..AirOutcome::default()
            };
            let mut taken_j = 0.0;
            for i in 0..AIR_SLOTS {
                let take = u64::from(req.take_umol[i]).min(self.umol[i]);
                out.taken_umol[i] = take as u32;
                out.given_umol[i] = req.give_umol[i];
                taken_j += take as f64 * 1e-6 * self.cv[i] * t;
                self.umol[i] = self.umol[i] - take + u64::from(req.give_umol[i]);
                self.imported[i] += i64::from(req.give_umol[i]) - take as i64;
            }
            let taken_mj = ((taken_j * 1e3).round() as i64).clamp(0, self.energy_mj);
            let held = self.energy_mj - taken_mj;
            let e = i64::from(req.energy_mj).max(-held);
            out.energy_mj = e as i32;
            out.taken_energy_mj = taken_mj as u32;
            self.energy_mj += e - taken_mj;
            self.imported[AIR_SLOTS] += e - taken_mj;
            self.port.publish_outcome(out);
        }
        if let Some((u, e)) = self.reservoir {
            self.umol = u;
            self.energy_mj = e;
        }
        self.tick += 1;
    }
}

struct Rig {
    world: VoxelWorld,
    reg: Arc<MaterialRegistry>,
    classes: MaterialClasses,
    data: PlayerData,
    params: Arc<NeedsParams>,
    player: Player,
    air: AirPort,
    mock: MockAir,
}

fn rig(factor: f64, o2_fraction_scale: f64, temperature_k: f64, open: bool) -> Rig {
    let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
    let gases = GasRegistry::load_bundled().expect("gases");
    let data = PlayerData::load_bundled().expect("player data");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(256, 256, 256),
    ));
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                world.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    world.set_edits_need_loaded(true);
    let rock = Voxel::from_material(reg.id_of("granite").expect("granite"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(256, FLOOR_TOP, 256),
        rock,
    );
    let reactions = cw_data::ReactionRegistry::load_bundled(&reg, &gases).expect("reactions");
    let params =
        Arc::new(NeedsParams::new(&data, &gases, &reg, &reactions, factor).expect("params"));
    let air_mat = reg.get(reg.id_of("air").expect("air")).expect("air");
    let x = gases.mole_fractions(air_mat).expect("composition");
    let mut cv = [0.0; AIR_SLOTS];
    for (id, g) in gases.iter() {
        cv[id.index()] = g.cv_j_molk();
    }
    let n_total_umol = 101_325.0 * 0.512 / (8.314_462_618 * temperature_k) * 1e6;
    let mut umol = [0u64; AIR_SLOTS];
    for (i, f) in x.iter().enumerate() {
        umol[i] = (n_total_umol * f) as u64;
    }
    umol[params.slot_o2] = (umol[params.slot_o2] as f64 * o2_fraction_scale) as u64;
    let cvt: f64 = (0..AIR_SLOTS).map(|i| umol[i] as f64 * 1e-6 * cv[i]).sum();
    let energy_mj = (cvt * temperature_k * 1e3) as i64;
    let air = AirPort::new();
    air.attach();
    let mock = MockAir {
        port: air.clone(),
        umol,
        energy_mj,
        gas_voxels: 512,
        cv,
        reservoir: open.then_some((umol, energy_mj)),
        imported: [0; AIR_SLOTS + 1],
        tick: 0,
    };
    let mut player = Player::new(&data, DVec3::new(12.0, 5.0, 12.0), Mode::Survival);
    player.enable_life(Arc::clone(&params), DVec3::new(20.0, 5.0, 20.0));
    let classes = MaterialClasses::from_registry(&reg);
    Rig {
        world,
        reg,
        classes,
        data,
        params,
        player,
        air,
        mock,
    }
}

impl Rig {
    fn tick(&mut self, input: &PlayerInput) -> Vec<PlayerEvent> {
        self.mock.tick();
        let water = cw_physics::VoxelWater::new(&self.world, &self.classes);
        self.player
            .tick(input, &self.world, &self.classes, &water, &[], DT_S);
        let env = LiveEnv {
            registry: &self.reg,
            classes: &self.classes,
            unloaded: UnloadedPolicy::Hit,
            air: &self.air,
            hydro: None,
            moisture: None,
            injury: self.data.injury,
            weather: cw_game::Weather::default(),
            heat_sources: &[],
        };
        let _ = self.player.live(input, &mut self.world, &env, DT_S);
        self.player.take_events()
    }

    fn run(&mut self, ticks: u64) -> Vec<PlayerEvent> {
        let input = PlayerInput::default();
        let mut all = Vec::new();
        for _ in 0..ticks {
            all.extend(self.tick(&input));
        }
        all
    }
}

#[test]
fn a_sealed_cell_loses_oxygen_at_the_rate_of_the_data_and_every_book_is_exact() {
    let mut r = rig(36.0, 1.0, 288.15, false);
    let o2 = r.params.slot_o2;
    let co2 = r.params.slot_co2;
    let (o2_0, co2_0, e_0) = (r.mock.umol[o2], r.mock.umol[co2], r.mock.energy_mj);
    let t0 = r.mock.temperature_k();
    let initial = r.mock.umol;
    let ticks = 6000u64;
    r.run(ticks);
    let l = r.player.life().expect("life");
    let n = l.needs();
    let seconds = ticks as f64 * f64::from(DT_S);
    // The player is idle: the rate is the idle factor of the data (shivering is off at 37 C).
    let predicted_umol = r
        .params
        .o2_umol_per_s(r.params.activity_w(cw_game::Activity::Idle))
        * seconds;
    let removed = (o2_0 - r.mock.umol[o2]) as f64;
    assert!(
        (removed / predicted_umol - 1.0).abs() < 0.02,
        "removed {removed} umol, the data predicts {predicted_umol}"
    );
    // Exact books: the air lost what the body took; the body burnt what it took, less the
    // change of its store (plus what is in flight).
    assert_eq!(o2_0 - r.mock.umol[o2], n.totals.o2_taken_umol);
    assert_eq!(
        n.totals.o2_taken_umol + r.params.o2_store_full_umol - n.o2_store_umol,
        n.totals.o2_burnt_umol
    );
    // CO2: produced = given + owed (+ in flight, one tick), RQ times the oxygen burnt.
    assert_eq!(r.mock.umol[co2] - co2_0, n.totals.co2_given_umol);
    let rq = f64::from(r.data.needs.metabolism.respiratory_quotient);
    let produced = n.totals.co2_produced_umol as f64;
    // The respiratory quotient is that of the reserve's composition (C 54.4 %, H 7.96 %,
    // O 37.64 %), 0.8502, the 0.85 of the data to within 0.1 %.
    assert!((produced / (n.totals.o2_burnt_umol as f64 * rq) - 1.0).abs() < 1e-3);
    assert!(n.totals.co2_produced_umol - n.totals.co2_given_umol < 200);
    // CO2 and heat rise.
    assert!(r.mock.umol[co2] > co2_0);
    assert!(r.mock.energy_mj > e_0 && r.mock.temperature_k() > t0);
    // The mock's ledger is exact for every species and the energy.
    for i in 0..AIR_SLOTS {
        assert_eq!(
            r.mock.umol[i] as i64 - r.mock.imported[i],
            initial[i] as i64
        );
    }
    assert!(l.health_hp() > 99.0);
}

#[test]
fn the_air_gets_the_physical_vapour_and_the_game_time_rest_leaves_as_liquid() {
    // Decision 1: air and heat are physical, the water store drains at game time. The vapour
    // given to a sealed cell must not depend on the day length factor.
    let ticks = 6000u64;
    let mut fast = rig(36.0, 1.0, 288.15, false);
    let mut slow = rig(1.0, 1.0, 288.15, false);
    fast.run(ticks);
    slow.run(ticks);
    let tf = fast.player.life().expect("life").needs().totals;
    let ts = slow.player.life().expect("life").needs().totals;
    let lump = fast.params.lump_umol as i64;
    assert!(
        (tf.vapour_given_umol as i64 - ts.vapour_given_umol as i64).abs() <= 2 * lump,
        "vapour to the air: factor 36 {} umol, factor 1 {} umol",
        tf.vapour_given_umol,
        ts.vapour_given_umol
    );
    assert_eq!(ts.time_scale_liquid_w, 0);
    // The body still loses 36 times the physical evaporation.
    let lost = (tf.vapour_produced_w + tf.time_scale_liquid_w) as f64;
    assert!(
        (lost / (36.0 * tf.vapour_produced_w as f64) - 1.0).abs() < 0.01,
        "evaporation at game time {lost} W, physical {} W",
        tf.vapour_produced_w
    );
    // The air's temperature rise does not depend on the factor either.
    let rise_f = fast.mock.temperature_k() - 288.15;
    let rise_s = slow.mock.temperature_k() - 288.15;
    assert!(
        (rise_f - rise_s).abs() <= 0.02 * rise_s.abs().max(1e-3),
        "rise {rise_f} K at factor 36, {rise_s} K at factor 1"
    );
}

/// The rig with no atmosphere attached to the port.
fn rig_without_atmosphere() -> Rig {
    let mut r = rig(36.0, 1.0, 288.15, false);
    r.air = AirPort::new();
    r
}

#[test]
fn without_an_atmosphere_the_open_air_refills_the_oxygen() {
    let mut r = rig_without_atmosphere();
    let full = r.params.o2_store_full_umol;
    let life = r.player.life_mut().expect("life");
    life.needs_mut().o2_store_umol = full / 4;
    r.run(1200);
    let refilled = r
        .player
        .life()
        .expect("life")
        .needs()
        .o2_fraction(&r.params);
    // The deficit falls by e with every `refill_time_s`; a minute is two of them.
    assert!(refilled > 0.85, "a minute refills the store: {refilled}");
    // Far longer than the store lasts.
    r.run(20_000);
    let l = r.player.life().expect("life");
    let n = l.needs();
    assert!(n.o2_fraction(&r.params) > 0.99);
    assert_eq!(l.last_damage_hp()[Hazard::Hypoxia.index()], 0.0);
    assert!(l.health_hp() > 99.0);
    // The store's own book is exact: what was burnt was taken or had been there.
    let t = n.totals;
    assert_eq!(
        full / 4 + t.o2_taken_umol,
        n.o2_store_umol + t.o2_burnt_umol
    );
}

#[test]
fn without_an_atmosphere_the_breath_still_runs_out_under_water() {
    let mut r = rig_without_atmosphere();
    let water = Voxel::from_material(r.params.water_material);
    let (lo, hi) = (
        VoxelPos::new(90, FLOOR_TOP, 90),
        VoxelPos::new(150, FLOOR_TOP + 60, 150),
    );
    r.world.fill_box(lo, hi, water);
    let input = PlayerInput::default();
    r.tick(&input);
    // Held at the bottom.
    let step = |r: &mut Rig, wet: bool| {
        if wet {
            r.world.fill_box(lo, hi, water);
        }
        r.tick(&input)
    };
    let start = r.player.life().expect("life").needs().clone();
    for _ in 0..100 {
        step(&mut r, true);
    }
    let n = r.player.life().expect("life").needs().clone();
    assert!(n.o2_store_umol < start.o2_store_umol, "the breath drains");
    assert_eq!(n.totals.o2_taken_umol, start.totals.o2_taken_umol);
    assert_eq!(
        start.o2_store_umol - n.o2_store_umol,
        n.totals.o2_burnt_umol - start.totals.o2_burnt_umol
    );
    // An empty store hurts; back in the air it fills again.
    r.player.life_mut().expect("life").needs_mut().o2_store_umol = 0;
    step(&mut r, true);
    let hurt = r.player.life().expect("life").last_damage_hp()[Hazard::Hypoxia.index()];
    assert!(hurt > 0.0, "suffocating under water");
    r.world.fill_box(lo, hi, Voxel::AIR);
    for _ in 0..200 {
        step(&mut r, false);
    }
    let l = r.player.life().expect("life");
    assert!(l.needs().o2_fraction(&r.params) > 0.2);
    assert_eq!(l.last_damage_hp()[Hazard::Hypoxia.index()], 0.0);
}

#[test]
fn in_an_open_field_the_oxygen_stays_at_ambient_and_nothing_hurts() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    r.run(4000);
    let l = r.player.life().expect("life");
    assert!(l.needs().o2_fraction(&r.params) > 0.99);
    let air = r.params.sense(r.air.view().as_ref());
    assert!((air.o2_pressure_pa - 21_228.0).abs() < 600.0);
    assert!((l.health_hp() - 100.0).abs() < 1e-9);
    assert!((l.needs().core_k - 310.15).abs() < 0.5);
}

#[test]
fn thin_air_kills_after_the_store_and_the_hypoxia_damage() {
    let mut r = rig(36.0, 0.3, 288.15, false);
    let events = r.run(12_000);
    let died = events.iter().any(|e| {
        matches!(
            e,
            PlayerEvent::Died {
                hazard: Hazard::Hypoxia,
                ..
            }
        )
    });
    assert!(died, "the player dies of hypoxia in air with 6 % oxygen");
    assert_eq!(r.player.life().expect("life").deaths(), 1);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, PlayerEvent::Respawned { .. }))
    );
}

#[test]
fn cold_air_gives_hypothermia_at_the_predicted_time() {
    let ambient_k = 243.15;
    let mut r = rig(1.0, 1.0, ambient_k, true);
    let d = r.data.needs.clone();
    let p = Arc::clone(&r.params);
    // Independent integration of the documented ODE (RK4, 0.5 s) with the constants of the data.
    let u = p.conductance_w_k;
    let c = p.heat_capacity_j_k;
    let m0 = p.activity_w(cw_game::Activity::Idle);
    let jmol = d.metabolism.j_per_mol_o2();
    let t_exh = f64::from(d.air.exhaled_air_temperature_k);
    let rq = f64::from(d.metabolism.respiratory_quotient);
    // Everything the body loses besides the dry heat, as the model books it: the latent heat of
    // the water that evaporates (sweat, skin, breath), the sensible heat of the CO2 and of the
    // vapour leaving at the exhaled temperature, less the energy of the oxygen breathed in.
    let f = |t: f64| {
        let shiver = ((f64::from(d.heat.set_point_k) - t) * f64::from(d.heat.shiver_gain_w_k))
            .clamp(0.0, f64::from(d.heat.shiver_max_w));
        let m = m0 + shiver;
        let o2_mol_s = m / jmol;
        let sweat = ((t - f64::from(d.heat.set_point_k)) * f64::from(d.heat.sweat_gain_kg_s_k))
            .clamp(0.0, f64::from(d.heat.sweat_max_kg_s));
        let mw = p.molar_mass_kg_mol[p.slot_vapour];
        let breath = f64::from(d.air.exhaled_vapour_mol_per_mol_o2) * o2_mol_s * mw;
        let evap_kg_s = sweat + f64::from(d.heat.insensible_water_kg_day) / 86_400.0 + breath;
        let latent = f64::from(d.heat.latent_heat_j_kg) * evap_kg_s;
        let gas = o2_mol_s * rq * p.cv_j_molk[p.slot_co2] * t_exh
            + evap_kg_s / mw * p.cv_j_molk[p.slot_vapour] * t_exh
            - o2_mol_s * p.cv_j_molk[p.slot_o2] * ambient_k;
        (m - u * (t - ambient_k) - latent - gas) / c
    };
    let (mut t, mut s) = (f64::from(d.heat.set_point_k), 0.0);
    let h = 0.5;
    let limit = f64::from(d.heat.hypothermia_k);
    while t > limit && s < 4.0e5 {
        let k1 = f(t);
        let k2 = f(t + 0.5 * h * k1);
        let k3 = f(t + 0.5 * h * k2);
        let k4 = f(t + h * k3);
        t += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        s += h;
    }
    assert!(s < 4.0e5, "the model reaches hypothermia in the cold");
    let predicted_s = s;
    // The game: the same air, tick by tick (the gas exchanges are small corrections).
    let input = PlayerInput::default();
    let mut ticks = 0u64;
    while r.player.life().expect("life").needs().core_k > limit && ticks < 8_000_000 {
        r.mock.tick();
        r.player
            .tick(&input, &r.world, &r.classes, &NoWater, &[], DT_S);
        let env = LiveEnv {
            registry: &r.reg,
            classes: &r.classes,
            unloaded: UnloadedPolicy::Hit,
            air: &r.air,
            hydro: None,
            moisture: None,
            injury: r.data.injury,
            weather: cw_game::Weather::default(),
            heat_sources: &[],
        };
        let _ = r.player.live(&input, &mut r.world, &env, DT_S);
        r.player.life_mut().expect("life").set_health_hp(100.0);
        ticks += 1;
    }
    let measured_s = ticks as f64 * f64::from(DT_S);
    assert!(
        (measured_s / predicted_s - 1.0).abs() < 0.03,
        "hypothermia after {measured_s:.0} s, predicted {predicted_s:.0} s"
    );
}

#[test]
fn the_old_player_file_loads_and_the_new_one_round_trips_the_life() {
    let text = "(version: 1, mode: Survival, position_m: (1.0, 2.0, 3.0), velocity_m_s: (0.0, 0.0, 0.0), yaw_deg: 0.0, pitch_deg: 0.0)";
    let old = PlayerSave::parse(text, std::path::Path::new("old.ron")).expect("a version 1 file");
    assert!(old.life.is_none());
    let mut r = rig(36.0, 1.0, 288.15, true);
    r.run(200);
    let save = r.player.to_save(0.0, 0.0, &r.reg);
    assert_eq!(save.version, cw_game::PLAYER_FILE_VERSION);
    let dir = std::env::temp_dir().join(format!("cw_needs_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    save.write(&dir).expect("write");
    let back = PlayerSave::read(&dir).expect("read").expect("file");
    assert_eq!(back, save);
    let mut p2 = Player::new(&r.data, DVec3::ZERO, Mode::Survival);
    p2.enable_life(Arc::clone(&r.params), DVec3::ZERO);
    p2.restore_life(&back, &r.reg).expect("restore");
    assert_eq!(
        p2.life().expect("life").needs().o2_store_umol,
        r.player.life().expect("life").needs().o2_store_umol
    );
}

fn count(world: &VoxelWorld, id: MaterialId, around: VoxelPos, r: i32) -> u64 {
    let mut n = 0;
    for z in -r..=r {
        for y in -r..=r {
            for x in -r..=r {
                let p = VoxelPos::new(around.0.x + x, around.0.y + y, around.0.z + z);
                if world.get(p).material() == id {
                    n += 1;
                }
            }
        }
    }
    n
}

#[test]
fn death_drops_the_inventory_with_nothing_lost_and_the_stash_is_picked_up_again() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    let reg = Arc::clone(&r.reg);
    let granite = reg.id_of("granite").expect("granite");
    let loam = reg.id_of("loam").expect("loam");
    let tools = cw_data::ToolsData::load_bundled(&reg).expect("tools");
    let item = ToolItem::with_hardest_head(tools.tool("stone_pick").expect("pick"), &reg)
        .expect("pick item");
    let head = item.head_material().expect("head");
    {
        let inv = r.player.inventory_mut();
        inv.add(granite, 3 * reg.voxel_mass_mg(granite) + 1234)
            .expect("add");
        inv.add(loam, 5 * reg.voxel_mass_mg(loam) + 77)
            .expect("add");
        inv.add_tool(item);
    }
    let ids = [granite, loam, head];
    let at = VoxelPos::new(120, 50, 120);
    let before: Vec<u64> = ids
        .iter()
        .map(|&m| {
            r.player.inventory().total_material_mg(m)
                + count(&r.world, m, at, 12) * reg.voxel_mass_mg(m)
        })
        .collect();
    r.player.life_mut().expect("life").set_health_hp(0.0);
    let events = r.run(2);
    let died = events.iter().find_map(|e| match e {
        PlayerEvent::Died {
            voxels_dropped,
            stash_mg,
            ..
        } => Some((*voxels_dropped, *stash_mg)),
        _ => None,
    });
    let (voxels, stash_mg) = died.expect("the player died");
    assert!(voxels >= 8 && stash_mg > 0);
    assert_eq!(
        r.player.inventory().mass_mg(),
        0,
        "an empty inventory after the respawn"
    );
    let life = r.player.life().expect("life");
    let stash_total = |m: MaterialId| -> u64 {
        life.stashes()
            .iter()
            .map(|s| s.materials.get(&m).copied().unwrap_or(0))
            .sum()
    };
    for (k, &m) in ids.iter().enumerate() {
        let after = count(&r.world, m, at, 12) * reg.voxel_mass_mg(m) + stash_total(m);
        assert_eq!(
            after, before[k],
            "material {m:?}: world + stash + inventory"
        );
    }
    // Walking back to the stash gets the remainders back.
    let pos = life.stashes()[0].position_m;
    r.player.life_mut().expect("life");
    let mut p2_feet = DVec3::from_array(pos);
    p2_feet.y += 0.0;
    let mut guard = 0;
    while !r.player.life().expect("life").stashes().is_empty() && guard < 5 {
        r.player.toggle_mode(p2_feet + DVec3::new(0.0, 1.65, 0.0));
        r.player.toggle_mode(p2_feet + DVec3::new(0.0, 1.65, 0.0));
        r.run(2);
        guard += 1;
    }
    assert!(r.player.life().expect("life").stashes().is_empty());
    assert_eq!(r.player.inventory().mass_mg(), stash_mg);
}

#[test]
fn fly_mode_suspends_the_needs() {
    let mut r = rig(36.0, 0.3, 288.15, false);
    r.player.toggle_mode(DVec3::new(12.0, 7.0, 12.0));
    assert_eq!(r.player.mode(), Mode::Fly);
    r.run(2000);
    let l = r.player.life().expect("life");
    assert_eq!(l.needs().o2_store_umol, r.params.o2_store_full_umol);
    assert!((l.health_hp() - 100.0).abs() < 1e-12);
}

#[test]
fn a_request_in_flight_never_loses_what_it_carries() {
    // No atmosphere answers: the port is connected but the mock never ticks. The body posts one
    // request and then holds everything else; a save puts the request's amounts back.
    let mut r = rig(36.0, 1.0, 288.15, true);
    let input = PlayerInput::default();
    for _ in 0..50 {
        r.player
            .tick(&input, &r.world, &r.classes, &NoWater, &[], DT_S);
        let env = LiveEnv {
            registry: &r.reg,
            classes: &r.classes,
            unloaded: UnloadedPolicy::Hit,
            air: &r.air,
            hydro: None,
            moisture: None,
            injury: r.data.injury,
            weather: cw_game::Weather::default(),
            heat_sources: &[],
        };
        let _ = r.player.live(&input, &mut r.world, &env, DT_S);
    }
    assert!(r.air.request_pending());
    let n = r.player.life().expect("life").needs();
    let save = n.to_save(&r.params, &r.reg);
    assert_eq!(
        save.co2_owed_umol + n.totals.co2_given_umol,
        n.totals.co2_produced_umol
    );
    let _ = AirRequest::default();
}

// ---- water -------------------------------------------------------------------------------

use cw_sim::units::{W_PER_FILL, W_PER_HU, fill_of_aux};
use cw_sim::{CouplingPort, ExchangeResult};

fn water_w(r: &Rig) -> u64 {
    let water = r.params.water_material;
    let mut w = 0;
    for z in 100..160 {
        for y in 40..100 {
            for x in 100..160 {
                let v = r.world.get(VoxelPos::new(x, y, z));
                if v.material() == water {
                    w += u64::from(fill_of_aux(v.aux())) * W_PER_FILL;
                }
            }
        }
    }
    w
}

fn pond(r: &mut Rig, x: std::ops::Range<i32>, z: std::ops::Range<i32>, top: i32) {
    let water = Voxel::from_material(r.params.water_material);
    r.world.fill_box(
        VoxelPos::new(x.start, FLOOR_TOP, z.start),
        VoxelPos::new(x.end, top, z.end),
        water,
    );
}

/// Looking at the pond from the feet: east, 50 degrees down.
fn drink_input() -> PlayerInput {
    PlayerInput {
        yaw_rad: std::f32::consts::FRAC_PI_2,
        pitch_rad: -50f32.to_radians(),
        drink: true,
        ..PlayerInput::default()
    }
}

/// The water the body holds less what it made from its own mass (metabolic water, the water of
/// the burning of the food and the reserve): the part that was the world's.
fn body_water_w(r: &Rig) -> u64 {
    let life = r.player.life().expect("life");
    life.water_total_w() - life.needs().totals.metabolic_water_w
}

/// The vapour that went into the mock air, in `W`.
fn vapour_in_air_w(r: &Rig) -> u64 {
    let given = r
        .player
        .life()
        .expect("life")
        .needs()
        .totals
        .vapour_given_umol;
    given / r.params.lump_umol * r.params.lump_w
}

#[test]
fn drinking_removes_exactly_what_the_body_gains_from_the_voxel_water() {
    let mut r = rig(1.0, 1.0, 288.15, true);
    pond(&mut r, 123..145, 112..128, 52);
    r.player.life_mut().expect("life").needs_mut().water_w = r.params.reserve_w / 2;
    let before = water_w(&r) + body_water_w(&r) + vapour_in_air_w(&r);
    let reserve0 = r.player.life().expect("life").needs().water_w;
    let input = drink_input();
    for _ in 0..400 {
        r.tick(&input);
    }
    let l = r.player.life().expect("life");
    let drunk = l.needs().totals.drunk_w;
    assert!(drunk > 0, "the player drinks");
    assert_eq!(drunk % W_PER_FILL, 0, "whole fill steps come out of voxels");
    assert_eq!(
        water_w(&r) + body_water_w(&r) + vapour_in_air_w(&r),
        before,
        "pond + body + air is exact"
    );
    assert!(l.needs().water_w > reserve0, "the reserve rose");
    let kg = drunk as f64 / r.params.w_per_kg;
    assert!(kg > 0.5, "{kg} kg drunk");
}

#[test]
fn the_water_ledger_with_the_player_is_exact_over_a_scripted_day() {
    // A game day at factor 36 is 2400 s = 48 000 ticks. The player drinks for a while now and
    // then; the urine goes into the voxel water at the feet.
    let mut r = rig(36.0, 1.0, 288.15, true);
    pond(&mut r, 123..145, 112..128, 52);
    let before = water_w(&r) + body_water_w(&r) + vapour_in_air_w(&r);
    let drink = drink_input();
    let idle = PlayerInput::default();
    for t in 0..48_000u64 {
        let input = if t % 6000 < 400 { &drink } else { &idle };
        r.tick(input);
        if t % 4000 == 0 {
            assert_eq!(
                water_w(&r) + body_water_w(&r) + vapour_in_air_w(&r),
                before,
                "tick {t}"
            );
        }
    }
    let totals = r.player.life().expect("life").needs().totals;
    assert_eq!(totals.discarded_water_w, 0);
    assert!(totals.voided_w > 0, "urine reached the world");
    assert!(totals.drunk_w > 0 && totals.vapour_produced_w > 0);
    assert_eq!(
        water_w(&r) + body_water_w(&r) + vapour_in_air_w(&r),
        before,
        "pond + body + vapour in the air, in W"
    );
    assert_eq!(totals.discarded_co2_umol + totals.discarded_vapour_w, 0);
}

#[test]
fn under_water_the_store_drains_and_damage_follows() {
    let mut r = rig(1.0, 1.0, 288.15, true);
    let water = Voxel::from_material(r.params.water_material);
    r.world.fill_box(
        VoxelPos::new(100, FLOOR_TOP, 100),
        VoxelPos::new(140, FLOOR_TOP + 30, 140),
        water,
    );
    let dive = PlayerInput {
        swim_down: true,
        ..PlayerInput::default()
    };
    let mut submerged_ticks = 0;
    let mut first_damage = None;
    for t in 0..8000u64 {
        r.tick(&dive);
        let l = r.player.life().expect("life");
        if r.player.report().eye_submerged {
            submerged_ticks += 1;
        }
        if l.health_hp() < 100.0 && first_damage.is_none() {
            first_damage = Some(t);
        }
        if l.deaths() > 0 {
            break;
        }
    }
    assert!(submerged_ticks > 100, "the head is under water");
    let first = first_damage.expect("hypoxia damage follows");
    assert!(first > 300 && first < 2000, "first damage at tick {first}");
}

/// The hydro side of the lane for tests: depth per cell, applied like the real one.
struct MockHydro {
    port: CouplingPort,
    depth_hu: std::collections::BTreeMap<(i32, i32), i64>,
    tick: u64,
    taken_hu: i64,
    given_hu: i64,
}

impl MockHydro {
    fn tick(&mut self) {
        let (_, requests) = self.port.drain_for_tick();
        let mut results = Vec::new();
        for q in requests {
            let d = self.depth_hu.entry(q.cell).or_insert(0);
            let applied = if q.delta_hu >= 0 {
                q.delta_hu
            } else {
                -(-q.delta_hu).min(*d)
            };
            *d += applied;
            if applied < 0 {
                self.taken_hu += -applied;
            } else {
                self.given_hu += applied;
            }
            results.push(ExchangeResult {
                cell: q.cell,
                requested_hu: q.delta_hu,
                applied_hu: applied,
            });
        }
        self.port.publish(
            self.tick,
            Some(cw_sim::WindowInfo {
                origin_cell: (-1000, -1000),
                cells: 4000,
            }),
            Vec::new(),
            results,
        );
        self.tick += 1;
    }
}

/// A surface field: water over a rectangle of voxel columns up to a height.
struct Lake {
    x: std::ops::Range<i32>,
    z: std::ops::Range<i32>,
    surface_voxels: f32,
}

impl cw_sim::SoilMoisture for Lake {
    fn saturation_at_voxel(&self, _x: i32, _z: i32) -> Option<f32> {
        None
    }
    fn water_surface_at_voxel(&self, x: i32, z: i32) -> Option<f32> {
        (self.x.contains(&x) && self.z.contains(&z)).then_some(self.surface_voxels)
    }
}

#[test]
fn drinking_and_voiding_through_the_hydro_lane_are_exact_and_a_lake_floats_the_player() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    let port = CouplingPort::new();
    let mut hydro = MockHydro {
        port: port.clone(),
        depth_hu: std::collections::BTreeMap::new(),
        tick: 0,
        taken_hu: 0,
        given_hu: 0,
    };
    // The field says there is water from voxel layer 50 (the floor) up to layer 53 over the
    // columns east of the player; the mock hydro holds a lot of water in the cells there.
    let lake = Lake {
        x: 124..160,
        z: 100..140,
        surface_voxels: 53.0,
    };
    for cx in 31..40 {
        for cz in 25..35 {
            hydro.depth_hu.insert((cx, cz), 300_000);
        }
    }
    let total_hu = |h: &MockHydro| h.depth_hu.values().sum::<i64>();
    r.player.life_mut().expect("life").needs_mut().water_w = r.params.reserve_w / 4;
    let before_w = total_hu(&hydro) as u64 * W_PER_HU + body_water_w(&r) + vapour_in_air_w(&r);
    let input = drink_input();
    let idle = PlayerInput::default();
    for t in 0..24_000u64 {
        let i = if t < 600 || (12_000..12_600).contains(&t) {
            &input
        } else {
            &idle
        };
        hydro.tick();
        r.mock.tick();
        r.player.tick(i, &r.world, &r.classes, &NoWater, &[], DT_S);
        let env = LiveEnv {
            registry: &r.reg,
            classes: &r.classes,
            unloaded: UnloadedPolicy::Hit,
            air: &r.air,
            hydro: Some(&port),
            moisture: Some(&lake),
            injury: r.data.injury,
            weather: cw_game::Weather::default(),
            heat_sources: &[],
        };
        let _ = r.player.live(i, &mut r.world, &env, DT_S);
    }
    let l = r.player.life().expect("life");
    assert!(hydro.taken_hu > 0, "the player drank from the lake");
    assert!(hydro.given_hu > 0, "the urine went into the lake");
    let totals = l.needs().totals;
    let (taking, giving) = l.water_in_flight_w();
    assert_eq!(taking, 0);
    // Water in flight to the hydro counts with the body until it is applied: the body total
    // already left it, the hydro total has not yet gained it.
    let after_w =
        total_hu(&hydro) as u64 * W_PER_HU + giving + body_water_w(&r) + vapour_in_air_w(&r);
    assert_eq!(after_w, before_w, "lake + body + air is exact");
    assert_eq!(totals.drunk_w, hydro.taken_hu as u64 * W_PER_HU);
    // The lake floats a player standing in it: the surface is 0.3 m over a floor at 5.0 m.
    let sw = cw_game::SurfaceWater::new(&r.world, &r.classes, Some(&lake), 1000.0);
    use cw_physics::WaterPort;
    let imm = sw.immersion(DVec3::new(13.0, 5.0, 11.0), DVec3::new(13.6, 6.8, 11.6));
    assert!((imm.fraction - 0.3 / 1.8).abs() < 0.02, "{}", imm.fraction);
}

#[test]
fn a_crush_is_one_episode_and_a_fall_scales_with_the_speed() {
    use cw_game::{InjuryCause, Life, LifeInput};
    let r = rig(1.0, 1.0, 288.15, true);
    let mut life = Life::new(Arc::clone(&r.params), DVec3::ZERO);
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(64, 64, 64),
    ));
    let mut inv = cw_game::Inventory::new();
    let report = cw_physics::StepReport::default();
    let env = LiveEnv {
        registry: &r.reg,
        classes: &r.classes,
        unloaded: UnloadedPolicy::Air,
        air: &r.air,
        hydro: None,
        moisture: None,
        injury: r.data.injury,
        weather: cw_game::Weather::default(),
        heat_sources: &[],
    };
    let mut hp_after = |life: &mut Life, events: &[PlayerEvent]| {
        let input = LifeInput {
            activity: cw_game::Activity::Idle,
            drink: false,
            report: &report,
            feet_m: DVec3::new(3.0, 3.0, 3.0),
            eye_m: DVec3::new(3.0, 4.65, 3.0),
            view: (0.0, 0.0),
            body_box: (DVec3::new(2.7, 3.0, 2.7), DVec3::new(3.3, 4.8, 3.3)),
            events,
            dt_s: 0.05,
        };
        life.tick(&env, &input, &mut world, &mut inv);
        life.health_hp()
    };
    // Ten ticks of the same crush at a damage fraction of 0.3: 30 hp once, plus 5 hp/s for 0.5 s.
    let crush = PlayerEvent::Injured {
        energy_j: 400.0,
        damage_fraction: 0.3,
        cause: InjuryCause::Crush {
            body_mass_kg: 100.0,
        },
    };
    let mut hp = 0.0;
    for _ in 0..10 {
        hp = hp_after(&mut life, std::slice::from_ref(&crush));
    }
    assert!((100.0 - hp - (30.0 + 2.5)).abs() < 0.1, "hp {hp}");
    // A fall at 12 m/s: (12 - 7.7) / (16 - 7.7) of the health.
    let mut life = Life::new(Arc::clone(&r.params), DVec3::ZERO);
    let fall = PlayerEvent::Landed {
        impact_speed_m_s: 12.0,
        injurious: true,
    };
    let hp = hp_after(&mut life, &[fall]);
    let expect = 100.0 * (12.0 - 7.7) / (16.0 - 7.7);
    assert!((100.0 - hp - expect).abs() < 0.1, "hp {hp}");
}

#[test]
#[ignore = "a measurement: cargo test --release -p cw_game --test needs -- --ignored --nocapture cost"]
fn cost_of_a_life_tick() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    let input = drink_input();
    let idle = PlayerInput::default();
    let n = 40_000u32;
    for (name, inp) in [
        ("idle", &idle),
        ("looking at the ground with E held", &input),
    ] {
        let mut total = std::time::Duration::ZERO;
        for _ in 0..n {
            r.mock.tick();
            let water = cw_physics::VoxelWater::new(&r.world, &r.classes);
            r.player.tick(inp, &r.world, &r.classes, &water, &[], DT_S);
            let env = LiveEnv {
                registry: &r.reg,
                classes: &r.classes,
                unloaded: UnloadedPolicy::Hit,
                air: &r.air,
                hydro: None,
                moisture: None,
                injury: r.data.injury,
                weather: cw_game::Weather::default(),
                heat_sources: &[],
            };
            let t = std::time::Instant::now();
            let _ = r.player.live(inp, &mut r.world, &env, DT_S);
            total += t.elapsed();
        }
        println!(
            "live tick, {name}: {:.2} us",
            total.as_secs_f64() / f64::from(n) * 1e6
        );
    }
    // With food in the gut and a store that has room: the gut burns and is absorbed (task D).
    let b = r.reg.id_of("berries").expect("berries");
    let full = r.params.energy_store_full_j;
    let mut total = std::time::Duration::ZERO;
    for _ in 0..n {
        {
            let needs = r.player.life_mut().expect("life").needs_mut();
            if needs.gut_mg() < 100_000 {
                needs.eat(&r.params, b, 500_000);
            }
            needs.energy_store_j = full / 2;
        }
        r.mock.tick();
        let water = cw_physics::VoxelWater::new(&r.world, &r.classes);
        r.player
            .tick(&idle, &r.world, &r.classes, &water, &[], DT_S);
        let env = LiveEnv {
            registry: &r.reg,
            classes: &r.classes,
            unloaded: UnloadedPolicy::Hit,
            air: &r.air,
            hydro: None,
            moisture: None,
            injury: r.data.injury,
            weather: cw_game::Weather::default(),
            heat_sources: &[],
        };
        let t = std::time::Instant::now();
        let _ = r.player.live(&idle, &mut r.world, &env, DT_S);
        total += t.elapsed();
    }
    println!(
        "live tick, berries in the gut (burning and absorbing): {:.2} us",
        total.as_secs_f64() / f64::from(n) * 1e6
    );
}

// ---- food (task D) -----------------------------------------------------------------------

use cw_data::{RecipesData, ToolsData, atomic_mass_g_mol};
use cw_game::{ActionEnv, EatError, PlayerAction};

impl Rig {
    /// A tick with the actions of the queue carried out (eating).
    fn tick_act(&mut self, tools: &ToolsData, recipes: &RecipesData) -> Vec<PlayerEvent> {
        let events = self.tick(&PlayerInput::default());
        self.player.act(
            &ActionEnv {
                registry: &self.reg,
                tools,
                recipes,
            },
            DT_S,
        );
        events
    }

    fn needs(&self) -> &cw_game::Needs {
        self.player.life().expect("life").needs()
    }
}

struct Data {
    tools: ToolsData,
    recipes: RecipesData,
}

fn data(r: &Rig) -> Data {
    let tools = ToolsData::load_bundled(&r.reg).expect("tools");
    let recipes = RecipesData::load_bundled(&r.reg, &tools).expect("recipes");
    Data { tools, recipes }
}

fn berries(r: &Rig) -> MaterialId {
    r.reg.id_of("berries").expect("berries")
}

/// Eats `bites` bites of berries (one action per tick).
fn eat(r: &mut Rig, d: &Data, bites: usize) {
    let b = berries(r);
    for _ in 0..bites {
        r.player.queue_action(PlayerAction::Eat(b));
        r.tick_act(&d.tools, &d.recipes);
    }
}

/// Moles of an element per kg (umol per mg) in a list of `(element, mass fraction)`.
fn umol_mg(elements: &[(String, f32)], element: &str) -> f64 {
    let m = atomic_mass_g_mol(element).expect("element") * 1.0e-3;
    elements
        .iter()
        .filter(|(e, _)| e == element)
        .map(|(_, f)| f64::from(*f) / m)
        .sum()
}

#[test]
fn the_element_books_of_eating_and_respiration_balance() {
    // The day length factor of the game: the stores are a 36th of the physical ones, the burning
    // is at the physical rate and goes through the air port, so the atmosphere's ledger and the
    // body hold every atom.
    let mut r = rig(36.0, 1.0, 288.15, true);
    let d = data(&r);
    let b = berries(&r);
    r.player.inventory_mut().add(b, 600_000).expect("berries");
    // The gut holds 2 kg / 36 = 55.6 g: a bite is what fits.
    eat(&mut r, &d, 1);
    assert_eq!(r.needs().totals.eaten_mg, r.params.gut_capacity_mg);
    assert_eq!(r.needs().totals.eaten_mg, 55_556);
    assert_eq!(r.player.inventory().material_mg(b), 600_000 - 55_556);
    // Burn it all (133 kJ at 114 W is 1160 s), and a while of the body's own reserve after.
    for _ in 0..30_000 {
        r.tick_act(&d.tools, &d.recipes);
    }
    let n = r.needs();
    let t = n.totals;
    assert_eq!(n.gut_mg(), 0);
    // Mass: what was eaten is burnt or absorbed (the store, drawn on in the tick before the
    // meal, takes a little).
    assert_eq!(t.eaten_mg, t.gut_burnt_mg + t.absorbed_mg + n.gut_mg());
    assert!(t.absorbed_mg < 100, "{}", t.absorbed_mg);
    // The elements in: the food burnt and the reserve burnt (by the energy drawn).
    let food_elements = &r.reg.get(b).expect("berries").elements;
    let reserve = &r.data.needs.food.reserve;
    let reserve_mg = t.reserve_energy_j as f64 / (f64::from(reserve.energy_j_kg) / 1.0e6);
    let burnt = t.gut_burnt_mg as f64;
    let c_in = burnt * umol_mg(food_elements, "C") + reserve_mg * umol_mg(&reserve.elements, "C");
    let h_in = burnt * umol_mg(food_elements, "H") + reserve_mg * umol_mg(&reserve.elements, "H");
    let o_in = burnt * umol_mg(food_elements, "O") + reserve_mg * umol_mg(&reserve.elements, "O");
    let cho: f64 = ["C", "H", "O"]
        .iter()
        .flat_map(|e| food_elements.iter().filter(move |(x, _)| x == e))
        .map(|(_, f)| f64::from(*f))
        .sum();
    // Against the world: the atmosphere's ledger (the mock keeps the exact net import of every
    // species) holds what the body took and gave, and the body holds what it still owes.
    let (o2_slot, co2_slot) = (r.params.slot_o2, r.params.slot_co2);
    assert_eq!(r.mock.imported[o2_slot], -(t.o2_taken_umol as i64));
    assert_eq!(r.mock.imported[co2_slot], t.co2_given_umol as i64);
    let owed = n.to_save(&r.params, &r.reg).co2_owed_umol;
    let co2_out = (t.co2_given_umol + owed) as f64;
    let (h2o, o2) = (t.h2o_umol as f64, t.o2_burnt_umol as f64);
    assert!(
        (c_in - co2_out).abs() <= 3.0,
        "carbon: {c_in} umol in, {co2_out} in the air and owed"
    );
    assert!(
        (h_in - 2.0 * h2o).abs() <= 4.0,
        "hydrogen: {h_in} in, {h2o} water"
    );
    // Oxygen: the food's own and the oxygen the body took from the air (less the store's
    // change) end in the CO2 and the water.
    assert_eq!(
        t.o2_taken_umol + r.params.o2_store_full_umol - n.o2_store_umol,
        t.o2_burnt_umol
    );
    let co2 = t.co2_produced_umol as f64;
    assert!(
        (o_in + 2.0 * o2 - 2.0 * co2 - h2o).abs() <= 6.0,
        "oxygen: {o_in} + 2 x {o2} against 2 x {co2} + {h2o}"
    );
    // Mass: the food and the reserve and the oxygen = the CO2, the water and the residue.
    let kg_umol = |name: &str| {
        let gases = GasRegistry::load_bundled().expect("gases");
        gases
            .get(gases.id_of(name).expect("species"))
            .expect("species")
            .molar_mass_kg_mol() // = mg per umol (kg/mol x 1e6 mg/kg x 1e-6 mol/umol)
    };
    let absorbed_residue = t.absorbed_mg as f64 * (1.0 - cho);
    let mass_in = burnt + reserve_mg + o2 * kg_umol("O2") + absorbed_residue;
    let mass_out = co2 * kg_umol("CO2") + h2o * kg_umol("H2O") + t.residue_mg as f64;
    assert!(
        (mass_in - mass_out).abs() / mass_in < 1e-3,
        "{mass_in} mg in, {mass_out} mg out"
    );
    // The residue of the berries is their nitrogen and minerals (the absorbed food's too).
    let residue_in = (burnt + t.absorbed_mg as f64) * (1.0 - cho);
    assert!((t.residue_mg as f64 - residue_in).abs() < 2.0);
    // The water the burning gave is metabolic water, whole `W`, and it is physical.
    let w = t.h2o_umol as f64 * r.params.w_per_umol_h2o;
    assert!((t.metabolic_water_w as f64 - w).abs() <= 1.0);
    // No gas leaves the books: the body took the oxygen of the burning from the air, all of it
    // (the rate is the physical one: 114 W / 450.5 kJ per mole for 1500 s).
    let want_o2 = r
        .params
        .o2_umol_per_s(r.params.activity_w(cw_game::Activity::Idle))
        * 1500.0;
    assert!(
        (o2 / want_o2 - 1.0).abs() < 0.06,
        "{o2} umol of oxygen, {want_o2} predicted"
    );
}

#[test]
fn the_energy_store_drains_at_the_physical_metabolic_rate_and_is_scaled_by_the_day() {
    for factor in [1.0, 36.0] {
        let mut r = rig(factor, 1.0, 288.15, true);
        let d = data(&r);
        // The store is the physical 36 MJ over the factor.
        let full = r.params.energy_store_full_j;
        assert_eq!(full as f64, (36.0e6 / factor).round());
        let ticks = if factor > 1.0 { 48_000u64 } else { 3000 };
        for _ in 0..ticks {
            r.tick_act(&d.tools, &d.recipes);
        }
        let used = (full - r.needs().energy_store_j) as f64;
        // Idle, 1.3 MET x 1.17 W/kg x 75 kg, at the physical rate; no shivering at 15 C in
        // clothes.
        let idle_w = r.params.activity_w(cw_game::Activity::Idle);
        let want = idle_w * f64::from(DT_S) * ticks as f64;
        assert!(
            (used / want - 1.0).abs() < 1e-3,
            "factor {factor}: the store lost {used} J, the data say {want} J"
        );
        assert_eq!(r.needs().totals.reserve_energy_j as f64, used);
        assert_eq!(r.needs().totals.gut_energy_j, 0, "nothing was eaten");
        if factor > 1.0 {
            // 48 000 ticks are one game day (2400 s): it costs the physical day's 9.9 MJ over
            // the factor, and the full store lasts 36 MJ / 36 / 274 kJ = 3.65 game days.
            let day_j = idle_w * 86_400.0 / factor;
            assert!((used / day_j - 1.0).abs() < 1e-3, "{used} J of {day_j} J");
            assert!((full as f64 / used - 36.0e6 / 9.86e6).abs() < 0.05);
        }
    }
}

/// Walks or sprints forward for `ticks`; returns the distance in metres and the energy used in J.
fn walk(r: &mut Rig, sprint: bool, ticks: u32) -> (f64, u64) {
    let input = PlayerInput {
        forward: 1.0,
        sprint,
        ..PlayerInput::default()
    };
    // Up to speed first.
    for _ in 0..10 {
        r.tick(&input);
    }
    let (from, energy) = (r.player.body().position_m, r.needs().energy_store_j);
    for _ in 0..ticks {
        r.tick(&input);
    }
    let way = r.player.body().position_m.distance(from);
    (way, energy - r.needs().energy_store_j)
}

#[test]
fn a_sprint_is_faster_and_costs_more_until_the_energy_is_gone() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    let m = r.data.movement;
    r.run(20);
    let (walked, walk_j) = walk(&mut r, false, 40);
    assert!(!r.player.is_sprinting());
    let (sprinted, sprint_j) = walk(&mut r, true, 40);
    assert!(r.player.is_sprinting());
    let ratio = |a: f64, b: f64, want: f32| (a / b / f64::from(want) - 1.0).abs() < 0.02;
    assert!(ratio(sprinted, walked, m.sprint_speed_mult));
    assert!(
        ratio(sprint_j as f64, walk_j as f64, m.sprint_energy_mult),
        "{sprint_j} J sprinting, {walk_j} J walking"
    );
    // Exhausted: a walk, although the key is held, and also right after a small recovery.
    let full = r.params.energy_store_full_j;
    let set_energy = |r: &mut Rig, share: f64| {
        let life = r.player.life_mut().expect("life");
        life.needs_mut().energy_store_j = (full as f64 * share) as u64;
    };
    set_energy(&mut r, 0.04);
    let (tired, _) = walk(&mut r, true, 40);
    assert!(!r.player.is_sprinting());
    assert!(ratio(tired, walked, 1.0), "{tired} m, {walked} m");
    set_energy(&mut r, 0.5);
    walk(&mut r, true, 1);
    assert!(!r.player.is_sprinting(), "the key was never let go");
    walk(&mut r, false, 1);
    walk(&mut r, true, 1);
    assert!(r.player.is_sprinting());
}

#[test]
fn a_sprint_needs_the_ground_and_the_way_forward_and_lasts_through_a_jump() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    r.run(20);
    let sprint = |forward, right, jump| PlayerInput {
        forward,
        right,
        jump,
        sprint: true,
        ..PlayerInput::default()
    };
    for (forward, right) in [(0.0, 0.0), (-1.0, 0.0), (0.0, 1.0)] {
        r.tick(&sprint(forward, right, false));
        assert!(!r.player.is_sprinting(), "{forward} {right}");
    }
    // From a standing jump there is none before the landing.
    r.tick(&PlayerInput {
        jump: true,
        ..PlayerInput::default()
    });
    r.tick(&sprint(1.0, 0.0, false));
    assert!(!r.player.body().grounded && !r.player.is_sprinting());
    r.run(20);
    r.tick(&sprint(1.0, 0.0, false));
    assert!(r.player.is_sprinting());
    r.tick(&sprint(1.0, 0.0, true));
    r.tick(&sprint(1.0, 0.0, false));
    assert!(!r.player.body().grounded && r.player.is_sprinting());
}

#[test]
fn the_gut_pays_before_the_store_and_the_gut_refills_the_store() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    let d = data(&r);
    let b = berries(&r);
    r.player.inventory_mut().add(b, 300_000).expect("berries");
    eat(&mut r, &d, 1);
    let full = r.params.energy_store_full_j;
    // While the gut holds food the store is not drawn on: it is at most one tick's draw (the
    // 5.7 J of the tick before the meal) under full, and is refilled from the gut.
    let mut ticks_with_food = 0;
    while r.needs().gut_mg() > 0 && ticks_with_food < 40_000 {
        let store = r.needs().energy_store_j;
        assert!(
            store + 5 >= full && store <= full,
            "tick {ticks_with_food}: {store}"
        );
        assert_eq!(
            r.needs().totals.reserve_energy_j,
            5,
            "only the tick before the meal"
        );
        r.tick_act(&d.tools, &d.recipes);
        ticks_with_food += 1;
    }
    // 55.6 g is 133 kJ at 114 W: 1160 s, 23 300 ticks.
    assert!(
        (22_500..24_000).contains(&ticks_with_food),
        "{ticks_with_food}"
    );
    r.tick_act(&d.tools, &d.recipes);
    r.tick_act(&d.tools, &d.recipes);
    assert!(r.needs().energy_store_j < full, "then the store pays");

    // A half-empty store is refilled from the gut, at the data's rate, and every milligram is
    // accounted for.
    let mut r = rig(36.0, 1.0, 288.15, true);
    let d = data(&r);
    r.player.inventory_mut().add(b, 1_000_000).expect("berries");
    r.player
        .life_mut()
        .expect("life")
        .needs_mut()
        .energy_store_j = full / 2;
    eat(&mut r, &d, 1);
    for _ in 0..1200 {
        r.tick_act(&d.tools, &d.recipes);
    }
    let n = r.needs();
    let t = n.totals;
    assert!(t.absorbed_mg > 0, "the store takes food");
    assert_eq!(t.eaten_mg, t.gut_burnt_mg + t.absorbed_mg + n.gut_mg());
    let e_mg = 2.39; // J per mg of berries
    assert!(
        (t.absorbed_energy_j as f64 - t.absorbed_mg as f64 * e_mg).abs() < 3.0,
        "{} J for {} mg",
        t.absorbed_energy_j,
        t.absorbed_mg
    );
    // The store: what it was, plus the absorbed energy, less what the body drew from it.
    assert_eq!(
        n.energy_store_j + t.reserve_energy_j,
        full / 2 + t.absorbed_energy_j
    );
    // The rate: the data's 5 kW over the factor, 139 W, for the 1200 ticks after the meal.
    let per_tick = 5000.0 / 36.0 * f64::from(DT_S);
    assert!(t.absorbed_energy_j as f64 <= per_tick * 1202.0 + 3.0);
    assert!(
        t.absorbed_energy_j as f64 >= per_tick * 1190.0,
        "{}",
        t.absorbed_energy_j
    );
    assert!(n.energy_store_j > full / 2, "the store rose");
}

#[test]
fn an_empty_store_and_an_empty_gut_starve_the_body() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    let d = data(&r);
    r.player
        .life_mut()
        .expect("life")
        .needs_mut()
        .energy_store_j = 0;
    let (o2_0, hp_0) = (
        r.needs().totals.o2_burnt_umol,
        r.player.life().expect("life").health_hp(),
    );
    for _ in 0..2000 {
        r.tick_act(&d.tools, &d.recipes);
    }
    let life = r.player.life().expect("life");
    // 100 s at the data's rate: 0.014 hp/s.
    let lost = hp_0 - life.health_hp();
    let rate = f64::from(r.data.needs.food.starvation_damage_hp_per_s);
    assert!((lost - rate * 100.0).abs() < 0.05, "lost {lost} hp");
    assert!(life.recent_damage_hp()[Hazard::Hunger.index()] > 0.0);
    // The body burns its own tissue: it keeps using oxygen at the metabolic rate (a starving
    // body still breathes, so a sealed room runs down), and the tissue is counted.
    let t = &life.needs().totals;
    let predicted = r
        .params
        .o2_umol_per_s(r.params.activity_w(cw_game::Activity::Idle))
        * 100.0;
    let used = (t.o2_burnt_umol - o2_0) as f64;
    assert!(
        (used / predicted - 1.0).abs() < 0.06,
        "oxygen burnt while starving {used} umol, the data predicts {predicted}"
    );
    assert!(t.unmet_energy_j > 0 && t.tissue_burnt_mg > 0);
    // With a meal in the gut the damage stops.
    let b = berries(&r);
    r.player.inventory_mut().add(b, 100_000).expect("berries");
    eat(&mut r, &d, 1);
    let hp = r.player.life().expect("life").health_hp();
    for _ in 0..200 {
        r.tick_act(&d.tools, &d.recipes);
    }
    assert!(r.player.life().expect("life").health_hp() >= hp - 1e-9);
}

#[test]
fn eating_moves_exact_mass_and_refuses_what_is_not_food_or_does_not_fit() {
    let mut r = rig(1.0, 1.0, 288.15, true);
    let d = data(&r);
    let b = berries(&r);
    let granite = r.reg.id_of("granite").expect("granite");
    let bite = r.params.bite_mg;
    r.player
        .inventory_mut()
        .add(b, 3_000_000 + 50_000)
        .expect("berries");
    r.player
        .inventory_mut()
        .add(granite, 5000)
        .expect("granite");
    r.player.queue_action(PlayerAction::Eat(granite));
    r.tick_act(&d.tools, &d.recipes);
    assert_eq!(r.player.last_eat(), Some(Err(EatError::NotFood)));
    assert_eq!(r.player.inventory().material_mg(granite), 5000);
    r.player.queue_action(PlayerAction::Eat(b));
    let events = r.tick_act(&d.tools, &d.recipes);
    let _ = events;
    assert_eq!(r.player.last_eat(), Some(Ok(bite)));
    assert_eq!(r.player.inventory().material_mg(b), 3_050_000 - bite);
    assert_eq!(r.needs().gut_mg(), bite);
    // The gut holds 2 kg; the 21st bite does not fit (but what the body has burnt since makes
    // a little room: a bite is then a few milligrams).
    let mut refused = 0;
    for _ in 0..25 {
        r.player.queue_action(PlayerAction::Eat(b));
        r.tick_act(&d.tools, &d.recipes);
        refused += usize::from(r.player.last_eat() == Some(Err(EatError::GutFull)));
    }
    assert!(r.needs().gut_mg() <= r.params.gut_capacity_mg);
    assert!(
        r.needs().gut_mg() > r.params.gut_capacity_mg - 100,
        "the gut is full"
    );
    assert!(refused >= 1 || matches!(r.player.last_eat(), Some(Ok(mg)) if mg < 100));
    let t = r.needs().totals;
    assert_eq!(
        r.player.inventory().material_mg(b) + t.eaten_mg,
        3_050_000,
        "inventory + eaten"
    );
    // A bite is only what the inventory has.
    let mut r = rig(1.0, 1.0, 288.15, true);
    r.player.inventory_mut().add(b, 40_000).expect("berries");
    r.player.queue_action(PlayerAction::Eat(b));
    r.tick_act(&d.tools, &d.recipes);
    assert_eq!(r.player.last_eat(), Some(Ok(40_000)));
    r.player.queue_action(PlayerAction::Eat(b));
    r.tick_act(&d.tools, &d.recipes);
    assert_eq!(r.player.last_eat(), Some(Err(EatError::NoneLeft)));
}

#[test]
fn the_undigestible_residue_returns_to_the_world_as_a_pile_at_the_feet() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    let d = data(&r);
    let b = berries(&r);
    let ash = r.params.residue_material;
    // The body drops its residue at 20 g / 36 = 0.56 g. 0.5 g is owed already; a bite of
    // berries (55.6 g, 0.2 g of residue) crosses the threshold.
    let threshold = r.params.waste_drop_mg;
    assert_eq!(threshold, 556);
    r.player.life_mut().expect("life").needs_mut().residue_mg = 500;
    r.player.inventory_mut().add(b, 1_000_000).expect("berries");
    eat(&mut r, &d, 1);
    for _ in 0..30_000 {
        r.tick_act(&d.tools, &d.recipes);
    }
    let life = r.player.life().expect("life");
    let t = life.needs().totals;
    assert_eq!(life.needs().gut_mg(), 0);
    let piles: Vec<_> = life.stashes().iter().filter(|s| s.waste).collect();
    assert_eq!(piles.len(), 1, "one pile of waste");
    let pile_mg = piles[0].materials.get(&ash).copied().expect("ash");
    // Everything the body owed is in the pile or still in the body, and it was not picked up
    // again although the player stands on it.
    assert_eq!(pile_mg + life.needs().residue_mg, 500 + t.residue_mg);
    assert_eq!(r.player.inventory().material_mg(ash), 0);
    assert!(pile_mg >= threshold, "{pile_mg}");
}

#[test]
fn a_death_puts_the_gut_back_into_the_world_with_nothing_lost() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    let d = data(&r);
    let reg = Arc::clone(&r.reg);
    let b = berries(&r);
    r.player
        .inventory_mut()
        .add(b, 5 * reg.voxel_mass_mg(b) + 1000)
        .expect("berries");
    let total_mg = r.player.inventory().material_mg(b);
    eat(&mut r, &d, 1);
    assert_eq!(r.needs().totals.eaten_mg, 55_556);
    let at = VoxelPos::new(120, 50, 120);
    r.player.life_mut().expect("life").set_health_hp(0.0);
    let events = r.run(2);
    assert!(events.iter().any(|e| matches!(e, PlayerEvent::Died { .. })));
    let life = r.player.life().expect("life");
    assert_eq!(life.needs().gut_mg(), 0, "the new body has an empty gut");
    let burnt = life.needs().totals.gut_burnt_mg;
    let stash: u64 = life
        .stashes()
        .iter()
        .map(|s| s.materials.get(&b).copied().unwrap_or(0))
        .sum();
    let world = count(&r.world, b, at, 12) * reg.voxel_mass_mg(b);
    // The berries not yet burnt are in the world and the stash; the burnt and the absorbed are
    // the body's.
    let absorbed = life.needs().totals.absorbed_mg;
    assert_eq!(world + stash + burnt + absorbed, total_mg);
    // A full store for the new body, counted.
    // (less the joules of the one tick it has lived)
    let full = r.params.energy_store_full_j;
    assert!(
        life.needs().energy_store_j > full - 1000,
        "{}",
        life.needs().energy_store_j
    );
    assert_eq!(
        life.needs().totals.created_energy_j,
        r.params.energy_store_full_j
    );
}

#[test]
fn the_gut_the_store_and_the_residue_are_saved_and_an_old_file_has_a_full_store() {
    let mut r = rig(36.0, 1.0, 288.15, true);
    let d = data(&r);
    let b = berries(&r);
    r.player.inventory_mut().add(b, 400_000).expect("berries");
    eat(&mut r, &d, 4);
    for _ in 0..400 {
        r.tick_act(&d.tools, &d.recipes);
    }
    r.player.life_mut().expect("life").needs_mut().residue_mg = 777;
    let save = r.player.to_save(0.0, 0.0, &r.reg);
    let dir = std::env::temp_dir().join(format!("cw_food_save_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    save.write(&dir).expect("write");
    let back = PlayerSave::read(&dir).expect("read").expect("file");
    assert_eq!(back, save);
    let mut p2 = Player::new(&r.data, DVec3::ZERO, Mode::Survival);
    p2.enable_life(Arc::clone(&r.params), DVec3::ZERO);
    p2.restore_life(&back, &r.reg).expect("restore");
    let (a, c) = (r.needs(), p2.life().expect("life").needs());
    assert_eq!(a.gut, c.gut);
    assert_eq!(a.energy_store_j, c.energy_store_j);
    assert_eq!(c.residue_mg, 777);
    assert_eq!(a.totals, c.totals);
    // A version 3 life (no gut, no store, no residue) restores with an empty gut, a full store.
    let text = std::fs::read_to_string(cw_game::PlayerSave::path(&dir)).expect("text");
    let strip = |text: &str| {
        let a = text.find("gut:").expect("gut");
        let e = text[a..].find("residue_mg:").expect("residue");
        let end = text[a + e..].find('\n').expect("line") + a + e + 1;
        format!("{}{}", &text[..a], &text[end..])
    };
    let old = strip(&text).replace("version: 5", "version: 3");
    let old = PlayerSave::parse(&old, std::path::Path::new("v3.ron")).expect("a version 3 file");
    let mut p3 = Player::new(&r.data, DVec3::ZERO, Mode::Survival);
    p3.enable_life(Arc::clone(&r.params), DVec3::ZERO);
    p3.restore_life(&old, &r.reg).expect("restore");
    let n3 = p3.life().expect("life").needs();
    assert_eq!(n3.gut_mg(), 0);
    assert_eq!(n3.energy_store_j, r.params.energy_store_full_j);
    // A gut that names a material the data no longer has is an error, not lost mass.
    let mut bad = back.clone();
    bad.life.as_mut().expect("life").needs.gut[0].0 = "no_such_food".to_string();
    let mut p4 = Player::new(&r.data, DVec3::ZERO, Mode::Survival);
    p4.enable_life(Arc::clone(&r.params), DVec3::ZERO);
    assert!(p4.restore_life(&bad, &r.reg).is_err());
    std::fs::remove_dir_all(&dir).ok();
}
