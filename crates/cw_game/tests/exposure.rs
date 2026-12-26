//! Shelter, weather, the warmth of fires and roasting (R11 stage 3).
#![allow(clippy::expect_used)]

use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, IVec3};
use cw_core::ids::MaterialId;
use cw_data::{GasRegistry, MaterialRegistry, PlayerData, RecipesData, ToolsData};
use cw_game::{
    ActionEnv, HeatSource, LiveEnv, Mode, Needs, NeedsParams, Player, PlayerAction, PlayerEvent,
    PlayerInput, PlayerSave, Weather,
};
use cw_physics::{MaterialClasses, VoxelWater};
use cw_sim::{AIR_SLOTS, AirOutcome, AirPort, AirView};
use cw_voxel::{BURNING_STATE_BIT, UnloadedPolicy, Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

const DT_S: f32 = 0.05;
const TICKS_PER_MIN: u32 = 1200;
/// First row above the ground.
const GROUND: i32 = 10;
/// The voxel the player stands on, in the middle of the world.
const FEET: IVec3 = IVec3::new(128, GROUND, 128);
const STORM: Weather = Weather {
    wind_m_s: 8.0,
    rain_mm_h: 10.0,
};

struct Rig {
    world: VoxelWorld,
    reg: Arc<MaterialRegistry>,
    classes: MaterialClasses,
    data: PlayerData,
    air: AirView,
    params: Arc<NeedsParams>,
    player: Player,
    weather: Weather,
    fires: Vec<HeatSource>,
}

/// A player on open rocky ground in air of `air_k`.
fn rig(air_k: f32) -> Rig {
    let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = cw_data::ReactionRegistry::load_bundled(&reg, &gases).expect("reactions");
    let data = PlayerData::load_bundled().expect("player data");
    let params = NeedsParams::new(&data, &gases, &reg, &reactions, 1.0).expect("params");
    let params = Arc::new(params);
    let normal = gases
        .mole_fractions(reg.get(reg.id_of("air").expect("air")).expect("air"))
        .expect("composition");
    let mut umol = [0; AIR_SLOTS];
    for (slot, share) in umol.iter_mut().zip(normal) {
        *slot = (share * 101_325.0 * 0.512 / (8.314 * f64::from(air_k)) * 1e6) as u32;
    }
    let air = AirView {
        tick: 0,
        cell: [0; 3],
        gas_voxels: 512,
        umol,
        energy_mj: 0,
        temperature_k: air_k,
    };
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(256, 128, 256),
    ));
    let rock = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let (lo, hi) = (VoxelPos::new(0, 0, 0), VoxelPos::new(256, GROUND, 256));
    world.fill_box(lo, hi, rock);
    let feet_m = (FEET.as_dvec3() + DVec3::new(0.5, 0.0, 0.5)) * 0.1;
    let mut player = Player::new(&data, feet_m, Mode::Survival);
    player.enable_life(Arc::clone(&params), feet_m);
    Rig {
        classes: MaterialClasses::from_registry(&reg),
        world,
        reg,
        data,
        air,
        params,
        player,
        weather: Weather::default(),
        fires: Vec::new(),
    }
}

impl Rig {
    fn id(&self, name: &str) -> MaterialId {
        self.reg.id_of(name).expect("material")
    }

    /// Fills the box `lo..hi`, relative to the feet, with a material.
    fn fill(&mut self, name: &str, lo: [i32; 3], hi: [i32; 3]) {
        let v = Voxel::from_material(self.id(name));
        let at = |p: [i32; 3]| VoxelPos(FEET + IVec3::from_array(p));
        self.world.fill_box(at(lo), at(hi), v);
    }

    /// A roof on four posts, 5 m square, 2.3 m over the ground.
    fn roof(&mut self, name: &str) {
        self.fill(name, [-25, 23, -25], [26, 25, 26]);
    }

    /// Four walls around the player with a door of 0.8 m.
    fn walls(&mut self, name: &str) {
        self.fill(name, [-25, 0, -25], [26, 23, 26]);
        self.fill("air", [-23, 0, -23], [24, 23, 24]);
        self.fill("air", [23, 0, -4], [26, 20, 4]);
    }

    /// Burning voxels (a layer of 5 x 5) `dx` voxels away.
    fn campfire(&mut self, dx: i32) {
        let v = Voxel::from_material(self.id("charcoal"));
        let v = v.with_state(v.state() | BURNING_STATE_BIT);
        let lo = FEET + IVec3::new(dx, 0, -2);
        let (lo, hi) = (VoxelPos(lo), VoxelPos(lo + IVec3::new(5, 1, 5)));
        self.world.fill_box(lo, hi, v);
    }

    fn run(&mut self, ticks: u32) {
        let input = PlayerInput::default();
        let air = AirPort::new();
        air.attach();
        for _ in 0..ticks {
            // Open country: the air stays as it is and grants whatever the body asks for.
            air.publish_view(Some(self.air));
            if let Some(req) = air.take_request() {
                air.publish_outcome(AirOutcome {
                    applied: true,
                    taken_umol: req.take_umol,
                    given_umol: req.give_umol,
                    energy_mj: req.energy_mj,
                    ..AirOutcome::default()
                });
            }
            let water = VoxelWater::new(&self.world, &self.classes);
            self.player
                .tick(&input, &self.world, &self.classes, &water, &[], DT_S);
            let env = LiveEnv {
                registry: &self.reg,
                classes: &self.classes,
                unloaded: UnloadedPolicy::Hit,
                air: &air,
                hydro: None,
                moisture: None,
                injury: self.data.injury,
                weather: self.weather,
                heat_sources: &self.fires,
            };
            let _ = self.player.live(&input, &mut self.world, &env, DT_S);
        }
    }

    fn life(&self) -> &cw_game::Life {
        self.player.life().expect("life")
    }

    fn needs(&self) -> &Needs {
        self.life().needs()
    }

    fn chill(&mut self, core_k: f64, wet_mg: u64) {
        let needs = self.player.life_mut().expect("life").needs_mut();
        needs.core_k = core_k;
        needs.wet_mg = wet_mg;
        needs.totals.wetted_mg = needs.totals.dried_mg + wet_mg;
    }

    fn act(&mut self, action: PlayerAction) -> Vec<PlayerEvent> {
        let tools = ToolsData::load_bundled(&self.reg).expect("tools");
        let recipes = RecipesData::load_bundled(&self.reg, &tools).expect("recipes");
        let env = ActionEnv {
            registry: &self.reg,
            tools: &tools,
            recipes: &recipes,
        };
        self.player.queue_action(action);
        self.player.act(&env, DT_S);
        self.player.take_events()
    }

    /// Mass in the inventory and the gut, mg.
    fn held_mg(&self, name: &str) -> u64 {
        self.player.inventory().material_mg(self.id(name))
    }

    fn assert_water_books(&self) {
        let n = self.needs();
        assert_eq!(n.totals.wetted_mg, n.totals.dried_mg + n.wet_mg);
    }
}

fn shelter_of(r: &mut Rig) -> f32 {
    r.run(1);
    r.life().shelter()
}

#[test]
fn a_roof_is_cover_walls_alone_are_not_and_a_cave_counts_like_a_hut() {
    assert_eq!(shelter_of(&mut rig(288.0)), 0.0, "open country");
    let mut r = rig(288.0);
    r.roof("oak_wood");
    let roof = shelter_of(&mut r);
    assert!(r.life().is_under_cover(), "a roof on posts: {roof}");
    let mut r = rig(288.0);
    r.walls("oak_wood");
    let walls = shelter_of(&mut r);
    assert!(
        walls > 0.2 && !r.life().is_under_cover(),
        "walls without a roof: {walls}"
    );
    let mut hut = rig(288.0);
    hut.walls("oak_wood");
    hut.roof("oak_wood");
    let hut = shelter_of(&mut hut);
    assert!(hut > roof && hut > 0.9 && hut < 1.0, "a hut: {hut}");
    // The same room in rock.
    let mut cave = rig(288.0);
    cave.fill("granite", [-60, 0, -60], [61, 60, 61]);
    cave.fill("air", [-23, 0, -23], [24, 23, 24]);
    cave.fill("air", [23, 0, -4], [61, 20, 4]);
    assert_eq!(shelter_of(&mut cave), hut, "a cave of the same shape");
    // Leaves are no roof.
    let mut tree = rig(288.0);
    tree.roof("conifer_needles");
    assert_eq!(shelter_of(&mut tree), 0.0, "leaves");
}

#[test]
fn cover_keeps_the_rain_off_and_the_wind_out() {
    let run = |hut: bool, weather: Weather| {
        let mut r = rig(278.15);
        if hut {
            r.walls("oak_wood");
            r.roof("oak_wood");
        }
        r.weather = weather;
        r.run(20 * TICKS_PER_MIN);
        r.assert_water_books();
        r
    };
    let calm = run(false, Weather::default());
    let storm = run(false, STORM);
    let hut = run(true, STORM);
    let dry_wind = Weather {
        rain_mm_h: 0.0,
        ..STORM
    };
    let wind = run(false, dry_wind);
    assert!(storm.needs().wetness(&storm.params) > 0.5);
    assert_eq!(hut.needs().totals.wetted_mg, 0, "no rain under a roof");
    let core = |r: &Rig| r.needs().core_k;
    // Rain chills more than the wind that brings it; the hut takes most of both away.
    assert!(core(&storm) < core(&wind) - 0.1);
    assert!(core(&wind) < core(&calm) - 0.05);
    let (lost_out, lost_in) = (core(&calm) - core(&storm), core(&calm) - core(&hut));
    assert!(
        lost_in < 0.1 * lost_out,
        "outside {lost_out} K, in the hut {lost_in} K below the calm"
    );
}

#[test]
fn a_campfire_warms_a_chilled_player_to_37_degrees_and_dries_the_clothes() {
    let run = |fire: bool, minutes: u32| {
        let mut r = rig(278.15);
        if fire {
            r.campfire(10);
        }
        let soaked = r.params.soaked_mg;
        r.chill(308.15, soaked);
        r.run(minutes * TICKS_PER_MIN);
        r.assert_water_books();
        r
    };
    let (by_fire, without) = (run(true, 10), run(false, 10));
    assert!(by_fire.life().is_by_a_fire() && !without.life().is_by_a_fire());
    assert!(by_fire.needs().core_k > without.needs().core_k + 0.2);
    assert!(by_fire.needs().wet_mg < without.needs().wet_mg * 9 / 10);
    let warm = run(true, 90);
    let n = warm.needs();
    assert!((n.core_k - 310.15).abs() < 0.3, "core {} K", n.core_k);
    assert!(n.wetness(&warm.params) < 0.05, "{} mg", n.wet_mg);
    assert!(n.totals.fire_heat_j > 0.0);
    // A warm body turns away: the fire does not overheat it.
    assert!(warm.life().health_hp() > 0.0 && n.core_k < 310.5);
}

#[test]
fn a_hot_machine_warms_like_a_fire_fades_with_distance_and_not_through_a_wall() {
    let glow = |dx_m: f64, temperature_k: f64, wall: bool| {
        let mut r = rig(278.15);
        if wall {
            r.fill("granite", [8, 0, -20], [10, 25, 20]);
        }
        let at_m = r.player.body().position_m + DVec3::new(dx_m, 0.8, 0.0);
        r.fires.push(HeatSource {
            at_m,
            temperature_k,
            area_m2: 0.25,
        });
        r.chill(308.15, 0);
        r.run(TICKS_PER_MIN);
        r.needs().totals.fire_heat_j
    };
    let near = glow(1.5, 1100.0, false);
    let far = glow(3.0, 1100.0, false);
    assert!(near > 3.0 * far && far > 0.0, "{near} J, {far} J");
    assert!(glow(3.99, 1100.0, false) < 1e-3 * near, "it fades out");
    assert_eq!(glow(4.5, 1100.0, false), 0.0, "beyond the reach");
    assert_eq!(glow(1.5, 480.0, false), 0.0, "not hot enough");
    assert_eq!(glow(1.5, 1100.0, true), 0.0, "behind a wall");
}

#[test]
fn roasted_food_has_the_mass_that_did_not_steam_off_more_energy_and_warms() {
    let mut r = rig(288.15);
    let (raw, cooked) = (r.id("berries"), r.id("roasted_berries"));
    r.player.inventory_mut().add(raw, 250_000).expect("berries");
    let e = |r: &Rig, id| r.reg.get(id).expect("m").food_energy_j_kg.expect("food");
    let mut books = (0, 0);
    let mut portions = 0;
    loop {
        let events = r.act(PlayerAction::Roast(raw));
        let [PlayerEvent::Roasted(done)] = events[..] else {
            assert!(events.is_empty(), "{events:?}");
            break;
        };
        assert_eq!((done.raw, done.into), (raw, cooked));
        assert!(done.into_mg < done.raw_mg);
        let gain = f64::from(e(&r, cooked)) * done.into_mg as f64
            / (f64::from(e(&r, raw)) * done.raw_mg as f64);
        assert!(gain > 1.0, "a portion feeds more roasted: {gain}");
        books = (books.0 + done.raw_mg, books.1 + done.into_mg);
        portions += 1;
    }
    let t = r.needs().totals;
    assert_eq!(portions, 2, "a full portion and the rest");
    assert_eq!((r.held_mg("berries"), books.0), (0, 250_000));
    assert_eq!(r.held_mg("roasted_berries"), books.1);
    assert_eq!(t.roasted_raw_mg, books.1 + t.roasted_steam_mg);
    // Granite does not roast, and there is nothing raw left.
    let granite = r.id("granite");
    r.player.inventory_mut().add(granite, 9_000).expect("rock");
    assert!(r.act(PlayerAction::Roast(granite)).is_empty());
    assert_eq!(r.held_mg("granite"), 9_000);

    // Eaten, it warms: the raw berries do not.
    let before_k = r.needs().core_k;
    let _ = r.act(PlayerAction::Eat(cooked));
    let warmed_k = r.needs().core_k - before_k;
    let expected_k = r.needs().totals.meal_heat_j / r.params.heat_capacity_j_k;
    assert!(warmed_k > 0.0 && (warmed_k - expected_k).abs() < 1e-9);
    assert_eq!(
        r.held_mg("roasted_berries") + r.needs().gut_mg(),
        books.1,
        "nothing lost on the way to the gut"
    );
}

#[test]
fn wetness_is_saved_and_a_new_life_starts_dry() {
    let mut r = rig(288.15);
    r.weather = STORM;
    r.run(TICKS_PER_MIN);
    assert!(r.needs().wet_mg > 0);
    let save = r.player.to_save(0.0, 0.0, &r.reg);
    let mut other = Player::new(&r.data, DVec3::ZERO, Mode::Survival);
    other.enable_life(Arc::clone(&r.params), DVec3::ZERO);
    other.restore_life(&save, &r.reg).expect("restore");
    let back = other.life().expect("life").needs();
    assert_eq!(back.wet_mg, r.needs().wet_mg);
    assert_eq!(back.totals, r.needs().totals);

    // A file of version 4 knows nothing of all this.
    let dir = std::env::temp_dir().join(format!("cw_exposure_save_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    save.write(&dir).expect("write");
    let text = std::fs::read_to_string(PlayerSave::path(&dir)).expect("text");
    std::fs::remove_dir_all(&dir).ok();
    let new = [
        "wet_mg",
        "wetted_mg",
        "dried_mg",
        "fire_heat_j",
        "meal_heat_j",
        "roasted_raw_mg",
        "roasted_steam_mg",
    ];
    let old: Vec<&str> = (text.lines())
        .filter(|l| !new.iter().any(|n| l.trim().starts_with(&format!("{n}:"))))
        .collect();
    assert_eq!(text.lines().count() - old.len(), new.len());
    let old = old.join("\n").replace("version: 5", "version: 4");
    let old = PlayerSave::parse(&old, std::path::Path::new("v4.ron")).expect("version 4");
    other.restore_life(&old, &r.reg).expect("restore");
    assert_eq!(other.life().expect("life").needs().wet_mg, 0);

    // Death by cold.
    r.chill(290.0, 1_000);
    let deaths = r.life().deaths();
    r.run(5 * TICKS_PER_MIN);
    assert!(r.life().deaths() > deaths, "{} hp", r.life().health_hp());
    r.assert_water_books();
}
