//! The player: modes, events, the player file and the input script, on a synthetic world.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::DVec3;
use cw_data::{MaterialRegistry, PlayerData};
use cw_game::{
    Mode, PLAYER_FILE_VERSION, Player, PlayerEvent, PlayerFileError, PlayerInput, PlayerSave,
    PlayerScript, ScriptAction,
};
use cw_physics::{MaterialClasses, NoWater, VoxelWater};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::path::Path;

const DT_S: f32 = 0.05;
const FLOOR_TOP: i32 = 50;

struct Scene {
    world: VoxelWorld,
    classes: MaterialClasses,
    data: PlayerData,
}

fn scene() -> Scene {
    let reg = MaterialRegistry::load_bundled().expect("materials");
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
    // Like the streamed world of the app: ground that is not loaded is unknown, not air.
    world.set_edits_need_loaded(true);
    let rock = Voxel::from_material(reg.id_of("granite").expect("granite"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(256, FLOOR_TOP, 256),
        rock,
    );
    world.fill_box(
        VoxelPos::new(120, FLOOR_TOP, 120),
        VoxelPos::new(140, FLOOR_TOP + 2, 140),
        rock,
    );
    Scene {
        world,
        classes: MaterialClasses::from_registry(&reg),
        data: PlayerData::load_bundled().expect("player data"),
    }
}

fn floor_m() -> f64 {
    f64::from(FLOOR_TOP) * 0.1
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("cw_game_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

const SCRIPT: &str = "
# walk east, turn, jump over the box, sprint north
start 11 6 11
0   forward=1 yaw=90
40  forward=1 yaw=90 jump=1
41  forward=1 yaw=90
80  forward=1 yaw=0 sprint=1
200 forward=1 right=1 yaw=45
400 jump=1
401
600 forward=-1 yaw=270 sprint=1
";

fn run_script(text: &str, ticks: u64) -> (u64, Player) {
    let s = scene();
    let script = PlayerScript::parse(text).expect("script");
    let mut player = Player::new(&s.data, script.start_m().expect("start"), Mode::Survival);
    let mut h = 0u64;
    for t in 0..ticks {
        player.tick(
            &script.input_at(t),
            &s.world,
            &s.classes,
            &VoxelWater::new(&s.world, &s.classes),
            &[],
            DT_S,
        );
        h = cw_core::rng::derive_seed(h, &[player.pose_hash()]);
    }
    (h, player)
}

#[test]
fn the_same_script_gives_the_same_pose_hash() {
    let (a, pa) = run_script(SCRIPT, 1000);
    let (b, pb) = run_script(SCRIPT, 1000);
    assert_eq!(a, b);
    assert_eq!(pa.body(), pb.body());
    let moved = pa.body().position_m.distance(DVec3::new(11.0, 6.0, 11.0));
    assert!(moved > 5.0, "the script moves the player ({moved} m)");
    let (c, _) = run_script(&SCRIPT.replace("sprint=1", "sprint=0"), 1000);
    assert_ne!(a, c, "the hash sees the difference of the inputs");
}

#[test]
fn script_parsing() {
    let s = PlayerScript::parse(SCRIPT).expect("parses");
    assert_eq!(s.start_m(), Some(DVec3::new(11.0, 6.0, 11.0)));
    assert_eq!(s.input_at(0).forward, 1.0);
    assert!(s.input_at(40).jump && !s.input_at(41).jump);
    assert_eq!(s.input_at(399).yaw_rad, 45f32.to_radians());
    assert_eq!(s.input_at(10_000).forward, -1.0);
    assert!(PlayerScript::parse("0 bogus=1").is_err());
    assert!(PlayerScript::parse("5 forward=1\n3 forward=1").is_err());
    assert!(PlayerScript::parse("start 1 2").is_err());
    assert!(PlayerScript::parse("x forward=1").is_err());
}

#[test]
fn keys_follow_the_view_direction() {
    let input = |forward, right, yaw_deg: f32| {
        PlayerInput {
            forward,
            right,
            yaw_rad: yaw_deg.to_radians(),
            ..PlayerInput::default()
        }
        .to_character()
        .wish
    };
    // Yaw 0 looks along +z; 90 degrees looks along +x; right is -x at yaw 0.
    assert!((input(1.0, 0.0, 0.0) - cw_core::glam::Vec2::new(0.0, 1.0)).length() < 1e-6);
    assert!((input(1.0, 0.0, 90.0) - cw_core::glam::Vec2::new(1.0, 0.0)).length() < 1e-6);
    assert!((input(0.0, 1.0, 0.0) - cw_core::glam::Vec2::new(-1.0, 0.0)).length() < 1e-6);
}

#[test]
fn a_hard_landing_is_an_injurious_event() {
    let s = scene();
    for (height_m, injurious) in [(1.0, false), (4.0, true)] {
        let mut p = Player::new(
            &s.data,
            DVec3::new(5.0, floor_m() + height_m, 5.0),
            Mode::Survival,
        );
        for _ in 0..100 {
            p.tick(
                &PlayerInput::default(),
                &s.world,
                &s.classes,
                &NoWater,
                &[],
                DT_S,
            );
        }
        let events = p.take_events();
        assert_eq!(events.len(), 1, "one landing from {height_m} m");
        let PlayerEvent::Landed {
            impact_speed_m_s,
            injurious: got,
        } = events[0]
        else {
            panic!("a landing, got {:?}", events[0]);
        };
        assert_eq!(got, injurious, "{height_m} m: {impact_speed_m_s} m/s");
        assert!(p.take_events().is_empty());
    }
}

#[test]
fn fly_mode_does_not_simulate_and_toggling_drops_from_the_camera() {
    let s = scene();
    let mut p = Player::new(&s.data, DVec3::new(5.0, floor_m() + 30.0, 5.0), Mode::Fly);
    for _ in 0..50 {
        p.tick(
            &PlayerInput::default(),
            &s.world,
            &s.classes,
            &NoWater,
            &[],
            DT_S,
        );
    }
    assert_eq!(
        p.body().position_m.y,
        floor_m() + 30.0,
        "no gravity in fly mode"
    );
    // The camera flew somewhere; the body follows it, and survival drops from there.
    let eye = DVec3::new(7.0, floor_m() + 10.0 + 1.65, 8.0);
    p.follow_camera(eye);
    p.toggle_mode(eye);
    assert_eq!(p.mode(), Mode::Survival);
    for _ in 0..100 {
        p.tick(
            &PlayerInput::default(),
            &s.world,
            &s.classes,
            &NoWater,
            &[],
            DT_S,
        );
    }
    assert!(p.body().grounded);
    assert!((p.body().position_m.x - 7.0).abs() < 1e-9);
    assert!((p.body().position_m.y - floor_m()).abs() < 1e-6);
    // Back to fly mode: the body stays where it is.
    let at = p.body().position_m;
    p.toggle_mode(p.eye_m());
    assert_eq!(p.mode(), Mode::Fly);
    assert_eq!(p.body().position_m, at);
}

#[test]
fn interpolates_the_eye_between_ticks() {
    let s = scene();
    let script = PlayerScript::parse("0 forward=1 yaw=90").expect("script");
    let mut p = Player::new(&s.data, DVec3::new(5.0, floor_m(), 5.0), Mode::Survival);
    for t in 0..20 {
        p.tick(
            &script.input_at(t),
            &s.world,
            &s.classes,
            &NoWater,
            &[],
            DT_S,
        );
    }
    let (a, b) = (p.eye_interpolated_m(0.0), p.eye_interpolated_m(1.0));
    assert!((b.x - a.x - 1.4 * 0.05).abs() < 1e-6, "one tick of walking");
    let mid = p.eye_interpolated_m(0.5);
    assert!((mid - (a + b) * 0.5).length() < 1e-9);
    assert!((b.y - (floor_m() + 1.65)).abs() < 1e-6, "eye at 1.65 m");
}

#[test]
fn frozen_while_the_chunks_are_not_loaded_then_lands() {
    let mut s = scene();
    let at = DVec3::new(12.8, floor_m() + 0.5, 12.8);
    let under = VoxelPos::from_world_m(cw_core::glam::Vec3::new(12.8, 4.9, 12.8)).chunk();
    s.world.remove_chunk(under);
    let mut p = Player::new(&s.data, at, Mode::Survival);
    for _ in 0..100 {
        p.tick(
            &PlayerInput::default(),
            &s.world,
            &s.classes,
            &NoWater,
            &[],
            DT_S,
        );
    }
    assert!(p.report().frozen);
    assert_eq!(p.body().position_m, at);
}

#[test]
fn player_file_round_trip() {
    let s = scene();
    let dir = temp_dir("roundtrip");
    let mut p = Player::new(&s.data, DVec3::new(1.5, 7.25, -3.125), Mode::Fly);
    p.follow_camera(DVec3::new(1.5, 7.25 + 1.65, -3.125));
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let save = p.to_save(33.0, -12.5, &reg);
    assert_eq!(save.version, PLAYER_FILE_VERSION);
    save.write(&dir).expect("write");
    let back = PlayerSave::read(&dir).expect("read").expect("present");
    assert_eq!(back, save);
    let q = Player::from_save(&s.data, &back);
    assert_eq!(q.mode(), Mode::Fly);
    assert_eq!(q.body().position_m, p.body().position_m);
    assert_eq!(q.body().velocity_m_s, p.body().velocity_m_s);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_old_world_has_no_player_file() {
    let dir = temp_dir("old_world");
    assert_eq!(PlayerSave::read(&dir).expect("no error"), None);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_newer_or_broken_file_is_an_error() {
    let origin = Path::new("player.ron");
    let newer = "(version: 99, mode: Fly, position_m: (0.0, 0.0, 0.0), velocity_m_s: (0.0, 0.0, 0.0), yaw_deg: 0.0, pitch_deg: 0.0, inventory: [])";
    assert!(matches!(
        PlayerSave::parse(newer, origin),
        Err(PlayerFileError::Version { found: 99, .. })
    ));
    assert!(matches!(
        PlayerSave::parse("(version: 1", origin),
        Err(PlayerFileError::Parse { .. })
    ));
    let nan = "(version: 1, mode: Survival, position_m: (NaN, 0.0, 0.0), velocity_m_s: (0.0, 0.0, 0.0), yaw_deg: 0.0, pitch_deg: 0.0)";
    assert!(PlayerSave::parse(nan, origin).is_err());
}

/// The player with the physics world of the structural subsystem, in the order of the app: the
/// bodies step (the capsule enters at the pose of the tick before), the hits are applied, the
/// player moves against the bodies.
struct DebrisRig {
    s: Scene,
    reg: MaterialRegistry,
    phys: cw_physics::PhysicsWorld,
    player: Player,
    tick: u64,
}

impl DebrisRig {
    fn new(feet: DVec3) -> DebrisRig {
        let s = scene();
        let player = Player::new(&s.data, feet, Mode::Survival);
        DebrisRig {
            s,
            reg: MaterialRegistry::load_bundled().expect("materials"),
            phys: cw_physics::PhysicsWorld::new(),
            player,
            tick: 0,
        }
    }

    /// A cube of `n` voxels of granite with its minimum corner at voxel `min`.
    fn add_cube(&mut self, min: VoxelPos, n: i32) -> cw_physics::BodyId {
        let rock = Voxel::from_material(self.reg.id_of("granite").expect("granite"));
        let mut voxels = Vec::new();
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    voxels.push((VoxelPos::new(min.0.x + x, min.0.y + y, min.0.z + z), rock));
                }
            }
        }
        self.phys
            .add_body(
                &voxels,
                cw_core::glam::Vec3::ZERO,
                cw_core::glam::Vec3::ZERO,
                &self.reg,
            )
            .expect("body")
    }

    fn tick(&mut self, input: &PlayerInput) {
        let solid = |v: Voxel| {
            self.reg.get(v.material()).is_some_and(|m| {
                matches!(m.phase, cw_data::Phase::Solid | cw_data::Phase::Granular)
            })
        };
        let wanted: Vec<ChunkPos> = self
            .phys
            .body_ids()
            .into_iter()
            .flat_map(|id| self.phys.footprint_chunks(id, 0.15, 0.6))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        self.phys
            .sync_terrain(&self.s.world, &solid, &wanted, self.tick, usize::MAX);
        self.phys.set_player_capsule(self.player.capsule());
        self.phys.step(f64::from(DT_S));
        self.player.apply_hits(&self.phys.take_player_hits());
        let bodies: Vec<cw_physics::BodyObstacle> = self
            .phys
            .states()
            .into_iter()
            .filter_map(|b| {
                Some(cw_physics::BodyObstacle {
                    id: b.id.0,
                    pose: b.pose,
                    mass_kg: b.mass_kg,
                    radius_m: b.radius_m,
                    boxes: self.phys.local_boxes(b.id)?,
                })
            })
            .collect();
        self.player.tick(
            input,
            &self.s.world,
            &self.s.classes,
            &NoWater,
            &bodies,
            DT_S,
        );
        self.tick += 1;
    }
}

/// Drops a cube of `n` voxels (even) from 3 m above the head of a standing player and returns
/// the injuries it caused.
fn injuries_from_a_drop(n: i32) -> Vec<(f32, f32, cw_game::InjuryCause)> {
    let mut rig = DebrisRig::new(DVec3::new(12.8, floor_m(), 12.8));
    for _ in 0..5 {
        rig.tick(&PlayerInput::default());
    }
    rig.player.take_events();
    let bottom = ((floor_m() + 1.8 + 3.0) / 0.1).round() as i32;
    rig.add_cube(VoxelPos::new(128 - n / 2, bottom, 128 - n / 2), n);
    for _ in 0..80 {
        rig.tick(&PlayerInput::default());
    }
    rig.player
        .take_events()
        .into_iter()
        .filter_map(|e| match e {
            PlayerEvent::Injured {
                energy_j,
                damage_fraction,
                cause,
            } => Some((energy_j, damage_fraction, cause)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_pebble_is_not_injurious_and_a_falling_rock_block_is_lethal() {
    // One voxel of granite (2.7 kg) from 3 m is 79 J: under the injury energy of the data.
    assert!(
        injuries_from_a_drop(1).is_empty(),
        "a pebble does not injure"
    );
    // A 0.6 m block (583 kg) from 3 m is 17 kJ.
    let injuries = injuries_from_a_drop(6);
    assert!(!injuries.is_empty(), "a rock block injures");
    let (energy_j, damage, cause) = injuries[0];
    assert!(energy_j > 15_000.0, "{energy_j} J");
    assert!(damage >= 1.0, "lethal: damage {damage} of the health");
    assert!(
        matches!(cause, cw_game::InjuryCause::Impact { body_mass_kg } if body_mass_kg > 500.0),
        "{cause:?}"
    );
}

#[test]
fn nothing_hurts_in_fly_mode() {
    let mut rig = DebrisRig::new(DVec3::new(12.8, floor_m() + 1.0, 12.8));
    assert!(rig.player.capsule().is_some(), "a capsule in survival mode");
    rig.player.toggle_mode(rig.player.eye_m());
    assert_eq!(rig.player.mode(), Mode::Fly);
    assert!(rig.player.capsule().is_none(), "no capsule in fly mode");
    rig.player.apply_hits(&[cw_physics::PlayerHit {
        body: cw_physics::BodyId(0),
        point_m: DVec3::ZERO,
        energy_j: 1e6,
        mass_kg: 100.0,
    }]);
    assert!(rig.player.take_events().is_empty());
}

#[test]
fn the_same_script_with_debris_gives_the_same_hashes() {
    let run = |text: &str| {
        let script = PlayerScript::parse(text).expect("script");
        let mut rig = DebrisRig::new(script.start_m().expect("start"));
        // A block in the way, a block that falls on the path, and a pebble to push.
        rig.add_cube(VoxelPos::new(135, FLOOR_TOP, 118), 6);
        rig.add_cube(VoxelPos::new(122, 75, 119), 4);
        rig.add_cube(VoxelPos::new(118, FLOOR_TOP, 121), 2);
        let mut h = 0u64;
        for t in 0..400 {
            rig.tick(&script.input_at(t));
            h = cw_core::rng::derive_seed(h, &[rig.player.pose_hash(), rig.phys.state_hash()]);
        }
        (h, rig.player.take_events().len())
    };
    let script = "
start 11 5.0 12
0   forward=1 yaw=90
100 forward=1 yaw=0
200 forward=1 right=1 yaw=45 jump=1
201 forward=1 right=1 yaw=45
300 forward=-1 yaw=90
";
    let (a, events_a) = run(script);
    let (b, events_b) = run(script);
    assert_eq!(a, b);
    assert_eq!(events_a, events_b);
    let (c, _) = run(&script.replace("yaw=45", "yaw=60"));
    assert_ne!(a, c, "the hash sees the script");
}

#[test]
fn script_actions_are_one_off_commands_in_file_order() {
    let script = PlayerScript::parse(
        "start 1 2 3\n\
         0 forward=1 yaw=90\n\
         10 craft stone_axe\n\
         10 tool stone_axe   # same tick, file order\n\
         10 forward=0 dig=1\n\
         20 eat berries\n\
         20 select gravel\n\
         30 tool hand\n\
         40 cancel\n",
    )
    .expect("script");
    let at = |t| script.actions_at(t).cloned().collect::<Vec<_>>();
    assert_eq!(
        at(10),
        vec![
            ScriptAction::Craft("stone_axe".into()),
            ScriptAction::Tool(Some("stone_axe".into()))
        ]
    );
    assert_eq!(
        at(20),
        vec![
            ScriptAction::Eat("berries".into()),
            ScriptAction::Select("gravel".into())
        ]
    );
    assert_eq!(at(30), vec![ScriptAction::Tool(None)]);
    assert_eq!(at(40), vec![ScriptAction::CancelCraft]);
    assert!(at(11).is_empty() && at(0).is_empty() && at(41).is_empty());
    // Actions do not replace the held input.
    assert!(script.input_at(10).dig && !script.input_at(9).dig);
    assert_eq!(script.input_at(35).forward, 0.0);
}

#[test]
fn script_actions_reject_bad_lines() {
    for bad in [
        "5 eat",
        "5 craft a b",
        "5 cancel now",
        "5 dance",
        "5 tool",
        "5 forward=1\n3 eat berries",
        "5 eat berries\n3 forward=1",
        "5 look=1,2",
        "5 goto=1",
        "5 build 0 0 0 1 1 1",
        "5 end now",
    ] {
        assert!(PlayerScript::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn script_look_and_goto_are_resolved_against_the_body() {
    let script = PlayerScript::parse(
        "0 look=10,2,20 goto=10,20\n\
         5 goto=0,10 sprint=1\n\
         9 yaw=0\n\
         12 build 1.0 2.05 3 1.5 2.3 3.2 granite\n\
         12 shot a\n\
         12 mark b\n\
         13 end\n",
    )
    .expect("script");
    let feet = DVec3::new(0.0, 0.0, 0.0);
    let eye = feet + DVec3::new(0.0, 1.65, 0.0);
    // Looking at a point 10 m east and 20 m north, 0.35 m above the eye.
    let i = script.input_for(0, feet, eye);
    assert!((i.yaw_rad - (10.0f32).atan2(20.0)).abs() < 1e-5);
    assert!(i.pitch_rad > 0.0 && i.pitch_rad < 0.05);
    // Walking to the same point while looking at it: straight ahead.
    assert!((i.forward - 1.0).abs() < 1e-5 && i.right.abs() < 1e-5);
    // Without `look` the view turns to the point, sprint is kept.
    let i = script.input_for(5, feet, eye);
    assert!((i.yaw_rad - 0.0).abs() < 1e-6 && (i.forward - 1.0).abs() < 1e-5 && i.sprint);
    // The right of the view at yaw 0 (looking along +z) is -x, as in `to_character`.
    let i = script.input_for(9, DVec3::new(-5.0, 0.0, 0.0), eye);
    assert!(i.yaw_rad == 0.0 && i.forward == 0.0);
    let script = PlayerScript::parse("0 look=0,1.65,50 goto=5,0\n").expect("script");
    let i = script.input_for(0, feet, eye);
    assert!(i.forward.abs() < 1e-6 && (i.right + 1.0).abs() < 1e-6);
    // Within the arrival radius it stops.
    let i = script.input_for(0, DVec3::new(4.99, 0.0, 0.0), eye);
    assert_eq!((i.forward, i.right), (0.0, 0.0));
    // Slowing down: 0.15 m short of the point it walks at half speed.
    let i = script.input_for(0, DVec3::new(4.85, 0.0, 0.0), eye);
    assert!((i.right + 0.5).abs() < 1e-5);
    // The actions of a tick keep the order of the file.
    let at: Vec<_> = script.actions_at(12).collect();
    assert!(at.is_empty());
    let script = PlayerScript::parse(
        "12 build 1.0 2.05 3 1.5 2.3 3.2 granite\n12 shot a\n12 mark b\n13 end\n",
    )
    .expect("script");
    let at: Vec<_> = script.actions_at(12).cloned().collect();
    assert_eq!(
        at[0],
        ScriptAction::Build {
            lo: [10, 20, 30],
            hi: [15, 23, 32],
            material: "granite".into()
        }
    );
    assert_eq!(at[1], ScriptAction::Shot("a".into()));
    assert_eq!(at[2], ScriptAction::Mark("b".into()));
    assert_eq!(
        script.actions_at(13).cloned().collect::<Vec<_>>(),
        vec![ScriptAction::End]
    );
}

#[test]
fn a_scripted_build_places_exact_masses_and_stops_when_the_inventory_runs_out() {
    let s = scene();
    let mut world = s.world;
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let granite = reg.id_of("granite").expect("granite");
    let mut player = Player::new(
        &s.data,
        DVec3::new(2.0, f64::from(FLOOR_TOP) / 10.0, 2.0),
        Mode::Survival,
    );
    let each = reg.voxel_mass_mg(granite);
    player
        .inventory_mut()
        .add(granite, each * 5 + each / 2)
        .expect("add");
    // A box of 2 x 2 x 2 above the floor, far from the body: only five cells are paid for.
    let lo = [100, FLOOR_TOP + 1, 100];
    let hi = [102, FLOOR_TOP + 3, 102];
    let (n, event) = player.build_box(
        &mut world,
        &reg,
        cw_voxel::UnloadedPolicy::Air,
        (lo, hi),
        granite,
    );
    assert_eq!(n, 5);
    assert!(event.is_some());
    assert_eq!(player.inventory().material_mg(granite), each / 2);
    let solid = (100..102)
        .flat_map(|x| (FLOOR_TOP + 1..FLOOR_TOP + 3).map(move |y| (x, y)))
        .flat_map(|(x, y)| (100..102).map(move |z| VoxelPos::new(x, y, z)))
        .filter(|&p| world.get(p).material() == granite)
        .count();
    assert_eq!(solid, 5);
    // Cells that are not air are left alone.
    let (n, _) = player.build_box(
        &mut world,
        &reg,
        cw_voxel::UnloadedPolicy::Air,
        (lo, hi),
        granite,
    );
    assert_eq!(n, 0);
}
