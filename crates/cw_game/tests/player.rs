//! The player: modes, events, the player file and the input script, on a synthetic world.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::DVec3;
use cw_data::{MaterialRegistry, PlayerData};
use cw_game::{
    Mode, PLAYER_FILE_VERSION, Player, PlayerEvent, PlayerFileError, PlayerInput, PlayerSave,
    PlayerScript,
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
                DT_S,
            );
        }
        let events = p.take_events();
        assert_eq!(events.len(), 1, "one landing from {height_m} m");
        let PlayerEvent::Landed {
            impact_speed_m_s,
            injurious: got,
        } = events[0];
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
        p.tick(&script.input_at(t), &s.world, &s.classes, &NoWater, DT_S);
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
    let save = p.to_save(33.0, -12.5);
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
