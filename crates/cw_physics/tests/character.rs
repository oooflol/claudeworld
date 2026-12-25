//! The character controller against synthetic worlds: steps, falls, jumps, water, unloaded
//! ground, determinism.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DVec3, Vec2};
use cw_data::{MaterialRegistry, PlayerData};
use cw_physics::{
    CharacterInput, CharacterParams, CharacterState, GRAVITY_M_S2, MaterialClasses, NoWater,
    StepReport, VoxelWater, step_character,
};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

const DT_S: f32 = 0.05;
/// Top of the floor in voxels (5.0 m).
const FLOOR_TOP: i32 = 50;
const SIZE: i32 = 256;

struct Scene {
    world: VoxelWorld,
    classes: MaterialClasses,
    params: CharacterParams,
    rock: Voxel,
    water: Voxel,
}

fn scene() -> Scene {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let data = PlayerData::load_bundled().expect("player data");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE, SIZE, SIZE),
    ));
    for z in 0..SIZE / 32 {
        for y in 0..SIZE / 32 {
            for x in 0..SIZE / 32 {
                world.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    // Like the streamed world of the app: ground that is not loaded is unknown, not air.
    world.set_edits_need_loaded(true);
    let rock = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let water = Voxel::from_material(reg.id_of("water").expect("water"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE, FLOOR_TOP, SIZE),
        rock,
    );
    Scene {
        world,
        classes: MaterialClasses::from_registry(&reg),
        params: CharacterParams::from_data(&data),
        rock,
        water,
    }
}

fn floor_m() -> f64 {
    f64::from(FLOOR_TOP) * 0.1
}

fn tick(s: &Scene, st: &mut CharacterState, input: &CharacterInput) -> StepReport {
    step_character(
        st,
        input,
        &s.params,
        &s.world,
        &s.classes,
        &VoxelWater::new(&s.world, &s.classes),
        &[],
        DT_S,
    )
}

fn walk_east() -> CharacterInput {
    CharacterInput {
        wish: Vec2::X,
        ..CharacterInput::default()
    }
}

/// Lets the body settle on the floor.
fn settle(s: &Scene, st: &mut CharacterState) {
    for _ in 0..10 {
        tick(s, st, &CharacterInput::default());
    }
    assert!(st.grounded);
}

/// A step of `h` voxels across the whole floor from x = 10 m.
fn walk_into_step(h: i32) -> (CharacterState, f64) {
    let mut s = scene();
    s.world.fill_box(
        VoxelPos::new(100, FLOOR_TOP, 0),
        VoxelPos::new(SIZE, FLOOR_TOP + h, SIZE),
        s.rock,
    );
    let mut st = CharacterState::new(DVec3::new(9.0, floor_m() + 0.2, 12.8));
    settle(&s, &mut st);
    for _ in 0..60 {
        tick(&s, &mut st, &walk_east());
    }
    let top = floor_m() + f64::from(h) * 0.1;
    (st, top)
}

#[test]
fn climbs_one_and_three_voxel_steps() {
    for h in [1, 2, 3] {
        let (st, top) = walk_into_step(h);
        assert!(
            (st.position_m.y - top).abs() < 1e-6,
            "{h}-voxel step: feet at {} instead of {top}",
            st.position_m.y
        );
        assert!(
            st.position_m.x > 11.0,
            "{h}-voxel step: stopped at {}",
            st.position_m.x
        );
        assert!(st.grounded);
    }
}

/// Walks east off a drop of `h` voxels (the floor is `h` voxels lower from x = 10 m); returns
/// the state and the landings reported on the way.
fn walk_off_drop(h: i32) -> (CharacterState, Vec<f32>, bool) {
    let mut s = scene();
    s.world.fill_box(
        VoxelPos::new(0, FLOOR_TOP, 0),
        VoxelPos::new(100, FLOOR_TOP + h, SIZE),
        s.rock,
    );
    let mut st = CharacterState::new(DVec3::new(9.0, floor_m() + f64::from(h) * 0.1 + 0.2, 12.8));
    settle(&s, &mut st);
    let mut landings = Vec::new();
    let mut stepped_down = false;
    for _ in 0..60 {
        let r = tick(&s, &mut st, &walk_east());
        landings.extend(r.impact_speed_m_s);
        stepped_down |= r.stepped_down;
    }
    (st, landings, stepped_down)
}

#[test]
fn walking_down_a_drop_of_up_to_a_step_keeps_the_feet_on_the_ground() {
    for h in [1, 2, 3] {
        let (st, landings, stepped_down) = walk_off_drop(h);
        assert!(
            (st.position_m.y - floor_m()).abs() < 1e-6,
            "{h}-voxel drop: feet at {}",
            st.position_m.y
        );
        assert!(st.position_m.x > 11.0 && st.grounded);
        assert!(stepped_down, "{h}-voxel drop: no step-down");
        assert!(landings.is_empty(), "{h}-voxel drop: landings {landings:?}");
    }
}

#[test]
fn a_drop_higher_than_a_step_is_a_fall_with_a_landing() {
    let (st, landings, _) = walk_off_drop(5);
    assert!((st.position_m.y - floor_m()).abs() < 1e-6 && st.grounded);
    // A free fall of 0.5 m lands at sqrt(2 g h) = 3.13 m/s.
    let v = (2.0 * f64::from(GRAVITY_M_S2) * 0.5).sqrt() as f32;
    assert_eq!(landings.len(), 1, "{landings:?}");
    assert!(
        (landings[0] - v).abs() < 0.05,
        "landed at {} m/s, expected {v}",
        landings[0]
    );
}

#[test]
fn a_four_voxel_step_blocks() {
    let (st, _) = walk_into_step(4);
    assert!((st.position_m.y - floor_m()).abs() < 1e-6);
    // The box stops against the face at x = 10.0 m with its half width in front.
    assert!(
        (st.position_m.x - (10.0 - 0.3)).abs() < 1e-4,
        "stopped at {}",
        st.position_m.x
    );
}

#[test]
fn walking_speed_is_the_data_speed() {
    let s = scene();
    let mut st = CharacterState::new(DVec3::new(2.0, floor_m(), 12.8));
    settle(&s, &mut st);
    for _ in 0..10 {
        tick(&s, &mut st, &walk_east());
    }
    let x0 = st.position_m.x;
    for _ in 0..40 {
        tick(&s, &mut st, &walk_east());
    }
    let speed = (st.position_m.x - x0) / 2.0;
    assert!(
        (speed - f64::from(s.params.walk_speed_m_s)).abs() < 1e-4,
        "{speed}"
    );
    let sprint = CharacterInput {
        sprint: true,
        ..walk_east()
    };
    for _ in 0..10 {
        tick(&s, &mut st, &sprint);
    }
    let x0 = st.position_m.x;
    for _ in 0..40 {
        tick(&s, &mut st, &sprint);
    }
    let speed = (st.position_m.x - x0) / 2.0;
    assert!(
        (speed - f64::from(s.params.sprint_speed_m_s)).abs() < 1e-4,
        "{speed}"
    );
}

#[test]
fn a_walk_starts_and_stops_within_a_few_ticks_but_not_in_one() {
    let s = scene();
    let mut st = CharacterState::new(DVec3::new(2.0, floor_m(), 12.8));
    settle(&s, &mut st);
    let walk = s.params.walk_speed_m_s;
    let mut speeds = Vec::new();
    for input in [walk_east(), CharacterInput::default()] {
        for _ in 0..5 {
            tick(&s, &mut st, &input);
            speeds.push(st.velocity_m_s.x);
        }
    }
    let (up, down) = speeds.split_at(5);
    assert!(up[0] > 0.0 && up[0] < walk, "{up:?}");
    assert!(up.is_sorted() && up[4] == walk, "{up:?}");
    assert!(
        down[0] > 0.0 && down[0] < walk && down[4] == 0.0,
        "{down:?}"
    );
}

#[test]
fn a_corner_that_catches_the_edge_of_the_body_is_slid_past() {
    // A pillar that overlaps the 0.6 m wide body walking east at z = 12.8 by `overlap` voxels.
    let pass = |overlap: i32| {
        let mut s = scene();
        s.world.fill_box(
            VoxelPos::new(100, FLOOR_TOP, 131 - overlap),
            VoxelPos::new(110, FLOOR_TOP + 20, 150),
            s.rock,
        );
        let mut st = CharacterState::new(DVec3::new(9.0, floor_m(), 12.8));
        settle(&s, &mut st);
        for _ in 0..60 {
            tick(&s, &mut st, &walk_east());
        }
        st.position_m
    };
    let past = pass(1);
    assert!(past.x > 12.5, "{past}");
    assert!((past.z - 12.7).abs() < 0.01, "just out of the way: {past}");
    let stopped = pass(3);
    assert!((stopped.x - 9.7).abs() < 1e-3, "{stopped}");
    assert!((stopped.z - 12.8).abs() < 1e-9, "{stopped}");
}

#[test]
fn diagonal_stairs_do_not_snag() {
    // A flight of 10 to 30 cm steps whose edges run diagonally, as a smooth slope has them.
    for rise in 1..=3 {
        let mut s = scene();
        for x in 60..200 {
            for z in 60..200 {
                let step = ((x + z - 160) / 8).clamp(0, 12);
                s.world.fill_box(
                    VoxelPos::new(x, FLOOR_TOP, z),
                    VoxelPos::new(x + 1, FLOOR_TOP + rise * step, z + 1),
                    s.rock,
                );
            }
        }
        let mut st = CharacterState::new(DVec3::new(7.0, floor_m(), 7.0));
        settle(&s, &mut st);
        let up = CharacterInput {
            wish: Vec2::ONE,
            ..CharacterInput::default()
        };
        let mut ticks = 0;
        let mut slow = 0;
        while st.position_m.y < floor_m() + f64::from(12 * rise) * 0.1 - 1e-6 {
            tick(&s, &mut st, &up);
            ticks += 1;
            let v = Vec2::new(st.velocity_m_s.x, st.velocity_m_s.z).length();
            slow += i32::from(ticks > 5 && v < 0.99 * s.params.walk_speed_m_s);
            assert!(ticks < 400, "stuck at {}", st.position_m);
        }
        assert_eq!(slow, 0, "ticks below the walking speed, rise {rise}");
    }
}

#[test]
fn fall_height_gives_the_impact_speed() {
    for height_m in [0.5, 1.0, 3.0, 10.0, 18.0] {
        let s = scene();
        let mut st = CharacterState::new(DVec3::new(12.8, floor_m() + height_m, 12.8));
        let mut impact = None;
        for _ in 0..400 {
            let r = tick(&s, &mut st, &CharacterInput::default());
            if r.impact_speed_m_s.is_some() {
                impact = r.impact_speed_m_s;
                break;
            }
        }
        let expected = (2.0 * f64::from(GRAVITY_M_S2) * height_m).sqrt();
        let got = f64::from(impact.expect("lands"));
        assert!(
            (got - expected).abs() / expected < 0.01,
            "fall of {height_m} m: impact {got} m/s, expected {expected}"
        );
        assert!(st.grounded);
        assert!((st.position_m.y - floor_m()).abs() < 1e-6);
    }
}

#[test]
fn three_metre_fall_is_the_injury_threshold() {
    let data = PlayerData::load_bundled().expect("player data");
    let v = (2.0 * 9.81_f64 * 3.0).sqrt();
    assert!((v - f64::from(data.injury.fall_injury_speed_m_s)).abs() < 0.1);
}

#[test]
fn jump_apex_matches_the_data() {
    let s = scene();
    let data = PlayerData::load_bundled().expect("player data");
    let mut st = CharacterState::new(DVec3::new(12.8, floor_m(), 12.8));
    settle(&s, &mut st);
    let jump = CharacterInput {
        jump: true,
        ..CharacterInput::default()
    };
    tick(&s, &mut st, &jump);
    let mut apex = 0.0f64;
    for _ in 0..30 {
        tick(&s, &mut st, &CharacterInput::default());
        apex = apex.max(st.position_m.y - floor_m());
    }
    let want = f64::from(data.movement.jump_height_m);
    println!("jump apex {apex} m, data {want} m");
    assert!(
        (apex - want).abs() / want < 0.02,
        "apex {apex} m, data {want} m"
    );
    assert!(st.grounded, "back on the ground");
}

#[test]
fn floats_in_deep_water_and_swims_down_and_up() {
    let mut s = scene();
    // 10 m of water over the floor: the surface is at 15 m.
    s.world.fill_box(
        VoxelPos::new(0, FLOOR_TOP, 0),
        VoxelPos::new(SIZE, FLOOR_TOP + 100, SIZE),
        s.water,
    );
    let surface = floor_m() + 10.0;
    let mut st = CharacterState::new(DVec3::new(12.8, surface - 3.0, 12.8));
    let mut report = StepReport::default();
    for _ in 0..400 {
        report = tick(&s, &mut st, &CharacterInput::default());
    }
    // At rest 0.9 of the body is under water (density 900 kg/m3 against 1000).
    let expected_feet = surface - 0.9 * s.params.height_m;
    assert!(
        (st.position_m.y - expected_feet).abs() < 0.1,
        "floats with the feet at {} m, expected {expected_feet}",
        st.position_m.y
    );
    assert!(st.velocity_m_s.length() < 0.05);
    assert!(!st.grounded && report.swimming && !report.eye_submerged);
    assert!(
        st.position_m.y > floor_m() + 5.0,
        "did not sink to the bottom"
    );

    // Down: swims to the bottom at the data speed; up: comes back to the surface.
    let down = CharacterInput {
        swim_down: true,
        ..CharacterInput::default()
    };
    let y0 = st.position_m.y;
    for _ in 0..40 {
        tick(&s, &mut st, &down);
    }
    let sink = y0 - st.position_m.y;
    assert!(sink > 0.8 && sink < 1.1, "sank {sink} m in 2 s");
    for _ in 0..600 {
        tick(&s, &mut st, &down);
    }
    assert!(st.grounded, "stands on the bottom");
    let up = CharacterInput {
        jump: true,
        ..CharacterInput::default()
    };
    for _ in 0..400 {
        tick(&s, &mut st, &up);
    }
    assert!(
        st.position_m.y > surface - 1.0,
        "swam up to {} m",
        st.position_m.y
    );
}

#[test]
fn climbs_out_of_the_water_onto_a_bank() {
    let mut s = scene();
    // A pool 2 m deep from x = 8 m on, a bank at the surface of the pool to the west.
    s.world.fill_box(
        VoxelPos::new(80, FLOOR_TOP - 20, 0),
        VoxelPos::new(SIZE, FLOOR_TOP, SIZE),
        s.water,
    );
    let mut st = CharacterState::new(DVec3::new(12.0, floor_m() - 1.0, 12.8));
    let west = CharacterInput {
        wish: -Vec2::X,
        jump: true,
        ..CharacterInput::default()
    };
    for _ in 0..200 {
        tick(&s, &mut st, &west);
    }
    assert!(
        st.position_m.x < 8.0 && (st.position_m.y - floor_m()).abs() < 0.5,
        "out of the pool at {:?}",
        st.position_m
    );
}

#[test]
fn does_not_fall_through_unloaded_ground() {
    let mut s = scene();
    let mut st = CharacterState::new(DVec3::new(12.8, floor_m() + 0.3, 12.8));
    settle(&s, &mut st);
    // The chunk under the feet goes away.
    let under = VoxelPos::from_world_m(cw_core::glam::Vec3::new(12.8, 4.9, 12.8)).chunk();
    s.world.remove_chunk(under).expect("was loaded");
    let before = st;
    for _ in 0..200 {
        let r = tick(&s, &mut st, &CharacterInput::default());
        assert!(r.frozen);
    }
    assert_eq!(st.position_m, before.position_m);
    assert_eq!(st.velocity_m_s, glam_zero());
    // Moving does not help.
    for _ in 0..20 {
        tick(&s, &mut st, &walk_east());
    }
    assert_eq!(st.position_m, before.position_m);
    // When the ground arrives, the body is where it was and stands on it.
    let mut chunk = cw_voxel::Chunk::default();
    for z in 0..32 {
        for y in 0..32 {
            for x in 0..32 {
                let p = under.origin().0 + cw_core::glam::IVec3::new(x, y, z);
                if p.y < FLOOR_TOP {
                    chunk.set(
                        cw_core::glam::UVec3::new(x as u32, y as u32, z as u32),
                        s.rock,
                    );
                }
            }
        }
    }
    assert!(s.world.insert_chunk(under, chunk));
    for _ in 0..20 {
        let r = tick(&s, &mut st, &CharacterInput::default());
        assert!(!r.frozen);
    }
    assert!(st.grounded);
    assert!((st.position_m.y - floor_m()).abs() < 1e-6);
}

fn glam_zero() -> cw_core::glam::Vec3 {
    cw_core::glam::Vec3::ZERO
}

#[test]
fn a_fast_fall_never_enters_unloaded_chunks_below() {
    // Falling towards a missing chunk: the body stops above it (frozen) instead of tunnelling.
    let mut s = scene();
    let under = ChunkPos::new(4, 1, 4);
    s.world.remove_chunk(under);
    let mut st = CharacterState::new(DVec3::new(13.0, 22.0, 13.0));
    for _ in 0..400 {
        tick(&s, &mut st, &CharacterInput::default());
    }
    let top_of_missing = f64::from((under.0.y + 1) * 32) * 0.1;
    assert!(
        st.position_m.y >= top_of_missing - 1e-9,
        "fell into {}",
        st.position_m.y
    );
}

#[test]
fn a_block_placed_on_the_body_lifts_it_out() {
    let mut s = scene();
    let mut st = CharacterState::new(DVec3::new(12.8, floor_m(), 12.8));
    settle(&s, &mut st);
    s.world.fill_box(
        VoxelPos::new(125, FLOOR_TOP + 5, 125),
        VoxelPos::new(131, FLOOR_TOP + 7, 131),
        s.rock,
    );
    let r = tick(&s, &mut st, &CharacterInput::default());
    assert!(r.lifted_out);
    assert!(st.position_m.y >= floor_m() + 0.7 - 1e-9);
}

#[test]
fn reports_the_ground_material() {
    let s = scene();
    let mut st = CharacterState::new(DVec3::new(12.8, floor_m(), 12.8));
    let mut r = StepReport::default();
    for _ in 0..5 {
        r = tick(&s, &mut st, &CharacterInput::default());
    }
    assert_eq!(r.ground_material, Some(s.rock.material()));
}

fn script(i: usize) -> CharacterInput {
    CharacterInput {
        wish: Vec2::new(((i / 7) % 3) as f32 - 1.0, ((i / 11) % 3) as f32 - 1.0),
        sprint: i % 50 < 20,
        jump: i.is_multiple_of(37),
        swim_down: false,
    }
}

fn run_script() -> (u64, CharacterState) {
    let mut s = scene();
    s.world.fill_box(
        VoxelPos::new(120, FLOOR_TOP, 120),
        VoxelPos::new(140, FLOOR_TOP + 2, 140),
        s.rock,
    );
    s.world.fill_box(
        VoxelPos::new(100, FLOOR_TOP, 100),
        VoxelPos::new(110, FLOOR_TOP + 3, 112),
        s.rock,
    );
    let mut st = CharacterState::new(DVec3::new(11.0, floor_m() + 1.0, 11.0));
    let mut h = 0u64;
    for i in 0..1000 {
        tick(&s, &mut st, &script(i));
        h = cw_core::rng::derive_seed(h, &[st.pose_hash()]);
    }
    (h, st)
}

#[test]
fn the_same_script_gives_the_same_hash() {
    let (a, sa) = run_script();
    let (b, sb) = run_script();
    assert_eq!(a, b);
    assert_eq!(sa, sb);
    // The script moves: the final pose is not the start.
    assert!((sa.position_m.x - 11.0).abs() + (sa.position_m.z - 11.0).abs() > 1.0);
}

#[test]
fn no_water_port_means_no_buoyancy() {
    let mut s = scene();
    s.world.fill_box(
        VoxelPos::new(0, FLOOR_TOP, 0),
        VoxelPos::new(SIZE, FLOOR_TOP + 100, SIZE),
        s.water,
    );
    let mut st = CharacterState::new(DVec3::new(12.8, floor_m() + 5.0, 12.8));
    for _ in 0..200 {
        step_character(
            &mut st,
            &CharacterInput::default(),
            &s.params,
            &s.world,
            &s.classes,
            &NoWater,
            &[],
            DT_S,
        );
    }
    assert!(
        st.grounded,
        "without a water port the body falls to the bottom"
    );
}

/// Cost of the controller per tick (run with `--release -- --ignored --nocapture`). Budget:
/// 0.1 ms per tick (M6 spec).
#[test]
#[ignore = "timing, run in release"]
fn controller_cost_per_tick() {
    let mut s = scene();
    s.world.fill_box(
        VoxelPos::new(0, FLOOR_TOP, 0),
        VoxelPos::new(SIZE, FLOOR_TOP + 50, 100),
        s.water,
    );
    // Stairs of 2 voxels every 0.5 m along x for the walking case.
    for i in 0..40 {
        s.world.fill_box(
            VoxelPos::new(100 + 5 * i, FLOOR_TOP, 120),
            VoxelPos::new(SIZE, FLOOR_TOP + 2 * (i % 2 + 1), 140),
            s.rock,
        );
    }
    let run = |name: &str, start: DVec3, input: CharacterInput, ticks: usize| {
        let mut st = CharacterState::new(start);
        let water = VoxelWater::new(&s.world, &s.classes);
        for _ in 0..100 {
            step_character(
                &mut st,
                &input,
                &s.params,
                &s.world,
                &s.classes,
                &water,
                &[],
                DT_S,
            );
        }
        let t0 = std::time::Instant::now();
        for _ in 0..ticks {
            step_character(
                &mut st,
                &input,
                &s.params,
                &s.world,
                &s.classes,
                &water,
                &[],
                DT_S,
            );
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / ticks as f64;
        println!("{name}: {us:.2} us per tick");
    };
    run(
        "standing",
        DVec3::new(20.0, floor_m(), 20.0),
        CharacterInput::default(),
        20_000,
    );
    run(
        "walking",
        DVec3::new(2.0, floor_m(), 12.8),
        CharacterInput {
            wish: Vec2::X,
            sprint: true,
            ..CharacterInput::default()
        },
        200,
    );
    run(
        "walking up a staircase of 2 and 4 voxel risers",
        DVec3::new(9.0, floor_m(), 12.8),
        walk_east(),
        20_000,
    );
    // A fall from 23 m, tick by tick: the slowest ticks are the ones at 20 m/s and more.
    {
        let mut st = CharacterState::new(DVec3::new(20.0, floor_m() + 23.0, 20.0));
        let water = VoxelWater::new(&s.world, &s.classes);
        let (mut worst_us, mut total_us, mut n) = (0.0f64, 0.0f64, 0);
        while !st.grounded && n < 400 {
            let t0 = std::time::Instant::now();
            step_character(
                &mut st,
                &CharacterInput::default(),
                &s.params,
                &s.world,
                &s.classes,
                &water,
                &[],
                DT_S,
            );
            let us = t0.elapsed().as_secs_f64() * 1e6;
            worst_us = worst_us.max(us);
            total_us += us;
            n += 1;
        }
        println!(
            "fall from 23 m: {n} ticks, mean {:.2} us, worst {worst_us:.2} us",
            total_us / f64::from(n)
        );
    }
    run(
        "swimming (5 m of water)",
        DVec3::new(5.0, floor_m() + 2.0, 5.0),
        CharacterInput::default(),
        20_000,
    );
}
