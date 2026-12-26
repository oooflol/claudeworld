//! Debris and the player (M6 task A2): the kinematic capsule in the physics world, the controller
//! against bodies, and the energies of hits. The rig runs the two in the order of the app: the
//! physics world steps first (the capsule enters it at the pose resolved the tick before), then
//! the controller moves against the bodies as they are after the step.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DVec3, Quat, Vec2, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase, PlayerData};
use cw_physics::{
    BodyId, BodyObstacle, BodyPose, CharacterInput, CharacterParams, CharacterState, GRAVITY_M_S2,
    LocalBox, MaterialClasses, NoWater, PhysicsWorld, PlayerCapsule, PlayerHit, StepReport,
    step_character,
};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::collections::BTreeSet;
use std::sync::Arc;

const DT_S: f64 = 0.05;
/// Top of the floor in voxels (5.0 m).
const FLOOR_TOP: i32 = 50;

fn floor_m() -> f64 {
    f64::from(FLOOR_TOP) * 0.1
}

struct Rig {
    reg: MaterialRegistry,
    world: VoxelWorld,
    classes: MaterialClasses,
    data: PlayerData,
    params: CharacterParams,
    phys: PhysicsWorld,
    state: CharacterState,
    hits: Vec<PlayerHit>,
    tick: u64,
}

impl Rig {
    fn new(feet: DVec3) -> Rig {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let data = PlayerData::load_bundled().expect("player data");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-512, 0, -512),
            VoxelPos::new(512, 512, 512),
        ));
        let rock = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(
            VoxelPos::new(-200, 0, -200),
            VoxelPos::new(200, FLOOR_TOP, 200),
            rock,
        );
        Rig {
            classes: MaterialClasses::from_registry(&reg),
            params: CharacterParams::from_data(&data),
            data,
            reg,
            world,
            phys: PhysicsWorld::new(),
            state: CharacterState::new(feet),
            hits: Vec::new(),
            tick: 0,
        }
    }

    fn material(&self, name: &str) -> Voxel {
        Voxel::from_material(self.reg.id_of(name).expect("material"))
    }

    /// A box of `n` voxels (x, y, z) of `material` with its minimum corner at `min`.
    fn add_block(&mut self, material: &str, min: VoxelPos, n: [i32; 3], linvel: Vec3) -> BodyId {
        let v = self.material(material);
        let mut voxels = Vec::new();
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    voxels.push((VoxelPos::new(min.0.x + x, min.0.y + y, min.0.z + z), v));
                }
            }
        }
        self.phys
            .add_body(&voxels, linvel, Vec3::ZERO, &self.reg)
            .expect("body")
    }

    fn capsule(&self) -> PlayerCapsule {
        PlayerCapsule {
            feet_m: self.state.position_m,
            radius_m: self.params.half_width_m as f32,
            height_m: self.params.height_m as f32,
            max_speed_m_s: self.data.debris.capsule_max_speed_m_s,
        }
    }

    fn obstacles(&self) -> Vec<BodyObstacle> {
        self.phys
            .states()
            .into_iter()
            .filter_map(|s| {
                Some(BodyObstacle {
                    id: s.id.0,
                    pose: s.pose,
                    mass_kg: s.mass_kg,
                    radius_m: s.radius_m,
                    boxes: self.phys.local_boxes(s.id)?,
                })
            })
            .collect()
    }

    /// Terrain colliders for the bodies' footprints, as the structural subsystem does.
    fn sync_terrain(&mut self) {
        let is_solid = |v: Voxel| {
            self.reg
                .get(v.material())
                .is_some_and(|m| matches!(m.phase, Phase::Solid | Phase::Granular))
        };
        let wanted: Vec<ChunkPos> = self
            .phys
            .body_ids()
            .into_iter()
            .flat_map(|id| self.phys.footprint_chunks(id, 0.15, 0.6))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        self.phys
            .sync_terrain(&self.world, &is_solid, &wanted, self.tick, usize::MAX);
    }

    /// One tick of the app: the physics step (with the capsule published after the previous
    /// tick), then the player's tick against the bodies.
    fn tick(&mut self, input: &CharacterInput) -> StepReport {
        self.sync_terrain();
        self.phys.set_player_capsule(Some(self.capsule()));
        self.phys.step(DT_S);
        self.hits.extend(self.phys.take_player_hits());
        let obstacles = self.obstacles();
        let report = step_character(
            &mut self.state,
            input,
            &self.params,
            &self.world,
            &self.classes,
            &NoWater,
            &obstacles,
            DT_S as f32,
        );
        self.tick += 1;
        report
    }

    fn run(&mut self, input: &CharacterInput, ticks: u32) {
        for _ in 0..ticks {
            self.tick(input);
        }
    }
}

fn walk(dir: Vec2) -> CharacterInput {
    CharacterInput {
        wish: dir,
        ..CharacterInput::default()
    }
}

fn idle() -> CharacterInput {
    CharacterInput::default()
}

fn pose_of(rig: &Rig, id: BodyId) -> BodyPose {
    rig.phys.state(id).expect("body").pose
}

/// Drops a cube of `n` voxels of granite from `h_m` above the head of the standing player and
/// returns its mass and the energy of the impact over `m g h`: the hits of the tick of the first
/// contact and the three after it (a block that rocks on the rounded top of the capsule gives
/// its energy up over a few ticks, each tick its own event).
fn drop_on_the_player(n: i32, h_m: f64) -> (f32, f32) {
    let mut rig = Rig::new(DVec3::new(12.8, floor_m(), 12.8));
    rig.run(&idle(), 5);
    assert!(rig.state.grounded);
    let head = floor_m() + 1.8;
    let bottom = ((head + h_m) / 0.1).round() as i32;
    // Centred over the player (x = z = 12.8 m is the voxel boundary 128).
    let min = 128 - n / 2;
    let id = rig.add_block(
        "granite",
        VoxelPos::new(min, bottom, min),
        [n, n, n],
        Vec3::ZERO,
    );
    let m = rig.phys.state(id).expect("state").mass_kg;
    let mut per_tick = Vec::new();
    for _ in 0..80 {
        rig.hits.clear();
        rig.tick(&idle());
        per_tick.push(rig.hits.iter().map(|h| h.energy_j).sum::<f32>());
    }
    let first = per_tick.iter().position(|&e| e > 1.0).expect("a hit");
    let impact: f32 = per_tick[first..(first + 4).min(per_tick.len())]
        .iter()
        .sum();
    (m, impact / (m * GRAVITY_M_S2 * h_m as f32))
}

/// The energy the capsule absorbs from a falling block is `m g h` of the fall to the head, less
/// what rapier loses. Measured on blocks of 0.4 to 0.8 m dropped from 1 to 8 m (-0.6 % to -3.3 %):
///
/// - The energy is the loss of kinetic plus potential energy of the centre of mass over the
///   substeps with a contact (`PlayerHit`); the impact is the largest hit of a tick.
/// - Restitution is 0.05, so 0.25 % of the energy comes back as a rebound.
/// - Continuous collision detection stops the block at the time of impact inside a substep and
///   leaves it with the velocity of the whole substep: the surplus kinetic energy is netted
///   against the next substep's loss (`capsule_credit_j`). Without that the report is up to
///   `v dt / h` too high (4.4 % at 3 m, 6 % at 5 m); with it what remains is the discretisation
///   of the fall (symplectic Euler loses `m g^2 dt^2 / 2` per substep, 0.1 % of a 3 m fall) and
///   the rebound.
/// - Spin is not counted (centre-of-mass energy only). A block that stays flat on the apex of
///   the capsule has none; a wide one (0.8 m) rocks, spins at 5 rad/s and gives its energy up
///   over several ticks, 6 % off at 2 m, so the cases here are 0.3 to 0.6 m blocks.
/// - Tolerance 5 %, the spec's.
#[test]
fn a_block_dropped_onto_the_player_reports_m_g_h() {
    for (n, h) in [
        (4, 1.0),
        (6, 3.0),
        (6, 5.0),
        (5, 8.0),
        (2, 3.0),
        (4, 4.0),
        (6, 1.5),
    ] {
        let (m, ratio) = drop_on_the_player(n, h);
        assert!(
            (ratio - 1.0).abs() < 0.05,
            "{n}-voxel block of {m:.0} kg from {h} m: reported {ratio:.3} of m g h"
        );
    }
}

#[test]
fn a_pebble_and_a_rock_block_report_very_different_energies() {
    // One voxel of granite (2.7 kg) from 2 m: 53 J, below the injury energy of the data. A 0.6 m
    // block (583 kg) from 3 m: 17 kJ, far above its lethal energy.
    let data = PlayerData::load_bundled().expect("player data");
    let (m_pebble, r_pebble) = drop_on_the_player(1, 2.0);
    let e_pebble = r_pebble * m_pebble * GRAVITY_M_S2 * 2.0;
    assert!(
        e_pebble < data.injury.impact_injury_energy_j,
        "a pebble reports {e_pebble} J"
    );
    let (m_rock, r_rock) = drop_on_the_player(6, 3.0);
    let e_rock = r_rock * m_rock * GRAVITY_M_S2 * 3.0;
    assert!(
        e_rock > data.injury.impact_lethal_energy_j,
        "a rock block reports {e_rock} J"
    );
}

#[test]
fn walking_into_a_resting_body_is_blocked() {
    let mut rig = Rig::new(DVec3::new(12.0, floor_m(), 13.0));
    // A 1 m cube of granite (2700 kg) on the floor, its west face at x = 15 m.
    let id = rig.add_block(
        "granite",
        VoxelPos::new(150, FLOOR_TOP, 125),
        [10, 10, 10],
        Vec3::ZERO,
    );
    rig.run(&idle(), 5);
    let before = pose_of(&rig, id).translation_m;
    rig.run(&walk(Vec2::X), 80);
    let after = pose_of(&rig, id).translation_m;
    let x = rig.state.position_m.x;
    assert!(
        (x - (15.0 - 0.3)).abs() < 1e-3,
        "the player's east face stops at the block: feet at x = {x}"
    );
    assert_eq!(rig.state.velocity_m_s.x, 0.0);
    assert!(
        (after - before).length() < 5e-3,
        "the player does not push a heavy block: moved {}",
        (after - before).length()
    );
    // Walking along the face is free.
    rig.run(&walk(Vec2::Y), 20);
    assert!(rig.state.position_m.z > 13.0 + 1.0, "slides along the face");
    assert!((rig.state.position_m.x - 14.7).abs() < 1e-3);
}

#[test]
fn a_light_body_is_pushed_aside_and_does_not_block() {
    let mut rig = Rig::new(DVec3::new(12.0, floor_m(), 13.0));
    // 2 x 2 x 2 voxels of granite: 22 kg, below the push limit of the data.
    let id = rig.add_block(
        "granite",
        VoxelPos::new(140, FLOOR_TOP, 129),
        [2, 2, 2],
        Vec3::ZERO,
    );
    assert!(rig.phys.state(id).expect("state").mass_kg < rig.data.debris.max_push_mass_kg);
    rig.run(&idle(), 5);
    let before = pose_of(&rig, id).translation_m;
    rig.run(&walk(Vec2::X), 40);
    let after = pose_of(&rig, id).translation_m;
    assert!(
        after.x - before.x > 0.5,
        "the capsule pushes the body ahead: moved {} m",
        after.x - before.x
    );
    assert!(
        rig.state.position_m.x > 12.0 + 1.4 * 1.5,
        "the player walks on at its speed: x = {}",
        rig.state.position_m.x
    );
}

#[test]
fn the_capsule_does_not_hand_a_jump_on_to_a_body_as_a_fling() {
    // The capsule is asked to jump 0.8 m sideways into a 73 kg block in one tick. With the data's
    // cap the block is handed 4 m/s; without it, 16 m/s.
    let speed_after = |max_speed_m_s: f32| {
        let mut rig = Rig::new(DVec3::new(12.6, floor_m(), 13.1));
        let id = rig.add_block(
            "granite",
            VoxelPos::new(130, FLOOR_TOP, 130),
            [3, 3, 3],
            Vec3::ZERO,
        );
        rig.sync_terrain();
        let mut c = rig.capsule();
        c.max_speed_m_s = max_speed_m_s;
        rig.phys.set_player_capsule(Some(c));
        rig.phys.step(DT_S);
        c.feet_m.x = 13.4;
        rig.phys.set_player_capsule(Some(c));
        rig.sync_terrain();
        rig.phys.step(DT_S);
        rig.phys.state(id).expect("state").linvel_m_s.length()
    };
    let capped = speed_after(4.0);
    let free = speed_after(1000.0);
    assert!(capped < 6.0, "capped capsule hands on {capped} m/s");
    assert!(free > 10.0, "an uncapped capsule would hand on {free} m/s");
}

fn slab_rig() -> (Rig, BodyId) {
    // 2 x 0.3 x 2 m of granite (3240 kg) on the floor; the player stands on it.
    let mut rig = Rig::new(DVec3::new(11.0, floor_m() + 0.3, 13.0));
    let id = rig.add_block(
        "granite",
        VoxelPos::new(100, FLOOR_TOP, 120),
        [20, 3, 20],
        Vec3::ZERO,
    );
    rig.run(&idle(), 8);
    (rig, id)
}

#[test]
fn standing_on_a_moving_body_carries_the_player() {
    let (mut rig, id) = slab_rig();
    assert_eq!(
        rig.state.support.map(|s| s.body),
        Some(id.0),
        "stands on the slab"
    );
    assert!((rig.state.position_m.y - (floor_m() + 0.3)).abs() < 1e-3);
    let offset = rig.state.position_m - pose_of(&rig, id).translation_m;
    let start = rig.state.position_m;
    for _ in 0..40 {
        rig.phys
            .set_velocity(id, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO);
        rig.tick(&idle());
    }
    let moved = rig.state.position_m - start;
    let drift = rig.state.position_m - pose_of(&rig, id).translation_m - offset;
    assert!(moved.x > 0.8, "the slab carried the player {} m", moved.x);
    assert!(
        drift.length() < 2e-3,
        "the player stays at the same spot of the slab: drift {drift:?}"
    );
    assert!(rig.state.grounded);
}

#[test]
fn standing_on_a_turning_body_follows_the_rotation() {
    let (mut rig, id) = slab_rig();
    // Move the player off the pivot first, then turn the slab about the vertical.
    rig.run(&walk(Vec2::X), 8);
    rig.run(&idle(), 5);
    let radius = |rig: &Rig| {
        let d = rig.state.position_m - pose_of(rig, id).translation_m;
        (d.x * d.x + d.z * d.z).sqrt()
    };
    let angle = |rig: &Rig| {
        let d = rig.state.position_m - pose_of(rig, id).translation_m;
        d.z.atan2(d.x)
    };
    let (r0, a0) = (radius(&rig), angle(&rig));
    assert!(r0 > 0.3, "off the pivot by {r0}");
    for _ in 0..30 {
        rig.phys
            .set_velocity(id, Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0));
        rig.tick(&idle());
    }
    assert!(
        (angle(&rig) - a0).abs() > 0.3,
        "the player turned with the slab: {} rad",
        angle(&rig) - a0
    );
    assert!(
        (radius(&rig) - r0).abs() < 5e-3,
        "the distance to the pivot is kept: {} vs {r0}",
        radius(&rig)
    );
    assert_eq!(rig.state.support.map(|s| s.body), Some(id.0));
}

#[test]
fn a_heavy_body_low_enough_is_stepped_onto() {
    let mut rig = Rig::new(DVec3::new(12.0, floor_m(), 13.0));
    // 0.8 x 0.2 x 0.8 m of granite (346 kg), below the 0.3 m step.
    let id = rig.add_block(
        "granite",
        VoxelPos::new(135, FLOOR_TOP, 126),
        [8, 2, 8],
        Vec3::ZERO,
    );
    rig.run(&idle(), 5);
    rig.run(&walk(Vec2::X), 30);
    assert!(
        // Within rapier's resting penetration of a few millimetres.
        (rig.state.position_m.y - (floor_m() + 0.2)).abs() < 1e-2,
        "feet on top of the slab: y = {}",
        rig.state.position_m.y
    );
    assert_eq!(rig.state.support.map(|s| s.body), Some(id.0));
}

#[test]
fn a_block_resting_on_the_head_neither_pins_nor_traps() {
    let mut rig = Rig::new(DVec3::new(12.8, floor_m(), 12.8));
    rig.run(&idle(), 5);
    let head = floor_m() + 1.8;
    let bottom = ((head + 1.0) / 0.1).round() as i32;
    rig.add_block(
        "granite",
        VoxelPos::new(125, bottom, 125),
        [6, 6, 6],
        Vec3::ZERO,
    );
    let mut crushed = false;
    for _ in 0..60 {
        crushed |= rig.tick(&idle()).crush.is_some();
    }
    assert!(
        !crushed,
        "the capsule carries the block, the player is not crushed"
    );
    assert!(rig.state.grounded);
    assert!((rig.state.position_m.y - floor_m()).abs() < 1e-3);
    rig.run(&walk(Vec2::X), 20);
    assert!(
        rig.state.position_m.x > 12.8 + 1.0,
        "the player walks out from under the block: x = {}",
        rig.state.position_m.x
    );
}

fn cube_obstacle(id: u32, centre: DVec3, half_m: f32, mass_kg: f32) -> BodyObstacle {
    BodyObstacle {
        id,
        pose: BodyPose {
            translation_m: centre,
            rotation: Quat::IDENTITY,
        },
        mass_kg,
        radius_m: half_m * 1.8,
        boxes: Arc::from(vec![LocalBox {
            center_m: Vec3::ZERO,
            half_extents_m: Vec3::splat(half_m),
            material: MaterialId(1),
        }]),
    }
}

fn step_with(rig: &mut Rig, bodies: &[BodyObstacle]) -> StepReport {
    step_character(
        &mut rig.state,
        &idle(),
        &rig.params,
        &rig.world,
        &rig.classes,
        &NoWater,
        bodies,
        DT_S as f32,
    )
}

#[test]
fn a_body_that_moved_into_the_player_pushes_it_out() {
    let mut rig = Rig::new(DVec3::new(12.0, floor_m(), 13.0));
    // A 1 m block 0.1 m inside the player's east face (the body was stepped into it).
    let at = DVec3::new(12.0 + 0.3 + 0.5 - 0.1, floor_m() + 0.5, 13.0);
    let report = step_with(&mut rig, &[cube_obstacle(7, at, 0.5, 2700.0)]);
    assert!(report.pushed_out && report.crush.is_none());
    let x = rig.state.position_m.x;
    assert!(
        (x - (12.0 - 0.1)).abs() < 1e-3,
        "out along the shortest way, west by the overlap: x = {x}"
    );
    // And it is clear of the block now.
    let again = step_with(&mut rig, &[cube_obstacle(7, at, 0.5, 2700.0)]);
    assert!(!again.pushed_out);
}

#[test]
fn a_player_pinned_in_a_pit_takes_crush_energy() {
    let mut rig = Rig::new(DVec3::new(13.1, floor_m(), 13.1));
    let rock = rig.material("granite");
    rig.world.fill_box(
        VoxelPos::new(120, 50, 120),
        VoxelPos::new(140, 80, 140),
        rock,
    );
    rig.world.fill_box(
        VoxelPos::new(128, 50, 128),
        VoxelPos::new(134, 80, 134),
        Voxel::AIR,
    );
    // A 0.6 m cube of granite (583 kg) in the pit, 0.1 m down into the player's head.
    let at = DVec3::new(13.1, floor_m() + 1.8 - 0.1 + 0.3, 13.1);
    // Fixed to the ground it holds the player as well, but has no weight.
    let fixed = step_with(&mut rig, &[cube_obstacle(3, at, 0.3, f32::INFINITY)]);
    assert!(fixed.crush.is_none() && !fixed.pushed_out);
    let report = step_with(&mut rig, &[cube_obstacle(3, at, 0.3, 583.2)]);
    let crush = report.crush.expect("pinned");
    assert!(!report.pushed_out);
    assert_eq!(crush.body, 3);
    let expected = 583.2 * GRAVITY_M_S2 * 0.1;
    assert!(
        (crush.energy_j - expected).abs() < 0.02 * expected,
        "m g d: {} J vs {expected} J",
        crush.energy_j
    );
    assert!(crush.energy_j > rig.data.injury.impact_injury_energy_j);
    assert_eq!(rig.state.position_m, DVec3::new(13.1, floor_m(), 13.1));
}

fn scripted_run(script: &dyn Fn(u32) -> CharacterInput) -> (u64, u32) {
    let mut rig = Rig::new(DVec3::new(12.0, floor_m(), 13.0));
    // A block to walk into, a slab to ride and a block that falls on the player.
    rig.add_block(
        "granite",
        VoxelPos::new(150, FLOOR_TOP, 125),
        [10, 10, 10],
        Vec3::ZERO,
    );
    let slab = rig.add_block(
        "granite",
        VoxelPos::new(100, FLOOR_TOP, 90),
        [20, 3, 20],
        Vec3::ZERO,
    );
    rig.add_block(
        "granite",
        VoxelPos::new(118, 80, 128),
        [3, 3, 3],
        Vec3::new(0.0, 0.0, 0.5),
    );
    let mut h = 0u64;
    for t in 0..240 {
        if t % 4 == 0 {
            rig.phys
                .set_velocity(slab, Vec3::new(0.5, 0.0, 0.3), Vec3::ZERO);
        }
        rig.tick(&script(t));
        h = cw_core::rng::derive_seed(h, &[rig.state.pose_hash(), rig.phys.state_hash()]);
    }
    let hits: f32 = rig.hits.iter().map(|x| x.energy_j).sum();
    (h, hits.to_bits())
}

#[test]
fn the_same_player_script_gives_the_same_physics_and_pose_hashes() {
    let script = |t: u32| match t {
        0..=30 => walk(Vec2::X),
        31..=60 => CharacterInput {
            wish: Vec2::new(1.0, 1.0),
            jump: t == 40,
            ..CharacterInput::default()
        },
        _ => walk(Vec2::new(-1.0, 0.2)),
    };
    let a = scripted_run(&script);
    let b = scripted_run(&script);
    assert_eq!(a, b);
    let other = |t: u32| if t < 100 { walk(Vec2::X) } else { idle() };
    assert_ne!(a.0, scripted_run(&other).0, "the hash sees the script");
}

/// A synthetic body of `boxes` greedy boxes in a 2 m cluster, tilted, at `centre`.
fn cluster_obstacle(id: u32, centre: DVec3, boxes: usize, tilt: f32) -> BodyObstacle {
    let list: Vec<LocalBox> = (0..boxes)
        .map(|i| LocalBox {
            center_m: Vec3::new(
                (i % 4) as f32 * 0.4 - 0.6,
                ((i / 4) % 3) as f32 * 0.3,
                (i / 12) as f32 * 0.4 - 0.4,
            ),
            half_extents_m: Vec3::new(0.2, 0.15, 0.2),
            material: MaterialId(1),
        })
        .collect();
    BodyObstacle {
        id,
        pose: BodyPose {
            translation_m: centre,
            rotation: Quat::from_rotation_z(tilt) * Quat::from_rotation_y(tilt * 2.0),
        },
        mass_kg: 5000.0,
        radius_m: 1.5,
        boxes: Arc::from(list),
    }
}

/// Cost of the debris in the player's tick and in the physics step. Run in release:
/// `cargo test --release -p cw_physics --test debris -- --ignored --nocapture cost`.
///
/// Napkin bound for the controller: a tick sweeps three axes (the idle ones are skipped), tests
/// the support, the penetration and the build of the obstacles. A box costs 15 axes of about
/// 30 flops (450 flops, about 0.1 us) when it passes the bounding sphere and about 5 ns when it
/// does not; 12 bodies of 24 boxes with a few boxes in reach make about 3 sweeps x 10 boxes x
/// 0.1 us + 288 x 10 ns = 6 us. The physics step adds one kinematic body (a few hundred ns of
/// broad phase and narrow phase against its neighbours) and, for each awake body near the
/// capsule and each of the two substeps, two energy evaluations and a walk over its contact
/// pairs (about 0.3 us): 30 bodies in reach is about 20 us. The budget is 50 us.
#[test]
#[ignore = "timing, run in release"]
fn cost_of_debris_in_the_tick() {
    let mut rig = Rig::new(DVec3::new(20.0, floor_m(), 20.0));
    let bodies: Vec<BodyObstacle> = (0..12)
        .map(|i| {
            cluster_obstacle(
                i,
                DVec3::new(
                    20.0 + 1.5 + (i % 4) as f64 * 1.1,
                    floor_m() + 0.8,
                    20.0 + (i / 4) as f64 * 1.3 - 1.3,
                ),
                24,
                0.1 * i as f32,
            )
        })
        .collect();
    let time = |name: &str, bodies: &[BodyObstacle], input: CharacterInput, from: DVec3| {
        let ticks = 20_000;
        let t0 = std::time::Instant::now();
        let mut st = CharacterState::new(from);
        for t in 0..ticks {
            if t % 40 == 0 {
                st = CharacterState::new(from);
            }
            step_character(
                &mut st,
                &input,
                &rig.params,
                &rig.world,
                &rig.classes,
                &NoWater,
                bodies,
                DT_S as f32,
            );
        }
        println!(
            "controller, {name}: {:.2} us per tick",
            t0.elapsed().as_secs_f64() * 1e6 / f64::from(ticks)
        );
    };
    let start = DVec3::new(20.0, floor_m(), 20.0);
    time("standing, no bodies", &[], idle(), start);
    time(
        "standing, 12 bodies of 24 boxes near",
        &bodies,
        idle(),
        start,
    );
    time("walking into them", &bodies, walk(Vec2::X), start);
    time(
        "falling 3 m through them",
        &bodies,
        idle(),
        start + DVec3::Y * 3.0,
    );
    rig.tick = 0;

    // The physics step with and without the capsule, interleaved (A B A B ...), the same
    // 40 tumbling blocks in both, the capsule in the middle of them.
    let run = |capsule: bool| -> f64 {
        let mut rig = Rig::new(DVec3::new(20.0, floor_m(), 20.0));
        for i in 0..40 {
            rig.add_block(
                "granite",
                VoxelPos::new(180 + (i % 5) * 12, 70 + (i / 5) * 8, 190 + (i % 3) * 8),
                [3, 3, 3],
                Vec3::new(
                    ((i % 7) as f32 - 3.0) * 0.4,
                    0.0,
                    ((i % 5) as f32 - 2.0) * 0.4,
                ),
            );
        }
        for _ in 0..10 {
            rig.sync_terrain();
            rig.phys.step(DT_S);
        }
        let ticks = 60;
        let t0 = std::time::Instant::now();
        for _ in 0..ticks {
            rig.sync_terrain();
            if capsule {
                rig.phys.set_player_capsule(Some(rig.capsule()));
            }
            rig.phys.step(DT_S);
            rig.phys.take_player_hits();
        }
        t0.elapsed().as_secs_f64() * 1e6 / f64::from(ticks)
    };
    let mut diffs = Vec::new();
    let mut base = Vec::new();
    for _ in 0..5 {
        let a = run(false);
        let b = run(true);
        let a2 = run(false);
        let b2 = run(true);
        diffs.push(b - a);
        diffs.push(b2 - a2);
        base.push(a);
        base.push(a2);
    }
    diffs.sort_by(f64::total_cmp);
    base.sort_by(f64::total_cmp);
    println!(
        "physics step with 40 tumbling blocks: {:.1} us per tick without the capsule; the capsule adds a median of {:.1} us (pairs: {diffs:.1?})",
        base[base.len() / 2],
        diffs[diffs.len() / 2]
    );
}
