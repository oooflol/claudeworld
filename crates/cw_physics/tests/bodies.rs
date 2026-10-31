//! Integration tests: bodies fall, rest on terrain, sleep and can be re-voxelised.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::VoxelPos;
use cw_core::glam::Vec3;
use cw_data::{MaterialRegistry, Phase};
use cw_physics::{BodyId, PhysicsWorld};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

const DT_S: f64 = 0.05;

fn registry() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

fn world_with_floor(reg: &MaterialRegistry, top_y: i32) -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-512, 0, -512),
        VoxelPos::new(512, 512, 512),
    ));
    let rock = Voxel::from_material(reg.id_of("granite").expect("granite"));
    w.fill_box(
        VoxelPos::new(-200, 0, -200),
        VoxelPos::new(200, top_y, 200),
        rock,
    );
    w
}

fn solid(reg: &MaterialRegistry) -> impl Fn(Voxel) -> bool + '_ {
    move |v| {
        reg.get(v.material())
            .is_some_and(|m| matches!(m.phase, Phase::Solid | Phase::Granular))
    }
}

fn cube(reg: &MaterialRegistry, name: &str, min: VoxelPos, n: i32) -> Vec<(VoxelPos, Voxel)> {
    let v = Voxel::from_material(reg.id_of(name).expect("material"));
    let mut out = Vec::new();
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                out.push((VoxelPos::new(min.0.x + x, min.0.y + y, min.0.z + z), v));
            }
        }
    }
    out
}

fn wanted_chunks(phys: &PhysicsWorld, lookahead_s: f32) -> Vec<cw_core::coords::ChunkPos> {
    phys.body_ids()
        .into_iter()
        .flat_map(|id| phys.footprint_chunks(id, lookahead_s, 1.0))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn run(phys: &mut PhysicsWorld, world: &VoxelWorld, reg: &MaterialRegistry, ticks: u64) -> u64 {
    let pred = solid(reg);
    for t in 0..ticks {
        let wanted = wanted_chunks(phys, 0.05);
        phys.sync_terrain(world, &pred, &wanted, t, usize::MAX);
        phys.step(DT_S);
    }
    phys.state_hash()
}

#[test]
fn mass_is_density_times_volume() {
    let reg = registry();
    let mut phys = PhysicsWorld::new();
    // 1 m^3 of granite (10 x 10 x 10 voxels).
    let id = phys
        .add_body(
            &cube(&reg, "granite", VoxelPos::new(0, 100, 0), 10),
            Vec3::ZERO,
            Vec3::ZERO,
            &reg,
        )
        .expect("body");
    let s = phys.state(id).expect("state");
    let rho = reg
        .get(reg.id_of("granite").expect("g"))
        .expect("m")
        .density_kg_m3;
    assert!((s.mass_kg - rho).abs() < 0.5, "mass {} vs {rho}", s.mass_kg);
    assert_eq!(s.voxel_count, 1000);
}

#[test]
fn cube_falls_rests_on_the_floor_and_sleeps() {
    let reg = registry();
    let world = world_with_floor(&reg, 100); // floor top at y = 10 m
    let mut phys = PhysicsWorld::new();
    let id = phys
        .add_body(
            &cube(&reg, "granite", VoxelPos::new(0, 130, 0), 10),
            Vec3::ZERO,
            Vec3::ZERO,
            &reg,
        )
        .expect("body");
    run(&mut phys, &world, &reg, 120);
    let s = phys.state(id).expect("state");
    assert!(s.sleeping, "cube should be asleep after 6 s");
    // Resting on the floor top (y = 10 m): the centre is 0.5 m above it (within a cm).
    assert!(
        (s.pose.translation_m.y - 10.5).abs() < 0.02,
        "y = {}",
        s.pose.translation_m.y
    );
}

#[test]
fn blob_with_many_boxes_uses_hull_and_still_rests() {
    let reg = registry();
    let world = world_with_floor(&reg, 100);
    let mut phys = PhysicsWorld::new();
    // A noisy ball of two materials: many greedy boxes -> convex hull collider.
    let a = Voxel::from_material(reg.id_of("granite").expect("g"));
    let b = Voxel::from_material(reg.id_of("limestone").expect("l"));
    let mut vox = Vec::new();
    for z in -9i32..=9 {
        for y in -9..=9 {
            for x in -9..=9 {
                let r2 = x * x + y * y + z * z;
                let noise = (x * 7 + y * 13 + z * 29).rem_euclid(5);
                if r2 + noise * 3 <= 81 {
                    vox.push((
                        VoxelPos::new(x, 140 + y, z),
                        if (x + y + z) & 2 == 0 { a } else { b },
                    ));
                }
            }
        }
    }
    let n = vox.len();
    let id = phys
        .add_body(&vox, Vec3::ZERO, Vec3::new(0.0, 1.0, 0.5), &reg)
        .expect("body");
    let boxes = phys.local_boxes(id).expect("boxes");
    assert!(
        boxes.len() > cw_physics::MAX_COLLIDER_BOXES,
        "{} boxes",
        boxes.len()
    );
    run(&mut phys, &world, &reg, 200);
    let s = phys.state(id).expect("state");
    assert!(s.sleeping);
    assert_eq!(s.voxel_count, n);
    assert!(
        s.pose.translation_m.y > 10.0 && s.pose.translation_m.y < 12.5,
        "y = {}",
        s.pose.translation_m.y
    );
}

#[test]
fn revoxelise_places_every_voxel_once_and_free() {
    let reg = registry();
    let world = world_with_floor(&reg, 100);
    let mut phys = PhysicsWorld::new();
    let src = cube(&reg, "sandstone", VoxelPos::new(3, 125, 3), 8);
    let id = phys
        .add_body(
            &src,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.3, 0.4, 0.5),
            &reg,
        )
        .expect("body");
    run(&mut phys, &world, &reg, 160);
    assert!(phys.state(id).expect("s").sleeping);
    let plan = phys
        .plan_revoxelise(id, &mut |c| world.get(c).is_air() && c.0.y >= 0)
        .expect("placement");
    assert_eq!(plan.cells.len(), src.len());
    let mut cells: Vec<_> = plan
        .cells
        .iter()
        .map(|(c, _)| (c.0.x, c.0.y, c.0.z))
        .collect();
    cells.sort_unstable();
    cells.dedup();
    assert_eq!(cells.len(), src.len(), "cells must be distinct");
    for (c, _) in &plan.cells {
        assert!(world.get(*c).is_air(), "cell {c:?} must be free");
    }
    // The settled cube lies on the floor (top voxel row y = 99): nothing below y = 100.
    assert!(
        plan.cells.iter().all(|(c, _)| c.0.y >= 100),
        "no voxel inside the floor"
    );
    // Removing the body returns the original cells.
    let back = phys.remove_body(id).expect("removed");
    let mut a: Vec<_> = back
        .iter()
        .map(|(c, v)| (c.0.to_array(), v.raw()))
        .collect();
    let mut b: Vec<_> = src.iter().map(|(c, v)| (c.0.to_array(), v.raw())).collect();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
    assert_eq!(phys.body_count(), 0);
}

#[test]
fn simulation_is_deterministic() {
    let reg = registry();
    let world = world_with_floor(&reg, 100);
    let make = || {
        let mut phys = PhysicsWorld::new();
        let ids: Vec<BodyId> = (0..4)
            .map(|i| {
                phys.add_body(
                    &cube(&reg, "basalt", VoxelPos::new(i * 12, 120 + i * 7, i * 5), 6),
                    Vec3::new(0.5 * i as f32, 0.0, 1.0),
                    Vec3::new(0.1, 0.7 * i as f32, 0.2),
                    &reg,
                )
                .expect("body")
            })
            .collect();
        (phys, ids)
    };
    let (mut p1, _) = make();
    let (mut p2, _) = make();
    let h1 = run(&mut p1, &world, &reg, 100);
    let h2 = run(&mut p2, &world, &reg, 100);
    assert_eq!(h1, h2);
}

#[test]
fn hard_landing_reports_an_impact_at_the_floor() {
    let reg = registry();
    let world = world_with_floor(&reg, 100);
    let mut phys = PhysicsWorld::new();
    phys.add_body(
        &cube(&reg, "granite", VoxelPos::new(0, 200, 0), 10),
        Vec3::ZERO,
        Vec3::ZERO,
        &reg,
    )
    .expect("body");
    let pred = solid(&reg);
    let mut impacts = Vec::new();
    for t in 0..80 {
        let wanted = wanted_chunks(&phys, 0.2);
        phys.sync_terrain(&world, &pred, &wanted, t, usize::MAX);
        phys.step(DT_S);
        impacts.extend(phys.take_impacts());
    }
    let best = impacts
        .iter()
        .max_by(|a, b| a.energy_j.total_cmp(&b.energy_j))
        .expect("an impact");
    // 1 m^3 granite (2700 kg) falling about 9 m: ~ m g h = 240 kJ.
    assert!(best.energy_j > 1.0e5, "energy {}", best.energy_j);
    assert!(
        (best.point_m.y - 10.0).abs() < 0.3,
        "impact y {}",
        best.point_m.y
    );
}
