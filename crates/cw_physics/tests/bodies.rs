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

// ---- Digging and picking moving bodies (M3 task D) ----

/// A granite slab 40 x 6 x 20 voxels at y = 300 (above any terrain), moving and spinning.
fn moving_slab(phys: &mut PhysicsWorld, reg: &MaterialRegistry) -> BodyId {
    let granite = Voxel::from_material(reg.id_of("granite").expect("g"));
    let mut vox = Vec::new();
    for z in 0..20 {
        for y in 0..6 {
            for x in 0..40 {
                vox.push((VoxelPos::new(x, 300 + y, z), granite));
            }
        }
    }
    let id = phys
        .add_body(
            &vox,
            Vec3::new(1.0, 2.0, -0.5),
            Vec3::new(0.3, 1.2, 0.2),
            reg,
        )
        .expect("body");
    for _ in 0..4 {
        phys.step(DT_S);
    }
    id
}

fn material_counts(phys: &PhysicsWorld) -> std::collections::BTreeMap<u16, usize> {
    let mut m = std::collections::BTreeMap::new();
    for id in phys.body_ids() {
        for v in phys.body_voxels(id).expect("voxels") {
            *m.entry(v.voxel.material().0).or_insert(0) += 1;
        }
    }
    m
}

#[test]
fn dig_removes_exactly_the_covered_voxels() {
    let reg = registry();
    let mut phys = PhysicsWorld::new();
    let id = moving_slab(&mut phys, &reg);
    let centre = Vec3::new(0.3, 0.1, -0.2);
    let radius = 0.55f32;
    let pivot = Vec3::new(20.0, 3.0, 10.0);
    let c = centre / 0.1 + pivot;
    let mut expected = 0usize;
    for z in 0..20 {
        for y in 0..6 {
            for x in 0..40 {
                let d = Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(0.5) - c;
                if d.length() * 0.1 <= radius {
                    expected += 1;
                }
            }
        }
    }
    assert!(expected > 50);
    let dig = phys.dig_sphere(id, centre, radius, &reg).expect("dig");
    assert_eq!(dig.removed.len(), expected);
    assert_eq!(dig.pieces.len(), 1);
    assert_eq!(dig.pieces[0].id, id, "one piece keeps its id");
    assert_eq!(phys.body_voxels(id).expect("v").len(), 4800 - expected);
    let s = phys.state(id).expect("s");
    let rho = reg
        .get(reg.id_of("granite").expect("g"))
        .expect("m")
        .density_kg_m3;
    assert!((s.mass_kg - rho * 0.001 * (4800 - expected) as f32).abs() < 0.5);
    let before = phys.state_hash();
    let none = phys
        .dig_sphere(id, Vec3::new(50.0, 0.0, 0.0), 0.5, &reg)
        .expect("dig");
    assert!(none.removed.is_empty());
    assert_eq!(phys.state_hash(), before);
}

/// Digs a slot across the slab at local x = 0.3, following the pieces.
fn cut_slot(phys: &mut PhysicsWorld, reg: &MaterialRegistry, id: BodyId) -> (Vec<BodyId>, usize) {
    let mut removed = 0;
    let mut live = vec![(id, Vec3::ZERO)];
    for zi in 0..5 {
        for yi in 0..2 {
            let p = Vec3::new(0.3, -0.2 + 0.4 * yi as f32, -0.9 + 0.45 * zi as f32);
            let mut next = Vec::new();
            for (bid, sh) in live {
                let dig = phys.dig_sphere(bid, p - sh, 0.3, reg).expect("dig");
                removed += dig.removed.len();
                for piece in dig.pieces {
                    next.push((piece.id, sh + piece.shift_m));
                }
            }
            live = next;
        }
    }
    (live.into_iter().map(|(i, _)| i).collect(), removed)
}

#[test]
fn dig_that_cuts_the_body_splits_it_and_conserves_voxels_and_momentum() {
    let reg = registry();
    let mut phys = PhysicsWorld::new();
    let id = moving_slab(&mut phys, &reg);
    let s0 = phys.state(id).expect("s");
    let before = material_counts(&phys);
    let (ids, removed) = cut_slot(&mut phys, &reg, id);
    assert_eq!(ids.len(), 2, "the slot separates two halves");
    assert!(ids.iter().all(|i| i.0 > id.0), "pieces get fresh ids");
    let after = material_counts(&phys);
    let granite = reg.id_of("granite").expect("g").0;
    assert_eq!(after[&granite] + removed, before[&granite]);
    let m_vox = reg
        .get(reg.id_of("granite").expect("g"))
        .expect("m")
        .density_kg_m3
        * 0.001;
    let mut p_pieces = Vec3::ZERO;
    let mut p_ref = Vec3::ZERO;
    for &i in &ids {
        let s = phys.state(i).expect("s");
        p_pieces += s.mass_kg * s.linvel_m_s;
        let dims = phys.grid(i).expect("g").dims().as_vec3();
        for v in phys.body_voxels(i).expect("v") {
            let local = (v.cell.as_vec3() + Vec3::splat(0.5) - dims * 0.5) * 0.1;
            let world = s.pose.translation_m + (s.pose.rotation * local).as_dvec3();
            let arm = (world - s0.pose.translation_m).as_vec3();
            p_ref += m_vox * (s0.linvel_m_s + s0.angvel_rad_s.cross(arm));
        }
    }
    let err = (p_pieces - p_ref).length();
    assert!(
        err < 1e-3 * p_ref.length().max(1.0),
        "momentum {p_pieces:?} vs {p_ref:?}"
    );
}

#[test]
fn dig_into_a_body_is_deterministic() {
    let reg = registry();
    let run_once = || {
        let mut phys = PhysicsWorld::new();
        let id = moving_slab(&mut phys, &reg);
        cut_slot(&mut phys, &reg, id);
        for _ in 0..10 {
            phys.step(DT_S);
        }
        (phys.state_hash(), phys.body_count())
    };
    let a = run_once();
    assert_eq!(a, run_once());
    assert_eq!(a.1, 2);
}

#[test]
fn ray_picks_the_nearest_body_in_its_pose() {
    let reg = registry();
    let mut phys = PhysicsWorld::new();
    let near = phys
        .add_body(
            &cube(&reg, "granite", VoxelPos::new(0, 300, 0), 10),
            Vec3::ZERO,
            Vec3::ZERO,
            &reg,
        )
        .expect("near");
    let far = phys
        .add_body(
            &cube(&reg, "granite", VoxelPos::new(0, 300, 40), 10),
            Vec3::ZERO,
            Vec3::ZERO,
            &reg,
        )
        .expect("far");
    let origin = cw_core::glam::DVec3::new(0.5, 30.5, -5.0);
    let hit = phys.raycast_bodies(origin, Vec3::Z, 100.0).expect("hit");
    assert_eq!(hit.body, near);
    assert!(
        (hit.hit.distance_m - 5.0).abs() < 0.01,
        "{}",
        hit.hit.distance_m
    );
    assert!((hit.hit.local_point_m.z + 0.5).abs() < 0.01);
    assert!(
        phys.raycast_bodies(origin + cw_core::glam::DVec3::X * 3.0, Vec3::Z, 100.0)
            .is_none()
    );
    phys.remove_body(near);
    assert_eq!(
        phys.raycast_bodies(origin, Vec3::Z, 100.0)
            .expect("far")
            .body,
        far
    );
    phys.dig_sphere(far, Vec3::new(0.0, 0.0, -0.45), 0.25, &reg)
        .expect("dig");
    let h2 = phys.raycast_bodies(origin, Vec3::Z, 100.0).expect("hit");
    assert!(h2.hit.distance_m > 9.2);
}

#[test]
fn the_voxel_signature_follows_the_voxels_and_nothing_else() {
    let reg = registry();
    let world = world_with_floor(&reg, 10);
    let mut phys = PhysicsWorld::new();
    let voxels = cube(&reg, "granite", VoxelPos::new(0, 30, 0), 6);
    let a = phys
        .add_body(&voxels, Vec3::ZERO, Vec3::ZERO, &reg)
        .expect("body");
    let b = phys
        .add_body(&voxels, Vec3::ZERO, Vec3::ZERO, &reg)
        .expect("body");
    let sig = |p: &PhysicsWorld, id| p.state(id).expect("state").voxel_signature;
    let before = sig(&phys, a);
    assert_eq!(before, sig(&phys, b), "same voxels, same signature");
    assert_eq!(
        before,
        cw_physics::voxel_signature(phys.body_voxels(a).expect("voxels"))
    );
    // Falling and tumbling does not change it.
    run(&mut phys, &world, &reg, 20);
    assert_eq!(sig(&phys, a), before);
    // A dig does; the shared voxels are replaced, not mutated.
    let held = phys.shared_voxels(a).expect("voxels");
    let dig = phys
        .dig_sphere(a, Vec3::new(0.3, 0.3, 0.3), 0.12, &reg)
        .expect("dig");
    assert!(!dig.removed.is_empty());
    assert_eq!(dig.pieces.len(), 1);
    assert_ne!(sig(&phys, a), before);
    assert_eq!(held.len(), 216, "the old snapshot is unchanged");
}
