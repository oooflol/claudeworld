//! Behaviour tests of the structural subsystem on small synthetic worlds.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent, VoxelBox};
use cw_sim_structural::{Structural, StructuralConfig, StructuralView};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::collections::BTreeMap;

const GROUND_TOP: i32 = 50;

struct Scene {
    world: VoxelWorld,
    sim: Sim,
    reg: MaterialRegistry,
    view: StructuralView,
}

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

impl Scene {
    fn new(cfg: StructuralConfig) -> Scene {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let mut world = VoxelWorld::new(VoxelBounds::new(p(-256, 0, -256), p(256, 400, 256)));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(p(-200, 0, -200), p(200, GROUND_TOP, 200), granite);
        let (structural, view) = Structural::with_config(cfg);
        let mut sim = Sim::new(7);
        sim.add_subsystem(Box::new(structural), 1);
        Scene {
            world,
            sim,
            reg,
            view,
        }
    }

    fn mat(&self, name: &str) -> Voxel {
        Voxel::from_material(self.reg.id_of(name).expect("material"))
    }

    /// Fills a box without telling the subsystem (initial scenery).
    fn build(&mut self, min: VoxelPos, max: VoxelPos, material: &str) {
        let v = self.mat(material);
        self.world.fill_box(min, max, v);
    }

    /// Fills a box and announces it as added.
    fn add(&mut self, min: VoxelPos, max: VoxelPos, material: &str) {
        self.build(min, max, material);
        self.sim.emit(SimEvent::VoxelsAdded {
            region: VoxelBox::new(min, max),
        });
    }

    /// Digs a box and announces it as removed.
    fn dig(&mut self, min: VoxelPos, max: VoxelPos) {
        self.world.fill_box(min, max, Voxel::AIR);
        self.sim.emit(SimEvent::VoxelsRemoved {
            region: VoxelBox::new(min, max),
        });
    }

    fn tick(&mut self, n: u32) {
        for _ in 0..n {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

    /// Voxels per material in the window around the scenery (world only).
    fn counts(&self) -> BTreeMap<u16, u64> {
        let mut m = BTreeMap::new();
        for z in -60..100 {
            for y in 0..160 {
                for x in -60..100 {
                    let v = self.world.get(p(x, y, z));
                    if !v.is_air() {
                        *m.entry(v.material().0).or_insert(0) += 1;
                    }
                }
            }
        }
        m
    }

    fn total(&self) -> u64 {
        self.counts().values().sum()
    }
}

/// A rock platform on four corner pillars, 40 x 40 voxels, 1 m thick.
fn platform(s: &mut Scene) {
    s.build(p(0, GROUND_TOP, 0), p(4, 60, 4), "granite");
    s.build(p(36, GROUND_TOP, 0), p(40, 60, 4), "granite");
    s.build(p(0, GROUND_TOP, 36), p(4, 60, 40), "granite");
    s.build(p(36, GROUND_TOP, 36), p(40, 60, 40), "granite");
    s.build(p(0, 60, 0), p(40, 70, 40), "granite");
}

#[test]
fn ring_cut_around_a_pillar_of_rock_detaches_it() {
    let mut s = Scene::new(StructuralConfig::default());
    platform(&mut s);
    // A closed ring, 2 voxels wide, through the whole thickness: the inner 24 x 24 block is cut
    // loose and has nothing below it.
    s.dig(p(6, 60, 6), p(34, 70, 8));
    s.dig(p(6, 60, 32), p(34, 70, 34));
    s.dig(p(6, 60, 8), p(8, 70, 32));
    s.dig(p(32, 60, 8), p(34, 70, 32));
    s.tick(1);
    let st = s.view.stats();
    assert_eq!(st.disconnected_clusters, 1, "{st:?}");
    assert_eq!(st.detached_voxels_total, 24 * 24 * 10);
    assert_eq!(st.overload_clusters, 0);
    assert_eq!(st.bodies, 1);
    // The platform's outer frame stays.
    assert!(!s.world.get(p(1, 65, 1)).is_air());
    assert!(s.world.get(p(20, 65, 20)).is_air());
}

#[test]
fn ring_with_a_bridge_keeps_the_block_attached() {
    let mut s = Scene::new(StructuralConfig::default());
    platform(&mut s);
    // The same ring but the last side leaves a 2-voxel bridge in the middle.
    s.dig(p(6, 60, 6), p(34, 70, 8));
    s.dig(p(6, 60, 32), p(34, 70, 34));
    s.dig(p(6, 60, 8), p(8, 70, 32));
    s.dig(p(32, 60, 8), p(34, 70, 19));
    s.dig(p(32, 60, 21), p(34, 70, 32));
    s.tick(5);
    let st = s.view.stats();
    assert_eq!(st.detached_voxels_total, 0, "{st:?}");
    assert!(!s.world.get(p(20, 65, 20)).is_air());
}

#[test]
fn cave_roof_connected_at_one_side_stays() {
    let mut s = Scene::new(StructuralConfig::default());
    s.build(p(0, GROUND_TOP, 0), p(40, 80, 40), "granite");
    // A chamber 3 m wide under a 1.5 m roof that overhangs to the edge of the block: the roof
    // is connected on one side only, but 3 m is far below the 13 m limit of 1.5 m of granite.
    s.dig(p(10, GROUND_TOP, 0), p(40, 65, 40));
    s.tick(20);
    let st = s.view.stats();
    assert_eq!(st.detached_voxels_total, 0, "{st:?}");
    assert_eq!(st.bodies, 0);
}

#[test]
fn a_dig_on_a_thick_roof_over_a_wide_cave_stops_at_the_body_cap() {
    let mut s = Scene::new(StructuralConfig::default());
    // A granite block 10 x 10 m with a 9 x 9 m chamber 2 m high under a 4 m roof: 8100 roof
    // runs of 40 voxels (324 000 voxels, more than a body can hold), held by 0.5 m walls.
    // L_max of 4 m of granite is 22 m, far above the 4.5 m to the walls: the roof holds.
    s.build(p(0, GROUND_TOP, 0), p(100, GROUND_TOP + 60, 100), "granite");
    s.build(p(5, GROUND_TOP, 5), p(95, GROUND_TOP + 20, 95), "air");
    let top = GROUND_TOP + 60;
    s.dig(p(50, top - 1, 50), p(51, top, 51));
    s.tick(1);
    let st = s.view.stats();
    assert_eq!(st.detached_voxels_total, 0, "{st:?}");
    assert_eq!(st.bodies, 0);
    // The search stops once the roof found exceeds the body cap (200 000 voxels, 5001 runs),
    // instead of walking all 8100 runs.
    let cap_runs = (cw_physics::MAX_BODY_VOXELS / 40 + 1) as u64;
    assert!(
        st.overhang_runs_visited_total <= cap_runs,
        "{} runs visited",
        st.overhang_runs_visited_total
    );
}

fn ledge_scene(material: &str, thickness: i32, length: i32) -> Scene {
    let mut s = Scene::new(StructuralConfig::default());
    // A tall granite wall on the ground and a ledge sticking out of it with air below.
    s.build(p(-50, GROUND_TOP, 0), p(0, 150, 20), "granite");
    s.add(p(0, 100, 0), p(length, 100 + thickness, 20), material);
    s.tick(2);
    s
}

#[test]
fn granite_slab_one_metre_thick_holds_eleven_metres() {
    // L_max = sqrt(10e6 * 1 / (3 * 2700 * 9.81)) = 11.2 m.
    let s = ledge_scene("granite", 10, 105);
    assert_eq!(s.view.stats().detached_voxels_total, 0);
    let s = ledge_scene("granite", 10, 125);
    let st = s.view.stats();
    assert_eq!(st.overload_clusters, 1, "{st:?}");
    assert_eq!(st.detached_voxels_total, 125 * 20 * 10);
    assert!(st.last_overload_span_m > st.last_overload_limit_m);
    assert!((st.last_overload_limit_m - 11.2).abs() < 0.1);
    assert!((st.last_overload_thickness_m - 1.0).abs() < 1e-3);
}

#[test]
fn thin_sandstone_ledge_fails_much_sooner() {
    // 0.2 m of sandstone (5 MPa, 2300 kg/m^3): L_max = 3.8 m.
    let s = ledge_scene("sandstone", 2, 33);
    assert_eq!(s.view.stats().detached_voxels_total, 0);
    let s = ledge_scene("sandstone", 2, 45);
    assert_eq!(s.view.stats().overload_clusters, 1);
    // A thin ledge of 4.5 m would be fine as granite 1 m thick.
    let s = ledge_scene("granite", 10, 45);
    assert_eq!(s.view.stats().overload_clusters, 0);
}

#[test]
fn undermining_a_ledge_makes_it_exceed_its_limit() {
    // A slab resting on a rock mass is fine; digging the mass out from under it leaves a
    // cantilever that is too long.
    let mut s = Scene::new(StructuralConfig::default());
    s.build(p(-50, GROUND_TOP, 0), p(0, 150, 20), "granite");
    s.build(p(0, GROUND_TOP, 0), p(130, 100, 20), "granite");
    s.build(p(0, 100, 0), p(130, 110, 20), "sandstone");
    s.tick(2);
    assert_eq!(s.view.stats().detached_voxels_total, 0);
    s.dig(p(0, GROUND_TOP, 0), p(130, 100, 20));
    s.tick(1);
    let st = s.view.stats();
    // The granite wall holds the slab's root; 13 m of 1 m sandstone (5 MPa) exceeds 8.5 m.
    assert_eq!(st.overload_clusters, 1, "{st:?}");
    assert_eq!(st.detached_voxels_total, 130 * 20 * 10);
}

#[test]
fn floating_clusters_larger_than_the_cap_count_as_anchored() {
    let cfg = StructuralConfig {
        max_cluster_voxels: 500,
        ..StructuralConfig::default()
    };
    let mut s = Scene::new(cfg);
    s.add(p(0, 120, 0), p(8, 130, 8), "limestone"); // 640 voxels: over the cap
    s.add(p(30, 120, 0), p(36, 130, 6), "limestone"); // 360 voxels: under the cap
    s.tick(1);
    let st = s.view.stats();
    assert_eq!(st.disconnected_clusters, 1, "{st:?}");
    assert_eq!(st.detached_voxels_total, 360);
    assert!(st.capped >= 1);
    assert!(!s.world.get(p(1, 125, 1)).is_air(), "the big block stays");
}

#[test]
fn analysis_budget_defers_work_but_never_loses_it() {
    let cfg = StructuralConfig {
        visit_budget_per_tick: 1,
        ..StructuralConfig::default()
    };
    let mut s = Scene::new(cfg);
    for i in 0..3 {
        s.add(p(i * 20, 120, 0), p(i * 20 + 5, 125, 5), "granite");
    }
    s.tick(1);
    let after_one = s.view.stats();
    assert!(after_one.detached_voxels_total < 3 * 125, "{after_one:?}");
    assert!(after_one.pending_seeds > 0);
    s.tick(20);
    let st = s.view.stats();
    assert_eq!(st.detached_voxels_total, 3 * 125, "{st:?}");
    assert_eq!(st.pending_seeds, 0);
}

fn conservation_scene() -> Scene {
    let mut s = Scene::new(StructuralConfig::default());
    s.build(p(-50, GROUND_TOP, 0), p(0, 120, 20), "granite");
    s.add(p(0, 100, 0), p(45, 102, 20), "sandstone"); // thin ledge: fails
    s.add(p(30, 140, 5), p(42, 150, 15), "limestone"); // floating block
    s.add(p(60, 130, 0), p(66, 136, 6), "basalt"); // floating block
    s
}

#[test]
fn voxel_count_per_material_is_conserved_through_detach_fall_and_revoxelise() {
    let mut s = conservation_scene();
    let initial = s.counts();
    let total = s.total();
    let mut revoxelised_at = None;
    for t in 0..600 {
        s.tick(1);
        let st = s.view.stats();
        assert_eq!(
            s.total() + st.in_flight_voxels,
            total,
            "tick {t}: world + bodies must equal the initial count"
        );
        assert!(
            s.sim.check_invariants(&s.world).is_empty(),
            "tick {t}: {:?}",
            s.sim.check_invariants(&s.world)
        );
        if st.detached_voxels_total > 0 && st.bodies == 0 {
            revoxelised_at = Some(t);
            break;
        }
    }
    let t = revoxelised_at.expect("all bodies settle within 30 s");
    let st = s.view.stats();
    assert_eq!(st.detached_voxels_total, st.revoxelised_voxels_total);
    assert_eq!(
        s.counts(),
        initial,
        "per-material counts identical at tick {t}"
    );
    assert!(
        st.detached_voxels_total >= 45 * 20 * 2 + 12 * 10 * 10 + 6 * 6 * 6,
        "{st:?}"
    );
}

#[test]
fn debris_comes_to_rest_on_the_ground_and_is_grounded_again() {
    let mut s = Scene::new(StructuralConfig::default());
    s.add(p(0, 70, 0), p(10, 80, 10), "granite");
    for _ in 0..600 {
        s.tick(1);
        if s.view.stats().detached_voxels_total > 0 && s.view.stats().bodies == 0 {
            break;
        }
    }
    assert_eq!(s.view.stats().bodies, 0);
    // The block lies on the ground: nothing floats and nothing is inside the ground.
    let mut lowest = i32::MAX;
    let mut count = 0;
    for y in GROUND_TOP..80 {
        for z in -5..15 {
            for x in -5..15 {
                if !s.world.get(p(x, y, z)).is_air() {
                    lowest = lowest.min(y);
                    count += 1;
                }
            }
        }
    }
    assert_eq!(count, 1000);
    assert!(lowest <= GROUND_TOP + 1, "lowest voxel row at {lowest}");
}

#[test]
fn identical_runs_give_identical_hashes() {
    let run = || {
        let mut s = conservation_scene();
        let mut hashes = Vec::new();
        for _ in 0..120 {
            s.tick(1);
            hashes.push(s.sim.state_hash(&s.world));
        }
        (hashes, s.world.content_hash())
    };
    let a = run();
    let b = run();
    assert_eq!(a, b);
    assert_ne!(a.0.first(), a.0.last());
}

#[test]
fn a_boulder_falling_from_height_is_a_hard_impact() {
    let mut s = Scene::new(StructuralConfig::default());
    s.add(p(0, 350, 0), p(10, 360, 10), "granite"); // 1 m^3, 30 m above the ground
    for _ in 0..200 {
        s.tick(1);
    }
    let st = s.view.stats();
    assert!(st.hard_impacts >= 1, "{st:?}");
}

#[test]
fn edits_far_from_any_overhang_cost_nothing_and_detach_nothing() {
    let mut s = Scene::new(StructuralConfig::default());
    s.dig(p(0, 40, 0), p(10, GROUND_TOP, 10));
    s.tick(5);
    let st = s.view.stats();
    assert_eq!(st.detached_voxels_total, 0);
    assert_eq!(st.bodies, 0);
}

/// A floating 2.4 x 1 x 2.4 m granite block that detaches at once and falls onto the ground.
fn falling_block() -> Scene {
    let mut s = Scene::new(StructuralConfig::default());
    s.add(p(0, 100, 0), p(24, 110, 24), "granite");
    s.tick(4); // detached, falling (about 0.2 s: 0.2 m)
    assert_eq!(s.view.stats().bodies, 1);
    s
}

/// Emits the digs of a slot across the middle of the block (body-local x = 0).
fn dig_slot(s: &mut Scene, body: u32) {
    for i in -2..=2 {
        s.sim.emit(SimEvent::DigBody {
            body,
            x_mm: 0,
            y_mm: 0,
            z_mm: i * 600,
            radius_mm: 600,
            request: 0,
        });
    }
}

#[test]
fn picking_hits_a_falling_body_and_a_dig_splits_it_without_losing_voxels() {
    let mut s = falling_block();
    let total = s.total() + s.view.stats().in_flight_voxels;
    // A ray from above through the block's xz centre (1.2 m, 1.2 m), well above it.
    let origin = cw_core::glam::DVec3::new(1.2, 30.0, 1.2);
    let pick = s
        .view
        .pick(origin, cw_core::glam::Vec3::NEG_Y, 100.0, 1.0)
        .expect("ray hits the falling block");
    assert!(pick.distance_m < 20.0 && pick.distance_m > 18.0, "{pick:?}");
    dig_slot(&mut s, pick.body);
    s.tick(1);
    let st = s.view.stats();
    assert_eq!(st.body_splits, 1, "{st:?}");
    assert_eq!(st.bodies, 2);
    assert!(st.dug_voxels_total > 1000);
    assert_eq!(
        s.total() + st.in_flight_voxels + st.dug_voxels_total,
        total,
        "world + bodies + dug must equal the initial count"
    );
    assert!(s.sim.check_invariants(&s.world).is_empty());
    // Both halves fall, settle and are written back; nothing else is lost.
    for _ in 0..600 {
        s.tick(1);
        assert!(s.sim.check_invariants(&s.world).is_empty());
        if s.view.stats().bodies == 0 {
            break;
        }
    }
    let st = s.view.stats();
    assert_eq!(st.bodies, 0, "{st:?}");
    assert_eq!(s.total() + st.dug_voxels_total, total);
    // A dig aimed at a body that is gone is dropped, not applied elsewhere.
    s.sim.emit(SimEvent::DigBody {
        body: pick.body,
        x_mm: 0,
        y_mm: 0,
        z_mm: 0,
        radius_mm: 500,
        request: 0,
    });
    s.tick(1);
    assert_eq!(s.view.stats().dropped_digs, 1);
}

#[test]
fn scripted_body_dig_is_deterministic() {
    let run = || {
        let mut s = falling_block();
        let id = s.view.bodies()[0].body;
        dig_slot(&mut s, id);
        let mut hashes = Vec::new();
        for _ in 0..100 {
            s.tick(1);
            hashes.push(s.sim.state_hash(&s.world));
        }
        (hashes, s.world.content_hash())
    };
    let a = run();
    assert_eq!(a, run());
    assert_ne!(a.0.first(), a.0.last());
}

/// Runs the falling block with a capsule published through the view under it (or none) and
/// returns the hits taken from the view each tick, the mass of the block and the state hash.
fn block_on_a_capsule(capsule: bool) -> (Vec<cw_physics::PlayerHit>, f32, u64) {
    let mut s = Scene::new(StructuralConfig::default());
    // 2.4 x 1 x 2.4 m of granite, floating 5 m up: it detaches at once and falls.
    s.add(p(0, 100, 0), p(24, 110, 24), "granite");
    let cap = cw_physics::PlayerCapsule {
        feet_m: cw_core::glam::DVec3::new(1.2, f64::from(GROUND_TOP) * 0.1, 1.2),
        radius_m: 0.3,
        height_m: 1.8,
        max_speed_m_s: 4.0,
    };
    let mut hits = Vec::new();
    let mut mass_kg = 0.0;
    for _ in 0..120 {
        s.tick(1);
        // What the player does after the subsystems of a tick.
        let mut bodies = Vec::new();
        s.view.bodies_near(cap.feet_m, 5.0, &mut bodies);
        if let Some(b) = bodies.first() {
            mass_kg = b.mass_kg;
        }
        hits.extend(s.view.take_player_hits());
        s.view.set_player_capsule(capsule.then_some(cap));
    }
    (hits, mass_kg, s.sim.state_hash(&s.world))
}

#[test]
fn a_block_falls_on_the_capsule_the_player_published_and_the_view_reports_the_hit() {
    let (hits, mass_kg, _) = block_on_a_capsule(true);
    assert!(mass_kg > 10_000.0, "the body is visible through the view");
    let impact = hits.iter().map(|h| h.energy_j).fold(0.0, f32::max);
    // The block's bottom starts 10 m up and meets the head at 5 + 1.8 m.
    let expected = mass_kg * cw_physics::GRAVITY_M_S2 * 3.2;
    assert!(
        (impact / expected - 1.0).abs() < 0.05,
        "the hit absorbed {impact} J, m g h is {expected} J"
    );
    let (none, _, _) = block_on_a_capsule(false);
    assert!(none.is_empty(), "no capsule, no hits");
}

#[test]
fn the_capsule_through_the_view_keeps_the_simulation_deterministic() {
    let a = block_on_a_capsule(true);
    let b = block_on_a_capsule(true);
    assert_eq!(a.0, b.0);
    assert_eq!(a.2, b.2);
    assert_ne!(
        a.2,
        block_on_a_capsule(false).2,
        "the capsule is in the hash"
    );
}

#[test]
fn foliage_cannot_hold_up_a_severed_wooden_branch() {
    let mut s = Scene::new(StructuralConfig::default());
    // An anchored oak trunk standing on the ground.
    s.add(
        p(10, GROUND_TOP, 10),
        p(12, GROUND_TOP + 20, 12),
        "oak_wood",
    );
    // A horizontal branch attached to the trunk at x = 12..18, plus foliage bridging it to the
    // trunk above and exclusive foliage on the outer tip.
    s.add(
        p(12, GROUND_TOP + 12, 10),
        p(18, GROUND_TOP + 14, 12),
        "oak_wood",
    );
    s.add(
        p(11, GROUND_TOP + 14, 10),
        p(16, GROUND_TOP + 16, 12),
        "foliage",
    );
    s.add(
        p(18, GROUND_TOP + 12, 10),
        p(20, GROUND_TOP + 14, 12),
        "foliage",
    );
    s.tick(1);
    assert_eq!(s.view.stats().disconnected_clusters, 0);

    // Chop through the wood at x = 12..13, leaving the branch touching the trunk ONLY via foliage.
    s.dig(p(12, GROUND_TOP + 12, 10), p(13, GROUND_TOP + 14, 12));
    s.tick(1);

    // The severed branch (and its exclusive tip foliage) must detach immediately instead of
    // hanging from the foliage bridge.
    assert!(
        s.view.stats().disconnected_clusters >= 1,
        "severed branch should not be held up by foliage"
    );
    assert!(
        s.world.get(p(15, GROUND_TOP + 12, 10)).is_air(),
        "severed wood must have detached"
    );
    assert!(
        s.world.get(p(19, GROUND_TOP + 12, 10)).is_air(),
        "exclusive tip foliage must detach together with its branch"
    );
}
