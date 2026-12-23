//! Felling a tree (ADR 0009): the cut trunk detaches as one body, topples, is cut into logs and
//! picked up; wood voxels are conserved exactly through every step, and the same edit script
//! gives the same bodies and state hash.
#![allow(clippy::expect_used)]

use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent, VoxelBox};
use cw_sim_structural::{BodyView, Structural, StructuralConfig, StructuralReport, StructuralView};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

const GROUND_TOP: i32 = 40;
/// Trunk radius and height in voxels (a 0.5 m thick, 8 m tall bole).
const TRUNK_R: i32 = 2;
const TRUNK_H: i32 = 80;
/// Height of the cut above the ground, voxels.
const CUT_Y: i32 = GROUND_TOP + 6;

struct Scene {
    world: VoxelWorld,
    sim: Sim,
    reg: MaterialRegistry,
    view: StructuralView,
    wood: Voxel,
    leaves: Voxel,
    reports: Vec<StructuralReport>,
}

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

impl Scene {
    /// Loam ground with an oak: a round bole and an off-centre crown (it leans towards +x).
    fn new() -> Scene {
        Scene::with_config(StructuralConfig::default())
    }

    /// The same scene with a structural configuration of its own.
    fn with_config(cfg: StructuralConfig) -> Scene {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let mut world = VoxelWorld::new(VoxelBounds::new(p(-128, 0, -128), p(128, 256, 128)));
        let loam = Voxel::from_material(reg.id_of("loam").expect("loam"));
        world.fill_box(p(-120, 0, -120), p(120, GROUND_TOP, 120), loam);
        let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak wood"));
        let leaves = Voxel::from_material(reg.id_of("foliage").expect("foliage"));
        for y in GROUND_TOP - 4..GROUND_TOP + TRUNK_H {
            for z in -TRUNK_R..=TRUNK_R {
                for x in -TRUNK_R..=TRUNK_R {
                    if x * x + z * z <= TRUNK_R * TRUNK_R {
                        world.set(p(x, y, z), wood);
                    }
                }
            }
        }
        let top = GROUND_TOP + TRUNK_H;
        for y in top - 25..top {
            for z in -10..=10 {
                for x in -6..=14 {
                    let d = IVec3::new(x - 4, y - (top - 12), z);
                    if d.length_squared() <= 100 && world.get(p(x, y, z)).is_air() {
                        world.set(p(x, y, z), leaves);
                    }
                }
            }
        }
        let (structural, view) = Structural::with_config(cfg);
        let mut sim = Sim::new(11);
        sim.add_subsystem(Box::new(structural), 1);
        Scene {
            world,
            sim,
            reg,
            view,
            wood,
            leaves,
            reports: Vec::new(),
        }
    }

    /// Ticks `n` times, collecting the reports and checking the invariants after each tick.
    fn tick(&mut self, n: u32) {
        for _ in 0..n {
            self.sim.tick(&mut self.world, &self.reg);
            for (name, r) in self.sim.check_invariants(&self.world) {
                assert!(r.violations.is_empty(), "{name}: {:?}", r.violations);
            }
            self.reports.extend(self.view.take_reports());
        }
    }

    fn view_of(&self, body: u32) -> BodyView {
        let mut v = Vec::new();
        self.view.body_views(1.0, &mut v);
        v.into_iter().find(|b| b.id == body).expect("body exists")
    }

    /// Wood voxels held by bodies, plus wood removed from bodies and taken from the simulation
    /// according to the reports.
    fn reported_wood(&self) -> (u64, u64) {
        let wood = self.wood.material();
        let count = |v: &[(cw_core::ids::MaterialId, u32)]| -> u64 {
            v.iter()
                .filter(|(m, _)| *m == wood)
                .map(|(_, n)| u64::from(*n))
                .sum()
        };
        let mut dug = 0;
        let mut taken = 0;
        for r in &self.reports {
            match r {
                StructuralReport::Dug { removed, .. } => dug += count(removed),
                StructuralReport::Taken {
                    voxels: Some(v), ..
                } => taken += count(v),
                _ => {}
            }
        }
        (dug, taken)
    }

    /// Wood and foliage voxels in the world.
    fn world_counts(&self) -> (u64, u64) {
        let (mut w, mut f) = (0, 0);
        for z in -128..128 {
            for y in GROUND_TOP - 10..250 {
                for x in -128..128 {
                    let v = self.world.get(p(x, y, z));
                    if v == self.wood {
                        w += 1;
                    } else if v == self.leaves {
                        f += 1;
                    }
                }
            }
        }
        (w, f)
    }

    /// Wood and foliage voxels held by bodies.
    fn body_counts(&self) -> (u64, u64) {
        let (mut w, mut f) = (0, 0);
        for b in self.view.bodies() {
            for (m, n) in self.view.body_materials(b.body) {
                if m == self.wood.material() {
                    w += u64::from(n);
                } else if m == self.leaves.material() {
                    f += u64::from(n);
                }
            }
        }
        (w, f)
    }

    /// A felling cut by axe strokes: a notch from +x two thirds through the bole, then a back
    /// cut from -x one voxel above it, the strokes being spheres of `r` voxels. Returns the
    /// removed wood (the chips that go to the inventory).
    fn fell(&mut self) -> u64 {
        let mut chips = 0u64;
        let mut cut = |s: &mut Scene, min: VoxelPos, max: VoxelPos| {
            for z in min.0.z..max.0.z {
                for y in min.0.y..max.0.y {
                    for x in min.0.x..max.0.x {
                        if s.world.get(p(x, y, z)) == s.wood {
                            s.world.set(p(x, y, z), Voxel::AIR);
                            chips += 1;
                        }
                    }
                }
            }
            s.sim.emit(SimEvent::VoxelsRemoved {
                region: VoxelBox::new(min, max),
            });
        };
        // Notch: two voxel rows, from x = -1 to the +x side.
        cut(
            self,
            p(-1, CUT_Y, -TRUNK_R),
            p(TRUNK_R + 1, CUT_Y + 2, TRUNK_R + 1),
        );
        self.tick(1);
        // Back cut, one row above the notch floor: the bole is free.
        cut(
            self,
            p(-TRUNK_R, CUT_Y + 1, -TRUNK_R),
            p(-1, CUT_Y + 2, TRUNK_R + 1),
        );
        chips
    }
}

/// What the script observed after each step, for the determinism comparison.
type Trace = Vec<(Vec<u32>, Vec<[u64; 4]>, u64)>;

/// Fells, cuts into three logs and picks one up, checking conservation after every step.
fn felling_script() -> Trace {
    let mut s = Scene::new();
    let mut trace: Trace = Vec::new();
    let mut record = |s: &Scene| {
        let mut v = Vec::new();
        s.view.body_views(1.0, &mut v);
        trace.push((
            v.iter().map(|b| b.id).collect(),
            v.iter()
                .map(|b| {
                    let t = b.pose.translation_m;
                    [
                        t.x.to_bits(),
                        t.y.to_bits(),
                        t.z.to_bits(),
                        b.voxel_signature,
                    ]
                })
                .collect(),
            s.sim.state_hash(&s.world),
        ));
    };
    let (wood0, leaves0) = s.world_counts();
    let chips = s.fell();
    s.tick(1);
    let conserved = |s: &Scene| {
        let (w, f) = (s.world_counts(), s.body_counts());
        let (dug, taken) = s.reported_wood();
        assert_eq!(w.0 + f.0 + chips + dug + taken, wood0, "wood is conserved");
        assert_eq!(w.1 + f.1, leaves0, "foliage is conserved");
    };
    conserved(&s);

    // The bole and crown above the cut became one body.
    let detached: Vec<(u32, VoxelBox)> = s
        .reports
        .iter()
        .filter_map(|r| match r {
            StructuralReport::Detached {
                body, source_cells, ..
            } => Some((*body, *source_cells)),
            _ => None,
        })
        .collect();
    assert_eq!(detached.len(), 1, "{:?}", s.reports);
    let (tree, source) = detached[0];
    assert!(source.min.0.y >= CUT_Y && source.max.0.y >= GROUND_TOP + TRUNK_H);
    assert!(
        source.min.0.x <= 0 && source.max.0.x > 0,
        "contains the trunk column"
    );
    s.sim.emit(SimEvent::KeepBody { body: tree });
    record(&s);

    // It topples (the crown leans over the notch) and rests as a kept body.
    let y0 = s.view.body_pose(tree).expect("tree").translation_m.y;
    for _ in 0..300 {
        s.tick(1);
        assert_eq!(s.view.bodies().len(), 1, "kept as a body");
    }
    let pose = s.view.body_pose(tree).expect("tree");
    assert!(
        pose.translation_m.y < y0 - 1.5,
        "the bole fell: its pivot went from {y0:.2} m to {:.2} m",
        pose.translation_m.y
    );
    conserved(&s);
    record(&s);

    // Two cross cuts with the axe (local y is the bole's axis): three pieces.
    let v = s.view_of(tree);
    let wood = s.wood;
    let lo = v
        .voxels
        .iter()
        .filter(|b| b.voxel == wood)
        .map(|b| b.cell.y)
        .min()
        .expect("wood");
    let pivot = v.grid.pivot_cells();
    let min_of = |f: fn(&cw_physics::BodyVoxel) -> i32| {
        v.voxels
            .iter()
            .filter(|b| b.voxel == wood)
            .map(f)
            .min()
            .expect("wood")
    };
    // The bole's axis in body-local cells, and from there in millimetres from the pivot.
    let axis_x = min_of(|b| b.cell.x) + TRUNK_R;
    let axis_z = min_of(|b| b.cell.z) + TRUNK_R;
    let mm = |cell: i32, pivot: f32| ((cell as f32 + 0.5 - pivot) * 100.0).round() as i32;
    for (k, row) in [(1u32, lo + 12), (2, lo + 32)] {
        s.sim.emit(SimEvent::DigBody {
            body: tree,
            x_mm: mm(axis_x, pivot.x),
            y_mm: mm(row, pivot.y),
            z_mm: mm(axis_z, pivot.z),
            radius_mm: 300,
            request: k,
        });
    }
    s.tick(2);
    let dug: Vec<u32> = s
        .reports
        .iter()
        .filter_map(|r| match r {
            StructuralReport::Dug {
                request, removed, ..
            } if !removed.is_empty() => Some(*request),
            _ => None,
        })
        .collect();
    assert_eq!(dug, vec![1, 2], "both strokes removed wood");
    let bodies = s.view.bodies();
    assert_eq!(bodies.len(), 3, "three logs: {bodies:?}");
    conserved(&s);
    record(&s);

    // Pick up the lightest log; a limit below its mass refuses it.
    let log = bodies
        .iter()
        .min_by_key(|b| b.voxel_count)
        .expect("log")
        .body;
    let mass_g = (s.view_of(log).mass_kg * 1000.0).round() as u32;
    s.sim.emit(SimEvent::TakeBody {
        body: log,
        request: 7,
        max_mass_g: mass_g / 2,
    });
    s.tick(1);
    assert_eq!(s.view.bodies().len(), 3);
    s.sim.emit(SimEvent::TakeBody {
        body: log,
        request: 8,
        max_mass_g: mass_g + 1,
    });
    s.tick(1);
    let taken: Vec<(u32, bool)> = s
        .reports
        .iter()
        .filter_map(|r| match r {
            StructuralReport::Taken {
                request, voxels, ..
            } => Some((*request, voxels.is_some())),
            _ => None,
        })
        .collect();
    assert_eq!(taken, vec![(7, false), (8, true)]);
    assert_eq!(s.view.bodies().len(), 2);
    conserved(&s);
    s.tick(60);
    assert_eq!(s.view.bodies().len(), 2, "the kept pieces stay bodies");
    conserved(&s);
    record(&s);
    trace
}

#[test]
fn felling_cutting_and_carrying_a_tree_conserves_every_voxel() {
    let trace = felling_script();
    assert_eq!(trace.len(), 4);
}

/// A crown that outweighs `max_cluster_voxels` minus the bole still falls with it: canopy
/// attachment is bounded by what one body holds, not by the anchored-search cap.
#[test]
fn a_crown_larger_than_the_cluster_cap_falls_with_its_bole() {
    let cfg = StructuralConfig {
        max_cluster_voxels: 2_000,
        ..StructuralConfig::default()
    };
    let mut s = Scene::with_config(cfg);
    let (_, leaves0) = s.world_counts();
    assert!(
        leaves0 > 2_000,
        "the crown alone exceeds the cap: {leaves0}"
    );
    s.fell();
    s.tick(3);
    let detached = s
        .reports
        .iter()
        .filter(|r| matches!(r, StructuralReport::Detached { .. }))
        .count();
    assert_eq!(detached, 1, "{:?}", s.reports);
    assert_eq!(s.view.bodies().len(), 1);
    assert_eq!(s.world_counts().1, 0, "no foliage left in the grid");
    assert_eq!(s.body_counts().1, leaves0, "the whole crown is on the body");
}

#[test]
fn the_same_felling_script_gives_the_same_bodies_and_state() {
    assert_eq!(felling_script(), felling_script());
}
