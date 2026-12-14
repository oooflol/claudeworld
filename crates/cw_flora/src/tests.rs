//! Tests on the bundled species.

use crate::*;
use cw_core::glam::{IVec3, Vec3};
use cw_data::{MaterialRegistry, PlantMorphology, PlantRegistry};
use cw_voxel::Voxel;
use std::collections::BTreeSet;

const ARCHETYPES: [&str; 6] = ["oak", "conifer", "birch", "willow", "berry_bush", "fern"];

/// Every bundled species that has a morphology (the 8 originals and the Stage 3 catalog).
const ALL_MORPHOLOGIES: [&str; 18] = [
    "oak",
    "conifer",
    "meadow_grass",
    "wildflower",
    "berry_bush",
    "birch",
    "willow",
    "fern",
    "scots_pine",
    "larch",
    "krummholz_pine",
    "beech",
    "aspen",
    "alder",
    "hazel",
    "juniper",
    "heather",
    "reed",
];

struct Fixture {
    plants: PlantRegistry,
    mats: MaterialRegistry,
}

fn fixture() -> Fixture {
    let mats = MaterialRegistry::load_bundled().expect("materials");
    let plants = PlantRegistry::load_bundled(&mats).expect("plants");
    Fixture { plants, mats }
}

impl Fixture {
    fn morph(&self, name: &str) -> PlantMorphology {
        let id = self.plants.id_of(name).expect(name);
        self.plants
            .get(id)
            .expect("species")
            .morphology
            .clone()
            .expect("morphology")
    }

    fn materials(&self, name: &str) -> PlantMaterials {
        let id = self.plants.id_of(name).expect(name);
        PlantMaterials::resolve(self.plants.get(id).expect("species"), &self.mats).expect("mats")
    }

    fn build(&self, name: &str, t: f32, env: EnvFactors) -> (PlantSkeleton, Vec<(IVec3, Voxel)>) {
        let m = self.morph(name);
        let skel = generate_skeleton(&m, 7, t, env);
        let vox = voxelize(&m, &skel, self.materials(name), 7, t);
        (skel, vox)
    }
}

fn extent(vox: &[(IVec3, Voxel)]) -> (IVec3, IVec3) {
    let lo = vox.iter().fold(IVec3::MAX, |a, (p, _)| a.min(*p));
    let hi = vox.iter().fold(IVec3::MIN, |a, (p, _)| a.max(*p));
    (lo, hi)
}

fn width_over_height(vox: &[(IVec3, Voxel)]) -> f32 {
    let (lo, hi) = extent(vox);
    let d = hi - lo + IVec3::ONE;
    d.x.max(d.z) as f32 / d.y as f32
}

#[test]
fn same_inputs_give_the_same_voxels() {
    let f = fixture();
    for name in ALL_MORPHOLOGIES {
        let env = EnvFactors {
            crowding: 0.3,
            wind_m_s: [2.0, 1.0],
            ..EnvFactors::default()
        };
        assert_eq!(
            f.build(name, 0.8, env).1,
            f.build(name, 0.8, env).1,
            "{name}"
        );
    }
}

#[test]
fn pipe_model_radii_never_grow_towards_the_tips() {
    let f = fixture();
    for name in ALL_MORPHOLOGIES {
        let (skel, _) = f.build(name, 0.95, EnvFactors::default());
        for (i, s) in skel.segments.iter().enumerate() {
            assert!(s.r0_m >= s.r1_m && s.r1_m > 0.0, "{name} segment {i}");
        }
        // A child starts where its parent ends and is never thicker than it.
        for (i, s) in skel.segments.iter().enumerate() {
            let parent = skel.segments[..i]
                .iter()
                .rev()
                .find(|p| p.end_m.distance(s.start_m) < 1e-4);
            if let Some(p) = parent {
                assert!(
                    p.r1_m + 1e-5 >= s.r0_m || s.order > p.order,
                    "{name} segment {i}"
                );
            } else {
                assert!(
                    i == 0 || s.start_m == Vec3::ZERO,
                    "{name} segment {i} is detached"
                );
            }
        }
    }
}

#[test]
fn older_plants_have_more_voxels() {
    let f = fixture();
    for name in ALL_MORPHOLOGIES {
        let count = |t| f.build(name, t, EnvFactors::default()).1.len();
        let (a, b, c) = (count(0.25), count(0.5), count(0.95));
        assert!(a < b && b < c, "{name}: {a} {b} {c}");
    }
}

#[test]
fn crowding_lifts_the_crown_and_narrows_it() {
    let f = fixture();
    let open = f.build("oak", 0.95, EnvFactors::default());
    let crowded = f.build(
        "oak",
        0.95,
        EnvFactors {
            crowding: 0.85,
            ..EnvFactors::default()
        },
    );
    assert!(crowded.0.crown_base_m > open.0.crown_base_m + 1.0);
    assert!(width_over_height(&crowded.1) < 0.8 * width_over_height(&open.1));
}

#[test]
fn wind_pushes_the_foliage_downwind() {
    let f = fixture();
    let foliage = f.materials("oak").foliage;
    let mean_x = |env| {
        let v = f.build("oak", 0.9, env).1;
        let xs: Vec<f32> = v
            .iter()
            .filter(|(_, m)| *m == foliage)
            .map(|(p, _)| p.x as f32)
            .collect();
        xs.iter().sum::<f32>() / xs.len() as f32
    };
    let calm = mean_x(EnvFactors::default());
    let windy = mean_x(EnvFactors {
        wind_m_s: [8.0, 0.0],
        ..EnvFactors::default()
    });
    assert!(windy > calm + 3.0, "calm {calm}, windy {windy}");
}

#[test]
fn plant_and_wood_are_six_connected_from_the_base() {
    const FACES: [[i32; 3]; 6] = [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ];
    let check_six_connected = |set: &BTreeSet<[i32; 3]>, label: &str| {
        assert!(set.contains(&[0, 0, 0]), "{label}: missing base");
        let mut seen = BTreeSet::from([[0, 0, 0]]);
        let mut stack = vec![[0, 0, 0]];
        while let Some(p) = stack.pop() {
            for d in FACES {
                let q = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
                if set.contains(&q) && seen.insert(q) {
                    stack.push(q);
                }
            }
        }
        assert_eq!(seen.len(), set.len(), "{label}: not 6-connected");
    };

    let f = fixture();
    for name in ALL_MORPHOLOGIES {
        let m = f.morph(name);
        let wood = Voxel::from_material(f.mats.id_of("oak_wood").expect("oak_wood"));
        let mats = PlantMaterials {
            trunk: Some(wood),
            ..f.materials(name)
        };
        let env = EnvFactors {
            slope: [0.3, 0.1],
            wind_m_s: [3.0, 0.0],
            ..EnvFactors::default()
        };
        for t in [0.3, 0.95] {
            let skel = generate_skeleton(&m, 3, t, env);
            let all = voxelize(&m, &skel, mats, 3, t);
            let wood_set: BTreeSet<[i32; 3]> = all
                .iter()
                .filter(|(_, v)| *v == wood)
                .map(|(p, _)| p.to_array())
                .collect();
            let all_set: BTreeSet<[i32; 3]> = all.iter().map(|(p, _)| p.to_array()).collect();
            check_six_connected(&wood_set, &format!("{name} t={t} wood"));
            check_six_connected(&all_set, &format!("{name} t={t} all"));
        }
    }
}

#[test]
fn archetypes_are_non_empty_and_distinct() {
    let f = fixture();
    let shapes: Vec<(f32, f32, usize)> = ARCHETYPES
        .iter()
        .map(|name| {
            let (_, v) = f.build(name, 0.95, EnvFactors::default());
            assert!(!v.is_empty(), "{name}");
            let (lo, hi) = extent(&v);
            let d = hi - lo + IVec3::ONE;
            let fill = v.len() as f32 / (d.x * d.y * d.z) as f32;
            println!(
                "{name}: {d} voxels {} fill {fill:.3} w/h {:.2}",
                v.len(),
                width_over_height(&v)
            );
            (width_over_height(&v), fill, d.y as usize)
        })
        .collect();
    for i in 0..shapes.len() {
        for j in i + 1..shapes.len() {
            let (a, b) = (shapes[i], shapes[j]);
            let differs = (a.0 - b.0).abs() > 0.08 * a.0.max(b.0)
                || (a.1 - b.1).abs() > 0.1 * a.1.max(b.1)
                || (a.2 as f32 - b.2 as f32).abs() > 0.1 * a.2.max(b.2) as f32;
            assert!(
                differs,
                "{} and {} look alike",
                ARCHETYPES[i], ARCHETYPES[j]
            );
        }
    }
}
