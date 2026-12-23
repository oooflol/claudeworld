//! Physical scatter props (ADR 0009): placed from the plan, stamped into the voxels.

#![allow(clippy::expect_used)]

use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::ChunkPos;
use cw_core::glam::{IVec3, UVec3};
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::{Chunk, ChunkSource, Voxel};
use cw_worldgen::{PlanChunkSource, PropSpawn, WorldConfig, WorldPlan, WorldgenData};
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

struct Fixture {
    registry: MaterialRegistry,
    source: PlanChunkSource,
}

fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let data = WorldgenData::load_bundled(&registry).expect("data");
        let cfg = WorldConfig {
            seed: 7,
            size_m: (1536.0, 1536.0),
            ..WorldConfig::default()
        };
        let plan = Arc::new(WorldPlan::generate(&cfg, &registry, &data).expect("plan"));
        let source = PlanChunkSource::new(plan, &registry, &data).expect("source");
        Fixture { registry, source }
    })
}

/// Props of every third chunk column across the island (about a ninth of 1.2 km x 1.2 km).
fn props_in_block() -> Vec<PropSpawn> {
    let f = fixture();
    let mut out = Vec::new();
    for cz in (60..420).step_by(3) {
        for cx in (60..420).step_by(3) {
            out.extend(f.source.props_in_chunk(cx, cz));
        }
    }
    out
}

/// Voxel reader over generated chunks.
struct Voxels<'a> {
    source: &'a PlanChunkSource,
    chunks: BTreeMap<ChunkPos, Option<Chunk>>,
}

impl Voxels<'_> {
    fn get(&mut self, c: IVec3) -> Voxel {
        let pos = ChunkPos::new(
            c.x.div_euclid(CHUNK_SIZE),
            c.y.div_euclid(CHUNK_SIZE),
            c.z.div_euclid(CHUNK_SIZE),
        );
        let source = self.source;
        let chunk = self
            .chunks
            .entry(pos)
            .or_insert_with(|| source.generate_chunk(pos));
        match chunk {
            None => Voxel::AIR,
            Some(ch) => ch.get(UVec3::new(
                c.x.rem_euclid(CHUNK_SIZE) as u32,
                c.y.rem_euclid(CHUNK_SIZE) as u32,
                c.z.rem_euclid(CHUNK_SIZE) as u32,
            )),
        }
    }
}

#[test]
fn physical_props_are_placed_deterministically_from_the_plan() {
    let a = props_in_block();
    assert!(
        a.len() > 20,
        "only {} physical props in the sample",
        a.len()
    );
    assert_eq!(a, props_in_block());
    for p in &a {
        assert!(p.stamp.scale >= cw_data::MIN_PHYSICAL_SCALE);
        let (lo, hi) = p.cell_bounds();
        assert!(lo.cmplt(hi).all());
        // Sunk into the ground: the lowest inside cells are at or below the ground row.
        assert!(lo.y <= p.ground_j, "{p:?}");
    }
}

#[test]
fn stamped_props_are_intact_in_the_generated_voxels_across_chunk_borders() {
    let f = fixture();
    let props = props_in_block();
    let mut voxels = Voxels {
        source: &f.source,
        chunks: BTreeMap::new(),
    };
    let mut crossing = 0;
    for p in props.iter().take(40) {
        let cells = p.stamp.cells();
        assert!(cells.len() > 8, "{} cells", cells.len());
        let chunks: std::collections::BTreeSet<[i32; 3]> = cells
            .iter()
            .map(|c| c.div_euclid(IVec3::splat(CHUNK_SIZE)).to_array())
            .collect();
        if chunks.len() > 1 {
            crossing += 1;
        }
        let mut above = 0;
        for &c in &cells {
            let v = voxels.get(c);
            let phase = f.registry.get(v.material()).map(|m| m.phase);
            assert!(
                matches!(phase, Some(Phase::Solid | Phase::Granular)),
                "cell {c} of {p:?} is {phase:?}"
            );
            if c.y > p.ground_j {
                above += 1;
                assert_eq!(v.material(), p.material, "cell {c} above the ground");
            }
        }
        assert!(above > 0, "a boulder shows above the ground");
    }
    assert!(crossing > 0, "no prop crossed a chunk border in the sample");
}
