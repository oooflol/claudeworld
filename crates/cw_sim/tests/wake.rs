//! Wake policies: which edits wake which chunks for which subsystem.
#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimContext, Subsystem, WakePolicy};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

fn vox(m: u16) -> Voxel {
    Voxel::from_material(MaterialId(m))
}

fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-256, -256, -256),
        VoxelPos::new(256, 256, 256),
    ));
    for x in -3..3 {
        for y in -3..3 {
            for z in -3..3 {
                w.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    w
}

/// Never settles, so the awake set shows exactly what was woken.
struct Probe(WakePolicy);

impl Subsystem for Probe {
    fn name(&self) -> &str {
        "probe"
    }
    fn tick(&mut self, _ctx: &mut SimContext<'_>) {}
    fn wake_policy(&self) -> WakePolicy {
        self.0
    }
}

fn awake_after(policy: WakePolicy, edit: impl FnOnce(&mut VoxelWorld)) -> Vec<ChunkPos> {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut w = world();
    let mut sim = Sim::new(1);
    sim.add_subsystem(Box::new(Probe(policy)), 1);
    sim.tick(&mut w, &reg);
    edit(&mut w);
    sim.tick(&mut w, &reg);
    sim.active().sorted()
}

const NEAR: WakePolicy = WakePolicy {
    reach_voxels: 4,
    own_reach_voxels: 4,
    on_value_changes: false,
};

#[test]
fn interior_edit_wakes_one_chunk_border_edit_wakes_the_neighbour() {
    let interior = awake_after(NEAR, |w| {
        w.set(VoxelPos::new(16, 16, 16), vox(1));
    });
    assert_eq!(interior, vec![ChunkPos::new(0, 0, 0)]);

    let border = awake_after(NEAR, |w| {
        w.set(VoxelPos::new(31, 16, 16), vox(1));
    });
    assert_eq!(border, vec![ChunkPos::new(0, 0, 0), ChunkPos::new(1, 0, 0)]);

    let corner = awake_after(NEAR, |w| {
        w.set(VoxelPos::new(0, 0, 0), vox(1));
    });
    assert_eq!(corner.len(), 8);

    let all = awake_after(WakePolicy::ALL, |w| {
        w.set(VoxelPos::new(16, 16, 16), vox(1));
    });
    assert_eq!(all.len(), 27);
}

#[test]
fn material_unchanged_edit_wakes_nothing_unless_the_subsystem_asks() {
    let aux_edit = |w: &mut VoxelWorld| {
        w.set(VoxelPos::new(31, 16, 16), vox(2));
        // Consume the material change; the edit under test comes after the first tick.
    };
    let reg = MaterialRegistry::load_bundled().expect("materials");
    for (on_value, expect_awake) in [(false, 0), (true, 2)] {
        let mut w = world();
        let mut sim = Sim::new(1);
        sim.add_subsystem(
            Box::new(Probe(WakePolicy {
                on_value_changes: on_value,
                ..NEAR
            })),
            1,
        );
        aux_edit(&mut w);
        sim.tick(&mut w, &reg);
        // Let everything go to sleep by dropping the awake set: use a fresh sim on the same world.
        let mut sim = Sim::new(1);
        sim.add_subsystem(
            Box::new(Probe(WakePolicy {
                on_value_changes: on_value,
                ..NEAR
            })),
            1,
        );
        let _ = w.take_edit_log();
        w.set(VoxelPos::new(31, 16, 16), vox(2).with_aux(7));
        sim.tick(&mut w, &reg);
        assert_eq!(
            sim.active().len(),
            expect_awake,
            "on_value_changes={on_value}"
        );
    }
}
