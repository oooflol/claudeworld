//! Debris that comes to rest in water pushes it aside (the M3 debt closed by M4 task D).
#![allow(clippy::expect_used)]

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent, VoxelBox};
use cw_sim_structural::{Structural, StructuralConfig, StructuralView};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

const GROUND_TOP: i32 = 50;

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

struct Scene {
    world: VoxelWorld,
    sim: Sim,
    reg: MaterialRegistry,
    view: StructuralView,
}

impl Scene {
    fn new() -> Scene {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let mut world = VoxelWorld::new(VoxelBounds::new(p(-256, 0, -256), p(256, 400, 256)));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(p(-200, 0, -200), p(200, GROUND_TOP, 200), granite);
        let (structural, view) = Structural::with_config(StructuralConfig::default());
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

    fn tick(&mut self) {
        self.sim.tick(&mut self.world, &self.reg);
    }

    /// Fill (1/255 voxels) of all water voxels around the scenery.
    fn water_fill(&self) -> u64 {
        let water = self.mat("water").material();
        let mut total = 0;
        for z in -60..100 {
            for y in 0..160 {
                for x in -60..100 {
                    let v = self.world.get(p(x, y, z));
                    if v.material() == water {
                        total += u64::from(if v.aux() == 0 { 255 } else { v.aux() });
                    }
                }
            }
        }
        total
    }
}

#[test]
fn debris_landing_in_a_pond_displaces_the_water() {
    let mut s = Scene::new();
    let granite = s.mat("granite");
    // A pond 60 x 60 voxels, 12 voxels deep with a partly full top layer, in a basin.
    s.world.fill_box(
        p(-31, GROUND_TOP, -31),
        p(31, GROUND_TOP + 40, -30),
        granite,
    );
    s.world
        .fill_box(p(-31, GROUND_TOP, 30), p(31, GROUND_TOP + 40, 31), granite);
    s.world.fill_box(
        p(-31, GROUND_TOP, -31),
        p(-30, GROUND_TOP + 40, 31),
        granite,
    );
    s.world
        .fill_box(p(30, GROUND_TOP, -31), p(31, GROUND_TOP + 40, 31), granite);
    let water = s.mat("water");
    s.world.fill_box(
        p(-30, GROUND_TOP, -30),
        p(30, GROUND_TOP + 12, 30),
        water.with_aux(255),
    );
    s.world.fill_box(
        p(-30, GROUND_TOP + 12, -30),
        p(30, GROUND_TOP + 13, 30),
        water.with_aux(100),
    );
    let before = s.water_fill();
    assert_eq!(before, 60 * 60 * (12 * 255 + 100));
    // A 10 x 10 x 10 block of limestone floating above the pond.
    let lime = s.mat("limestone");
    s.world.fill_box(p(-5, 90, -5), p(5, 100, 5), lime);
    s.sim.emit(SimEvent::VoxelsAdded {
        region: VoxelBox::new(p(-5, 90, -5), p(5, 100, 5)),
    });
    let mut landed = false;
    for _ in 0..800 {
        s.tick();
        let st = s.view.stats();
        assert_eq!(
            s.water_fill(),
            before,
            "water is never created or destroyed"
        );
        if st.detached_voxels_total > 0 && st.bodies == 0 {
            landed = true;
            break;
        }
    }
    assert!(landed, "the block comes to rest and is written back");
    let st = s.view.stats();
    assert_eq!(st.detached_voxels_total, st.revoxelised_voxels_total);
    assert!(
        st.displaced_fill_total > 0,
        "the block landed in the water: {st:?}"
    );
    // The block is whole in the world.
    let id = lime.material();
    let mut n = 0;
    for z in -30..30 {
        for y in GROUND_TOP..110 {
            for x in -30..30 {
                if s.world.get(p(x, y, z)).material() == id {
                    n += 1;
                }
            }
        }
    }
    assert_eq!(n, 1000);
    assert!(s.sim.check_invariants(&s.world).is_empty());
}
