//! Granular matter landing in a pond: the water is pushed aside, never overwritten.
#![allow(clippy::expect_used)]

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent};
use cw_sim_fluid3d::{Fluid3d, Fluid3dConfig};
use cw_sim_granular::Granular;
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

#[test]
fn sand_poured_into_a_pond_displaces_the_water_and_loses_none() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(p(-64, 0, -64), p(64, 128, 64)));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let sand_id = reg.id_of("sand").expect("sand");
    let water = Voxel::from_material(reg.id_of("water").expect("water"));
    world.fill_box(p(-64, 0, -64), p(64, 10, 64), granite);
    // A basin 40 x 40 with walls, 20 voxels of water in it.
    world.fill_box(p(-21, 10, -21), p(21, 50, -20), granite);
    world.fill_box(p(-21, 10, 20), p(21, 50, 21), granite);
    world.fill_box(p(-21, 10, -21), p(-20, 50, 21), granite);
    world.fill_box(p(20, 10, -21), p(21, 50, 21), granite);
    world.fill_box(p(-20, 10, -20), p(20, 30, 20), water.with_aux(255));
    let water_id = water.material();
    let water_fill = |w: &VoxelWorld| -> u64 {
        let mut total = 0;
        for z in -30..30 {
            for y in 0..128 {
                for x in -30..30 {
                    let v = w.get(p(x, y, z));
                    if v.material() == water_id {
                        total += u64::from(if v.aux() == 0 { 255 } else { v.aux() });
                    }
                }
            }
        }
        total
    };
    let sand_voxels = |w: &VoxelWorld| -> u64 {
        let mut n = 0;
        for z in -30..30 {
            for y in 0..128 {
                for x in -30..30 {
                    if w.get(p(x, y, z)).material() == sand_id {
                        n += 1;
                    }
                }
            }
        }
        n
    };
    let granular = Granular::new();
    let gh = granular.handle();
    let (fluid, fh) = Fluid3d::new(Fluid3dConfig {
        check_conservation: true,
        ..Fluid3dConfig::default()
    });
    let mut sim = Sim::new(7);
    sim.add_subsystem(Box::new(granular), 1);
    sim.add_subsystem(Box::new(fluid), 1);
    let before = water_fill(&world);
    assert_eq!(before, 40 * 40 * 20 * 255);
    let density = f64::from(reg.get(sand_id).expect("sand").density_kg_m3);
    // Two voxels of sand per tick for 60 ticks, released 1 m above the surface.
    let rate_g_s = (2.0 * density * 1e-3 / 0.05 * 1e3).round() as u32;
    sim.emit(SimEvent::PourStream {
        x_mm: 0,
        y_mm: 4_000,
        z_mm: 0,
        material: sand_id,
        rate_g_s,
        duration_ticks: 60,
    });
    for t in 0..500 {
        sim.tick(&mut world, &reg);
        assert_eq!(water_fill(&world), before, "tick {t}: water changed");
        let st = gh.stats();
        let poured = st.poured_voxels_total;
        assert_eq!(
            sand_voxels(&world) + st.grains as u64,
            poured,
            "tick {t}: sand is neither created nor lost"
        );
    }
    assert!(sand_voxels(&world) >= 100, "the sand arrived");
    assert_eq!(fh.stats().conservation_violations, 0);
}
