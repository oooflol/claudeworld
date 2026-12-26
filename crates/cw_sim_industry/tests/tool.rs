//! Shape checks of the tool compiler.

use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_sim_industry::{
    Blueprint, CompiledTool, MicroGrid, TOOL_CELL_M, ToolArchetype, best_conductor, best_handle,
    compile_tool, hardest_rock, toughest_rock,
};

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
fn registry() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
fn built(bp: Blueprint, reg: &MaterialRegistry) -> (MicroGrid, CompiledTool) {
    let grid = bp.build(reg).expect("grid");
    let tool = compile_tool(&grid, reg).expect("tool");
    (grid, tool)
}

type Box3 = ((u8, u8, u8), (u8, u8, u8));

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
fn shape(reg: &MaterialRegistry, boxes: &[(Box3, MaterialId)]) -> CompiledTool {
    let mut g = MicroGrid::new(TOOL_CELL_M).expect("grid");
    for ((lo, hi), m) in boxes {
        g.fill_box(*lo, *hi, Some(*m));
    }
    compile_tool(&g, reg).expect("tool")
}

/// The grid with every `from` cell made of `to`.
fn recast(grid: &MicroGrid, from: MaterialId, to: MaterialId) -> MicroGrid {
    let mut out = grid.clone();
    for (i, _) in grid
        .cells()
        .iter()
        .enumerate()
        .filter(|(_, c)| **c == Some(from))
    {
        let _ = out.set(cw_sim_industry::cell_pos(i), Some(to));
    }
    out
}

#[test]
fn the_knapped_axe_is_a_sharp_axe() {
    let reg = registry();
    let (grid, t) = built(Blueprint::KnappedAxe, &reg);
    assert_eq!(t.archetype, ToolArchetype::Axe, "{t:?}");
    assert!(t.sharpness > 0.75 && t.wood_mult > t.rock_mult, "{t:?}");
    assert!(t.pointiness < 0.3 && t.has_handle, "{t:?}");
    assert!((0.6..1.2).contains(&t.mass_kg), "{t:?}");
    // The black box of the same grid has the same mass.
    assert!((f64::from(t.mass_kg) - grid.total_mass_kg(&reg)).abs() < 1e-4);
}

#[test]
fn the_stone_pick_is_a_pointed_pick() {
    let reg = registry();
    let (_, t) = built(Blueprint::StonePick, &reg);
    assert_eq!(t.archetype, ToolArchetype::Pick, "{t:?}");
    assert!(t.pointiness > 0.65 && t.rock_mult > t.wood_mult, "{t:?}");
    assert_eq!(t.head_material, hardest_rock(&reg).expect("rock"));
    // Keen enough to work the rock it is made of.
    let mohs = reg.get(t.head_material).and_then(|m| m.hardness_mohs);
    assert_eq!(Some(t.effective_hardness), mohs);
}

#[test]
fn the_metal_blade_outlasts_stone() {
    let reg = registry();
    let (_, metal) = built(Blueprint::MetalBlade, &reg);
    let (_, stone) = built(Blueprint::KnappedAxe, &reg);
    assert_eq!(metal.archetype, ToolArchetype::Axe, "{metal:?}");
    assert!(metal.sharpness > 0.75, "{metal:?}");
    assert!(
        metal.durability_j > stone.durability_j,
        "{metal:?} {stone:?}"
    );
}

#[test]
fn a_broad_thin_scoop_is_a_shovel() {
    let reg = registry();
    let (wood, metal) = (
        best_handle(&reg).expect("wood"),
        best_conductor(&reg).expect("metal"),
    );
    let blade = [
        (((10, 0, 15), (20, 11, 16)), metal),
        // The raised sides.
        (((9, 0, 15), (10, 11, 18)), metal),
        (((20, 0, 15), (21, 11, 18)), metal),
    ];
    let scoop = shape(&reg, &blade);
    assert_eq!(scoop.archetype, ToolArchetype::Shovel, "{scoop:?}");
    let mut hafted = blade.to_vec();
    hafted.push((((14, 10, 16), (16, 31, 18)), wood));
    let shovel = shape(&reg, &hafted);
    assert_eq!(shovel.archetype, ToolArchetype::Shovel, "{shovel:?}");
    assert!(shovel.soil_mult > 1.0 && shovel.soil_mult > shovel.rock_mult);
    assert!(shovel.dig_rate_kg_s > scoop.dig_rate_kg_s);
    // Wood alone makes one too.
    let wooden = hafted.iter().map(|(b, _)| (*b, wood)).take(3);
    assert_eq!(
        shape(&reg, &wooden.collect::<Vec<_>>()).archetype,
        ToolArchetype::Shovel
    );
}

#[test]
fn the_wooden_shovel_digs_soil_and_is_wood_alone() {
    let reg = registry();
    let (grid, t) = built(Blueprint::WoodenShovel, &reg);
    assert_eq!(t.archetype, ToolArchetype::Shovel, "{t:?}");
    assert!(t.soil_mult > 1.5 && t.soil_mult > t.rock_mult, "{t:?}");
    assert!(
        (0.1..1.5).contains(&t.mass_kg) && t.durability_j > 0.0,
        "{t:?}"
    );
    let wood = best_handle(&reg).expect("wood");
    assert!(grid.cells().iter().flatten().all(|m| *m == wood));
}

#[test]
fn blunt_things_are_blunt() {
    let reg = registry();
    let stone = toughest_rock(&reg).expect("rock");
    let wood = best_handle(&reg).expect("wood");
    let (_, axe) = built(Blueprint::KnappedAxe, &reg);
    let block = (((10, 10, 10), (18, 18, 18)), stone);
    let cube = shape(&reg, &[block]);
    assert_eq!(cube.archetype, ToolArchetype::Unshaped, "{cube:?}");
    assert!((0.1..0.35).contains(&cube.sharpness) && cube.sharpness < axe.sharpness);
    assert!(cube.effective_hardness < axe.effective_hardness);
    let hammer = shape(&reg, &[block, (((13, 0, 13), (15, 12, 15)), wood)]);
    assert_eq!(hammer.archetype, ToolArchetype::Hammer, "{hammer:?}");
    assert!(hammer.sharpness < 0.35);
    // A single voxel left standing on a face is no edge.
    let burr = shape(&reg, &[block, (((13, 18, 13), (14, 19, 14)), stone)]);
    assert_eq!(burr.archetype, ToolArchetype::Unshaped, "{burr:?}");
    let (_, blank) = built(Blueprint::RawStoneBlank, &reg);
    assert_eq!(blank.archetype, ToolArchetype::Unshaped, "{blank:?}");
    // Nor is a chip a tool.
    let chip = shape(&reg, &[(((3, 3, 3), (6, 4, 4)), stone)]);
    assert_eq!(chip.archetype, ToolArchetype::Unshaped);
}

#[test]
fn a_blade_in_line_with_its_handle_is_a_knife() {
    let reg = registry();
    let metal = best_conductor(&reg).expect("metal");
    let wood = best_handle(&reg).expect("wood");
    let t = shape(
        &reg,
        &[
            (((10, 14, 15), (24, 15, 16)), metal),
            (((10, 15, 15), (24, 18, 17)), metal),
            (((2, 14, 15), (10, 18, 17)), wood),
        ],
    );
    assert_eq!(t.archetype, ToolArchetype::Knife, "{t:?}");
}

#[test]
fn every_axis_reads_the_same() {
    let reg = registry();
    let (grid, t) = built(Blueprint::KnappedAxe, &reg);
    let mut turned = MicroGrid::new(TOOL_CELL_M).expect("grid");
    for (i, c) in grid.cells().iter().enumerate() {
        let (x, y, z) = cw_sim_industry::cell_pos(i);
        turned.set((31 - z, 31 - x, y), *c).expect("cell");
    }
    let u = compile_tool(&turned, &reg).expect("tool");
    assert_eq!(u, t);
}

#[test]
fn a_harder_head_bites_harder() {
    let reg = registry();
    let (grid, t) = built(Blueprint::KnappedAxe, &reg);
    let mut rocks: Vec<(f32, MaterialId)> = reg
        .iter()
        .filter(|(_, m)| m.tags.iter().any(|t| t == "rock"))
        .filter_map(|(id, m)| Some((m.hardness_mohs?, id)))
        .collect();
    rocks.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut last = (0.0, 0.0);
    for (mohs, id) in rocks {
        let r = compile_tool(&recast(&grid, t.head_material, id), &reg).expect("tool");
        assert_eq!((r.head_material, r.sharpness), (id, t.sharpness));
        if mohs > last.0 {
            assert!(r.effective_hardness > last.1, "{r:?}");
        } else {
            assert_eq!(r.effective_hardness, last.1);
        }
        last = (mohs, r.effective_hardness);
    }
    assert!(last.0 > 0.0);
}

#[test]
fn floating_chips_are_counted_and_weigh_nothing() {
    let reg = registry();
    let (mut grid, t) = built(Blueprint::KnappedAxe, &reg);
    let stone = Some(t.head_material);
    grid.set((30, 1, 1), stone).expect("cell");
    // Diagonal neighbours do not hold together.
    grid.set((29, 2, 1), stone).expect("cell");
    let chipped = compile_tool(&grid, &reg).expect("tool");
    assert_eq!(chipped.disconnected_voxels, 2);
    let same = CompiledTool {
        disconnected_voxels: 0,
        ..chipped
    };
    assert_eq!(same, t);
    assert_eq!(
        t.materials.iter().map(|m| m.voxels).sum::<u32>(),
        t.voxel_count
    );
}

#[test]
fn a_thinner_neck_breaks_sooner() {
    let reg = registry();
    let (mut grid, t) = built(Blueprint::KnappedAxe, &reg);
    grid.fill_box((9, 17, 14), (12, 18, 16), None);
    let notched = compile_tool(&grid, &reg).expect("tool");
    assert!(notched.durability_j < 0.6 * t.durability_j);
}

#[test]
fn circuits_are_not_tools_and_nothing_is_nothing() {
    let reg = registry();
    for bp in Blueprint::CIRCUITS {
        let (_, t) = built(bp, &reg);
        assert_eq!(t.archetype, ToolArchetype::Unshaped, "{bp:?} {t:?}");
    }
    assert_eq!(compile_tool(&MicroGrid::default(), &reg), None);
}

#[test]
fn compiling_twice_is_bit_identical() {
    let reg = registry();
    for bp in Blueprint::ALL {
        let grid = bp.build(&reg).expect("grid");
        let bits = |t: CompiledTool| {
            let floats = [
                t.mass_kg,
                t.sharpness,
                t.pointiness,
                t.blade_area_share,
                t.effective_hardness,
                t.dig_rate_kg_s,
                t.durability_j,
            ];
            (floats.map(f32::to_bits), t)
        };
        let first = compile_tool(&grid, &reg).map(bits);
        for _ in 0..5 {
            assert_eq!(compile_tool(&grid, &reg).map(bits), first);
        }
        assert!(first.is_some_and(|(_, t)| t.disconnected_voxels == 0));
    }
}

/// `cargo test --release -p cw_sim_industry --test tool -- --ignored --nocapture`
#[test]
#[ignore = "timing"]
fn bench_compile_tool() {
    let reg = registry();
    let stone = toughest_rock(&reg).expect("rock");
    let mut full = MicroGrid::new(TOOL_CELL_M).expect("grid");
    full.fill_box((0, 0, 0), (32, 32, 32), Some(stone));
    let axe = Blueprint::KnappedAxe.build(&reg).expect("grid");
    for (name, grid) in [("axe", axe), ("full block", full)] {
        let started = std::time::Instant::now();
        for _ in 0..200 {
            std::hint::black_box(compile_tool(&grid, &reg));
        }
        println!("{name}: {:.1} us", started.elapsed().as_secs_f64() * 5e3);
    }
    for bp in Blueprint::TOOLS {
        println!("{bp:?}: {:?}", built(bp, &reg).1);
    }
}
