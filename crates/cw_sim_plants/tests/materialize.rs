//! Voxel materialisation of the plants: stages, exact mass, chopping, picking, fire.

#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, PlantRegistry, SpeciesId};
use cw_sim_plants::soil::{K, N, P};
use cw_sim_plants::{Cell, Environment, Moisture, PlantLayer, PlantsConfig, SoilColumn};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

struct Fixture {
    layer: PlantLayer,
    world: VoxelWorld,
    materials: Arc<MaterialRegistry>,
    reg: Arc<PlantRegistry>,
}

fn rich() -> SoilColumn {
    SoilColumn {
        available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
        organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
    }
}

/// Loam up to y = -1, air above, all chunks loaded.
fn world(materials: &MaterialRegistry) -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(64, 256, 64),
    ));
    for x in -2..2 {
        for y in -2..8 {
            for z in -2..2 {
                w.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    let loam = materials.id_of("loam").expect("loam");
    w.fill_box(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(64, 0, 64),
        Voxel::from_material(loam),
    );
    w
}

fn fixture() -> Fixture {
    let materials = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
    let reg = Arc::new(PlantRegistry::load_bundled(&materials).expect("plants"));
    let mut layer = PlantLayer::new(
        Arc::clone(&reg),
        PlantsConfig {
            period_ticks: 1,
            time_factor: 0.002 * 86_400.0 / 0.05,
            ..PlantsConfig::default()
        },
    );
    layer
        .set_materials(Arc::clone(&materials))
        .expect("materials attach");
    let w = world(&materials);
    Fixture {
        layer,
        world: w,
        materials,
        reg,
    }
}

impl Fixture {
    fn species(&self, name: &str) -> SpeciesId {
        self.reg.id_of(name).expect("species")
    }

    fn mat(&self, name: &str) -> MaterialId {
        self.materials.id_of(name).expect("material")
    }

    /// Rich soil in every cell of `cells` (a square from the origin).
    fn rich_block(&mut self, side: i32) -> Vec<Cell> {
        let mut cells = Vec::new();
        for z in 0..side {
            for x in 0..side {
                assert!(self.layer.add_column((x, z), rich()));
                cells.push((x, z));
            }
        }
        cells
    }

    fn plant_all(&mut self, cells: &[Cell], sp: SpeciesId, mg: u64) {
        for &c in cells {
            self.layer.plant(c, sp, mg);
        }
    }

    fn materialize(&mut self) {
        self.layer.materialize_all(&mut self.world);
        let v = self.layer.check();
        assert!(v.is_empty(), "ledger: {v:?}");
    }

    fn voxels_of(&self, m: MaterialId) -> Vec<VoxelPos> {
        let mut out = Vec::new();
        for z in -8..40 {
            for y in -2..256 {
                for x in -8..40 {
                    let p = VoxelPos::new(x, y, z);
                    if self.world.get(p).material() == m && m.index() != 0 {
                        out.push(p);
                    }
                }
            }
        }
        out
    }

    /// The stands that carry voxels: `(cell, stage, placed voxels, placed mass)`.
    fn carriers(&self, sp: SpeciesId) -> Vec<(Cell, u8, usize, u64)> {
        self.layer
            .columns()
            .filter_map(|(cell, col)| {
                let s = col.stand(sp)?;
                (!s.placed().is_empty())
                    .then(|| (cell, s.stage(), s.placed().len(), s.placed_mass_mg()))
            })
            .collect()
    }
}

fn env() -> Environment<'static> {
    Environment {
        temperature_k: 290.0,
        light: 1.0,
        moisture: Moisture::Uniform(0.5),
    }
}

#[test]
fn a_tree_grows_through_its_stages_with_exact_books() {
    let mut f = fixture();
    let oak = f.species("oak");
    let wood = f.mat("oak_wood");
    let leaves = f.mat("foliage");
    let cells = f.rich_block(8);
    let mut stages = Vec::new();
    let mut last_voxels = 0;
    for _ in 0..40 {
        f.plant_all(&cells, oak, 60_000);
        f.materialize();
        let carriers = f.carriers(oak);
        assert!(carriers.len() <= 1, "one tree per block: {carriers:?}");
        if let Some(&(_, stage, n, mass)) = carriers.first() {
            let biomass = f.layer.biomass_mg(carriers[0].0, oak);
            assert!(mass <= biomass, "voxels account for more than the biomass");
            if stages.last() != Some(&stage) {
                stages.push(stage);
            }
            assert!(n >= last_voxels, "a growing tree never loses voxels");
            last_voxels = n;
        }
    }
    assert_eq!(stages, vec![1, 2, 3], "stages in order");
    let trunk = f.voxels_of(wood);
    let crown = f.voxels_of(leaves);
    assert!(trunk.len() >= 30, "mature trunk: {}", trunk.len());
    assert!(crown.len() >= 100, "mature crown: {}", crown.len());
    // The trunk stands on the ground: the lowest voxel is on the loam.
    let lowest = trunk.iter().min_by_key(|p| p.0.y).expect("trunk");
    assert_eq!(lowest.0.y, 0);
    assert_eq!(
        f.world
            .get(VoxelPos::new(lowest.0.x, -1, lowest.0.z))
            .material(),
        f.mat("loam")
    );
    // Every voxel the stand placed is in the world.
    let (cell, _, n, _) = f.carriers(oak)[0];
    let stand = f
        .layer
        .column(cell)
        .and_then(|c| c.stand(oak))
        .expect("stand");
    assert_eq!(stand.placed().len(), n);
    for p in stand.placed() {
        assert_ne!(
            f.world.get(VoxelPos::new(p.pos[0], p.pos[1], p.pos[2])),
            Voxel::AIR
        );
    }
}

#[test]
fn ground_cover_greens_bare_soil() {
    let mut f = fixture();
    let grass = f.species("meadow_grass");
    let blade = f.mat("grass");
    let cell: Cell = (0, 0);
    assert!(f.layer.add_column(cell, rich()));
    let mut counts = Vec::new();
    for _ in 0..30 {
        f.layer.plant(cell, grass, 4_000);
        f.materialize();
        let n = f.voxels_of(blade).len();
        if counts.last() != Some(&n) {
            counts.push(n);
        }
    }
    assert_eq!(*counts.last().expect("counts"), 4, "{counts:?}");
    assert!(counts.windows(2).all(|w| w[0] < w[1]), "{counts:?}");
    // Every blade voxel sits on the ground surface, inside the cell.
    for p in f.voxels_of(blade) {
        assert_eq!(p.0.y, 0);
        assert!((0..4).contains(&p.0.x) && (0..4).contains(&p.0.z));
        assert_eq!(
            f.world.get(VoxelPos::new(p.0.x, -1, p.0.z)).material(),
            f.mat("loam")
        );
    }
}

fn grown_tree() -> (Fixture, Cell, SpeciesId) {
    let mut f = fixture();
    let oak = f.species("oak");
    let cells = f.rich_block(8);
    for _ in 0..40 {
        f.plant_all(&cells, oak, 60_000);
        f.materialize();
    }
    let carriers = f.carriers(oak);
    assert_eq!(carriers.len(), 1);
    assert_eq!(carriers[0].1, 3);
    (f, carriers[0].0, oak)
}

#[test]
fn chopping_takes_the_mass_out_of_the_stand_and_closes_the_books() {
    let (mut f, cell, oak) = grown_tree();
    let before = f.layer.biomass_mg(cell, oak);
    let harvested0 = f.layer.ledger().harvested;
    // Chop the lowest four trunk voxels.
    let wood = f.mat("oak_wood");
    let stand = f
        .layer
        .column(cell)
        .and_then(|c| c.stand(oak))
        .expect("stand");
    let mut trunk: Vec<_> = stand
        .placed()
        .iter()
        .filter(|p| {
            f.world
                .get(VoxelPos::new(p.pos[0], p.pos[1], p.pos[2]))
                .material()
                == wood
        })
        .copied()
        .collect();
    trunk.sort_by_key(|p| p.pos[1]);
    let chopped: Vec<_> = trunk.into_iter().take(4).collect();
    let mass: u64 = chopped.iter().map(|p| p.mass_mg).sum();
    for p in &chopped {
        f.world
            .set(VoxelPos::new(p.pos[0], p.pos[1], p.pos[2]), Voxel::AIR);
    }
    f.materialize();
    let after = f.layer.biomass_mg(cell, oak);
    assert_eq!(
        before - after,
        mass,
        "exactly the mass of the chopped voxels"
    );
    let h = f.layer.ledger().harvested;
    assert!(h[N] > harvested0[N] && h[P] > harvested0[P] && h[K] > harvested0[K]);
    // The chopped voxels do not grow back.
    for _ in 0..5 {
        f.layer.plant(cell, oak, 20_000);
        f.materialize();
    }
    for p in &chopped {
        assert_eq!(
            f.world.get(VoxelPos::new(p.pos[0], p.pos[1], p.pos[2])),
            Voxel::AIR
        );
    }
}

#[test]
fn a_burnt_out_plant_dies_and_its_ash_feeds_the_soil() {
    let (mut f, cell, oak) = grown_tree();
    let ash = f.mat("ash");
    let soil0 = f.layer.column(cell).expect("column").soil;
    let ledger0 = *f.layer.ledger();
    let stand = f
        .layer
        .column(cell)
        .and_then(|c| c.stand(oak))
        .expect("stand");
    let total = stand.placed().len();
    let living: Vec<_> = stand.placed().to_vec();
    // A tenth burns: the tree survives.
    for p in living.iter().take(total / 10) {
        f.world.set(
            VoxelPos::new(p.pos[0], p.pos[1], p.pos[2]),
            Voxel::from_material(ash),
        );
    }
    f.materialize();
    assert!(f.layer.biomass_mg(cell, oak) > 0, "a scorched tree lives");
    // Then everything.
    for p in &living {
        f.world.set(
            VoxelPos::new(p.pos[0], p.pos[1], p.pos[2]),
            Voxel::from_material(ash),
        );
    }
    f.materialize();
    assert_eq!(f.layer.biomass_mg(cell, oak), 0, "burnt out");
    let soil = f.layer.column(cell).expect("column").soil;
    assert!(soil.available_ug[P] > soil0.available_ug[P]);
    assert!(soil.available_ug[K] > soil0.available_ug[K]);
    let l = f.layer.ledger();
    assert!(l.ash_in[K] > ledger0.ash_in[K]);
    assert!(l.co2_out[N] > ledger0.co2_out[N]);
    assert!(l.combusted[K] > 0);
    assert_eq!(f.layer.check(), Vec::<String>::new());
}

#[test]
fn picked_berries_grow_back_when_the_bush_has_grown() {
    let mut f = fixture();
    let bush = f.species("berry_bush");
    let berries = f.mat("berries");
    let cells = f.rich_block(2);
    for _ in 0..12 {
        f.plant_all(&cells, bush, 40_000);
        f.materialize();
    }
    let carriers = f.carriers(bush);
    assert_eq!(carriers.len(), 1);
    assert_eq!(carriers[0].1, 3);
    let cell = carriers[0].0;
    let fruit = f.voxels_of(berries);
    let n_fruit = fruit.len();
    assert!(n_fruit > 0, "a grown bush bears fruit");
    for p in &fruit {
        f.world.set(*p, Voxel::AIR);
    }
    let before = f.layer.biomass_mg(cell, bush);
    f.materialize();
    let after = f.layer.biomass_mg(cell, bush);
    assert!(after < before, "picking takes biomass");
    assert!(f.voxels_of(berries).is_empty());
    // No growth yet: nothing comes back.
    f.materialize();
    assert!(f.voxels_of(berries).is_empty());
    // Grow it back (the cell may be full: the bush grows with the update).
    for _ in 0..50 {
        f.layer.update_all(0, &env(), 7);
        f.layer.plant(cell, bush, 20_000);
        f.materialize();
    }
    assert_eq!(f.voxels_of(berries).len(), n_fruit, "the fruit is back");
    assert!(f.layer.biomass_mg(cell, bush) >= after);
}

fn run() -> (u64, u64) {
    let mut f = fixture();
    let oak = f.species("oak");
    let grass = f.species("meadow_grass");
    let cells = f.rich_block(8);
    for step in 0..20 {
        f.plant_all(&cells, oak, 80_000);
        f.plant_all(&cells, grass, 3_000);
        f.layer.update_all(step, &env(), 99);
        f.materialize();
    }
    (f.layer.state_hash(), f.world.content_hash())
}

#[test]
fn materialisation_is_deterministic() {
    let a = run();
    let b = run();
    assert_eq!(a, b);
}

#[test]
fn unloaded_chunks_are_left_alone() {
    let mut f = fixture();
    let grass = f.species("meadow_grass");
    // A world with nothing loaded at all.
    let mut empty = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(64, 64, 64),
    ));
    assert!(f.layer.add_column((0, 0), rich()));
    f.layer.plant((0, 0), grass, 100_000);
    let stats = f.layer.materialize_all(&mut empty);
    assert_eq!(stats.placed, 0);
    assert_eq!(empty.loaded_chunk_count(), 0);
}

/// Voxels of `cells` outside the 6-connected component of the first one.
fn stranded(cells: &[[i32; 3]]) -> usize {
    let set: std::collections::BTreeSet<[i32; 3]> = cells.iter().copied().collect();
    let Some(&start) = set.iter().next() else {
        return 0;
    };
    let mut seen = std::collections::BTreeSet::from([start]);
    let mut stack = vec![start];
    while let Some(p) = stack.pop() {
        for (d, s) in [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)] {
            let mut q = p;
            q[d] += s;
            if set.contains(&q) && seen.insert(q) {
                stack.push(q);
            }
        }
    }
    set.len() - seen.len()
}

#[test]
fn cw_flora_trees_grow_monotonically_through_stages_and_conserve_ledgers() {
    for name in ["oak", "conifer", "birch", "willow", "berry_bush"] {
        let mut f = fixture();
        let sp = f.species(name);
        let cells = f.rich_block(8);
        let mut last = (0u8, 0usize);
        let mut stages_seen = [false; 4];
        for _ in 0..60 {
            f.plant_all(&cells, sp, 60_000);
            f.materialize();
            let carriers = f.carriers(sp);
            if let Some(&(_, stage, placed, _)) = carriers.iter().max_by_key(|c| c.2) {
                assert!(stage >= last.0 && placed >= last.1, "{name}: monotonic");
                stages_seen[usize::from(stage)] = true;
                last = (stage, placed);
            }
        }
        assert_eq!(last.0, 3, "{name}: fully grown");
        assert!(stages_seen[3]);
        let (cell, ..) = *f.carriers(sp).iter().max_by_key(|c| c.2).expect("carrier");
        let stand = f
            .layer
            .column(cell)
            .and_then(|c| c.stand(sp))
            .expect("stand");
        let positions: Vec<[i32; 3]> = stand.placed().iter().map(|p| p.pos).collect();
        assert!(
            positions.len() > 50,
            "{name}: a real plant, {}",
            positions.len()
        );
        // A wide crown can reach the edge of the small test world, which strands a few tufts.
        let loose = stranded(&positions);
        assert!(loose * 1000 <= positions.len(), "{name}: {loose} stranded");

        // Chop the lowest voxels: exact harvest, closed books.
        let mut low: Vec<_> = stand.placed().to_vec();
        low.sort_by_key(|p| p.pos[1]);
        let chopped: Vec<_> = low.into_iter().take(4).collect();
        let mass: u64 = chopped.iter().map(|p| p.mass_mg).sum();
        let before = f.layer.biomass_mg(cell, sp);
        for p in &chopped {
            f.world
                .set(VoxelPos::new(p.pos[0], p.pos[1], p.pos[2]), Voxel::AIR);
        }
        f.materialize();
        assert_eq!(
            before - f.layer.biomass_mg(cell, sp),
            mass,
            "{name}: chopped"
        );

        // Burn some more: exact fire books.
        let ash = f.mat("ash");
        let stand = f
            .layer
            .column(cell)
            .and_then(|c| c.stand(sp))
            .expect("stand");
        let burn: Vec<_> = stand.placed().iter().step_by(17).copied().collect();
        let burn_mass: u64 = burn.iter().map(|p| p.mass_mg).sum();
        let before = f.layer.biomass_mg(cell, sp);
        let co2 = f.layer.ledger().co2_out;
        for p in &burn {
            f.world.set(
                VoxelPos::new(p.pos[0], p.pos[1], p.pos[2]),
                Voxel::from_material(ash),
            );
        }
        f.materialize();
        assert_eq!(
            before - f.layer.biomass_mg(cell, sp),
            burn_mass,
            "{name}: burnt"
        );
        assert!(f.layer.ledger().co2_out[0] > co2[0], "{name}: co2");
        assert_eq!(f.layer.check(), Vec::<String>::new());
    }
}
