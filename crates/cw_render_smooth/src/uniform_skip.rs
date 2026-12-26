//! [`surely_empty`]: whether a chunk certainly meshes to nothing (no terrain, water, ground cover
//! or scatter) at a level of detail, decided from its bricks in microseconds, so the renderer can
//! record the empty result without sending a job to the meshing workers.
//!
//! The answer is conservative: `true` only if every voxel of the chunk has the same solidity and
//! none is liquid or ground cover, and every voxel the mesher's window reads in the neighbours
//! ([`HALO`] cells of the level of detail across each seam) has that solidity too. A surface on a
//! chunk border is therefore never skipped. Brick palettes are judged by their entries, so a
//! stale entry can only turn a `true` into a `false` (which costs a job, not a hole).

use crate::mesher::{HALO, MAX_LOD, MaterialTable};
use cw_core::consts::{BRICK_SIZE, CHUNK_SIZE};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, UVec3};
use cw_voxel::{Brick, ChunkSlot, Voxel, VoxelRead};

/// Solidity of a voxel, or `None` if it rules the skip out (liquid or ground cover in the chunk
/// itself: water and cover points come from those).
fn class(table: &MaterialTable, v: Voxel, centre: bool) -> Option<bool> {
    let i = v.material().index();
    let e = table.entry(i);
    if centre && (e.liquid || table.cover_kind(i).is_some()) {
        return None;
    }
    Some(table.is_solid(v))
}

/// The common solidity of `voxels` (`None` if they differ or one rules the skip out).
fn same_class(
    table: &MaterialTable,
    mut voxels: impl Iterator<Item = Voxel>,
    centre: bool,
) -> Option<bool> {
    let first = class(table, voxels.next()?, centre)?;
    voxels
        .all(|v| class(table, v, centre) == Some(first))
        .then_some(first)
}

/// The common solidity of the voxels of a brick (all of them for a dense one).
fn brick_class(table: &MaterialTable, brick: &Brick, centre: bool) -> Option<bool> {
    match brick {
        Brick::Uniform(v) => class(table, *v, centre),
        Brick::Palette(p) => same_class(table, p.entries().iter().copied(), centre),
        Brick::Dense(_) => same_class(table, brick.iter().map(|(_, v)| v), centre),
    }
}

/// Whether every voxel of `slot` in the chunk-local voxel box `lo..=hi` has solidity `want`.
/// Bricks of one solidity are judged whole; only bricks mixing both are read voxel by voxel.
fn slot_is(
    table: &MaterialTable,
    slot: &ChunkSlot,
    lo: UVec3,
    hi: UVec3,
    want: bool,
    centre: bool,
) -> bool {
    let ChunkSlot::Mixed(c) = slot else {
        return slot.uniform_value().and_then(|v| class(table, v, centre)) == Some(want);
    };
    let b = BRICK_SIZE as u32;
    let (blo, bhi) = (lo / b, hi / b);
    (blo.z..=bhi.z).all(|bz| {
        (blo.y..=bhi.y).all(|by| {
            (blo.x..=bhi.x).all(|bx| {
                let bp = UVec3::new(bx, by, bz);
                match brick_class(table, c.brick(bp), centre) {
                    Some(s) => s == want,
                    None => {
                        let (vlo, vhi) = (lo.max(bp * b), hi.min(bp * b + UVec3::splat(b - 1)));
                        (vlo.z..=vhi.z).all(|z| {
                            (vlo.y..=vhi.y).all(|y| {
                                (vlo.x..=vhi.x).all(|x| {
                                    let v = c.get(UVec3::new(x, y, z));
                                    class(table, v, centre) == Some(want)
                                })
                            })
                        })
                    }
                }
            })
        })
    })
}

/// Whether chunk `pos` meshes to nothing at level of detail `lod` (see the module docs). Chunks
/// with masked prop cells must not be asked (the mask reads solid voxels as air).
pub fn surely_empty<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    pos: ChunkPos,
    lod: u8,
) -> bool {
    let Some(centre) = world.slot(pos) else {
        return false;
    };
    let last = CHUNK_SIZE as u32 - 1;
    let solid = [true, false]
        .into_iter()
        .find(|&s| slot_is(table, centre, UVec3::ZERO, UVec3::splat(last), s, true));
    let Some(solid) = solid else {
        return false;
    };
    // The window reaches this many voxels into each neighbour.
    let reach = (HALO << lod.min(MAX_LOD)).clamp(1, CHUNK_SIZE) as u32;
    let range = |d: i32| match d {
        -1 => (CHUNK_SIZE as u32 - reach, last),
        0 => (0, last),
        _ => (0, reach - 1),
    };
    let bounds = world.bounds();
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let d = IVec3::new(dx, dy, dz);
                if d == IVec3::ZERO {
                    continue;
                }
                let n = ChunkPos(pos.0 + d);
                let ok = match world.slot(n) {
                    // Beyond the world the mesher reads air (the edge gets walls).
                    None if !bounds.contains(VoxelPos(n.0 * CHUNK_SIZE)) => !solid,
                    // A chunk not loaded yet repeats the chunk's own border for the mesher, but
                    // reads as air for the scatter, which a solid mixed chunk would collect.
                    None => !(solid && matches!(centre, ChunkSlot::Mixed(_))),
                    Some(s) => {
                        let (x, y, z) = (range(dx), range(dy), range(dz));
                        let lo = UVec3::new(x.0, y.0, z.0);
                        let hi = UVec3::new(x.1, y.1, z.1);
                        slot_is(table, s, lo, hi, solid, false)
                    }
                };
                if !ok {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MesherKind;
    use crate::ground_cover::collect_cover;
    use crate::mesher::{mesh_chunk_lod, mesh_chunk_water_lod};
    use crate::scatter::{ScatterCanopy, collect_scatter};
    use cw_core::ids::MaterialId;
    use cw_data::{MaterialRegistry, ScatterRegistry};
    use cw_voxel::{VoxelBounds, VoxelWorld};

    /// Material ids picked by property: two solids without cover, a liquid and a cover material.
    struct Mats {
        rock: Voxel,
        other_rock: Voxel,
        liquid: Voxel,
        cover: Voxel,
    }

    fn mats(reg: &MaterialRegistry, table: &MaterialTable) -> Mats {
        let ids: Vec<usize> = (1..reg.len()).collect();
        let pick = |f: &dyn Fn(usize) -> bool| {
            let mut it = ids.iter().copied().filter(|&i| f(i));
            (it.next().expect("material"), it.next())
        };
        let plain = |i: usize| table.entry(i).solid && table.cover_kind(i).is_none();
        let (rock, other) = pick(&plain);
        let v = |i: usize| Voxel::from_material(MaterialId(i as u16));
        Mats {
            rock: v(rock),
            other_rock: v(other.expect("two solids")),
            liquid: v(pick(&|i| table.entry(i).liquid).0),
            cover: v(pick(&|i| table.cover_kind(i).is_some()).0),
        }
    }

    /// A 6 x 7 x 6 chunk world (chunk layers -2..5): strata of two rocks under a hilly surface,
    /// a pond and cover patches on it, and a column of chunks that is not loaded.
    fn world(m: &Mats, seed: i32) -> VoxelWorld {
        let n = CHUNK_SIZE;
        let mut w = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, -2 * n, 0),
            VoxelPos::new(6 * n, 5 * n, 6 * n),
        ));
        w.set_edits_need_loaded(true);
        for cx in 0..6 {
            for cz in 0..6 {
                if (cx, cz) == (4, 1) {
                    continue;
                }
                for cy in -2..5 {
                    w.mark_loaded_air(ChunkPos::new(cx, cy, cz));
                }
            }
        }
        for x in 0..6 * n {
            for z in 0..6 * n {
                let h = 70
                    + (((x + seed * 7) as f32 * 0.07).sin() * 20.0) as i32
                    + (((z * 3 + seed) as f32 * 0.05).cos() * 9.0) as i32;
                for y in -2 * n..h {
                    let v = if (y.div_euclid(9) + seed) % 2 == 0 {
                        m.rock
                    } else {
                        m.other_rock
                    };
                    w.set(VoxelPos::new(x, y, z), v);
                }
                if (x / 13 + z / 17 + seed) % 5 == 0 {
                    w.set(VoxelPos::new(x, h, z), m.cover);
                }
                if (40..60).contains(&x) && (100..130).contains(&z) {
                    for y in h..h + 3 {
                        w.set(VoxelPos::new(x, y, z), m.liquid);
                    }
                }
            }
        }
        w
    }

    #[test]
    fn a_skipped_chunk_never_has_anything_to_draw() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry(&reg);
        let rules = ScatterRegistry::load_bundled()
            .expect("scatter")
            .resolve(&reg)
            .expect("resolve");
        let canopy = ScatterCanopy::default();
        let m = mats(&reg, &table);
        let (mut skipped, mut total) = (0, 0);
        for seed in 0..2 {
            let w = world(&m, seed);
            for pos in w.chunk_positions_sorted() {
                for lod in 0..=MAX_LOD {
                    total += 1;
                    if !surely_empty(&w, &table, pos, lod) {
                        continue;
                    }
                    skipped += 1;
                    let what = format!("{pos:?} lod {lod} seed {seed}");
                    for kind in [MesherKind::SurfaceNets, MesherKind::DualContouring] {
                        let mesh = mesh_chunk_lod(&w, &table, pos, kind, lod);
                        assert!(mesh.is_empty(), "terrain at {what}");
                    }
                    assert!(
                        mesh_chunk_water_lod(&w, &table, pos, lod).is_empty(),
                        "water at {what}"
                    );
                    assert!(collect_cover(&w, &table, pos).is_empty(), "cover at {what}");
                    assert!(
                        collect_scatter(&w, &table, &rules, &canopy, pos).is_empty(),
                        "scatter at {what}"
                    );
                }
            }
        }
        // Deep strata and the open sky away from the surface are skipped.
        assert!(skipped * 5 > total, "skipped only {skipped} of {total}");
    }

    #[test]
    fn border_surfaces_and_their_contents_are_never_skipped() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry(&reg);
        let m = mats(&reg, &table);
        let n = CHUNK_SIZE;
        // Air over ground whose top voxel row is `top` (the centre chunk spans rows n..2n).
        let ground = |top: i32, extra: Option<Voxel>| {
            let mut w = VoxelWorld::new(VoxelBounds::new(
                VoxelPos::new(0, 0, 0),
                VoxelPos::new(3 * n, 3 * n, 3 * n),
            ));
            for p in 0..27 {
                w.mark_loaded_air(ChunkPos::new(p % 3, p / 3 % 3, p / 9));
            }
            w.fill_box(
                VoxelPos::new(0, 0, 0),
                VoxelPos::new(3 * n, top + 1, 3 * n),
                m.rock,
            );
            if let Some(v) = extra {
                w.set(VoxelPos::new(n + 5, n + 20, n + 9), v);
            }
            w
        };
        let centre = ChunkPos::new(1, 1, 1);
        assert!(surely_empty(&ground(n - 4, None), &table, centre, 0));
        // Ground within the 3-cell halo below, or right on the seam, is not skipped.
        assert!(!surely_empty(&ground(n - 2, None), &table, centre, 0));
        assert!(!surely_empty(&ground(n, None), &table, centre, 0));
        // A lone voxel, a pond or cover inside the chunk.
        for v in [m.rock, m.liquid, m.cover] {
            assert!(
                !surely_empty(&ground(n - 4, Some(v)), &table, centre, 0),
                "{v:?}"
            );
        }
        // A coarser level reads deeper into the neighbours: 12 voxels at 40 cm cells.
        let deep = ground(n - 11, None);
        assert!(surely_empty(&deep, &table, centre, 0));
        assert!(!surely_empty(&deep, &table, centre, 2));
        // The edge of the world reads as air: solid ground against it is a wall.
        let mut solid = ground(3 * n - 1, None);
        assert!(!surely_empty(&solid, &table, ChunkPos::new(1, 2, 1), 0));
        assert!(surely_empty(&solid, &table, ChunkPos::new(1, 1, 1), 0));
        solid.remove_chunk(ChunkPos::new(1, 2, 1));
        assert!(
            !surely_empty(&solid, &table, ChunkPos::new(1, 1, 1), 0),
            "scatter reads the missing chunk above as air"
        );
    }
}
