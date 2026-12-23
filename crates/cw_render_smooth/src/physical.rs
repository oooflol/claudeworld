//! Physical props drawn as proxies while they are intact (Round-5 Stage 3, ADR 0009).
//!
//! A physical prop (a field boulder) exists as voxels: worldgen stamped them. While those voxels
//! are exactly what was stamped, the renderer draws the prop's faceted proxy mesh instead and
//! the chunk meshes read the prop's cells as air ([`crate::mesher::CellMask`]), so the boulder
//! is not drawn twice. A prop is *intact* when every cell inside its polytope is solid and every
//! one above its ground row holds the prop's material. The moment a dig (or anything else)
//! breaks that, the proxy goes and the chunks around the prop are meshed again with the
//! voxels: the player sees what is really there.
//!
//! Intact states are re-evaluated for the props whose cells lie in chunks that changed; a change
//! queues every chunk whose mesh window reaches the prop.

use crate::mesher::{CellMask, HALO, MAX_LOD, MaterialTable};
use crate::scatter::ScatterPoint;
use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::IVec3;
use cw_core::ids::MaterialId;
use cw_data::PropStamp;
use cw_voxel::VoxelWorld;
use std::collections::{BTreeMap, BTreeSet};

/// A physical prop as the application hands it over (from the world plan).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalProxy {
    /// Stable key (the prop's placement seed).
    pub key: u64,
    /// Where and what the stamp is.
    pub stamp: PropStamp,
    /// The prop's material.
    pub material: MaterialId,
    /// Ground row of the column it stands on: cells above it are the prop's own.
    pub ground_j: i32,
}

/// Whether the voxels of a prop are exactly what was stamped (`None` while a chunk it touches is
/// not loaded in a streamed world). `table` decides what is solid.
pub fn prop_intact(
    world: &VoxelWorld,
    table: &MaterialTable,
    prop: &PhysicalProxy,
    cells: &[IVec3],
) -> Option<bool> {
    for &c in cells {
        let p = VoxelPos(c);
        if world.slot(p.chunk()).is_none() {
            // Streamed: not loaded yet, unknown. Otherwise an empty chunk: the cell is air.
            if world.edits_need_loaded() {
                return None;
            }
            return Some(false);
        }
        let v = world.get(p);
        if !table.entry(v.material().index()).solid {
            return Some(false);
        }
        if c.y > prop.ground_j && v.material() != prop.material {
            return Some(false);
        }
    }
    Some(true)
}

struct Tracked {
    proxy: PhysicalProxy,
    cells: Vec<IVec3>,
    /// Chunks holding its cells.
    chunks: Vec<ChunkPos>,
    /// Chunks whose mesh window (any level) reaches one of its cells.
    mesh_chunks: Vec<ChunkPos>,
    intact: bool,
}

/// The physical props near the camera and their intact states.
#[derive(Default)]
pub(crate) struct PropTracker {
    props: BTreeMap<u64, Tracked>,
    /// Chunk -> props with a cell in it.
    by_chunk: BTreeMap<ChunkPos, Vec<u64>>,
    /// Chunk -> intact props its mesh window reaches.
    by_mesh_chunk: BTreeMap<ChunkPos, Vec<u64>>,
    /// Bumped when the set of intact props changes (the proxy instances are rebuilt).
    pub(crate) revision: u64,
}

/// Chunks whose mesh window reaches a cell in `lo..hi` (max exclusive): the window extends
/// `HALO` cells of the coarsest level beyond its chunk.
fn window_chunks(lo: IVec3, hi: IVec3) -> Vec<ChunkPos> {
    let reach = HALO << MAX_LOD;
    let n = CHUNK_SIZE;
    let a = (lo - IVec3::splat(reach)).div_euclid(IVec3::splat(n));
    let b = (hi - IVec3::ONE + IVec3::splat(reach)).div_euclid(IVec3::splat(n));
    let mut out = Vec::new();
    for z in a.z..=b.z {
        for y in a.y..=b.y {
            for x in a.x..=b.x {
                out.push(ChunkPos::new(x, y, z));
            }
        }
    }
    out
}

impl PropTracker {
    /// Replaces the props. Returns the chunks to mesh again (those whose mask changed).
    pub(crate) fn set(
        &mut self,
        proxies: &[PhysicalProxy],
        world: &VoxelWorld,
        table: &MaterialTable,
    ) -> Vec<ChunkPos> {
        let wanted: BTreeMap<u64, &PhysicalProxy> = proxies.iter().map(|p| (p.key, p)).collect();
        let mut requeue = BTreeSet::new();
        let gone: Vec<u64> = self
            .props
            .iter()
            .filter(|(k, t)| wanted.get(k).is_none_or(|p| **p != t.proxy))
            .map(|(k, _)| *k)
            .collect();
        for k in gone {
            if let Some(t) = self.props.remove(&k)
                && t.intact
            {
                requeue.extend(t.mesh_chunks.iter().copied());
            }
        }
        for (k, p) in wanted {
            if self.props.contains_key(&k) {
                continue;
            }
            let cells = p.stamp.cells();
            let (lo, hi) = p.stamp.cell_bounds();
            let chunks: BTreeSet<ChunkPos> = cells.iter().map(|c| VoxelPos(*c).chunk()).collect();
            let intact = prop_intact(world, table, p, &cells).unwrap_or(false);
            let t = Tracked {
                proxy: *p,
                cells,
                chunks: chunks.into_iter().collect(),
                mesh_chunks: window_chunks(lo, hi),
                intact,
            };
            if intact {
                requeue.extend(t.mesh_chunks.iter().copied());
            }
            self.props.insert(k, t);
        }
        self.reindex();
        requeue.into_iter().collect()
    }

    /// Re-evaluates the props with a cell in one of the `changed` chunks. Returns the chunks to
    /// mesh again.
    pub(crate) fn on_changed(
        &mut self,
        changed: &[ChunkPos],
        world: &VoxelWorld,
        table: &MaterialTable,
    ) -> Vec<ChunkPos> {
        let keys: BTreeSet<u64> = changed
            .iter()
            .filter_map(|c| self.by_chunk.get(c))
            .flatten()
            .copied()
            .collect();
        let mut requeue = BTreeSet::new();
        for k in keys {
            let Some(t) = self.props.get_mut(&k) else {
                continue;
            };
            let Some(now) = prop_intact(world, table, &t.proxy, &t.cells) else {
                continue;
            };
            if now != t.intact {
                t.intact = now;
                requeue.extend(t.mesh_chunks.iter().copied());
            }
        }
        if !requeue.is_empty() {
            self.reindex();
        }
        requeue.into_iter().collect()
    }

    fn reindex(&mut self) {
        self.by_chunk.clear();
        self.by_mesh_chunk.clear();
        for (k, t) in &self.props {
            for c in &t.chunks {
                self.by_chunk.entry(*c).or_default().push(*k);
            }
            if t.intact {
                for c in &t.mesh_chunks {
                    self.by_mesh_chunk.entry(*c).or_default().push(*k);
                }
            }
        }
        self.revision += 1;
    }

    /// The cells the mesh of chunk `pos` must read as air, if any.
    pub(crate) fn mask_for(&self, pos: ChunkPos) -> Option<CellMask> {
        let keys = self.by_mesh_chunk.get(&pos)?;
        Some(CellMask::new(
            keys.iter()
                .filter_map(|k| self.props.get(k))
                .flat_map(|t| t.cells.iter().copied()),
        ))
    }

    /// Whether the prop with this key is drawn as a proxy.
    pub(crate) fn is_intact(&self, key: u64) -> Option<bool> {
        self.props.get(&key).map(|t| t.intact)
    }

    /// Props tracked and intact.
    pub(crate) fn counts(&self) -> (usize, usize) {
        (
            self.props.len(),
            self.props.values().filter(|t| t.intact).count(),
        )
    }

    /// The proxy instances of the intact props, coloured like their material.
    pub(crate) fn proxy_points(&self, table: &MaterialTable) -> Vec<ScatterPoint> {
        self.props
            .values()
            .filter(|t| t.intact)
            .map(|t| {
                let e = table.entry(t.proxy.material.index());
                ScatterPoint {
                    pos_m: t.proxy.stamp.pos_m,
                    scale: t.proxy.stamp.scale,
                    rot: t.proxy.stamp.rot,
                    color: e.color,
                    roughness: e.roughness,
                    mesh: t.proxy.stamp.variant,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MesherKind;
    use crate::mesher::{mesh_chunk_lod, mesh_chunk_lod_masked};
    use cw_core::consts::VOXEL_SIZE_M;
    use cw_core::glam::Quat;
    use cw_data::{MaterialRegistry, StampShape};
    use cw_voxel::{Voxel, VoxelBounds};

    const GROUND_TOP: i32 = 40;

    fn highest_vertex_m(mesh: &crate::ChunkMesh, pos: ChunkPos) -> f32 {
        mesh.vertices
            .iter()
            .map(|v| v.pos[1] + pos.0.y as f32 * CHUNK_SIZE as f32 * VOXEL_SIZE_M)
            .fold(f32::MIN, f32::max)
    }

    #[test]
    fn digging_half_a_physical_boulder_swaps_the_proxy_for_voxels() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry(&reg);
        let soil = Voxel::from_material(reg.id_of("loam").expect("loam"));
        let granite = reg.id_of("granite").expect("granite");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(96, 96, 96),
        ));
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(96, GROUND_TOP, 96),
            soil,
        );
        // A 1.2 m boulder in the middle of chunk (1, 1, 1), stamped as worldgen does.
        let stamp = PropStamp {
            shape: StampShape::FacetedRock,
            variant: 1,
            pos_m: [4.8, (GROUND_TOP as f32 - 1.0) * VOXEL_SIZE_M, 4.8],
            rot: Quat::from_rotation_y(0.7).to_array(),
            scale: 1.2,
        };
        let prop = PhysicalProxy {
            key: 7,
            stamp,
            material: granite,
            ground_j: GROUND_TOP - 1,
        };
        for c in stamp.cells() {
            if c.y > prop.ground_j || world.get(VoxelPos(c)).is_air() {
                world.set(VoxelPos(c), Voxel::from_material(granite));
            }
        }
        let chunk = ChunkPos::new(1, 1, 1);
        let ground_m = GROUND_TOP as f32 * VOXEL_SIZE_M;
        // Without proxies the boulder is in the chunk mesh.
        let plain = mesh_chunk_lod(&world, &table, chunk, MesherKind::SurfaceNets, 0);
        assert!(highest_vertex_m(&plain, chunk) > ground_m + 0.3);

        let mut tracker = PropTracker::default();
        let requeue = tracker.set(&[prop], &world, &table);
        assert_eq!(tracker.is_intact(7), Some(true));
        assert!(requeue.contains(&chunk), "its chunk is meshed again");
        assert_eq!(tracker.proxy_points(&table).len(), 1, "drawn as the proxy");
        let mask = tracker.mask_for(chunk).expect("a mask");
        let masked =
            mesh_chunk_lod_masked(&world, &table, chunk, MesherKind::SurfaceNets, 0, &mask);
        assert!(
            highest_vertex_m(&masked, chunk) < ground_m + 0.05,
            "the chunk mesh leaves the boulder to the proxy: top {}",
            highest_vertex_m(&masked, chunk)
        );

        // Dig away the half of the boulder with x above its centre.
        let cx = (stamp.pos_m[0] / VOXEL_SIZE_M) as i32;
        let mut dug = BTreeSet::new();
        for c in stamp.cells() {
            if c.x >= cx && c.y > prop.ground_j {
                world.set(VoxelPos(c), Voxel::AIR);
                dug.insert(VoxelPos(c).chunk());
            }
        }
        let changed: Vec<ChunkPos> = dug.into_iter().collect();
        let requeue = tracker.on_changed(&changed, &world, &table);
        assert_eq!(tracker.is_intact(7), Some(false));
        assert!(requeue.contains(&chunk));
        assert!(tracker.proxy_points(&table).is_empty(), "the proxy is gone");
        assert!(tracker.mask_for(chunk).is_none(), "nothing is masked");
        let after = mesh_chunk_lod(&world, &table, chunk, MesherKind::SurfaceNets, 0);
        assert!(
            highest_vertex_m(&after, chunk) > ground_m + 0.3,
            "the remaining half is drawn from its voxels"
        );
        // An edit far away re-evaluates nothing.
        assert!(
            tracker
                .on_changed(&[ChunkPos::new(0, 0, 0)], &world, &table)
                .is_empty()
        );
    }
}
