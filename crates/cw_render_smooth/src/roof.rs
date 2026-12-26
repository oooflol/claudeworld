//! What keeps the rain off: the height of the highest solid voxel around the camera, so that no
//! rain or snow is drawn under roofs, in caves and below overhangs.
//!
//! [`RoofMap`] is a wrapping grid of [`TEXELS`]^2 texels of `TEXEL_M` over world (x, z). A texel
//! holds the top of the highest terrain voxel (what the mesher calls solid: the crowns of the
//! instanced trees let the rain through) of its 4 x 4 voxel columns, so a roof keeps up to one
//! texel around it dry and never leaks. The grid is filled per chunk column (a tile): when the
//! camera moves only the columns that came near are read, and a changed chunk re-reads its own
//! column. Nothing is read while no precipitation falls.
//!
//! The precipitation shader reads the texture once per vertex and drops the particles whose lower
//! end is below the roof (`RoofMap::is_open` is the same rule on the CPU).

use crate::mesher::MaterialTable;
use cw_core::consts::{BRICK_SIZE, CHUNK_BRICKS, CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::{DVec3, UVec3};
use cw_voxel::{Brick, Chunk, ChunkSlot, VoxelRead};
use std::collections::BTreeMap;

/// Voxels per texel edge.
const TEXEL_VOXELS: i32 = 4;
/// Edge of a texel, m (keep in sync with `ROOF_TEXEL_M` in smooth_precip.wgsl).
#[cfg(test)]
pub const TEXEL_M: f32 = TEXEL_VOXELS as f32 * VOXEL_SIZE_M;
/// Texels per edge of a tile (one chunk column).
const TILE_TEXELS: usize = (CHUNK_SIZE / TEXEL_VOXELS) as usize;
/// Tiles per edge of the map: 51.2 m, so that wherever the camera stands in its chunk the largest
/// box of falling rain (24 m to each side) is covered.
const TILES: i32 = 16;
/// Texels per edge of the map (keep in sync with `ROOF_TEXELS` in smooth_precip.wgsl).
pub const TEXELS: usize = TILES as usize * TILE_TEXELS;
/// Height of a texel with nothing solid in its columns, m.
const OPEN_M: f32 = -1.0e6;

/// Heights of one chunk column, m, row by row along z.
type Tile = [f32; TILE_TEXELS * TILE_TEXELS];

/// The heights around the camera (see the module docs).
#[derive(Debug, Default)]
pub(crate) struct RoofMap {
    tiles: BTreeMap<(i32, i32), Tile>,
}

/// Raises the open texels of `tile` that chunk `chunk` (minimum height `base_m`) covers. Returns
/// whether every texel is closed.
fn cover(tile: &mut Tile, chunk: &Chunk, base_m: f32, table: &MaterialTable) -> bool {
    let per_brick = (BRICK_SIZE / TEXEL_VOXELS) as usize;
    let texel = TEXEL_VOXELS as u32;
    let bricks = CHUNK_BRICKS as u32;
    for by in (0..bricks).rev() {
        for bz in 0..bricks {
            for bx in 0..bricks {
                let brick = chunk.brick(UVec3::new(bx, by, bz));
                let hollow = match brick {
                    Brick::Uniform(v) => !table.is_solid(*v),
                    Brick::Palette(p) => !p.entries().iter().any(|&v| table.is_solid(v)),
                    Brick::Dense(_) => false,
                };
                if hollow {
                    continue;
                }
                for t in 0..per_brick * per_brick {
                    let (tx, tz) = (t % per_brick, t / per_brick);
                    let at =
                        (bz as usize * per_brick + tz) * TILE_TEXELS + bx as usize * per_brick + tx;
                    if tile[at] > OPEN_M {
                        continue;
                    }
                    let top = (0..BRICK_SIZE as u32).rev().find(|&y| {
                        (0..texel * texel).any(|i| {
                            let l = UVec3::new(
                                tx as u32 * texel + i % texel,
                                y,
                                tz as u32 * texel + i / texel,
                            );
                            table.is_solid(brick.get(l))
                        })
                    });
                    if let Some(y) = top {
                        let voxels = by * BRICK_SIZE as u32 + y + 1;
                        tile[at] = base_m + voxels as f32 * VOXEL_SIZE_M;
                    }
                }
            }
        }
    }
    tile.iter().all(|&h| h > OPEN_M)
}

/// Reads the heights of chunk column (`cx`, `cz`) from the top of the world down.
fn read_tile<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    (cx, cz): (i32, i32),
) -> Tile {
    let mut tile = [OPEN_M; TILE_TEXELS * TILE_TEXELS];
    let bounds = world.bounds();
    let lo = bounds.min.0.y.div_euclid(CHUNK_SIZE);
    let hi = (bounds.max.0.y - 1).div_euclid(CHUNK_SIZE);
    for cy in (lo..=hi).rev() {
        let base_m = (cy * CHUNK_SIZE) as f32 * VOXEL_SIZE_M;
        match world.slot(ChunkPos::new(cx, cy, cz)) {
            None => {}
            Some(ChunkSlot::Uniform(v)) => {
                if table.is_solid(*v) {
                    let top_m = base_m + CHUNK_SIZE as f32 * VOXEL_SIZE_M;
                    for h in tile.iter_mut().filter(|h| **h <= OPEN_M) {
                        *h = top_m;
                    }
                    break;
                }
            }
            Some(ChunkSlot::Mixed(chunk)) => {
                if cover(&mut tile, chunk, base_m, table) {
                    break;
                }
            }
        }
    }
    tile
}

/// Texel of a world coordinate.
#[cfg(test)]
fn texel_of(m: f64) -> i32 {
    (m / f64::from(TEXEL_M)).floor() as i32
}

impl RoofMap {
    /// Forgets the column of a chunk that changed (it is read again by the next update).
    pub(crate) fn invalidate(&mut self, pos: ChunkPos) {
        self.tiles.remove(&(pos.0.x, pos.0.z));
    }

    /// Forgets everything (the materials changed).
    pub(crate) fn clear(&mut self) {
        self.tiles.clear();
    }

    /// Reads the columns around the camera that are not known yet and drops those out of reach.
    /// Returns the columns that were read.
    pub(crate) fn update<W: VoxelRead + ?Sized>(
        &mut self,
        world: &W,
        table: &MaterialTable,
        camera_m: DVec3,
    ) -> Vec<(i32, i32)> {
        let chunk_m = f64::from(CHUNK_SIZE) * f64::from(VOXEL_SIZE_M);
        let first = |m: f64| (m / chunk_m).round() as i32 - TILES / 2;
        let (x0, z0) = (first(camera_m.x), first(camera_m.z));
        let (xs, zs) = (x0..x0 + TILES, z0..z0 + TILES);
        self.tiles
            .retain(|(x, z), _| xs.contains(x) && zs.contains(z));
        let mut read = Vec::new();
        for z in zs {
            for x in xs.clone() {
                if let std::collections::btree_map::Entry::Vacant(e) = self.tiles.entry((x, z)) {
                    e.insert(read_tile(world, table, (x, z)));
                    read.push((x, z));
                }
            }
        }
        read
    }

    /// Height of the highest solid voxel over world (`x_m`, `z_m`), m (far below everything where
    /// the sky is open to the bottom or the column is not known).
    #[cfg(test)]
    pub(crate) fn height_m(&self, x_m: f64, z_m: f64) -> f32 {
        let (x, z, n) = (texel_of(x_m), texel_of(z_m), TILE_TEXELS as i32);
        self.tiles
            .get(&(x.div_euclid(n), z.div_euclid(n)))
            .map_or(OPEN_M, |t| {
                t[(z.rem_euclid(n) * n + x.rem_euclid(n)) as usize]
            })
    }

    /// Whether precipitation reaches a point: the rule of the shader.
    #[cfg(test)]
    pub(crate) fn is_open(&self, p: DVec3) -> bool {
        p.y as f32 >= self.height_m(p.x, p.z)
    }
}

/// Texel of the wrapping texture where the tile of a chunk column starts.
fn tile_origin((cx, cz): (i32, i32)) -> (u32, u32) {
    let at = |c: i32| c.rem_euclid(TILES) as u32 * TILE_TEXELS as u32;
    (at(cx), at(cz))
}

/// The map on the GPU.
pub(crate) struct RoofGpu {
    texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
}

impl RoofGpu {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth roof heights"),
            size: wgpu::Extent3d {
                width: TEXELS as u32,
                height: TEXELS as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self { texture, view }
    }

    /// Uploads the tiles of the columns `read`.
    pub(crate) fn upload(&self, queue: &wgpu::Queue, map: &RoofMap, read: &[(i32, i32)]) {
        let n = TILE_TEXELS as u32;
        for key in read {
            let Some(tile) = map.tiles.get(key) else {
                continue;
            };
            let (x, y) = tile_origin(*key);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(tile),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(n * size_of::<f32>() as u32),
                    rows_per_image: Some(n),
                },
                wgpu::Extent3d {
                    width: n,
                    height: n,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_core::ids::MaterialId;
    use cw_data::MaterialRegistry;
    use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

    struct Scene {
        world: VoxelWorld,
        table: MaterialTable,
        wood: MaterialId,
        map: RoofMap,
    }

    /// Ground up to 3 m with a cave in it, a wooden hut (roof 5.0 to 5.1 m over 20..=26 m) and a
    /// natural trunk.
    fn scene() -> Scene {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry_opts(&reg, true);
        let id = |i: usize| MaterialId(i as u16);
        let wood = id((0..reg.len()).find(|&i| table.is_wood(i)).expect("wood"));
        let rock = id((0..reg.len()).find(|&i| table.is_rock(i)).expect("rock"));
        let p = VoxelPos::new;
        let mut world = VoxelWorld::new(VoxelBounds::new(p(-640, -64, -640), p(1280, 320, 1280)));
        let rock = Voxel::from_material(rock);
        world.fill_box(p(-640, -64, -640), p(960, 30, 960), rock);
        world.fill_box(p(300, 5, 300), p(340, 25, 340), Voxel::AIR);
        world.fill_box(p(200, 50, 200), p(260, 51, 260), Voxel::placed(wood));
        let grown = Voxel::from_material(wood);
        world.fill_box(p(100, 30, 100), p(104, 120, 104), grown);
        Scene {
            world,
            table,
            wood,
            map: RoofMap::default(),
        }
    }

    #[test]
    fn it_rains_outside_and_stays_dry_under_a_roof_and_in_a_cave() {
        let mut s = scene();
        let read = s
            .map
            .update(&s.world, &s.table, DVec3::new(23.0, 4.6, 23.0));
        assert_eq!(read.len(), (TILES * TILES) as usize);
        assert!((s.map.height_m(23.0, 23.0) - 5.1).abs() < 1.0e-4);
        assert!((s.map.height_m(15.0, 23.0) - 3.0).abs() < 1.0e-4);
        let open = |x, y, z| s.map.is_open(DVec3::new(x, y, z));
        // In the hut, up to the rafters at every wall; over it and beside it.
        for (x, z) in [(20.05, 20.05), (23.0, 23.0), (25.95, 25.95)] {
            assert!(!open(x, 3.1, z) && !open(x, 4.99, z) && open(x, 5.2, z));
        }
        assert!(open(19.5, 3.1, 23.0) && open(26.9, 3.1, 23.0));
        // In the cave under the ground; the crown and trunk of a tree are no roof.
        assert!(!open(32.0, 1.5, 32.0) && open(32.0, 3.1, 32.0));
        assert!(open(10.2, 3.1, 10.2));
    }

    #[test]
    fn it_follows_the_camera_and_the_edits() {
        let mut s = scene();
        let cam = DVec3::new(23.0, 4.6, 23.0);
        s.map.update(&s.world, &s.table, cam);
        assert!(s.map.update(&s.world, &s.table, cam).is_empty());
        // A step into the next chunk reads one row of columns; every corner of the rain's box
        // stays known wherever the camera is, also at negative coordinates.
        let step = DVec3::new(3.2, 0.0, 0.0);
        assert_eq!(
            s.map.update(&s.world, &s.table, cam + step).len(),
            TILES as usize
        );
        for i in 0..40 {
            let at = DVec3::new(-20.0 + 0.37 * f64::from(i), 5.0, 7.0 - 0.53 * f64::from(i));
            s.map.update(&s.world, &s.table, at);
            for (dx, dz) in [
                (-23.99, -23.99),
                (23.99, -23.99),
                (-23.99, 23.99),
                (23.99, 23.99),
            ] {
                let (x, z) = (at.x + dx, at.z + dz);
                assert!(s.map.height_m(x, z) > OPEN_M, "known at {x} {z}");
            }
        }
        // A hole in the roof lets the rain in once its chunk is reported as changed.
        s.map.update(&s.world, &s.table, cam);
        let p = VoxelPos::new;
        s.world
            .fill_box(p(228, 50, 228), p(232, 51, 232), Voxel::AIR);
        let changed = p(228, 50, 228).chunk();
        s.map.invalidate(changed);
        let read = s.map.update(&s.world, &s.table, cam);
        assert_eq!(read, [(changed.0.x, changed.0.z)]);
        assert!(s.map.is_open(DVec3::new(23.0, 3.1, 23.0)));
        // A new roof is seen as well.
        let v = Voxel::placed(s.wood);
        s.world.fill_box(p(228, 60, 228), p(232, 61, 232), v);
        s.map.invalidate(changed);
        s.map.update(&s.world, &s.table, cam);
        assert!((s.map.height_m(23.0, 23.0) - 6.1).abs() < 1.0e-4);
    }

    #[test]
    fn the_wrapping_texture_never_holds_two_columns_in_one_place() {
        for x0 in [-23, -1, 0, 5] {
            let mut at: Vec<_> = (x0..x0 + TILES)
                .flat_map(|x| (x0..x0 + TILES).map(move |z| tile_origin((x, z))))
                .collect();
            at.sort_unstable();
            at.dedup();
            assert_eq!(at.len(), (TILES * TILES) as usize);
        }
        // The texel the shader computes for a point is the one its tile was uploaded to.
        for m in [-7.3, -0.1, 0.0, 12.9, 3000.2] {
            let t = texel_of(m);
            let n = TILE_TEXELS as i32;
            let (x, _) = tile_origin((t.div_euclid(n), 0));
            assert_eq!(t & (TEXELS as i32 - 1), x as i32 + t.rem_euclid(n));
        }
    }
}
