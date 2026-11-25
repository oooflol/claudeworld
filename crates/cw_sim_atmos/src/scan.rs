//! From voxels to the static data of the cells: gas volume and open face areas.
//!
//! A voxel counts as gas when its material's phase is gas; solids, granular matter and liquids
//! are not gas (no material is named). The gas volume of a cell is its number of gas voxels
//! (1 dm3 each). A face between two cells is open where a gas voxel touches a gas voxel across
//! it (0.01 m2 per voxel face). An unloaded chunk counts as solid.

use cw_core::consts::{BRICK_SIZE, CHUNK_BRICKS, CHUNK_SIZE};
use cw_core::coords::{BrickPos, ChunkPos, VoxelPos};
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::{Brick, ChunkSlot, VoxelWorld};

/// Cells along one side of a chunk.
const CELLS: usize = (CHUNK_SIZE / BRICK_SIZE) as usize;
/// Cells of a chunk.
pub const CELLS_PER_CHUNK_VOLUME: usize = CELLS * CELLS * CELLS;
/// Mask side: the chunk plus one voxel layer of its +x, +y and +z neighbours.
const SIDE: usize = CHUNK_SIZE as usize + 1;

/// Which materials are gas, by material index.
#[derive(Clone, Debug)]
pub struct GasMaterials {
    is_gas: Vec<bool>,
}

impl GasMaterials {
    /// Reads the phase of every material of the registry.
    pub fn new(registry: &MaterialRegistry) -> Self {
        let mut is_gas = vec![false; registry.len()];
        for (id, m) in registry.iter() {
            is_gas[id.index()] = m.phase == Phase::Gas;
        }
        Self { is_gas }
    }

    fn gas(&self, material_index: usize) -> bool {
        self.is_gas.get(material_index).copied().unwrap_or(false)
    }
}

/// The static data of one cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CellScan {
    /// Gas voxels (0..=512).
    pub volume_voxels: u16,
    /// Open faces (gas touching gas) towards the +x, +y, +z neighbour cell, in voxel faces.
    pub open_plus: [u8; 3],
    /// Gas voxels in the layer of the cell at its +x, +y, +z side: the open area towards a
    /// neighbour that is outside the window and assumed to be air.
    pub layer_plus: [u8; 3],
    /// Gas voxels in the layer of the cell at its -x, -y, -z side (same, for the -side).
    pub layer_minus: [u8; 3],
}

impl CellScan {
    /// The two static words of the GPU for a cell. `plus_border[a]` selects the layer count
    /// instead of the pair count for the +face on axis `a` (the cell is the last of the window
    /// on that axis).
    pub fn words(&self, plus_border: [bool; 3]) -> [u32; 2] {
        let s0 = u32::from(self.volume_voxels)
            | (u32::from(self.layer_minus[0]) << 10)
            | (u32::from(self.layer_minus[1]) << 17)
            | (u32::from(self.layer_minus[2]) << 24);
        let plus = |a: usize| {
            u32::from(if plus_border[a] {
                self.layer_plus[a]
            } else {
                self.open_plus[a]
            })
        };
        [s0, plus(0) | (plus(1) << 8) | (plus(2) << 16)]
    }
}

/// Whether `chunk` counts as loaded for the atmosphere: stored in the world, or inside the
/// bounds of a world that does not stream (missing chunks are air there).
pub fn chunk_loaded(world: &VoxelWorld, chunk: ChunkPos) -> bool {
    world.is_loaded(chunk)
        || (!world.edits_need_loaded() && world.bounds().contains_brick(chunk_first_brick(chunk)))
}

fn chunk_first_brick(chunk: ChunkPos) -> BrickPos {
    BrickPos(chunk.0 * CHUNK_BRICKS)
}

/// Fills `mask` (a `33 x 33 x 33` array, x fastest) with 1 for gas voxels of the chunk and of
/// the layer of voxels just beyond it on its +x, +y and +z sides.
fn fill_mask(world: &VoxelWorld, gas: &GasMaterials, chunk: ChunkPos, mask: &mut [u8]) {
    mask.fill(0);
    // The chunk itself.
    let loaded = world.is_loaded(chunk);
    let whole_air = !loaded && chunk_loaded(world, chunk);
    if whole_air {
        for z in 0..CHUNK_SIZE as usize {
            for y in 0..CHUNK_SIZE as usize {
                let row = (z * SIDE + y) * SIDE;
                mask[row..row + CHUNK_SIZE as usize].fill(1);
            }
        }
    } else if let Some(slot) = world.slot(chunk) {
        match slot {
            ChunkSlot::Uniform(v) if gas.gas(v.material().index()) => {
                for z in 0..CHUNK_SIZE as usize {
                    for y in 0..CHUNK_SIZE as usize {
                        let row = (z * SIDE + y) * SIDE;
                        mask[row..row + CHUNK_SIZE as usize].fill(1);
                    }
                }
            }
            ChunkSlot::Uniform(_) => {}
            ChunkSlot::Mixed(_) => {
                for bz in 0..CHUNK_BRICKS {
                    for by in 0..CHUNK_BRICKS {
                        for bx in 0..CHUNK_BRICKS {
                            let bp = BrickPos(
                                chunk_first_brick(chunk).0 + cw_core::glam::IVec3::new(bx, by, bz),
                            );
                            let Some(brick) = world.brick_loaded(bp) else {
                                continue;
                            };
                            fill_brick(&brick, gas, mask, (bx, by, bz));
                        }
                    }
                }
            }
        }
    }
    // The layers beyond the chunk.
    for (axis, offset) in [(0usize, [1, 0, 0]), (1, [0, 1, 0]), (2, [0, 0, 1])] {
        let neighbour = ChunkPos(chunk.0 + cw_core::glam::IVec3::from_array(offset));
        let n_loaded = world.is_loaded(neighbour);
        let n_air = !n_loaded && chunk_loaded(world, neighbour);
        if !n_loaded && !n_air {
            continue;
        }
        for a in 0..CHUNK_SIZE {
            for b in 0..CHUNK_SIZE {
                let local = match axis {
                    0 => [0, a, b],
                    1 => [a, 0, b],
                    _ => [a, b, 0],
                };
                let is_gas = n_air
                    || gas.gas(
                        world
                            .get(VoxelPos::new(
                                neighbour.0.x * CHUNK_SIZE + local[0],
                                neighbour.0.y * CHUNK_SIZE + local[1],
                                neighbour.0.z * CHUNK_SIZE + local[2],
                            ))
                            .material()
                            .index(),
                    );
                if is_gas {
                    let pos = match axis {
                        0 => [CHUNK_SIZE, a, b],
                        1 => [a, CHUNK_SIZE, b],
                        _ => [a, b, CHUNK_SIZE],
                    };
                    mask[(pos[2] as usize * SIDE + pos[1] as usize) * SIDE + pos[0] as usize] = 1;
                }
            }
        }
    }
}

fn fill_brick(brick: &Brick, gas: &GasMaterials, mask: &mut [u8], at: (i32, i32, i32)) {
    let (ox, oy, oz) = (
        at.0 as usize * BRICK_SIZE as usize,
        at.1 as usize * BRICK_SIZE as usize,
        at.2 as usize * BRICK_SIZE as usize,
    );
    if let Some(v) = brick.is_uniform() {
        if !gas.gas(v.material().index()) {
            return;
        }
        for z in 0..8 {
            for y in 0..8 {
                let row = ((oz + z) * SIDE + oy + y) * SIDE + ox;
                mask[row..row + 8].fill(1);
            }
        }
        return;
    }
    for z in 0..8usize {
        for y in 0..8usize {
            for x in 0..8usize {
                let v = brick.get_index(x + 8 * y + 64 * z);
                if gas.gas(v.material().index()) {
                    mask[((oz + z) * SIDE + oy + y) * SIDE + ox + x] = 1;
                }
            }
        }
    }
}

/// Scans one chunk: the static data of its `4 x 4 x 4` cells in the order `(z * 4 + y) * 4 + x`.
/// A chunk that is not loaded gives all-zero cells (solid).
pub fn scan_chunk(
    world: &VoxelWorld,
    gas: &GasMaterials,
    chunk: ChunkPos,
) -> [CellScan; CELLS_PER_CHUNK_VOLUME] {
    let mut out = [CellScan::default(); CELLS_PER_CHUNK_VOLUME];
    if !chunk_loaded(world, chunk) {
        return out;
    }
    let mut mask = vec![0u8; SIDE * SIDE * SIDE];
    fill_mask(world, gas, chunk, &mut mask);
    let at = |x: usize, y: usize, z: usize| mask[(z * SIDE + y) * SIDE + x];
    for cz in 0..CELLS {
        for cy in 0..CELLS {
            for cx in 0..CELLS {
                let (x0, y0, z0) = (cx * 8, cy * 8, cz * 8);
                let mut volume = 0u16;
                for z in 0..8 {
                    for y in 0..8 {
                        for x in 0..8 {
                            volume += u16::from(at(x0 + x, y0 + y, z0 + z));
                        }
                    }
                }
                let mut open_plus = [0u8; 3];
                let mut layer_plus = [0u8; 3];
                let mut layer_minus = [0u8; 3];
                for a in 0..8 {
                    for b in 0..8 {
                        // axis 0: the (y, z) = (a, b) voxel of the x layers
                        let (px, mx) = (at(x0 + 7, y0 + a, z0 + b), at(x0, y0 + a, z0 + b));
                        layer_plus[0] += px;
                        layer_minus[0] += mx;
                        open_plus[0] += px & at(x0 + 8, y0 + a, z0 + b);
                        let (py, my) = (at(x0 + a, y0 + 7, z0 + b), at(x0 + a, y0, z0 + b));
                        layer_plus[1] += py;
                        layer_minus[1] += my;
                        open_plus[1] += py & at(x0 + a, y0 + 8, z0 + b);
                        let (pz, mz) = (at(x0 + a, y0 + b, z0 + 7), at(x0 + a, y0 + b, z0));
                        layer_plus[2] += pz;
                        layer_minus[2] += mz;
                        open_plus[2] += pz & at(x0 + a, y0 + b, z0 + 8);
                    }
                }
                out[(cz * CELLS + cy) * CELLS + cx] = CellScan {
                    volume_voxels: volume,
                    open_plus,
                    layer_plus,
                    layer_minus,
                };
            }
        }
    }
    out
}
