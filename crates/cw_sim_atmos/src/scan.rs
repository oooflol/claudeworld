//! From voxels to the static data of the cells: gas volume and open face areas.
//!
//! A voxel counts as gas when its material's phase is gas; solids, granular matter and liquids
//! are not gas (no material is named). The gas volume of a cell is its number of gas voxels
//! (1 dm3 each). A face between two cells is open where a gas voxel touches a gas voxel across
//! it (0.01 m2 per voxel face). An unloaded chunk counts as solid.

use cw_core::consts::{BRICK_SIZE, BRICK_VOLUME, CHUNK_BRICKS, CHUNK_SIZE};
use cw_core::coords::{BrickPos, ChunkPos};
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::{Brick, ChunkSlot, Voxel, VoxelWorld};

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
    // The layers beyond the chunk: one lookup of the neighbour, then its 16 bricks of the plane.
    for (axis, offset) in [(0usize, [1, 0, 0]), (1, [0, 1, 0]), (2, [0, 0, 1])] {
        let neighbour = ChunkPos(chunk.0 + cw_core::glam::IVec3::from_array(offset));
        let slot = world.slot(neighbour);
        let n_air = slot.is_none() && chunk_loaded(world, neighbour);
        if slot.is_none() && !n_air {
            continue;
        }
        let mut bm = [0u8; BRICK_VOLUME];
        for pa in 0..CHUNK_BRICKS as usize {
            for pb in 0..CHUNK_BRICKS as usize {
                // The brick of the plane, and whether its face voxels are gas.
                match slot {
                    None => bm.fill(u8::from(n_air)),
                    Some(ChunkSlot::Uniform(v)) => bm.fill(u8::from(gas.gas(v.material().index()))),
                    Some(ChunkSlot::Mixed(c)) => {
                        let at = match axis {
                            0 => [0, pa, pb],
                            1 => [pa, 0, pb],
                            _ => [pa, pb, 0],
                        };
                        let index = cw_core::coords::chunk_brick_index(cw_core::glam::UVec3::new(
                            at[0] as u32,
                            at[1] as u32,
                            at[2] as u32,
                        ));
                        brick_mask(c.brick_at(index), gas, &mut bm);
                    }
                }
                for a in 0..8usize {
                    for b in 0..8usize {
                        // Voxel of the face layer of the brick (index 0 along the normal).
                        let (x, y, z) = match axis {
                            0 => (0, a, b),
                            1 => (a, 0, b),
                            _ => (a, b, 0),
                        };
                        if bm[x + 8 * y + 64 * z] == 0 {
                            continue;
                        }
                        let (ia, ib) = (pa * 8 + a, pb * 8 + b);
                        let side = CHUNK_SIZE as usize;
                        let pos = match axis {
                            0 => [side, ia, ib],
                            1 => [ia, side, ib],
                            _ => [ia, ib, side],
                        };
                        mask[(pos[2] * SIDE + pos[1]) * SIDE + pos[0]] = 1;
                    }
                }
            }
        }
    }
}

/// The gas voxels of a brick as 0 / 1 bytes, x fastest. A brick whose voxels all agree on being gas
/// (a single value, or a palette of values that are all gas or all solid, the usual rock brick)
/// needs no look at its voxels.
fn brick_mask(brick: &Brick, gas: &GasMaterials, out: &mut [u8; BRICK_VOLUME]) {
    let uniform_gas = match brick {
        Brick::Uniform(v) => Some(gas.gas(v.material().index())),
        Brick::Palette(p) => {
            let mut flags = p.entries().iter().map(|v| gas.gas(v.material().index()));
            let first = flags.next();
            first.filter(|f| flags.all(|g| g == *f))
        }
        Brick::Dense(_) => None,
    };
    if let Some(is_gas) = uniform_gas {
        out.fill(u8::from(is_gas));
        return;
    }
    let mut voxels = [Voxel::AIR; BRICK_VOLUME];
    brick.write_to(&mut voxels);
    for (m, v) in out.iter_mut().zip(&voxels) {
        *m = u8::from(gas.gas(v.material().index()));
    }
}

fn fill_brick(brick: &Brick, gas: &GasMaterials, mask: &mut [u8], at: (i32, i32, i32)) {
    let (ox, oy, oz) = (
        at.0 as usize * BRICK_SIZE as usize,
        at.1 as usize * BRICK_SIZE as usize,
        at.2 as usize * BRICK_SIZE as usize,
    );
    let mut bm = [0u8; BRICK_VOLUME];
    brick_mask(brick, gas, &mut bm);
    if bm[0] == 0 && bm.iter().all(|&v| v == 0) {
        return;
    }
    for z in 0..8usize {
        for y in 0..8usize {
            let row = ((oz + z) * SIDE + oy + y) * SIDE + ox;
            let src = 8 * y + 64 * z;
            mask[row..row + 8].copy_from_slice(&bm[src..src + 8]);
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
    MASK.with(|m| {
        let mut mask = m.borrow_mut();
        mask.resize(SIDE * SIDE * SIDE, 0);
        fill_mask(world, gas, chunk, &mut mask);
        scan_mask(&mask, &mut out);
    });
    out
}

thread_local! {
    /// Scratch mask of the scans of this thread.
    static MASK: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn scan_mask(mask: &[u8], out: &mut [CellScan; CELLS_PER_CHUNK_VOLUME]) {
    let idx = |x: usize, y: usize, z: usize| (z * SIDE + y) * SIDE + x;
    for cz in 0..CELLS {
        for cy in 0..CELLS {
            for cx in 0..CELLS {
                let (x0, y0, z0) = (cx * 8, cy * 8, cz * 8);
                // Volume: 64 rows of 8 voxels.
                let mut volume = 0u16;
                for z in 0..8 {
                    for y in 0..8 {
                        let base = idx(x0, y0 + y, z0 + z);
                        volume += mask[base..base + 8]
                            .iter()
                            .map(|&v| u16::from(v))
                            .sum::<u16>();
                    }
                }
                let mut open_plus = [0u8; 3];
                let mut layer_plus = [0u8; 3];
                let mut layer_minus = [0u8; 3];
                // Faces along x: the (y, z) = (a, b) voxels of the layers x0 and x0 + 7.
                for b in 0..8 {
                    for a in 0..8 {
                        let row = idx(x0, y0 + a, z0 + b);
                        let (m, p, n) = (mask[row], mask[row + 7], mask[row + 8]);
                        layer_minus[0] += m;
                        layer_plus[0] += p;
                        open_plus[0] += p & n;
                    }
                }
                // Along y: the voxel (x, z) = (a, b) of the layers y0 and y0 + 7.
                for b in 0..8 {
                    let lo = idx(x0, y0, z0 + b);
                    let hi = idx(x0, y0 + 7, z0 + b);
                    let nx = idx(x0, y0 + 8, z0 + b);
                    for a in 0..8 {
                        let (m, p, n) = (mask[lo + a], mask[hi + a], mask[nx + a]);
                        layer_minus[1] += m;
                        layer_plus[1] += p;
                        open_plus[1] += p & n;
                    }
                }
                // Along z: the voxel (x, y) = (a, b) of the layers z0 and z0 + 7.
                for b in 0..8 {
                    let lo = idx(x0, y0 + b, z0);
                    let hi = idx(x0, y0 + b, z0 + 7);
                    let nx = idx(x0, y0 + b, z0 + 8);
                    for a in 0..8 {
                        let (m, p, n) = (mask[lo + a], mask[hi + a], mask[nx + a]);
                        layer_minus[2] += m;
                        layer_plus[2] += p;
                        open_plus[2] += p & n;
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
}
