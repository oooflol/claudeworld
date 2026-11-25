//! From voxels to the static data of the cells: gas volume, open face areas, and the matter of
//! the cell (heat capacity, enthalpy offset, conductivity, contacts, next phase change).
//!
//! A voxel counts as gas when its material's phase is gas; solids, granular matter and liquids
//! are matter (no material is named). The gas volume of a cell is its number of gas voxels
//! (1 dm3 each). A face between two cells is open where a gas voxel touches a gas voxel across
//! it (0.01 m2 per voxel face); the other contacts (gas-matter, matter-gas, matter-matter) are
//! counted the same way for the heat exchange. An unloaded chunk counts as solid without matter.

use crate::heat::{HeatTables, MAX_TRANSITIONS, MatterStatics, TransitionKind};
use cw_core::consts::{BRICK_SIZE, BRICK_VOLUME, CHUNK_BRICKS, CHUNK_SIZE};
use cw_core::coords::{BrickPos, ChunkPos};
use cw_data::{MaterialRegistry, Phase};
use cw_sim::units::fill_of_aux;
use cw_voxel::{Brick, ChunkSlot, Voxel, VoxelWorld};

/// Cells along one side of a chunk.
const CELLS: usize = (CHUNK_SIZE / BRICK_SIZE) as usize;
/// Cells of a chunk.
pub const CELLS_PER_CHUNK_VOLUME: usize = CELLS * CELLS * CELLS;
/// Mask side: the chunk plus one voxel layer of its +x, +y and +z neighbours.
const SIDE: usize = CHUNK_SIZE as usize + 1;
/// Class of a voxel in the masks: not there (unloaded).
const NONE: u8 = 0;
/// Class of a gas voxel.
const GAS: u8 = 1;
/// Class of a voxel of matter.
const MATTER: u8 = 2;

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

    fn class(&self, material_index: usize) -> u8 {
        if self.gas(material_index) {
            GAS
        } else {
            MATTER
        }
    }
}

/// Everything a scan needs to know about the materials.
#[derive(Clone, Debug)]
pub struct ScanTables {
    /// Which materials are gas.
    pub gas: GasMaterials,
    /// Heat data of the materials.
    pub heat: HeatTables,
}

impl ScanTables {
    /// Builds the tables from the material and gas registries.
    pub fn new(
        registry: &MaterialRegistry,
        gases: &cw_data::GasRegistry,
    ) -> Result<Self, crate::heat::HeatError> {
        Ok(Self {
            gas: GasMaterials::new(registry),
            heat: HeatTables::new(registry, gases)?,
        })
    }
}

/// The static data of one cell.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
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
    /// The matter of the cell.
    pub matter: MatterStatics,
    /// Whether the cell holds liquid (its fill levels change without any edit of the material).
    pub liquid: bool,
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

/// What the matter voxels of one cell add up to.
#[derive(Clone, Copy, Default)]
struct Matter {
    capacity_j_k: f64,
    offset_j: f64,
    conductivity_sum: f64,
    emissivity_sum: f64,
    voxels: u32,
    liquid_voxels: u32,
    /// Per transition: voxels (melt) or fill steps (boil) present.
    present: [u32; MAX_TRANSITIONS],
}

impl Matter {
    /// Adds `times` voxels equal to `v`.
    fn add(&mut self, heat: &HeatTables, v: Voxel, times: u32) {
        let Some(m) = heat.materials.get(v.material().index()) else {
            return;
        };
        if !m.matter {
            return;
        }
        let t = f64::from(times);
        let fill = if m.liquid {
            f64::from(fill_of_aux(v.aux())) / 255.0
        } else {
            1.0
        };
        self.capacity_j_k += f64::from(m.capacity_j_k) * fill * t;
        self.offset_j += f64::from(m.offset_j) * fill * t;
        self.conductivity_sum += f64::from(m.conductivity_w_mk) * t;
        self.emissivity_sum += f64::from(m.emissivity) * t;
        self.voxels += times;
        if m.liquid {
            self.liquid_voxels += times;
        }
        if let Some(slot) = self.present.get_mut(usize::from(m.transition)) {
            let amount = match heat.transitions[usize::from(m.transition)].kind {
                TransitionKind::Melt => 1,
                TransitionKind::Boil => u32::from(fill_of_aux(v.aux())),
            };
            *slot += amount * times;
        }
    }

    /// The statics of the matter, without the contacts.
    fn statics(&self, heat: &HeatTables) -> MatterStatics {
        if self.voxels == 0 {
            return MatterStatics::default();
        }
        let n = f64::from(self.voxels);
        let mut s = MatterStatics {
            capacity_j_k: self.capacity_j_k.round().max(1.0) as u32,
            offset_j: self.offset_j.round() as i32,
            conductivity_w_mk: (self.conductivity_sum / n) as f32,
            emissivity_u8: ((self.emissivity_sum / n) * 255.0).round() as u8,
            ..MatterStatics::default()
        };
        // The next phase change is the lowest transition among what the cell holds.
        for (i, tr) in heat.transitions.iter().enumerate() {
            if self.present[i] > 0 && (s.l_up_j == 0 || tr.temp_k < s.t_up_k) {
                s.t_up_k = tr.temp_k;
                s.l_up_j = tr.latent_event_j.round().max(1.0) as u32;
            }
        }
        s
    }
}

/// The class bytes of the voxels of a brick (x fastest) and the matter they add up to, from one
/// decode of the brick.
fn process_brick(
    brick: &Brick,
    tables: &ScanTables,
    out: &mut [u8; BRICK_VOLUME],
    matter: &mut Matter,
) {
    let (gas, heat) = (&tables.gas, &tables.heat);
    if let Brick::Uniform(v) = brick {
        out.fill(gas.class(v.material().index()));
        matter.add(heat, *v, BRICK_VOLUME as u32);
        return;
    }
    let mut voxels = [Voxel::AIR; BRICK_VOLUME];
    brick.write_to(&mut voxels);
    // Runs of equal voxels (the usual brick) need one lookup and one addition.
    let mut start = 0;
    while start < BRICK_VOLUME {
        let v = voxels[start];
        let mut end = start + 1;
        while end < BRICK_VOLUME && voxels[end] == v {
            end += 1;
        }
        out[start..end].fill(gas.class(v.material().index()));
        matter.add(heat, v, (end - start) as u32);
        start = end;
    }
}

/// The class bytes of the 64 voxels of the face of a brick that lies in the plane `axis = 0`
/// (indexed `(a, b)` of the two other axes, `a` fastest), without decoding the brick.
fn face_classes(brick: &Brick, gas: &GasMaterials, axis: usize, out: &mut [u8; 64]) {
    if let Brick::Uniform(v) = brick {
        out.fill(gas.class(v.material().index()));
        return;
    }
    for b in 0..8usize {
        for a in 0..8usize {
            let (x, y, z) = match axis {
                0 => (0, a, b),
                1 => (a, 0, b),
                _ => (a, b, 0),
            };
            out[a + 8 * b] = gas.class(brick.get_index(x + 8 * y + 64 * z).material().index());
        }
    }
}

/// Sets the class of the voxels of a whole chunk of one value.
fn fill_chunk(mask: &mut [u8], class: u8) {
    for z in 0..CHUNK_SIZE as usize {
        for y in 0..CHUNK_SIZE as usize {
            let row = (z * SIDE + y) * SIDE;
            mask[row..row + CHUNK_SIZE as usize].fill(class);
        }
    }
}

/// Fills `mask` (a `33 x 33 x 33` array, x fastest) with the classes of the voxels of the chunk
/// and of the layer just beyond it on its +x, +y and +z sides, and adds up the matter of the
/// cells of the chunk (indexed `(z * 4 + y) * 4 + x`).
fn fill_mask(
    world: &VoxelWorld,
    tables: &ScanTables,
    chunk: ChunkPos,
    mask: &mut [u8],
    matter: &mut [Matter; CELLS_PER_CHUNK_VOLUME],
) {
    let gas = &tables.gas;
    mask.fill(NONE);
    // The chunk itself.
    let loaded = world.is_loaded(chunk);
    let whole_air = !loaded && chunk_loaded(world, chunk);
    if whole_air {
        fill_chunk(mask, GAS);
    } else if let Some(slot) = world.slot(chunk) {
        match slot {
            ChunkSlot::Uniform(v) => {
                fill_chunk(mask, gas.class(v.material().index()));
                for m in matter.iter_mut() {
                    m.add(&tables.heat, *v, BRICK_VOLUME as u32);
                }
            }
            ChunkSlot::Mixed(_) => {
                let mut bm = [NONE; BRICK_VOLUME];
                for bz in 0..CHUNK_BRICKS {
                    for by in 0..CHUNK_BRICKS {
                        for bx in 0..CHUNK_BRICKS {
                            let bp = BrickPos(
                                chunk_first_brick(chunk).0 + cw_core::glam::IVec3::new(bx, by, bz),
                            );
                            let Some(brick) = world.brick_loaded(bp) else {
                                continue;
                            };
                            let cell = (bz as usize * CELLS + by as usize) * CELLS + bx as usize;
                            process_brick(&brick, tables, &mut bm, &mut matter[cell]);
                            put_brick(mask, &bm, (bx as usize, by as usize, bz as usize));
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
        let mut face = [NONE; 64];
        for pa in 0..CHUNK_BRICKS as usize {
            for pb in 0..CHUNK_BRICKS as usize {
                // The classes of the face voxels of the brick of the plane.
                match slot {
                    None => face.fill(GAS),
                    Some(ChunkSlot::Uniform(v)) => face.fill(gas.class(v.material().index())),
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
                        face_classes(c.brick_at(index), gas, axis, &mut face);
                    }
                }
                for b in 0..8usize {
                    for a in 0..8usize {
                        let (ia, ib) = (pa * 8 + a, pb * 8 + b);
                        let side = CHUNK_SIZE as usize;
                        let pos = match axis {
                            0 => [side, ia, ib],
                            1 => [ia, side, ib],
                            _ => [ia, ib, side],
                        };
                        mask[(pos[2] * SIDE + pos[1]) * SIDE + pos[0]] = face[a + 8 * b];
                    }
                }
            }
        }
    }
}

fn put_brick(mask: &mut [u8], bm: &[u8; BRICK_VOLUME], at: (usize, usize, usize)) {
    let (ox, oy, oz) = (
        at.0 * BRICK_SIZE as usize,
        at.1 * BRICK_SIZE as usize,
        at.2 * BRICK_SIZE as usize,
    );
    for z in 0..8usize {
        for y in 0..8usize {
            let row = ((oz + z) * SIDE + oy + y) * SIDE + ox;
            let src = 8 * y + 64 * z;
            mask[row..row + 8].copy_from_slice(&bm[src..src + 8]);
        }
    }
}

/// Scans one chunk: the static data of its `4 x 4 x 4` cells in the order `(z * 4 + y) * 4 + x`.
/// A chunk that is not loaded gives all-zero cells (solid, no matter).
pub fn scan_chunk(
    world: &VoxelWorld,
    tables: &ScanTables,
    chunk: ChunkPos,
) -> [CellScan; CELLS_PER_CHUNK_VOLUME] {
    if !chunk_loaded(world, chunk) {
        return [CellScan::default(); CELLS_PER_CHUNK_VOLUME];
    }
    if let Some(uniform) = uniform_scan(world, tables, chunk) {
        return uniform;
    }
    scan_generic(world, tables, chunk)
}

/// The scan of a chunk through the masks, for any content.
fn scan_generic(
    world: &VoxelWorld,
    tables: &ScanTables,
    chunk: ChunkPos,
) -> [CellScan; CELLS_PER_CHUNK_VOLUME] {
    let mut out = [CellScan::default(); CELLS_PER_CHUNK_VOLUME];
    let mut matter = [Matter::default(); CELLS_PER_CHUNK_VOLUME];
    MASK.with(|m| {
        let mut mask = m.borrow_mut();
        mask.resize(SIDE * SIDE * SIDE, 0);
        fill_mask(world, tables, chunk, &mut mask, &mut matter);
        scan_mask(&mask, &mut out);
    });
    for (cell, m) in out.iter_mut().zip(&matter) {
        let contacts = cell.matter;
        cell.matter = m.statics(&tables.heat);
        cell.matter.mm = contacts.mm;
        cell.matter.gm = contacts.gm;
        cell.matter.mg = contacts.mg;
        cell.matter.a_int = contacts.a_int;
        cell.liquid = m.liquid_voxels > 0;
    }
    out
}

/// The class of a chunk slot that is one value (or not stored, which is air where the world
/// does not stream), with that value; `None` for a mixed chunk. An unloaded chunk has class
/// [`NONE`].
fn uniform_class(world: &VoxelWorld, tables: &ScanTables, chunk: ChunkPos) -> Option<(u8, Voxel)> {
    match world.slot(chunk) {
        Some(ChunkSlot::Uniform(v)) => Some((tables.gas.class(v.material().index()), *v)),
        Some(ChunkSlot::Mixed(_)) => None,
        None if chunk_loaded(world, chunk) => Some((GAS, Voxel::AIR)),
        None => Some((NONE, Voxel::AIR)),
    }
}

/// The scan of a chunk that is one value whose +x, +y, +z neighbours are one value each (most of
/// the world: rock and air): every cell is the same except along the faces towards the
/// neighbours, so nothing needs decoding. `None` when a chunk involved is mixed.
fn uniform_scan(
    world: &VoxelWorld,
    tables: &ScanTables,
    chunk: ChunkPos,
) -> Option<[CellScan; CELLS_PER_CHUNK_VOLUME]> {
    let (class, voxel) = uniform_class(world, tables, chunk)?;
    let mut next = [NONE; 3];
    for (axis, offset) in [[1, 0, 0], [0, 1, 0], [0, 0, 1]].into_iter().enumerate() {
        let n = ChunkPos(chunk.0 + cw_core::glam::IVec3::from_array(offset));
        next[axis] = uniform_class(world, tables, n)?.0;
    }
    let mut m = Matter::default();
    m.add(&tables.heat, voxel, BRICK_VOLUME as u32);
    let statics = m.statics(&tables.heat);
    let gas_layer = if class == GAS { 64 } else { 0 };
    let mut out = [CellScan::default(); CELLS_PER_CHUNK_VOLUME];
    for (i, cell) in out.iter_mut().enumerate() {
        let at = [i & 3, (i >> 2) & 3, i >> 4];
        let mut matter = statics;
        cell.volume_voxels = if class == GAS { 512 } else { 0 };
        cell.layer_plus = [gas_layer; 3];
        cell.layer_minus = [gas_layer; 3];
        cell.liquid = m.liquid_voxels > 0;
        for axis in 0..3 {
            // The pairs across the +face: 64 voxel pairs of the cell and its neighbour.
            let other = if at[axis] == CELLS - 1 {
                next[axis]
            } else {
                class
            };
            match (class, other) {
                (GAS, GAS) => cell.open_plus[axis] = 64,
                (GAS, MATTER) => matter.gm[axis] = 64,
                (MATTER, GAS) => matter.mg[axis] = 64,
                (MATTER, MATTER) => matter.mm[axis] = 64,
                _ => {}
            }
        }
        cell.matter = matter;
    }
    Some(out)
}

thread_local! {
    /// Scratch mask of the scans of this thread.
    static MASK: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Gas voxels (class 1) among eight class bytes, with a few operations on a word: a byte is
/// gas when its bit 0 is set and its bit 1 is not.
fn gas_in_row(row: &[u8]) -> u16 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&row[..8]);
    let w = u64::from_le_bytes(bytes);
    let ones = 0x0101_0101_0101_0101u64;
    ((w & ones) & !((w >> 1) & ones)).count_ones() as u16
}

/// Bytes equal to 3 in a word of xors of two class rows: a gas voxel (1) against a voxel of
/// matter (2). Classes are 0, 1 or 2, so a xor is 3 only for that pair.
fn gas_matter_pairs(x: u64) -> u32 {
    (x & (x >> 1) & 0x0101_0101_0101_0101).count_ones()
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
                        volume += gas_in_row(&mask[base..base + 8]);
                    }
                }
                // Pairs across the +face by (class here, class there), and gas in the -layer.
                let mut pairs = [[0u8; 9]; 3];
                let mut first_gas = [0u8; 3];
                // Faces along x: the (y, z) = (a, b) voxels of the layers x0 and x0 + 7.
                for b in 0..8 {
                    for a in 0..8 {
                        let row = idx(x0, y0 + a, z0 + b);
                        pairs[0][usize::from(mask[row + 7]) * 3 + usize::from(mask[row + 8])] += 1;
                        first_gas[0] += u8::from(mask[row] == GAS);
                    }
                }
                // Along y: the voxel (x, z) = (a, b) of the layers y0 and y0 + 7.
                for b in 0..8 {
                    let lo = idx(x0, y0, z0 + b);
                    let hi = idx(x0, y0 + 7, z0 + b);
                    let nx = idx(x0, y0 + 8, z0 + b);
                    for a in 0..8 {
                        pairs[1][usize::from(mask[hi + a]) * 3 + usize::from(mask[nx + a])] += 1;
                        first_gas[1] += u8::from(mask[lo + a] == GAS);
                    }
                }
                // Along z: the voxel (x, y) = (a, b) of the layers z0 and z0 + 7.
                for b in 0..8 {
                    let lo = idx(x0, y0 + b, z0);
                    let hi = idx(x0, y0 + b, z0 + 7);
                    let nx = idx(x0, y0 + b, z0 + 8);
                    for a in 0..8 {
                        pairs[2][usize::from(mask[hi + a]) * 3 + usize::from(mask[nx + a])] += 1;
                        first_gas[2] += u8::from(mask[lo + a] == GAS);
                    }
                }
                let pair = |axis: usize, here: u8, there: u8| {
                    pairs[axis][usize::from(here) * 3 + usize::from(there)]
                };
                let open_plus = [0, 1, 2].map(|a| pair(a, GAS, GAS));
                let gm = [0, 1, 2].map(|a| pair(a, GAS, MATTER));
                let mg = [0, 1, 2].map(|a| pair(a, MATTER, GAS));
                let mm = [0, 1, 2].map(|a| pair(a, MATTER, MATTER));
                let layer_plus = [0, 1, 2]
                    .map(|a| pair(a, GAS, NONE) + pair(a, GAS, GAS) + pair(a, GAS, MATTER));
                let layer_minus = first_gas;
                // Contacts between gas and matter inside the cell: only a cell with both has
                // any (the common cells are all one or the other).
                let mut a_int = 0u16;
                if volume > 0 && volume < 512 {
                    let word = |at: usize| {
                        let mut bytes = [0u8; 8];
                        bytes.copy_from_slice(&mask[at..at + 8]);
                        u64::from_le_bytes(bytes)
                    };
                    for z in 0..8 {
                        for y in 0..8 {
                            let base = idx(x0, y0 + y, z0 + z);
                            let row = word(base);
                            // Along x: the byte against the next one (the last has none).
                            a_int += gas_matter_pairs(row ^ (row >> 8)) as u16;
                            if y < 7 {
                                a_int += gas_matter_pairs(row ^ word(base + SIDE)) as u16;
                            }
                            if z < 7 {
                                a_int += gas_matter_pairs(row ^ word(base + SIDE * SIDE)) as u16;
                            }
                        }
                    }
                }
                out[(cz * CELLS + cy) * CELLS + cx] = CellScan {
                    volume_voxels: volume,
                    open_plus,
                    layer_plus,
                    layer_minus,
                    matter: MatterStatics {
                        mm,
                        gm,
                        mg,
                        a_int,
                        ..MatterStatics::default()
                    },
                    liquid: false,
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_voxel::VoxelBounds;

    /// The fast path for uniform chunks gives exactly what the masks give.
    #[test]
    fn the_uniform_fast_path_matches_the_masks() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let gases = cw_data::GasRegistry::load_bundled().expect("gases");
        let tables = ScanTables::new(&reg, &gases).expect("tables");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(128, 128, 128),
        ));
        let rock = Voxel::from_material(reg.id_of("granite").expect("granite"));
        let ice = Voxel::from_material(reg.id_of("ice").expect("ice"));
        // Rock below y = 64 (chunk row 2), a block of ice in one chunk, air elsewhere.
        world.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(128, 64, 128), rock);
        world.fill_box(VoxelPos::new(64, 64, 64), VoxelPos::new(96, 96, 96), ice);
        world.compact();
        let mut fast = 0;
        for cz in 0..4 {
            for cy in 0..4 {
                for cx in 0..4 {
                    let chunk = ChunkPos::new(cx, cy, cz);
                    let generic = scan_generic(&world, &tables, chunk);
                    if let Some(u) = uniform_scan(&world, &tables, chunk) {
                        fast += 1;
                        assert_eq!(u, generic, "chunk {chunk:?}");
                    }
                }
            }
        }
        assert!(fast > 20, "{fast} chunks took the fast path");
    }
}
