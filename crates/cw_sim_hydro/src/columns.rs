//! Reads the voxel columns under hydro cells (ground height, soil store, sky-exposed water) and
//! writes water back into them.
//!
//! A hydro cell covers 4 x 4 voxel columns; a *chunk column* (32 x 32 voxel columns) holds 8 x 8
//! cells and is the unit of scanning. "Sky-exposed" water is the liquid above the first solid or
//! granular voxel of a column, scanning down from the top of the world; everything below that
//! first solid (cave ponds) is voxel water and left alone.

use crate::HydroError;
use crate::sediment::{MAX_CHANNELS, SedimentParams};
use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::UVec3;
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase};
use cw_sim::units::{
    CELL_VOXELS, CELLS_PER_CHUNK, FULL_FILL, VOXEL_UM, W_PER_FILL, W_PER_HU, fill_of_aux,
};
use cw_voxel::{ChunkSlot, Voxel, VoxelWorld};

/// Voxel columns per chunk column.
const COLUMNS: usize = (CHUNK_SIZE * CHUNK_SIZE) as usize;
/// Cells per chunk column.
pub const CELLS_PER_COLUMN: usize = (CELLS_PER_CHUNK * CELLS_PER_CHUNK) as usize;
/// Voxel columns per cell.
const COLUMNS_PER_CELL: f64 = (CELL_VOXELS * CELL_VOXELS) as f64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Gas,
    Liquid,
    Solid,
    Granular,
}

/// Per-material tables read from the registry (no material is ever matched by name or id,
/// except that the liquid used for write-back is the first liquid tagged `water`).
#[derive(Clone, Debug)]
pub struct MaterialTables {
    water: MaterialId,
    class: Vec<Class>,
    /// Saturated hydraulic conductivity in um/s (0 for liquids and gases).
    k_um_s: Vec<f32>,
    /// Porosity (0 for liquids and gases).
    porosity: Vec<f32>,
}

impl MaterialTables {
    /// Builds the tables; fails when the registry has no liquid tagged `water`.
    pub fn new(registry: &MaterialRegistry) -> Result<Self, HydroError> {
        let n = registry
            .iter()
            .map(|(id, _)| id.index() + 1)
            .max()
            .unwrap_or(0);
        let mut class = vec![Class::Gas; n];
        let mut k_um_s = vec![0.0; n];
        let mut porosity = vec![0.0; n];
        let mut water = None;
        for (id, m) in registry.iter() {
            let i = id.index();
            // Canopy-permeable matter is transparent to the top-down ground search.
            class[i] = match m.phase {
                _ if m.canopy_permeable => Class::Gas,
                Phase::Gas => Class::Gas,
                Phase::Liquid => Class::Liquid,
                Phase::Solid => Class::Solid,
                Phase::Granular => Class::Granular,
            };
            k_um_s[i] = m.hydraulic_conductivity_m_s().unwrap_or(0.0) * 1.0e6;
            porosity[i] = m.porosity().unwrap_or(0.0);
            if water.is_none() && m.phase == Phase::Liquid && m.tags.iter().any(|t| t == "water") {
                water = Some(id);
            }
        }
        let water = water.ok_or_else(|| {
            HydroError::Readback("the registry has no liquid tagged `water`".into())
        })?;
        Ok(Self {
            water,
            class,
            k_um_s,
            porosity,
        })
    }

    /// The liquid water is written back as.
    pub fn water(&self) -> MaterialId {
        self.water
    }

    fn class_of(&self, v: Voxel) -> Class {
        self.class
            .get(v.material().index())
            .copied()
            .unwrap_or(Class::Gas)
    }
}

/// A run of sky-exposed liquid voxels `y0..y1` in the voxel column `(x, z)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaterRun {
    /// Voxel x.
    pub x: i32,
    /// Voxel z.
    pub z: i32,
    /// Lowest voxel y of the run.
    pub y0: i32,
    /// One past the highest voxel y.
    pub y1: i32,
}

/// What a scan found in one voxel column.
#[derive(Clone, Copy, Debug, Default)]
struct Column {
    /// 0 searching for ground, 1 counting soil, 2 done.
    phase: u8,
    /// Index of the first free voxel above the ground.
    ground_y: i32,
    /// Sum of the fill levels (1..=255 per voxel) of the sky-exposed liquid.
    fill_sum: u32,
    /// One past the highest sky-exposed liquid voxel (`ground_y` if none).
    liquid_top: i32,
    /// Exclusive top of the currently open liquid run, -1 if none.
    run_top: i32,
    /// Material index of the ground voxel if it is granular, 0 otherwise.
    top: u16,
    soil_voxels: i32,
    /// Porosity-weighted soil depth in um.
    pore_um: f64,
    ks_um_s: f32,
    kb_um_s: f32,
}

/// The scan of one chunk column.
#[derive(Clone, Debug)]
pub struct ColumnProfile {
    /// Chunk column x.
    pub ccx: i32,
    /// Chunk column z.
    pub ccz: i32,
    /// False when an unloaded chunk was met above the ground of some column (or the column
    /// lies outside the world): nothing can be said about it.
    pub ready: bool,
    cols: Vec<Column>,
    /// Sky-exposed liquid runs, in scan order.
    pub runs: Vec<WaterRun>,
    /// Lowest chunk y that holds ground of this chunk column.
    pub lowest_ground_chunk: i32,
}

/// The aggregate of one cell (4 x 4 columns).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellScan {
    /// Mean ground height in um (exact: a multiple of 6250).
    pub ground_um: i32,
    /// Sky-exposed water in W (1/255 HU).
    pub water_w: u64,
    /// Soil store capacity in HU (porosity times granular depth, capped).
    pub soil_cap_hu: u32,
    /// Mean depth of the soil store in um (granular depth, capped); the capacity over it is the
    /// mean porosity.
    pub soil_depth_um: u32,
    /// Mean surface conductivity in um/s.
    pub ks_um_s: f32,
    /// Mean conductivity below the soil store in um/s.
    pub kb_um_s: f32,
    /// Material of the ground voxel of the highest of the 16 columns (the lowest index of equal
    /// ones) if it is granular: the material the water erodes. `None` for rock.
    pub surface: Option<MaterialId>,
}

/// Scans the chunk column `(ccx, ccz)`. `soil_cap_voxels` caps the soil store depth.
pub fn scan_column(
    world: &VoxelWorld,
    tables: &MaterialTables,
    ccx: i32,
    ccz: i32,
    soil_cap_voxels: i32,
) -> ColumnProfile {
    let bounds = world.bounds();
    let streamed = world.edits_need_loaded();
    let mut cols = vec![Column::default(); COLUMNS];
    let mut runs = Vec::new();
    let mut ready = true;
    let x0 = ccx * CHUNK_SIZE;
    let z0 = ccz * CHUNK_SIZE;
    if x0 < bounds.min.0.x
        || z0 < bounds.min.0.z
        || x0 + CHUNK_SIZE > bounds.max.0.x
        || z0 + CHUNK_SIZE > bounds.max.0.z
    {
        return ColumnProfile {
            ccx,
            ccz,
            ready: false,
            cols,
            runs,
            lowest_ground_chunk: 0,
        };
    }
    let cy_lo = bounds.min.0.y.div_euclid(CHUNK_SIZE);
    let cy_hi = (bounds.max.0.y - 1).div_euclid(CHUNK_SIZE);
    let mut lowest_ground_chunk = cy_hi;
    let mut open = COLUMNS;
    // Streamed worlds: whether a loaded chunk was met on the way down.
    let mut seen_loaded = false;

    // Closes the open run of a column at the voxel above `y_bottom`.
    fn close_run(col: &mut Column, x: i32, z: i32, y_bottom: i32, runs: &mut Vec<WaterRun>) {
        if col.run_top >= 0 {
            runs.push(WaterRun {
                x,
                z,
                y0: y_bottom,
                y1: col.run_top,
            });
            col.run_top = -1;
        }
    }

    for cy in (cy_lo..=cy_hi).rev() {
        if open == 0 {
            break;
        }
        let slot = world.slot(ChunkPos::new(ccx, cy, ccz));
        let y_base = cy * CHUNK_SIZE;
        let uniform: Option<Voxel> = match slot {
            Some(ChunkSlot::Uniform(v)) => Some(*v),
            None if !streamed => Some(Voxel::AIR),
            _ => None,
        };
        let chunk = match slot {
            Some(ChunkSlot::Mixed(c)) => Some(c),
            _ => None,
        };
        if slot.is_none() && streamed && !seen_loaded {
            // Above the loaded shell of the column: sky the streamer never loads.
            continue;
        }
        if streamed && !seen_loaded {
            // The first loaded chunk from the top must be the all-gas top of the shell
            // (the streamer loads at least 8 m of sky above the highest surface or water);
            // anything else means sky or water above it is still missing.
            seen_loaded = true;
            if !matches!(uniform, Some(v) if tables.class_of(v) == Class::Gas) {
                ready = false;
                for col in cols.iter_mut() {
                    col.phase = 2;
                }
                open = 0;
                continue;
            }
        }
        if slot.is_none() && streamed {
            // A hole below loaded chunks: columns still above their ground cannot be known;
            // soil counting stops.
            for col in cols.iter_mut() {
                match col.phase {
                    0 => {
                        ready = false;
                        col.phase = 2;
                        open -= 1;
                    }
                    1 => {
                        col.kb_um_s = 0.0;
                        col.phase = 2;
                        open -= 1;
                    }
                    _ => {}
                }
            }
            continue;
        }
        if let Some(v) = uniform
            && tables.class_of(v) == Class::Gas
        {
            for col in cols.iter_mut() {
                if col.phase == 1 {
                    col.kb_um_s = 0.0;
                    col.phase = 2;
                    open -= 1;
                }
            }
            // Open liquid runs continue through gas only after being closed by it: a gas
            // chunk ends them.
            for (k, col) in cols.iter_mut().enumerate() {
                if col.phase == 0 && col.run_top >= 0 {
                    let (x, z) = (x0 + (k as i32 % CHUNK_SIZE), z0 + (k as i32 / CHUNK_SIZE));
                    close_run(col, x, z, y_base + CHUNK_SIZE, &mut runs);
                }
            }
            continue;
        }
        for (k, col) in cols.iter_mut().enumerate() {
            if col.phase == 2 {
                continue;
            }
            let lx = k as i32 % CHUNK_SIZE;
            let lz = k as i32 / CHUNK_SIZE;
            let (x, z) = (x0 + lx, z0 + lz);
            // Bricks of 8 x 8 x 8 voxels: a brick of gas is skipped as a whole (it ends a
            // liquid run, or the soil count, exactly as its first voxel would).
            'rows: for by in (0..CHUNK_SIZE / 8).rev() {
                let brick = chunk
                    .map(|c| c.brick(UVec3::new((lx >> 3) as u32, by as u32, (lz >> 3) as u32)));
                let uni: Option<Voxel> = match (uniform, brick) {
                    (Some(v), _) => Some(v),
                    (None, Some(b)) => b.is_uniform(),
                    _ => Some(Voxel::AIR),
                };
                if let Some(v) = uni
                    && tables.class_of(v) == Class::Gas
                {
                    match col.phase {
                        0 => close_run(col, x, z, y_base + by * 8 + 8, &mut runs),
                        1 => {
                            col.kb_um_s = 0.0;
                            col.phase = 2;
                            open -= 1;
                        }
                        _ => {}
                    }
                    if col.phase == 2 {
                        break 'rows;
                    }
                    continue;
                }
                for ly8 in (0..8).rev() {
                    let ly = by * 8 + ly8;
                    let v = match (uni, brick) {
                        (Some(v), _) => v,
                        (None, Some(b)) => {
                            b.get(UVec3::new((lx & 7) as u32, ly8 as u32, (lz & 7) as u32))
                        }
                        _ => Voxel::AIR,
                    };
                    let y = y_base + ly;
                    let class = tables.class_of(v);
                    if col.phase == 0 {
                        match class {
                            Class::Gas => close_run(col, x, z, y + 1, &mut runs),
                            Class::Liquid => {
                                col.fill_sum += u32::from(fill_of_aux(v.aux()));
                                if col.run_top < 0 {
                                    col.run_top = y + 1;
                                    if col.liquid_top == 0 {
                                        col.liquid_top = y + 1;
                                    }
                                }
                            }
                            Class::Solid | Class::Granular => {
                                close_run(col, x, z, y + 1, &mut runs);
                                col.ground_y = y + 1;
                                if col.liquid_top == 0 {
                                    col.liquid_top = col.ground_y;
                                }
                                col.top = if class == Class::Granular {
                                    v.material().index() as u16
                                } else {
                                    0
                                };
                                col.ks_um_s = tables.k_um_s[v.material().index()];
                                lowest_ground_chunk = lowest_ground_chunk.min(cy);
                                if class == Class::Granular && soil_cap_voxels > 0 {
                                    col.phase = 1;
                                    col.soil_voxels = 1;
                                    col.pore_um = f64::from(tables.porosity[v.material().index()])
                                        * f64::from(VOXEL_UM);
                                } else {
                                    col.kb_um_s = col.ks_um_s;
                                    col.phase = 2;
                                    open -= 1;
                                }
                            }
                        }
                    } else {
                        // Soil store: granular voxels below the ground, down to the cap.
                        if class == Class::Granular && col.soil_voxels < soil_cap_voxels {
                            col.soil_voxels += 1;
                            col.pore_um += f64::from(tables.porosity[v.material().index()])
                                * f64::from(VOXEL_UM);
                        } else {
                            col.kb_um_s = match class {
                                Class::Solid | Class::Granular => {
                                    tables.k_um_s[v.material().index()]
                                }
                                _ => 0.0,
                            };
                            col.phase = 2;
                            open -= 1;
                        }
                    }
                    if col.phase == 2 {
                        break 'rows;
                    }
                }
            }
        }
    }
    if streamed && !seen_loaded {
        ready = false;
    }
    // Columns that reached the bottom of the world.
    for (k, col) in cols.iter_mut().enumerate() {
        match col.phase {
            0 => {
                let (x, z) = (x0 + (k as i32 % CHUNK_SIZE), z0 + (k as i32 / CHUNK_SIZE));
                close_run(col, x, z, bounds.min.0.y, &mut runs);
                col.ground_y = bounds.min.0.y;
                if col.liquid_top == 0 {
                    col.liquid_top = col.ground_y;
                }
            }
            1 => col.kb_um_s = 0.0,
            _ => {}
        }
    }
    ColumnProfile {
        ccx,
        ccz,
        ready,
        cols,
        runs,
        lowest_ground_chunk,
    }
}

impl ColumnProfile {
    /// The aggregate of cell `(cx, cz)` of this chunk column (`0..8` each).
    pub fn cell(&self, cx: i32, cz: i32) -> CellScan {
        let mut ground = 0i64;
        let mut fill = 0u64;
        let mut pore = 0.0f64;
        let mut depth = 0i64;
        let mut ks = 0.0f64;
        let mut kb = 0.0f64;
        let mut highest = (i32::MIN, 0u16);
        for j in 0..CELL_VOXELS {
            for i in 0..CELL_VOXELS {
                let lx = cx * CELL_VOXELS + i;
                let lz = cz * CELL_VOXELS + j;
                let c = &self.cols[(lz * CHUNK_SIZE + lx) as usize];
                if c.ground_y > highest.0 {
                    highest = (c.ground_y, c.top);
                }
                ground += i64::from(c.ground_y);
                fill += u64::from(c.fill_sum);
                pore += c.pore_um;
                depth += i64::from(c.soil_voxels);
                ks += f64::from(c.ks_um_s);
                kb += f64::from(c.kb_um_s);
            }
        }
        CellScan {
            // 16 columns, VOXEL_UM per voxel: sum * 100000 / 16 = sum * 6250.
            ground_um: (ground * i64::from(VOXEL_UM) / COLUMNS_PER_CELL as i64) as i32,
            water_w: fill * W_PER_FILL,
            soil_cap_hu: (pore / COLUMNS_PER_CELL).round() as u32,
            soil_depth_um: (depth * i64::from(VOXEL_UM) / COLUMNS_PER_CELL as i64) as u32,
            ks_um_s: (ks / COLUMNS_PER_CELL) as f32,
            kb_um_s: (kb / COLUMNS_PER_CELL) as f32,
            surface: if highest.1 == 0 {
                None
            } else {
                MaterialId::from_index(usize::from(highest.1))
            },
        }
    }

    /// Height of the ground of voxel column `(lx, lz)` of this chunk column (`0..32` each): the
    /// index of the first free voxel above it.
    pub fn ground_y(&self, lx: i32, lz: i32) -> i32 {
        self.cols[(lz * CHUNK_SIZE + lx) as usize].ground_y
    }

    /// Material of the ground voxel of column `(lx, lz)` if it is granular.
    pub fn top_material(&self, lx: i32, lz: i32) -> Option<MaterialId> {
        match self.cols[(lz * CHUNK_SIZE + lx) as usize].top {
            0 => None,
            t => MaterialId::from_index(usize::from(t)),
        }
    }
}

/// Bit 0 of `Voxel::state` marks granular voxels that were moved by a simulation (remolded:
/// no cohesion). Keep equal to `cw_sim_granular::props::REMOLDED_STATE_BIT` (checked by a
/// test).
pub const REMOLDED_STATE_BIT: u8 = 1;

/// Applies the voxel debts of one cell: per channel, a positive number of voxels of the channel's
/// material to deposit, or a negative number to remove, using the fresh scan of its chunk column
/// (which is updated as voxels change). Returns what was actually applied, same sign convention.
///
/// Column choice is deterministic (ties between columns are broken from a start column given by a hash of the cell and the column heights). A removal takes, when the cell has a **face** (a column whose
/// top voxels are of the wanted material and have free gas beside them over a height of more
/// than the repose step `tan(phi) x 4` voxels that the bed erosion itself can leave, as at a cut
/// bank), the
/// lowest voxel of the exposed run of the column with the lowest such voxel (ties: the higher
/// column, then the lowest index): the toe of the face. The voxels above it are then unsupported
/// and the granular simulation drops them, which is how an eroded toe undercuts a bank. Without
/// a face (the flat bed of a river) it takes the **highest** of the 16 columns whose ground
/// voxel is of the wanted material (the lowest index of equal ones). A deposit lands on
/// the **lowest** column (the lowest index of equal ones) whose cell above the ground is free
/// gas, as a remolded voxel. Edits into unloaded chunks fail and stop the loop (the debt stays).
pub fn apply_bed_debt(
    world: &mut VoxelWorld,
    tables: &MaterialTables,
    sediment: &SedimentParams,
    profile: &mut ColumnProfile,
    cell_x: i32,
    cell_z: i32,
    debt: &[i32; MAX_CHANNELS],
) -> [i32; MAX_CHANNELS] {
    let mut applied = [0i32; MAX_CHANNELS];
    if !profile.ready {
        return applied;
    }
    let lcx = cell_x.rem_euclid(CELLS_PER_CHUNK);
    let lcz = cell_z.rem_euclid(CELLS_PER_CHUNK);
    let mut cols = [0usize; 16];
    for j in 0..CELL_VOXELS {
        for i in 0..CELL_VOXELS {
            let lx = lcx * CELL_VOXELS + i;
            let lz = lcz * CELL_VOXELS + j;
            cols[(j * CELL_VOXELS + i) as usize] = (lz * CHUNK_SIZE + lx) as usize;
        }
    }
    let xz = |k: usize| -> (i32, i32) {
        (
            profile.ccx * CHUNK_SIZE + (k as i32 % CHUNK_SIZE),
            profile.ccz * CHUNK_SIZE + (k as i32 / CHUNK_SIZE),
        )
    };
    for channel in 0..sediment.len() {
        let want = debt[channel];
        let Some(material) = sediment.material(channel) else {
            continue;
        };
        let mat_index = material.index() as u16;
        for _ in 0..want.unsigned_abs() {
            // Ties between columns are broken from a start column that depends on the cell and
            // on the heights of its columns (a hash, so deterministic): always taking the lowest
            // index would put every voxel of a deposit on the first row of every cell and draw
            // stripes over a flooded plain.
            let sum: i64 = cols
                .iter()
                .map(|&k| i64::from(profile.cols[k].ground_y))
                .sum();
            let h = (cell_x as u32).wrapping_mul(0x9E37_79B1)
                ^ (cell_z as u32).wrapping_mul(0x85EB_CA6B)
                ^ (sum as u32).wrapping_mul(0xC2B2_AE35);
            let start = ((h ^ (h >> 15)) % 16) as usize;
            let order: [usize; 16] = std::array::from_fn(|j| cols[(start + j) % 16]);
            if want < 0 {
                // A face is higher than the largest step the bed erosion itself leaves (the
                // repose limit over a cell, in voxels).
                let min_face = sediment.channels()[channel].repose_tan * f64::from(CELL_VOXELS);
                let (k, y) = if let Some(toe) =
                    face_toe(world, tables, profile, &order, &xz, mat_index, min_face)
                {
                    toe
                } else {
                    // Highest column whose ground voxel is this material.
                    let mut best: Option<usize> = None;
                    for &k in &order {
                        let c = &profile.cols[k];
                        if c.top == mat_index
                            && best.is_none_or(|b| c.ground_y > profile.cols[b].ground_y)
                        {
                            best = Some(k);
                        }
                    }
                    let Some(k) = best else {
                        break;
                    };
                    (k, profile.cols[k].ground_y - 1)
                };
                let (x, z) = xz(k);
                if !world.set(VoxelPos::new(x, y, z), Voxel::AIR) {
                    break;
                }
                applied[channel] -= 1;
                if y < profile.cols[k].ground_y - 1 {
                    // A voxel under the top: what is above it is unsupported and falls by one
                    // voxel, so the ground of the column drops by one.
                    profile.cols[k].ground_y -= 1;
                    continue;
                }
                // The new ground: the first solid or granular voxel below.
                let floor = world.bounds().min.0.y;
                let mut yy = y - 1;
                let mut top = 0u16;
                while yy >= floor {
                    let v = world.get(VoxelPos::new(x, yy, z));
                    match tables.class_of(v) {
                        Class::Gas | Class::Liquid => yy -= 1,
                        Class::Granular => {
                            top = v.material().index() as u16;
                            break;
                        }
                        Class::Solid => break,
                    }
                }
                let c = &mut profile.cols[k];
                c.ground_y = yy.max(floor - 1) + 1;
                c.top = top;
            } else {
                // Lowest column with free gas above the ground.
                let mut best: Option<usize> = None;
                for &k in &order {
                    let c = &profile.cols[k];
                    if best.is_some_and(|b| c.ground_y >= profile.cols[b].ground_y) {
                        continue;
                    }
                    let (x, z) = xz(k);
                    let above = world.get(VoxelPos::new(x, c.ground_y, z));
                    if tables.class_of(above) == Class::Gas {
                        best = Some(k);
                    }
                }
                let Some(k) = best else {
                    break;
                };
                let (x, z) = xz(k);
                let y = profile.cols[k].ground_y;
                let voxel = Voxel::from_material(material).with_state(REMOLDED_STATE_BIT);
                if !world.set(VoxelPos::new(x, y, z), voxel) {
                    break;
                }
                applied[channel] += 1;
                let c = &mut profile.cols[k];
                c.ground_y = y + 1;
                c.top = mat_index;
            }
        }
    }
    applied
}

/// The toe of a face in the cell, see [`apply_bed_debt`]: `(column index, voxel y)`.
fn face_toe(
    world: &VoxelWorld,
    tables: &MaterialTables,
    profile: &ColumnProfile,
    cols: &[usize; 16],
    xz: &dyn Fn(usize) -> (i32, i32),
    mat_index: u16,
    min_face_voxels: f64,
) -> Option<(usize, i32)> {
    let granular_of = |x: i32, y: i32, z: i32| {
        let v = world.get(VoxelPos::new(x, y, z));
        tables.class_of(v) == Class::Granular && v.material().index() as u16 == mat_index
    };
    let free =
        |x: i32, y: i32, z: i32| tables.class_of(world.get(VoxelPos::new(x, y, z))) == Class::Gas;
    let open_side = |x: i32, y: i32, z: i32| {
        free(x - 1, y, z) || free(x + 1, y, z) || free(x, y, z - 1) || free(x, y, z + 1)
    };
    let floor = world.bounds().min.0.y;
    let mut best: Option<(usize, i32)> = None;
    for &k in cols {
        let c = &profile.cols[k];
        if c.top != mat_index {
            continue;
        }
        let (x, z) = xz(k);
        let mut y = c.ground_y - 1;
        if !open_side(x, y, z) {
            continue;
        }
        while y > floor && granular_of(x, y - 1, z) && open_side(x, y - 1, z) {
            y -= 1;
        }
        if f64::from(c.ground_y - y) <= min_face_voxels {
            continue;
        }
        let better = match best {
            None => true,
            Some((b, by)) => y < by || (y == by && c.ground_y > profile.cols[b].ground_y),
        };
        if better {
            best = Some((k, y));
        }
    }
    best
}

/// How much of a cell's water [`pour_cell`] could place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PourResult {
    /// Water written into voxels, in W.
    pub placed_w: u64,
    /// Liquid voxels that were already there above the ground and were overwritten, in W
    /// (they are part of `placed_w`'s budget: the caller adds this to the water it keeps).
    pub replaced_w: u64,
}

/// Writes `w_total` W of water into the 16 columns of cell `(cell_x, cell_z)` (absolute cell
/// coordinates) as full voxels plus one partial voxel per column, using the scan of its chunk
/// column. The water surface is a common level over the column bottoms; the last fill steps go
/// to the first columns, so at most one fill step of the remainder (6250 W) is left over.
/// Liquid voxels already standing above the ground of these columns are replaced and counted
/// in the budget. Returns `None` (nothing written) when the chunk column is not ready.
pub fn pour_cell(
    world: &mut VoxelWorld,
    tables: &MaterialTables,
    profile: &ColumnProfile,
    cell_x: i32,
    cell_z: i32,
    w_total: u64,
) -> Option<PourResult> {
    if !profile.ready {
        return None;
    }
    let lcx = cell_x.rem_euclid(CELLS_PER_CHUNK);
    let lcz = cell_z.rem_euclid(CELLS_PER_CHUNK);
    let mut bases = [0i64; 16];
    let mut tops = [0i32; 16];
    let mut coords = [(0i32, 0i32); 16];
    let mut replaced_fill = 0u64;
    for j in 0..CELL_VOXELS {
        for i in 0..CELL_VOXELS {
            let k = (j * CELL_VOXELS + i) as usize;
            let lx = lcx * CELL_VOXELS + i;
            let lz = lcz * CELL_VOXELS + j;
            let c = &profile.cols[(lz * CHUNK_SIZE + lx) as usize];
            bases[k] = i64::from(c.ground_y) * i64::from(FULL_FILL);
            tops[k] = c.liquid_top;
            replaced_fill += u64::from(c.fill_sum);
            coords[k] = (profile.ccx * CHUNK_SIZE + lx, profile.ccz * CHUNK_SIZE + lz);
        }
    }
    let replaced_w = replaced_fill * W_PER_FILL;
    let budget = (w_total + replaced_w) / W_PER_FILL; // fill steps available
    // Highest common level L (in fill steps) with volume(L) <= budget.
    let volume = |level: i64| -> i64 { bases.iter().map(|&b| (level - b).max(0)).sum() };
    let b_min = *bases.iter().min().unwrap_or(&0);
    let (mut lo, mut hi) = (b_min, b_min + budget as i64 + 1);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if volume(mid) <= budget as i64 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let level = lo;
    let mut left = budget as i64 - volume(level);
    // One more step for the first columns that sit at or below the level.
    let mut extra = [0i64; 16];
    for k in 0..16 {
        if left > 0 && bases[k] <= level {
            extra[k] = 1;
            left -= 1;
        }
    }
    let water = Voxel::from_material(tables.water());
    let mut placed = 0u64;
    for k in 0..16 {
        let (x, z) = coords[k];
        let base_y = (bases[k] / i64::from(FULL_FILL)) as i32;
        let fill = ((level - bases[k]).max(0) + extra[k]) as u32;
        let full = (fill / u32::from(FULL_FILL)) as i32;
        let partial = (fill % u32::from(FULL_FILL)) as u8;
        // Clear what stood there above the new surface, then write the water.
        let new_top = base_y + full + i32::from(partial > 0);
        if tops[k] > new_top {
            world.fill_box(
                VoxelPos::new(x, new_top, z),
                VoxelPos::new(x + 1, tops[k], z + 1),
                Voxel::AIR,
            );
        }
        if full > 0 {
            world.fill_box(
                VoxelPos::new(x, base_y, z),
                VoxelPos::new(x + 1, base_y + full, z + 1),
                water.with_aux(FULL_FILL),
            );
        }
        if partial > 0 {
            world.set(VoxelPos::new(x, base_y + full, z), water.with_aux(partial));
        }
        placed += u64::from(fill);
    }
    let placed_w = placed * W_PER_FILL;
    // Anything left in `replaced_w` that did not fit is the caller's remainder too.
    Some(PourResult {
        placed_w,
        replaced_w,
    })
}

/// Removes the sky-exposed liquid runs found by a scan from the world. Runs of neighbouring
/// columns with the same vertical extent are merged into boxes first (a lake is a handful of
/// boxes, not a thousand columns).
pub fn remove_runs(world: &mut VoxelWorld, runs: &[WaterRun]) {
    for (x0, x1, z0, z1, y0, y1) in merge_runs(runs) {
        world.fill_box(
            VoxelPos::new(x0, y0, z0),
            VoxelPos::new(x1, y1, z1),
            Voxel::AIR,
        );
    }
}

/// Boxes `(x0, x1, z0, z1, y0, y1)` (exclusive maxima) that cover exactly the voxels of `runs`,
/// in a deterministic order.
fn merge_runs(runs: &[WaterRun]) -> Vec<(i32, i32, i32, i32, i32, i32)> {
    let mut sorted: Vec<&WaterRun> = runs.iter().collect();
    sorted.sort_unstable_by_key(|r| (r.y0, r.y1, r.z, r.x));
    // Intervals along x of one row (same y extent and z).
    let mut rows: Vec<(i32, i32, i32, i32, i32)> = Vec::new(); // (y0, y1, z, x0, x1)
    for r in sorted {
        match rows.last_mut() {
            Some(row) if row.0 == r.y0 && row.1 == r.y1 && row.2 == r.z && row.4 == r.x => {
                row.4 = r.x + 1;
            }
            _ => rows.push((r.y0, r.y1, r.z, r.x, r.x + 1)),
        }
    }
    // Rows with the same y extent and x interval in consecutive z are stacked into one box.
    let mut by_extent = rows;
    by_extent.sort_unstable_by_key(|r| (r.0, r.1, r.3, r.4, r.2));
    let mut boxes: Vec<(i32, i32, i32, i32, i32, i32)> = Vec::new();
    for (y0, y1, z, x0, x1) in by_extent {
        match boxes.last_mut() {
            Some(b) if b.4 == y0 && b.5 == y1 && b.0 == x0 && b.1 == x1 && b.3 == z => {
                b.3 = z + 1;
            }
            _ => boxes.push((x0, x1, z, z + 1, y0, y1)),
        }
    }
    boxes
}

/// Remainder helper: splits W into whole HU and the part below one HU.
pub fn split_w(w: u64) -> (u64, u64) {
    (w / W_PER_HU, w % W_PER_HU)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(x: i32, z: i32, y0: i32, y1: i32) -> WaterRun {
        WaterRun { x, z, y0, y1 }
    }

    #[test]
    fn merged_boxes_cover_the_runs_exactly() {
        let mut runs = Vec::new();
        for z in 0..4 {
            for x in 0..6 {
                runs.push(run(x, z, 10, 20));
            }
        }
        // A ragged edge and a column with another extent.
        runs.push(run(6, 0, 10, 20));
        runs.push(run(2, 1, 5, 8));
        let boxes = merge_runs(&runs);
        assert!(boxes.len() <= 4, "{boxes:?}");
        let mut covered = std::collections::BTreeSet::new();
        for (x0, x1, z0, z1, y0, y1) in boxes {
            for z in z0..z1 {
                for x in x0..x1 {
                    for y in y0..y1 {
                        assert!(covered.insert((x, y, z)), "voxel covered twice");
                    }
                }
            }
        }
        let expected: std::collections::BTreeSet<(i32, i32, i32)> = runs
            .iter()
            .flat_map(|r| (r.y0..r.y1).map(move |y| (r.x, y, r.z)))
            .collect();
        assert_eq!(covered, expected);
    }
}
