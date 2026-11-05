//! The water cellular automaton on one chunk.
//!
//! The chunk and a one-voxel halo are copied into a local array (34^3 cells); the sweeps run in
//! place on the copy and the changed bricks and halo cells are handed back. Moves only ever
//! transfer fill between two neighbouring cells, so the fill of the chunk plus its halo is
//! conserved exactly by construction (the tests and `check_conservation` verify it). Chunks of
//! one checkerboard phase are never adjacent, so their copies (and halos) do not overlap and
//! the phase runs in parallel; results are applied serially in chunk order, which makes the
//! outcome independent of the number of threads.
//!
//! Rules of one sweep, for every liquid cell of the chunk in ascending y, z, x order:
//! 1. **Fall.** Gas below: the whole content moves down. The same liquid below: as much as fits
//!    (up to full). A lighter liquid below: the two voxels swap (data-driven layering).
//! 2. **Spread.** What is left is shared with the horizontal neighbours that are gas or hold
//!    the same liquid with at least two fill steps less: the cell and those neighbours end with
//!    the same fill (the remainder stays), so levels equalise without oscillating.
//!
//! No hydrostatic pressure: water does not rise above the level it came from, so U-tubes and
//! communicating vessels with a connection below both surfaces stay at different levels.

use crate::props::{FULL, GAS, LIQUID, Props, WALL, fill_of, liquid};
use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::{BrickPos, ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, UVec3};
use cw_voxel::{Brick, BrickArray, ChunkSlot, Voxel, VoxelWorld};

/// Edge of the padded local array.
pub(crate) const P: usize = CHUNK_SIZE as usize + 2;
const SY: usize = P * P;
const SZ: usize = P;
const CELLS: usize = P * P * P;
const INTERIOR: usize = CHUNK_SIZE as usize;

#[inline]
fn idx(x: usize, y: usize, z: usize) -> usize {
    y * SY + z * SZ + x
}

/// Changed bricks of the chunk and changed cells of its halo.
type Changes = (Vec<(BrickPos, Brick)>, Vec<(IVec3, Voxel)>);

/// How a chunk is simulated.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    /// Sweeps per tick.
    pub sweeps: u32,
    /// Tick number (rotates the neighbour order).
    pub tick: u64,
    /// Verify the conservation of fill.
    pub check: bool,
}

/// Result of simulating one chunk.
pub(crate) struct ChunkResult {
    /// The chunk.
    pub cp: ChunkPos,
    /// Changed bricks of the chunk.
    pub bricks: Vec<(BrickPos, Brick)>,
    /// Changed cells of the halo (the neighbouring chunks).
    pub halo: Vec<(IVec3, Voxel)>,
    /// Whether any cell changed.
    pub changed: bool,
    /// Liquid cells at the start (interior).
    pub liquid_cells: u32,
    /// Sum of fill over the padded array before.
    pub fill_before: u64,
    /// Sum of fill over the padded array after (0 unless checked).
    pub fill_after: u64,
}

/// Ground maps around a chunk column in window mode: the sky above the ground is a wall.
pub(crate) struct SkyWalls<'a> {
    /// The chunk's own column.
    pub own: &'a [i32],
    /// Columns at -x, +x, -z, +z; `None` outside the window (a wall) or unresolved.
    pub side: [Option<&'a [i32]>; 4],
}

/// Reusable working memory of one thread.
pub(crate) struct Local {
    vox: Vec<u32>,
    cls: Vec<u8>,
    /// Liquid cells per padded layer (interior columns only are swept, halo cells count as
    /// well; the count only decides whether a layer can be skipped).
    layer: [u32; P],
    brick_touched: [bool; 64],
    halo_touched: Vec<u32>,
    changed: bool,
}

impl Default for Local {
    fn default() -> Self {
        Self {
            vox: vec![0; CELLS],
            cls: vec![WALL; CELLS],
            layer: [0; P],
            brick_touched: [false; 64],
            halo_touched: Vec::new(),
            changed: false,
        }
    }
}

impl Local {
    #[inline]
    fn put(&mut self, i: usize, props: &Props, v: Voxel) {
        self.vox[i] = v.raw();
        self.cls[i] = props.class_of(v);
    }

    /// Copies the chunk and its halo from the world. Cells of unloaded chunks and outside the
    /// world are walls.
    fn load(&mut self, world: &VoxelWorld, props: &Props, cp: ChunkPos) {
        self.vox.fill(0);
        self.cls.fill(WALL);
        self.halo_touched.clear();
        self.brick_touched = [false; 64];
        self.changed = false;
        let bounds = world.bounds();
        let streamed = world.edits_need_loaded();
        // Interior.
        match world.slot(cp) {
            Some(ChunkSlot::Uniform(v)) => {
                let class = props.class_of(*v);
                for y in 1..=INTERIOR {
                    for z in 1..=INTERIOR {
                        let row = idx(1, y, z);
                        self.vox[row..row + INTERIOR].fill(v.raw());
                        self.cls[row..row + INTERIOR].fill(class);
                    }
                }
            }
            Some(ChunkSlot::Mixed(chunk)) => {
                let mut arr: BrickArray = [Voxel::AIR; 512];
                for bz in 0..4usize {
                    for by in 0..4usize {
                        for bx in 0..4usize {
                            let brick = chunk.brick(UVec3::new(bx as u32, by as u32, bz as u32));
                            if let Some(v) = brick.is_uniform() {
                                let class = props.class_of(v);
                                for ly in 0..8 {
                                    for lz in 0..8 {
                                        let row = idx(1 + bx * 8, 1 + by * 8 + ly, 1 + bz * 8 + lz);
                                        self.vox[row..row + 8].fill(v.raw());
                                        self.cls[row..row + 8].fill(class);
                                    }
                                }
                            } else {
                                brick.write_to(&mut arr);
                                for ly in 0..8 {
                                    for lz in 0..8 {
                                        let row = idx(1 + bx * 8, 1 + by * 8 + ly, 1 + bz * 8 + lz);
                                        for lx in 0..8 {
                                            // Brick linear index is x-fastest: x + 8 (y + 8 z).
                                            let v = arr[lx + 8 * (ly + 8 * lz)];
                                            self.vox[row + lx] = v.raw();
                                            self.cls[row + lx] = props.class_of(v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            None => {
                if !streamed {
                    for y in 1..=INTERIOR {
                        for z in 1..=INTERIOR {
                            let row = idx(1, y, z);
                            self.cls[row..row + INTERIOR].fill(GAS);
                        }
                    }
                }
            }
        }
        // Halo: the six faces of the neighbouring chunks.
        let dirs = [
            IVec3::new(-1, 0, 0),
            IVec3::new(1, 0, 0),
            IVec3::new(0, -1, 0),
            IVec3::new(0, 1, 0),
            IVec3::new(0, 0, -1),
            IVec3::new(0, 0, 1),
        ];
        for d in dirs {
            let ncp = ChunkPos(cp.0 + d);
            if !bounds.contains(VoxelPos(ncp.origin().0)) {
                continue;
            }
            let slot = world.slot(ncp);
            let sign = d.x + d.y + d.z;
            // Padded and neighbour-local coordinate of the face along its normal.
            let (pad_fixed, loc_fixed) = if sign < 0 {
                (0, (CHUNK_SIZE - 1) as u32)
            } else {
                (INTERIOR + 1, 0)
            };
            for a in 0..INTERIOR {
                for b in 0..INTERIOR {
                    let (pi, local) = if d.x != 0 {
                        (
                            idx(pad_fixed, 1 + a, 1 + b),
                            UVec3::new(loc_fixed, a as u32, b as u32),
                        )
                    } else if d.y != 0 {
                        (
                            idx(1 + a, pad_fixed, 1 + b),
                            UVec3::new(a as u32, loc_fixed, b as u32),
                        )
                    } else {
                        (
                            idx(1 + a, 1 + b, pad_fixed),
                            UVec3::new(a as u32, b as u32, loc_fixed),
                        )
                    };
                    let v = match slot {
                        Some(ChunkSlot::Uniform(v)) => Some(*v),
                        Some(ChunkSlot::Mixed(c)) => Some(c.get(local)),
                        None if !streamed => Some(Voxel::AIR),
                        None => None,
                    };
                    if let Some(v) = v {
                        self.put(pi, props, v);
                    }
                }
            }
        }
    }

    /// Marks everything above the ground of each column as a wall (window mode).
    fn apply_sky_walls(&mut self, y_base: i32, walls: &SkyWalls<'_>) {
        for pz in 0..P {
            for px in 0..P {
                // Ground of the column, `None`: the whole column is a wall.
                let g: Option<i32> = match (px, pz) {
                    (1..=INTERIOR, 1..=INTERIOR) => Some(walls.own[(pz - 1) * INTERIOR + (px - 1)]),
                    (0, 1..=INTERIOR) => {
                        walls.side[0].map(|m| m[(pz - 1) * INTERIOR + INTERIOR - 1])
                    }
                    (_, 1..=INTERIOR) if px == INTERIOR + 1 => {
                        walls.side[1].map(|m| m[(pz - 1) * INTERIOR])
                    }
                    (1..=INTERIOR, 0) => {
                        walls.side[2].map(|m| m[(INTERIOR - 1) * INTERIOR + (px - 1)])
                    }
                    (1..=INTERIOR, _) if pz == INTERIOR + 1 => walls.side[3].map(|m| m[px - 1]),
                    _ => None,
                };
                // First padded layer that is sky: world y = y_base + py - 1 >= ground.
                let start = match g {
                    None => 0,
                    Some(g) => (i64::from(g) - i64::from(y_base) + 1).clamp(0, P as i64) as usize,
                };
                for py in start..P {
                    self.cls[idx(px, py, pz)] = WALL;
                }
            }
        }
    }

    fn count_layers(&mut self) -> u64 {
        self.layer = [0; P];
        let mut fill = 0u64;
        for py in 0..P {
            let mut n = 0;
            for pz in 0..P {
                let row = idx(0, py, pz);
                for i in row..row + P {
                    if self.cls[i] == LIQUID {
                        n += 1;
                        fill += u64::from(fill_of(Voxel::from_raw(self.vox[i])));
                    }
                }
            }
            self.layer[py] = n;
        }
        fill
    }

    #[inline]
    fn touch(&mut self, i: usize, px: usize, py: usize, pz: usize) {
        if (1..=INTERIOR).contains(&px)
            && (1..=INTERIOR).contains(&py)
            && (1..=INTERIOR).contains(&pz)
        {
            let bi = ((px - 1) >> 3) + 4 * (((py - 1) >> 3) + 4 * ((pz - 1) >> 3));
            self.brick_touched[bi] = true;
        } else {
            self.halo_touched.push(i as u32);
        }
        self.changed = true;
    }

    /// Writes a liquid voxel into a cell that is gas or liquid.
    #[inline]
    fn set_liquid(&mut self, i: usize, px: usize, py: usize, pz: usize, v: Voxel) {
        if self.cls[i] != LIQUID {
            self.cls[i] = LIQUID;
            self.layer[py] += 1;
        }
        self.vox[i] = v.raw();
        self.touch(i, px, py, pz);
    }

    /// Empties a liquid cell.
    #[inline]
    fn set_gas(&mut self, i: usize, px: usize, py: usize, pz: usize) {
        if self.cls[i] == LIQUID {
            self.layer[py] -= 1;
        }
        self.cls[i] = GAS;
        self.vox[i] = 0;
        self.touch(i, px, py, pz);
    }

    /// One in-place sweep over the interior. Returns whether anything moved.
    fn sweep(&mut self, props: &Props, rot: usize) -> bool {
        let before = self.changed;
        self.changed = false;
        for py in 1..=INTERIOR {
            if self.layer[py] == 0 {
                continue;
            }
            for pz in 1..=INTERIOR {
                let row = idx(0, py, pz);
                for px in 1..=INTERIOR {
                    let i = row + px;
                    if self.cls[i] == LIQUID {
                        self.update_cell(i, px, py, pz, props, rot);
                    }
                }
            }
        }
        let moved = self.changed;
        self.changed |= before;
        moved
    }

    fn update_cell(
        &mut self,
        i: usize,
        px: usize,
        py: usize,
        pz: usize,
        props: &Props,
        rot: usize,
    ) {
        let v = Voxel::from_raw(self.vox[i]);
        let m = v.material();
        let mut f = fill_of(v);
        // 1. Fall.
        let b = i - SY;
        match self.cls[b] {
            GAS => {
                self.set_liquid(b, px, py - 1, pz, liquid(m, f));
                self.set_gas(i, px, py, pz);
                return;
            }
            LIQUID => {
                let vb = Voxel::from_raw(self.vox[b]);
                let mb = vb.material();
                if mb == m {
                    let fb = fill_of(vb);
                    let space = FULL - fb;
                    if space > 0 {
                        let mv = f.min(space);
                        self.set_liquid(b, px, py - 1, pz, liquid(m, fb + mv));
                        f -= mv;
                        if f == 0 {
                            self.set_gas(i, px, py, pz);
                            return;
                        }
                        self.set_liquid(i, px, py, pz, liquid(m, f));
                    }
                } else if props.density(m) > props.density(mb) {
                    let fb = fill_of(vb);
                    self.set_liquid(b, px, py - 1, pz, liquid(m, f));
                    self.set_liquid(i, px, py, pz, liquid(mb, fb));
                    return;
                }
            }
            _ => {}
        }
        // 2. Spread to the horizontal neighbours with at least two steps less.
        let nb = [i - 1, i + 1, i - SZ, i + SZ];
        let mut cand = [0usize; 4];
        let mut cfill = [0u32; 4];
        let mut n = 0;
        for k in 0..4 {
            let j = nb[(k + rot) & 3];
            match self.cls[j] {
                GAS => {
                    cand[n] = j;
                    cfill[n] = 0;
                    n += 1;
                }
                LIQUID => {
                    let vn = Voxel::from_raw(self.vox[j]);
                    if vn.material() == m {
                        let fnb = fill_of(vn);
                        if fnb + 2 <= f {
                            cand[n] = j;
                            cfill[n] = fnb;
                            n += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        if n == 0 {
            return;
        }
        let mut active = [true; 4];
        let mut count = n;
        let (total, share) = loop {
            let total = f + (0..n).filter(|&k| active[k]).map(|k| cfill[k]).sum::<u32>();
            let share = total / (count as u32 + 1);
            let mut removed = false;
            for k in 0..n {
                if active[k] && cfill[k] >= share {
                    active[k] = false;
                    count -= 1;
                    removed = true;
                }
            }
            if !removed || count == 0 {
                break (total, share);
            }
        };
        if count == 0 {
            return;
        }
        for k in 0..n {
            if !active[k] {
                continue;
            }
            let j = cand[k];
            let (jx, jy, jz) = coords_of(j, px, py, pz, i);
            self.set_liquid(j, jx, jy, jz, liquid(m, share));
        }
        let left = total - count as u32 * share;
        self.set_liquid(i, px, py, pz, liquid(m, left));
    }

    /// Collects the changed bricks and halo cells.
    fn finish(&mut self, cp: ChunkPos) -> Changes {
        let mut bricks = Vec::new();
        let b0 = cp.brick_origin().0;
        let mut arr: BrickArray = [Voxel::AIR; 512];
        for bi in 0..64usize {
            if !self.brick_touched[bi] {
                continue;
            }
            let (bx, by, bz) = (bi % 4, (bi / 4) % 4, bi / 16);
            for ly in 0..8 {
                for lz in 0..8 {
                    let row = idx(1 + bx * 8, 1 + by * 8 + ly, 1 + bz * 8 + lz);
                    for lx in 0..8 {
                        arr[lx + 8 * (ly + 8 * lz)] = Voxel::from_raw(self.vox[row + lx]);
                    }
                }
            }
            bricks.push((
                BrickPos(b0 + IVec3::new(bx as i32, by as i32, bz as i32)),
                Brick::from_array(&arr),
            ));
        }
        self.halo_touched.sort_unstable();
        self.halo_touched.dedup();
        let origin = cp.origin().0;
        let halo = self
            .halo_touched
            .iter()
            .map(|&i| {
                let i = i as usize;
                let (px, py, pz) = (i % SZ, i / SY, (i % SY) / SZ);
                (
                    origin + IVec3::new(px as i32 - 1, py as i32 - 1, pz as i32 - 1),
                    Voxel::from_raw(self.vox[i]),
                )
            })
            .collect();
        (bricks, halo)
    }
}

/// Padded coordinates of neighbour cell `j` of cell `i` at `(px, py, pz)`.
#[inline]
fn coords_of(j: usize, px: usize, py: usize, pz: usize, i: usize) -> (usize, usize, usize) {
    if j + 1 == i {
        (px - 1, py, pz)
    } else if j == i + 1 {
        (px + 1, py, pz)
    } else if j + SZ == i {
        (px, py, pz - 1)
    } else {
        (px, py, pz + 1)
    }
}

/// Simulates `sweeps` sweeps on chunk `cp` against the read-only world.
pub(crate) fn simulate_chunk(
    local: &mut Local,
    world: &VoxelWorld,
    props: &Props,
    cp: ChunkPos,
    walls: Option<&SkyWalls<'_>>,
    params: Params,
) -> ChunkResult {
    local.load(world, props, cp);
    if let Some(w) = walls {
        local.apply_sky_walls(cp.0.y * CHUNK_SIZE, w);
    }
    let fill_before = local.count_layers();
    let liquid_cells: u32 = local.layer[1..=INTERIOR].iter().sum();
    let mut any = false;
    for s in 0..params.sweeps {
        let rot = (params.tick as usize).wrapping_add(s as usize);
        if !local.sweep(props, rot) {
            break;
        }
        any = true;
    }
    if !any {
        return ChunkResult {
            cp,
            bricks: Vec::new(),
            halo: Vec::new(),
            changed: false,
            liquid_cells,
            fill_before,
            fill_after: fill_before,
        };
    }
    let fill_after = if params.check {
        let mut fill = 0u64;
        for i in 0..CELLS {
            if local.cls[i] == LIQUID {
                fill += u64::from(fill_of(Voxel::from_raw(local.vox[i])));
            }
        }
        fill
    } else {
        fill_before
    };
    let (bricks, halo) = local.finish(cp);
    ChunkResult {
        cp,
        bricks,
        halo,
        changed: true,
        liquid_cells,
        fill_before,
        fill_after,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_data::MaterialRegistry;
    use cw_voxel::VoxelBounds;

    /// The denser of two liquids ends up below the lighter one (data-driven layering).
    #[test]
    #[allow(clippy::expect_used)]
    fn denser_liquid_sinks_below_a_lighter_one() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let mut props = Props::new(&reg).expect("props");
        let water = reg.id_of("water").expect("water");
        // Any other material serves as a light oil in this test.
        let oil = reg.id_of("limestone").expect("limestone");
        props.set_liquid_for_tests(oil, 800.0);
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(32, 32, 32),
        ));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(32, 3, 32), granite);
        let (x, z) = (5, 5);
        world.set(VoxelPos::new(x, 3, z), liquid(oil, 255));
        world.set(VoxelPos::new(x, 4, z), liquid(water, 255));
        // Walls so that nothing spreads sideways.
        for (dx, dz) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            world.fill_box(
                VoxelPos::new(x + dx, 3, z + dz),
                VoxelPos::new(x + dx + 1, 8, z + dz + 1),
                granite,
            );
        }
        let mut local = Local::default();
        let cp = ChunkPos::new(0, 0, 0);
        let r = simulate_chunk(
            &mut local,
            &world,
            &props,
            cp,
            None,
            Params {
                sweeps: 1,
                tick: 0,
                check: true,
            },
        );
        assert!(r.changed);
        assert_eq!(r.fill_before, r.fill_after);
        for (b, brick) in r.bricks {
            world.set_brick(b, brick);
        }
        let below = world.get(VoxelPos::new(x, 3, z));
        let above = world.get(VoxelPos::new(x, 4, z));
        assert_eq!(below.material(), water, "water sank");
        assert_eq!(above.material(), oil, "oil rose");
        assert_eq!(fill_of(below), 255);
        assert_eq!(fill_of(above), 255);
    }
}
