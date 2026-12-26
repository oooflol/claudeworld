//! Shared dual-grid chunk mesher.
//!
//! Surface Nets and Dual Contouring walk the same grid: one vertex in every cell (the box between
//! eight neighbouring voxel centres) whose corners change sign, one quad per sign-change edge.
//! They differ only in where the vertex of a cell is placed:
//!
//! * Surface Nets: the mean of the edge zero-crossings of the blurred density field.
//! * Dual Contouring: the minimiser of the quadratic error function of the crossings, each with
//!   a tight surface normal taken from the unblurred occupancy, so rock ledges stay sharp.
//!
//! Everything a chunk needs is a pure function of the voxels in a window (the chunk plus a 2 cell
//! halo), so neighbouring chunks of the same level of detail produce bit-identical vertices on
//! their shared cells and the seams are closed by construction. Level of detail `lod` meshes the
//! same grid with cells of `2^lod` voxels (box-averaged density); boundary skirts hide the cracks
//! between chunks of different levels.

use crate::MesherKind;
use crate::sky_vis::{SkyProbe, ray_origin};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, Mat3, UVec3, Vec3};
use cw_data::{MaterialRegistry, MicroShape, Phase};
use cw_voxel::{ChunkSlot, Voxel, VoxelBounds, VoxelRead};

/// Voxels per chunk edge.
const N: i32 = CHUNK_SIZE;
/// Halo of the sampled window on each side of the chunk, in cells.
pub(crate) const HALO: i32 = 3;
/// Finest levels that blur the density (coarser levels keep the box average, which is smooth
/// enough and does not erode thin ridges).
const BLUR_MAX_LOD: u8 = 1;
/// Density level of the surface. Slightly below zero so the blur does not erode convex corners
/// (a lone corner voxel blurs to -0.156) and a sharp box keeps its corner cell.
const ISO: f32 = -0.17;
/// Regularisation of the Dual Contouring solve towards the mass point (cell units).
const QEF_LAMBDA: f32 = 0.05;
/// Least density of a cell that holds a sheet of placed voxels: the blur and the box average
/// would erode a wall one voxel thick, a post or a single block to nothing. At this value a
/// lone voxel keeps about its size and a thin wall is a fifth thicker than it is.
const PLACED_DENSITY: f32 = 0.35;
/// How far outside its cell (in cell units) a Dual Contouring vertex may move. The blurred
/// field erodes convex corners by about half a voxel, so the sharp corner can sit just outside
/// the active cell.
const DC_MARGIN: f32 = 0.5;
/// Corner pairs of the 12 cell edges (corner bits: x = 1, y = 2, z = 4).
const EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// One mesh vertex, uploaded as is.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    /// Position in metres relative to the chunk's minimum corner.
    pub pos: [f32; 3],
    /// Unit surface normal (towards the air).
    pub normal: [f32; 3],
    /// Material indices of up to four materials around the vertex (an index into the GPU
    /// material table; slots with weight 0 repeat the first material), ascending so that
    /// neighbouring vertices agree on what a slot means.
    pub mat_ids: [u8; 4],
    /// Share of each material in `[0, 255]` (sums to 255).
    pub mat_weights: [u8; 4],
    /// Baked ambient occlusion as unorm16 (see [`Vertex::ao_f32`]): 1 on open ground, lower in
    /// cavities and under overhangs.
    pub ao: u16,
    /// Baked sky visibility as unorm16 (see [`Vertex::sky_vis_f32`] and the `sky_vis` module):
    /// 1 under the open sky, about 0 deep in a cave. Shares the 4 bytes of the old `f32` AO, so
    /// the vertex stays 36 bytes.
    pub sky_vis: u16,
}

impl Default for Vertex {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            normal: [0.0; 3],
            mat_ids: [0; 4],
            mat_weights: [255, 0, 0, 0],
            ao: u16::MAX,
            sky_vis: u16::MAX,
        }
    }
}

/// Packs a value in `[0, 1]` (clamped) as unorm16.
pub fn unorm16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u16
}

impl Vertex {
    /// Baked ambient occlusion in `[0, 1]`.
    pub fn ao_f32(&self) -> f32 {
        f32::from(self.ao) / 65535.0
    }

    /// Baked sky visibility in `[0, 1]`.
    pub fn sky_vis_f32(&self) -> f32 {
        f32::from(self.sky_vis) / 65535.0
    }
}

/// The triangle mesh of one chunk.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChunkMesh {
    /// Vertices, in cell order.
    pub vertices: Vec<Vertex>,
    /// Triangle list, counter-clockwise seen from the air side.
    pub indices: Vec<u32>,
}

impl ChunkMesh {
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Whether the mesh has no triangles.
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Checks that every index is in range, every triangle non-degenerate by index and every
    /// vertex attribute finite.
    pub fn is_valid(&self) -> bool {
        let n = self.vertices.len() as u32;
        self.indices.len().is_multiple_of(3)
            && self.indices.iter().all(|&i| i < n)
            && self
                .indices
                .chunks_exact(3)
                .all(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            && self.vertices.iter().all(|v| {
                v.pos.iter().chain(&v.normal).all(|c| c.is_finite())
                    && v.mat_weights.iter().map(|&w| u32::from(w)).sum::<u32>() == 255
            })
    }
}

/// What the mesher needs to know of one material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialEntry {
    /// Whether the material is meshed as solid terrain.
    pub solid: bool,
    /// Linear albedo.
    pub color: [f32; 3],
    /// Surface roughness.
    pub roughness: f32,
    /// Herbaceous ground cover: not meshed, but it tints the ground it grows on.
    pub cover: bool,
    /// Whether the material is a liquid (drawn as a water surface by [`mesh_chunk_water_lod`]).
    pub liquid: bool,
}

/// Per-material properties by material index, read from the registry (never by name).
#[derive(Clone, Debug)]
pub struct MaterialTable {
    entries: Vec<MaterialEntry>,
    /// Per material index: wood, foliage or berries (what the instanced trees draw).
    tree: Vec<bool>,
    /// Per material index: the kind of ground cover it draws (0 none, 1 grass, 2 flower, 3 fern).
    cover: Vec<u8>,
    /// Per material index: loose ground (granular phase: soils, sands, gravels).
    granular: Vec<bool>,
    /// Per material index: tagged `wood` (trunks, stumps, logs).
    wood: Vec<bool>,
    /// Per material index: tagged `rock` (bedrock, outcrops, physical boulders).
    rock: Vec<bool>,
    /// Per material index: meshed as terrain where it was laid by hand
    /// ([`cw_voxel::PLACED_STATE_BIT`]), also when it is a tree material that is left out where
    /// it grew.
    placed_solid: Vec<bool>,
}

/// Material tags that mark tree parts (the registry has no separate category field).
const TREE_TAGS: [&str; 3] = ["wood", "foliage", "berries"];
/// Material tag of wood.
const WOOD_TAG: &str = "wood";
/// Material tag of rock.
const ROCK_TAG: &str = "rock";

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl MaterialTable {
    /// Builds the table from explicit entries (index = material id).
    pub fn new(entries: Vec<MaterialEntry>) -> Self {
        let tree = vec![false; entries.len()];
        let cover = vec![0; entries.len()];
        let granular = vec![false; entries.len()];
        let wood = vec![false; entries.len()];
        let rock = vec![false; entries.len()];
        let placed_solid = entries.iter().map(|e| e.solid).collect();
        Self {
            entries,
            tree,
            cover,
            granular,
            wood,
            rock,
            placed_solid,
        }
    }

    /// Reads the table from the registry. Solid and granular materials are terrain, except
    /// herbaceous ground cover (grass, flowers), which stays out of the smooth surface.
    pub fn from_registry(registry: &MaterialRegistry) -> Self {
        Self::from_registry_opts(registry, false)
    }

    /// Like [`MaterialTable::from_registry`]; with `exclude_trees` the materials tagged `wood`,
    /// `foliage` or `berries` are not terrain either where they grew (instanced trees draw them
    /// instead); voxels of them laid by hand are, see [`MaterialTable::is_solid`]. Their colours
    /// stay in the table.
    pub fn from_registry_opts(registry: &MaterialRegistry, exclude_trees: bool) -> Self {
        let mut tree = vec![false; registry.len()];
        let mut cover = vec![0u8; registry.len()];
        let mut granular = vec![false; registry.len()];
        let mut wood = vec![false; registry.len()];
        let mut rock = vec![false; registry.len()];
        let mut placed_solid = vec![false; registry.len()];
        let mut entries = vec![
            MaterialEntry {
                solid: false,
                color: [0.5; 3],
                roughness: 0.85,
                cover: false,
                liquid: false,
            };
            registry.len()
        ];
        for (id, m) in registry.iter() {
            let Some(slot) = entries.get_mut(id.index()) else {
                continue;
            };
            let ground_cover =
                matches!(m.detail.micro_shape, MicroShape::Grass | MicroShape::Flower);
            let is_tree = m.tags.iter().any(|t| TREE_TAGS.contains(&t.as_str()));
            tree[id.index()] = is_tree;
            wood[id.index()] = m.tags.iter().any(|t| t == WOOD_TAG);
            rock[id.index()] = m.tags.iter().any(|t| t == ROCK_TAG);
            granular[id.index()] = m.phase == Phase::Granular;
            cover[id.index()] = match m.detail.micro_shape {
                MicroShape::Grass => 1,
                MicroShape::Flower => 2,
                MicroShape::Frond => 3,
                _ => 0,
            };
            let lin = |c: u8| srgb_to_linear(f32::from(c) / 255.0);
            let ground = matches!(m.phase, Phase::Solid | Phase::Granular) && !ground_cover;
            placed_solid[id.index()] = ground;
            *slot = MaterialEntry {
                solid: ground && !(exclude_trees && is_tree),
                color: [
                    lin(m.color_srgb.0),
                    lin(m.color_srgb.1),
                    lin(m.color_srgb.2),
                ],
                roughness: m.detail.roughness.clamp(0.05, 1.0),
                cover: ground_cover,
                liquid: m.phase == Phase::Liquid,
            };
        }
        Self {
            entries,
            tree,
            cover,
            granular,
            wood,
            rock,
            placed_solid,
        }
    }

    /// Whether a voxel is meshed as terrain: by its material, or, for the wood and leaves the
    /// instanced trees draw, because it was laid by hand.
    #[inline]
    pub fn is_solid(&self, v: Voxel) -> bool {
        let i = v.material().index();
        self.get(i).solid || (v.is_placed() && self.placed_solid.get(i).copied().unwrap_or(false))
    }

    /// Whether the material is wood (tagged `wood`: trunks, stumps, logs).
    pub fn is_wood(&self, material_index: usize) -> bool {
        self.wood.get(material_index).copied().unwrap_or(false)
    }

    /// Whether the material is rock (tagged `rock`: bedrock, outcrops, physical boulders).
    pub fn is_rock(&self, material_index: usize) -> bool {
        self.rock.get(material_index).copied().unwrap_or(false)
    }

    /// Whether the material is loose ground (granular phase: soil, sand, gravel).
    pub fn is_granular(&self, material_index: usize) -> bool {
        self.granular.get(material_index).copied().unwrap_or(false)
    }

    /// The ground cover a material draws (grass, flower or fern), if any.
    pub fn cover_kind(&self, material_index: usize) -> Option<crate::ground_cover::CoverKind> {
        use crate::ground_cover::CoverKind;
        match self.cover.get(material_index).copied().unwrap_or(0) {
            1 => Some(CoverKind::Grass),
            2 => Some(CoverKind::Flower),
            3 => Some(CoverKind::Fern),
            _ => None,
        }
    }

    /// Whether the material is a tree part (tagged `wood`, `foliage` or `berries`).
    pub fn is_tree_material(&self, material_index: usize) -> bool {
        self.tree.get(material_index).copied().unwrap_or(false)
    }

    fn get(&self, index: usize) -> MaterialEntry {
        self.entries.get(index).copied().unwrap_or(MaterialEntry {
            solid: false,
            color: [0.5; 3],
            roughness: 0.85,
            cover: false,
            liquid: false,
        })
    }

    /// The entry of a material (non-solid grey for an unknown id).
    pub fn entry(&self, material_index: usize) -> MaterialEntry {
        self.get(material_index)
    }
}

/// Highest supported level of detail (`stride = 8` voxels, 80 cm cells).
pub const MAX_LOD: u8 = 3;

/// The sampled window: a padded grid of `n + 4` cells per axis around a chunk, each cell a box of
/// `stride^3` voxels. At `lod = 0` a cell is one voxel.
struct Window {
    /// Cells per chunk edge (`32 / stride`).
    n: i32,
    /// Edge of the padded grid (`n + 2 * HALO`).
    g: usize,
    /// Voxels per cell edge.
    stride: i32,
    /// Whether the density is blurred before meshing (fine levels only).
    blur: bool,
    /// Mean occupancy of every cell in `[-1, 1]` (`+1` solid, `-1` air), unblurred.
    density: Vec<f32>,
    /// The (up to four) most common materials of the solid voxels of every cell.
    mats: Vec<CellMats>,
    /// Cells holding a sheet of placed voxels, whose density stays at [`PLACED_DENSITY`] or more.
    placed: Vec<usize>,
    any_solid: bool,
    any_air: bool,
}

/// The most common materials of the solid voxels of one cell, by descending count.
#[derive(Clone, Copy, Default)]
struct CellMats {
    /// Material indices (unused slots have a zero count).
    ids: [u8; 4],
    /// Solid voxels of each material.
    count: [u16; 4],
}

impl CellMats {
    /// Solid voxels counted in the cell.
    fn total(&self) -> u32 {
        self.count.iter().map(|&c| u32::from(c)).sum()
    }
}

/// Material index as stored in a vertex (indices beyond 255 map to material 0).
fn id_u8(index: usize) -> u8 {
    u8::try_from(index).unwrap_or(0)
}

impl Window {
    #[inline]
    fn gi(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.g * (y + self.g * z)
    }
}

/// Voxel access around one chunk through its 3^3 neighbourhood of slots.
pub(crate) struct Sampler<'a> {
    slots: [Option<&'a ChunkSlot>; 27],
    bounds: VoxelBounds,
    pos: ChunkPos,
}

impl<'a> Sampler<'a> {
    pub(crate) fn new<W: VoxelRead + ?Sized>(world: &'a W, pos: ChunkPos) -> Self {
        let mut slots: [Option<&ChunkSlot>; 27] = [None; 27];
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let i = ((dx + 1) + 3 * ((dy + 1) + 3 * (dz + 1))) as usize;
                    slots[i] = world.slot(ChunkPos(pos.0 + IVec3::new(dx, dy, dz)));
                }
            }
        }
        Self {
            slots,
            bounds: world.bounds(),
            pos,
        }
    }

    /// The voxel at chunk-local voxel coordinates `l` (which may lie up to one chunk outside).
    /// Outside the world is air (`None`; the world's edge gets walls); a chunk that is merely not
    /// loaded yet repeats the nearest voxel of the chunk being meshed.
    pub(crate) fn voxel(&self, l: IVec3) -> Option<Voxel> {
        let c = IVec3::new(l.x.div_euclid(N), l.y.div_euclid(N), l.z.div_euclid(N));
        let si = ((c.x + 1) + 3 * ((c.y + 1) + 3 * (c.z + 1))) as usize;
        let (slot, r) = match self.slots[si] {
            Some(s) => (
                s,
                IVec3::new(l.x.rem_euclid(N), l.y.rem_euclid(N), l.z.rem_euclid(N)),
            ),
            None if !self.bounds.contains(VoxelPos((self.pos.0 + c) * N)) => return None,
            None => (self.slots[13]?, l.clamp(IVec3::ZERO, IVec3::splat(N - 1))),
        };
        Some(match slot {
            ChunkSlot::Uniform(v) => *v,
            ChunkSlot::Mixed(chunk) => chunk.get(UVec3::new(r.x as u32, r.y as u32, r.z as u32)),
        })
    }

    /// The 27 slots around the chunk, x fastest (index `(dx + 1) + 3 (dy + 1) + 9 (dz + 1)`).
    pub(crate) fn slots(&self) -> &[Option<&'a ChunkSlot>; 27] {
        &self.slots
    }

    /// Whether the chunk at offset `c` (each axis `-1..=1`) from the meshed chunk lies inside
    /// the world.
    pub(crate) fn in_world(&self, c: IVec3) -> bool {
        self.bounds.contains(VoxelPos((self.pos.0 + c) * N))
    }
}

/// World voxels the mesher reads as air (the cells of intact physical props, which draw as
/// proxies; ADR 0009).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CellMask {
    cells: std::collections::BTreeSet<[i32; 3]>,
}

impl CellMask {
    /// A mask of these world voxels.
    pub fn new(cells: impl IntoIterator<Item = IVec3>) -> Self {
        Self {
            cells: cells.into_iter().map(|c| c.to_array()).collect(),
        }
    }

    /// Whether the voxel is masked.
    pub fn contains(&self, cell: IVec3) -> bool {
        self.cells.contains(&cell.to_array())
    }

    /// Whether nothing is masked.
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Masked voxels.
    pub fn len(&self) -> usize {
        self.cells.len()
    }
}

/// Reads the padded grid of cells (`stride^3` voxels each) around `pos`. A cell never straddles
/// two chunks because the stride divides the chunk size. Voxels in `mask` read as air.
fn sample_window<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    pos: ChunkPos,
    lod: u8,
    mask: Option<&CellMask>,
) -> Window {
    let mask = mask.filter(|m| !m.is_empty());
    let chunk_origin = pos.0 * N;
    let stride = 1i32 << lod;
    let n = N / stride;
    let g = (n + 2 * HALO) as usize;
    let sampler = Sampler::new(world, pos);
    let mut w = Window {
        n,
        g,
        stride,
        blur: lod <= BLUR_MAX_LOD,
        density: vec![-1.0; g * g * g],
        mats: vec![CellMats::default(); g * g * g],
        placed: Vec::new(),
        any_solid: false,
        any_air: false,
    };
    let volume = (stride * stride * stride) as f32;
    // A coarse cell's materials are its voxels' majority, but an exposed voxel (air, liquid or
    // ground cover above) counts `stride^2` times: a cell shows its skin, not the rock a thin
    // soil lies on. At most half of a cell's voxels are exposed, so counts stay below `u16::MAX`.
    let skin_weight = (stride * stride) as u16;
    for sz in 0..g {
        for sy in 0..g {
            for sx in 0..g {
                let origin =
                    IVec3::new(sx as i32 - HALO, sy as i32 - HALO, sz as i32 - HALO) * stride;
                let mut count = 0u32;
                let mut placed = 0u32;
                // Distinct materials of the cell and their voxel counts (rare extras are dropped).
                let mut acc = [(0usize, 0u16); 8];
                let mut kinds = 0usize;
                for dz in 0..stride {
                    for dy in 0..stride {
                        for dx in 0..stride {
                            let l = origin + IVec3::new(dx, dy, dz);
                            if mask.is_some_and(|m| m.contains(chunk_origin + l)) {
                                continue;
                            }
                            let Some(voxel) = sampler.voxel(l) else {
                                continue;
                            };
                            if !table.is_solid(voxel) {
                                continue;
                            }
                            let mut id = voxel.material().index();
                            placed += u32::from(voxel.is_placed());
                            // Ground cover above tints the ground it grows on.
                            let above = sampler.voxel(l + IVec3::Y);
                            let cover = above
                                .map(|a| a.material().index())
                                .filter(|&a| table.get(a).cover);
                            let exposed =
                                cover.is_some() || above.is_some_and(|a| !table.is_solid(a));
                            if let Some(a) = cover {
                                id = a;
                            }
                            count += 1;
                            let weight = if exposed { skin_weight } else { 1 };
                            if let Some(e) = acc[..kinds].iter_mut().find(|e| e.0 == id) {
                                e.1 += weight;
                            } else if kinds < acc.len() {
                                acc[kinds] = (id, weight);
                                kinds += 1;
                            }
                        }
                    }
                }
                let i = w.gi(sx, sy, sz);
                w.density[i] = 2.0 * count as f32 / volume - 1.0;
                if kinds > 0 {
                    let list = &mut acc[..kinds];
                    list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                    let mut cell = CellMats::default();
                    for (k, e) in list.iter().take(4).enumerate() {
                        cell.ids[k] = id_u8(e.0);
                        cell.count[k] = e.1;
                    }
                    w.mats[i] = cell;
                }
                // A wall one voxel thick puts `stride^2` voxels into a cell it crosses.
                if placed >= (stride * stride) as u32 {
                    w.placed.push(i);
                    w.any_solid = true;
                }
                w.any_solid |= w.density[i] >= 0.0;
                w.any_air |= w.density[i] < 0.0;
            }
        }
    }
    w
}

/// The materials of the vertex of the cell with lower corner `(px, py, pz)` at `pc` inside it:
/// the four most common materials of the surrounding 4^3 cells (so that neighbouring vertices
/// share their slots), ascending by index, weighted by the trilinear share of the eight corner
/// cells. Weights are bytes summing to 255.
fn vertex_materials(w: &Window, px: usize, py: usize, pz: usize, pc: Vec3) -> ([u8; 4], [u8; 4]) {
    // Candidate materials: voxel counts over the neighbourhood.
    let mut cand = [(0u8, 0u32); 16];
    let mut kinds = 0usize;
    for z in pz.saturating_sub(1)..(pz + 3).min(w.g) {
        for y in py.saturating_sub(1)..(py + 3).min(w.g) {
            for x in px.saturating_sub(1)..(px + 3).min(w.g) {
                let cell = &w.mats[w.gi(x, y, z)];
                for k in 0..4 {
                    if cell.count[k] == 0 {
                        continue;
                    }
                    let (id, c) = (cell.ids[k], u32::from(cell.count[k]));
                    if let Some(e) = cand[..kinds].iter_mut().find(|e| e.0 == id) {
                        e.1 += c;
                    } else if kinds < cand.len() {
                        cand[kinds] = (id, c);
                        kinds += 1;
                    }
                }
            }
        }
    }
    if kinds == 0 {
        return ([0; 4], [255, 0, 0, 0]);
    }
    let list = &mut cand[..kinds];
    list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut ids = [0u8; 4];
    let top = kinds.min(4);
    for (slot, e) in ids.iter_mut().zip(list.iter()).take(top) {
        *slot = e.0;
    }
    ids[..top].sort_unstable();
    for k in top..4 {
        ids[k] = ids[0];
    }
    // Trilinear share of the corner cells that hold solid voxels.
    let mut weight = [0.0f32; 4];
    for i in 0..8 {
        let (ox, oy, oz) = (i & 1, (i >> 1) & 1, i >> 2);
        let cell = &w.mats[w.gi(px + ox, py + oy, pz + oz)];
        let total = cell.total();
        if total == 0 {
            continue;
        }
        let wt = (if ox == 0 { 1.0 - pc.x } else { pc.x })
            * (if oy == 0 { 1.0 - pc.y } else { pc.y })
            * (if oz == 0 { 1.0 - pc.z } else { pc.z });
        for k in 0..4 {
            if cell.count[k] == 0 {
                continue;
            }
            if let Some(slot) = ids[..top].iter().position(|&id| id == cell.ids[k]) {
                weight[slot] += wt * f32::from(cell.count[k]) / total as f32;
            }
        }
    }
    if weight.iter().sum::<f32>() < 1.0e-4 {
        // No solid cell at the corners: the neighbourhood's counts decide.
        for e in list.iter() {
            if let Some(slot) = ids[..top].iter().position(|&id| id == e.0) {
                weight[slot] = e.1 as f32;
            }
        }
    }
    (ids, quantize_weights(weight))
}

/// Normalises non-negative weights to bytes that sum to exactly 255 (largest remainder).
pub(crate) fn quantize_weights(weight: [f32; 4]) -> [u8; 4] {
    let sum: f32 = weight.iter().sum();
    if sum <= 0.0 {
        return [255, 0, 0, 0];
    }
    let scaled = weight.map(|v| v / sum * 255.0);
    let mut out = scaled.map(|v| v.floor() as u8);
    let mut left = 255 - out.iter().map(|&v| u32::from(v)).sum::<u32>();
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| {
        let (fa, fb) = (scaled[a].fract(), scaled[b].fract());
        fb.total_cmp(&fa).then(a.cmp(&b))
    });
    for &k in order.iter().cycle() {
        if left == 0 {
            break;
        }
        out[k] += 1;
        left -= 1;
    }
    out
}

/// Separable `[1, 2, 1] / 4` blur of the density; valid for grid indices `1..=g - 2`.
fn blurred_density(density: &[f32], g: usize) -> Vec<f32> {
    let gi = |x: usize, y: usize, z: usize| x + g * (y + g * z);
    let mut a = density.to_vec();
    let mut b = vec![0.0f32; a.len()];
    for axis in 0..3 {
        let stride = [1, g, g * g][axis];
        for z in 0..g {
            for y in 0..g {
                for x in 0..g {
                    let c = [x, y, z][axis];
                    if c == 0 || c == g - 1 {
                        continue;
                    }
                    let i = gi(x, y, z);
                    b[i] = 0.25 * (a[i - stride] + 2.0 * a[i] + a[i + stride]);
                }
            }
        }
        std::mem::swap(&mut a, &mut b);
    }
    a
}

/// Outward unit normal from the unblurred density at grid sample `(x, y, z)`: a central
/// difference along each axis smoothed only across the other two (tighter than the blurred
/// field).
fn tight_normal(density: &[f32], g: usize, x: usize, y: usize, z: usize) -> Vec3 {
    const W: [f32; 3] = [1.0, 2.0, 1.0];
    let b = |x: usize, y: usize, z: usize| density[x + g * (y + g * z)];
    let mut v = Vec3::ZERO;
    #[allow(clippy::needless_range_loop)]
    for j in 0..3 {
        for k in 0..3 {
            let w = W[j] * W[k];
            v.x += w * (b(x + 1, y + j - 1, z + k - 1) - b(x - 1, y + j - 1, z + k - 1));
            v.y += w * (b(x + j - 1, y + 1, z + k - 1) - b(x + j - 1, y - 1, z + k - 1));
            v.z += w * (b(x + j - 1, y + k - 1, z + 1) - b(x + j - 1, y + k - 1, z - 1));
        }
    }
    (-v).normalize_or_zero()
}

/// Outward unit normal from the corner densities of one cell (trilinear gradient at `p`).
fn cell_normal(d: &[f32; 8], p: Vec3) -> Vec3 {
    let mut g = Vec3::ZERO;
    for u in 0..2 {
        for v in 0..2 {
            let (wu, wv) = (
                if u == 0 { 1.0 - p.y } else { p.y },
                if v == 0 { 1.0 - p.z } else { p.z },
            );
            g.x += wu * wv * (d[1 | (u << 1) | (v << 2)] - d[(u << 1) | (v << 2)]);
        }
    }
    for u in 0..2 {
        for v in 0..2 {
            let (wu, wv) = (
                if u == 0 { 1.0 - p.x } else { p.x },
                if v == 0 { 1.0 - p.z } else { p.z },
            );
            g.y += wu * wv * (d[u | 2 | (v << 2)] - d[u | (v << 2)]);
        }
    }
    for u in 0..2 {
        for v in 0..2 {
            let (wu, wv) = (
                if u == 0 { 1.0 - p.x } else { p.x },
                if v == 0 { 1.0 - p.y } else { p.y },
            );
            g.z += wu * wv * (d[u | (v << 1) | 4] - d[u | (v << 1)]);
        }
    }
    let n = (-g).normalize_or_zero();
    if n == Vec3::ZERO { Vec3::Y } else { n }
}

/// Baked ambient occlusion of a surface vertex at padded-grid position `p` (cell units) with
/// outward normal `n`: the openness of the raw density around `p + 0.75 n`, probed along `n`,
/// straight up (sky) and four grazing tangent directions. Every probe reaches at most about
/// 2.25 cells from the vertex's cell, inside the 3-cell halo, so both chunks sharing a seam
/// vertex read the same samples and bake the same value. Returns `[0.25, 1]`; 1 on open ground.
fn vertex_ao(density: &[f32], g: usize, p: Vec3, n: Vec3) -> f32 {
    let helper = if n.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let t1 = n.cross(helper).normalize_or_zero();
    let t2 = n.cross(t1);
    let base = p + n * 0.75;
    let open = |q: Vec3| -> f32 {
        let c = |v: f32| (v + 0.5).floor().clamp(0.0, (g - 1) as f32) as usize;
        let d = density[c(q.x) + g * (c(q.y) + g * c(q.z))];
        1.0 - ((d + 1.0) * 0.5).clamp(0.0, 1.0)
    };
    let mut sum = 0.0;
    let mut weight = 0.0;
    let mut probe = |dir: Vec3, dists: [f32; 2], w: f32| {
        let o = 0.5 * (open(base + dir * dists[0]) + open(base + dir * dists[1]));
        sum += w * o;
        weight += w;
    };
    probe(n, [1.0, 1.5], 1.5);
    probe(Vec3::Y, [1.0, 1.4], 1.5);
    for t in [t1, -t1, t2, -t2] {
        probe((t + n * 0.35).normalize_or_zero(), [1.0, 2.0], 1.0);
    }
    let f = sum / weight;
    let s = ((f - 0.65) / 0.35).clamp(0.0, 1.0);
    0.25 + 0.75 * s * s * (3.0 - 2.0 * s)
}

/// Solves `(A^T A + lambda I) y = A^T b` for the Dual Contouring vertex, relative to `mass`.
fn solve_qef(planes: &[(Vec3, Vec3)], mass: Vec3) -> Vec3 {
    let mut ata = Mat3::ZERO;
    let mut atb = Vec3::ZERO;
    for &(p, n) in planes {
        let rhs = n.dot(p - mass);
        ata += Mat3::from_cols(n * n.x, n * n.y, n * n.z);
        atb += n * rhs;
    }
    ata += Mat3::from_diagonal(Vec3::splat(QEF_LAMBDA));
    mass + ata.inverse() * atb
}

/// One vertex of a water surface mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WaterVertex {
    /// Position in metres relative to the chunk's minimum corner (absolute for the far water).
    pub pos: [f32; 3],
}

/// The water surface of one chunk (or of the far plan): flat-shaded up-facing triangles, drawn
/// by the transparent water pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WaterMesh {
    /// Vertices.
    pub vertices: Vec<WaterVertex>,
    /// Triangle list, counter-clockwise seen from above.
    pub indices: Vec<u32>,
}

impl WaterMesh {
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Whether the mesh has no triangles.
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// Fill of a liquid voxel in `(0, 1]`: `aux` 0 (generated and placed water) and 240 or more are
/// full, else the same eighth-less quantisation the ray marcher uses (`aux / 16`, at least 1).
fn liquid_fill(v: Voxel) -> f32 {
    let aux = v.aux();
    if aux == 0 || aux >= 240 {
        1.0
    } else {
        (f32::from((aux >> 4).max(1)) * 16.0 + 8.0) / 256.0
    }
}

/// Extracts the exposed water surface of a chunk at level of detail `lod`: for every cell of
/// `2^lod x 2^lod` voxel columns the highest liquid voxel with no liquid and no solid above it
/// gives the surface height (`y + fill` voxels). A vertex grid at the cell corners takes the
/// mean height of the wet cells around it, so a sloping surface is continuous inside the chunk.
/// A chunk without an exposed liquid top yields an empty mesh.
pub fn mesh_chunk_water_lod<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    pos: ChunkPos,
    lod: u8,
) -> WaterMesh {
    let sampler = Sampler::new(world, pos);
    let stride = 1i32 << lod.min(MAX_LOD);
    let n = (N / stride) as usize;
    let liquid_at = |l: IVec3| {
        sampler
            .voxel(l)
            .filter(|v| table.get(v.material().index()).liquid)
    };
    let solid_at = |l: IVec3| sampler.voxel(l).is_some_and(|v| table.is_solid(v));
    // Surface height in voxels per cell (NaN = no exposed water), with a one-cell apron read from
    // the neighbouring chunks so border vertices average the same cells on both sides of a seam.
    let pn = n + 2;
    let mut height = vec![f32::NAN; pn * pn];
    let mut any = false;
    for pz in 0..pn {
        for px in 0..pn {
            let (cx, cz) = (px as i32 - 1, pz as i32 - 1);
            let inside = cx >= 0 && cz >= 0 && (cx as usize) < n && (cz as usize) < n;
            let mut best = f32::NAN;
            for dz in 0..stride {
                for dx in 0..stride {
                    let (x, z) = (cx * stride + dx, cz * stride + dz);
                    for y in (0..N).rev() {
                        let Some(v) = liquid_at(IVec3::new(x, y, z)) else {
                            continue;
                        };
                        let above = IVec3::new(x, y + 1, z);
                        if liquid_at(above).is_some() || solid_at(above) {
                            // Submerged (or roofed over): the exposed top lies higher or nowhere.
                            break;
                        }
                        let h = y as f32 + liquid_fill(v);
                        if best.is_nan() || h > best {
                            best = h;
                        }
                        break;
                    }
                }
            }
            if !best.is_nan() {
                height[pz * pn + px] = best;
                any |= inside;
            }
        }
    }
    if !any {
        return WaterMesh::default();
    }
    let g = n + 1;
    let mut index_of = vec![u32::MAX; g * g];
    let mut mesh = WaterMesh::default();
    // Cell (i, j) with i, j in -1..=n (the apron included).
    let at = |i: i32, j: i32| height[(j + 1) as usize * pn + (i + 1) as usize];
    for cz in 0..n as i32 {
        for cx in 0..n as i32 {
            if at(cx, cz).is_nan() {
                continue;
            }
            let mut quad = [0u32; 4];
            for (k, (ox, oz)) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
                let (vx, vz) = (cx + ox, cz + oz);
                let slot = &mut index_of[vz as usize * g + vx as usize];
                if *slot == u32::MAX {
                    // Mean of the wet cells that share this corner (some may lie in the apron).
                    let (mut sum, mut count) = (0.0f32, 0u32);
                    for (nx, nz) in [(vx - 1, vz - 1), (vx, vz - 1), (vx - 1, vz), (vx, vz)] {
                        let h = at(nx, nz);
                        if !h.is_nan() {
                            sum += h;
                            count += 1;
                        }
                    }
                    *slot = mesh.vertices.len() as u32;
                    mesh.vertices.push(WaterVertex {
                        pos: [
                            (vx * stride) as f32 * VOXEL_SIZE_M,
                            sum / count.max(1) as f32 * VOXEL_SIZE_M,
                            (vz * stride) as f32 * VOXEL_SIZE_M,
                        ],
                    });
                }
                quad[k] = *slot;
            }
            // Counter-clockwise seen from above (+y), like the far terrain.
            mesh.indices
                .extend_from_slice(&[quad[0], quad[3], quad[2], quad[0], quad[2], quad[1]]);
        }
    }
    mesh
}

/// Meshes one chunk at full resolution (10 cm cells) with the chosen vertex placement.
pub fn mesh_chunk<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    pos: ChunkPos,
    kind: MesherKind,
) -> ChunkMesh {
    mesh_chunk_lod(world, table, pos, kind, 0)
}

/// Meshes one chunk at level of detail `lod` (clamped to `0..=3`): cells of `2^lod` voxels, so
/// 10, 20, 40 or 80 cm. Boundary skirts hide the cracks against neighbours of another level.
pub fn mesh_chunk_lod<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    pos: ChunkPos,
    kind: MesherKind,
    lod: u8,
) -> ChunkMesh {
    let lod = lod.min(MAX_LOD);
    let mut mesh = mesh_chunk_lod_no_skirts(world, table, pos, kind, lod);
    append_boundary_skirts(&mut mesh, 1usize << lod);
    unify_triangle_materials(&mut mesh);
    mesh
}

/// Gives the three vertices of every triangle the same four material ids.
///
/// The shader takes the ids of the provoking vertex and interpolates the weights per slot, so a
/// triangle whose vertices name different materials would blend unrelated ones. Such a triangle
/// (a material boundary) gets its own copies of its vertices, remapped to the four heaviest
/// materials among the three; all other vertices stay shared.
pub(crate) fn unify_triangle_materials(mesh: &mut ChunkMesh) {
    let active = |v: &Vertex| {
        let mut ids = [0u8; 4];
        let mut n = 0;
        for k in 0..4 {
            if v.mat_weights[k] > 0 && !ids[..n].contains(&v.mat_ids[k]) {
                ids[n] = v.mat_ids[k];
                n += 1;
            }
        }
        (ids, n)
    };
    let mut out = Vec::with_capacity(mesh.indices.len());
    for t in mesh.indices.chunks_exact(3) {
        let vs = [t[0], t[1], t[2]].map(|i| mesh.vertices[i as usize]);
        let same = vs[1].mat_ids == vs[0].mat_ids && vs[2].mat_ids == vs[0].mat_ids;
        if same {
            out.extend_from_slice(t);
            continue;
        }
        // Heaviest materials among the three vertices.
        let mut total = [(0u8, 0u32); 12];
        let mut kinds = 0;
        for v in &vs {
            for k in 0..4 {
                if v.mat_weights[k] == 0 {
                    continue;
                }
                let (id, w) = (v.mat_ids[k], u32::from(v.mat_weights[k]));
                if let Some(e) = total[..kinds].iter_mut().find(|e| e.0 == id) {
                    e.1 += w;
                } else {
                    total[kinds] = (id, w);
                    kinds += 1;
                }
            }
        }
        let list = &mut total[..kinds];
        list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let top = kinds.min(4);
        let mut set = [0u8; 4];
        for (slot, e) in set.iter_mut().zip(list.iter()).take(top) {
            *slot = e.0;
        }
        if top == 0 {
            out.extend_from_slice(t);
            continue;
        }
        set[..top].sort_unstable();
        for k in top..4 {
            set[k] = set[0];
        }
        for v in &vs {
            let mut nv = *v;
            let mut w = [0.0f32; 4];
            let (ids, n) = active(v);
            for &id in &ids[..n] {
                let share: u32 = (0..4)
                    .filter(|&k| v.mat_ids[k] == id)
                    .map(|k| u32::from(v.mat_weights[k]))
                    .sum();
                if let Some(slot) = set[..top].iter().position(|&s| s == id) {
                    w[slot] += share as f32;
                }
            }
            nv.mat_ids = set;
            nv.mat_weights = quantize_weights(w);
            out.push(mesh.vertices.len() as u32);
            mesh.vertices.push(nv);
        }
    }
    mesh.indices = out;
}

/// The chunk surface alone: neighbours of the same level share their seam vertices exactly.
pub(crate) fn mesh_chunk_lod_no_skirts<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    pos: ChunkPos,
    kind: MesherKind,
    lod: u8,
) -> ChunkMesh {
    let window = sample_window(world, table, pos, lod, None);
    let mut sky = SkyProbe::new(world, table, pos);
    mesh_window(&window, kind, lod, &mut sky)
}

/// Like [`mesh_chunk_lod`], reading the voxels in `mask` as air.
pub fn mesh_chunk_lod_masked<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    pos: ChunkPos,
    kind: MesherKind,
    lod: u8,
    mask: &CellMask,
) -> ChunkMesh {
    let lod = lod.min(MAX_LOD);
    let window = sample_window(world, table, pos, lod, Some(mask));
    let mut sky = SkyProbe::new(world, table, pos);
    let mut mesh = mesh_window(&window, kind, lod, &mut sky);
    append_boundary_skirts(&mut mesh, 1usize << lod);
    unify_triangle_materials(&mut mesh);
    mesh
}

/// Hangs a skirt under every boundary edge of the mesh (an edge of exactly one triangle: the
/// seam against the neighbouring chunk). Each skirt quad runs from the edge to the same edge
/// moved `0.65 * stride` voxels against the vertex normal (into the ground), with the vertex
/// attributes copied, so it closes hairline cracks against a neighbour of another level without
/// ever showing in front of the surface.
pub fn append_boundary_skirts(mesh: &mut ChunkMesh, stride: usize) {
    let depth = 0.65 * stride as f32 * VOXEL_SIZE_M;
    // (low index, high index, directed from, directed to), sorted so equal edges are adjacent.
    let mut edges: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(mesh.indices.len());
    for t in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edges.push((a.min(b), a.max(b), a, b));
        }
    }
    edges.sort_unstable();
    let base = mesh.vertices.len();
    let mut skirt_of = vec![u32::MAX; base];
    let mut i = 0;
    while i < edges.len() {
        let mut j = i + 1;
        while j < edges.len() && edges[j].0 == edges[i].0 && edges[j].1 == edges[i].1 {
            j += 1;
        }
        if j == i + 1 {
            let (_, _, a, b) = edges[i];
            let mut lowered = |v: u32| {
                let slot = &mut skirt_of[v as usize];
                if *slot == u32::MAX {
                    let mut s = mesh.vertices[v as usize];
                    for (p, n) in s.pos.iter_mut().zip(s.normal) {
                        *p -= n * depth;
                    }
                    *slot = mesh.vertices.len() as u32;
                    mesh.vertices.push(s);
                }
                *slot
            };
            let (a2, b2) = (lowered(a), lowered(b));
            // Counter-clockwise seen from outside the chunk.
            mesh.indices.extend_from_slice(&[a, a2, b2, a, b2, b]);
        }
        i = j;
    }
}

fn mesh_window(w: &Window, kind: MesherKind, lod: u8, sky: &mut SkyProbe<'_>) -> ChunkMesh {
    let mut mesh = ChunkMesh::default();
    if !(w.any_solid && w.any_air) {
        return mesh;
    }
    let (n, g) = (w.n, w.g);
    let iso = if w.blur { ISO } else { 0.0 };
    let mut den = if w.blur {
        blurred_density(&w.density, g)
    } else {
        w.density.clone()
    };
    for &i in &w.placed {
        den[i] = den[i].max(PLACED_DENSITY);
    }
    let cell_m = w.stride as f32 * VOXEL_SIZE_M;
    let cells = (n + 1) as usize;
    // Cell lower corner `c` (chunk-local, -1..=n-1) is grid index `c + HALO`.
    let mut cell_vertex = vec![u32::MAX; cells * cells * cells];
    let ci = |x: i32, y: i32, z: i32| {
        ((x + 1) + cells as i32 * ((y + 1) + cells as i32 * (z + 1))) as usize
    };
    for cz in -1..n {
        for cy in -1..n {
            for cx in -1..n {
                let (px, py, pz) = (
                    (cx + HALO) as usize,
                    (cy + HALO) as usize,
                    (cz + HALO) as usize,
                );
                let mut d = [0.0f32; 8];
                let mut mask = 0u32;
                for (i, di) in d.iter_mut().enumerate() {
                    *di = den[w.gi(px + (i & 1), py + ((i >> 1) & 1), pz + (i >> 2))];
                    mask |= u32::from(*di >= iso) << i;
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }
                let corner =
                    |i: usize| Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, (i >> 2) as f32);
                let mut crossings: Vec<Vec3> = Vec::with_capacity(12);
                let mut crossing_corners: Vec<(usize, usize, f32)> = Vec::with_capacity(12);
                for &(a, b) in &EDGES {
                    if ((mask >> a) & 1) != ((mask >> b) & 1) {
                        let mut t = (d[a] - iso) / (d[a] - d[b]);
                        let occupied = |i: usize| {
                            w.density[w.gi(px + (i & 1), py + ((i >> 1) & 1), pz + (i >> 2))] > 0.0
                        };
                        if kind == MesherKind::DualContouring
                            && lod == 0
                            && occupied(a) != occupied(b)
                        {
                            // Dual Contouring trusts the voxel face where the occupancy flips: the
                            // crossing sits exactly on it, so box corners keep their position.
                            t = 0.5;
                        }
                        crossings.push(corner(a) + (corner(b) - corner(a)) * t);
                        crossing_corners.push((a, b, t));
                    }
                }
                let mass = crossings.iter().copied().sum::<Vec3>() / crossings.len() as f32;
                let (p, normal) = match kind {
                    MesherKind::SurfaceNets => {
                        (mass.clamp(Vec3::ZERO, Vec3::ONE), cell_normal(&d, mass))
                    }
                    MesherKind::DualContouring => {
                        let normals: Vec<Vec3> = crossing_corners
                            .iter()
                            .map(|&(a, b, t)| {
                                let na = tight_normal(
                                    &w.density,
                                    g,
                                    px + (a & 1),
                                    py + ((a >> 1) & 1),
                                    pz + (a >> 2),
                                );
                                let nb = tight_normal(
                                    &w.density,
                                    g,
                                    px + (b & 1),
                                    py + ((b >> 1) & 1),
                                    pz + (b >> 2),
                                );
                                let n = na.lerp(nb, t).normalize_or_zero();
                                if n == Vec3::ZERO {
                                    cell_normal(&d, mass)
                                } else {
                                    n
                                }
                            })
                            .collect();
                        let planes: Vec<(Vec3, Vec3)> = crossings
                            .iter()
                            .copied()
                            .zip(normals.iter().copied())
                            .collect();
                        let x = solve_qef(&planes, mass)
                            .clamp(Vec3::splat(-DC_MARGIN), Vec3::splat(1.0 + DC_MARGIN));
                        let sum: Vec3 = normals.iter().copied().sum();
                        let n = sum.normalize_or_zero();
                        (
                            x,
                            if n == Vec3::ZERO {
                                cell_normal(&d, mass)
                            } else {
                                n
                            },
                        )
                    }
                };
                let pc = p.clamp(Vec3::ZERO, Vec3::ONE);
                let (mat_ids, mat_weights) = vertex_materials(w, px, py, pz, pc);
                let local =
                    (Vec3::new(cx as f32, cy as f32, cz as f32) + p + Vec3::splat(0.5)) * cell_m;
                cell_vertex[ci(cx, cy, cz)] = mesh.vertices.len() as u32;
                let (ray_base, ray_frac) = ray_origin(IVec3::new(cx, cy, cz), p, normal, w.stride);
                mesh.vertices.push(Vertex {
                    pos: local.to_array(),
                    normal: normal.to_array(),
                    mat_ids,
                    mat_weights,
                    ao: unorm16(vertex_ao(
                        &w.density,
                        g,
                        Vec3::new(px as f32, py as f32, pz as f32) + pc,
                        normal,
                    )),
                    sky_vis: unorm16(sky.sky_vis(ray_base, ray_frac, normal)),
                });
            }
        }
    }
    // One quad per sign-change edge whose lower sample belongs to this chunk.
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let (px, py, pz) = (
                    (x + HALO) as usize,
                    (y + HALO) as usize,
                    (z + HALO) as usize,
                );
                let lo = den[w.gi(px, py, pz)] >= iso;
                for axis in 0..3usize {
                    let hi_idx = match axis {
                        0 => w.gi(px + 1, py, pz),
                        1 => w.gi(px, py + 1, pz),
                        _ => w.gi(px, py, pz + 1),
                    };
                    if lo == (den[hi_idx] >= iso) {
                        continue;
                    }
                    let e = |a: usize| {
                        let mut v = IVec3::ZERO;
                        v[a] = 1;
                        v
                    };
                    let (u, v) = (e((axis + 1) % 3), e((axis + 2) % 3));
                    let p = IVec3::new(x, y, z);
                    let cells = [p - u - v, p - v, p, p - u];
                    let mut q = [0u32; 4];
                    let mut ok = true;
                    for (k, c) in cells.iter().enumerate() {
                        let idx = cell_vertex[ci(c.x, c.y, c.z)];
                        ok &= idx != u32::MAX;
                        q[k] = idx;
                    }
                    if !ok {
                        continue;
                    }
                    let pos = |i: u32| Vec3::from(mesh.vertices[i as usize].pos);
                    let use_ac = pos(q[0]).distance_squared(pos(q[2]))
                        <= pos(q[1]).distance_squared(pos(q[3]));
                    // Counter-clockwise A, B, C, D faces +axis; flip when the solid is above.
                    let [a, b, c, d] = if lo { q } else { [q[0], q[3], q[2], q[1]] };
                    if use_ac {
                        mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
                    } else {
                        mesh.indices.extend_from_slice(&[b, c, d, b, d, a]);
                    }
                }
            }
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_core::ids::MaterialId;
    use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

    #[test]
    fn exclude_trees_drops_wood_and_foliage_only() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let with = MaterialTable::from_registry(&reg);
        let without = MaterialTable::from_registry_opts(&reg, true);
        let (mut trees, mut kept) = (0, 0);
        for (id, m) in reg.iter() {
            let i = id.index();
            let tagged = m
                .tags
                .iter()
                .any(|t| ["wood", "foliage", "berries"].contains(&t.as_str()));
            assert_eq!(without.is_tree_material(i), tagged, "{}", m.name);
            if tagged {
                trees += 1;
                assert!(!without.entry(i).solid, "{} is excluded", m.name);
                assert_eq!(without.entry(i).color, with.entry(i).color);
            } else {
                assert_eq!(without.entry(i).solid, with.entry(i).solid, "{}", m.name);
                kept += usize::from(with.entry(i).solid);
            }
        }
        assert!(trees >= 8 && kept > 5);
        for name in ["birch_wood", "conifer_wood", "conifer_needles"] {
            let i = reg.id_of(name).expect("material").index();
            assert!(with.entry(i).solid && !without.entry(i).solid, "{name}");
        }
        for tag in ["stone", "soil", "clay"] {
            let solid = reg
                .iter()
                .filter(|(_, m)| m.tags.iter().any(|t| t == tag))
                .all(|(id, _)| without.entry(id.index()).solid);
            assert!(solid, "{tag} stays solid");
        }
    }

    #[test]
    fn placed_wood_is_drawn_and_a_natural_trunk_is_left_to_its_tree() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry_opts(&reg, true);
        let (wood, _) = reg
            .iter()
            .find(|(_, m)| m.tags.iter().any(|t| t == WOOD_TAG))
            .expect("a wood");
        let chunk = ChunkPos::new(1, 1, 1);
        let mesh = |w: &VoxelWorld, kind, lod| mesh_chunk_lod(w, &table, chunk, kind, lod);
        for kind in KINDS {
            // The trunk of a procedural tree: unmarked wood, 0.4 m thick.
            let mut w = empty_world();
            let grown = Voxel::from_material(wood);
            w.fill_box(VoxelPos::new(40, 32, 40), VoxelPos::new(44, 64, 44), grown);
            for lod in 0..=MAX_LOD {
                assert!(mesh(&w, kind, lod).is_empty(), "the trunk, lod {lod}");
            }
            let empty = crate::uniform_skip::surely_empty(&w, &table, chunk, 0);
            assert!(empty, "nothing to mesh");
            // One block laid elsewhere in the same chunk: it alone is drawn, at its size.
            w.set(VoxelPos::new(54, 50, 54), Voxel::placed(wood));
            assert!(!crate::uniform_skip::surely_empty(&w, &table, chunk, 0));
            let block = mesh(&w, kind, 0);
            assert!(block.triangle_count() >= 12 && block.is_valid());
            for v in &block.vertices {
                let p = Vec3::from(v.pos) - Vec3::new(2.25, 1.85, 2.25);
                assert!(p.abs().max_element() < 0.12, "at the block: {p}");
                assert_eq!(usize::from(v.mat_ids[0]), wood.index());
            }
            // A wall one voxel thick is visible at every level of detail.
            let mut w = empty_world();
            let (lo, hi) = (VoxelPos::new(34, 32, 45), VoxelPos::new(62, 60, 46));
            w.fill_box(lo, hi, Voxel::placed(wood));
            for lod in 0..=MAX_LOD {
                let wall = mesh(&w, kind, lod);
                assert!(!wall.is_empty() && wall.is_valid(), "the wall, lod {lod}");
            }
        }
    }

    #[test]
    fn a_placed_wall_across_a_chunk_seam_is_closed() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry_opts(&reg, true);
        let wood = (0..reg.len()).find(|&i| table.is_wood(i)).expect("a wood");
        let mut w = empty_world();
        let (lo, hi) = (VoxelPos::new(40, 40, 45), VoxelPos::new(80, 60, 46));
        w.fill_box(lo, hi, Voxel::placed(MaterialId(wood as u16)));
        // Every edge of the two halves together belongs to two triangles.
        let mut edges = std::collections::BTreeMap::new();
        for cx in 1..=2 {
            let pos = ChunkPos::new(cx, 1, 1);
            let m = mesh_chunk(&w, &table, pos, MesherKind::SurfaceNets);
            let key = |i: u32| {
                let p = m.vertices[i as usize].pos;
                let x = p[0] + cx as f32 * N as f32 * VOXEL_SIZE_M;
                [x, p[1], p[2]].map(|c| (c * 1.0e4).round() as i32)
            };
            for t in m.indices.chunks_exact(3) {
                for k in 0..3 {
                    let (a, b) = (key(t[k]), key(t[(k + 1) % 3]));
                    *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
        }
        assert!(edges.len() > 1000 && edges.values().all(|&n| n == 2));
    }

    fn table() -> MaterialTable {
        let air = MaterialEntry {
            solid: false,
            color: [0.0; 3],
            roughness: 0.5,
            cover: false,
            liquid: false,
        };
        let rock = MaterialEntry {
            solid: true,
            color: [0.4, 0.3, 0.2],
            roughness: 0.8,
            cover: false,
            liquid: false,
        };
        let sand = MaterialEntry {
            solid: true,
            color: [0.8, 0.7, 0.4],
            roughness: 0.9,
            cover: false,
            liquid: false,
        };
        let water = MaterialEntry {
            solid: false,
            color: [0.1, 0.3, 0.4],
            roughness: 0.05,
            cover: false,
            liquid: true,
        };
        MaterialTable::new(vec![air, rock, sand, water])
    }

    /// A 96^3 voxel world (3^3 chunks), all chunks loaded as air.
    fn empty_world() -> VoxelWorld {
        let mut w = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(96, 96, 96),
        ));
        for z in 0..3 {
            for y in 0..3 {
                for x in 0..3 {
                    w.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        w
    }

    fn rock() -> Voxel {
        Voxel::from_material(MaterialId(1))
    }

    fn fill(w: &mut VoxelWorld, lo: [i32; 3], hi: [i32; 3]) {
        w.fill_box(
            VoxelPos::new(lo[0], lo[1], lo[2]),
            VoxelPos::new(hi[0], hi[1], hi[2]),
            rock(),
        );
    }

    fn fill_air(w: &mut VoxelWorld, lo: [i32; 3], hi: [i32; 3]) {
        w.fill_box(
            VoxelPos::new(lo[0], lo[1], lo[2]),
            VoxelPos::new(hi[0], hi[1], hi[2]),
            Voxel::from_material(MaterialId(0)),
        );
    }

    const KINDS: [MesherKind; 2] = [MesherKind::SurfaceNets, MesherKind::DualContouring];

    /// The bare surface (no skirts) at full resolution: the tests below look at the surface.
    fn mesh_chunk(
        world: &VoxelWorld,
        table: &MaterialTable,
        pos: ChunkPos,
        kind: MesherKind,
    ) -> ChunkMesh {
        mesh_chunk_lod_no_skirts(world, table, pos, kind, 0)
    }

    /// Rolling rock hills across the 96^3 world (surface 35..=51 voxels high).
    fn wavy_world() -> VoxelWorld {
        let mut w = empty_world();
        for z in 0..96 {
            for x in 0..96 {
                let h = 43.0 + 6.0 * (x as f32 / 9.0).sin() + 3.0 * (z as f32 / 7.0).cos();
                fill(&mut w, [x, 0, z], [x + 1, h as i32, z + 1]);
            }
        }
        w
    }

    #[test]
    fn open_plane_is_bright_and_cavities_are_dark() {
        let t = table();
        for kind in KINDS {
            let mut w = empty_world();
            fill(&mut w, [0, 0, 0], [96, 40, 96]);
            let plane = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), kind);
            assert!(!plane.vertices.is_empty());
            assert!(plane.vertices.iter().all(|v| v.ao_f32() > 0.85), "{kind:?}");

            // A narrow slot (2 voxels wide, 8 deep) cut into the plane.
            fill_air(&mut w, [47, 28, 40], [49, 40, 60]);
            let slot = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), kind);
            let min = slot.vertices.iter().map(|v| v.ao_f32()).fold(1.0, f32::min);
            assert!(min < 0.65, "{kind:?}: darkest slot vertex {min}");
        }
    }

    #[test]
    fn ao_and_sky_vis_match_across_chunk_seams() {
        let t = table();
        let mut w = wavy_world();
        fill_air(&mut w, [28, 30, 40], [36, 60, 44]);
        for kind in KINDS {
            for lod in 0..=MAX_LOD {
                let a = mesh_chunk_lod_no_skirts(&w, &t, ChunkPos::new(0, 1, 1), kind, lod);
                let b = mesh_chunk_lod_no_skirts(&w, &t, ChunkPos::new(1, 1, 1), kind, lod);
                let edge = 3.2 - 0.04 * (1 << lod) as f32;
                let mut checked = 0;
                for va in a.vertices.iter().filter(|v| v.pos[0] > edge) {
                    let x = va.pos[0] - 3.2;
                    let vb = b.vertices.iter().find(|vb| {
                        (vb.pos[0] - x).abs() < 1.0e-5
                            && (vb.pos[1] - va.pos[1]).abs() < 1.0e-5
                            && (vb.pos[2] - va.pos[2]).abs() < 1.0e-5
                    });
                    if let Some(vb) = vb {
                        assert_eq!(va.ao, vb.ao, "{kind:?} lod {lod}: ao");
                        assert_eq!(va.sky_vis, vb.sky_vis, "{kind:?} lod {lod}: sky_vis");
                        checked += 1;
                    }
                }
                assert!(checked > 0, "{kind:?} lod {lod}");
            }
        }
    }

    #[test]
    fn plane_sphere_and_box_mesh_validly() {
        let t = table();
        let mut plane = empty_world();
        fill(&mut plane, [0, 0, 0], [96, 40, 96]);
        let mut sphere = empty_world();
        let c = 48.0f32;
        for z in 30..66 {
            for y in 30..66 {
                for x in 30..66 {
                    let d = Vec3::new(x as f32 + 0.5 - c, y as f32 + 0.5 - c, z as f32 + 0.5 - c);
                    if d.length() < 14.0 {
                        sphere.set(VoxelPos::new(x, y, z), rock());
                    }
                }
            }
        }
        let mut cube = empty_world();
        fill(&mut cube, [40, 40, 40], [56, 56, 56]);
        for kind in KINDS {
            for (w, name) in [(&plane, "plane"), (&sphere, "sphere"), (&cube, "box")] {
                let mut tris = 0;
                for z in 0..3 {
                    for y in 0..3 {
                        for x in 0..3 {
                            let m = mesh_chunk(w, &t, ChunkPos::new(x, y, z), kind);
                            assert!(m.is_valid(), "{name} {kind:?} chunk {x} {y} {z}");
                            tris += m.triangle_count();
                        }
                    }
                }
                assert!(tris > 0, "{name} {kind:?} must have triangles");
            }
        }
        // A flat top lies on the voxel face: y = 4.0 m exactly, normals straight up.
        let m = mesh_chunk(&plane, &t, ChunkPos::new(1, 1, 1), MesherKind::SurfaceNets);
        for v in &m.vertices {
            assert!((v.pos[1] + 3.2 - 4.0).abs() < 0.03, "{v:?}");
            assert!(v.normal[1] > 0.99);
        }
    }

    fn corner_error(kind: MesherKind) -> f32 {
        let t = table();
        let mut w = empty_world();
        fill(&mut w, [40, 40, 40], [56, 56, 56]);
        // The sharp corner (56, 56, 56) voxels = 5.6 m, in chunk (1,1,1) coordinates.
        let corner = Vec3::splat(5.6 - 3.2);
        let m = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), kind);
        m.vertices
            .iter()
            .map(|v| Vec3::from(v.pos).distance(corner))
            .fold(f32::MAX, f32::min)
    }

    #[test]
    fn dual_contouring_keeps_box_corners_sharper() {
        let sn = corner_error(MesherKind::SurfaceNets);
        let dc = corner_error(MesherKind::DualContouring);
        assert!(dc < 0.6 * sn, "DC corner error {dc} m vs SN {sn} m");
    }

    #[test]
    fn adjacent_chunks_share_boundary_vertices() {
        let t = table();
        let mut w = empty_world();
        // A slab with a slope that crosses the x = 32 chunk boundary.
        for x in 0..96 {
            fill(&mut w, [x, 0, 0], [x + 1, 40 + x / 16, 96]);
        }
        for kind in KINDS {
            let a = mesh_chunk(&w, &t, ChunkPos::new(0, 1, 1), kind);
            let b = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), kind);
            let edge_a = a.vertices.iter().filter(|v| v.pos[0] > 3.2 - 0.05).count();
            assert!(edge_a > 0);
            for va in a.vertices.iter().filter(|v| v.pos[0] > 3.2 - 0.05) {
                // The same vertex in chunk B's coordinates.
                let x = va.pos[0] - 3.2;
                let hit = b.vertices.iter().any(|vb| {
                    (vb.pos[0] - x).abs() < 1.0e-5
                        && (vb.pos[1] - va.pos[1]).abs() < 1.0e-5
                        && (vb.pos[2] - va.pos[2]).abs() < 1.0e-5
                });
                assert!(hit, "{kind:?}: no matching vertex for {va:?}");
            }
        }
    }

    #[test]
    fn flat_plane_across_the_seam_has_matching_height() {
        let t = table();
        let mut w = empty_world();
        fill(&mut w, [0, 0, 0], [96, 40, 96]);
        let a = mesh_chunk(&w, &t, ChunkPos::new(0, 1, 0), MesherKind::DualContouring);
        let b = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 0), MesherKind::DualContouring);
        let max_a = a.vertices.iter().map(|v| v.pos[0]).fold(0.0, f32::max);
        let min_b = b.vertices.iter().map(|v| v.pos[0]).fold(f32::MAX, f32::min);
        // The quad strip across the seam is closed: vertices of both chunks are within one voxel.
        assert!(max_a + 3.2 - (min_b + 3.2) > -0.0 && (max_a - 3.2 - min_b).abs() <= 0.1 + 1.0e-4);
    }

    #[test]
    fn meshing_is_deterministic() {
        let t = table();
        let mut w = empty_world();
        fill(&mut w, [0, 0, 0], [96, 36, 96]);
        w.set(
            VoxelPos::new(50, 36, 50),
            Voxel::from_material(MaterialId(2)),
        );
        for kind in KINDS {
            let a = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), kind);
            let b = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), kind);
            assert_eq!(a, b);
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&a.vertices),
                bytemuck::cast_slice::<_, u8>(&b.vertices)
            );
        }
    }

    #[test]
    fn material_weights_sum_to_255_and_blend_across_a_boundary() {
        let t = table();
        let mut w = empty_world();
        fill(&mut w, [0, 0, 0], [96, 40, 96]);
        w.fill_box(
            VoxelPos::new(48, 39, 0),
            VoxelPos::new(96, 40, 96),
            Voxel::from_material(MaterialId(2)),
        );
        for kind in KINDS {
            let m = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), kind);
            assert!(!m.vertices.is_empty());
            let mut pure_rock = false;
            let mut pure_sand = false;
            let mut blended = false;
            for v in &m.vertices {
                let sum: u32 = v.mat_weights.iter().map(|&x| u32::from(x)).sum();
                assert_eq!(sum, 255);
                // Active slots name solid materials only.
                for (&id, &wt) in v.mat_ids.iter().zip(&v.mat_weights) {
                    assert!(wt == 0 || id == 1 || id == 2, "{id}");
                }
                let weight_of = |m: u8| -> u32 {
                    v.mat_ids
                        .iter()
                        .zip(&v.mat_weights)
                        .filter(|(i, _)| **i == m)
                        .map(|(_, &x)| u32::from(x))
                        .sum()
                };
                let (rock, sand) = (weight_of(1), weight_of(2));
                pure_rock |= rock == 255;
                pure_sand |= sand == 255;
                blended |= rock > 20 && sand > 20;
            }
            assert!(pure_rock && pure_sand && blended, "{kind:?}");
        }
    }

    #[test]
    fn material_identity_is_the_same_across_a_chunk_seam() {
        let t = table();
        let mut w = empty_world();
        fill(&mut w, [0, 0, 0], [96, 40, 96]);
        w.fill_box(
            VoxelPos::new(30, 39, 0),
            VoxelPos::new(66, 40, 96),
            Voxel::from_material(MaterialId(2)),
        );
        let a = mesh_chunk(&w, &t, ChunkPos::new(0, 1, 1), MesherKind::SurfaceNets);
        let b = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), MesherKind::SurfaceNets);
        let chunk_m = N as f32 * VOXEL_SIZE_M;
        let mut matched = 0;
        for va in &a.vertices {
            // The seam is the plane x = chunk_m of chunk a, x = 0 of chunk b.
            for vb in &b.vertices {
                let same = (va.pos[0] - chunk_m - vb.pos[0]).abs() < 1.0e-4
                    && (va.pos[1] - vb.pos[1]).abs() < 1.0e-4
                    && (va.pos[2] - vb.pos[2]).abs() < 1.0e-4;
                if same {
                    assert_eq!(va.mat_ids, vb.mat_ids);
                    assert_eq!(va.mat_weights, vb.mat_weights);
                    matched += 1;
                }
            }
        }
        assert!(matched > 8, "{matched} shared seam vertices");
    }

    #[test]
    fn every_triangle_has_one_material_set() {
        let t = table();
        let mut w = empty_world();
        fill(&mut w, [0, 0, 0], [96, 40, 96]);
        w.fill_box(
            VoxelPos::new(48, 39, 0),
            VoxelPos::new(96, 40, 96),
            Voxel::from_material(MaterialId(2)),
        );
        let m = mesh_chunk_lod(&w, &t, ChunkPos::new(1, 1, 1), MesherKind::SurfaceNets, 0);
        for tri in m.indices.chunks_exact(3) {
            let ids = |i: u32| m.vertices[i as usize].mat_ids;
            assert_eq!(ids(tri[0]), ids(tri[1]));
            assert_eq!(ids(tri[0]), ids(tri[2]));
        }
        assert!(m.is_valid());
    }

    #[test]
    fn quantized_weights_sum_exactly() {
        for w in [
            [1.0, 1.0, 1.0, 0.0],
            [0.3, 0.3, 0.3, 0.1],
            [5.0, 0.0, 0.0, 0.0],
            [0.0; 4],
        ] {
            let q = quantize_weights(w);
            assert_eq!(q.iter().map(|&x| u32::from(x)).sum::<u32>(), 255);
        }
    }

    #[test]
    fn triangles_face_the_air() {
        let t = table();
        let mut w = empty_world();
        fill(&mut w, [0, 0, 0], [96, 40, 96]);
        fill(&mut w, [40, 40, 40], [56, 52, 56]);
        for kind in KINDS {
            let m = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), kind);
            let mut wrong = 0;
            for tri in m.indices.chunks_exact(3) {
                let p = |i: u32| Vec3::from(m.vertices[i as usize].pos);
                let face = (p(tri[1]) - p(tri[0])).cross(p(tri[2]) - p(tri[0]));
                let n: Vec3 = tri
                    .iter()
                    .map(|&i| Vec3::from(m.vertices[i as usize].normal))
                    .sum();
                if face.dot(n) <= 0.0 {
                    wrong += 1;
                }
            }
            assert!(
                wrong * 50 < m.triangle_count(),
                "{kind:?}: {wrong} of {} triangles face the solid",
                m.triangle_count()
            );
        }
    }

    #[test]
    fn every_lod_meshes_validly_facing_the_air_and_deterministically() {
        let t = table();
        let w = wavy_world();
        for kind in KINDS {
            for lod in 0..=MAX_LOD {
                let m = mesh_chunk_lod(&w, &t, ChunkPos::new(1, 1, 1), kind, lod);
                assert!(m.is_valid(), "{kind:?} lod {lod}");
                assert!(m.triangle_count() > 0, "{kind:?} lod {lod}");
                assert_eq!(
                    m,
                    mesh_chunk_lod(&w, &t, ChunkPos::new(1, 1, 1), kind, lod),
                    "{kind:?} lod {lod} is deterministic"
                );
                // The surface alone (skirts face sideways by design) faces the air.
                let bare = mesh_chunk_lod_no_skirts(&w, &t, ChunkPos::new(1, 1, 1), kind, lod);
                let wrong = bare
                    .indices
                    .chunks_exact(3)
                    .filter(|tri| {
                        let p = |i: u32| Vec3::from(bare.vertices[i as usize].pos);
                        let face = (p(tri[1]) - p(tri[0])).cross(p(tri[2]) - p(tri[0]));
                        let n: Vec3 = tri
                            .iter()
                            .map(|&i| Vec3::from(bare.vertices[i as usize].normal))
                            .sum();
                        face.dot(n) <= 0.0
                    })
                    .count();
                assert!(
                    wrong * 20 < bare.triangle_count(),
                    "{kind:?} lod {lod}: {wrong} of {} triangles face the solid",
                    bare.triangle_count()
                );
            }
        }
    }

    #[test]
    fn coarse_cells_show_the_thin_soil_not_the_rock_below() {
        let t = table();
        let mut w = empty_world();
        fill(&mut w, [0, 0, 0], [96, 44, 96]);
        // Two voxels (20 cm) of sand on the rock: a quarter of an 80 cm cell.
        w.fill_box(
            VoxelPos::new(0, 44, 0),
            VoxelPos::new(96, 46, 96),
            Voxel::from_material(MaterialId(2)),
        );
        for kind in KINDS {
            for lod in 0..=MAX_LOD {
                let m = mesh_chunk_lod_no_skirts(&w, &t, ChunkPos::new(1, 1, 1), kind, lod);
                let share = |id: u8| -> u32 {
                    m.vertices
                        .iter()
                        .flat_map(|v| {
                            (0..4)
                                .filter(move |&k| v.mat_ids[k] == id)
                                .map(move |k| v.mat_weights[k])
                        })
                        .map(u32::from)
                        .sum()
                };
                assert!(
                    share(2) > 4 * share(1),
                    "{kind:?} lod {lod}: sand {} rock {}",
                    share(2),
                    share(1)
                );
            }
        }
    }

    #[test]
    fn triangle_count_falls_with_every_lod() {
        let t = table();
        let w = wavy_world();
        for kind in KINDS {
            let counts: Vec<usize> = (0..=MAX_LOD)
                .map(|lod| {
                    mesh_chunk_lod(&w, &t, ChunkPos::new(1, 1, 1), kind, lod).triangle_count()
                })
                .collect();
            assert!(
                counts.windows(2).all(|c| c[0] > c[1]),
                "{kind:?}: triangles per lod {counts:?}"
            );
        }
    }

    #[test]
    fn coarse_chunks_share_their_seam_vertices() {
        let t = table();
        let w = wavy_world();
        for kind in KINDS {
            for lod in 1..=MAX_LOD {
                let a = mesh_chunk_lod_no_skirts(&w, &t, ChunkPos::new(0, 1, 1), kind, lod);
                let b = mesh_chunk_lod_no_skirts(&w, &t, ChunkPos::new(1, 1, 1), kind, lod);
                let edge = 3.2 - 0.04 * (1 << lod) as f32;
                let on_seam: Vec<_> = a.vertices.iter().filter(|v| v.pos[0] > edge).collect();
                assert!(!on_seam.is_empty(), "{kind:?} lod {lod}");
                for va in on_seam {
                    let x = va.pos[0] - 3.2;
                    let hit = b.vertices.iter().any(|vb| {
                        (vb.pos[0] - x).abs() < 1.0e-5
                            && (vb.pos[1] - va.pos[1]).abs() < 1.0e-5
                            && (vb.pos[2] - va.pos[2]).abs() < 1.0e-5
                    });
                    assert!(hit, "{kind:?} lod {lod}: no matching vertex for {va:?}");
                }
            }
        }
    }

    #[test]
    fn skirts_hang_into_the_ground_and_stay_small() {
        let t = table();
        let w = wavy_world();
        for kind in KINDS {
            for lod in 0..=MAX_LOD {
                let stride = 1usize << lod;
                let bare = mesh_chunk_lod_no_skirts(&w, &t, ChunkPos::new(1, 1, 1), kind, lod);
                let full = mesh_chunk_lod(&w, &t, ChunkPos::new(1, 1, 1), kind, lod);
                assert!(full.is_valid(), "{kind:?} lod {lod}");
                assert_eq!(full.vertices[..bare.vertices.len()], bare.vertices[..]);
                assert_eq!(full.indices[..bare.indices.len()], bare.indices[..]);
                let depth = 0.65 * stride as f32 * VOXEL_SIZE_M;
                // Every skirt vertex is a surface vertex moved `depth` against its normal.
                for s in &full.vertices[bare.vertices.len()..] {
                    let n = Vec3::from(s.normal);
                    let moved = bare.vertices.iter().any(|v| {
                        v.normal == s.normal
                            && (Vec3::from(v.pos) - n * depth - Vec3::from(s.pos)).length() < 1.0e-5
                    });
                    assert!(moved, "{kind:?} lod {lod}: stray skirt vertex {s:?}");
                }
                let extra = full.triangle_count() - bare.triangle_count();
                assert!(extra > 0, "{kind:?} lod {lod}: a chunk seam needs skirts");
                if lod <= 1 {
                    assert!(
                        extra * 4 < bare.triangle_count(),
                        "{kind:?} lod {lod}: {extra} skirt triangles on {}",
                        bare.triangle_count()
                    );
                }
            }
        }
    }

    #[test]
    fn water_surface_is_extracted_from_exposed_liquid_tops() {
        let table = table();
        let mut w = empty_world();
        // Dry world: no water vertices anywhere.
        for z in 0..3 {
            for y in 0..3 {
                for x in 0..3 {
                    assert!(mesh_chunk_water_lod(&w, &table, ChunkPos::new(x, y, z), 0).is_empty());
                }
            }
        }
        // A pool of water: rock floor up to y = 10, water up to y = 20 over a 40 x 40 area.
        fill(&mut w, [0, 0, 0], [96, 10, 96]);
        let water = Voxel::from_material(MaterialId(3));
        w.fill_box(VoxelPos::new(20, 10, 20), VoxelPos::new(60, 20, 60), water);
        // Chunk (0, 0, 0) holds the floor and the pool's lower corner: the water top (y = 20) is in
        // chunk y = 0 (voxels 0..32).
        let m = mesh_chunk_water_lod(&w, &table, ChunkPos::new(0, 0, 0), 0);
        assert!(!m.is_empty());
        for v in &m.vertices {
            assert!(
                (v.pos[1] - 2.0).abs() < 1.0e-4,
                "flat surface at 2 m: {v:?}"
            );
        }
        // Every triangle faces up.
        for t in m.indices.chunks_exact(3) {
            let p = |i: u32| Vec3::from(m.vertices[i as usize].pos);
            assert!((p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).y > 0.0);
        }
        // The chunk above sees no exposed top; neither does a chunk without water.
        assert!(mesh_chunk_water_lod(&w, &table, ChunkPos::new(0, 1, 0), 0).is_empty());
        assert!(mesh_chunk_water_lod(&w, &table, ChunkPos::new(2, 0, 2), 0).is_empty());
        // Coarser levels keep the surface and shrink the mesh.
        let coarse = mesh_chunk_water_lod(&w, &table, ChunkPos::new(0, 0, 0), 2);
        assert!(!coarse.is_empty() && coarse.triangle_count() < m.triangle_count());
        // A partially filled voxel lowers the top.
        w.fill_box(
            VoxelPos::new(20, 20, 20),
            VoxelPos::new(60, 21, 60),
            water.with_aux(128),
        );
        let half = mesh_chunk_water_lod(&w, &table, ChunkPos::new(0, 0, 0), 0);
        assert!(
            half.vertices
                .iter()
                .all(|v| v.pos[1] > 2.04 && v.pos[1] < 2.1)
        );
    }

    #[test]
    fn chunk_water_vertices_agree_across_a_chunk_seam() {
        let table = table();
        let mut w = empty_world();
        fill(&mut w, [0, 0, 0], [96, 10, 96]);
        let water = Voxel::from_material(MaterialId(3));
        // The surface steps from 2.0 m to 2.4 m exactly at the seam between chunks x = 0 and 1.
        w.fill_box(VoxelPos::new(20, 10, 20), VoxelPos::new(32, 20, 60), water);
        w.fill_box(VoxelPos::new(32, 10, 20), VoxelPos::new(50, 24, 60), water);
        let left = mesh_chunk_water_lod(&w, &table, ChunkPos::new(0, 0, 0), 0);
        let right = mesh_chunk_water_lod(&w, &table, ChunkPos::new(1, 0, 0), 0);
        let chunk_m = 32.0 * VOXEL_SIZE_M;
        let seam = |m: &WaterMesh, x: f32| -> Vec<(i32, f32)> {
            let mut v: Vec<(i32, f32)> = m
                .vertices
                .iter()
                .filter(|v| (v.pos[0] - x).abs() < 1.0e-4)
                .map(|v| ((v.pos[2] * 1000.0).round() as i32, v.pos[1]))
                .collect();
            v.sort_by_key(|p| p.0);
            v
        };
        let (a, b) = (seam(&left, chunk_m), seam(&right, 0.0));
        assert!(!a.is_empty());
        let common = a
            .iter()
            .filter(|(z, _)| b.iter().any(|(z2, _)| z2 == z))
            .count();
        assert!(common > 10);
        for (z, y) in &a {
            if let Some((_, y2)) = b.iter().find(|(z2, _)| z2 == z) {
                assert!((y - y2).abs() < 1.0e-4, "seam height at z={z}: {y} vs {y2}");
            }
        }
    }
}
