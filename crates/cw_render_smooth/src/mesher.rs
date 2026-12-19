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
//! Everything a chunk needs is a pure function of the voxels in a 36^3 window (the chunk plus a
//! 2 voxel halo), so neighbouring chunks produce bit-identical vertices on their shared cells and
//! the seams are closed by construction.

use crate::MesherKind;
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, Mat3, UVec3, Vec3};
use cw_data::{MaterialRegistry, MicroShape, Phase};
use cw_voxel::{ChunkSlot, VoxelWorld};

/// Voxels per chunk edge.
const N: i32 = CHUNK_SIZE;
/// Halo of the sampled window on each side of the chunk, in voxels.
const HALO: i32 = 2;
/// Edge of the sampled window (`N + 2 * HALO`).
const G: usize = (N + 2 * HALO) as usize;
/// Cells per axis owned by one chunk's quad set: lower corners `-1..=N - 1`.
const CELLS: usize = (N + 1) as usize;
/// Density level of the surface. Slightly below zero so the blur does not erode convex corners
/// (a lone corner voxel blurs to -0.156) and a sharp box keeps its corner cell.
const ISO: f32 = -0.17;
/// Regularisation of the Dual Contouring solve towards the mass point (cell units).
const QEF_LAMBDA: f32 = 0.05;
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
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    /// Position in metres relative to the chunk's minimum corner.
    pub pos: [f32; 3],
    /// Unit surface normal (towards the air).
    pub normal: [f32; 3],
    /// Linear albedo.
    pub color: [f32; 3],
    /// Microfacet roughness in `[0.05, 1]`.
    pub roughness: f32,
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
                v.pos
                    .iter()
                    .chain(&v.normal)
                    .chain(&v.color)
                    .chain(Some(&v.roughness))
                    .all(|c| c.is_finite())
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
}

/// Per-material properties by material index, read from the registry (never by name).
#[derive(Clone, Debug)]
pub struct MaterialTable {
    entries: Vec<MaterialEntry>,
}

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
        Self { entries }
    }

    /// Reads the table from the registry. Solid and granular materials are terrain, except
    /// herbaceous ground cover (grass, flowers), which stays out of the smooth surface.
    pub fn from_registry(registry: &MaterialRegistry) -> Self {
        let mut entries = vec![
            MaterialEntry {
                solid: false,
                color: [0.5; 3],
                roughness: 0.85,
                cover: false,
            };
            registry.len()
        ];
        for (id, m) in registry.iter() {
            let Some(slot) = entries.get_mut(id.index()) else {
                continue;
            };
            let ground_cover =
                matches!(m.detail.micro_shape, MicroShape::Grass | MicroShape::Flower);
            let lin = |c: u8| srgb_to_linear(f32::from(c) / 255.0);
            *slot = MaterialEntry {
                solid: matches!(m.phase, Phase::Solid | Phase::Granular) && !ground_cover,
                color: [
                    lin(m.color_srgb.0),
                    lin(m.color_srgb.1),
                    lin(m.color_srgb.2),
                ],
                roughness: m.detail.roughness.clamp(0.05, 1.0),
                cover: ground_cover,
            };
        }
        Self { entries }
    }

    fn get(&self, index: usize) -> MaterialEntry {
        self.entries.get(index).copied().unwrap_or(MaterialEntry {
            solid: false,
            color: [0.5; 3],
            roughness: 0.85,
            cover: false,
        })
    }

    /// The entry of a material (non-solid grey for an unknown id).
    pub fn entry(&self, material_index: usize) -> MaterialEntry {
        self.get(material_index)
    }
}

/// The sampled window: occupancy and material of 36^3 voxels around a chunk.
struct Window {
    solid: Vec<bool>,
    material: Vec<u16>,
    any_solid: bool,
    any_air: bool,
}

#[inline]
fn gi(x: usize, y: usize, z: usize) -> usize {
    x + G * (y + G * z)
}

/// Reads the 36^3 window. Voxels of chunks that are not loaded repeat the nearest voxel of the
/// chunk being meshed, so an unloaded neighbour neither adds a wall nor a hole.
fn sample_window(world: &VoxelWorld, table: &MaterialTable, pos: ChunkPos) -> Window {
    let mut slots: [Option<&ChunkSlot>; 27] = [None; 27];
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let i = ((dx + 1) + 3 * ((dy + 1) + 3 * (dz + 1))) as usize;
                slots[i] = world.slot(ChunkPos(pos.0 + IVec3::new(dx, dy, dz)));
            }
        }
    }
    let bounds = world.bounds();
    let mut w = Window {
        solid: vec![false; G * G * G],
        material: vec![0; G * G * G],
        any_solid: false,
        any_air: false,
    };
    for pz in 0..G {
        for py in 0..G {
            for px in 0..G {
                let l = IVec3::new(px as i32, py as i32, pz as i32) - IVec3::splat(HALO);
                let c = IVec3::new(l.x.div_euclid(N), l.y.div_euclid(N), l.z.div_euclid(N));
                let si = ((c.x + 1) + 3 * ((c.y + 1) + 3 * (c.z + 1))) as usize;
                let (slot, r) = match slots[si] {
                    Some(s) => (
                        s,
                        IVec3::new(l.x.rem_euclid(N), l.y.rem_euclid(N), l.z.rem_euclid(N)),
                    ),
                    // Outside the world is air (the world's edge gets walls); a chunk that is
                    // merely not loaded yet repeats the nearest voxel of this one.
                    None if !bounds.contains(VoxelPos((pos.0 + c) * N)) => {
                        w.any_air = true;
                        continue;
                    }
                    None => match slots[13] {
                        Some(s) => (s, l.clamp(IVec3::ZERO, IVec3::splat(N - 1))),
                        None => continue,
                    },
                };
                let voxel = match slot {
                    ChunkSlot::Uniform(v) => *v,
                    ChunkSlot::Mixed(chunk) => {
                        chunk.get(UVec3::new(r.x as u32, r.y as u32, r.z as u32))
                    }
                };
                let id = voxel.material().index();
                let solid = table.get(id).solid;
                let i = gi(px, py, pz);
                w.solid[i] = solid;
                w.material[i] = id as u16;
                w.any_solid |= solid;
                w.any_air |= !solid;
            }
        }
    }
    w
}

/// Separable `[1, 2, 1] / 4` blur of the +-1 occupancy; valid for window indices `1..=G - 2`.
fn blurred_density(solid: &[bool]) -> Vec<f32> {
    let mut a: Vec<f32> = solid.iter().map(|&s| if s { 1.0 } else { -1.0 }).collect();
    let mut b = vec![0.0f32; a.len()];
    for axis in 0..3 {
        let stride = [1, G, G * G][axis];
        for z in 0..G {
            for y in 0..G {
                for x in 0..G {
                    let c = [x, y, z][axis];
                    if c == 0 || c == G - 1 {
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

/// Outward unit normal from the occupancy at window sample `(x, y, z)`: a central difference
/// along each axis smoothed only across the other two (tighter than the blurred field).
fn tight_normal(solid: &[bool], x: usize, y: usize, z: usize) -> Vec3 {
    const W: [f32; 3] = [1.0, 2.0, 1.0];
    let b = |x: usize, y: usize, z: usize| if solid[gi(x, y, z)] { 1.0 } else { -1.0 };
    let mut g = Vec3::ZERO;
    #[allow(clippy::needless_range_loop)]
    for j in 0..3 {
        for k in 0..3 {
            let w = W[j] * W[k];
            g.x += w * (b(x + 1, y + j - 1, z + k - 1) - b(x - 1, y + j - 1, z + k - 1));
            g.y += w * (b(x + j - 1, y + 1, z + k - 1) - b(x + j - 1, y - 1, z + k - 1));
            g.z += w * (b(x + j - 1, y + k - 1, z + 1) - b(x + j - 1, y + k - 1, z - 1));
        }
    }
    (-g).normalize_or_zero()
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

/// Meshes one chunk with the chosen vertex placement.
pub fn mesh_chunk(
    world: &VoxelWorld,
    table: &MaterialTable,
    pos: ChunkPos,
    kind: MesherKind,
) -> ChunkMesh {
    let window = sample_window(world, table, pos);
    mesh_window(&window, table, kind)
}

fn mesh_window(w: &Window, table: &MaterialTable, kind: MesherKind) -> ChunkMesh {
    let mut mesh = ChunkMesh::default();
    if !(w.any_solid && w.any_air) {
        return mesh;
    }
    let den = blurred_density(&w.solid);
    // Cell lower corner `c` (chunk-local, -1..=N-1) is window index `c + HALO`.
    let mut cell_vertex = vec![u32::MAX; CELLS * CELLS * CELLS];
    let ci = |x: i32, y: i32, z: i32| {
        ((x + 1) + CELLS as i32 * ((y + 1) + CELLS as i32 * (z + 1))) as usize
    };
    for cz in -1..N {
        for cy in -1..N {
            for cx in -1..N {
                let (px, py, pz) = (
                    (cx + HALO) as usize,
                    (cy + HALO) as usize,
                    (cz + HALO) as usize,
                );
                let mut d = [0.0f32; 8];
                let mut mask = 0u32;
                for (i, di) in d.iter_mut().enumerate() {
                    *di = den[gi(px + (i & 1), py + ((i >> 1) & 1), pz + (i >> 2))];
                    mask |= u32::from(*di >= ISO) << i;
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
                        let mut t = (d[a] - ISO) / (d[a] - d[b]);
                        let occupied = |i: usize| {
                            w.solid[gi(px + (i & 1), py + ((i >> 1) & 1), pz + (i >> 2))]
                        };
                        if kind == MesherKind::DualContouring && occupied(a) != occupied(b) {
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
                                    &w.solid,
                                    px + (a & 1),
                                    py + ((a >> 1) & 1),
                                    pz + (a >> 2),
                                );
                                let nb = tight_normal(
                                    &w.solid,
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
                // Colour and roughness from the solid voxels at the cell corners, weighted
                // trilinearly; a cell with no solid corner looks at its 4^3 neighbourhood.
                let (mut col, mut rough, mut wsum) = (Vec3::ZERO, 0.0f32, 0.0f32);
                let pc = p.clamp(Vec3::ZERO, Vec3::ONE);
                for i in 0..8 {
                    let (ox, oy, oz) = (i & 1, (i >> 1) & 1, i >> 2);
                    let idx = gi(px + ox, py + oy, pz + oz);
                    if !w.solid[idx] {
                        continue;
                    }
                    let wt = (if ox == 0 { 1.0 - pc.x } else { pc.x })
                        * (if oy == 0 { 1.0 - pc.y } else { pc.y })
                        * (if oz == 0 { 1.0 - pc.z } else { pc.z });
                    let mut m = table.get(usize::from(w.material[idx]));
                    if py + oy + 1 < G {
                        let above =
                            table.get(usize::from(w.material[gi(px + ox, py + oy + 1, pz + oz)]));
                        if above.cover {
                            m = above;
                        }
                    }
                    col += Vec3::from(m.color) * wt;
                    rough += m.roughness * wt;
                    wsum += wt;
                }
                if wsum < 1.0e-4 {
                    (col, rough, wsum) = (Vec3::ZERO, 0.0, 0.0);
                    for z in pz.saturating_sub(1)..(pz + 3).min(G) {
                        for y in py.saturating_sub(1)..(py + 3).min(G) {
                            for x in px.saturating_sub(1)..(px + 3).min(G) {
                                let idx = gi(x, y, z);
                                if w.solid[idx] {
                                    let m = table.get(usize::from(w.material[idx]));
                                    col += Vec3::from(m.color);
                                    rough += m.roughness;
                                    wsum += 1.0;
                                }
                            }
                        }
                    }
                }
                let (color, roughness) = if wsum > 0.0 {
                    (col / wsum, rough / wsum)
                } else {
                    (Vec3::splat(0.5), 0.85)
                };
                let local = (Vec3::new(cx as f32, cy as f32, cz as f32) + p + Vec3::splat(0.5))
                    * VOXEL_SIZE_M;
                cell_vertex[ci(cx, cy, cz)] = mesh.vertices.len() as u32;
                mesh.vertices.push(Vertex {
                    pos: local.to_array(),
                    normal: normal.to_array(),
                    color: color.to_array(),
                    roughness,
                });
            }
        }
    }
    // One quad per sign-change edge whose lower sample belongs to this chunk.
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let (px, py, pz) = (
                    (x + HALO) as usize,
                    (y + HALO) as usize,
                    (z + HALO) as usize,
                );
                let lo = den[gi(px, py, pz)] >= ISO;
                for axis in 0..3usize {
                    let hi_idx = match axis {
                        0 => gi(px + 1, py, pz),
                        1 => gi(px, py + 1, pz),
                        _ => gi(px, py, pz + 1),
                    };
                    if lo == (den[hi_idx] >= ISO) {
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
    use cw_voxel::{Voxel, VoxelBounds};

    fn table() -> MaterialTable {
        let air = MaterialEntry {
            solid: false,
            color: [0.0; 3],
            roughness: 0.5,
            cover: false,
        };
        let rock = MaterialEntry {
            solid: true,
            color: [0.4, 0.3, 0.2],
            roughness: 0.8,
            cover: false,
        };
        let sand = MaterialEntry {
            solid: true,
            color: [0.8, 0.7, 0.4],
            roughness: 0.9,
            cover: false,
        };
        MaterialTable::new(vec![air, rock, sand])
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

    const KINDS: [MesherKind; 2] = [MesherKind::SurfaceNets, MesherKind::DualContouring];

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
    fn colours_blend_between_materials() {
        let t = table();
        let mut w = empty_world();
        fill(&mut w, [0, 0, 0], [96, 40, 96]);
        w.fill_box(
            VoxelPos::new(48, 39, 0),
            VoxelPos::new(96, 40, 96),
            Voxel::from_material(MaterialId(2)),
        );
        let m = mesh_chunk(&w, &t, ChunkPos::new(1, 1, 1), MesherKind::SurfaceNets);
        let reds: Vec<f32> = m.vertices.iter().map(|v| v.color[0]).collect();
        let (lo, hi) = (
            reds.iter().cloned().fold(f32::MAX, f32::min),
            reds.iter().cloned().fold(0.0, f32::max),
        );
        assert!(lo < 0.45 && hi > 0.7, "{lo} {hi}");
        assert!(
            reds.iter().any(|&r| r > lo + 0.05 && r < hi - 0.05),
            "needs a blended vertex"
        );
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
}
