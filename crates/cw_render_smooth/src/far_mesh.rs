//! Multi-resolution terrain and water clipmap of the plan height field ([`FarTerrainData`]).
//!
//! Four nested square rings centred on the camera (snapped to the coarsest grid step): 4 m cells
//! out to 384 m, 8 m to 640 m, 16 m to 1536 m and 32 m to the world edge. Every ring is a hollow
//! square whose hole is filled by the finer ring inside it. Each ring is split into four
//! quadrants (tiles) with their own bounding boxes so the renderer can cull them.
//!
//! The terrain sits at the bare `height_m` (river and sea beds stay under the water); cells with a
//! water level get a separate [`WaterMesh`] at `water_level_m`, drawn by the transparent water
//! pass. The outer edge of every ring but the last is stitched to the coarser ring beyond it: its
//! vertices between two coarse vertices lie on the straight line between them, so the rings meet
//! without cracks. Vertices hold absolute world metres; the renderer shifts the meshes by the
//! (f64) camera position every frame.
//!
//! Ring 0 carries the meso-scale relief of the chunk generator (cliff terraces, ledges) when a
//! [`SurfaceSampler`] is given, see [`crate::far_relief`]; its final vertex heights are exported
//! as [`FarClipmap::heights`].

use crate::far_relief::{
    FarHeightGrid, MESH_TAPS, SurfaceSampler, filtered_surface_m, relief_weight,
};
use crate::far_surface::{FarSurface, bake_far_surface};
use crate::mesher::{ChunkMesh, Vertex, WaterMesh, WaterVertex};
use cw_core::glam::Vec3;
use cw_render::FarTerrainData;
use rayon::prelude::*;

/// Grid step of every ring in metres, finest first. Each step is twice the one before, which is
/// what the stitching of the ring borders relies on.
pub const RING_STEPS_M: [f32; 4] = [4.0, 8.0, 16.0, 32.0];
/// Half extent of the outer edge of rings 0 to 2 around the clipmap centre, in metres. The last
/// ring reaches the world edge.
pub const RING_EXTENTS_M: [f32; 3] = [384.0, 640.0, 1536.0];
/// The clipmap is rebuilt when the camera is this far (horizontally) from where it was built.
pub const REBUILD_DISTANCE_M: f32 = 32.0;
/// Number of rings.
const RINGS: usize = RING_STEPS_M.len();
/// Number of azimuths the horizon is baked for (every 45 degrees from +x towards +z).
pub const HORIZON_AZIMUTHS: usize = 8;
/// Marching samples per horizon azimuth, exponentially spaced from [`HORIZON_NEAR_M`] to
/// [`HORIZON_FAR_M`].
const HORIZON_STEPS: usize = 14;
/// Distance of the first horizon sample.
const HORIZON_NEAR_M: f32 = 24.0;
/// Distance of the last horizon sample.
const HORIZON_FAR_M: f32 = 2400.0;
/// Rings finer than this are never shaded by the horizon (the cascaded shadow maps cover them).
const HORIZON_FIRST_RING: usize = 1;

/// One quadrant of one ring: terrain and water meshes in absolute world metres plus bounds.
#[derive(Clone, Debug, Default)]
pub struct FarTile {
    /// Ring index (0 is the finest).
    pub ring: usize,
    /// Terrain at the bare height field (never lifted to the water level).
    pub terrain: ChunkMesh,
    /// Water surface at `water_level_m` over the cells that have one.
    pub water: WaterMesh,
    /// Per terrain vertex: the sine of the horizon elevation at 8 azimuths, one byte each (see
    /// [`horizon_bytes`]), packed little endian into two words. All zero on the rings the
    /// shadow cascades cover.
    pub horizon: Vec<[u32; 2]>,
    /// Lower corner of the bounding box of both meshes, world metres.
    pub min: Vec3,
    /// Upper corner of the bounding box of both meshes, world metres.
    pub max: Vec3,
}

/// The whole clipmap built for one camera position.
#[derive(Clone, Debug, Default)]
pub struct FarClipmap {
    /// Centre of the rings in world metres `(x, z)`, a multiple of the coarsest step.
    pub centre_m: (f32, f32),
    /// Non-empty tiles, ring by ring.
    pub tiles: Vec<FarTile>,
    /// The per-ring surface textures `fs_far` samples (see [`crate::far_surface`]).
    pub surface: FarSurface,
    /// Final vertex heights of ring 0 (what the voxel terrain morphs towards at its edge).
    pub heights: FarHeightGrid,
}

impl FarClipmap {
    /// Terrain triangles of all tiles.
    pub fn terrain_triangles(&self) -> usize {
        self.tiles.iter().map(|t| t.terrain.triangle_count()).sum()
    }

    /// Water triangles of all tiles.
    pub fn water_triangles(&self) -> usize {
        self.tiles.iter().map(|t| t.water.triangle_count()).sum()
    }
}

/// The clipmap centre for a camera at world `(x, z)`: snapped to the coarsest grid step so every
/// ring's grid stays aligned with the finer ones.
pub fn clipmap_centre(x_m: f64, z_m: f64) -> (f32, f32) {
    let step = f64::from(RING_STEPS_M[RINGS - 1]);
    (
        ((x_m / step).round() * step) as f32,
        ((z_m / step).round() * step) as f32,
    )
}

/// Whether a clipmap built around `built_at` (camera `(x, z)`) is stale for a camera at `now`.
pub fn needs_rebuild(built_at: (f64, f64), now: (f64, f64)) -> bool {
    let (dx, dz) = (now.0 - built_at.0, now.1 - built_at.1);
    dx * dx + dz * dz > f64::from(REBUILD_DISTANCE_M).powi(2)
}

/// Samples a per-cell map bilinearly at world position `(x, z)` (cell centres at half cells).
fn bilinear(data: &FarTerrainData, map: &[f32], x: f32, z: f32) -> f32 {
    let (w, h) = data.cells;
    let u = (x / data.cell_m - 0.5).clamp(0.0, (w - 1) as f32);
    let v = (z / data.cell_m - 0.5).clamp(0.0, (h - 1) as f32);
    let (i, j) = (
        (u.floor() as usize).min(w - 2),
        (v.floor() as usize).min(h - 2),
    );
    let (fu, fv) = (u - i as f32, v - j as f32);
    let at = |i: usize, j: usize| map[j * w + i];
    let top = at(i, j) * (1.0 - fu) + at(i + 1, j) * fu;
    let bottom = at(i, j + 1) * (1.0 - fu) + at(i + 1, j + 1) * fu;
    top * (1.0 - fv) + bottom * fv
}

/// Water level of the cell containing `(x, z)` (`NaN` = dry or no water data).
fn nearest_level(data: &FarTerrainData, x: f32, z: f32) -> f32 {
    let (w, h) = data.cells;
    if data.water_level_m.len() != w * h {
        return f32::NAN;
    }
    let (ci, cj) = (
        ((x / data.cell_m) as usize).min(w - 1),
        ((z / data.cell_m) as usize).min(h - 1),
    );
    data.water_level_m[cj * w + ci]
}

/// Depth (m) of the plan water above `y_m` at `(x, z)`: positive when a camera at height `y_m`
/// is under the plan water surface there, 0 over dry land or above the water.
pub fn plan_water_depth_m(data: &FarTerrainData, x: f64, z: f64, y_m: f64) -> f32 {
    let level = nearest_level(data, x as f32, z as f32);
    if !level.is_finite() || level <= bilinear(data, &data.height_m, x as f32, z as f32) {
        return 0.0;
    }
    (f64::from(level) - y_m).max(0.0) as f32
}

/// Ground materials at `(x, z)`: the four nearest cells' surface materials, up to four distinct
/// ones, ascending by index with bilinear weights summing to 255 (the layout of
/// [`crate::mesher::Vertex`]).
pub(crate) fn ground_materials(data: &FarTerrainData, x: f32, z: f32) -> ([u8; 4], [u8; 4]) {
    let (w, h) = data.cells;
    let u = (x / data.cell_m - 0.5).clamp(0.0, (w - 1) as f32);
    let v = (z / data.cell_m - 0.5).clamp(0.0, (h - 1) as f32);
    let (i0, j0) = (
        (u.floor() as usize).min(w - 2),
        (v.floor() as usize).min(h - 2),
    );
    let (fu, fv) = (u - i0 as f32, v - j0 as f32);
    let mut found = [(0u8, 0.0f32); 4];
    let mut kinds = 0;
    for (di, dj, wt) in [
        (0, 0, (1.0 - fu) * (1.0 - fv)),
        (1, 0, fu * (1.0 - fv)),
        (0, 1, (1.0 - fu) * fv),
        (1, 1, fu * fv),
    ] {
        let id = u8::try_from(data.surface_material[(j0 + dj) * w + i0 + di]).unwrap_or(0);
        if let Some(e) = found[..kinds].iter_mut().find(|e| e.0 == id) {
            e.1 += wt;
        } else {
            found[kinds] = (id, wt);
            kinds += 1;
        }
    }
    found[..kinds].sort_by_key(|e| e.0);
    let mut ids = [found[0].0; 4];
    let mut weights = [0.0f32; 4];
    for (k, e) in found[..kinds].iter().enumerate() {
        ids[k] = e.0;
        weights[k] = e.1;
    }
    (ids, crate::mesher::quantize_weights(weights))
}

/// Horizon of the ground at `(x, z)` (world metres, height `y_m`): for each of 8 azimuths
/// (direction `(cos(k * 45 deg), sin(k * 45 deg))` in `(x, z)`) the sine of the highest elevation
/// angle at which the height field blocks the sky, clamped to `[0, 1]` and stored in one byte
/// (`255` = straight up). A sun whose elevation sine is below the stored value is hidden behind
/// the terrain; the renderer interpolates between the two nearest azimuths.
pub fn horizon_bytes(data: &FarTerrainData, x: f32, z: f32, y_m: f32) -> [u8; HORIZON_AZIMUTHS] {
    let size = (
        data.cells.0 as f32 * data.cell_m,
        data.cells.1 as f32 * data.cell_m,
    );
    let ratio = (HORIZON_FAR_M / HORIZON_NEAR_M).powf(1.0 / (HORIZON_STEPS - 1) as f32);
    let mut out = [0u8; HORIZON_AZIMUTHS];
    for (k, byte) in out.iter_mut().enumerate() {
        let a = k as f32 * std::f32::consts::FRAC_PI_4;
        let (dx, dz) = (a.cos(), a.sin());
        let mut best = 0.0f32;
        let mut dist = HORIZON_NEAR_M;
        for _ in 0..HORIZON_STEPS {
            let (px, pz) = (x + dx * dist, z + dz * dist);
            if px < 0.0 || pz < 0.0 || px > size.0 || pz > size.1 {
                break;
            }
            let rise = bilinear(data, &data.height_m, px, pz) - y_m;
            if rise > 0.0 {
                best = best.max(rise / (rise * rise + dist * dist).sqrt());
            }
            dist *= ratio;
        }
        *byte = (best * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Packs 8 horizon bytes into two little endian words (byte `k` in word `k / 4`, bits
/// `8 * (k % 4)`), the layout `vs_far` unpacks.
pub fn pack_horizon(bytes: [u8; HORIZON_AZIMUTHS]) -> [u32; 2] {
    [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
    ]
}

/// One quadrant of a ring, in grid indices of the ring's step.
struct TileSpec {
    ring: usize,
    step_m: f32,
    /// Vertex index range of the quadrant, inclusive of the far edge: cells `i0..i1`, `j0..j1`.
    i0: i64,
    i1: i64,
    j0: i64,
    j1: i64,
    /// Hole left to the finer rings (cell index range), `None` for ring 0.
    hole: Option<(i64, i64, i64, i64)>,
    /// Outer border of the ring in vertex indices, `None` for the last ring (the world edge).
    outer: Option<(i64, i64, i64, i64)>,
}

/// The tile specs of the four rings around `centre_m` for a world of `size_m`.
fn tile_specs(centre_m: (f32, f32), size_m: (f32, f32)) -> Vec<TileSpec> {
    let mut specs = Vec::new();
    for (ring, &step) in RING_STEPS_M.iter().enumerate() {
        let idx = |m: f32| (m / step).round() as i64;
        let (ic, jc) = (idx(centre_m.0), idx(centre_m.1));
        // The world in cells of this step (the last cell may be cut short by the world edge).
        let (nx, nz) = (
            (size_m.0 / step).ceil() as i64,
            (size_m.1 / step).ceil() as i64,
        );
        let (ext, outer) = match RING_EXTENTS_M.get(ring) {
            Some(&e) => {
                let e = idx(e);
                (e, Some((ic - e, ic + e, jc - e, jc + e)))
            }
            None => (i64::MAX / 4, None),
        };
        let hole = ring.checked_sub(1).map(|r| {
            let e = (RING_EXTENTS_M[r] / step).round() as i64;
            (ic - e, ic + e, jc - e, jc + e)
        });
        for (qx, qz) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let range = |c: i64, e: i64, n: i64, q: i64| {
                if q == 0 {
                    ((c - e).clamp(0, n), c.clamp(0, n))
                } else {
                    (c.clamp(0, n), c.saturating_add(e).clamp(0, n))
                }
            };
            let (i0, i1) = range(ic, ext, nx, qx);
            let (j0, j1) = range(jc, ext, nz, qz);
            if i1 > i0 && j1 > j0 {
                specs.push(TileSpec {
                    ring,
                    step_m: step,
                    i0,
                    i1,
                    j0,
                    j1,
                    hole,
                    outer,
                });
            }
        }
    }
    specs
}

/// Builds the clipmap around `centre_m` (see [`clipmap_centre`]). Ring 0 follows `surface` where
/// given (see [`crate::far_relief`]). Returns no tiles when the data is degenerate. Tiles are
/// meshed in parallel.
pub fn build_clipmap(
    data: &FarTerrainData,
    centre_m: (f32, f32),
    surface: Option<&dyn SurfaceSampler>,
) -> FarClipmap {
    let (w, h) = data.cells;
    if w < 2 || h < 2 || data.height_m.len() != w * h || data.surface_material.len() != w * h {
        return FarClipmap {
            centre_m,
            ..FarClipmap::default()
        };
    }
    let size_m = (w as f32 * data.cell_m, h as f32 * data.cell_m);
    let specs = tile_specs(centre_m, size_m);
    let ring0 = RingGrid::build(data, centre_m, size_m, surface);
    let tiles: Vec<FarTile> = specs
        .par_iter()
        .map(|spec| build_tile(data, spec, size_m, (spec.ring == 0).then_some(&ring0)))
        .filter(|t| !t.terrain.is_empty())
        .collect();
    FarClipmap {
        centre_m,
        tiles,
        surface: bake_far_surface(data, centre_m, surface),
        heights: ring0.export(),
    }
}

/// Ring 0 vertex heights (plan height blended with the filtered generator surface) on the whole
/// square of the ring plus a one vertex margin for the normals.
struct RingGrid {
    /// Grid index of the first stored vertex (the margin) on both axes.
    i0: i64,
    j0: i64,
    /// Stored vertices per side (the ring's `2 e + 1` plus the margin on both sides).
    n: usize,
    h: Vec<f32>,
    /// Outer border of the ring in vertex indices (stitched to ring 1).
    outer: (i64, i64, i64, i64),
}

impl RingGrid {
    fn build(
        data: &FarTerrainData,
        centre_m: (f32, f32),
        size_m: (f32, f32),
        surface: Option<&dyn SurfaceSampler>,
    ) -> Self {
        let step = RING_STEPS_M[0];
        let idx = |m: f32| (m / step).round() as i64;
        let (ic, jc, e) = (idx(centre_m.0), idx(centre_m.1), idx(RING_EXTENTS_M[0]));
        let n = (2 * e + 3) as usize;
        let (i0, j0) = (ic - e - 1, jc - e - 1);
        let mut h = vec![0.0f32; n * n];
        h.par_chunks_mut(n).enumerate().for_each(|(row, out)| {
            for (col, y) in out.iter_mut().enumerate() {
                let x = ((i0 + col as i64) as f32 * step).min(size_m.0);
                let z = ((j0 + row as i64) as f32 * step).min(size_m.1);
                let plan = bilinear(data, &data.height_m, x, z);
                let wt = relief_weight(centre_m, x, z);
                *y = match surface {
                    Some(s) if wt > 0.0 => {
                        plan + wt * (filtered_surface_m(s, x, z, step, MESH_TAPS, size_m) - plan)
                    }
                    _ => plan,
                };
            }
        });
        Self {
            i0,
            j0,
            n,
            h,
            outer: (ic - e, ic + e, jc - e, jc + e),
        }
    }

    /// Height of vertex `(i, j)` (clamped to the stored square).
    fn at(&self, i: i64, j: i64) -> f32 {
        let last = self.n as i64 - 1;
        let (c, r) = ((i - self.i0).clamp(0, last), (j - self.j0).clamp(0, last));
        self.h[r as usize * self.n + c as usize]
    }

    /// The final (stitched) vertex heights of the ring without the margin.
    fn export(&self) -> FarHeightGrid {
        let step = RING_STEPS_M[0];
        let n = self.n - 2;
        let (oi, _, oj, _) = self.outer;
        let height_m = (0..n * n)
            .map(|k| {
                let (i, j) = (oi + (k % n) as i64, oj + (k / n) as i64);
                stitched_height(Some(self.outer), &|a, b| self.at(a, b), i, j)
            })
            .collect();
        FarHeightGrid {
            origin_m: (oi as f32 * step, oj as f32 * step),
            step_m: step,
            n,
            height_m,
        }
    }
}

/// Height of vertex `(i, j)` from the per-vertex heights `h`: on the outer border of a ring
/// (`outer`, vertex indices), vertices between two coarse-grid vertices lie on the straight line
/// between them, which is the edge the coarser ring draws.
fn stitched_height(
    outer: Option<(i64, i64, i64, i64)>,
    h: &dyn Fn(i64, i64) -> f32,
    i: i64,
    j: i64,
) -> f32 {
    if let Some((oi0, oi1, oj0, oj1)) = outer {
        let on_x_edge = i == oi0 || i == oi1;
        let on_z_edge = j == oj0 || j == oj1;
        if on_x_edge && !on_z_edge && (j - oj0) % 2 != 0 {
            return 0.5 * (h(i, j - 1) + h(i, j + 1));
        }
        if on_z_edge && !on_x_edge && (i - oi0) % 2 != 0 {
            return 0.5 * (h(i - 1, j) + h(i + 1, j));
        }
    }
    h(i, j)
}

/// Gentle concavity AO of the far terrain from the mean neighbour rise per cell width
/// (`(avg_neighbours - centre) / step`): `1` on flat ground and ridges, down to `0.72` in
/// pronounced valleys.
fn far_ao(rise: f32) -> f32 {
    1.0 - 0.28 * (rise / 0.2).clamp(0.0, 1.0)
}

fn build_tile(
    data: &FarTerrainData,
    spec: &TileSpec,
    size_m: (f32, f32),
    grid: Option<&RingGrid>,
) -> FarTile {
    let step = spec.step_m;
    let pos_of = |i: i64, j: i64| {
        (
            (i as f32 * step).min(size_m.0),
            (j as f32 * step).min(size_m.1),
        )
    };
    // Height of grid vertex (i, j): ring 0 from its blended grid, the others from the plan.
    let h = |i: i64, j: i64| match grid {
        Some(g) => g.at(i, j),
        None => {
            let (x, z) = pos_of(i, j);
            bilinear(data, &data.height_m, x, z)
        }
    };
    let (nx, nz) = (
        (spec.i1 - spec.i0 + 1) as usize,
        (spec.j1 - spec.j0 + 1) as usize,
    );
    let in_hole = |i: i64, j: i64| {
        spec.hole
            .is_some_and(|(a, b, c, d)| i >= a && i < b && j >= c && j < d)
    };

    let vertex = |i: i64, j: i64| {
        let (x, z) = pos_of(i, j);
        let y = stitched_height(spec.outer, &h, i, j);
        let dx = h(i + 1, j) - h(i - 1, j);
        let dz = h(i, j + 1) - h(i, j - 1);
        let normal = Vec3::new(-dx / (2.0 * step), 1.0, -dz / (2.0 * step)).normalize();
        let (mat_ids, mat_weights) = ground_materials(data, x, z);
        // Concavity AO: a vertex below the mean of its four neighbours sits in a valley.
        let avg = 0.25 * (h(i + 1, j) + h(i - 1, j) + h(i, j + 1) + h(i, j - 1));
        let ao = far_ao((avg - h(i, j)) / step);
        Vertex {
            pos: [x, y, z],
            normal: normal.to_array(),
            mat_ids,
            mat_weights,
            ao: crate::mesher::unorm16(ao),
            sky_vis: u16::MAX,
        }
    };

    let mut terrain = ChunkMesh::default();
    let mut water = WaterMesh::default();
    let mut index_of = vec![u32::MAX; nx * nz];
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for j in spec.j0..spec.j1 {
        for i in spec.i0..spec.i1 {
            if in_hole(i, j) {
                continue;
            }
            let corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            let mut quad = [0u32; 4];
            for (q, &(ci, cj)) in quad.iter_mut().zip(&corners) {
                let k = (cj - spec.j0) as usize * nx + (ci - spec.i0) as usize;
                if index_of[k] == u32::MAX {
                    index_of[k] = terrain.vertices.len() as u32;
                    let v = vertex(ci, cj);
                    lo = lo.min(Vec3::from(v.pos));
                    hi = hi.max(Vec3::from(v.pos));
                    terrain.vertices.push(v);
                }
                *q = index_of[k];
            }
            // Counter-clockwise seen from above (+y): x to the right, z towards the viewer.
            terrain
                .indices
                .extend_from_slice(&[quad[0], quad[3], quad[2], quad[0], quad[2], quad[1]]);
            add_water_quad(
                data,
                &corners.map(|(ci, cj)| pos_of(ci, cj)),
                &mut water,
                |q| bounds(&mut lo, &mut hi, q),
            );
        }
    }
    crate::mesher::unify_triangle_materials(&mut terrain);
    let horizon = if spec.ring >= HORIZON_FIRST_RING {
        terrain
            .vertices
            .iter()
            .map(|v| pack_horizon(horizon_bytes(data, v.pos[0], v.pos[2], v.pos[1])))
            .collect()
    } else {
        vec![[0; 2]; terrain.vertices.len()]
    };
    FarTile {
        ring: spec.ring,
        terrain,
        water,
        horizon,
        min: lo,
        max: hi,
    }
}

fn bounds(lo: &mut Vec3, hi: &mut Vec3, p: Vec3) {
    *lo = lo.min(p);
    *hi = hi.max(p);
}

/// Adds the water quad over one grid cell when any corner is wet. Its dry corners take the
/// highest level of the wet corners, so the sheet runs under the shore (the opaque ground hides
/// that part and the shader fades the water out where the column of water gets thin).
fn add_water_quad(
    data: &FarTerrainData,
    corners: &[(f32, f32); 4],
    water: &mut WaterMesh,
    mut grow: impl FnMut(Vec3),
) {
    let mut level = [f32::NAN; 4];
    let mut best = f32::NAN;
    for (l, &(x, z)) in level.iter_mut().zip(corners) {
        let cell = nearest_level(data, x, z);
        if cell.is_finite() && cell > bilinear(data, &data.height_m, x, z) {
            *l = cell;
            if best.is_nan() || cell > best {
                best = cell;
            }
        }
    }
    if best.is_nan() {
        return;
    }
    let base = water.vertices.len() as u32;
    for (l, &(x, z)) in level.iter().zip(corners) {
        let y = if l.is_finite() { *l } else { best };
        grow(Vec3::new(x, y, z));
        water.vertices.push(WaterVertex { pos: [x, y, z] });
    }
    // Counter-clockwise seen from above (+y).
    water
        .indices
        .extend_from_slice(&[base, base + 3, base + 2, base, base + 2, base + 1]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4096 m world of 4 m cells: a gentle slope with bumps and a lake in one corner.
    fn world() -> FarTerrainData {
        let (w, h) = (1024usize, 1024usize);
        let height_m = (0..w * h)
            .map(|k| {
                let (i, j) = ((k % w) as f32, (k / w) as f32);
                50.0 + 0.02 * i + 8.0 * (i * 0.05).sin() * (j * 0.03).cos()
            })
            .collect();
        let water_level_m = (0..w * h)
            .map(|k| {
                if k % w < 200 && k / w < 200 {
                    80.0
                } else {
                    f32::NAN
                }
            })
            .collect();
        FarTerrainData {
            cells: (w, h),
            cell_m: 4.0,
            height_m,
            water_level_m,
            surface_material: vec![1; w * h],
            ground_material: Vec::new(),
            water_material: 2,
            canopy_height_m: Vec::new(),
        }
    }

    /// Area of a mesh seen from above.
    fn area_xz(mesh: &ChunkMesh) -> f64 {
        mesh.indices
            .chunks_exact(3)
            .map(|t| {
                let p = |i: u32| Vec3::from(mesh.vertices[i as usize].pos);
                let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
                let cross = (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
                f64::from(cross.abs()) * 0.5
            })
            .sum()
    }

    #[test]
    fn the_centre_snaps_to_the_coarsest_step() {
        assert_eq!(clipmap_centre(2000.0, 2010.0), (2016.0, 2016.0));
        assert_eq!(clipmap_centre(15.9, 16.1), (0.0, 32.0));
        assert!(!needs_rebuild((100.0, 100.0), (120.0, 120.0)));
        assert!(needs_rebuild((100.0, 100.0), (140.0, 100.0)));
    }

    #[test]
    fn rings_are_valid_strictly_coarser_and_cover_the_world_once() {
        let data = world();
        let map = build_clipmap(&data, clipmap_centre(2000.0, 2100.0), None);
        assert!(!map.tiles.is_empty());
        // Every ring is present, with cells of exactly its step.
        for (ring, &step) in RING_STEPS_M.iter().enumerate() {
            let tiles: Vec<&FarTile> = map.tiles.iter().filter(|t| t.ring == ring).collect();
            assert!(!tiles.is_empty(), "ring {ring}");
            for t in tiles {
                assert!(t.terrain.is_valid());
                for tri in t.terrain.indices.chunks_exact(3) {
                    let p = |i: u32| Vec3::from(t.terrain.vertices[i as usize].pos);
                    let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
                    let span = (a.x - b.x)
                        .abs()
                        .max((a.z - b.z).abs())
                        .max((a.x - c.x).abs());
                    assert!(span <= step + 1.0e-3, "ring {ring} span {span}");
                }
            }
        }
        // The terrain tiles tile the world exactly once (no holes, no overlap).
        let area: f64 = map.tiles.iter().map(|t| area_xz(&t.terrain)).sum();
        assert!((area - 4096.0 * 4096.0).abs() < 1.0, "{area}");
        // Triangle counts stay in the intended range, far below the old 524k.
        let tris = map.terrain_triangles();
        assert!(tris > 60_000 && tris < 200_000, "{tris}");
        // Finite values everywhere, every triangle faces up, bounds hold every vertex.
        for t in &map.tiles {
            for v in &t.terrain.vertices {
                assert!(v.pos.iter().chain(&v.normal).all(|x| x.is_finite()));
                assert_eq!(
                    v.mat_weights.iter().map(|&w| u32::from(w)).sum::<u32>(),
                    255
                );
                let p = Vec3::from(v.pos);
                assert!(p.cmpge(t.min - Vec3::splat(1.0e-3)).all());
                assert!(p.cmple(t.max + Vec3::splat(1.0e-3)).all());
            }
            for tri in t.terrain.indices.chunks_exact(3) {
                let p = |i: u32| Vec3::from(t.terrain.vertices[i as usize].pos);
                assert!((p(tri[1]) - p(tri[0])).cross(p(tri[2]) - p(tri[0])).y > 0.0);
            }
            for v in &t.water.vertices {
                assert!(v.pos.iter().all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn rings_meet_without_cracks() {
        let data = world();
        let centre = clipmap_centre(2048.0, 2048.0);
        let map = build_clipmap(&data, centre, None);
        // Along the outer border of ring 0 every vertex lies on the line between the two
        // nearest vertices of the coarse grid (the edge ring 1 draws).
        let e = RING_EXTENTS_M[0];
        let step = RING_STEPS_M[0];
        let mut checked = 0;
        for t in map.tiles.iter().filter(|t| t.ring == 0) {
            for v in &t.terrain.vertices {
                let (dx, dz) = (v.pos[0] - centre.0, v.pos[2] - centre.1);
                if (dx.abs() - e).abs() > 1.0e-3 || dz.abs() >= e - 1.0e-3 {
                    continue;
                }
                let k = ((v.pos[2] / step).round() as i64) % 2;
                if k == 0 {
                    continue;
                }
                let h = |z: f32| bilinear(&data, &data.height_m, v.pos[0], z);
                let expect = 0.5 * (h(v.pos[2] - step) + h(v.pos[2] + step));
                assert!((v.pos[1] - expect).abs() < 1.0e-3, "{v:?} {expect}");
                checked += 1;
            }
        }
        assert!(checked > 20, "{checked}");
    }

    #[test]
    fn water_follows_the_wet_cells_and_the_camera_moves_the_rings() {
        let data = world();
        let map = build_clipmap(&data, clipmap_centre(100.0, 100.0), None);
        let water: Vec<&FarTile> = map.tiles.iter().filter(|t| !t.water.is_empty()).collect();
        assert!(!water.is_empty());
        for t in water {
            for v in &t.water.vertices {
                assert!((v.pos[1] - 80.0).abs() < 1.0e-3 && v.pos[0] < 900.0 && v.pos[2] < 900.0);
            }
            for tri in t.water.indices.chunks_exact(3) {
                let p = |i: u32| Vec3::from(t.water.vertices[i as usize].pos);
                assert!((p(tri[1]) - p(tri[0])).cross(p(tri[2]) - p(tri[0])).y > 0.0);
            }
        }
        // A corner camera still covers the whole world once.
        let area: f64 = map.tiles.iter().map(|t| area_xz(&t.terrain)).sum();
        assert!((area - 4096.0 * 4096.0).abs() < 1.0, "{area}");
    }

    #[test]
    fn a_valley_floor_sees_high_horizons_over_its_ridges_and_low_ones_down_the_valley() {
        // A valley running along z: walls 200 m high 120 m either side of x = 2048, flat otherwise.
        let mut data = world();
        let (w, h) = data.cells;
        for j in 0..h {
            for i in 0..w {
                let x = (i as f32 + 0.5) * data.cell_m;
                let wall = (x - 2048.0).abs() > 120.0;
                data.height_m[j * w + i] = if wall { 250.0 } else { 50.0 };
            }
        }
        let bytes = horizon_bytes(&data, 2048.0, 2048.0, 50.0);
        // +x (azimuth 0) and -x (azimuth 4) face the walls, +-z (2 and 6) run down the valley.
        assert!(bytes[0] > 100 && bytes[4] > 100, "{bytes:?}");
        assert!(bytes[2] < 5 && bytes[6] < 5, "{bytes:?}");
        // The wall 120 m away rises 200 m: sin(atan(200 / 120)) is about 0.86.
        assert!(bytes[0] > 190 && bytes[0] < 240, "{bytes:?}");
        // The coarse rings carry horizons, the finest ring none.
        let map = build_clipmap(&data, clipmap_centre(2048.0, 2048.0), None);
        for t in &map.tiles {
            assert_eq!(t.horizon.len(), t.terrain.vertices.len());
            if t.ring < HORIZON_FIRST_RING {
                assert!(t.horizon.iter().all(|h| *h == [0, 0]));
            }
        }
        assert!(
            map.tiles
                .iter()
                .any(|t| t.ring >= HORIZON_FIRST_RING && t.horizon.iter().any(|h| *h != [0, 0]))
        );
        assert_eq!(
            pack_horizon([1, 2, 3, 4, 5, 6, 7, 8]),
            [0x0403_0201, 0x0807_0605]
        );
    }

    #[test]
    fn ring_zero_follows_the_sampled_surface_and_keeps_the_plan_at_its_edge() {
        use crate::far_relief::tests::Stairs;
        let data = world();
        let centre = clipmap_centre(2048.0, 2048.0);
        let map = build_clipmap(&data, centre, Some(&Stairs));
        let g = &map.heights;
        assert_eq!(g.n, 2 * (RING_EXTENTS_M[0] / RING_STEPS_M[0]) as usize + 1);
        let world_m = (4096.0, 4096.0);
        // Inside: the box-filtered sampled surface.
        for (dx, dz) in [(0.0, 0.0), (8.0, -12.0), (-100.0, 200.0)] {
            let (x, z) = (centre.0 + dx, centre.1 + dz);
            let want = filtered_surface_m(&Stairs, x, z, RING_STEPS_M[0], MESH_TAPS, world_m);
            let got = g.sample(x, z).unwrap_or(f32::NAN);
            assert!((got - want).abs() < 1.0e-3, "{dx} {dz}: {got} {want}");
        }
        // The outer border is the plan (stitched), as without a sampler.
        let plain = build_clipmap(&data, centre, None).heights;
        for k in 0..g.n {
            for idx in [k, (g.n - 1) * g.n + k, k * g.n, k * g.n + g.n - 1] {
                assert!((g.height_m[idx] - plain.height_m[idx]).abs() < 1.0e-3);
            }
        }
        // Every ring 0 vertex lies on the exported grid.
        for t in map.tiles.iter().filter(|t| t.ring == 0) {
            for v in &t.terrain.vertices {
                let h = g.sample(v.pos[0], v.pos[2]).unwrap_or(f32::NAN);
                assert!((h - v.pos[1]).abs() < 1.0e-3, "{v:?} {h}");
            }
        }
        // Rings 1 and up are untouched.
        for (a, b) in map
            .tiles
            .iter()
            .zip(&build_clipmap(&data, centre, None).tiles)
        {
            if a.ring > 0 {
                assert_eq!(a.terrain.vertices.len(), b.terrain.vertices.len());
                assert!(
                    a.terrain
                        .vertices
                        .iter()
                        .zip(&b.terrain.vertices)
                        .all(|(p, q)| p.pos == q.pos)
                );
            }
        }
    }

    #[test]
    fn degenerate_data_gives_no_tiles() {
        let mut data = world();
        data.cells = (1, 1);
        assert!(build_clipmap(&data, (0.0, 0.0), None).tiles.is_empty());
    }
}
