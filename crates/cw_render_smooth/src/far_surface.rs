//! Per-ring 2D surface textures of the far clipmap, baked on the CPU whenever the clipmap is
//! rebuilt and sampled per pixel by `fs_far` (see `smooth_terrain.wgsl`).
//!
//! The 4 to 32 m triangles of the clipmap cannot carry a crisp normal or a clean material
//! boundary, so every ring gets two [`SURFACE_SIZE`] squared textures covering the area of the
//! ring (rings 0 to 2: the ring extent around the clipmap centre; the last ring: the whole world):
//!
//! * `normal` (RGBA8): world-space normal x and z (`0.5 + 0.5 n`, y is rebuilt), forest canopy
//!   density and the share of the second material (filtered, so material borders are smooth). The normal comes from the bicubic
//!   plan height plus deterministic, slope-weighted erosion detail; in ring 0 from the generator's
//!   own surface where a [`SurfaceSampler`] is given (cliff terraces, see [`crate::far_relief`]),
//!   without the invented erosion detail.
//! * `material` (RGBA8 uint): the two strongest surface materials of the plan cells around the
//!   texel and the weight of the second (0..255), with the lookup position warped by noise so
//!   material borders are organic instead of following the plan grid.
//!
//! Two textures of 256 x 256 x 4 rings, 4 bytes a texel: 2 MiB per set. The GPU holds two sets
//! ([`SURFACE_SETS`]): a rebuild is uploaded into the one not drawn and the frame uniform switches
//! to it in the frame the new clipmap tiles are swapped in.

use crate::far_mesh::{RING_EXTENTS_M, RING_STEPS_M};
use crate::far_relief::{SurfaceSampler, TEXEL_TAPS, filtered_surface_m, relief_weight};
use cw_render::FarTerrainData;
use rayon::prelude::*;

/// Edge of every ring texture in texels.
pub const SURFACE_SIZE: usize = 256;
/// Number of rings (one texture layer each).
pub const SURFACE_RINGS: usize = RING_STEPS_M.len();
/// Surface sets on the GPU (double buffered: `SURFACE_SETS * SURFACE_RINGS` layers).
pub const SURFACE_SETS: usize = 2;
/// Canopy height (m) at which the baked canopy density starts and where it saturates.
const CANOPY_DENSITY_M: (f32, f32) = (1.5, 12.0);
/// Relative strength of the erosion gradient added to the plan gradient (before the slope weight).
const EROSION_GRADIENT: f32 = 0.10;
/// Wavelengths of the two erosion octaves: at least this many metres, and at least this many texels.
const EROSION_MIN_WAVELENGTH_M: f32 = 40.0;
const EROSION_WAVELENGTH_TEXELS: f32 = 5.0;
/// Largest warp of the material lookup, as a fraction of the plan cell.
const MATERIAL_WARP_CELLS: f32 = 0.45;

/// The baked textures of one ring.
#[derive(Clone, Debug)]
pub struct RingSurface {
    /// World position `(x, z)` of the lower corner of the texture, metres.
    pub origin_m: (f32, f32),
    /// Edge of the (square) texture area in metres.
    pub size_m: f32,
    /// Row-major `[nx, nz, canopy, material share]` bytes (see the module documentation).
    pub normal: Vec<[u8; 4]>,
    /// Row-major `[material a, material b, weight of b, 0]` bytes.
    pub material: Vec<[u8; 4]>,
}

/// The baked surface of all rings (empty vectors for degenerate data).
#[derive(Clone, Debug, Default)]
pub struct FarSurface {
    /// One entry per ring, finest first (empty when nothing was baked).
    pub rings: Vec<RingSurface>,
}

/// World window `(origin, size)` in metres of ring `ring`'s texture for a clipmap centred at
/// `centre_m` in a world of `world_m`.
pub fn ring_window(ring: usize, centre_m: (f32, f32), world_m: (f32, f32)) -> ((f32, f32), f32) {
    match RING_EXTENTS_M.get(ring) {
        Some(&e) => ((centre_m.0 - e, centre_m.1 - e), 2.0 * e),
        None => ((0.0, 0.0), world_m.0.max(world_m.1)),
    }
}

/// Catmull-Rom weights of the four taps around a sample at fraction `t`.
fn cubic_weights(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        0.5 * (-t3 + 2.0 * t2 - t),
        0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
        0.5 * (-3.0 * t3 + 4.0 * t2 + t),
        0.5 * (t3 - t2),
    ]
}

/// Bicubic (Catmull-Rom) plan height at world `(x, z)`, clamped at the map border.
fn bicubic_height(data: &FarTerrainData, x: f32, z: f32) -> f32 {
    let (w, h) = data.cells;
    let u = x / data.cell_m - 0.5;
    let v = z / data.cell_m - 0.5;
    let (i0, j0) = (u.floor(), v.floor());
    let (wu, wv) = (cubic_weights(u - i0), cubic_weights(v - j0));
    let at = |i: i64, j: i64| {
        let (i, j) = (
            i.clamp(0, w as i64 - 1) as usize,
            j.clamp(0, h as i64 - 1) as usize,
        );
        data.height_m[j * w + i]
    };
    let mut sum = 0.0;
    for (dj, wj) in wv.iter().enumerate() {
        let mut row = 0.0;
        for (di, wi) in wu.iter().enumerate() {
            row += wi * at(i0 as i64 + di as i64 - 1, j0 as i64 + dj as i64 - 1);
        }
        sum += wj * row;
    }
    sum
}

/// Hash of a lattice point to `[0, 1)`.
fn lattice(i: i32, j: i32, salt: u32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x9e37_79b1) ^ (j as u32).wrapping_mul(0x85eb_ca77) ^ salt;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Smooth value noise in `[-1, 1]` with lattice spacing `wavelength_m`.
fn value_noise(x: f32, z: f32, wavelength_m: f32, salt: u32) -> f32 {
    let (u, v) = (x / wavelength_m, z / wavelength_m);
    let (iu, iv) = (u.floor(), v.floor());
    let (fu, fv) = (u - iu, v - iv);
    let (su, sv) = (fu * fu * (3.0 - 2.0 * fu), fv * fv * (3.0 - 2.0 * fv));
    let (i, j) = (iu as i32, iv as i32);
    let top = lattice(i, j, salt) * (1.0 - su) + lattice(i + 1, j, salt) * su;
    let bottom = lattice(i, j + 1, salt) * (1.0 - su) + lattice(i + 1, j + 1, salt) * su;
    2.0 * (top * (1.0 - sv) + bottom * sv) - 1.0
}

/// Erosion height detail (metres) at `(x, z)`: two octaves whose amplitude scales with their
/// wavelength so the added gradient is about `EROSION_GRADIENT` whatever the texel size.
fn erosion_height(x: f32, z: f32, texel_m: f32) -> f32 {
    let wa = EROSION_MIN_WAVELENGTH_M.max(EROSION_WAVELENGTH_TEXELS * texel_m);
    let wb = 0.45 * wa;
    EROSION_GRADIENT * (wa * value_noise(x, z, wa, 11) + 0.6 * wb * value_noise(x, z, wb, 23))
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Samples a per-cell map bilinearly (cell centres at half cells, clamped at the border).
fn bilinear_cells(data: &FarTerrainData, map: &[f32], x: f32, z: f32) -> f32 {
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

/// The two strongest materials of the per-cell `map` around `(x, z)` in ascending id order and
/// the weight (0..255) of the second (higher) one. Cells within `radius` cells vote with a tent
/// weight, so material borders (and thin strata that alternate from cell to cell) blend smoothly
/// at the scale of the texel instead of flickering between two ids.
fn top_two_materials(data: &FarTerrainData, map: &[u16], x: f32, z: f32, radius: i64) -> [u8; 4] {
    let (w, h) = data.cells;
    let (ci, cj) = ((x / data.cell_m) as i64, (z / data.cell_m) as i64);
    // Distinct ids and their summed weights (a sorted small list: deterministic order).
    let mut votes: Vec<(u8, f32)> = Vec::with_capacity(8);
    for dj in -radius..=radius {
        for di in -radius..=radius {
            let (i, j) = (
                (ci + di).clamp(0, w as i64 - 1) as usize,
                (cj + dj).clamp(0, h as i64 - 1) as usize,
            );
            let id = u8::try_from(map[j * w + i]).unwrap_or(0);
            let wt = ((radius + 1 - di.abs()) * (radius + 1 - dj.abs())) as f32;
            match votes.binary_search_by_key(&id, |v| v.0) {
                Ok(k) => votes[k].1 += wt,
                Err(k) => votes.insert(k, (id, wt)),
            }
        }
    }
    let mut order: Vec<usize> = (0..votes.len()).collect();
    order.sort_by(|&a, &b| votes[b].1.total_cmp(&votes[a].1).then(a.cmp(&b)));
    let first = order[0];
    let Some(&second) = order.get(1) else {
        return [votes[first].0, votes[first].0, 0, 0];
    };
    // Ascending ids, the weight is the share of the higher one: a material always keeps its slot,
    // so the shader's per-slot hill-scale bias cannot flip between texels.
    let (lo, hi) = if votes[first].0 < votes[second].0 {
        (first, second)
    } else {
        (second, first)
    };
    let share = votes[hi].1 / (votes[hi].1 + votes[lo].1);
    [votes[lo].0, votes[hi].0, quantize(share), 0]
}

/// Where a ring follows the generator surface: the sampler, the clipmap centre and the world size.
#[derive(Clone, Copy)]
struct Relief<'a> {
    sampler: &'a dyn SurfaceSampler,
    centre_m: (f32, f32),
    world_m: (f32, f32),
}

/// Bakes one ring's textures from the per-cell `materials` (`relief` for the ring that carries
/// the generator surface).
fn bake_ring(
    data: &FarTerrainData,
    origin_m: (f32, f32),
    size_m: f32,
    materials: &[u16],
    relief: Option<Relief<'_>>,
) -> RingSurface {
    let n = SURFACE_SIZE;
    let texel = size_m / n as f32;
    let stride = n + 2;
    let pos = |i: i64, j: i64| {
        (
            origin_m.0 + (i as f32 + 0.5) * texel,
            origin_m.1 + (j as f32 + 0.5) * texel,
        )
    };
    // Heights and erosion detail on the texel grid plus a one texel border for the gradients.
    // Where the generator surface replaces the plan, its erosion detail fades out with it.
    let mut height = vec![0.0f32; stride * stride];
    let mut erosion = vec![0.0f32; stride * stride];
    height
        .par_chunks_mut(stride)
        .zip(erosion.par_chunks_mut(stride))
        .enumerate()
        .for_each(|(row, (h_row, e_row))| {
            for col in 0..stride {
                let (x, z) = pos(col as i64 - 1, row as i64 - 1);
                let plan = bicubic_height(data, x, z);
                let wt = relief.map_or(0.0, |r| relief_weight(r.centre_m, x, z));
                h_row[col] = match relief {
                    Some(r) if wt > 0.0 => {
                        plan + wt
                            * (filtered_surface_m(r.sampler, x, z, texel, TEXEL_TAPS, r.world_m)
                                - plan)
                    }
                    _ => plan,
                };
                e_row[col] = (1.0 - wt) * erosion_height(x, z, texel);
            }
        });
    let mut normal = vec![[0u8; 4]; n * n];
    let mut material = vec![[0u8; 4]; n * n];
    let canopy = &data.canopy_height_m;
    // Votes span about one texel on each side (at least two cells).
    let vote_radius = ((texel / data.cell_m).ceil() as i64).max(2);
    let has_canopy = canopy.len() == data.cells.0 * data.cells.1;

    normal
        .par_chunks_mut(n)
        .zip(material.par_chunks_mut(n))
        .enumerate()
        .for_each(|(j, (n_row, m_row))| {
            for i in 0..n {
                let c = (j + 1) * stride + i + 1;
                let inv = 1.0 / (2.0 * texel);
                let (gx, gz) = (
                    (height[c + 1] - height[c - 1]) * inv,
                    (height[c + stride] - height[c - stride]) * inv,
                );
                let (ex, ez) = (
                    (erosion[c + 1] - erosion[c - 1]) * inv,
                    (erosion[c + stride] - erosion[c - stride]) * inv,
                );
                // Steep ground gullies more, gentle ground keeps a quiet base of micro relief.
                let slope = gx.hypot(gz);
                let gain = 0.5 + 1.5 * smoothstep(0.1, 0.6, slope);
                let nrm = unit_normal_xz(-(gx + gain * ex), -(gz + gain * ez));
                let (x, z) = pos(i as i64, j as i64);
                let density = if has_canopy {
                    smoothstep(
                        CANOPY_DENSITY_M.0,
                        CANOPY_DENSITY_M.1,
                        bilinear_cells(data, canopy, x, z),
                    )
                } else {
                    0.0
                };
                n_row[i] = [
                    quantize(0.5 + 0.5 * nrm.0),
                    quantize(0.5 + 0.5 * nrm.1),
                    quantize(density),
                    0,
                ];
                let warp = MATERIAL_WARP_CELLS * data.cell_m;
                let (wx, wz) = (
                    warp * value_noise(x, z, 3.0 * data.cell_m, 51),
                    warp * value_noise(x, z, 3.0 * data.cell_m, 67),
                );
                m_row[i] = top_two_materials(data, materials, x + wx, z + wz, vote_radius);
                n_row[i][3] = m_row[i][2];
            }
        });
    RingSurface {
        origin_m,
        size_m,
        normal,
        material,
    }
}

/// Unit normal `(x, z)` components of the surface with height gradient `(-nx, -nz)` per unit
/// (y is `sqrt(1 - x^2 - z^2)`).
fn unit_normal_xz(nx: f32, nz: f32) -> (f32, f32) {
    let len = (nx * nx + 1.0 + nz * nz).sqrt();
    (nx / len, nz / len)
}

fn quantize(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Bakes the surface textures of all rings for a clipmap centred at `centre_m` (ring 0 following
/// `surface` where given). Returns no rings when the data is degenerate. Rows are baked in
/// parallel.
pub fn bake_far_surface(
    data: &FarTerrainData,
    centre_m: (f32, f32),
    surface: Option<&dyn SurfaceSampler>,
) -> FarSurface {
    let (w, h) = data.cells;
    if w < 2 || h < 2 || data.height_m.len() != w * h || data.surface_material.len() != w * h {
        return FarSurface::default();
    }
    let world_m = (w as f32 * data.cell_m, h as f32 * data.cell_m);
    FarSurface {
        rings: (0..SURFACE_RINGS)
            .map(|r| {
                let (origin, size) = ring_window(r, centre_m, world_m);
                let relief = surface.filter(|_| r == 0).map(|sampler| Relief {
                    sampler,
                    centre_m,
                    world_m,
                });
                // Ring 0, next to the voxel terrain, shows the ground the voxels show rather than
                // the tree canopies (the instanced trees stand on it there).
                let materials = if r == 0 && data.ground_material.len() == w * h {
                    &data.ground_material
                } else {
                    &data.surface_material
                };
                bake_ring(data, origin, size, materials, relief)
            })
            .collect(),
    }
}

/// The GPU side of [`FarSurface`]: two texture arrays (one layer per ring and set) and the ring
/// windows of both sets.
pub struct FarSurfaceGpu {
    normal: wgpu::Texture,
    material: wgpu::Texture,
    /// Array view of the normal / canopy / erosion texture (`Rgba8Unorm`).
    pub normal_view: wgpu::TextureView,
    /// Array view of the material texture (`Rgba8Uint`).
    pub material_view: wgpu::TextureView,
    /// Uniform: per set and ring `(origin x, origin z, 1 / size, texel size)`; all zero until
    /// baked.
    pub rings: wgpu::Buffer,
}

impl FarSurfaceGpu {
    fn array_texture(
        device: &wgpu::Device,
        label: &str,
        format: wgpu::TextureFormat,
    ) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: SURFACE_SIZE as u32,
                height: SURFACE_SIZE as u32,
                depth_or_array_layers: (SURFACE_SETS * SURFACE_RINGS) as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    /// Creates the (still empty) textures and the ring window uniform.
    pub fn new(device: &wgpu::Device) -> Self {
        let normal = Self::array_texture(
            device,
            "smooth far surface normals",
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let material = Self::array_texture(
            device,
            "smooth far surface materials",
            wgpu::TextureFormat::Rgba8Uint,
        );
        let array = |t: &wgpu::Texture| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        Self {
            normal_view: array(&normal),
            material_view: array(&material),
            normal,
            material,
            rings: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smooth far surface rings"),
                size: (SURFACE_SETS * SURFACE_RINGS * 16) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    /// Uploads a freshly baked surface into set `set` (does nothing for an empty one). Returns the
    /// bytes written.
    pub fn upload(&self, queue: &wgpu::Queue, surface: &FarSurface, set: usize) -> u64 {
        let set = set % SURFACE_SETS;
        let mut bytes_written = 0u64;
        let mut windows = [[0.0f32; 4]; SURFACE_RINGS];
        for (r, ring) in surface.rings.iter().enumerate().take(SURFACE_RINGS) {
            for (texture, bytes) in [
                (
                    &self.normal,
                    bytemuck::cast_slice::<[u8; 4], u8>(&ring.normal),
                ),
                (
                    &self.material,
                    bytemuck::cast_slice::<[u8; 4], u8>(&ring.material),
                ),
            ] {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: (set * SURFACE_RINGS + r) as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * SURFACE_SIZE as u32),
                        rows_per_image: Some(SURFACE_SIZE as u32),
                    },
                    wgpu::Extent3d {
                        width: SURFACE_SIZE as u32,
                        height: SURFACE_SIZE as u32,
                        depth_or_array_layers: 1,
                    },
                );
                bytes_written += bytes.len() as u64;
            }
            windows[r] = [
                ring.origin_m.0,
                ring.origin_m.1,
                1.0 / ring.size_m,
                ring.size_m / SURFACE_SIZE as f32,
            ];
        }
        if !surface.rings.is_empty() {
            let offset = (set * SURFACE_RINGS * 16) as u64;
            queue.write_buffer(&self.rings, offset, bytemuck::cast_slice(&windows));
        }
        bytes_written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4096 m world of 4 m cells: a tilted plane with a ridge, two materials, a forest patch.
    fn world() -> FarTerrainData {
        let (w, h) = (1024usize, 1024usize);
        FarTerrainData {
            cells: (w, h),
            cell_m: 4.0,
            height_m: (0..w * h)
                .map(|k| 40.0 + 0.1 * (k % w) as f32 + 12.0 * ((k / w) as f32 * 0.02).sin())
                .collect(),
            water_level_m: Vec::new(),
            surface_material: (0..w * h)
                .map(|k| if k % w < 512 { 3 } else { 7 })
                .collect(),
            ground_material: Vec::new(),
            water_material: 1,
            canopy_height_m: (0..w * h)
                .map(|k| {
                    if (k % w) < 100 && (k / w) < 100 {
                        14.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        }
    }

    #[test]
    fn rings_cover_their_windows_and_the_last_one_the_world() {
        let data = world();
        let s = bake_far_surface(&data, (2048.0, 2048.0), None);
        assert_eq!(s.rings.len(), SURFACE_RINGS);
        for (r, ring) in s.rings.iter().enumerate() {
            assert_eq!(ring.normal.len(), SURFACE_SIZE * SURFACE_SIZE);
            assert_eq!(ring.material.len(), SURFACE_SIZE * SURFACE_SIZE);
            if r < 3 {
                assert_eq!(ring.size_m, 2.0 * RING_EXTENTS_M[r]);
                assert_eq!(
                    ring.origin_m,
                    (2048.0 - RING_EXTENTS_M[r], 2048.0 - RING_EXTENTS_M[r])
                );
            } else {
                assert_eq!((ring.origin_m, ring.size_m), ((0.0, 0.0), 4096.0));
            }
        }
    }

    #[test]
    fn normals_are_unit_lean_downhill_and_vary_below_the_mesh_scale() {
        let data = world();
        let s = bake_far_surface(&data, (2048.0, 2048.0), None);
        let ring = &s.rings[0];
        let (mut sum_x, mut distinct) = (0.0f32, std::collections::BTreeSet::new());
        for t in &ring.normal {
            let (nx, nz) = (f32::from(t[0]) / 127.5 - 1.0, f32::from(t[1]) / 127.5 - 1.0);
            assert!(nx * nx + nz * nz < 1.0 + 1.0e-2, "{nx} {nz}");
            sum_x += nx;
            distinct.insert((t[0], t[1]));
        }
        // The plane rises towards +x, so the mean normal leans towards -x.
        assert!(sum_x < 0.0, "{sum_x}");
        // The erosion detail breaks the smooth plan gradient into many different normals.
        assert!(distinct.len() > 400, "{}", distinct.len());
    }

    #[test]
    fn materials_split_at_the_border_and_canopy_follows_the_forest() {
        let data = world();
        let s = bake_far_surface(&data, (2048.0, 2048.0), None);
        let ring = &s.rings[3];
        let texel = ring.size_m / SURFACE_SIZE as f32;
        let at = |x: f32, z: f32| {
            let (i, j) = ((x / texel) as usize, (z / texel) as usize);
            (
                ring.material[j * SURFACE_SIZE + i],
                ring.normal[j * SURFACE_SIZE + i],
            )
        };
        // Deep in either half only that material remains.
        let (m, _) = at(1000.0, 2000.0);
        assert_eq!((m[0], m[1], m[2]), (3, 3, 0));
        let (m, _) = at(3000.0, 2000.0);
        assert_eq!((m[0], m[1], m[2]), (7, 7, 0));
        // Across the border (x = 2048) both appear.
        let (m, _) = at(2040.0, 2000.0);
        assert!([m[0], m[1]].contains(&3) || [m[0], m[1]].contains(&7));
        // Canopy: dense in the forest corner, zero elsewhere.
        assert!(at(100.0, 100.0).1[2] > 200);
        assert_eq!(at(3000.0, 3000.0).1[2], 0);
    }

    #[test]
    fn baking_is_deterministic_and_degenerate_data_bakes_nothing() {
        let data = world();
        let a = bake_far_surface(&data, (1024.0, 1024.0), None);
        let b = bake_far_surface(&data, (1024.0, 1024.0), None);
        for (x, y) in a.rings.iter().zip(&b.rings) {
            assert_eq!(x.normal, y.normal);
            assert_eq!(x.material, y.material);
        }
        let mut bad = world();
        bad.cells = (1, 1);
        assert!(bake_far_surface(&bad, (0.0, 0.0), None).rings.is_empty());
    }
}
