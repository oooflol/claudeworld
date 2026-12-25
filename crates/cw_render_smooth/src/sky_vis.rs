//! Baked sky visibility of terrain vertices: how much of the open sky (and the sunlit world
//! beyond a cave mouth) a vertex sees, so caves and deep overhangs get dark ambient light while
//! open ground keeps all of it.
//!
//! Probe points on a lattice of [`NODE`] voxels (0.4 m) at absolute world positions cast
//! [`RAY_COUNT`] short rays through the voxels of the chunk's 3 x 3 x 3 neighbourhood: straight
//! up, two rings at 60 and 30 degrees and one just above the horizon (for the undersides of
//! ledges), weighted by their elevation (the sky is brighter overhead). A ray is open if it
//! leaves the neighbourhood or reaches its full length with no solid voxel in the column above
//! its end (a ray that is still under rock after its 2.7 m, along a tunnel, sees no sky).
//! Uniform bricks are classified once, so rays cross air and solid rock without reading voxels.
//!
//! A vertex interpolates the probe points around a point 1.5 voxels out along its normal,
//! skipping points inside solid voxels; the points are evaluated lazily, so only those next to
//! the surface cost rays (a tenth of the work of one probe per vertex). Where every surrounding
//! point is solid (a thin crevice) the vertex casts its own rays, weighted by its normal.
//!
//! Positions are split into an integer voxel derived from the vertex's cell and an in-voxel
//! offset, so both chunks sharing a seam vertex bake the same value. Everything runs on the
//! mesh workers.

use crate::mesher::{MaterialTable, Sampler};
use cw_core::consts::{BRICK_SIZE, CHUNK_SIZE};
use cw_core::coords::ChunkPos;
use cw_core::glam::{IVec3, Vec3};
use cw_voxel::{Brick, ChunkSlot, VoxelRead};
use std::sync::OnceLock;

/// Voxels per chunk edge.
const N: i32 = CHUNK_SIZE;
/// Bricks per axis of the 3 x 3 x 3 chunk neighbourhood.
const NB: i32 = 3 * N / BRICK_SIZE;
/// Sample distances along each ray in voxels (spacing grows with distance; 2.7 m in all, so the
/// rays of the probe points a seam vertex reads stay inside the neighbourhoods of both chunks).
const STEPS: [f32; 14] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 23.5, 27.0,
];
/// Spacing of the probe lattice in voxels.
const NODE: i32 = 4;
/// Lowest probe lattice index per axis (chunk-local) and lattice points per axis: covers the
/// vertices of the halo cells at every level of detail.
const NODE_MIN: i32 = -4;
const NODE_N: i32 = 18;
/// Cached probe value: not evaluated yet, and inside a solid voxel.
const UNSET: f32 = -2.0;
const INSIDE: f32 = -1.0;
/// Number of rays per vertex.
pub(crate) const RAY_COUNT: usize = 23;
/// Weighted open share at and above which a vertex counts as fully open (hillsides and cliff
/// feet see a little less than the whole hemisphere and keep all of the ambient light).
const OPEN_SHARE: f32 = 0.6;

/// What the rays know of a brick of the neighbourhood.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Air,
    Solid,
    /// Read voxel by voxel (mixed brick, or a chunk that is not loaded yet).
    Mixed,
}

/// Ray directions and their sky weights.
fn rays() -> &'static [(Vec3, f32); RAY_COUNT] {
    static RAYS: OnceLock<[(Vec3, f32); RAY_COUNT]> = OnceLock::new();
    RAYS.get_or_init(|| {
        let mut out = [(Vec3::Y, 1.0); RAY_COUNT];
        let mut k = 1;
        for (count, elev_deg, offset_deg) in [(6, 60.0f32, 0.0f32), (8, 30.0, 22.5), (8, 5.0, 0.0)]
        {
            for i in 0..count {
                let az = (offset_deg + i as f32 * 360.0 / count as f32).to_radians();
                let el = elev_deg.to_radians();
                let d = Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin());
                out[k] = (d, 0.35 + 0.65 * el.sin());
                k += 1;
            }
        }
        out
    })
}

/// Sky visibility probe of one chunk: the voxel sampler, the class of every brick around it and
/// the lazily evaluated probe lattice.
pub(crate) struct SkyProbe<'a> {
    sampler: Sampler<'a>,
    table: &'a MaterialTable,
    bricks: Vec<Class>,
    nodes: Vec<f32>,
}

impl<'a> SkyProbe<'a> {
    /// Classifies the bricks around the chunk at `pos`.
    pub(crate) fn new<W: VoxelRead + ?Sized>(
        world: &'a W,
        table: &'a MaterialTable,
        pos: ChunkPos,
    ) -> Self {
        let sampler = Sampler::new(world, pos);
        let solid = |v: cw_voxel::Voxel| table.entry(v.material().index()).solid;
        let class_of = |v| if solid(v) { Class::Solid } else { Class::Air };
        let per = N / BRICK_SIZE;
        let mut bricks = vec![Class::Mixed; (NB * NB * NB) as usize];
        for (si, slot) in sampler.slots().iter().enumerate() {
            let s = si as i32;
            let c = IVec3::new(s % 3, (s / 3) % 3, s / 9);
            for b in 0..per * per * per {
                let lb = IVec3::new(b % per, (b / per) % per, b / (per * per));
                let class = match slot {
                    Some(ChunkSlot::Uniform(v)) => class_of(*v),
                    Some(ChunkSlot::Mixed(chunk)) => match chunk.brick(lb.as_uvec3()) {
                        Brick::Uniform(v) => class_of(*v),
                        _ => Class::Mixed,
                    },
                    // Outside the world is air; a chunk not loaded yet reads like the sampler.
                    None if !sampler.in_world(c - IVec3::ONE) => Class::Air,
                    None => Class::Mixed,
                };
                let g = c * per + lb;
                bricks[(g.x + NB * (g.y + NB * g.z)) as usize] = class;
            }
        }
        Self {
            sampler,
            table,
            bricks,
            nodes: vec![UNSET; (NODE_N * NODE_N * NODE_N) as usize],
        }
    }

    /// Whether the voxel at chunk-local `l` blocks the sky (`None` outside the neighbourhood).
    #[inline]
    fn solid(&self, l: IVec3) -> Option<bool> {
        let g = l + IVec3::splat(N);
        if g.min_element() < 0 || g.max_element() >= 3 * N {
            return None;
        }
        let b = g / BRICK_SIZE;
        Some(match self.bricks[(b.x + NB * (b.y + NB * b.z)) as usize] {
            Class::Air => false,
            Class::Solid => true,
            Class::Mixed => self
                .sampler
                .voxel(l)
                .is_some_and(|v| self.table.entry(v.material().index()).solid),
        })
    }

    /// Whether any solid voxel stands above chunk-local `l` within the neighbourhood.
    fn covered(&self, l: IVec3) -> bool {
        let mut y = l.y + 1;
        while y < 2 * N {
            let p = IVec3::new(l.x, y, l.z);
            let g = p + IVec3::splat(N);
            let b = g / BRICK_SIZE;
            match self.bricks[(b.x + NB * (b.y + NB * b.z)) as usize] {
                Class::Air => {
                    // Skip to the next brick.
                    y = (b.y + 1) * BRICK_SIZE - N;
                    continue;
                }
                Class::Solid => return true,
                Class::Mixed => {
                    if self.solid(p) == Some(true) {
                        return true;
                    }
                }
            }
            y += 1;
        }
        false
    }

    /// Sky visibility in `[0, 1]` of a vertex whose sample point lies at voxel `base` plus the
    /// in-voxel offset `frac` (each component in `[0, 1)`), with outward normal `n` (see
    /// [`ray_origin`]): the probe lattice interpolated around it.
    pub(crate) fn sky_vis(&mut self, base: IVec3, frac: Vec3, n: Vec3) -> f32 {
        let cell = IVec3::new(
            base.x.div_euclid(NODE),
            base.y.div_euclid(NODE),
            base.z.div_euclid(NODE),
        );
        let r = IVec3::new(
            base.x.rem_euclid(NODE),
            base.y.rem_euclid(NODE),
            base.z.rem_euclid(NODE),
        );
        let t = (r.as_vec3() + frac) / NODE as f32;
        let (mut sum, mut weight) = (0.0f32, 0.0f32);
        for c in 0..8 {
            let o = IVec3::new(c & 1, (c >> 1) & 1, c >> 2);
            let w = (if o.x == 0 { 1.0 - t.x } else { t.x })
                * (if o.y == 0 { 1.0 - t.y } else { t.y })
                * (if o.z == 0 { 1.0 - t.z } else { t.z });
            if w <= 0.0 {
                continue;
            }
            let v = self.node(cell + o);
            if v >= 0.0 {
                sum += w * v;
                weight += w;
            }
        }
        if weight > 1.0e-3 {
            sum / weight
        } else {
            self.direct(base, frac, n)
        }
    }

    /// The probe value of lattice point `k` (chunk-local lattice index), or [`INSIDE`].
    fn node(&mut self, k: IVec3) -> f32 {
        let i = k - IVec3::splat(NODE_MIN);
        if i.min_element() < 0 || i.max_element() >= NODE_N {
            return INSIDE;
        }
        let idx = (i.x + NODE_N * (i.y + NODE_N * i.z)) as usize;
        if self.nodes[idx] == UNSET {
            let at = k * NODE;
            self.nodes[idx] = if self.solid(at) != Some(false) {
                INSIDE
            } else {
                self.cast(at, Vec3::splat(0.5), |_| 1.0)
            };
        }
        self.nodes[idx]
    }

    /// Own rays of a vertex, weighted by how well they face its normal `n`.
    fn direct(&self, base: IVec3, frac: Vec3, n: Vec3) -> f32 {
        self.cast(base, frac, |d| (d.dot(n) + 0.5).max(0.0))
    }

    /// Weighted open share of the rays from `base + frac`, rescaled by [`OPEN_SHARE`].
    fn cast(&self, base: IVec3, frac: Vec3, facing: impl Fn(Vec3) -> f32) -> f32 {
        let (mut open, mut total) = (0.0f32, 0.0f32);
        for &(d, sky_w) in rays() {
            let w = sky_w * facing(d);
            if w <= 0.0 {
                continue;
            }
            total += w;
            if self.ray_open(base, frac, d) {
                open += w;
            }
        }
        if total <= 0.0 {
            return 1.0;
        }
        (open / total / OPEN_SHARE).min(1.0)
    }

    fn ray_open(&self, base: IVec3, frac: Vec3, d: Vec3) -> bool {
        let mut last = base;
        for t in STEPS {
            let q = frac + d * t;
            let l = base + IVec3::new(q.x.floor() as i32, q.y.floor() as i32, q.z.floor() as i32);
            match self.solid(l) {
                None => return true,
                Some(true) => return false,
                Some(false) => last = l,
            }
        }
        !self.covered(last)
    }
}

/// Integer voxel base and in-voxel offset of the sample point of a vertex in cell `c`
/// (chunk-local cell coordinates) at in-cell position `p` with normal `n`, for cells of `stride`
/// voxels. The point sits `1 + stride / 2` voxels out along the normal, in the air.
pub(crate) fn ray_origin(c: IVec3, p: Vec3, n: Vec3, stride: i32) -> (IVec3, Vec3) {
    let s = stride as f32;
    let o = (p + Vec3::splat(0.5)) * s + n * (1.0 + 0.5 * s);
    let fl = o.floor();
    (
        c * stride + IVec3::new(fl.x as i32, fl.y as i32, fl.z as i32),
        o - fl,
    )
}

#[cfg(test)]
mod tests {
    use crate::MesherKind;
    use crate::mesher::{ChunkMesh, MaterialEntry, MaterialTable, mesh_chunk_lod};
    use cw_core::coords::{ChunkPos, VoxelPos};
    use cw_core::ids::MaterialId;
    use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

    fn table() -> MaterialTable {
        let entry = |solid| MaterialEntry {
            solid,
            color: [0.4; 3],
            roughness: 0.8,
            cover: false,
            liquid: false,
        };
        MaterialTable::new(vec![entry(false), entry(true)])
    }

    /// A 5 x 4 x 5 chunk world, all loaded, rock below `ground` voxels.
    fn world(ground: i32) -> VoxelWorld {
        let mut w = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 128, 160),
        ));
        for z in 0..5 {
            for y in 0..4 {
                for x in 0..5 {
                    w.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        set(&mut w, [0, 0, 0], [160, ground, 160], 1);
        w
    }

    fn set(w: &mut VoxelWorld, lo: [i32; 3], hi: [i32; 3], m: u16) {
        w.fill_box(
            VoxelPos::new(lo[0], lo[1], lo[2]),
            VoxelPos::new(hi[0], hi[1], hi[2]),
            Voxel::from_material(MaterialId(m)),
        );
    }

    fn mesh(w: &VoxelWorld, pos: ChunkPos) -> ChunkMesh {
        mesh_chunk_lod(w, &table(), pos, MesherKind::SurfaceNets, 0)
    }

    /// World-space voxel position of a vertex of the chunk at `pos`.
    fn at(pos: ChunkPos, v: &crate::mesher::Vertex) -> [f32; 3] {
        let o = pos.0 * 32;
        [0, 1, 2].map(|k| o[k] as f32 + v.pos[k] * 10.0)
    }

    #[test]
    fn open_ground_sees_the_sky() {
        let w = world(40);
        let pos = ChunkPos::new(2, 1, 2);
        let m = mesh(&w, pos);
        assert!(m.vertices.len() > 500);
        let min = m
            .vertices
            .iter()
            .map(|v| v.sky_vis_f32())
            .fold(1.0, f32::min);
        assert!(min > 0.9, "darkest open-ground vertex {min}");
    }

    #[test]
    fn an_enclosed_chamber_is_dark() {
        // 11 m of rock with a 3.2 x 2.4 x 3.2 m chamber 4.6 m below the surface.
        let mut w = world(110);
        set(&mut w, [64, 40, 64], [96, 64, 96], 0);
        let pos = ChunkPos::new(2, 1, 2);
        let m = mesh(&w, pos);
        assert!(m.vertices.len() > 500);
        let max = m
            .vertices
            .iter()
            .map(|v| v.sky_vis_f32())
            .fold(0.0, f32::max);
        assert!(max < 0.15, "brightest chamber vertex {max}");
        // The same voxels bake the same values.
        assert_eq!(m, mesh(&w, pos));
    }

    #[test]
    fn daylight_spills_into_a_cave_mouth() {
        // A cliff face at z = 64 (rock for z >= 64, 11 m high, open ground 4 m high in front)
        // with a 2.4 m wide, 2.2 m high tunnel running 6 m into it.
        let mut w = world(40);
        set(&mut w, [0, 40, 64], [160, 110, 160], 1);
        set(&mut w, [68, 40, 64], [92, 62, 124], 0);
        // Floor vertices of the tunnel (the chunk column x 64..96), by depth into the cliff.
        let (mut mouth, mut deep) = (Vec::new(), Vec::new());
        for cz in [2, 3] {
            let pos = ChunkPos::new(2, 1, cz);
            for v in &mesh(&w, pos).vertices {
                let p = at(pos, v);
                let floor = v.normal[1] > 0.9 && (p[1] - 40.0).abs() < 1.0;
                if floor && (72.0..88.0).contains(&p[0]) {
                    if (64.0..68.0).contains(&p[2]) {
                        mouth.push(v.sky_vis_f32());
                    } else if (94.0..120.0).contains(&p[2]) {
                        deep.push(v.sky_vis_f32());
                    }
                }
            }
        }
        assert!(!mouth.is_empty() && !deep.is_empty());
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let (m, d) = (mean(&mouth), mean(&deep));
        assert!(m > 0.3, "mouth floor {m}");
        assert!(d < 0.15, "deep floor {d}");
    }

    /// Prints the share of the meshing time spent on the sky bake (`--ignored --nocapture`).
    #[test]
    #[ignore = "measurement"]
    fn report_sky_vis_cost() {
        let mut w = world(40);
        for x in 0..160 {
            for z in 0..160 {
                let h = 40 + (6.0 * (x as f32 / 9.0).sin() + 3.0 * (z as f32 / 7.0).cos()) as i32;
                set(&mut w, [x, 40, z], [x + 1, h.max(40), z + 1], 1);
            }
        }
        set(&mut w, [0, 40, 100], [160, 75, 160], 1);
        set(&mut w, [68, 40, 90], [92, 62, 140], 0);
        let t = table();
        for pos in [ChunkPos::new(2, 1, 1), ChunkPos::new(2, 1, 3)] {
            let reps = 20;
            let t0 = std::time::Instant::now();
            let mut verts = 0;
            for _ in 0..reps {
                verts = mesh_chunk_lod(&w, &t, pos, MesherKind::SurfaceNets, 0)
                    .vertices
                    .len();
            }
            let mesh_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            let m = mesh_chunk_lod(&w, &t, pos, MesherKind::SurfaceNets, 0);
            let t1 = std::time::Instant::now();
            let mut acc = 0.0;
            for _ in 0..reps {
                let mut probe = super::SkyProbe::new(&w, &t, pos);
                for v in &m.vertices {
                    let n = cw_core::glam::Vec3::from(v.normal);
                    let p = cw_core::glam::Vec3::from(v.pos) * 10.0;
                    let (b, f) = super::ray_origin(cw_core::glam::IVec3::ZERO, p - 0.5, n, 1);
                    acc += probe.sky_vis(b, f, n);
                }
            }
            let sky_ms = t1.elapsed().as_secs_f64() * 1e3 / reps as f64;
            println!(
                "{pos:?}: {verts} vertices, mesh {mesh_ms:.2} ms (incl. sky), sky {sky_ms:.2} ms ({:.0} ns/vertex) [{acc:.0}]",
                sky_ms * 1e6 / verts as f64
            );
        }
    }
}
