//! Rigid bodies drawn from what they are (Round-5 Stage 3, ADR 0009).
//!
//! The application hands [`BodyInstance`]s to [`crate::SmoothRenderer::set_bodies`]: a pose, the
//! pose of the previous frame (motion vectors) and an appearance.
//!
//! - [`BodyAppearance::Tree`]: a felled tree, or a log cut from it. The species' botanical mesh
//!   (level 0 or 1 by distance) is carried by the body: body-local metres are the tree's mesh
//!   space scaled by its height, turned by its yaw and moved to its base. Two model-space clip
//!   planes keep the span `keep_m` of the tree's height; each cut end gets a procedural
//!   end-grain cap (rings, heartwood, bark rim) sized from the species' trunk profile. Drawn
//!   into the G-buffer and the shadow cascades 0 and 1.
//! - [`BodyAppearance::Voxels`]: anything else. The body's voxels are meshed with Surface Nets
//!   (as the terrain is) in body-local metres, cached by their signature: the mesh is rebuilt
//!   only when the voxels change. Rebuilds take at most [`MESH_BUDGET_MS`] per frame (at least
//!   one); a body without a mesh yet is reported back so the caller can draw a box meanwhile.

use crate::MesherKind;
use crate::botanical::{BotanicalGpu, trunk_at};
use crate::frustum::Frustum;
use crate::mesher::{MaterialTable, mesh_chunk_lod_no_skirts};
use crate::trees::{Bucket, GpuMesh, LOD1_START_M, upload_mesh};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DVec3, IVec3, Quat, Vec3};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::collections::BTreeMap;
use std::sync::Arc;

const BODIES_WGSL: &str = include_str!("../assets/shaders/smooth_bodies.wgsl");
const BODIES_SHADOW_WGSL: &str = include_str!("../assets/shaders/smooth_bodies_shadow.wgsl");

/// Wall-clock budget for voxel-body mesh rebuilds per frame, in milliseconds (ADR 0009).
pub const MESH_BUDGET_MS: f64 = 2.0;
/// Frames a cached body mesh survives without being drawn.
const CACHE_FRAMES: u64 = 240;
/// Shadow cascades bodies cast into (the nearest two, like the dynamic boxes).
pub(crate) const SHADOW_CASCADES: usize = 2;
/// Segments of the end-grain disc.
const CAP_SEGMENTS: usize = 32;
/// Caps are drawn slightly wider than the trunk so the open tube is closed at any facet count.
const CAP_OVERSIZE: f32 = 1.06;
/// Share of the cap radius drawn as bark.
const CAP_BARK_SHARE: f32 = 0.09;
/// A clip plane this close (mesh space) to the tree's base or top is not a cut.
const CAP_EPS: f32 = 1.0e-3;

/// One voxel of a body, in body cells (the cell grid of the body's bounding box).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyCell {
    /// Cell in the body's grid.
    pub cell: [i32; 3],
    /// The voxel.
    pub voxel: Voxel,
}

/// A felled tree or a log of it, drawn with its species mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeBody {
    /// Index of the species in the plant registry.
    pub species_index: u16,
    /// The standing tree's seed (variation and colour).
    pub seed: u32,
    /// The standing tree's height in metres.
    pub height_m: f32,
    /// The standing tree's yaw in radians.
    pub yaw: f32,
    /// The tree's base (its ground anchor) in body-local metres.
    pub base_m: Vec3,
    /// The span of the tree's height that this body holds, metres above the base.
    pub keep_m: [f32; 2],
    /// Linear RGB of the bark.
    pub trunk_color: [f32; 3],
    /// Linear RGB of the foliage.
    pub foliage_color: [f32; 3],
    /// Linear RGB of the cut wood (the end grain).
    pub wood_color: [f32; 3],
}

/// What a body looks like.
#[derive(Clone, Debug, PartialEq)]
pub enum BodyAppearance {
    /// A felled tree or a log cut from it.
    Tree(TreeBody),
    /// The body's own voxels, meshed.
    Voxels {
        /// Fingerprint of the voxels: the mesh cache key.
        signature: u64,
        /// Origin of body-local metres in body cells.
        pivot_cells: Vec3,
        /// The voxels (only read when the signature has no mesh yet).
        cells: Arc<[BodyCell]>,
    },
}

/// One body to draw this frame.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyInstance {
    /// The body id (stable while the body exists).
    pub id: u32,
    /// World position of the body's pivot (origin of body-local metres).
    pub pos_m: DVec3,
    /// Orientation.
    pub rot: Quat,
    /// Position in the previous frame (for motion vectors).
    pub prev_pos_m: DVec3,
    /// Orientation in the previous frame.
    pub prev_rot: Quat,
    /// What it looks like.
    pub appearance: BodyAppearance,
}

/// What [`crate::SmoothRenderer::set_bodies`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BodyFrame {
    /// Bodies that cannot be drawn this frame (their voxel mesh is still waiting for the budget,
    /// or the species has no mesh), ascending by id: draw a stand-in.
    pub pending: Vec<u32>,
    /// Voxel meshes built this frame.
    pub meshes_built: usize,
    /// Time spent building them, milliseconds.
    pub mesh_ms: f64,
}

/// One vertex of a voxel-body mesh (mirrors `vs_vbody`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BodyVertex {
    /// Body-local position in metres.
    pub pos: [f32; 3],
    /// Unit normal.
    pub normal: [f32; 3],
    /// Linear albedo and roughness (material blend of the vertex).
    pub color_rough: [f32; 4],
    /// Baked ambient occlusion.
    pub ao: f32,
}

/// The mesh of a body's voxels in body-local metres.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BodyMesh {
    /// Vertices.
    pub vertices: Vec<BodyVertex>,
    /// Triangle list.
    pub indices: Vec<u32>,
    /// Radius around the pivot that holds every vertex, metres.
    pub radius_m: f32,
}

/// Margin in voxels between the body and the edge of the scratch world (more than the mesher's
/// halo, so the surface closes).
const SCRATCH_MARGIN: i32 = 4;

/// Meshes the voxels of a body with the terrain's mesher (full resolution, no skirts) and moves
/// the vertices to body-local metres (`(cell - pivot_cells) * voxel size`). Materials that the
/// table does not mesh as solid are left out.
pub fn mesh_body_voxels(
    cells: &[BodyCell],
    pivot_cells: Vec3,
    table: &MaterialTable,
    kind: MesherKind,
) -> BodyMesh {
    let Some(lo) = cells.iter().map(|c| IVec3::from(c.cell)).reduce(IVec3::min) else {
        return BodyMesh::default();
    };
    let hi = cells
        .iter()
        .map(|c| IVec3::from(c.cell))
        .fold(lo, IVec3::max);
    let n = CHUNK_SIZE;
    // The body's cell `lo` lands at `SCRATCH_MARGIN` in a scratch world of whole chunks.
    let offset = IVec3::splat(SCRATCH_MARGIN) - lo;
    let size = hi - lo + IVec3::splat(2 * SCRATCH_MARGIN + 1);
    let chunks = (size + IVec3::splat(n - 1)) / n;
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos(chunks * n),
    ));
    for c in cells {
        world.set(VoxelPos(IVec3::from(c.cell) + offset), c.voxel);
    }
    let shift = (offset.as_vec3() + pivot_cells) * VOXEL_SIZE_M;
    let mut out = BodyMesh::default();
    for cz in 0..chunks.z {
        for cy in 0..chunks.y {
            for cx in 0..chunks.x {
                let pos = ChunkPos::new(cx, cy, cz);
                let mesh = mesh_chunk_lod_no_skirts(&world, table, pos, kind, 0);
                if mesh.is_empty() {
                    continue;
                }
                let origin = IVec3::new(cx, cy, cz).as_vec3() * (n as f32 * VOXEL_SIZE_M);
                let base = out.vertices.len() as u32;
                for v in &mesh.vertices {
                    let p = origin + Vec3::from(v.pos) - shift;
                    out.radius_m = out.radius_m.max(p.length());
                    let (mut col, mut rough) = (Vec3::ZERO, 0.0);
                    for (id, w) in v.mat_ids.iter().zip(v.mat_weights) {
                        let e = table.entry(usize::from(*id));
                        let w = f32::from(w) / 255.0;
                        col += Vec3::from(e.color) * w;
                        rough += e.roughness * w;
                    }
                    out.vertices.push(BodyVertex {
                        pos: p.to_array(),
                        normal: v.normal,
                        color_rough: [col.x, col.y, col.z, rough],
                        ao: v.ao_f32(),
                    });
                }
                out.indices.extend(mesh.indices.iter().map(|i| i + base));
            }
        }
    }
    out
}

/// Where the cut ends of a tree body are, in body-local metres: `(centre, outward normal,
/// radius)` for the lower and the upper clip plane when they cut the tree.
pub fn tree_caps(tree: &TreeBody, trunk: &[[f32; 4]]) -> Vec<(Vec3, Vec3, f32)> {
    let h = tree.height_m.max(0.05);
    let (lo, hi) = (tree.keep_m[0] / h, tree.keep_m[1] / h);
    let rot = Quat::from_rotation_y(tree.yaw);
    let mut caps = Vec::new();
    for (y, outward, cut) in [(lo, -1.0, lo > CAP_EPS), (hi, 1.0, hi < 1.0 - CAP_EPS)] {
        if !cut {
            continue;
        }
        let Some((xz, r)) = trunk_at(trunk, y) else {
            continue;
        };
        if r <= 0.0 {
            continue;
        }
        let centre = tree.base_m + rot * (Vec3::new(xz[0], y, xz[1]) * h);
        caps.push((centre, Vec3::Y * outward, r * h * CAP_OVERSIZE));
    }
    caps
}

/// Pose of a voxel body (mirrors the instance of `vs_vbody`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct PoseInstGpu {
    pivot: [f32; 4],
    rot: [f32; 4],
    prev_pivot: [f32; 4],
    prev_rot: [f32; 4],
}

/// A felled tree (mirrors `BotBodyIn`'s instance).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct TreeBodyInstGpu {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    d: [f32; 4],
    e: [f32; 4],
    f: [f32; 4],
    g: [f32; 4],
    h: [f32; 2],
}

/// An end-grain cap (mirrors `vs_cap`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CapInstGpu {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    d: [f32; 4],
    e: [f32; 4],
}

struct CachedMesh {
    mesh: Option<GpuMesh>,
    radius_m: f32,
    last_frame: u64,
}

/// One draw of a tree body: species slot, seed, level of detail, instance.
#[derive(Clone, Copy)]
struct TreeDraw {
    slot: usize,
    seed: u32,
    lod: usize,
    instance: u32,
}

/// The pipelines, mesh cache and per-frame instances of the bodies.
pub(crate) struct BodiesGpu {
    bodies: Vec<BodyInstance>,
    cache: BTreeMap<u64, CachedMesh>,
    frame: u64,
    disc_vertex: wgpu::Buffer,
    disc_index: wgpu::Buffer,
    disc_index_count: u32,
    pose: Bucket,
    tree: Bucket,
    cap: Bucket,
    /// Main-pass draws: (signature, pose instance), tree draws, cap instances (a range).
    voxel_main: Vec<(u64, u32)>,
    voxel_shadow: [Vec<(u64, u32)>; SHADOW_CASCADES],
    tree_main: Vec<TreeDraw>,
    tree_shadow: [Vec<TreeDraw>; SHADOW_CASCADES],
    cap_main: Vec<u32>,
    cap_shadow: [Vec<u32>; SHADOW_CASCADES],
    shadow_signatures: [u64; SHADOW_CASCADES],
    vbody_main: wgpu::RenderPipeline,
    vbody_shadow: wgpu::RenderPipeline,
    cap_main_pipeline: wgpu::RenderPipeline,
    cap_shadow_pipeline: wgpu::RenderPipeline,
    tree_main_pipeline: wgpu::RenderPipeline,
    tree_shadow_pipeline: wgpu::RenderPipeline,
}

const VBODY_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32];
const POSE_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4];
const DISC_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
const CAP_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4
];
const TREE_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4,
    8 => Float32x4, 9 => Float32x4, 10 => Float32x4, 11 => Float32x2
];

fn instance_layout(
    stride: usize,
    attributes: &'static [wgpu::VertexAttribute],
) -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: stride as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes,
    }
}

fn vertex_layout(
    stride: usize,
    attributes: &'static [wgpu::VertexAttribute],
) -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: stride as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes,
    }
}

/// The unit disc as a triangle fan: the centre, then `CAP_SEGMENTS` rim vertices
/// (counter-clockwise about +z of the disc frame, the cap's outward normal).
fn unit_disc() -> (Vec<[f32; 2]>, Vec<u32>) {
    let mut v = vec![[0.0, 0.0]];
    let mut i = Vec::with_capacity(3 * CAP_SEGMENTS);
    for k in 0..CAP_SEGMENTS {
        let a = k as f32 / CAP_SEGMENTS as f32 * std::f32::consts::TAU;
        v.push([a.cos(), a.sin()]);
        let next = 1 + ((k + 1) % CAP_SEGMENTS) as u32;
        i.extend_from_slice(&[0, 1 + k as u32, next]);
    }
    (v, i)
}

/// Folds the drawn state of a body into a shadow-cascade signature.
fn body_hash(mut h: u64, b: &BodyInstance) -> u64 {
    let keep = match &b.appearance {
        BodyAppearance::Tree(t) => {
            u64::from(t.keep_m[0].to_bits()) << 32 | u64::from(t.keep_m[1].to_bits())
        }
        BodyAppearance::Voxels { signature, .. } => *signature,
    };
    let words = [
        b.pos_m.x.to_bits(),
        b.pos_m.y.to_bits(),
        b.pos_m.z.to_bits(),
        u64::from(b.rot.x.to_bits()) << 32 | u64::from(b.rot.y.to_bits()),
        u64::from(b.rot.z.to_bits()) << 32 | u64::from(b.rot.w.to_bits()),
        u64::from(b.id),
        keep,
    ];
    for w in words {
        h = (h ^ w).wrapping_mul(0x0100_0000_01b3).rotate_left(23);
    }
    h
}

impl BodiesGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        terrain_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
        cascade_bgl: &wgpu::BindGroupLayout,
        leaf_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let (disc, disc_idx) = unit_disc();
        let make = |bytes: &[u8], usage| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smooth body cap disc"),
                size: bytes.len() as u64,
                usage,
                mapped_at_creation: true,
            });
            buffer
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(bytes);
            buffer.unmap();
            buffer
        };
        let disc_vertex = make(bytemuck::cast_slice(&disc), wgpu::BufferUsages::VERTEX);
        let disc_index = make(bytemuck::cast_slice(&disc_idx), wgpu::BufferUsages::INDEX);
        let module = |label: &str, src: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let main_module = module("smooth bodies", main_wgsl(terrain_wgsl));
        let shadow_module = module("smooth bodies shadow", BODIES_SHADOW_WGSL.to_owned());
        let tree_main_module = module("smooth tree bodies", crate::trees::main_wgsl(terrain_wgsl));
        let tree_shadow_module = module("smooth tree bodies shadow", crate::trees::shadow_wgsl());
        let layout = |label: &str, bgls: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: bgls,
                immediate_size: 0,
            })
        };
        let main_layout = layout("smooth bodies main", &[Some(frame_bgl)]);
        let shadow_layout = layout("smooth bodies shadow", &[Some(cascade_bgl)]);
        let tree_main_layout = layout(
            "smooth tree bodies main",
            &[Some(frame_bgl), Some(leaf_bgl)],
        );
        let tree_shadow_layout = layout(
            "smooth tree bodies shadow",
            &[Some(cascade_bgl), Some(leaf_bgl)],
        );
        let color_target = crate::renderer::opaque_targets(format);
        let main_depth = wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let shadow_depth = wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        };
        let main_pipe = |label: &str,
                         pl: &wgpu::PipelineLayout,
                         m: &wgpu::ShaderModule,
                         vs: &str,
                         fs: &str,
                         buffers: &[wgpu::VertexBufferLayout<'_>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(pl),
                vertex: wgpu::VertexState {
                    module: m,
                    entry_point: Some(vs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(main_depth.clone()),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: m,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &color_target,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let shadow_pipe = |label: &str,
                           pl: &wgpu::PipelineLayout,
                           m: &wgpu::ShaderModule,
                           vs: &str,
                           fs: Option<&str>,
                           buffers: &[wgpu::VertexBufferLayout<'_>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(pl),
                vertex: wgpu::VertexState {
                    module: m,
                    entry_point: Some(vs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(shadow_depth.clone()),
                multisample: wgpu::MultisampleState::default(),
                fragment: fs.map(|fs| wgpu::FragmentState {
                    module: m,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let vbody_buffers = [
            vertex_layout(size_of::<BodyVertex>(), &VBODY_ATTRS),
            instance_layout(size_of::<PoseInstGpu>(), &POSE_ATTRS),
        ];
        let cap_buffers = [
            vertex_layout(size_of::<[f32; 2]>(), &DISC_ATTRS),
            instance_layout(size_of::<CapInstGpu>(), &CAP_ATTRS),
        ];
        let tree_buffers = [
            crate::botanical::bot_vertex_layout(),
            instance_layout(size_of::<TreeBodyInstGpu>(), &TREE_ATTRS),
        ];
        Self {
            bodies: Vec::new(),
            cache: BTreeMap::new(),
            frame: 0,
            disc_vertex,
            disc_index,
            disc_index_count: disc_idx.len() as u32,
            pose: Bucket::default(),
            tree: Bucket::default(),
            cap: Bucket::default(),
            voxel_main: Vec::new(),
            voxel_shadow: Default::default(),
            tree_main: Vec::new(),
            tree_shadow: Default::default(),
            cap_main: Vec::new(),
            cap_shadow: Default::default(),
            shadow_signatures: [0; SHADOW_CASCADES],
            vbody_main: main_pipe(
                "smooth voxel bodies",
                &main_layout,
                &main_module,
                "vs_vbody",
                "fs_vbody",
                &vbody_buffers,
            ),
            vbody_shadow: shadow_pipe(
                "smooth voxel bodies shadow",
                &shadow_layout,
                &shadow_module,
                "vs_vbody_shadow",
                None,
                &vbody_buffers,
            ),
            cap_main_pipeline: main_pipe(
                "smooth body caps",
                &main_layout,
                &main_module,
                "vs_cap",
                "fs_cap",
                &cap_buffers,
            ),
            cap_shadow_pipeline: shadow_pipe(
                "smooth body caps shadow",
                &shadow_layout,
                &shadow_module,
                "vs_cap_shadow",
                None,
                &cap_buffers,
            ),
            tree_main_pipeline: main_pipe(
                "smooth tree bodies",
                &tree_main_layout,
                &tree_main_module,
                "vs_bot_body",
                "fs_bot_body",
                &tree_buffers,
            ),
            tree_shadow_pipeline: shadow_pipe(
                "smooth tree bodies shadow",
                &tree_shadow_layout,
                &tree_shadow_module,
                "vs_bot_body_shadow",
                Some("fs_bot_body_shadow"),
                &tree_buffers,
            ),
        }
    }

    /// Replaces the bodies of the next frame and builds the missing voxel meshes within the
    /// budget (nearest to `cam` first). Returns the bodies that cannot be drawn yet.
    pub(crate) fn set_bodies(
        &mut self,
        device: &wgpu::Device,
        bodies: &[BodyInstance],
        table: &MaterialTable,
        kind: MesherKind,
        botanical: &BotanicalGpu,
        cam: DVec3,
    ) -> BodyFrame {
        self.frame += 1;
        self.bodies.clear();
        self.bodies.extend_from_slice(bodies);
        let mut missing: Vec<(f64, usize)> = Vec::new();
        let mut frame = BodyFrame::default();
        for (i, b) in self.bodies.iter().enumerate() {
            match &b.appearance {
                BodyAppearance::Voxels { signature, .. } => match self.cache.get_mut(signature) {
                    Some(c) => c.last_frame = self.frame,
                    None => missing.push(((b.pos_m - cam).length_squared(), i)),
                },
                BodyAppearance::Tree(t) => {
                    if botanical.slot(t.species_index).is_none() {
                        frame.pending.push(b.id);
                    }
                }
            }
        }
        missing.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let started = std::time::Instant::now();
        for (_, i) in missing {
            let b = &self.bodies[i];
            let BodyAppearance::Voxels {
                signature,
                pivot_cells,
                cells,
            } = &b.appearance
            else {
                continue;
            };
            if self.cache.contains_key(signature) {
                continue;
            }
            let elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
            if frame.meshes_built > 0 && elapsed_ms >= MESH_BUDGET_MS {
                frame.pending.push(b.id);
                continue;
            }
            let mesh = mesh_body_voxels(cells, *pivot_cells, table, kind);
            let gpu = (!mesh.indices.is_empty()).then(|| {
                upload_mesh(
                    device,
                    bytemuck::cast_slice(&mesh.vertices),
                    bytemuck::cast_slice(&mesh.indices),
                    mesh.indices.len() as u32,
                    (mesh.indices.len() / 3) as u64,
                    (mesh.vertices.len() * size_of::<BodyVertex>() + mesh.indices.len() * 4) as u64,
                )
            });
            self.cache.insert(
                *signature,
                CachedMesh {
                    mesh: gpu,
                    radius_m: mesh.radius_m,
                    last_frame: self.frame,
                },
            );
            frame.meshes_built += 1;
        }
        frame.mesh_ms = started.elapsed().as_secs_f64() * 1e3;
        let frame_now = self.frame;
        self.cache
            .retain(|_, c| frame_now.saturating_sub(c.last_frame) <= CACHE_FRAMES);
        frame.pending.sort_unstable();
        frame.pending.dedup();
        frame
    }

    /// Whether a voxel mesh with this signature is cached.
    pub(crate) fn has_mesh(&self, signature: u64) -> bool {
        self.cache.contains_key(&signature)
    }

    /// Culls the bodies and uploads this frame's instances.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: DVec3,
        main: &Frustum,
        cascades: &[Frustum],
        botanical: &BotanicalGpu,
    ) {
        let mut poses: Vec<PoseInstGpu> = Vec::new();
        let mut trees: Vec<TreeBodyInstGpu> = Vec::new();
        let mut caps: Vec<CapInstGpu> = Vec::new();
        self.voxel_main.clear();
        self.tree_main.clear();
        self.cap_main.clear();
        for c in 0..SHADOW_CASCADES {
            self.voxel_shadow[c].clear();
            self.tree_shadow[c].clear();
            self.cap_shadow[c].clear();
        }
        let mut signatures = [0u64; SHADOW_CASCADES];
        for b in &self.bodies {
            let rel = (b.pos_m - cam).as_vec3();
            let prev_rel = (b.prev_pos_m - cam).as_vec3();
            let rot = b.rot.normalize();
            let prev_rot = b.prev_rot.normalize();
            let q = |q: Quat| [q.x, q.y, q.z, q.w];
            match &b.appearance {
                BodyAppearance::Voxels { signature, .. } => {
                    let Some(cached) = self.cache.get(signature) else {
                        continue;
                    };
                    if cached.mesh.is_none() {
                        continue;
                    }
                    let r = Vec3::splat(cached.radius_m + 0.05);
                    let (min, max) = (rel - r, rel + r);
                    let instance = poses.len() as u32;
                    poses.push(PoseInstGpu {
                        pivot: [rel.x, rel.y, rel.z, 0.0],
                        rot: q(rot),
                        prev_pivot: [prev_rel.x, prev_rel.y, prev_rel.z, 0.0],
                        prev_rot: q(prev_rot),
                    });
                    if main.intersects_aabb(min, max) {
                        self.voxel_main.push((*signature, instance));
                    }
                    for (c, f) in cascades.iter().take(SHADOW_CASCADES).enumerate() {
                        if f.intersects_aabb(min, max) {
                            self.voxel_shadow[c].push((*signature, instance));
                            signatures[c] = body_hash(signatures[c], b);
                        }
                    }
                }
                BodyAppearance::Tree(t) => {
                    let Some(slot) = botanical.slot(t.species_index) else {
                        continue;
                    };
                    let h = t.height_m.max(0.05);
                    // Bound: the kept span plus the crown's reach around the base.
                    let reach = t.base_m.length() + h;
                    let r = Vec3::splat(reach);
                    let (min, max) = (rel - r, rel + r);
                    let lod = usize::from(rel.length() >= LOD1_START_M);
                    let instance = trees.len() as u32;
                    trees.push(TreeBodyInstGpu {
                        a: [rel.x, rel.y, rel.z, h],
                        b: q(rot),
                        c: [prev_rel.x, prev_rel.y, prev_rel.z, t.keep_m[0] / h],
                        d: q(prev_rot),
                        e: [t.base_m.x, t.base_m.y, t.base_m.z, t.yaw],
                        f: [
                            t.trunk_color[0],
                            t.trunk_color[1],
                            t.trunk_color[2],
                            t.keep_m[1] / h,
                        ],
                        g: [
                            t.foliage_color[0],
                            t.foliage_color[1],
                            t.foliage_color[2],
                            f32::from_bits(t.seed),
                        ],
                        h: botanical.season_codes(slot),
                    });
                    let draw = TreeDraw {
                        slot,
                        seed: t.seed,
                        lod,
                        instance,
                    };
                    let in_main = main.intersects_aabb(min, max);
                    if in_main {
                        self.tree_main.push(draw);
                    }
                    let mut in_cascade = [false; SHADOW_CASCADES];
                    for (c, f) in cascades.iter().take(SHADOW_CASCADES).enumerate() {
                        if f.intersects_aabb(min, max) {
                            in_cascade[c] = true;
                            self.tree_shadow[c].push(TreeDraw { lod: 1, ..draw });
                            signatures[c] = body_hash(signatures[c], b);
                        }
                    }
                    for (centre, normal, radius) in tree_caps(t, botanical.trunk(slot, t.seed)) {
                        let c_rel = rel + rot * centre;
                        let c_prev = prev_rel + prev_rot * centre;
                        let n = rot * normal;
                        let k = caps.len() as u32;
                        caps.push(CapInstGpu {
                            a: [c_rel.x, c_rel.y, c_rel.z, radius],
                            b: [n.x, n.y, n.z, f32::from_bits(t.seed ^ b.id.rotate_left(7))],
                            c: [c_prev.x, c_prev.y, c_prev.z, 0.0],
                            d: [t.wood_color[0], t.wood_color[1], t.wood_color[2], 0.8],
                            e: [
                                t.trunk_color[0],
                                t.trunk_color[1],
                                t.trunk_color[2],
                                CAP_BARK_SHARE,
                            ],
                        });
                        if in_main {
                            self.cap_main.push(k);
                        }
                        for (c, inside) in in_cascade.iter().enumerate() {
                            if *inside {
                                self.cap_shadow[c].push(k);
                            }
                        }
                    }
                }
            }
        }
        self.shadow_signatures = signatures;
        self.pose.upload_bytes(
            device,
            queue,
            bytemuck::cast_slice(&poses),
            poses.len(),
            size_of::<PoseInstGpu>(),
        );
        self.tree.upload_bytes(
            device,
            queue,
            bytemuck::cast_slice(&trees),
            trees.len(),
            size_of::<TreeBodyInstGpu>(),
        );
        self.cap.upload_bytes(
            device,
            queue,
            bytemuck::cast_slice(&caps),
            caps.len(),
            size_of::<CapInstGpu>(),
        );
    }

    /// Bodies handed to the renderer.
    pub(crate) fn total(&self) -> usize {
        self.bodies.len()
    }

    /// Bodies drawn by the main pass of the last prepared frame.
    pub(crate) fn drawn(&self) -> usize {
        self.voxel_main.len() + self.tree_main.len()
    }

    /// Voxel meshes cached.
    pub(crate) fn cached_meshes(&self) -> usize {
        self.cache.len()
    }

    /// Bodies shadow cascade `cascade` draws in the last prepared frame.
    pub(crate) fn shadow_count(&self, cascade: usize) -> usize {
        self.voxel_shadow.get(cascade).map_or(0, Vec::len)
            + self.tree_shadow.get(cascade).map_or(0, Vec::len)
    }

    /// Hash of the state of the bodies shadow cascade `cascade` drew in the last prepared frame.
    pub(crate) fn shadow_signature(&self, cascade: usize) -> u64 {
        self.shadow_signatures.get(cascade).copied().unwrap_or(0)
    }

    /// GPU bytes of the cached meshes and the instance buffers.
    pub(crate) fn bytes(&self) -> u64 {
        self.cache
            .values()
            .filter_map(|c| c.mesh.as_ref())
            .map(|m| m.bytes)
            .sum::<u64>()
            + self.pose.bytes()
            + self.tree.bytes()
            + self.cap.bytes()
    }

    fn draw_voxels(&self, pass: &mut wgpu::RenderPass<'_>, list: &[(u64, u32)]) {
        let Some(instances) = &self.pose.buffer else {
            return;
        };
        for &(sig, i) in list {
            if let Some(mesh) = self.cache.get(&sig).and_then(|c| c.mesh.as_ref()) {
                mesh.draw_with(pass, instances, i..i + 1);
            }
        }
    }

    fn draw_trees(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        list: &[TreeDraw],
        botanical: &BotanicalGpu,
    ) {
        let Some(instances) = &self.tree.buffer else {
            return;
        };
        for d in list {
            if let Some(mesh) = botanical.mesh(d.slot, d.seed, d.lod) {
                mesh.draw_with(pass, instances, d.instance..d.instance + 1);
            }
        }
    }

    fn draw_caps(&self, pass: &mut wgpu::RenderPass<'_>, list: &[u32]) {
        let Some(instances) = &self.cap.buffer else {
            return;
        };
        if list.is_empty() {
            return;
        }
        pass.set_vertex_buffer(0, self.disc_vertex.slice(..));
        pass.set_vertex_buffer(1, instances.slice(..));
        pass.set_index_buffer(self.disc_index.slice(..), wgpu::IndexFormat::Uint32);
        for &k in list {
            pass.draw_indexed(0..self.disc_index_count, 0, k..k + 1);
        }
    }

    /// Draws the visible bodies into the G-buffer.
    pub(crate) fn draw_main(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame_bind: &wgpu::BindGroup,
        botanical: &BotanicalGpu,
    ) {
        if !self.voxel_main.is_empty() {
            pass.set_pipeline(&self.vbody_main);
            pass.set_bind_group(0, frame_bind, &[]);
            self.draw_voxels(pass, &self.voxel_main);
        }
        if !self.cap_main.is_empty() {
            pass.set_pipeline(&self.cap_main_pipeline);
            pass.set_bind_group(0, frame_bind, &[]);
            self.draw_caps(pass, &self.cap_main);
        }
        if !self.tree_main.is_empty() {
            pass.set_pipeline(&self.tree_main_pipeline);
            pass.set_bind_group(0, frame_bind, &[]);
            pass.set_bind_group(1, botanical.leaf_group(), &[]);
            self.draw_trees(pass, &self.tree_main, botanical);
        }
    }

    /// Draws the bodies of shadow cascade `cascade` (nothing for the far cascade).
    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
        botanical: &BotanicalGpu,
    ) {
        if cascade >= SHADOW_CASCADES {
            return;
        }
        if !self.voxel_shadow[cascade].is_empty() {
            pass.set_pipeline(&self.vbody_shadow);
            pass.set_bind_group(0, cascade_bind, &[]);
            self.draw_voxels(pass, &self.voxel_shadow[cascade]);
        }
        if !self.cap_shadow[cascade].is_empty() {
            pass.set_pipeline(&self.cap_shadow_pipeline);
            pass.set_bind_group(0, cascade_bind, &[]);
            self.draw_caps(pass, &self.cap_shadow[cascade]);
        }
        if !self.tree_shadow[cascade].is_empty() {
            pass.set_pipeline(&self.tree_shadow_pipeline);
            pass.set_bind_group(0, cascade_bind, &[]);
            pass.set_bind_group(1, botanical.leaf_group(), &[]);
            self.draw_trees(pass, &self.tree_shadow[cascade], botanical);
        }
    }
}

/// WGSL of the main pass: the terrain shader's lighting plus the body entry points.
pub(crate) fn main_wgsl(terrain: &str) -> String {
    format!("{terrain}\n{BODIES_WGSL}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::ids::MaterialId;
    use cw_data::MaterialRegistry;

    fn table() -> (MaterialRegistry, MaterialTable) {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry(&reg);
        (reg, table)
    }

    fn solid(reg: &MaterialRegistry) -> MaterialId {
        reg.iter()
            .find(|(_, m)| m.phase == cw_data::Phase::Solid && m.tags.iter().any(|t| t == "wood"))
            .map(|(id, _)| id)
            .expect("a wood")
    }

    #[test]
    fn a_voxel_body_mesh_is_closed_around_its_pivot_in_body_metres() {
        let (reg, table) = table();
        let wood = Voxel::from_material(solid(&reg));
        // A 4 x 20 x 4 log, pivot at the centre of its box.
        let mut cells = Vec::new();
        for y in 0..20 {
            for z in 0..4 {
                for x in 0..4 {
                    cells.push(BodyCell {
                        cell: [x, y, z],
                        voxel: wood,
                    });
                }
            }
        }
        let pivot = Vec3::new(2.0, 10.0, 2.0);
        let mesh = mesh_body_voxels(&cells, pivot, &table, MesherKind::SurfaceNets);
        assert!(mesh.indices.len() > 100, "{} indices", mesh.indices.len());
        let (lo, hi) = mesh.vertices.iter().fold(
            (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
            |(lo, hi), v| (lo.min(Vec3::from(v.pos)), hi.max(Vec3::from(v.pos))),
        );
        // Centred on the pivot, about the size of the log (the surface sits near the faces).
        assert!((lo + hi).length() < 0.05, "centred: {lo:?} {hi:?}");
        assert!((hi.y - lo.y - 2.0).abs() < 0.2, "2 m long: {lo:?} {hi:?}");
        assert!(
            (hi.x - lo.x - 0.4).abs() < 0.2,
            "0.4 m thick: {lo:?} {hi:?}"
        );
        let far = mesh
            .vertices
            .iter()
            .map(|v| Vec3::from(v.pos).length())
            .fold(0.0, f32::max);
        assert!((mesh.radius_m - far).abs() < 1.0e-5);
        // Closed: every edge is shared by exactly two triangles.
        let mut edges: BTreeMap<(u32, u32), i32> = BTreeMap::new();
        for t in mesh.indices.chunks_exact(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(edges.values().all(|&n| n == 2), "watertight");
        // The colour is the wood's.
        let c = table.entry(wood.material().index()).color;
        assert!(
            mesh.vertices
                .iter()
                .all(|v| (v.color_rough[0] - c[0]).abs() < 1.0e-4)
        );
        // Deterministic.
        assert_eq!(
            mesh,
            mesh_body_voxels(&cells, pivot, &table, MesherKind::SurfaceNets)
        );
    }

    #[test]
    fn caps_sit_on_the_cut_ends_of_the_trunk() {
        let trunk = vec![
            [0.0, 0.0, 0.0, 0.02],
            [0.5, 0.01, 0.0, 0.012],
            [1.0, 0.02, 0.0, 0.002],
        ];
        let tree = TreeBody {
            species_index: 0,
            seed: 1,
            height_m: 10.0,
            yaw: 0.0,
            base_m: Vec3::new(0.0, -2.0, 0.0),
            keep_m: [2.5, 5.0],
            trunk_color: [0.2; 3],
            foliage_color: [0.1; 3],
            wood_color: [0.6; 3],
        };
        let caps = tree_caps(&tree, &trunk);
        assert_eq!(caps.len(), 2);
        let (c0, n0, r0) = caps[0];
        assert!((c0 - Vec3::new(0.05, 0.5, 0.0)).length() < 1.0e-4, "{c0:?}");
        assert_eq!(n0, Vec3::NEG_Y);
        assert!((r0 - 0.16 * CAP_OVERSIZE).abs() < 1.0e-4, "{r0}");
        let (c1, n1, _) = caps[1];
        assert!((c1.y - 3.0).abs() < 1.0e-4 && n1 == Vec3::Y);
        // The uncut tree has no caps; a stump only its top.
        assert!(
            tree_caps(
                &TreeBody {
                    keep_m: [0.0, 10.0],
                    ..tree
                },
                &trunk
            )
            .is_empty()
        );
        let stump = tree_caps(
            &TreeBody {
                keep_m: [0.0, 0.6],
                ..tree
            },
            &trunk,
        );
        assert_eq!(stump.len(), 1);
        assert_eq!(stump[0].1, Vec3::Y);
    }

    #[test]
    fn the_cap_disc_is_a_fan_facing_its_normal() {
        let (v, i) = unit_disc();
        assert_eq!(v.len(), CAP_SEGMENTS + 1);
        for t in i.chunks_exact(3) {
            let p = |k: u32| Vec3::new(v[k as usize][0], v[k as usize][1], 0.0);
            assert!((p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).z > 0.0);
        }
    }

    #[test]
    fn body_shaders_validate() {
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("bodies", main_wgsl(terrain)),
            ("bodies shadow", BODIES_SHADOW_WGSL.to_owned()),
        ] {
            let module =
                naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }
}
