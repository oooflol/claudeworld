//! GPU side of the scatter: one instanced draw per mesh slot in the main pass, opaque casters
//! (rock, deadwood) and alpha-tested leafy casters (woody shrubs) in the two nearest cascades.

use super::{
    BOULDER_VARIANTS, CULL_DISTANCE_M, Cast, MESH_BERRY, MESH_BERRY_FRUIT, MESH_COUNT,
    ScatterPoint, ScatterVertex, cast, scatter_meshes,
};
use crate::frustum::Frustum;
use crate::trees::{Bucket, GpuMesh, draw_instanced, upload_mesh};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::{DVec3, Mat4, Vec3};
use std::collections::BTreeMap;

const SCATTER_WGSL: &str = include_str!("../../assets/shaders/smooth_scatter.wgsl");
const SHADOW_WGSL: &str = include_str!("../../assets/shaders/smooth_scatter_shadow.wgsl");

/// Solid items cast shadows into the near cascades only within this distance, m.
const SHADOW_DISTANCE_M: f32 = 90.0;
/// Leafy items (alpha-tested cards, many triangles) cast shadows only within this distance, m.
const LEAFY_SHADOW_DISTANCE_M: f32 = 45.0;
/// Boulders switch to their coarse mesh beyond this distance, m.
const LOD1_START_M: f32 = 40.0;
/// Most instances drawn at once.
const MAX_INSTANCES: usize = 48_000;

// ---- GPU ----

/// Per-instance data: camera-relative position and scale, orientation, colour and roughness,
/// accent colour and card layer override (`-1`: the mesh's own), fade distance.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScatterInstGpu {
    pos_scale: [f32; 4],
    rot: [f32; 4],
    color_rough: [f32; 4],
    accent_style: [f32; 4],
    fade: [f32; 4],
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4
];

/// What the last prepared frame holds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ScatterStats {
    /// Instances drawn by the main pass.
    pub instances: usize,
    /// Triangles of those instances.
    pub triangles: u64,
    /// GPU bytes (meshes and instance buffers).
    pub bytes: u64,
}

/// WGSL of the main pass: the terrain and tree helpers plus the scatter entry points.
pub(crate) fn scatter_wgsl(trees_main: &str) -> String {
    format!("{trees_main}\n{SCATTER_WGSL}")
}

/// WGSL of the shadow pass.
pub(crate) fn shadow_wgsl() -> &'static str {
    SHADOW_WGSL
}

/// The scatter renderer.
pub(crate) struct ScatterGpu {
    meshes: Vec<GpuMesh>,
    tri_counts: [u64; MESH_COUNT],
    main: [Bucket; MESH_COUNT],
    shadow: [Bucket; MESH_COUNT],
    main_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    leafy_shadow_pipeline: wgpu::RenderPipeline,
    chunks: BTreeMap<ChunkPos, Vec<ScatterPoint>>,
    /// Proxies of the intact physical props (ADR 0009).
    physical: Vec<ScatterPoint>,
    dirty: bool,
    built_for: Option<(Mat4, DVec3)>,
    stats: ScatterStats,
}

impl ScatterGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        trees_main_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
        cascade_bgl: &wgpu::BindGroupLayout,
        leaf_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let layouts = [
            wgpu::VertexBufferLayout {
                array_stride: size_of::<ScatterVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            },
            wgpu::VertexBufferLayout {
                array_stride: size_of::<ScatterInstGpu>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            },
        ];
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth scatter"),
            source: wgpu::ShaderSource::Wgsl(scatter_wgsl(trees_main_wgsl).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth scatter"),
            bind_group_layouts: &[Some(frame_bgl), Some(leaf_bgl)],
            immediate_size: 0,
        });
        let color_target = crate::renderer::opaque_targets(format);
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth scatter"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_scatter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &layouts,
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_scatter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth scatter shadow"),
            source: wgpu::ShaderSource::Wgsl(shadow_wgsl().into()),
        });
        let shadow_pipeline = build_shadow_pipeline(
            device,
            &shadow_module,
            depth_format,
            &layouts,
            &[Some(cascade_bgl)],
            false,
        );
        let leafy_shadow_pipeline = build_shadow_pipeline(
            device,
            &shadow_module,
            depth_format,
            &layouts,
            &[Some(cascade_bgl), Some(leaf_bgl)],
            true,
        );
        let built = scatter_meshes();
        let tri_counts = std::array::from_fn(|i| built[i].triangle_count() as u64);
        let meshes = built
            .iter()
            .map(|m| {
                upload_mesh(
                    device,
                    bytemuck::cast_slice(&m.vertices),
                    bytemuck::cast_slice(&m.indices),
                    m.indices.len() as u32,
                    m.triangle_count() as u64,
                    (m.vertices.len() * size_of::<ScatterVertex>() + m.indices.len() * 4) as u64,
                )
            })
            .collect();
        Self {
            meshes,
            tri_counts,
            main: Default::default(),
            shadow: Default::default(),
            main_pipeline,
            shadow_pipeline,
            leafy_shadow_pipeline,
            chunks: BTreeMap::new(),
            physical: Vec::new(),
            dirty: false,
            built_for: None,
            stats: ScatterStats::default(),
        }
    }

    /// Sets the proxies of the intact physical props (ADR 0009), drawn like boulder items.
    pub(crate) fn set_physical(&mut self, points: Vec<ScatterPoint>) {
        if points != self.physical {
            self.physical = points;
            self.dirty = true;
        }
    }

    /// Sets the items of a chunk (empty removes it).
    pub(crate) fn set_chunk(&mut self, pos: ChunkPos, points: Vec<ScatterPoint>) {
        if points.is_empty() {
            self.dirty |= self.chunks.remove(&pos).is_some();
        } else {
            self.chunks.insert(pos, points);
            self.dirty = true;
        }
    }

    pub(crate) fn clear(&mut self) {
        if !self.chunks.is_empty() {
            self.chunks.clear();
            self.dirty = true;
        }
    }

    /// Gathers this frame's instances: distance culled, frustum culled per chunk (the shadow
    /// lists only by distance, so casters just outside the view still shadow it).
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: DVec3,
        view_proj: Mat4,
        frustum: &Frustum,
    ) {
        let unchanged = self
            .built_for
            .is_some_and(|(m, c)| m == view_proj && (c - cam).length_squared() < 1.0e-6);
        if !self.dirty && unchanged {
            return;
        }
        self.dirty = false;
        self.built_for = Some((view_proj, cam));
        let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        // An item may stand a little beyond its chunk (a log is 4 m long).
        let reach = 5.0f32;
        let mut main: [Vec<ScatterInstGpu>; MESH_COUNT] = Default::default();
        let mut shadow: [Vec<ScatterInstGpu>; MESH_COUNT] = Default::default();
        let mut total = 0usize;
        let groups = self
            .chunks
            .iter()
            .map(|(pos, points)| (Some(*pos), points.as_slice()))
            .chain(std::iter::once((None, self.physical.as_slice())));
        for (pos, points) in groups {
            // A chunk is culled as a whole; physical proxies one by one.
            let mut visible = true;
            if let Some(pos) = pos {
                let lo = pos.0.as_dvec3() * chunk_m - cam;
                let hi = lo + DVec3::splat(chunk_m);
                let nearest = DVec3::new(
                    0.0f64.clamp(lo.x, hi.x),
                    0.0f64.clamp(lo.y, hi.y),
                    0.0f64.clamp(lo.z, hi.z),
                )
                .length() as f32;
                if nearest > CULL_DISTANCE_M + reach {
                    continue;
                }
                let (min, max) = (
                    lo.as_vec3() - Vec3::splat(reach),
                    hi.as_vec3() + Vec3::splat(reach),
                );
                visible = frustum.intersects_aabb(min, max);
            }
            for p in points {
                let rel = (DVec3::new(
                    f64::from(p.pos_m[0]),
                    f64::from(p.pos_m[1]),
                    f64::from(p.pos_m[2]),
                ) - cam)
                    .as_vec3();
                let d = rel.length();
                if d > p.fade_m {
                    continue;
                }
                let visible = visible
                    && (pos.is_some() || {
                        let r = Vec3::splat(p.scale * 1.2 + 0.2);
                        frustum.intersects_aabb(rel - r, rel + r)
                    });
                let inst = ScatterInstGpu {
                    pos_scale: [rel.x, rel.y, rel.z, p.scale],
                    rot: p.rot,
                    color_rough: [p.color[0], p.color[1], p.color[2], p.roughness],
                    accent_style: [
                        p.accent[0],
                        p.accent[1],
                        p.accent[2],
                        p.style.map_or(-1.0, f32::from),
                    ],
                    fade: [p.fade_m, 0.0, 0.0, 0.0],
                };
                let kind = usize::from(p.mesh);
                let boulder = kind < BOULDER_VARIANTS;
                // Boulders have a coarse twin that main and shadow draws use farther out.
                if visible && total < MAX_INSTANCES {
                    let slot = if boulder && d >= LOD1_START_M {
                        kind + BOULDER_VARIANTS
                    } else {
                        kind
                    };
                    main[slot].push(inst);
                    total += 1;
                    // A fruiting bush draws its fruit with the same transform.
                    if kind == MESH_BERRY && p.fruit {
                        main[MESH_BERRY_FRUIT].push(inst);
                    }
                }
                let shadow_slot = if boulder {
                    kind + BOULDER_VARIANTS
                } else {
                    kind
                };
                let shadow_reach = match cast(shadow_slot) {
                    Cast::None => 0.0,
                    Cast::Opaque => SHADOW_DISTANCE_M,
                    Cast::Leafy => LEAFY_SHADOW_DISTANCE_M,
                };
                if d <= shadow_reach {
                    shadow[shadow_slot].push(inst);
                }
            }
        }
        let mut stats = ScatterStats::default();
        for k in 0..MESH_COUNT {
            self.main[k].upload_bytes(
                device,
                queue,
                bytemuck::cast_slice(&main[k]),
                main[k].len(),
                size_of::<ScatterInstGpu>(),
            );
            self.shadow[k].upload_bytes(
                device,
                queue,
                bytemuck::cast_slice(&shadow[k]),
                shadow[k].len(),
                size_of::<ScatterInstGpu>(),
            );
            stats.instances += main[k].len();
            stats.triangles += main[k].len() as u64 * self.tri_counts[k];
        }
        stats.bytes = self.meshes.iter().map(|m| m.bytes).sum::<u64>()
            + self
                .main
                .iter()
                .chain(&self.shadow)
                .map(Bucket::bytes)
                .sum::<u64>();
        self.stats = stats;
    }

    pub(crate) fn stats(&self) -> ScatterStats {
        self.stats
    }

    /// Draws the items into the main pass (`leaf_group`: the bark and leaf textures).
    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame_bind: &wgpu::BindGroup,
        leaf_group: &wgpu::BindGroup,
    ) {
        if self.stats.instances == 0 {
            return;
        }
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        pass.set_bind_group(1, leaf_group, &[]);
        for (k, bucket) in self.main.iter().enumerate() {
            draw_instanced(pass, &self.meshes[k], bucket, 0..bucket.len);
        }
    }

    /// Draws the casters into one of the two nearest shadow cascades (`leaf_group`: the leaf
    /// textures for the alpha-tested shrubs).
    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
        leaf_group: &wgpu::BindGroup,
    ) {
        if cascade > 1 {
            return;
        }
        for (pipeline, kind) in [
            (&self.shadow_pipeline, Cast::Opaque),
            (&self.leafy_shadow_pipeline, Cast::Leafy),
        ] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, cascade_bind, &[]);
            if kind == Cast::Leafy {
                pass.set_bind_group(1, leaf_group, &[]);
            }
            for (k, bucket) in self.shadow.iter().enumerate() {
                if bucket.len > 0 && cast(k) == kind {
                    draw_instanced(pass, &self.meshes[k], bucket, 0..bucket.len);
                }
            }
        }
    }
}

/// A depth-only pipeline of the scatter casters; `leafy` alpha-tests the leaf cards.
fn build_shadow_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    depth_format: wgpu::TextureFormat,
    layouts: &[wgpu::VertexBufferLayout<'_>],
    groups: &[Option<&wgpu::BindGroupLayout>],
    leafy: bool,
) -> wgpu::RenderPipeline {
    let label = if leafy {
        "smooth scatter leafy shadow"
    } else {
        "smooth scatter shadow"
    };
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: groups,
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(if leafy {
                "vs_scatter_shadow_leafy"
            } else {
                "vs_scatter_shadow"
            }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: layouts,
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: leafy.then_some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_scatter_shadow_leafy"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scatter_shaders_validate() {
        let terrain = include_str!("../../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("scatter", scatter_wgsl(&crate::trees::main_wgsl(terrain))),
            ("scatter shadow", shadow_wgsl().to_string()),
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

    #[test]
    fn instance_layout_matches_the_struct() {
        let last = INSTANCE_ATTRS[INSTANCE_ATTRS.len() - 1];
        assert_eq!(last.offset as usize + 16, size_of::<ScatterInstGpu>());
        assert_eq!(size_of::<ScatterInstGpu>(), 80);
    }

    #[test]
    fn the_shader_accent_threshold_matches_the_atlas() {
        let line = format!(
            "const SC_ACCENT_BR_MIN: f32 = {};",
            crate::foliage_tex::ACCENT_BR_MIN
        );
        assert!(SCATTER_WGSL.contains(&line), "{line}");
    }
}
