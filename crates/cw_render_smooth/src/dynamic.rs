//! Dynamic boxes (animals, machines, falling debris) drawn by the smooth renderer.
//!
//! One instanced unit cube (24 vertices, 36 indices, crisp per-face normals) draws every
//! [`DynamicBox`] in a single call. Each instance is a compact 64-byte struct (camera-relative
//! centre, half extents, rotation quaternion, linear colour, roughness) resolved from the
//! [`MaterialTable`]. Boxes are frustum culled (bounding sphere) and drawn into the two nearest
//! shadow cascades by a second instanced pass, so they cast real shadows onto the terrain.

use crate::frustum::Frustum;
use crate::mesher::MaterialTable;
use cw_core::glam::{DVec3, Vec3};
use cw_render::{DynamicBox, MAX_DYNAMIC_BOXES};

const DYNAMIC_WGSL: &str = include_str!("../assets/shaders/smooth_dynamic.wgsl");
const DYNAMIC_SHADOW_WGSL: &str = include_str!("../assets/shaders/smooth_dynamic_shadow.wgsl");

/// Number of shadow cascades boxes cast into (the nearest ones; the third cascade covers
/// distances where a box is a few pixels).
pub(crate) const SHADOW_CASCADES: usize = 2;

/// One vertex of the unit cube: position in `[-1, 1]^3` and the face normal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CubeVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

/// The instance of one box (mirrors the instance attributes of `smooth_dynamic.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DynInstGpu {
    /// Camera-relative centre in metres and the roughness.
    pub centre_rough: [f32; 4],
    /// Half extents in metres (w unused).
    pub half: [f32; 4],
    /// Orientation quaternion (x, y, z, w).
    pub rot: [f32; 4],
    /// Linear albedo (w unused).
    pub color: [f32; 4],
}

/// The unit cube centred on the origin with half extent 1: 24 vertices (four per face, so the
/// normals stay crisp) and 36 counter-clockwise indices.
/// Folds the state of a box (position, size, orientation, id) into a running hash. Boxes are
/// visited in a fixed order, so a plain order-dependent mix is enough.
fn box_hash(mut h: u64, b: &DynamicBox) -> u64 {
    let words = [
        b.center_m.x.to_bits(),
        b.center_m.y.to_bits(),
        b.center_m.z.to_bits(),
        u64::from(b.half_extents_m.x.to_bits()) << 32 | u64::from(b.half_extents_m.y.to_bits()),
        u64::from(b.half_extents_m.z.to_bits()) << 32 | u64::from(b.id),
        u64::from(b.rotation.x.to_bits()) << 32 | u64::from(b.rotation.y.to_bits()),
        u64::from(b.rotation.z.to_bits()) << 32 | u64::from(b.rotation.w.to_bits()),
    ];
    for w in words {
        h = (h ^ w).wrapping_mul(0x0100_0000_01b3).rotate_left(23);
    }
    h
}

pub(crate) fn unit_cube() -> (Vec<CubeVertex>, Vec<u32>) {
    // (normal, u, v) with u x v = normal.
    let faces = [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::Y, Vec3::X),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, u, v) in faces {
        let base = vertices.len() as u32;
        for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            vertices.push(CubeVertex {
                pos: (n + u * su + v * sv).to_array(),
                normal: n.to_array(),
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

/// Stable per-box brightness variation in `[0.92, 1.08]` from its id.
fn variation(id: u32) -> f32 {
    let mut h = id.wrapping_mul(0x9E37_79B1);
    h = (h ^ (h >> 15)).wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    0.92 + 0.16 * ((h & 0xFFFF) as f32 / 65535.0)
}

/// Packs one box for the GPU, relative to the camera (the subtraction is done in `f64`).
pub(crate) fn pack_instance(b: &DynamicBox, cam: DVec3, table: &MaterialTable) -> DynInstGpu {
    let rel = (b.center_m - cam).as_vec3();
    let m = table.entry(b.material.index());
    let k = variation(b.id);
    let q = b.rotation.normalize();
    DynInstGpu {
        centre_rough: [rel.x, rel.y, rel.z, m.roughness],
        half: [
            b.half_extents_m.x,
            b.half_extents_m.y,
            b.half_extents_m.z,
            0.0,
        ],
        rot: [q.x, q.y, q.z, q.w],
        color: [m.color[0] * k, m.color[1] * k, m.color[2] * k, 0.0],
    }
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4];

fn layouts() -> [wgpu::VertexBufferLayout<'static>; 2] {
    [
        wgpu::VertexBufferLayout {
            array_stride: size_of::<CubeVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERTEX_ATTRS,
        },
        wgpu::VertexBufferLayout {
            array_stride: size_of::<DynInstGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &INSTANCE_ATTRS,
        },
    ]
}

/// The dynamic box renderer: the cube, pipelines and the per-frame instance buffer.
pub(crate) struct DynamicGpu {
    cube_vertex: wgpu::Buffer,
    cube_index: wgpu::Buffer,
    index_count: u32,
    instances: Option<wgpu::Buffer>,
    capacity: usize,
    boxes: Vec<DynamicBox>,
    /// Instances of the main pass, then of each shadow cascade, back to back.
    main_len: u32,
    shadow_ranges: [(u32, u32); SHADOW_CASCADES],
    /// Hash of the boxes (state, not camera-relative) each shadow cascade draws.
    shadow_signatures: [u64; SHADOW_CASCADES],
    main_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
}

impl DynamicGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        terrain_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
        cascade_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let (vertices, indices) = unit_cube();
        let make = |bytes: &[u8], usage| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smooth box cube"),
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
        let cube_vertex = make(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX);
        let cube_index = make(bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX);
        let main_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth dynamic"),
            source: wgpu::ShaderSource::Wgsl(main_wgsl(terrain_wgsl).into()),
        });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth dynamic shadow"),
            source: wgpu::ShaderSource::Wgsl(shadow_wgsl().into()),
        });
        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth dynamic main"),
            bind_group_layouts: &[Some(frame_bgl)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth dynamic shadow"),
            bind_group_layouts: &[Some(cascade_bgl)],
            immediate_size: 0,
        });
        let color_target = crate::renderer::opaque_targets(format);
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth dynamic"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &main_module,
                entry_point: Some("vs_dyn"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &layouts(),
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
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
                module: &main_module,
                entry_point: Some("fs_dyn"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth dynamic shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs_dyn_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &layouts(),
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
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        Self {
            cube_vertex,
            cube_index,
            index_count: indices.len() as u32,
            instances: None,
            capacity: 0,
            boxes: Vec::new(),
            main_len: 0,
            shadow_ranges: [(0, 0); SHADOW_CASCADES],
            shadow_signatures: [0; SHADOW_CASCADES],
            main_pipeline,
            shadow_pipeline,
        }
    }

    /// Replaces the boxes of the next frame (at most [`MAX_DYNAMIC_BOXES`] are kept).
    pub(crate) fn set_boxes(&mut self, boxes: &[DynamicBox]) {
        self.boxes.clear();
        self.boxes
            .extend_from_slice(&boxes[..boxes.len().min(MAX_DYNAMIC_BOXES)]);
    }

    /// Hash of the state of the boxes the shadow cascade `cascade` drew in the last prepared
    /// frame; it changes when a box in the cascade moves, appears or disappears.
    pub(crate) fn shadow_signature(&self, cascade: usize) -> u64 {
        self.shadow_signatures[cascade]
    }

    /// Number of boxes shadow cascade `cascade` draws in the last prepared frame.
    pub(crate) fn shadow_count(&self, cascade: usize) -> usize {
        self.shadow_ranges
            .get(cascade)
            .map_or(0, |&(start, end)| (end - start) as usize)
    }

    /// Boxes handed to the renderer.
    pub(crate) fn total(&self) -> usize {
        self.boxes.len()
    }

    /// Boxes drawn by the main pass of the last prepared frame.
    pub(crate) fn drawn(&self) -> usize {
        self.main_len as usize
    }

    /// GPU bytes of the instance buffer and the cube.
    pub(crate) fn bytes(&self) -> u64 {
        (self.capacity * size_of::<DynInstGpu>()) as u64 + 24 * size_of::<CubeVertex>() as u64 + 144
    }

    /// Culls the boxes against the camera and the shadow cascades and uploads the instances.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: DVec3,
        table: &MaterialTable,
        main: &Frustum,
        cascades: &[Frustum],
    ) {
        let mut all: Vec<DynInstGpu> = Vec::with_capacity(self.boxes.len());
        let mut lists: [Vec<DynInstGpu>; SHADOW_CASCADES] = Default::default();
        let mut main_list = Vec::new();
        let mut signatures = [0u64; SHADOW_CASCADES];
        for b in &self.boxes {
            let inst = pack_instance(b, cam, table);
            let c = Vec3::new(
                inst.centre_rough[0],
                inst.centre_rough[1],
                inst.centre_rough[2],
            );
            let r = Vec3::new(inst.half[0], inst.half[1], inst.half[2]).length();
            let (min, max) = (c - Vec3::splat(r), c + Vec3::splat(r));
            if main.intersects_aabb(min, max) {
                main_list.push(inst);
            }
            for ((f, list), sig) in cascades.iter().zip(lists.iter_mut()).zip(&mut signatures) {
                if f.intersects_aabb(min, max) {
                    list.push(inst);
                    *sig = box_hash(*sig, b);
                }
            }
        }
        self.shadow_signatures = signatures;
        self.main_len = main_list.len() as u32;
        all.extend_from_slice(&main_list);
        for (i, l) in lists.iter().enumerate() {
            self.shadow_ranges[i] = (all.len() as u32, (all.len() + l.len()) as u32);
            all.extend_from_slice(l);
        }
        if all.is_empty() {
            return;
        }
        if self.instances.is_none() || self.capacity < all.len() {
            self.capacity = all.len().next_power_of_two().max(256);
            self.instances = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smooth box instances"),
                size: (self.capacity * size_of::<DynInstGpu>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.instances {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&all));
        }
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, range: std::ops::Range<u32>) {
        let Some(instances) = &self.instances else {
            return;
        };
        if range.is_empty() {
            return;
        }
        pass.set_vertex_buffer(0, self.cube_vertex.slice(..));
        pass.set_vertex_buffer(1, instances.slice(..));
        pass.set_index_buffer(self.cube_index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, range);
    }

    /// One instanced draw of every visible box.
    pub(crate) fn draw_main(&self, pass: &mut wgpu::RenderPass<'_>, frame_bind: &wgpu::BindGroup) {
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        self.draw(pass, 0..self.main_len);
    }

    /// One instanced draw into shadow cascade `cascade` (nothing for the far cascades).
    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
    ) {
        let Some(&(start, end)) = self.shadow_ranges.get(cascade) else {
            return;
        };
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, cascade_bind, &[]);
        self.draw(pass, start..end);
    }
}

/// WGSL of the main pass: the terrain shader's lighting plus the box entry points.
pub(crate) fn main_wgsl(terrain: &str) -> String {
    format!("{terrain}\n{DYNAMIC_WGSL}")
}

/// WGSL of the shadow pass.
pub(crate) fn shadow_wgsl() -> &'static str {
    DYNAMIC_SHADOW_WGSL
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesher::MaterialEntry;
    use cw_core::glam::Quat;
    use cw_core::ids::MaterialId;

    #[test]
    fn the_cube_has_crisp_outward_faces() {
        let (v, i) = unit_cube();
        assert_eq!((v.len(), i.len()), (24, 36));
        for t in i.chunks_exact(3) {
            let p = |k: u32| Vec3::from(v[k as usize].pos);
            let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).normalize();
            for k in t {
                assert!(n.dot(Vec3::from(v[*k as usize].normal)) > 0.999);
            }
            // Counter-clockwise seen from outside: the face normal points away from the centre.
            assert!(n.dot(p(t[0])) > 0.9);
        }
    }

    #[test]
    fn instances_pack_to_64_bytes_from_the_material_table() {
        assert_eq!(size_of::<DynInstGpu>(), 64);
        let table = MaterialTable::new(vec![
            MaterialEntry {
                solid: false,
                color: [0.0; 3],
                roughness: 0.5,
                cover: false,
                liquid: false,
            },
            MaterialEntry {
                solid: true,
                color: [0.4, 0.2, 0.1],
                roughness: 0.7,
                cover: false,
                liquid: false,
            },
        ]);
        let b = DynamicBox::new(
            DVec3::new(1000.5, 20.0, -3.0),
            Vec3::new(0.5, 0.25, 1.0),
            Quat::from_rotation_y(0.5),
            MaterialId(1),
            42,
        );
        let g = pack_instance(&b, DVec3::new(1000.0, 18.0, -3.0), &table);
        assert_eq!(g.centre_rough, [0.5, 2.0, 0.0, 0.7]);
        assert_eq!(&g.half[..3], &[0.5, 0.25, 1.0]);
        let q = Quat::from_array([g.rot[0], g.rot[1], g.rot[2], g.rot[3]]);
        assert!((q.length() - 1.0).abs() < 1.0e-5);
        assert!(q.dot(Quat::from_rotation_y(0.5)).abs() > 0.9999);
        // The colour is the material's within the +-8 % per-box variation.
        for (c, m) in g.color.iter().zip([0.4f32, 0.2, 0.1]) {
            assert!(*c >= m * 0.92 - 1.0e-6 && *c <= m * 1.08 + 1.0e-6);
        }
        // Packing is deterministic.
        assert_eq!(g, pack_instance(&b, DVec3::new(1000.0, 18.0, -3.0), &table));
    }

    #[test]
    fn dynamic_shaders_validate() {
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("dynamic", main_wgsl(terrain)),
            ("dynamic shadow", shadow_wgsl().to_owned()),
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
