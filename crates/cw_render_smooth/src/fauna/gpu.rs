//! GPU side of the fauna: species meshes, per-frame bone palettes and the instanced draws.
//!
//! Every species gets up to four meshes (near and far detail, with and without antlers) in one
//! shared vertex and index buffer. Each frame the animals inside the view or one of the two
//! nearest shadow cascades are posed on the CPU ([`super::pose`]) and their bone palettes
//! (current and previous frame, camera relative, 3 x 4 floats per bone) are written to a
//! storage buffer; the instance buffer then holds one 16-byte record per draw (palette slot,
//! roughness, brightness, seed), sorted by mesh so each species mesh is one instanced draw in
//! the main pass and in each shadow cascade.

use super::mesh::{Detail, FaunaVertex, build_mesh};
use super::{BONES, FaunaInstance, PoseInput, Rig, pose, stride_m};
use crate::frustum::Frustum;
use cw_core::glam::{Affine3A, DVec3, Quat, Vec3};
use cw_data::QuadrupedAnatomy;
use std::collections::BTreeMap;

const FAUNA_WGSL: &str = include_str!("../../assets/shaders/smooth_fauna.wgsl");
const FAUNA_SHADOW_WGSL: &str = include_str!("../../assets/shaders/smooth_fauna_shadow.wgsl");

/// Shadow cascades the animals cast into (the nearest two).
pub(crate) const SHADOW_CASCADES: usize = 2;
/// Most animals posed and drawn per frame (nearest first).
pub const MAX_FAUNA: usize = 256;
/// 3 x 4 rows per bone, current and previous frame per animal.
const VEC4_PER_SLOT: usize = BONES * 2 * 3;
/// An animal uses its near mesh while closer than this many of its bounding radii.
const NEAR_RADII: f32 = 60.0;
/// An adult with antlers when its scale is at least this.
const ANTLER_MIN_SCALE: f32 = 0.85;

/// One draw record (mirrors the instance attributes of `smooth_fauna.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct FaunaInstGpu {
    slot: u32,
    rough: f32,
    tint: f32,
    seed: f32,
}

/// Where a mesh lives in the shared buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MeshRange {
    base_vertex: i32,
    first_index: u32,
    index_count: u32,
}

/// A species: its rig and meshes, indexed by `variant(antlers, far)`.
struct SpeciesGpu {
    rig: Rig,
    meshes: [MeshRange; 4],
    /// Bounding sphere of an adult (centre height and radius, with room for the gait), m.
    centre_y_m: f32,
    radius_m: f32,
}

fn variant(antlers: bool, far: bool) -> usize {
    usize::from(antlers) * 2 + usize::from(far)
}

/// Animation state of one animal between frames.
#[derive(Clone, Debug)]
struct AnimalState {
    cycle: f32,
    time_s: f32,
    head_down: f32,
    speed_m_s: f32,
    /// World position and bone transforms (heading applied, not yet camera relative) of the
    /// last frame it was posed.
    prev: Option<(DVec3, [Affine3A; BONES])>,
    /// Frame it was last posed (its `prev` is valid for the next frame only).
    last_frame: u64,
    /// Frame it was last handed to the renderer.
    seen_frame: u64,
}

/// SplitMix64 of an id: per-animal seeds and the antler subset.
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn unit(h: u64, shift: u32) -> f32 {
    ((h >> shift) & 0xFFFF) as f32 / 65535.0
}

/// Whether animal `id` of `rig` at `scale` carries antlers: adults of a species with antlers,
/// half of them (the bucks), chosen by id.
fn has_antlers(rig: &Rig, id: u64, scale: f32) -> bool {
    rig.antler_len_m > 0.0 && scale >= ANTLER_MIN_SCALE && mix64(id) & 1 == 0
}

/// Slope `(dh/dx, dh/dz)` in world axes turned into the animal's frame (left, ahead).
fn local_slope(slope: [f32; 2], yaw_rad: f32) -> [f32; 2] {
    let (s, c) = yaw_rad.sin_cos();
    // The animal's left (+x) is (cos yaw, 0, -sin yaw) in the world, ahead (+z) (sin, 0, cos).
    [slope[0] * c - slope[1] * s, slope[0] * s + slope[1] * c]
}

fn rows(m: &Affine3A, out: &mut Vec<[f32; 4]>) {
    let (x, y, z, t) = (
        m.matrix3.x_axis,
        m.matrix3.y_axis,
        m.matrix3.z_axis,
        m.translation,
    );
    out.push([x.x, y.x, z.x, t.x]);
    out.push([x.y, y.y, z.y, t.y]);
    out.push([x.z, y.z, z.z, t.z]);
}

fn hash_words(mut h: u64, words: &[u64]) -> u64 {
    for &w in words {
        h = (h ^ w).wrapping_mul(0x0100_0000_01b3).rotate_left(23);
    }
    h
}

/// A batch of instances of one mesh.
#[derive(Clone, Debug)]
struct Draw {
    mesh: MeshRange,
    instances: std::ops::Range<u32>,
}

/// The fauna renderer.
pub(crate) struct FaunaGpu {
    anatomy: Vec<QuadrupedAnatomy>,
    species: Vec<SpeciesGpu>,
    vertex: Option<wgpu::Buffer>,
    index: Option<wgpu::Buffer>,
    mesh_bytes: u64,
    bone_bgl: wgpu::BindGroupLayout,
    bones: wgpu::Buffer,
    bone_slots: usize,
    bone_bind: wgpu::BindGroup,
    instances: Option<wgpu::Buffer>,
    instance_capacity: usize,
    pending: Vec<FaunaInstance>,
    dt_s: f32,
    states: BTreeMap<u64, AnimalState>,
    frame: u64,
    main_draws: Vec<Draw>,
    shadow_draws: [Vec<Draw>; SHADOW_CASCADES],
    shadow_counts: [usize; SHADOW_CASCADES],
    shadow_signatures: [u64; SHADOW_CASCADES],
    drawn: usize,
    triangles: u64,
    main_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
}

/// Fauna statistics for the debug panel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FaunaStats {
    pub total: usize,
    pub drawn: usize,
    pub triangles: u64,
    pub bytes: u64,
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Uint32
];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![4 => Uint32, 5 => Float32x3];

fn layouts() -> [wgpu::VertexBufferLayout<'static>; 2] {
    [
        wgpu::VertexBufferLayout {
            array_stride: size_of::<FaunaVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERTEX_ATTRS,
        },
        wgpu::VertexBufferLayout {
            array_stride: size_of::<FaunaInstGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &INSTANCE_ATTRS,
        },
    ]
}

fn bone_buffer(device: &wgpu::Device, slots: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("smooth fauna bones"),
        size: (slots.max(1) * VEC4_PER_SLOT * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn bone_bind(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("smooth fauna bones"),
        layout: bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

impl FaunaGpu {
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
        let bone_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth fauna bones"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let main_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth fauna"),
            source: wgpu::ShaderSource::Wgsl(main_wgsl(terrain_wgsl).into()),
        });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth fauna shadow"),
            source: wgpu::ShaderSource::Wgsl(shadow_wgsl().into()),
        });
        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth fauna main"),
            bind_group_layouts: &[Some(frame_bgl), Some(&bone_bgl)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth fauna shadow"),
            bind_group_layouts: &[Some(cascade_bgl), Some(&bone_bgl)],
            immediate_size: 0,
        });
        let color_target = crate::renderer::opaque_targets(format);
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth fauna"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &main_module,
                entry_point: Some("vs_fauna"),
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
                entry_point: Some("fs_fauna"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth fauna shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs_fauna_shadow"),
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
        let bones = bone_buffer(device, 1);
        let bind = bone_bind(device, &bone_bgl, &bones);
        Self {
            anatomy: Vec::new(),
            species: Vec::new(),
            vertex: None,
            index: None,
            mesh_bytes: 0,
            bone_bgl,
            bones,
            bone_slots: 1,
            bone_bind: bind,
            instances: None,
            instance_capacity: 0,
            pending: Vec::new(),
            dt_s: 0.0,
            states: BTreeMap::new(),
            frame: 0,
            main_draws: Vec::new(),
            shadow_draws: Default::default(),
            shadow_counts: [0; SHADOW_CASCADES],
            shadow_signatures: [0; SHADOW_CASCADES],
            drawn: 0,
            triangles: 0,
            main_pipeline,
            shadow_pipeline,
        }
    }

    /// Replaces the animals of the next frame; rebuilds the species meshes when `species`
    /// changed. `dt_s` is the simulated time since the previous call (0 while paused).
    pub(crate) fn set(
        &mut self,
        device: &wgpu::Device,
        species: &[QuadrupedAnatomy],
        animals: &[FaunaInstance],
        dt_s: f32,
    ) {
        if species != self.anatomy.as_slice() {
            self.build_species(device, species);
        }
        self.pending.clear();
        self.pending.extend_from_slice(animals);
        self.dt_s = dt_s.clamp(0.0, 0.25);
    }

    fn build_species(&mut self, device: &wgpu::Device, species: &[QuadrupedAnatomy]) {
        self.anatomy = species.to_vec();
        self.species.clear();
        let mut vertices: Vec<FaunaVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        for a in species {
            let rig = Rig::new(a);
            let mut meshes = [MeshRange::default(); 4];
            let antlered = rig.antler_len_m > 0.0;
            let mut radius = 0.0f32;
            let centre_y = 0.5 * rig.shoulder_m;
            for antlers in [false, true] {
                for far in [false, true] {
                    if antlers && !antlered {
                        meshes[variant(true, far)] = meshes[variant(false, far)];
                        continue;
                    }
                    let detail = if far { Detail::Far } else { Detail::Near };
                    let m = build_mesh(&rig, antlers, detail);
                    radius = m.vertices.iter().fold(radius, |r, v| {
                        r.max((Vec3::from(v.pos) - Vec3::Y * centre_y).length())
                    });
                    meshes[variant(antlers, far)] = MeshRange {
                        base_vertex: vertices.len() as i32,
                        first_index: indices.len() as u32,
                        index_count: m.indices.len() as u32,
                    };
                    vertices.extend_from_slice(&m.vertices);
                    indices.extend_from_slice(&m.indices);
                }
            }
            self.species.push(SpeciesGpu {
                rig,
                meshes,
                centre_y_m: centre_y,
                // Legs swing and necks bend beyond the bind pose.
                radius_m: 1.25 * radius,
            });
        }
        let make = |bytes: &[u8], usage, label| {
            let size = bytes.len().max(16).next_multiple_of(4);
            let mut padded = bytes.to_vec();
            padded.resize(size, 0);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage,
                mapped_at_creation: true,
            });
            buffer
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(&padded);
            buffer.unmap();
            buffer
        };
        self.mesh_bytes = (vertices.len() * size_of::<FaunaVertex>() + indices.len() * 4) as u64;
        self.vertex = Some(make(
            bytemuck::cast_slice(&vertices),
            wgpu::BufferUsages::VERTEX,
            "smooth fauna vertices",
        ));
        self.index = Some(make(
            bytemuck::cast_slice(&indices),
            wgpu::BufferUsages::INDEX,
            "smooth fauna indices",
        ));
    }

    /// Advances the animation, poses the animals the camera or the near shadow cascades see
    /// and uploads their bone palettes and draw records.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: DVec3,
        main: &Frustum,
        cascades: &[Frustum],
    ) {
        self.frame += 1;
        let frame = self.frame;
        let dt = self.dt_s;
        self.main_draws.clear();
        for d in &mut self.shadow_draws {
            d.clear();
        }
        self.shadow_counts = [0; SHADOW_CASCADES];
        self.shadow_signatures = [0; SHADOW_CASCADES];
        self.drawn = 0;
        self.triangles = 0;
        // Nearest first, at most `MAX_FAUNA`.
        let mut order: Vec<(f64, usize)> = self
            .pending
            .iter()
            .enumerate()
            .filter(|(_, a)| (a.species as usize) < self.species.len())
            .map(|(i, a)| (a.pos_m.distance_squared(cam), i))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        order.truncate(MAX_FAUNA);
        let mut palette: Vec<[f32; 4]> = Vec::with_capacity(order.len() * VEC4_PER_SLOT);
        // (mesh key, record) for the main pass and each cascade.
        let mut main_list: Vec<((usize, usize), FaunaInstGpu)> = Vec::new();
        let mut shadow_lists: [Vec<((usize, usize), FaunaInstGpu)>; SHADOW_CASCADES] =
            Default::default();
        for &(dist2, i) in &order {
            let a = self.pending[i];
            let sp = &self.species[a.species as usize];
            let rig = &sp.rig;
            let scale = a.scale.max(0.05);
            let h = mix64(a.id);
            let st = self.states.entry(a.id).or_insert_with(|| AnimalState {
                cycle: unit(h, 8),
                time_s: 40.0 * unit(h, 24),
                head_down: if a.head_down { 1.0 } else { 0.0 },
                speed_m_s: a.speed_m_s,
                prev: None,
                last_frame: 0,
                seen_frame: frame,
            });
            st.seen_frame = frame;
            // Smooth the speed (snapshots arrive at the tick rate) and advance the gait by the
            // distance covered.
            st.speed_m_s += (a.speed_m_s - st.speed_m_s) * (dt * 6.0).min(1.0);
            let speed = st.speed_m_s.max(0.0);
            st.cycle = (st.cycle + dt * speed / stride_m(rig, scale, speed)).rem_euclid(1.0);
            st.time_s += dt;
            let goal = if a.head_down { 1.0 } else { 0.0 };
            st.head_down += (goal - st.head_down).clamp(-1.5 * dt, 1.5 * dt);
            let rel = (a.pos_m - cam).as_vec3();
            let centre = rel + Vec3::Y * (sp.centre_y_m * scale);
            let r = sp.radius_m * scale;
            let (lo, hi) = (centre - Vec3::splat(r), centre + Vec3::splat(r));
            let in_main = main.intersects_aabb(lo, hi);
            let in_cascade: Vec<bool> =
                cascades.iter().map(|f| f.intersects_aabb(lo, hi)).collect();
            if !in_main && !in_cascade.iter().any(|&b| b) {
                st.prev = None;
                continue;
            }
            let bones = pose(
                rig,
                &PoseInput {
                    speed_m_s: speed,
                    cycle: st.cycle,
                    time_s: st.time_s,
                    head_down: st.head_down,
                    slope: local_slope(a.ground_slope, a.yaw_rad),
                    scale,
                    seed_rad: std::f32::consts::TAU * unit(h, 40),
                },
            );
            let heading = Affine3A::from_quat(Quat::from_rotation_y(a.yaw_rad));
            let world: [Affine3A; BONES] = std::array::from_fn(|b| heading * bones[b]);
            let to_cam = Affine3A::from_translation(rel);
            let prev: [Affine3A; BONES] = match &st.prev {
                Some((p, b)) if st.last_frame + 1 == frame => {
                    let t = Affine3A::from_translation((*p - cam).as_vec3());
                    std::array::from_fn(|k| t * b[k])
                }
                _ => std::array::from_fn(|k| to_cam * world[k]),
            };
            st.prev = Some((a.pos_m, world));
            st.last_frame = frame;
            let slot = (palette.len() / VEC4_PER_SLOT) as u32;
            for b in &world {
                rows(&(to_cam * *b), &mut palette);
            }
            for b in &prev {
                rows(b, &mut palette);
            }
            let antlers = has_antlers(rig, a.id, scale);
            let record = FaunaInstGpu {
                slot,
                rough: rig.roughness,
                tint: 0.9 + 0.2 * unit(h, 56),
                seed: unit(h, 12),
            };
            if in_main {
                let far = (dist2 as f32).sqrt() > NEAR_RADII * r;
                main_list.push(((a.species as usize, variant(antlers, far)), record));
            }
            let sig_words = [
                a.id,
                a.pos_m.x.to_bits(),
                a.pos_m.z.to_bits(),
                u64::from(a.yaw_rad.to_bits()) << 32 | u64::from((st.cycle * 64.0) as u32),
                u64::from((st.time_s * 4.0) as u32) << 32 | u64::from((st.head_down * 16.0) as u32),
            ];
            for (c, &inside) in in_cascade.iter().enumerate().take(SHADOW_CASCADES) {
                if inside {
                    shadow_lists[c].push(((a.species as usize, variant(antlers, true)), record));
                    self.shadow_signatures[c] = hash_words(self.shadow_signatures[c], &sig_words);
                }
            }
        }
        // Forget animals not seen for a while.
        self.states
            .retain(|_, s| frame.saturating_sub(s.seen_frame) < 600);
        if self.states.len() > 4 * MAX_FAUNA {
            self.states.retain(|_, s| s.seen_frame == frame);
        }
        let mut all: Vec<FaunaInstGpu> = Vec::with_capacity(main_list.len() * 2);
        let batch = |list: &mut Vec<((usize, usize), FaunaInstGpu)>,
                     all: &mut Vec<FaunaInstGpu>,
                     species: &[SpeciesGpu]|
         -> Vec<Draw> {
            list.sort_by_key(|(k, r)| (*k, r.slot));
            let mut draws: Vec<Draw> = Vec::new();
            let mut last: Option<(usize, usize)> = None;
            for (k, r) in list.iter() {
                let at = all.len() as u32;
                all.push(*r);
                match draws.last_mut() {
                    Some(d) if last == Some(*k) => d.instances.end = at + 1,
                    _ => draws.push(Draw {
                        mesh: species[k.0].meshes[k.1],
                        instances: at..at + 1,
                    }),
                }
                last = Some(*k);
            }
            draws
        };
        self.drawn = main_list.len();
        self.main_draws = batch(&mut main_list, &mut all, &self.species);
        self.triangles = self
            .main_draws
            .iter()
            .map(|d| {
                u64::from(d.mesh.index_count / 3) * u64::from(d.instances.end - d.instances.start)
            })
            .sum();
        for (c, list) in shadow_lists.iter_mut().enumerate() {
            self.shadow_counts[c] = list.len();
            self.shadow_draws[c] = batch(list, &mut all, &self.species);
        }
        if all.is_empty() {
            return;
        }
        let slots = palette.len() / VEC4_PER_SLOT;
        if slots > self.bone_slots {
            self.bone_slots = slots.next_power_of_two().max(16);
            self.bones = bone_buffer(device, self.bone_slots);
            self.bone_bind = bone_bind(device, &self.bone_bgl, &self.bones);
        }
        queue.write_buffer(&self.bones, 0, bytemuck::cast_slice(&palette));
        if self.instances.is_none() || self.instance_capacity < all.len() {
            self.instance_capacity = all.len().next_power_of_two().max(64);
            self.instances = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smooth fauna instances"),
                size: (self.instance_capacity * size_of::<FaunaInstGpu>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.instances {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&all));
        }
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, draws: &[Draw]) {
        let (Some(v), Some(i), Some(inst)) = (&self.vertex, &self.index, &self.instances) else {
            return;
        };
        if draws.is_empty() {
            return;
        }
        pass.set_bind_group(1, &self.bone_bind, &[]);
        pass.set_vertex_buffer(0, v.slice(..));
        pass.set_vertex_buffer(1, inst.slice(..));
        pass.set_index_buffer(i.slice(..), wgpu::IndexFormat::Uint32);
        for d in draws {
            let m = d.mesh;
            pass.draw_indexed(
                m.first_index..m.first_index + m.index_count,
                m.base_vertex,
                d.instances.clone(),
            );
        }
    }

    /// The animals of the main pass: one instanced draw per species mesh.
    pub(crate) fn draw_main(&self, pass: &mut wgpu::RenderPass<'_>, frame_bind: &wgpu::BindGroup) {
        if self.main_draws.is_empty() {
            return;
        }
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        self.draw(pass, &self.main_draws);
    }

    /// The animals of shadow cascade `cascade` (nothing for the far cascade).
    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
    ) {
        let Some(draws) = self.shadow_draws.get(cascade) else {
            return;
        };
        if draws.is_empty() {
            return;
        }
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, cascade_bind, &[]);
        self.draw(pass, draws);
    }

    /// Animals shadow cascade `cascade` draws in the last prepared frame.
    pub(crate) fn shadow_count(&self, cascade: usize) -> usize {
        self.shadow_counts.get(cascade).copied().unwrap_or(0)
    }

    /// Hash of the poses shadow cascade `cascade` drew in the last prepared frame.
    pub(crate) fn shadow_signature(&self, cascade: usize) -> u64 {
        self.shadow_signatures.get(cascade).copied().unwrap_or(0)
    }

    /// Statistics of the last prepared frame.
    pub(crate) fn stats(&self) -> FaunaStats {
        FaunaStats {
            total: self.pending.len(),
            drawn: self.drawn,
            triangles: self.triangles,
            bytes: self.mesh_bytes
                + (self.bone_slots * VEC4_PER_SLOT * 16) as u64
                + (self.instance_capacity * size_of::<FaunaInstGpu>()) as u64,
        }
    }
}

/// WGSL of the main pass: the terrain shader's lighting plus the fauna entry points.
pub(crate) fn main_wgsl(terrain: &str) -> String {
    format!("{terrain}\n{FAUNA_WGSL}")
}

/// WGSL of the shadow pass.
pub(crate) fn shadow_wgsl() -> &'static str {
    FAUNA_SHADOW_WGSL
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fauna_shaders_validate() {
        let terrain = include_str!("../../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("fauna", main_wgsl(terrain)),
            ("fauna shadow", shadow_wgsl().to_owned()),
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
    fn records_and_palettes_have_the_shader_layout() {
        assert_eq!(size_of::<FaunaInstGpu>(), 16);
        assert_eq!(size_of::<FaunaVertex>(), 44);
        let m = Affine3A::from_cols_array(&[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ]);
        let mut out = Vec::new();
        rows(&m, &mut out);
        // Row-major: dot(row, (p, 1)) equals the transformed point.
        let p = Vec3::new(0.3, -1.2, 2.0);
        let q = m.transform_point3(p);
        for (k, r) in out.iter().enumerate() {
            let v = r[0] * p.x + r[1] * p.y + r[2] * p.z + r[3];
            assert!((v - q[k]).abs() < 1.0e-5);
        }
    }

    #[test]
    fn slopes_turn_with_the_heading_and_antlers_pick_adult_bucks() {
        // Facing +x (yaw 90 deg), a world slope rising along +x rises ahead.
        let s = local_slope([0.2, 0.0], std::f32::consts::FRAC_PI_2);
        assert!(s[0].abs() < 1.0e-6 && (s[1] - 0.2).abs() < 1.0e-6);
        let s = local_slope([0.0, 0.3], 0.0);
        assert!(s[0].abs() < 1.0e-6 && (s[1] - 0.3).abs() < 1.0e-6);
        let anatomy = cw_data::AnimalRegistry::load_bundled()
            .map(|r| {
                r.species()
                    .iter()
                    .map(|s| s.anatomy.clone())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|e| panic!("{e}"));
        for a in &anatomy {
            let rig = Rig::new(a);
            let bucks = (0..200).filter(|&id| has_antlers(&rig, id, 1.0)).count();
            if a.antler_scale > 0.0 {
                assert!((60..140).contains(&bucks), "{bucks}");
                assert!(
                    (0..200).all(|id| !has_antlers(&rig, id, 0.5)),
                    "young ones have none"
                );
            } else {
                assert_eq!(bucks, 0);
            }
        }
    }
}
