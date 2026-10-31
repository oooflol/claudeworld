//! Dynamic oriented boxes (falling grains, rigid-body debris) drawn into the G-buffer after the
//! ray march. See `assets/shaders/dynamic.wgsl` for the GPU side.

use crate::shaders;
use crate::uniforms::DynamicBoxGpu;
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::glam::{DVec3, IVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use rayon::prelude::*;

/// Most boxes drawn per frame; further boxes are ignored.
pub const MAX_DYNAMIC_BOXES: usize = 1 << 20;
/// Boxes are converted in parallel above this count.
const PARALLEL_CONVERT_MIN: usize = 16 * 1024;
/// Format of the depth attachment used to order boxes against each other.
pub(crate) const DYN_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Format of the motion target (surface displacement in voxels since the previous frame).
pub(crate) const TARGET_FORMAT_MOTION: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Threads per workgroup of the bounds pass (`dynamic_bounds.wgsl`). The instance capacity is a
/// multiple of it, so the last workgroup never indexes past the buffers.
const BOUNDS_WORKGROUP: u32 = 64;
const INITIAL_CAPACITY: usize = 1024;

/// One oriented box to draw this frame, in world metres. Boxes do not cast shadows; they
/// receive sun shadows from the terrain, are lit like terrain and take part in TAA.
#[derive(Clone, Copy, Debug)]
pub struct DynamicBox {
    /// Centre in world metres (converted to window-relative f32 on the CPU, so far from the
    /// origin precision is not an issue).
    pub center_m: DVec3,
    /// Half extents along the box axes in metres. A one-voxel grain is `Vec3::splat(0.05)`.
    pub half_extents_m: Vec3,
    /// Orientation (box axes to world axes).
    pub rotation: Quat,
    /// Material, for colour.
    pub material: MaterialId,
    /// Any stable number identifying this box. It seeds the per-voxel colour variation, so keep
    /// it constant for the lifetime of the box (a particle or body id).
    pub id: u32,
    /// World-space linear velocity in m/s, used for TAA motion vectors only (zero is fine for
    /// static boxes; wrong values only cost temporal quality).
    pub linear_velocity_m_s: Vec3,
    /// World-space angular velocity (axis times rad/s), used for TAA motion vectors only.
    pub angular_velocity_rad_s: Vec3,
}

impl DynamicBox {
    /// A box at rest.
    pub fn new(
        center_m: DVec3,
        half_extents_m: Vec3,
        rotation: Quat,
        material: MaterialId,
        id: u32,
    ) -> Self {
        Self {
            center_m,
            half_extents_m,
            rotation,
            material,
            id,
            linear_velocity_m_s: Vec3::ZERO,
            angular_velocity_rad_s: Vec3::ZERO,
        }
    }

    /// The same box with velocities for motion vectors.
    pub fn with_velocity(mut self, linear_m_s: Vec3, angular_rad_s: Vec3) -> Self {
        self.linear_velocity_m_s = linear_m_s;
        self.angular_velocity_rad_s = angular_rad_s;
        self
    }
}

/// Window origin in voxels for a window origin chunk.
fn origin_voxels(origin_chunk: IVec3) -> DVec3 {
    origin_chunk.as_dvec3() * f64::from(CHUNK_SIZE)
}

fn convert(b: &DynamicBox, origin_vox: DVec3, frame_dt_s: f32) -> DynamicBoxGpu {
    let center = b.center_m / f64::from(VOXEL_SIZE_M) - origin_vox;
    let vox = 1.0 / VOXEL_SIZE_M;
    let motion = b.linear_velocity_m_s * (frame_dt_s * vox);
    let spin = b.angular_velocity_rad_s * frame_dt_s;
    let angle = spin.length();
    let (axis, sin, cos) = if angle > 1.0e-7 {
        (spin / angle, angle.sin(), angle.cos())
    } else {
        (Vec3::Z, 0.0, 1.0)
    };
    let half = b.half_extents_m * vox;
    DynamicBoxGpu {
        center_mat: [
            center.x as f32,
            center.y as f32,
            center.z as f32,
            f32::from_bits(u32::from(b.material.0)),
        ],
        half_id: [half.x, half.y, half.z, f32::from_bits(b.id)],
        rot: b.rotation.normalize().to_array(),
        motion: [motion.x, motion.y, motion.z, sin],
        spin: [axis.x, axis.y, axis.z, cos],
    }
}

/// GPU state of the dynamic box pass: pipeline, instance buffer and the CPU-side staging copy.
pub(crate) struct DynamicPass {
    pipeline: wgpu::RenderPipeline,
    bounds_pipeline: wgpu::ComputePipeline,
    /// Group 0 of the bounds pass: the frame uniform only.
    frame_bind: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
    bounds_layout: wgpu::BindGroupLayout,
    buffer: wgpu::Buffer,
    /// Screen bounds per instance (`vec4`), written by the compute pass, read by the vertex shader.
    bounds: wgpu::Buffer,
    render_bind: Option<wgpu::BindGroup>,
    bounds_bind: Option<wgpu::BindGroup>,
    capacity: usize,
    staging: Vec<DynamicBoxGpu>,
    /// Window origin chunk the staged centres are relative to.
    staged_origin: IVec3,
    dirty: bool,
}

fn create_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dynamic boxes"),
        size: (capacity * std::mem::size_of::<DynamicBoxGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_bounds_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dynamic box bounds"),
        size: (capacity * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl DynamicPass {
    /// Builds the pipelines. `scene_bgl` is the renderer's group 0 layout (frame uniform and the
    /// voxel buffers); the bounds pass only needs the frame uniform, so it gets its own small
    /// group 0 (keeping it below the per-stage storage buffer limit).
    pub(crate) fn new(
        device: &wgpu::Device,
        scene_bgl: &wgpu::BindGroupLayout,
        frame_buffer: &wgpu::Buffer,
        voxel_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let both = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dynamic boxes bgl"),
            entries: &[
                storage_entry(0, both, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(2, wgpu::ShaderStages::VERTEX, true),
            ],
        });
        let bounds_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dynamic box bounds bgl"),
            entries: &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dynamic box frame bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let frame_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dynamic box frame"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buffer.as_entire_binding(),
            }],
        });
        let bounds_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dynamic box bounds"),
            source: wgpu::ShaderSource::Wgsl(shaders::dynamic_bounds().into()),
        });
        let bounds_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("dynamic box bounds"),
                bind_group_layouts: &[Some(&frame_layout), Some(&bounds_layout)],
                immediate_size: 0,
            });
        let bounds_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dynamic box bounds"),
            layout: Some(&bounds_pipeline_layout),
            module: &bounds_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dynamic boxes"),
            source: wgpu::ShaderSource::Wgsl(shaders::dynamic().into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dynamic boxes"),
            bind_group_layouts: &[Some(scene_bgl), Some(&layout)],
            immediate_size: 0,
        });
        let target = |format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("dynamic boxes"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DYN_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    target(depth_format),
                    target(voxel_format),
                    target(TARGET_FORMAT_MOTION),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            bounds_pipeline,
            frame_bind,
            layout,
            bounds_layout,
            buffer: create_buffer(device, INITIAL_CAPACITY),
            bounds: create_bounds_buffer(device, INITIAL_CAPACITY),
            render_bind: None,
            bounds_bind: None,
            capacity: INITIAL_CAPACITY,
            staging: Vec::new(),
            staged_origin: IVec3::ZERO,
            dirty: false,
        }
    }

    /// Replaces the staged boxes (converted relative to `origin_chunk`) and grows the GPU buffer
    /// when needed. The upload happens in [`DynamicPass::upload`].
    pub(crate) fn set_boxes(
        &mut self,
        device: &wgpu::Device,
        boxes: &[DynamicBox],
        frame_dt_s: f32,
        origin_chunk: IVec3,
        terrain_depth: &wgpu::TextureView,
    ) {
        let boxes = &boxes[..boxes.len().min(MAX_DYNAMIC_BOXES)];
        let origin_vox = origin_voxels(origin_chunk);
        self.staging.clear();
        if boxes.len() >= PARALLEL_CONVERT_MIN {
            boxes
                .par_iter()
                .map(|b| convert(b, origin_vox, frame_dt_s))
                .collect_into_vec(&mut self.staging);
        } else {
            self.staging
                .extend(boxes.iter().map(|b| convert(b, origin_vox, frame_dt_s)));
        }
        self.staged_origin = origin_chunk;
        self.dirty = true;
        if boxes.len() > self.capacity {
            self.capacity = boxes.len().next_power_of_two();
            self.buffer = create_buffer(device, self.capacity);
            self.bounds = create_bounds_buffer(device, self.capacity);
            self.render_bind = None;
            self.bounds_bind = None;
        }
        self.rebind(device, terrain_depth);
    }

    /// (Re)creates the bind groups for the current buffers and terrain depth copy. Called every
    /// frame by `set_boxes` (cheap) and after the targets are rebuilt.
    pub(crate) fn rebind(&mut self, device: &wgpu::Device, terrain_depth: &wgpu::TextureView) {
        if self.staging.is_empty() {
            self.render_bind = None;
            self.bounds_bind = None;
            return;
        }
        self.render_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dynamic boxes"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(terrain_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.bounds.as_entire_binding(),
                },
            ],
        }));
        self.bounds_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dynamic box bounds"),
            layout: &self.bounds_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.bounds.as_entire_binding(),
                },
            ],
        }));
    }

    /// Number of staged boxes.
    pub(crate) fn count(&self) -> u32 {
        self.staging.len() as u32
    }

    /// Writes the staged boxes to the GPU. If the voxel window scrolled since
    /// [`DynamicPass::set_boxes`], the centres are shifted by the (whole chunk) difference first.
    pub(crate) fn upload(&mut self, queue: &wgpu::Queue, origin_chunk: IVec3) {
        if origin_chunk != self.staged_origin {
            let shift = origin_voxels(self.staged_origin) - origin_voxels(origin_chunk);
            let shift = shift.as_vec3();
            for b in &mut self.staging {
                b.center_mat[0] += shift.x;
                b.center_mat[1] += shift.y;
                b.center_mat[2] += shift.z;
            }
            self.staged_origin = origin_chunk;
            self.dirty = true;
        }
        if self.dirty && !self.staging.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.staging));
        }
        self.dirty = false;
    }

    /// Records the compute pass that computes the screen bounds of every instance.
    pub(crate) fn dispatch_bounds(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(bind) = self.bounds_bind.as_ref() else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("dynamic box bounds"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.bounds_pipeline);
        pass.set_bind_group(0, &self.frame_bind, &[]);
        pass.set_bind_group(1, bind, &[]);
        pass.dispatch_workgroups(self.count().div_ceil(BOUNDS_WORKGROUP), 1, 1);
    }

    /// Bind group (group 1) of the draw.
    pub(crate) fn render_bind(&self) -> Option<&wgpu::BindGroup> {
        self.render_bind.as_ref()
    }

    /// The render pipeline.
    pub(crate) fn pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline
    }
}
