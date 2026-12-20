//! wgpu side of the smooth renderer: chunk mesh cache, three shadow cascades, the main pass
//! (sky, terrain chunks, far terrain, instanced trees; no MSAA) and the offscreen read-back.

use crate::dynamic::{self, DynamicGpu};
use crate::far_mesh::build_far_mesh;
use crate::frustum::Frustum;
use crate::mesher::{
    ChunkMesh, MAX_LOD, MaterialTable, Vertex, WaterMesh, mesh_chunk_lod, mesh_chunk_water_lod,
};
use crate::trees::{SmoothTreeInstance, TreeGpu};
use crate::water::WaterGpu;
use crate::{MesherKind, SmoothError, SmoothStats};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::{DVec3, IVec3, Mat4, Vec3, Vec4};
use cw_data::MaterialRegistry;
use cw_render::timing::GpuTimer;
use cw_render::{
    CameraView, DynamicBox, FarTerrainData, GpuTimings, MAX_POINT_LIGHTS, PointLight,
    RenderSettings, SyncStats, ViewMode, WaterGrid, WaterState,
};
use cw_voxel::{ChunkDelta, ChunkSlot, VoxelWorld};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

const TERRAIN_WGSL: &str = include_str!("../assets/shaders/smooth_terrain.wgsl");
const SHADOW_WGSL: &str = include_str!("../assets/shaders/smooth_shadow.wgsl");

/// Resolution of one shadow cascade.
const SHADOW_SIZE: u32 = 2048;
/// Number of cascades.
const CASCADES: usize = 3;
/// Far edge of every cascade's slice of the view frustum, in metres of view depth.
const SPLITS_M: [f32; CASCADES] = [35.0, 140.0, 450.0];
/// Near plane of the camera and start of the first cascade.
const NEAR_M: f32 = 0.1;
/// How far towards the sun a shadow caster can sit and still be drawn, in metres.
const CASTER_REACH_M: f32 = 600.0;
/// Samples per pixel of the main pass. 1 (no MSAA): at native resolution 4x MSAA cost ~16 ms
/// of a 26 ms frame in bandwidth and resolve, for edges the dense meshes barely show.
const SAMPLES: u32 = 1;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Chunks meshed per rayon batch; the time budget is checked between batches.
const BATCH: usize = 128;
/// Chunk offset slots at the start (grown on demand). Slot 0 is the far terrain.
const INITIAL_SLOTS: usize = 4096;
/// Horizontal camera distance (to the chunk centre) where level of detail 1, 2 and 3 start.
const LOD_THRESHOLDS_M: [f32; 3] = [36.0, 76.0, 132.0];
/// A meshed chunk keeps its level until the distance is this far past the threshold.
const LOD_HYSTERESIS_M: f32 = 8.0;
/// Chunks re-meshed per sync because the camera moved (nearest first).
const MAX_LOD_REMESHES_PER_FRAME: usize = 64;

/// Level of detail for a chunk `distance_m` from the camera. A chunk that already has a mesh at
/// level `current` keeps it while the distance stays within the hysteresis band around its
/// thresholds, so walking back and forth across a boundary never re-meshes.
fn target_lod(distance_m: f32, current: Option<u8>) -> u8 {
    if let Some(c) = current {
        let c = usize::from(c.min(MAX_LOD));
        let lo = if c == 0 {
            f32::NEG_INFINITY
        } else {
            LOD_THRESHOLDS_M[c - 1] - LOD_HYSTERESIS_M
        };
        let hi = LOD_THRESHOLDS_M
            .get(c)
            .map_or(f32::INFINITY, |t| t + LOD_HYSTERESIS_M);
        if distance_m >= lo && distance_m < hi {
            return c as u8;
        }
    }
    LOD_THRESHOLDS_M
        .iter()
        .filter(|&&t| distance_m >= t)
        .count() as u8
}

/// How far a vertex of a chunk mesh can lie outside the chunk box (Dual Contouring overshoot
/// and skirts, both proportional to the cell size), metres.
fn chunk_margin_m(lod: u8) -> f32 {
    (0.17 * (1u32 << lod) as f32).max(0.4)
}

/// Result of one meshing job: position, level of detail, and the terrain and water meshes with
/// the time in ms.
type MeshJob = (ChunkPos, u8, Option<(ChunkMesh, WaterMesh, f32)>);

/// One chunk mesh on the GPU.
struct GpuChunk {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    index_count: u32,
    vertex_count: u32,
    slot: u32,
    /// Level of detail the mesh was built at.
    lod: u8,
}

impl GpuChunk {
    fn bytes(&self) -> u64 {
        u64::from(self.vertex_count) * size_of::<Vertex>() as u64 + u64::from(self.index_count) * 4
    }
}

struct FarGpu {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    index_count: u32,
    bytes: u64,
}

/// The water surface of one chunk on the GPU (drawn by the transparent water pass).
struct GpuWater {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    index_count: u32,
    bytes: u64,
    /// Offset slot (shared pool with the terrain meshes).
    slot: u32,
}

/// Frame uniform, mirrors `Frame` in `smooth_terrain.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    shadow_vp: [[[f32; 4]; 4]; CASCADES],
    cascade: [[f32; 4]; CASCADES],
    cam_pos: [f32; 4],
    sun: [f32; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    params: [f32; 4],
    misc: [u32; 4],
    /// x: animation time (s), y: rain.
    extra: [f32; 4],
    /// x: number of point lights.
    lights_info: [u32; 4],
    /// Per light: camera-relative position and radius, then colour times intensity and flicker.
    lights: [[f32; 4]; 2 * MAX_POINT_LIGHTS],
}

/// One shadow cascade: its matrix (also what the CPU culls casters with) and uniform values.
#[derive(Clone, Copy)]
struct Cascade {
    view_proj: Mat4,
    texel_m: f32,
    depth_range_m: f32,
}

/// What the last prepared frame draws.
#[derive(Default)]
struct FrameDraw {
    main: Vec<ChunkPos>,
    shadow: [Vec<ChunkPos>; CASCADES],
    water: Vec<ChunkPos>,
}

struct Targets {
    size: (u32, u32),
    depth_texture: wgpu::Texture,
    depth: wgpu::TextureView,
    /// Readable copy of the opaque depth, for the water pass.
    depth_copy: wgpu::Texture,
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32];

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_ATTRIBUTES,
    }
}

fn storage_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// The smooth terrain renderer.
pub struct SmoothRenderer {
    device: wgpu::Device,
    format: wgpu::TextureFormat,
    table: MaterialTable,
    exclude_trees: bool,
    trees: TreeGpu,
    mesher: MesherKind,
    // Chunk cache.
    chunks: BTreeMap<ChunkPos, GpuChunk>,
    /// Every chunk position the world has handed us that is loaded (meshed or empty).
    known: BTreeMap<ChunkPos, u8>,
    dirty: BTreeSet<ChunkPos>,
    centre: ChunkPos,
    free_slots: Vec<u32>,
    next_slot: u32,
    offsets: Vec<[f32; 4]>,
    // Loaded-column mask for the far terrain.
    mask_cols: (u32, u32),
    mask_words: Vec<u32>,
    column_counts: Vec<u16>,
    mask_dirty: bool,
    far: Option<FarGpu>,
    far_water: Option<FarGpu>,
    // Water meshes of chunks, dynamic boxes, water grid and point lights.
    waters: BTreeMap<ChunkPos, GpuWater>,
    water_bytes: u64,
    water: WaterGpu,
    dynamic: DynamicGpu,
    point_lights: Vec<PointLight>,
    /// The last prepared frame has water to draw (opaque depth is copied and the water drawn).
    water_active: bool,
    water_triangles_drawn: u64,
    // GPU objects.
    frame_buffer: wgpu::Buffer,
    offsets_buffer: wgpu::Buffer,
    mask_buffer: wgpu::Buffer,
    cascade_buffers: [wgpu::Buffer; CASCADES],
    cascade_binds: [wgpu::BindGroup; CASCADES],
    _shadow_texture: wgpu::Texture,
    shadow_array_view: wgpu::TextureView,
    shadow_layer_views: [wgpu::TextureView; CASCADES],
    shadow_sampler: wgpu::Sampler,
    frame_bgl: wgpu::BindGroupLayout,
    frame_bind: wgpu::BindGroup,
    offsets_bgl: wgpu::BindGroupLayout,
    offsets_bind: wgpu::BindGroup,
    shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    terrain_pipeline: wgpu::RenderPipeline,
    targets: Targets,
    timer: Option<GpuTimer>,
    last_view: Option<(CameraView, RenderSettings)>,
    draw: FrameDraw,
    // Statistics.
    triangles: u64,
    mesh_bytes: u64,
    lod_counts: [usize; 4],
    drawn_chunks: usize,
    drawn_triangles: u64,
    /// Camera of the last prepared frame (level of detail is chosen relative to it).
    last_camera_pos: Option<DVec3>,
    /// Camera position of the last level-of-detail scan, and chunks still waiting for a re-mesh.
    lod_scan_pos: Option<DVec3>,
    lod_pending: usize,
    jobs: u64,
    job_ms_sum: f64,
    last_batch_ms: f32,
    last_sync: Duration,
}

impl SmoothRenderer {
    /// Creates the renderer for a surface of `format` and meshes everything `world` already
    /// holds (a streamed world starts empty and is meshed by [`SmoothRenderer::sync_world`]).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        output_size: (u32, u32),
        mesher: MesherKind,
    ) -> Self {
        let bounds = world.bounds();
        let size = bounds.size();
        let cols = (
            (size.x.max(1) as u32).div_ceil(CHUNK_SIZE as u32),
            (size.z.max(1) as u32).div_ceil(CHUNK_SIZE as u32),
        );
        let mask_words = vec![0u32; ((cols.0 * cols.1) as usize).div_ceil(32).max(1)];

        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let frame_buffer = buffer(
            "smooth frame",
            size_of::<FrameUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let offsets_buffer = buffer(
            "smooth chunk offsets",
            (INITIAL_SLOTS * 16) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let mask_buffer = buffer(
            "smooth loaded mask",
            (mask_words.len() * 4) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let cascade_buffers: [wgpu::Buffer; CASCADES] =
            std::array::from_fn(|_| buffer("smooth cascade", 64, wgpu::BufferUsages::UNIFORM));

        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth shadow cascades"),
            size: wgpu::Extent3d {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                depth_or_array_layers: CASCADES as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_array_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let shadow_layer_views: [wgpu::TextureView; CASCADES] = std::array::from_fn(|i| {
            shadow_texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let both = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth frame bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: both,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, wgpu::ShaderStages::VERTEX),
                // The loaded-column mask is read by the far water's fragment shader as well.
                storage_entry(2, both),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let offsets_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth offsets bgl"),
            entries: &[storage_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let cascade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth cascade bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let cascade_binds: [wgpu::BindGroup; CASCADES] = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("smooth cascade bind"),
                layout: &cascade_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cascade_buffers[i].as_entire_binding(),
                }],
            })
        });
        let frame_bind = Self::make_frame_bind(
            device,
            &frame_bgl,
            &frame_buffer,
            &offsets_buffer,
            &mask_buffer,
            &shadow_array_view,
            &shadow_sampler,
        );
        let offsets_bind = Self::make_offsets_bind(device, &offsets_bgl, &offsets_buffer);

        let terrain_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth terrain"),
            source: wgpu::ShaderSource::Wgsl(TERRAIN_WGSL.into()),
        });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth shadow"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_WGSL.into()),
        });
        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth main"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth shadow"),
            bind_group_layouts: &[Some(&cascade_bgl), Some(&offsets_bgl)],
            immediate_size: 0,
        });
        let multisample = wgpu::MultisampleState {
            count: SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };
        let color_target = [Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth sky"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &terrain_module,
                entry_point: Some("vs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample,
            fragment: Some(wgpu::FragmentState {
                module: &terrain_module,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth terrain"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &terrain_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[vertex_layout()],
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            // Reverse-Z with an infinite far plane.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample,
            fragment: Some(wgpu::FragmentState {
                module: &terrain_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[vertex_layout()],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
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

        let trees = TreeGpu::new(
            device,
            format,
            DEPTH_FORMAT,
            SAMPLES,
            TERRAIN_WGSL,
            &frame_bgl,
            &cascade_bgl,
        );
        let dynamic = DynamicGpu::new(
            device,
            format,
            DEPTH_FORMAT,
            SAMPLES,
            TERRAIN_WGSL,
            &frame_bgl,
            &cascade_bgl,
        );
        let mut water = WaterGpu::new(device, format, DEPTH_FORMAT, SAMPLES, &frame_bgl);
        let timer = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| GpuTimer::new(device, queue));
        let targets = Self::create_targets(device, output_size);
        water.bind_depth(
            device,
            &targets
                .depth_copy
                .create_view(&wgpu::TextureViewDescriptor::default()),
        );
        let mut renderer = Self {
            device: device.clone(),
            format,
            table: MaterialTable::from_registry(registry),
            exclude_trees: false,
            trees,
            mesher,
            chunks: BTreeMap::new(),
            known: BTreeMap::new(),
            dirty: BTreeSet::new(),
            centre: ChunkPos::new(0, 0, 0),
            free_slots: Vec::new(),
            next_slot: 1,
            offsets: vec![[0.0; 4]; INITIAL_SLOTS],
            mask_cols: cols,
            mask_words,
            column_counts: vec![0; (cols.0 * cols.1) as usize],
            mask_dirty: false,
            far: None,
            far_water: None,
            waters: BTreeMap::new(),
            water_bytes: 0,
            water,
            dynamic,
            point_lights: Vec::new(),
            water_active: false,
            water_triangles_drawn: 0,
            frame_buffer,
            offsets_buffer,
            mask_buffer,
            cascade_buffers,
            cascade_binds,
            _shadow_texture: shadow_texture,
            shadow_array_view,
            shadow_layer_views,
            shadow_sampler,
            frame_bgl,
            frame_bind,
            offsets_bgl,
            offsets_bind,
            shadow_pipeline,
            sky_pipeline,
            terrain_pipeline,
            targets,
            timer,
            last_view: None,
            draw: FrameDraw::default(),
            triangles: 0,
            mesh_bytes: 0,
            lod_counts: [0; 4],
            drawn_chunks: 0,
            drawn_triangles: 0,
            last_camera_pos: None,
            lod_scan_pos: None,
            lod_pending: 0,
            jobs: 0,
            job_ms_sum: 0.0,
            last_batch_ms: 0.0,
            last_sync: Duration::ZERO,
        };
        // Everything the world holds at creation (the lab scene) is meshed on the first sync.
        for pos in world.chunk_positions_sorted() {
            if !renderer.is_trivial(world, pos) {
                renderer.dirty.insert(pos);
            }
        }
        let _ = world.take_dirty_chunks(usize::MAX);
        tracing::info!(
            ?mesher,
            timing = renderer.timer.is_some(),
            "smooth renderer ready"
        );
        renderer
    }

    fn make_frame_bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        frame: &wgpu::Buffer,
        offsets: &wgpu::Buffer,
        mask: &wgpu::Buffer,
        shadow: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth frame bind"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: mask.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(shadow),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }

    fn make_offsets_bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        offsets: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth offsets bind"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: offsets.as_entire_binding(),
            }],
        })
    }

    fn create_targets(device: &wgpu::Device, size: (u32, u32)) -> Targets {
        let size = (size.0.max(1), size.1.max(1));
        let extent = wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        };
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_copy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth depth copy"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Targets {
            size,
            depth_texture,
            depth,
            depth_copy,
        }
    }

    // ---- configuration ----

    /// The active mesher.
    pub fn mesher(&self) -> MesherKind {
        self.mesher
    }

    /// Switches the mesher: drops every chunk mesh and queues all loaded chunks for re-meshing
    /// (done by the next sync), and restarts the meshing statistics.
    pub fn set_mesher(&mut self, kind: MesherKind) {
        if kind == self.mesher {
            return;
        }
        self.mesher = kind;
        self.drop_all_meshes();
        self.dirty = self.known.keys().copied().collect();
        self.jobs = 0;
        self.job_ms_sum = 0.0;
        self.last_batch_ms = 0.0;
    }

    /// Whether wood, foliage and berry voxels are left out of the terrain meshes (the instanced
    /// trees of [`SmoothRenderer::set_trees`] draw them instead).
    pub fn exclude_trees(&self) -> bool {
        self.exclude_trees
    }

    /// Switches whether tree voxels are meshed as terrain. Drops every chunk mesh and queues all
    /// loaded chunks for re-meshing, like [`SmoothRenderer::set_mesher`].
    pub fn set_exclude_trees(&mut self, registry: &MaterialRegistry, exclude: bool) {
        if exclude == self.exclude_trees {
            return;
        }
        self.exclude_trees = exclude;
        self.table = MaterialTable::from_registry_opts(registry, exclude);
        self.drop_all_meshes();
        self.dirty = self.known.keys().copied().collect();
    }

    /// The material table the renderer meshes with (colours for tree instances).
    pub fn material_table(&self) -> &MaterialTable {
        &self.table
    }

    /// Replaces the instanced trees. They are frustum culled and bucketed by distance every frame
    /// (level of detail 0 under 90 m, 1 under 300 m, 2 out to 900 m); levels 0 and 1 cast shadows.
    pub fn set_trees(&mut self, trees: &[SmoothTreeInstance]) {
        self.trees.set_trees(trees);
    }

    /// Replaces the dynamic boxes (animals, machines, debris) drawn this frame: one instanced
    /// draw, frustum culled, shaded like the terrain and cast into the two nearest shadow
    /// cascades. `_dt_s` is accepted for parity with the ray marcher (TAA motion; unused here).
    pub fn set_dynamic_boxes(&mut self, _device: &wgpu::Device, boxes: &[DynamicBox], _dt_s: f32) {
        self.dynamic.set_boxes(boxes);
    }

    /// Binds (or unbinds with `None`) the hydro shallow-water grid. The simulation's GPU buffers
    /// are read directly by the water pass; nothing is copied.
    pub fn set_water_grid(&mut self, device: &wgpu::Device, grid: Option<WaterGrid>) {
        self.water.set_grid(device, grid);
    }

    /// Sets the water animation state (ripple and foam time, rain).
    pub fn set_water_state(&mut self, state: WaterState) {
        self.water.set_state(state);
    }

    /// Sets the local point lights (fires, hot furnaces); at most [`MAX_POINT_LIGHTS`] are used.
    /// They light the terrain, the trees and the dynamic boxes.
    pub fn set_point_lights(&mut self, lights: &[PointLight]) {
        self.point_lights.clear();
        self.point_lights
            .extend_from_slice(&lights[..lights.len().min(MAX_POINT_LIGHTS)]);
    }

    /// Time the last sync took, in milliseconds.
    pub fn last_sync_ms(&self) -> f64 {
        self.last_sync.as_secs_f64() * 1000.0
    }

    /// Statistics for the debug panel.
    pub fn stats(&self) -> SmoothStats {
        let tree = self.trees.stats();
        SmoothStats {
            mesher: self.mesher,
            total_chunks: self.chunks.len(),
            drawn_chunks: self.drawn_chunks,
            total_triangles: self.triangles,
            drawn_triangles: self.drawn_triangles,
            lod_counts: self.lod_counts,
            pending_chunks: self.dirty.len() + self.lod_pending,
            mesh_jobs: self.jobs,
            last_ms_per_chunk: self.last_batch_ms,
            avg_ms_per_chunk: if self.jobs == 0 {
                0.0
            } else {
                (self.job_ms_sum / self.jobs as f64) as f32
            },
            mesh_vram_bytes: self.mesh_bytes,
            msaa_samples: SAMPLES,
            tree_count: tree.total,
            trees_drawn: tree.drawn,
            tree_triangles: tree.triangles,
            tree_vram_bytes: tree.bytes,
            water_chunks: self.waters.len(),
            water_triangles: self.water_triangles_drawn,
            hydro_patches: u64::from(self.water.patches()),
            dynamic_boxes: self.dynamic.total(),
            dynamic_drawn: self.dynamic.drawn(),
            point_lights: self.point_lights.len(),
        }
    }

    /// The renderer draws at the output size; the internal ray-march size is not used.
    pub fn resize(&mut self, _device: &wgpu::Device, _internal_size: (u32, u32)) {}

    /// Sets the size of the surface (re-creates the depth target when it changed).
    pub fn set_output_size(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let size = (size.0.max(1), size.1.max(1));
        if size != self.targets.size {
            self.targets = Self::create_targets(device, size);
            self.water.bind_depth(
                device,
                &self
                    .targets
                    .depth_copy
                    .create_view(&wgpu::TextureViewDescriptor::default()),
            );
        }
    }

    /// Output size in pixels.
    pub fn output_dimensions(&self) -> (u32, u32) {
        self.targets.size
    }

    /// Centre of the streaming window: nearer chunks are meshed first.
    pub fn set_window_centre(&mut self, centre: ChunkPos) {
        self.centre = centre;
    }

    /// Builds the far terrain mesh from the plan height field.
    pub fn set_far_terrain(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        data: &FarTerrainData,
    ) -> Result<(), SmoothError> {
        let (w, h) = data.cells;
        if w < 2 || h < 2 || data.height_m.len() != w * h || data.surface_material.len() != w * h {
            return Err(SmoothError::InvalidFarTerrain(
                "the height field needs at least 2 x 2 cells and matching maps".to_owned(),
            ));
        }
        let far = build_far_mesh(data, &self.table);
        let (vertex, index) = Self::upload_mesh(device, &far.terrain, "smooth far");
        self.far = Some(FarGpu {
            vertex,
            index,
            index_count: far.terrain.indices.len() as u32,
            bytes: Self::mesh_bytes(&far.terrain),
        });
        self.far_water = if far.water.is_empty() {
            None
        } else {
            let (vertex, index) = Self::upload_water(device, &far.water, "smooth far water");
            Some(FarGpu {
                vertex,
                index,
                index_count: far.water.indices.len() as u32,
                bytes: Self::water_mesh_bytes(&far.water),
            })
        };
        Ok(())
    }

    fn mesh_bytes(mesh: &ChunkMesh) -> u64 {
        (mesh.vertices.len() * size_of::<Vertex>() + mesh.indices.len() * 4) as u64
    }

    fn water_mesh_bytes(mesh: &WaterMesh) -> u64 {
        (mesh.vertices.len() * size_of::<crate::mesher::WaterVertex>() + mesh.indices.len() * 4)
            as u64
    }

    fn upload_water(
        device: &wgpu::Device,
        mesh: &WaterMesh,
        label: &str,
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        Self::upload_bytes(
            device,
            bytemuck::cast_slice(&mesh.vertices),
            bytemuck::cast_slice(&mesh.indices),
            label,
        )
    }

    fn upload_mesh(
        device: &wgpu::Device,
        mesh: &ChunkMesh,
        label: &str,
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        Self::upload_bytes(
            device,
            bytemuck::cast_slice(&mesh.vertices),
            bytemuck::cast_slice(&mesh.indices),
            label,
        )
    }

    fn upload_bytes(
        device: &wgpu::Device,
        vertices: &[u8],
        indices: &[u8],
        label: &str,
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        let make = |bytes: &[u8], usage| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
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
        (
            make(vertices, wgpu::BufferUsages::VERTEX),
            make(indices, wgpu::BufferUsages::INDEX),
        )
    }

    // ---- meshing ----

    /// Collects what the world changed and meshes it all (nearest first).
    pub fn sync_world(&mut self, queue: &wgpu::Queue, world: &mut VoxelWorld) -> SyncStats {
        self.sync(queue, world, None)
    }

    /// Like [`SmoothRenderer::sync_world`] but stops after about `budget`; the rest stays queued.
    pub fn sync_world_budgeted(
        &mut self,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        budget: Duration,
    ) -> SyncStats {
        self.sync(queue, world, Some(budget))
    }

    fn sync(
        &mut self,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        budget: Option<Duration>,
    ) -> SyncStats {
        let started = Instant::now();
        for delta in world.take_dirty_chunks(usize::MAX) {
            self.mark_dirty(world, &delta);
        }
        let mut stats = SyncStats::default();
        let cam = self.lod_camera();
        let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        let distance_m = |pos: ChunkPos| {
            let c = (pos.0.as_dvec3() + DVec3::new(0.5, 0.5, 0.5)) * chunk_m;
            ((c.x - cam.x).powi(2) + (c.z - cam.z).powi(2)).sqrt() as f32
        };
        let c = self.centre.0;
        let mut order: Vec<ChunkPos> = self.dirty.iter().copied().collect();
        order.sort_by_key(|p| {
            let (dx, dz) = (i64::from(p.0.x - c.x), i64::from(p.0.z - c.z));
            (dx * dx + dz * dz, *p)
        });
        // New and edited chunks are meshed at their target level right away; behind them come
        // the chunks whose level changed because the camera moved, nearest first, a few per sync.
        let mut jobs: Vec<(ChunkPos, u8)> = order
            .iter()
            .map(|&p| (p, target_lod(distance_m(p), self.known.get(&p).copied())))
            .collect();
        if self.lod_scan_pos != Some(cam) || self.lod_pending > 0 {
            self.lod_scan_pos = Some(cam);
            let mut changes: Vec<(f32, ChunkPos, u8)> = self
                .known
                .iter()
                .filter(|(p, _)| !self.dirty.contains(p))
                .filter_map(|(&p, &lod)| {
                    let d = distance_m(p);
                    let t = target_lod(d, Some(lod));
                    (t != lod).then_some((d, p, t))
                })
                .collect();
            self.lod_pending = changes.len();
            changes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            jobs.extend(
                changes
                    .into_iter()
                    .take(MAX_LOD_REMESHES_PER_FRAME)
                    .map(|(_, p, t)| (p, t)),
            );
        }
        let world: &VoxelWorld = world;
        for batch in jobs.chunks(BATCH) {
            let (table, kind) = (&self.table, self.mesher);
            let results: Vec<MeshJob> = batch
                .par_iter()
                .map(|&(pos, lod)| {
                    if world.slot(pos).is_none() {
                        return (pos, lod, None);
                    }
                    let t = Instant::now();
                    let mesh = mesh_chunk_lod(world, table, pos, kind, lod);
                    let water = mesh_chunk_water_lod(world, table, pos, lod);
                    (
                        pos,
                        lod,
                        Some((mesh, water, t.elapsed().as_secs_f32() * 1000.0)),
                    )
                })
                .collect();
            let mut batch_ms = 0.0;
            let mut meshed = 0u32;
            for (pos, lod, result) in results {
                self.dirty.remove(&pos);
                stats.chunks_examined += 1;
                match result {
                    None => {
                        self.known.remove(&pos);
                        self.drop_chunk(pos);
                    }
                    Some((mesh, water, ms)) => {
                        self.known.insert(pos, lod);
                        self.jobs += 1;
                        self.job_ms_sum += f64::from(ms);
                        batch_ms += ms;
                        meshed += 1;
                        self.store_chunk(queue, pos, &mesh, lod);
                        self.store_water(pos, &water);
                    }
                }
            }
            if meshed > 0 {
                self.last_batch_ms = batch_ms / meshed as f32;
            }
            if budget.is_some_and(|b| started.elapsed() >= b) {
                break;
            }
        }
        self.flush_mask(queue);
        self.last_sync = started.elapsed();
        stats
    }

    /// Camera the level of detail is chosen for: the last rendered one, else the window centre.
    fn lod_camera(&self) -> DVec3 {
        self.last_camera_pos.unwrap_or_else(|| {
            let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
            (self.centre.0.as_dvec3() + DVec3::new(0.5, 0.5, 0.5)) * chunk_m
        })
    }

    /// Class of a chunk stored as one value: 0 gas, 1 solid, 2 liquid (`None` for mixed chunks).
    /// A surface (terrain or water) can only lie between chunks of different classes.
    fn uniform_class(&self, slot: &ChunkSlot) -> Option<u8> {
        match slot {
            ChunkSlot::Uniform(v) => {
                let e = self.table.entry(v.material().index());
                Some(if e.solid {
                    1
                } else if e.liquid {
                    2
                } else {
                    0
                })
            }
            ChunkSlot::Mixed(_) => None,
        }
    }

    /// Whether `pos` and `other` are both single-value chunks of the same solidity (no surface
    /// can lie between them).
    fn same_uniform(&self, world: &VoxelWorld, pos: ChunkPos, other: ChunkPos) -> bool {
        match (world.slot(pos), world.slot(other)) {
            (Some(a), Some(b)) => {
                self.uniform_class(a).is_some() && self.uniform_class(a) == self.uniform_class(b)
            }
            _ => false,
        }
    }

    /// A single-value chunk none of whose neighbours differs: it has no surface to mesh.
    fn is_trivial(&self, world: &VoxelWorld, pos: ChunkPos) -> bool {
        let Some(slot) = world.slot(pos) else {
            return false;
        };
        let Some(solid) = self.uniform_class(slot) else {
            return false;
        };
        (-1..=1).all(|dz| {
            (-1..=1).all(|dy| {
                (-1..=1).all(|dx| {
                    let n = ChunkPos(pos.0 + IVec3::new(dx, dy, dz));
                    world
                        .slot(n)
                        .is_none_or(|ns| self.uniform_class(ns) == Some(solid))
                })
            })
        })
    }

    /// Queues the chunk of a delta and the neighbours whose halo it changes. Chunks that cannot
    /// hold a surface (deep rock, open sky) are not queued.
    fn mark_dirty(&mut self, world: &VoxelWorld, delta: &ChunkDelta) {
        if self.is_trivial(world, delta.pos) {
            self.dirty.remove(&delta.pos);
            self.known.remove(&delta.pos);
            self.drop_chunk(delta.pos);
        } else {
            self.dirty.insert(delta.pos);
        }
        let mut dirs = [[false; 3]; 3];
        for axis in &mut dirs {
            axis[1] = true;
        }
        if delta.structural {
            dirs = [[true; 3]; 3];
        } else {
            for i in 0..64u32 {
                if delta.bricks >> i & 1 == 0 {
                    continue;
                }
                let local = [i % 4, (i / 4) % 4, i / 16];
                for (axis, &l) in local.iter().enumerate() {
                    dirs[axis][0] |= l == 0;
                    dirs[axis][2] |= l == 3;
                }
            }
        }
        for dz in 0..3 {
            for dy in 0..3 {
                for dx in 0..3 {
                    if !(dirs[0][dx] && dirs[1][dy] && dirs[2][dz]) || (dx, dy, dz) == (1, 1, 1) {
                        continue;
                    }
                    let p = ChunkPos(
                        delta.pos.0 + IVec3::new(dx as i32 - 1, dy as i32 - 1, dz as i32 - 1),
                    );
                    if world.slot(p).is_some() && !self.same_uniform(world, delta.pos, p) {
                        self.dirty.insert(p);
                    }
                }
            }
        }
    }

    fn column_index(&self, pos: ChunkPos) -> Option<usize> {
        let (x, z) = (pos.0.x, pos.0.z);
        (x >= 0 && z >= 0 && (x as u32) < self.mask_cols.0 && (z as u32) < self.mask_cols.1)
            .then(|| z as usize * self.mask_cols.0 as usize + x as usize)
    }

    fn bump_column(&mut self, pos: ChunkPos, add: bool) {
        let Some(c) = self.column_index(pos) else {
            return;
        };
        let count = &mut self.column_counts[c];
        *count = if add {
            count.saturating_add(1)
        } else {
            count.saturating_sub(1)
        };
        let (word, bit) = (c / 32, c % 32);
        let was = self.mask_words[word];
        if *count > 0 {
            self.mask_words[word] |= 1 << bit;
        } else {
            self.mask_words[word] &= !(1 << bit);
        }
        self.mask_dirty |= was != self.mask_words[word];
    }

    fn flush_mask(&mut self, queue: &wgpu::Queue) {
        if std::mem::take(&mut self.mask_dirty) {
            queue.write_buffer(&self.mask_buffer, 0, bytemuck::cast_slice(&self.mask_words));
        }
    }

    /// Frees the terrain and water meshes of a chunk.
    fn drop_chunk(&mut self, pos: ChunkPos) {
        self.drop_terrain(pos);
        self.drop_water(pos);
    }

    /// Drops every chunk mesh (terrain and water).
    fn drop_all_meshes(&mut self) {
        let positions: Vec<ChunkPos> = self
            .chunks
            .keys()
            .chain(self.waters.keys())
            .copied()
            .collect();
        for pos in positions {
            self.drop_chunk(pos);
        }
    }

    fn drop_water(&mut self, pos: ChunkPos) {
        if let Some(old) = self.waters.remove(&pos) {
            self.water_bytes -= old.bytes;
            self.free_slots.push(old.slot);
            self.bump_column(pos, false);
        }
    }

    /// Replaces the water surface mesh of a chunk (an empty mesh removes it).
    fn store_water(&mut self, pos: ChunkPos, mesh: &WaterMesh) {
        self.drop_water(pos);
        if mesh.is_empty() {
            return;
        }
        let slot = self.free_slots.pop().unwrap_or_else(|| {
            let s = self.next_slot;
            self.next_slot += 1;
            s
        });
        self.ensure_slot_capacity(slot as usize);
        let (vertex, index) = Self::upload_water(&self.device, mesh, "smooth chunk water");
        let bytes = Self::water_mesh_bytes(mesh);
        self.water_bytes += bytes;
        self.waters.insert(
            pos,
            GpuWater {
                vertex,
                index,
                index_count: mesh.indices.len() as u32,
                bytes,
                slot,
            },
        );
        self.bump_column(pos, true);
    }

    /// Frees a chunk's terrain buffers and slot.
    fn drop_terrain(&mut self, pos: ChunkPos) {
        if let Some(old) = self.chunks.remove(&pos) {
            self.triangles -= u64::from(old.index_count / 3);
            self.mesh_bytes -= old.bytes();
            self.lod_counts[usize::from(old.lod)] -= 1;
            self.free_slots.push(old.slot);
            self.bump_column(pos, false);
        }
    }

    fn store_chunk(&mut self, _queue: &wgpu::Queue, pos: ChunkPos, mesh: &ChunkMesh, lod: u8) {
        self.drop_terrain(pos);
        if mesh.is_empty() {
            return;
        }
        let slot = self.free_slots.pop().unwrap_or_else(|| {
            let s = self.next_slot;
            self.next_slot += 1;
            s
        });
        self.ensure_slot_capacity(slot as usize);
        let (vertex, index) = Self::upload_mesh(&self.device, mesh, "smooth chunk");
        let chunk = GpuChunk {
            vertex,
            index,
            index_count: mesh.indices.len() as u32,
            vertex_count: mesh.vertices.len() as u32,
            slot,
            lod,
        };
        self.lod_counts[usize::from(lod)] += 1;
        self.triangles += u64::from(chunk.index_count / 3);
        self.mesh_bytes += chunk.bytes();
        self.chunks.insert(pos, chunk);
        self.bump_column(pos, true);
    }

    fn ensure_slot_capacity(&mut self, slot: usize) {
        if slot < self.offsets.len() {
            return;
        }
        let capacity = (slot + 1).next_power_of_two();
        self.offsets.resize(capacity, [0.0; 4]);
        self.offsets_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth chunk offsets"),
            size: (capacity * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.frame_bind = Self::make_frame_bind(
            &self.device,
            &self.frame_bgl,
            &self.frame_buffer,
            &self.offsets_buffer,
            &self.mask_buffer,
            &self.shadow_array_view,
            &self.shadow_sampler,
        );
        self.offsets_bind =
            Self::make_offsets_bind(&self.device, &self.offsets_bgl, &self.offsets_buffer);
    }

    // ---- frame ----

    /// Total GPU memory held in bytes (meshes, shadow maps, targets).
    pub fn gpu_bytes(&self) -> u64 {
        let pixels = u64::from(self.targets.size.0) * u64::from(self.targets.size.1);
        let shadow = u64::from(SHADOW_SIZE) * u64::from(SHADOW_SIZE) * 4 * CASCADES as u64;
        self.mesh_bytes
            + self.water_bytes
            + self.far.as_ref().map_or(0, |f| f.bytes)
            + self.far_water.as_ref().map_or(0, |f| f.bytes)
            + self.dynamic.bytes()
            + self.trees.stats().bytes
            + shadow
            + pixels * u64::from(SAMPLES) * 4
            + pixels * 4
    }

    /// Latest completed GPU timings (`total_ms` is the whole frame; the other fields are the
    /// three shadow cascades and the remainder, the main pass).
    pub fn gpu_timings(&self) -> Option<GpuTimings> {
        self.timer.as_ref().and_then(GpuTimer::latest)
    }

    /// Drains GPU timings completed since the last call.
    pub fn drain_gpu_timings(&mut self) -> Vec<GpuTimings> {
        self.timer
            .as_mut()
            .map(GpuTimer::drain_fresh)
            .unwrap_or_default()
    }

    /// Waits for the GPU and drains all outstanding timings.
    pub fn flush_gpu_timings(&mut self, device: &wgpu::Device) -> Vec<GpuTimings> {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(timer) = self.timer.as_mut() {
            timer.after_submit(device);
        }
        self.drain_gpu_timings()
    }

    /// Call after the frame's command buffer was submitted.
    pub fn end_frame(&mut self, device: &wgpu::Device) {
        if let Some(timer) = self.timer.as_mut() {
            timer.after_submit(device);
        }
    }

    fn build_cascades(
        cam: DVec3,
        forward: Vec3,
        tan_y: f32,
        aspect: f32,
        sun: Vec3,
    ) -> [Cascade; CASCADES] {
        let lz = sun.as_dvec3().normalize_or(DVec3::Y);
        let mut lx = DVec3::Y.cross(lz);
        if lx.length_squared() < 1.0e-8 {
            lx = DVec3::X.cross(lz);
        }
        let lx = lx.normalize();
        let ly = lz.cross(lx);
        let q = f64::from(tan_y * tan_y * (1.0 + aspect * aspect));
        let mut starts = [NEAR_M, SPLITS_M[0], SPLITS_M[1]];
        std::array::from_fn(|i| {
            let (n, f) = (f64::from(starts[i]), f64::from(SPLITS_M[i]));
            starts[i] = n as f32;
            // Bounding sphere of the slice: stable under camera rotation, so no shimmering.
            let z = ((q + 1.0) * (f + n) * 0.5).min(f);
            let radius = ((q * f * f + (f - z) * (f - z)).sqrt() * 16.0).ceil() / 16.0;
            let texel = 2.0 * radius / f64::from(SHADOW_SIZE);
            let centre = cam + forward.as_dvec3() * z;
            let (cx, cy, cz) = (lx.dot(centre), ly.dot(centre), lz.dot(centre));
            // Snap the centre to whole texels in light space.
            let (sx, sy) = ((cx / texel).round() * texel, (cy / texel).round() * texel);
            let (ox, oy, oz) = (lx.dot(cam) - sx, ly.dot(cam) - sy, lz.dot(cam) - cz);
            let zmax = radius + f64::from(CASTER_REACH_M);
            let zr = zmax + radius;
            let m = Mat4::from_cols(
                Vec4::new(
                    (lx.x / radius) as f32,
                    (ly.x / radius) as f32,
                    (-lz.x / zr) as f32,
                    0.0,
                ),
                Vec4::new(
                    (lx.y / radius) as f32,
                    (ly.y / radius) as f32,
                    (-lz.y / zr) as f32,
                    0.0,
                ),
                Vec4::new(
                    (lx.z / radius) as f32,
                    (ly.z / radius) as f32,
                    (-lz.z / zr) as f32,
                    0.0,
                ),
                Vec4::new(
                    (ox / radius) as f32,
                    (oy / radius) as f32,
                    ((zmax - oz) / zr) as f32,
                    1.0,
                ),
            );
            Cascade {
                view_proj: m,
                texel_m: texel as f32,
                depth_range_m: zr as f32,
            }
        })
    }

    /// Writes the frame uniforms and chooses what every pass draws.
    fn prepare(&mut self, queue: &wgpu::Queue, camera: &CameraView, settings: &RenderSettings) {
        let (w, h) = self.targets.size;
        let aspect = w as f32 / h as f32;
        let forward = camera.forward.normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward);
        let tan_y = (settings.fov_y_deg.to_radians() * 0.5).tan();
        let sun = settings.sun_direction();
        // Right-handed view looking down -z, then a reverse-Z projection with an infinite far plane.
        let view = Mat4::from_cols(
            Vec4::new(right.x, up.x, -forward.x, 0.0),
            Vec4::new(right.y, up.y, -forward.y, 0.0),
            Vec4::new(right.z, up.z, -forward.z, 0.0),
            Vec4::W,
        );
        let focal = 1.0 / tan_y;
        let proj = Mat4::from_cols(
            Vec4::new(focal / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, focal, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, NEAR_M, 0.0),
        );
        let view_proj = proj * view;
        let cascades = Self::build_cascades(camera.position_m, forward, tan_y, aspect, sun);

        let cam = camera.position_m;
        let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        // Camera-relative chunk offsets (the f64 subtraction keeps far-away worlds jitter free).
        self.offsets[0] = [(-cam.x) as f32, (-cam.y) as f32, (-cam.z) as f32, 1.0];
        self.last_camera_pos = Some(cam);
        let mut rel_min: Vec<(ChunkPos, Vec3, u8)> = Vec::with_capacity(self.chunks.len());
        for (pos, chunk) in &self.chunks {
            let o = (pos.0.as_dvec3() * chunk_m - cam).as_vec3();
            self.offsets[chunk.slot as usize] = [o.x, o.y, o.z, 0.0];
            rel_min.push((*pos, o, chunk.lod));
        }
        let mut water_rel: Vec<(ChunkPos, Vec3)> = Vec::with_capacity(self.waters.len());
        for (pos, w) in &self.waters {
            let o = (pos.0.as_dvec3() * chunk_m - cam).as_vec3();
            self.offsets[w.slot as usize] = [o.x, o.y, o.z, 0.0];
            water_rel.push((*pos, o));
        }
        queue.write_buffer(&self.offsets_buffer, 0, bytemuck::cast_slice(&self.offsets));

        // Cull every chunk box against the camera frustum and each cascade's ortho box.
        let main_frustum = Frustum::from_view_proj(view_proj);
        let cascade_frustums = cascades.map(|c| Frustum::from_view_proj(c.view_proj));
        let mut draw = FrameDraw::default();
        let (mut drawn_chunks, mut drawn_triangles) = (0usize, 0u64);
        for &(pos, o, lod) in &rel_min {
            let margin = Vec3::splat(chunk_margin_m(lod));
            let (min, max) = (o - margin, o + Vec3::splat(chunk_m as f32) + margin);
            if main_frustum.intersects_aabb(min, max) {
                draw.main.push(pos);
                drawn_chunks += 1;
                if let Some(c) = self.chunks.get(&pos) {
                    drawn_triangles += u64::from(c.index_count / 3);
                }
            }
            for (f, list) in cascade_frustums.iter().zip(draw.shadow.iter_mut()) {
                if f.intersects_aabb(min, max) {
                    list.push(pos);
                }
            }
        }
        // Chunk water surfaces: the main frustum only (water casts no shadow).
        let mut water_triangles = 0u64;
        for &(pos, o) in &water_rel {
            let (min, max) = (o - Vec3::splat(0.1), o + Vec3::splat(chunk_m as f32 + 0.1));
            if main_frustum.intersects_aabb(min, max) {
                draw.water.push(pos);
                if let Some(w) = self.waters.get(&pos) {
                    water_triangles += u64::from(w.index_count / 3);
                }
            }
        }
        self.drawn_chunks = drawn_chunks;
        self.drawn_triangles = drawn_triangles;
        self.draw = draw;
        self.trees
            .prepare(&self.device, queue, cam, &main_frustum, &cascade_frustums);
        self.dynamic.prepare(
            &self.device,
            queue,
            cam,
            &self.table,
            &main_frustum,
            &cascade_frustums[..dynamic::SHADOW_CASCADES],
        );
        self.water.prepare(queue, cam);
        if let Some(f) = &self.far_water {
            water_triangles += u64::from(f.index_count / 3);
        }
        water_triangles += 2 * u64::from(self.water.patches());
        self.water_triangles_drawn = water_triangles;
        self.water_active = !self.draw.water.is_empty()
            || self.far_water.is_some()
            || (self.water.has_grid() && self.water.patches() > 0);

        let mut shadow_vp = [[[0.0f32; 4]; 4]; CASCADES];
        let mut cascade_info = [[0.0f32; 4]; CASCADES];
        for (i, c) in cascades.iter().enumerate() {
            shadow_vp[i] = c.view_proj.to_cols_array_2d();
            cascade_info[i] = [SPLITS_M[i], c.texel_m, c.depth_range_m, 0.0];
            queue.write_buffer(
                &self.cascade_buffers[i],
                0,
                bytemuck::cast_slice(&c.view_proj.to_cols_array()),
            );
        }
        let view_mode = match settings.view_mode {
            ViewMode::Lit => 0,
            ViewMode::Albedo => 1,
            ViewMode::Normals => 2,
            ViewMode::AoOnly => 3,
            ViewMode::Steps => 4,
        };
        let mut lights = [[0.0f32; 4]; 2 * MAX_POINT_LIGHTS];
        for (i, l) in self.point_lights.iter().enumerate() {
            let rel = (DVec3::from_array(l.position_m) - cam).as_vec3();
            lights[2 * i] = [rel.x, rel.y, rel.z, l.radius_m];
            lights[2 * i + 1] = [
                l.color[0] * l.intensity,
                l.color[1] * l.intensity,
                l.color[2] * l.intensity,
                l.flicker.clamp(0.0, 1.0),
            ];
        }
        let uniform = FrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            shadow_vp,
            cascade: cascade_info,
            cam_pos: [cam.x as f32, cam.y as f32, cam.z as f32, 0.0],
            sun: [
                sun.x,
                sun.y,
                sun.z,
                settings.sun_intensity * smoothstep(-0.02, 0.05, sun.y),
            ],
            cam_fwd: [forward.x, forward.y, forward.z, tan_y],
            cam_right: [right.x, right.y, right.z, aspect],
            cam_up: [up.x, up.y, up.z, 0.0],
            params: [
                settings.exposure,
                settings.fog_density_per_m,
                settings.ambient,
                smoothstep(-0.15, 0.12, sun.y),
            ],
            misc: [
                view_mode,
                u32::from(self.format.is_srgb()),
                self.mask_cols.0,
                self.mask_cols.1,
            ],
            extra: [self.water.state().time_s, self.water.state().rain, 0.0, 0.0],
            lights_info: [self.point_lights.len() as u32, 0, 0, 0],
            lights,
        };
        queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&uniform));
        self.last_view = Some((*camera, *settings));
    }

    /// Records the shadow cascades and the main pass into `encoder`, resolving into `target`
    /// (cleared and fully overwritten). `target` must have the format given at creation and the
    /// size given to [`SmoothRenderer::set_output_size`].
    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &CameraView,
        settings: &RenderSettings,
    ) {
        self.prepare(queue, camera, settings);
        self.encode(encoder, target, true);
        if let Some(timer) = self.timer.as_mut() {
            timer.record(encoder, false);
        }
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, timed: bool) {
        let stamps = |begin: u32, end: u32| {
            self.timer
                .as_ref()
                .filter(|_| timed)
                .map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.query_set,
                    beginning_of_pass_write_index: Some(begin),
                    end_of_pass_write_index: Some(end),
                })
        };
        for (i, view) in self.shadow_layer_views.iter().enumerate() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smooth shadow cascade"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: stamps(2 * i as u32, 2 * i as u32 + 1),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.cascade_binds[i], &[]);
            pass.set_bind_group(1, &self.offsets_bind, &[]);
            // The far terrain only casts from the last cascade (it lies 1 m under the voxels).
            if i == CASCADES - 1
                && let Some(far) = &self.far
            {
                pass.set_vertex_buffer(0, far.vertex.slice(..));
                pass.set_index_buffer(far.index.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..far.index_count, 0, 0..1);
            }
            for pos in &self.draw.shadow[i] {
                if let Some(c) = self.chunks.get(pos) {
                    pass.set_vertex_buffer(0, c.vertex.slice(..));
                    pass.set_index_buffer(c.index.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..c.index_count, 0, c.slot..c.slot + 1);
                }
            }
            self.trees.draw_shadow(&mut pass, i, &self.cascade_binds[i]);
            self.dynamic
                .draw_shadow(&mut pass, i, &self.cascade_binds[i]);
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth main"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.targets.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    // Kept only when the water pass reads it back.
                    store: if self.water_active {
                        wgpu::StoreOp::Store
                    } else {
                        wgpu::StoreOp::Discard
                    },
                }),
                stencil_ops: None,
            }),
            timestamp_writes: stamps(6, 7),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.frame_bind, &[]);
        pass.set_pipeline(&self.sky_pipeline);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&self.terrain_pipeline);
        if let Some(far) = &self.far {
            pass.set_vertex_buffer(0, far.vertex.slice(..));
            pass.set_index_buffer(far.index.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..far.index_count, 0, 0..1);
        }
        for pos in &self.draw.main {
            if let Some(c) = self.chunks.get(pos) {
                pass.set_vertex_buffer(0, c.vertex.slice(..));
                pass.set_index_buffer(c.index.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..c.index_count, 0, c.slot..c.slot + 1);
            }
        }
        self.trees.draw_main(&mut pass, &self.frame_bind);
        self.dynamic.draw_main(&mut pass, &self.frame_bind);
        drop(pass);
        if self.water_active {
            self.encode_water(encoder, target);
        }
    }

    /// The transparent water pass: copies the opaque depth so the shader can measure the water
    /// column, then draws far water, chunk water and the hydro grid over the finished frame.
    fn encode_water(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let (w, h) = self.targets.size;
        encoder.copy_texture_to_texture(
            self.targets.depth_texture.as_image_copy(),
            self.targets.depth_copy.as_image_copy(),
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth water"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.targets.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.water.begin_meshes(&mut pass, &self.frame_bind);
        // The far water is instance 0 of the offsets (camera relative, flag 1).
        if let Some(far) = &self.far_water {
            pass.set_vertex_buffer(0, far.vertex.slice(..));
            pass.set_index_buffer(far.index.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..far.index_count, 0, 0..1);
        }
        for pos in &self.draw.water {
            if let Some(wt) = self.waters.get(pos) {
                pass.set_vertex_buffer(0, wt.vertex.slice(..));
                pass.set_index_buffer(wt.index.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..wt.index_count, 0, wt.slot..wt.slot + 1);
            }
        }
        self.water.draw_hydro(&mut pass, &self.frame_bind);
    }

    /// Re-renders the last frame offscreen and returns it as tightly packed RGBA8 with sRGB
    /// encoding, exactly what the surface shows. Blocking; for screenshots and tests. Returns
    /// `(width, height, pixels)`.
    pub fn read_lit_image_srgb8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<u8>) {
        let (w, h) = self.targets.size;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth readback"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smooth readback"),
        });
        if self.last_view.is_some() {
            self.encode(&mut encoder, &view, false);
        }
        let padded = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth readback"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = buffer.slice(..).get_mapped_range();
        let bgra = matches!(
            self.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for row in data.chunks(padded as usize) {
            for px in row[..(w * 4) as usize].chunks_exact(4) {
                let (r, b) = if bgra { (px[2], px[0]) } else { (px[0], px[2]) };
                rgba.extend_from_slice(&[r, px[1], b, 255]);
            }
        }
        (w, h, rgba)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_core::ids::MaterialId;
    use cw_voxel::{Voxel, VoxelBounds};

    #[test]
    fn lod_follows_distance_with_hysteresis() {
        for (d, lod) in [
            (0.0, 0),
            (35.9, 0),
            (36.0, 1),
            (75.9, 1),
            (76.0, 2),
            (131.9, 2),
            (132.0, 3),
            (900.0, 3),
        ] {
            assert_eq!(target_lod(d, None), lod, "fresh chunk at {d} m");
        }
        // Already meshed chunks hold their level inside the +-8 m band around each threshold.
        assert_eq!(target_lod(43.0, Some(0)), 0);
        assert_eq!(target_lod(44.0, Some(0)), 1);
        assert_eq!(target_lod(29.0, Some(1)), 1);
        assert_eq!(target_lod(27.9, Some(1)), 0);
        assert_eq!(target_lod(139.0, Some(2)), 2);
        assert_eq!(target_lod(140.0, Some(2)), 3);
        assert_eq!(target_lod(125.0, Some(3)), 3);
        assert_eq!(target_lod(123.0, Some(3)), 2);
        // A big jump skips levels.
        assert_eq!(target_lod(300.0, Some(0)), 3);
        assert_eq!(target_lod(0.0, Some(3)), 0);
    }

    #[test]
    fn shaders_validate() {
        for (name, src) in [
            ("terrain", TERRAIN_WGSL),
            ("shadow", SHADOW_WGSL),
            ("trees", crate::trees::main_wgsl(TERRAIN_WGSL).as_str()),
            ("water", crate::water::water_wgsl().as_str()),
        ] {
            let module =
                naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {e}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }

    /// Renders a rock slab with a block on it and checks the picture (skipped without a GPU).
    #[test]
    fn renders_a_world_offscreen() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let rock = registry
            .iter()
            .find(|(_, m)| {
                matches!(m.phase, cw_data::Phase::Solid)
                    && m.detail.micro_shape == cw_data::MicroShape::None
            })
            .map(|(id, _)| id)
            .expect("a solid material");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 96, 160),
        ));
        for z in 0..5 {
            for y in 0..3 {
                for x in 0..5 {
                    world.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        let v = Voxel::from_material(rock);
        world.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(160, 40, 160), v);
        world.fill_box(VoxelPos::new(70, 40, 70), VoxelPos::new(90, 60, 90), v);
        let _ = MaterialId(0);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let size = (320, 200);
        let mut renderer = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            format,
            &mut world,
            &registry,
            size,
            MesherKind::DualContouring,
        );
        renderer.set_output_size(&gpu.device, size);
        renderer.sync_world(&gpu.queue, &mut world);
        let stats = renderer.stats();
        assert!(
            stats.total_chunks > 0 && stats.total_triangles > 0,
            "{stats:?}"
        );
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test target"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let camera = CameraView {
            position_m: DVec3::new(8.0, 9.0, 2.0),
            forward: Vec3::new(0.0, -0.3, 1.0).normalize(),
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        renderer.render(
            &gpu.queue,
            &mut encoder,
            &view,
            &camera,
            &RenderSettings::default(),
        );
        gpu.queue.submit(Some(encoder.finish()));
        renderer.end_frame(&gpu.device);
        let (w, h, rgba) = renderer.read_lit_image_srgb8(&gpu.device, &gpu.queue);
        assert_eq!((w, h), size);
        let px = |x: u32, y: u32| {
            let i = ((y * w + x) * 4) as usize;
            [
                i32::from(rgba[i]),
                i32::from(rgba[i + 1]),
                i32::from(rgba[i + 2]),
            ]
        };
        let (sky, ground) = (px(w / 2, 4), px(w / 2, h - 4));
        assert!(sky[2] - sky[0] > 25, "the sky is blue: {sky:?}");
        assert!(ground[2] - ground[0] < 15, "rock is not blue: {ground:?}");
        assert!(
            ground.iter().sum::<i32>() > 30,
            "the ground is lit: {ground:?}"
        );
    }

    /// Renders a rock slab with a pool, a box and a point light and checks that every Stage 3A
    /// feature changes the picture where it should (skipped without a GPU).
    #[test]
    fn renders_water_boxes_and_lights_offscreen() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let phase = |p: cw_data::Phase| {
            registry
                .iter()
                .find(|(_, m)| {
                    m.phase == p
                        && (p != cw_data::Phase::Solid
                            || m.detail.micro_shape == cw_data::MicroShape::None)
                })
                .map(|(id, _)| id)
                .expect("a material of the phase")
        };
        let (rock, water) = (phase(cw_data::Phase::Solid), phase(cw_data::Phase::Liquid));
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 96, 160),
        ));
        for z in 0..5 {
            for y in 0..3 {
                for x in 0..5 {
                    world.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 40, 160),
            Voxel::from_material(rock),
        );
        // A 5 m deep pool in the middle of the slab.
        world.fill_box(
            VoxelPos::new(40, 0, 40),
            VoxelPos::new(120, 40, 120),
            Voxel::from_material(water),
        );
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let size = (320, 200);
        let mut renderer = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            format,
            &mut world,
            &registry,
            size,
            MesherKind::SurfaceNets,
        );
        renderer.set_output_size(&gpu.device, size);
        renderer.sync_world(&gpu.queue, &mut world);
        assert!(renderer.stats().water_chunks > 0, "{:?}", renderer.stats());
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test target"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let camera = CameraView {
            position_m: DVec3::new(8.0, 9.0, 2.0),
            forward: Vec3::new(0.0, -0.45, 1.0).normalize(),
        };
        let frame = |renderer: &mut SmoothRenderer| {
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            renderer.render(
                &gpu.queue,
                &mut encoder,
                &view,
                &camera,
                &RenderSettings::default(),
            );
            gpu.queue.submit(Some(encoder.finish()));
            renderer.end_frame(&gpu.device);
            renderer.read_lit_image_srgb8(&gpu.device, &gpu.queue).2
        };
        let px = |rgba: &[u8], x: u32, y: u32| {
            let i = ((y * size.0 + x) * 4) as usize;
            [
                i32::from(rgba[i]),
                i32::from(rgba[i + 1]),
                i32::from(rgba[i + 2]),
            ]
        };
        let diff = |a: [i32; 3], b: [i32; 3]| (0..3).map(|k| (a[k] - b[k]).abs()).sum::<i32>();
        let base = frame(&mut renderer);
        let stats = renderer.stats();
        assert!(stats.water_triangles > 0, "{stats:?}");
        // The pool is water: bluer than the dry rock slab beside it, and not opaque rock.
        let pool = px(&base, size.0 / 2, size.1 - 40);
        assert!(pool[2] > pool[0], "water looks blue-ish: {pool:?}");

        // A box standing on the slab.
        renderer.set_dynamic_boxes(
            &gpu.device,
            &[DynamicBox::new(
                DVec3::new(8.0, 8.3, 8.0),
                Vec3::splat(0.6),
                cw_core::glam::Quat::IDENTITY,
                rock,
                7,
            )],
            0.016,
        );
        let boxed = frame(&mut renderer);
        let stats = renderer.stats();
        assert_eq!(
            (stats.dynamic_boxes, stats.dynamic_drawn),
            (1, 1),
            "{stats:?}"
        );
        let changed = (0..size.0)
            .flat_map(|x| (0..size.1).map(move |y| (x, y)))
            .filter(|&(x, y)| diff(px(&base, x, y), px(&boxed, x, y)) > 12)
            .count();
        assert!(changed > 50, "the box is visible: {changed} pixels changed");

        // A fire next to it lights the slab.
        renderer.set_point_lights(&[PointLight {
            position_m: [8.0, 8.5, 6.0],
            radius_m: 6.0,
            color: [1.0, 0.45, 0.10],
            intensity: 4.0,
            flicker: 0.0,
        }]);
        let lit = frame(&mut renderer);
        assert_eq!(renderer.stats().point_lights, 1);
        let brighter = (0..size.0)
            .flat_map(|x| (0..size.1).map(move |y| (x, y)))
            .filter(|&(x, y)| {
                let (a, b) = (px(&boxed, x, y), px(&lit, x, y));
                b[0] > a[0] + 10 && b[0] - a[0] > b[2] - a[2]
            })
            .count();
        assert!(
            brighter > 50,
            "the fire lights the ground: {brighter} pixels"
        );
    }
}
