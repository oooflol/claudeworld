//! The ray-marching renderer: owns the pipelines, the internal-resolution targets and the world
//! uploader, and records the compute passes plus the final upscaling pass.

use crate::dynamic::{DYN_DEPTH_FORMAT, DynamicBox, DynamicPass, TARGET_FORMAT_MOTION};
use crate::error::RenderError;
use crate::far::FarTerrainData;
use crate::shaders;
use crate::smoke::{DEFAULT_SWEEP_PHASES, SmokeGrid, SmokeMode, SmokePass, ViewBasis};
use crate::timing::{GpuTimer, GpuTimings};
use crate::uniforms::{
    FrameUniform, LightBlockUniform, MAX_POINT_LIGHTS, PointLight, PointLightGpu,
};
use crate::uploader::{SyncStats, WindowConfig, WorldUploader};
use crate::water::{WaterGrid, WaterPass, WaterState};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::{DVec3, Mat4, Vec3, Vec4};
use cw_data::MaterialRegistry;
use cw_voxel::VoxelWorld;
use std::time::Duration;

const WORKGROUP_X: u32 = 8;
const WORKGROUP_Y: u32 = 8;
const TARGET_FORMAT_DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const TARGET_FORMAT_VOXEL: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Sint;
const TARGET_FORMAT_STEPS: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
pub(crate) const TARGET_FORMAT_COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Smoke march result at reduced resolution: rgb in-scattered radiance (HDR), a = transmittance.
pub(crate) const TARGET_FORMAT_SMOKE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Distance (m) at which the smoke march of a texel ended (the nearest surface it stands for).
pub(crate) const TARGET_FORMAT_SMOKE_DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// Sun visibility texture: x visibility, y depth, z normal code (all exact enough in f16).
const TARGET_FORMAT_SHADOW: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// TAA history: rgb tonemapped colour, a = hit distance in metres.
const TARGET_FORMAT_HISTORY: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Length of the Halton jitter sequence in frames.
const TAA_JITTER_PERIOD: u32 = 16;
/// Camera movement per frame (metres) beyond which the history is discarded (teleport).
const CAMERA_CUT_DISTANCE_M: f64 = 25.0;
/// Cosine of the view-direction change per frame beyond which the history is discarded.
const CAMERA_CUT_COS_ANGLE: f32 = 0.5;
/// Bytes per internal pixel over all internal targets (depth 4, voxel 16, steps 4, shadow 8,
/// colour 8, depth copy 4, motion 8, box depth 4, smoke colour 8, smoke march 3).
const TARGET_BYTES_PER_INTERNAL_PIXEL: u64 = 67;
/// Bytes per output pixel (two history textures of 8 bytes).
const TARGET_BYTES_PER_OUTPUT_PIXEL: u64 = 16;

/// What the lighting pass shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewMode {
    /// Fully lit.
    #[default]
    Lit,
    /// Albedo only (with per-voxel jitter).
    Albedo,
    /// Face normals.
    Normals,
    /// Ambient occlusion only.
    AoOnly,
    /// Traversal step-count heat map.
    Steps,
}

impl ViewMode {
    /// All modes in UI order.
    pub const ALL: [ViewMode; 5] = [
        ViewMode::Lit,
        ViewMode::Albedo,
        ViewMode::Normals,
        ViewMode::AoOnly,
        ViewMode::Steps,
    ];

    /// Display name.
    pub fn label(self) -> &'static str {
        match self {
            ViewMode::Lit => "lit",
            ViewMode::Albedo => "albedo",
            ViewMode::Normals => "normals",
            ViewMode::AoOnly => "ao only",
            ViewMode::Steps => "step count",
        }
    }

    /// Parses a CLI name (`lit`, `albedo`, `normals`, `ao`, `steps`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "lit" => Some(ViewMode::Lit),
            "albedo" => Some(ViewMode::Albedo),
            "normals" => Some(ViewMode::Normals),
            "ao" => Some(ViewMode::AoOnly),
            "steps" => Some(ViewMode::Steps),
            _ => None,
        }
    }

    fn shader_value(self) -> u32 {
        match self {
            ViewMode::Lit => 0,
            ViewMode::Albedo => 1,
            ViewMode::Normals => 2,
            ViewMode::AoOnly => 3,
            ViewMode::Steps => 4,
        }
    }
}

/// User-adjustable render parameters.
#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    /// Internal resolution as a fraction of the window's physical size (0.25 to 1.0).
    pub render_scale: f32,
    /// Debug view.
    pub view_mode: ViewMode,
    /// Sun azimuth in degrees (0 = towards +z, 90 = towards +x).
    pub sun_azimuth_deg: f32,
    /// Sun elevation above the horizon in degrees.
    pub sun_elevation_deg: f32,
    /// Sun intensity multiplier.
    pub sun_intensity: f32,
    /// Vertical field of view in degrees.
    pub fov_y_deg: f32,
    /// Linear exposure before tonemapping.
    pub exposure: f32,
    /// Fog density in 1/metre.
    pub fog_density_per_m: f32,
    /// How strongly AO darkens ambient light (0 to 1).
    pub ao_strength: f32,
    /// Sky ambient light multiplier.
    pub ambient: f32,
    /// Distance beyond which mixed bricks render as one 0.8 m voxel (metres).
    pub lod_distance_m: f32,
    /// Width of the dithered LOD transition band (metres).
    pub lod_fade_m: f32,
    /// Distance beyond which mixed bricks are traced as 2 x 2 x 2-voxel cells (metres); the
    /// switch is dithered over `lod_mid_fade_m`. Set above `lod_distance_m` to disable.
    pub lod_mid_distance_m: f32,
    /// Width of the dithered full-detail to mid-LOD transition band (metres).
    pub lod_mid_fade_m: f32,
    /// Distance beyond which shadow rays use coarse bricks (metres).
    pub shadow_lod_distance_m: f32,
    /// Temporal anti-aliasing / upscaling (sub-pixel jitter plus history resolve).
    pub taa: bool,
    /// Fraction of the history kept per frame when it is valid (0 to 0.98).
    pub taa_history_weight: f32,
    /// Smooth renderer: resolve, tone map and sharpen in one compute pass (`--set taa_fused=1`).
    /// Off by default: on Apple TBDR GPUs the `f16` + `textureGather` two-pass fragment path keeps
    /// lossless framebuffer compression on history/display and avoids the CAS apron re-resolve.
    pub taa_fused: bool,
    /// Trace sun shadows at half the internal resolution (depth-aware upsample).
    pub shadow_half_res: bool,
    /// Checkerboard primary rays: half of the pixels are traced each frame (alternating), the
    /// other half copy the depth-consistent neighbour of their 8 x 8 tile; the temporal resolve
    /// accumulates the rest. Needs `taa`.
    pub checkerboard: bool,
    /// Draw the smooth surface of the hydro grid water (see [`Renderer::set_water_grid`]). Off
    /// shows the voxel ground only (a debugging and benchmarking switch).
    pub water: bool,
    /// Draw the smoke (and the debug field) of the atmosphere window bound with
    /// [`Renderer::set_smoke_grid`]. Off draws none (a benchmarking switch).
    pub smoke: bool,
    /// Frames a full sweep of the smoke over the atmosphere window takes (1 refreshes all of it
    /// every frame; the default spreads the cost).
    pub smoke_sweep_phases: u32,
    /// Look prototype: 0 baseline, 1 clean voxels + rich lighting, 2 = 1 plus crisp 2.5 cm micro-texels.
    pub look_mode: u32,
    /// Draw plant voxels (grass, leaves, flowers, berries) as procedural 1 cm geometry within
    /// about 25 m of the camera. Render only; costs no voxel memory.
    pub micro_voxels: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            render_scale: 0.5,
            view_mode: ViewMode::Lit,
            sun_azimuth_deg: 215.0,
            sun_elevation_deg: 38.0,
            sun_intensity: 3.2,
            fov_y_deg: 70.0,
            exposure: 1.6,
            fog_density_per_m: 1.0 / 700.0,
            ao_strength: 0.85,
            ambient: 0.9,
            lod_distance_m: 72.0,
            lod_fade_m: 24.0,
            lod_mid_distance_m: 24.0,
            lod_mid_fade_m: 12.0,
            shadow_lod_distance_m: 48.0,
            taa: true,
            taa_history_weight: 0.9,
            taa_fused: false,
            shadow_half_res: false,
            checkerboard: true,
            water: true,
            smoke: true,
            smoke_sweep_phases: DEFAULT_SWEEP_PHASES,
            look_mode: 2,
            micro_voxels: true,
        }
    }
}

impl RenderSettings {
    /// Unit vector pointing from the surface towards the sun.
    pub fn sun_direction(&self) -> Vec3 {
        let (az, el) = (
            self.sun_azimuth_deg.to_radians(),
            self.sun_elevation_deg.to_radians(),
        );
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize()
    }
}

/// Camera pose in world metres.
#[derive(Clone, Copy, Debug)]
pub struct CameraView {
    /// Eye position in world metres.
    pub position_m: DVec3,
    /// Unit view direction.
    pub forward: Vec3,
}

struct Layouts {
    primary: wgpu::BindGroupLayout,
    far: wgpu::BindGroupLayout,
    shadow: wgpu::BindGroupLayout,
    lighting: wgpu::BindGroupLayout,
    taa: wgpu::BindGroupLayout,
}

struct Targets {
    /// Internal (ray) resolution.
    width: u32,
    height: u32,
    /// Output (history / swapchain) resolution.
    out_width: u32,
    out_height: u32,
    depth: wgpu::Texture,
    voxel: wgpu::Texture,
    steps: wgpu::Texture,
    _shadow: wgpu::Texture,
    _color: wgpu::Texture,
    /// Dynamic box pass: copy of `depth` taken before the pass (terrain depth test).
    depth_copy: wgpu::Texture,
    depth_copy_view: wgpu::TextureView,
    /// Dynamic box pass: motion of boxes since the previous frame (read by the TAA resolve).
    motion_view: wgpu::TextureView,
    /// Dynamic box pass: depth attachment ordering boxes against each other.
    box_depth_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    voxel_view: wgpu::TextureView,
    history: [wgpu::Texture; 2],
    history_views: [wgpu::TextureView; 2],
    primary_bind: wgpu::BindGroup,
    far_bind: wgpu::BindGroup,
    shadow_bind: wgpu::BindGroup,
    lighting_bind: wgpu::BindGroup,
    /// `taa_bind[i]` reads `history[i]`; the pass renders into `history[1 - i]`.
    taa_bind: [wgpu::BindGroup; 2],
    /// The same, reading the lit image with the smoke composited over it.
    taa_bind_smoke: [wgpu::BindGroup; 2],
    _smoke: wgpu::Texture,
    _smoke_depth: wgpu::Texture,
    _color_smoke: wgpu::Texture,
    smoke_march_bind: wgpu::BindGroup,
    smoke_composite_bind: wgpu::BindGroup,
}

/// Camera state of the previous frame, used for temporal reprojection.
#[derive(Clone, Copy)]
struct PrevFrame {
    position_m: DVec3,
    forward: Vec3,
    /// Camera-relative position in voxels to clip space (see `FrameUniform::prev_view_proj`).
    view_proj: Mat4,
}

mod reload;

/// Brick-map ray marcher.
pub struct Renderer {
    uploader: WorldUploader,
    frame_buffer: wgpu::Buffer,
    scene_bgl: wgpu::BindGroupLayout,
    scene_bind: wgpu::BindGroup,
    /// Stand-in for the far terrain bindings until a far terrain is set.
    placeholder_buffer: wgpu::Buffer,
    /// The micro-voxel template table (`crate::micro`), bound at 9 of the scene group.
    micro_buffer: wgpu::Buffer,
    /// Local emissive point lights (`LightBlockUniform`), bound at 5 of the lighting group.
    lights_buffer: wgpu::Buffer,
    point_lights: Vec<PointLight>,
    layouts: Layouts,
    primary_pipeline: wgpu::ComputePipeline,
    far_pipeline: wgpu::ComputePipeline,
    shadow_pipeline: wgpu::ComputePipeline,
    lighting_pipeline: wgpu::ComputePipeline,
    taa_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    targets: Targets,
    timer: Option<GpuTimer>,
    frame_index: u32,
    /// Which history texture holds the latest resolved frame.
    history_index: usize,
    /// Whether the history holds a usable previous frame.
    history_valid: bool,
    prev: Option<PrevFrame>,
    dynamic: DynamicPass,
    water: WaterPass,
    water_grid: Option<WaterGrid>,
    water_state: WaterState,
    smoke: SmokePass,
    /// The smoke passes ran in the last recorded frame.
    smoke_drawn: bool,
}

fn storage_buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_texture_rw_entry(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::ReadWrite,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn storage_texture_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampled_texture_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn create_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    create_target_with(
        device,
        label,
        width,
        height,
        format,
        wgpu::TextureUsages::empty(),
    )
}

/// Like [`create_target`] with extra usages (the G-buffer targets the box pass draws into).
fn create_target_with(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    extra: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | extra,
        view_formats: &[],
    })
}

/// Hermite smoothstep between `e0` and `e1`.
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Halton sequence value of `index` (1-based) in `base`.
fn halton(mut index: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0f32, 0.0f32);
    while index > 0 {
        f /= base as f32;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// Sub-pixel jitter in internal pixels, each component in `(-0.5, 0.5)`: Halton(2, 3) with a
/// period of 16 frames.
pub fn taa_jitter(frame_index: u32) -> [f32; 2] {
    let i = frame_index % TAA_JITTER_PERIOD + 1;
    [halton(i, 2) - 0.5, halton(i, 3) - 0.5]
}

/// Builds one voxel compute pipeline (group 0 is the scene, `group1` the pass, `group2` optional).
fn make_compute(
    device: &wgpu::Device,
    scene_bgl: &wgpu::BindGroupLayout,
    label: &str,
    source: String,
    group1: &wgpu::BindGroupLayout,
    group2: Option<&wgpu::BindGroupLayout>,
) -> wgpu::ComputePipeline {
    // SAFETY: the voxel shaders only index with values derived from the uploaded grid
    // layout (cell coordinates are clamped to the volume, pool slots come from the
    // allocator and stay below the pool capacity), and the `gpu_march` test compares
    // their rays against the CPU reference.
    #[allow(unsafe_code)]
    let module = unsafe {
        cw_gpu::create_unchecked_shader_module(
            device,
            wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            },
        )
    };
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(scene_bgl), Some(group1), group2],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

impl Renderer {
    /// Uploads `world` and builds all pipelines. `internal_size` is the ray-tracing resolution
    /// in pixels; the output (history) resolution starts equal to it, see
    /// [`Renderer::set_output_size`]. `surface_format` is the swapchain format the present pass
    /// writes to.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        internal_size: (u32, u32),
    ) -> Result<Self, RenderError> {
        Self::build(
            device,
            queue,
            surface_format,
            world,
            registry,
            internal_size,
            None,
        )
    }

    /// Like [`Renderer::new`], but mirrors only a window of the world that scrolls with
    /// [`Renderer::set_window_centre`] (the streaming world). Chunks of the window that are not
    /// loaded render from the far terrain given to [`Renderer::set_far_terrain`].
    pub fn new_windowed(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        internal_size: (u32, u32),
        window: WindowConfig,
    ) -> Result<Self, RenderError> {
        Self::build(
            device,
            queue,
            surface_format,
            world,
            registry,
            internal_size,
            Some(window),
        )
    }

    fn build(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        internal_size: (u32, u32),
        window: Option<WindowConfig>,
    ) -> Result<Self, RenderError> {
        let uploader = WorldUploader::new(device, queue, world, registry, window)?;

        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame uniform"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE
                        | wgpu::ShaderStages::FRAGMENT
                        | wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_buffer_entry(1, true),
                storage_buffer_entry(2, true),
                storage_buffer_entry(3, true),
                storage_buffer_entry(4, true),
                storage_buffer_entry(5, true),
                storage_buffer_entry(6, true),
                storage_buffer_entry(7, true),
                storage_buffer_entry(8, true),
                storage_buffer_entry(9, true),
            ],
        });
        let placeholder_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("far terrain placeholder"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let micro_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("micro-voxel templates"),
            size: (crate::micro::TABLE_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &micro_buffer,
            0,
            bytemuck::cast_slice(&crate::micro::template_table()),
        );
        let lights_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("point lights"),
            size: std::mem::size_of::<LightBlockUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &lights_buffer,
            0,
            bytemuck::bytes_of(&LightBlockUniform::default()),
        );
        let scene_bind = Self::make_scene_bind(
            device,
            &scene_bgl,
            &frame_buffer,
            &uploader,
            &placeholder_buffer,
            &micro_buffer,
        );

        let compute = wgpu::ShaderStages::COMPUTE;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let nonfilterable = wgpu::TextureSampleType::Float { filterable: false };
        let layouts = Layouts {
            primary: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("primary bgl"),
                entries: &[
                    storage_texture_entry(0, TARGET_FORMAT_DEPTH),
                    storage_texture_entry(1, TARGET_FORMAT_VOXEL),
                    storage_texture_entry(2, TARGET_FORMAT_STEPS),
                ],
            }),
            far: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("far terrain bgl"),
                entries: &[
                    storage_texture_rw_entry(0, TARGET_FORMAT_DEPTH),
                    storage_texture_entry(1, TARGET_FORMAT_VOXEL),
                ],
            }),
            shadow: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow bgl"),
                entries: &[
                    sampled_texture_entry(0, compute, nonfilterable),
                    sampled_texture_entry(1, compute, wgpu::TextureSampleType::Sint),
                    storage_texture_entry(2, TARGET_FORMAT_SHADOW),
                ],
            }),
            lighting: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("lighting bgl"),
                entries: &[
                    sampled_texture_entry(0, compute, nonfilterable),
                    sampled_texture_entry(1, compute, wgpu::TextureSampleType::Sint),
                    sampled_texture_entry(2, compute, wgpu::TextureSampleType::Uint),
                    storage_texture_entry(3, TARGET_FORMAT_COLOR),
                    sampled_texture_entry(4, compute, nonfilterable),
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: compute,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            }),
            taa: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("taa bgl"),
                entries: &[
                    sampled_texture_entry(
                        0,
                        fragment,
                        wgpu::TextureSampleType::Float { filterable: true },
                    ),
                    sampled_texture_entry(
                        1,
                        fragment,
                        wgpu::TextureSampleType::Float { filterable: true },
                    ),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: fragment,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    sampled_texture_entry(3, fragment, nonfilterable),
                ],
            }),
        };

        let water = WaterPass::new(device);
        let smoke = SmokePass::new(device, &scene_bgl);
        let primary_pipeline = make_compute(
            device,
            &scene_bgl,
            "primary rays",
            shaders::primary(),
            &layouts.primary,
            None,
        );
        let far_pipeline = make_compute(
            device,
            &scene_bgl,
            "far terrain",
            shaders::far(),
            &layouts.far,
            None,
        );
        let shadow_pipeline = make_compute(
            device,
            &scene_bgl,
            "sun shadows",
            shaders::shadow(),
            &layouts.shadow,
            None,
        );
        let lighting_pipeline = make_compute(
            device,
            &scene_bgl,
            "lighting",
            shaders::lighting(),
            &layouts.lighting,
            Some(water.light_layout()),
        );

        let taa_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taa resolve"),
            source: wgpu::ShaderSource::Wgsl(shaders::taa().into()),
        });
        let taa_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("taa resolve"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&layouts.taa)],
            immediate_size: 0,
        });
        let taa_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("taa resolve"),
            layout: Some(&taa_layout),
            vertex: wgpu::VertexState {
                module: &taa_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &taa_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: TARGET_FORMAT_HISTORY,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear clamp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let timer = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| GpuTimer::new(device, queue));
        tracing::info!(gpu_timing = timer.is_some(), "renderer ready");

        let targets = Self::create_targets(
            device,
            &layouts,
            &smoke,
            &lights_buffer,
            &sampler,
            internal_size,
            internal_size,
        );
        let dynamic = DynamicPass::new(
            device,
            &scene_bgl,
            &frame_buffer,
            TARGET_FORMAT_VOXEL,
            TARGET_FORMAT_DEPTH,
        );
        Ok(Self {
            uploader,
            frame_buffer,
            scene_bgl,
            scene_bind,
            placeholder_buffer,
            micro_buffer,
            lights_buffer,
            point_lights: Vec::new(),
            layouts,
            primary_pipeline,
            far_pipeline,
            shadow_pipeline,
            lighting_pipeline,
            taa_pipeline,
            sampler,
            targets,
            timer,
            frame_index: 0,
            history_index: 0,
            history_valid: false,
            prev: None,
            dynamic,
            water,
            water_grid: None,
            water_state: WaterState::default(),
            smoke,
            smoke_drawn: false,
        })
    }

    fn create_targets(
        device: &wgpu::Device,
        layouts: &Layouts,
        smoke: &SmokePass,
        lights_buffer: &wgpu::Buffer,
        sampler: &wgpu::Sampler,
        (width, height): (u32, u32),
        (out_width, out_height): (u32, u32),
    ) -> Targets {
        let (width, height) = (width.max(1), height.max(1));
        let (out_width, out_height) = (out_width.max(1), out_height.max(1));
        let draw_into = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST;
        let depth_tex = create_target_with(
            device,
            "gb depth",
            width,
            height,
            TARGET_FORMAT_DEPTH,
            draw_into,
        );
        let voxel_tex = create_target_with(
            device,
            "gb voxel",
            width,
            height,
            TARGET_FORMAT_VOXEL,
            draw_into,
        );
        let depth_copy_tex = create_target_with(
            device,
            "gb depth copy",
            width,
            height,
            TARGET_FORMAT_DEPTH,
            wgpu::TextureUsages::COPY_DST,
        );
        let motion_tex = create_target_with(
            device,
            "box motion",
            width,
            height,
            TARGET_FORMAT_MOTION,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let box_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("box depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DYN_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let steps_tex = create_target(device, "gb steps", width, height, TARGET_FORMAT_STEPS);
        let shadow_tex = create_target(device, "sun shadow", width, height, TARGET_FORMAT_SHADOW);
        let color_tex = create_target(device, "lit color", width, height, TARGET_FORMAT_COLOR);
        let color_smoke_tex = create_target(
            device,
            "lit color with smoke",
            width,
            height,
            TARGET_FORMAT_COLOR,
        );
        let (smoke_w, smoke_h) = (width.div_ceil(2), height.div_ceil(2));
        let smoke_tex = create_target(device, "smoke march", smoke_w, smoke_h, TARGET_FORMAT_SMOKE);
        let smoke_depth_tex = create_target(
            device,
            "smoke march depth",
            smoke_w,
            smoke_h,
            TARGET_FORMAT_SMOKE_DEPTH,
        );
        let history_target = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: out_width,
                    height: out_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: TARGET_FORMAT_HISTORY,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let history_tex = [history_target("history 0"), history_target("history 1")];
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let (depth, voxel, steps, shadow, color) = (
            view(&depth_tex),
            view(&voxel_tex),
            view(&steps_tex),
            view(&shadow_tex),
            view(&color_tex),
        );
        let history = [view(&history_tex[0]), view(&history_tex[1])];
        let depth_copy_view = view(&depth_copy_tex);
        let motion_view = view(&motion_tex);
        let box_depth_view = view(&box_depth_tex);
        fn entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }
        }
        let sampler_entry = |binding: u32| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Sampler(sampler),
        };
        let primary_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("primary targets"),
            layout: &layouts.primary,
            entries: &[entry(0, &depth), entry(1, &voxel), entry(2, &steps)],
        });
        let far_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("far terrain targets"),
            layout: &layouts.far,
            entries: &[entry(0, &depth), entry(1, &voxel)],
        });
        let shadow_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow targets"),
            layout: &layouts.shadow,
            entries: &[entry(0, &depth), entry(1, &voxel), entry(2, &shadow)],
        });
        let lighting_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lighting targets"),
            layout: &layouts.lighting,
            entries: &[
                entry(0, &depth),
                entry(1, &voxel),
                entry(2, &steps),
                entry(3, &color),
                entry(4, &shadow),
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: lights_buffer.as_entire_binding(),
                },
            ],
        });
        let color_smoke = view(&color_smoke_tex);
        let smoke_view = view(&smoke_tex);
        let smoke_depth_view = view(&smoke_depth_tex);
        let taa_bind_for = |lit: &wgpu::TextureView| {
            [0usize, 1].map(|i| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("taa targets"),
                    layout: &layouts.taa,
                    entries: &[
                        entry(0, lit),
                        entry(1, &history[i]),
                        sampler_entry(2),
                        entry(3, &motion_view),
                    ],
                })
            })
        };
        let taa_bind = taa_bind_for(&color);
        let taa_bind_smoke = taa_bind_for(&color_smoke);
        let smoke_march_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smoke march targets"),
            layout: smoke.march_layout(),
            entries: &[
                entry(0, &depth),
                entry(1, &smoke_view),
                entry(2, &smoke_depth_view),
            ],
        });
        let smoke_composite_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smoke composite targets"),
            layout: smoke.composite_layout(),
            entries: &[
                entry(0, &color),
                entry(1, &depth),
                entry(2, &smoke_view),
                entry(3, &smoke_depth_view),
                entry(4, &color_smoke),
            ],
        });
        Targets {
            width,
            height,
            out_width,
            out_height,
            depth: depth_tex,
            voxel: voxel_tex,
            steps: steps_tex,
            _shadow: shadow_tex,
            _color: color_tex,
            depth_copy: depth_copy_tex,
            depth_copy_view,
            motion_view,
            box_depth_view,
            depth_view: depth,
            voxel_view: voxel,
            history: history_tex,
            history_views: history,
            primary_bind,
            far_bind,
            shadow_bind,
            lighting_bind,
            taa_bind,
            taa_bind_smoke,
            _smoke: smoke_tex,
            _smoke_depth: smoke_depth_tex,
            _color_smoke: color_smoke_tex,
            smoke_march_bind,
            smoke_composite_bind,
        }
    }

    /// Internal render size for a window size and scale.
    pub fn internal_size(window: (u32, u32), render_scale: f32) -> (u32, u32) {
        let scale = render_scale.clamp(0.1, 1.0);
        (
            ((window.0 as f32 * scale).round() as u32).max(1),
            ((window.1 as f32 * scale).round() as u32).max(1),
        )
    }

    /// Recreates the targets if the internal (ray) size changed. Resets the temporal history.
    pub fn resize(&mut self, device: &wgpu::Device, internal_size: (u32, u32)) {
        let size = (internal_size.0.max(1), internal_size.1.max(1));
        if size == (self.targets.width, self.targets.height) {
            return;
        }
        let output = (self.targets.out_width, self.targets.out_height);
        self.rebuild_targets(device, size, output);
    }

    /// Sets the output resolution (the swapchain size): the TAA history and the present source
    /// have this size. Defaults to the internal size. Resets the temporal history on change.
    pub fn set_output_size(&mut self, device: &wgpu::Device, output_size: (u32, u32)) {
        let size = (output_size.0.max(1), output_size.1.max(1));
        if size == (self.targets.out_width, self.targets.out_height) {
            return;
        }
        let internal = (self.targets.width, self.targets.height);
        self.rebuild_targets(device, internal, size);
    }

    fn rebuild_targets(&mut self, device: &wgpu::Device, internal: (u32, u32), output: (u32, u32)) {
        self.targets = Self::create_targets(
            device,
            &self.layouts,
            &self.smoke,
            &self.lights_buffer,
            &self.sampler,
            internal,
            output,
        );
        self.history_valid = false;
        self.history_index = 0;
        self.dynamic.rebind(device, &self.targets.depth_copy_view);
    }

    /// Sets the local emissive point lights active for subsequent frames (up to
    /// [`MAX_POINT_LIGHTS`]; an empty slice disables local light shading at zero GPU cost).
    pub fn set_point_lights(&mut self, lights: &[PointLight]) {
        self.point_lights.clear();
        self.point_lights
            .extend_from_slice(&lights[..lights.len().min(MAX_POINT_LIGHTS)]);
    }

    /// Sets the dynamic boxes drawn this frame (replaces the previous set; an empty slice turns
    /// the pass off, which then costs nothing). Boxes are rasterised into the G-buffer after the
    /// ray march, depth-tested against the terrain, lit and shadowed like terrain (they do not
    /// cast shadows) and handled by TAA through per-pixel motion derived from the velocities.
    /// `frame_dt_s` is the time since the previous frame (used with the velocities only).
    ///
    /// Call it every frame after [`Renderer::sync_world`]: positions are converted relative to
    /// the current voxel window (a scroll after the call is corrected for at render time).
    /// At most [`crate::MAX_DYNAMIC_BOXES`] boxes are drawn.
    pub fn set_dynamic_boxes(
        &mut self,
        device: &wgpu::Device,
        boxes: &[DynamicBox],
        frame_dt_s: f32,
    ) {
        let origin = self.uploader.origin_chunk();
        self.dynamic.set_boxes(
            device,
            boxes,
            frame_dt_s,
            origin,
            &self.targets.depth_copy_view,
        );
    }

    /// Number of dynamic boxes that will be drawn.
    pub fn dynamic_box_count(&self) -> u32 {
        self.dynamic.count()
    }

    /// Discards the temporal history (call after a teleport; large camera jumps and
    /// resolution changes are detected automatically).
    pub fn reset_history(&mut self) {
        self.history_valid = false;
    }

    /// Current internal render size.
    pub fn internal_dimensions(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }

    /// Current output (history) size.
    pub fn output_dimensions(&self) -> (u32, u32) {
        (self.targets.out_width, self.targets.out_height)
    }

    fn make_scene_bind(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        frame_buffer: &wgpu::Buffer,
        uploader: &WorldUploader,
        placeholder: &wgpu::Buffer,
        micro: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene bind group"),
            layout: bgl,
            entries: &[
                entry(0, frame_buffer),
                entry(1, uploader.block_buffer()),
                entry(2, uploader.chunk_buffer()),
                entry(3, uploader.pool_buffer()),
                entry(4, uploader.material_buffer()),
                entry(5, uploader.region_buffer()),
                entry(6, uploader.dense_pool_buffer()),
                entry(7, uploader.far_cells_buffer().unwrap_or(placeholder)),
                entry(8, uploader.far_max_buffer().unwrap_or(placeholder)),
                entry(9, micro),
            ],
        })
    }

    /// Uploads what the world changed since the last call (and scrolls the window if
    /// [`Renderer::set_window_centre`] asked for a new position).
    pub fn sync_world(&mut self, queue: &wgpu::Queue, world: &mut VoxelWorld) -> SyncStats {
        self.uploader.sync(queue, world, None)
    }

    /// Like [`Renderer::sync_world`], but stops after about `budget`; the remaining changes stay
    /// pending in the world and are uploaded by the next call.
    pub fn sync_world_budgeted(
        &mut self,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        budget: Duration,
    ) -> SyncStats {
        self.uploader.sync(queue, world, Some(budget))
    }

    /// Centres the voxel window on a chunk (x and z; the window always spans the full height).
    /// The window moves in steps of whole regions (4 chunks) and the change is applied by the
    /// next sync.
    pub fn set_window_centre(&mut self, centre: ChunkPos) {
        self.uploader.set_window_centre(centre);
    }

    /// Sets the plan height field used for chunks that are not loaded and for everything beyond
    /// the window. The window is rebuilt by the next sync. Call it before the first frame of a
    /// streaming world.
    pub fn set_far_terrain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &FarTerrainData,
    ) -> Result<(), RenderError> {
        self.uploader.set_far_terrain(device, queue, data)?;
        self.scene_bind = Self::make_scene_bind(
            device,
            &self.scene_bgl,
            &self.frame_buffer,
            &self.uploader,
            &self.placeholder_buffer,
            &self.micro_buffer,
        );
        Ok(())
    }

    /// Sets the hydro grid whose water surface is drawn (call every frame: the placement
    /// scrolls and the buffers may be replaced). `None` draws only voxel and far water. The
    /// buffers are bound as they are, nothing is copied.
    pub fn set_water_grid(&mut self, device: &wgpu::Device, grid: Option<WaterGrid>) {
        self.water.set_grid(device, grid.as_ref());
        self.water_grid = grid;
    }

    /// Sets the atmosphere window whose aerosols (smoke) are drawn as a volume, or a debug field
    /// of it (call every frame: the placement scrolls and the buffers may be replaced; `None`
    /// draws nothing and costs nothing). The buffers are bound as they are, nothing is copied.
    /// Passing `None` while no aerosol is in the window is how the app keeps the cost at zero.
    pub fn set_smoke_grid(&mut self, device: &wgpu::Device, grid: Option<SmokeGrid>) {
        self.smoke.set_grid(device, grid);
    }

    /// Whether the smoke passes ran in the last recorded frame.
    pub fn smoke_drawn(&self) -> bool {
        self.smoke_drawn
    }

    /// Sets the animation time and rain intensity of the water look.
    pub fn set_water_state(&mut self, state: WaterState) {
        self.water_state = state;
    }

    /// The world uploader (pool statistics, layout).
    pub fn uploader(&self) -> &WorldUploader {
        &self.uploader
    }

    /// Total GPU memory held by the renderer in bytes (voxel buffers plus targets).
    pub fn gpu_bytes(&self) -> u64 {
        let internal = u64::from(self.targets.width) * u64::from(self.targets.height);
        let output = u64::from(self.targets.out_width) * u64::from(self.targets.out_height);
        self.uploader.gpu_bytes()
            + internal * TARGET_BYTES_PER_INTERNAL_PIXEL
            + output * TARGET_BYTES_PER_OUTPUT_PIXEL
    }

    /// Whether GPU timestamp queries are active.
    pub fn has_gpu_timing(&self) -> bool {
        self.timer.is_some()
    }

    /// Most recent completed GPU timings.
    pub fn gpu_timings(&self) -> Option<GpuTimings> {
        self.timer.as_ref().and_then(GpuTimer::latest)
    }

    /// Drains GPU timings completed since the last call (for benchmarks).
    pub fn drain_gpu_timings(&mut self) -> Vec<GpuTimings> {
        self.timer
            .as_mut()
            .map(GpuTimer::drain_fresh)
            .unwrap_or_default()
    }

    /// Waits for the GPU to finish, collects every outstanding timestamp read-back and drains
    /// the timings (for headless benchmarks that must not lose the last frames).
    pub fn flush_gpu_timings(&mut self, device: &wgpu::Device) -> Vec<GpuTimings> {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(timer) = self.timer.as_mut() {
            timer.after_submit(device);
        }
        self.drain_gpu_timings()
    }

    /// Camera basis for the projection: `(forward, right, up, tan(fov/2), aspect)`.
    fn camera_basis(
        &self,
        camera: &CameraView,
        settings: &RenderSettings,
    ) -> (Vec3, Vec3, Vec3, f32, f32) {
        let aspect = self.targets.width as f32 / self.targets.height as f32;
        let forward = camera.forward.normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward);
        let tan_y = (settings.fov_y_deg.to_radians() * 0.5).tan();
        (forward, right, up, tan_y, aspect)
    }

    /// Position in voxels relative to the window origin, computed in f64.
    fn voxels_in_window(&self, position_m: DVec3) -> DVec3 {
        let origin_vox = self.uploader.origin_chunk().as_dvec3() * f64::from(CHUNK_SIZE);
        position_m / f64::from(VOXEL_SIZE_M) - origin_vox
    }

    /// Camera position in voxels relative to the window origin, computed in f64.
    fn camera_voxels(&self, camera: &CameraView) -> DVec3 {
        self.voxels_in_window(camera.position_m)
    }

    /// Whether the temporal history can be reused for `camera` (false after a camera cut).
    fn history_usable(&self, camera: &CameraView, settings: &RenderSettings) -> bool {
        let Some(prev) = self.prev else {
            return false;
        };
        settings.taa
            && self.history_valid
            && (camera.position_m - prev.position_m).length() < CAMERA_CUT_DISTANCE_M
            && camera.forward.dot(prev.forward) > CAMERA_CUT_COS_ANGLE
    }

    /// Builds the per-frame uniform block.
    pub fn frame_uniform(&self, camera: &CameraView, settings: &RenderSettings) -> FrameUniform {
        let layout = self.uploader.layout();
        let origin_chunk = self.uploader.origin_chunk();
        let (w, h) = (self.targets.width, self.targets.height);
        // Inverse of a translation-free view-projection, written out directly: NDC (x, y, 1)
        // maps to forward + right * x * tan(fov/2) * aspect + up * y * tan(fov/2).
        let (forward, right, up, tan_y, aspect) = self.camera_basis(camera, settings);
        let inv = Mat4::from_cols(
            (right * (tan_y * aspect)).extend(0.0),
            (up * tan_y).extend(0.0),
            forward.extend(0.0),
            Vec4::W,
        );
        let cam_vox = self.camera_voxels(camera);
        let sun = settings.sun_direction();
        let o = origin_chunk * 4;
        let (jitter, history_weight) = if settings.taa {
            (
                taa_jitter(self.frame_index),
                if self.history_usable(camera, settings) {
                    settings.taa_history_weight.clamp(0.0, 0.98)
                } else {
                    0.0
                },
            )
        } else {
            ([0.0; 2], 0.0)
        };
        // The previous camera relative to the CURRENT window origin (the window may have moved).
        let (prev_view_proj, prev_cam) = match self.prev {
            Some(p) => {
                let v = self.voxels_in_window(p.position_m);
                (p.view_proj, [v.x as f32, v.y as f32, v.z as f32])
            }
            None => (
                Mat4::IDENTITY,
                [cam_vox.x as f32, cam_vox.y as f32, cam_vox.z as f32],
            ),
        };
        let wrap = layout.wrap_offset(origin_chunk);
        let far = self.uploader.far_params();
        let origin_m = origin_chunk.as_vec3() * (CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        FrameUniform {
            inv_view_proj: inv.to_cols_array_2d(),
            camera_pos: [cam_vox.x as f32, cam_vox.y as f32, cam_vox.z as f32, 0.0],
            sun_dir: [
                sun.x,
                sun.y,
                sun.z,
                settings.sun_intensity * smoothstep(-0.02, 0.05, sun.y),
            ],
            origin_brick: [o.x, o.y, o.z, 0],
            brick_dims: [
                layout.dims.x * 4,
                layout.dims.y * 4,
                layout.dims.z * 4,
                self.uploader.pool_capacity(),
            ],
            chunk_dims: [
                layout.dims.x,
                layout.dims.y,
                layout.dims.z,
                settings.look_mode,
            ],
            screen: [w, h, settings.view_mode.shader_value(), self.frame_index],
            params: [
                settings.exposure,
                settings.fog_density_per_m * VOXEL_SIZE_M,
                settings.ao_strength,
                settings.ambient,
            ],
            lod: [
                settings.lod_distance_m / VOXEL_SIZE_M,
                settings.lod_fade_m / VOXEL_SIZE_M,
                settings.shadow_lod_distance_m / VOXEL_SIZE_M,
                settings.lod_fade_m / VOXEL_SIZE_M,
            ],
            jitter: [
                jitter[0],
                jitter[1],
                history_weight,
                f32::from(u8::from(settings.checkerboard && settings.taa)),
            ],
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            prev_camera_pos: [prev_cam[0], prev_cam[1], prev_cam[2], 0.0],
            out_screen: [
                self.targets.out_width,
                self.targets.out_height,
                u32::from(settings.shadow_half_res),
                0,
            ],
            win_wrap: [wrap.x, wrap.y, wrap.z, u32::from(far.is_some())],
            far_a: far.map_or([0; 4], |f| {
                [f.nodes.0, f.nodes.1, f.level_count, f.water_material]
            }),
            far_b: far.map_or([0.0; 4], |f| {
                [f.cell_m, f.size_m.0, f.size_m.1, f.max_top_m]
            }),
            far_origin: [
                origin_m.x,
                origin_m.y,
                origin_m.z,
                f32::from(u8::from(settings.micro_voxels)),
            ],
            far_levels: far.map_or([[0; 4]; 2], |f| {
                let o = f.level_offsets;
                [[o[0], o[1], o[2], o[3]], [o[4], o[5], o[6], o[7]]]
            }),
            lod_mid: [
                settings.lod_mid_distance_m / VOXEL_SIZE_M,
                settings.lod_mid_fade_m / VOXEL_SIZE_M,
                // 1 when the dynamic box pass ran this frame (its motion target is valid).
                f32::from(u8::from(self.dynamic.count() > 0)),
                // Daylight: 1 with the sun above about 7 degrees, 0 below about -9 degrees.
                smoothstep(-0.15, 0.12, sun.y),
            ],
        }
    }

    /// Records the primary, shadow, lighting, TAA and present passes into `encoder`, rendering
    /// to `target` (the swapchain view, cleared and fully overwritten). The swapchain should have
    /// the size given to [`Renderer::set_output_size`].
    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &CameraView,
        settings: &RenderSettings,
    ) {
        let uniform = self.frame_uniform(camera, settings);
        queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&uniform));
        let mut lb = LightBlockUniform::default();
        let n = self.point_lights.len().min(MAX_POINT_LIGHTS);
        lb.count[0] = n as u32;
        for (i, l) in self.point_lights[..n].iter().enumerate() {
            let v = self.voxels_in_window(DVec3::from_array(l.position_m));
            lb.lights[i] = PointLightGpu {
                pos_radius: [
                    v.x as f32,
                    v.y as f32,
                    v.z as f32,
                    l.radius_m / VOXEL_SIZE_M,
                ],
                color_intensity: [
                    l.color[0] * l.intensity,
                    l.color[1] * l.intensity,
                    l.color[2] * l.intensity,
                    l.flicker.clamp(0.0, 1.0),
                ],
            };
        }
        queue.write_buffer(&self.lights_buffer, 0, bytemuck::bytes_of(&lb));
        self.water.update(
            queue,
            self.water_grid.as_ref(),
            self.water_state,
            camera.position_m,
            settings.water,
        );

        let (w, h) = (self.targets.width, self.targets.height);
        let shift = u32::from(settings.shadow_half_res);
        let shadow_dims = (w.div_ceil(1 << shift), h.div_ceil(1 << shift));
        let groups = (w.div_ceil(WORKGROUP_X), h.div_ceil(WORKGROUP_Y));
        let shadow_groups = (
            shadow_dims.0.div_ceil(WORKGROUP_X),
            shadow_dims.1.div_ceil(WORKGROUP_Y),
        );
        let ts = |begin: u32, end: u32| {
            self.timer
                .as_ref()
                .map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.query_set,
                    beginning_of_pass_write_index: Some(begin),
                    end_of_pass_write_index: Some(end),
                })
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("primary rays"),
                timestamp_writes: ts(0, 1),
            });
            pass.set_pipeline(&self.primary_pipeline);
            pass.set_bind_group(0, &self.scene_bind, &[]);
            pass.set_bind_group(1, &self.targets.primary_bind, &[]);
            if settings.checkerboard && settings.taa {
                // A workgroup covers 16 x 8 pixels and traces half of them.
                pass.dispatch_workgroups(w.div_ceil(2 * WORKGROUP_X), groups.1, 1);
            } else {
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
            if self.uploader.far_params().is_some() {
                // Rays that left the window continue over the plan height field.
                pass.set_pipeline(&self.far_pipeline);
                pass.set_bind_group(1, &self.targets.far_bind, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
        }
        self.dynamic.upload(queue, self.uploader.origin_chunk());
        if let Some(bind) = self.dynamic.render_bind() {
            self.dynamic.dispatch_bounds(encoder);
            let extent = wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            };
            encoder.copy_texture_to_texture(
                self.targets.depth.as_image_copy(),
                self.targets.depth_copy.as_image_copy(),
                extent,
            );
            let load = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dynamic boxes"),
                color_attachments: &[
                    load(&self.targets.depth_view),
                    load(&self.targets.voxel_view),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.motion_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.box_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(self.dynamic.pipeline());
            pass.set_bind_group(0, &self.scene_bind, &[]);
            pass.set_bind_group(1, bind, &[]);
            pass.draw(0..6, 0..self.dynamic.count());
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sun shadows"),
                timestamp_writes: ts(2, 3),
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.scene_bind, &[]);
            pass.set_bind_group(1, &self.targets.shadow_bind, &[]);
            pass.dispatch_workgroups(shadow_groups.0, shadow_groups.1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lighting"),
                timestamp_writes: ts(4, 5),
            });
            // The max-level grid of the hydro water (same pass, so its time counts as lighting).
            self.water.dispatch_blocks(&mut pass);
            pass.set_pipeline(&self.lighting_pipeline);
            pass.set_bind_group(0, &self.scene_bind, &[]);
            pass.set_bind_group(1, &self.targets.lighting_bind, &[]);
            pass.set_bind_group(2, self.water.light_bind(), &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        let (forward, right, up, tan_y, aspect) = self.camera_basis(camera, settings);
        let view = ViewBasis {
            position_m: camera.position_m,
            forward,
            right,
            up,
            tan_y,
            tan_x: tan_y * aspect,
        };
        let mode = self
            .smoke
            .plan(settings.view_mode == ViewMode::Lit && settings.smoke, &view);
        let smoke_on = mode == SmokeMode::Full;
        if mode != SmokeMode::Off {
            let phases = settings.smoke_sweep_phases;
            self.smoke
                .prepare(queue, encoder, self.uploader.origin_chunk(), phases);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("smoke"),
                timestamp_writes: self.timer.as_ref().filter(|_| smoke_on).map(|t| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: &t.query_set,
                        beginning_of_pass_write_index: Some(8),
                        end_of_pass_write_index: Some(9),
                    }
                }),
            });
            if smoke_on {
                self.smoke.record_march(
                    &mut pass,
                    &self.scene_bind,
                    &self.targets.smoke_march_bind,
                    (w, h),
                    phases,
                );
                self.smoke.record_composite(
                    &mut pass,
                    &self.scene_bind,
                    &self.targets.smoke_composite_bind,
                    (w, h),
                );
            } else {
                self.smoke.record_sweep(&mut pass, phases);
            }
            drop(pass);
            self.smoke.copy_bbox(encoder);
        }
        self.smoke_drawn = smoke_on;
        let read = self.history_index;
        {
            // Resolve into the other history texture and write the swapchain in the same pass.
            let timestamp_writes = self
                .timer
                .as_ref()
                .map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.query_set,
                    beginning_of_pass_write_index: Some(6),
                    end_of_pass_write_index: Some(7),
                });
            fn attachment(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("taa resolve + present"),
                color_attachments: &[
                    attachment(&self.targets.history_views[1 - read]),
                    attachment(target),
                ],
                depth_stencil_attachment: None,
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.taa_pipeline);
            pass.set_bind_group(0, &self.scene_bind, &[]);
            let taa_bind = if smoke_on {
                &self.targets.taa_bind_smoke
            } else {
                &self.targets.taa_bind
            };
            pass.set_bind_group(1, &taa_bind[read], &[]);
            pass.draw(0..3, 0..1);
        }
        self.history_index = 1 - read;
        if let Some(timer) = self.timer.as_mut() {
            timer.record(encoder, smoke_on);
        }

        // Remember this frame's camera for the next frame's reprojection.
        let (forward, right, up, tan_y, aspect) = self.camera_basis(camera, settings);
        let view_proj = reprojection_view_proj(forward, right, up, tan_y, aspect);
        self.prev = Some(PrevFrame {
            position_m: camera.position_m,
            forward: camera.forward,
            view_proj,
        });
        self.history_valid = settings.taa;
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Call after `queue.submit`: collects finished GPU timings.
    pub fn end_frame(&mut self, device: &wgpu::Device) {
        self.smoke.after_submit(device);
        if let Some(timer) = self.timer.as_mut() {
            timer.after_submit(device);
        }
    }

    /// Copies a texture of `width` x `height` back to the CPU (tightly packed rows), blocking
    /// until done.
    fn read_texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        (w, h): (u32, u32),
        bytes_per_pixel: u32,
    ) -> Vec<u8> {
        let unpadded = w * bytes_per_pixel;
        let padded = unpadded.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("texture readback"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("texture readback"),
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
        let mut out = Vec::with_capacity((unpadded * h) as usize);
        for row in data.chunks(padded as usize) {
            out.extend_from_slice(&row[..unpadded as usize]);
        }
        out
    }

    /// Copies the primary-ray G-buffer back to the CPU, blocking until done. For tests and
    /// tooling only. Row `y = 0` is the top of the image.
    pub fn read_gbuffer(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> GBufferReadback {
        let size = (self.targets.width, self.targets.height);
        let depth_bytes = self.read_texture(device, queue, &self.targets.depth, size, 4);
        let voxel_bytes = self.read_texture(device, queue, &self.targets.voxel, size, 16);
        let steps_bytes = self.read_texture(device, queue, &self.targets.steps, size, 4);
        GBufferReadback {
            width: self.targets.width,
            height: self.targets.height,
            depth_m: bytemuck::cast_slice(&depth_bytes).to_vec(),
            voxel: bytemuck::cast_slice(&voxel_bytes).to_vec(),
            steps: bytemuck::cast_slice(&steps_bytes).to_vec(),
        }
    }

    /// Copies the last resolved image (output resolution, after TAA) back as tightly packed
    /// RGBA8 with sRGB encoding, exactly what the swapchain would show. Blocking; for
    /// screenshots and tests. Returns `(width, height, pixels)`.
    pub fn read_lit_image_srgb8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<u8>) {
        let size = (self.targets.out_width, self.targets.out_height);
        let raw = self.read_texture(
            device,
            queue,
            &self.targets.history[self.history_index],
            size,
            8,
        );
        let halves: &[u16] = bytemuck::cast_slice(&raw);
        let encode = |linear: f32| -> u8 {
            let c = linear.clamp(0.0, 1.0);
            let s = if c <= 0.003_130_8 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5) as u8
        };
        let mut rgba = Vec::with_capacity(halves.len());
        for px in halves.chunks_exact(4) {
            rgba.push(encode(f16_to_f32(px[0])));
            rgba.push(encode(f16_to_f32(px[1])));
            rgba.push(encode(f16_to_f32(px[2])));
            rgba.push(255);
        }
        (size.0, size.1, rgba)
    }
}

/// Converts IEEE half-precision bits to `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let frac = f32::from(bits & 0x3FF);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// CPU copy of the primary-ray G-buffer (see [`Renderer::read_gbuffer`]).
pub struct GBufferReadback {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Hit distance in metres per pixel, `-1` for sky.
    pub depth_m: Vec<f32>,
    /// Per pixel: hit voxel xyz (volume-relative) and `material | normal_code << 16`.
    pub voxel: Vec<[i32; 4]>,
    /// Traversal steps per pixel.
    pub steps: Vec<u32>,
}

/// Camera-relative voxel offset -> clip space matrix for TAA reprojection (inverse of the
/// translation-free ray matrix). Column 3 is zero so `clip.w == dot(forward, rel)`.
fn reprojection_view_proj(forward: Vec3, right: Vec3, up: Vec3, tan_y: f32, aspect: f32) -> Mat4 {
    let rows = [
        (right / (tan_y * aspect)).extend(0.0),
        (up / tan_y).extend(0.0),
        Vec4::ZERO,
        forward.extend(0.0),
    ];
    Mat4::from_cols(
        Vec4::new(rows[0].x, rows[1].x, rows[2].x, rows[3].x),
        Vec4::new(rows[0].y, rows[1].y, rows[2].y, rows[3].y),
        Vec4::new(rows[0].z, rows[1].z, rows[2].z, rows[3].z),
        Vec4::ZERO,
    )
}

#[cfg(test)]
mod tests {
    use cw_core::glam::{Mat4, Vec3, Vec4};

    use super::{f16_to_f32, reprojection_view_proj};

    #[test]
    fn half_conversion() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0), 0.0);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
        assert!(f16_to_f32(0x7C00).is_infinite());
    }

    #[test]
    fn reprojection_round_trips_stationary_ray_at_all_depths() {
        let forward = Vec3::new(0.4, -0.2, 0.9).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let tan_y = 35.0_f32.to_radians().tan();
        let aspect = 16.0 / 9.0;
        let inv = Mat4::from_cols(
            (right * (tan_y * aspect)).extend(0.0),
            (up * tan_y).extend(0.0),
            forward.extend(0.0),
            Vec4::W,
        );
        let vp = reprojection_view_proj(forward, right, up, tan_y, aspect);
        for &(nx, ny) in &[(-0.75, 0.5), (0.0, 0.0), (0.8, -0.6)] {
            let dir = (inv * Vec4::new(nx, ny, 1.0, 1.0)).truncate().normalize();
            for &dist_vox in &[5.0_f32, 100.0, 5000.0] {
                let clip = vp * (dir * dist_vox).extend(1.0);
                assert!((clip.x / clip.w - nx).abs() < 1e-5);
                assert!((clip.y / clip.w - ny).abs() < 1e-5);
            }
        }
    }
}
