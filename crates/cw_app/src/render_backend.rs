//! The renderer the app draws with: the ray marcher (`--renderer voxel`, the default) or the
//! smooth mesh renderer (`--renderer smooth`). The smooth renderer draws water, dynamic boxes and
//! point lights; it draws smoke by marching the atmosphere window after the water pass.

use anyhow::{Context, Result};
use cw_core::coords::ChunkPos;
use cw_data::MaterialRegistry;
use cw_render::{
    CameraView, DynamicBox, FarTerrainData, GpuTimings, PointLight, RenderSettings, Renderer,
    SmokeGrid, SyncStats, WaterGrid, WaterState, WindowConfig,
};
use cw_render_smooth::{MesherKind, SmoothRenderer, SmoothStats};
use cw_voxel::VoxelWorld;
use std::time::Duration;

/// Which renderer `--renderer` selects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RendererKind {
    /// GPU ray marcher over the brick pool.
    #[default]
    Voxel,
    /// Triangle meshes (Surface Nets or Dual Contouring).
    Smooth,
}

impl RendererKind {
    /// Parses `voxel` or `smooth`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "voxel" => Some(Self::Voxel),
            "smooth" => Some(Self::Smooth),
            _ => None,
        }
    }
}

/// GPU memory and pool numbers of the backend for the debug panel.
pub enum BackendInfo<'a> {
    /// Ray marcher: the brick pool.
    Voxel(&'a cw_render::WorldUploader),
    /// Smooth renderer: meshing statistics.
    Smooth(Box<SmoothStats>),
}

/// The renderer in use.
pub enum RenderBackend {
    /// The ray marcher.
    Voxel(Box<Renderer>),
    /// The smooth mesh renderer.
    Smooth(Box<SmoothRenderer>),
}

impl RenderBackend {
    /// A renderer for a streamed world: the ray marcher gets the voxel window, the smooth
    /// renderer meshes whatever the streamer loads.
    #[allow(clippy::too_many_arguments)]
    pub fn new_windowed(
        kind: RendererKind,
        mesher: MesherKind,
        gpu: &cw_gpu::GpuContext,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        internal: (u32, u32),
        window: WindowConfig,
    ) -> Result<Self> {
        Ok(match kind {
            RendererKind::Voxel => Self::Voxel(Box::new(
                Renderer::new_windowed(
                    &gpu.device,
                    &gpu.queue,
                    gpu.config.format,
                    world,
                    registry,
                    internal,
                    window,
                )
                .context("cannot create the renderer")?,
            )),
            RendererKind::Smooth => Self::smooth(gpu, world, registry, mesher, internal),
        })
    }

    /// A renderer for a fully resident scene (test scene, lab).
    pub fn new_scene(
        kind: RendererKind,
        mesher: MesherKind,
        gpu: &cw_gpu::GpuContext,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        internal: (u32, u32),
    ) -> Result<Self> {
        Ok(match kind {
            RendererKind::Voxel => Self::Voxel(Box::new(
                Renderer::new(
                    &gpu.device,
                    &gpu.queue,
                    gpu.config.format,
                    world,
                    registry,
                    internal,
                )
                .context("cannot create the renderer")?,
            )),
            RendererKind::Smooth => Self::smooth(gpu, world, registry, mesher, internal),
        })
    }

    fn smooth(
        gpu: &cw_gpu::GpuContext,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        mesher: MesherKind,
        internal: (u32, u32),
    ) -> Self {
        let mut renderer = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            gpu.config.format,
            world,
            registry,
            (gpu.config.width, gpu.config.height),
            internal,
            mesher,
        );
        renderer.set_storage_target(
            gpu.config
                .usage
                .contains(wgpu::TextureUsages::STORAGE_BINDING),
        );
        Self::Smooth(Box::new(renderer))
    }

    /// The ray marcher, if that is the backend (shader and material reload).
    pub fn voxel_mut(&mut self) -> Option<&mut Renderer> {
        match self {
            Self::Voxel(r) => Some(r),
            Self::Smooth(_) => None,
        }
    }

    /// The smooth renderer, if that is the backend.
    pub fn smooth_mut(&mut self) -> Option<&mut SmoothRenderer> {
        match self {
            Self::Smooth(r) => Some(r),
            Self::Voxel(_) => None,
        }
    }

    /// Pool or meshing numbers for the debug panel.
    pub fn info(&self) -> BackendInfo<'_> {
        match self {
            Self::Voxel(r) => BackendInfo::Voxel(r.uploader()),
            Self::Smooth(r) => BackendInfo::Smooth(Box::new(r.stats())),
        }
    }

    /// Internal resolution: the ray marcher's ray targets, the smooth renderer's scene targets
    /// (both are upscaled to the output size).
    pub fn resize(&mut self, device: &wgpu::Device, internal: (u32, u32)) {
        match self {
            Self::Voxel(r) => r.resize(device, internal),
            Self::Smooth(r) => r.resize(device, internal),
        }
    }

    /// Output (swapchain) size.
    pub fn set_output_size(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        match self {
            Self::Voxel(r) => r.set_output_size(device, size),
            Self::Smooth(r) => r.set_output_size(device, size),
        }
    }

    /// Uploads (or meshes) what the world changed.
    pub fn sync_world(&mut self, queue: &wgpu::Queue, world: &mut VoxelWorld) -> SyncStats {
        match self {
            Self::Voxel(r) => r.sync_world(queue, world),
            Self::Smooth(r) => r.sync_world(queue, world),
        }
    }

    /// Like [`RenderBackend::sync_world`], stopping after about `budget`.
    pub fn sync_world_budgeted(
        &mut self,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        budget: Duration,
    ) -> SyncStats {
        match self {
            Self::Voxel(r) => r.sync_world_budgeted(queue, world, budget),
            Self::Smooth(r) => r.sync_world_budgeted(queue, world, budget),
        }
    }

    /// A frame without the world (a simulation tick holds it): the smooth renderer keeps its
    /// meshing threads fed and takes their results; the voxel renderer has nothing to do.
    pub fn pump_meshing(&mut self, queue: &wgpu::Queue, budget: Duration) {
        if let Self::Smooth(r) = self {
            r.pump_meshing(queue, budget);
        }
    }

    /// Time the last sync took, in milliseconds.
    pub fn last_sync_ms(&self) -> f64 {
        match self {
            Self::Voxel(r) => r.uploader().last_sync_time().as_secs_f64() * 1000.0,
            Self::Smooth(r) => r.last_sync_ms(),
        }
    }

    /// Changed chunks waiting for upload or meshing.
    pub fn backlog_len(&self) -> usize {
        match self {
            Self::Voxel(r) => r.uploader().backlog_len(),
            Self::Smooth(r) => r.stats().pending_chunks,
        }
    }

    /// Smooth renderer: chunks without any mesh yet waiting within `radius_m` of the camera
    /// (`0` for the voxel renderer). `O(backlog)`, for benchmarks.
    pub fn near_holes(&self, radius_m: f64) -> usize {
        match self {
            Self::Voxel(_) => 0,
            Self::Smooth(r) => r.near_holes(radius_m),
        }
    }

    /// Chunk meshing jobs run so far (`0` for the voxel renderer).
    pub fn mesh_jobs(&self) -> u64 {
        match self {
            Self::Voxel(_) => 0,
            Self::Smooth(r) => r.stats().mesh_jobs,
        }
    }

    /// Centres the voxel window / meshing priority on a chunk.
    pub fn set_window_centre(&mut self, centre: ChunkPos) {
        match self {
            Self::Voxel(r) => r.set_window_centre(centre),
            Self::Smooth(r) => r.set_window_centre(centre),
        }
    }

    /// Sets the plan height field for unloaded and distant terrain.
    pub fn set_far_terrain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &FarTerrainData,
    ) -> Result<()> {
        match self {
            Self::Voxel(r) => r.set_far_terrain(device, queue, data)?,
            Self::Smooth(r) => r.set_far_terrain(device, queue, data)?,
        }
        Ok(())
    }

    /// Dynamic boxes (animals, machines, debris).
    pub fn set_dynamic_boxes(&mut self, device: &wgpu::Device, boxes: &[DynamicBox], dt_s: f32) {
        match self {
            Self::Voxel(r) => r.set_dynamic_boxes(device, boxes, dt_s),
            Self::Smooth(r) => r.set_dynamic_boxes(device, boxes, dt_s),
        }
    }

    /// Hydro water grid.
    pub fn set_water_grid(&mut self, device: &wgpu::Device, grid: Option<WaterGrid>) {
        match self {
            Self::Voxel(r) => r.set_water_grid(device, grid),
            Self::Smooth(r) => r.set_water_grid(device, grid),
        }
    }

    /// Water animation state.
    pub fn set_water_state(&mut self, state: WaterState) {
        match self {
            Self::Voxel(r) => r.set_water_state(state),
            Self::Smooth(r) => r.set_water_state(state),
        }
    }

    /// Smoke grid (the atmosphere window).
    pub fn set_smoke_grid(&mut self, device: &wgpu::Device, grid: Option<SmokeGrid>) {
        match self {
            Self::Voxel(r) => r.set_smoke_grid(device, grid),
            Self::Smooth(r) => r.set_smoke_grid(device, grid),
        }
    }

    /// Point lights (fires, hot furnaces).
    pub fn set_point_lights(&mut self, lights: &[PointLight]) {
        match self {
            Self::Voxel(r) => r.set_point_lights(lights),
            Self::Smooth(r) => r.set_point_lights(lights),
        }
    }

    /// Records the frame into `encoder`, drawing to `target`.
    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &CameraView,
        settings: &RenderSettings,
    ) {
        match self {
            Self::Voxel(r) => r.render(queue, encoder, target, camera, settings),
            Self::Smooth(r) => r.render(queue, encoder, target, camera, settings),
        }
    }

    /// Call after the frame was submitted.
    pub fn end_frame(&mut self, device: &wgpu::Device) {
        match self {
            Self::Voxel(r) => r.end_frame(device),
            Self::Smooth(r) => r.end_frame(device),
        }
    }

    /// The last rendered image as RGBA8 with sRGB encoding (blocking).
    pub fn read_lit_image_srgb8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<u8>) {
        match self {
            Self::Voxel(r) => r.read_lit_image_srgb8(device, queue),
            Self::Smooth(r) => r.read_lit_image_srgb8(device, queue),
        }
    }

    /// Waits for the GPU and drains all GPU timings.
    pub fn flush_gpu_timings(&mut self, device: &wgpu::Device) -> Vec<GpuTimings> {
        match self {
            Self::Voxel(r) => r.flush_gpu_timings(device),
            Self::Smooth(r) => r.flush_gpu_timings(device),
        }
    }

    /// Drains the GPU timings completed since the last call.
    pub fn drain_gpu_timings(&mut self) -> Vec<GpuTimings> {
        match self {
            Self::Voxel(r) => r.drain_gpu_timings(),
            Self::Smooth(r) => r.drain_gpu_timings(),
        }
    }

    /// The latest completed GPU timings.
    pub fn gpu_timings(&self) -> Option<GpuTimings> {
        match self {
            Self::Voxel(r) => r.gpu_timings(),
            Self::Smooth(r) => r.gpu_timings(),
        }
    }

    /// Resolution the main pass draws at.
    pub fn internal_dimensions(&self) -> (u32, u32) {
        match self {
            Self::Voxel(r) => r.internal_dimensions(),
            Self::Smooth(r) => r.internal_dimensions(),
        }
    }

    /// GPU memory held by the renderer in bytes.
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Voxel(r) => r.gpu_bytes(),
            Self::Smooth(r) => r.gpu_bytes(),
        }
    }
}
