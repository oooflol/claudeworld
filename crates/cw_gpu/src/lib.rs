//! GPU context: wgpu instance, surface, adapter, device and queue.
//!
//! Shared by the renderer and, later, GPU simulations.

use thiserror::Error;

mod sim_queue;
pub use sim_queue::{
    AfterSubmit, BYPASS_FOR, DrainReport, LATE_WAIT, LastSubmission, SimSubmitQueue,
};

/// Errors from GPU setup and frame acquisition.
#[derive(Debug, Error)]
pub enum GpuError {
    /// The window surface could not be created.
    #[error("cannot create surface: {0}")]
    CreateSurface(#[from] wgpu::CreateSurfaceError),
    /// No adapter compatible with the surface was found.
    #[error("no suitable GPU adapter found: {0}")]
    RequestAdapter(#[from] wgpu::RequestAdapterError),
    /// The logical device could not be created.
    #[error("cannot create GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    /// The surface reports no supported formats or modes for this adapter.
    #[error("surface is not compatible with the adapter")]
    IncompatibleSurface,
    /// A validation error occurred while acquiring the next frame.
    #[error("surface validation error while acquiring a frame")]
    SurfaceValidation,
}

/// Storage buffers per shader stage the renderer asks for: its scene bindings (9, with the
/// micro-voxel templates) plus the hydro water bindings of the lighting pass (3), with some room.
pub const RENDER_STORAGE_BUFFERS_PER_STAGE: u32 = 14;

/// Sampled textures per shader stage the smooth renderer's water pass needs: the frame bindings
/// (shadow cascades, atmosphere, terrain and photoscan layers, far surface, cloud shadow, hydro
/// surface) plus the water pass's own depth and colour copies, over the WebGPU default of 16.
pub const RENDER_SAMPLED_TEXTURES_PER_STAGE: u32 = 24;

/// The device limits the renderer needs, given what the adapter supports: the largest storage
/// bindings and buffers (the multi-GB voxel brick pool), more storage buffers per shader stage
/// than the WebGPU default of 8 and more sampled textures per stage than the default of 16.
pub fn render_limits(supported: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
        max_buffer_size: supported.max_buffer_size,
        max_storage_buffers_per_shader_stage: RENDER_STORAGE_BUFFERS_PER_STAGE
            .min(supported.max_storage_buffers_per_shader_stage),
        max_sampled_textures_per_shader_stage: sampled_textures(supported),
        ..wgpu::Limits::default()
    }
}

/// The WebGPU default limits with the sampled textures per stage the renderers need
/// ([`RENDER_SAMPLED_TEXTURES_PER_STAGE`], as far as the adapter supports them).
fn base_limits(supported: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_sampled_textures_per_shader_stage: sampled_textures(supported),
        ..wgpu::Limits::default()
    }
}

fn sampled_textures(supported: &wgpu::Limits) -> u32 {
    RENDER_SAMPLED_TEXTURES_PER_STAGE
        .min(supported.max_sampled_textures_per_shader_stage)
        .max(wgpu::Limits::default().max_sampled_textures_per_shader_stage)
}

/// Options for [`GpuContext::new`].
#[derive(Clone, Copy, Debug)]
pub struct GpuConfig {
    /// Present with vsync (`AutoVsync`) when true, otherwise `AutoNoVsync`.
    pub vsync: bool,
    /// Features that are enabled when the adapter supports them and silently skipped otherwise.
    /// Check [`wgpu::Device::features`] to see what was granted.
    pub optional_features: wgpu::Features,
    /// Request the adapter's maximum `max_storage_buffer_binding_size` and `max_buffer_size`
    /// instead of the conservative defaults (needed for the multi-GB voxel brick pool).
    pub max_buffer_limits: bool,
    /// Configure the surface as `Bgra8Unorm` with `STORAGE_BINDING` (compute shaders write it
    /// directly) when the device has `Features::BGRA8UNORM_STORAGE` (request it in
    /// `optional_features`) and the surface supports it. The colours are then written sRGB
    /// encoded by the shaders; otherwise an sRGB format is chosen as usual.
    pub storage_surface: bool,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            vsync: true,
            optional_features: wgpu::Features::empty(),
            max_buffer_limits: false,
            storage_surface: false,
        }
    }
}

/// Result of trying to acquire the next frame.
#[derive(Debug)]
pub enum Frame {
    /// A texture ready to be rendered to and presented.
    Ready(wgpu::SurfaceTexture),
    /// No frame this time (surface was reconfigured, or the window is occluded). Skip rendering.
    Skip,
}

/// Owns the wgpu objects needed to render to one window.
pub struct GpuContext {
    /// The wgpu instance.
    pub instance: wgpu::Instance,
    /// The window surface.
    pub surface: wgpu::Surface<'static>,
    /// The selected physical adapter.
    pub adapter: wgpu::Adapter,
    /// The logical device.
    pub device: wgpu::Device,
    /// The command queue.
    pub queue: wgpu::Queue,
    /// Current surface configuration.
    pub config: wgpu::SurfaceConfiguration,
}

impl GpuContext {
    /// Creates the context for a window.
    ///
    /// `target` is typically an `Arc<winit::window::Window>`. `width`/`height` are the physical
    /// pixel size of the window. Uses the high-performance adapter; Metal is selected on macOS
    /// but other backends are not excluded.
    pub async fn new(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        options: GpuConfig,
    ) -> Result<Self, GpuError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance.create_surface(target)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
            })
            .await?;

        let info = adapter.get_info();
        tracing::info!(
            adapter = %info.name,
            backend = ?info.backend,
            device_type = ?info.device_type,
            driver = %info.driver,
            "selected GPU adapter"
        );
        let supported = adapter.limits();
        tracing::info!(limits = ?supported, "adapter limits");

        let mut required_limits = base_limits(&supported);
        if options.max_buffer_limits {
            required_limits = render_limits(&supported);
        }
        let required_features = options.optional_features & adapter.features();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("claudeworld device"),
                required_features,
                required_limits,
                ..Default::default()
            })
            .await?;
        tracing::info!(
            features = ?device.features(),
            max_storage_buffer_binding_size = device.limits().max_storage_buffer_binding_size,
            max_buffer_size = device.limits().max_buffer_size,
            "device created"
        );

        let caps = surface.get_capabilities(&adapter);
        let storage = options.storage_surface
            && device
                .features()
                .contains(wgpu::Features::BGRA8UNORM_STORAGE)
            && caps.usages.contains(wgpu::TextureUsages::STORAGE_BINDING)
            && caps.formats.contains(&wgpu::TextureFormat::Bgra8Unorm);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                if storage {
                    *f == wgpu::TextureFormat::Bgra8Unorm
                } else {
                    f.is_srgb()
                }
            })
            .or_else(|| caps.formats.first().copied())
            .ok_or(GpuError::IncompatibleSurface)?;
        let usage = if storage {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::STORAGE_BINDING
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .ok_or(GpuError::IncompatibleSurface)?;
        let present_mode = if options.vsync {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        let config = wgpu::SurfaceConfiguration {
            usage,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        tracing::info!(
            ?format,
            ?present_mode,
            frame_latency = config.desired_maximum_frame_latency,
            supported_present_modes = ?caps.present_modes,
            width = config.width,
            height = config.height,
            "surface configured"
        );

        Ok(Self {
            instance,
            surface,
            adapter,
            device,
            queue,
            config,
        })
    }

    /// Reconfigures the surface for a new physical size. Zero sizes (minimised) are clamped to 1.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    /// Information about the selected adapter.
    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    /// Acquires the next frame, reconfiguring the surface when it is outdated or lost.
    pub fn acquire_frame(&mut self) -> Result<Frame, GpuError> {
        use wgpu::CurrentSurfaceTexture as T;
        match self.surface.get_current_texture() {
            T::Success(texture) => Ok(Frame::Ready(texture)),
            T::Suboptimal(texture) => {
                // Still presentable; reconfigure after this frame is dropped by the caller.
                self.surface.configure(&self.device, &self.config);
                Ok(Frame::Ready(texture))
            }
            T::Outdated | T::Lost => {
                tracing::warn!("surface outdated or lost; reconfiguring");
                self.surface.configure(&self.device, &self.config);
                Ok(Frame::Skip)
            }
            T::Timeout | T::Occluded => Ok(Frame::Skip),
            T::Validation => Err(GpuError::SurfaceValidation),
        }
    }
}

/// A GPU device without a window or surface, for tools, tests and headless simulation runs.
pub struct HeadlessGpu {
    /// The wgpu instance.
    pub instance: wgpu::Instance,
    /// The selected physical adapter.
    pub adapter: wgpu::Adapter,
    /// The logical device.
    pub device: wgpu::Device,
    /// The command queue.
    pub queue: wgpu::Queue,
}

impl HeadlessGpu {
    /// Creates a device on the high-performance adapter without any surface. `options` is used
    /// like in [`GpuContext::new`] (`vsync` is ignored).
    pub async fn new(options: GpuConfig) -> Result<Self, GpuError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await?;
        let info = adapter.get_info();
        tracing::info!(adapter = %info.name, backend = ?info.backend, "headless GPU adapter");
        let supported = adapter.limits();
        let mut required_limits = base_limits(&supported);
        if options.max_buffer_limits {
            required_limits = render_limits(&supported);
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("claudeworld headless device"),
                required_features: options.optional_features & adapter.features(),
                required_limits,
                ..Default::default()
            })
            .await?;
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
        })
    }

    /// Blocking variant of [`HeadlessGpu::new`].
    pub fn new_blocking(options: GpuConfig) -> Result<Self, GpuError> {
        pollster::block_on(Self::new(options))
    }
}

/// Creates a shader module with all runtime checks (bounds checks, zero-initialisation) off.
///
/// The voxel ray marcher uses this: its innermost loops index large storage buffers millions of
/// times per frame and the checks cost about 15 % of the frame there.
///
/// # Safety
///
/// The caller must guarantee that the shader never indexes out of bounds and never reads an
/// uninitialised variable. A module that breaks this has undefined behaviour on the GPU.
#[allow(unsafe_code)]
pub unsafe fn create_unchecked_shader_module(
    device: &wgpu::Device,
    desc: wgpu::ShaderModuleDescriptor<'_>,
) -> wgpu::ShaderModule {
    // SAFETY: the caller upholds the contract documented above.
    unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
}
