//! Auto exposure of the smooth renderer (`smooth_exposure.wgsl`): a 64-bin log-luminance
//! histogram of the HDR scene colour at quarter resolution, a trimmed mean that decides a
//! target exposure, and a one-float buffer the resolve pass multiplies in before tone mapping.

pub(crate) const EXPOSURE_WGSL: &str = include_str!("../assets/shaders/smooth_exposure.wgsl");

/// Mid grey the scene is exposed towards (the "key").
pub(crate) const KEY: f32 = 0.18;
/// Key of a night scene (mean luminance under about 0.008, blending to [`KEY`] by 0.12; see
/// `NIGHT_KEY_LUM` in the shader): eye adaptation never lifts a moonlit night to a grey day, so
/// the dark stays dark and lamp light stands out warm against it.
pub(crate) const NIGHT_KEY: f32 = 0.11;
/// Exposure range: night stays readable, bright noon stays crisp.
pub(crate) const MIN_EXPOSURE: f32 = 0.25;
/// See [`MIN_EXPOSURE`].
pub(crate) const MAX_EXPOSURE: f32 = 24.0;
/// Exposure used when the scene gives no hint, and the pole the scene-referred exposure is mixed
/// with (see [`SCENE_REFERRED`]). Matches the fixed exposure the renderer used before the auto
/// exposure existed, so a mid-day scene looks as it did.
pub(crate) const BASE_EXPOSURE: f32 = 1.3;
/// Share of the exposure that follows the scene (0 would be a fixed exposure, 1 full auto
/// exposure): below 1 a dusk keeps its drama instead of being lit up to a mid-day brightness.
pub(crate) const SCENE_REFERRED: f32 = 0.75;
/// Adaptation speed (1/s) of the exposure towards its target.
pub(crate) const ADAPT_SPEED: f32 = 1.6;
/// `settings.exposure` of the default settings: the user exposure is relative to it.
pub(crate) const REFERENCE_USER_EXPOSURE: f32 = 1.6;

/// Uniform of both passes, mirrors `Params` in `smooth_exposure.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ExposureUniform {
    /// Size of the HDR target in pixels (xy), night key (z).
    pub size: [f32; 4],
    /// Key, min exposure, max exposure, scene-referred share.
    pub key: [f32; 4],
    /// Time step (s), adaptation speed (1/s), 1 to snap to the target, base exposure.
    pub adapt: [f32; 4],
}

/// The auto exposure passes and their buffers.
pub(crate) struct ExposureGpu {
    uniform: wgpu::Buffer,
    bins: wgpu::Buffer,
    state: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    bind: Option<wgpu::BindGroup>,
    histogram: wgpu::ComputePipeline,
    adapt: wgpu::ComputePipeline,
    /// Workgroups of the histogram pass (each covers 64 x 64 pixels).
    groups: (u32, u32),
}

impl ExposureGpu {
    /// Creates the pipelines and buffers.
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth exposure"),
            source: wgpu::ShaderSource::Wgsl(EXPOSURE_WGSL.into()),
        });
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform = buffer(
            "smooth exposure uniform",
            size_of::<ExposureUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let bins = buffer(
            "smooth exposure bins",
            64 * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let state = buffer(
            "smooth exposure state",
            16,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth exposure bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage(2),
                storage(3),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth exposure"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Self {
            histogram: make("cs_histogram"),
            adapt: make("cs_adapt"),
            uniform,
            bins,
            state,
            bgl,
            bind: None,
            groups: (1, 1),
        }
    }

    /// The buffer holding the adapted exposure (x of its first vec4), read by the resolve pass.
    pub(crate) fn state(&self) -> &wgpu::Buffer {
        &self.state
    }

    /// (Re)binds the HDR scene colour of `size` pixels.
    pub(crate) fn bind(
        &mut self,
        device: &wgpu::Device,
        hdr: &wgpu::TextureView,
        size: (u32, u32),
    ) {
        self.groups = (size.0.div_ceil(64), size.1.div_ceil(64));
        self.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth exposure bind"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.bins.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.state.as_entire_binding(),
                },
            ],
        }));
    }

    /// Uploads the per-frame parameters.
    pub(crate) fn write(&self, queue: &wgpu::Queue, uniform: &ExposureUniform) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
    }

    /// Records the histogram and the adapt pass.
    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let Some(bind) = &self.bind else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("smooth exposure"),
            timestamp_writes: timestamps,
        });
        pass.set_bind_group(0, bind, &[]);
        pass.set_pipeline(&self.histogram);
        pass.dispatch_workgroups(self.groups.0, self.groups.1, 1);
        pass.set_pipeline(&self.adapt);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposure_shader_validates() {
        let module = naga::front::wgsl::parse_str(EXPOSURE_WGSL).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
    }

    #[test]
    fn the_exposure_range_contains_the_base_exposure() {
        assert!((MIN_EXPOSURE..=MAX_EXPOSURE).contains(&BASE_EXPOSURE));
        assert!((0.0..=1.0).contains(&SCENE_REFERRED));
    }
}
