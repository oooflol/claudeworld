//! The fused resolve (`cs_resolve` in `smooth_resolve.wgsl`): temporal upscale, tone map and
//! contrast adaptive sharpening in one compute pass, writing the history and the final colour
//! as storage textures. The two-pass fragment path in [`crate::resolve`] stays as the fallback.

/// Storage formats `cs_resolve` can write the final colour to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FusedTarget {
    /// The display texture (`Rgba8Unorm`), copied to the target by `fs_blit`, or an `Rgba8Unorm`
    /// storage target.
    Rgba,
    /// A `Bgra8Unorm` storage surface (needs `Features::BGRA8UNORM_STORAGE`).
    Bgra,
}

impl FusedTarget {
    /// The target kind for a storage-capable output of `format`, if `cs_resolve` can write it.
    pub(crate) fn for_format(device: &wgpu::Device, format: wgpu::TextureFormat) -> Option<Self> {
        match format {
            wgpu::TextureFormat::Rgba8Unorm => Some(Self::Rgba),
            wgpu::TextureFormat::Bgra8Unorm
                if device
                    .features()
                    .contains(wgpu::Features::BGRA8UNORM_STORAGE) =>
            {
                Some(Self::Bgra)
            }
            _ => None,
        }
    }
}

/// Output pixels produced per 16 x 16 workgroup (the outer 1-pixel ring feeds CAS).
const OUT_TILE: u32 = 14;
/// Workgroup memory `cs_resolve` declares (bytes): 256 * 4.
const WORKGROUP_BYTES: u32 = 256 * 4;

/// Pipelines and bind groups of the fused resolve.
pub(crate) struct FusedResolve {
    bgl_in: wgpu::BindGroupLayout,
    bgl_out: [Option<wgpu::BindGroupLayout>; 2],
    pipelines: [Option<wgpu::ComputePipeline>; 2],
    sampler: wgpu::Sampler,
    /// Per history source index: inputs plus the other history as the output.
    bind_in: Vec<wgpu::BindGroup>,
    /// The display texture as the output.
    bind_display: Option<wgpu::BindGroup>,
}

fn entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

fn texture(sample_type: wgpu::TextureSampleType) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    }
}

fn storage(format: wgpu::TextureFormat) -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format,
        view_dimension: wgpu::TextureViewDimension::D2,
    }
}

fn index(target: FusedTarget) -> usize {
    match target {
        FusedTarget::Rgba => 0,
        FusedTarget::Bgra => 1,
    }
}

impl FusedResolve {
    /// Builds the pipelines from the resolve shader `wgsl`, or `None` when the device cannot run
    /// them (too little workgroup memory or invocations).
    pub(crate) fn new(device: &wgpu::Device, wgsl: &str) -> Option<Self> {
        let limits = device.limits();
        if limits.max_compute_workgroup_storage_size < WORKGROUP_BYTES
            || limits.max_compute_invocations_per_workgroup < 256
        {
            return None;
        }
        let float = |filterable| wgpu::TextureSampleType::Float { filterable };
        let bgl_in = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth fused resolve bgl"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(1, texture(float(false))),
                entry(2, texture(float(false))),
                entry(3, texture(wgpu::TextureSampleType::Depth)),
                entry(4, texture(float(true))),
                entry(
                    5,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(
                    7,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(8, texture(float(true))),
                entry(9, texture(float(true))),
                entry(10, storage(crate::resolve::HISTORY_FORMAT)),
            ],
        });
        let bgra = device
            .features()
            .contains(wgpu::Features::BGRA8UNORM_STORAGE);
        let make_bgl = |format| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("smooth fused resolve out bgl"),
                entries: &[entry(0, storage(format))],
            })
        };
        let bgl_out = [
            Some(make_bgl(wgpu::TextureFormat::Rgba8Unorm)),
            bgra.then(|| make_bgl(wgpu::TextureFormat::Bgra8Unorm)),
        ];
        let make = |target: FusedTarget| {
            let source = match target {
                FusedTarget::Rgba => wgsl.to_owned(),
                FusedTarget::Bgra => wgsl.replace("rgba8unorm", "bgra8unorm"),
            };
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("smooth fused resolve"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let out_layout = bgl_out[index(target)].as_ref()?;
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("smooth fused resolve"),
                bind_group_layouts: &[Some(&bgl_in), Some(out_layout)],
                immediate_size: 0,
            });
            Some(
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("smooth fused resolve"),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some("cs_resolve"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                }),
            )
        };
        let pipelines = [
            make(FusedTarget::Rgba),
            bgra.then(|| make(FusedTarget::Bgra)).flatten(),
        ];
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth fused history sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Some(Self {
            bgl_in,
            bgl_out,
            pipelines,
            sampler,
            bind_in: Vec::new(),
            bind_display: None,
        })
    }

    /// (Re)creates the bind groups for new render targets; `inputs` is the resolve pass's
    /// `(uniform, hdr, velocity, depth, exposure, bloom, shafts)`.
    #[allow(clippy::type_complexity)] // one tuple of borrowed bindings
    pub(crate) fn bind(
        &mut self,
        device: &wgpu::Device,
        inputs: (
            &wgpu::Buffer,
            &wgpu::TextureView,
            &wgpu::TextureView,
            &wgpu::TextureView,
            &wgpu::Buffer,
            &wgpu::TextureView,
            &wgpu::TextureView,
        ),
        history: [&wgpu::TextureView; 2],
        display: &wgpu::TextureView,
    ) {
        let (uniform, hdr, velocity, depth, exposure, bloom, shafts) = inputs;
        let view = wgpu::BindingResource::TextureView;
        self.bind_in = (0..2)
            .map(|src| {
                let e = |binding, resource| wgpu::BindGroupEntry { binding, resource };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("smooth fused resolve bind"),
                    layout: &self.bgl_in,
                    entries: &[
                        e(0, uniform.as_entire_binding()),
                        e(1, view(hdr)),
                        e(2, view(velocity)),
                        e(3, view(depth)),
                        e(4, view(history[src])),
                        e(5, wgpu::BindingResource::Sampler(&self.sampler)),
                        e(7, exposure.as_entire_binding()),
                        e(8, view(bloom)),
                        e(9, view(shafts)),
                        e(10, view(history[1 - src])),
                    ],
                })
            })
            .collect();
        self.bind_display = self.bind_out(device, FusedTarget::Rgba, display);
    }

    fn bind_out(
        &self,
        device: &wgpu::Device,
        target: FusedTarget,
        view: &wgpu::TextureView,
    ) -> Option<wgpu::BindGroup> {
        let layout = self.bgl_out[index(target)].as_ref()?;
        Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth fused resolve out"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            }],
        }))
    }

    /// Whether the pipeline for `target` exists.
    pub(crate) fn supports(&self, target: FusedTarget) -> bool {
        self.pipelines[index(target)].is_some()
    }

    /// Resolves history `src` into the other history and the final colour into `out` (a storage
    /// view of kind `target`), or into the display texture when `out` is `None`. `output` is the
    /// output size in pixels.
    pub(crate) fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: usize,
        out: Option<(FusedTarget, &wgpu::TextureView)>,
        output: (u32, u32),
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let target = out.map_or(FusedTarget::Rgba, |(t, _)| t);
        let (Some(pipeline), Some(display)) = (&self.pipelines[index(target)], &self.bind_display)
        else {
            return;
        };
        let direct = out.and_then(|(t, view)| self.bind_out(device, t, view));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("smooth fused resolve"),
            timestamp_writes: timestamps,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind_in[src], &[]);
        pass.set_bind_group(1, direct.as_ref().unwrap_or(display), &[]);
        pass.dispatch_workgroups(output.0.div_ceil(OUT_TILE), output.1.div_ceil(OUT_TILE), 1);
    }
}
