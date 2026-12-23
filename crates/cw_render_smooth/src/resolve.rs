//! The resolve passes of the smooth renderer (`smooth_resolve.wgsl`): the temporal upscaler that
//! turns the jittered internal-resolution HDR frame into the output-resolution history, and the
//! present pass that tone maps and sharpens the history into the surface. The fused compute
//! variant ([`crate::resolve_fused`]) does both in one pass where it can.

use crate::resolve_fused::{FusedResolve, FusedTarget};

const RESOLVE_WGSL: &str = include_str!("../assets/shaders/smooth_resolve.wgsl");

/// Format of the history textures: linear HDR colour plus the view depth in alpha.
pub(crate) const HISTORY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Format of the display texture: tone mapped, sRGB encoded colour.
pub(crate) const DISPLAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Uniform of the resolve passes, mirrors `Resolve` in `smooth_resolve.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ResolveUniform {
    /// Output size (xy) and internal size (zw) in pixels.
    pub sizes: [f32; 4],
    /// Sample offset in pixels (xy), history weight (z), history valid flag (w).
    pub jitter_hist: [f32; 4],
    /// Sharpness, 1 when the surface is sRGB, near plane in metres, exposure multiplier (0 for
    /// the debug views, which are shown unexposed).
    pub misc: [f32; 4],
}

/// Pipelines, bind groups and uniform of the two resolve passes.
pub(crate) struct ResolvePass {
    pipeline_resolve: wgpu::RenderPipeline,
    pipeline_present: wgpu::RenderPipeline,
    pipeline_blit: wgpu::RenderPipeline,
    bgl_resolve: wgpu::BindGroupLayout,
    bgl_present: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    /// Per history index: the resolve pass reading that history.
    bind_resolve: Vec<wgpu::BindGroup>,
    /// The present pass reading the display texture.
    bind_present: Option<wgpu::BindGroup>,
    /// The fused compute resolve, when the device can run it.
    fused: Option<FusedResolve>,
}

fn texture_entry(binding: u32, filterable: bool, depth: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: if depth {
                wgpu::TextureSampleType::Depth
            } else {
                wgpu::TextureSampleType::Float { filterable }
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn uniform_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const F32_ALIASES: &str =
    "alias hf = f32;\nalias hvec2 = vec2<f32>;\nalias hvec3 = vec3<f32>;\nalias hvec4 = vec4<f32>;";
const F16_ALIASES: &str = "enable f16;\nalias hf = f16;\nalias hvec2 = vec2<f16>;\nalias hvec3 = vec3<f16>;\nalias hvec4 = vec4<f16>;";

/// Switches the `hf`/`hvec*` aliases in `wgsl` to `f16` when `Features::SHADER_F16` is present.
pub(crate) fn with_half_types(device: &wgpu::Device, wgsl: &str) -> String {
    if device.features().contains(wgpu::Features::SHADER_F16) {
        wgsl.replacen(F32_ALIASES, F16_ALIASES, 1)
    } else {
        wgsl.to_owned()
    }
}

impl ResolvePass {
    /// Builds the pipelines; the present pass writes `surface_format`.
    pub(crate) fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let wgsl = with_half_types(device, RESOLVE_WGSL);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth resolve"),
            source: wgpu::ShaderSource::Wgsl(wgsl.as_str().into()),
        });
        let bgl_resolve = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth resolve bgl"),
            entries: &[
                uniform_entry(),
                texture_entry(1, false, false),
                texture_entry(2, false, false),
                texture_entry(3, false, true),
                texture_entry(4, true, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // Bloom and sun shafts (smooth_post.wgsl), added before tone mapping.
                texture_entry(8, true, false),
                texture_entry(9, true, false),
                // The adapted exposure of the auto exposure pass.
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bgl_present = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth present bgl"),
            entries: &[uniform_entry(), texture_entry(6, false, false)],
        });
        let make = |label: &str,
                    bgl: &wgpu::BindGroupLayout,
                    entry: &str,
                    formats: &[wgpu::TextureFormat]| {
            let targets: Vec<_> = formats
                .iter()
                .map(|&format| {
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })
                })
                .collect();
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_full"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline_resolve = make(
            "smooth resolve",
            &bgl_resolve,
            "fs_resolve",
            &[HISTORY_FORMAT, DISPLAY_FORMAT],
        );
        let pipeline_present = make(
            "smooth present",
            &bgl_present,
            "fs_present",
            &[surface_format],
        );
        let pipeline_blit = make("smooth blit", &bgl_present, "fs_blit", &[surface_format]);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth history sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth resolve uniform"),
            size: size_of::<ResolveUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline_resolve,
            pipeline_present,
            pipeline_blit,
            bgl_resolve,
            bgl_present,
            sampler,
            uniform,
            bind_resolve: Vec::new(),
            bind_present: None,
            fused: FusedResolve::new(device, &wgsl),
        }
    }

    /// (Re)creates the bind groups for new render targets.
    #[allow(clippy::too_many_arguments)] // one resource per binding
    pub(crate) fn bind(
        &mut self,
        device: &wgpu::Device,
        hdr: &wgpu::TextureView,
        velocity: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        history: [&wgpu::TextureView; 2],
        display: &wgpu::TextureView,
        exposure: &wgpu::Buffer,
        bloom: &wgpu::TextureView,
        shafts: &wgpu::TextureView,
        fused_storage: bool,
    ) {
        self.bind_resolve = history
            .iter()
            .map(|h| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("smooth resolve bind"),
                    layout: &self.bgl_resolve,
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
                            resource: wgpu::BindingResource::TextureView(velocity),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(h),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: exposure.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(bloom),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(shafts),
                        },
                    ],
                })
            })
            .collect();
        if let Some(fused) = self.fused.as_mut()
            && fused_storage
        {
            fused.bind(
                device,
                (&self.uniform, hdr, velocity, depth, exposure, bloom, shafts),
                history,
                display,
            );
        }
        self.bind_present = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth present bind"),
            layout: &self.bgl_present,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(display),
                },
            ],
        }));
    }

    /// Uploads the per-frame parameters.
    pub(crate) fn write(&self, queue: &wgpu::Queue, uniform: &ResolveUniform) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
    }

    /// Upscales the internal frame into the history `dst` and the display texture, blending the
    /// history `src`.
    pub(crate) fn encode_resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: usize,
        dst: &wgpu::TextureView,
        display: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth resolve"),
            color_attachments: &[dst, display].map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })
            }),
            depth_stencil_attachment: None,
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline_resolve);
        pass.set_bind_group(0, &self.bind_resolve[src], &[]);
        pass.draw(0..3, 0..1);
    }

    /// Whether the fused resolve can run, writing the display texture (`None`) or a storage
    /// target of kind `target`.
    pub(crate) fn fused_supports(&self, target: Option<FusedTarget>) -> bool {
        self.fused
            .as_ref()
            .is_some_and(|f| target.is_none_or(|t| f.supports(t)))
    }

    /// The fused resolve of history `src`: see [`FusedResolve::encode`].
    pub(crate) fn encode_fused(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: usize,
        out: Option<(FusedTarget, &wgpu::TextureView)>,
        output: (u32, u32),
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        if let Some(fused) = &self.fused {
            fused.encode(device, encoder, src, out, output, timestamps);
        }
    }

    /// Sharpens the display texture into `target`.
    pub(crate) fn encode_present(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        self.encode_display(encoder, target, &self.pipeline_present, timestamps);
    }

    /// Copies the display texture (the fused resolve's sharpened output) into `target`.
    pub(crate) fn encode_blit(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        self.encode_display(encoder, target, &self.pipeline_blit, timestamps);
    }

    fn encode_display(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        pipeline: &wgpu::RenderPipeline,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth present"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, self.bind_present.as_ref(), &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Halton sequence value of `index` (1-based) in `base`, in `[0, 1)`.
pub(crate) fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    while index > 0 {
        f /= base as f32;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// Sub-pixel jitter of frame `frame` in pixels, each component in `[-0.5, 0.5)`: the 16-sample
/// Halton(2, 3) sequence.
pub(crate) fn jitter_px(frame: u32) -> [f32; 2] {
    let i = frame % 16 + 1;
    [halton(i, 2) - 0.5, halton(i, 3) - 0.5]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_matches_the_known_sequence() {
        let h2: Vec<f32> = (1..=4).map(|i| halton(i, 2)).collect();
        assert_eq!(h2, vec![0.5, 0.25, 0.75, 0.125]);
        assert!((halton(2, 3) - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn jitter_covers_the_pixel_and_repeats_every_16_frames() {
        for f in 0..32 {
            let [x, y] = jitter_px(f);
            assert!(
                (-0.5..0.5).contains(&x) && (-0.5..0.5).contains(&y),
                "{x} {y}"
            );
            assert_eq!(jitter_px(f), jitter_px(f + 16));
        }
        let distinct: std::collections::BTreeSet<_> = (0..16)
            .map(|f| {
                let [x, y] = jitter_px(f);
                ((x * 1000.0) as i32, (y * 1000.0) as i32)
            })
            .collect();
        assert_eq!(distinct.len(), 16);
    }

    #[test]
    fn resolve_shader_validates() {
        let module = naga::front::wgsl::parse_str(RESOLVE_WGSL).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
    }
}
