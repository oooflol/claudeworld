//! Screen-space grounding of the smooth renderer (`smooth_gtao.wgsl`): a half-resolution GTAO
//! pass that occludes the ambient light, and a full-resolution composite pass that adds contact
//! shadows to the direct light, combines both and applies the aerial perspective.
//!
//! The opaque pass writes the direct and the ambient light to separate targets, so the occlusion
//! never darkens the sun and the contact shadows never darken the sky light.

const GTAO_WGSL: &str = include_str!("../assets/shaders/smooth_gtao.wgsl");

/// Format of the half-resolution visibility target.
pub(crate) const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// WGSL of both passes: the terrain shader's lighting helpers plus the GTAO entry points.
pub(crate) fn gtao_wgsl(terrain: &str) -> String {
    format!("{terrain}\n{GTAO_WGSL}")
}

/// Size of the half-resolution visibility target for an internal size.
pub(crate) fn half_size(size: (u32, u32)) -> (u32, u32) {
    (size.0.div_ceil(2).max(1), size.1.div_ceil(2).max(1))
}

/// The textures the passes read and write.
pub(crate) struct GtaoInputs<'a> {
    /// Opaque depth (reverse-Z).
    pub depth: &'a wgpu::TextureView,
    /// Octahedral world normals.
    pub normal: &'a wgpu::TextureView,
    /// Direct light before occlusion and fog.
    pub direct: &'a wgpu::TextureView,
    /// Ambient light before occlusion and fog.
    pub ambient: &'a wgpu::TextureView,
    /// Half-resolution visibility written by the GTAO pass.
    pub ao: &'a wgpu::TextureView,
}

/// Pipelines and bind groups of the two passes.
pub(crate) struct GtaoPass {
    gtao_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    gtao_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    gtao_bind: Option<wgpu::BindGroup>,
    composite_bind: Option<wgpu::BindGroup>,
}

fn texture_entry(binding: u32, depth: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: if depth {
                wgpu::TextureSampleType::Depth
            } else {
                wgpu::TextureSampleType::Float { filterable: false }
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl GtaoPass {
    /// Builds the pipelines. `frame_bgl` is the layout of the frame bind group (group 0);
    /// `hdr_format` is the format of the composite target.
    pub(crate) fn new(
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        terrain_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth gtao"),
            source: wgpu::ShaderSource::Wgsl(gtao_wgsl(terrain_wgsl).into()),
        });
        let gtao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth gtao bgl"),
            entries: &[texture_entry(0, true), texture_entry(1, false)],
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth composite bgl"),
            entries: &[
                texture_entry(0, true),
                texture_entry(1, false),
                texture_entry(2, false),
                texture_entry(3, false),
                texture_entry(4, false),
            ],
        });
        let pipeline =
            |label: &str, bgl: &wgpu::BindGroupLayout, entry: &str, format: wgpu::TextureFormat| {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(frame_bgl), Some(bgl)],
                    immediate_size: 0,
                });
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_fullscreen"),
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
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
        Self {
            gtao_pipeline: pipeline("smooth gtao", &gtao_bgl, "fs_gtao", AO_FORMAT),
            composite_pipeline: pipeline(
                "smooth composite",
                &composite_bgl,
                "fs_composite",
                hdr_format,
            ),
            gtao_bgl,
            composite_bgl,
            gtao_bind: None,
            composite_bind: None,
        }
    }

    /// (Re)creates the bind groups for new targets.
    pub(crate) fn bind(&mut self, device: &wgpu::Device, inputs: &GtaoInputs<'_>) {
        fn entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }
        }
        self.gtao_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth gtao bind"),
            layout: &self.gtao_bgl,
            entries: &[entry(0, inputs.depth), entry(1, inputs.normal)],
        }));
        self.composite_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth composite bind"),
            layout: &self.composite_bgl,
            entries: &[
                entry(0, inputs.depth),
                entry(1, inputs.normal),
                entry(2, inputs.direct),
                entry(3, inputs.ambient),
                entry(4, inputs.ao),
            ],
        }));
    }

    /// Records the half-resolution GTAO pass into `target`. With `draw` false the target is only
    /// cleared to "fully open" (debug switch).
    pub(crate) fn encode_gtao(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame_bind: &wgpu::BindGroup,
        target: &wgpu::TextureView,
        draw: bool,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth gtao"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let (true, Some(bind)) = (draw, &self.gtao_bind) {
            pass.set_pipeline(&self.gtao_pipeline);
            pass.set_bind_group(0, frame_bind, &[]);
            pass.set_bind_group(1, bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Records the full-resolution composite pass: every pixel of `target` is overwritten.
    pub(crate) fn encode_composite(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame_bind: &wgpu::BindGroup,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth composite"),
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
        if let Some(bind) = &self.composite_bind {
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, frame_bind, &[]);
            pass.set_bind_group(1, bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
