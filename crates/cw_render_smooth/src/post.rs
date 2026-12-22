//! Post effects of the smooth renderer (`smooth_post.wgsl`): a Dual-Kawase bloom and screen-space
//! radial sun shafts. Both run on the finished internal-resolution HDR frame and hand their
//! results to the resolve pass, which adds them right before tone mapping.
//!
//! Bloom: a prefilter down to half resolution (soft knee threshold on the exposed colour), three
//! more downsamples (`1/4 .. 1/32`) and four upsamples that each add the mip of their size back.
//! Shafts: a quarter-resolution sky mask weighted towards the projected sun, then a 24-tap radial
//! blur towards the sun.

const TERRAIN_WGSL: &str = include_str!("../assets/shaders/smooth_terrain.wgsl");
const POST_WGSL: &str = include_str!("../assets/shaders/smooth_post.wgsl");

/// Format of the shaft textures.
pub(crate) const SHAFT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Mips of the bloom downsample chain: `1/2, 1/4, 1/8, 1/16, 1/32` of the internal size.
pub(crate) const BLOOM_MIPS: usize = 5;
/// Exposed linear brightness above which the bloom starts.
pub(crate) const BLOOM_THRESHOLD: f32 = 1.2;
/// Width of the soft knee below the threshold.
pub(crate) const BLOOM_KNEE: f32 = 0.5;

/// WGSL of the post passes: terrain lighting (frame uniform, sun colour) and the post shader.
pub(crate) fn post_wgsl() -> String {
    format!("{TERRAIN_WGSL}\n{POST_WGSL}")
}

/// `struct PostU` of `smooth_post.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PostUniform {
    /// 1 / source size (xy), threshold (z), knee (w).
    a: [f32; 4],
    /// Target size (xy) and depth buffer size (zw) in pixels.
    b: [f32; 4],
}

/// Size of bloom mip `i` (0 is half the internal size).
pub(crate) fn bloom_size(internal: (u32, u32), i: usize) -> (u32, u32) {
    (
        (internal.0 >> (i + 1)).max(1),
        (internal.1 >> (i + 1)).max(1),
    )
}

/// Size of the shaft textures: a quarter of the internal size.
pub(crate) fn shaft_size(internal: (u32, u32)) -> (u32, u32) {
    ((internal.0 / 4).max(1), (internal.1 / 4).max(1))
}

/// One fullscreen draw: its pipeline index, bind group and target.
struct Step {
    pipeline: usize,
    bind: wgpu::BindGroup,
    target: wgpu::TextureView,
}

/// Textures, pipelines and bind groups of the bloom and shaft passes.
pub(crate) struct PostPass {
    bgl: wgpu::BindGroupLayout,
    /// `pre`, `down`, `up`, `mask`, `blur`.
    pipelines: [wgpu::RenderPipeline; 5],
    sampler: wgpu::Sampler,
    hdr_format: wgpu::TextureFormat,
    steps: Vec<Step>,
    bloom: Option<wgpu::TextureView>,
    shafts: Option<wgpu::TextureView>,
    /// Textures kept alive for their views.
    _textures: Vec<wgpu::Texture>,
}

const PRE: usize = 0;
const DOWN: usize = 1;
const UP: usize = 2;
const MASK: usize = 3;
const BLUR: usize = 4;

impl PostPass {
    /// Builds the pipelines; the bloom chain uses `hdr_format`.
    pub(crate) fn new(
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        frame_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth post"),
            source: wgpu::ShaderSource::Wgsl(post_wgsl().into()),
        });
        let tex = |binding, depth: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: if depth {
                    wgpu::TextureSampleType::Depth
                } else {
                    wgpu::TextureSampleType::Float { filterable: true }
                },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth post bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex(1, false),
                tex(2, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex(5, true),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth post"),
            bind_group_layouts: &[Some(frame_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let make = |entry: &str, format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_post"),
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
        let pipelines = [
            make("fs_bloom_pre", hdr_format),
            make("fs_bloom_down", hdr_format),
            make("fs_bloom_up", hdr_format),
            make("fs_shaft_mask", SHAFT_FORMAT),
            make("fs_shaft_blur", SHAFT_FORMAT),
        ];
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth post sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            bgl,
            pipelines,
            sampler,
            hdr_format,
            steps: Vec::new(),
            bloom: None,
            shafts: None,
            _textures: Vec::new(),
        }
    }

    /// The bloom result (half internal resolution), once bound.
    pub(crate) fn bloom_view(&self) -> Option<&wgpu::TextureView> {
        self.bloom.as_ref()
    }

    /// The shafts result (quarter internal resolution), once bound.
    pub(crate) fn shafts_view(&self) -> Option<&wgpu::TextureView> {
        self.shafts.as_ref()
    }

    /// (Re)creates the textures and bind groups for an internal size, the HDR frame, the opaque
    /// depth and the exposure state.
    pub(crate) fn bind(
        &mut self,
        device: &wgpu::Device,
        internal: (u32, u32),
        hdr: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        exposure: &wgpu::Buffer,
    ) {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let mut textures = Vec::new();
        let mut make = |label: &str, size: (u32, u32), format| {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            });
            let v = t.create_view(&wgpu::TextureViewDescriptor::default());
            textures.push(t);
            v
        };
        let down: Vec<_> = (0..BLOOM_MIPS)
            .map(|i| {
                make(
                    "smooth bloom down",
                    bloom_size(internal, i),
                    self.hdr_format,
                )
            })
            .collect();
        let up: Vec<_> = (0..BLOOM_MIPS - 1)
            .map(|i| make("smooth bloom up", bloom_size(internal, i), self.hdr_format))
            .collect();
        let shaft_px = shaft_size(internal);
        let mask = make("smooth shaft mask", shaft_px, SHAFT_FORMAT);
        let shafts = make("smooth shafts", shaft_px, SHAFT_FORMAT);

        let depth_px = [internal.0 as f32, internal.1 as f32];
        let bind = |src_px: (u32, u32),
                    dst_px: (u32, u32),
                    src: &wgpu::TextureView,
                    add: &wgpu::TextureView| {
            let u = PostUniform {
                a: [
                    1.0 / src_px.0 as f32,
                    1.0 / src_px.1 as f32,
                    BLOOM_THRESHOLD,
                    BLOOM_KNEE,
                ],
                b: [dst_px.0 as f32, dst_px.1 as f32, depth_px[0], depth_px[1]],
            };
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smooth post uniform"),
                size: size_of::<PostUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: true,
            });
            buffer
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(bytemuck::bytes_of(&u));
            buffer.unmap();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("smooth post bind"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(add),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: exposure.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                ],
            })
        };
        let mut steps = Vec::new();
        let clone = |v: &wgpu::TextureView| v.clone();
        // Prefilter: HDR frame -> down[0].
        steps.push(Step {
            pipeline: PRE,
            bind: bind(internal, bloom_size(internal, 0), hdr, hdr),
            target: clone(&down[0]),
        });
        for i in 1..BLOOM_MIPS {
            steps.push(Step {
                pipeline: DOWN,
                bind: bind(
                    bloom_size(internal, i - 1),
                    bloom_size(internal, i),
                    &down[i - 1],
                    &down[i - 1],
                ),
                target: clone(&down[i]),
            });
        }
        // Upsample: up[i] = up(previous smaller level) + down[i].
        for i in (0..BLOOM_MIPS - 1).rev() {
            let smaller = if i == BLOOM_MIPS - 2 {
                &down[BLOOM_MIPS - 1]
            } else {
                &up[i + 1]
            };
            steps.push(Step {
                pipeline: UP,
                bind: bind(
                    bloom_size(internal, i + 1),
                    bloom_size(internal, i),
                    smaller,
                    &down[i],
                ),
                target: clone(&up[i]),
            });
        }
        steps.push(Step {
            pipeline: MASK,
            bind: bind(internal, shaft_px, hdr, hdr),
            target: clone(&mask),
        });
        steps.push(Step {
            pipeline: BLUR,
            bind: bind(shaft_px, shaft_px, &mask, &mask),
            target: clone(&shafts),
        });
        self.steps = steps;
        self.bloom = Some(up[0].clone());
        self.shafts = Some(shafts);
        self._textures = textures;
    }

    /// Encodes bloom and shafts (one pass per step; the frame bind group is group 0).
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder, frame: &wgpu::BindGroup) {
        for step in &self.steps {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smooth post"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &step.target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipelines[step.pipeline]);
            pass.set_bind_group(0, frame, &[]);
            pass.set_bind_group(1, &step.bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_post_shader_validates() {
        let module = naga::front::wgsl::parse_str(&post_wgsl()).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("valid");
    }

    #[test]
    fn the_mips_halve_down_to_one_thirty_second() {
        let s = (1600, 900);
        assert_eq!(bloom_size(s, 0), (800, 450));
        assert_eq!(bloom_size(s, 4), (50, 28));
        assert_eq!(shaft_size(s), (400, 225));
        assert_eq!(bloom_size((1, 1), 4), (1, 1));
        assert_eq!(size_of::<PostUniform>(), 32);
    }
}
