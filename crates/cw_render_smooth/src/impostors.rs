//! Octahedral tree impostors: every species is baked once into an 8 x 8 hemi-octahedral atlas
//! and all distant trees are drawn as camera-facing quads in one instanced draw.
//!
//! * **Bake** ([`ImpostorGpu::bake`]): for each of the 64 tiles the level 0 botanical mesh of a
//!   species (variation 0) is rendered orthographically from the tile's direction (the
//!   hemi-octahedral decode of the tile centre) at 128 x 128 px, into an array layer pair of
//!   1024 x 1024 `Rgba8Unorm`: albedo + coverage, and octahedral normal + ambient tint + leaf
//!   flag. One render pass per species, once at startup (or when the tree tier changes).
//! * **Draw** (`smooth_impostor.wgsl`): the quad blends the three nearest tiles with barycentric
//!   weights, each re-projected onto its own image plane, so orbiting never pops. Shading goes
//!   through the same `tree_shade` as the meshes.
//! * **Shadows** (`smooth_impostor_shadow.wgsl`): the quad faces the sun instead, so the tile of
//!   the sun's direction is exactly the silhouette the cascade needs. Only the last cascade
//!   draws impostors.

use crate::botanical::{BotanicalGpu, bot_vertex_layout};
use crate::trees::{Bucket, TreeInstGpu};
use cw_core::glam::{Mat4, Vec3, Vec4};

const COMMON_WGSL: &str = include_str!("../assets/shaders/smooth_impostor_common.wgsl");
const MAIN_WGSL: &str = include_str!("../assets/shaders/smooth_impostor.wgsl");
const SHADOW_WGSL: &str = include_str!("../assets/shaders/smooth_impostor_shadow.wgsl");
const BAKE_WGSL: &str = include_str!("../assets/shaders/smooth_impostor_bake.wgsl");

/// Tiles per atlas edge.
pub const TILES: u32 = 8;
/// Edge of one tile in pixels.
pub const TILE_PX: u32 = 128;
/// Edge of the atlas in pixels.
pub const ATLAS_PX: u32 = TILES * TILE_PX;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// The cascade that casts impostor shadows (the farthest one).
pub(crate) const SHADOW_CASCADE: usize = 2;
/// Bytes of one tile uniform: a matrix and a direction.
const TILE_UNIFORM_BYTES: u64 = 80;

/// Hemi-octahedral decode of `e` in `[-1, 1]^2` to a unit vector in the upper hemisphere.
pub fn hemi_oct_decode(e: [f32; 2]) -> Vec3 {
    let (tx, tz) = ((e[0] + e[1]) * 0.5, (e[0] - e[1]) * 0.5);
    Vec3::new(tx, 1.0 - tx.abs() - tz.abs(), tz).normalize_or(Vec3::Y)
}

/// Inverse of [`hemi_oct_decode`] for directions with `y >= 0`.
pub fn hemi_oct_encode(v: Vec3) -> [f32; 2] {
    let l1 = (v.x.abs() + v.y.abs() + v.z.abs()).max(1.0e-5);
    let (tx, tz) = (v.x / l1, v.z / l1);
    [tx + tz, tx - tz]
}

/// Direction from the tree to the baked camera of tile `(ix, iy)`.
pub fn tile_direction(ix: u32, iy: u32) -> Vec3 {
    let e = |i: u32| (i as f32 + 0.5) * (2.0 / TILES as f32) - 1.0;
    hemi_oct_decode([e(ix), e(iy)])
}

/// Orthographic view of a bounding sphere (`centre`, `radius`) from direction `dir`: the camera
/// the bake renders a tile with. Image axes are `right = normalize(y x dir)` and
/// `up = dir x right`, which `smooth_impostor_common.wgsl` mirrors.
pub fn tile_view_proj(dir: Vec3, centre: Vec3, radius: f32) -> Mat4 {
    let right = Vec3::Y.cross(dir).normalize_or(Vec3::X);
    let up = dir.cross(right);
    let eye = centre + dir * (radius * 2.0);
    // Right-handed view looking along -dir, then an orthographic projection to depth 0..1.
    let view = Mat4::from_cols(
        Vec4::new(right.x, up.x, dir.x, 0.0),
        Vec4::new(right.y, up.y, dir.y, 0.0),
        Vec4::new(right.z, up.z, dir.z, 0.0),
        Vec4::new(-right.dot(eye), -up.dot(eye), -dir.dot(eye), 1.0),
    );
    let (near, far) = (radius * 0.5, radius * 3.5);
    let proj = Mat4::from_cols(
        Vec4::new(1.0 / radius, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0 / radius, 0.0, 0.0),
        Vec4::new(0.0, 0.0, -1.0 / (far - near), 0.0),
        Vec4::new(0.0, 0.0, -near / (far - near), 1.0),
    );
    proj * view
}

/// WGSL of the main pass: the tree shader plus the impostor entry points.
pub(crate) fn main_wgsl(trees_main: &str) -> String {
    format!("{trees_main}\n{COMMON_WGSL}\n{MAIN_WGSL}")
}

/// WGSL of the shadow pass.
pub(crate) fn shadow_wgsl() -> String {
    format!(
        "{}\n{COMMON_WGSL}\n{SHADOW_WGSL}",
        crate::trees::DEFORM_WGSL
    )
}

/// The baked atlas, its bind group and the per-frame instance buckets.
pub(crate) struct ImpostorGpu {
    bgl: wgpu::BindGroupLayout,
    bake_bgl: wgpu::BindGroupLayout,
    bake_pipeline: wgpu::RenderPipeline,
    main_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    atlas: Option<Atlas>,
    main: Bucket,
    shadow: Bucket,
    /// Species slots that have an impostor, as (centre, radius) in unit-height tree space.
    species: Vec<(Vec3, f32)>,
    /// Milliseconds the last bake took on the CPU side (encoding and submission).
    pub(crate) bake_ms: f32,
    drawn: usize,
}

struct Atlas {
    _texture: wgpu::Texture,
    bind: wgpu::BindGroup,
    _species_buffer: wgpu::Buffer,
    bytes: u64,
}

impl ImpostorGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        trees_main_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
        cascade_bgl: &wgpu::BindGroupLayout,
        leaf_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth impostor bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bake_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth impostor bake bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(TILE_UNIFORM_BYTES),
                },
                count: None,
            }],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth impostor sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Bake pipeline.
        let bake_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth impostor bake"),
            source: wgpu::ShaderSource::Wgsl(BAKE_WGSL.into()),
        });
        let bake_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth impostor bake"),
            bind_group_layouts: &[Some(&bake_bgl), Some(leaf_bgl)],
            immediate_size: 0,
        });
        let bake_target = Some(wgpu::ColorTargetState {
            format: FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });
        let bake_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth impostor bake"),
            layout: Some(&bake_layout),
            vertex: wgpu::VertexState {
                module: &bake_module,
                entry_point: Some("vs_bake"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[bot_vertex_layout()],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &bake_module,
                entry_point: Some("fs_bake"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[bake_target.clone(), bake_target],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Instance layout: only the per-instance buffer; the quad comes from the vertex index.
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<TreeInstGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &crate::trees::INSTANCE_ATTRS,
        };
        let main_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth impostors"),
            source: wgpu::ShaderSource::Wgsl(main_wgsl(trees_main_wgsl).into()),
        });
        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth impostors"),
            bind_group_layouts: &[Some(frame_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let color_target = crate::renderer::opaque_targets(format);
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth impostors"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &main_module,
                entry_point: Some("vs_impostor"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: std::slice::from_ref(&instance_layout),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &main_module,
                entry_point: Some("fs_impostor"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth impostors shadow"),
            source: wgpu::ShaderSource::Wgsl(shadow_wgsl().into()),
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth impostors shadow"),
            bind_group_layouts: &[Some(cascade_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth impostors shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs_impostor_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: std::slice::from_ref(&instance_layout),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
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
            fragment: Some(wgpu::FragmentState {
                module: &shadow_module,
                entry_point: Some("fs_impostor_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            bgl,
            bake_bgl,
            bake_pipeline,
            main_pipeline,
            shadow_pipeline,
            sampler,
            atlas: None,
            main: Bucket::default(),
            shadow: Bucket::default(),
            species: Vec::new(),
            bake_ms: 0.0,
            drawn: 0,
        }
    }

    /// Bakes an impostor for every species slot of `bot` (replacing the previous atlas).
    pub(crate) fn bake(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bot: &BotanicalGpu) {
        let started = std::time::Instant::now();
        let n = bot.slot_count();
        self.species = (0..n)
            .map(|slot| {
                let (lo, hi) = bot.bounds(slot);
                let (lo, hi) = (Vec3::from(lo), Vec3::from(hi));
                // The bounding sphere of the box, a little padded, so no yaw clips the tree.
                ((lo + hi) * 0.5, (hi - lo).length() * 0.5 * 1.02)
            })
            .collect();
        if n == 0 {
            self.atlas = None;
            return;
        }
        let layers = (2 * n) as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth impostor atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_PX,
                height: ATLAS_PX,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth impostor bake depth"),
            size: wgpu::Extent3d {
                width: ATLAS_PX,
                height: ATLAS_PX,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());

        // One uniform per (species, tile), addressed with a dynamic offset.
        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment)
            .max(TILE_UNIFORM_BYTES.next_power_of_two());
        let per_species = u64::from(TILES * TILES);
        let mut bytes = vec![0u8; (align * per_species * n as u64) as usize];
        for (slot, &(centre, radius)) in self.species.iter().enumerate() {
            for iy in 0..TILES {
                for ix in 0..TILES {
                    let dir = tile_direction(ix, iy);
                    let m = tile_view_proj(dir, centre, radius);
                    let mut entry = [0.0f32; 20];
                    entry[..16].copy_from_slice(&m.to_cols_array());
                    entry[16..19].copy_from_slice(&dir.to_array());
                    let at =
                        ((slot as u64 * per_species + u64::from(iy * TILES + ix)) * align) as usize;
                    bytes[at..at + 80].copy_from_slice(bytemuck::cast_slice(&entry));
                }
            }
        }
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth impostor bake tiles"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniforms, 0, &bytes);
        let bake_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth impostor bake bind"),
            layout: &self.bake_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniforms,
                    offset: 0,
                    size: wgpu::BufferSize::new(TILE_UNIFORM_BYTES),
                }),
            }],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smooth impostor bake"),
        });
        for slot in 0..n {
            let Some(mesh) = bot.bake_mesh(slot) else {
                continue;
            };
            let layer_view = |layer: u32| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            };
            let (albedo, normal) = (layer_view(2 * slot as u32), layer_view(2 * slot as u32 + 1));
            let attachment = |view| wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smooth impostor bake"),
                color_attachments: &[Some(attachment(&albedo)), Some(attachment(&normal))],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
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
            pass.set_pipeline(&self.bake_pipeline);
            pass.set_bind_group(1, bot.leaf_group(), &[]);
            for iy in 0..TILES {
                for ix in 0..TILES {
                    let (x, y, s) = ((ix * TILE_PX) as f32, (iy * TILE_PX) as f32, TILE_PX);
                    pass.set_viewport(x, y, s as f32, s as f32, 0.0, 1.0);
                    pass.set_scissor_rect(ix * s, iy * s, s, s);
                    let offset =
                        ((slot as u64 * per_species + u64::from(iy * TILES + ix)) * align) as u32;
                    pass.set_bind_group(0, &bake_bind, &[offset]);
                    mesh.draw_single(&mut pass);
                }
            }
        }
        queue.submit([encoder.finish()]);

        let info: Vec<[f32; 4]> = self
            .species
            .iter()
            .map(|&(c, r)| [c.x, c.y, c.z, r])
            .collect();
        let species_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth impostor species"),
            size: (info.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&species_buffer, 0, bytemuck::cast_slice(&info));
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth impostor bind"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: species_buffer.as_entire_binding(),
                },
            ],
        });
        self.atlas = Some(Atlas {
            _texture: texture,
            bind,
            _species_buffer: species_buffer,
            bytes: u64::from(ATLAS_PX) * u64::from(ATLAS_PX) * 4 * u64::from(layers),
        });
        self.bake_ms = started.elapsed().as_secs_f32() * 1000.0;
    }

    /// Whether species slot `slot` has an impostor.
    pub(crate) fn has(&self, slot: usize) -> bool {
        self.atlas.is_some() && slot < self.species.len()
    }

    /// Culling bounds of an impostor of species `slot` standing at `rel` (camera relative),
    /// scaled to `height_m`: `(min, max)`.
    pub(crate) fn bounds(&self, slot: usize, rel: Vec3, height_m: f32) -> (Vec3, Vec3) {
        let (c, r) = self.species[slot];
        let centre = rel + c * height_m;
        let reach = Vec3::splat(r * height_m * 1.05);
        (centre - reach, centre + reach)
    }

    /// Uploads this frame's instances: `main` for the camera, `shadow` for the last cascade.
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        main: &[TreeInstGpu],
        shadow: &[TreeInstGpu],
    ) {
        self.main.upload(device, queue, main);
        self.shadow.upload(device, queue, shadow);
        self.drawn = main.len();
    }

    /// Impostors drawn by the main pass last frame.
    pub(crate) fn drawn(&self) -> usize {
        self.drawn
    }

    /// GPU bytes of the atlas and the instance buffers.
    pub(crate) fn bytes(&self) -> u64 {
        self.atlas.as_ref().map_or(0, |a| a.bytes) + self.main.bytes() + self.shadow.bytes()
    }

    pub(crate) fn draw_main(&self, pass: &mut wgpu::RenderPass<'_>, frame_bind: &wgpu::BindGroup) {
        let (Some(atlas), Some(buffer)) = (&self.atlas, &self.main.buffer) else {
            return;
        };
        if self.main.len == 0 {
            return;
        }
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        pass.set_bind_group(1, &atlas.bind, &[]);
        pass.set_vertex_buffer(0, buffer.slice(..));
        pass.draw(0..6, 0..self.main.len);
    }

    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
    ) {
        if cascade != SHADOW_CASCADE {
            return;
        }
        let (Some(atlas), Some(buffer)) = (&self.atlas, &self.shadow.buffer) else {
            return;
        };
        if self.shadow.len == 0 {
            return;
        }
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, cascade_bind, &[]);
        pass.set_bind_group(1, &atlas.bind, &[]);
        pass.set_vertex_buffer(0, buffer.slice(..));
        pass.draw(0..6, 0..self.shadow.len);
    }

    /// Reads back one layer of the atlas (RGBA8, `ATLAS_PX` square) for the tests.
    #[cfg(test)]
    pub(crate) fn read_layer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer: u32,
    ) -> Vec<u8> {
        let atlas = self.atlas.as_ref().expect("baked atlas");
        let row = ATLAS_PX * 4;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("impostor readback"),
            size: u64::from(row * ATLAS_PX),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &atlas._texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(ATLAS_PX),
                },
            },
            wgpu::Extent3d {
                width: ATLAS_PX,
                height: ATLAS_PX,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| assert!(r.is_ok()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = slice.get_mapped_range().to_vec();
        buffer.unmap();
        data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_64_tiles_look_from_the_upper_hemisphere_and_round_trip() {
        for iy in 0..TILES {
            for ix in 0..TILES {
                let d = tile_direction(ix, iy);
                assert!(d.y >= 0.0, "tile ({ix}, {iy}) looks from below: {d:?}");
                assert!((d.length() - 1.0).abs() < 1.0e-5);
                let e = hemi_oct_encode(d);
                let back = hemi_oct_decode(e);
                assert!((back - d).length() < 1.0e-4, "({ix}, {iy}): {d:?} {back:?}");
                // The encoded coordinates land on the tile centre.
                let (cx, cy) = (
                    (e[0] * 0.5 + 0.5) * TILES as f32 - 0.5,
                    (e[1] * 0.5 + 0.5) * TILES as f32 - 0.5,
                );
                assert!((cx - ix as f32).abs() < 1.0e-3 && (cy - iy as f32).abs() < 1.0e-3);
            }
        }
        // The whole square covers the hemisphere, the corners reach the horizon.
        for e in [
            [1.0, 1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [-1.0, -1.0],
            [1.0, 0.0],
        ] {
            assert!(hemi_oct_decode(e).y.abs() < 1.0e-5);
        }
        assert!((hemi_oct_decode([0.0, 0.0]) - Vec3::Y).length() < 1.0e-6);
    }

    #[test]
    fn the_bake_camera_matches_the_shader_image_axes() {
        let (centre, radius) = (Vec3::new(0.1, 0.5, -0.2), 0.7);
        for (ix, iy) in [(0, 0), (3, 5), (7, 2), (4, 4)] {
            let d = tile_direction(ix, iy);
            let m = tile_view_proj(d, centre, radius);
            let right = Vec3::Y.cross(d).normalize();
            let up = d.cross(right);
            let ndc = |p: Vec3| m.project_point3(p);
            let o = ndc(centre);
            assert!(o.x.abs() < 1.0e-5 && o.y.abs() < 1.0e-5 && (0.0..1.0).contains(&o.z));
            let r = ndc(centre + right * (radius * 0.5));
            let u = ndc(centre + up * (radius * 0.5));
            assert!((r.x - 0.5).abs() < 1.0e-4 && r.y.abs() < 1.0e-4, "{r:?}");
            assert!((u.y - 0.5).abs() < 1.0e-4 && u.x.abs() < 1.0e-4, "{u:?}");
            // Points nearer the camera get smaller depth.
            assert!(ndc(centre + d * radius).z < o.z);
        }
    }

    #[test]
    fn impostor_shaders_validate() {
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("impostors", main_wgsl(&crate::trees::main_wgsl(terrain))),
            ("impostors shadow", shadow_wgsl()),
            ("impostor bake", BAKE_WGSL.to_string()),
        ] {
            let module =
                naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }
}
