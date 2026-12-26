//! Octahedral tree impostors: species are baked into 8 x 8 hemi-octahedral atlases and all
//! distant trees are drawn as camera-facing quads in one instanced draw.
//!
//! * **Bake** ([`ImpostorGpu::bake_pending`]): for each of the 64 tiles the level 0 botanical mesh
//!   of a species (variation 0) is rendered orthographically from the tile's direction (the
//!   hemi-octahedral decode of the tile centre) at 96 x 96 px, into an array layer pair of
//!   768 x 768 `Rgba8Unorm`: albedo + coverage, and octahedral normal + ambient tint + leaf
//!   flag. One render pass per species, **on demand**: only [`RESIDENT_SPECIES`] species are
//!   resident at once (least recently used evicted), which keeps the atlas at about 50 MiB
//!   instead of one layer pair for every species of the plant catalogue.
//! * **Mips** ([`build_mips`]): the rest of the chain (down to 1 x 1) is built on the CPU from
//!   the baked level 0 with premultiplied box filtering, and every coarser level's coverage is
//!   rescaled so that the share of texels above the alpha cut-off matches level 0: distant
//!   crowns neither thin out nor shimmer.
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
pub const TILE_PX: u32 = 96;
/// Edge of the atlas in pixels.
pub const ATLAS_PX: u32 = TILES * TILE_PX;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Species that are resident in the atlas at once (one albedo and one normal layer each).
pub const RESIDENT_SPECIES: usize = 8;
/// Mip levels of the atlas: 768, 384, ... 3, 1 (the shader only samples the levels at which a
/// tile still is a whole number of texels, see `IMP_MAX_LOD`).
pub const MIP_LEVELS: u32 = 10;
/// Species baked per frame at most (a bake renders 64 tiles and reads them back for the mips).
const MAX_BAKES_PER_FRAME: usize = 2;
/// Alpha above which a texel counts as covered (the shader's cut-off).
const ALPHA_CUTOFF: f32 = 0.5;
/// Floats per species in the info buffer: sphere centre and radius, then the resident layer.
const INFO_FLOATS: usize = 8;
/// The cascade that casts impostor shadows (the farthest one).
pub(crate) const SHADOW_CASCADE: usize = 2;
/// Bytes of one tile uniform: a matrix and a direction.
const TILE_UNIFORM_BYTES: u64 = 80;

/// Bytes of the whole atlas texture: every layer with its mip chain.
fn atlas_bytes() -> u64 {
    let per_layer: u64 = (0..MIP_LEVELS)
        .map(|k| {
            let edge = u64::from((ATLAS_PX >> k).max(1));
            edge * edge * 4
        })
        .sum();
    per_layer * (2 * RESIDENT_SPECIES) as u64
}

/// One coarser level of an impostor layer pair: `size` x `size` RGBA8 texels of each layer.
pub(crate) struct Mip {
    /// Edge in texels.
    pub size: usize,
    /// Albedo (premultiplied by coverage) and coverage.
    pub albedo: Vec<u8>,
    /// Octahedral normal, ambient tint and leaf flag (all premultiplied by coverage).
    pub normal: Vec<u8>,
}

/// Averages `src` (`sw` x `sw` RGBA floats) down to `dw` x `dw`; every destination texel takes
/// the integer block of source texels it covers (3 x 3 for the last 3 -> 1 step).
fn downsample(src: &[[f32; 4]], sw: usize, dw: usize) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(dw * dw);
    for y in 0..dw {
        let (y0, y1) = (y * sw / dw, ((y + 1) * sw / dw).max(y * sw / dw + 1));
        for x in 0..dw {
            let (x0, x1) = (x * sw / dw, ((x + 1) * sw / dw).max(x * sw / dw + 1));
            let mut acc = [0.0f32; 4];
            for sy in y0..y1 {
                for sx in x0..x1 {
                    for (a, v) in acc.iter_mut().zip(src[sy * sw + sx]) {
                        *a += v;
                    }
                }
            }
            let inv = 1.0 / ((y1 - y0) * (x1 - x0)) as f32;
            out.push(acc.map(|v| v * inv));
        }
    }
    out
}

/// Share of `alpha` values at or above the cut-off.
fn covered_fraction(alpha: impl Iterator<Item = f32>) -> f32 {
    let (mut n, mut covered) = (0usize, 0usize);
    for a in alpha {
        n += 1;
        covered += usize::from(a >= ALPHA_CUTOFF - 1.0e-4);
    }
    covered as f32 / n.max(1) as f32
}

/// The factor that lifts (or lowers) `alpha` so that the share of values at or above the cut-off
/// becomes `target` again; `1.0` when nothing was covered at level 0.
fn coverage_scale(alpha: &[f32], target: f32) -> f32 {
    if target <= 0.0 || alpha.is_empty() {
        return 1.0;
    }
    let mut sorted: Vec<f32> = alpha.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let want = target * sorted.len() as f32;
    // Texels at or above a threshold `t` are exactly those at or above the cut-off after
    // scaling by `cut-off / t`. Of the distinct values (alpha is quantised at the first mips)
    // take the threshold whose count comes closest to the wanted one.
    let mut threshold = sorted[0];
    let mut best = f32::MAX;
    for (i, &t) in sorted.iter().enumerate() {
        if t <= 1.0e-4 {
            break;
        }
        // `i + 1` texels are >= t when `t` is the last of its run.
        if sorted.get(i + 1) == Some(&t) {
            continue;
        }
        let err = ((i + 1) as f32 - want).abs();
        if err < best {
            best = err;
            threshold = t;
        }
    }
    if threshold <= 1.0e-4 {
        return 1.0;
    }
    (ALPHA_CUTOFF / threshold).clamp(0.25, 8.0)
}

/// Builds levels 1.. of an impostor layer pair from its level 0 (`size` x `size` RGBA8, both
/// layers premultiplied by coverage): box filtered, then every channel of a level is scaled so
/// that the share of texels with coverage above the cut-off equals level 0's. Without that,
/// averaging thins sparse crowns out with distance and they shimmer as the level changes.
pub(crate) fn build_mips(albedo0: &[u8], normal0: &[u8], size: usize) -> Vec<Mip> {
    let to_f = |bytes: &[u8]| -> Vec<[f32; 4]> {
        bytes
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2], p[3]].map(|v| f32::from(v) / 255.0))
            .collect()
    };
    let to_u8 = |v: &[[f32; 4]]| -> Vec<u8> {
        v.iter()
            .flatten()
            .map(|&c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    };
    let (mut albedo, mut normal) = (to_f(albedo0), to_f(normal0));
    let target = covered_fraction(albedo.iter().map(|p| p[3]));
    let (mut edge, mut mips) = (size, Vec::new());
    while edge > 1 {
        let next = (edge / 2).max(1);
        albedo = downsample(&albedo, edge, next);
        normal = downsample(&normal, edge, next);
        edge = next;
        let alpha: Vec<f32> = albedo.iter().map(|p| p[3]).collect();
        let s = coverage_scale(&alpha, target);
        for p in albedo.iter_mut().chain(normal.iter_mut()) {
            *p = p.map(|v| (v * s).min(1.0));
        }
        mips.push(Mip {
            size: edge,
            albedo: to_u8(&albedo),
            normal: to_u8(&normal),
        });
    }
    mips
}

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

/// WGSL of the bake pass.
fn bake_wgsl() -> String {
    format!("{}\n{BAKE_WGSL}", crate::foliage_tex::bark_wgsl())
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

/// Which species live in which of the [`RESIDENT_SPECIES`] atlas layer pairs: a small
/// least-recently-used cache. A species used in the current frame is never evicted.
#[derive(Clone, Debug, Default)]
pub(crate) struct ResidentSet {
    species: [Option<usize>; RESIDENT_SPECIES],
    last_used: [u64; RESIDENT_SPECIES],
    frame: u64,
}

impl ResidentSet {
    /// Starts a frame: species touched from now on are protected from eviction.
    pub(crate) fn begin_frame(&mut self) {
        self.frame += 1;
    }

    /// The layer pair of `species`, if resident.
    pub(crate) fn layer_of(&self, species: usize) -> Option<usize> {
        self.species.iter().position(|&s| s == Some(species))
    }

    /// Marks `species` used this frame; `true` if it is resident.
    pub(crate) fn touch(&mut self, species: usize) -> bool {
        match self.layer_of(species) {
            Some(layer) => {
                self.last_used[layer] = self.frame;
                true
            }
            None => false,
        }
    }

    /// Reserves a layer pair for `species`: a free one, else the least recently used one that was
    /// not touched this frame (its species is evicted). `None` if every layer is in use.
    pub(crate) fn claim(&mut self, species: usize) -> Option<usize> {
        if let Some(layer) = self.layer_of(species) {
            self.last_used[layer] = self.frame;
            return Some(layer);
        }
        let layer = self.species.iter().position(Option::is_none).or_else(|| {
            (0..RESIDENT_SPECIES)
                .filter(|&l| self.last_used[l] < self.frame)
                .min_by_key(|&l| self.last_used[l])
        })?;
        self.species[layer] = Some(species);
        self.last_used[layer] = self.frame;
        Some(layer)
    }

    /// Frees the layer pair of a species whose bake failed.
    fn release(&mut self, layer: usize) {
        self.species[layer] = None;
    }

    /// Evicts everything (the botanical meshes changed).
    pub(crate) fn clear(&mut self) {
        self.species = [None; RESIDENT_SPECIES];
    }
}

/// The atlas, its bind group and the per-frame instance buckets.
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
    /// Species slots that can have an impostor, as (centre, radius) in unit-height tree space,
    /// and the season class of their foliage.
    species: Vec<(Vec3, f32, u32)>,
    resident: ResidentSet,
    /// Species that were asked for while not resident.
    pending: std::collections::BTreeSet<usize>,
    /// Milliseconds the last bake took (encoding, submission, readback and mips).
    pub(crate) bake_ms: f32,
    /// Species baked since the last [`Self::reset`].
    pub(crate) bakes: u32,
    drawn: usize,
}

struct Atlas {
    texture: wgpu::Texture,
    bind: wgpu::BindGroup,
    species_buffer: wgpu::Buffer,
    bake_depth_view: wgpu::TextureView,
    bake_uniforms: wgpu::Buffer,
    bake_bind: wgpu::BindGroup,
    bake_align: u64,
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
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Bake pipeline.
        let bake_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth impostor bake"),
            source: wgpu::ShaderSource::Wgsl(bake_wgsl().into()),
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
            resident: ResidentSet::default(),
            pending: std::collections::BTreeSet::new(),
            bake_ms: 0.0,
            bakes: 0,
            drawn: 0,
        }
    }

    /// Forgets every baked species and sizes the atlas for the species of `bot` (its botanical
    /// meshes changed). Nothing is baked yet: [`Self::request`] and [`Self::bake_pending`] do
    /// that for the species trees actually need.
    pub(crate) fn reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bot: &BotanicalGpu) {
        let n = bot.slot_count();
        self.species = (0..n)
            .map(|slot| {
                let (lo, hi) = bot.bounds(slot);
                let (lo, hi) = (Vec3::from(lo), Vec3::from(hi));
                // The bounding sphere of the box, a little padded, so no yaw clips the tree.
                (
                    (lo + hi) * 0.5,
                    (hi - lo).length() * 0.5 * 1.02,
                    bot.season(slot),
                )
            })
            .collect();
        self.resident.clear();
        self.pending.clear();
        self.bakes = 0;
        if n == 0 {
            self.atlas = None;
            return;
        }
        let texture = self.atlas.take().map(|a| {
            (
                a.texture,
                a.bake_depth_view,
                a.bake_uniforms,
                a.bake_bind,
                a.bake_align,
            )
        });
        let (texture, bake_depth_view, bake_uniforms, bake_bind, bake_align) =
            texture.unwrap_or_else(|| self.create_storage(device));
        let info: Vec<f32> = self
            .species
            .iter()
            .flat_map(|&(c, r, season)| [c.x, c.y, c.z, r, 0.0, season as f32, 0.0, 0.0])
            .collect();
        let species_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth impostor species"),
            size: (info.len() * 4) as u64,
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
            texture,
            bind,
            species_buffer,
            bake_depth_view,
            bake_uniforms,
            bake_bind,
            bake_align,
            bytes: atlas_bytes(),
        });
    }

    /// The atlas texture and the bake scratch resources (allocated once).
    fn create_storage(
        &self,
        device: &wgpu::Device,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Buffer,
        wgpu::BindGroup,
        u64,
    ) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth impostor atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_PX,
                height: ATLAS_PX,
                depth_or_array_layers: (2 * RESIDENT_SPECIES) as u32,
            },
            mip_level_count: MIP_LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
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
        // One uniform per tile of the species being baked, addressed with a dynamic offset.
        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment)
            .max(TILE_UNIFORM_BYTES.next_power_of_two());
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth impostor bake tiles"),
            size: align * u64::from(TILES * TILES),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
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
        (texture, depth_view, uniforms, bind, align)
    }

    /// Starts a frame: species requested from now on are protected from eviction.
    pub(crate) fn begin_frame(&mut self) {
        self.resident.begin_frame();
    }

    /// Whether species `slot` can be drawn as an impostor right now. A species that is not
    /// resident is queued for [`Self::bake_pending`] (and drawn as a silhouette mesh until then).
    pub(crate) fn request(&mut self, slot: usize) -> bool {
        if self.atlas.is_none() || slot >= self.species.len() {
            return false;
        }
        if self.resident.touch(slot) {
            return true;
        }
        self.pending.insert(slot);
        false
    }

    /// Bakes the requested species that are not resident yet (at most [`MAX_BAKES_PER_FRAME`]),
    /// evicting the least recently used ones that this frame did not draw.
    pub(crate) fn bake_pending(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bot: &BotanicalGpu,
    ) {
        let pending: Vec<usize> = self.pending.iter().copied().collect();
        let mut baked = 0;
        for slot in pending {
            if baked == MAX_BAKES_PER_FRAME {
                break;
            }
            if self.resident.layer_of(slot).is_some() {
                self.pending.remove(&slot);
                continue;
            }
            if self.ensure_resident(device, queue, bot, slot).is_none() && self.atlas.is_some() {
                // Every layer is drawn this frame (or the species has no mesh): retry later.
                continue;
            }
            self.pending.remove(&slot);
            baked += 1;
        }
    }

    /// Makes species `slot` resident now, baking it if needed; returns its layer pair.
    pub(crate) fn ensure_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bot: &BotanicalGpu,
        slot: usize,
    ) -> Option<usize> {
        if let Some(layer) = self.resident.layer_of(slot) {
            return Some(layer);
        }
        let layer = self.resident.claim(slot)?;
        if self.bake_species(device, queue, bot, slot, layer) {
            Some(layer)
        } else {
            self.resident.release(layer);
            None
        }
    }

    /// Renders species `slot` into layer pair `layer`, builds its mips and tells the shader.
    fn bake_species(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bot: &BotanicalGpu,
        slot: usize,
        layer: usize,
    ) -> bool {
        let started = std::time::Instant::now();
        let (Some(atlas), Some(mesh), Some(&(centre, radius, season))) = (
            self.atlas.as_ref(),
            bot.bake_mesh(slot),
            self.species.get(slot),
        ) else {
            return false;
        };
        let (align, per_species) = (atlas.bake_align, u64::from(TILES * TILES));
        let mut bytes = vec![0u8; (align * per_species) as usize];
        for iy in 0..TILES {
            for ix in 0..TILES {
                let dir = tile_direction(ix, iy);
                let m = tile_view_proj(dir, centre, radius);
                let mut entry = [0.0f32; 20];
                entry[..16].copy_from_slice(&m.to_cols_array());
                entry[16..19].copy_from_slice(&dir.to_array());
                let at = (u64::from(iy * TILES + ix) * align) as usize;
                bytes[at..at + 80].copy_from_slice(bytemuck::cast_slice(&entry));
            }
        }
        queue.write_buffer(&atlas.bake_uniforms, 0, &bytes);

        let (albedo_layer, normal_layer) = (2 * layer as u32, 2 * layer as u32 + 1);
        let layer_view = |l: u32| {
            atlas.texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: l,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let (albedo, normal) = (layer_view(albedo_layer), layer_view(normal_layer));
        let attachment = |view| wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smooth impostor bake"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smooth impostor bake"),
                color_attachments: &[Some(attachment(&albedo)), Some(attachment(&normal))],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &atlas.bake_depth_view,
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
                    let offset = (u64::from(iy * TILES + ix) * align) as u32;
                    pass.set_bind_group(0, &atlas.bake_bind, &[offset]);
                    mesh.draw_single(&mut pass);
                }
            }
        }
        // Read level 0 back: the mips (with their coverage correction) are built on the CPU.
        let row = ATLAS_PX * 4;
        let readback = |l: u32, encoder: &mut wgpu::CommandEncoder| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("impostor mip source"),
                size: u64::from(row * ATLAS_PX),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &atlas.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: l },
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
            buffer
        };
        let (albedo_buf, normal_buf) = (
            readback(albedo_layer, &mut encoder),
            readback(normal_layer, &mut encoder),
        );
        queue.submit([encoder.finish()]);
        for b in [&albedo_buf, &normal_buf] {
            b.slice(..)
                .map_async(wgpu::MapMode::Read, |r| assert!(r.is_ok()));
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let base_albedo = albedo_buf.slice(..).get_mapped_range().to_vec();
        let base_normal = normal_buf.slice(..).get_mapped_range().to_vec();
        for (level, mip) in build_mips(&base_albedo, &base_normal, ATLAS_PX as usize)
            .iter()
            .enumerate()
        {
            for (l, data) in [(albedo_layer, &mip.albedo), (normal_layer, &mip.normal)] {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &atlas.texture,
                        mip_level: level as u32 + 1,
                        origin: wgpu::Origin3d { x: 0, y: 0, z: l },
                        aspect: wgpu::TextureAspect::All,
                    },
                    data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(mip.size as u32 * 4),
                        rows_per_image: Some(mip.size as u32),
                    },
                    wgpu::Extent3d {
                        width: mip.size as u32,
                        height: mip.size as u32,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        // The species entry: sphere and the layer pair the shader reads.
        let info = [
            centre.x,
            centre.y,
            centre.z,
            radius,
            layer as f32,
            season as f32,
            0.0,
            0.0,
        ];
        queue.write_buffer(
            &atlas.species_buffer,
            (slot * INFO_FLOATS * 4) as u64,
            bytemuck::cast_slice(&info),
        );
        self.bakes += 1;
        self.bake_ms = started.elapsed().as_secs_f32() * 1000.0;
        true
    }

    /// The atlas layer pair of species `slot`, if it is resident.
    #[cfg(test)]
    pub(crate) fn layer_of(&self, slot: usize) -> Option<usize> {
        self.resident.layer_of(slot)
    }

    /// Whether species `slot` is resident (drawable as an impostor).
    #[cfg(test)]
    pub(crate) fn has(&self, slot: usize) -> bool {
        self.atlas.is_some() && self.resident.layer_of(slot).is_some()
    }

    /// Culling bounds of an impostor of species `slot` standing at `rel` (camera relative),
    /// scaled to `height_m`: `(min, max)`.
    pub(crate) fn bounds(&self, slot: usize, rel: Vec3, height_m: f32) -> (Vec3, Vec3) {
        let (c, r, _) = self.species[slot];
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
                texture: &atlas.texture,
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
    fn the_lru_evicts_the_oldest_species_that_this_frame_did_not_use() {
        let mut r = ResidentSet::default();
        r.begin_frame();
        for species in 0..RESIDENT_SPECIES {
            assert_eq!(r.claim(species), Some(species));
        }
        // Full, and all of them were touched this frame: nothing can be evicted.
        assert_eq!(r.claim(100), None);
        r.begin_frame();
        // Species 3 and 5 stay in use; 0 is the oldest of the rest (they tie, the first wins).
        assert!(r.touch(3) && r.touch(5));
        let layer = r.claim(100).expect("a layer");
        assert_eq!(r.layer_of(100), Some(layer));
        assert!(layer != 3 && layer != 5);
        assert_eq!(r.layer_of(0), None, "species 0 was evicted: {layer}");
        assert!(r.layer_of(3).is_some() && r.layer_of(5).is_some());
        // The next frame the oldest is one of the untouched ones again, never the new species.
        r.begin_frame();
        r.touch(100);
        let layer2 = r.claim(101).expect("a layer");
        assert_ne!(layer2, layer);
        assert!(r.layer_of(100).is_some());
        // Reclaiming a resident species changes nothing.
        assert_eq!(r.claim(100), Some(layer));
        r.clear();
        assert_eq!(r.layer_of(100), None);
    }

    /// A sparse crown: a disc whose texels are fully covered dots with 35 % probability
    /// (premultiplied, so rgb = alpha).
    fn speckled_crown(size: usize) -> Vec<u8> {
        let mut v = vec![0u8; size * size * 4];
        let (c, r) = (size as f32 * 0.5, size as f32 * 0.45);
        for y in 0..size {
            for x in 0..size {
                let (dx, dy) = (x as f32 + 0.5 - c, y as f32 + 0.5 - c);
                let mut h = (x as u32)
                    .wrapping_mul(374_761_393)
                    .wrapping_add((y as u32).wrapping_mul(668_265_263));
                h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
                h ^= h >> 16;
                if dx * dx + dy * dy < r * r && h % 100 < 35 {
                    let at = (y * size + x) * 4;
                    v[at..at + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        v
    }

    fn covered(rgba: &[u8]) -> f32 {
        covered_fraction(rgba.chunks_exact(4).map(|p| f32::from(p[3]) / 255.0))
    }

    #[test]
    fn mips_keep_the_covered_share_of_level_zero() {
        let size = 96;
        let base = speckled_crown(size);
        let normal = vec![128u8; size * size * 4];
        let target = covered(&base);
        assert!((0.15..0.3).contains(&target), "{target}");
        let mips = build_mips(&base, &normal, size);
        assert_eq!(
            mips.iter().map(|m| m.size).collect::<Vec<_>>(),
            [48, 24, 12, 6, 3, 1]
        );
        // The levels the shader samples (a tile is still whole texels): within a few percent.
        for m in &mips[..3] {
            let got = covered(&m.albedo);
            // Alpha is quantised to quarters at the first mip, so it cannot match exactly.
            let tol = 0.06 + 1.5 / (m.size * m.size) as f32;
            assert!(
                (got - target).abs() <= tol,
                "level {}: {got} vs {target}",
                m.size
            );
        }
        // A plain box filter thins the crown out to nothing by 8 x 8 blocks.
        let to_f = |b: &[u8]| -> Vec<[f32; 4]> {
            b.chunks_exact(4)
                .map(|p| [p[0], p[1], p[2], p[3]].map(|v| f32::from(v) / 255.0))
                .collect()
        };
        let mut plain = to_f(&base);
        let mut edge = size;
        for _ in 0..3 {
            plain = downsample(&plain, edge, edge / 2);
            edge /= 2;
        }
        let thinned = covered_fraction(plain.iter().map(|p| p[3]));
        assert!(thinned < 0.02, "{thinned}");
        // Premultiplied colour stays consistent with coverage.
        for m in &mips {
            assert!(
                m.albedo
                    .chunks_exact(4)
                    .all(|p| p[0] <= p[3].saturating_add(1))
            );
        }
    }

    #[test]
    fn the_atlas_fits_the_vram_budget() {
        // About 50 MiB for 8 resident species (the 128 px, 18 species atlas took 144 MiB).
        let mib = atlas_bytes() as f32 / (1024.0 * 1024.0);
        assert!((45.0..=56.0).contains(&mib), "{mib} MiB");
        assert_eq!(ATLAS_PX, 768);
    }

    #[test]
    fn impostor_shaders_validate() {
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("impostors", main_wgsl(&crate::trees::main_wgsl(terrain))),
            ("impostors shadow", shadow_wgsl()),
            ("impostor bake", bake_wgsl()),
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
