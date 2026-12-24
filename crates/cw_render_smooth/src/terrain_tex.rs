//! GPU-baked procedural PBR pattern layers of the terrain, and the material table that picks them.
//!
//! At startup one compute pass bakes six tileable 512 x 512 layers into two texture arrays (with
//! mip chains): `terrain_pbr` (r = height, g = fine albedo modulation, b = micro cavity,
//! a = roughness modulation) and `terrain_norm` (tangent-space normal of the height gradient).
//! The layer of a material is chosen from its [`DetailPattern`] and [`MicroShape`] alone (never
//! its name); `smooth_terrain.wgsl` blends up to four materials per pixel by height.

use crate::scan_tex::{NO_SCAN, ScanLayout};
use cw_data::{DetailPattern, MaterialRegistry, MicroShape};

/// Layers of the arrays: none, grain, speckle, banded, streak, grass.
pub const LAYER_COUNT: u32 = 6;
/// Edge of a layer, texels.
pub const TEX_SIZE: u32 = 512;
/// Mip levels down to 1 x 1.
pub const MIP_LEVELS: u32 = 10;
/// Layer of ground cover (grass, flowers): the turf that blends with the instanced blades.
pub const GRASS_LAYER: u32 = 5;
/// Entries of the GPU material table (vertices store a byte index).
pub const MATERIAL_SLOTS: usize = 256;

const BAKE_WGSL: &str = include_str!("../assets/shaders/smooth_terrain_bake.wgsl");

/// The bake shader (for validation tests).
pub fn bake_wgsl() -> &'static str {
    BAKE_WGSL
}

/// World size of one tile of a layer, metres.
const LAYER_SCALE_M: [f32; LAYER_COUNT as usize] = [2.0, 3.0, 1.6, 3.2, 1.6, 2.4];

/// One entry of the GPU material table, mirrors `Mat` in `smooth_terrain.wgsl` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialGpu {
    /// Linear albedo.
    pub albedo: [f32; 3],
    /// Microfacet roughness in `[0.05, 1]`.
    pub roughness: f32,
    /// Layer of the baked texture arrays.
    pub pattern_layer: u32,
    /// World size of one texture tile, metres.
    pub scale_m: f32,
    /// Amplitude of the micro variation (`SurfaceDetail::contrast`).
    pub contrast: f32,
    /// 1 for grass and flower cover, which grow instanced blades on top.
    pub is_grass: u32,
    /// Linear material albedo / mean linear albedo of its scan set (1 when none), per channel
    /// clamped to `[0.25, 4]`.
    pub scan_tint: [f32; 3],
    /// Layer of the scan arrays, [`NO_SCAN`] for the procedural pattern.
    pub scan_layer: u32,
    /// Like `scan_tint`, relative to the mean of the set used on the top projection.
    pub scan_top_tint: [f32; 3],
    /// Layer used on the top projection (the set's `top_set`, else `scan_layer`).
    pub scan_top_layer: u32,
    /// Porosity in `[0, 1)` (0 for liquids and gases): how much darker the surface gets when
    /// the soil water of the hydro saturates it.
    pub porosity: f32,
    /// Padding to the 16-byte stride of the WGSL array.
    pub _pad: [f32; 3],
}

// The WGSL `Mat` struct is laid out for exactly this size.
const _: () = assert!(size_of::<MaterialGpu>() == 80);

impl Default for MaterialGpu {
    fn default() -> Self {
        Self {
            albedo: [0.5; 3],
            roughness: 0.85,
            pattern_layer: 0,
            scale_m: LAYER_SCALE_M[0],
            contrast: 0.12,
            is_grass: 0,
            scan_tint: [1.0; 3],
            scan_layer: NO_SCAN,
            scan_top_tint: [1.0; 3],
            scan_top_layer: NO_SCAN,
            porosity: 0.0,
            _pad: [0.0; 3],
        }
    }
}

fn srgb_to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Builds the GPU material table (index = material id, [`MATERIAL_SLOTS`] entries) from the
/// registry's colour and surface detail. Ground cover takes the turf layer; a material whose
/// `texture_set` loaded (see [`ScanLayout`]) points at its scan layers, tinted so the scan's mean
/// albedo becomes the material colour.
pub fn material_gpu_table(registry: &MaterialRegistry, scan: &ScanLayout) -> Vec<MaterialGpu> {
    let mut table = vec![MaterialGpu::default(); MATERIAL_SLOTS];
    for (id, m) in registry.iter() {
        let Some(slot) = table.get_mut(id.index()) else {
            continue;
        };
        let cover = matches!(m.detail.micro_shape, MicroShape::Grass | MicroShape::Flower);
        let layer = if cover {
            GRASS_LAYER
        } else {
            match m.detail.pattern {
                DetailPattern::None => 0,
                DetailPattern::Grain => 1,
                DetailPattern::Speckle => 2,
                DetailPattern::Banded => 3,
                DetailPattern::Streak => 4,
            }
        };
        let albedo = [
            srgb_to_linear(m.color_srgb.0),
            srgb_to_linear(m.color_srgb.1),
            srgb_to_linear(m.color_srgb.2),
        ];
        let tint = |mean: [f32; 3]| {
            std::array::from_fn(|c| (albedo[c] / mean[c].max(1.0e-4)).clamp(0.25, 4.0))
        };
        let entry = if cover {
            None
        } else {
            m.detail
                .texture_set
                .as_deref()
                .and_then(|name| scan.get(name))
        };
        *slot = MaterialGpu {
            albedo,
            scan_tint: entry.map_or([1.0; 3], |e| tint(e.mean_linear)),
            scan_layer: entry.map_or(NO_SCAN, |e| e.layer),
            scan_top_tint: entry.map_or([1.0; 3], |e| tint(e.top_mean_linear)),
            scan_top_layer: entry.map_or(NO_SCAN, |e| e.top_layer),
            roughness: m.detail.roughness.clamp(0.05, 1.0),
            pattern_layer: layer,
            scale_m: LAYER_SCALE_M[layer as usize],
            contrast: m.detail.contrast,
            is_grass: u32::from(cover),
            porosity: m.porosity().unwrap_or(0.0),
            _pad: [0.0; 3],
        };
    }
    table
}

/// The baked texture arrays and their sampler.
pub struct TerrainTextures {
    /// `Rgba8Unorm` array: height, albedo modulation, cavity, roughness modulation.
    pub pbr: wgpu::Texture,
    /// `Rgba8Unorm` array: tangent-space normals.
    pub norm: wgpu::Texture,
    /// Array view of all mips of `pbr`.
    pub pbr_view: wgpu::TextureView,
    /// Array view of all mips of `norm`.
    pub norm_view: wgpu::TextureView,
    /// Repeating trilinear anisotropic sampler.
    pub sampler: wgpu::Sampler,
}

fn array_texture(device: &wgpu::Device, label: &str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: TEX_SIZE,
            height: TEX_SIZE,
            depth_or_array_layers: LAYER_COUNT,
        },
        mip_level_count: MIP_LEVELS,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn mip_view(t: &wgpu::Texture, mip: u32) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_mip_level: mip,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

impl TerrainTextures {
    /// Bakes the layers and their mips with compute passes and returns the finished textures
    /// (submitted to `queue`).
    pub fn bake(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let pbr = array_texture(device, "terrain pbr");
        let norm = array_texture(device, "terrain norm");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth terrain bake"),
            source: wgpu::ShaderSource::Wgsl(BAKE_WGSL.into()),
        });
        let pipeline = |entry: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let bake = pipeline("bake_layers");
        let down = pipeline("downsample");
        let params = |size: u32| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("terrain bake params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buf, 0, bytemuck::cast_slice(&[size, 0u32, 0, 0]));
            buf
        };
        fn entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }
        }
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let (pbr0, norm0) = (mip_view(&pbr, 0), mip_view(&norm, 0));
            let p = params(TEX_SIZE);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain bake"),
                layout: &bake.get_bind_group_layout(0),
                entries: &[
                    entry(0, &pbr0),
                    entry(1, &norm0),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: p.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&bake);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(TEX_SIZE / 8, TEX_SIZE / 8, LAYER_COUNT);
        }
        for mip in 1..MIP_LEVELS {
            let size = (TEX_SIZE >> mip).max(1);
            let views = [
                mip_view(&pbr, mip),
                mip_view(&norm, mip),
                mip_view(&pbr, mip - 1),
                mip_view(&norm, mip - 1),
            ];
            let p = params(size);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain downsample"),
                layout: &down.get_bind_group_layout(0),
                entries: &[
                    entry(0, &views[0]),
                    entry(1, &views[1]),
                    entry(2, &views[2]),
                    entry(3, &views[3]),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: p.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&down);
            pass.set_bind_group(0, &group, &[]);
            let groups = size.div_ceil(8);
            pass.dispatch_workgroups(groups, groups, LAYER_COUNT);
        }
        queue.submit([encoder.finish()]);
        let array_view = |t: &wgpu::Texture| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("terrain pattern sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        Self {
            pbr_view: array_view(&pbr),
            norm_view: array_view(&norm),
            pbr,
            norm,
            sampler,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads mip `mip` of an `Rgba8Unorm` array back: `LAYER_COUNT` layers of RGBA bytes.
    fn read_back(
        gpu: &cw_gpu::HeadlessGpu,
        texture: &wgpu::Texture,
        mip: u32,
    ) -> Vec<Vec<[u8; 4]>> {
        let size = (TEX_SIZE >> mip).max(1);
        let row = (size * 4).next_multiple_of(256);
        let layer_bytes = u64::from(row * size);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: layer_bytes * u64::from(LAYER_COUNT),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: LAYER_COUNT,
            },
        );
        gpu.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = slice.get_mapped_range();
        (0..LAYER_COUNT as usize)
            .map(|l| {
                let mut texels = Vec::new();
                for y in 0..size as usize {
                    let start = l * layer_bytes as usize + y * row as usize;
                    for x in 0..size as usize {
                        let o = start + x * 4;
                        texels.push([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                    }
                }
                texels
            })
            .collect()
    }

    #[test]
    fn bake_shader_validates() {
        let module = naga::front::wgsl::parse_str(bake_wgsl()).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
    }

    #[test]
    fn material_table_follows_the_registry_patterns() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let table = material_gpu_table(&registry, &ScanLayout::default());
        assert_eq!(table.len(), MATERIAL_SLOTS);
        let mut layers = [false; LAYER_COUNT as usize];
        for (id, m) in registry.iter() {
            let e = table[id.index()];
            assert!(e.pattern_layer < LAYER_COUNT);
            assert!(e.scale_m > 0.0);
            assert_eq!(
                e.is_grass == 1,
                e.pattern_layer == GRASS_LAYER,
                "{}",
                m.name
            );
            layers[e.pattern_layer as usize] = true;
        }
        assert!(layers.iter().all(|&l| l), "every layer is used: {layers:?}");
    }

    #[test]
    fn baked_layers_have_relief_and_unit_normals() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let tex = TerrainTextures::bake(&gpu.device, &gpu.queue);
        let pbr = read_back(&gpu, &tex.pbr, 0);
        let norm = read_back(&gpu, &tex.norm, 0);
        for layer in 0..LAYER_COUNT as usize {
            let mean_std = |c: usize| {
                let v: Vec<f32> = pbr[layer].iter().map(|t| f32::from(t[c]) / 255.0).collect();
                let mean = v.iter().sum::<f32>() / v.len() as f32;
                let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32;
                (mean, var.sqrt())
            };
            for (c, name) in [(0, "height"), (1, "albedo"), (2, "cavity"), (3, "rough")] {
                let (mean, std) = mean_std(c);
                assert!(
                    std > 0.02,
                    "layer {layer} {name} is flat (std {std}, mean {mean})"
                );
            }
            let mut tilted = 0usize;
            for t in &norm[layer] {
                let n = [
                    f32::from(t[0]) / 255.0 * 2.0 - 1.0,
                    f32::from(t[1]) / 255.0 * 2.0 - 1.0,
                    f32::from(t[2]) / 255.0 * 2.0 - 1.0,
                ];
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                assert!(
                    (len - 1.0).abs() < 0.05,
                    "layer {layer} normal length {len}"
                );
                assert!(n[2] > 0.0);
                tilted += usize::from(n[2] < 0.97);
            }
            assert!(
                tilted > norm[layer].len() / 50,
                "layer {layer} normals are flat ({tilted} tilted)"
            );
            // Tileable: across the wrap-around the height steps like it does between ordinary
            // neighbours (compared over every column pair, both axes).
            let size = TEX_SIZE as usize;
            let h = |x: usize, y: usize| f32::from(pbr[layer][y * size + x][0]);
            let step_x = |x0: usize, x1: usize| -> f32 {
                (0..size).map(|y| (h(x0, y) - h(x1, y)).abs()).sum::<f32>() / size as f32
            };
            let step_y = |y0: usize, y1: usize| -> f32 {
                (0..size).map(|x| (h(x, y0) - h(x, y1)).abs()).sum::<f32>() / size as f32
            };
            let inner_x = (1..size).map(|x| step_x(x - 1, x)).sum::<f32>() / (size - 1) as f32;
            let inner_y = (1..size).map(|y| step_y(y - 1, y)).sum::<f32>() / (size - 1) as f32;
            let (seam_x, seam_y) = (step_x(size - 1, 0), step_y(size - 1, 0));
            assert!(
                seam_x < inner_x * 3.0 + 1.0 && seam_y < inner_y * 3.0 + 1.0,
                "layer {layer} seam {seam_x} {seam_y} vs {inner_x} {inner_y}"
            );
        }
        // The last mip is the layer average: a mid grey, normals still unit.
        let top = read_back(&gpu, &tex.pbr, MIP_LEVELS - 1);
        let top_norm = read_back(&gpu, &tex.norm, MIP_LEVELS - 1);
        for layer in 0..LAYER_COUNT as usize {
            assert!((40..220).contains(&top[layer][0][0]), "layer {layer}");
            let t = top_norm[layer][0];
            assert!(t[2] > 128, "layer {layer} averaged normal points out");
        }
    }
}
