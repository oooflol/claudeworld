//! Photoscan texture sets on the GPU (`assets/data/texture_sets.ron`, packed by
//! `examples/pack_texture_set.rs`).
//!
//! Every set that decodes becomes one layer of two 1024 x 1024 arrays with a CPU-built mip chain:
//! `scan_albedo_h` (`Rgba8UnormSrgb`: albedo, height in alpha) and `scan_nrm` (`Rgba8Unorm`: normal
//! XY, roughness, AO). A set whose files are missing or broken logs one warning and gets no layer:
//! its materials keep the procedural pattern ([`NO_SCAN`]). The mean linear albedo of each set is
//! divided out in the material table ([`crate::terrain_tex::material_gpu_table`]), so a material's
//! `color_srgb` stays its mean colour and the scan only contributes relative structure.

use cw_data::{TextureSetDef, TextureSetRegistry};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use thiserror::Error;

/// Layer value of a material that has no scan (procedural pattern).
pub const NO_SCAN: u32 = u32::MAX;
/// Layers the shader's `scan_sets` uniform can describe.
pub const MAX_SCAN_SETS: usize = 8;
/// Edge of a packed set, texels.
pub const SCAN_SIZE: u32 = 1024;
/// Mip levels down to 1 x 1.
pub const SCAN_MIPS: u32 = 11;

/// Why a set could not be loaded.
#[derive(Debug, Error)]
pub enum ScanError {
    /// A file could not be read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// Underlying error.
        source: std::io::Error,
    },
    /// A file is not a valid PNG.
    #[error("cannot decode {path}: {source}")]
    Png {
        /// The file.
        path: String,
        /// Underlying error.
        source: png::DecodingError,
    },
    /// A file is not an 8-bit RGBA PNG of the expected edge.
    #[error("{path}: expected an 8-bit RGBA {SCAN_SIZE}x{SCAN_SIZE} PNG")]
    Format {
        /// The file.
        path: String,
    },
}

/// Where a set lives in the arrays and what its mean colour is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScanEntry {
    /// Array layer of the set.
    pub layer: u32,
    /// Mean linear albedo of the set.
    pub mean_linear: [f32; 3],
    /// Layer and mean of the set's `top_set` (the set itself when it has none or it did not load).
    pub top_layer: u32,
    /// Mean linear albedo of the top set.
    pub top_mean_linear: [f32; 3],
}

/// Set name -> [`ScanEntry`] of the sets that loaded. Lookup only: nothing iterates it.
#[derive(Clone, Debug, Default)]
pub struct ScanLayout {
    entries: HashMap<String, ScanEntry>,
}

impl ScanLayout {
    /// The entry of set `name`, if it loaded.
    pub fn get(&self, name: &str) -> Option<&ScanEntry> {
        self.entries.get(name)
    }

    /// Number of loaded sets.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no set loaded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// One decoded set: level-0 RGBA8 images.
struct Decoded {
    albedo_h: Vec<u8>,
    nrm: Vec<u8>,
}

fn read_png(path: &Path) -> Result<Vec<u8>, ScanError> {
    let shown = path.display().to_string();
    let file = std::fs::File::open(path).map_err(|source| ScanError::Io {
        path: shown.clone(),
        source,
    })?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let png_err = |source| ScanError::Png {
        path: shown.clone(),
        source,
    };
    let mut reader = decoder.read_info().map_err(png_err)?;
    let format = || ScanError::Format {
        path: shown.clone(),
    };
    let size = reader.output_buffer_size().ok_or_else(format)?;
    let mut buf = vec![0u8; size];
    let info = reader.next_frame(&mut buf).map_err(png_err)?;
    if info.color_type != png::ColorType::Rgba
        || info.bit_depth != png::BitDepth::Eight
        || info.width != SCAN_SIZE
        || info.height != SCAN_SIZE
    {
        return Err(format());
    }
    buf.truncate(info.buffer_size());
    Ok(buf)
}

fn decode_set(def: &TextureSetDef, assets: &Path) -> Result<Decoded, ScanError> {
    Ok(Decoded {
        albedo_h: read_png(&assets.join(&def.albedo_height))?,
        nrm: read_png(&assets.join(&def.normal_rough_ao))?,
    })
}

fn srgb_to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear (12-bit quantised) to sRGB-encoded byte.
fn linear_to_srgb_lut() -> Vec<u8> {
    (0..4096u32)
        .map(|i| {
            let l = i as f32 / 4095.0;
            let s = if l <= 0.003_130_8 {
                l * 12.92
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0).round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// A mip level in working precision: linear albedo, height, normal xyz, roughness, AO (all f32).
struct Level {
    n: usize,
    albedo: Vec<[f32; 3]>,
    height: Vec<f32>,
    normal: Vec<[f32; 3]>,
    rough_ao: Vec<[f32; 2]>,
}

fn base_level(d: &Decoded) -> Level {
    let n = SCAN_SIZE as usize;
    let lut: Vec<f32> = (0..=255u8).map(srgb_to_linear).collect();
    let mut l = Level {
        n,
        albedo: Vec::with_capacity(n * n),
        height: Vec::with_capacity(n * n),
        normal: Vec::with_capacity(n * n),
        rough_ao: Vec::with_capacity(n * n),
    };
    for (a, r) in d.albedo_h.chunks_exact(4).zip(d.nrm.chunks_exact(4)) {
        l.albedo
            .push([lut[a[0] as usize], lut[a[1] as usize], lut[a[2] as usize]]);
        l.height.push(f32::from(a[3]) / 255.0);
        let (x, y) = (f32::from(r[0]) / 127.5 - 1.0, f32::from(r[1]) / 127.5 - 1.0);
        let z = (1.0 - x * x - y * y).max(0.0).sqrt();
        l.normal.push([x, y, z]);
        l.rough_ao
            .push([f32::from(r[2]) / 255.0, f32::from(r[3]) / 255.0]);
    }
    l
}

/// 2 x 2 box filter: linear albedo, height, roughness and AO plain; normals averaged then renormalised.
fn downsample(l: &Level) -> Level {
    let n = l.n / 2;
    let mut o = Level {
        n,
        albedo: Vec::with_capacity(n * n),
        height: Vec::with_capacity(n * n),
        normal: Vec::with_capacity(n * n),
        rough_ao: Vec::with_capacity(n * n),
    };
    for y in 0..n {
        for x in 0..n {
            let idx = [
                (2 * y) * l.n + 2 * x,
                (2 * y) * l.n + 2 * x + 1,
                (2 * y + 1) * l.n + 2 * x,
                (2 * y + 1) * l.n + 2 * x + 1,
            ];
            let mut a = [0.0f32; 3];
            let (mut h, mut ra, mut rb) = (0.0f32, 0.0f32, 0.0f32);
            let mut v = [0.0f32; 3];
            for &i in &idx {
                for c in 0..3 {
                    a[c] += l.albedo[i][c] * 0.25;
                    v[c] += l.normal[i][c];
                }
                h += l.height[i] * 0.25;
                ra += l.rough_ao[i][0] * 0.25;
                rb += l.rough_ao[i][1] * 0.25;
            }
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1.0e-6);
            o.albedo.push(a);
            o.height.push(h);
            o.normal.push([v[0] / len, v[1] / len, v[2] / len]);
            o.rough_ao.push([ra, rb]);
        }
    }
    o
}

/// The RGBA8 bytes of a level: albedo sRGB-encoded with alpha = height, and normal XY / rough / AO.
fn encode(l: &Level, lut: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let enc = |c: f32| lut[(c.clamp(0.0, 1.0) * 4095.0).round() as usize];
    let q = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut ah = Vec::with_capacity(l.n * l.n * 4);
    let mut nr = Vec::with_capacity(l.n * l.n * 4);
    for i in 0..l.n * l.n {
        let a = l.albedo[i];
        ah.extend([enc(a[0]), enc(a[1]), enc(a[2]), q(l.height[i])]);
        let n = l.normal[i];
        nr.extend([
            q(n[0] * 0.5 + 0.5),
            q(n[1] * 0.5 + 0.5),
            q(l.rough_ao[i][0]),
            q(l.rough_ao[i][1]),
        ]);
    }
    (ah, nr)
}

/// A decoded set with its whole mip chain (RGBA8 per level) and mean linear albedo.
struct MipChain {
    albedo_h: Vec<Vec<u8>>,
    nrm: Vec<Vec<u8>>,
    mean_linear: [f32; 3],
}

fn build_chain(d: &Decoded) -> MipChain {
    let lut = linear_to_srgb_lut();
    let mut level = base_level(d);
    let mut mean = [0.0f64; 3];
    for a in &level.albedo {
        for c in 0..3 {
            mean[c] += f64::from(a[c]);
        }
    }
    let count = (level.n * level.n) as f64;
    let mean_linear = [
        (mean[0] / count) as f32,
        (mean[1] / count) as f32,
        (mean[2] / count) as f32,
    ];
    // Level 0 keeps the authored bytes exactly.
    let mut chain = MipChain {
        albedo_h: vec![d.albedo_h.clone()],
        nrm: vec![d.nrm.clone()],
        mean_linear,
    };
    for _ in 1..SCAN_MIPS {
        level = downsample(&level);
        let (ah, nr) = encode(&level, &lut);
        chain.albedo_h.push(ah);
        chain.nrm.push(nr);
    }
    chain
}

/// The decoded and mipped sets in file order (`None` where loading failed, after one `warn!`).
fn load_chains(sets: &TextureSetRegistry, assets: &Path) -> Vec<Option<MipChain>> {
    let defs: Vec<&TextureSetDef> = sets.iter().collect();
    defs.par_iter()
        .map(|def| match decode_set(def, assets) {
            Ok(d) => Some(build_chain(&d)),
            Err(e) => {
                tracing::warn!(set = %def.name, "texture set disabled, using the procedural pattern: {e}");
                None
            }
        })
        .collect()
}

/// Assigns layers to the sets that loaded (file order, at most [`MAX_SCAN_SETS`]).
fn make_layout(sets: &TextureSetRegistry, chains: &[Option<MipChain>]) -> (ScanLayout, Vec<usize>) {
    let mut layout = ScanLayout::default();
    let mut order = Vec::new();
    for (i, def) in sets.iter().enumerate() {
        let Some(c) = &chains[i] else { continue };
        if order.len() == MAX_SCAN_SETS {
            tracing::warn!(set = %def.name, "more than {MAX_SCAN_SETS} texture sets: ignored");
            continue;
        }
        layout.entries.insert(
            def.name.clone(),
            ScanEntry {
                layer: order.len() as u32,
                mean_linear: c.mean_linear,
                top_layer: order.len() as u32,
                top_mean_linear: c.mean_linear,
            },
        );
        order.push(i);
    }
    // Top sets (validated to be one level deep) that loaded replace the set on the top projection.
    for def in sets.iter() {
        let top = def
            .top_set
            .as_deref()
            .and_then(|t| layout.entries.get(t))
            .copied();
        if let (Some(top), Some(e)) = (top, layout.entries.get_mut(&def.name)) {
            e.top_layer = top.layer;
            e.top_mean_linear = top.mean_linear;
        }
    }
    (layout, order)
}

/// The scan texture arrays, the per-layer uniform and the layout the material table reads.
pub struct ScanTextures {
    /// Which sets loaded where.
    pub layout: ScanLayout,
    /// Array view of `scan_albedo_h`.
    pub albedo_view: wgpu::TextureView,
    /// Array view of `scan_nrm`.
    pub nrm_view: wgpu::TextureView,
    /// Uniform `array<vec4<f32>, 8>`: per layer `(1 / tile_m, hex rotation range in radians, 0, 0)`.
    pub sets_buffer: wgpu::Buffer,
    _albedo: wgpu::Texture,
    _nrm: wgpu::Texture,
}

impl ScanTextures {
    /// Decodes every set of `sets` (in parallel, deterministic order), builds the mip chains and
    /// uploads them. With no loadable set, 1 x 1 x 1 dummies keep the bind group layout unchanged.
    pub fn load(device: &wgpu::Device, queue: &wgpu::Queue, sets: &TextureSetRegistry) -> Self {
        let t0 = std::time::Instant::now();
        let chains = load_chains(sets, &cw_data::assets_dir());
        let (layout, order) = make_layout(sets, &chains);
        let layers = order.len().max(1) as u32;
        let (size, mips) = if order.is_empty() {
            (1, 1)
        } else {
            (SCAN_SIZE, SCAN_MIPS)
        };
        let make = |label: &str, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: layers,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let albedo = make(
            "smooth scan albedo+height",
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let nrm = make(
            "smooth scan normal+rough+ao",
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let mut uniform = [[0.0f32; 4]; MAX_SCAN_SETS];
        if order.is_empty() {
            // A neutral texel; no material points at it.
            for t in [&albedo, &nrm] {
                write_level(queue, t, 0, 0, 1, &[128, 128, 128, 255]);
            }
        }
        for (layer, &i) in order.iter().enumerate() {
            let Some(chain) = chains[i].as_ref() else {
                continue;
            };
            let Some(def) = sets.iter().nth(i) else {
                continue;
            };
            for mip in 0..SCAN_MIPS {
                let edge = (SCAN_SIZE >> mip).max(1);
                write_level(
                    queue,
                    &albedo,
                    layer as u32,
                    mip,
                    edge,
                    &chain.albedo_h[mip as usize],
                );
                write_level(
                    queue,
                    &nrm,
                    layer as u32,
                    mip,
                    edge,
                    &chain.nrm[mip as usize],
                );
            }
            uniform[layer] = [
                1.0 / def.tile_m,
                def.hex_rotation_deg.to_radians(),
                0.0,
                0.0,
            ];
        }
        use wgpu::util::DeviceExt;
        let sets_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("smooth scan sets"),
            contents: bytemuck::cast_slice(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let view = |t: &wgpu::Texture| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        tracing::info!(
            loaded = layout.len(),
            of = sets.len(),
            ms = t0.elapsed().as_secs_f32() * 1000.0,
            "photoscan texture sets"
        );
        Self {
            layout,
            albedo_view: view(&albedo),
            nrm_view: view(&nrm),
            sets_buffer,
            _albedo: albedo,
            _nrm: nrm,
        }
    }
}

fn write_level(
    queue: &wgpu::Queue,
    t: &wgpu::Texture,
    layer: u32,
    mip: u32,
    edge: u32,
    data: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: mip,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(edge * 4),
            rows_per_image: Some(edge),
        },
        wgpu::Extent3d {
            width: edge,
            height: edge,
            depth_or_array_layers: 1,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const MISSING: &str = "(sets: [(name: \"gone\", source: (provider: \"p\", asset_id: \"x\", license: \"CC0-1.0\"), \
        albedo_height: \"textures/cc0/does_not_exist/a.png\", normal_rough_ao: \"textures/cc0/does_not_exist/n.png\", \
        tile_m: 1.0, hex_rotation_deg: 0.0)])";

    #[test]
    fn missing_files_disable_the_set_without_panicking() {
        let sets = TextureSetRegistry::parse(MISSING, Path::new("t.ron")).expect("parse");
        let chains = load_chains(&sets, &cw_data::assets_dir());
        assert!(chains[0].is_none());
        let (layout, order) = make_layout(&sets, &chains);
        assert!(layout.is_empty() && order.is_empty());
        // Materials then keep the procedural pattern.
        let registry = cw_data::MaterialRegistry::load_bundled().expect("materials");
        let table = crate::terrain_tex::material_gpu_table(&registry, &layout);
        assert!(
            table
                .iter()
                .all(|m| m.scan_layer == NO_SCAN && m.scan_top_layer == NO_SCAN)
        );
        assert!(table.iter().all(|m| m.scan_tint == [1.0; 3]));
    }

    #[test]
    fn a_broken_png_is_an_error_not_a_panic() {
        let dir = std::env::temp_dir().join("cw_scan_tex_broken");
        std::fs::create_dir_all(&dir).expect("dir");
        std::fs::write(dir.join("junk.png"), b"not a png").expect("write");
        assert!(read_png(&dir.join("junk.png")).is_err());
    }

    #[test]
    fn bundled_sets_load_when_the_packed_files_exist() {
        let sets = TextureSetRegistry::load_bundled().expect("sets");
        let root = cw_data::assets_dir();
        if !sets
            .iter()
            .all(|s| root.join(&s.albedo_height).exists() && root.join(&s.normal_rough_ao).exists())
        {
            eprintln!("packed CC0 sets absent (scripts/fetch_cc0_textures.sh), skipping");
            return;
        }
        let chains = load_chains(&sets, &root);
        assert!(chains.iter().all(Option::is_some), "all four sets load");
        let (layout, order) = make_layout(&sets, &chains);
        assert_eq!(order, vec![0, 1, 2, 3]);
        let sed = layout.get("layered_sedimentary_face").expect("sed");
        let grey = layout.get("grey_rock_face").expect("grey");
        assert_eq!((sed.layer, sed.top_layer), (0, grey.layer));
        for e in [sed, grey] {
            assert!(
                e.mean_linear.iter().all(|&m| (0.02..0.9).contains(&m)),
                "{:?}",
                e.mean_linear
            );
        }
        let c = chains[0].as_ref().expect("chain");
        assert_eq!(c.albedo_h.len(), SCAN_MIPS as usize);
        assert_eq!(c.albedo_h[10].len(), 4);
        // The 1 x 1 mip carries the mean colour: sRGB-encoded within one step of the f32 mean.
        let lut = linear_to_srgb_lut();
        for k in 0..3 {
            let want = lut[(c.mean_linear[k].clamp(0.0, 1.0) * 4095.0).round() as usize];
            assert!(
                i32::from(c.albedo_h[10][k]).abs_diff(i32::from(want)) <= 2,
                "channel {k}"
            );
        }
    }

    #[test]
    fn mips_keep_the_mean_and_unit_normals() {
        let n = SCAN_SIZE as usize;
        let mut albedo_h = Vec::new();
        let mut nrm = Vec::new();
        for i in 0..n * n {
            let v = if (i % n + i / n).is_multiple_of(2) {
                40u8
            } else {
                200u8
            };
            albedo_h.extend([v, v, v, v]);
            nrm.extend([128, 128, 100, 255]);
        }
        let c = build_chain(&Decoded { albedo_h, nrm });
        let mean = (srgb_to_linear(40) + srgb_to_linear(200)) * 0.5;
        assert!((c.mean_linear[0] - mean).abs() < 1.0e-4);
        assert!((srgb_to_linear(c.albedo_h[1][0]) - mean).abs() < 0.01);
        // Flat normals stay flat (x = y = 0 at 128 / 255).
        assert!(c.nrm[3][0].abs_diff(128) <= 1 && c.nrm[3][1].abs_diff(128) <= 1);
    }
}
