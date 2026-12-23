//! Photoscan texture sets on the GPU (`assets/data/texture_sets.ron`, packed by
//! `examples/pack_texture_set.rs`).
//!
//! Every set that loads becomes one layer of three 1024 x 1024 arrays with a full mip chain:
//! `scan_albedo_h` (albedo, sRGB, with height in alpha), `scan_nrm` (normal XY) and `scan_rao`
//! (roughness, AO). With `Features::TEXTURE_COMPRESSION_BC` and the packer's block-compressed
//! copies of every set present (`albedo_height.bc3`, `normal_xy.bc5`, `rough_ao.bc5` next to the
//! PNGs) the arrays are BC3 sRGB / BC5 / BC5 (3 bytes a texel over the three fetches); otherwise
//! the mip chain is built on the CPU from the RGBA8 PNGs and uploaded as RGBA8 sRGB / RG8 / RG8.
//! Both paths share [`build_chain`], so mips and means agree.
//!
//! A set whose files are missing or broken logs one warning and gets no layer: its materials keep
//! the procedural pattern ([`NO_SCAN`]). The mean linear albedo of each set is divided out in the
//! material table ([`crate::terrain_tex::material_gpu_table`]), so a material's `color_srgb` stays
//! its mean colour and the scan only contributes relative structure.

use cw_data::{TextureSetDef, TextureSetRegistry};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Layer value of a material that has no scan (procedural pattern).
pub const NO_SCAN: u32 = u32::MAX;
/// Layers the shader's `scan_sets` uniform can describe.
pub const MAX_SCAN_SETS: usize = 8;
/// Edge of a packed set, texels.
pub const SCAN_SIZE: u32 = 1024;
/// Mip levels down to 1 x 1.
pub const SCAN_MIPS: u32 = 11;
/// File names of the block-compressed copies of a set (in the directory of its `albedo_height`
/// PNG): albedo + height (BC3 sRGB), normal XY (BC5), roughness + AO (BC5).
pub const BC_FILES: [&str; 3] = ["albedo_height.bc3", "normal_xy.bc5", "rough_ao.bc5"];
/// Magic and version of the BC container (see [`BcSet`]).
const BC_MAGIC: [u8; 4] = *b"CWBC";
const BC_VERSION: u32 = 1;
/// Header bytes: magic, version, format tag, edge, mips, mean linear albedo (3 x f32).
const BC_HEADER: usize = 32;
/// Block formats of the three textures, in [`BC_FILES`] order.
const BC_FORMATS: [texpresso::Format; 3] = [
    texpresso::Format::Bc3,
    texpresso::Format::Bc5,
    texpresso::Format::Bc5,
];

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
    /// A block-compressed file has a wrong header or length.
    #[error(
        "{path}: not a {SCAN_SIZE}x{SCAN_SIZE}, {SCAN_MIPS}-mip CWBC file of the expected format"
    )]
    Bc {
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

fn read_file(path: &Path) -> Result<Vec<u8>, ScanError> {
    std::fs::read(path).map_err(|source| ScanError::Io {
        path: path.display().to_string(),
        source,
    })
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

/// Paths of the block-compressed copies of `def` ([`BC_FILES`], next to its albedo PNG).
fn bc_paths(def: &TextureSetDef, assets: &Path) -> [PathBuf; 3] {
    let png = assets.join(&def.albedo_height);
    let dir = png.parent().unwrap_or(assets);
    BC_FILES.map(|f| dir.join(f))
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

/// The bytes of a level: albedo sRGB-encoded with alpha = height (RGBA8), normal XY (RG8) and
/// roughness + AO (RG8).
fn encode(l: &Level, lut: &[u8]) -> [Vec<u8>; 3] {
    let enc = |c: f32| lut[(c.clamp(0.0, 1.0) * 4095.0).round() as usize];
    let q = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut ah = Vec::with_capacity(l.n * l.n * 4);
    let mut nrm = Vec::with_capacity(l.n * l.n * 2);
    let mut rao = Vec::with_capacity(l.n * l.n * 2);
    for i in 0..l.n * l.n {
        let a = l.albedo[i];
        ah.extend([enc(a[0]), enc(a[1]), enc(a[2]), q(l.height[i])]);
        let n = l.normal[i];
        nrm.extend([q(n[0] * 0.5 + 0.5), q(n[1] * 0.5 + 0.5)]);
        rao.extend([q(l.rough_ao[i][0]), q(l.rough_ao[i][1])]);
    }
    [ah, nrm, rao]
}

/// A set's three textures ([`BC_FILES`] order: albedo + height, normal XY, roughness + AO), one
/// byte vector per mip level each, in the upload format (RGBA8 / RG8 / RG8 or BC3 / BC5 / BC5),
/// and its mean linear albedo.
struct MipChain {
    levels: [Vec<Vec<u8>>; 3],
    mean_linear: [f32; 3],
}

/// Splits the level-0 PNG data into the three textures and builds their mip chains on the CPU.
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
    let channels = |c: [usize; 2]| {
        d.nrm
            .chunks_exact(4)
            .flat_map(|p| [p[c[0]], p[c[1]]])
            .collect()
    };
    let mut chain = MipChain {
        levels: [
            vec![d.albedo_h.clone()],
            vec![channels([0, 1])],
            vec![channels([2, 3])],
        ],
        mean_linear,
    };
    for _ in 1..SCAN_MIPS {
        level = downsample(&level);
        for (t, bytes) in encode(&level, &lut).into_iter().enumerate() {
            chain.levels[t].push(bytes);
        }
    }
    chain
}

/// Bytes of one block-compressed mip level of edge `edge`.
fn bc_level_bytes(format: texpresso::Format, edge: usize) -> usize {
    format.compressed_size(edge, edge)
}

/// The three block-compressed files of a set ([`BC_FILES`]): a 32-byte header (`CWBC`, version,
/// format tag 3 / 5, edge, mips, mean linear albedo as 3 little-endian f32) and the mip levels,
/// largest first.
pub struct BcSet {
    /// File contents in [`BC_FILES`] order.
    pub files: [Vec<u8>; 3],
}

/// Block-compresses a packed set (level-0 `albedo_height` and `normal_rough_ao` RGBA8 bytes,
/// [`SCAN_SIZE`] squared) with the same mip chain the PNG path builds at load.
pub fn encode_bc_set(albedo_h: &[u8], normal_rough_ao: &[u8]) -> Result<BcSet, ScanError> {
    let texels = (SCAN_SIZE * SCAN_SIZE) as usize;
    if albedo_h.len() != texels * 4 || normal_rough_ao.len() != texels * 4 {
        return Err(ScanError::Format {
            path: "packed set".into(),
        });
    }
    let chain = build_chain(&Decoded {
        albedo_h: albedo_h.to_vec(),
        nrm: normal_rough_ao.to_vec(),
    });
    let params = texpresso::Params {
        algorithm: texpresso::Algorithm::IterativeClusterFit,
        ..Default::default()
    };
    let files = std::array::from_fn(|t| {
        let format = BC_FORMATS[t];
        let mut out = Vec::new();
        out.extend(BC_MAGIC);
        let tag: u32 = if t == 0 { 3 } else { 5 };
        for v in [BC_VERSION, tag, SCAN_SIZE, SCAN_MIPS] {
            out.extend(v.to_le_bytes());
        }
        let mean = if t == 0 { chain.mean_linear } else { [0.0; 3] };
        for m in mean {
            out.extend(m.to_le_bytes());
        }
        for (mip, level) in chain.levels[t].iter().enumerate() {
            let edge = (SCAN_SIZE as usize >> mip).max(1);
            let rgba: Vec<u8> = if t == 0 {
                level.clone()
            } else {
                level
                    .chunks_exact(2)
                    .flat_map(|p| [p[0], p[1], 0, 255])
                    .collect()
            };
            let mut block = vec![0u8; bc_level_bytes(format, edge)];
            format.compress(&rgba, edge, edge, params, &mut block);
            out.extend(block);
        }
        out
    });
    Ok(BcSet { files })
}

/// Parses BC file `t` ([`BC_FILES`] order) into its mip levels and header mean.
fn parse_bc(bytes: &[u8], t: usize, path: &Path) -> Result<MipChain, ScanError> {
    let bad = || ScanError::Bc {
        path: path.display().to_string(),
    };
    if bytes.len() < BC_HEADER || bytes[..4] != BC_MAGIC {
        return Err(bad());
    }
    let word = |i: usize| {
        let o = 4 + 4 * i;
        [bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]
    };
    let tag: u32 = if t == 0 { 3 } else { 5 };
    if [BC_VERSION, tag, SCAN_SIZE, SCAN_MIPS] != [0, 1, 2, 3].map(|i| u32::from_le_bytes(word(i)))
    {
        return Err(bad());
    }
    let mean_linear = [4, 5, 6].map(|i| f32::from_le_bytes(word(i)));
    let mut levels = Vec::with_capacity(SCAN_MIPS as usize);
    let mut at = BC_HEADER;
    for mip in 0..SCAN_MIPS as usize {
        let len = bc_level_bytes(BC_FORMATS[t], (SCAN_SIZE as usize >> mip).max(1));
        let level = bytes.get(at..at + len).ok_or_else(bad)?;
        levels.push(level.to_vec());
        at += len;
    }
    if at != bytes.len() {
        return Err(bad());
    }
    Ok(MipChain {
        levels: [levels, Vec::new(), Vec::new()],
        mean_linear,
    })
}

/// Decodes mip 0 of a BC file (`t` in [`BC_FILES`] order) back to RGBA8 (BC5: R, G, 0, 255).
pub fn decode_bc_level0(bytes: &[u8], t: usize) -> Result<Vec<u8>, ScanError> {
    let chain = parse_bc(bytes, t.min(2), Path::new("bc data"))?;
    let edge = SCAN_SIZE as usize;
    let mut rgba = vec![0u8; edge * edge * 4];
    BC_FORMATS[t.min(2)].decompress(&chain.levels[0][0], edge, edge, &mut rgba);
    Ok(rgba)
}

/// Reads the three BC files of a set.
fn load_bc_set(def: &TextureSetDef, assets: &Path) -> Result<MipChain, ScanError> {
    let paths = bc_paths(def, assets);
    let mut chain = MipChain {
        levels: [Vec::new(), Vec::new(), Vec::new()],
        mean_linear: [0.0; 3],
    };
    for (t, path) in paths.iter().enumerate() {
        let mut part = parse_bc(&read_file(path)?, t, path)?;
        chain.levels[t] = std::mem::take(&mut part.levels[0]);
        if t == 0 {
            chain.mean_linear = part.mean_linear;
        }
    }
    Ok(chain)
}

/// The loaded and mipped sets in file order (`None` where loading failed, after one `warn!`):
/// block-compressed files with `bc`, else the PNGs.
fn load_chains(sets: &TextureSetRegistry, assets: &Path, bc: bool) -> Vec<Option<MipChain>> {
    let defs: Vec<&TextureSetDef> = sets.iter().collect();
    defs.par_iter()
        .map(|def| {
            let chain = if bc {
                load_bc_set(def, assets)
            } else {
                decode_set(def, assets).map(|d| build_chain(&d))
            };
            match chain {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(set = %def.name, "texture set disabled, using the procedural pattern: {e}");
                    None
                }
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

/// Texture formats of the three arrays.
fn formats(bc: bool) -> [wgpu::TextureFormat; 3] {
    use wgpu::TextureFormat as F;
    if bc {
        [F::Bc3RgbaUnormSrgb, F::Bc5RgUnorm, F::Bc5RgUnorm]
    } else {
        [F::Rgba8UnormSrgb, F::Rg8Unorm, F::Rg8Unorm]
    }
}

/// Whether to load the block-compressed files: the device can sample BC and every set has them.
fn use_bc(device: &wgpu::Device, sets: &TextureSetRegistry, assets: &Path) -> bool {
    device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        && sets
            .iter()
            .all(|def| bc_paths(def, assets).iter().all(|p| p.exists()))
}

/// The scan texture arrays, the per-layer uniform and the layout the material table reads.
pub struct ScanTextures {
    /// Which sets loaded where.
    pub layout: ScanLayout,
    /// Whether the arrays are block-compressed (BC3 / BC5 / BC5).
    pub block_compressed: bool,
    /// Array view of `scan_albedo_h` (albedo sRGB, height in alpha).
    pub albedo_view: wgpu::TextureView,
    /// Array view of `scan_nrm` (normal XY).
    pub nrm_view: wgpu::TextureView,
    /// Array view of `scan_rao` (roughness, AO).
    pub rao_view: wgpu::TextureView,
    /// Uniform `array<vec4<f32>, 8>`: per layer `(1 / tile_m, hex rotation range in radians, 0, 0)`.
    pub sets_buffer: wgpu::Buffer,
    _textures: [wgpu::Texture; 3],
}

impl ScanTextures {
    /// Loads every set of `sets` (in parallel, deterministic order) and uploads the mip chains.
    /// With no loadable set, 1 x 1 x 1 dummies keep the bind group layout unchanged.
    pub fn load(device: &wgpu::Device, queue: &wgpu::Queue, sets: &TextureSetRegistry) -> Self {
        let t0 = std::time::Instant::now();
        let assets = cw_data::assets_dir();
        let bc = use_bc(device, sets, &assets);
        let chains = load_chains(sets, &assets, bc);
        let (layout, order) = make_layout(sets, &chains);
        let bc = bc && !order.is_empty();
        let layers = order.len().max(1) as u32;
        let (size, mips) = if order.is_empty() {
            (1, 1)
        } else {
            (SCAN_SIZE, SCAN_MIPS)
        };
        let labels = [
            "smooth scan albedo+height",
            "smooth scan normal",
            "smooth scan rough+ao",
        ];
        let fmts = formats(bc);
        let textures: [wgpu::Texture; 3] = std::array::from_fn(|t| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(labels[t]),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: layers,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmts[t],
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        });
        let mut uniform = [[0.0f32; 4]; MAX_SCAN_SETS];
        if order.is_empty() {
            // Neutral texels; no material points at them.
            let dummies: [&[u8]; 3] = [&[128, 128, 128, 255], &[128, 128], &[128, 255]];
            for (t, d) in textures.iter().zip(dummies) {
                write_level(queue, t, 0, 0, 1, d);
            }
        }
        let mut bytes = 0usize;
        for (layer, &i) in order.iter().enumerate() {
            let Some(chain) = chains[i].as_ref() else {
                continue;
            };
            let Some(def) = sets.iter().nth(i) else {
                continue;
            };
            for (t, texture) in textures.iter().enumerate() {
                for (mip, data) in chain.levels[t].iter().enumerate() {
                    let edge = (SCAN_SIZE >> mip).max(1);
                    write_level(queue, texture, layer as u32, mip as u32, edge, data);
                    bytes += data.len();
                }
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
            block_compressed = bc,
            mib = bytes as f32 / (1024.0 * 1024.0),
            ms = t0.elapsed().as_secs_f32() * 1000.0,
            "photoscan texture sets"
        );
        Self {
            layout,
            block_compressed: bc,
            albedo_view: view(&textures[0]),
            nrm_view: view(&textures[1]),
            rao_view: view(&textures[2]),
            sets_buffer,
            _textures: textures,
        }
    }
}

/// Uploads mip `mip` (edge `edge` texels) of layer `layer`; `data` is tightly packed rows of
/// texels or, for block formats, of 4 x 4 blocks.
fn write_level(
    queue: &wgpu::Queue,
    t: &wgpu::Texture,
    layer: u32,
    mip: u32,
    edge: u32,
    data: &[u8],
) {
    let format = t.format();
    let (bw, bh) = format.block_dimensions();
    let Some(block_bytes) = format.block_copy_size(None) else {
        return;
    };
    let (bx, by) = (edge.div_ceil(bw), edge.div_ceil(bh));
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
            bytes_per_row: Some(bx * block_bytes),
            rows_per_image: Some(by),
        },
        wgpu::Extent3d {
            width: bx * bw,
            height: by * bh,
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
        let chains = load_chains(&sets, &cw_data::assets_dir(), false);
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
        let chains = load_chains(&sets, &root, false);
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
        assert_eq!(c.levels[0].len(), SCAN_MIPS as usize);
        assert_eq!(c.levels[0][10].len(), 4);
        assert_eq!(c.levels[1][10].len(), 2);
        // The 1 x 1 mip carries the mean colour: sRGB-encoded within one step of the f32 mean.
        let lut = linear_to_srgb_lut();
        for k in 0..3 {
            let want = lut[(c.mean_linear[k].clamp(0.0, 1.0) * 4095.0).round() as usize];
            assert!(
                i32::from(c.levels[0][10][k]).abs_diff(i32::from(want)) <= 2,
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
        assert!((srgb_to_linear(c.levels[0][1][0]) - mean).abs() < 0.01);
        // Flat normals stay flat (x = y = 0 at 128 / 255).
        assert!(c.levels[1][3][0].abs_diff(128) <= 1 && c.levels[1][3][1].abs_diff(128) <= 1);
        // Roughness and AO travel in their own texture.
        assert_eq!((c.levels[2][3][0], c.levels[2][3][1]), (100, 255));
    }

    /// A synthetic packed set: smooth albedo / height / normal ramps (BC friendly) with constant
    /// roughness and AO.
    fn synthetic_set() -> (Vec<u8>, Vec<u8>) {
        let n = SCAN_SIZE as usize;
        let mut albedo_h = Vec::with_capacity(n * n * 4);
        let mut nrm = Vec::with_capacity(n * n * 4);
        for i in 0..n * n {
            let (x, y) = ((i % n) as f32 / n as f32, (i / n) as f32 / n as f32);
            let s = (x * std::f32::consts::TAU).sin() * 0.5 + 0.5;
            let q = |v: f32| (v * 255.0).round() as u8;
            albedo_h.extend([q(0.2 + 0.5 * s), q(0.3 + 0.2 * y), q(0.25), q(s)]);
            nrm.extend([q(0.5 + 0.3 * (s - 0.5)), q(0.5 - 0.2 * (y - 0.5)), 180, 230]);
        }
        (albedo_h, nrm)
    }

    #[test]
    fn bc_files_round_trip_with_the_png_mean_and_mips() {
        let (ah, nr) = synthetic_set();
        let set = encode_bc_set(&ah, &nr).expect("encode");
        let png_chain = build_chain(&Decoded {
            albedo_h: ah.clone(),
            nrm: nr.clone(),
        });
        let dir = std::env::temp_dir().join("cw_scan_tex_bc_round_trip");
        std::fs::create_dir_all(&dir).expect("dir");
        for (t, bytes) in set.files.iter().enumerate() {
            let chain = parse_bc(bytes, t, Path::new("mem")).expect("parse");
            assert_eq!(chain.levels[0].len(), SCAN_MIPS as usize);
            // 3 bytes a texel over the three textures (BC3 1, BC5 1 + 1), 1 x 1 mips one block.
            assert_eq!(chain.levels[0][0].len(), (SCAN_SIZE * SCAN_SIZE) as usize);
            assert_eq!(chain.levels[0][10].len(), 16);
            if t == 0 {
                assert_eq!(chain.mean_linear, png_chain.mean_linear);
            }
            // Decoded level 0 stays within a few steps of the source on these smooth ramps.
            let rgba = decode_bc_level0(bytes, t).expect("decode");
            let src = &png_chain.levels[t][0];
            let ch = if t == 0 { 4 } else { 2 };
            let mut err = 0u64;
            for (i, px) in rgba.chunks_exact(4).enumerate() {
                for c in 0..ch {
                    err += u64::from(px[c].abs_diff(src[i * ch + c]));
                }
            }
            let mean_err = err as f64 / (src.len() as f64);
            assert!(mean_err < 3.0, "texture {t}: mean |err| {mean_err}");
        }
        // A file of the wrong kind or length is rejected, not half-loaded.
        assert!(parse_bc(&set.files[0], 1, Path::new("x")).is_err());
        assert!(parse_bc(&set.files[1][..100], 1, Path::new("x")).is_err());
        assert!(encode_bc_set(&ah[..16], &nr).is_err());
    }

    #[test]
    fn bundled_bc_files_match_the_pngs_when_present() {
        let sets = TextureSetRegistry::load_bundled().expect("sets");
        let root = cw_data::assets_dir();
        if !sets.iter().all(|s| {
            bc_paths(s, &root).iter().all(|p| p.exists()) && root.join(&s.albedo_height).exists()
        }) {
            eprintln!("packed BC sets absent (scripts/fetch_cc0_textures.sh), skipping");
            return;
        }
        let bc = load_chains(&sets, &root, true);
        let png = load_chains(&sets, &root, false);
        for (b, p) in bc.iter().zip(&png) {
            let (b, p) = (b.as_ref().expect("bc"), p.as_ref().expect("png"));
            assert_eq!(
                b.mean_linear, p.mean_linear,
                "packer and loader share the chain"
            );
            assert!(b.levels.iter().all(|l| l.len() == SCAN_MIPS as usize));
        }
    }
}
