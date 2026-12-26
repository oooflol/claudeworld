//! Procedural bark: one tileable albedo + normal layer per [`BarkStyle`].
//!
//! Every style is a periodic height field `(u, v)` with a colour of its own: `u` runs around the
//! trunk, `v` along it. The albedo is near-neutral (the species' trunk colour tints it) with a mean
//! green of [`BARK_MEAN`], which leaves headroom above the mean for bright ridges and papery
//! bands; shaders divide by the mean again (`BARK_GAIN` of [`bark_wgsl`]).

use super::{encode_normal, hash01, smooth01};
use cw_data::BarkStyle;
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};

/// Metres of branch per repeat of the bark texture along it.
pub const BARK_TILE_M: f32 = 0.9;
/// Mean green value of every bark albedo layer.
pub const BARK_MEAN: f32 = 0.66;

/// Bark albedo and tangent-space normal maps with mip chains; the layer of a style is
/// [`BarkStyle::layer`].
#[derive(Clone, Debug)]
pub struct BarkTextures {
    /// Edge of level 0, texels.
    pub size: u32,
    /// Albedo RGBA8 per mip level, the layers of the level back to back.
    pub albedo_mips: Vec<Vec<u8>>,
    /// Normal RGBA8 per mip level (`n * 0.5 + 0.5`, +u right, +v down), same layout.
    pub normal_mips: Vec<Vec<u8>>,
}

impl BarkTextures {
    /// Number of layers (one per bark style).
    pub const LAYERS: usize = BarkStyle::ALL.len();

    /// Edge of mip `level`, texels.
    pub fn level_size(&self, level: usize) -> u32 {
        (self.size >> level).max(1)
    }

    /// RGBA8 albedo and normal bytes of `style` at mip `level`.
    pub fn layer(&self, level: usize, style: BarkStyle) -> (&[u8], &[u8]) {
        let bytes = (self.level_size(level) as usize).pow(2) * 4;
        let range = usize::from(style.layer()) * bytes..(usize::from(style.layer()) + 1) * bytes;
        (
            &self.albedo_mips[level][range.clone()],
            &self.normal_mips[level][range],
        )
    }

    /// Total bytes of both mip chains.
    pub fn bytes(&self) -> u64 {
        self.albedo_mips
            .iter()
            .chain(&self.normal_mips)
            .map(|m| m.len() as u64)
            .sum()
    }
}

/// WGSL constants of the bark textures: tile length, the gain that undoes [`BARK_MEAN`] and the
/// layers the shaders treat specially (peeling bark turns furrowed at the foot of a trunk).
pub fn bark_wgsl() -> String {
    format!(
        "const BARK_TILE_M: f32 = {BARK_TILE_M:.3};\nconst BARK_GAIN: f32 = {:.5};\nconst BARK_LAYER_FURROWED: i32 = {};\nconst BARK_LAYER_PEELING: i32 = {};\n",
        1.0 / BARK_MEAN,
        BarkStyle::Furrowed.layer(),
        BarkStyle::Peeling.layer(),
    )
}

/// Value noise on a lattice of `fx` x `fy` cells that wraps in both axes.
fn periodic_noise(u: f32, v: f32, fx: u32, fy: u32, seed: u32) -> f32 {
    let (x, y) = (u.rem_euclid(1.0) * fx as f32, v.rem_euclid(1.0) * fy as f32);
    let (ix, iy) = (x.floor() as u32, y.floor() as u32);
    let (tx, ty) = (x - x.floor(), y - y.floor());
    let q = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (tx, ty) = (q(tx), q(ty));
    let h = |dx: u32, dy: u32| hash01(((ix + dx) % fx) + seed * 977, ((iy + dy) % fy) + 31 * seed);
    let (a, b) = (
        h(0, 0) + (h(1, 0) - h(0, 0)) * tx,
        h(0, 1) + (h(1, 1) - h(0, 1)) * tx,
    );
    a + (b - a) * ty
}

/// Cellular noise on a lattice of `fx` x `fy` cells that wraps in both axes: how far the point is
/// from the border between its cell and the next (0 on the border), and a hash of its cell.
fn periodic_cells(u: f32, v: f32, fx: u32, fy: u32, seed: u32) -> (f32, f32) {
    let (x, y) = (u.rem_euclid(1.0) * fx as f32, v.rem_euclid(1.0) * fy as f32);
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (mut d1, mut d2, mut id) = (f32::MAX, f32::MAX, 0.0);
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (cx, cy) = (ix + dx, iy + dy);
            let (wx, wy) = (
                cx.rem_euclid(fx as i32) as u32 + seed * 613,
                cy.rem_euclid(fy as i32) as u32 + seed * 29,
            );
            let px = cx as f32 + 0.15 + 0.7 * hash01(wx, wy);
            let py = cy as f32 + 0.15 + 0.7 * hash01(wy, wx + 7919);
            let d = ((px - x).powi(2) + (py - y).powi(2)).sqrt();
            if d < d1 {
                (d1, d2, id) = (d, d1, hash01(wx + 104_729, wy));
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    (d2 - d1, id)
}

/// One bark sample: height (any scale), brightness and a colour multiplier.
struct Bark {
    height: f32,
    shade: f32,
    tint: [f32; 3],
}

/// Fine vertical fibres, 0 to 1.
fn fibres(u: f32, v: f32, seed: u32) -> f32 {
    [(28u32, 3u32, 0.6f32), (64, 5, 0.4)]
        .into_iter()
        .zip(seed..)
        .map(|((fx, fy, w), s)| w * (1.0 - (2.0 * periodic_noise(u, v, fx, fy, s) - 1.0).abs()))
        .sum()
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t)
}

/// Long vertical ridges that part and join around deep dark fissures, broken by a few cross
/// cracks.
fn furrowed(u: f32, v: f32) -> Bark {
    let wu = u + 0.05 * (periodic_noise(u, v, 4, 5, 1) - 0.5);
    let wv = v + 0.05 * (periodic_noise(u, v, 3, 4, 2) - 0.5);
    // Two families of fissures wander up the trunk and cross: long lens-shaped ridges remain.
    let family = |turns: f32, fx, fy, seed| {
        let phase = 2.2 * periodic_noise(wu, wv, fx, fy, seed);
        ((turns * wu + phase) * PI).sin().abs()
    };
    let edge = family(7.0, 4, 4, 3).min(family(6.0, 5, 3, 5));
    let id = periodic_noise(wu, wv, 8, 5, 6);
    let ridge = smooth01(0.04, 0.62, edge);
    let crack = smooth01(0.80, 0.92, periodic_noise(wu, wv, 9, 26, 4)) * ridge;
    let f = fibres(wu, wv, 10);
    Bark {
        height: ridge + 0.22 * f - 0.3 * crack,
        shade: (0.24 + 0.76 * ridge) * (0.78 + 0.34 * f) * (1.0 - 0.4 * crack) * (0.9 + 0.2 * id),
        // Warm in the fissures, greyed on the weathered ridges (trunk colours are those of wood).
        tint: mix3([1.06, 0.97, 0.86], [0.80, 1.0, 1.20], ridge),
    }
}

/// Papery pale sheets: dark horizontal lenticels, and bands whose curling lower edge casts a dark
/// line and bares the warm inner bark.
fn peeling(u: f32, v: f32) -> Bark {
    let wv = v + 0.035 * (periodic_noise(u, v, 3, 3, 40) - 0.5);
    // Each band rises towards its curled edge and drops there; only parts of an edge have come
    // loose.
    let band = (wv * 5.0).rem_euclid(1.0);
    let row = (wv * 5.0).floor().rem_euclid(5.0) as u32;
    let loose = smooth01(0.45, 0.65, periodic_noise(u, v, 4, 5, 50 + row));
    let curl = smooth01(0.80, 0.97, band) * loose;
    let under = (1.0 - smooth01(0.0, 0.07, band)) * loose;
    let dash = periodic_noise(u, v, 7, 44, 41) * 0.75 + periodic_noise(u, v, 3, 44, 42) * 0.25;
    let lenticel = smooth01(0.70, 0.78, dash);
    let grain = periodic_noise(u, v, 5, 70, 43);
    let smudge = smooth01(0.62, 0.85, periodic_noise(u, v, 4, 6, 44));
    let dark = lenticel.max(0.85 * under);
    let paper = mix3([1.0, 1.0, 0.98], [1.0, 0.97, 0.92], smudge);
    let paper = mix3(paper, [1.12, 0.94, 0.78], 0.8 * curl);
    Bark {
        height: 0.5 * curl - 0.35 * under - 0.22 * lenticel + 0.06 * grain,
        shade: (0.93 + 0.07 * grain) * (1.0 - 0.14 * smudge) * (1.0 - 0.76 * dark),
        tint: mix3(paper, [1.05, 0.98, 0.92], dark),
    }
}

/// Irregular flaky plates, each at its own level and in its own red-brown, between dark seams.
fn scaly(u: f32, v: f32) -> Bark {
    let wu = u + 0.05 * (periodic_noise(u, v, 6, 6, 60) - 0.5);
    let wv = v + 0.05 * (periodic_noise(u, v, 5, 7, 61) - 0.5);
    let (edge, id) = periodic_cells(wu, wv, 6, 5, 62);
    let (flake, fid) = periodic_cells(wu, wv, 13, 15, 63);
    let plate = smooth01(0.02, 0.16, edge);
    let chip = smooth01(0.0, 0.10, flake);
    let grain = periodic_noise(u, v, 40, 30, 64);
    Bark {
        height: plate * (0.75 + 0.35 * id) + 0.16 * chip + 0.10 * fid + 0.05 * grain,
        shade: (0.22 + 0.78 * plate) * (0.80 + 0.20 * chip) * (0.78 + 0.30 * id + 0.14 * grain),
        tint: mix3(
            [0.95, 0.98, 1.02],
            mix3([1.08, 0.97, 0.86], [0.92, 1.0, 1.08], fid),
            plate,
        ),
    }
}

/// Thin tight bark: faint horizontal bands, small lens-shaped pores and pale lichen.
fn smooth(u: f32, v: f32) -> Bark {
    let wv = v + 0.05 * (periodic_noise(u, v, 2, 3, 80) - 0.5);
    let bands = periodic_noise(u, wv, 2, 22, 81) * 0.6 + periodic_noise(u, wv, 4, 50, 82) * 0.4;
    let mottle = periodic_noise(u, v, 5, 5, 83) * 0.6 + periodic_noise(u, v, 13, 13, 84) * 0.4;
    let lichen = smooth01(0.58, 0.70, mottle);
    let pore = smooth01(0.84, 0.92, periodic_noise(u, v, 16, 40, 85));
    Bark {
        height: 0.5 * bands + 0.12 * lichen - 0.2 * pore,
        shade: (0.84 + 0.18 * bands) * (1.0 + 0.16 * lichen) * (1.0 - 0.35 * pore),
        tint: mix3([1.0, 1.0, 0.98], [0.94, 1.03, 0.93], lichen),
    }
}

/// Two sets of stringy strands that wind around the trunk in opposite senses, one over the other
/// by turns.
fn grooved(u: f32, v: f32) -> Bark {
    let w = 0.35 * (periodic_noise(u, v, 4, 4, 100) - 0.5) + 0.1 * periodic_noise(u, v, 9, 9, 101);
    let strand = |a: f32, b: f32, k: f32| 0.5 + 0.5 * ((a * u + b * v + k * w) * TAU).sin();
    let (s1, s2) = (strand(7.0, 2.0, 2.0), strand(7.0, -2.0, -2.0));
    let over = smooth01(0.40, 0.60, periodic_noise(u, v, 5, 4, 102));
    let weave = (s1 * over + s2 * (1.0 - over)).max(0.55 * s1.min(s2));
    let ridge = weave.powf(0.7);
    let f = fibres(u + 0.05 * w, v, 103);
    Bark {
        height: ridge + 0.25 * f,
        shade: (0.36 + 0.64 * ridge) * (0.74 + 0.40 * f),
        tint: mix3([1.08, 0.97, 0.84], [1.0, 1.0, 0.95], ridge),
    }
}

/// The pattern of `style` and how steep its relief is drawn.
fn pattern(style: BarkStyle) -> (fn(f32, f32) -> Bark, f32) {
    match style {
        BarkStyle::Furrowed => (furrowed, 0.020),
        BarkStyle::Peeling => (peeling, 0.009),
        BarkStyle::Scaly => (scaly, 0.014),
        BarkStyle::Smooth => (smooth, 0.006),
        BarkStyle::Grooved => (grooved, 0.018),
    }
}

/// Paints one style at `size` x `size`: `(albedo, normal)` RGBA8 at level 0.
fn paint(style: BarkStyle, size: u32) -> (Vec<u8>, Vec<u8>) {
    let (f, relief) = pattern(style);
    let n = size as usize;
    let at = |k: usize| (k as f32 + 0.5) / n as f32;
    let s: Vec<Bark> = (0..n * n).map(|i| f(at(i % n), at(i / n))).collect();
    let (lo, hi) = s.iter().fold((f32::MAX, f32::MIN), |(a, b), x| {
        (a.min(x.height), b.max(x.height))
    });
    let mean = s.iter().map(|x| x.shade * x.tint[1]).sum::<f32>() / s.len() as f32;
    let gain = BARK_MEAN / mean.max(1.0e-3);
    let h = |x: usize, y: usize| s[(y % n) * n + x % n].height;
    let strength = size as f32 * relief / (hi - lo).max(1.0e-6);
    let mut albedo = Vec::with_capacity(n * n * 4);
    let mut normal = Vec::with_capacity(n * n * 4);
    for y in 0..n {
        for x in 0..n {
            let b = &s[y * n + x];
            albedo.extend(
                b.tint
                    .map(|t| ((b.shade * gain * t).clamp(0.0, 1.0) * 255.0 + 0.5) as u8),
            );
            albedo.push(255);
            let dx = h(x + 1, y) - h(x + n - 1, y);
            let dy = h(x, y + 1) - h(x, y + n - 1);
            normal.extend(encode_normal([-dx * strength, -dy * strength, 1.0]));
        }
    }
    (albedo, normal)
}

fn next_mip_plain(src: &[u8], size: usize, normal: bool) -> Vec<u8> {
    let s = (size / 2).max(1);
    let mut out = vec![0u8; s * s * 4];
    for y in 0..s {
        for x in 0..s {
            let mut acc = [0.0f32; 4];
            for sy in 0..2 {
                for sx in 0..2 {
                    let (xx, yy) = ((x * 2 + sx).min(size - 1), (y * 2 + sy).min(size - 1));
                    let p = &src[(yy * size + xx) * 4..][..4];
                    for k in 0..4 {
                        acc[k] += if normal && k < 3 {
                            f32::from(p[k]) / 255.0 * 2.0 - 1.0
                        } else {
                            f32::from(p[k])
                        };
                    }
                }
            }
            let o = (y * s + x) * 4;
            if normal {
                out[o..o + 4].copy_from_slice(&encode_normal([acc[0], acc[1], acc[2]]));
            } else {
                for k in 0..4 {
                    out[o + k] = (acc[k] / 4.0 + 0.5) as u8;
                }
            }
        }
    }
    out
}

/// Albedo and normal texels of one style at one level.
type Maps = (Vec<u8>, Vec<u8>);

/// Paints the bark of every style at `size` x `size` with full mip chains.
pub fn build_bark(size: u32) -> BarkTextures {
    let levels = size.max(1).ilog2() as usize + 1;
    // Per style, the maps of every level.
    let chains: Vec<Vec<Maps>> = BarkStyle::ALL
        .par_iter()
        .map(|&style| {
            let mut chain = vec![paint(style, size)];
            for level in 1..levels {
                let s = (size >> (level - 1)) as usize;
                let (a, n) = &chain[level - 1];
                chain.push((next_mip_plain(a, s, false), next_mip_plain(n, s, true)));
            }
            chain
        })
        .collect();
    let concat = |pick: fn(&Maps) -> &Vec<u8>| -> Vec<Vec<u8>> {
        (0..levels)
            .map(|l| {
                chains
                    .iter()
                    .flat_map(|c| pick(&c[l]).iter().copied())
                    .collect()
            })
            .collect()
    };
    BarkTextures {
        size,
        albedo_mips: concat(|p| &p.0),
        normal_mips: concat(|p| &p.1),
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::normal_stats;
    use super::super::{GAME_TEX_SIZE, HERO_TEX_SIZE};
    use super::*;

    #[test]
    fn every_bark_layer_is_tileable_with_unit_normals_and_full_mips() {
        for size in [GAME_TEX_SIZE, HERO_TEX_SIZE] {
            let b = build_bark(size);
            let n = size as usize;
            assert_eq!(b.albedo_mips.len(), size.ilog2() as usize + 1);
            assert_eq!(b.normal_mips.len(), b.albedo_mips.len());
            for (level, (a, m)) in b.albedo_mips.iter().zip(&b.normal_mips).enumerate() {
                let s = b.level_size(level) as usize;
                assert_eq!(a.len(), s * s * 4 * BarkTextures::LAYERS);
                assert_eq!(m.len(), a.len());
            }
            for style in BarkStyle::ALL {
                let (a, normals) = b.layer(0, style);
                let lum = |x: usize, y: usize| f32::from(a[(y * n + x) * 4 + 1]);
                let mean =
                    a.chunks_exact(4).map(|p| f32::from(p[1])).sum::<f32>() / (n * n * 255) as f32;
                assert!((mean - BARK_MEAN).abs() < 0.04, "{style:?}: mean {mean}");
                // Seam differences are no larger than ordinary neighbour differences.
                let (mut seam_u, mut in_u, mut seam_v, mut in_v) = (0.0, 0.0, 0.0, 0.0);
                for k in 0..n {
                    seam_u += (lum(0, k) - lum(n - 1, k)).abs();
                    seam_v += (lum(k, 0) - lum(k, n - 1)).abs();
                    for m in 1..n {
                        in_u += (lum(m, k) - lum(m - 1, k)).abs() / (n - 1) as f32;
                        in_v += (lum(k, m) - lum(k, m - 1)).abs() / (n - 1) as f32;
                    }
                }
                assert!(
                    seam_u <= in_u * 2.0 + n as f32,
                    "{style:?} u: {seam_u} {in_u}"
                );
                assert!(
                    seam_v <= in_v * 2.0 + n as f32,
                    "{style:?} v: {seam_v} {in_v}"
                );
                let (sd, worst) = normal_stats(normals, None);
                assert!(sd > 0.03, "{style:?}: normal std {sd}");
                assert!(worst < 0.03, "{style:?}: normal length {worst}");
                for level in 1..b.albedo_mips.len() {
                    let (a, normals) = b.layer(level, style);
                    assert!(a.iter().any(|&v| v > 40 && v < 255), "{style:?} {level}");
                    assert!(normal_stats(normals, None).1 < 0.03, "{style:?} {level}");
                }
            }
        }
    }

    #[test]
    fn bark_styles_differ_measurably_and_are_deterministic() {
        let b = build_bark(GAME_TEX_SIZE);
        let again = build_bark(GAME_TEX_SIZE);
        assert_eq!(b.albedo_mips, again.albedo_mips);
        assert_eq!(b.normal_mips, again.normal_mips);
        let diff = |a: &[u8], b: &[u8]| {
            let sum: u64 = a
                .iter()
                .zip(b)
                .map(|(x, y)| u64::from(x.abs_diff(*y)))
                .sum();
            sum as f32 / a.len() as f32
        };
        for (i, x) in BarkStyle::ALL.into_iter().enumerate() {
            for y in &BarkStyle::ALL[i + 1..] {
                let ((ax, nx), (ay, ny)) = (b.layer(0, x), b.layer(0, *y));
                assert!(diff(ax, ay) > 10.0, "{x:?} {y:?}: albedo {}", diff(ax, ay));
                assert!(diff(nx, ny) > 3.0, "{x:?} {y:?}: normal {}", diff(nx, ny));
            }
        }
        // Which way the pattern runs: contrast across the trunk against contrast along it.
        let n = GAME_TEX_SIZE as usize;
        let anisotropy = |style| {
            let (a, _) = b.layer(0, style);
            let g = |x: usize, y: usize| i32::from(a[((y % n) * n + x % n) * 4 + 1]);
            let (mut across, mut along) = (0, 0);
            for y in 0..n {
                for x in 0..n {
                    across += (g(x + 1, y) - g(x, y)).abs();
                    along += (g(x, y + 1) - g(x, y)).abs();
                }
            }
            across as f32 / along as f32
        };
        assert!(anisotropy(BarkStyle::Furrowed) > 1.5, "vertical furrows");
        assert!(anisotropy(BarkStyle::Peeling) < 0.6, "horizontal lenticels");
        assert!(anisotropy(BarkStyle::Smooth) < 0.8, "horizontal bands");
    }

    /// Writes the layers (albedo over normals) side by side into `/tmp/cw_shots/r11_s2_bark.png`.
    #[test]
    #[ignore = "writes a PNG for visual inspection"]
    fn export_bark_sheet() {
        let b = build_bark(HERO_TEX_SIZE);
        let n = HERO_TEX_SIZE as usize;
        let mut img = Vec::with_capacity(n * n * 8 * BarkTextures::LAYERS);
        for normals in [false, true] {
            for y in 0..n {
                for style in BarkStyle::ALL {
                    let (a, m) = b.layer(0, style);
                    img.extend_from_slice(&(if normals { m } else { a })[y * n * 4..][..n * 4]);
                }
            }
        }
        let dir = std::path::Path::new("/tmp/cw_shots");
        std::fs::create_dir_all(dir).expect("dir");
        let file = std::fs::File::create(dir.join("r11_s2_bark.png")).expect("file");
        let (w, h) = ((n * BarkTextures::LAYERS) as u32, 2 * n as u32);
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("header");
        writer.write_image_data(&img).expect("png");
    }
}
