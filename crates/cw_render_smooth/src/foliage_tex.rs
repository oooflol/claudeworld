//! Procedural leaf and needle sprig textures (no image files).
//!
//! Four morphological styles are painted on the CPU once, as RGBA8 layers of a 2D texture array:
//! 0 broadleaf (clustered oval, lobed leaves), 1 slender (small pointed serrated leaves, airy),
//! 2 conifer needles (needle fans along a woody shoot) and 3 drooping (long hanging stem with
//! narrow leaves). The style of a species is chosen from its [`PlantMorphology`] numbers only.
//!
//! Alpha is the leaf silhouette (`>= 0.5` is solid, the shader discards the rest). RGB is a
//! neutral light shade for leaves (the per-instance foliage colour tints it) and a brown wood
//! shade for twigs; the two are told apart by `r - b` (see [`WOOD_RB_MIN`]). Every mip level
//! rescales its alpha so that the share of texels above `0.5` stays that of level 0, which keeps
//! distant cards from thinning out under the alpha test.

use cw_core::glam::Vec2;
use cw_data::{GrowthForm, PlantMorphology};
use std::f32::consts::{PI, TAU};

/// Number of leaf styles (layers of the texture array).
pub const STYLE_COUNT: usize = 4;
/// Edge of a style layer for the game tier, texels.
pub const GAME_TEX_SIZE: u32 = 256;
/// Edge of a style layer for the hero tier, texels.
pub const HERO_TEX_SIZE: u32 = 512;
/// Twig texels have `r - b` above this; leaf texels stay below it.
pub const WOOD_RB_MIN: f32 = 0.05;
/// Supersampling per axis while painting.
const SUPER: usize = 2;

/// Broadleaf style: oval or lobed leaves.
pub const STYLE_BROADLEAF: u32 = 0;
/// Slender style: small pointed serrated leaves.
pub const STYLE_SLENDER: u32 = 1;
/// Conifer style: needle fans.
pub const STYLE_NEEDLES: u32 = 2;
/// Drooping style: narrow leaves hanging from a long stem.
pub const STYLE_DROOPING: u32 = 3;

/// Picks the leaf style of a species from its morphology (never from a name).
pub fn leaf_style(m: &PlantMorphology) -> u32 {
    let columnar = m.apical_dominance >= 0.6 && (m.whorl_count >= 2 || m.branch_angle_deg >= 60.0);
    let bushy_needles =
        m.branch_angle_deg >= 60.0 && m.foliage_density >= 0.8 && m.gravitropism > -0.6;
    if m.gravitropism <= -0.6 {
        STYLE_DROOPING
    } else if columnar || bushy_needles {
        STYLE_NEEDLES
    } else if m.form == GrowthForm::Herb
        || (m.foliage_density <= 0.6
            && m.foliage_cluster_radius_m <= 0.6
            && m.apical_dominance >= 0.45)
    {
        STYLE_SLENDER
    } else {
        STYLE_BROADLEAF
    }
}

/// The painted layers with their mip chain.
#[derive(Clone, Debug)]
pub struct LeafAtlas {
    /// Edge of level 0, texels.
    pub size: u32,
    /// `mips[level]` holds the [`STYLE_COUNT`] layers of that level back to back (RGBA8).
    pub mips: Vec<Vec<u8>>,
}

impl LeafAtlas {
    /// Edge of mip `level`, texels.
    pub fn level_size(&self, level: usize) -> u32 {
        (self.size >> level).max(1)
    }

    /// RGBA8 bytes of one layer at one mip level.
    pub fn layer(&self, level: usize, style: usize) -> &[u8] {
        let s = self.level_size(level) as usize;
        let bytes = s * s * 4;
        &self.mips[level][style * bytes..(style + 1) * bytes]
    }

    /// Total bytes of every level and layer.
    pub fn bytes(&self) -> u64 {
        self.mips.iter().map(|m| m.len() as u64).sum()
    }
}

/// Deterministic hash to `[0, 1)`.
fn hash01(a: u32, b: u32) -> f32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA6B) ^ 0x68E3_1DA4;
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// A supersampled canvas of colour and coverage the primitives are painted into.
struct Canvas {
    n: usize,
    rgb: Vec<[f32; 3]>,
    a: Vec<f32>,
}

/// Shape of a leaf blade: half width over the length `s` in `0..=1`, in `0..=1`.
#[derive(Clone, Copy)]
enum Blade {
    /// Broad oval.
    Oval,
    /// Oval with three soft lobes per side.
    Lobed,
    /// Pointed, with small teeth along the edge.
    Serrated,
    /// Long, narrow and slightly pointed.
    Narrow,
}

impl Blade {
    fn half_width(self, s: f32) -> f32 {
        let base = match self {
            Self::Oval | Self::Lobed => (PI * s).sin().max(0.0).powf(0.62),
            Self::Serrated => (PI * s.powf(0.72)).sin().max(0.0).powf(0.8),
            Self::Narrow => (PI * s.powf(0.8)).sin().max(0.0).powf(0.9),
        };
        match self {
            Self::Lobed => base * (0.82 + 0.18 * (s * TAU * 3.0).cos()),
            Self::Serrated => base * (0.86 + 0.14 * ((s * 46.0).fract() * 2.0 - 1.0).abs()),
            _ => base,
        }
    }
}

impl Canvas {
    fn new(size: u32) -> Self {
        let n = size as usize * SUPER;
        Self {
            n,
            rgb: vec![[0.0; 3]; n * n],
            a: vec![0.0; n * n],
        }
    }

    /// Writes one sample. `uv` is in `0..1` with `v` growing downwards in the image.
    fn put(&mut self, x: usize, y: usize, rgb: [f32; 3]) {
        let i = y * self.n + x;
        self.rgb[i] = rgb;
        self.a[i] = 1.0;
    }

    /// Paints a tapered line from `a` to `b` (uv units) with half widths `w0` to `w1`.
    fn line(&mut self, a: Vec2, b: Vec2, w0: f32, w1: f32, color: impl Fn(f32, f32) -> [f32; 3]) {
        let n = self.n as f32;
        let ab = b - a;
        let len2 = ab.length_squared().max(1.0e-9);
        let pad = w0.max(w1) + 1.0 / n;
        let lo = (a.min(b) - Vec2::splat(pad)) * n;
        let hi = (a.max(b) + Vec2::splat(pad)) * n;
        let (x0, x1) = (
            lo.x.floor().max(0.0) as usize,
            (hi.x.ceil() as usize).min(self.n),
        );
        let (y0, y1) = (
            lo.y.floor().max(0.0) as usize,
            (hi.y.ceil() as usize).min(self.n),
        );
        for y in y0..y1 {
            for x in x0..x1 {
                let p = Vec2::new((x as f32 + 0.5) / n, (y as f32 + 0.5) / n);
                let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
                let d = (p - (a + ab * t)).length();
                let w = w0 + (w1 - w0) * t;
                if d <= w {
                    let side = if w > 0.0 { d / w } else { 0.0 };
                    self.put(x, y, color(t, side));
                }
            }
        }
    }

    /// Paints a leaf blade from `base` along `angle` (radians, image space) with `len` and
    /// `width` (half width at the widest point) in uv units. `tone` scales the shade.
    fn leaf(&mut self, base: Vec2, angle: f32, len: f32, width: f32, blade: Blade, tone: f32) {
        let n = self.n as f32;
        let dir = Vec2::new(angle.cos(), angle.sin());
        let perp = Vec2::new(-dir.y, dir.x);
        let tip = base + dir * len;
        let pad = width + 1.0 / n;
        let lo = (base.min(tip) - Vec2::splat(pad)) * n;
        let hi = (base.max(tip) + Vec2::splat(pad)) * n;
        let (x0, x1) = (
            lo.x.floor().max(0.0) as usize,
            (hi.x.ceil() as usize).min(self.n),
        );
        let (y0, y1) = (
            lo.y.floor().max(0.0) as usize,
            (hi.y.ceil() as usize).min(self.n),
        );
        for y in y0..y1 {
            for x in x0..x1 {
                let p = Vec2::new((x as f32 + 0.5) / n, (y as f32 + 0.5) / n) - base;
                let s = p.dot(dir) / len;
                if !(0.0..=1.0).contains(&s) {
                    continue;
                }
                let t = p.dot(perp) / width;
                let hw = blade.half_width(s);
                if t.abs() > hw {
                    continue;
                }
                // Midrib and side veins darken, the blade brightens a little towards its edge.
                let rib = 1.0 - 0.38 * (1.0 - (t.abs() / 0.07).min(1.0));
                let vein_phase = (s * 9.0 - t.abs() * 2.2).fract();
                let vein = 1.0 - 0.14 * (1.0 - (vein_phase - 0.5).abs() * 6.0).clamp(0.0, 1.0);
                let edge = 0.92 + 0.08 * (t.abs() / hw.max(1.0e-3));
                let shade = (tone * rib * vein * edge).clamp(0.0, 1.0);
                self.put(x, y, [shade, shade * 1.02, shade * 0.98]);
            }
        }
    }

    /// Box-filters to `size` x `size` RGBA8 (colour weighted by coverage).
    fn resolve(&self, size: u32) -> Vec<u8> {
        let s = size as usize;
        let mut out = vec![0u8; s * s * 4];
        for y in 0..s {
            for x in 0..s {
                let (mut cov, mut c) = (0.0f32, [0.0f32; 3]);
                for sy in 0..SUPER {
                    for sx in 0..SUPER {
                        let i = (y * SUPER + sy) * self.n + x * SUPER + sx;
                        cov += self.a[i];
                        for (ck, rk) in c.iter_mut().zip(self.rgb[i]) {
                            *ck += rk * self.a[i];
                        }
                    }
                }
                let o = (y * s + x) * 4;
                let norm = (SUPER * SUPER) as f32;
                let w = cov.max(1.0e-6);
                for k in 0..3 {
                    out[o + k] = ((c[k] / w).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
                out[o + 3] = ((cov / norm).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
        out
    }
}

const WOOD: [f32; 3] = [0.34, 0.23, 0.14];

fn wood_color(t: f32, side: f32) -> [f32; 3] {
    let k = (1.0 - 0.25 * t) * (1.0 - 0.3 * side);
    [WOOD[0] * k, WOOD[1] * k, WOOD[2] * k]
}

fn paint_style(style: u32, size: u32) -> Canvas {
    let mut c = Canvas::new(size);
    let hs = |i: u32, j: u32| hash01(style * 1000 + i, j);
    match style {
        STYLE_BROADLEAF => {
            // Central twig, 9 broad leaves alternating along it and one at the tip.
            c.line(
                Vec2::new(0.5, 0.98),
                Vec2::new(0.5, 0.16),
                0.012,
                0.005,
                wood_color,
            );
            for i in 0..9u32 {
                let t = i as f32 / 9.0;
                let y = 0.86 - t * 0.62;
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                let ang = -PI / 2.0 + side * (0.95 - 0.35 * t) + (hs(i, 1) - 0.5) * 0.25;
                let len = 0.26 - 0.07 * t + hs(i, 2) * 0.03;
                let base = Vec2::new(0.5, y);
                c.line(
                    base,
                    base + Vec2::new(ang.cos(), ang.sin()) * 0.03,
                    0.006,
                    0.004,
                    wood_color,
                );
                let b = base + Vec2::new(ang.cos(), ang.sin()) * 0.03;
                let blade = if i % 3 == 0 {
                    Blade::Lobed
                } else {
                    Blade::Oval
                };
                c.leaf(
                    b,
                    ang,
                    len,
                    0.105 - 0.025 * t,
                    blade,
                    0.78 + 0.22 * hs(i, 3),
                );
            }
            c.leaf(
                Vec2::new(0.5, 0.2),
                -PI / 2.0,
                0.19,
                0.085,
                Blade::Oval,
                0.95,
            );
        }
        STYLE_SLENDER => {
            // A graceful twig bending to one side with small pointed leaves, airy gaps.
            let pts = |t: f32| {
                Vec2::new(
                    0.42 + 0.14 * (t * 2.2).sin() * t + 0.08 * t,
                    0.97 - 0.88 * t,
                )
            };
            let mut prev = pts(0.0);
            for k in 1..=24 {
                let p = pts(k as f32 / 24.0);
                c.line(
                    prev,
                    p,
                    0.008 * (1.0 - 0.6 * k as f32 / 24.0),
                    0.005,
                    wood_color,
                );
                prev = p;
            }
            for i in 0..14u32 {
                let t = 0.12 + i as f32 / 14.0 * 0.84;
                let base = pts(t);
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                let ang = -PI / 2.0 + side * (0.85 + 0.25 * hs(i, 4)) - 0.15 * side * t;
                let len = 0.17 - 0.04 * t + hs(i, 5) * 0.025;
                c.leaf(base, ang, len, 0.075, Blade::Serrated, 0.8 + 0.2 * hs(i, 6));
            }
            let tip = pts(1.0);
            c.leaf(tip, -PI / 2.0 - 0.1, 0.16, 0.06, Blade::Serrated, 0.95);
        }
        STYLE_NEEDLES => {
            // Woody shoot with needle fans radiating along both sides.
            c.line(
                Vec2::new(0.5, 0.99),
                Vec2::new(0.5, 0.05),
                0.014,
                0.007,
                wood_color,
            );
            let rows = 26u32;
            for i in 0..rows {
                let t = i as f32 / rows as f32;
                let y = 0.93 - t * 0.84;
                for (k, spread) in [-0.62f32, -0.36, -0.12, 0.12, 0.36, 0.62]
                    .into_iter()
                    .enumerate()
                {
                    let side = if spread < 0.0 { -1.0 } else { 1.0 };
                    let ang = -PI / 2.0 + spread * 1.9 + (hs(i, 10 + k as u32) - 0.5) * 0.12;
                    let len = (0.2 - 0.07 * t)
                        * (0.85 + 0.3 * hs(i, 20 + k as u32))
                        * (1.0 - 0.12 * spread.abs());
                    let base = Vec2::new(0.5 + side * 0.004, y - 0.01 * (k % 3) as f32);
                    let tip = base + Vec2::new(ang.cos(), ang.sin()) * len;
                    let tone = 0.74 + 0.26 * hs(i, 30 + k as u32);
                    c.line(base, tip, 0.0095, 0.0018, move |t, _| {
                        let s = tone * (0.9 + 0.1 * t);
                        [s, s * 1.02, s * 0.98]
                    });
                }
            }
        }
        _ => {
            // Long hanging stem, narrow leaves draping downward on both sides.
            c.line(
                Vec2::new(0.5, 0.0),
                Vec2::new(0.5, 0.95),
                0.008,
                0.004,
                wood_color,
            );
            for i in 0..14u32 {
                let t = i as f32 / 14.0;
                let y = 0.04 + t * 0.78;
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                let ang = PI / 2.0 - side * (0.5 + 0.25 * hs(i, 40)) + (hs(i, 41) - 0.5) * 0.2;
                let len = 0.22 + 0.06 * hs(i, 42) - 0.05 * t;
                c.leaf(
                    Vec2::new(0.5, y),
                    ang,
                    len,
                    0.036,
                    Blade::Narrow,
                    0.78 + 0.22 * hs(i, 43),
                );
            }
            c.leaf(Vec2::new(0.5, 0.9), PI / 2.0, 0.1, 0.03, Blade::Narrow, 0.9);
        }
    }
    c
}

/// Paints one style layer at `size` x `size` (level 0, RGBA8).
pub fn generate_style(style: u32, size: u32) -> Vec<u8> {
    paint_style(style, size).resolve(size)
}

/// Share of texels of an RGBA8 layer with alpha at or above one half.
pub fn alpha_coverage(rgba: &[u8]) -> f32 {
    let solid = rgba.chunks_exact(4).filter(|p| p[3] >= 128).count();
    solid as f32 / (rgba.len() / 4).max(1) as f32
}

/// Halves a layer with a coverage-weighted box filter, then rescales alpha so the share of
/// texels at or above one half matches `coverage`.
fn next_mip(src: &[u8], size: usize, coverage: f32) -> Vec<u8> {
    let s = (size / 2).max(1);
    let mut out = vec![0u8; s * s * 4];
    let mut alpha = vec![0.0f32; s * s];
    for y in 0..s {
        for x in 0..s {
            let (mut a, mut c) = (0.0f32, [0.0f32; 3]);
            let mut cnt = 0.0;
            for sy in 0..2 {
                for sx in 0..2 {
                    let (xx, yy) = ((x * 2 + sx).min(size - 1), (y * 2 + sy).min(size - 1));
                    let p = &src[(yy * size + xx) * 4..][..4];
                    let w = f32::from(p[3]) / 255.0;
                    a += w;
                    cnt += 1.0;
                    for k in 0..3 {
                        c[k] += f32::from(p[k]) * w;
                    }
                }
            }
            let w = a.max(1.0e-6);
            let o = (y * s + x) * 4;
            for k in 0..3 {
                out[o + k] = (c[k] / w + 0.5).clamp(0.0, 255.0) as u8;
            }
            alpha[y * s + x] = a / cnt;
        }
    }
    // Binary search the alpha scale that restores the level 0 coverage.
    let share = |scale: f32| {
        alpha.iter().filter(|&&a| a * scale >= 0.5).count() as f32 / alpha.len() as f32
    };
    let (mut lo, mut hi) = (0.5f32, 4.0f32);
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if share(mid) < coverage {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let scale = 0.5 * (lo + hi);
    for (i, a) in alpha.iter().enumerate() {
        out[i * 4 + 3] = ((a * scale).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
    out
}

/// Paints all styles at `size` and builds the coverage-preserving mip chain down to 1 x 1.
pub fn build_atlas(size: u32) -> LeafAtlas {
    let base: Vec<Vec<u8>> = (0..STYLE_COUNT as u32)
        .map(|s| generate_style(s, size))
        .collect();
    let coverage: Vec<f32> = base.iter().map(|l| alpha_coverage(l)).collect();
    let levels = size.max(1).ilog2() as usize + 1;
    let mut mips = Vec::with_capacity(levels);
    let mut layers = base;
    for level in 0..levels {
        mips.push(layers.concat());
        if level + 1 < levels {
            let s = (size >> level) as usize;
            layers = layers
                .iter()
                .zip(&coverage)
                .map(|(l, &c)| next_mip(l, s, c))
                .collect();
        }
    }
    LeafAtlas { size, mips }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_style_has_a_sane_alpha_coverage_at_both_sizes() {
        for size in [GAME_TEX_SIZE, HERO_TEX_SIZE] {
            for style in 0..STYLE_COUNT as u32 {
                let layer = generate_style(style, size);
                assert_eq!(layer.len(), (size * size * 4) as usize);
                let frac = alpha_coverage(&layer);
                assert!(
                    (0.15..0.85).contains(&frac),
                    "style {style} at {size}: coverage {frac}"
                );
            }
        }
    }

    #[test]
    fn mips_keep_the_coverage_and_the_chain_is_complete() {
        let atlas = build_atlas(GAME_TEX_SIZE);
        assert_eq!(atlas.mips.len(), 9);
        assert_eq!(atlas.level_size(8), 1);
        for style in 0..STYLE_COUNT {
            let c0 = alpha_coverage(atlas.layer(0, style));
            for level in 1..5 {
                let c = alpha_coverage(atlas.layer(level, style));
                assert!(
                    (c - c0).abs() < 0.06,
                    "style {style} level {level}: {c} vs {c0}"
                );
            }
        }
    }

    #[test]
    fn leaf_texels_are_neutral_and_twigs_are_brown() {
        let layer = generate_style(STYLE_BROADLEAF, GAME_TEX_SIZE);
        let (mut leaf, mut wood) = (0, 0);
        for p in layer.chunks_exact(4).filter(|p| p[3] >= 200) {
            let rb = (f32::from(p[0]) - f32::from(p[2])) / 255.0;
            if rb > WOOD_RB_MIN {
                wood += 1;
            } else {
                leaf += 1;
            }
        }
        assert!(leaf > 1000 && wood > 50, "leaf {leaf}, wood {wood}");
    }

    #[test]
    fn styles_follow_the_morphology_numbers() {
        let reg = cw_data::MaterialRegistry::load_bundled().expect("materials");
        let plants = cw_data::PlantRegistry::load_bundled(&reg).expect("plants");
        let style_of = |name: &str| {
            let m = plants
                .id_of(name)
                .and_then(|id| plants.get(id))
                .and_then(|s| s.morphology.as_ref())
                .expect("morphology");
            leaf_style(m)
        };
        assert_eq!(style_of("oak"), STYLE_BROADLEAF);
        assert_eq!(style_of("birch"), STYLE_SLENDER);
        assert_eq!(style_of("conifer"), STYLE_NEEDLES);
        assert_eq!(style_of("willow"), STYLE_DROOPING);
    }
}
