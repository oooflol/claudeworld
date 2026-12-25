//! Procedural leaf and needle sprig textures (no image files).
//!
//! [`STYLE_COUNT`] morphological styles are painted on the CPU once, as RGBA8 layers of a 2D
//! texture array. Tree crowns use 0 broadleaf (clustered oval, lobed leaves), 1 slender (small
//! pointed serrated leaves, airy), 2 conifer needles (needle fans along a woody shoot),
//! 3 drooping (long hanging stem with narrow leaves) and 4 needle spray; the style of a species
//! is chosen from its [`PlantMorphology`] numbers only. Layers 5-10 are the understory cards
//! painted by the `understory` submodule: bracken, hazel, juniper, berry cane, berry fruit and
//! meadow plume.
//!
//! Each style is a full sprig (forked woody shoot, alternating lateral twigs, individually varied
//! leaves, needles, pinnae or berries) with a companion tangent-space normal map, and
//! [`build_bark`] paints a tileable bark albedo + normal pair.
//!
//! Alpha is the leaf silhouette (`>= 0.5` is solid, the shader discards the rest). RGB is a
//! neutral light shade for leaves (the per-instance foliage colour tints it), a brown wood shade
//! for twigs (`r - b` above [`WOOD_RB_MIN`]) and a cool accent shade for fruit and flowers
//! (`b - r` above [`ACCENT_BR_MIN`]) that a shader can tint with a fruit or bloom colour. Every
//! mip level rescales its alpha so that the share of texels above `0.5` stays that of level 0,
//! which keeps distant cards from thinning out under the alpha test.
//!
//! Meshes store the style in a unorm8 vertex byte that holds the layer index itself; shaders
//! decode it with `round(extra.y * 255.0)`, exact for every index up to 255.

use cw_core::glam::Vec2;
use cw_data::{GrowthForm, PlantMorphology};
use std::f32::consts::{PI, TAU};

mod understory;

/// Number of leaf styles (layers of the texture array).
pub const STYLE_COUNT: usize = 11;
// Scatter data may name any layer below `MAX_STYLE_LAYERS`; the atlas must not outgrow it.
const _: () = assert!(STYLE_COUNT as u32 <= cw_data::MAX_STYLE_LAYERS);
/// Edge of a style layer for the game tier, texels.
pub const GAME_TEX_SIZE: u32 = 256;
/// Edge of a style layer for the hero tier, texels.
pub const HERO_TEX_SIZE: u32 = 512;
/// Twig texels have `r - b` above this; leaf texels stay below it.
pub const WOOD_RB_MIN: f32 = 0.05;
/// Fruit and flower (accent) texels have `b - r` above this; leaf and twig texels stay below it.
pub const ACCENT_BR_MIN: f32 = 0.08;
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
/// Needle-spray style: a flat feathery spray, rows of fine needles radiating from short
/// branchlets along a central stem (spruce and fir crowns).
pub const STYLE_SPRAY: u32 = 4;
/// Bracken style: an arching pinnate fern frond with lobed pinnae.
pub const STYLE_BRACKEN: u32 = 5;
/// Hazel style: broad, rounded, doubly serrated leaves along a forked woody shoot.
pub const STYLE_HAZEL: u32 = 6;
/// Juniper style: dense, short glaucous needles in whorls along gnarled branchlets.
pub const STYLE_JUNIPER: u32 = 7;
/// Berry-cane style: an arching thorny cane with serrated trifoliate leaves (no fruit, so a
/// harvested bush still looks whole).
pub const STYLE_BERRY_CANE: u32 = 8;
/// Berry-fruit style: clusters of glossy berries (accent texels) on short pedicels among a few
/// small leaves, laid over a berry bush while it carries fruit.
pub const STYLE_BERRY_FRUIT: u32 = 9;
/// Meadow-plume style: tall arching grass blades with oat-like seed plumes and small umbel and
/// clover flower heads (accent texels).
pub const STYLE_MEADOW_PLUME: u32 = 10;

/// Whether `style` paints conifer needles (fans, sprays or juniper whorls) rather than leaf
/// blades.
pub fn is_needle_style(style: u32) -> bool {
    style == STYLE_NEEDLES || style == STYLE_SPRAY || style == STYLE_JUNIPER
}

/// How much light a leaf of `style` lets through (0 opaque .. 1 a thin leaf blade): high for
/// thin broad leaves and fern fronds, low for dense waxy needles, between for berry clusters.
pub fn style_translucency(style: u32) -> f32 {
    match style {
        STYLE_BROADLEAF | STYLE_BRACKEN | STYLE_HAZEL | STYLE_MEADOW_PLUME => 1.0,
        STYLE_DROOPING => 0.95,
        STYLE_SLENDER => 0.9,
        STYLE_BERRY_CANE => 0.75,
        STYLE_BERRY_FRUIT => 0.35,
        STYLE_NEEDLES | STYLE_SPRAY => 0.3,
        STYLE_JUNIPER => 0.2,
        _ => 0.8,
    }
}

/// Season class of an evergreen style: needles keep their colour all year.
pub const SEASON_EVERGREEN: u32 = 0;
/// Season class of deciduous leaf blades: fresh in spring, gold to russet in autumn, dormant brown
/// in winter.
pub const SEASON_LEAF: u32 = 1;
/// Season class of fern fronds: they turn copper-russet in autumn.
pub const SEASON_FERN: u32 = 2;
/// Season class of meadow grass and herbs: golden olive in autumn, straw in winter.
pub const SEASON_GRASS: u32 = 3;

/// How the foliage of `style` follows the seasons (`SEASON_*`): needle styles
/// ([`is_needle_style`], juniper included) are evergreen, the fern and meadow styles have their
/// own autumn colours, every other leaf blade is deciduous.
pub fn style_season(style: u32) -> u32 {
    if is_needle_style(style) {
        SEASON_EVERGREEN
    } else if style == STYLE_BRACKEN {
        SEASON_FERN
    } else if style == STYLE_MEADOW_PLUME {
        SEASON_GRASS
    } else {
        SEASON_LEAF
    }
}

/// WGSL constant of [`style_season`] per layer (`LEAF_SEASON`; needs `LEAF_STYLE_COUNT` of
/// [`translucency_wgsl`]).
pub fn season_wgsl() -> String {
    let values: Vec<String> = (0..STYLE_COUNT as u32)
        .map(|s| format!("{}u", style_season(s)))
        .collect();
    format!(
        "const LEAF_SEASON: array<u32, {STYLE_COUNT}> = array<u32, {STYLE_COUNT}>({});\n",
        values.join(", ")
    )
}

/// WGSL constants of [`style_translucency`] per layer (`LEAF_TRANSLUCENCY`, `LEAF_STYLE_COUNT`).
pub fn translucency_wgsl() -> String {
    let values: Vec<String> = (0..STYLE_COUNT as u32)
        .map(|s| format!("{:.3}", style_translucency(s)))
        .collect();
    format!(
        "const LEAF_STYLE_COUNT: u32 = {STYLE_COUNT}u;\nconst LEAF_TRANSLUCENCY: array<f32, {STYLE_COUNT}> = array<f32, {STYLE_COUNT}>({});\n",
        values.join(", ")
    )
}

/// Picks the leaf style of a species from its morphology (never from a name).
pub fn leaf_style(m: &PlantMorphology) -> u32 {
    let columnar = m.apical_dominance >= 0.6 && (m.whorl_count >= 2 || m.branch_angle_deg >= 60.0);
    let bushy_needles =
        m.branch_angle_deg >= 60.0 && m.foliage_density >= 0.8 && m.gravitropism > -0.6;
    if m.gravitropism <= -0.6 {
        STYLE_DROOPING
    } else if columnar {
        STYLE_SPRAY
    } else if bushy_needles {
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
    /// Tangent-space normal maps (`n * 0.5 + 0.5`), same layout as `mips`.
    pub normal_mips: Vec<Vec<u8>>,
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

    /// RGBA8 normal-map bytes of one layer at one mip level.
    pub fn normal_layer(&self, level: usize, style: usize) -> &[u8] {
        let s = self.level_size(level) as usize;
        let bytes = s * s * 4;
        &self.normal_mips[level][style * bytes..(style + 1) * bytes]
    }

    /// Total bytes of every level and layer, albedo and normals.
    pub fn bytes(&self) -> u64 {
        self.mips
            .iter()
            .chain(&self.normal_mips)
            .map(|m| m.len() as u64)
            .sum()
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

/// A supersampled canvas of colour, tangent-space normal and coverage the primitives are
/// painted into. Image space: `x` right (+u), `y` down (+v); normals encode `(+u, +v, out)`.
struct Canvas {
    n: usize,
    style: u32,
    seq: u32,
    rgb: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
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
    /// Lanceolate fern pinna, deeply cut into rounded lobes that fade towards the tip.
    Pinnatifid,
    /// Rounded-ovate with a pointed tip and two orders of forward-pointing teeth.
    DoublySerrated,
}

impl Blade {
    fn half_width(self, s: f32) -> f32 {
        let base = match self {
            Self::Oval | Self::Lobed => (PI * s).sin().max(0.0).powf(0.62),
            Self::Serrated => (PI * s.powf(0.72)).sin().max(0.0).powf(0.8),
            Self::Narrow => (PI * s.powf(0.8)).sin().max(0.0).powf(0.9),
            Self::Pinnatifid => (s / 0.1).min(1.0).sqrt() * (1.0 - s).max(0.0).powf(0.7),
            Self::DoublySerrated => (PI * s.powf(0.62)).sin().max(0.0).powf(0.55),
        };
        match self {
            Self::Lobed => base * (0.82 + 0.18 * (s * TAU * 3.0).cos()),
            Self::Serrated => base * (0.86 + 0.14 * ((s * 46.0).fract() * 2.0 - 1.0).abs()),
            Self::Pinnatifid => {
                let lobe = (1.0 - ((s * 8.0).fract() * 2.0 - 1.0).abs()).sqrt();
                let cut = 0.42 + 0.58 * lobe;
                base * (cut + (1.0 - cut) * smooth01(0.7, 1.0, s))
            }
            Self::DoublySerrated => {
                base * (0.86 + 0.09 * (s * 17.0).fract() + 0.05 * (s * 51.0).fract())
            }
            _ => base,
        }
    }
}

/// Unit tangent-space normal from a slope `xy` (clamped so the normal stays well defined).
fn slope_normal(xy: Vec2) -> [f32; 3] {
    let xy = if xy.length() > 0.85 {
        xy.normalize() * 0.85
    } else {
        xy
    };
    [xy.x, xy.y, (1.0 - xy.length_squared()).max(0.0).sqrt()]
}

impl Canvas {
    fn new(size: u32, style: u32) -> Self {
        let n = size as usize * SUPER;
        Self {
            n,
            style,
            seq: 0,
            rgb: vec![[0.0; 3]; n * n],
            nrm: vec![[0.0, 0.0, 1.0]; n * n],
            a: vec![0.0; n * n],
        }
    }

    /// Writes one sample. `uv` is in `0..1` with `v` growing downwards in the image.
    fn put(&mut self, x: usize, y: usize, rgb: [f32; 3], nrm: [f32; 3]) {
        let i = y * self.n + x;
        self.rgb[i] = rgb;
        self.nrm[i] = nrm;
        self.a[i] = 1.0;
    }

    /// Paints a tapered line from `a` to `b` (uv units) with half widths `w0` to `w1`. The
    /// normal is that of a cylinder: it tilts across the width.
    fn line(&mut self, a: Vec2, b: Vec2, w0: f32, w1: f32, color: impl Fn(f32, f32) -> [f32; 3]) {
        let n = self.n as f32;
        let ab = b - a;
        let len2 = ab.length_squared().max(1.0e-9);
        let perp = Vec2::new(-ab.y, ab.x).normalize_or_zero();
        let pad = w0.max(w1) + 1.0 / n;
        let lo = (a.min(b) - Vec2::splat(pad)) * n;
        let hi = (a.max(b) + Vec2::splat(pad)) * n;
        let (x0, x1) = (
            lo.x.floor().max(0.0) as usize,
            (hi.x.ceil().max(0.0) as usize).min(self.n),
        );
        let (y0, y1) = (
            lo.y.floor().max(0.0) as usize,
            (hi.y.ceil().max(0.0) as usize).min(self.n),
        );
        for y in y0..y1 {
            for x in x0..x1 {
                let p = Vec2::new((x as f32 + 0.5) / n, (y as f32 + 0.5) / n);
                let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
                let off = p - (a + ab * t);
                let d = off.length();
                let w = w0 + (w1 - w0) * t;
                if d <= w {
                    let side = if w > 0.0 { d / w } else { 0.0 };
                    let signed = if off.dot(perp) < 0.0 { -side } else { side };
                    let nrm = slope_normal(perp * (signed * 0.85));
                    self.put(x, y, color(t, side), nrm);
                }
            }
        }
    }

    /// Paints a curved woody twig through the quadratic Bezier `a`, `ctrl`, `b`.
    fn twig(&mut self, a: Vec2, ctrl: Vec2, b: Vec2, w0: f32, w1: f32) {
        let steps = 12;
        let mut prev = a;
        for k in 1..=steps {
            let t = k as f32 / steps as f32;
            let p = bez(a, ctrl, b, t);
            let (t0, t1) = ((k - 1) as f32 / steps as f32, t);
            self.line(
                prev,
                p,
                w0 + (w1 - w0) * t0,
                w0 + (w1 - w0) * t1,
                wood_color,
            );
            prev = p;
        }
    }

    /// Paints a leaf blade from `base` along `angle` (radians, image space) with `len` and
    /// `width` (half width at the widest point) in uv units. Every leaf draws its own angle and
    /// size jitter, shade, warm/olive tint, top or paler underside face, tilt, midrib fold and
    /// vein relief.
    fn leaf(&mut self, base: Vec2, angle: f32, len: f32, width: f32, blade: Blade) {
        let id = self.seq;
        self.seq += 1;
        let key = self.style * 8192 + id;
        let r = |k: u32| hash01(key, 100 + k);
        let tone = 0.72 + 0.28 * r(0);
        let under = r(1) < 0.3;
        let hue = r(2) * 2.0 - 1.0;
        let tilt = Vec2::new(r(3) - 0.5, r(4) - 0.5) * 0.6;
        let len = len * (0.88 + 0.24 * r(5));
        let width = width * (0.88 + 0.24 * r(6));
        let angle = angle + (r(7) - 0.5) * 0.3;
        // Sunlit upper faces are darker and glossier, undersides paler.
        let face_tone = if under {
            (tone * 1.12 + 0.04).min(1.0)
        } else {
            tone * 0.92
        };
        let fold_sign = if under { -1.0 } else { 1.0 };
        let n = self.n as f32;
        let dir = Vec2::new(angle.cos(), angle.sin());
        let perp = Vec2::new(-dir.y, dir.x);
        let tip = base + dir * len;
        let pad = width + 1.0 / n;
        let lo = (base.min(tip) - Vec2::splat(pad)) * n;
        let hi = (base.max(tip) + Vec2::splat(pad)) * n;
        let (x0, x1) = (
            lo.x.floor().max(0.0) as usize,
            (hi.x.ceil().max(0.0) as usize).min(self.n),
        );
        let (y0, y1) = (
            lo.y.floor().max(0.0) as usize,
            (hi.y.ceil().max(0.0) as usize).min(self.n),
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
                let sgn = if t < 0.0 { -1.0 } else { 1.0 };
                let across = t.abs() / hw.max(1.0e-3);
                // Midrib and side veins darken, the blade brightens a little towards its edge.
                let rib = 1.0 - 0.38 * (1.0 - (t.abs() / 0.07).min(1.0));
                let vein_phase = (s * 9.0 - t.abs() * 2.2).fract();
                let groove = (1.0 - (vein_phase - 0.5).abs() * 6.0).clamp(0.0, 1.0);
                let vein = 1.0 - 0.14 * groove;
                let edge = 0.92 + 0.08 * across;
                let shade = (face_tone * rib * vein * edge).clamp(0.0, 1.0);
                let rgb = [
                    shade * (1.0 + 0.02 * hue),
                    shade * (1.0 + 0.012 * hue.abs()),
                    shade * (1.0 - 0.02 * hue),
                ];
                // V-fold along the midrib (ridge on the midrib itself), crisp vein relief.
                let fold = perp * (sgn * 0.30 * (0.35 + 0.65 * across) * fold_sign);
                let ridge = perp * ((t / 0.07).clamp(-1.0, 1.0) * 0.45 * (1.0 - across));
                let grad = dir * (9.0 / len) + perp * (-sgn * 2.2 / width);
                let vein_n = -grad.normalize_or_zero()
                    * (if vein_phase < 0.5 { -1.0 } else { 1.0 } * groove * 0.38);
                let nrm = slope_normal(tilt + fold + ridge * fold_sign + vein_n);
                self.put(x, y, rgb, nrm);
            }
        }
    }

    /// A fan of `count` needles from `base`, centred on `angle` with a total `spread` (radians).
    fn needle_fan(&mut self, base: Vec2, angle: f32, len: f32, count: usize, spread: f32) {
        let id = self.seq;
        self.seq += 1;
        let key = self.style * 8192 + id;
        for k in 0..count {
            let f = if count > 1 {
                k as f32 / (count - 1) as f32 - 0.5
            } else {
                0.0
            };
            let ang = angle + f * spread + (hash01(key, 200 + k as u32) - 0.5) * 0.14;
            let l = len * (0.82 + 0.36 * hash01(key, 220 + k as u32)) * (1.0 - 0.18 * f.abs());
            let tone = 0.72 + 0.28 * hash01(key, 240 + k as u32);
            let tip = base + Vec2::new(ang.cos(), ang.sin()) * l;
            self.line(base, tip, 0.0095, 0.0016, move |t, _| {
                let s = tone * (0.9 + 0.1 * t);
                [s, s * 1.02, s * 0.98]
            });
        }
    }

    /// Box-filters to `size` x `size`: RGBA8 albedo (colour weighted by coverage) and RGBA8
    /// tangent-space normal (`n * 0.5 + 0.5`, alpha 255).
    fn resolve(&self, size: u32) -> (Vec<u8>, Vec<u8>) {
        let s = size as usize;
        let mut out = vec![0u8; s * s * 4];
        let mut nout = vec![0u8; s * s * 4];
        for y in 0..s {
            for x in 0..s {
                let (mut cov, mut c, mut nv) = (0.0f32, [0.0f32; 3], [0.0f32; 3]);
                for sy in 0..SUPER {
                    for sx in 0..SUPER {
                        let i = (y * SUPER + sy) * self.n + x * SUPER + sx;
                        cov += self.a[i];
                        for k in 0..3 {
                            c[k] += self.rgb[i][k] * self.a[i];
                            nv[k] += self.nrm[i][k] * self.a[i];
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
                let enc = encode_normal(if cov > 0.0 { nv } else { [0.0, 0.0, 1.0] });
                nout[o..o + 4].copy_from_slice(&enc);
            }
        }
        (out, nout)
    }
}

/// Quadratic Bezier point.
fn bez(a: Vec2, c: Vec2, b: Vec2, t: f32) -> Vec2 {
    let u = 1.0 - t;
    a * (u * u) + c * (2.0 * u * t) + b * (t * t)
}

/// Quadratic Bezier tangent direction (unit).
fn bez_dir(a: Vec2, c: Vec2, b: Vec2, t: f32) -> Vec2 {
    let d = (c - a) * (2.0 * (1.0 - t)) + (b - c) * (2.0 * t);
    d.normalize_or(Vec2::new(0.0, -1.0))
}

/// Encodes a (not necessarily unit) normal as RGBA8 `n * 0.5 + 0.5`.
fn encode_normal(n: [f32; 3]) -> [u8; 4] {
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let n = if l > 1.0e-6 {
        [n[0] / l, n[1] / l, n[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    };
    let e = |x: f32| ((x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [e(n[0]), e(n[1]), e(n[2]), 255]
}

/// Decodes an RGBA8 normal texel to a vector in `-1..1`.
pub fn decode_normal(p: &[u8]) -> [f32; 3] {
    [0, 1, 2].map(|k| f32::from(p[k]) / 255.0 * 2.0 - 1.0)
}

const WOOD: [f32; 3] = [0.34, 0.23, 0.14];

/// Accent (fruit or flower) shade of brightness `v`: cool-shifted so `b - r` stays above
/// [`ACCENT_BR_MIN`] for every `v` the painters use (`>= 0.3`).
fn accent_color(v: f32) -> [f32; 3] {
    let v = v.clamp(0.3, 1.0);
    [v * 0.7, v * 0.78, v]
}

fn wood_color(t: f32, side: f32) -> [f32; 3] {
    let k = (1.0 - 0.25 * t) * (1.0 - 0.3 * side);
    [WOOD[0] * k, WOOD[1] * k, WOOD[2] * k]
}

/// Layout of one branching frond: a forked woody shoot, alternating lateral twigs and leaves
/// (or needle fans) along both.
struct Frond {
    /// Quadratic Bezier of the primary shoot (start, control, end), uv units.
    shoot: [Vec2; 3],
    /// Shoot half width at the start and the end.
    shoot_w: (f32, f32),
    /// Attachment of the first lateral and the spacing, along the shoot (`0..1`).
    lat_t0: f32,
    lat_dt: f32,
    lat_count: usize,
    /// Angle of laterals off the shoot, radians, and their length at the start of the shoot.
    lat_angle: f32,
    lat_len: f32,
    /// Offset added to the lateral end (their curl, e.g. upwards or hanging).
    curl: Vec2,
    /// Positions of leaves along a lateral and along the shoot (`0..1`).
    lat_leaf_t: &'static [f32],
    shoot_leaf_t: &'static [f32],
    /// Leaf length, half width and angle off its twig.
    leaf_len: f32,
    leaf_w: f32,
    leaf_angle: f32,
    /// Blades used alternately.
    blades: [Blade; 2],
    /// Needle fans instead of blades.
    needles: bool,
}

impl Frond {
    /// Paints the whole sprig and returns the number of leaves or needle fans.
    fn paint(&self, c: &mut Canvas, hs: &dyn Fn(u32, u32) -> f32) -> usize {
        let [a, ctrl, b] = self.shoot;
        c.twig(a, ctrl, b, self.shoot_w.0, self.shoot_w.1);
        let mut count = 0usize;
        let mut leaf_at =
            |c: &mut Canvas, p: Vec2, twig_ang: f32, side: f32, taper: f32, i: u32| {
                let ang = twig_ang + side * self.leaf_angle;
                let blade = self.blades[(i % 2) as usize];
                let (len, w) = (self.leaf_len * taper, self.leaf_w * taper);
                if self.needles {
                    let dir = Vec2::new(ang.cos(), ang.sin());
                    c.line(p, p + dir * 0.012, 0.004, 0.003, wood_color);
                    c.needle_fan(p, ang, len, 5, 1.0);
                } else {
                    let dir = Vec2::new(ang.cos(), ang.sin());
                    let stalk = p + dir * 0.014;
                    c.line(p, stalk, 0.004, 0.003, wood_color);
                    c.leaf(stalk, ang, len, w, blade);
                }
                count += 1;
            };
        // Leaves along the primary shoot.
        for (k, &t) in self.shoot_leaf_t.iter().enumerate() {
            let side = if k % 2 == 0 { 1.0 } else { -1.0 };
            let ang = bez_dir(a, ctrl, b, t);
            let ang = ang.y.atan2(ang.x);
            leaf_at(c, bez(a, ctrl, b, t), ang, side, 1.0 - 0.15 * t, k as u32);
        }
        let ang_end = bez_dir(a, ctrl, b, 1.0);
        let ang_end = ang_end.y.atan2(ang_end.x);
        leaf_at(c, b, ang_end, 0.0, 1.0, 0);
        // Alternating lateral twigs, each with its own leaves and a terminal leaf.
        for l in 0..self.lat_count {
            let t = self.lat_t0 + l as f32 * self.lat_dt;
            let side = if l % 2 == 0 { 1.0f32 } else { -1.0 };
            let base = bez(a, ctrl, b, t);
            let d = bez_dir(a, ctrl, b, t);
            let ang = d.y.atan2(d.x) + side * (self.lat_angle + (hs(l as u32, 60) - 0.5) * 0.2);
            let len = self.lat_len * (1.0 - 0.4 * t) * (0.9 + 0.2 * hs(l as u32, 61));
            let dl = Vec2::new(ang.cos(), ang.sin());
            let end = base + dl * len + self.curl * len;
            let lc = base + dl * (len * 0.55) + self.curl * (len * 0.1);
            c.twig(base, lc, end, 0.0075, 0.0035);
            for (k, &s) in self.lat_leaf_t.iter().enumerate() {
                let p = bez(base, lc, end, s);
                let td = bez_dir(base, lc, end, s);
                let lside = if (k + l) % 2 == 0 { 1.0 } else { -1.0 };
                leaf_at(
                    c,
                    p,
                    td.y.atan2(td.x),
                    lside,
                    1.0 - 0.22 * s,
                    (k + l) as u32,
                );
            }
            let td = bez_dir(base, lc, end, 1.0);
            leaf_at(c, end, td.y.atan2(td.x), 0.0, 0.85, l as u32);
        }
        count
    }
}

fn frond_spec(style: u32) -> Frond {
    match style {
        STYLE_BROADLEAF => Frond {
            shoot: [
                Vec2::new(0.5, 0.98),
                Vec2::new(0.43, 0.55),
                Vec2::new(0.53, 0.14),
            ],
            shoot_w: (0.011, 0.005),
            lat_t0: 0.2,
            lat_dt: 0.17,
            lat_count: 4,
            lat_angle: 1.0,
            lat_len: 0.30,
            curl: Vec2::new(0.0, -0.18),
            lat_leaf_t: &[0.3, 0.48, 0.66, 0.82],
            shoot_leaf_t: &[0.1, 0.28, 0.44, 0.6, 0.78],
            leaf_len: 0.15,
            leaf_w: 0.058,
            leaf_angle: 0.9,
            blades: [Blade::Oval, Blade::Lobed],
            needles: false,
        },
        STYLE_SLENDER => Frond {
            shoot: [
                Vec2::new(0.42, 0.98),
                Vec2::new(0.62, 0.55),
                Vec2::new(0.5, 0.1),
            ],
            shoot_w: (0.009, 0.004),
            lat_t0: 0.2,
            lat_dt: 0.18,
            lat_count: 4,
            lat_angle: 0.95,
            lat_len: 0.30,
            curl: Vec2::new(0.0, -0.2),
            lat_leaf_t: &[0.28, 0.46, 0.64, 0.82],
            shoot_leaf_t: &[0.08, 0.28, 0.46, 0.64, 0.8],
            leaf_len: 0.115,
            leaf_w: 0.042,
            leaf_angle: 0.85,
            blades: [Blade::Serrated, Blade::Serrated],
            needles: false,
        },
        STYLE_NEEDLES => Frond {
            shoot: [
                Vec2::new(0.5, 0.99),
                Vec2::new(0.47, 0.5),
                Vec2::new(0.5, 0.06),
            ],
            shoot_w: (0.013, 0.006),
            lat_t0: 0.16,
            lat_dt: 0.18,
            lat_count: 4,
            lat_angle: 0.9,
            lat_len: 0.30,
            curl: Vec2::new(0.0, -0.1),
            lat_leaf_t: &[0.2, 0.38, 0.56, 0.74, 0.9],
            shoot_leaf_t: &[0.08, 0.2, 0.32, 0.46, 0.6, 0.72, 0.84],
            leaf_len: 0.16,
            leaf_w: 0.0,
            leaf_angle: 0.55,
            blades: [Blade::Narrow, Blade::Narrow],
            needles: true,
        },
        _ => Frond {
            shoot: [
                Vec2::new(0.5, 0.02),
                Vec2::new(0.56, 0.5),
                Vec2::new(0.47, 0.95),
            ],
            shoot_w: (0.008, 0.004),
            lat_t0: 0.14,
            lat_dt: 0.2,
            lat_count: 4,
            lat_angle: 0.55,
            lat_len: 0.3,
            curl: Vec2::new(0.0, 0.2),
            lat_leaf_t: &[0.25, 0.42, 0.58, 0.74, 0.9],
            shoot_leaf_t: &[0.08, 0.26, 0.42, 0.6, 0.78],
            leaf_len: 0.2,
            leaf_w: 0.03,
            leaf_angle: 0.5,
            blades: [Blade::Narrow, Blade::Narrow],
            needles: false,
        },
    }
}

/// Paints a needle spray: a gently curved central stem with alternating branchlets that shorten
/// towards the tip (a flat fir-tree outline), each carrying two rows of fine forward-swept needles.
fn paint_spray(c: &mut Canvas, hs: &dyn Fn(u32, u32) -> f32) {
    let (a, ctrl, b) = (
        Vec2::new(0.5, 0.99),
        Vec2::new(0.47, 0.5),
        Vec2::new(0.5, 0.04),
    );
    c.twig(a, ctrl, b, 0.011, 0.006);
    let branchlets = 15usize;
    for i in 0..branchlets {
        let t = 0.07 + 0.88 * i as f32 / (branchlets - 1) as f32;
        let side = if i % 2 == 0 { 1.0f32 } else { -1.0 };
        let base = bez(a, ctrl, b, t);
        let d = bez_dir(a, ctrl, b, t);
        let stem_ang = d.y.atan2(d.x);
        // Acute near the tip, wider at the base; the base branchlets are the longest.
        let ang = stem_ang + side * (0.95 + 0.35 * t + (hs(i as u32, 70) - 0.5) * 0.16);
        let len = (0.1 + 0.27 * t) * (0.92 + 0.16 * hs(i as u32, 71));
        let dir = Vec2::new(ang.cos(), ang.sin());
        let end = base + dir * len;
        c.twig(base, base + dir * (len * 0.5), end, 0.0055, 0.0022);
        // Rows of needles along the branchlet, swept forward on both flanks.
        let needles = 12usize;
        for k in 0..needles {
            let s = 0.12 + 0.88 * k as f32 / (needles - 1) as f32;
            let p = base + dir * (len * s);
            let n_len = 0.085 * (1.0 - 0.45 * s) * (0.85 + 0.3 * hs(i as u32 * 16 + k as u32, 72));
            for flank in [-1.0f32, 1.0] {
                let nang = ang + flank * (0.78 - 0.25 * s);
                let tip = p + Vec2::new(nang.cos(), nang.sin()) * n_len;
                let tone = 0.7 + 0.3 * hs(i as u32 * 32 + k as u32, 73 + (flank > 0.0) as u32);
                c.line(p, tip, 0.0085, 0.0016, move |t, _| {
                    let v = tone * (0.88 + 0.12 * t);
                    [v, v * 1.02, v * 0.97]
                });
            }
        }
        // A short terminal needle at the end of the branchlet.
        let tip = end + dir * 0.04;
        c.line(end, tip, 0.006, 0.0012, |t, _| {
            let v = 0.85 + 0.1 * t;
            [v, v, v * 0.96]
        });
    }
    // The leader's terminal tuft.
    for k in 0..7 {
        let f = k as f32 / 6.0 - 0.5;
        let ang = -std::f32::consts::FRAC_PI_2 + f * 1.4;
        let tip = a + Vec2::new(ang.cos(), -ang.sin()) * 0.07;
        c.line(a, tip, 0.006, 0.0012, |_, _| [0.9, 0.92, 0.88]);
    }
}

fn paint_style(style: u32, size: u32) -> Canvas {
    let mut c = Canvas::new(size, style);
    let hs = |i: u32, j: u32| hash01(style * 1000 + i, j);
    match style {
        STYLE_SPRAY => paint_spray(&mut c, &hs),
        STYLE_BRACKEN => understory::paint_bracken(&mut c),
        STYLE_HAZEL => {
            understory::hazel_frond().paint(&mut c, &hs);
        }
        STYLE_JUNIPER => understory::paint_juniper(&mut c, &hs),
        STYLE_BERRY_CANE => understory::paint_berry_cane(&mut c, &hs),
        STYLE_BERRY_FRUIT => understory::paint_berry_fruit(&mut c, &hs),
        STYLE_MEADOW_PLUME => understory::paint_meadow_plume(&mut c, &hs),
        _ => {
            frond_spec(style).paint(&mut c, &hs);
        }
    }
    c
}

/// Paints one style layer at `size` x `size` (level 0, RGBA8).
pub fn generate_style(style: u32, size: u32) -> Vec<u8> {
    generate_style_pair(style, size).0
}

/// Paints one style layer: `(albedo RGBA8, tangent-space normal RGBA8)` at level 0.
pub fn generate_style_pair(style: u32, size: u32) -> (Vec<u8>, Vec<u8>) {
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

/// Halves a normal layer: coverage-weighted average of the decoded normals, renormalised.
/// `alpha_src` is the albedo layer of the same level (its alpha is the weight).
fn next_mip_normal(src: &[u8], alpha_src: &[u8], size: usize) -> Vec<u8> {
    let s = (size / 2).max(1);
    let mut out = vec![0u8; s * s * 4];
    for y in 0..s {
        for x in 0..s {
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for sy in 0..2 {
                for sx in 0..2 {
                    let (xx, yy) = ((x * 2 + sx).min(size - 1), (y * 2 + sy).min(size - 1));
                    let i = (yy * size + xx) * 4;
                    let w = f32::from(alpha_src[i + 3]) / 255.0;
                    let n = decode_normal(&src[i..i + 4]);
                    wsum += w;
                    for k in 0..3 {
                        acc[k] += n[k] * w;
                    }
                }
            }
            let o = (y * s + x) * 4;
            let e = encode_normal(if wsum > 1.0e-4 { acc } else { [0.0, 0.0, 1.0] });
            out[o..o + 4].copy_from_slice(&e);
        }
    }
    out
}

/// Paints all styles at `size` and builds the coverage-preserving mip chain down to 1 x 1,
/// with a renormalised box-filtered chain for the normal maps.
pub fn build_atlas(size: u32) -> LeafAtlas {
    let pairs: Vec<(Vec<u8>, Vec<u8>)> = (0..STYLE_COUNT as u32)
        .map(|s| generate_style_pair(s, size))
        .collect();
    let (base, nbase): (Vec<Vec<u8>>, Vec<Vec<u8>>) = pairs.into_iter().unzip();
    let coverage: Vec<f32> = base.iter().map(|l| alpha_coverage(l)).collect();
    let levels = size.max(1).ilog2() as usize + 1;
    let mut mips = Vec::with_capacity(levels);
    let mut normal_mips = Vec::with_capacity(levels);
    let (mut layers, mut nlayers) = (base, nbase);
    for level in 0..levels {
        mips.push(layers.concat());
        normal_mips.push(nlayers.concat());
        if level + 1 < levels {
            let s = (size >> level) as usize;
            nlayers = nlayers
                .iter()
                .zip(&layers)
                .map(|(n, a)| next_mip_normal(n, a, s))
                .collect();
            layers = layers
                .iter()
                .zip(&coverage)
                .map(|(l, &c)| next_mip(l, s, c))
                .collect();
        }
    }
    LeafAtlas {
        size,
        mips,
        normal_mips,
    }
}

// ---- Bark ----

/// Number of repeats of the bark texture around a trunk and the metres per repeat along it.
pub const BARK_TILE_M: f32 = 0.9;

/// A seamlessly tiling bark albedo and tangent-space normal map with mip chains.
#[derive(Clone, Debug)]
pub struct BarkTextures {
    /// Edge of level 0, texels.
    pub size: u32,
    /// Albedo RGBA8 per mip level (near-neutral, mean luminance about 0.85).
    pub albedo_mips: Vec<Vec<u8>>,
    /// Normal RGBA8 per mip level (`n * 0.5 + 0.5`, +u right, +v down).
    pub normal_mips: Vec<Vec<u8>>,
}

impl BarkTextures {
    /// Edge of mip `level`, texels.
    pub fn level_size(&self, level: usize) -> u32 {
        (self.size >> level).max(1)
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

fn smooth01(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bark height at a periodic `(u, v)`: vertical fibrous ridges, deep vertical fissures and
/// irregular cross cracks, domain-warped. Returns `(height, darkening, lenticel)`.
fn bark_height(u: f32, v: f32) -> (f32, f32, f32) {
    let wu = u + 0.012 * (periodic_noise(u, v, 4, 4, 1) - 0.5);
    let wv = v + 0.03 * (periodic_noise(u, v, 3, 3, 2) - 0.5);
    let mut fibers = 0.0;
    for (k, (fx, fy, w)) in [(12u32, 2u32, 0.5f32), (28, 3, 0.32), (64, 5, 0.18)]
        .into_iter()
        .enumerate()
    {
        let n = periodic_noise(wu, wv, fx, fy, 10 + k as u32);
        fibers += w * (1.0 - (2.0 * n - 1.0).abs());
    }
    let vertical = 1.0 - smooth01(0.0, 0.05, (periodic_noise(wu, wv, 6, 1, 20) - 0.5).abs());
    let cross = smooth01(0.86, 0.95, periodic_noise(wu, wv, 10, 32, 21));
    let height = fibers - 0.3 * vertical - 0.22 * cross;
    let dark = (0.4 * vertical + 0.35 * cross).clamp(0.0, 1.0);
    let lent = smooth01(0.88, 0.96, periodic_noise(u, v, 10, 40, 30));
    (height, dark, lent)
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

/// Paints the tileable bark pair at `size` x `size` with full mip chains.
pub fn build_bark(size: u32) -> BarkTextures {
    let n = size as usize;
    let mut h = vec![0.0f32; n * n];
    let mut dark = vec![0.0f32; n * n];
    let mut lent = vec![0.0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let (u, v) = ((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32);
            let (hh, d, l) = bark_height(u, v);
            h[y * n + x] = hh;
            dark[y * n + x] = d;
            lent[y * n + x] = l;
        }
    }
    let (lo, hi) = h
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let span = (hi - lo).max(1.0e-6);
    // Shade first, then rescale so the mean luminance is 0.85 (species colour tints from there).
    let mut shade: Vec<f32> = (0..n * n)
        .map(|i| {
            let hn = (h[i] - lo) / span;
            (0.8 + 0.7 * (hn - 0.5)) * (1.0 - 0.5 * dark[i]) * (1.0 - 0.22 * lent[i])
        })
        .collect();
    let mean = shade.iter().sum::<f32>() / shade.len() as f32;
    for s in &mut shade {
        *s *= 0.85 / mean;
    }
    let at =
        |x: i64, y: i64| h[(y.rem_euclid(n as i64) as usize) * n + x.rem_euclid(n as i64) as usize];
    let strength = size as f32 * 0.012 / span;
    let mut albedo = vec![0u8; n * n * 4];
    let mut normal = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let i = y * n + x;
            let s = shade[i];
            // Subtle warm modulation in the ridges, cooler in the fissures.
            let warm = 0.5 - dark[i];
            let c = [s * (1.0 + 0.04 * warm), s, s * (1.0 - 0.05 * warm)];
            for k in 0..3 {
                albedo[i * 4 + k] = (c[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
            albedo[i * 4 + 3] = 255;
            let (xi, yi) = (x as i64, y as i64);
            let dx = at(xi + 1, yi) - at(xi - 1, yi);
            let dy = at(xi, yi + 1) - at(xi, yi - 1);
            normal[i * 4..i * 4 + 4].copy_from_slice(&encode_normal([
                -dx * strength,
                -dy * strength,
                1.0,
            ]));
        }
    }
    let levels = size.max(1).ilog2() as usize + 1;
    let (mut a, mut nm) = (albedo, normal);
    let (mut albedo_mips, mut normal_mips) = (Vec::new(), Vec::new());
    for level in 0..levels {
        albedo_mips.push(a.clone());
        normal_mips.push(nm.clone());
        if level + 1 < levels {
            let s = (size >> level) as usize;
            a = next_mip_plain(&a, s, false);
            nm = next_mip_plain(&nm, s, true);
        }
    }
    BarkTextures {
        size,
        albedo_mips,
        normal_mips,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thin_leaves_let_more_light_through_than_needles() {
        for s in 0..STYLE_COUNT as u32 {
            let t = style_translucency(s);
            assert!((0.0..=1.0).contains(&t) && t > 0.0, "style {s}");
            if is_needle_style(s) {
                assert!(t < 0.5, "needles {s}");
            }
        }
        assert!(style_translucency(STYLE_BRACKEN) > style_translucency(STYLE_BERRY_CANE));
        assert!(style_translucency(STYLE_SPRAY) > style_translucency(STYLE_JUNIPER));
        let wgsl = translucency_wgsl();
        assert!(wgsl.contains(&format!("array<f32, {STYLE_COUNT}>")));
        let list = wgsl.rsplit('(').next().unwrap_or("");
        assert_eq!(list.matches(", ").count(), STYLE_COUNT - 1);
    }

    #[test]
    fn needles_are_evergreen_and_leaves_follow_the_seasons() {
        for s in 0..STYLE_COUNT as u32 {
            assert_eq!(
                style_season(s) == SEASON_EVERGREEN,
                is_needle_style(s),
                "style {s}"
            );
        }
        assert_eq!(style_season(STYLE_JUNIPER), SEASON_EVERGREEN);
        assert_eq!(style_season(STYLE_BROADLEAF), SEASON_LEAF);
        assert_eq!(style_season(STYLE_BRACKEN), SEASON_FERN);
        assert_eq!(style_season(STYLE_MEADOW_PLUME), SEASON_GRASS);
        let wgsl = season_wgsl();
        assert!(wgsl.contains(&format!("array<u32, {STYLE_COUNT}>")));
        // The shader's class constants agree.
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        for (name, v) in [
            ("SEASON_EVERGREEN", SEASON_EVERGREEN),
            ("SEASON_LEAF", SEASON_LEAF),
            ("SEASON_FERN", SEASON_FERN),
            ("SEASON_GRASS", SEASON_GRASS),
        ] {
            assert!(
                terrain.contains(&format!("const {name}: u32 = {v}u;")),
                "{name}"
            );
        }
    }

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
        // The columnar conifer gets the feathery needle spray; every needle style is a conifer one.
        assert_eq!(style_of("conifer"), STYLE_SPRAY);
        assert!(is_needle_style(STYLE_SPRAY) && is_needle_style(STYLE_NEEDLES));
        assert!(!is_needle_style(STYLE_BROADLEAF) && !is_needle_style(STYLE_DROOPING));
        assert_eq!(style_of("willow"), STYLE_DROOPING);
    }

    /// Spatial standard deviation of the xy part of the normals of solid (or all) texels, and
    /// the largest deviation of a normal's length from 1.
    fn normal_stats(rgba_n: &[u8], alpha: Option<&[u8]>) -> (f32, f32) {
        let (mut sum, mut sum2, mut cnt, mut worst) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (i, p) in rgba_n.chunks_exact(4).enumerate() {
            if alpha.is_some_and(|a| a[i * 4 + 3] < 200) {
                continue;
            }
            let n = decode_normal(p);
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            worst = worst.max((len - 1.0).abs());
            sum += n[0] + n[1];
            sum2 += n[0] * n[0] + n[1] * n[1];
            cnt += 2.0;
        }
        let mean = sum / cnt;
        (((sum2 / cnt) - mean * mean).max(0.0).sqrt(), worst)
    }

    #[test]
    fn foliage_normal_maps_are_unit_and_not_flat() {
        for style in 0..STYLE_COUNT as u32 {
            let (a, n) = generate_style_pair(style, GAME_TEX_SIZE);
            let (sd, worst) = normal_stats(&n, Some(&a));
            assert!(sd > 0.08, "style {style}: normal std {sd}");
            assert!(worst < 0.03, "style {style}: non unit normal {worst}");
            // Every leaf frond has dozens of leaves, so many distinct tilts.
            assert!(n.chunks_exact(4).all(|p| p[2] >= 128));
        }
        let atlas = build_atlas(GAME_TEX_SIZE);
        assert_eq!(atlas.normal_mips.len(), atlas.mips.len());
        for level in 1..5 {
            let (sd, worst) = normal_stats(atlas.normal_layer(level, 0), None);
            assert!(worst < 0.03 && sd > 0.0, "level {level}: {sd} {worst}");
        }
    }

    #[test]
    fn fronds_hold_dozens_of_leaves() {
        for style in STYLE_BROADLEAF..=STYLE_DROOPING {
            let mut c = Canvas::new(GAME_TEX_SIZE, style);
            let hs = |i: u32, j: u32| hash01(style * 1000 + i, j);
            let n = frond_spec(style).paint(&mut c, &hs);
            assert!((25..=45).contains(&n), "style {style}: {n} leaves");
        }
    }

    /// Solid texels of a layer split into (leaf, wood, accent) by the shader's colour rules.
    fn texel_classes(rgba: &[u8]) -> (usize, usize, usize) {
        let (mut leaf, mut wood, mut accent) = (0, 0, 0);
        for p in rgba.chunks_exact(4).filter(|p| p[3] >= 200) {
            let (r, b) = (f32::from(p[0]) / 255.0, f32::from(p[2]) / 255.0);
            if r - b > WOOD_RB_MIN {
                wood += 1;
            } else if b - r > ACCENT_BR_MIN {
                accent += 1;
            } else {
                leaf += 1;
            }
        }
        (leaf, wood, accent)
    }

    #[test]
    fn understory_layers_keep_leaf_wood_and_accent_texels_apart() {
        for style in 0..STYLE_COUNT as u32 {
            let (leaf, wood, accent) = texel_classes(&generate_style(style, GAME_TEX_SIZE));
            let fruit_or_flowers = style == STYLE_BERRY_FRUIT || style == STYLE_MEADOW_PLUME;
            assert_eq!(
                accent > 300,
                fruit_or_flowers,
                "style {style}: {accent} accent"
            );
            if !fruit_or_flowers {
                assert_eq!(accent, 0, "style {style}: stray accent texels");
            }
            assert!(leaf > 1500, "style {style}: {leaf} leaf texels");
            // Every understory card except the grass tuft has a woody stem or stipe.
            if style != STYLE_MEADOW_PLUME {
                assert!(wood > 100, "style {style}: {wood} wood texels");
            }
        }
        // Berries dominate the fruit card; florets are a small accent on the meadow card.
        let (leaf, _, accent) = texel_classes(&generate_style(STYLE_BERRY_FRUIT, GAME_TEX_SIZE));
        assert!(
            accent * 2 > leaf,
            "fruit card: {accent} berries, {leaf} leaf"
        );
    }

    #[test]
    fn the_new_layers_are_distinct_and_deterministic() {
        let layers: Vec<Vec<u8>> = (STYLE_BRACKEN..STYLE_COUNT as u32)
            .map(|s| generate_style(s, GAME_TEX_SIZE))
            .collect();
        for (i, a) in layers.iter().enumerate() {
            assert_eq!(a, &generate_style(STYLE_BRACKEN + i as u32, GAME_TEX_SIZE));
            for b in &layers[i + 1..] {
                let differ = a.chunks_exact(4).zip(b.chunks_exact(4));
                let differ = differ
                    .filter(|(p, q)| (p[3] >= 128) != (q[3] >= 128))
                    .count();
                assert!(
                    differ > 4000,
                    "layers {i} and a later one share a silhouette"
                );
            }
        }
    }

    #[test]
    fn the_silhouettes_stay_inside_the_card() {
        // A one-texel border ring of an understory card is almost empty: nothing is clipped by
        // the card edge except the stems entering at the bottom.
        for style in STYLE_BRACKEN..STYLE_COUNT as u32 {
            let size = GAME_TEX_SIZE as usize;
            let layer = generate_style(style, GAME_TEX_SIZE);
            let solid = |x: usize, y: usize| layer[(y * size + x) * 4 + 3] >= 128;
            let edge = (0..size)
                .map(|k| {
                    usize::from(solid(k, 0))
                        + usize::from(solid(0, k))
                        + usize::from(solid(size - 1, k))
                })
                .sum::<usize>();
            assert!(
                edge <= 12,
                "style {style}: {edge} solid texels on the card edge"
            );
        }
    }

    /// Writes every layer (albedo over a checkerboard, a tinted preview as the shaders colour it,
    /// and the normal map) side by side into `/tmp/cw_shots/r6_s1_atlas_sheet.png`.
    #[test]
    #[ignore = "writes a PNG for visual inspection"]
    fn export_atlas_contact_sheet() {
        let size = HERO_TEX_SIZE as usize;
        let atlas = build_atlas(HERO_TEX_SIZE);
        let (w, h) = (size * STYLE_COUNT, size * 3);
        let mut img = vec![0u8; w * h * 4];
        let leaf_tint = [0.30f32, 0.42, 0.16];
        let bark = [0.30f32, 0.21, 0.13];
        let berry = [0.16f32, 0.18, 0.42];
        for style in 0..STYLE_COUNT {
            let (alb, nrm) = (atlas.layer(0, style), atlas.normal_layer(0, style));
            for y in 0..size {
                for x in 0..size {
                    let i = (y * size + x) * 4;
                    let a = f32::from(alb[i + 3]) / 255.0;
                    let check = if (x / 32 + y / 32) % 2 == 0 {
                        0.82
                    } else {
                        0.62
                    };
                    let t = [0, 1, 2].map(|k| f32::from(alb[i + k]) / 255.0);
                    let woody = ((t[0] - t[2] - WOOD_RB_MIN) * 8.0).clamp(0.0, 1.0);
                    let fruity = ((t[2] - t[0] - ACCENT_BR_MIN) * 8.0).clamp(0.0, 1.0);
                    let lum = t[2];
                    let shaded = [0, 1, 2].map(|k| {
                        let leafc = leaf_tint[k] * t[k] * 1.15;
                        let c = leafc + (bark[k] * t[0] * 3.0 - leafc) * woody;
                        c + (berry[k] * lum * 1.6 - c) * fruity
                    });
                    let solid = if a >= 0.5 { 1.0 } else { 0.0 };
                    for (row, rgb) in [
                        [0, 1, 2].map(|k| t[k] * a + check * (1.0 - a)),
                        [0, 1, 2]
                            .map(|k| shaded[k].powf(1.0 / 2.2) * solid + check * (1.0 - solid)),
                        [0, 1, 2].map(|k| f32::from(nrm[i + k]) / 255.0),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let o = ((row * size + y) * w + style * size + x) * 4;
                        for k in 0..3 {
                            img[o + k] = (rgb[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        }
                        img[o + 3] = 255;
                    }
                }
            }
        }
        let dir = std::path::Path::new("/tmp/cw_shots");
        std::fs::create_dir_all(dir).expect("dir");
        let file = std::fs::File::create(dir.join("r6_s1_atlas_sheet.png")).expect("file");
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("header");
        writer.write_image_data(&img).expect("png");
    }

    #[test]
    fn bark_is_a_tileable_unit_normal_pair() {
        for size in [GAME_TEX_SIZE, HERO_TEX_SIZE] {
            let b = build_bark(size);
            let n = size as usize;
            let a = &b.albedo_mips[0];
            let lum = |x: usize, y: usize| f32::from(a[(y * n + x) * 4 + 1]);
            let mean = (0..n * n).map(|i| f32::from(a[i * 4 + 1])).sum::<f32>() / (n * n) as f32;
            assert!((mean / 255.0 - 0.85).abs() < 0.04, "mean {mean}");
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
            assert!(seam_u <= in_u * 2.0 + n as f32, "u seam {seam_u} vs {in_u}");
            assert!(seam_v <= in_v * 2.0 + n as f32, "v seam {seam_v} vs {in_v}");
            let (sd, worst) = normal_stats(&b.normal_mips[0], None);
            assert!(sd > 0.05, "bark normal std {sd}");
            assert!(worst < 0.03, "bark normal length {worst}");
            assert_eq!(b.normal_mips.len(), b.albedo_mips.len());
            let (sd1, worst1) = normal_stats(&b.normal_mips[2], None);
            assert!(sd1 > 0.0 && worst1 < 0.03);
        }
    }
}
