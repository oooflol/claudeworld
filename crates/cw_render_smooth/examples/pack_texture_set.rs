//! Packs one Poly Haven texture set (diff, nor_gl, rough, ao, disp; 8- or 16-bit PNGs) into the two
//! RGBA8 PNGs the smooth renderer loads (see `scan_tex.rs`):
//!
//! * `albedo_height.png`: RGB = diffuse (sRGB-encoded as authored), A = displacement remapped to the
//!   full 0..255 range by its own min / max;
//! * `normal_rough_ao.png`: RG = OpenGL normal XY (+Y up), B = roughness, A = ambient occlusion;
//!
//! and their block-compressed copies with the full mip chain, used where the device samples BC
//! (`cw_render_smooth::scan_tex::encode_bc_set`): `albedo_height.bc3` (BC3 sRGB: BC1 colour + BC4
//! height), `normal_xy.bc5` and `rough_ao.bc5`. The normal sign test runs on the packed PNG data
//! and again on the decoded BC5 normal against the decoded BC3 height.
//!
//! Usage: `cargo run --release -p cw_render_smooth --example pack_texture_set -- <src_dir> <id> <dst_dir>`
//! where `<src_dir>` holds `<id>_{diff,nor_gl,rough,ao,disp}_1k.png` (`scripts/fetch_cc0_textures.sh`).

use anyhow::{Context, Result, bail};
use cw_render_smooth::scan_tex::{BC_FILES, decode_bc_level0, encode_bc_set};
use std::path::Path;

/// A decoded image: `channels` interleaved samples per pixel, each normalised to 0..1.
struct Image {
    w: usize,
    h: usize,
    channels: usize,
    data: Vec<f32>,
}

/// Decodes an 8- or 16-bit grey / grey+alpha / RGB / RGBA PNG to f32.
fn decode(path: &Path) -> Result<Image> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size().context("png too large")?];
    let info = reader.next_frame(&mut buf)?;
    let channels = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => bail!("{}: indexed PNG not supported", path.display()),
    };
    let bytes = &buf[..info.buffer_size()];
    let data: Vec<f32> = match info.bit_depth {
        png::BitDepth::Eight => bytes.iter().map(|&b| f32::from(b) / 255.0).collect(),
        png::BitDepth::Sixteen => bytes
            .chunks_exact(2)
            .map(|c| f32::from(u16::from_be_bytes([c[0], c[1]])) / 65535.0)
            .collect(),
        d => bail!("{}: unsupported bit depth {d:?}", path.display()),
    };
    Ok(Image {
        w: info.width as usize,
        h: info.height as usize,
        channels,
        data,
    })
}

fn quantize(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The two packed images of a set, RGBA8, `size` x `size`.
struct Packed {
    size: usize,
    albedo_height: Vec<u8>,
    normal_rough_ao: Vec<u8>,
}

/// Packs the maps of set `id` found in `src`.
fn pack(src: &Path, id: &str) -> Result<Packed> {
    let load = |map: &str| decode(&src.join(format!("{id}_{map}_1k.png")));
    let (diff, nor, rough, ao, disp) = (
        load("diff")?,
        load("nor_gl")?,
        load("rough")?,
        load("ao")?,
        load("disp")?,
    );
    let size = diff.w;
    for (name, img) in [
        ("nor_gl", &nor),
        ("rough", &rough),
        ("ao", &ao),
        ("disp", &disp),
        ("diff", &diff),
    ] {
        if img.w != size || img.h != size {
            bail!("{id}/{name}: {}x{}, expected {size}x{size}", img.w, img.h);
        }
    }
    if diff.channels < 3 || nor.channels < 3 {
        bail!("{id}: diff and nor_gl need at least 3 channels");
    }
    let (lo, hi) = disp
        .data
        .chunks_exact(disp.channels)
        .map(|p| p[0])
        .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let range = (hi - lo).max(1.0e-6);
    let n = size * size;
    let mut albedo_height = Vec::with_capacity(n * 4);
    let mut normal_rough_ao = Vec::with_capacity(n * 4);
    for i in 0..n {
        let d = &diff.data[i * diff.channels..];
        albedo_height.extend([quantize(d[0]), quantize(d[1]), quantize(d[2])]);
        albedo_height.push(quantize((disp.data[i * disp.channels] - lo) / range));
        let nr = &nor.data[i * nor.channels..];
        normal_rough_ao.extend([quantize(nr[0]), quantize(nr[1])]);
        normal_rough_ao.push(quantize(rough.data[i * rough.channels]));
        normal_rough_ao.push(quantize(ao.data[i * ao.channels]));
    }
    Ok(Packed {
        size,
        albedo_height,
        normal_rough_ao,
    })
}

/// Correlation of the packed normal XY with the negative height gradient along u (columns) and v
/// (OpenGL: up the image, i.e. decreasing row), over the periodic tile. Both must be positive for a
/// correct +Y-up normal map: a surface sloping up to the right has a normal leaning left.
fn normal_sign_correlation(p: &Packed) -> (f32, f32) {
    let n = p.size;
    let h = |x: usize, y: usize| f32::from(p.albedo_height[(y % n * n + x % n) * 4 + 3]) / 255.0;
    let nrm = |x: usize, y: usize, c: usize| {
        f32::from(p.normal_rough_ao[(y * n + x) * 4 + c]) / 255.0 * 2.0 - 1.0
    };
    let (mut sxx, mut sxy, mut syy) = ([0f64; 2], [0f64; 2], [0f64; 2]);
    for y in 0..n {
        for x in 0..n {
            let du = (h(x + 1, y) - h(x + n - 1, y)) * 0.5;
            // Row index grows downwards, v grows upwards.
            let dv = (h(x, y + n - 1) - h(x, y + 1)) * 0.5;
            for (c, g) in [(0usize, -du), (1usize, -dv)] {
                let v = f64::from(nrm(x, y, c));
                let g = f64::from(g);
                sxx[c] += v * v;
                sxy[c] += v * g;
                syy[c] += g * g;
            }
        }
    }
    let corr = |c: usize| (sxy[c] / (sxx[c] * syy[c]).sqrt().max(1.0e-12)) as f32;
    (corr(0), corr(1))
}

fn write_png(path: &Path, size: usize, rgba: &[u8]) -> Result<()> {
    let file = std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), size as u32, size as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    enc.write_header()?.write_image_data(rgba)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, src, id, dst] = args.as_slice() else {
        bail!("usage: pack_texture_set <src_dir> <id> <dst_dir>");
    };
    let packed = pack(Path::new(src), id)?;
    let (cx, cy) = normal_sign_correlation(&packed);
    println!("{id}: normal sign correlation x {cx:+.3}, y {cy:+.3}");
    if cx <= 0.0 || cy <= 0.0 {
        bail!("{id}: packed normal map disagrees with the height map (x {cx}, y {cy})");
    }
    std::fs::create_dir_all(dst)?;
    write_png(
        &Path::new(dst).join("albedo_height.png"),
        packed.size,
        &packed.albedo_height,
    )?;
    write_png(
        &Path::new(dst).join("normal_rough_ao.png"),
        packed.size,
        &packed.normal_rough_ao,
    )?;
    let bc = encode_bc_set(&packed.albedo_height, &packed.normal_rough_ao)?;
    let decoded = Packed {
        size: packed.size,
        albedo_height: decode_bc_level0(&bc.files[0], 0)?,
        normal_rough_ao: decode_bc_level0(&bc.files[1], 1)?,
    };
    let (bx, by) = normal_sign_correlation(&decoded);
    println!("{id}: decoded BC5 normal sign correlation x {bx:+.3}, y {by:+.3}");
    if bx <= 0.0 || by <= 0.0 {
        bail!("{id}: decoded BC5 normal map disagrees with the height map (x {bx}, y {by})");
    }
    for (name, bytes) in BC_FILES.iter().zip(&bc.files) {
        std::fs::write(Path::new(dst).join(name), bytes)
            .with_context(|| format!("write {dst}/{name}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic set: a smooth periodic bump field with analytic OpenGL normals.
    fn synthetic(flip_y: bool) -> Packed {
        let n = 64;
        let height = |x: f32, y: f32| {
            (x * std::f32::consts::TAU / n as f32).sin() * 0.6
                + (y * std::f32::consts::TAU / n as f32 * 2.0).cos() * 0.4
        };
        let mut ah = vec![0u8; n * n * 4];
        let mut nra = vec![0u8; n * n * 4];
        for y in 0..n {
            for x in 0..n {
                let (fx, fy) = (x as f32, y as f32);
                let k = std::f32::consts::TAU / n as f32;
                let dhdu = k * (fx * k).cos() * 0.6;
                // dh/drow; v points up the image, so dh/dv = -dh/drow.
                let dhdrow = -2.0 * k * (fy * k * 2.0).sin() * 0.4;
                let dhdv = -dhdrow;
                let (nx, mut ny) = (-dhdu, -dhdv);
                if flip_y {
                    ny = -ny;
                }
                let i = (y * n + x) * 4;
                ah[i + 3] = quantize(height(fx, fy) * 0.5 + 0.5);
                nra[i] = quantize(nx * 2.0 + 0.5);
                nra[i + 1] = quantize(ny * 2.0 + 0.5);
            }
        }
        Packed {
            size: n,
            albedo_height: ah,
            normal_rough_ao: nra,
        }
    }

    #[test]
    fn opengl_normals_correlate_with_the_negative_height_gradient() {
        let (cx, cy) = normal_sign_correlation(&synthetic(false));
        assert!(cx > 0.9 && cy > 0.9, "{cx} {cy}");
        let (_, cy) = normal_sign_correlation(&synthetic(true));
        assert!(cy < -0.9, "a Y-down (DirectX) map must be detected: {cy}");
    }

    /// The sign test on the real downloaded sets (skipped when `scripts/fetch_cc0_textures.sh` has not run).
    #[test]
    fn packed_cc0_sets_have_gl_normals() {
        for id in [
            "cliff_side",
            "rock_face_03",
            "dry_river_pebbles",
            "forest_ground_05",
        ] {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/cc0_src")
                .join(id);
            if !dir.join(format!("{id}_disp_1k.png")).exists() {
                eprintln!("skipping {id}: sources not fetched");
                continue;
            }
            let packed = pack(&dir, id).expect("pack");
            let (cx, cy) = normal_sign_correlation(&packed);
            assert!(cx > 0.0 && cy > 0.0, "{id}: x {cx} y {cy}");
            // The same on the decoded block-compressed copies.
            let bc = encode_bc_set(&packed.albedo_height, &packed.normal_rough_ao).expect("bc");
            let decoded = Packed {
                size: packed.size,
                albedo_height: decode_bc_level0(&bc.files[0], 0).expect("bc3"),
                normal_rough_ao: decode_bc_level0(&bc.files[1], 1).expect("bc5"),
            };
            let (bx, by) = normal_sign_correlation(&decoded);
            assert!(bx > 0.0 && by > 0.0, "{id} BC: x {bx} y {by}");
        }
    }
}
