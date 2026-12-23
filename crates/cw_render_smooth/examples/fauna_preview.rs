//! Renders the bundled species' procedural quadruped meshes on the CPU into a contact sheet
//! (rows: species; columns: side view standing, three-quarter standing, walking, running,
//! grazing, front view), for checking shapes without starting the app.
//!
//! `cargo run -p cw_render_smooth --example fauna_preview -- /tmp/cw_shots/fauna_preview.png`

use anyhow::{Context, Result};
use cw_core::glam::{Affine3A, Mat3, Vec3};
use cw_render_smooth::fauna::mesh::{Detail, FaunaMesh, build_mesh};
use cw_render_smooth::fauna::{BONES, PoseInput, Rig, pose, stride_m};

const W: usize = 420;
const H: usize = 330;

struct Canvas {
    rgb: Vec<[f32; 3]>,
    depth: Vec<f32>,
}

fn skin_vertex(m: &FaunaMesh, bones: &[Affine3A; BONES], i: usize) -> (Vec3, Vec3) {
    let v = &m.vertices[i];
    let s = v.skin;
    let (b0, b1, w) = (
        (s & 255) as usize,
        ((s >> 8) & 255) as usize,
        ((s >> 16) & 255) as f32 / 255.0,
    );
    let p = Vec3::from(v.pos);
    let n = Vec3::from(v.normal);
    let q = bones[b0].transform_point3(p) * (1.0 - w) + bones[b1].transform_point3(p) * w;
    let nn = (bones[b0].transform_vector3(n) * (1.0 - w) + bones[b1].transform_vector3(n) * w)
        .normalize_or(Vec3::Y);
    (q, nn)
}

/// Draws the mesh seen along `view` (orthographic), centred on `centre`, `extent_m` wide.
fn draw(
    c: &mut Canvas,
    m: &FaunaMesh,
    bones: &[Affine3A; BONES],
    view: Mat3,
    centre: Vec3,
    extent_m: f32,
) {
    let sun = Vec3::new(0.4, 0.8, 0.45).normalize();
    let px = |p: Vec3| {
        let q = view.transpose() * (p - centre);
        let k = W as f32 / extent_m;
        Vec3::new(W as f32 * 0.5 + q.x * k, H as f32 * 0.6 - q.y * k, q.z)
    };
    let verts: Vec<(Vec3, Vec3, [f32; 4])> = (0..m.vertices.len())
        .map(|i| {
            let (p, n) = skin_vertex(m, bones, i);
            (px(p), n, m.vertices[i].color)
        })
        .collect();
    // Ground line at y = 0.
    for x in 0..W {
        let g = px(Vec3::new(0.0, 0.0, 0.0)
            + view.x_axis * ((x as f32 - W as f32 * 0.5) * extent_m / W as f32));
        let y = g.y.round() as i64;
        if (0..H as i64).contains(&y) {
            c.rgb[y as usize * W + x] = [0.25, 0.3, 0.2];
        }
    }
    for t in m.indices.chunks_exact(3) {
        let (a, b, d) = (
            verts[t[0] as usize],
            verts[t[1] as usize],
            verts[t[2] as usize],
        );
        let area = (b.0.x - a.0.x) * (d.0.y - a.0.y) - (b.0.y - a.0.y) * (d.0.x - a.0.x);
        if area.abs() < 1.0e-9 {
            continue;
        }
        let (lo_x, hi_x) = (a.0.x.min(b.0.x).min(d.0.x), a.0.x.max(b.0.x).max(d.0.x));
        let (lo_y, hi_y) = (a.0.y.min(b.0.y).min(d.0.y), a.0.y.max(b.0.y).max(d.0.y));
        for y in (lo_y.floor().max(0.0) as usize)..=(hi_y.ceil().min(H as f32 - 1.0) as usize) {
            for x in (lo_x.floor().max(0.0) as usize)..=(hi_x.ceil().min(W as f32 - 1.0) as usize) {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((b.0.x - fx) * (d.0.y - fy) - (b.0.y - fy) * (d.0.x - fx)) / area;
                let w1 = ((d.0.x - fx) * (a.0.y - fy) - (d.0.y - fy) * (a.0.x - fx)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let z = a.0.z * w0 + b.0.z * w1 + d.0.z * w2;
                let i = y * W + x;
                if z <= c.depth[i] {
                    continue;
                }
                c.depth[i] = z;
                let n = (a.1 * w0 + b.1 * w1 + d.1 * w2).normalize_or(Vec3::Y);
                let col: Vec<f32> = (0..4)
                    .map(|k| a.2[k] * w0 + b.2[k] * w1 + d.2[k] * w2)
                    .collect();
                // Back faces (an inside-out part) show magenta.
                let facing = n.dot(view.z_axis);
                let light = 0.25 + 0.75 * n.dot(sun).max(0.0);
                let ambient = 0.35 * (0.6 + 0.4 * n.y);
                let k = (light + ambient) * col[3];
                c.rgb[i] = if facing < -0.2 {
                    [1.0, 0.0, 1.0]
                } else {
                    [col[0] * k, col[1] * k, col[2] * k]
                };
            }
        }
    }
}

fn main() -> Result<()> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/cw_shots/fauna_preview.png".to_owned());
    let registry = cw_data::AnimalRegistry::load_bundled().context("animals.ron")?;
    let species = registry.species();
    let cols = 6;
    let (sheet_w, sheet_h) = (W * cols, H * species.len());
    let mut sheet = vec![[0.0f32; 3]; sheet_w * sheet_h];
    for (row, spec) in species.iter().enumerate() {
        let rig = Rig::new(&spec.anatomy);
        let mesh = build_mesh(&rig, rig.antler_len_m > 0.0, Detail::Near);
        let extent =
            1.45 * (rig.length_m + rig.head_len_m + rig.tail_len_m).max(rig.shoulder_m * 1.6);
        let centre = Vec3::new(0.0, 0.5 * rig.shoulder_m, 0.0);
        let still = PoseInput {
            speed_m_s: 0.0,
            cycle: 0.0,
            time_s: 0.0,
            head_down: 0.0,
            slope: [0.0, 0.0],
            scale: 1.0,
            seed_rad: 0.0,
        };
        let walk_v = 0.5 * (9.81 * rig.leg_ref_m).sqrt();
        let side = Mat3::from_cols(Vec3::NEG_Z, Vec3::Y, Vec3::X);
        let three_q = Mat3::from_rotation_y(-0.75) * side;
        let three_q = Mat3::from_cols(
            three_q.x_axis,
            (three_q.y_axis * 0.95 - three_q.z_axis * 0.3).normalize(),
            (three_q.z_axis * 0.95 + three_q.y_axis * 0.3).normalize(),
        );
        let front = Mat3::from_cols(Vec3::NEG_X, Vec3::Y, Vec3::Z);
        let views: [(Mat3, PoseInput); 6] = [
            (side, still),
            (three_q, still),
            (
                side,
                PoseInput {
                    speed_m_s: walk_v,
                    cycle: 0.3,
                    ..still
                },
            ),
            (
                side,
                PoseInput {
                    speed_m_s: spec.run_speed_m_s,
                    cycle: 0.3,
                    ..still
                },
            ),
            (
                three_q,
                PoseInput {
                    head_down: 1.0,
                    ..still
                },
            ),
            (front, still),
        ];
        let _ = stride_m(&rig, 1.0, walk_v);
        for (col, (view, p)) in views.iter().enumerate() {
            let mut c = Canvas {
                rgb: vec![[0.55, 0.62, 0.7]; W * H],
                depth: vec![f32::NEG_INFINITY; W * H],
            };
            let bones = pose(&rig, p);
            draw(&mut c, &mesh, &bones, *view, centre, extent);
            for y in 0..H {
                for x in 0..W {
                    sheet[(row * H + y) * sheet_w + col * W + x] = c.rgb[y * W + x];
                }
            }
        }
    }
    let bytes: Vec<u8> = sheet
        .iter()
        .flat_map(|p| p.map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8))
        .collect();
    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::fs::File::create(&out).with_context(|| out.clone())?;
    let mut enc = png::Encoder::new(
        std::io::BufWriter::new(file),
        sheet_w as u32,
        sheet_h as u32,
    );
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&bytes)?;
    println!("wrote {out}");
    Ok(())
}
