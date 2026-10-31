//! Renders the dynamic box pass on the real GPU and checks the G-buffer: a box at a known position
//! covers the expected pixels at the expected depth with the expected normal, is hidden by
//! terrain in front of it, and boxes are ordered by depth. Skipped (with a message) when no GPU
//! adapter is available.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, Quat, Vec3, Vec4};
use cw_data::MaterialRegistry;
use cw_render::{CameraView, DynamicBox, GBufferReadback, RenderSettings, Renderer};
use cw_voxel::Voxel;

const SIZE: (u32, u32) = (192, 108);
const DYN_FLAG: u32 = 0x1000;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .ok()?;
    let supported = adapter.limits();
    let required_limits = wgpu::Limits {
        max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
        max_buffer_size: supported.max_buffer_size,
        ..wgpu::Limits::default()
    };
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("test device"),
        required_limits,
        ..Default::default()
    }))
    .ok()
}

struct Harness {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    view: wgpu::TextureView,
    settings: RenderSettings,
    material: cw_core::ids::MaterialId,
}

impl Harness {
    fn new() -> Option<Self> {
        Self::with_roof(false)
    }

    /// With `roof`, a 24 m x 16 m granite slab floats 88 m above the ground of the scene.
    fn with_roof(roof: bool) -> Option<Self> {
        let (device, queue) = device()?;
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let mut world = cw_worldgen::generate(&registry, 7, (64.0, 64.0)).expect("scene");
        if roof {
            let granite = registry.id_of("granite").expect("granite");
            world.fill_box(
                VoxelPos::new(200, 880, 140),
                VoxelPos::new(440, 890, 300),
                Voxel::from_material(granite),
            );
        }
        let renderer = Renderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            &mut world,
            &registry,
            SIZE,
        )
        .expect("renderer");
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d {
                width: SIZE.0,
                height: SIZE.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        // No TAA: no sub-pixel jitter, so pixel (x, y) looks along the plain NDC ray.
        let settings = RenderSettings {
            taa: false,
            ..RenderSettings::default()
        };
        Some(Self {
            device,
            queue,
            renderer,
            view,
            settings,
            material: registry.id_of("granite").expect("granite"),
        })
    }

    fn render(&mut self, camera: &CameraView, boxes: &[DynamicBox]) -> GBufferReadback {
        self.renderer
            .set_dynamic_boxes(&self.device, boxes, 1.0 / 60.0);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.render(
            &self.queue,
            &mut encoder,
            &self.view,
            camera,
            &self.settings,
        );
        self.queue.submit(Some(encoder.finish()));
        self.renderer.read_gbuffer(&self.device, &self.queue)
    }

    /// Unit ray of pixel `(x, y)` for `camera`.
    fn ray(&self, camera: &CameraView, x: u32, y: u32) -> Vec3 {
        let u = self.renderer.frame_uniform(camera, &self.settings);
        let inv = cw_core::glam::Mat4::from_cols_array_2d(&u.inv_view_proj);
        let ndc_x = (x as f32 + 0.5) / SIZE.0 as f32 * 2.0 - 1.0;
        let ndc_y = 1.0 - (y as f32 + 0.5) / SIZE.1 as f32 * 2.0;
        let p = inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        (p.truncate() / p.w).normalize()
    }
}

fn is_dyn(g: &GBufferReadback, i: usize) -> bool {
    g.depth_m[i] >= 0.0 && (g.voxel[i][3] as u32 & DYN_FLAG) != 0
}

/// Decodes the octahedral normal stored by the box pass.
fn decode_normal(packed: i32) -> Vec3 {
    let p = packed as u32;
    let snorm = |bits: u32| (f32::from(bits as u16 as i16) / 32767.0).clamp(-1.0, 1.0);
    let (ex, ey) = (snorm(p & 0xFFFF), snorm(p >> 16));
    let mut n = Vec3::new(ex, ey, 1.0 - ex.abs() - ey.abs());
    if n.z < 0.0 {
        let s = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
        n = Vec3::new((1.0 - n.y.abs()) * s(n.x), (1.0 - n.x.abs()) * s(n.y), n.z);
    }
    n.normalize()
}

/// Camera high above the terrain looking horizontally along +z: boxes in front of it are in
/// the sky, so nothing else is in the way.
fn sky_camera() -> CameraView {
    CameraView {
        position_m: DVec3::new(32.0, 90.0, 10.0),
        forward: Vec3::Z,
    }
}

#[test]
fn box_appears_at_expected_pixels_and_depth() {
    let Some(mut h) = Harness::new() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let camera = sky_camera();
    let b = DynamicBox::new(
        DVec3::new(32.0, 90.0, 20.0),
        Vec3::splat(0.5),
        Quat::IDENTITY,
        h.material,
        5,
    );
    let g = h.render(&camera, &[b]);
    assert_eq!(h.renderer.dynamic_box_count(), 1);

    // Expected screen rectangle of the front face (z = 19.5 m), projected on the CPU.
    let tan_y = (h.settings.fov_y_deg.to_radians() * 0.5).tan();
    let aspect = SIZE.0 as f32 / SIZE.1 as f32;
    let proj = |x: f32, y: f32| {
        let z = 9.5f32; // distance along +z from the camera to the front face
        let (nx, ny) = (x / (z * tan_y * aspect), y / (z * tan_y));
        (
            (nx * 0.5 + 0.5) * SIZE.0 as f32,
            (0.5 - ny * 0.5) * SIZE.1 as f32,
        )
    };
    let (x0, y0) = proj(-0.5, 0.5);
    let (x1, y1) = proj(0.5, -0.5);
    let mut covered = 0;
    for y in 0..SIZE.1 {
        for x in 0..SIZE.0 {
            let i = (y * SIZE.0 + x) as usize;
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let inside = cx > x0 + 0.5 && cx < x1 - 0.5 && cy > y0 + 0.5 && cy < y1 - 0.5;
            let outside = cx < x0 - 1.5 || cx > x1 + 1.5 || cy < y0 - 1.5 || cy > y1 + 1.5;
            if inside {
                assert!(
                    is_dyn(&g, i),
                    "pixel ({x},{y}) inside the box rect is not a box"
                );
            }
            if outside {
                assert!(
                    !is_dyn(&g, i),
                    "pixel ({x},{y}) outside the box rect is a box"
                );
            }
            if is_dyn(&g, i) {
                covered += 1;
                let dir = h.ray(&camera, x, y);
                let expect = 9.5 / dir.z;
                assert!(
                    (g.depth_m[i] - expect).abs() < 0.01,
                    "pixel ({x},{y}): depth {} expected {expect}",
                    g.depth_m[i]
                );
                let n = decode_normal(g.voxel[i][0]);
                assert!((n - Vec3::NEG_Z).length() < 0.01, "normal {n:?}");
                assert_eq!(g.voxel[i][3] as u32 & 0xFFF, u32::from(h.material.0));
            }
        }
    }
    let expected_area = (x1 - x0) * (y1 - y0);
    assert!(
        (covered as f32 - expected_area).abs() < expected_area * 0.4 + 6.0,
        "covered {covered}, expected about {expected_area}"
    );

    // Without boxes the same pixels are sky again.
    let g = h.render(&camera, &[]);
    assert_eq!(h.renderer.dynamic_box_count(), 0);
    assert!((0..g.depth_m.len()).all(|i| !is_dyn(&g, i)));
}

#[test]
fn rotated_box_has_the_edge_nearest() {
    let Some(mut h) = Harness::new() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let camera = sky_camera();
    let b = DynamicBox::new(
        DVec3::new(32.0, 90.0, 20.0),
        Vec3::splat(0.5),
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_4),
        h.material,
        1,
    );
    let g = h.render(&camera, &[b]);
    let (cx, cy) = (SIZE.0 / 2, SIZE.1 / 2);
    let i = (cy * SIZE.0 + cx) as usize;
    assert!(is_dyn(&g, i));
    // The vertical edge faces the camera: distance 10 m minus half the diagonal.
    let expect = 10.0 - 0.5 * std::f32::consts::SQRT_2;
    // (The pixel centre is half a pixel, about 6 cm at this range, off the edge.)
    assert!((g.depth_m[i] - expect).abs() < 0.08, "{}", g.depth_m[i]);
    // Looking along +z, screen right is world -x: the face left of the edge leans towards +x.
    let left = decode_normal(g.voxel[(cy * SIZE.0 + cx - 3) as usize][0]);
    let right = decode_normal(g.voxel[(cy * SIZE.0 + cx + 3) as usize][0]);
    let s = std::f32::consts::FRAC_1_SQRT_2;
    assert!((left - Vec3::new(s, 0.0, -s)).length() < 0.02, "{left:?}");
    assert!(
        (right - Vec3::new(-s, 0.0, -s)).length() < 0.02,
        "{right:?}"
    );
}

#[test]
fn nearer_box_wins_regardless_of_order() {
    let Some(mut h) = Harness::new() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let camera = sky_camera();
    let near = DynamicBox::new(
        DVec3::new(32.0, 90.0, 17.0),
        Vec3::splat(0.5),
        Quat::IDENTITY,
        h.material,
        1,
    );
    let far = DynamicBox::new(
        DVec3::new(32.0, 90.0, 24.0),
        Vec3::splat(1.5),
        Quat::IDENTITY,
        h.material,
        2,
    );
    let (cx, cy) = (SIZE.0 / 2, SIZE.1 / 2);
    let i = (cy * SIZE.0 + cx) as usize;
    for boxes in [[near, far], [far, near]] {
        let g = h.render(&camera, &boxes);
        assert!((g.depth_m[i] - 6.5).abs() < 0.02, "{}", g.depth_m[i]);
    }
}

#[test]
fn terrain_in_front_hides_the_box() {
    let Some(mut h) = Harness::new() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    // Look straight down at the ground from above.
    let camera = CameraView {
        position_m: DVec3::new(32.0, 90.0, 32.0),
        forward: Vec3::NEG_Y,
    };
    let bare = h.render(&camera, &[]);
    let (cx, cy) = (SIZE.0 / 2, SIZE.1 / 2);
    let i = (cy * SIZE.0 + cx) as usize;
    let ground = bare.depth_m[i];
    assert!(ground > 5.0 && ground < 85.0, "ground at {ground}");
    let at = |depth: f32| DVec3::new(32.0, f64::from(90.0 - depth), 32.0);
    let sunk = DynamicBox::new(
        at(ground + 3.0),
        Vec3::splat(0.5),
        Quat::IDENTITY,
        h.material,
        1,
    );
    let g = h.render(&camera, &[sunk]);
    assert!(!is_dyn(&g, i), "a box below the surface must be hidden");
    assert_eq!(g.depth_m[i], ground);
    let floating = DynamicBox::new(
        at(ground - 3.0),
        Vec3::splat(0.5),
        Quat::IDENTITY,
        h.material,
        2,
    );
    let g = h.render(&camera, &[floating]);
    assert!(is_dyn(&g, i), "a box above the surface is visible");
    assert!((g.depth_m[i] - (ground - 3.5)).abs() < 0.02);
}

/// Mean of the red, green and blue channels of the 3 x 3 pixels around `(x, y)` in an RGBA image.
fn brightness(rgba: &[u8], x: u32, y: u32) -> f32 {
    let mut sum = 0.0;
    for dy in 0..3 {
        for dx in 0..3 {
            let i = (((y + dy - 1) * SIZE.0 + x + dx - 1) * 4) as usize;
            sum += f32::from(rgba[i]) + f32::from(rgba[i + 1]) + f32::from(rgba[i + 2]);
        }
    }
    sum / 27.0
}

#[test]
fn terrain_shadows_fall_on_boxes() {
    let Some(mut h) = Harness::with_roof(true) else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    // The sun is high in the south (towards -z): faces looking at -z are lit unless the roof
    // blocks the sun. Camera below the roof, looking along +z.
    h.settings.sun_azimuth_deg = 180.0;
    h.settings.sun_elevation_deg = 70.0;
    let camera = CameraView {
        position_m: DVec3::new(32.0, 86.5, 5.0),
        forward: Vec3::Z,
    };
    let under_roof = DynamicBox::new(
        DVec3::new(32.0, 86.5, 20.0),
        Vec3::splat(0.5),
        Quat::IDENTITY,
        h.material,
        1,
    );
    let in_sun = DynamicBox::new(
        DVec3::new(48.0, 86.5, 20.0),
        Vec3::splat(0.5),
        Quat::IDENTITY,
        h.material,
        1,
    );
    let g = h.render(&camera, &[under_roof, in_sun]);
    let (w, hh, rgba) = h.renderer.read_lit_image_srgb8(&h.device, &h.queue);
    assert_eq!((w, hh), SIZE);
    let row = SIZE.1 / 2;
    let i = |x: u32| (row * SIZE.0 + x) as usize;
    // The shadowed box is in the middle of the row; the sunlit one is to the screen left (world
    // +x). Sample the middle of each front face (normal code 8 + 5: the -z face).
    let front = |x: u32| is_dyn(&g, i(x)) && (g.voxel[i(x)][3] as u32 >> 16) == 13;
    assert!(front(SIZE.0 / 2));
    let lit_x = (0..SIZE.0 / 2 - 12)
        .rev()
        .find(|&x| (x.saturating_sub(2)..=x + 2).all(&front))
        .expect("the sunlit box is visible");
    let shadowed = brightness(&rgba, SIZE.0 / 2, row);
    let lit = brightness(&rgba, lit_x, row);
    assert!(
        shadowed * 1.3 < lit,
        "roof shadow: shadowed {shadowed}, lit {lit}"
    );
}

/// GPU cost of the dynamic pass: whole-frame GPU time (timestamps) with no boxes, 20 k and
/// 200 k one-voxel grains in front of the camera, at 1600 x 900 internal resolution. Run with
/// `cargo test --release -p cw_render --test dynamic_pass -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn bench_dynamic_pass_cost() {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    if !adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("no timestamp queries; skipping");
        return;
    }
    let supported = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("bench device"),
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
            max_buffer_size: supported.max_buffer_size,
            ..wgpu::Limits::default()
        },
        ..Default::default()
    }))
    .expect("device");
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let mut world = cw_worldgen::generate(&registry, 7, (64.0, 64.0)).expect("scene");
    let size = (1600u32, 900u32);
    let mut renderer = Renderer::new(
        &device,
        &queue,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        &mut world,
        &registry,
        size,
    )
    .expect("renderer");
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let settings = RenderSettings::default();
    let camera = CameraView {
        position_m: DVec3::new(32.0, 30.0, 5.0),
        forward: Vec3::new(0.0, -0.2, 1.0).normalize(),
    };
    let material = registry.id_of("sand").expect("sand");
    let mut state = 0x1234_5678_u64;
    let mut rnd = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut all: Vec<DynamicBox> = (0..200_000u32)
        .map(|i| {
            DynamicBox::new(
                DVec3::new(
                    f64::from(rnd() * 40.0 + 12.0),
                    f64::from(rnd() * 20.0 + 15.0),
                    f64::from(rnd() * 40.0 + 10.0),
                ),
                Vec3::splat(0.05),
                Quat::from_rotation_y(rnd() * std::f32::consts::TAU),
                material,
                i,
            )
            .with_velocity(Vec3::new(0.0, -3.0, 0.0), Vec3::ZERO)
        })
        .collect();
    for count in [0usize, 1, 2_000, 20_000, 60_000, 200_000] {
        let mut totals = Vec::new();
        for frame in 0..160 {
            for b in &mut all[..count] {
                b.center_m.y -= 0.0001; // keep the upload path honest
            }
            let t0 = std::time::Instant::now();
            renderer.set_dynamic_boxes(&device, &all[..count], 1.0 / 60.0);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(&queue, &mut encoder, &view, &camera, &settings);
            queue.submit(Some(encoder.finish()));
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            renderer.end_frame(&device);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            renderer.end_frame(&device);
            if frame >= 20 {
                for t in renderer.drain_gpu_timings() {
                    totals.push((f64::from(t.total_ms), cpu_ms));
                }
            }
        }
        // Pipelined throughput: submit many frames, wait once.
        let frames = 200;
        let t0 = std::time::Instant::now();
        for _ in 0..frames {
            renderer.set_dynamic_boxes(&device, &all[..count], 1.0 / 60.0);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(&queue, &mut encoder, &view, &camera, &settings);
            queue.submit(Some(encoder.finish()));
            renderer.end_frame(&device);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        println!(
            "boxes {count:7}: pipelined {:.3} ms/frame",
            t0.elapsed().as_secs_f64() * 1000.0 / f64::from(frames)
        );
        totals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let median = totals.get(totals.len() / 2).copied().unwrap_or_default();
        println!(
            "boxes {count:7}: GPU total median {:.3} ms (p25 {:.3}, min {:.3}), CPU convert+encode {:.2} ms",
            median.0,
            totals.get(totals.len() / 4).map_or(0.0, |t| t.0),
            totals.first().map_or(0.0, |t| t.0),
            median.1
        );
    }
}
