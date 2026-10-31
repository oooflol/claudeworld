//! Renders a small generated scene on the real GPU and compares every primary ray against the
//! CPU reference `cw_voxel::raycast`. This is the regression test for the hierarchical DDA:
//! cracks or leaks at brick/chunk borders show up as voxel mismatches. Skipped (with a message)
//! when no GPU adapter is available.

use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, Vec3, Vec4};
use cw_data::MaterialRegistry;
use cw_render::layout::OpaqueTable;
use cw_render::{CameraView, RenderSettings, Renderer};
use cw_voxel::raycast;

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

#[test]
fn gpu_primary_rays_match_cpu_raycast() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let mut world = cw_worldgen::generate(&registry, 7, (64.0, 64.0)).expect("scene");
    let table = OpaqueTable::from_registry(&registry);
    let size = (192u32, 108u32);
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
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    // LOD 0 everywhere: the CPU raycast is the exact reference.
    let settings = RenderSettings {
        lod_distance_m: 1.0e9,
        lod_mid_distance_m: 1.0e9,
        taa: false,
        ..RenderSettings::default()
    };

    // (position m, yaw deg, pitch deg): from above, grazing along the ground, inside the
    // volume looking at a cliff, and from outside the volume looking in.
    let cameras = [
        (DVec3::new(32.0, 80.0, 32.0), 20.0f32, -60.0f32),
        (DVec3::new(2.0, 36.0, 2.0), 45.0, -3.0),
        (DVec3::new(40.0, 30.0, 10.0), 200.0, -10.0),
        (DVec3::new(-30.0, 40.0, 32.0), 270.0, -10.0),
        (DVec3::new(10.0, 60.0, 70.0), 150.0, -35.0),
    ];
    let (mut total, mut hit_pixels, mut mismatches) = (0usize, 0usize, 0usize);
    for (position_m, yaw_deg, pitch_deg) in cameras {
        let (yaw, pitch) = (yaw_deg.to_radians(), pitch_deg.to_radians());
        let forward = Vec3::new(
            pitch.cos() * yaw.sin(),
            pitch.sin(),
            pitch.cos() * yaw.cos(),
        );
        let camera = CameraView {
            position_m,
            forward,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(&queue, &mut encoder, &view, &camera, &settings);
        queue.submit(Some(encoder.finish()));
        let g = renderer.read_gbuffer(&device, &queue);
        let uniform = renderer.frame_uniform(&camera, &settings);
        let inv = cw_core::glam::Mat4::from_cols_array_2d(&uniform.inv_view_proj);
        for y in 0..g.height {
            for x in 0..g.width {
                let ndc_x = (x as f32 + 0.5) / g.width as f32 * 2.0 - 1.0;
                let ndc_y = 1.0 - (y as f32 + 0.5) / g.height as f32 * 2.0;
                let p = inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
                let dir = (p.truncate() / p.w).normalize();
                let cpu = raycast(&world, position_m.as_vec3(), dir, 600.0, |v| {
                    table.is_opaque(v.material())
                });
                let i = (y * g.width + x) as usize;
                let gpu_depth = g.depth_m[i];
                let gpu_voxel = g.voxel[i];
                total += 1;
                match cpu {
                    Some(hit) if hit.distance_m > 0.0 => {
                        hit_pixels += 1;
                        let same_voxel = gpu_depth >= 0.0
                            && VoxelPos::new(gpu_voxel[0], gpu_voxel[1], gpu_voxel[2]) == hit.voxel;
                        let same_depth = (gpu_depth - hit.distance_m).abs() < 0.02;
                        if !(same_voxel && same_depth) {
                            mismatches += 1;
                            if mismatches <= 10 {
                                eprintln!(
                                    "mismatch cam {position_m:?} px ({x},{y}): cpu {:?} d={:.3} \
                                     gpu {:?} d={gpu_depth:.3}",
                                    hit.voxel, hit.distance_m, gpu_voxel
                                );
                            }
                        }
                    }
                    Some(_) => {}
                    None => {
                        if gpu_depth >= 0.0 {
                            mismatches += 1;
                            if mismatches <= 10 {
                                eprintln!(
                                    "mismatch cam {position_m:?} px ({x},{y}): cpu miss, gpu {gpu_voxel:?} d={gpu_depth:.3}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("{total} rays, {hit_pixels} CPU hits, {mismatches} mismatches");
    assert!(hit_pixels > total / 3, "test cameras should see terrain");
    // Rays grazing exactly along voxel edges can legitimately differ between f32 and f64.
    assert!(
        mismatches * 1000 <= total,
        "{mismatches} of {total} rays differ from the CPU reference"
    );
}

/// CPU reference of the mid LOD: a cell of 2 x 2 x 2 voxels is solid when at least 4 of its
/// voxels are. Returns the first solid cell and the distance (m) at which the ray enters it.
fn cpu_mid_march(
    world: &cw_voxel::VoxelWorld,
    table: &OpaqueTable,
    origin: Vec3,
    dir: Vec3,
    max_m: f64,
) -> Option<(cw_core::glam::IVec3, f64)> {
    use cw_core::glam::{DVec3, IVec3};
    let solid = |c: IVec3| {
        let mut n = 0;
        for k in 0..8 {
            let v = VoxelPos::new(
                c.x * 2 + (k & 1),
                c.y * 2 + ((k >> 1) & 1),
                c.z * 2 + (k >> 2),
            );
            n += i32::from(table.is_opaque(world.get(v).material()));
        }
        n >= 4
    };
    let size = 0.2f64;
    let o = origin.as_dvec3();
    let d = dir.as_dvec3().normalize();
    let mut cell = (o / size).floor().as_ivec3();
    let step = IVec3::new(
        if d.x > 0.0 { 1 } else { -1 },
        if d.y > 0.0 { 1 } else { -1 },
        if d.z > 0.0 { 1 } else { -1 },
    );
    let next = |p: i32, s: i32| f64::from(if s > 0 { p + 1 } else { p }) * size;
    let inv = DVec3::new(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
    let mut t_max = DVec3::new(
        (next(cell.x, step.x) - o.x) * inv.x,
        (next(cell.y, step.y) - o.y) * inv.y,
        (next(cell.z, step.z) - o.z) * inv.z,
    );
    let t_delta = (inv * size).abs();
    let mut t = 0.0;
    while t < max_m {
        if solid(cell) {
            return Some((cell, t));
        }
        if t_max.x <= t_max.y && t_max.x <= t_max.z {
            t = t_max.x;
            t_max.x += t_delta.x;
            cell.x += step.x;
        } else if t_max.y <= t_max.z {
            t = t_max.y;
            t_max.y += t_delta.y;
            cell.y += step.y;
        } else {
            t = t_max.z;
            t_max.z += t_delta.z;
            cell.z += step.z;
        }
    }
    None
}

/// Every data brick forced to the mid LOD (2 x 2 x 2-voxel cells): the G-buffer must match a CPU
/// march over the majority-downsampled cells.
#[test]
fn mid_lod_matches_cpu_downsampled_march() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let mut world = cw_worldgen::generate(&registry, 7, (64.0, 64.0)).expect("scene");
    let table = OpaqueTable::from_registry(&registry);
    let size = (96u32, 54u32);
    let mut renderer = Renderer::new(
        &device,
        &queue,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        &mut world,
        &registry,
        size,
    )
    .expect("renderer");
    let view = target_view(&device, size);
    let settings = RenderSettings {
        lod_distance_m: 1.0e9,
        lod_mid_distance_m: 0.0,
        lod_mid_fade_m: 0.1,
        taa: false,
        ..RenderSettings::default()
    };
    let cameras = [
        (DVec3::new(32.0, 80.0, 32.0), 20.0f32, -60.0f32),
        (DVec3::new(40.0, 30.0, 10.0), 200.0, -10.0),
        (DVec3::new(10.0, 60.0, 70.0), 150.0, -35.0),
    ];
    let (mut total, mut mid_hits, mut bad) = (0usize, 0usize, 0usize);
    for (position_m, yaw_deg, pitch_deg) in cameras {
        let camera = CameraView {
            position_m,
            forward: forward_of(yaw_deg, pitch_deg),
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(&queue, &mut encoder, &view, &camera, &settings);
        queue.submit(Some(encoder.finish()));
        let g = renderer.read_gbuffer(&device, &queue);
        let dirs = pixel_dirs(&renderer, &camera, &settings, size);
        for (i, d) in dirs.iter().enumerate() {
            total += 1;
            let cpu = cpu_mid_march(&world, &table, position_m.as_vec3(), *d, 150.0);
            let gpu_depth = g.depth_m[i];
            let gpu_mid = (g.voxel[i][3] as u32 & 0x2000) != 0;
            let ok = match cpu {
                // Uniform solid bricks are hit as full voxels, everything else as a mid cell.
                Some((cell, t)) => {
                    let depth_ok = gpu_depth >= 0.0 && (f64::from(gpu_depth) - t).abs() < 0.03;
                    let cell_ok = !gpu_mid
                        || (g.voxel[i][0] == cell.x * 2
                            && g.voxel[i][1] == cell.y * 2
                            && g.voxel[i][2] == cell.z * 2);
                    mid_hits += usize::from(gpu_mid);
                    depth_ok && cell_ok
                }
                None => !(0.0..=149.0).contains(&gpu_depth),
            };
            if !ok {
                bad += 1;
                if bad <= 10 {
                    eprintln!(
                        "cam {position_m:?} px {i}: cpu {cpu:?} gpu d={gpu_depth:.3} v={:?} mid={gpu_mid}",
                        g.voxel[i]
                    );
                }
            }
        }
    }
    eprintln!("{total} rays, {mid_hits} mid-cell hits, {bad} mismatches");
    assert!(mid_hits > total / 5, "the test must exercise mid cells");
    assert!(bad * 500 <= total, "{bad} of {total} rays differ");
}

/// Diagnostic: average traversal steps per pixel along the benchmark-like flight on the full
/// test scene. Run with `cargo test -p cw_render --release -- --ignored --nocapture steps`.
#[test]
#[ignore = "slow diagnostic, prints step statistics"]
fn step_statistics() {
    let Some((device, queue)) = device() else {
        return;
    };
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let mut world = cw_worldgen::generate(&registry, 1, (256.0, 256.0)).expect("scene");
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
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let settings = RenderSettings::default();
    for (position_m, yaw_deg, pitch_deg) in [
        (DVec3::new(128.0, 44.0, 20.0), 0.0f32, -15.0f32),
        (DVec3::new(60.0, 60.0, 60.0), 45.0, -20.0),
        (DVec3::new(200.0, 50.0, 128.0), 250.0, -10.0),
    ] {
        let (yaw, pitch) = (yaw_deg.to_radians(), pitch_deg.to_radians());
        let forward = Vec3::new(
            pitch.cos() * yaw.sin(),
            pitch.sin(),
            pitch.cos() * yaw.cos(),
        );
        let camera = CameraView {
            position_m,
            forward,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(&queue, &mut encoder, &view, &camera, &settings);
        queue.submit(Some(encoder.finish()));
        let g = renderer.read_gbuffer(&device, &queue);
        let n = g.steps.len() as f64;
        let hits = g.depth_m.iter().filter(|d| **d >= 0.0).count() as f64;
        let mean = g.steps.iter().map(|&s| f64::from(s)).sum::<f64>() / n;
        let max = g.steps.iter().max().copied().unwrap_or(0);
        eprintln!(
            "cam {position_m:?}: mean steps {mean:.1}, max {max}, hit fraction {:.2}",
            hits / n
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Windowed (streaming) layout.

use cw_core::coords::ChunkPos;
use cw_core::glam::{IVec3, UVec3};
use cw_render::{FarTerrainData, WindowConfig};
use cw_voxel::{VoxelBounds, VoxelWorld};

fn target_view(device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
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
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn forward_of(yaw_deg: f32, pitch_deg: f32) -> Vec3 {
    let (yaw, pitch) = (yaw_deg.to_radians(), pitch_deg.to_radians());
    Vec3::new(
        pitch.cos() * yaw.sin(),
        pitch.sin(),
        pitch.cos() * yaw.cos(),
    )
}

/// Unit ray directions of every pixel, from the frame uniform (no TAA jitter).
fn pixel_dirs(
    renderer: &Renderer,
    camera: &CameraView,
    settings: &RenderSettings,
    size: (u32, u32),
) -> Vec<Vec3> {
    let uniform = renderer.frame_uniform(camera, settings);
    let inv = cw_core::glam::Mat4::from_cols_array_2d(&uniform.inv_view_proj);
    let mut out = Vec::with_capacity((size.0 * size.1) as usize);
    for y in 0..size.1 {
        for x in 0..size.0 {
            let ndc_x = (x as f32 + 0.5) / size.0 as f32 * 2.0 - 1.0;
            let ndc_y = 1.0 - (y as f32 + 0.5) / size.1 as f32 * 2.0;
            let p = inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
            out.push((p.truncate() / p.w).normalize());
        }
    }
    out
}

/// A window smaller than the world, offset so that the toroidal grids wrap, then scrolled: every
/// ray whose first hit lies inside the window must match the CPU reference, and rays whose
/// first hit lies outside it must not hit anything.
#[test]
fn windowed_layout_with_wraparound_matches_cpu_raycast() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let mut world = cw_worldgen::generate(&registry, 7, (160.0, 160.0)).expect("scene");
    let table = OpaqueTable::from_registry(&registry);
    let size = (160u32, 90u32);
    let dims = UVec3::new(24, 32, 24);
    let config = WindowConfig {
        dims_chunks: dims,
        origin_y_chunk: 0,
        max_blocks: 60_000,
        max_slots: 400_000,
        max_dense: 4096,
        streaming: false,
    };
    let mut renderer = Renderer::new_windowed(
        &device,
        &queue,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        &mut world,
        &registry,
        size,
        config,
    )
    .expect("renderer");
    let view = target_view(&device, size);
    let settings = RenderSettings {
        lod_distance_m: 1.0e9,
        lod_mid_distance_m: 1.0e9,
        taa: false,
        ..RenderSettings::default()
    };

    let mut checked_hits = 0usize;
    let mut total_mismatch = 0usize;
    // The second window is the first scrolled by 8 chunks in x and 4 in z.
    for (centre, cameras) in [
        (
            ChunkPos::new(24, 4, 28),
            [
                (DVec3::new(70.0, 45.0, 90.0), 20.0f32, -35.0f32),
                (DVec3::new(100.0, 40.0, 60.0), 230.0, -20.0),
                (DVec3::new(60.0, 38.0, 70.0), 100.0, -5.0),
            ],
        ),
        (
            ChunkPos::new(32, 4, 32),
            [
                (DVec3::new(90.0, 45.0, 100.0), 200.0f32, -35.0f32),
                (DVec3::new(110.0, 40.0, 80.0), 300.0, -20.0),
                (DVec3::new(80.0, 38.0, 90.0), 10.0, -5.0),
            ],
        ),
    ] {
        renderer.set_window_centre(centre);
        let stats = renderer.sync_world(&queue, &mut world);
        let origin = renderer.uploader().origin_chunk();
        let wrap = renderer.uploader().layout().wrap_offset(origin);
        eprintln!("window origin {origin:?}, wrap {wrap:?}, sync {stats:?}");
        assert!(
            wrap.x != 0 || wrap.z != 0,
            "the test must exercise wrap-around"
        );
        let lo = origin * 32;
        let hi = lo + dims.as_ivec3() * 32;
        for (position_m, yaw_deg, pitch_deg) in cameras {
            let camera = CameraView {
                position_m,
                forward: forward_of(yaw_deg, pitch_deg),
            };
            let eye_vox = (position_m / 0.1).floor().as_ivec3();
            assert!(
                eye_vox.cmpge(lo).all() && eye_vox.cmplt(hi).all(),
                "camera inside the window"
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(&queue, &mut encoder, &view, &camera, &settings);
            queue.submit(Some(encoder.finish()));
            let g = renderer.read_gbuffer(&device, &queue);
            let dirs = pixel_dirs(&renderer, &camera, &settings, size);
            for (i, dir) in dirs.iter().enumerate() {
                let cpu = raycast(&world, position_m.as_vec3(), *dir, 600.0, |v| {
                    table.is_opaque(v.material())
                });
                let gpu_depth = g.depth_m[i];
                let gv = g.voxel[i];
                let gpu_voxel = IVec3::new(gv[0], gv[1], gv[2]) + lo;
                let inside = |v: IVec3| v.cmpge(lo).all() && v.cmplt(hi).all();
                match cpu {
                    Some(hit) if hit.distance_m > 0.0 && inside(hit.voxel.0) => {
                        checked_hits += 1;
                        let ok = gpu_depth >= 0.0
                            && gpu_voxel == hit.voxel.0
                            && (gpu_depth - hit.distance_m).abs() < 0.02;
                        if !ok {
                            total_mismatch += 1;
                            if total_mismatch <= 10 {
                                eprintln!(
                                    "mismatch cam {position_m:?} px {i}: cpu {:?} d={:.3} gpu {gpu_voxel:?} d={gpu_depth:.3}",
                                    hit.voxel, hit.distance_m
                                );
                            }
                        }
                    }
                    Some(hit) if hit.distance_m > 0.0 => {
                        // The first hit is outside the window: nothing to see for the GPU.
                        if gpu_depth >= 0.0 {
                            total_mismatch += 1;
                            if total_mismatch <= 10 {
                                eprintln!(
                                    "phantom hit cam {position_m:?} px {i}: d={gpu_depth:.3}"
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    eprintln!("{checked_hits} in-window hits checked, {total_mismatch} mismatches");
    assert!(checked_hits > 5000, "the cameras should see terrain");
    assert!(
        total_mismatch * 1000 <= checked_hits,
        "{total_mismatch} of {checked_hits} rays differ from the CPU reference"
    );
}

fn far_data(cells: usize, height: impl Fn(f32, f32) -> f32, material: u16) -> FarTerrainData {
    let cell_m = 4.0;
    let mut h = Vec::with_capacity(cells * cells);
    for j in 0..cells {
        for i in 0..cells {
            h.push(height((i as f32 + 0.5) * cell_m, (j as f32 + 0.5) * cell_m));
        }
    }
    FarTerrainData {
        cells: (cells, cells),
        cell_m,
        height_m: h,
        water_level_m: vec![f32::NAN; cells * cells],
        surface_material: vec![material; cells * cells],
        water_material: material,
    }
}

/// Bilinear height of `data` at (x, z) metres, the CPU twin of `far_hw` (no water).
fn bilinear(data: &FarTerrainData, x: f32, z: f32) -> f32 {
    let (w, h) = data.cells;
    let u = x / data.cell_m - 0.5;
    let v = z / data.cell_m - 0.5;
    let (iu, iv) = (u.floor(), v.floor());
    let (fu, fv) = (u - iu, v - iv);
    let at = |i: i64, j: i64| {
        data.height_m[j.clamp(0, h as i64 - 1) as usize * w + i.clamp(0, w as i64 - 1) as usize]
    };
    let (i, j) = (iu as i64, iv as i64);
    let top = at(i, j) * (1.0 - fu) + at(i + 1, j) * fu;
    let bottom = at(i, j + 1) * (1.0 - fu) + at(i + 1, j + 1) * fu;
    top * (1.0 - fv) + bottom * fv
}

/// A streaming window with nothing loaded: unloaded chunks and everything beyond the window are
/// drawn from the height field. Compared against a brute-force CPU march of the same field.
#[test]
fn unloaded_chunks_and_far_terrain_match_a_cpu_height_field_march() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let granite = registry.id_of("granite").expect("granite").0;
    // 1024 x 1024 cells of 4 m (a 4 km world): rolling hills 14..46 m high.
    let data = far_data(
        1024,
        |x, z| {
            30.0 + 12.0 * (x / 55.0).sin() * (z / 70.0).cos() + 4.0 * (x / 13.0 + z / 17.0).sin()
        },
        granite,
    );
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(40960, 5120, 40960),
    ));
    let size = (192u32, 108u32);
    let dims = UVec3::new(16, 16, 16);
    let config = WindowConfig {
        dims_chunks: dims,
        origin_y_chunk: 0,
        max_blocks: 1000,
        max_slots: 10_000,
        max_dense: 64,
        streaming: true,
    };
    let mut renderer = Renderer::new_windowed(
        &device,
        &queue,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        &mut world,
        &registry,
        size,
        config,
    )
    .expect("renderer");
    renderer
        .set_far_terrain(&device, &queue, &data)
        .expect("far terrain");
    let view = target_view(&device, size);
    let settings = RenderSettings {
        lod_distance_m: 1.0e9,
        lod_mid_distance_m: 1.0e9,
        taa: false,
        ..RenderSettings::default()
    };
    renderer.set_window_centre(ChunkPos::new(640, 8, 640));
    renderer.sync_world(&queue, &mut world);
    let origin = renderer.uploader().origin_chunk();
    let lo_m = origin.as_vec3() * 3.2;
    let camera_pos = DVec3::new(
        f64::from(lo_m.x) + 25.6,
        // Above the local hills, inside the window.
        52.0,
        f64::from(lo_m.z) + 25.6,
    );
    let (mut total, mut ground, mut bad) = (0usize, 0usize, 0usize);
    for (yaw, pitch) in [
        (0.0f32, -4.0f32),
        (135.0, -2.0),
        (250.0, -10.0),
        (60.0, -0.5),
    ] {
        let camera = CameraView {
            position_m: camera_pos,
            forward: forward_of(yaw, pitch),
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(&queue, &mut encoder, &view, &camera, &settings);
        queue.submit(Some(encoder.finish()));
        let g = renderer.read_gbuffer(&device, &queue);
        let dirs = pixel_dirs(&renderer, &camera, &settings, size);
        for (i, d) in dirs.iter().enumerate() {
            // CPU march in steps growing from 5 cm to 2 m up to 3 km, then bisect.
            let o = camera_pos.as_vec3();
            let below = |t: f32| {
                let p = o + *d * t;
                p.y < bilinear(&data, p.x, p.z)
            };
            let mut cpu = None;
            let mut t = 0.0f32;
            let mut step = 0.05f32;
            while t < 3000.0 {
                let next = t + step;
                if below(next) {
                    let (mut lo, mut hi) = (t, next);
                    for _ in 0..30 {
                        let mid = 0.5 * (lo + hi);
                        if below(mid) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    cpu = Some(hi);
                    break;
                }
                t = next;
                step = (step * 1.01).min(2.0);
            }
            total += 1;
            let gpu_depth = g.depth_m[i];
            match cpu {
                Some(c) if c > 0.0 => {
                    ground += 1;
                    let tol = 0.03 + c * 0.0005;
                    // The coarse CPU steps can skip a grazing bump the exact GPU intersection
                    // finds: an earlier GPU hit is right if it is a genuine crossing.
                    let genuine_earlier = gpu_depth >= 0.0
                        && gpu_depth < c
                        && !below((gpu_depth - 0.03).max(0.0))
                        && below(gpu_depth + 0.03);
                    if !genuine_earlier && (gpu_depth < 0.0 || (gpu_depth - c).abs() > tol) {
                        bad += 1;
                        if bad <= 12 {
                            eprintln!("px {i} yaw {yaw}: cpu {c:.2} gpu {gpu_depth:.2}");
                        }
                    }
                }
                Some(_) => {}
                None => {
                    if (0.0..2900.0).contains(&gpu_depth) {
                        bad += 1;
                        if bad <= 12 {
                            eprintln!("px {i} yaw {yaw}: cpu miss gpu {gpu_depth:.2}");
                        }
                    }
                }
            }
            // Hits on the height field carry a smooth, upward-ish normal and the far flag.
            if gpu_depth >= 0.0 {
                let n = g.voxel[i];
                let ny = f32::from_bits(n[1] as u32);
                assert!(ny > 0.1 && ny <= 1.001, "normal y {ny} at px {i}");
                assert_ne!(n[3] as u32 & 0x4000, 0, "far flag at px {i}");
            }
        }
    }
    eprintln!("{total} rays, {ground} ground hits, {bad} bad");
    assert!(ground > total / 2, "most rays should see the ground");
    assert!(bad * 1000 <= total, "{bad} of {total} rays are wrong");
}
