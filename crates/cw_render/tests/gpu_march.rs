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
