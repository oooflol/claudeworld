//! Hot reload: a good reload swaps pipelines and the material table, a broken shader is an
//! error that leaves the renderer usable. Skipped when no GPU adapter is available.

use cw_data::MaterialRegistry;
use cw_render::{Renderer, ShaderFiles, ShaderReloadError};
use std::path::Path;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .ok()?;
    let required_limits = cw_gpu::render_limits(&adapter.limits());
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("test device"),
        required_limits,
        ..Default::default()
    }))
    .ok()
}

#[test]
fn reload_swaps_good_shaders_and_rejects_bad_ones() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let mut world = cw_worldgen::generate(&registry, 7, (64.0, 64.0)).expect("scene");
    let mut renderer = Renderer::new(
        &device,
        &queue,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        &mut world,
        &registry,
        (64, 36),
    )
    .expect("renderer");

    renderer
        .reload_materials(&queue, &registry)
        .expect("materials");
    let shaders = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/shaders");
    let good = ShaderFiles::read_dir(&shaders).expect("read");
    renderer
        .reload_shaders(&device, &good)
        .expect("good reload");

    let dir = std::env::temp_dir().join("cw_reload_bad_shaders");
    std::fs::create_dir_all(&dir).expect("dir");
    for f in cw_render::shader_files::RELOADABLE_FILES {
        std::fs::copy(shaders.join(f), dir.join(f)).expect("copy");
    }
    std::fs::write(dir.join("primary.wgsl"), "fn main( {").expect("write");
    let bad = ShaderFiles::read_dir(&dir).expect("read");
    let err = renderer
        .reload_shaders(&device, &bad)
        .expect_err("bad shader");
    assert!(matches!(
        err,
        ShaderReloadError::Invalid {
            pass: "primary",
            ..
        }
    ));
    // Still usable after the failure.
    renderer.reload_shaders(&device, &good).expect("good again");
}
