//! Renders the smoke pass on the real GPU against a hand-made atmosphere window: a slab of
//! aerosol darkens the pixels behind it, a window without aerosol leaves the image as it is, the
//! species slot does not matter (the shaders name no species) and nothing is drawn (and nothing
//! costs anything) while no grid is bound. Skipped (with a message) when no GPU adapter exists.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::glam::{DVec3, Vec3};
use cw_data::MaterialRegistry;
use cw_render::{
    CameraView, OverlayKind, RenderSettings, Renderer, SmokeGrid, SmokeOverlay, SmokeSpecies,
};

const SIZE: (u32, u32) = (192, 108);
/// Cells of the test window per side.
const CELLS: u32 = 16;
/// Extinction cross-section per micromole of the test aerosol (m2).
const EXTINCTION_M2_PER_UMOL: f32 = 1.0e-4;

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
    let required_limits = cw_gpu::render_limits(&supported);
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
}

impl Harness {
    fn new() -> Option<Self> {
        let (device, queue) = device()?;
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let mut world = cw_worldgen::generate(&registry, 7, (64.0, 64.0)).expect("scene");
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
        // No TAA: no sub-pixel jitter, so the image is the same from frame to frame. The whole
        // window is swept every frame.
        let settings = RenderSettings {
            taa: false,
            smoke_sweep_phases: 1,
            shadow_half_res: false,
            ..RenderSettings::default()
        };
        Some(Self {
            device,
            queue,
            renderer,
            view,
            settings,
        })
    }

    fn render(&mut self, camera: &CameraView) -> Vec<u8> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.render(
            &self.queue,
            &mut encoder,
            &self.view,
            camera,
            &self.settings,
        );
        self.queue.submit(Some(encoder.finish()));
        self.renderer.end_frame(&self.device);
        self.renderer
            .read_lit_image_srgb8(&self.device, &self.queue)
            .2
    }

    /// An atmosphere window of `CELLS` cells per side with its minimum corner at world cell
    /// (32, 100, 20): x 25.6 to 38.4 m, y 80 to 92.8 m, z 16 to 28.8 m. Every cell is air; cells
    /// of the local layers `z0..z1` hold `umol` of the species slot `slot`.
    fn grid(&self, slot: usize, umol: u32, z0: u32, z1: u32, albedo: f32) -> SmokeGrid {
        let n = (CELLS * CELLS * CELLS) as usize;
        let mut moles = vec![0u32; n * 8];
        let mut stat = vec![0u32; n * 2];
        for z in 0..CELLS {
            for y in 0..CELLS {
                for x in 0..CELLS {
                    let cell = ((z * CELLS + y) * CELLS + x) as usize;
                    stat[cell * 2] = 512;
                    if (z0..z1).contains(&z) {
                        moles[cell * 8 + slot] = umol;
                    }
                }
            }
        }
        let buffer = |label: &str, data: &[u32]| {
            let b = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (data.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&b, 0, bytemuck::cast_slice(data));
            b
        };
        let mut species = vec![SmokeSpecies::default(); 8];
        species[slot] = SmokeSpecies {
            extinction_m2_per_umol: EXTINCTION_M2_PER_UMOL,
            is_gas: false,
            cv_j_molk: 8.5,
        };
        SmokeGrid {
            moles: buffer("moles", &moles),
            energy: buffer("energy", &vec![0u32; n]),
            stat: buffer("stat", &stat),
            dims: [CELLS; 3],
            origin_slot: [0; 3],
            origin_cell: [32, 100, 20],
            cell_size_m: 0.8,
            voxel_volume_m3: 1.0e-3,
            gas_voxel_mask: 1023,
            species,
            single_scattering_albedo: albedo,
            overlay: None,
        }
    }
}

/// Camera high above the terrain looking horizontally along +z: the whole view is sky, the
/// smoke window lies ahead (its layers of local z 4..8 are 19.2 to 22.4 m).
fn camera() -> CameraView {
    CameraView {
        position_m: DVec3::new(32.0, 90.0, 10.0),
        forward: Vec3::Z,
    }
}

fn pixel(image: &[u8], x: u32, y: u32) -> [u8; 3] {
    let i = ((y * SIZE.0 + x) * 4) as usize;
    [image[i], image[i + 1], image[i + 2]]
}

fn luminance(p: [u8; 3]) -> f32 {
    0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])
}

#[test]
fn a_slab_of_aerosol_darkens_what_is_behind_it() {
    let Some(mut h) = Harness::new() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let cam = camera();
    let base = h.render(&cam);
    assert!(!h.renderer.smoke_drawn());
    // A pure absorber (albedo 0): about 3 per m after 3.2 m is opaque.
    let grid = h.grid(6, 10_000, 4, 8, 0.0);
    h.renderer.set_smoke_grid(&h.device, Some(grid));
    let smoky = h.render(&cam);
    assert!(h.renderer.smoke_drawn());
    let centre = (SIZE.0 / 2, SIZE.1 / 2);
    let before = luminance(pixel(&base, centre.0, centre.1));
    let after = luminance(pixel(&smoky, centre.0, centre.1));
    assert!(
        after < 0.2 * before,
        "centre pixel {before} -> {after}: the smoke did not darken it"
    );
    // The window is 12.8 m wide at 10 to 18 m distance: the left edge of the image (a ray 50
    // degrees off the axis) misses it and is untouched.
    assert_eq!(pixel(&base, 2, centre.1), pixel(&smoky, 2, centre.1));
    // Above the window's top (y 92.8 m, a ray rising 25 degrees) the sky is unchanged as well.
    assert_eq!(pixel(&base, centre.0, 1), pixel(&smoky, centre.0, 1));
    // Turning the smoke off brings the base image back exactly.
    h.settings.smoke = false;
    let off = h.render(&cam);
    assert!(!h.renderer.smoke_drawn());
    assert_eq!(base, off);
}

#[test]
fn smoke_that_is_off_screen_costs_nothing() {
    let Some(mut h) = Harness::new() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let grid = h.grid(6, 10_000, 4, 8, 0.3);
    h.renderer.set_smoke_grid(&h.device, Some(grid));
    // Looking at the smoke: drawn, and its bounding box comes back to the CPU.
    for _ in 0..4 {
        h.render(&camera());
    }
    assert!(h.renderer.smoke_drawn());
    // Looking away (the window is behind the camera): after the box is known nothing is drawn
    // in most frames, and the image is the one without smoke.
    let away = CameraView {
        position_m: DVec3::new(32.0, 90.0, 10.0),
        forward: -Vec3::Z,
    };
    let mut drawn = 0;
    for _ in 0..16 {
        h.render(&away);
        drawn += u32::from(h.renderer.smoke_drawn());
    }
    assert!(
        drawn <= 1,
        "the smoke was drawn in {drawn} of 16 frames looking away"
    );
    let with = h.render(&away);
    h.renderer.set_smoke_grid(&h.device, None);
    let without = h.render(&away);
    assert_eq!(with, without);
    // Turning back to it draws it again.
    h.renderer
        .set_smoke_grid(&h.device, Some(h.grid(6, 10_000, 4, 8, 0.3)));
    for _ in 0..3 {
        h.render(&camera());
    }
    assert!(h.renderer.smoke_drawn());
}

#[test]
fn an_empty_window_does_not_change_the_image() {
    let Some(mut h) = Harness::new() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let cam = camera();
    let base = h.render(&cam);
    // Species with an extinction coefficient, but no aerosol anywhere.
    let grid = h.grid(6, 0, 0, 0, 0.3);
    h.renderer.set_smoke_grid(&h.device, Some(grid));
    let image = h.render(&cam);
    assert!(h.renderer.smoke_drawn());
    let worst = base
        .iter()
        .zip(&image)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(worst <= 1, "an empty window changed a pixel by {worst}");
    // And no grid at all: nothing is drawn.
    h.renderer.set_smoke_grid(&h.device, None);
    let none = h.render(&cam);
    assert!(!h.renderer.smoke_drawn());
    assert_eq!(base, none);
}

#[test]
fn the_species_slot_does_not_matter() {
    // The sample lattice of the march moves from frame to frame (the temporal resolve averages
    // it), so each image is the first frame of a renderer of its own.
    let mut images = Vec::new();
    for slot in [1usize, 6] {
        let Some(mut h) = Harness::new() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let grid = h.grid(slot, 6_000, 4, 7, 0.3);
        h.renderer.set_smoke_grid(&h.device, Some(grid));
        images.push(h.render(&camera()));
    }
    assert_eq!(
        images[0], images[1],
        "the image depends on the species slot"
    );
    let Some(mut h) = Harness::new() else {
        return;
    };
    let base = h.render(&camera());
    assert_ne!(base, images[0], "the smoke is not drawn");
}

#[test]
fn the_overlay_draws_a_field_without_a_species() {
    let Some(mut h) = Harness::new() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let cam = camera();
    let base = h.render(&cam);
    // The fraction of a gas species: slot 1 holds 100 % of the (single-species) gas in the slab
    // cells, so a reference of 0 and a ramp from 0.1 to 0.5 shows them.
    let mut grid = h.grid(1, 21_000_000, 4, 8, 0.3);
    grid.species[1].is_gas = true;
    grid.species[1].extinction_m2_per_umol = 0.0;
    grid.overlay = Some(SmokeOverlay {
        kind: OverlayKind::Fraction,
        species_slot: 1,
        reference: 0.0,
        lo: 0.1,
        hi: 0.5,
        invert: false,
    });
    h.renderer.set_smoke_grid(&h.device, Some(grid));
    let image = h.render(&cam);
    assert!(h.renderer.smoke_drawn());
    let centre = (SIZE.0 / 2, SIZE.1 / 2);
    assert_ne!(
        pixel(&base, centre.0, centre.1),
        pixel(&image, centre.0, centre.1),
        "the overlay is not drawn"
    );
    assert_eq!(pixel(&base, 2, centre.1), pixel(&image, 2, centre.1));
}

/// Renders a floating 1 m cube of oak 10 m ahead of the camera at night, burning or not.
fn cube_image(burning: bool) -> Option<Vec<u8>> {
    use cw_core::coords::VoxelPos;
    use cw_voxel::{BURNING_STATE_BIT, Voxel};
    let (device, queue) = device()?;
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let mut world = cw_worldgen::generate(&registry, 7, (64.0, 64.0)).expect("scene");
    let wood = registry.id_of("oak_wood").expect("oak");
    let mut v = Voxel::from_material(wood);
    if burning {
        v = v.with_state(BURNING_STATE_BIT);
    }
    world.fill_box(
        VoxelPos::new(320, 890, 200),
        VoxelPos::new(330, 910, 210),
        v,
    );
    let mut renderer = Renderer::new(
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
    // A sun below the horizon: only the ambient light and the glow remain.
    let settings = RenderSettings {
        taa: false,
        shadow_half_res: false,
        sun_elevation_deg: -20.0,
        sun_intensity: 0.0,
        ..RenderSettings::default()
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(&queue, &mut encoder, &view, &camera(), &settings);
    queue.submit(Some(encoder.finish()));
    Some(renderer.read_lit_image_srgb8(&device, &queue).2)
}

#[test]
fn a_burning_voxel_glows_orange_and_a_cold_one_does_not() {
    let (Some(cold), Some(lit)) = (cube_image(false), cube_image(true)) else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    // The pixels of the cube are those that differ; take their mean colour.
    let (mut sum_lit, mut sum_cold, mut n) = ([0u32; 3], [0u32; 3], 0u32);
    for i in 0..SIZE.0 * SIZE.1 {
        let (x, y) = (i % SIZE.0, i / SIZE.0);
        let (a, b) = (pixel(&cold, x, y), pixel(&lit, x, y));
        let d: u32 = a
            .iter()
            .zip(&b)
            .map(|(p, q)| u32::from(p.abs_diff(*q)))
            .sum();
        if d > 60 {
            n += 1;
            for k in 0..3 {
                sum_lit[k] += u32::from(b[k]);
                sum_cold[k] += u32::from(a[k]);
            }
        }
    }
    assert!(
        n > 20,
        "the burning cube looks like the cold one ({n} pixels differ)"
    );
    let lit_mean = sum_lit.map(|v| (v / n) as u8);
    let cold_mean = sum_cold.map(|v| (v / n) as u8);
    // Orange to yellow: red high, blue low, brighter than the wood lit by the night sky only.
    assert!(
        lit_mean[0] > 180 && i32::from(lit_mean[0]) > i32::from(lit_mean[2]) + 80,
        "not orange: {lit_mean:?} (cold {cold_mean:?})"
    );
    assert!(
        luminance(lit_mean) > 1.5 * luminance(cold_mean),
        "{lit_mean:?} vs {cold_mean:?}"
    );
}
