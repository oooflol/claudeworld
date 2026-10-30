//! The winit application: window lifecycle, input, fixed-timestep simulation, editing and
//! rendering.

use crate::bench::{self, BENCH_FRAMES, BenchStats, WARMUP_FRAMES};
use crate::camera::{FlyCamera, MoveInput};
use crate::editing::{self, Brush};
use crate::stats::FrameStats;
use anyhow::{Context, Result, anyhow};
use cw_core::consts::{TICK_RATE_HZ, VOXEL_SIZE_M};
use cw_core::coords::VoxelPos;
use cw_core::glam::DVec3;
use cw_core::time::{SimTick, TICK_DT_S};
use cw_data::MaterialRegistry;
use cw_gpu::{Frame, GpuConfig, GpuContext};
use cw_render::{RenderSettings, Renderer, SyncStats, ViewMode};
use cw_voxel::VoxelWorld;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

/// Upper bound on simulation ticks per rendered frame (prevents a spiral of death).
const MAX_TICKS_PER_FRAME: u32 = 5;
/// Frames rendered in `--smoke-test` mode.
const SMOKE_TEST_FRAMES: u32 = 120;
/// Give up on the smoke test if it takes longer than this.
const SMOKE_TEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Minimum frames between recomputing the (full-scan) world statistics after edits.
const WORLD_STATS_INTERVAL_FRAMES: u32 = 60;
/// Frames rendered before `--screenshot` saves the image (lets edits and pipelines settle).
const SCREENSHOT_FRAMES: u32 = 30;
/// Seed of the M1 test scene.
const SCENE_SEED: u64 = 1;
/// Seconds between repeated edits while a mouse button is held.
const EDIT_REPEAT_S: f32 = 0.12;
/// Brush radius of `--debug-dig`, in metres.
const DEBUG_DIG_RADIUS_M: f32 = 2.5;
/// Camera height above the terrain for the default start pose, in metres.
const START_HEIGHT_ABOVE_GROUND_M: f64 = 18.0;

/// Start camera from `--camera`.
#[derive(Clone, Copy, Debug)]
pub struct StartCamera {
    /// Eye position in metres.
    pub position_m: [f64; 3],
    /// Yaw in degrees (0 looks along +z).
    pub yaw_deg: f32,
    /// Pitch in degrees.
    pub pitch_deg: f32,
}

/// Command-line options.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Render a fixed number of frames and exit.
    pub smoke_test: bool,
    /// Scripted flight with timing report.
    pub bench_render: bool,
    /// Start camera override.
    pub camera: Option<StartCamera>,
    /// Initial debug view.
    pub view: Option<ViewMode>,
    /// Initial render scale.
    pub render_scale: Option<f32>,
    /// Initial sun azimuth and elevation in degrees.
    pub sun: Option<(f32, f32)>,
    /// `--set key=value` render setting overrides (see `apply_setting`).
    pub overrides: Vec<(String, f32)>,
    /// Frames to render before `--screenshot` saves the image.
    pub screenshot_after_frames: Option<u32>,
    /// Dig a sphere at the crosshair on the first frame.
    pub debug_dig: bool,
    /// Save the rendered image to this PNG after a few frames and exit.
    pub screenshot: Option<std::path::PathBuf>,
}

/// Everything that exists only while a window is open.
struct Gfx {
    window: Arc<Window>,
    gpu: GpuContext,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    /// Render target used instead of the swapchain when the surface is occluded and the run is
    /// headless-capable (smoke test, benchmark, screenshot): `(texture, size)`.
    offscreen: Option<(wgpu::Texture, (u32, u32))>,
}

/// The world, its renderer and the player-facing state.
struct Game {
    world: VoxelWorld,
    registry: MaterialRegistry,
    renderer: Renderer,
    camera: FlyCamera,
    brush: Brush,
    settings: RenderSettings,
    last_sync: SyncStats,
    /// Cached `WorldStats` (a full scan is too slow to run every frame) and its age in frames.
    world_stats: cw_voxel::WorldStats,
    world_stats_age: u32,
    stats_stale: bool,
    debug_dig_pending: bool,
    scene_gen_s: f64,
    upload_s: f64,
}

/// Keyboard and mouse state.
#[derive(Default)]
struct Input {
    keys: HashSet<KeyCode>,
    mouse_delta: (f32, f32),
    wheel_notches: f64,
    left_held: bool,
    right_held: bool,
    /// Seconds until the next repeated edit while a button is held.
    edit_cooldown_s: f32,
}

struct BenchRun {
    frame: u32,
    reported: bool,
    stats: BenchStats,
}

struct App {
    opts: Options,
    gfx: Option<Gfx>,
    game: Option<Game>,
    input: Input,
    grabbed: bool,
    bench: Option<BenchRun>,
    error: Option<anyhow::Error>,
    stats: FrameStats,
    last_frame: Instant,
    accumulator_s: f64,
    tick: SimTick,
    frames_presented: u32,
    smoke_start: Option<Instant>,
    started: Instant,
    screenshot_done: bool,
}

/// Applies one `--set key=value` override to the render settings. Returns whether the key is
/// known. Booleans are 0 or 1.
fn apply_setting(settings: &mut RenderSettings, key: &str, value: f32) -> bool {
    match key {
        "lod" => settings.lod_distance_m = value,
        "lod_fade" => settings.lod_fade_m = value,
        "shadow_lod" => settings.shadow_lod_distance_m = value,
        "taa" => settings.taa = value > 0.5,
        "taa_history" => settings.taa_history_weight = value,
        "shadow_half" => settings.shadow_half_res = value > 0.5,
        "ao" => settings.ao_strength = value,
        "ambient" => settings.ambient = value,
        "exposure" => settings.exposure = value,
        "sun_intensity" => settings.sun_intensity = value,
        "fog" => settings.fog_density_per_m = value,
        _ => return false,
    }
    true
}

/// Runs the application until the window closes (or the smoke test / benchmark completes).
pub fn run(opts: Options) -> Result<()> {
    let event_loop = EventLoop::new().context("cannot create event loop")?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let (smoke_test, bench_render) = (opts.smoke_test, opts.bench_render);
    let mut app = App {
        opts,
        gfx: None,
        game: None,
        input: Input::default(),
        grabbed: false,
        bench: bench_render.then(|| BenchRun {
            frame: 0,
            reported: false,
            stats: BenchStats::default(),
        }),
        error: None,
        stats: FrameStats::default(),
        last_frame: Instant::now(),
        accumulator_s: 0.0,
        tick: SimTick(0),
        frames_presented: 0,
        smoke_start: None,
        started: Instant::now(),
        screenshot_done: false,
    };
    tracing::info!(
        smoke_test,
        bench_render,
        tick_rate_hz = TICK_RATE_HZ,
        "starting claudeworld"
    );
    event_loop.run_app(&mut app).context("event loop failed")?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Height in metres of the highest non-air voxel in the column at world (x, z) metres.
fn terrain_top_m(world: &VoxelWorld, x_m: f64, z_m: f64) -> f64 {
    let bounds = world.bounds();
    let vx = (x_m / f64::from(VOXEL_SIZE_M)).floor() as i32;
    let vz = (z_m / f64::from(VOXEL_SIZE_M)).floor() as i32;
    for vy in (bounds.min.0.y..bounds.max.0.y).rev() {
        if !world.get(VoxelPos::new(vx, vy, vz)).is_air() {
            return f64::from(vy + 1) * f64::from(VOXEL_SIZE_M);
        }
    }
    f64::from(bounds.min.0.y) * f64::from(VOXEL_SIZE_M)
}

impl Game {
    /// Loads materials, generates the test scene and uploads it to the GPU.
    fn new(gpu: &GpuContext, opts: &Options) -> Result<Self> {
        let registry = MaterialRegistry::load_bundled().context("cannot load materials")?;
        let gen_start = Instant::now();
        let mut world = cw_worldgen::generate(&registry, SCENE_SEED, cw_worldgen::DEFAULT_SIZE_M)
            .context("cannot generate the test scene")?;
        let scene_gen_s = gen_start.elapsed().as_secs_f64();

        let mut settings = RenderSettings::default();
        if let Some(scale) = opts.render_scale {
            settings.render_scale = scale;
        }
        if let Some(view) = opts.view {
            settings.view_mode = view;
        }
        for (key, value) in &opts.overrides {
            if !apply_setting(&mut settings, key, *value) {
                tracing::warn!(key, "unknown --set key");
            }
        }
        if let Some((az, el)) = opts.sun {
            settings.sun_azimuth_deg = az;
            settings.sun_elevation_deg = el;
        }
        let internal =
            Renderer::internal_size((gpu.config.width, gpu.config.height), settings.render_scale);
        let upload_start = Instant::now();
        let renderer = Renderer::new(
            &gpu.device,
            &gpu.queue,
            gpu.config.format,
            &mut world,
            &registry,
            internal,
        )
        .context("cannot create the renderer")?;
        let upload_s = upload_start.elapsed().as_secs_f64();

        let bounds = world.bounds();
        let size_m = (bounds.max.0 - bounds.min.0).as_dvec3() * f64::from(VOXEL_SIZE_M);
        let camera = match opts.camera {
            Some(c) => FlyCamera::new(DVec3::from_array(c.position_m), c.yaw_deg, c.pitch_deg),
            None => {
                let (cx, cz) = (size_m.x * 0.5, size_m.z * 0.5);
                let ground = terrain_top_m(&world, cx, cz).max(26.0);
                FlyCamera::new(
                    DVec3::new(cx, ground + START_HEIGHT_ABOVE_GROUND_M, cz),
                    30.0,
                    -20.0,
                )
            }
        };
        let ground = terrain_top_m(&world, camera.position_m.x, camera.position_m.z);
        tracing::info!(
            scene_gen_s = format!("{scene_gen_s:.3}"),
            upload_s = format!("{upload_s:.3}"),
            camera = ?camera.position_m,
            ground_below_camera_m = format!("{ground:.1}"),
            "scene ready"
        );
        let brush = Brush::new(&registry);
        let world_stats_initial = world.stats();
        Ok(Self {
            world,
            registry,
            renderer,
            camera,
            brush,
            settings,
            last_sync: SyncStats::default(),
            world_stats: world_stats_initial,
            world_stats_age: 0,
            stats_stale: false,
            debug_dig_pending: opts.debug_dig,
            scene_gen_s,
            upload_s,
        })
    }

    /// Dig (`left`) or place (`!left`) at the crosshair.
    fn edit(&mut self, left: bool) {
        let eye = self.camera.position_m;
        let forward = self.camera.forward();
        let Some(hit) = editing::pick(&self.world, &self.registry, eye, forward) else {
            return;
        };
        if left {
            editing::dig(&mut self.world, &hit, eye, forward, &self.brush);
        } else {
            editing::place(&mut self.world, &self.registry, &hit, &self.brush);
        }
    }
}

impl App {
    fn create_gfx(&self, event_loop: &ActiveEventLoop) -> Result<Gfx> {
        let attrs = Window::default_attributes()
            .with_title("Claudeworld")
            .with_inner_size(LogicalSize::new(1600.0, 900.0))
            .with_resizable(true);
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .context("cannot create window")?,
        );
        let size = window.inner_size();
        let gpu = pollster::block_on(GpuContext::new(
            window.clone(),
            size.width,
            size.height,
            GpuConfig {
                vsync: !self.opts.bench_render,
                optional_features: wgpu::Features::TIMESTAMP_QUERY,
                max_buffer_limits: true,
            },
        ))
        .context("cannot initialise GPU")?;

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            &gpu.device,
            gpu.config.format,
            egui_wgpu::RendererOptions::default(),
        );
        Ok(Gfx {
            window,
            gpu,
            egui_ctx,
            egui_state,
            egui_renderer,
            offscreen: None,
        })
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: anyhow::Error) {
        self.error = Some(error);
        event_loop.exit();
    }

    fn set_grab(&mut self, on: bool) {
        let Some(gfx) = self.gfx.as_ref() else { return };
        if on {
            let result = gfx
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| gfx.window.set_cursor_grab(CursorGrabMode::Confined));
            if let Err(e) = result {
                tracing::warn!(error = %e, "cannot grab the cursor");
                return;
            }
            gfx.window.set_cursor_visible(false);
        } else {
            let _ = gfx.window.set_cursor_grab(CursorGrabMode::None);
            gfx.window.set_cursor_visible(true);
        }
        self.grabbed = on;
        self.input.left_held = false;
        self.input.right_held = false;
    }

    /// Advances the simulation by one fixed step.
    fn sim_tick(&mut self) {
        self.tick = self.tick.next();
    }

    /// Runs as many fixed simulation steps as the elapsed time requires, capped per frame.
    fn advance_simulation(&mut self, dt_s: f64) {
        self.accumulator_s += dt_s;
        let mut ticks = 0;
        while self.accumulator_s >= TICK_DT_S && ticks < MAX_TICKS_PER_FRAME {
            self.sim_tick();
            self.accumulator_s -= TICK_DT_S;
            ticks += 1;
        }
        if ticks == MAX_TICKS_PER_FRAME {
            // Fell behind: drop the backlog rather than spiralling.
            self.accumulator_s = self.accumulator_s.min(TICK_DT_S);
        }
    }

    fn move_input(&self) -> MoveInput {
        let k = &self.input.keys;
        MoveInput {
            forward: k.contains(&KeyCode::KeyW),
            back: k.contains(&KeyCode::KeyS),
            left: k.contains(&KeyCode::KeyA),
            right: k.contains(&KeyCode::KeyD),
            up: k.contains(&KeyCode::Space),
            down: k.contains(&KeyCode::ShiftLeft) || k.contains(&KeyCode::ShiftRight),
            boost: k.contains(&KeyCode::ControlLeft) || k.contains(&KeyCode::ControlRight),
        }
    }

    fn draw(&mut self, event_loop: &ActiveEventLoop) {
        let frame_start = Instant::now();
        let dt_s = frame_start.duration_since(self.last_frame).as_secs_f64();
        self.last_frame = frame_start;
        self.stats.record(dt_s);
        self.advance_simulation(dt_s);

        if self.opts.smoke_test && self.started.elapsed() > SMOKE_TEST_TIMEOUT {
            self.fail(
                event_loop,
                anyhow!("smoke test timed out before rendering enough frames"),
            );
            return;
        }
        match self.draw_frame(dt_s) {
            Ok(true) => {
                self.frames_presented += 1;
                if self.opts.smoke_test {
                    self.smoke_progress(event_loop);
                }
                if self.screenshot_done {
                    event_loop.exit();
                }
                if self.bench.is_some() {
                    self.bench_progress(event_loop, dt_s, frame_start);
                }
            }
            Ok(false) => {}
            Err(e) => self.fail(event_loop, e),
        }
    }

    /// Updates the player, uploads edits and renders one frame. Returns whether a frame was
    /// presented.
    fn draw_frame(&mut self, dt_s: f64) -> Result<bool> {
        let (fps, frame_ms, tick) = (self.stats.fps(), self.stats.frame_ms(), self.tick.0);
        let move_input = self.move_input();
        let grabbed = self.grabbed;
        let bench_frame = self.bench.as_ref().map(|b| b.frame);
        let (Some(gfx), Some(game)) = (self.gfx.as_mut(), self.game.as_mut()) else {
            return Ok(false);
        };

        // Player and editing.
        if let Some(frame) = bench_frame {
            let bounds = game.world.bounds();
            let half = f64::from(bounds.max.0.x - bounds.min.0.x) * f64::from(VOXEL_SIZE_M) * 0.5;
            let centre = (
                f64::from(bounds.max.0.x + bounds.min.0.x) * 0.5 * f64::from(VOXEL_SIZE_M),
                f64::from(bounds.max.0.z + bounds.min.0.z) * 0.5 * f64::from(VOXEL_SIZE_M),
            );
            let world = &game.world;
            let (pos, yaw, pitch) =
                bench::camera_pose(frame.saturating_sub(WARMUP_FRAMES), centre, half, |x, z| {
                    terrain_top_m(world, x, z)
                });
            game.camera = FlyCamera {
                position_m: pos,
                yaw: yaw.to_radians(),
                pitch: pitch.to_radians(),
                ..game.camera
            };
        } else if grabbed {
            let (dx, dy) = std::mem::take(&mut self.input.mouse_delta);
            game.camera.look(dx, dy);
            game.camera
                .scroll_speed(std::mem::take(&mut self.input.wheel_notches));
            game.camera.update(move_input, dt_s);
            if self.input.left_held || self.input.right_held {
                self.input.edit_cooldown_s -= dt_s as f32;
                if self.input.edit_cooldown_s <= 0.0 {
                    self.input.edit_cooldown_s = EDIT_REPEAT_S;
                    if self.input.left_held {
                        game.edit(true);
                    }
                    if self.input.right_held {
                        game.edit(false);
                    }
                }
            }
        } else {
            self.input.mouse_delta = (0.0, 0.0);
            self.input.wheel_notches = 0.0;
        }
        if game.debug_dig_pending {
            game.debug_dig_pending = false;
            let eye = game.camera.position_m;
            let forward = game.camera.forward();
            if let Some(hit) = editing::pick(&game.world, &game.registry, eye, forward) {
                let brush = Brush {
                    radius_m: DEBUG_DIG_RADIUS_M,
                    ..game.brush.clone()
                };
                let changed = editing::dig(&mut game.world, &hit, eye, forward, &brush);
                tracing::info!(changed_voxels = changed, "debug dig");
            }
        }
        game.last_sync = game.renderer.sync_world(&gfx.gpu.queue, &mut game.world);

        // Debug UI.
        let looked_at = editing::pick(
            &game.world,
            &game.registry,
            game.camera.position_m,
            game.camera.forward(),
        );
        let looked_at_text = looked_at.map_or_else(
            || "nothing in range".to_owned(),
            |hit| {
                let name = game
                    .registry
                    .get(game.world.get(hit.voxel).material())
                    .map_or("?", |m| m.display_name.as_str());
                format!(
                    "{name} at ({}, {}, {}), {:.1} m",
                    hit.voxel.0.x, hit.voxel.0.y, hit.voxel.0.z, hit.distance_m
                )
            },
        );
        game.world_stats_age += 1;
        game.stats_stale |= game.last_sync.bricks_examined > 0;
        if game.world_stats_age >= WORLD_STATS_INTERVAL_FRAMES && game.stats_stale {
            game.world_stats_age = 0;
            game.stats_stale = false;
            game.world_stats = game.world.stats();
        }
        let world_stats = game.world_stats;
        let gpu_timings = game.renderer.gpu_timings();
        let palette_names: Vec<String> = game
            .brush
            .palette
            .iter()
            .map(|&id| {
                game.registry
                    .get(id)
                    .map_or_else(|| "?".to_owned(), |m| m.display_name.clone())
            })
            .collect();
        let adapter = gfx.gpu.adapter_info();
        let input = gfx.egui_state.take_egui_input(&gfx.window);
        let output = gfx.egui_ctx.run_ui(input, |ui| {
            let ctx = ui.ctx().clone();
            draw_crosshair(&ctx);
            egui::Window::new("Debug")
                .resizable(false)
                .show(&ctx, |ui| {
                    ui.label(format!("FPS: {fps:.0}   frame {frame_ms:.2} ms"));
                    match gpu_timings {
                        Some(t) => ui.label(format!(
                            "GPU: {:.2} ms (rays {:.2}, shadow {:.2}, light {:.2}, taa {:.2})",
                            t.total_ms, t.primary_ms, t.shadow_ms, t.lighting_ms, t.taa_ms
                        )),
                        None => ui.label("GPU: n/a (no timestamp queries)"),
                    };
                    ui.label(format!(
                        "Sim tick: {tick}   {} ({:?})",
                        adapter.name, adapter.backend
                    ));
                    ui.separator();
                    let p = game.camera.position_m;
                    ui.label(format!("Camera: {:.1}, {:.1}, {:.1} m", p.x, p.y, p.z));
                    ui.label(format!(
                        "Speed: {:.1} m/s   {}",
                        game.camera.speed_m_s(),
                        if grabbed {
                            "mouse grabbed (Tab releases)"
                        } else {
                            "click to grab the mouse"
                        }
                    ));
                    ui.label(format!("Looking at: {looked_at_text}"));
                    ui.separator();
                    ui.label(format!(
                        "Brush: {} r = {:.2} m ([ ] size, 1-9 material)",
                        palette_names
                            .get(game.brush.selected)
                            .map_or("?", String::as_str),
                        game.brush.radius_m
                    ));
                    ui.horizontal_wrapped(|ui| {
                        for (i, name) in palette_names.iter().enumerate() {
                            if ui
                                .selectable_label(
                                    i == game.brush.selected,
                                    format!("{} {name}", i + 1),
                                )
                                .clicked()
                            {
                                game.brush.select(i);
                            }
                        }
                    });
                    ui.separator();
                    ui.add(
                        egui::Slider::new(&mut game.settings.render_scale, 0.25..=1.0)
                            .text("render scale"),
                    );
                    egui::ComboBox::from_label("view")
                        .selected_text(game.settings.view_mode.label())
                        .show_ui(ui, |ui| {
                            for mode in ViewMode::ALL {
                                ui.selectable_value(
                                    &mut game.settings.view_mode,
                                    mode,
                                    mode.label(),
                                );
                            }
                        });
                    ui.add(
                        egui::Slider::new(&mut game.settings.sun_azimuth_deg, 0.0..=360.0)
                            .text("sun azimuth"),
                    );
                    ui.add(
                        egui::Slider::new(&mut game.settings.sun_elevation_deg, 1.0..=90.0)
                            .text("sun elevation"),
                    );
                    ui.add(
                        egui::Slider::new(&mut game.settings.fov_y_deg, 40.0..=110.0).text("fov"),
                    );
                    ui.checkbox(&mut game.settings.taa, "TAA (temporal upscale)");
                    ui.add(
                        egui::Slider::new(&mut game.settings.taa_history_weight, 0.0..=0.98)
                            .text("TAA history"),
                    );
                    ui.checkbox(&mut game.settings.shadow_half_res, "half-res shadows");
                    ui.add(
                        egui::Slider::new(&mut game.settings.lod_distance_m, 24.0..=400.0)
                            .logarithmic(true)
                            .text("LOD distance (m)"),
                    );
                    ui.add(
                        egui::Slider::new(&mut game.settings.shadow_lod_distance_m, 16.0..=400.0)
                            .logarithmic(true)
                            .text("shadow LOD (m)"),
                    );
                    ui.add(egui::Slider::new(&mut game.settings.ao_strength, 0.0..=1.0).text("AO"));
                    ui.separator();
                    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
                    ui.label(format!(
                        "World: {} chunks, bricks u/p/d {}/{}/{}, {:.0} MiB RAM",
                        world_stats.chunks,
                        world_stats.bricks_by_kind[0],
                        world_stats.bricks_by_kind[1],
                        world_stats.bricks_by_kind[2],
                        mib(world_stats.memory_bytes as u64)
                    ));
                    let up = game.renderer.uploader();
                    ui.label(format!(
                        "GPU: {:.0} MiB, brick slots {} / {}",
                        mib(game.renderer.gpu_bytes()),
                        up.used_slots(),
                        up.pool_capacity()
                    ));
                    ui.label(format!(
                        "Last sync: {} bricks, {} slots, {} grid",
                        game.last_sync.bricks_examined,
                        game.last_sync.slots_written,
                        game.last_sync.grid_entries_written
                    ));
                });
        });
        gfx.egui_state
            .handle_platform_output(&gfx.window, output.platform_output);
        let paint_jobs = gfx
            .egui_ctx
            .tessellate(output.shapes, output.pixels_per_point);

        // Texture uploads must happen every frame, even when the frame is skipped, because
        // egui sends each texture update exactly once.
        for (id, delta) in &output.textures_delta.set {
            gfx.egui_renderer
                .update_texture(&gfx.gpu.device, &gfx.gpu.queue, *id, delta);
        }
        // Smoke test, benchmark and screenshot runs must work with no visible window (display
        // asleep, window hidden): when the surface is skipped they still render everything
        // into an offscreen target and only skip the present.
        let headless_ok =
            self.opts.smoke_test || self.opts.bench_render || self.opts.screenshot.is_some();
        let frame = match gfx.gpu.acquire_frame()? {
            Frame::Ready(frame) => Some(frame),
            Frame::Skip if headless_ok => None,
            Frame::Skip => {
                for id in &output.textures_delta.free {
                    gfx.egui_renderer.free_texture(id);
                }
                std::thread::sleep(Duration::from_millis(5));
                return Ok(false);
            }
        };

        let device = &gfx.gpu.device;
        let queue = &gfx.gpu.queue;
        let internal = Renderer::internal_size(
            (gfx.gpu.config.width, gfx.gpu.config.height),
            game.settings.render_scale,
        );
        game.renderer.resize(device, internal);
        game.renderer
            .set_output_size(device, (gfx.gpu.config.width, gfx.gpu.config.height));
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gfx.gpu.config.width, gfx.gpu.config.height],
            pixels_per_point: output.pixels_per_point,
        };
        let view = match frame.as_ref() {
            Some(f) => f
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default()),
            None => {
                let size = (gfx.gpu.config.width, gfx.gpu.config.height);
                if gfx.offscreen.as_ref().is_none_or(|(_, s)| *s != size) {
                    let texture = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("offscreen target"),
                        size: wgpu::Extent3d {
                            width: size.0,
                            height: size.1,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: gfx.gpu.config.format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    });
                    gfx.offscreen = Some((texture, size));
                }
                gfx.offscreen
                    .as_ref()
                    .map(|(t, _)| t.create_view(&wgpu::TextureViewDescriptor::default()))
                    .ok_or_else(|| anyhow!("offscreen target missing"))?
            }
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame encoder"),
        });
        let extra_buffers =
            gfx.egui_renderer
                .update_buffers(device, queue, &mut encoder, &paint_jobs, &screen);
        game.renderer.render(
            queue,
            &mut encoder,
            &view,
            &game.camera.view(),
            &game.settings,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = pass.forget_lifetime();
            gfx.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        queue.submit(extra_buffers.into_iter().chain(Some(encoder.finish())));
        game.renderer.end_frame(device);
        if let Some(frame) = frame {
            gfx.window.pre_present_notify();
            frame.present();
        }
        for id in &output.textures_delta.free {
            gfx.egui_renderer.free_texture(id);
        }

        if let Some(path) = self.opts.screenshot.clone()
            && self.frames_presented + 1
                >= self
                    .opts
                    .screenshot_after_frames
                    .unwrap_or(SCREENSHOT_FRAMES)
        {
            let (w, h, rgba) = game.renderer.read_lit_image_srgb8(device, queue);
            crate::png::write_rgba8(&path, w, h, &rgba)
                .with_context(|| format!("cannot write {}", path.display()))?;
            tracing::info!(path = %path.display(), width = w, height = h, "screenshot saved");
            self.screenshot_done = true;
            self.opts.screenshot = None;
        }
        if let Some(run) = self.bench.as_mut() {
            let timings = game.renderer.drain_gpu_timings();
            if run.frame >= WARMUP_FRAMES + 3 {
                for t in timings {
                    run.stats.gpu_ms.push(f64::from(t.total_ms));
                    run.stats.primary_ms.push(f64::from(t.primary_ms));
                    run.stats.shadow_ms.push(f64::from(t.shadow_ms));
                    run.stats.lighting_ms.push(f64::from(t.lighting_ms));
                    run.stats.taa_ms.push(f64::from(t.taa_ms));
                }
            }
        }
        Ok(true)
    }

    fn smoke_progress(&mut self, event_loop: &ActiveEventLoop) {
        // Timing starts at the first presented frame, which excludes window/GPU setup.
        let start = *self.smoke_start.get_or_insert_with(Instant::now);
        if self.frames_presented == SMOKE_TEST_FRAMES {
            let intervals = f64::from(self.frames_presented - 1).max(1.0);
            let avg_ms = start.elapsed().as_secs_f64() * 1000.0 / intervals;
            tracing::info!(
                frames = self.frames_presented,
                avg_frame_ms = format!("{avg_ms:.2}"),
                sim_ticks = self.tick.0,
                "smoke test finished"
            );
            event_loop.exit();
        }
    }

    fn bench_progress(&mut self, event_loop: &ActiveEventLoop, dt_s: f64, frame_start: Instant) {
        let cpu_ms = frame_start.elapsed().as_secs_f64() * 1000.0;
        let Some(run) = self.bench.as_mut() else {
            return;
        };
        run.frame += 1;
        if run.frame > WARMUP_FRAMES && run.frame <= WARMUP_FRAMES + BENCH_FRAMES {
            run.stats.frame_ms.push(dt_s * 1000.0);
            run.stats.cpu_ms.push(cpu_ms);
        }
        // A few extra frames let the last GPU timestamps arrive.
        if run.frame < WARMUP_FRAMES + BENCH_FRAMES + 6 {
            return;
        }
        run.reported = true;
        let (Some(gfx), Some(game)) = (self.gfx.as_ref(), self.game.as_ref()) else {
            event_loop.exit();
            return;
        };
        let fmt = |label: &str, s: Option<bench::Summary>| match s {
            Some(s) => println!(
                "{label}: avg {:.3} ms, p95 {:.3} ms ({} samples)",
                s.avg, s.p95, s.n
            ),
            None => println!("{label}: n/a"),
        };
        let (w, h) = game.renderer.internal_dimensions();
        println!("--- bench-render ---");
        println!(
            "adapter: {}, window {}x{}, internal {w}x{h} (render_scale {:.2})",
            gfx.gpu.adapter_info().name,
            gfx.gpu.config.width,
            gfx.gpu.config.height,
            game.settings.render_scale
        );
        fmt("frame interval", bench::summarize(&run.stats.frame_ms));
        fmt("cpu frame", bench::summarize(&run.stats.cpu_ms));
        fmt("gpu total", bench::summarize(&run.stats.gpu_ms));
        fmt("gpu primary rays", bench::summarize(&run.stats.primary_ms));
        fmt("gpu shadow", bench::summarize(&run.stats.shadow_ms));
        fmt("gpu lighting", bench::summarize(&run.stats.lighting_ms));
        fmt("gpu taa", bench::summarize(&run.stats.taa_ms));
        println!(
            "startup: scene gen {:.2} s, upload {:.2} s, GPU memory {:.0} MiB",
            game.scene_gen_s,
            game.upload_s,
            game.renderer.gpu_bytes() as f64 / (1024.0 * 1024.0)
        );
        event_loop.exit();
    }

    fn key_pressed(&mut self, event_loop: &ActiveEventLoop, key: KeyCode) {
        match key {
            KeyCode::Escape => event_loop.exit(),
            KeyCode::Tab => self.set_grab(false),
            _ if !self.grabbed => {}
            KeyCode::BracketLeft => {
                if let Some(g) = self.game.as_mut() {
                    g.brush.shrink();
                }
            }
            KeyCode::BracketRight => {
                if let Some(g) = self.game.as_mut() {
                    g.brush.grow();
                }
            }
            other => {
                let digit = match other {
                    KeyCode::Digit1 => Some(0),
                    KeyCode::Digit2 => Some(1),
                    KeyCode::Digit3 => Some(2),
                    KeyCode::Digit4 => Some(3),
                    KeyCode::Digit5 => Some(4),
                    KeyCode::Digit6 => Some(5),
                    KeyCode::Digit7 => Some(6),
                    KeyCode::Digit8 => Some(7),
                    KeyCode::Digit9 => Some(8),
                    _ => None,
                };
                if let (Some(i), Some(g)) = (digit, self.game.as_mut()) {
                    g.brush.select(i);
                }
            }
        }
    }
}

/// Draws a small cross at the centre of the screen.
fn draw_crosshair(ctx: &egui::Context) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("crosshair"),
    ));
    let c = ctx.content_rect().center();
    let arm = 7.0;
    for (stroke, extra) in [
        (egui::Stroke::new(3.0, egui::Color32::BLACK), 1.0),
        (egui::Stroke::new(1.0, egui::Color32::WHITE), 0.0),
    ] {
        painter.line_segment(
            [
                c - egui::vec2(arm + extra, 0.0),
                c + egui::vec2(arm + extra, 0.0),
            ],
            stroke,
        );
        painter.line_segment(
            [
                c - egui::vec2(0.0, arm + extra),
                c + egui::vec2(0.0, arm + extra),
            ],
            stroke,
        );
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let result = self.create_gfx(event_loop).and_then(|gfx| {
            let game = Game::new(&gfx.gpu, &self.opts)?;
            Ok((gfx, game))
        });
        match result {
            Ok((gfx, game)) => {
                self.last_frame = Instant::now();
                tracing::info!(
                    startup_s = format!("{:.2}", self.started.elapsed().as_secs_f64()),
                    "ready"
                );
                self.gfx = Some(gfx);
                self.game = Some(game);
            }
            Err(e) => self.fail(event_loop, e),
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let mut egui_wants_pointer = false;
        if let Some(gfx) = self.gfx.as_mut() {
            let _ = gfx.egui_state.on_window_event(&gfx.window, &event);
            egui_wants_pointer = gfx.egui_ctx.egui_wants_pointer_input();
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            self.input.keys.insert(code);
                            if !event.repeat {
                                self.key_pressed(event_loop, code);
                            }
                        }
                        ElementState::Released => {
                            self.input.keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                if !self.grabbed {
                    if pressed && button == MouseButton::Left && !egui_wants_pointer {
                        self.set_grab(true);
                    }
                    return;
                }
                match button {
                    MouseButton::Left => self.input.left_held = pressed,
                    MouseButton::Right => self.input.right_held = pressed,
                    _ => return,
                }
                if pressed {
                    // The first edit happens immediately, repeats follow while held.
                    self.input.edit_cooldown_s = EDIT_REPEAT_S;
                    if let Some(game) = self.game.as_mut() {
                        game.edit(button == MouseButton::Left);
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } if self.grabbed => {
                self.input.wheel_notches += match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                };
            }
            WindowEvent::Focused(false) => {
                self.set_grab(false);
                self.input.keys.clear();
            }
            WindowEvent::Resized(size) => {
                if let Some(gfx) = self.gfx.as_mut() {
                    gfx.gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => self.draw(event_loop),
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event
            && self.grabbed
        {
            self.input.mouse_delta.0 += delta.0 as f32;
            self.input.mouse_delta.1 += delta.1 as f32;
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gfx) = self.gfx.as_ref() {
            gfx.window.request_redraw();
        }
    }
}
