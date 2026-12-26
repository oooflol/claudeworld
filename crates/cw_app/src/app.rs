//! The winit application: window lifecycle, input, fixed-timestep simulation, editing and
//! rendering.

use crate::audio::{Cue, GameAudio, MUTE_ENV, Outdoors};
use crate::bench::{
    self, BENCH_FRAMES, BenchStats, FramePhases, FrameSample, PerfSpan, PerfWindow, WARMUP_FRAMES,
};
use crate::camera::{FlyCamera, MoveInput};
use crate::dyn_demo::DynDemo;
use crate::editing::{self, Brush};
use crate::gpu_bench::{GPU_WARMUP_FRAMES, GpuBench, report_line, sample_lines};
use crate::lab::{self, LabState};
use crate::lab_reload;
use crate::render_backend::{BackendInfo, RenderBackend, RendererKind};
use crate::sim_animals::{self, AnimalsTool};
use crate::sim_atmos::{self, AtmosTool};
use crate::sim_climate::{self, ClimateTool};
use crate::sim_erosion::{self, Trench};
use crate::sim_fluid3d::{self, FluidTool};
use crate::sim_granular::{self, DemoFrame, GranularTool};
use crate::sim_host::{Lease, SimHost};
use crate::sim_hydro::{self, HydroTool};
use crate::sim_industry::{self, IndustryTool};
use crate::sim_plants::{self, PlantsTool};
use crate::sim_structural::{self, COLLAPSE_DEMO_KEY, COLLAPSE_DIG_KEY, CollapseDemo};
use crate::stats::FrameStats;
use crate::survival::{self, PlayerTool, SharedPlayer};
use crate::world::{self, Flight, WorldSetup};
use anyhow::{Context, Result, anyhow, bail};
use cw_core::consts::{CHUNK_SIZE, TICK_RATE_HZ, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::DVec3;
use cw_data::{MaterialRegistry, PlantRegistry};
use cw_gpu::{Frame, GpuConfig, GpuContext};
use cw_render::{DynamicBox, RenderSettings, Renderer, SyncStats, ViewMode, WindowConfig};
use cw_render_smooth::{MesherKind, TreeDetailTier};
use cw_sim::{SimEvent, VoxelBox};
use cw_stream::{StreamConfig, Streamer};
use cw_voxel::{UnloadedPolicy, VoxelBounds, VoxelWorld};
use cw_worldgen::WorldConfig;
use std::collections::HashSet;
use std::path::PathBuf;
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
/// Default `--renderer smooth` voxel streaming radius, in metres (the voxel renderer keeps
/// the streamer's own default). Level of detail 3 covers the outer 32 m (plus the unload
/// hysteresis), and the far clipmap takes over beyond. On a wide elevated vista R7 Stage 1 at
/// 144 m costs about 1.1 ms of GPU time over the 96 m before it; 160 m was over the 1.5 ms budget
/// (see the cw_app README).
const SMOOTH_STREAM_RADIUS_M: f32 = 144.0;
/// Radius (m) the hydro and climate windows are sized for with the smooth renderer's default
/// streaming radius (the smooth radius before R7, so the simulated area is unchanged).
const SMOOTH_SIM_WINDOW_RADIUS_M: f32 = 96.0;

/// Brush radius of `--debug-dig`, in metres.
const DEBUG_DIG_RADIUS_M: f32 = 2.5;
/// Distance ahead of the camera at which the dynamic box demo is anchored, in metres.
const DYN_DEMO_AHEAD_M: f64 = 12.0;
/// Camera height above the terrain for the default start pose, in metres.
const START_HEIGHT_ABOVE_GROUND_M: f64 = 18.0;
/// Time per frame the renderer may spend uploading streamed chunks (the whole sync call, also
/// after frames that went without the world).
const SYNC_BUDGET: Duration = Duration::from_millis(4);
/// Sync budget of a scripted run (screenshot, benchmark) until the world first settled: nobody
/// watches those frames, and the measured ones should start from a fully meshed view.
const SCRIPTED_SETTLE_SYNC_BUDGET: Duration = Duration::from_millis(50);
/// Frames with nothing left to stream or upload before a world screenshot is taken.
const SETTLE_FRAMES: u32 = 30;
/// Frames past the requested one after which a world screenshot (and with streaming done, a
/// scripted demo) no longer waits for the edits of the simulation to stop (a storm with erosion
/// keeps chunks dirty); streaming must still be done.
const SETTLE_TIMEOUT_FRAMES: u32 = 300;
/// Frames averaged for the GPU timings logged next to a screenshot.
const SCREENSHOT_TIMING_FRAMES: usize = 60;
/// Frames with nothing left to stream before the world benchmark flight starts.
const PRELOAD_IDLE_FRAMES: u32 = 60;
/// Give up preloading the surroundings of the flight start after this long.
const PRELOAD_TIMEOUT: Duration = Duration::from_secs(240);
/// Frames of hovering at the end of the world benchmark flight.
const HOVER_FRAMES: u32 = 60;
/// World flight: the meshing backlog and the holes near the camera are sampled every this many
/// frames.
const FLIGHT_SAMPLE_FRAMES: u32 = 30;
/// World flight: a chunk without any mesh waiting within this horizontal distance of the camera
/// counts as a hole (the level-of-detail 0 ring).
const FLIGHT_HOLE_RADIUS_M: f64 = 32.0;
/// Window margin beyond the unload distance, in metres (the window moves in 12.8 m steps).
const WINDOW_MARGIN_M: f32 = 16.0;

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
    /// Render the settled view offscreen and report GPU pass timings (p50 / p95).
    pub bench_gpu_headless: bool,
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
    /// `--stream key=value` streaming overrides (see `apply_stream_setting`).
    pub stream_overrides: Vec<(String, f32)>,
    /// Frames to render before `--screenshot` saves the image.
    pub screenshot_after_frames: Option<u32>,
    /// Dig a sphere at the crosshair on the first frame.
    pub debug_dig: bool,
    /// Save the rendered image to this PNG after a few frames and exit.
    pub screenshot: Option<std::path::PathBuf>,
    /// Save directory of the persistent world (default `saves/default`).
    pub world_dir: Option<PathBuf>,
    /// Seed of a new world (ignored when the world already exists).
    pub seed: Option<u64>,
    /// Run the M1 test scene instead of a persistent world.
    pub test_scene: bool,
    /// Run the flora and fauna lab (a small fast-loading diorama, nothing is saved).
    pub lab: bool,
    /// Lab camera preset 1 to 4 to start in.
    pub lab_preset: Option<u8>,
    /// With `--screenshot`: also save the hydro minimap here.
    pub hydro_png: Option<PathBuf>,
    /// With `--screenshot`: also save the atmosphere slice here.
    pub atmos_png: Option<PathBuf>,
    /// Output directory of the M5 demos (`--demo-out`).
    pub demo_out: Option<PathBuf>,
    /// Start in survival mode (a body with gravity and collision) instead of the free camera.
    pub survival: bool,
    /// Drive the player from a script (`cw_game::PlayerScript`, ticks counted from the first tick
    /// the body is not waiting for the world) instead of the keys.
    pub player_script: Option<PathBuf>,
    /// Never open the audio device (`--mute`).
    pub mute: bool,
    /// Renderer backend (`--renderer`).
    pub renderer: RendererKind,
    /// Mesher of the smooth renderer (`--mesher`).
    pub mesher: MesherKind,
    /// Botanical tree detail of the smooth renderer (`--tree-tier`).
    pub tree_tier: cw_render_smooth::TreeDetailTier,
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
    /// Shared with the simulation, which owns the world: reach the world with `sim.lease()`.
    registry: Arc<MaterialRegistry>,
    renderer: RenderBackend,
    camera: FlyCamera,
    /// The player body and its mode; the camera follows its eye in survival mode.
    player: SharedPlayer,
    brush: Brush,
    settings: RenderSettings,
    last_sync: SyncStats,
    /// Cached `WorldStats` (a full scan is too slow to run every frame) and its age in frames.
    world_stats: cw_voxel::WorldStats,
    world_stats_age: u32,
    /// What the crosshair was on at the last frame that had the world, for the debug window.
    looked_at_text: String,
    stats_stale: bool,
    debug_dig_pending: bool,
    /// Frames since `--debug-dig` dug (so a screenshot can wait for the upload to settle).
    frames_since_dig: Option<u32>,
    scene_gen_s: f64,
    upload_s: f64,
    /// The persistent streamed world (`None` for the test scene).
    session: Option<Session>,
    /// The simulation, the world it owns and its real-time controls.
    sim: Arc<SimHost>,
    /// Pour tool, grain drawing and the scripted granular scenes.
    granular: GranularTool,
    /// `--set dyn_demo=N`: the scripted box swarm (created at the first frame, near the camera).
    dyn_demo: Option<DynDemo>,
    /// Box count of the demo (0 = off, `usize::MAX` = default count).
    dyn_demo_count: usize,
    /// Seconds of demo time (advances with the frame time).
    dyn_demo_time_s: f64,
    dyn_boxes: Vec<DynamicBox>,
    /// Proxies of the trees beyond the loaded chunks (persistent worlds only).
    far_trees: crate::far_trees::FarTrees,
    /// Instanced trees of the smooth renderer (world mode with `--renderer smooth`).
    smooth_trees: crate::smooth_trees::SmoothTreeFeed,
    /// `--set collapse_demo=N`: the scripted cliff collapse.
    collapse_demo: Option<CollapseDemo>,
    /// `--set fell_demo=N`: the scripted felling in the Lab (ADR 0009).
    fell_demo: Option<crate::fell_demo::FellDemo>,
    /// `--set trench_at=N`: the scripted trench of the diversion demo.
    trench: Option<Trench>,
    /// The climate (persistent worlds only).
    climate: Option<ClimateTool>,
    /// Feeds the climate's cloud water to the smooth renderer's clouds.
    cloud_bridge: crate::cloud_weather::CloudWeatherBridge,
    /// `--set` and debug panel overrides of the weather and season the renderer draws.
    weather_bridge: crate::weather::WeatherBridge,
    /// The sun of the climate's day, unless it is pinned.
    day_sun: crate::day_sun::DaySun,
    /// The plants and the soil nutrients.
    plants: Option<PlantsTool>,
    /// The animals (they graze the plants, so they exist only with them).
    animals: Option<AnimalsTool>,
    /// Saves the two (a world with a directory only).
    nature: Option<crate::nature::NatureSaver>,
    /// The industry: machines, pipes and tanks (its soot goes to the plants).
    industry: Option<IndustryTool>,
    /// Building and working the machines (`N`, `E`, `O`, `J`), and how they look.
    build: crate::machine_build::BuildTool,
    machine_visuals: crate::machine_visuals::MachineVisuals,
    /// `--set industry_world_demo=1`: the scripted works.
    industry_demo: Option<crate::industry_demo::IndustryDemo>,
    /// `--set hearth_demo=1`: the scripted hut with a fire.
    hearth_demo: Option<crate::hearth_demo::HearthDemo>,
    /// The hydro window (persistent worlds only).
    hydro: Option<HydroTool>,
    /// The atmosphere window (persistent worlds only).
    atmos: Option<AtmosTool>,
    /// The voxel water and its scripted cave.
    fluid: Option<FluidTool>,
    /// `--set m5_demo=N`: the scripted M5 demo (cave, grove, melt).
    demo: Option<crate::m5_demo::M5Demo>,
    /// `--set m6_demo=N`: the scripted M6 demo (survival loop, sealed shelter, fire and cold).
    demo6: Option<crate::m6_demo::M6Demo>,
    /// Scratch for the structural subsystem's boxes.
    body_boxes: Vec<cw_sim_structural::BodyBox>,
    /// Which proxy draws each rigid body (smooth renderer, ADR 0009).
    proxies: Option<crate::body_proxies::ProxyResolver>,
    /// The resolver's events (`KeepBody`) waiting for a frame with the world.
    proxy_events: Vec<SimEvent>,
    /// The Lab's standing trees and their fell targets.
    lab_trees: Vec<cw_render_smooth::SmoothTreeInstance>,
    lab_targets: Vec<crate::smooth_trees::FellTarget>,
    /// Revision of the felled trees that the standing trees were last drawn for, and of the
    /// tree feed the fell targets were taken from.
    felled_drawn: u64,
    standing_rev: Option<u64>,
    /// Where the physical props were last gathered (world mode, smooth renderer).
    props_at: Option<DVec3>,
    /// `--lab`: presets, clock, reload and the Lab panel.
    lab: Option<LabState>,
    /// `--lab`: the Micro-Voxel Workbench (ADR 0010).
    workbench: Option<crate::workbench::WorkbenchTool>,
    /// The player lantern, the workbench lamp and the demo lanterns.
    night_lights: crate::night_lights::NightLights,
    /// Compiled micro-components placed in the world (R8 Stage 1).
    micro: crate::micro_world::MicroWorldTool,
    /// The in-world sculpting workspace (`Z`).
    sculpt: crate::micro_sculpt::SculptTool,
    /// Stringing wires between the components (`K`) and flipping switches (`U`).
    wiring: crate::micro_wiring::WiringTool,
    /// The line under the crosshair.
    prompt: crate::crosshair::Prompt,
    /// Harvests of the understory and their save (R8 stage 3).
    understory: crate::understory::UnderstoryTool,
    /// Everything that sounds.
    audio: GameAudio,
    /// What the debug brush did, until it is played.
    brush_cues: Vec<Cue>,
    /// "Place in World" was clicked: placed at the crosshair in the next frame with the world.
    micro_place_requested: bool,
    /// The GPU simulation ticks (hydro, atmosphere) waiting to be submitted after a frame.
    sim_gpu: cw_gpu::SimSubmitQueue,
    /// Estimated GPU milliseconds of simulation work submitted after each frame.
    sim_gpu_budget_ms: f32,
    /// Simulation work waiting this long is submitted after the next frame whatever the budget.
    sim_gpu_max_age: Duration,
}

/// Camera movement that gathers the physical props near it again, metres.
const PROP_RESCAN_M: f64 = 24.0;

/// A persistent world: its save, plan and streamer.
struct Session {
    streamer: Streamer,
    setup: WorldSetup,
    flight: Flight,
    /// Consecutive frames with nothing left to stream or upload.
    idle_frames: u32,
    /// Consecutive frames with nothing left to stream (simulation edits may still be pending).
    loaded_frames: u32,
    /// The world was settled at least once (see [`Session::settled`]).
    settled_once: bool,
}

impl Session {
    /// Whether scripted demos may start: nothing left to stream or upload for
    /// [`SETTLE_FRAMES`] frames, or streaming done for [`SETTLE_TIMEOUT_FRAMES`] frames while the
    /// simulation keeps editing chunks (erosion never lets the world go quiet).
    fn settled(&self) -> bool {
        self.idle_frames >= SETTLE_FRAMES || self.loaded_frames >= SETTLE_TIMEOUT_FRAMES
    }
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
    /// World flight: frames since the flight started; `None` while the surroundings of the
    /// start are still streaming in.
    flight_frame: Option<u32>,
    preload_started: Instant,
    preload_s: f64,
    flight_started: Option<Instant>,
    inserted_at_start: u64,
    unloaded_at_start: u64,
    /// Smooth renderer meshing jobs when the flight started.
    jobs_at_start: u64,
    /// Meshing backlog and near holes ([`FLIGHT_HOLE_RADIUS_M`]) sampled every
    /// [`FLIGHT_SAMPLE_FRAMES`] flight frames.
    backlog_samples: Vec<f64>,
    hole_samples: Vec<f64>,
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
    /// CPU phase timings of the last frame.
    phases: FramePhases,
    /// Throughput over the last few seconds (the periodic `perf window` log).
    perf: PerfWindow,
    /// `--set perf_from_tick` / `perf_to_tick`: the measured span, if asked for.
    span: Option<PerfSpan>,
    /// Frames in a row that went without the world (a tick was in flight, see
    /// `SimHost::try_lease`).
    world_skip_run: u32,
    /// The last frame went to the offscreen target (no drawable).
    offscreen_frame: bool,
    /// `--set fps_cap`: minimum time between the starts of two frames.
    frame_interval: Option<Duration>,
    last_frame: Instant,
    frames_presented: u32,
    smoke_start: Option<Instant>,
    started: Instant,
    screenshot_done: bool,
    /// The scripted M5 demo has finished.
    demo_done: bool,
    /// The controls card is open.
    controls_open: bool,
    /// The inventory and crafting panels are open.
    pack_open: bool,
    /// The debug windows are shown or hidden (`None`: shown in fly mode only).
    debug_open: Option<bool>,
    /// The buttons of the controls card.
    resume_requested: bool,
    quit_requested: bool,
    /// GPU pass timings of the most recent frames while waiting for a screenshot.
    recent_gpu: std::collections::VecDeque<cw_render::GpuTimings>,
    /// Progress of `--bench-gpu-headless`.
    gpu_bench: Option<GpuBench>,
}

/// Chunks with mixed content per surface-tier column (a thin shell: soil, strata boundaries).
const MIXED_CHUNKS_PER_SURFACE_COLUMN: f32 = 3.0;
/// Chunks with mixed content per near-tier column (the shell reaches 32 m down through strata).
const MIXED_CHUNKS_PER_NEAR_COLUMN: f32 = 6.0;
/// Mixed chunks of the camera box (caves, ore) and of everything the estimate misses.
const MIXED_CHUNKS_BOX: f32 = 8_000.0;
/// Safety factor on the estimated number of mixed chunks (rugged terrain, caves).
const MIXED_CHUNKS_HEADROOM: f32 = 2.0;
/// Brick pool slots per estimated mixed chunk (the estimate already carries 2x headroom; the bench
/// flight uses 7 to 17 slots per loaded mixed chunk and about a seventh of the estimated chunks; a chunk
/// can hold up to 64).
const SLOTS_PER_MIXED_CHUNK: f32 = 8.0;

/// Renderer capacities for the streaming window, sized from the stream configuration instead of
/// a fixed worst case: the mixed chunks of both tiers and the camera box, with headroom, and a
/// brick pool slot budget per mixed chunk. (Exhausting them drops bricks, which the renderer
/// reports in its sync statistics.)
fn window_config(dims: cw_core::glam::UVec3, cfg: &StreamConfig) -> WindowConfig {
    let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
    let disc = |r_m: f32| std::f32::consts::PI * (r_m / chunk_m).powi(2);
    let surface = disc(cfg.horizontal_radius_m + cfg.unload_hysteresis_m);
    let near = disc(cfg.near_radius_m + cfg.unload_hysteresis_m);
    let mixed = (surface * MIXED_CHUNKS_PER_SURFACE_COLUMN
        + near * MIXED_CHUNKS_PER_NEAR_COLUMN
        + MIXED_CHUNKS_BOX)
        * MIXED_CHUNKS_HEADROOM;
    let mut window = WindowConfig::streaming(dims);
    window.max_blocks = (mixed as u32).min(window.max_blocks);
    window.max_slots = ((mixed * SLOTS_PER_MIXED_CHUNK) as u32).min(window.max_slots);
    window
}

/// Applies one `--stream key=value` override to the streaming configuration. Returns whether
/// the key is known.
fn apply_stream_setting(cfg: &mut StreamConfig, key: &str, value: f32) -> bool {
    match key {
        "radius" => cfg.horizontal_radius_m = value,
        "near_radius" => cfg.near_radius_m = value,
        "surface_below" => cfg.surface_shell_below_m = value,
        "near_below" => cfg.shell_below_surface_m = value,
        "above" => cfg.shell_above_surface_m = value,
        "box" => cfg.camera_box_half_m = value,
        "hysteresis" => cfg.unload_hysteresis_m = value,
        "in_flight" => cfg.max_in_flight = value as usize,
        "workers" => cfg.worker_threads = value as usize,
        "insert_budget_ms" => cfg.insert_budget_ms = value,
        _ => return false,
    }
    true
}

/// `--set far_trees=0|1` switches the distant tree proxies off or on (default on).
const FAR_TREES_KEY: &str = "far_trees";

/// `--set` key that turns on the dynamic box demo (value = box count, 1 = default count).
const DYN_DEMO_KEY: &str = "dyn_demo";

/// Box count requested by `--set dyn_demo=N` (0 = off, `usize::MAX` = the default count).
fn dyn_demo_count(opts: &Options) -> usize {
    opts.overrides
        .iter()
        .rev()
        .find(|(k, _)| k == DYN_DEMO_KEY)
        .map_or(0, |(_, v)| {
            if *v < 0.5 {
                0
            } else if *v < 1.5 {
                usize::MAX
            } else {
                *v as usize
            }
        })
}

/// `--set taa_fused=1` enables the single-pass compute resolve + CAS (and storage surface).
const TAA_FUSED_KEY: &str = "taa_fused";

/// Whether the fused compute resolve was requested via `--set taa_fused=1`.
fn taa_fused(opts: &Options) -> bool {
    opts.overrides
        .iter()
        .rev()
        .find(|(k, _)| k == TAA_FUSED_KEY)
        .is_some_and(|(_, v)| *v > 0.5)
}

/// Where the Lab workbench lamp stands on the bench pad (voxels from its minimum corner, x z),
/// clear of the machines.
const LAB_LAMP_PAD_VOXEL: (i32, i32) = (60, 34);

/// `--set` keys of the sun's elevation and azimuth (degrees; like `--sun`, they win over a lab
/// preset's sun).
const SUN_ELEVATION_KEY: &str = "sun_elevation";
/// See [`SUN_ELEVATION_KEY`].
const SUN_AZIMUTH_KEY: &str = "sun_azimuth";

/// Whether the command line puts the sun somewhere (then the climate's clock does not move it).
fn sun_is_pinned(opts: &Options) -> bool {
    let is_sun = |key: &str| key == SUN_ELEVATION_KEY || key == SUN_AZIMUTH_KEY;
    opts.sun.is_some() || opts.overrides.iter().any(|(key, _)| is_sun(key))
}

/// Re-applies the `--set` sun overrides (after a lab preset has set its own sun).
fn apply_sun_overrides(settings: &mut RenderSettings, overrides: &[(String, f32)]) {
    for (key, value) in overrides {
        if key == SUN_ELEVATION_KEY || key == SUN_AZIMUTH_KEY {
            apply_setting(settings, key, *value);
        }
    }
}

/// Applies one `--set key=value` override to the render settings. Returns whether the key is
/// known. Booleans are 0 or 1.
fn apply_setting(settings: &mut RenderSettings, key: &str, value: f32) -> bool {
    match key {
        "lod" => settings.lod_distance_m = value,
        "lod_fade" => settings.lod_fade_m = value,
        "lod_mid" => settings.lod_mid_distance_m = value,
        "lod_mid_fade" => settings.lod_mid_fade_m = value,
        "shadow_lod" => settings.shadow_lod_distance_m = value,
        "taa" => settings.taa = value > 0.5,
        "taa_history" => settings.taa_history_weight = value,
        TAA_FUSED_KEY => settings.taa_fused = value > 0.5,
        "render_scale" => settings.render_scale = value.clamp(0.25, 1.0),
        "shadow_half" => settings.shadow_half_res = value > 0.5,
        "checker" => settings.checkerboard = value > 0.5,
        "ao" => settings.ao_strength = value,
        "ambient" => settings.ambient = value,
        "exposure" => settings.exposure = value,
        "sun_intensity" => settings.sun_intensity = value,
        SUN_ELEVATION_KEY => settings.sun_elevation_deg = value.clamp(-90.0, 90.0),
        SUN_AZIMUTH_KEY => settings.sun_azimuth_deg = value.rem_euclid(360.0),
        "fog" => settings.fog_density_per_m = value,
        "water" => settings.water = value > 0.5,
        "look_mode" => settings.look_mode = value.max(0.0) as u32,
        "micro_voxels" => settings.micro_voxels = value > 0.5,
        "smoke" => settings.smoke = value > 0.5,
        "smoke_phases" => settings.smoke_sweep_phases = value.max(1.0) as u32,
        _ => return false,
    }
    true
}

/// `--set` key: 1 runs the simulation on its own thread, 0 on the main thread. Without it the
/// thread is used in interactive play and not in scripted runs (demos, benchmarks, screenshots,
/// smoke tests), which need the world every frame.
const SIM_THREAD_KEY: &str = "sim_thread";
/// `--set` keys of the scripted scenes that edit the world from the frame.
const SCRIPTED_KEYS: [&str; 8] = [
    "fell_demo",
    "m6_demo",
    "dyn_demo",
    "collapse_demo",
    "trench_at",
    "granular_demo",
    "m5_demo",
    "cave_at",
];

/// Whether the simulation runs on its own thread (see [`SIM_THREAD_KEY`]).
fn use_sim_thread(opts: &Options) -> bool {
    if let Some(&(_, v)) = opts
        .overrides
        .iter()
        .rev()
        .find(|(k, _)| k == SIM_THREAD_KEY)
    {
        return v >= 0.5;
    }
    !is_scripted(opts)
}

/// Whether this is a scripted run (smoke test, benchmark, screenshot, debug dig, scripted
/// demo) rather than interactive play.
fn is_scripted(opts: &Options) -> bool {
    opts.smoke_test
        || opts.bench_render
        || opts.bench_gpu_headless
        || opts.screenshot.is_some()
        || opts.debug_dig
        || opts
            .overrides
            .iter()
            .any(|(k, _)| SCRIPTED_KEYS.contains(&k.as_str()))
}

/// Whether to open the audio device: only in play that somebody listens to, not in scripted or
/// measured runs, and not with `--mute` or `mute_env` (the environment variable is set).
fn audio_enabled(opts: &Options, mute_env: bool) -> bool {
    !(mute_env
        || opts.mute
        || is_scripted(opts)
        || opts.player_script.is_some()
        || opts.overrides.iter().any(|(k, _)| k == PERF_TO_TICK_KEY))
}

/// The audio of a new game; its settings are kept in the world directory `dir`.
fn start_audio(
    opts: &Options,
    registry: &Arc<MaterialRegistry>,
    dir: Option<&std::path::Path>,
) -> GameAudio {
    let enabled = audio_enabled(opts, std::env::var_os(MUTE_ENV).is_some());
    GameAudio::new(Arc::clone(registry), enabled, dir)
}

/// `--set` key: 0 submits the GPU simulation ticks as they are recorded instead of spreading them
/// over the frames that follow (default 1, see [`cw_gpu::SimSubmitQueue`]).
const SIM_GPU_DEFER_KEY: &str = "sim_gpu_defer";
/// `--set` key: estimated GPU milliseconds of simulation work submitted after each frame
/// (default [`DEFAULT_SIM_GPU_BUDGET_MS`]; at least one command buffer always goes).
const SIM_GPU_BUDGET_KEY: &str = "sim_gpu_budget_ms";
/// `--set` key: simulation GPU work that has waited this many milliseconds is submitted after the
/// next frame whatever the budget (default [`DEFAULT_SIM_GPU_MAX_AGE_MS`]).
const SIM_GPU_MAX_AGE_KEY: &str = "sim_gpu_max_age_ms";
/// Under half a tick: the GPU then has the rest of the tick to finish the work before the
/// simulation's next `finish` waits for it. When the GPU is oversubscribed (a whole atmosphere
/// window awake), this keeps the simulation at real time and lets the frames slow down instead.
const DEFAULT_SIM_GPU_MAX_AGE_MS: f32 = 20.0;
/// A 20 Hz hydro tick is about 3 x 0.3 ms of GPU work; the atmosphere is 3 x 0.3-2 ms per
/// substep (more while a fresh window fills): 1.5 ms a frame submits one or a few buffers.
const DEFAULT_SIM_GPU_BUDGET_MS: f32 = 1.5;
/// The budget grows to the waiting work over this many frames, so a large tick is spread over
/// the next two or three frames instead of piling up until the simulation's next `finish`
/// submits the rest at once.
const SIM_GPU_CATCH_UP_FRAMES: f32 = 3.0;

/// The submit queue of the GPU simulations, its per-frame budget and its age limit, from `--set`.
fn sim_gpu_queue(overrides: &[(String, f32)]) -> (cw_gpu::SimSubmitQueue, f32, Duration) {
    let value = |key: &str| {
        overrides
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|&(_, v)| v)
    };
    let queue = if value(SIM_GPU_DEFER_KEY).is_none_or(|v| v >= 0.5) {
        cw_gpu::SimSubmitQueue::deferred()
    } else {
        cw_gpu::SimSubmitQueue::immediate()
    };
    let budget = value(SIM_GPU_BUDGET_KEY)
        .filter(|v| *v >= 0.0)
        .unwrap_or(DEFAULT_SIM_GPU_BUDGET_MS);
    let max_age_ms = value(SIM_GPU_MAX_AGE_KEY)
        .filter(|v| *v >= 0.0)
        .unwrap_or(DEFAULT_SIM_GPU_MAX_AGE_MS);
    (queue, budget, Duration::from_secs_f32(max_age_ms / 1000.0))
}

/// `--set` key: frame cap in frames per second (0 = none, the display paces the frames; absent =
/// [`DEFAULT_FPS_CAP`] in interactive play, none in scripted runs).
const FPS_CAP_KEY: &str = "fps_cap";
/// `--set` key: with `--screenshot`, 1 renders every frame offscreen and saves the composed
/// frame with the egui windows instead of the bare 3D image.
const SHOT_UI_KEY: &str = "shot_ui";

/// Frame cap of interactive play when `fps_cap` is not given. The app sleeps before a frame
/// instead of blocking in the surface acquire: while the main thread waits there (about 9 ms a
/// frame on the M1 Pro), the simulation thread's GPU calls stall behind it and the simulation
/// falls to 0.7-0.9x real time (M6, "Frame pacing by the app").
const DEFAULT_FPS_CAP: f32 = 60.0;

/// The frame interval: `--set fps_cap=N` if given, else [`DEFAULT_FPS_CAP`] unless `scripted`.
fn fps_cap_interval(overrides: &[(String, f32)], scripted: bool) -> Option<Duration> {
    let cap = overrides
        .iter()
        .rev()
        .find(|(k, _)| k == FPS_CAP_KEY)
        .map(|&(_, v)| v)
        .or((!scripted).then_some(DEFAULT_FPS_CAP))?;
    (cap >= 1.0).then(|| Duration::from_secs_f64(1.0 / f64::from(cap)))
}

/// Sleeps until `deadline` (a coarse sleep, then a short spin so the frame starts on time).
fn sleep_until(deadline: Instant) {
    const SPIN: Duration = Duration::from_micros(500);
    if let Some(left) = deadline.checked_duration_since(Instant::now())
        && left > SPIN
    {
        std::thread::sleep(left - SPIN);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

/// `--set` key: start the perf span when the simulation reaches this tick.
const PERF_FROM_TICK_KEY: &str = "perf_from_tick";
/// `--set` key: end the perf span (log and exit) when the simulation reaches this tick.
const PERF_TO_TICK_KEY: &str = "perf_to_tick";

/// The perf span asked for by `--set perf_from_tick` / `perf_to_tick`.
fn perf_span(overrides: &[(String, f32)]) -> Option<PerfSpan> {
    let to = sim_hydro::override_value(overrides, PERF_TO_TICK_KEY)?;
    let from = sim_hydro::override_value(overrides, PERF_FROM_TICK_KEY).unwrap_or(0.0);
    Some(PerfSpan::new(from as u64, to as u64))
}

/// Runs the application until the window closes (or the smoke test / benchmark completes).
pub fn run(opts: Options) -> Result<()> {
    let scripted = opts.smoke_test
        || opts.bench_render
        || opts.bench_gpu_headless
        || opts.screenshot.is_some();
    let mut builder = EventLoop::builder();
    #[cfg(target_os = "macos")]
    if scripted {
        use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS};
        builder.with_activation_policy(ActivationPolicy::Prohibited);
    }
    let event_loop = builder.build().context("cannot create event loop")?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let (smoke_test, bench_render) = (opts.smoke_test, opts.bench_render);
    let opts_gpu_bench = opts.bench_gpu_headless;
    let opts_overrides = opts.overrides.clone();
    let scripted = is_scripted(&opts);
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
            flight_frame: None,
            preload_started: Instant::now(),
            preload_s: 0.0,
            flight_started: None,
            inserted_at_start: 0,
            unloaded_at_start: 0,
            jobs_at_start: 0,
            backlog_samples: Vec::new(),
            hole_samples: Vec::new(),
        }),
        error: None,
        stats: FrameStats::default(),
        phases: FramePhases::default(),
        perf: PerfWindow::default(),
        span: perf_span(&opts_overrides),
        world_skip_run: 0,
        offscreen_frame: false,
        frame_interval: fps_cap_interval(&opts_overrides, scripted),
        last_frame: Instant::now(),
        frames_presented: 0,
        smoke_start: None,
        started: Instant::now(),
        screenshot_done: false,
        demo_done: false,
        controls_open: false,
        pack_open: false,
        debug_open: None,
        resume_requested: false,
        quit_requested: false,
        recent_gpu: std::collections::VecDeque::new(),
        gpu_bench: opts_gpu_bench.then(GpuBench::default),
    };
    tracing::info!(
        smoke_test,
        bench_render,
        tick_rate_hz = TICK_RATE_HZ,
        "starting claudeworld"
    );
    let loop_result = event_loop.run_app(&mut app).context("event loop failed");
    // Hand the surface water back to the voxels, then save the world (modified chunks and the
    // region files) before anything else can fail.
    // A panic of the simulation thread leaves the world possibly half-ticked: it is not saved
    // (the autosaves stay), and the error is reported.
    let sim_failure = app.game.as_ref().and_then(|g| g.sim.stop().err());
    let saved = match (sim_failure.as_ref(), app.game.as_mut()) {
        (None, Some(g)) => shutdown_and_save(g),
        _ => Ok(()),
    };
    loop_result?;
    if let Some(e) = app.error {
        return Err(e);
    }
    if let Some(e) = sim_failure {
        return Err(e.context("the simulation failed; the world was not saved"));
    }
    saved
}

/// Hands the surface water back to the voxels (synchronous ticks under a lease; the simulation
/// thread is stopped), then saves the player and the modified chunks and the region files.
fn shutdown_and_save(g: &mut Game) -> Result<()> {
    let sim = Arc::clone(&g.sim);
    let mut lease = sim.lease()?;
    if let Some(climate) = g.climate.as_ref() {
        climate.request_save();
        lease.run_ticks(1);
        if let Err(e) = climate.save() {
            tracing::error!("cannot save the climate state: {e:#}");
        }
    }
    if let Some(hydro) = g.hydro.as_ref() {
        // The voxel water hands its interface water back first (it runs before the hydro).
        if let Some(fluid) = g.fluid.as_ref() {
            fluid.flush();
            lease.run_ticks(1);
        }
        hydro.handle.flush_and_stop();
        lease.run_ticks(1);
        if let Err(e) = hydro.save_store() {
            tracing::error!("cannot save the stored water: {e:#}");
        }
    }
    if let Some(atmos) = g.atmos.as_ref() {
        atmos.handle.flush_and_stop();
        lease.run_ticks(1);
        if let Err(e) = atmos.save_state() {
            tracing::error!("cannot save the atmosphere state: {e:#}");
        }
    }
    // The last tick: a harvest asked for in the last frame still reaches the inventory, and the
    // plants and animals give their state for the voxels saved below.
    if let Some(nature) = g.nature.as_mut() {
        nature.ask(&lease);
    }
    if g.nature.is_some() || g.understory.is_waiting() {
        lease.run_ticks(1);
    }
    if let Some(nature) = g.nature.as_mut() {
        nature.finish();
    }
    g.collect_harvests();
    if let Some(smooth) = g.renderer.smooth_mut() {
        g.understory.save(smooth);
    }
    g.player.save(&g.camera);
    g.micro.save();
    g.audio.save();
    if let Some(industry) = g.industry.as_mut() {
        industry.save();
    }
    if let Some(s) = g.session.as_mut() {
        s.streamer
            .shutdown(lease.world())
            .context("saving the world failed")?;
    }
    Ok(())
}

/// The chunk containing a position in metres.
fn chunk_of(position_m: DVec3) -> ChunkPos {
    ChunkPos(
        (position_m / (f64::from(CHUNK_SIZE) * f64::from(VOXEL_SIZE_M)))
            .floor()
            .as_ivec3(),
    )
}

/// Debug tool of the fire tests: a cube of 28 voxels of oak in a checkerboard (10 976 voxels,
/// each with six free faces) standing on the ground at (x, z) metres, `y_above_m` above it.
fn place_fuel_pile(
    world: &mut VoxelWorld,
    registry: &MaterialRegistry,
    at_m: [f64; 3],
    absolute_y: bool,
) {
    let Some(oak) = registry.id_of("oak_wood") else {
        return;
    };
    let ground = if absolute_y {
        0.0
    } else {
        terrain_top_m(world, at_m[0], at_m[2])
    };
    let v = |m: f64| (m / f64::from(VOXEL_SIZE_M)).floor() as i32;
    let (x0, y0, z0) = (v(at_m[0]), v(ground + at_m[1]), v(at_m[2]));
    let mut placed = 0;
    for dz in 0..28 {
        for dy in 0..28 {
            for dx in 0..28 {
                if (dx + dy + dz) % 2 == 0
                    && world.set(
                        VoxelPos::new(x0 + dx, y0 + dy, z0 + dz),
                        cw_voxel::Voxel::placed(oak),
                    )
                {
                    placed += 1;
                }
            }
        }
    }
    tracing::info!(
        placed,
        x0,
        y0,
        z0,
        "placed the debug fuel pile (voxel coordinates of its corner)"
    );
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

/// The first terrain point on the view axis (marched in 0.5 m steps up to 2 km), for placing
/// demo cameras from a screenshot log.
fn view_target_m(world: &VoxelWorld, from_m: DVec3, forward: DVec3) -> Option<DVec3> {
    (1..4000)
        .map(|i| from_m + forward * (0.5 * f64::from(i)))
        .find(|p| terrain_top_m(world, p.x, p.z) >= p.y)
}

/// Internal resolution of `--renderer smooth` relative to the window unless `--render-scale` or
/// `--set render_scale=` says otherwise.
const SMOOTH_DEFAULT_RENDER_SCALE: f32 = 0.70;

fn make_settings(opts: &Options) -> RenderSettings {
    let mut settings = RenderSettings::default();
    if opts.renderer == RendererKind::Smooth {
        // The smooth renderer upscales a jittered internal frame temporally; 0.7 of the output
        // size cuts the shaded pixels by half at no visible loss.
        settings.render_scale = SMOOTH_DEFAULT_RENDER_SCALE;
    }
    if let Some(scale) = opts.render_scale {
        settings.render_scale = scale;
    }
    if let Some(view) = opts.view {
        settings.view_mode = view;
    }
    for (key, value) in &opts.overrides {
        if key == DYN_DEMO_KEY
            || key == FAR_TREES_KEY
            || key == COLLAPSE_DEMO_KEY
            || key == COLLAPSE_DIG_KEY
            || key == sim_granular::DEMO_KEY
            || key == FPS_CAP_KEY
            || key == SHOT_UI_KEY
            || key == SIM_THREAD_KEY
            || key == crate::gpu_bench::DUMP_KEY
            || key == SIM_GPU_DEFER_KEY
            || key == SIM_GPU_BUDGET_KEY
            || key == SIM_GPU_MAX_AGE_KEY
            || key == PERF_FROM_TICK_KEY
            || key == PERF_TO_TICK_KEY
            || sim_hydro::KEYS.contains(&key.as_str())
            || sim_climate::KEYS.contains(&key.as_str())
            || crate::weather::KEYS.contains(&key.as_str())
            || sim_plants::KEYS.contains(&key.as_str())
            || sim_animals::KEYS.contains(&key.as_str())
            || sim_industry::KEYS.contains(&key.as_str())
            || crate::industry_demo::KEYS.contains(&key.as_str())
            || crate::hearth_demo::KEYS.contains(&key.as_str())
            || crate::workbench::KEYS.contains(&key.as_str())
            || crate::night_lights::KEYS.contains(&key.as_str())
            || crate::micro_world::KEYS.contains(&key.as_str())
            || crate::micro_sculpt::KEYS.contains(&key.as_str())
            || crate::micro_wiring::KEYS.contains(&key.as_str())
            || crate::hud_demo::KEYS.contains(&key.as_str())
            || sim_atmos::KEYS.contains(&key.as_str())
            || crate::m5_demo::KEYS.contains(&key.as_str())
            || crate::m6_demo::KEYS.contains(&key.as_str())
            || sim_fluid3d::KEYS.contains(&key.as_str())
            || sim_erosion::KEYS.contains(&key.as_str())
            || key == crate::fell_demo::FELL_DEMO_KEY
        {
            continue;
        }
        if !apply_setting(&mut settings, key, *value) {
            tracing::warn!(key, "unknown --set key");
        }
    }
    if let Some((az, el)) = opts.sun {
        settings.sun_azimuth_deg = az;
        settings.sun_elevation_deg = el;
    }
    settings
}

impl Game {
    /// Starts the persistent world, or the test scene with `--test-scene`.
    fn new(gpu: &GpuContext, opts: &Options) -> Result<Self> {
        if opts.test_scene || opts.lab {
            Self::new_scene(gpu, opts)
        } else {
            Self::new_world(gpu, opts)
        }
    }

    /// Opens or creates the persistent world, builds the renderer window and the streamer.
    fn new_world(gpu: &GpuContext, opts: &Options) -> Result<Self> {
        let started = Instant::now();
        let registry = Arc::new(MaterialRegistry::load_bundled().context("cannot load materials")?);
        let tree_table = cw_render_smooth::MaterialTable::from_registry(&registry);
        let dir = opts
            .world_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from(world::DEFAULT_WORLD_DIR));
        let setup = world::open_or_create(&dir, opts.seed, &registry, WorldConfig::default())?;
        tracing::info!(
            dir = %dir.display(),
            seed = setup.config.seed,
            created = setup.created,
            plan_generated = setup.plan_generated,
            plan_s = format!("{:.2}", setup.plan_s),
            source_s = format!("{:.2}", setup.source_s),
            "world ready"
        );
        let settings = make_settings(opts);

        let cfg = &setup.config;
        let to_voxels = |m: f32| (m / VOXEL_SIZE_M).round() as i32;
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(
                to_voxels(cfg.size_m.0),
                to_voxels(cfg.height_m),
                to_voxels(cfg.size_m.1),
            ),
        ));
        // A streamed world must never invent a chunk that holds only an edit.
        world.set_edits_need_loaded(true);

        // The main thread inserts finished chunks within this budget; 2 ms cannot keep up with
        // 300 m/s flight, so the app spends more (still well under a frame).
        let mut stream_cfg = StreamConfig {
            insert_budget_ms: 5.0,
            ..StreamConfig::default()
        };
        // The smooth renderer hands the ground beyond the voxel zone to the far clipmap, so it
        // streams a much smaller disc unless the user asked for a radius.
        let smooth_default_radius = opts.renderer == RendererKind::Smooth
            && !opts.stream_overrides.iter().any(|(k, _)| k == "radius");
        if smooth_default_radius {
            stream_cfg.horizontal_radius_m = SMOOTH_STREAM_RADIUS_M;
        }
        for (key, value) in &opts.stream_overrides {
            if !apply_stream_setting(&mut stream_cfg, key, *value) {
                bail!("--stream: unknown key `{key}`");
            }
        }
        let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
        let window_xz = (2.0
            * (stream_cfg.horizontal_radius_m + stream_cfg.unload_hysteresis_m + WINDOW_MARGIN_M)
            / chunk_m)
            .ceil() as u32;
        let window_y = (cfg.height_m / chunk_m).ceil() as u32;
        let internal =
            Renderer::internal_size((gpu.config.width, gpu.config.height), settings.render_scale);
        let upload_start = Instant::now();
        let mut renderer = RenderBackend::new_windowed(
            opts.renderer,
            opts.mesher,
            gpu,
            &mut world,
            &registry,
            internal,
            window_config(
                cw_core::glam::UVec3::new(window_xz, window_y, window_xz),
                &stream_cfg,
            ),
        )?;
        // The instanced trees draw every tree of the world, so the terrain meshes leave them out.
        if let Some(smooth) = renderer.smooth_mut() {
            smooth.set_exclude_trees(&registry, true);
            let plants = PlantRegistry::load_bundled(&registry).context("cannot load plants")?;
            crate::smooth_trees::init_botanical(
                smooth,
                &gpu.queue,
                &plants,
                &registry,
                opts.tree_tier,
            );
        }
        if let Some(smooth) = renderer.smooth_mut() {
            smooth.set_far_surface_sampler(Some(Arc::new(world::GeneratorSurface(
                setup.source.clone(),
            ))));
        }
        renderer
            .set_far_terrain(&gpu.device, &gpu.queue, &world::far_terrain(&setup))
            .context("cannot upload the far terrain")?;
        let upload_s = upload_start.elapsed().as_secs_f64();

        // The simulated hydro window may be smaller than the loaded area, never larger. The smooth
        // renderer loads its wider default disc for the view only: the window keeps the size it had
        // before (a 2.4 times larger window adds 4-7 ms GPU spikes on the frames its ticks land in).
        let stream_cfg_radius_m = if smooth_default_radius {
            stream_cfg
                .horizontal_radius_m
                .min(SMOOTH_SIM_WINDOW_RADIUS_M)
        } else {
            stream_cfg.horizontal_radius_m
        };
        let streamer = Streamer::new(
            stream_cfg,
            setup.source.clone(),
            &*setup.source,
            setup.save.clone(),
        )
        .context("cannot start the chunk streamer")?;

        let spawn_ground = world::find_spawn_ground(&setup.plan);
        let spawn = world::find_spawn(&setup.plan);
        let flight = world::plan_flight(&setup.plan, spawn);
        let fly_camera = match opts.camera {
            Some(c) => FlyCamera::new(DVec3::from_array(c.position_m), c.yaw_deg, c.pitch_deg),
            None => FlyCamera::new(spawn, 30.0, -12.0),
        };
        let (player, camera) =
            PlayerTool::start(opts, &registry, spawn_ground, fly_camera, Some(&dir))?;
        renderer.set_window_centre(chunk_of(camera.position_m));
        tracing::info!(
            spawn = ?camera.position_m,
            window = ?(window_xz, window_y),
            startup_s = format!("{:.2}", started.elapsed().as_secs_f64()),
            "streaming world ready"
        );
        let brush = Brush::new(&registry);
        let player = SharedPlayer::new(player);
        player.hold_script(
            opts.overrides
                .iter()
                .any(|(k, _)| k == crate::m6_demo::DEMO_KEY),
        );
        let sim = SimHost::new(
            setup.config.seed,
            world,
            Arc::clone(&registry),
            use_sim_thread(opts),
        )?;
        player.attach_structural(sim.structural().clone());
        sim.set_after_tick(player.after_tick())?;
        sim.set_lookahead(true);
        // The voxel water runs before the hydro (see `cw_sim_fluid3d`) and talks to it through a
        // coupling port.
        let port = cw_sim::CouplingPort::new();
        let (sim_gpu, sim_gpu_budget_ms, mut sim_gpu_max_age) = sim_gpu_queue(&opts.overrides);
        // On its own thread the simulation keeps real time: deferred ticks have a deadline and,
        // when the GPU has no slack for them, are submitted at once. Inline (scripted runs:
        // benchmarks, screenshots) it has no deadline and waits instead.
        let real_time = use_sim_thread(opts);
        sim_gpu.set_bypass_on_late_waits(real_time);
        if !real_time && !opts.overrides.iter().any(|(k, _)| k == SIM_GPU_MAX_AGE_KEY) {
            sim_gpu_max_age = Duration::MAX;
        }
        let hydro_created = sim_hydro::create(
            gpu.device.clone(),
            gpu.queue.clone(),
            setup.config.seed,
            &dir,
            setup.plan.clone(),
            &opts.overrides,
            (camera.position_m.x, camera.position_m.z),
            stream_cfg_radius_m,
            &registry,
        )?;
        // The climate runs before the hydro (it posts the rain field the hydro reads in the same
        // tick) and before the atmosphere (which follows its ambient air).
        let (climate, climate_port) = match sim_climate::create(
            setup.config.seed,
            &dir,
            setup.plan.clone(),
            &opts.overrides,
            sim_hydro::window_cells(&opts.overrides, stream_cfg_radius_m),
            (camera.position_m.x, camera.position_m.z),
        )? {
            Some(c) => {
                sim.add_subsystem(Box::new(c.subsystem))?;
                (Some(c.tool), Some(c.port))
            }
            None => (None, None),
        };
        let fluid_created = sim_fluid3d::create(
            hydro_created.as_ref().map(|_| port.clone()),
            &opts.overrides,
        );
        let fluid = match fluid_created {
            Some((subsystem, tool)) => {
                sim.add_subsystem(Box::new(subsystem))?;
                Some(tool)
            }
            None => None,
        };
        // The plants are created before the hydro is registered: their roots hold the soil of
        // the hydro (erosion) and of granular matter (slopes), and the plants read the hydro's
        // soil moisture (they are registered after it, below).
        let plants_created = sim_plants::create(&opts.overrides, &registry, false)?;
        let roots = plants_created
            .as_ref()
            .map(|(_, tool)| tool.handle.root_cohesion_source());
        if let Some(r) = &roots {
            sim.granular().set_root_cohesion(r.clone());
        }
        let hydro = match hydro_created {
            Some((mut subsystem, tool)) => {
                subsystem.set_submit_queue(sim_gpu.lane());
                subsystem.set_coupling(port.clone());
                if let Some(r) = &roots {
                    subsystem.set_root_cohesion(r.clone());
                }
                if let Some(p) = &climate_port
                    && sim_climate::coupling_on(&opts.overrides, "climate_hydro")
                {
                    subsystem.set_climate(p.clone());
                    let on = |n: &str| sim_climate::coupling_on(&opts.overrides, n);
                    subsystem.set_climate_switches(cw_sim_hydro::ClimateSwitches {
                        field: on("climate_field"),
                        flows: on("climate_flows"),
                        align: on("climate_align"),
                        window: on("climate_window"),
                    });
                }
                sim.add_subsystem(Box::new(subsystem))?;
                // Granular matter reads the soil moisture of the hydro window (wet slopes).
                if std::env::var("CW_NO_MOISTURE").is_err() {
                    sim.granular()
                        .set_soil_moisture(tool.handle.moisture_source());
                }
                Some(tool)
            }
            None => None,
        };
        let weather = crate::weather::on_the_body(climate.as_ref(), &opts.overrides);
        player.attach_weather(weather);
        // The player's lane of the coupling port and the surface of the hydro water: drinking,
        // urine and floating in the hydro window.
        if let Some(h) = hydro.as_ref() {
            player.attach_hydro(port.clone(), h.handle.moisture_source());
        }
        // The air at the player's head and its breath go through the atmosphere's air port.
        let air_port = cw_sim::AirPort::new();
        // The atmosphere only reads the voxels: it runs after everything that edits them.
        let atmos = match sim_atmos::create(
            gpu.device.clone(),
            gpu.queue.clone(),
            &dir,
            &registry,
            &opts.overrides,
            [
                camera.position_m.x,
                camera.position_m.y,
                camera.position_m.z,
            ],
            f64::from(setup.plan.config().sea_level_m),
        )? {
            Some((mut subsystem, tool)) => {
                subsystem.set_submit_queue(sim_gpu.lane());
                subsystem.set_air_port(air_port.clone());
                if let Some(p) = &climate_port
                    && sim_climate::coupling_on(&opts.overrides, "climate_atmos")
                {
                    subsystem.set_climate(p.clone());
                }
                player.attach_air(air_port.clone());
                // The fire starter lights the voxel at the crosshair through the same ignition
                // request as the F key and `--set ignite_at`.
                let handle = tool.handle.clone();
                player.attach_ignition(move |v| {
                    handle.ignite_at(v, sim_atmos::IGNITE_RADIUS_VOXELS);
                });
                sim.add_subsystem(Box::new(subsystem))?;
                Some(tool)
            }
            None => None,
        };
        // The plants read the soil moisture of the hydro window and the air of the climate, so
        // they run after both.
        let forage = cw_sim::ForagePort::new();
        // The soot of the industry settles on the plants through this port.
        let pollution = cw_sim::PollutionPort::new();
        let plants = match plants_created {
            Some((mut subsystem, tool)) => {
                subsystem.set_pollution(pollution.clone());
                if let Some(h) = hydro.as_ref() {
                    subsystem.set_soil_moisture(h.handle.moisture_source());
                }
                if let Some(p) = &climate_port {
                    subsystem.set_climate(p.clone());
                }
                subsystem.set_forage(forage.clone());
                sim_plants::set_world_habitat(&mut subsystem, Arc::clone(&setup.plan));
                if !crate::nature::restore_plants(&mut subsystem, &dir) {
                    sim_plants::populate_world(
                        &mut subsystem,
                        Arc::clone(&setup.plan),
                        spawn_ground,
                    );
                }
                sim.add_subsystem(Box::new(subsystem))?;
                Some(tool)
            }
            None => None,
        };
        // The animals graze what the plants offer through the forage port, so they run after
        // the plants and exist only with them.
        let animals = match plants
            .as_ref()
            .map(|_| sim_animals::create(&opts.overrides, &registry, forage))
            .transpose()?
            .flatten()
        {
            Some((mut subsystem, tool)) => {
                if let Some(h) = hydro.as_ref() {
                    subsystem.set_soil_moisture(h.handle.moisture_source());
                }
                if !crate::nature::restore_animals(&mut subsystem, &dir) {
                    sim_animals::populate_world(
                        &mut subsystem,
                        tool.registry(),
                        &setup.plan,
                        spawn_ground,
                    );
                }
                sim.add_subsystem(Box::new(subsystem))?;
                Some(tool)
            }
            None => None,
        };
        let nature = crate::nature::NatureSaver::new(
            &dir,
            plants.as_ref().map(|p| p.handle.clone()),
            animals.as_ref().map(|a| a.handle.clone()),
        );
        // The industry runs after the plants (its soot is posted for the next tick).
        let site = sim_industry::Site {
            dir: Some(&dir),
            game_time_factor: player.game_time_factor(),
        };
        let industry = match sim_industry::create(&opts.overrides, &registry, site)? {
            Some((mut subsystem, tool)) => {
                subsystem.set_pollution(pollution);
                sim.add_subsystem(Box::new(subsystem))?;
                player.attach_machines(tool.bodies());
                Some(tool)
            }
            None => None,
        };
        if let Some(speed) = sim_hydro::override_value(&opts.overrides, sim_hydro::SPEED_KEY) {
            sim.set_speed(f64::from(speed));
        }
        let granular = GranularTool::new(
            sim.granular().clone(),
            sim_granular::demo_kind(&opts.overrides),
        );
        let demo6 =
            crate::m6_demo::from_overrides(&opts.overrides, &registry, opts.demo_out.as_deref())?;
        // The workbench is hidden in a world until `M` opens it; placed devices are saved with
        // the world.
        let mut world_workbench =
            crate::workbench::WorkbenchTool::new(Arc::clone(&registry), &opts.overrides);
        world_workbench.visible = false;
        let understory = crate::understory::UnderstoryTool::new(Some(&dir), renderer.smooth_mut());
        let world_sculpt =
            crate::micro_sculpt::SculptTool::new(Arc::clone(&registry), &opts.overrides);
        let world_wiring =
            crate::micro_wiring::WiringTool::new(Arc::clone(&registry), &opts.overrides);
        let world_micro = crate::micro_world::MicroWorldTool::new(
            Arc::clone(&registry),
            Some(&dir),
            &opts.overrides,
        );
        let build_registry = Arc::clone(&registry);
        let audio = start_audio(opts, &registry, Some(&dir));
        Ok(Self {
            audio,
            brush_cues: Vec::new(),
            registry,
            renderer,
            camera,
            player,
            brush,
            settings,
            last_sync: SyncStats::default(),
            world_stats: cw_voxel::WorldStats::default(),
            world_stats_age: 0,
            looked_at_text: String::new(),
            stats_stale: false,
            debug_dig_pending: opts.debug_dig,
            frames_since_dig: None,
            scene_gen_s: setup.plan_s + setup.source_s,
            upload_s,
            sim: Arc::new(sim),
            granular,
            collapse_demo: CollapseDemo::from_overrides(&opts.overrides),
            fell_demo: crate::fell_demo::FellDemo::from_overrides(&opts.overrides),
            trench: Trench::from_overrides(&opts.overrides),
            climate,
            cloud_bridge: Default::default(),
            weather_bridge: crate::weather::WeatherBridge::from_overrides(&opts.overrides),
            day_sun: crate::day_sun::DaySun::new(sun_is_pinned(opts)),
            plants,
            animals,
            nature: Some(nature),
            build: crate::machine_build::BuildTool::new(Arc::clone(&build_registry)),
            machine_visuals: Default::default(),
            industry_demo: crate::industry_demo::IndustryDemo::from_overrides(&opts.overrides),
            hearth_demo: crate::hearth_demo::HearthDemo::from_overrides(&opts.overrides),
            industry,
            hydro,
            atmos,
            fluid,
            demo: crate::m5_demo::from_overrides(&opts.overrides, opts.demo_out.as_deref())?,
            demo6,
            body_boxes: Vec::new(),
            proxies: None,
            proxy_events: Vec::new(),
            lab_trees: Vec::new(),
            lab_targets: Vec::new(),
            felled_drawn: 0,
            standing_rev: None,
            props_at: None,
            dyn_demo: None,
            dyn_demo_count: dyn_demo_count(opts),
            dyn_demo_time_s: 0.0,
            dyn_boxes: Vec::new(),
            far_trees: {
                let mut f = crate::far_trees::FarTrees::new();
                f.enabled = opts
                    .overrides
                    .iter()
                    .rev()
                    .find(|(k, _)| k == FAR_TREES_KEY)
                    .is_none_or(|(_, v)| *v >= 0.5);
                f
            },
            smooth_trees: crate::smooth_trees::SmoothTreeFeed::new(tree_table),
            lab: None,
            workbench: Some(world_workbench),
            night_lights: crate::night_lights::NightLights::new(&opts.overrides, None, None),
            micro: world_micro,
            sculpt: world_sculpt,
            wiring: world_wiring,
            understory,
            prompt: Default::default(),
            micro_place_requested: false,
            sim_gpu,
            sim_gpu_budget_ms,
            sim_gpu_max_age,
            session: Some(Session {
                streamer,
                setup,
                flight,
                idle_frames: 0,
                loaded_frames: 0,
                settled_once: false,
            }),
        })
    }

    /// Loads materials, generates the test scene and uploads it to the GPU.
    fn new_scene(gpu: &GpuContext, opts: &Options) -> Result<Self> {
        let registry = Arc::new(MaterialRegistry::load_bundled().context("cannot load materials")?);
        let tree_table = cw_render_smooth::MaterialTable::from_registry(&registry);
        let gen_start = Instant::now();
        let mut world = if opts.lab {
            cw_worldgen::generate_lab(&registry).context("cannot generate the lab scene")?
        } else {
            cw_worldgen::generate(&registry, SCENE_SEED, cw_worldgen::DEFAULT_SIZE_M)
                .context("cannot generate the test scene")?
        };
        let scene_gen_s = gen_start.elapsed().as_secs_f64();

        let mut settings = make_settings(opts);
        let internal =
            Renderer::internal_size((gpu.config.width, gpu.config.height), settings.render_scale);
        let upload_start = Instant::now();
        let mut renderer = RenderBackend::new_scene(
            opts.renderer,
            opts.mesher,
            gpu,
            &mut world,
            &registry,
            internal,
        )?;
        let upload_s = upload_start.elapsed().as_secs_f64();
        // Botanical trees: the smooth renderer draws the plants of the lab (and their species
        // meshes in a test scene) as `cw_flora` skeleton meshes instead of voxel blobs.
        let mut resync = false;
        let (mut lab_trees, mut lab_targets) = (Vec::new(), Vec::new());
        if let Some(smooth) = renderer.smooth_mut() {
            let plants = PlantRegistry::load_bundled(&registry).context("cannot load plants")?;
            crate::smooth_trees::init_botanical(
                smooth,
                &gpu.queue,
                &plants,
                &registry,
                opts.tree_tier,
            );
            if opts.lab {
                smooth.set_exclude_trees(&registry, true);
                let instances = crate::smooth_trees::lab_instances(&plants, &registry, &tree_table);
                smooth.set_trees(&instances);
                lab_targets = crate::smooth_trees::lab_targets(&plants, &registry, &tree_table);
                lab_trees = instances;
                resync = true;
            }
        }
        if resync {
            // Dropping the tree voxels from the terrain meshes re-queued every chunk.
            renderer.sync_world(&gpu.queue, &mut world);
        }

        let bounds = world.bounds();
        let size_m = (bounds.max.0 - bounds.min.0).as_dvec3() * f64::from(VOXEL_SIZE_M);
        let (cx, cz) = (size_m.x * 0.5, size_m.z * 0.5);
        let fly_camera = match opts.camera {
            Some(c) => FlyCamera::new(DVec3::from_array(c.position_m), c.yaw_deg, c.pitch_deg),
            None => {
                let ground = terrain_top_m(&world, cx, cz).max(26.0);
                FlyCamera::new(
                    DVec3::new(cx, ground + START_HEIGHT_ABOVE_GROUND_M, cz),
                    30.0,
                    -20.0,
                )
            }
        };
        let mut fly_camera = fly_camera;
        let lab = opts.lab.then(|| {
            let mut lab = LabState::new();
            lab.apply_preset(opts.lab_preset.unwrap_or(1), &mut fly_camera, &mut settings);
            apply_sun_overrides(&mut settings, &opts.overrides);
            if let Some(c) = opts.camera {
                fly_camera =
                    FlyCamera::new(DVec3::from_array(c.position_m), c.yaw_deg, c.pitch_deg);
            }
            if let Some((az, el)) = opts.sun {
                (settings.sun_azimuth_deg, settings.sun_elevation_deg) = (az, el);
            }
            lab
        });
        let spawn_ground = DVec3::new(cx, terrain_top_m(&world, cx, cz), cz);
        let (player, camera) = PlayerTool::start(opts, &registry, spawn_ground, fly_camera, None)?;
        let ground = terrain_top_m(&world, camera.position_m.x, camera.position_m.z);
        tracing::info!(
            scene_gen_s = format!("{scene_gen_s:.3}"),
            upload_s = format!("{upload_s:.3}"),
            camera = ?camera.position_m,
            ground_below_camera_m = format!("{ground:.1}"),
            "scene ready"
        );
        let brush = Brush::new(&registry);
        // The lab's industrial pad: a level gravel apron west of the stream (before the stats
        // and the edit log are taken, so it is part of the initial scene).
        let site = sim_industry::Site {
            dir: None,
            game_time_factor: player.game_time_factor(),
        };
        let industry_created = sim_industry::create(&opts.overrides, &registry, site)?;
        let pad_floor_y = match (
            opts.lab,
            industry_created.is_some(),
            registry.id_of("gravel"),
        ) {
            (true, true, Some(gravel)) => Some(sim_industry::lay_pad(
                &mut world,
                sim_industry::LAB_PAD,
                gravel,
            )),
            _ => None,
        };
        let world_stats_initial = world.stats();
        // The generated scene is the initial state, not an edit: only edits wake chunks.
        let _ = world.take_edited_chunks();
        // The workbench lamp stands at the end of the bench pad, the demo lanterns on the lab
        // ground.
        let night_lights = {
            let ground = |x: f64, z: f64| terrain_top_m(&world, x, z);
            let voxel_m = f64::from(VOXEL_SIZE_M);
            let (x0, z0) = sim_industry::LAB_PAD.min_voxel;
            let bench_lamp_m = pad_floor_y.map(|y| {
                DVec3::new(
                    f64::from(x0 + LAB_LAMP_PAD_VOXEL.0) * voxel_m,
                    f64::from(y) * voxel_m + crate::night_lights::LAMP_HEIGHT_M,
                    f64::from(z0 + LAB_LAMP_PAD_VOXEL.1) * voxel_m,
                )
            });
            let lab_ground: Option<&dyn Fn(f64, f64) -> f64> = opts.lab.then_some(&ground);
            crate::night_lights::NightLights::new(&opts.overrides, lab_ground, bench_lamp_m)
        };
        // The lab fauna stands on the generated meadow; the animals graze what the plants offer,
        // so they are used only if the plants are (the plain test scene has no meadow).
        let forage = cw_sim::ForagePort::new();
        let plants_on = !sim_hydro::override_value(&opts.overrides, sim_plants::OFF_KEY)
            .is_some_and(|v| v > 0.5);
        let animals_created = if opts.lab && plants_on {
            sim_animals::create(&opts.overrides, &registry, forage.clone())?.map(
                |(mut subsystem, mut tool)| {
                    sim_animals::populate_lab(&mut subsystem, tool.registry(), &world, &registry);
                    tool.set_spawn_site(sim_animals::lab_spawn_site());
                    (subsystem, tool)
                },
            )
        } else {
            None
        };
        let player = SharedPlayer::new(player);
        let sim = SimHost::new(
            SCENE_SEED,
            world,
            Arc::clone(&registry),
            use_sim_thread(opts),
        )?;
        player.attach_structural(sim.structural().clone());
        player.attach_weather(crate::weather::on_the_body(None, &opts.overrides));
        sim.set_after_tick(player.after_tick())?;
        sim.set_lookahead(true);
        // No hydro and no climate here: the plants use the standalone moisture and temperature
        // (the Lab panel overrides them).
        let pollution = cw_sim::PollutionPort::new();
        let plants = match sim_plants::create(&opts.overrides, &registry, opts.lab)? {
            Some((mut subsystem, tool)) => {
                sim.granular()
                    .set_root_cohesion(tool.handle.root_cohesion_source());
                subsystem.set_forage(forage.clone());
                subsystem.set_pollution(pollution.clone());
                sim.add_subsystem(Box::new(subsystem))?;
                Some(tool)
            }
            None => None,
        };
        // Animals after the plants (they graze through the forage port).
        let animals = match animals_created {
            Some((subsystem, tool)) if plants.is_some() => {
                sim.add_subsystem(Box::new(subsystem))?;
                Some(tool)
            }
            _ => None,
        };
        // Industry after the plants; in the lab it stands a working testbench on the pad.
        let industry = match industry_created {
            Some((mut subsystem, mut tool)) => {
                subsystem.set_pollution(pollution);
                if let Some(floor_y) = pad_floor_y {
                    tool.build_lab_testbench(sim_industry::LAB_PAD, floor_y)?;
                }
                sim.add_subsystem(Box::new(subsystem))?;
                player.attach_machines(tool.bodies());
                if pad_floor_y.is_some() {
                    // Two ticks so the machines exist before the first frame.
                    sim.lease()?.run_ticks(2);
                }
                Some(tool)
            }
            None => None,
        };
        let granular = GranularTool::new(
            sim.granular().clone(),
            sim_granular::demo_kind(&opts.overrides),
        );
        let workbench = lab
            .as_ref()
            .map(|_| crate::workbench::WorkbenchTool::new(Arc::clone(&registry), &opts.overrides))
            .map(|mut w| {
                // A walking player opens it with its key.
                w.visible &= player.is_fly();
                w
            });
        let scene_micro =
            crate::micro_world::MicroWorldTool::new(Arc::clone(&registry), None, &opts.overrides);
        let sculpt = crate::micro_sculpt::SculptTool::new(Arc::clone(&registry), &opts.overrides);
        let wiring = crate::micro_wiring::WiringTool::new(Arc::clone(&registry), &opts.overrides);
        let build_registry = Arc::clone(&registry);
        let audio = start_audio(opts, &registry, None);
        Ok(Self {
            audio,
            brush_cues: Vec::new(),
            registry,
            renderer,
            camera,
            player,
            brush,
            settings,
            last_sync: SyncStats::default(),
            world_stats: world_stats_initial,
            world_stats_age: 0,
            looked_at_text: String::new(),
            stats_stale: false,
            debug_dig_pending: opts.debug_dig,
            frames_since_dig: None,
            scene_gen_s,
            upload_s,
            sim: Arc::new(sim),
            granular,
            collapse_demo: CollapseDemo::from_overrides(&opts.overrides),
            fell_demo: crate::fell_demo::FellDemo::from_overrides(&opts.overrides),
            trench: Trench::from_overrides(&opts.overrides),
            climate: None,
            cloud_bridge: Default::default(),
            weather_bridge: crate::weather::WeatherBridge::from_overrides(&opts.overrides),
            day_sun: crate::day_sun::DaySun::new(sun_is_pinned(opts)),
            plants,
            animals,
            nature: None,
            build: crate::machine_build::BuildTool::new(Arc::clone(&build_registry)),
            machine_visuals: Default::default(),
            industry_demo: crate::industry_demo::IndustryDemo::from_overrides(&opts.overrides),
            hearth_demo: crate::hearth_demo::HearthDemo::from_overrides(&opts.overrides),
            industry,
            hydro: None,
            atmos: None,
            fluid: None,
            demo: None,
            demo6: None,
            body_boxes: Vec::new(),
            proxies: None,
            proxy_events: Vec::new(),
            lab_trees,
            lab_targets,
            felled_drawn: 0,
            standing_rev: None,
            props_at: None,
            dyn_demo: None,
            dyn_demo_count: dyn_demo_count(opts),
            dyn_demo_time_s: 0.0,
            dyn_boxes: Vec::new(),
            far_trees: crate::far_trees::FarTrees::new(),
            smooth_trees: crate::smooth_trees::SmoothTreeFeed::new(tree_table),
            session: None,
            workbench,
            night_lights,
            micro: scene_micro,
            sculpt,
            wiring,
            understory: Default::default(),
            prompt: Default::default(),
            micro_place_requested: false,
            lab,
            sim_gpu: cw_gpu::SimSubmitQueue::immediate(),
            sim_gpu_budget_ms: DEFAULT_SIM_GPU_BUDGET_MS,
            sim_gpu_max_age: Duration::ZERO,
        })
    }

    /// Pour tool: while the button is held, a stream of the selected (granular) material falls
    /// from above the surface under the crosshair.
    fn pour(&mut self, lease: &mut Lease<'_>) {
        if !self.player.is_fly() {
            return;
        }
        let material = self.brush.material();
        let granular = self
            .registry
            .get(material)
            .is_some_and(|m| m.phase == cw_data::Phase::Granular);
        if !granular {
            return;
        }
        let hit = editing::pick(
            lease.world(),
            &self.registry,
            self.camera.position_m,
            self.camera.forward(),
            self.pick_policy(),
        );
        if let Some(hit) = hit
            && lease.world().is_loaded(hit.previous.chunk())
            && let Some(event) = self.granular.pour(
                lease.tick_index().0,
                GranularTool::release_point(hit.previous),
                material,
            )
        {
            lease.emit(event);
        }
    }

    /// The game day that dates the pickings: the climate's (saved with the world), else the
    /// plants' (the Lab). `None` until one of them has run.
    fn game_day(&self) -> Option<f64> {
        if let Some(climate) = self.climate.as_ref() {
            let s = climate.handle.snapshot();
            return (s.tick > 0).then_some(s.game_day);
        }
        let s = self.plants.as_ref()?.handle.snapshot();
        (s.periods > 0).then_some(s.game_days)
    }

    /// Moves the biomass of the served understory harvests into the inventory.
    fn collect_harvests(&mut self) {
        // Before the clock is known (the first second) a picking lies in the future, which starts
        // its cooldown at the first known day (`ScatterEdits::regrow_fruit`).
        let day = self.game_day().unwrap_or(f64::MAX);
        if let Some(plants) = self.plants.as_ref() {
            self.understory.collect(
                &plants.handle,
                &self.player,
                &self.registry,
                self.renderer.smooth_mut(),
                day,
            );
        }
    }

    /// Lets the berry bushes picked a season ago fruit again.
    fn regrow_berries(&mut self) {
        let Some(day) = self.game_day() else {
            return;
        };
        let cooldown = self.climate.as_ref().map_or(
            crate::understory::DEFAULT_REGROW_DAYS,
            ClimateTool::season_days,
        );
        if let Some(smooth) = self.renderer.smooth_mut() {
            self.understory.regrow(smooth, day, cooldown);
        }
    }

    /// Harvest key: picks up the loose stone or stick at the crosshair, or asks the simulated
    /// plants for the berries, or the whole, of the understory shrub there (smooth renderer only;
    /// within the hand's reach when walking). The biomass arrives with the next tick (see
    /// `understory`). With the use key (`by_use`) only a loose item is taken, and none under
    /// water, which is for drinking. Returns whether there was something to take.
    fn harvest_understory(&mut self, lease: &mut Lease<'_>, by_use: bool) -> bool {
        let eye = self.camera.position_m;
        let forward = self.camera.forward();
        let reach_m = if self.player.is_fly() {
            editing::PICK_DISTANCE_M
        } else {
            self.player.hand_reach_m()
        };
        let terrain = editing::pick(
            lease.world(),
            &self.registry,
            eye,
            forward,
            self.pick_policy(),
        );
        let Some(smooth) = self.renderer.smooth_mut() else {
            return false;
        };
        let blocked = terrain.map(|h| h.distance_m);
        let hit = crate::vegetation::item_at(smooth, eye, forward, reach_m, blocked);
        let Some(hit) = hit else {
            return false;
        };
        if hit.pickup.is_some() {
            if by_use && self.player.is_under_water(hit.pos_m) {
                return false;
            }
            (self.understory).pick_up(&hit, &self.player, &self.registry, smooth);
        } else if by_use {
            return false;
        } else {
            let plants = self.plants.as_ref().map(|p| &p.handle);
            self.understory.harvest(&hit, plants, smooth);
        }
        true
    }

    /// Looks for shelter, foliage and water around the camera, for the ambient sound.
    fn listen_around(&mut self, world: &VoxelWorld) {
        let water = self.hydro.as_ref().map(|h| h.handle.moisture_source());
        self.audio
            .look_around(world, water.as_deref(), self.camera.position_m);
    }

    /// The weather that is heard: what the renderer draws, and the wind and the air temperature
    /// of the climate.
    fn outdoors(&mut self) -> Outdoors {
        let snapshot = self.climate.as_ref().map(|c| c.handle.snapshot());
        let rain = self.hydro.as_ref().map(HydroTool::rain_intensity);
        let smooth = self.renderer.smooth_mut();
        let weather = smooth.as_ref().map(|s| s.weather());
        let cloud_wind = smooth.map_or([0.0; 2], |s| s.cloud_data().wind_m_s);
        let at = (self.camera.position_m.x, self.camera.position_m.z);
        let [x, z] = crate::vegetation::surface_wind_m_s(snapshot.as_deref(), at, cloud_wind);
        let drawn = weather.unwrap_or_default();
        Outdoors {
            wind_speed_m_s: x.hypot(z),
            rain_intensity: weather.map_or(rain.unwrap_or(0.0), |w| w.rain_intensity),
            snow_cover: drawn.snow_cover,
            snow_line_y_m: drawn.snow_line_y_m,
            sun_elevation_deg: self.settings.sun_elevation_deg,
            temperature_c: crate::weather::air_temperature_c(snapshot.as_deref(), at),
        }
    }

    /// Plays what happened in this frame, and the ambient sound around the camera; `dt_s` is
    /// the time since the last frame.
    fn play_sounds(&mut self, dt_s: f32) {
        let (step, mut cues) = self.player.take_sounds();
        cues.append(&mut self.brush_cues);
        cues.append(&mut self.micro.cues);
        cues.append(&mut self.build.cues);
        cues.append(&mut self.understory.cues);
        let outdoors = self.outdoors();
        let ears = (self.camera.position_m, self.camera.forward());
        self.audio
            .frame(ears, &outdoors, self.industry.as_ref(), step, &cues, dt_s);
    }

    /// Looks for something with keys of its own under the crosshair.
    fn look_ahead(&mut self, world: &VoxelWorld) {
        let reach_m = if self.player.is_fly() {
            editing::PICK_DISTANCE_M
        } else {
            self.player.hand_reach_m()
        };
        let view = (self.camera.position_m, self.camera.forward());
        let smooth = self.renderer.smooth_mut().map(|s| &*s);
        let player = &self.player;
        self.prompt.look(
            world,
            &self.registry,
            view,
            &self.micro,
            (smooth, reach_m),
            &|at| player.is_under_water(at),
        );
    }

    /// Ignite tool: lights the fuel around the voxel under the crosshair (a match held to it).
    fn ignite(&mut self, lease: &mut Lease<'_>) {
        if !self.player.is_fly() {
            return;
        }
        let hit = editing::pick(
            lease.world(),
            &self.registry,
            self.camera.position_m,
            self.camera.forward(),
            self.pick_policy(),
        );
        if let (Some(hit), Some(atmos)) = (hit, self.atmos.as_ref()) {
            let v = hit.voxel.0;
            atmos
                .handle
                .ignite_at([v.x, v.y, v.z], sim_atmos::IGNITE_RADIUS_VOXELS);
        }
    }

    /// Works the machines at the crosshair with the loaded world, runs the scripted works, and
    /// saves both sides of what changed hands.
    fn work_machines(&mut self, lease: &mut Lease<'_>, dt_s: f64) {
        let settled = self.session.as_ref().is_none_or(Session::settled);
        let Some(industry) = self.industry.as_mut() else {
            return;
        };
        let free = self.lab.is_some();
        if let Some(demo) = self.hearth_demo.as_mut().filter(|_| settled) {
            let brush = self.brush.material();
            let built = (self.player).with_hands(true, brush, |hands| {
                demo.frame(lease.world(), &self.camera, industry, hands, dt_s)
            });
            if let Some(event) = built {
                lease.emit(event);
            }
        }
        let world = &*lease.world();
        let changed = self
            .player
            .with_hands(free, self.brush.material(), |hands| {
                if let Some(demo) = self.industry_demo.as_mut().filter(|_| settled) {
                    let as_player = hands.free;
                    demo.frame(world, &self.camera, industry, &mut self.micro, hands, dt_s);
                    hands.free = as_player;
                }
                (self.build).frame(world, &self.camera, industry, hands, dt_s as f32)
            });
        if changed {
            industry.save();
            self.player.save(&self.camera);
        } else {
            industry.frame(dt_s);
        }
    }

    /// How picking treats chunks that are not loaded: in the streamed world they are solid
    /// (you cannot dig into or place through terrain that has not arrived yet).
    fn pick_policy(&self) -> UnloadedPolicy {
        if self.session.is_some() {
            UnloadedPolicy::Hit
        } else {
            UnloadedPolicy::Air
        }
    }

    /// Dig (`left`) or place (`!left`) at the crosshair. Returns the event describing the change
    /// for the simulation subsystems.
    fn edit(&mut self, lease: &mut Lease<'_>, left: bool) -> Option<SimEvent> {
        // The debug brush is a fly-mode tool; survival digging and placing come with the
        // inventory (M6 task B).
        if !self.player.is_fly() {
            return None;
        }
        if left && self.granular.pour_mode {
            return None; // left click pours (see `Game::pour`)
        }
        let eye = self.camera.position_m;
        let forward = self.camera.forward();
        let terrain = editing::pick(
            lease.world(),
            &self.registry,
            eye,
            forward,
            self.pick_policy(),
        );
        // Hunting: an animal within reach and in front of the terrain is harvested instead.
        if left
            && let Some(animals) = self.animals.as_mut()
            && animals.harvest_at_crosshair(
                eye,
                forward.as_dvec3(),
                terrain.as_ref().map(|h| h.distance_m),
            )
        {
            return None;
        }
        // Moving debris is not in the voxel world: pick it too, the nearest hit wins. Digging it
        // is queued as an event (applied at the next tick boundary); placing against it is
        // refused.
        let body =
            self.sim
                .structural()
                .pick(eye, forward, editing::PICK_DISTANCE_M, self.sim.alpha());
        if let Some(b) = body
            && terrain.as_ref().is_none_or(|h| b.distance_m < h.distance_m)
        {
            if left {
                let view = self.sim.structural();
                let material = view.material_at(b.body, b.local_point_m, b.local_dir);
                let cue = material.and_then(|m| Cue::stroke(&self.registry, m));
                self.brush_cues.extend(cue);
            }
            return left.then(|| editing::dig_body_event(&b, &self.brush));
        }
        let hit = terrain?;
        if !lease.world().is_loaded(hit.voxel.chunk()) {
            return None;
        }
        if left {
            let material = lease.world().get(hit.voxel).material();
            if editing::dig(lease.world(), &hit, eye, forward, &self.brush) > 0 {
                let at_m = Some(hit.voxel.center_world_m().as_dvec3());
                let cue = Cue::stroke(&self.registry, material);
                self.brush_cues.extend(cue.map(|c| Cue { at_m, ..c }));
            }
        } else {
            editing::place(lease.world(), &self.registry, &hit, &self.brush);
        }
        let reach = (self.brush.radius_m / VOXEL_SIZE_M).ceil() as i32 + 2;
        let r = cw_core::glam::IVec3::splat(reach);
        let region = VoxelBox::new(
            VoxelPos(hit.voxel.0 - r),
            VoxelPos(hit.voxel.0 + r + cw_core::glam::IVec3::ONE),
        );
        Some(if left {
            SimEvent::VoxelsRemoved { region }
        } else {
            SimEvent::VoxelsAdded { region }
        })
    }
}

/// A `--screenshot` run that keeps the egui windows (`--set shot_ui=1`; the sculpting demo has
/// its strip on unless `shot_ui=0`).
fn shot_ui(opts: &Options) -> bool {
    let value = |key| sim_hydro::override_value(&opts.overrides, key);
    let on = value(SHOT_UI_KEY).or_else(|| value(crate::micro_sculpt::DEMO_KEY));
    opts.screenshot.is_some() && on.is_some_and(|v| v > 0.5)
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
                vsync: !(self.opts.bench_render || self.opts.bench_gpu_headless),
                optional_features: wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::RG11B10UFLOAT_RENDERABLE
                    | wgpu::Features::BGRA8UNORM_STORAGE
                    | wgpu::Features::SHADER_F16
                    | wgpu::Features::TEXTURE_COMPRESSION_BC,
                max_buffer_limits: true,
                // The smooth renderer's fused resolve writes the surface directly.
                storage_surface: self.opts.renderer == RendererKind::Smooth
                    && taa_fused(&self.opts),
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
            self.controls_open = false;
            self.pack_open = false;
        } else {
            let _ = gfx.window.set_cursor_grab(CursorGrabMode::None);
            gfx.window.set_cursor_visible(true);
        }
        self.grabbed = on;
        self.input.left_held = false;
        self.input.right_held = false;
    }

    /// Runs the fixed simulation steps the elapsed time requires (see `SimHost::advance`).
    fn advance_simulation(&mut self, dt_s: f64) -> Result<()> {
        // Scripted runs step the simulation in fixed 1/60 s frames so they are reproducible.
        let scripted = self.opts.smoke_test
            || self.opts.bench_render
            || self.opts.bench_gpu_headless
            || self.opts.screenshot.is_some()
            || self.game.as_ref().is_some_and(|g| g.demo.is_some());
        let dt_s = if scripted { 1.0 / 60.0 } else { dt_s };
        if let Some(game) = self.game.as_ref() {
            // The player ticks after the subsystems of every tick (the hook of the host), with
            // the input of the last frame.
            game.sim.advance(dt_s);
            if !game.sim.is_threaded() {
                game.sim.lease()?.run_inline();
            }
        }
        Ok(())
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
        if let Err(e) = self.advance_simulation(dt_s) {
            self.fail(event_loop, e);
            return;
        }

        if self.opts.smoke_test && self.started.elapsed() > SMOKE_TEST_TIMEOUT {
            self.fail(
                event_loop,
                anyhow!("smoke test timed out before rendering enough frames"),
            );
            return;
        }
        match self.draw_frame(dt_s) {
            Ok(true) => {
                if let Some(on) = self.game.as_mut().and_then(|g| g.sculpt.take_grab()) {
                    self.set_grab(on);
                }
                self.frames_presented += 1;
                if let Some(game) = self.game.as_mut() {
                    let (sim_ms, _) = game.sim.last_frame();
                    let names = game.sim.subsystem_names();
                    let ticks = game.sim.take_tick_samples();
                    bench::log_slow_ticks(&names, &ticks);
                    let subsystems = if self.span.is_some() {
                        game.sim.subsystem_summary()
                    } else {
                        String::new()
                    };
                    let sample = FrameSample {
                        subsystems: &subsystems,
                        dt_s,
                        cpu_ms: frame_start.elapsed().as_secs_f64() * 1000.0,
                        phases: &self.phases,
                        sim_ms,
                        counters: game.sim.counters(),
                        offscreen: self.offscreen_frame,
                        world_skipped: self.world_skip_run > 0,
                        names: &names,
                        ticks: &ticks,
                    };
                    self.perf.record(&sample);
                    if self.span.as_mut().is_some_and(|span| span.record(&sample)) {
                        event_loop.exit();
                    }
                }
                if self.opts.smoke_test {
                    self.smoke_progress(event_loop);
                }
                if std::mem::take(&mut self.resume_requested) {
                    self.set_grab(true);
                }
                if self.screenshot_done || self.demo_done || self.quit_requested {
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
        let (fps, frame_ms) = (self.stats.fps(), self.stats.frame_ms());
        let move_input = self.move_input();
        let grabbed = self.grabbed;
        let bench_info = self.bench.as_ref().map(|b| (b.frame, b.flight_frame));
        // Scripted runs advance the demo in fixed 1/60 s steps so frames are reproducible.
        let demo_run = self.game.as_ref().is_some_and(|g| g.demo.is_some());
        let demo_dt_s = if self.opts.smoke_test
            || self.opts.bench_render
            || self.opts.bench_gpu_headless
            || self.opts.screenshot.is_some()
            || demo_run
        {
            1.0 / 60.0
        } else {
            dt_s
        };
        let (Some(gfx), Some(game)) = (self.gfx.as_mut(), self.game.as_mut()) else {
            return Ok(false);
        };
        // The world for this frame: everything below that edits or reads it (input edits,
        // streaming, upload, picking, scripted scenes) runs only with a lease. With the
        // simulation on its own thread a tick may be in flight (`None`): the frame then skips
        // that work and draws what the GPU already has, instead of waiting for the tick.
        let sim = Arc::clone(&game.sim);
        let mut lease = sim.try_lease()?;
        if let Some(l) = lease.as_ref() {
            l.note_wait();
        }
        self.world_skip_run = if lease.is_none() {
            self.world_skip_run + 1
        } else {
            0
        };

        // Player and editing.
        if let Some((frame, flight_frame)) = bench_info {
            let (pos, yaw, pitch) = if let Some(session) = game.session.as_ref() {
                let plan = &session.setup.plan;
                world::flight_pose(&session.flight, flight_frame.unwrap_or(0), |x, z| {
                    world::surface_m(plan, x, z)
                })
            } else if let Some(lease) = lease.as_mut() {
                let world = lease.world();
                let bounds = world.bounds();
                let half =
                    f64::from(bounds.max.0.x - bounds.min.0.x) * f64::from(VOXEL_SIZE_M) * 0.5;
                let centre = (
                    f64::from(bounds.max.0.x + bounds.min.0.x) * 0.5 * f64::from(VOXEL_SIZE_M),
                    f64::from(bounds.max.0.z + bounds.min.0.z) * 0.5 * f64::from(VOXEL_SIZE_M),
                );
                bench::camera_pose(frame.saturating_sub(WARMUP_FRAMES), centre, half, |x, z| {
                    terrain_top_m(world, x, z)
                })
            } else {
                (
                    game.camera.position_m,
                    game.camera.yaw.to_degrees(),
                    game.camera.pitch.to_degrees(),
                )
            };
            game.camera = FlyCamera {
                position_m: pos,
                yaw: yaw.to_radians(),
                pitch: pitch.to_radians(),
                ..game.camera
            };
        } else if grabbed {
            let (dx, dy) = std::mem::take(&mut self.input.mouse_delta);
            game.camera.look(dx, dy);
            let notches = std::mem::take(&mut self.input.wheel_notches);
            if game.player.is_fly() {
                game.camera.scroll_speed(notches);
                game.camera.update(move_input, dt_s);
            }
            if self.input.left_held
                && game.granular.pour_mode
                && let Some(lease) = lease.as_mut()
            {
                game.pour(lease);
            }
            if self.input.left_held || self.input.right_held {
                self.input.edit_cooldown_s -= dt_s as f32;
                // Without the world the edit waits for the next frame that has it.
                if self.input.edit_cooldown_s <= 0.0
                    && let Some(lease) = lease.as_mut()
                {
                    self.input.edit_cooldown_s = EDIT_REPEAT_S;
                    if self.input.left_held
                        && let Some(event) = game.edit(lease, true)
                    {
                        lease.emit(event);
                    }
                    if self.input.right_held
                        && let Some(event) = game.edit(lease, false)
                    {
                        lease.emit(event);
                    }
                }
            }
        } else {
            self.input.mouse_delta = (0.0, 0.0);
            self.input.wheel_notches = 0.0;
        }
        // The player: in survival mode the camera sits at the eye (interpolated between the last
        // two ticks), the keys of this frame are applied at the next tick; in fly mode the
        // body follows the camera.
        game.player.sample_input(
            &self.input.keys,
            (game.camera.yaw, game.camera.pitch),
            (
                grabbed && self.input.left_held,
                grabbed && self.input.right_held,
            ),
            grabbed,
        );
        let display_tick = game.sim.display_tick();
        game.player
            .frame(&mut game.camera, display_tick, bench_info.is_some());
        // Streaming: load and unload chunks around the camera, move the render window.
        let stream_started = Instant::now();
        if let Some(session) = game.session.as_mut() {
            if let Some(lease) = lease.as_mut() {
                session.streamer.update(
                    lease.world(),
                    game.camera.position_m,
                    game.camera.forward(),
                );
            }
            game.renderer
                .set_window_centre(chunk_of(game.camera.position_m));
        }
        let stream_ms = stream_started.elapsed().as_secs_f64() * 1000.0;
        self.phases.stream_ms = stream_ms;
        if let Some(climate) = game.climate.as_mut() {
            let at = game.camera.position_m;
            climate.frame(at.x, at.z);
            climate.move_sun(&mut game.day_sun, &mut game.settings, at.z, display_tick);
        }
        game.collect_harvests();
        game.regrow_berries();
        if let Some(smooth) = game.renderer.smooth_mut() {
            let snapshot = game.climate.as_ref().map(|c| c.handle.snapshot());
            let full_mm = game
                .climate
                .as_ref()
                .map_or(1.0, ClimateTool::cloud_full_mm);
            let camera = (game.camera.position_m.x, game.camera.position_m.z);
            if let Some(weather) =
                game.cloud_bridge
                    .update(smooth.cloud_data(), camera, snapshot.as_deref(), full_mm)
            {
                smooth.set_cloud_weather(&gfx.gpu.queue, &weather);
            }
            // The wind near the ground sways the vegetation (the renderer keeps a light breeze).
            smooth.set_surface_wind(cw_render_smooth::wind::SurfaceWind {
                wind_m_s: crate::vegetation::surface_wind_m_s(
                    snapshot.as_deref(),
                    camera,
                    smooth.cloud_data().wind_m_s,
                ),
                time_s: self.started.elapsed().as_secs_f64(),
            });
            // Rain, snow, wet surfaces, snow cover and the season.
            let weather = crate::weather::from_climate(
                snapshot.as_deref(),
                game.climate.as_ref().map(ClimateTool::weather_params),
                camera,
                self.started.elapsed().as_secs_f64(),
            );
            smooth.set_weather(game.weather_bridge.apply(weather));
        }
        if let Some(hydro) = game.hydro.as_mut() {
            let hydro_started = Instant::now();
            hydro.frame(game.camera.position_m.x, game.camera.position_m.z);
            self.phases.hydro_ms = hydro_started.elapsed().as_secs_f64() * 1000.0;
            let grid_started = Instant::now();
            game.renderer
                .set_water_grid(&gfx.gpu.device, hydro.water_grid());
            game.renderer.set_water_state(cw_render::WaterState {
                time_s: self.started.elapsed().as_secs_f32(),
                rain: hydro.rain_intensity(),
            });
            self.phases.water_grid_ms = grid_started.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some(atmos) = game.atmos.as_mut() {
            let p = game.camera.position_m;
            atmos.frame([p.x, p.y, p.z]);
            game.renderer
                .set_smoke_grid(&gfx.gpu.device, atmos.smoke_grid());
            if let Some(lease) = lease.as_mut()
                && let Some((at, absolute_y)) = atmos.take_fuel_pile()
            {
                place_fuel_pile(lease.world(), &game.registry, at, absolute_y);
            }
        }
        if game.debug_dig_pending
            && let Some(lease) = lease.as_mut()
        {
            let ready = game.session.as_ref().is_none_or(|s| s.streamer.is_idle());
            if ready {
                let eye = game.camera.position_m;
                let forward = game.camera.forward();
                let hit = editing::pick(
                    lease.world(),
                    &game.registry,
                    eye,
                    forward,
                    game.pick_policy(),
                );
                match hit {
                    Some(hit) if lease.world().is_loaded(hit.voxel.chunk()) => {
                        let brush = Brush {
                            radius_m: DEBUG_DIG_RADIUS_M,
                            ..game.brush.clone()
                        };
                        let changed = editing::dig(lease.world(), &hit, eye, forward, &brush);
                        let reach = (DEBUG_DIG_RADIUS_M / VOXEL_SIZE_M).ceil() as i32 + 2;
                        let r = cw_core::glam::IVec3::splat(reach);
                        lease.emit(SimEvent::VoxelsRemoved {
                            region: VoxelBox::new(
                                VoxelPos(hit.voxel.0 - r),
                                VoxelPos(hit.voxel.0 + r + cw_core::glam::IVec3::ONE),
                            ),
                        });
                        tracing::info!(changed_voxels = changed, voxel = ?hit.voxel.0, "debug dig");
                        game.debug_dig_pending = false;
                        game.frames_since_dig = Some(0);
                    }
                    // The streamed world keeps trying until the terrain under the crosshair
                    // has arrived; the test scene digs once.
                    _ => game.debug_dig_pending = game.session.is_some(),
                }
            }
        }
        if let Some(n) = game.frames_since_dig.as_mut() {
            *n += 1;
        }
        let sync_started = Instant::now();
        let mut sync_ms = 0.0;
        if let Some(lease) = lease.as_mut() {
            let settling =
                is_scripted(&self.opts) && game.session.as_ref().is_some_and(|s| !s.settled_once);
            let budget = if settling {
                SCRIPTED_SETTLE_SYNC_BUDGET
            } else {
                SYNC_BUDGET
            };
            game.last_sync = if game.session.is_some() {
                game.renderer
                    .sync_world_budgeted(&gfx.gpu.queue, lease.world(), budget)
            } else {
                game.renderer.sync_world(&gfx.gpu.queue, lease.world())
            };
            sync_ms = game.renderer.last_sync_ms();
        } else if game.session.is_some() {
            // No world this frame: the meshing threads still get their next jobs.
            game.renderer.pump_meshing(&gfx.gpu.queue, SYNC_BUDGET);
            sync_ms = game.renderer.last_sync_ms();
        }
        self.phases.sync_ms = sync_started.elapsed().as_secs_f64() * 1000.0;
        // Dynamic boxes: the scripted demo (the simulation subsystems append theirs here too).
        game.dyn_boxes.clear();
        if game.dyn_demo_count > 0 {
            let ready = game.session.as_ref().is_none_or(|s| s.idle_frames >= 5);
            if game.dyn_demo.is_none()
                && ready
                && let Some(lease) = lease.as_mut()
            {
                // Swarm anchored on the ground 12 m ahead of the camera.
                let flat = cw_core::glam::DVec3::new(
                    f64::from(game.camera.forward().x),
                    0.0,
                    f64::from(game.camera.forward().z),
                )
                .normalize_or(cw_core::glam::DVec3::Z);
                let at = game.camera.position_m + flat * DYN_DEMO_AHEAD_M;
                let ground = terrain_top_m(lease.world(), at.x, at.z);
                let count = if game.dyn_demo_count == usize::MAX {
                    0
                } else {
                    game.dyn_demo_count
                };
                game.dyn_demo = Some(DynDemo::new(
                    &game.registry,
                    DVec3::new(at.x, ground, at.z),
                    count,
                ));
            }
            if let Some(demo) = game.dyn_demo.as_ref() {
                game.dyn_demo_time_s += demo_dt_s;
                demo.boxes(game.dyn_demo_time_s, &mut game.dyn_boxes);
            }
        }
        let mut granular_events = Vec::new();
        let frame = DemoFrame {
            tick: game.sim.tick_index().0,
            ready: game.session.as_ref().is_none_or(|s| s.idle_frames >= 5),
            camera_m: game.camera.position_m,
            forward: game.camera.forward(),
        };
        if let Some(lease) = lease.as_mut() {
            game.granular.run_demo(
                lease.world(),
                &game.registry,
                &frame,
                terrain_top_m,
                &mut granular_events,
            );
            for event in granular_events {
                lease.emit(event);
            }
        }
        game.granular
            .append_boxes(game.sim.since_tick_s() as f32, &mut game.dyn_boxes);
        if let Some(trench) = game.trench.as_mut()
            && let Some(lease) = lease.as_mut()
        {
            let ready = game.session.as_ref().is_none_or(Session::settled);
            let (world, mut events) = lease.parts();
            trench.update(world, &mut events, ready);
        }
        if let Some(demo) = game.collapse_demo.as_mut()
            && let Some(lease) = lease.as_mut()
        {
            let ready = game.session.as_ref().is_none_or(Session::settled);
            let (world, mut events) = lease.parts();
            demo.update(
                world,
                &game.registry,
                &mut events,
                sim.structural(),
                (game.camera.position_m, game.camera.forward()),
                ready,
            );
        }
        if let Some(fluid) = game.fluid.as_mut()
            && let Some(lease) = lease.as_mut()
        {
            let ready = game.session.as_ref().is_none_or(Session::settled);
            let (world, mut events) = lease.parts();
            fluid.frame(
                world,
                &mut events,
                ready,
                game.hydro.as_ref().map(|h| &h.handle),
            );
        }
        let mut demo_output = None;
        if let Some(demo) = game.demo.as_mut()
            && let Some(lease) = lease.as_mut()
        {
            let ready = game.session.as_ref().is_none_or(Session::settled);
            let (world, mut events) = lease.parts();
            let mut ctx = crate::m5_demo::DemoCtx {
                world,
                registry: &game.registry,
                sim: &mut events,
                atmos: game.atmos.as_mut(),
                hydro: game.hydro.as_ref().map(|h| &h.handle),
                camera: &mut game.camera,
                ready,
                ground_m: &terrain_top_m,
            };
            demo_output = Some(demo.frame(&mut ctx));
        }
        if let Some(demo) = game.demo6.as_mut()
            && let Some(lease) = lease.as_mut()
        {
            let ready = game.session.as_ref().is_none_or(Session::settled);
            let (world, mut events) = lease.parts();
            let mut ctx = crate::m6_demo::Ctx {
                world,
                registry: &game.registry,
                sim: &mut events,
                atmos: game.atmos.as_ref(),
                hydro: game.hydro.as_ref().map(|h| &h.handle),
                player: &game.player,
                ready,
                ground_m: &terrain_top_m,
            };
            demo_output = Some(demo.frame(&mut ctx));
        }
        if let Some(o) = demo_output.as_ref()
            && let Some((from, to)) = o.perf_span
        {
            self.span = Some(PerfSpan::new(from, to));
        }
        if let Some(smooth) = game.renderer.smooth_mut() {
            // Bodies draw as their trees or from their voxels; boxes only while a mesh waits.
            let resolver = game.proxies.get_or_insert_with(|| {
                crate::body_proxies::ProxyResolver::new(game.sim.structural())
            });
            if game.lab.is_some() && game.standing_rev.is_none() {
                resolver.set_standing(game.lab_targets.clone());
                game.standing_rev = Some(0);
            }
            let (bodies, events) = resolver.update(
                game.sim.structural(),
                smooth.material_table(),
                game.sim.alpha(),
            );
            // The reports are taken already: without the world this frame, the events wait.
            game.proxy_events.extend(events);
            if let Some(lease) = lease.as_mut() {
                for e in game.proxy_events.drain(..) {
                    lease.emit(e);
                }
            }
            let frame = smooth.set_bodies(&bodies);
            if !frame.pending.is_empty() {
                let mut boxes = Vec::new();
                sim_structural::append_boxes(
                    game.sim.structural(),
                    game.sim.alpha(),
                    &mut game.body_boxes,
                    &mut boxes,
                );
                game.dyn_boxes.extend(
                    boxes
                        .into_iter()
                        .filter(|b| frame.pending.binary_search(&b.id).is_ok()),
                );
            }
            if let Some(demo) = game.fell_demo.as_mut()
                && let Some(lease) = lease.as_mut()
            {
                let tick = game.sim.tick_index().0;
                let (world, mut events) = lease.parts();
                let r: &crate::body_proxies::ProxyResolver = resolver;
                demo.update(
                    world,
                    &game.registry,
                    &mut events,
                    &game.lab_targets,
                    &|b| r.tree_body(b),
                    game.sim.structural(),
                    tick,
                    &mut game.camera,
                );
                if let Some(boulders) = demo.take_boulders() {
                    smooth.set_physical_props(world, &boulders);
                }
            }
            if game.lab.is_some() && resolver.revision() != game.felled_drawn {
                game.felled_drawn = resolver.revision();
                let felled = resolver.felled();
                let standing: Vec<cw_render_smooth::SmoothTreeInstance> = game
                    .lab_trees
                    .iter()
                    .filter(|t| {
                        !felled.contains(&crate::smooth_trees::tree_key(t.seed, t.anchor_m))
                    })
                    .copied()
                    .collect();
                smooth.set_trees(&standing);
            }
        } else {
            sim_structural::append_boxes(
                game.sim.structural(),
                game.sim.alpha(),
                &mut game.body_boxes,
                &mut game.dyn_boxes,
            );
        }
        if game.lab.is_none()
            && let Some(session) = game.session.as_ref()
        {
            if let Some(smooth) = game.renderer.smooth_mut() {
                if let Some(lease) = lease.as_mut() {
                    if let Some(resolver) = game.proxies.as_mut() {
                        game.smooth_trees.set_hidden(resolver.felled());
                    }
                    game.smooth_trees.update(
                        game.camera.position_m,
                        &session.setup.source,
                        lease.world(),
                        smooth,
                    );
                    if let Some(resolver) = game.proxies.as_mut()
                        && game.standing_rev != Some(game.smooth_trees.revision)
                    {
                        game.standing_rev = Some(game.smooth_trees.revision);
                        resolver.set_standing(game.smooth_trees.targets());
                    }
                    let moved = game.props_at.is_none_or(|at| {
                        (game.camera.position_m - at).with_y(0.0).length() > PROP_RESCAN_M
                    });
                    if moved {
                        game.props_at = Some(game.camera.position_m);
                        let props = crate::body_proxies::physical_props_near(
                            &session.setup.source,
                            game.camera.position_m,
                        );
                        smooth.set_physical_props(lease.world(), &props);
                    }
                }
            } else {
                if let Some(lease) = lease.as_mut() {
                    game.far_trees.update(
                        game.camera.position_m,
                        &session.setup.source,
                        &session.setup.plan,
                        lease.world(),
                    );
                }
                game.far_trees.append_boxes(&mut game.dyn_boxes);
            }
        }
        // The walking player and the drawn animals part the grass and the understory.
        let mut bend = Vec::new();
        let feet = game.player.walking_feet(game.camera.position_m);
        crate::vegetation::bend_actors(feet, &[], &[], &mut bend);
        if let Some(animals) = game.animals.as_mut() {
            if let Some(smooth) = game.renderer.smooth_mut() {
                // Procedural quadrupeds; the boxes stay for machines and debris.
                let world = lease.as_mut().map(|l| &*l.world());
                let mut fauna = Vec::new();
                let dt_s = animals.fauna_instances(
                    game.camera.position_m,
                    game.sim.display_tick(),
                    world.map(|w| (w, &*game.registry)),
                    &mut fauna,
                );
                smooth.set_fauna(animals.anatomy(), &fauna, dt_s);
                crate::vegetation::bend_actors(feet, &fauna, animals.anatomy(), &mut bend);
                // Shrubs and saplings to hide in and browse at (the scatter rules say which).
                let centre = game.camera.position_m;
                animals.refresh_understory(|| {
                    smooth.understory_cover(centre, crate::sim_animals::UNDERSTORY_RADIUS_M)
                });
            } else {
                animals.append_boxes(game.camera.position_m, &mut game.dyn_boxes);
            }
        }
        if let Some(smooth) = game.renderer.smooth_mut() {
            bend.extend(game.sculpt.bend_actor());
            bend.extend_from_slice(game.wiring.bend_actors());
            if let Some(industry) = game.industry.as_ref() {
                bend.extend(crate::machine_build::clearings(industry));
            }
            if let Some(demo) = game.industry_demo.as_ref() {
                bend.extend_from_slice(demo.bend_actors());
            }
            smooth.set_bend_actors(&bend);
        }
        if let Some(industry) = game.industry.as_ref() {
            let smooth = matches!(game.renderer, RenderBackend::Smooth(_));
            industry.append_boxes(smooth, &mut game.dyn_boxes);
            game.build.append_preview(industry, &mut game.dyn_boxes);
        }
        game.renderer
            .set_dynamic_boxes(&gfx.gpu.device, &game.dyn_boxes, demo_dt_s as f32);
        let mut point_lights: Vec<cw_render::PointLight> = Vec::new();
        if let Some(industry) = game.industry.as_ref() {
            industry.append_lights(&mut point_lights);
        }
        // Placed micro-components: the scripted demo and "Place in World" need the world; they
        // run on the turbines' taps or the bench battery, and the smooth renderer draws them
        // (their glowing ones become point lights there).
        if let Some(l) = lease.as_mut() {
            game.work_machines(l, demo_dt_s);
            if let Some(nature) = game.nature.as_mut() {
                nature.frame(l, demo_dt_s);
            }
            game.micro.place_demo(l.world(), &game.camera);
            game.sculpt.update_world(
                l.world(),
                &game.camera,
                &mut game.micro,
                game.workbench.as_mut(),
            );
            if game.sculpt.captures_input() {
                game.wiring.cancel();
            }
            game.wiring.frame(
                l.world(),
                &game.camera,
                &mut game.micro,
                &game.player.sculpt_hands(game.lab.is_some()),
                demo_dt_s as f32,
            );
            game.look_ahead(l.world());
            game.listen_around(l.world());
            if std::mem::take(&mut game.micro_place_requested) {
                match game
                    .workbench
                    .as_ref()
                    .and_then(|w| w.compiled_part().map(|p| (p, w.supply())))
                {
                    Some((part, supply)) => {
                        game.micro
                            .place_at_crosshair(l.world(), &game.camera, part, supply);
                        game.micro.save_if_dirty();
                    }
                    None => game.micro.status = "compile a component first".into(),
                }
            }
        }
        // The sprint widens the view that is drawn, not the setting.
        let settings = RenderSettings {
            fov_y_deg: game.settings.fov_y_deg + game.player.fov_kick_deg(),
            ..game.settings
        };
        game.sculpt.frame(
            demo_dt_s as f32,
            &self.input.keys,
            settings.fov_y_deg,
            (gfx.gpu.config.width, gfx.gpu.config.height),
            &mut game.micro,
            game.workbench.as_mut(),
            &game.player.sculpt_hands(game.lab.is_some()),
        );
        game.micro.step(game.industry.as_ref(), demo_dt_s);
        game.play_sounds(demo_dt_s as f32);
        game.micro.append_lights(&mut point_lights);
        let mut micro_instances = game.micro.instances();
        if let Some(smooth) = game.renderer.smooth_mut() {
            if let Some(industry) = game.industry.as_ref() {
                game.machine_visuals.append(
                    industry,
                    &game.micro.feed_points(),
                    game.micro.wire_stock().map(|s| s.material),
                    &game.registry,
                    &mut micro_instances,
                );
                smooth.set_plumes(&crate::machine_visuals::plumes(industry));
            }
            smooth.set_micro_devices(&micro_instances);
            smooth.set_sculpt_overlay(game.sculpt.overlay());
        }
        let bench_lumens = game
            .workbench
            .as_ref()
            .map_or(0.0, crate::workbench::WorkbenchTool::lamp_lumens);
        game.night_lights.append(
            demo_dt_s,
            game.camera.position_m,
            game.camera.forward(),
            bench_lumens,
            &mut point_lights,
        );
        if let Some(atmos) = game.atmos.as_ref() {
            for (pos, count) in atmos.handle.fire_lights() {
                let scale = (count as f32).sqrt().clamp(1.0, 6.0);
                point_lights.push(cw_render::PointLight {
                    position_m: [pos[0], pos[1] + 0.35, pos[2]],
                    radius_m: 4.5 + 1.2 * scale,
                    color: [1.0, 0.45, 0.10],
                    intensity: 1.6 + 0.8 * scale,
                    flicker: 0.9,
                });
            }
        }
        if point_lights.len() > cw_render::MAX_POINT_LIGHTS {
            // The voxel renderer takes the first lights (the smooth one picks the nearest in view
            // itself); nearest first, ties in the order they were added.
            let cam = game.camera.position_m;
            point_lights.sort_by(|a, b| {
                let da = (DVec3::from_array(a.position_m) - cam).length_squared();
                let db = (DVec3::from_array(b.position_m) - cam).length_squared();
                da.total_cmp(&db)
            });
            point_lights.truncate(cw_render::MAX_POINT_LIGHTS);
        }
        game.renderer.set_point_lights(&point_lights);
        if stream_ms + sync_ms > 40.0 {
            tracing::warn!(stream_ms, sync_ms, sync = ?game.last_sync, "slow frame");
        }
        if let Some(session) = game.session.as_mut()
            && let Some(lease) = lease.as_mut()
        {
            let busy = !session.streamer.is_idle()
                || lease.world().pending_dirty_chunks() > 0
                || game.renderer.backlog_len() > 0;
            session.idle_frames = if busy { 0 } else { session.idle_frames + 1 };
            session.settled_once |= session.settled();
            session.loaded_frames = if session.streamer.is_idle() {
                session.loaded_frames + 1
            } else {
                0
            };
        }

        // Debug UI.
        let egui_started = Instant::now();
        // What the crosshair is on; without the world this frame, the text of the last one.
        if let Some(lease) = lease.as_mut() {
            let looked_at = editing::pick(
                lease.world(),
                &game.registry,
                game.camera.position_m,
                game.camera.forward(),
                game.pick_policy(),
            );
            game.looked_at_text = looked_at.map_or_else(
                || "nothing in range".to_owned(),
                |hit| {
                    if !lease.world().is_loaded(hit.voxel.chunk()) {
                        return format!("unloaded terrain, {:.1} m", hit.distance_m);
                    }
                    let name = game
                        .registry
                        .get(lease.world().get(hit.voxel).material())
                        .map_or("?", |m| m.display_name.as_str());
                    format!(
                        "{name} at ({}, {}, {}), {:.1} m",
                        hit.voxel.0.x, hit.voxel.0.y, hit.voxel.0.z, hit.distance_m
                    )
                },
            );
        }
        let looked_at_text = game.looked_at_text.clone();
        let plan_lines: Option<[String; 3]> = game.session.as_ref().map(|s| {
            let plan = &s.setup.plan;
            let (x, z) = (
                game.camera.position_m.x as f32,
                game.camera.position_m.z as f32,
            );
            let biome = plan
                .biome_names()
                .get(usize::from(plan.biome_id(x, z)))
                .map_or("?", String::as_str);
            let rock = plan
                .province_names()
                .get(usize::from(plan.rock_id(x, z)))
                .map_or("?", String::as_str);
            let water = plan.water_level_m(x, z);
            [
                format!("Plan: {biome} biome, {rock} rock"),
                format!(
                    "Ground {:.1} m, water {}, sediment {:.1} m",
                    plan.height_m(x, z),
                    if water.is_nan() {
                        "none".to_owned()
                    } else {
                        format!("{water:.1} m")
                    },
                    plan.sediment_m(x, z)
                ),
                format!(
                    "{:.1} C, {:.0} mm/yr, slope {:.2}",
                    plan.temperature_k(x, z) - 273.15,
                    plan.precipitation_mm(x, z),
                    plan.slope(x, z)
                ),
            ]
        });
        let stream_lines: Option<[String; 4]> = game.session.as_ref().map(|s| {
            let st = s.streamer.stats();
            let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
            let save = match &st.last_save {
                None => "no save yet".to_owned(),
                Some(save) => match &save.error {
                    Some(e) => format!("SAVE FAILED: {e}"),
                    None => format!(
                        "saved {} chunks in {:.0} ms, {:.0} s ago",
                        save.chunks,
                        save.duration.as_secs_f64() * 1000.0,
                        save.finished.elapsed().as_secs_f64()
                    ),
                },
            };
            [
                format!(
                    "Chunks: {} mixed, {} uniform, {} air ({:.0} MiB)",
                    st.loaded_mixed,
                    st.loaded_uniform,
                    st.loaded_air,
                    mib(st.memory_bytes)
                ),
                format!(
                    "Streaming: {} in flight, {} queued, +{:.0}/s -{:.0}/s, {} errors",
                    st.in_flight, st.queued, st.inserts_per_s, st.unloads_per_s, st.load_errors
                ),
                format!(
                    "Modified {} chunks, max stream update {:.1} ms",
                    st.modified, st.max_update_ms
                ),
                save,
            ]
        });
        game.world_stats_age += 1;
        game.stats_stale |= game.last_sync.bricks_examined > 0;
        if game.session.is_none()
            && game.world_stats_age >= WORLD_STATS_INTERVAL_FRAMES
            && game.stats_stale
            && let Some(lease) = lease.as_mut()
        {
            game.world_stats_age = 0;
            game.stats_stale = false;
            game.world_stats = lease.world().stats();
        }
        let world_stats = game.world_stats;
        // The world is not needed any more this frame: the simulation can tick while the frame is
        // drawn and presented.
        drop(lease);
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
        if let Some(lab) = game.lab.as_mut() {
            lab.advance(demo_dt_s, &mut game.settings);
            if std::mem::take(&mut lab.speed_dirty) {
                // The fell demo needs the fall in real time even with the Lab clock stopped.
                let speed = if game.fell_demo.is_some() {
                    1.0
                } else {
                    lab.speed().max(0.0)
                };
                game.sim.set_speed(speed);
            }
            lab_reload::process(
                lab,
                !(self.opts.screenshot.is_some() || self.opts.bench_gpu_headless),
                game.renderer.voxel_mut(),
                &gfx.gpu.device,
                &gfx.gpu.queue,
                &game.registry,
                lab_reload::LiveData {
                    plants: game.plants.as_ref().map(|p| &p.handle),
                    animals: game.animals.as_mut(),
                    industry: game.industry.as_mut(),
                },
            );
        }
        let adapter = gfx.gpu.adapter_info();
        let input = gfx.egui_state.take_egui_input(&gfx.window);
        let is_smooth = matches!(game.renderer, RenderBackend::Smooth(_));
        let mut mesher_choice: Option<MesherKind> = None;
        let mut tier = game.renderer.smooth_mut().map(|s| s.tree_tier());
        let tier_before = tier;
        let debug_open = (self.debug_open).unwrap_or_else(|| game.player.is_fly());
        let mut controls = cw_ui::ControlsOutput::default();
        let output = gfx.egui_ctx.run_ui(input, |ui| {
            let ctx = ui.ctx().clone();
            // The workspace has the screen to itself: its strip, the workbench on request.
            let sculpting = game.sculpt.captures_input();
            if !sculpting {
                draw_crosshair(&ctx);
            }
            game.sculpt.hud(&ctx, &game.micro);
            game.wiring.hud(&ctx);
            if !sculpting {
                game.build.hud(&ctx);
                game.player.hud(&ctx, game.industry.as_mut(), self.pack_open);
                let (hands, fire) = (game.player.hand_prompt(), game.player.roast_prompt());
                let (machine, hands) = (game.build.line(), hands.as_deref());
                if let Some(line) = game.prompt.line(machine, hands, fire.as_deref()) {
                    cw_ui::crosshair_prompt(&ctx, &line);
                }
                if self.controls_open {
                    let mut sound = game.audio.settings();
                    controls = cw_ui::controls_card(&ctx, &mut sound);
                    game.audio.apply(&sound);
                } else if !self.pack_open {
                    cw_ui::controls_hint(&ctx);
                }
            }
            game.understory.hud(&ctx, dt_s);
            if let Some(lab) = game.lab.as_mut().filter(|_| !sculpting && debug_open) {
                lab.ui(
                    &ctx,
                    &mut game.camera,
                    &mut game.settings,
                    game.plants.as_mut(),
                    game.animals.as_mut(),
                    game.industry.as_mut(),
                    tier.as_mut(),
                );
            }
            if let Some(workbench) = game.workbench.as_mut() {
                let rows = game.micro.rows();
                let out = workbench.ui(
                    &ctx,
                    demo_dt_s,
                    &rows,
                    game.micro.world().bench_on,
                    &game.micro.status,
                );
                game.micro_place_requested |= out.place;
                game.micro.apply(&out);
            }
            if sculpting || !debug_open {
                return;
            }
            let max_panel_h = (ctx.content_rect().height() - 48.0).max(240.0);
            egui::Window::new("Debug")
                .resizable([false, true])
                .vscroll(true)
                .default_height(max_panel_h)
                .max_height(max_panel_h)
                .show(&ctx, |ui| {
                    ui.label(format!("FPS: {fps:.0}   frame {frame_ms:.2} ms"));
                    if game.lab.is_none() && game.session.is_some() && !is_smooth {
                        let (trees, boxes) = game.far_trees.counts();
                        ui.checkbox(
                            &mut game.far_trees.enabled,
                            format!("Distant tree proxies ({trees} trees, {boxes} boxes)"),
                        );
                    }
                    match gpu_timings {
                        Some(t) if is_smooth => ui.label(format!(
                            "GPU: {:.2} ms (3 shadow cascades + main pass)",
                            t.total_ms
                        )),
                        Some(t) => ui.label(format!(
                            "GPU: {:.2} ms (rays {:.2}, shadow {:.2}, light {:.2}, smoke {:.2}, taa {:.2})",
                            t.total_ms, t.primary_ms, t.shadow_ms, t.lighting_ms, t.smoke_ms, t.taa_ms
                        )),
                        None => ui.label("GPU: n/a (no timestamp queries)"),
                    };
                    ui.label(format!("{} ({:?})", adapter.name, adapter.backend));
                    game.sim.ui(ui);
                    if let Some(climate) = game.climate.as_mut() {
                        climate.ui(ui);
                    }
                    if let Some(smooth) = game.renderer.smooth_mut() {
                        game.weather_bridge.ui(ui, smooth.weather());
                    }
                    if game.lab.is_none()
                        && let Some(plants) = game.plants.as_mut()
                    {
                        plants.ui(ui);
                    }
                    if game.lab.is_none()
                        && let Some(animals) = game.animals.as_mut()
                    {
                        animals.ui(ui);
                    }
                    if game.lab.is_none()
                        && let Some(industry) = game.industry.as_mut()
                    {
                        industry.ui(ui);
                    }
                    if let Some(hydro) = game.hydro.as_mut() {
                        hydro.ui(ui);
                        sim_erosion::ui(&hydro.handle, ui);
                    }
                    if let Some(atmos) = game.atmos.as_mut() {
                        atmos.ui(ui);
                    }
                    if let Some(fluid) = game.fluid.as_ref() {
                        fluid.ui(ui);
                    }
                    game.granular.ui(
                        ui,
                        palette_names
                            .get(game.brush.selected)
                            .map_or("?", String::as_str),
                    );
                    ui.separator();
                    game.player.ui(ui);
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
                    game.day_sun
                        .ui(ui, &mut game.settings, game.climate.is_some());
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
                        egui::Slider::new(&mut game.settings.lod_mid_distance_m, 8.0..=400.0)
                            .logarithmic(true)
                            .text("mid LOD distance (m)"),
                    );
                    ui.add(
                        egui::Slider::new(&mut game.settings.shadow_lod_distance_m, 16.0..=400.0)
                            .logarithmic(true)
                            .text("shadow LOD (m)"),
                    );
                    ui.add(egui::Slider::new(&mut game.settings.ao_strength, 0.0..=1.0).text("AO"));
                    ui.separator();
                    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
                    if let Some(lines) = &stream_lines {
                        for line in lines {
                            ui.label(line);
                        }
                    } else {
                        ui.label(format!(
                            "World: {} chunks, bricks u/p/d {}/{}/{}, {:.0} MiB RAM",
                            world_stats.chunks,
                            world_stats.bricks_by_kind[0],
                            world_stats.bricks_by_kind[1],
                            world_stats.bricks_by_kind[2],
                            mib(world_stats.memory_bytes as u64)
                        ));
                    }
                    if let Some(lines) = &plan_lines {
                        ui.separator();
                        for line in lines {
                            ui.label(line);
                        }
                    }
                    match game.renderer.info() {
                        BackendInfo::Voxel(up) => {
                            ui.label(format!(
                                "GPU: {:.0} MiB, brick slots {} / {}, blocks {} / {}",
                                mib(game.renderer.gpu_bytes()),
                                up.used_slots(),
                                up.pool_capacity(),
                                up.used_blocks(),
                                up.block_capacity()
                            ));
                        }
                        BackendInfo::Smooth(st) => {
                            ui.label(format!("GPU: {:.0} MiB", mib(game.renderer.gpu_bytes())));
                            let mut kind = st.mesher;
                            ui.horizontal(|ui| {
                                for k in [MesherKind::SurfaceNets, MesherKind::DualContouring] {
                                    ui.selectable_value(&mut kind, k, k.label());
                                }
                            });
                            if kind != st.mesher {
                                mesher_choice = Some(kind);
                            }
                            if let Some(tier) = tier.as_mut() {
                                ui.horizontal(|ui| {
                                    ui.label("Botanical trees:");
                                    for t in [TreeDetailTier::Game, TreeDetailTier::Hero] {
                                        ui.selectable_value(tier, t, t.label());
                                    }
                                });
                            }
                            ui.label(format!(
                                "Smooth meshes: {} / {} chunks drawn, {:.2} / {:.2} M triangles, {} queued",
                                st.drawn_chunks,
                                st.total_chunks,
                                st.drawn_triangles as f64 / 1.0e6,
                                st.total_triangles as f64 / 1.0e6,
                                st.pending_chunks
                            ));
                            ui.label(format!(
                                "MSAA: {}x   smooth trees [{}]: {} ({} / {} / {} drawn at LOD 0/1/2), {:.2} M tris, {:.1} MiB, scan {:.1} ms",
                                st.msaa_samples,
                                st.tree_tier.label(),
                                st.tree_count,
                                st.trees_drawn[0],
                                st.trees_drawn[1],
                                st.trees_drawn[2],
                                st.tree_triangles as f64 / 1.0e6,
                                mib(st.tree_vram_bytes),
                                game.smooth_trees.last_scan_ms
                            ));
                            ui.label(format!(
                                "Ground cover: {} grass / {} flowers / {} ferns, {:.1} k tris, {:.1} MiB",
                                st.cover_instances[0],
                                st.cover_instances[1],
                                st.cover_instances[2],
                                st.cover_triangles as f64 / 1.0e3,
                                mib(st.cover_vram_bytes)
                            ));
                            ui.label(format!(
                                "Water: {} chunk meshes, {:.1} k tris drawn ({} hydro patches)   boxes: {} ({} drawn)   lights: {}",
                                st.water_chunks,
                                st.water_triangles as f64 / 1.0e3,
                                st.hydro_patches,
                                st.dynamic_boxes,
                                st.dynamic_drawn,
                                st.point_lights
                            ));
                            ui.label(format!(
                                "LOD chunks (10/20/40/80 cm): {} / {} / {} / {}",
                                st.lod_counts[0],
                                st.lod_counts[1],
                                st.lod_counts[2],
                                st.lod_counts[3]
                            ));
                            ui.label(format!(
                                "Meshing: {:.2} ms/chunk (last {:.2}), {:.0} MiB of meshes",
                                st.avg_ms_per_chunk,
                                st.last_ms_per_chunk,
                                mib(st.mesh_vram_bytes)
                            ));
                        }
                    }
                    ui.label(format!(
                        "Last sync: {} bricks, {} slots, {} grid",
                        game.last_sync.bricks_examined,
                        game.last_sync.slots_written,
                        game.last_sync.grid_entries_written
                    ));
                });
        });
        if let (Some(kind), Some(smooth)) = (mesher_choice, game.renderer.smooth_mut()) {
            smooth.set_mesher(kind);
        }
        if let (Some(t), true, Some(smooth)) =
            (tier, tier != tier_before, game.renderer.smooth_mut())
        {
            smooth.set_tree_tier(&gfx.gpu.queue, t);
        }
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
        let headless_ok = self.opts.smoke_test
            || self.opts.bench_render
            || self.opts.bench_gpu_headless
            || self.opts.screenshot.is_some()
            || self.span.is_some()
            || demo_run;
        self.resume_requested |= controls.resume;
        self.quit_requested |= controls.quit;
        self.phases.egui_ms = egui_started.elapsed().as_secs_f64() * 1000.0;
        let acquire_started = Instant::now();
        // The headless GPU benchmark never touches the swapchain (no vsync, no occlusion), and
        // a screenshot with the UI composes every frame offscreen so it can be read back.
        let compose_ui = shot_ui(&self.opts);
        let acquired = if self.opts.bench_gpu_headless || compose_ui {
            Frame::Skip
        } else {
            gfx.gpu.acquire_frame()?
        };
        let frame = match acquired {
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

        self.phases.acquire_ms = acquire_started.elapsed().as_secs_f64() * 1000.0;
        let encode_started = Instant::now();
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
        self.offscreen_frame = frame.is_none();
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
                        usage: gfx.gpu.config.usage | wgpu::TextureUsages::COPY_SRC,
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
            &game.sculpt.view(&game.camera),
            &settings,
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
        let finished = encoder.finish();
        self.phases.encode_ms = encode_started.elapsed().as_secs_f64() * 1000.0;
        let submit_started = Instant::now();
        queue.submit(extra_buffers.into_iter().chain(Some(finished)));
        // The GPU simulation ticks go right after the frame, a budget's worth each frame, so a
        // 20 Hz tick does not land in one frame (see `cw_gpu::SimSubmitQueue`).
        let budget_ms = game
            .sim_gpu_budget_ms
            .max(game.sim_gpu.pending_est_ms() / SIM_GPU_CATCH_UP_FRAMES);
        game.sim_gpu.drain(queue, budget_ms, game.sim_gpu_max_age);
        game.renderer.end_frame(device);
        if let Some(frame) = frame {
            gfx.window.pre_present_notify();
            frame.present();
        }
        for id in &output.textures_delta.free {
            gfx.egui_renderer.free_texture(id);
        }
        self.phases.submit_ms = submit_started.elapsed().as_secs_f64() * 1000.0;

        let want_frames = self
            .opts
            .screenshot_after_frames
            .unwrap_or(SCREENSHOT_FRAMES);
        let demo_ready = game
            .collapse_demo
            .as_ref()
            .is_none_or(CollapseDemo::shot_ready);
        let demo_ready = demo_ready && game.fluid.as_ref().is_none_or(FluidTool::shot_ready);
        let demo_ready = demo_ready
            && game
                .fell_demo
                .as_ref()
                .is_none_or(crate::fell_demo::FellDemo::shot_ready);
        let demo_ready = demo_ready
            && (game.industry_demo.as_ref())
                .is_none_or(crate::industry_demo::IndustryDemo::shot_ready)
            && (game.hearth_demo.as_ref()).is_none_or(crate::hearth_demo::HearthDemo::shot_ready);
        let screenshot_ready = demo_ready
            && match (self.bench.as_ref(), game.session.as_ref()) {
                // World benchmark: a frame of the flight (counted from the start of the flight).
                (Some(b), Some(_)) => b.flight_frame.is_some_and(|f| f + 1 >= want_frames),
                // Persistent world: wait until everything has streamed in and been uploaded.
                (None, Some(s)) => {
                    self.frames_presented + 1 >= want_frames
                        && (s.idle_frames >= SETTLE_FRAMES
                            || (s.streamer.is_idle()
                                && self.frames_presented + 1
                                    >= want_frames + SETTLE_TIMEOUT_FRAMES))
                        && game.frames_since_dig.is_none_or(|n| n >= SETTLE_FRAMES)
                        && !game.debug_dig_pending
                }
                _ => self.frames_presented + 1 >= want_frames,
            };
        if let Some(b) = self.gpu_bench.as_mut() {
            b.settled |= screenshot_ready;
            if b.settled {
                b.frames += 1;
                if b.frames == GPU_WARMUP_FRAMES {
                    // Drop the warm-up timings (and any still in flight).
                    game.renderer.flush_gpu_timings(device);
                }
                if b.done() {
                    let samples = game.renderer.flush_gpu_timings(device);
                    if self
                        .opts
                        .overrides
                        .iter()
                        .any(|(k, v)| k == crate::gpu_bench::DUMP_KEY && *v >= 0.5)
                    {
                        for line in sample_lines(&samples) {
                            tracing::info!("{line}");
                        }
                    }
                    tracing::info!("{}", report_line(&samples));
                    self.screenshot_done = true;
                }
            }
        }
        if self.opts.screenshot.is_some() && self.bench.is_none() {
            self.recent_gpu.extend(game.renderer.drain_gpu_timings());
            while self.recent_gpu.len() > SCREENSHOT_TIMING_FRAMES {
                self.recent_gpu.pop_front();
            }
        }
        if let Some(path) = self.opts.screenshot.clone()
            && screenshot_ready
        {
            if !self.recent_gpu.is_empty() {
                let n = self.recent_gpu.len() as f32;
                let mean = |f: fn(&cw_render::GpuTimings) -> f32| {
                    self.recent_gpu.iter().map(f).sum::<f32>() / n
                };
                tracing::info!(
                    frames = self.recent_gpu.len(),
                    total_ms = mean(|t| t.total_ms),
                    primary_ms = mean(|t| t.primary_ms),
                    shadow_ms = mean(|t| t.shadow_ms),
                    lighting_ms = mean(|t| t.lighting_ms),
                    smoke_ms = mean(|t| t.smoke_ms),
                    taa_ms = mean(|t| t.taa_ms),
                    "gpu timings before screenshot (mean)"
                );
            }
            if let BackendInfo::Smooth(st) = game.renderer.info() {
                tracing::info!(
                    mesher = st.mesher.label(),
                    total_chunks = st.total_chunks,
                    drawn_chunks = st.drawn_chunks,
                    total_regions = st.total_regions,
                    drawn_regions = st.drawn_regions,
                    far_triangles = st.far_triangles,
                    far_tiles_total = st.far_tiles.0,
                    far_tiles_drawn = st.far_tiles.1,
                    cascades_rendered = st.cascades_rendered,
                    total_triangles = st.total_triangles,
                    drawn_triangles = st.drawn_triangles,
                    lod_counts = ?st.lod_counts,
                    pending_chunks = st.pending_chunks,
                    mesh_jobs = st.mesh_jobs,
                    avg_ms_per_chunk = st.avg_ms_per_chunk,
                    last_ms_per_chunk = st.last_ms_per_chunk,
                    mesh_mib = st.mesh_vram_bytes as f64 / (1024.0 * 1024.0),
                    msaa_samples = st.msaa_samples,
                    tree_count = st.tree_count,
                    trees_drawn = ?st.trees_drawn,
                    tree_triangles = st.tree_triangles,
                    tree_mib = st.tree_vram_bytes as f64 / (1024.0 * 1024.0),
                    tree_scan_ms = game.smooth_trees.last_scan_ms,
                    tree_tier = st.tree_tier.label(),
                    cover_instances = ?st.cover_instances,
                    cover_triangles = st.cover_triangles,
                    cover_mib = st.cover_vram_bytes as f64 / 1_048_576.0,
                    scatter_instances = st.scatter_instances,
                    scatter_triangles = st.scatter_triangles,
                    water_chunks = st.water_chunks,
                    water_triangles = st.water_triangles,
                    hydro_patches = st.hydro_patches,
                    dynamic_boxes = st.dynamic_boxes,
                    fauna_animals = st.fauna_animals,
                    fauna_drawn = st.fauna_drawn,
                    ambient_particles = st.ambient_particles,
                    fauna_triangles = st.fauna_triangles,
                    dynamic_drawn = st.dynamic_drawn,
                    point_lights = st.point_lights,
                    "smooth mesher stats at screenshot"
                );
            }
            let (w, h, rgba) = match gfx.offscreen.as_ref() {
                Some((texture, size)) if shot_ui(&self.opts) => {
                    let rgba = crate::png::read_texture_rgba8(device, queue, texture, *size)?;
                    (size.0, size.1, rgba)
                }
                _ => game.renderer.read_lit_image_srgb8(device, queue),
            };
            crate::png::write_rgba8(&path, w, h, &rgba)
                .with_context(|| format!("cannot write {}", path.display()))?;
            if let Some(hydro) = game.hydro.as_ref() {
                tracing::info!(stats = ?hydro.handle.stats(), gpu = ?hydro.handle.gpu_timing(), cpu = ?hydro.handle.cpu_timing(), "hydro at screenshot");
            }
            if let (Some(png), Some(hydro)) = (self.opts.hydro_png.as_ref(), game.hydro.as_ref())
                && let Some((size, pixels)) = hydro.minimap_rgba(3)
            {
                crate::png::write_rgba8(png, size, size, &pixels)
                    .with_context(|| format!("cannot write {}", png.display()))?;
            }
            if let (Some(png), Some(atmos)) = (self.opts.atmos_png.as_ref(), game.atmos.as_ref())
                && let Some((w, h, pixels)) = atmos.minimap_rgba(3)
            {
                crate::png::write_rgba8(png, w, h, &pixels)
                    .with_context(|| format!("cannot write {}", png.display()))?;
            }
            let sim = Arc::clone(&game.sim);
            let mut lease = sim.lease()?;
            let target = view_target_m(
                lease.world(),
                game.camera.position_m,
                game.camera.forward().as_dvec3(),
            );
            let ground = terrain_top_m(
                lease.world(),
                game.camera.position_m.x,
                game.camera.position_m.z,
            );
            tracing::info!(path = %path.display(), width = w, height = h, camera = ?game.camera.position_m, yaw = game.camera.yaw.to_degrees(), ground_under_camera_m = ground, view_target_m = ?target, "screenshot saved");
            self.screenshot_done = true;
            self.opts.screenshot = None;
        }
        if let Some(lab) = game.lab.as_mut()
            && std::mem::take(&mut lab.shot_requested)
        {
            let path = lab::screenshot_path();
            let (w, h, rgba) = game.renderer.read_lit_image_srgb8(device, queue);
            match crate::png::write_rgba8(&path, w, h, &rgba) {
                Ok(()) => {
                    tracing::info!(path = %path.display(), "lab screenshot saved");
                    lab.status = format!("saved {}", path.display());
                }
                Err(e) => lab.error = Some(format!("screenshot failed: {e:#}")),
            }
        }
        if game.demo.is_some() || game.demo6.is_some() {
            for t in game.renderer.drain_gpu_timings() {
                if let Some(demo) = game.demo.as_mut() {
                    demo.record_gpu(t.total_ms, t.smoke_ms);
                }
            }
            if let Some(o) = demo_output.as_ref() {
                if let Some(req) = o.render.as_ref() {
                    let (w, h, rgba) = game.renderer.read_lit_image_srgb8(device, queue);
                    crate::png::write_rgba8(&req.path, w, h, &rgba)
                        .with_context(|| format!("cannot write {}", req.path.display()))?;
                    tracing::info!(path = %req.path.display(), "m5 demo screenshot saved");
                }
                if o.exit {
                    self.demo_done = true;
                }
            }
        }
        if let Some(run) = self.bench.as_mut() {
            let timings = game.renderer.drain_gpu_timings();
            let measuring = match run.flight_frame {
                Some(f) if game.session.is_some() => f >= 3,
                _ => game.session.is_none() && run.frame >= WARMUP_FRAMES + 3,
            };
            if measuring {
                for t in timings {
                    run.stats.gpu_ms.push(f64::from(t.total_ms));
                    run.stats.primary_ms.push(f64::from(t.primary_ms));
                    run.stats.shadow_ms.push(f64::from(t.shadow_ms));
                    run.stats.lighting_ms.push(f64::from(t.lighting_ms));
                    run.stats.taa_ms.push(f64::from(t.taa_ms));
                    run.stats.smoke_ms.push(f64::from(t.smoke_ms));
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
                sim_ticks = self.game.as_ref().map_or(0, |g| g.sim.tick_index().0),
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
        let flight_frames = (world::FLIGHT_LENGTH_M
            / (world::FLIGHT_SPEED_M_S * world::FLIGHT_DT_S)) as u32
            + HOVER_FRAMES;
        if let Some(session) = self.game.as_ref().and_then(|g| g.session.as_ref()) {
            // World flight: first wait for the surroundings of the start to stream in.
            match run.flight_frame {
                None => {
                    let loaded = session.idle_frames >= PRELOAD_IDLE_FRAMES;
                    let timed_out = run.preload_started.elapsed() > PRELOAD_TIMEOUT;
                    if loaded || timed_out {
                        if timed_out {
                            tracing::warn!("preload timed out; starting the flight anyway");
                        }
                        run.preload_s = run.preload_started.elapsed().as_secs_f64();
                        let st = session.streamer.stats();
                        run.inserted_at_start = st.total_inserted;
                        run.unloaded_at_start = st.total_unloaded;
                        run.jobs_at_start =
                            self.game.as_ref().map_or(0, |g| g.renderer.mesh_jobs());
                        run.flight_started = Some(Instant::now());
                        run.flight_frame = Some(0);
                        tracing::info!(
                            preload_s = format!("{:.1}", run.preload_s),
                            "flight starts"
                        );
                    }
                    return;
                }
                Some(f) => {
                    let f = f + 1;
                    run.flight_frame = Some(f);
                    if f <= flight_frames {
                        run.stats.frame_ms.push(dt_s * 1000.0);
                        run.stats.cpu_ms.push(cpu_ms);
                        run.stats.phases.push(self.phases);
                        if f % FLIGHT_SAMPLE_FRAMES == 0
                            && let Some(g) = self.game.as_ref()
                        {
                            run.backlog_samples.push(g.renderer.backlog_len() as f64);
                            run.hole_samples
                                .push(g.renderer.near_holes(FLIGHT_HOLE_RADIUS_M) as f64);
                        }
                        if f % 240 == 0 {
                            let st = session.streamer.stats();
                            tracing::debug!(
                                frame = f,
                                queued = st.queued,
                                in_flight = st.in_flight,
                                inserts_per_s = st.inserts_per_s,
                                unloads_per_s = st.unloads_per_s,
                                mixed = st.loaded_mixed,
                                air = st.loaded_air,
                                sync_examined = self
                                    .game
                                    .as_ref()
                                    .map_or(0, |g| g.last_sync.chunks_examined),
                                sync_bricks = self
                                    .game
                                    .as_ref()
                                    .map_or(0, |g| g.last_sync.bricks_examined),
                                sync_ms = self.phases.sync_ms,
                                pending_upload =
                                    self.game.as_ref().map_or(0, |g| g.renderer.backlog_len()),
                                "flight streaming state"
                            );
                        }
                    }
                    // A few extra frames let the last GPU timestamps arrive.
                    if f < flight_frames + 6 {
                        return;
                    }
                }
            }
        } else {
            if run.frame > WARMUP_FRAMES && run.frame <= WARMUP_FRAMES + BENCH_FRAMES {
                run.stats.frame_ms.push(dt_s * 1000.0);
                run.stats.cpu_ms.push(cpu_ms);
                run.stats.phases.push(self.phases);
            }
            // A few extra frames let the last GPU timestamps arrive.
            if run.frame < WARMUP_FRAMES + BENCH_FRAMES + 6 {
                return;
            }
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
        println!(
            "max frame interval (hitch): {:.1} ms, max cpu frame {:.1} ms",
            run.stats.frame_ms.iter().copied().fold(0.0, f64::max),
            run.stats.cpu_ms.iter().copied().fold(0.0, f64::max)
        );
        println!("cpu phases (avg / p95 / max ms):");
        for i in 0..run.stats.phases.first().map_or(0, |p| p.named().len()) {
            let samples: Vec<f64> = run.stats.phases.iter().map(|p| p.named()[i].1).collect();
            let label = run.stats.phases[0].named()[i].0;
            if let Some(s) = bench::summarize(&samples) {
                println!(
                    "  {label}: {:.3} / {:.3} / {:.1}",
                    s.avg,
                    s.p95,
                    samples.iter().copied().fold(0.0, f64::max)
                );
            }
        }
        fmt("gpu total", bench::summarize(&run.stats.gpu_ms));
        fmt("gpu primary rays", bench::summarize(&run.stats.primary_ms));
        fmt("gpu shadow", bench::summarize(&run.stats.shadow_ms));
        fmt("gpu lighting", bench::summarize(&run.stats.lighting_ms));
        fmt("gpu smoke", bench::summarize(&run.stats.smoke_ms));
        fmt("gpu taa", bench::summarize(&run.stats.taa_ms));
        println!(
            "startup: scene gen {:.2} s, upload {:.2} s, GPU memory {:.0} MiB",
            game.scene_gen_s,
            game.upload_s,
            game.renderer.gpu_bytes() as f64 / (1024.0 * 1024.0)
        );
        if let BackendInfo::Smooth(st) = game.renderer.info() {
            println!(
                "smooth ({}): {} chunk meshes, {} triangles, {:.3} ms/chunk avg ({} jobs), mesh GPU {:.0} MiB, LODs {:?}, MSAA {}x, trees {} (drawn per LOD {:?}, {} triangles, {:.1} MiB)",
                st.mesher.label(),
                st.total_chunks,
                st.total_triangles,
                st.avg_ms_per_chunk,
                st.mesh_jobs,
                st.mesh_vram_bytes as f64 / (1024.0 * 1024.0),
                st.lod_counts,
                st.msaa_samples,
                st.tree_count,
                st.trees_drawn,
                st.tree_triangles,
                st.tree_vram_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        if let Some(session) = game.session.as_ref() {
            let st = session.streamer.stats();
            let secs = run
                .flight_started
                .map_or(1.0, |t| t.elapsed().as_secs_f64())
                .max(1e-3);
            let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
            println!(
                "flight: {} frames in {secs:.1} s wall (preload {:.1} s, {} chunks loaded before it)",
                flight_frames, run.preload_s, run.inserted_at_start
            );
            let sync: Vec<f64> = run.stats.phases.iter().map(|p| p.sync_ms).collect();
            let sync = bench::summarize_frames(&sync);
            let jobs = game.renderer.mesh_jobs() - run.jobs_at_start;
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
            let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
            println!(
                "flight meshing: {jobs} jobs ({:.0}/s), sync p50/p95/max {:.2}/{:.2}/{:.1} ms, backlog mean/max {:.0}/{:.0}, holes within {FLIGHT_HOLE_RADIUS_M} m mean/max {:.1}/{:.0}",
                jobs as f64 / secs,
                sync.map_or(0.0, |s| s.p50),
                sync.map_or(0.0, |s| s.p95),
                sync.map_or(0.0, |s| s.max),
                mean(&run.backlog_samples),
                max(&run.backlog_samples),
                mean(&run.hole_samples),
                max(&run.hole_samples),
            );
            println!(
                "chunks: +{} inserted ({:.0}/s), -{} unloaded ({:.0}/s), {} from save, {} errors,                  max streamer update {:.1} ms",
                st.total_inserted - run.inserted_at_start,
                (st.total_inserted - run.inserted_at_start) as f64 / secs,
                st.total_unloaded - run.unloaded_at_start,
                (st.total_unloaded - run.unloaded_at_start) as f64 / secs,
                st.total_from_save,
                st.load_errors,
                st.max_update_ms
            );
            println!(
                "streamer phases (max / total ms; rescan, re-key, unload, dispatch, insert): {}",
                (0..5)
                    .map(|i| format!("{:.1} / {:.0}", st.max_phase_ms[i], st.total_phase_ms[i]))
                    .collect::<Vec<_>>()
                    .join("  |  ")
            );
            let pool = match game.renderer.info() {
                BackendInfo::Voxel(up) => (
                    up.used_slots(),
                    up.pool_capacity(),
                    up.used_blocks(),
                    up.block_capacity(),
                ),
                BackendInfo::Smooth(_) => (0, 0, 0, 0),
            };
            println!(
                "loaded: {} mixed, {} uniform, {} air chunks, voxel RAM {:.0} MiB; GPU pool {} / {}                  slots, {} / {} blocks",
                st.loaded_mixed,
                st.loaded_uniform,
                st.loaded_air,
                st.memory_bytes as f64 / (1024.0 * 1024.0),
                pool.0,
                pool.1,
                pool.2,
                pool.3
            );
            println!(
                "memory: peak RSS {:.0} MiB, GPU {:.0} MiB",
                mib(bench::peak_rss_bytes()),
                mib(game.renderer.gpu_bytes())
            );
        } else {
            println!(
                "memory: peak RSS {:.0} MiB",
                bench::peak_rss_bytes() as f64 / (1024.0 * 1024.0)
            );
        }
        event_loop.exit();
    }

    /// Lab keys (work with or without the mouse grabbed): 1-4 presets, R reload, F12 screenshot.
    fn lab_key(&mut self, key: KeyCode) -> bool {
        let Some(g) = self.game.as_mut() else {
            return false;
        };
        let Some(lab) = g.lab.as_mut() else {
            return false;
        };
        match key {
            KeyCode::Digit1 => lab.apply_preset(1, &mut g.camera, &mut g.settings),
            KeyCode::Digit2 => lab.apply_preset(2, &mut g.camera, &mut g.settings),
            KeyCode::Digit3 => lab.apply_preset(3, &mut g.camera, &mut g.settings),
            KeyCode::Digit4 => lab.apply_preset(4, &mut g.camera, &mut g.settings),
            KeyCode::KeyR => lab.reload_requested = true,
            KeyCode::F12 => lab.shot_requested = true,
            _ => return false,
        }
        true
    }

    /// Keys while the sculpting workspace is open. Returns whether it took the key.
    fn sculpt_key(&mut self, key: KeyCode) -> bool {
        let Some(g) = self.game.as_mut().filter(|g| g.sculpt.captures_input()) else {
            return false;
        };
        let typing = self
            .gfx
            .as_ref()
            .is_some_and(|gfx| gfx.egui_ctx.egui_wants_keyboard_input());
        let keys = &self.input.keys;
        let command = [
            KeyCode::SuperLeft,
            KeyCode::SuperRight,
            KeyCode::ControlLeft,
            KeyCode::ControlRight,
        ]
        .iter()
        .any(|k| keys.contains(k));
        if key == crate::micro_world::WORKBENCH_KEY {
            if let Some(w) = g.workbench.as_mut().filter(|_| !typing) {
                w.visible = !w.visible;
            }
        } else if !typing || key == KeyCode::Escape {
            g.sculpt.key(key, command);
        }
        true
    }

    /// Drops the wire in hand, or closes the machine picker; returns whether there was one.
    fn drop_wire(&mut self) -> bool {
        self.game
            .as_mut()
            .is_some_and(|g| g.wiring.cancel() || g.build.cancel())
    }

    /// Keys of the machines while the mouse is grabbed. Returns whether it took the key.
    fn machine_key(&mut self, key: KeyCode) -> bool {
        use crate::machine_build::{BUILD_KEY, BuildAction, LINK_KEY, USE_KEY, VENT_KEY};
        let shift = [KeyCode::ShiftLeft, KeyCode::ShiftRight];
        let shift = shift.iter().any(|k| self.input.keys.contains(k));
        let Some(g) = self.game.as_mut().filter(|_| self.grabbed) else {
            return false;
        };
        let Some(industry) = g.industry.as_ref() else {
            return false;
        };
        match key {
            BUILD_KEY if shift => g.build.request(BuildAction::Dismantle),
            BUILD_KEY => g.build.pick_next(industry.definitions().iter().count()),
            // Away from a machine these keys keep their other uses.
            USE_KEY if g.build.is_aimed() => {
                self.input.keys.remove(&key);
                g.build.request(BuildAction::Use);
            }
            VENT_KEY => g.build.request(BuildAction::Vent),
            LINK_KEY => g.build.request(BuildAction::Link),
            _ => return false,
        }
        true
    }

    fn key_pressed(&mut self, key: KeyCode) {
        if self.sculpt_key(key) {
            return;
        }
        if self.lab_key(key) || self.machine_key(key) {
            return;
        }
        match key {
            KeyCode::Escape if self.drop_wire() => {}
            // The card has buttons and a slider: it frees the mouse.
            KeyCode::Escape | KeyCode::F1 if self.controls_open => {
                self.controls_open = false;
                self.set_grab(true);
            }
            KeyCode::Escape | KeyCode::F1 => {
                self.set_grab(false);
                self.pack_open = false;
                self.controls_open = true;
            }
            KeyCode::F3 => {
                let fly = self.game.as_ref().is_some_and(|g| g.player.is_fly());
                self.debug_open = Some(!self.debug_open.unwrap_or(fly));
            }
            KeyCode::Tab if self.pack_open => self.set_grab(true),
            KeyCode::Tab => {
                self.set_grab(false);
                self.controls_open = false;
                self.pack_open = true;
            }
            _ if !self.grabbed => {}
            survival::TOGGLE_KEY => {
                if let Some(g) = self.game.as_mut() {
                    g.player.toggle(&g.camera);
                }
            }
            KeyCode::KeyQ => {
                if let Some(g) = self.game.as_ref() {
                    g.player.cycle_tool();
                }
            }
            KeyCode::KeyX => {
                if let Some(g) = self.game.as_ref() {
                    g.player.eat_best_food();
                }
            }
            survival::ROAST_KEY => {
                if let Some(g) = self.game.as_ref() {
                    g.player.roast();
                }
            }
            KeyCode::KeyB => {
                if let Some(g) = self.game.as_ref() {
                    g.player.cancel_craft();
                }
            }
            KeyCode::KeyP => {
                if let Some(g) = self.game.as_mut() {
                    g.granular.pour_mode = !g.granular.pour_mode;
                }
            }
            KeyCode::KeyL => {
                if let Some(g) = self.game.as_mut() {
                    g.night_lights.toggle_lantern();
                }
            }
            crate::micro_world::WORKBENCH_KEY => {
                if let Some(w) = self.game.as_mut().and_then(|g| g.workbench.as_mut()) {
                    w.visible = !w.visible;
                }
            }
            crate::micro_sculpt::SCULPT_KEY => {
                if let Some(g) = self.game.as_mut() {
                    let drawable = g.renderer.smooth_mut().is_some();
                    g.sculpt.request_enter(drawable);
                }
            }
            crate::micro_wiring::WIRE_KEY | crate::micro_wiring::SWITCH_KEY => {
                use crate::micro_wiring::WireAction;
                let keys = &self.input.keys;
                let shift =
                    keys.contains(&KeyCode::ShiftLeft) || keys.contains(&KeyCode::ShiftRight);
                let action = match (key, shift) {
                    (crate::micro_wiring::SWITCH_KEY, _) => WireAction::Flip,
                    (_, true) => WireAction::Remove,
                    (_, false) => WireAction::String,
                };
                if let Some(g) = self.game.as_mut() {
                    let drawable = g.renderer.smooth_mut().is_some();
                    g.wiring.request(action, drawable);
                }
            }
            KeyCode::KeyF => {
                if let Some(g) = self.game.as_mut() {
                    let sim = Arc::clone(&g.sim);
                    if let Ok(mut lease) = sim.lease() {
                        g.ignite(&mut lease);
                    }
                }
            }
            crate::vegetation::HARVEST_KEY => {
                if let Some(g) = self.game.as_mut() {
                    let sim = Arc::clone(&g.sim);
                    if let Ok(mut lease) = sim.lease() {
                        g.harvest_understory(&mut lease, false);
                    }
                }
            }
            // Away from machines (they took the key already): a loose item, else drinking.
            crate::machine_build::USE_KEY => {
                if let Some(g) = self.game.as_mut() {
                    let sim = Arc::clone(&g.sim);
                    if let Ok(mut lease) = sim.lease()
                        && g.harvest_understory(&mut lease, true)
                    {
                        self.input.keys.remove(&key);
                    }
                }
            }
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
                    if g.player.is_fly() {
                        g.brush.select(i);
                    } else {
                        g.player.select_slot(i);
                    }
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
            if let Some(game) = self.game.as_mut().filter(|g| g.sculpt.captures_input()) {
                let size = (gfx.gpu.config.width, gfx.gpu.config.height);
                game.sculpt.pointer_event(&event, egui_wants_pointer, size);
                if matches!(event, WindowEvent::MouseInput { .. }) {
                    return;
                }
            }
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            // A key an action took stays taken while it is held.
                            if !event.repeat {
                                self.input.keys.insert(code);
                                self.key_pressed(code);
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
                if pressed && button == MouseButton::Right && self.drop_wire() {
                    return;
                }
                if pressed
                    && button == MouseButton::Left
                    && let Some(g) = self.game.as_mut().filter(|g| g.build.is_picking())
                {
                    g.build.request(crate::machine_build::BuildAction::Place);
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
                        // A click waits for the world (a tick in flight) rather than get lost.
                        let sim = Arc::clone(&game.sim);
                        if let Ok(mut lease) = sim.lease()
                            && let Some(event) = game.edit(&mut lease, button == MouseButton::Left)
                        {
                            lease.emit(event);
                        }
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
            WindowEvent::RedrawRequested => {
                self.draw(event_loop);
                if let Some(interval) = self.frame_interval {
                    sleep_until(self.last_frame + interval);
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_interactive_play_opens_the_audio_device() {
        let play = Options::default;
        assert!(audio_enabled(&play(), false));
        assert!(!audio_enabled(&play(), true), "{MUTE_ENV}");
        let set = |key: &str| vec![(key.to_owned(), 1.0)];
        let silent = [
            Options {
                mute: true,
                ..play()
            },
            Options {
                smoke_test: true,
                ..play()
            },
            Options {
                bench_render: true,
                ..play()
            },
            Options {
                bench_gpu_headless: true,
                ..play()
            },
            Options {
                screenshot: Some("a.png".into()),
                ..play()
            },
            Options {
                player_script: Some("a.txt".into()),
                ..play()
            },
            Options {
                overrides: set(crate::m6_demo::DEMO_KEY),
                ..play()
            },
            Options {
                overrides: set(PERF_TO_TICK_KEY),
                ..play()
            },
        ];
        for opts in silent {
            assert!(!audio_enabled(&opts, false), "{opts:?}");
        }
    }

    #[test]
    fn interactive_play_is_capped_by_default_and_scripted_runs_are_not() {
        let sixty = Some(Duration::from_secs_f64(1.0 / 60.0));
        assert_eq!(fps_cap_interval(&[], false), sixty);
        assert_eq!(fps_cap_interval(&[], true), None);
        let off = [(FPS_CAP_KEY.to_string(), 0.0)];
        assert_eq!(fps_cap_interval(&off, false), None);
        let thirty = [(FPS_CAP_KEY.to_string(), 30.0)];
        let expected = Some(Duration::from_secs_f64(1.0 / 30.0));
        assert_eq!(fps_cap_interval(&thirty, true), expected);
        assert_eq!(fps_cap_interval(&thirty, false), expected);
    }
}
