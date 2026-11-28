//! `--set m5_demo=1|2|3`: the scripted demos of milestone M5 (air and heat), each from one command
//! line (M5.md, task E): 1 = sealed cave, 2 = burning grove, 3 = melt (a fire beside a block of
//! ice).
//!
//! A demo is a list of steps at offsets (in ticks) from the moment the world is ready: dig, place
//! fuel or ice, light it, seal an entrance, take screenshots from scripted camera poses, and end.
//! While it runs it writes a CSV time series (`<name>.csv`: the atmosphere's statistics every
//! `demo_sample_ticks` ticks plus a probe of the window's cells in the scene), and at the start and
//! the end the books (`<name>_books.txt`: moles per species and element, energy, water) that say
//! whether the conservation of the ledgers held. The scene scripts name the materials they place
//! (oak, granite, ice, foliage); no system reads a material name.
//!
//! Options (all `--set key=value`): `demo_end_s` (simulated length in seconds, default per demo),
//! `demo_sample_ticks` (CSV interval, 0 = no CSV, default 40), `demo_snapshot` (0 = statistics
//! only, no blocking copy of the window), `demo_shots` (0 = no screenshots), `demo_perf_from_s` and
//! `demo_perf_to_s` (a perf span in seconds after the start of the script; the app exits at its
//! end), `burn_rate_scale` (see `sim_atmos`). The output directory is `--demo-out`.

use crate::sim_atmos::AtmosTool;
use crate::sim_fluid3d::tunnel_box;
use crate::sim_host::Events;
use anyhow::{Context, Result};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;
use cw_core::rng::Pcg32;
use cw_data::MaterialRegistry;
use cw_sim::{SimEvent, VoxelBox};
use cw_sim_atmos::units::{ENERGY_UNIT_J, MOLE_UNIT_MOL};
use cw_sim_atmos::{AtmosLedger, GAS_ENERGY, MATTER_ENERGY, MatterStatics, WindowSnapshot};
use cw_sim_hydro::HydroHandle;
use cw_voxel::{Voxel, VoxelWorld};
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// `--set` key: which demo (1 = cave, 2 = grove, 3 = melt).
pub const DEMO_KEY: &str = "m5_demo";
/// `--set` key: simulated length of the demo in seconds after its start.
pub const END_KEY: &str = "demo_end_s";
/// `--set` key: ticks between CSV rows (0 = no CSV).
pub const SAMPLE_KEY: &str = "demo_sample_ticks";
/// `--set` key: 0 = the CSV carries only the statistics (no blocking copy of the window).
pub const SNAPSHOT_KEY: &str = "demo_snapshot";
/// `--set` key: 0 = no screenshots.
pub const SHOTS_KEY: &str = "demo_shots";
/// `--set` keys: a perf span, seconds after the start of the script.
pub const PERF_FROM_KEY: &str = "demo_perf_from_s";
/// See [`PERF_FROM_KEY`].
pub const PERF_TO_KEY: &str = "demo_perf_to_s";
/// `--set` key: x, z (metres) of the grove or melt scene.
pub const AT_X_KEY: &str = "demo_x";
/// See [`AT_X_KEY`].
pub const AT_Z_KEY: &str = "demo_z";
/// `--set` key: which parts of the grove are planted, a bit mask (1 litter, 2 trunks, 4 crowns;
/// default 7), for the diagnosis of the water that shows under the crowns (see the M5 outcome).
pub const PARTS_KEY: &str = "demo_parts";
/// `--set` key: tick offset at which the fire is lit (default per demo).
pub const LIGHT_KEY: &str = "demo_light_s";
/// `--set` key: 0 = never light the fire (a control run for the books).
pub const FIRE_KEY: &str = "demo_fire";
/// `--set` key: seconds after the light at which the cave is sealed.
pub const SEAL_KEY: &str = "demo_seal_s";

/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 13] = [
    DEMO_KEY,
    PARTS_KEY,
    FIRE_KEY,
    SEAL_KEY,
    END_KEY,
    SAMPLE_KEY,
    SNAPSHOT_KEY,
    SHOTS_KEY,
    PERF_FROM_KEY,
    PERF_TO_KEY,
    AT_X_KEY,
    AT_Z_KEY,
    LIGHT_KEY,
];

/// Ticks per second of simulated time.
const TICKS_PER_S: u64 = 20;
/// Frames between a camera move and the capture (TAA history, smoke sweep).
const SHOT_FRAMES: u32 = 24;
/// Frames between a change of the slice and its capture (the slice refreshes every 4 ticks).
const SLICE_FRAMES: u32 = 14;
/// Voxels per atmosphere cell edge.
const CELL_VOXELS: i32 = 8;
/// Radius in voxels of what a scripted ignition lights.
const IGNITE_RADIUS_VOXELS: i32 = 8;

/// Which demo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Cave,
    Grove,
    Melt,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Cave => "cave",
            Kind::Grove => "grove",
            Kind::Melt => "melt",
        }
    }
}

/// A camera pose of a shot.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    /// Eye position in metres; y is a height above the ground at (x, z) when `above_ground`.
    pub pos: [f64; 3],
    /// Whether `pos[1]` is relative to the ground.
    pub above_ground: bool,
    /// Yaw in degrees (0 looks along +z).
    pub yaw_deg: f32,
    /// Pitch in degrees.
    pub pitch_deg: f32,
}

/// One capture of a shot.
#[derive(Clone, Debug)]
enum Capture {
    /// The rendered image.
    Render,
    /// A slice of the atmosphere: `atmos_map` mode, plane axis, position along the normal (m), a
    /// file suffix.
    Slice(u32, u32, f64, &'static str),
}

/// A step of the script.
#[derive(Clone, Debug)]
enum Action {
    /// Books at the start (before anything is placed).
    BooksStart,
    /// Dig the box `[lo, hi)` to air.
    Dig(IVec3, IVec3),
    /// Fill the box with a material by name (`None` = air).
    Fill(IVec3, IVec3, &'static str),
    /// Fill the box with a material in a 3D checkerboard (a loose stack: every voxel has free
    /// faces), by name.
    Crib(IVec3, IVec3, &'static str),
    /// Place the debug fuel pile stack of the grove or melt scene.
    Scene,
    /// Light the fuel around a voxel.
    Ignite([i32; 3], i32),
    /// A camera pose and captures.
    Shot(String, Pose, Vec<Capture>),
    /// End of the demo.
    End,
}

/// What an app frame must do for the demo after rendering.
#[derive(Clone, Debug)]
pub struct RenderRequest {
    /// Where to write the rendered image.
    pub path: PathBuf,
}

/// The state of a shot in progress.
struct ActiveShot {
    name: String,
    captures: VecDeque<Capture>,
    wait: u32,
}

/// Counters at one moment, for the books.
#[derive(Clone, Debug)]
struct Books {
    tick: u64,
    ledger: AtmosLedger,
    fire: cw_sim_atmos::fire::FireBooks,
    stats: cw_sim_atmos::AtmosStats,
    /// Named extra quantities (water of the melt demo, voxel counts).
    extra: Vec<(String, f64)>,
}

/// Sums of the frame timings over the measured part of the run.
#[derive(Default)]
struct FrameSums {
    n: u64,
    total_ms: f64,
    smoke_ms: f64,
    smoke_frames: u64,
    smoke_max_ms: f64,
}

/// Statistics of the window's cells in a box.
#[derive(Clone, Copy, Debug, Default)]
struct RegionStats {
    o2_pct: f64,
    co2_pct: f64,
    gas_t_mean_k: f64,
    gas_t_max_k: f64,
    pressure_mean_pa: f64,
    wall_t_mean_k: f64,
    wall_t_max_k: f64,
    rock_t_mean_k: f64,
    rock_t_max_k: f64,
}

/// Everything a frame hands to the demo.
pub struct DemoCtx<'a, 'e> {
    /// The voxel world.
    pub world: &'a mut VoxelWorld,
    /// The materials.
    pub registry: &'a MaterialRegistry,
    /// The simulation (events, tick index).
    pub sim: &'a mut Events<'e>,
    /// The atmosphere. Without it (`--set atmos=0`) the demo only builds its scene, so that the
    /// tick can be timed with and without the atmosphere.
    pub atmos: Option<&'a mut AtmosTool>,
    /// The hydro handle, if the hydro runs.
    pub hydro: Option<&'a HydroHandle>,
    /// The camera.
    pub camera: &'a mut crate::camera::FlyCamera,
    /// Whether the world has streamed in.
    pub ready: bool,
    /// Height of the highest non-air voxel at world (x, z) in metres.
    pub ground_m: &'a dyn Fn(&VoxelWorld, f64, f64) -> f64,
}

/// What the demo wants the app to do after the frame.
#[derive(Debug, Default)]
pub struct DemoOutput {
    /// Render image to write after this frame is rendered.
    pub render: Option<RenderRequest>,
    /// The demo is over: exit.
    pub exit: bool,
    /// Start a perf span over these absolute ticks.
    pub perf_span: Option<(u64, u64)>,
}

/// The scripted demo.
pub struct M5Demo {
    kind: Kind,
    out_dir: PathBuf,
    steps: Vec<(u64, Action)>,
    next_step: usize,
    t0_tick: Option<u64>,
    end_offset: u64,
    sample_ticks: u64,
    snapshot: bool,
    shots: bool,
    perf: Option<(u64, u64)>,
    perf_requested: bool,
    csv: Option<std::io::BufWriter<std::fs::File>>,
    csv_header: bool,
    next_sample: u64,
    active: Option<ActiveShot>,
    books_start: Option<Books>,
    /// The probe box of cells (inclusive low, exclusive high) and the boxes of voxels of the scene.
    probe_cells: Option<([i32; 3], [i32; 3])>,
    scene: Scene,
    /// Where the scene's fire is lit (voxel, radius), once the scene is placed.
    scene_ignition: Option<([i32; 3], i32)>,
    /// Parts of the grove to plant (see [`PARTS_KEY`]).
    parts: u32,
    done: bool,
    // Budget statistics over the samples.
    gpu_frames: FrameSums,
    awake_tiles_sum: f64,
    awake_tiles_max: u32,
    heat_gpu_sum: f64,
    heat_gpu_n: u64,
    fire_ms_sum: f64,
    fire_ms_max: f64,
    burning_max: usize,
    samples: u64,
    ignite_tick: Option<u64>,
}

/// The geometry of a scene.
#[derive(Clone, Debug, Default)]
struct Scene {
    /// Box of voxels that holds the ice (melt) or the pile (cave, melt).
    ice: Option<(IVec3, IVec3)>,
    /// The chamber behind the plug and the plug of the cave (voxel boxes), to watch the seal.
    chamber: Option<(IVec3, IVec3)>,
    /// See `chamber`.
    plug: Option<(IVec3, IVec3)>,
    /// The box in which liquid water is counted (melt).
    wet: Option<(IVec3, IVec3)>,
    /// The box of the grove.
    grove: Option<(IVec3, IVec3)>,
    /// Fuel voxels placed by the scene (grove) and where, for the books.
    fuel_voxels: u64,
    /// Origin (x, z metres) of the grove or melt scene.
    at_m: (f64, f64),
}

fn value(overrides: &[(String, f32)], key: &str) -> Option<f32> {
    overrides
        .iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| *v)
}

fn cell_of(v: IVec3) -> [i32; 3] {
    [
        v.x.div_euclid(CELL_VOXELS),
        v.y.div_euclid(CELL_VOXELS),
        v.z.div_euclid(CELL_VOXELS),
    ]
}

/// The demo asked for by the options, if any.
pub fn from_overrides(
    overrides: &[(String, f32)],
    out_dir: Option<&Path>,
) -> Result<Option<M5Demo>> {
    let Some(which) = value(overrides, DEMO_KEY).filter(|&v| v >= 0.5) else {
        return Ok(None);
    };
    let kind = match which as u32 {
        1 => Kind::Cave,
        2 => Kind::Grove,
        3 => Kind::Melt,
        other => anyhow::bail!("--set m5_demo={other}: expected 1 (cave), 2 (grove) or 3 (melt)"),
    };
    let out_dir = out_dir.map(Path::to_path_buf).unwrap_or_else(|| {
        PathBuf::from("target")
            .join("demo")
            .join("m5")
            .join(kind.name())
    });
    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("cannot create {}", out_dir.display()))?;
    let secs =
        |key: &str| value(overrides, key).map(|s| (f64::from(s) * TICKS_PER_S as f64) as u64);
    let perf = match (secs(PERF_FROM_KEY), secs(PERF_TO_KEY)) {
        (Some(a), Some(b)) if b > a => Some((a, b)),
        _ => None,
    };
    let mut demo = M5Demo {
        kind,
        out_dir,
        steps: Vec::new(),
        next_step: 0,
        t0_tick: None,
        end_offset: 0,
        sample_ticks: value(overrides, SAMPLE_KEY).map_or(40, |v| v.max(0.0) as u64),
        snapshot: value(overrides, SNAPSHOT_KEY).is_none_or(|v| v > 0.5),
        shots: value(overrides, SHOTS_KEY).is_none_or(|v| v > 0.5),
        perf,
        perf_requested: false,
        csv: None,
        csv_header: false,
        next_sample: 0,
        active: None,
        books_start: None,
        probe_cells: None,
        scene: Scene::default(),
        scene_ignition: None,
        parts: value(overrides, PARTS_KEY).map_or(7, |v| v as u32),
        done: false,
        gpu_frames: FrameSums::default(),
        awake_tiles_sum: 0.0,
        awake_tiles_max: 0,
        heat_gpu_sum: 0.0,
        heat_gpu_n: 0,
        fire_ms_sum: 0.0,
        fire_ms_max: 0.0,
        burning_max: 0,
        samples: 0,
        ignite_tick: None,
    };
    demo.script(overrides);
    Ok(Some(demo))
}

impl M5Demo {
    /// Builds the steps of the demo.
    fn script(&mut self, o: &[(String, f32)]) {
        let s = |seconds: f64| (seconds * TICKS_PER_S as f64) as u64;
        let light_s = value(o, LIGHT_KEY).map(f64::from);
        match self.kind {
            Kind::Cave => {
                let mouth = (
                    value(o, "cave_x").unwrap_or(2150.0),
                    value(o, "cave_y").unwrap_or(175.4),
                    value(o, "cave_z").unwrap_or(2760.0),
                );
                let dir = value(o, "cave_dir").unwrap_or(2.0) as u8 % 4;
                let len_m = value(o, "cave_len_m").unwrap_or(12.0);
                let width_m = value(o, "cave_w_m").unwrap_or(2.4);
                let height_m = value(o, "cave_h_m").unwrap_or(2.4);
                let (lo, hi) = tunnel_box(mouth, dir, len_m, width_m, height_m);
                // Along-axis helpers: `a` runs from the mouth into the bank.
                let along = |a: i32| -> IVec3 {
                    match dir {
                        0 => IVec3::new(a, 0, 0),
                        1 => IVec3::new(-a, 0, 0),
                        2 => IVec3::new(0, 0, a),
                        _ => IVec3::new(0, 0, -a),
                    }
                };
                let len_v = (len_m / VOXEL_SIZE_M) as i32;
                let to_v = |m: f32| (m / VOXEL_SIZE_M).floor() as i32;
                let mouth_v = IVec3::new(to_v(mouth.0), to_v(mouth.1), to_v(mouth.2));
                // The pile: a block of oak 1.0 m x 1.0 m x 0.5 m on the floor, centred in the
                // tunnel, 3.5 m from the far end (it fits: the tunnel is 4 m x 2.4 m).
                let pile_a = len_v - 15;
                let (pw, ph, pl) = (10, 5, 10);
                let corner = mouth_v + along(pile_a);
                let (plo, phi) = match dir {
                    0 | 1 => (
                        IVec3::new(corner.x, mouth_v.y, mouth_v.z - pw / 2),
                        IVec3::new(
                            corner.x + if dir == 0 { pl } else { -pl },
                            mouth_v.y + ph,
                            mouth_v.z + pw / 2,
                        ),
                    ),
                    _ => (
                        IVec3::new(mouth_v.x - pw / 2, mouth_v.y, corner.z),
                        IVec3::new(
                            mouth_v.x + pw / 2,
                            mouth_v.y + ph,
                            corner.z + if dir == 2 { pl } else { -pl },
                        ),
                    ),
                };
                let (plo, phi) = (plo.min(phi), plo.max(phi));
                let pile_centre = (plo + phi) / 2;
                // The plug: the tunnel's cross-section over 1.6 m, `plug_at_m` from the mouth (the
                // first metres of a tunnel in a slope are open to the sky: the plug goes where
                // the rock covers the ceiling).
                let pa = (value(o, "plug_at_m").unwrap_or(7.0) / VOXEL_SIZE_M) as i32;
                let (slo, shi) = match dir {
                    0 => (
                        IVec3::new(mouth_v.x + pa, lo.y, lo.z),
                        IVec3::new(mouth_v.x + pa + 16, hi.y, hi.z),
                    ),
                    1 => (
                        IVec3::new(mouth_v.x - pa - 16, lo.y, lo.z),
                        IVec3::new(mouth_v.x - pa, hi.y, hi.z),
                    ),
                    2 => (
                        IVec3::new(lo.x, lo.y, mouth_v.z + pa),
                        IVec3::new(hi.x, hi.y, mouth_v.z + pa + 16),
                    ),
                    _ => (
                        IVec3::new(lo.x, lo.y, mouth_v.z - pa - 16),
                        IVec3::new(hi.x, hi.y, mouth_v.z - pa),
                    ),
                };
                // Cameras: outside the mouth, and inside 5 m before the pile.
                let eye_y = f64::from(mouth.1) + 1.5;
                let (cx, cz) = (f64::from(mouth.0), f64::from(mouth.2));
                let (fx, fz, yaw) = match dir {
                    0 => (1.0, 0.0, 90.0f32),
                    1 => (-1.0, 0.0, -90.0),
                    2 => (0.0, 1.0, 0.0),
                    _ => (0.0, -1.0, 180.0),
                };
                let at = |a: f64| [cx + fx * a, eye_y, cz + fz * a];
                let pile_a_m = f64::from(pile_a) * f64::from(VOXEL_SIZE_M);
                let outside = Pose {
                    above_ground: false,
                    pos: at(-7.0),
                    yaw_deg: yaw,
                    pitch_deg: -2.0,
                };
                let inside = Pose {
                    above_ground: false,
                    pos: at(pile_a_m - 1.6),
                    yaw_deg: yaw,
                    pitch_deg: -6.0,
                };
                // In the open part of the tunnel, 4.5 m from the mouth, looking at the fire.
                let mid = Pose {
                    above_ground: false,
                    pos: at(4.5),
                    yaw_deg: yaw,
                    pitch_deg: -3.0,
                };
                let near = Pose {
                    above_ground: false,
                    pos: at(pile_a_m - 1.1),
                    yaw_deg: yaw,
                    pitch_deg: -14.0,
                };
                // Slice plane across the axis through the middle of the tunnel: for a tunnel along
                // z the plane is x = mouth x, seen as a vertical slice across x (axis 2).
                let (axis, plane) = match dir {
                    0 | 1 => (1, f64::from(mouth.2)),
                    _ => (2, f64::from(mouth.0)),
                };
                let slices = |tag: &'static str| -> Vec<Capture> {
                    let _ = tag;
                    vec![
                        Capture::Render,
                        Capture::Slice(7, axis, plane, "soot"),
                        Capture::Slice(5, axis, plane, "co2"),
                        Capture::Slice(1, axis, plane, "o2"),
                        Capture::Slice(2, axis, plane, "t"),
                    ]
                };
                let light = s(light_s.unwrap_or(40.0));
                let seal = light + s(f64::from(value(o, SEAL_KEY).unwrap_or(60.0)));
                let end = value(o, END_KEY).map_or(seal + s(1500.0), |e| s(f64::from(e)));
                self.end_offset = end;
                // Cells to probe: the chamber behind the plug (what gets sealed) and one cell of
                // rock around it.
                let (blo, bhi) = match dir {
                    0 => (IVec3::new(shi.x, lo.y, lo.z), hi),
                    1 => (lo, IVec3::new(slo.x, hi.y, hi.z)),
                    2 => (IVec3::new(lo.x, lo.y, shi.z), hi),
                    _ => (lo, IVec3::new(hi.x, hi.y, slo.z)),
                };
                let (clo, chi) = (
                    cell_of(blo - IVec3::splat(CELL_VOXELS)),
                    cell_of(bhi + IVec3::splat(CELL_VOXELS)),
                );
                self.probe_cells = Some((clo, [chi[0] + 1, chi[1] + 1, chi[2] + 1]));
                self.scene.chamber = Some((blo, bhi));
                self.scene.plug = Some((slo, shi));
                self.steps = vec![
                    (0, Action::BooksStart),
                    (1, Action::Dig(lo, hi)),
                    (
                        s(20.0),
                        Action::Shot("cave_01_before".into(), outside, vec![Capture::Render]),
                    ),
                    (
                        s(22.0),
                        Action::Shot("cave_02_inside_empty".into(), inside, vec![Capture::Render]),
                    ),
                    (s(25.0), Action::Crib(plo, phi, "oak_wood")),
                    (
                        s(28.0),
                        Action::Shot("cave_03_woodpile".into(), near, vec![Capture::Render]),
                    ),
                    (
                        light,
                        Action::Ignite(
                            [pile_centre.x, phi.y - 1, pile_centre.z],
                            IGNITE_RADIUS_VOXELS,
                        ),
                    ),
                    (
                        light + s(30.0),
                        Action::Shot("cave_04_burning_open".into(), mid, slices("open")),
                    ),
                    (seal, Action::Fill(slo, shi, "granite")),
                    (
                        seal + s(10.0),
                        Action::Shot(
                            "cave_05_sealed_outside".into(),
                            outside,
                            vec![Capture::Render],
                        ),
                    ),
                    (
                        seal + s(120.0),
                        Action::Shot("cave_06_sealed_smoke".into(), inside, slices("during")),
                    ),
                    (
                        seal + s(480.0),
                        Action::Shot("cave_07_fire_dying".into(), inside, slices("dying")),
                    ),
                    (
                        end.saturating_sub(s(30.0)),
                        Action::Shot("cave_08_after".into(), inside, slices("after")),
                    ),
                    (end, Action::End),
                ];
            }
            Kind::Grove | Kind::Melt => {
                let x = f64::from(value(o, AT_X_KEY).unwrap_or(2150.0));
                let z = f64::from(value(o, AT_Z_KEY).unwrap_or(2640.0));
                self.scene.at_m = (x, z);
                // The scenes are placed when the world is ready (they need the terrain height);
                // the geometry is computed in `place_scene`, the cameras relative to `at_m`.
                if self.kind == Kind::Grove {
                    let light = s(light_s.unwrap_or(40.0));
                    let end = value(o, END_KEY).map_or(light + s(1000.0), |e| s(f64::from(e)));
                    self.end_offset = end;
                    self.steps = vec![
                        (0, Action::BooksStart),
                        (1, Action::Scene),
                        (
                            s(15.0),
                            Action::Shot(
                                "grove_01_before".into(),
                                grove_pose(x, z, 0),
                                vec![Capture::Render],
                            ),
                        ),
                        (
                            s(16.0),
                            Action::Shot(
                                "grove_01b_before_aerial".into(),
                                grove_pose(x, z, 1),
                                vec![Capture::Render],
                            ),
                        ),
                        (light, Action::Ignite([0, 0, 0], 0)),
                    ];
                    for (i, t) in [30.0, 120.0, 300.0, 600.0, 900.0].iter().enumerate() {
                        let name = format!("grove_{:02}_t{:03}", i + 2, *t as u32);
                        self.steps.push((
                            light + s(*t),
                            Action::Shot(
                                name.clone(),
                                grove_pose(x, z, 0),
                                vec![Capture::Render, Capture::Slice(7, 1, z + 9.0, "soot")],
                            ),
                        ));
                        self.steps.push((
                            light + s(*t) + 2,
                            Action::Shot(
                                format!("{name}_aerial"),
                                grove_pose(x, z, 1),
                                vec![Capture::Render],
                            ),
                        ));
                        self.steps.push((
                            light + s(*t) + 4,
                            Action::Shot(
                                format!("{name}_plume"),
                                grove_pose(x, z, 2),
                                vec![Capture::Render],
                            ),
                        ));
                    }
                    self.steps.push((end, Action::End));
                } else {
                    let light = s(light_s.unwrap_or(40.0));
                    let end = value(o, END_KEY).map_or(light + s(2600.0), |e| s(f64::from(e)));
                    self.end_offset = end;
                    self.steps = vec![
                        (0, Action::BooksStart),
                        (1, Action::Scene),
                        (
                            s(15.0),
                            Action::Shot(
                                "melt_01_before".into(),
                                melt_pose(x, z, 0),
                                vec![Capture::Render],
                            ),
                        ),
                        (light, Action::Ignite([0, 0, 0], 0)),
                    ];
                    for (i, t) in [60.0, 600.0, 1200.0, 1800.0, 2500.0].iter().enumerate() {
                        self.steps.push((
                            light + s(*t),
                            Action::Shot(
                                format!("melt_{:02}_t{:04}", i + 2, *t as u32),
                                melt_pose(x, z, 0),
                                vec![Capture::Render],
                            ),
                        ));
                    }
                    self.steps.push((end, Action::End));
                }
            }
        }
        if value(o, FIRE_KEY).is_some_and(|v| v < 0.5) {
            self.steps.retain(|(_, a)| !matches!(a, Action::Ignite(..)));
        }
        self.steps.sort_by_key(|(t, _)| *t);
    }
}

/// Camera of the grove shots: 0 = ground view from the south-west, 1 = aerial.
fn grove_pose(x: f64, z: f64, which: u32) -> Pose {
    match which {
        0 => Pose {
            above_ground: true,
            pos: [x - 10.0, 3.0, z - 10.0],
            yaw_deg: 46.0,
            pitch_deg: 6.0,
        },
        1 => Pose {
            above_ground: true,
            pos: [x - 22.0, 16.0, z - 22.0],
            yaw_deg: 45.0,
            pitch_deg: -14.0,
        },
        // From the south, far enough to see the plume (up to 40 m) over the grove.
        _ => Pose {
            above_ground: true,
            pos: [x + 13.0, 4.0, z - 46.0],
            yaw_deg: 0.0,
            pitch_deg: 14.0,
        },
    }
}

/// Camera of the melt shots.
fn melt_pose(x: f64, z: f64, _which: u32) -> Pose {
    Pose {
        above_ground: true,
        pos: [x + 0.4, 1.7, z - 2.4],
        yaw_deg: 0.0,
        pitch_deg: -24.0,
    }
}

/// Surface of the column at voxel (x, z): scans from `start` downward (or upward if `start` is
/// solid) for at most 60 voxels. Returns the y of the highest solid voxel.
fn column_surface(world: &VoxelWorld, x: i32, z: i32, start: i32) -> Option<i32> {
    let mut y = start;
    if !world.get(VoxelPos::new(x, y, z)).is_air() {
        for _ in 0..60 {
            y += 1;
            if world.get(VoxelPos::new(x, y, z)).is_air() {
                return Some(y - 1);
            }
        }
        return None;
    }
    for _ in 0..80 {
        y -= 1;
        if !world.get(VoxelPos::new(x, y, z)).is_air() {
            return Some(y);
        }
    }
    None
}

/// Mean temperature and the like of the cells of a box of the window (see [`RegionStats`]).
fn region_stats(
    snap: &WindowSnapshot,
    tables: &cw_sim_atmos::GasTables,
    o2: usize,
    co2: usize,
    lo: [i32; 3],
    hi: [i32; 3],
) -> RegionStats {
    let (mut n_total, mut n_o2, mut n_co2) = (0.0f64, 0.0f64, 0.0f64);
    let (mut cv_sum, mut t_sum, mut t_max) = (0.0f64, 0.0f64, 0.0f64);
    let (mut p_sum, mut p_w) = (0.0f64, 0.0f64);
    let (mut wall_w, mut wall_sum, mut wall_max) = (0.0f64, 0.0f64, 0.0f64);
    let (mut rock_w, mut rock_sum, mut rock_max) = (0.0f64, 0.0f64, 0.0f64);
    for z in lo[2]..hi[2] {
        for y in lo[1]..hi[1] {
            for x in lo[0]..hi[0] {
                let Some(slot) = snap.slot([x, y, z]) else {
                    continue;
                };
                let g = snap.grid.cell(slot);
                let vox = g.s0 & 1023;
                if vox >= 64 {
                    let cv: f64 = (0..8)
                        .map(|i| f64::from(g.moles[i]) * MOLE_UNIT_MOL * tables.cv_j_molk[i])
                        .sum();
                    let n_gas: f64 = (0..8)
                        .map(|i| f64::from(g.moles[i]) * MOLE_UNIT_MOL * tables.pressure_weight[i])
                        .sum();
                    if cv > 0.0 {
                        let t = f64::from(g.energy) * ENERGY_UNIT_J / cv;
                        cv_sum += cv;
                        t_sum += t * cv;
                        t_max = t_max.max(t);
                        let p = n_gas * cw_data::GAS_CONSTANT_J_MOLK * t
                            / (f64::from(vox) * cw_sim_atmos::units::VOXEL_VOLUME_M3);
                        p_sum += p * f64::from(vox);
                        p_w += f64::from(vox);
                    }
                    n_total += n_gas;
                    n_o2 += f64::from(g.moles[o2]) * MOLE_UNIT_MOL;
                    n_co2 += f64::from(g.moles[co2]) * MOLE_UNIT_MOL;
                }
                let ms = MatterStatics::from_words(&snap.grid.matter_stat[slot * 8..slot * 8 + 8]);
                if ms.capacity_j_k > 0 {
                    let t = ms.temperature_k(f64::from(snap.grid.matter[slot]));
                    let w = f64::from(ms.capacity_j_k);
                    if vox > 0 {
                        wall_w += w;
                        wall_sum += w * t;
                        wall_max = wall_max.max(t);
                    } else {
                        rock_w += w;
                        rock_sum += w * t;
                        rock_max = rock_max.max(t);
                    }
                }
            }
        }
    }
    let div = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    RegionStats {
        o2_pct: 100.0 * div(n_o2, n_total),
        co2_pct: 100.0 * div(n_co2, n_total),
        gas_t_mean_k: div(t_sum, cv_sum),
        gas_t_max_k: t_max,
        pressure_mean_pa: div(p_sum, p_w),
        wall_t_mean_k: div(wall_sum, wall_w),
        wall_t_max_k: wall_max,
        rock_t_mean_k: div(rock_sum, rock_w),
        rock_t_max_k: rock_max,
    }
}

impl M5Demo {
    /// Ticks since the start of the script, once it has started.
    fn offset(&self, tick: u64) -> Option<u64> {
        self.t0_tick.map(|t0| tick.saturating_sub(t0))
    }

    /// Adds a frame's GPU timings to the budget sums (call for every frame after the ignition).
    pub fn record_gpu(&mut self, total_ms: f32, smoke_ms: f32) {
        if self.ignite_tick.is_none() {
            return;
        }
        let f = &mut self.gpu_frames;
        f.n += 1;
        f.total_ms += f64::from(total_ms);
        if smoke_ms > 0.0 {
            f.smoke_frames += 1;
            f.smoke_ms += f64::from(smoke_ms);
            f.smoke_max_ms = f.smoke_max_ms.max(f64::from(smoke_ms));
        }
    }

    /// One frame of the script (call before rendering).
    pub fn frame(&mut self, ctx: &mut DemoCtx<'_, '_>) -> DemoOutput {
        let mut out = DemoOutput::default();
        if self.done {
            out.exit = true;
            return out;
        }
        let tick = ctx.sim.tick_index().0;
        if self.t0_tick.is_none() {
            if !ctx.ready {
                return out;
            }
            self.t0_tick = Some(tick);
            self.next_sample = 0;
            tracing::info!(demo = self.kind.name(), tick, "m5 demo starts");
            if let Some((a, b)) = self.perf {
                out.perf_span = Some((tick + a, tick + b));
                self.perf_requested = true;
            }
            let path = self.out_dir.join(format!("{}.csv", self.kind.name()));
            match std::fs::File::create(&path) {
                Ok(f) if self.sample_ticks > 0 => self.csv = Some(std::io::BufWriter::new(f)),
                Ok(_) => {}
                Err(e) => tracing::error!("cannot create {}: {e}", path.display()),
            }
        }
        let t = self.offset(tick).unwrap_or(0);
        // A shot in progress.
        let mut shot_busy = false;
        if let Some(shot) = self.active.as_mut() {
            shot_busy = true;
            if shot.wait > 0 {
                shot.wait -= 1;
            } else if let Some(cap) = shot.captures.pop_front() {
                match cap {
                    Capture::Render => {
                        out.render = Some(RenderRequest {
                            path: self.out_dir.join(format!("{}.png", shot.name)),
                        });
                        shot.wait = 2;
                    }
                    Capture::Slice(mode, axis, plane, suffix) => {
                        if mode != 0 && shot.wait == 0 {
                            // The slice is set now and written SLICE_FRAMES frames later.
                            if let Some(a) = ctx.atmos.as_deref_mut() {
                                a.set_slice(mode, axis, plane);
                            }
                            shot.captures
                                .push_front(Capture::Slice(0, axis, plane, suffix));
                            shot.wait = SLICE_FRAMES;
                        } else if let Some((w, h, rgba)) = ctx
                            .atmos
                            .as_deref()
                            .and_then(|a| a.handle.minimap())
                            .and_then(|m| crop_slice(&m, self.probe_cells, 40))
                        {
                            let path = self.out_dir.join(format!("{}_{suffix}.png", shot.name));
                            if let Err(e) = crate::png::write_rgba8(&path, w, h, &rgba) {
                                tracing::error!("cannot write {}: {e:#}", path.display());
                            }
                        }
                    }
                }
            }
            if shot.captures.is_empty() && shot.wait == 0 {
                self.active = None;
            }
        }
        // Steps that are due.
        while !shot_busy && self.next_step < self.steps.len() && self.steps[self.next_step].0 <= t {
            let action = self.steps[self.next_step].1.clone();
            if matches!(action, Action::Shot(..)) && (self.active.is_some() || !self.shots) {
                if self.active.is_some() {
                    break;
                }
                self.next_step += 1;
                continue;
            }
            self.next_step += 1;
            match action {
                Action::BooksStart => {
                    // One tick of the fire's books before the first read.
                    if let Some(a) = ctx.atmos.as_deref() {
                        let _ = a.handle.fire_summary();
                    }
                }
                Action::Dig(lo, hi) => {
                    ctx.world.fill_box(VoxelPos(lo), VoxelPos(hi), Voxel::AIR);
                    ctx.sim.emit(SimEvent::VoxelsRemoved {
                        region: VoxelBox::new(VoxelPos(lo - IVec3::ONE), VoxelPos(hi + IVec3::ONE)),
                    });
                    // What the walls are made of (a diagnostic of the log).
                    let mut counts: std::collections::BTreeMap<String, u64> = Default::default();
                    let mut count = |p: IVec3| {
                        let m = ctx.world.get(VoxelPos(p)).material();
                        *counts
                            .entry(ctx.registry.get(m).map_or("?".into(), |m| m.name.clone()))
                            .or_default() += 1;
                    };
                    for y in lo.y - 1..=hi.y {
                        for k in lo.x - 1..=hi.x {
                            count(IVec3::new(k, y, lo.z - 1));
                            count(IVec3::new(k, y, hi.z));
                        }
                        for k in lo.z - 1..=hi.z {
                            count(IVec3::new(lo.x - 1, y, k));
                            count(IVec3::new(hi.x, y, k));
                        }
                    }
                    tracing::info!(?lo, ?hi, walls = ?counts, "m5 demo: tunnel dug");
                }
                Action::Fill(lo, hi, name) => {
                    let Some(id) = ctx.registry.id_of(name) else {
                        tracing::error!(name, "m5 demo: unknown material");
                        continue;
                    };
                    ctx.world
                        .fill_box(VoxelPos(lo), VoxelPos(hi), Voxel::from_material(id));
                    ctx.sim.emit(SimEvent::VoxelsAdded {
                        region: VoxelBox::new(VoxelPos(lo - IVec3::ONE), VoxelPos(hi + IVec3::ONE)),
                    });
                    let n = (hi - lo).x * (hi - lo).y * (hi - lo).z;
                    tracing::info!(name, voxels = n, ?lo, ?hi, "m5 demo: box placed");
                    if self.books_start.is_none() {
                        self.books_start = self.take_books(ctx, tick);
                    }
                }
                Action::Crib(lo, hi, name) => {
                    let Some(id) = ctx.registry.id_of(name) else {
                        tracing::error!(name, "m5 demo: unknown material");
                        continue;
                    };
                    let mut n = 0u32;
                    for z in lo.z..hi.z {
                        for y in lo.y..hi.y {
                            for x in lo.x..hi.x {
                                if (x + y + z).rem_euclid(2) == 0
                                    && ctx
                                        .world
                                        .set(VoxelPos::new(x, y, z), Voxel::from_material(id))
                                {
                                    n += 1;
                                }
                            }
                        }
                    }
                    ctx.sim.emit(SimEvent::VoxelsAdded {
                        region: VoxelBox::new(VoxelPos(lo - IVec3::ONE), VoxelPos(hi + IVec3::ONE)),
                    });
                    self.scene.fuel_voxels = u64::from(n);
                    tracing::info!(name, voxels = n, ?lo, ?hi, "m5 demo: crib placed");
                    if self.books_start.is_none() {
                        self.books_start = self.take_books(ctx, tick);
                    }
                }
                Action::Scene => {
                    self.place_scene(ctx);
                    self.books_start = self.take_books(ctx, tick);
                }
                Action::Ignite(v, r) => {
                    let (v, r) = if r == 0 {
                        self.scene_ignition.unwrap_or((v, r))
                    } else {
                        (v, r)
                    };
                    if self.books_start.is_none() {
                        self.books_start = self.take_books(ctx, tick);
                    }
                    if let Some(a) = ctx.atmos.as_deref() {
                        a.handle.ignite_at(v, r);
                    }
                    self.ignite_tick = Some(tick);
                    tracing::info!(voxel = ?v, radius = r, "m5 demo: fire lit");
                }
                Action::Shot(name, pose, captures) => {
                    let y = if pose.above_ground {
                        (ctx.ground_m)(ctx.world, pose.pos[0], pose.pos[2]) + pose.pos[1]
                    } else {
                        pose.pos[1]
                    };
                    ctx.camera.position_m = cw_core::glam::DVec3::new(pose.pos[0], y, pose.pos[2]);
                    ctx.camera.yaw = pose.yaw_deg.to_radians();
                    ctx.camera.pitch = pose.pitch_deg.to_radians();
                    tracing::info!(name, ?pose, "m5 demo: shot");
                    self.active = Some(ActiveShot {
                        name,
                        captures: captures.into(),
                        wait: SHOT_FRAMES,
                    });
                    break;
                }
                Action::End => {
                    self.finish(ctx, tick);
                    out.exit = true;
                    return out;
                }
            }
        }
        // The CSV.
        if self.sample_ticks > 0 && t >= self.next_sample && self.probe_cells.is_some() {
            self.next_sample = t + self.sample_ticks;
            self.sample(ctx, tick, t);
        }
        out
    }

    /// Places the grove or the melt scene.
    fn place_scene(&mut self, ctx: &mut DemoCtx<'_, '_>) {
        let (ax, az) = self.scene.at_m;
        let reg = ctx.registry;
        let id = |n: &str| reg.id_of(n);
        let (Some(oak), Some(foliage), Some(ice)) = (id("oak_wood"), id("foliage"), id("ice"))
        else {
            tracing::error!("m5 demo: oak_wood, foliage or ice missing from the materials");
            return;
        };
        let to_v = |m: f64| (m / f64::from(VOXEL_SIZE_M)).floor() as i32;
        if self.kind == Kind::Melt {
            // A block of ice in one cell and a pile of oak in the next cell to the east. Both
            // stand on a plinth of granite whose top is aligned to the cells, so that the cell of
            // the ice holds ice and air only: matter in one cell shares one temperature, and ice
            // in a cell with ground would melt at the temperature of the ground.
            let (vx, vz) = (
                to_v(ax).div_euclid(CELL_VOXELS) * CELL_VOXELS,
                to_v(az).div_euclid(CELL_VOXELS) * CELL_VOXELS,
            );
            let ground = (ctx.ground_m)(ctx.world, ax, az);
            let vy = (ground / f64::from(VOXEL_SIZE_M)).round() as i32;
            let top = (vy + CELL_VOXELS - 1).div_euclid(CELL_VOXELS) * CELL_VOXELS;
            let ice_box = (
                IVec3::new(vx + 2, top, vz + 2),
                IVec3::new(vx + 6, top + 2, vz + 6),
            );
            let pile = (
                IVec3::new(vx + 8, top, vz),
                IVec3::new(vx + 16, top + 5, vz + 8),
            );
            let pile_west = (IVec3::new(vx - 8, top, vz), IVec3::new(vx, top + 5, vz + 8));
            let plinth = (IVec3::new(vx - 8, vy, vz), IVec3::new(vx + 16, top, vz + 8));
            let granite = ctx.registry.id_of("granite").unwrap_or(oak);
            for (b, m) in [
                (plinth, granite),
                (ice_box, ice),
                (pile, oak),
                (pile_west, oak),
            ] {
                ctx.world
                    .fill_box(VoxelPos(b.0), VoxelPos(b.1), Voxel::from_material(m));
                ctx.sim.emit(SimEvent::VoxelsAdded {
                    region: VoxelBox::new(VoxelPos(b.0 - IVec3::ONE), VoxelPos(b.1 + IVec3::ONE)),
                });
            }
            self.scene.ice = Some(ice_box);
            self.scene.wet = Some((
                IVec3::new(vx - 60, vy - 30, vz - 60),
                IVec3::new(vx + 76, vy + 30, vz + 68),
            ));
            self.scene.fuel_voxels = 2 * 8 * 8 * 5;
            self.scene_ignition = Some(([vx + 4, top + 4, vz + 4], 14));
            self.probe_cells = Some((cell_of(IVec3::new(vx - 24, top - 8, vz - 16)), {
                let c = cell_of(IVec3::new(vx + 32, top + 24, vz + 24));
                [c[0] + 1, c[1] + 1, c[2] + 1]
            }));
            tracing::info!(?ice_box, ?pile, "m5 demo: melt scene placed");
            return;
        }
        // The grove: 6 x 4 trees on a 4.5 m grid with jitter, a litter layer of foliage on the
        // ground between them, the fire at the west edge.
        let mut rng = Pcg32::from_seed(0x61d0_5eed);
        let mut rand =
            |lo: f64, hi: f64| lo + (hi - lo) * (f64::from(rng.next_u32()) / f64::from(u32::MAX));
        let (nx, nz, spacing_m) = (6, 4, 4.5);
        let (gx0, gz0) = (ax, az);
        let (gx1, gz1) = (
            ax + f64::from(nx) * spacing_m,
            az + f64::from(nz) * spacing_m,
        );
        let mut fuel = 0u64;
        let mut lo = IVec3::splat(i32::MAX);
        let mut hi = IVec3::splat(i32::MIN);
        let mut grow = |p: IVec3| {
            lo = lo.min(p);
            hi = hi.max(p + IVec3::ONE);
        };
        // Ground heights per metre of the grove, from the world.
        let place = |world: &mut VoxelWorld, p: IVec3, m| -> bool {
            world.get(VoxelPos(p)).is_air() && world.set(VoxelPos(p), Voxel::from_material(m))
        };
        // Litter first.
        let (x0v, x1v, z0v, z1v) = (to_v(gx0), to_v(gx1), to_v(gz0), to_v(gz1));
        let mut litter = 0u64;
        let (litter_on, trunks_on, crowns_on) = (
            self.parts & 1 != 0,
            self.parts & 2 != 0,
            self.parts & 4 != 0,
        );
        if let Some(h) = ctx.hydro {
            let hs = h.stats();
            tracing::info!(
                surface_m3 = hs.surface_m3,
                soil_m3 = hs.soil_m3,
                rain_mm_h = hs.rain_mm_h,
                "m5 demo: hydro water before the planting"
            );
        }
        for mz in (z0v..if litter_on { z1v } else { z0v }).step_by(10) {
            for mx in (x0v..x1v).step_by(10) {
                let ground = (ctx.ground_m)(ctx.world, f64::from(mx) * 0.1, f64::from(mz) * 0.1);
                let start = (ground / f64::from(VOXEL_SIZE_M)).round() as i32;
                for dz in 0..10 {
                    for dx in 0..10 {
                        let (x, z) = (mx + dx, mz + dz);
                        if x >= x1v || z >= z1v {
                            continue;
                        }
                        let Some(top) = column_surface(ctx.world, x, z, start) else {
                            continue;
                        };
                        let surface = ctx.world.get(VoxelPos::new(x, top, z));
                        if reg.get(surface.material()).is_none_or(|m| {
                            m.phase != cw_data::Phase::Solid && m.phase != cw_data::Phase::Granular
                        }) {
                            continue;
                        }
                        for dy in 1..=2 {
                            if place(ctx.world, IVec3::new(x, top + dy, z), foliage) {
                                litter += 1;
                                grow(IVec3::new(x, top + dy, z));
                            }
                        }
                    }
                }
            }
        }
        fuel += litter;
        // Trees.
        let mut trees = 0;
        for j in 0..nz {
            for i in 0..nx {
                let tx = gx0 + (f64::from(i) + 0.5) * spacing_m + rand(-0.7, 0.7);
                let tz = gz0 + (f64::from(j) + 0.5) * spacing_m + rand(-0.7, 0.7);
                let ground = (ctx.ground_m)(ctx.world, tx, tz);
                let y0 = (ground / f64::from(VOXEL_SIZE_M)).round() as i32;
                let (cxv, czv) = (to_v(tx), to_v(tz));
                let height = rand(45.0, 60.0) as i32;
                // Trunk of 3 x 3 voxels (0.3 m).
                for dy in -1..(if trunks_on { height } else { -1 }) {
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            let p = IVec3::new(cxv + dx, y0 + dy, czv + dz);
                            let v = ctx.world.get(VoxelPos(p));
                            if v.is_air() && ctx.world.set(VoxelPos(p), Voxel::from_material(oak)) {
                                fuel += 1;
                                grow(p);
                            }
                        }
                    }
                }
                // Crown: an ellipsoidal shell of foliage 2.5 voxels thick.
                let (rx, ry) = (rand(16.0, 21.0), rand(12.0, 16.0));
                let cy = y0 + height - 2;
                let (ex, ey) = (rx.ceil() as i32, ry.ceil() as i32);
                for dy in -ey..=(if crowns_on { ey } else { -ey - 1 }) {
                    for dz in -ex..=ex {
                        for dx in -ex..=ex {
                            let q = ((f64::from(dx) / rx).powi(2)
                                + (f64::from(dy) / ry).powi(2)
                                + (f64::from(dz) / rx).powi(2))
                            .sqrt();
                            if q <= 1.0 && q >= 1.0 - 2.5 / ry.min(rx) {
                                let p = IVec3::new(cxv + dx, cy + dy, czv + dz);
                                if place(ctx.world, p, foliage) {
                                    fuel += 1;
                                    grow(p);
                                }
                            }
                        }
                    }
                }
                trees += 1;
            }
        }
        ctx.sim.emit(SimEvent::VoxelsAdded {
            region: VoxelBox::new(VoxelPos(lo - IVec3::ONE), VoxelPos(hi + IVec3::ONE)),
        });
        self.scene.grove = Some((lo, hi));
        self.scene.fuel_voxels = fuel;
        // The fire at the west edge, in the middle of the litter along z.
        let mid_z = (z0v + z1v) / 2;
        let ground = (ctx.ground_m)(ctx.world, f64::from(x0v + 5) * 0.1, f64::from(mid_z) * 0.1);
        let gy = (ground / f64::from(VOXEL_SIZE_M)).round() as i32;
        self.scene_ignition = Some(([x0v + 6, gy + 1, mid_z], 12));
        self.probe_cells = Some((cell_of(lo - IVec3::splat(CELL_VOXELS)), {
            let c = cell_of(hi + IVec3::new(CELL_VOXELS, 400, CELL_VOXELS));
            [c[0] + 1, c[1] + 1, c[2] + 1]
        }));
        tracing::info!(
            trees,
            litter_voxels = litter,
            fuel_voxels = fuel,
            ?lo,
            ?hi,
            "m5 demo: grove planted"
        );
    }

    /// Reads the counters of the moment for the books.
    fn take_books(&self, ctx: &DemoCtx<'_, '_>, tick: u64) -> Option<Books> {
        let atmos = ctx.atmos.as_deref()?;
        let mut extra = Vec::new();
        if self.kind == Kind::Melt
            && let Some((lo, hi)) = self.scene.ice
        {
            let (n, kg) = self.count_ice(ctx, lo, hi);
            extra.push(("ice_voxels_in_block".to_owned(), n as f64));
            extra.push(("ice_kg_in_block".to_owned(), kg));
            if let Some(wet) = self.scene.wet {
                extra.push((
                    "liquid_kg_in_region".to_owned(),
                    self.count_liquid_kg(ctx, wet),
                ));
            }
            if let Some(h) = ctx.hydro {
                let s = h.stats();
                extra.push(("hydro_surface_m3".to_owned(), s.surface_m3));
                extra.push(("hydro_soil_m3".to_owned(), s.soil_m3));
                extra.push(("hydro_store_m3".to_owned(), s.store_m3));
                extra.push(("hydro_rain_m3".to_owned(), s.rain_m3));
                extra.push(("hydro_evaporated_m3".to_owned(), s.evaporated_m3));
                extra.push(("hydro_drained_m3".to_owned(), s.drained_m3));
                extra.push(("hydro_boundary_out_m3".to_owned(), s.boundary_out_m3));
                extra.push(("hydro_inflow_m3".to_owned(), s.inflow_m3));
                extra.push((
                    "hydro_ledger_ok".to_owned(),
                    f64::from(u8::from(s.ledger_ok)),
                ));
            }
        }
        if let Some((lo, hi)) = self.scene.grove
            && tick > 0
        {
            let ash = self.count_material(ctx, "ash", lo, hi);
            extra.push(("ash_voxels_in_grove".to_owned(), ash as f64));
            let oak = self.count_material(ctx, "oak_wood", lo, hi);
            let foliage = self.count_material(ctx, "foliage", lo, hi);
            extra.push(("oak_voxels_in_grove".to_owned(), oak as f64));
            extra.push(("foliage_voxels_in_grove".to_owned(), foliage as f64));
        }
        Some(Books {
            tick,
            ledger: atmos.handle.ledger(),
            fire: atmos.handle.fire_summary().books,
            stats: atmos.handle.stats(),
            extra,
        })
    }

    /// Voxels and mass of the material called `ice` in a box.
    fn count_ice(&self, ctx: &DemoCtx<'_, '_>, lo: IVec3, hi: IVec3) -> (u64, f64) {
        let Some(id) = ctx.registry.id_of("ice") else {
            return (0, 0.0);
        };
        let mut n = 0u64;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    if ctx.world.get(VoxelPos::new(x, y, z)).material() == id {
                        n += 1;
                    }
                }
            }
        }
        let density = ctx
            .registry
            .get(id)
            .map_or(0.0, |m| f64::from(m.density_kg_m3));
        (n, n as f64 * density * 1.0e-3)
    }

    /// Voxels of air in a box.
    fn count_gas_voxels(&self, ctx: &DemoCtx<'_, '_>, lo: IVec3, hi: IVec3) -> u64 {
        let mut n = 0u64;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    if ctx.world.get(VoxelPos::new(x, y, z)).is_air() {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    /// Voxels of a material (by name) in a box.
    fn count_material(&self, ctx: &DemoCtx<'_, '_>, name: &str, lo: IVec3, hi: IVec3) -> u64 {
        let Some(id) = ctx.registry.id_of(name) else {
            return 0;
        };
        let mut n = 0u64;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    if ctx.world.get(VoxelPos::new(x, y, z)).material() == id {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    /// Kilograms of liquid in the voxels of a box (the fill level is the aux byte of a liquid).
    fn count_liquid_kg(&self, ctx: &DemoCtx<'_, '_>, (lo, hi): (IVec3, IVec3)) -> f64 {
        let mut kg = 0.0;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let v = ctx.world.get(VoxelPos::new(x, y, z));
                    if v.is_air() {
                        continue;
                    }
                    if let Some(m) = ctx.registry.get(v.material())
                        && m.phase == cw_data::Phase::Liquid
                    {
                        kg += f64::from(v.aux()) / 255.0 * f64::from(m.density_kg_m3) * 1.0e-3;
                    }
                }
            }
        }
        kg
    }

    /// One CSV row.
    fn sample(&mut self, ctx: &DemoCtx<'_, '_>, tick: u64, t: u64) {
        let Some(atmos) = ctx.atmos.as_deref() else {
            return;
        };
        let stats = atmos.handle.stats();
        let fire = atmos.handle.fire_summary();
        let mut row: Vec<(String, f64)> = vec![
            ("tick".into(), tick as f64),
            ("t_s".into(), t as f64 / TICKS_PER_S as f64),
        ];
        for name in ["O2", "CO2", "H2O", "CO", "soot", "N2"] {
            if let Some(slot) = atmos.slot_by_name(name) {
                row.push((format!("window_{name}_mol"), stats.window_moles[slot]));
            }
        }
        row.push(("window_energy_j".into(), stats.window_energy_j));
        row.push(("burning_voxels".into(), stats.burning_voxels as f64));
        row.push(("burnt_voxels".into(), stats.burnt_voxels as f64));
        row.push(("fuel_burnt_kg".into(), stats.fuel_burnt_kg));
        row.push(("fire_kw".into(), stats.fire_power_w * 1.0e-3));
        row.push(("heat_released_mj".into(), fire.books.heat_j * 1.0e-6));
        row.push(("plume_top_m".into(), f64::from(stats.plume_top_m)));
        row.push(("awake_tiles".into(), f64::from(stats.awake_tiles)));
        row.push((
            "atmos_gpu_ms".into(),
            stats.gpu_ms.map_or(f64::NAN, f64::from),
        ));
        row.push(("atmos_cpu_ms".into(), stats.cpu_ms));
        row.push(("ledger_ok".into(), f64::from(u8::from(stats.ledger_ok))));
        row.push(("melted_voxels".into(), stats.melted_voxels as f64));
        row.push(("boiled_steps".into(), stats.boiled_steps as f64));
        row.push(("condensed_steps".into(), stats.condensed_steps as f64));
        let snap = if self.snapshot && self.probe_cells.is_some() {
            match atmos.handle.snapshot() {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("m5 demo: no snapshot of the window: {e}");
                    None
                }
            }
        } else {
            None
        };
        if let Some(snap) = snap
            && let Some((lo, hi)) = self.probe_cells
        {
            let (tables, _) = atmos.probe_tables();
            let o2 = atmos.slot_by_name("O2").unwrap_or(1);
            let co2 = atmos.slot_by_name("CO2").unwrap_or(3);
            let r = region_stats(&snap, tables, o2, co2, lo, hi);
            row.push(("region_o2_pct".into(), r.o2_pct));
            row.push(("region_co2_pct".into(), r.co2_pct));
            row.push(("gas_t_mean_k".into(), r.gas_t_mean_k));
            row.push(("gas_t_max_k".into(), r.gas_t_max_k));
            row.push(("pressure_mean_pa".into(), r.pressure_mean_pa));
            row.push(("wall_t_mean_k".into(), r.wall_t_mean_k));
            row.push(("wall_t_max_k".into(), r.wall_t_max_k));
            row.push(("rock_t_mean_k".into(), r.rock_t_mean_k));
            row.push(("rock_t_max_k".into(), r.rock_t_max_k));
            // Energy of the gas and the matter in the box and two cells around it (J; the
            // enthalpy of the matter carries an offset, only the changes mean something).
            let (mut e_gas, mut e_matter) = (0.0f64, 0.0f64);
            for z in lo[2] - 2..hi[2] + 2 {
                for y in lo[1] - 2..hi[1] + 2 {
                    for x in lo[0] - 2..hi[0] + 2 {
                        if let Some(slot) = snap.slot([x, y, z]) {
                            e_gas += f64::from(snap.grid.energy[slot]) * ENERGY_UNIT_J;
                            e_matter += f64::from(snap.grid.matter[slot]);
                        }
                    }
                }
            }
            row.push(("box_gas_energy_j".into(), e_gas));
            row.push(("box_matter_enthalpy_j".into(), e_matter));
        }
        // The seal of the cave: gas voxels in the chamber and granite voxels in the plug (they
        // change only when something edits the voxels).
        if let (Some((clo, chi)), Some((plo, phi))) = (self.scene.chamber, self.scene.plug) {
            let air = self.count_gas_voxels(ctx, clo, chi);
            let granite = self.count_material(ctx, "granite", plo, phi);
            row.push(("chamber_gas_voxels".into(), air as f64));
            row.push(("plug_granite_voxels".into(), granite as f64));
        }
        if let Some(h) = ctx.hydro {
            let hs = h.stats();
            row.push(("hydro_surface_m3".into(), hs.surface_m3));
            row.push(("hydro_soil_m3".into(), hs.soil_m3));
            row.push(("hydro_rain_mm_h".into(), hs.rain_mm_h));
            row.push(("hydro_ledger_ok".into(), f64::from(u8::from(hs.ledger_ok))));
        }
        if self.kind == Kind::Melt
            && let Some((lo, hi)) = self.scene.ice
        {
            let (n, kg) = self.count_ice(ctx, lo, hi);
            row.push(("ice_voxels".into(), n as f64));
            row.push(("ice_kg".into(), kg));
            if let Some(wet) = self.scene.wet {
                row.push(("liquid_kg_region".into(), self.count_liquid_kg(ctx, wet)));
            }
        }
        // Budget statistics (only while a fire exists).
        if self.ignite_tick.is_some() {
            self.samples += 1;
            self.awake_tiles_sum += f64::from(stats.awake_tiles);
            self.awake_tiles_max = self.awake_tiles_max.max(stats.awake_tiles);
            if let Some(ms) = stats.heat_gpu_ms {
                self.heat_gpu_sum += f64::from(ms);
                self.heat_gpu_n += 1;
            }
            self.fire_ms_sum += stats.fire_ms;
            self.fire_ms_max = self.fire_ms_max.max(stats.fire_ms);
            self.burning_max = self.burning_max.max(stats.burning_voxels);
        }
        if let Some(csv) = self.csv.as_mut() {
            let mut text = String::new();
            if !self.csv_header {
                self.csv_header = true;
                let _ = writeln!(
                    text,
                    "{}",
                    row.iter()
                        .map(|(k, _)| k.as_str())
                        .collect::<Vec<_>>()
                        .join(",")
                );
            }
            let _ = writeln!(
                text,
                "{}",
                row.iter()
                    .map(|(_, v)| format!("{v:.6}"))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            if let Err(e) = csv.write_all(text.as_bytes()).and_then(|()| csv.flush()) {
                tracing::error!("cannot write the CSV: {e}");
            }
        }
        if self.samples.is_multiple_of(10) && self.samples > 0 {
            tracing::info!(t_s = t as f64 / TICKS_PER_S as f64, row = ?row.iter().map(|(k, v)| format!("{k}={v:.3}")).collect::<Vec<_>>(), "m5 demo sample");
        }
    }

    /// The end of the script: the books and the budget numbers.
    fn finish(&mut self, ctx: &mut DemoCtx<'_, '_>, tick: u64) {
        self.done = true;
        let Some(atmos) = ctx.atmos.as_deref() else {
            tracing::info!("m5 demo finished (no atmosphere: nothing to book)");
            return;
        };
        let Some(end) = self.take_books(ctx, tick) else {
            return;
        };
        let start = self.books_start.clone().unwrap_or_else(|| end.clone());
        let text = self.books_text(atmos, &start, &end);
        let path = self.out_dir.join(format!("{}_books.txt", self.kind.name()));
        if let Err(e) = std::fs::write(&path, &text) {
            tracing::error!("cannot write {}: {e}", path.display());
        }
        for line in text.lines() {
            tracing::info!("books: {line}");
        }
        let gpu = atmos.handle.gpu_timing();
        let cpu = atmos.handle.cpu_timing();
        let g = &self.gpu_frames;
        let n = self.samples.max(1) as f64;
        tracing::info!(
            atmos_gpu_ms = ?(gpu.mean, gpu.p50, gpu.p95, gpu.max),
            atmos_cpu_ms = ?(cpu.mean, cpu.p50, cpu.p95, cpu.max),
            awake_tiles_mean = self.awake_tiles_sum / n,
            awake_tiles_max = self.awake_tiles_max,
            heat_gpu_ms_mean = self.heat_gpu_sum / self.heat_gpu_n.max(1) as f64,
            fire_ms_mean = self.fire_ms_sum / n,
            fire_ms_max = self.fire_ms_max,
            burning_voxels_max = self.burning_max,
            frames = g.n,
            render_gpu_ms_mean = g.total_ms / g.n.max(1) as f64,
            smoke_frames = g.smoke_frames,
            smoke_ms_mean = g.smoke_ms / g.smoke_frames.max(1) as f64,
            smoke_ms_max = g.smoke_max_ms,
            "m5 demo budget summary (since the fire was lit)"
        );
    }

    fn books_text(&self, atmos: &AtmosTool, a: &Books, b: &Books) -> String {
        let mut o = String::new();
        let (tables, elements) = atmos.probe_tables();
        let secs = (b.tick.saturating_sub(a.tick)) as f64 / TICKS_PER_S as f64;
        let _ = writeln!(
            o,
            "M5 demo `{}`: books from tick {} to tick {} ({secs:.0} s simulated)",
            self.kind.name(),
            a.tick,
            b.tick
        );
        let _ = writeln!(
            o,
            "atmosphere ledger: {} ({} checks, {} violations)",
            if b.ledger.is_exact() {
                "EXACT"
            } else {
                "BROKEN"
            },
            b.ledger.checks,
            b.ledger.violations.len()
        );
        for v in &b.ledger.violations {
            let _ = writeln!(o, "  violation: {v}");
        }
        let _ = writeln!(
            o,
            "saturations {}, capped substeps {}, condensed steps {}, water owed to the world {} steps",
            b.stats.saturations,
            b.stats.capped_substeps,
            b.stats.condensed_steps,
            b.stats.water_debt_steps
        );
        let _ = writeln!(o, "\nGas, mol per species (window + store):");
        let _ = writeln!(
            o,
            "{:>6} {:>14} {:>14} {:>14} {:>14} {:>14} {:>14} {:>14}",
            "", "start", "end", "delta", "fire +", "fire -", "border net", "deposited"
        );
        let mol = |u: u64| u as f64 * MOLE_UNIT_MOL;
        let mut gas_delta = [0.0f64; 8];
        let mut fire_net = [0.0f64; 8];
        let mut border = [0.0f64; 8];
        for i in 0..tables.count.min(8) {
            let w = |l: &AtmosLedger| mol(l.window[i] + l.store[i]);
            let delta = w(&b.ledger) - w(&a.ledger);
            let imp = mol(b.ledger.imported[i]) - mol(a.ledger.imported[i]);
            let exp = mol(b.ledger.exported[i]) - mol(a.ledger.exported[i]);
            let rel = mol(b.fire.released_umol[i]) - mol(a.fire.released_umol[i]);
            let con = mol(b.fire.consumed_umol[i]) - mol(a.fire.consumed_umol[i]);
            let dep = mol(b.ledger.deposited[i]) - mol(a.ledger.deposited[i]);
            gas_delta[i] = delta;
            fire_net[i] = rel - con;
            border[i] = (imp - exp) - (rel - con);
            let _ = writeln!(
                o,
                "{:>6} {:>14.4} {:>14.4} {:>14.4} {:>14.4} {:>14.4} {:>14.4} {:>14.4}",
                tables.names[i],
                w(&a.ledger),
                w(&b.ledger),
                delta,
                rel,
                con,
                border[i],
                dep
            );
        }
        let _ = writeln!(
            o,
            "  (border net = imported - exported - (fire + - fire -): what crossed the window border, filled or emptied cells and condensing water displaced; deposited soot is part of exported)"
        );
        let _ = writeln!(o, "\nElements, mol of atoms:");
        let _ = writeln!(
            o,
            "{:>6} {:>14} {:>14} {:>14} {:>14} {:>16}",
            "", "gas delta", "fire net", "fuel burnt", "fuel - fire", "border net"
        );
        for (k, (e, atoms)) in elements.iter().enumerate() {
            let sum = |v: &[f64; 8]| (0..8).map(|i| v[i] * f64::from(atoms[i])).sum::<f64>();
            let fuel = (b.fire.fuel_atoms_umol.get(k).copied().unwrap_or(0) as f64
                - a.fire.fuel_atoms_umol.get(k).copied().unwrap_or(0) as f64)
                * MOLE_UNIT_MOL;
            let _ = writeln!(
                o,
                "{:>6} {:>14.4} {:>14.4} {:>14.4} {:>14.6} {:>16.4}",
                e,
                sum(&gas_delta),
                sum(&fire_net),
                fuel,
                fuel - sum(&fire_net),
                sum(&border)
            );
        }
        let _ = writeln!(
            o,
            "  (fuel - fire: the atoms the fuel lost against the atoms the fire put into the gas; zero when every element is conserved by the reaction, apart from the mineral matter that stays as ash)"
        );
        let energy_j = |q: &[u64; cw_sim_atmos::QUANTITIES]| {
            (q[GAS_ENERGY] as f64 * ENERGY_UNIT_J) + q[MATTER_ENERGY] as f64
        };
        let _ = writeln!(o, "\nEnergy, J (gas energy + matter enthalpy):");
        let _ = writeln!(
            o,
            "window + store: start {:.4e}, end {:.4e}, delta {:.4e}",
            energy_j(&a.ledger.window) + energy_j(&a.ledger.store),
            energy_j(&b.ledger.window) + energy_j(&b.ledger.store),
            energy_j(&b.ledger.window) + energy_j(&b.ledger.store)
                - energy_j(&a.ledger.window)
                - energy_j(&a.ledger.store)
        );
        let net_import = (energy_j(&b.ledger.imported) - energy_j(&a.ledger.imported))
            - (energy_j(&b.ledger.exported) - energy_j(&a.ledger.exported));
        let _ = writeln!(
            o,
            "imported - exported {:.4e} (identity: equals the delta of window + store); the fire released {:.4e} J as heat; the rest ({:.4e} J) is the enthalpy of its products at their source temperature, phase changes, heat added or removed by scripts and what crossed the border",
            net_import,
            b.fire.heat_j - a.fire.heat_j,
            net_import - (b.fire.heat_j - a.fire.heat_j)
        );
        let _ = writeln!(
            o,
            "latent heat held by vapour: start {:.4e} J, end {:.4e} J",
            a.ledger.latent_bound_mj as f64 * 1.0e-3,
            b.ledger.latent_bound_mj as f64 * 1.0e-3
        );
        let _ = writeln!(
            o,
            "\nFire: {:.3} kg burnt, {} voxels used up, {} ignitions, {} starved, heat {:.3e} J",
            b.fire.fuel_kg - a.fire.fuel_kg,
            b.fire.burnt_voxels - a.fire.burnt_voxels,
            b.fire.ignitions - a.fire.ignitions,
            b.fire.extinguished - a.fire.extinguished,
            b.fire.heat_j - a.fire.heat_j
        );
        let _ = writeln!(o, "\nScene:");
        let _ = writeln!(o, "fuel voxels placed {}", self.scene.fuel_voxels);
        for (k, v) in &b.extra {
            let before = a.extra.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
            let _ = writeln!(
                o,
                "{k}: start {} end {}",
                before.map_or("-".to_owned(), |v| format!("{v:.6}")),
                format_args!("{v:.6}")
            );
        }
        o
    }
}

/// The part of a slice that covers the probe box (cells, with a margin), enlarged by `factor`
/// (nearest neighbour). The slice is `dim.0` cells wide (x for a horizontal or across-z slice, z
/// for an across-x slice) and `dim.1` high (z downward for a horizontal slice, y upward else).
fn crop_slice(
    m: &cw_sim_atmos::Minimap,
    probe: Option<([i32; 3], [i32; 3])>,
    factor: usize,
) -> Option<(u32, u32, Vec<u8>)> {
    let (lo, hi) = probe?;
    let (w, h) = (m.dim.0 as i32, m.dim.1 as i32);
    let local = |c: i32, a: usize| c - m.origin_cell[a];
    let (xa, ya, flip) = match m.axis {
        0 => (0, 2, false),
        1 => (0, 1, true),
        _ => (2, 1, true),
    };
    let margin = 4;
    let x0 = (local(lo[xa], xa) - margin).clamp(0, w - 1);
    let x1 = (local(hi[xa], xa) + margin).clamp(x0 + 1, w);
    let (y_lo, y_hi) = (local(lo[ya], ya), local(hi[ya], ya));
    let (r0, r1) = if flip {
        (h - (y_hi + margin), h - (y_lo - margin))
    } else {
        (y_lo - margin, y_hi + margin)
    };
    let r0 = r0.clamp(0, h - 1);
    let r1 = r1.clamp(r0 + 1, h);
    let (cw, ch) = ((x1 - x0) as usize, (r1 - r0) as usize);
    let mut out = vec![0u8; cw * factor * ch * factor * 4];
    for y in 0..ch * factor {
        for x in 0..cw * factor {
            let src = ((r0 as usize + y / factor) * w as usize + x0 as usize + x / factor) * 4;
            let dst = (y * cw * factor + x) * 4;
            out[dst..dst + 4].copy_from_slice(&m.rgba[src..src + 4]);
        }
    }
    Some(((cw * factor) as u32, (ch * factor) as u32, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn overrides(demo: f32) -> Vec<(String, f32)> {
        vec![(DEMO_KEY.to_owned(), demo)]
    }

    #[test]
    fn every_demo_has_a_sorted_script_that_ends() {
        let dir = std::env::temp_dir().join("cw_m5_demo_test");
        for demo in [1.0, 2.0, 3.0] {
            let d = from_overrides(&overrides(demo), Some(&dir))
                .expect("options")
                .expect("a demo");
            assert!(d.steps.windows(2).all(|w| w[0].0 <= w[1].0));
            assert!(matches!(d.steps.last(), Some((_, Action::End))));
            assert_eq!(d.steps.last().map(|s| s.0), Some(d.end_offset));
            assert!(d.steps.iter().any(|(_, a)| matches!(a, Action::Ignite(..))));
        }
        assert!(from_overrides(&[], Some(&dir)).expect("options").is_none());
        assert!(from_overrides(&overrides(9.0), Some(&dir)).is_err());
    }

    #[test]
    fn the_cave_script_seals_behind_the_pile_and_inside_the_tunnel() {
        let dir = std::env::temp_dir().join("cw_m5_demo_test");
        let d = from_overrides(&overrides(1.0), Some(&dir))
            .expect("options")
            .expect("a demo");
        let dig = d.steps.iter().find_map(|(_, a)| match a {
            Action::Dig(lo, hi) => Some((*lo, *hi)),
            _ => None,
        });
        let (lo, hi) = dig.expect("dig");
        let mut plug = None;
        let mut crib = None;
        for (_, a) in &d.steps {
            match a {
                Action::Fill(l, h, "granite") => plug = Some((*l, *h)),
                Action::Crib(l, h, "oak_wood") => crib = Some((*l, *h)),
                _ => {}
            }
        }
        let (pl, ph) = plug.expect("plug");
        let (cl, ch) = crib.expect("crib");
        // The plug spans the tunnel's cross-section and lies inside it; the fuel fits the
        // tunnel and lies behind the plug (towards +z for the default direction).
        assert!(pl.x == lo.x && ph.x == hi.x && pl.y == lo.y && ph.y == hi.y);
        assert!(pl.z >= lo.z && ph.z <= hi.z);
        assert!(cl.cmpge(lo).all() && ch.cmple(hi).all());
        assert!(cl.z >= ph.z);
    }

    #[test]
    fn a_slice_is_cropped_around_the_probe_box() {
        let (w, h) = (20u32, 10u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        // Mark the pixel of local cell (5, 4) counted from the bottom (the slice is flipped).
        let (px, py) = (5usize, (h - 1 - 4) as usize);
        rgba[(py * w as usize + px) * 4] = 200;
        let m = cw_sim_atmos::Minimap {
            dim: (w, h),
            rgba,
            tick: 0,
            origin_cell: [0, 0, 0],
            level: 0,
            axis: 1,
        };
        let (cw, ch, out) = crop_slice(&m, Some(([5, 4, 0], [6, 5, 1])), 2).expect("crop");
        // The box is one cell; with the margin of four cells on every side the crop is 9 x 9
        // cells, enlarged by 2.
        assert_eq!((cw, ch), (18, 18));
        assert!(out.chunks(4).any(|p| p[0] == 200));
    }

    #[test]
    fn cells_follow_the_voxel_coordinates() {
        assert_eq!(cell_of(IVec3::new(0, 7, 8)), [0, 0, 1]);
        assert_eq!(cell_of(IVec3::new(-1, -8, -9)), [-1, -1, -2]);
    }
}
