//! Claudeworld application entry point: window, main loop, fly camera, editing and debug overlay.

mod app;
mod audio;
mod bench;
mod body_proxies;
mod camera;
mod camera_smoother;
mod cloud_weather;
mod crosshair;
mod day_sun;
mod dyn_demo;
mod editing;
mod far_trees;
mod fell_demo;
mod gpu_bench;
mod hearth_demo;
mod hud_demo;
mod industry_demo;
mod lab;
mod lab_reload;
mod m5_demo;
mod m6_demo;
mod machine_bodies;
mod machine_build;
mod machine_links;
mod machine_ops;
mod machine_visuals;
mod micro_sculpt;
mod micro_wiring;
mod micro_world;
mod nature;
mod needs_world;
mod night_lights;
mod png;
mod power;
mod render_backend;
mod root_water;
mod sim_animals;
mod sim_atmos;
mod sim_climate;
mod sim_erosion;
mod sim_fluid3d;
mod sim_granular;
mod sim_host;
mod sim_hydro;
mod sim_industry;
mod sim_plants;
mod sim_structural;
mod smooth_trees;
mod stats;
mod survival;
mod understory;
mod vegetation;
mod weather;
mod wet_soil;
mod workbench;
mod world;
mod world_files;

use anyhow::{Context, Result, anyhow, bail};
use app::{Options, StartCamera};
use cw_render::ViewMode;
use cw_render_smooth::{MesherKind, TreeDetailTier};
use render_backend::RendererKind;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

// egui_wgpu warns that it prefers a non-sRGB surface format; the spec asks for sRGB.
const DEFAULT_LOG_FILTER: &str = "info,wgpu_core=warn,wgpu_hal=warn,naga=warn,egui_wgpu=error";

const USAGE: &str = "\
claudeworld [options]
  --world DIR                persistent world: open DIR if it exists, else create it (default saves/default)
  --seed N                   seed of a new world (ignored if the world exists)
  --survival                 start as a player with a body (gravity, collision, swimming) instead of
                             the free camera; V toggles survival and fly mode (the debug brush works
                             in fly mode only). W A S D walk, Shift sprint (swim down in water),
                             Space jump / swim up, F1 lists all controls. The player is saved in <world>/player.ron
  --player-script FILE       drive the player from a script instead of the keys (survival; format of
                             cw_headless --player-script, ticks counted from the first tick the world is
                             loaded around the body; the view yaw follows the script)
  --test-scene               run the 256 m M1 test scene instead of a world
  --lab                      the flora and fauna lab: a 48 x 32 x 48 m diorama (meadow, stream, rock
                             outcrop, trees) that boots in well under 2 s, nothing is saved. Keys 1-4
                             camera presets, R reloads RON materials and WGSL shaders, F12 saves a
                             screenshot to target/lab/; the Lab panel has time speed, sun and look_mode
  --lab-preset N             lab camera preset to start in (1 close-up, 2 stream, 3 overview, 4 low sun)
  --mute                     no sound: the audio device stays closed (as with CW_MUTE set, and in scripted
                             runs: screenshots, benchmarks, demos, player scripts)
  --smoke-test               render 120 frames and exit 0
  --bench-render             test scene: scripted lap, 600 frames. World: 2 km flight at 50 m/s,
                             40 m above the terrain, then 60 frames hovering; prints timings, exit 0
  --camera x,y,z,yaw,pitch   start camera (metres, degrees; yaw 0 looks along +z)
  --view MODE                lit | albedo | normals | ao | steps
  --renderer voxel|smooth    voxel (default): the GPU ray marcher; smooth: triangle meshes of the terrain
                             with shadow cascades (no water, smoke, dynamic boxes or lights yet)
  --tree-tier TIER           smooth renderer botanical trees: game (default, ~2-5k tris) | hero (~25-50k tris)
  --mesher KIND              smooth renderer vertex placement: surface_nets (default) | dual_contouring
                             (switchable live in the Debug panel)
  --render-scale S           internal resolution scale, 0.25 to 1.0 (default 0.5; smooth renderer 0.70)
  --sun az,el                sun azimuth and elevation in degrees (pins the sun; without it the sun of a
                             world follows the climate's clock, a day of 40 minutes; climate_hour=H sets the
                             hour a new world starts at)
  --set key=value            render setting override (lod, lod_fade, lod_mid, lod_mid_fade, shadow_lod, taa, taa_history,
                             shadow_half, checker, ao, ambient, exposure, sun_intensity, fog, water); repeatable.
                             sun_elevation=D / sun_azimuth=D set the sun in degrees (also over a lab preset);
                             night lights (smooth renderer): lantern=1 lights the player lantern (L toggles it),
                             night_demo_lights=1 places warm camp lanterns by the lab stream and clearing
                             dyn_demo=1 spawns 400 scripted tumbling boxes (dyn_demo=N: N boxes) to test
                             the dynamic object pass; collapse_demo=N digs a scripted gallery under a
                             cliff (default world, seed 1) so it collapses; with --screenshot the shot
                             is taken N frames after the world is ready (digs happen at frame 60);
                             granular_demo=1|2|3 runs a scripted scene near the
                             camera (sand pour | undermined loam embankment slides | sand wall slumps)
                             hydro: storm_at=F starts a storm F frames after start (storm_mm_h=80,
                             storm_s=600), rain_mm_h=R constant rain, hydro_map=M minimap mode,
                             hydro_off=1, hydro_cells=N window size, sim_speed=X simulation speed,
                             sim_gpu_defer=0 submits the GPU simulation ticks at once instead of spreading them over
                             the next frames; sim_gpu_budget_ms=B estimated GPU ms of them per frame (default 1.5;
                             grows to a third of the backlog); sim_gpu_max_age_ms=A submits ticks waiting that long
                             (default 20 with the simulation thread, none in scripted runs)
                             fps_cap=N limits the frame rate to N (0 = off: the display paces the frames),
                             sim_thread=0|1 runs the simulation inline or on its own thread (default: its own thread in
                             interactive play)
                             machines: N picks one to build (again: the next; click places, right click closes),
                             Shift+N takes the aimed one apart; within 4 m E collects or loads and lights it,
                             O works its vent, J at two machines links or parts them; saved in
                             <world>/machines.ron; industry_off=1; industry_world_demo=1 builds a bloomery, a
                             boiler and a turbine that lights a micro-lamp ahead of the camera
                             shot_ui=1 keeps the HUD in a --screenshot; hud_demo=1 puts a worn sculpted axe and
                             some materials into the player's hands; hearth_demo=1 builds a hut with a burning
                             furnace around the camera and puts raw food into the pack (2: a hut of wood)
                             body: at a fire within 4 m C roasts food; weather_rain=0..1 also wets the player
                             saved in the world directory now and then and on exit: plants_state.ron,
                             animals_state.ron, player.ron; audio_settings.ron when the sound settings change
                             voxel water: fluid_off=1, cave_at=F digs a tunnel F frames after the world is
                             ready (cave_x,cave_y,cave_z mouth floor in metres, cave_dir 0..3 = +x -x +z -z,
                             cave_len_m, cave_wait frames a screenshot waits after the dig)
  --stream key=value         streaming override (radius, near_radius, surface_below, near_below, above,
                             box, hysteresis, in_flight, workers, insert_budget_ms); repeatable
  --screenshot-after-frames N  frames to render before --screenshot saves (default 30; with
                             --bench-render this is a frame of the scripted flight)
  --debug-dig                dig a 2.5 m sphere at the crosshair on the first frame
  --hydro-png PATH           with --screenshot: also save the hydro minimap (x3) as PNG; use with
                             --set hydro_map=0|1|2|3 (depth | speed | moisture | ground)
  --atmos-png PATH           with --screenshot: also save the atmosphere slice (x3) as PNG; use with
                             --set ignite_at=x,y,z lights the fuel within 0.4 m of that world position (metres)
                             about 15 s after the start (fire needs a combustible material such as oak_wood);
                             in the app, F lights the fuel at the crosshair; --set fuel_pile_abs=x,y,z puts the pile at an absolute height (in a cave); --set fuel_pile=x,y,z (x, z world metres, y
                             metres above the ground) places a 2.8 m cube of oak in a checkerboard (10 976 voxels, every
                             one with six free faces: a stress test of the fire) a little after the start
                             --set atmos_map=1|2|3|4 (O2 | gas temperature | pressure | matter temperature)
  --demo-out DIR             output directory of the M5 demos (default target/demo/m5/<demo>)
                             --set m5_demo=1|2|3 runs a scripted M5 demo end to end (1 sealed cave, 2 burning grove,
                             3 melt) and writes screenshots, a CSV time series and the books to the directory;
                             see crates/cw_app/src/m5_demo.rs for its options (demo_end_s, demo_sample_ticks,
                             demo_snapshot, demo_shots, demo_perf_from_s, demo_perf_to_s, burn_rate_scale, cave_*)
  --bench-gpu-headless       settle the view (--camera, --sun, --set), render 20 warm-up + 120 measured frames
                             offscreen (no present, no vsync) and log gpu_bench p50/p95 ms of total, primary,
                             shadow, lighting, taa, atmos (atmosphere LUTs + auto exposure), ao and gap
                             (idle time between passes, where foreign queue work lands); exits 0.
                             --set gpu_bench_dump=1 also logs one gpu_bench_sample line per frame
  --screenshot PATH          after 30 frames save the rendered image (no UI) as PNG and exit
  --help                     this text";

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_LOG_FILTER));
    let registry = tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer());
    #[cfg(feature = "tracy")]
    let registry = registry.with(tracing_tracy::TracyLayer::default());
    registry.init();
}

fn parse_floats<const N: usize>(flag: &str, text: &str) -> Result<[f64; N]> {
    let values: Vec<f64> = text
        .split(',')
        .map(|s| s.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .with_context(|| format!("{flag}: cannot parse `{text}` as numbers"))?;
    values.try_into().map_err(|v: Vec<f64>| {
        anyhow!(
            "{flag}: expected {N} comma-separated values, got {}",
            v.len()
        )
    })
}

fn parse_args(args: impl Iterator<Item = String>) -> Result<Options> {
    let mut opts = Options::default();
    let mut args = args.peekable();
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or_else(|| anyhow!("{flag} needs a value"));
        match arg.as_str() {
            "--smoke-test" => opts.smoke_test = true,
            "--bench-render" => opts.bench_render = true,
            "--bench-gpu-headless" => opts.bench_gpu_headless = true,
            "--debug-dig" => opts.debug_dig = true,
            "--test-scene" => opts.test_scene = true,
            "--lab" => opts.lab = true,
            "--lab-preset" => {
                let [n] = parse_floats::<1>("--lab-preset", &value("--lab-preset")?)?;
                if !(1.0..=4.0).contains(&n) {
                    bail!("--lab-preset: expected 1 to 4, got {n}");
                }
                opts.lab_preset = Some(n as u8);
                opts.lab = true;
            }
            "--mute" => opts.mute = true,
            "--survival" => opts.survival = true,
            "--player-script" => opts.player_script = Some(value("--player-script")?.into()),
            "--world" => opts.world_dir = Some(value("--world")?.into()),
            "--seed" => {
                let [seed] = parse_floats::<1>("--seed", &value("--seed")?)?;
                opts.seed = Some(seed as u64);
            }
            "--screenshot" => opts.screenshot = Some(value("--screenshot")?.into()),
            "--atmos-png" => opts.atmos_png = Some(value("--atmos-png")?.into()),
            "--hydro-png" => opts.hydro_png = Some(value("--hydro-png")?.into()),
            "--demo-out" => opts.demo_out = Some(value("--demo-out")?.into()),
            "--camera" => {
                let [x, y, z, yaw, pitch] = parse_floats::<5>("--camera", &value("--camera")?)?;
                opts.camera = Some(StartCamera {
                    position_m: [x, y, z],
                    yaw_deg: yaw as f32,
                    pitch_deg: pitch as f32,
                });
            }
            "--view" => {
                let name = value("--view")?;
                opts.view = Some(
                    ViewMode::parse(&name)
                        .ok_or_else(|| anyhow!("--view: unknown mode `{name}`"))?,
                );
            }
            "--renderer" => {
                let name = value("--renderer")?;
                opts.renderer = RendererKind::parse(&name)
                    .ok_or_else(|| anyhow!("--renderer: expected voxel or smooth, got `{name}`"))?;
            }
            "--mesher" => {
                let name = value("--mesher")?;
                opts.mesher = MesherKind::parse(&name).ok_or_else(|| {
                    anyhow!("--mesher: expected surface_nets or dual_contouring, got `{name}`")
                })?;
            }
            "--tree-tier" => {
                let name = value("--tree-tier")?;
                opts.tree_tier = TreeDetailTier::parse(&name)
                    .ok_or_else(|| anyhow!("--tree-tier: expected game or hero, got `{name}`"))?;
            }
            "--render-scale" => {
                let [scale] = parse_floats::<1>("--render-scale", &value("--render-scale")?)?;
                opts.render_scale = Some((scale as f32).clamp(0.25, 1.0));
            }
            "--set" => {
                let text = value("--set")?;
                let (key, num) = text
                    .split_once('=')
                    .ok_or_else(|| anyhow!("--set: expected key=value, got `{text}`"))?;
                if key == crate::sim_atmos::FUEL_ABS_KEY {
                    // `fuel_pile_abs=x,y,z`: metres, y an absolute height.
                    let [x, y, z] = parse_floats::<3>("--set fuel_pile_abs", num)?;
                    opts.overrides.push((key.to_owned(), x as f32));
                    opts.overrides
                        .push((crate::sim_atmos::FUEL_ABS_Y_KEY.to_owned(), y as f32));
                    opts.overrides
                        .push((crate::sim_atmos::FUEL_ABS_Z_KEY.to_owned(), z as f32));
                } else if key == crate::sim_atmos::FUEL_KEY {
                    // `fuel_pile=x,y,z`: metres, y above the ground.
                    let [x, y, z] = parse_floats::<3>("--set fuel_pile", num)?;
                    opts.overrides.push((key.to_owned(), x as f32));
                    opts.overrides
                        .push((crate::sim_atmos::FUEL_Y_KEY.to_owned(), y as f32));
                    opts.overrides
                        .push((crate::sim_atmos::FUEL_Z_KEY.to_owned(), z as f32));
                } else if key == crate::sim_atmos::IGNITE_KEY {
                    // `ignite_at=x,y,z`: three values (world metres) in three keys.
                    let [x, y, z] = parse_floats::<3>("--set ignite_at", num)?;
                    opts.overrides.push((key.to_owned(), x as f32));
                    opts.overrides
                        .push((crate::sim_atmos::IGNITE_Y_KEY.to_owned(), y as f32));
                    opts.overrides
                        .push((crate::sim_atmos::IGNITE_Z_KEY.to_owned(), z as f32));
                } else {
                    let [num] = parse_floats::<1>("--set", num)?;
                    opts.overrides.push((key.to_owned(), num as f32));
                }
            }
            "--stream" => {
                let text = value("--stream")?;
                let (key, num) = text
                    .split_once('=')
                    .ok_or_else(|| anyhow!("--stream: expected key=value, got `{text}`"))?;
                let [num] = parse_floats::<1>("--stream", num)?;
                opts.stream_overrides.push((key.to_owned(), num as f32));
            }
            "--screenshot-after-frames" => {
                let [n] = parse_floats::<1>(
                    "--screenshot-after-frames",
                    &value("--screenshot-after-frames")?,
                )?;
                opts.screenshot_after_frames = Some(n.max(1.0) as u32);
            }
            "--sun" => {
                let [az, el] = parse_floats::<2>("--sun", &value("--sun")?)?;
                opts.sun = Some((az as f32, el as f32));
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => bail!("unknown argument `{other}`\n{USAGE}"),
        }
    }
    Ok(opts)
}

fn main() -> Result<()> {
    init_tracing();
    let opts = parse_args(std::env::args().skip(1))?;
    let _full_speed = power::keep_full_speed();
    app::run(opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options> {
        parse_args(args.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn parses_camera_and_flags() {
        let o = parse(&[
            "--camera",
            "1,2.5,-3,90,-20",
            "--view",
            "steps",
            "--debug-dig",
            "--render-scale",
            "2",
        ])
        .expect("valid");
        let cam = o.camera.expect("camera");
        assert_eq!(cam.position_m, [1.0, 2.5, -3.0]);
        assert_eq!(cam.yaw_deg, 90.0);
        assert_eq!(cam.pitch_deg, -20.0);
        assert_eq!(o.view, Some(ViewMode::Steps));
        assert!(o.debug_dig);
        assert_eq!(o.render_scale, Some(1.0));
    }

    #[test]
    fn parses_mute() {
        assert!(!parse(&[]).expect("valid").mute);
        assert!(parse(&["--mute", "--survival"]).expect("valid").mute);
    }

    #[test]
    fn parses_lab_flags() {
        let o = parse(&["--lab", "--lab-preset", "3"]).expect("valid");
        assert!(o.lab);
        assert_eq!(o.lab_preset, Some(3));
        assert!(parse(&["--lab-preset", "5"]).is_err());
    }

    #[test]
    fn parses_renderer_and_mesher() {
        let o = parse(&[]).expect("valid");
        assert_eq!(o.renderer, RendererKind::Voxel);
        assert_eq!(o.mesher, MesherKind::SurfaceNets);
        let o = parse(&["--renderer", "smooth", "--mesher", "dual_contouring"]).expect("valid");
        assert_eq!(o.renderer, RendererKind::Smooth);
        assert_eq!(o.mesher, MesherKind::DualContouring);
        assert!(parse(&["--renderer", "nope"]).is_err());
        assert!(parse(&["--mesher", "nope"]).is_err());
        assert_eq!(parse(&[]).expect("valid").tree_tier, TreeDetailTier::Game);
        let o = parse(&["--tree-tier", "hero"]).expect("valid");
        assert_eq!(o.tree_tier, TreeDetailTier::Hero);
        assert!(parse(&["--tree-tier", "nope"]).is_err());
    }

    #[test]
    fn rejects_bad_input() {
        assert!(parse(&["--camera", "1,2,3"]).is_err());
        assert!(parse(&["--view", "nope"]).is_err());
        assert!(parse(&["--bogus"]).is_err());
        assert!(parse(&["--sun"]).is_err());
    }
}
