# cw_app

The `claudeworld` binary: winit window, fixed-timestep main loop, fly camera, voxel editing and the egui debug overlay.

**Behaviour**
- Startup: loads `cw_data` materials, generates the M1 test scene (`cw_worldgen`, 256 m x 256 m), uploads it through `cw_render` and logs the timings.
- Controls: click grabs the mouse (Tab releases, Escape quits). WASD move, Space/Shift up/down, Ctrl x4 boost, mouse wheel changes speed (1 to 200 m/s, log scale). Left click digs a sphere, right click places the selected material on the empty side of the hit face (nothing when starting inside solid); holding repeats. `[` `]` change the brush radius (0.1 to 3 m), `1`-`9` select from the first nine non-gas materials.
- Debug overlay: FPS, CPU frame ms, GPU pass times (timestamp queries, "n/a" without), camera, looked-at voxel and material, brush and palette, render scale 0.25 to 1.0, view mode (lit, albedo, normals, ao, step count), sun angle, fov, `WorldStats`, GPU memory and brick slots, last upload sync. A crosshair marks the screen centre.
- Simulation runs at `TICK_RATE_HZ` via a fixed-timestep accumulator (max 5 ticks per frame). The simulation is hosted by `sim_host.rs` (see below), on its own `sim` thread in interactive play (ADR 0004) and inline in scripted runs. Camera and editing use the render frame dt.
- Vsync on except for `--bench-render`.

**Command line** (`--help` lists everything)
- `--smoke-test`: renders 120 frames (scene included), exits 0.
- `--bench-render`: no vsync, scripted camera lap, 60 warm-up and 600 measured frames; prints avg/p95 frame interval, CPU frame, GPU total/primary/lighting times, startup and GPU memory; exits 0.
- `--camera x,y,z,yaw,pitch`, `--view`, `--sun az,el`, `--render-scale`, `--debug-dig` (digs a 2.5 m sphere at the crosshair on the first frame).
- `--screenshot PATH.png`: after 30 frames reads back the lit image (no UI) at the internal resolution, writes a PNG and exits. Combine with `--render-scale 1.0` for full resolution.
- Logging: `tracing` with `RUST_LOG` (default `info,wgpu_core=warn,wgpu_hal=warn,naga=warn,egui_wgpu=error`). Cargo feature `tracy` (off by default) adds the Tracy layer.

**Depends on:** `cw_core`, `cw_data`, `cw_gpu`, `cw_render`, `cw_voxel`, `cw_worldgen`, `winit`, `egui`, `egui-wgpu`, `egui-winit`, `anyhow`, `tracing`.

## M2 task D: persistent streamed world

- Default mode is a persistent world: `--world DIR` (default `saves/default`) opens the save or creates it (`--seed N` for new worlds only); the world config lives in `meta.ron`, the plan is cached at `DIR/plan.bin` (regenerated when missing or the config hash differs). `--test-scene` runs the M1 scene.
- Spawn: above the highest land within 200 m of the world centre, 20 m up. `cw_stream` loads/unloads chunks around the camera, `cw_render` scrolls its window with the camera, edits go through `VoxelWorld` and are saved on unload, autosave and exit. Picking treats unloaded chunks as solid.
- Debug UI: streaming stats, save status, plan info (biome, rock, height, water, climate) under the camera. Camera speed up to 300 m/s.
- `--bench-render` with a world: preloads the surroundings, then a scripted 2 km flight at 50 m/s, 40 m above the terrain (fixed 1/60 s steps), then 60 hover frames; prints GPU/CPU avg/p95, max frame hitch, chunk throughput, peak RSS and GPU memory. `--screenshot-after-frames N` is then a flight frame. In a world, `--screenshot` waits until streaming and upload have settled; `--debug-dig` waits for the terrain under the crosshair.
- Smoke, bench and screenshot runs render offscreen when the surface is occluded, so they work with the display asleep.

## M2.5 task P

- `--bench-render` prints per-phase CPU timings (stream update, upload/sync, egui, present wait, encode, submit) and streamer phase times. `--stream key=value` overrides the streaming config (radius, near_radius, surface_below, near_below, above, box, hysteresis, in_flight, workers, insert_budget_ms). The brick pool and block capacities are sized from the stream config.

## M3 task A: simulation host and dynamic box demo

- `sim_host.rs` owns the `cw_sim::Sim` (seeded with the world seed), the `VoxelWorld` (reach it with `lease()`, or `try_lease()` in the frame: `None` while a tick is in flight, and the frame then skips streaming, upload and edits) and the real-time controls: the fixed-timestep accumulator, **pause / step / 1x 4x 16x** (fast-forward runs more ticks per frame, bounded by 5 ticks per speed unit and a 40 ms wall budget per frame) and the "Sim" section of the debug window (tick time, framework overhead, active chunks, events, per-subsystem times). Subsystems are registered in `register_subsystems` there. Player edits (and `--debug-dig`) emit `SimEvent::VoxelsRemoved` / `VoxelsAdded` for the subsystems.
- `--set dyn_demo=1` (or `dyn_demo=N` for N boxes) spawns 400 scripted tumbling boxes (`dyn_demo.rs`, analytic paths and velocities, no physics) 12 m ahead of the camera. Scripted runs (smoke, bench, screenshot) advance the demo in fixed 1/60 s steps. The simulation subsystems append their own `DynamicBox`es to the same per-frame list (`Game::dyn_boxes`).

## M3 task C

- `sim_structural.rs`: registers `cw_sim_structural`, converts debris boxes to `DynamicBox`es (interpolated by `SimHost::alpha`), debug overlay section and the scripted `--set collapse_demo=N` (digs a gallery and slots under the slope ahead of the camera 60 frames after the world is ready; `--screenshot` is taken N frames after readiness). Scripted runs now step the simulation in fixed 1/60 s frames. `--set collapse_dig=M` cuts a slot across the largest debris body at frame M (via `StructuralView::bodies` and `SimEvent::DigBody`). Left click on moving debris (nearest hit wins over terrain) queues a `DigBody` event; right click on debris does nothing.

## M4 task A: hydro

- `sim_hydro.rs` registers `cw_sim_hydro` (persistent worlds only), derives the river inflow from the plan (`PlanInflow`: channel cells flowing into the window, discharge, catchment area), shows the "Hydro" debug section (stats, minimap, storm button), saves the stored water to `hydro_store.ron` on exit after flushing the window into the voxels. `weather.ron` in the save directory overrides the `WeatherConfig`.
- The window is the loaded radius minus 8 m (920 cells for the default 192 m). `--hydro-png PATH` (with `--screenshot`) writes the minimap; `--set` keys `storm_at=F`, `storm_mm_h`, `storm_s`, `rain_mm_h`, `hydro_map=0..3`, `hydro_off=1`, `hydro_cells`, `sim_speed`.

## Background speed
`power::keep_full_speed` opts out of macOS App Nap for the life of the process. Without it the simulation drops to the efficiency cores shortly after the window leaves the front, and scans take over 10× longer. Idle system sleep stays allowed.

## M5 task A: atmosphere

- `sim_atmos.rs`: registers `cw_sim_atmos::Atmos` after the other subsystems, window centred on the camera, `--set atmos=0` turns it off, `--set atmos_map=1|2|3` (O2 | temperature | pressure slice), `--set atmos_xz=N` / `atmos_y=N` window size in cells, `--atmos-png PATH` with `--screenshot`. Debug panel: statistics, ledger state, slice with height slider. The air held outside the window is saved as `atmos_state.bin` next to the world (autosave checkpoints and on exit).

## M5 task D: air views and smoke

- `sim_atmos.rs`: the panel has slices of O2, CO2, H2O, soot, gas temperature, pressure minus the hydrostatic ambient pressure and matter temperature, in a horizontal or a vertical plane (across z or across x, offset from the camera), and a **3D overlay** (O2 deficit, CO2, H2O, temperature excess) drawn in the world view. `--set atmos_map=1..7` (1 O2, 2 T, 3 P, 4 T matter, 5 CO2, 6 H2O, 7 soot), `atmos_axis=0|1|2`, `atmos_overlay=1..4`, `atmos_slice=offset_m`.
- The smoke is drawn from the atmosphere's GPU buffers: `AtmosTool::smoke_grid()` hands them to `Renderer::set_smoke_grid` every frame, and hands over nothing (so the renderer spends nothing) while the aerosol in the window has less than 1 m2 of extinction cross-section. `--set smoke=0` switches the smoke off, `smoke_phases=N` sets the frames of a full sweep. The debug panel and the screenshot log show the GPU time of the smoke passes.
- `--set fuel_pile_abs=x,y,z` places the debug fuel pile at an absolute world height (for a tunnel or cave; `fuel_pile` is relative to the terrain top). The sun elevation slider now goes to -60 degrees (it clamped `--sun` below the horizon to 1 degree).

## M5 task E: demos

- `--set m5_demo=1|2|3` (`m5_demo.rs`): the scripted demos of M5 (sealed cave, burning grove, melt) from one command line, each writing screenshots, a CSV time series, atmosphere slices and its books (moles per species and element, energy, water) to `--demo-out`. `scripts/demo_m5.sh cave|grove|melt` runs one on a fresh copy of `target/demo/world_base`; `scripts/plot_demo.py` plots the CSV; `scripts/budget_m5.sh` and `scripts/budget_summary.py` measure the budgets as interleaved pairs against `--set atmos=0`. Options and what they do are in the module documentation and in `docs/milestones/M5.md` (Task E outcome). `--set burn_rate_scale=N` multiplies the reaction rates (a logged demo option, the data files are unchanged).

## M6 task A: the player (`survival.rs`)

- `--survival` starts as a player with a body (`cw_game::Player`, controller in `cw_physics::character`, data in `assets/data/player.ron`); without it the world opens in fly mode as before (or in the mode saved in `<world>/player.ron`). **V** toggles survival and fly mode. In survival: W A S D walk (1.4 m/s), Ctrl sprints (3 m/s), Space jumps (0.5 m) or swims up, Shift swims down, the mouse looks. The debug brush (left and right click, pour, ignite, `P`, `F`) works only in fly mode; survival digging and placing are task B (below).
- The player ticks in the `SimHost` `after_tick` hook (`SharedPlayer::after_tick`, on the sim thread when there is one), after the subsystems of every tick, with the input sampled in the frame. The camera sits at the eye at `SimHost::display_tick` (a playout clock one tick behind the newest finished state), interpolated in the eye history of the last 4 ticks; the sim thread may run one tick ahead (`SimHost::set_lookahead`) so the newest state is ready early. In fly mode the body follows the camera.
- While the chunks around the body are not loaded the body is frozen ("WAITING FOR THE WORLD TO LOAD" in the debug window). The water port is the voxel liquid only (`cw_physics::VoxelWater`); the hydro window's water does not float the player yet (task C).
- The player file `<world>/player.ron` (pose, velocity, mode, view; versioned) is written on exit, on a mode switch and every 600 frames. A world without it starts a new player at `world::find_spawn_ground` (deterministic from the plan). `--camera` overrides the saved position.
- Depends additionally on `cw_game`, `cw_physics`.

## Frame pacing (M6 task P)

- `perf window` (every 10 s) and `perf span` log frame p50 / p95 / p99 / max, jitter (median absolute difference of consecutive frame times), frames over 33 ms, and per-tick p50 / p95 / max of the whole tick and of every subsystem. Ticks over 25 ms are logged one by one (`slow tick`, with `slow tick detail` from the host, `hydro slow tick` and `atmos slow tick` with their sections). `offscreen_frames` counts frames drawn without a drawable (hidden or occluded window: nothing paced them, use `--set fps_cap=60` to compare runs).
- `--player-script FILE` drives the survival player from a script (`cw_game::PlayerScript`, ticks counted from the first tick the world is loaded around the body), for a reproducible real-time walk: `--survival --player-script tools/cw_headless/scripts/player_walk.txt --set perf_from_tick=100 --set perf_to_tick=1300`.
- `--set fps_cap=N` (0 = off; default 60 in interactive play, off in scripted runs: the app sleeps before a frame instead of blocking in the surface acquire, which stalls the simulation thread's GPU calls), `--set sim_thread=0|1` (default: 1 in interactive play, 0 in scripted runs). The present mode is `AutoVsync`, which is `Fifo` on Metal (it offers Fifo and Immediate only); the surface log line lists the modes and the frame latency (2).

## M6 task B: inventory and tools (`survival.rs`)

- In survival mode the **left button digs** (hold: progress builds on the voxel under the crosshair, shown under it) and the **right button places** the selected material. **Q** takes the next tool in hand (hand, then the inventory's tools), **1-9** select the n-th material of the inventory for placing (in fly mode they still select the debug brush). The inventory panel (bottom left) lists the materials in kg, the tools, what is in hand (hardness, rate, footprint) and the walking-speed factor of the carried mass. Digging and placing run in the simulation tick, in the `after_tick` hook (`PlayerTool::tick`, which now gets `&mut VoxelWorld` and returns the `SimEvent`s that `SimHost` emits for the next tick), so the same inputs give the same world. The aim is from the eye of the tick's state along the view of the last frame.
- A tool has to come from somewhere until crafting exists (task D): in fly mode the debug window has "Give a tool" buttons, which make a tool from nothing (the one place where mass is created).
- The inventory is saved in the player file (version 2); a world with a version 1 file starts with an empty inventory.
- Wet soil: a voxel holds no water of its own (the moisture is the hydro's store per column), so the inventory takes the dry mass and the removed soil's water surfaces in the hydro (`wet_soil.rs` test: hydro ledger exact, total water changed only by drainage).

- **Needs (task C):** the player breathes, loses heat, drinks and dies. `PlayerTool::tick` runs `Player::live` between the controller and the hands; the atmosphere gets `Atmos::set_air_port` and the player the same port; with a hydro the player gets its coupling lane and soil-moisture surface (floating, drinking, urine). **E** drinks from the water under the crosshair (a liquid voxel or the hydro surface within `drink_reach_m`). The HUD (top left) has bars for health, air (O2 store), body temperature and water, the air at the head (O2 kPa, temperature), what is hurting and the drink status. The energy bar is task D's. The life is saved in the player file (version 3). `needs_world.rs` has the GPU tests (sealed chamber, death in thin air, drinking from the hydro) and two ignored measurements.

## M6 task D: food and crafting (`survival.rs`)

- **X** eats a bite (100 g) of the first food of the inventory, **B** cancels the crafting job; the inventory panel has an *Eat* button next to every food and the **crafting panel** (bottom right) lists the recipes the inventory can make now with their game-time duration and inputs, a *Craft* button (Tab frees the mouse), and for the job in progress its progress and a *Cancel* button (the inputs come back). Eating and crafting are `PlayerAction`s queued by the interface and carried out at the next tick (`Player::act`, after `live`). The needs panel has the **energy bar**, the gut, and the hunger damage.
- The **fire starter**: with it in hand (Q) the left button lights the voxel under the crosshair through `AtmosHandle::ignite_at` (`PlayerEvent::Ignite`, wired in `app.rs` next to the air port), once a second while held. Without an atmosphere it does nothing.
- The player now also loads `reactions.ron` (for the respiration rule) and `recipes.ron`.
- Not run in the window (display asleep, no window benchmarks): the panels and keys were compiled and reasoned about, not looked at.

**M6 task E (`m6_demo.rs`, `scripts/demo_m6.sh`).** `--set m6_demo=1|2|3` (survival loop, sealed shelter, fire and cold) wraps a `--player-script` run: the script is held until the world is ready, then the harness places the woodpile (`wood_x`, `wood_z`, `wood_n`: the one demo-only world edit, the generator has no trees), writes `<demo>.csv` (needs, air at the head, inventory per material, atmosphere ledger flag, fire totals) every `demo_sample_ticks` script ticks, takes the `shot` screenshots and notes the `mark`s of the script (`<demo>_marks.txt`), counts the voxels per material in the loaded chunks around the start (`demo_box_m`) at the start and at the end, and writes `<demo>_books.txt` (world plus inventory per material, atmosphere ledger and species, the player's O2/CO2/food/water books, hydro ledger, fire). The run ends at the script's `end`, at `demo_end_s`, or 400 ticks after the first death. `--set ambient_sea_level_c=C` sets the sea-level air temperature of the atmosphere (demo option; since M7a task A it is a climate override: a constant climate at that temperature).

**M7a task A (`sim_climate.rs`).** The climate (`cw_sim_climate`) is created for persistent worlds before the hydro and the atmosphere, with the plan as its climatology (`PlanClimatology`; latitude from `climate.ron`, 58 N at the north edge to 32 N at the south edge), and its `ClimatePort` is given to both. Options: `--set climate_off=1` (the hydro then uses its own storm schedule and the atmosphere a constant ambient), `climate_day=D` and `climate_hour=H` (where a *new* world starts in the year, days from the March equinox; a saved world keeps its clock), `climate_map=1..4` (temperature, humidity, rain, snow map from the start). The debug window has a Climate section: season, day and hour, the temperature, humidity, cloud, rain, snow, sunlight and evaporation demand at the player, the water stores and ledger, and a map of the blocks (186 px). The state is saved in `climate_state.bin` next to the autosave and at exit; a world without the file starts a fresh climate. `--set rain_mm_h` still overrides the hydro's rain, `storm_at` / `storm_mm_h` / `storm_s` and the "Storm now" button go through the climate.

**Climate diagnostic switches (M7a review).** With the climate on, `--set climate_<name>=0` turns one coupling off while the climate stays attached, `climate_idle=1` makes the climate subsystem do nothing, to find what a coupling costs: `climate_hydro` (the hydro not coupled at all), `climate_field` (uniform rates instead of the field), `climate_flows` (no per-block flows back), `climate_align` (8-cell window alignment), `climate_window` (the window not posted), `climate_atmos` (the ambient air does not follow), `climate_ui` (nothing on the frame thread). All couplings are on by default. The app logs an `atmosphere load` line every 10 s (awake and heat tiles, GPU ms, store cells, ambient).


**`--bench-gpu-headless` (`gpu_bench.rs`).** Settles the view like `--screenshot` (same `--camera`, `--sun`, `--set look_mode=...`), then renders 20 warm-up and 120 measured frames into an offscreen target (the swapchain is never acquired: no present, no vsync, no occlusion) and logs one line `gpu_bench frames=N total_p50_ms=.. total_p95_ms=.. primary_.. shadow_.. lighting_.. taa_..`, then exits 0. `--set look_mode=0|1|2` selects the look (default 2).

**M7a task L: the flora and fauna lab (`lab.rs`, `lab_reload.rs`).** `claudeworld --lab` runs a 48 x 48 x 32 m diorama from `cw_worldgen::generate_lab` (loam meadow, a stream widening into a basin with sand and gravel banks, a terraced granite/sandstone/limestone outcrop, three oak and foliage trees and four berry bushes). It generates in about 0.2 s, loads synchronously, and writes no save (the same path as `--test-scene`, no persistence, no streaming).
- **Presets**: keys `1` close-up, `2` stream and bank, `3` overview, `4` low sun (works with the mouse grabbed or not); `--lab-preset N` starts in preset N (implies `--lab`). `--camera` and `--sun` still override the preset, so `--screenshot` and `--bench-gpu-headless` work as usual: `claudeworld --lab --lab-preset 3 --screenshot target/lab/overview.png`. A preset stops the clock so its sun holds.
- **Screenshots**: `F12` or the panel button saves `target/lab/lab_<unix s>_<ms>.png` (no UI in the image) and logs the path.
- **Reload**: `R` or the *Reload Data & Shaders* button re-reads `assets/data/materials` (`MaterialRegistry::load_bundled`) and `assets/shaders/*.wgsl`; in interactive runs a change to either directory (checked every 0.5 s) triggers it too. Only the GPU material table (colour, detail) is updated live: the simulation keeps its registry, and material ids must not change (added, removed or reordered materials are refused with a message; restart the lab). A RON or WGSL error, or a pipeline the device rejects, is logged and shown in red in the Lab panel and the old data and pipelines keep running.
- **Panel**: preset buttons, time speed `0x 1x 10x 60x 360x` (1x is the game clock, 36x real time, so a day is 40 minutes; it drives both the simulation speed, with `0x` the slowest the host allows, and the sun through a time-of-day clock), sun azimuth and elevation sliders (down to -30 degrees: night), the `look_mode` switch, the reload and screenshot buttons and the last status or error.

**M7a task R2.** `--set micro_voxels=0|1` toggles the render-only 1.25 cm plant geometry (see `cw_render`). The lab meadow now has grass clumps and wildflower patches (`cw_worldgen::lab::flora`), a sharper outcrop, and lab preset 1 frames grass, flowers, a berry bush, soil and trees.
