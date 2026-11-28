# ADR 0006: The player and survival

Status: accepted (2026-11-28, M6 spec; task A implements the body, the controller, the modes and the player file; needs, inventory, crafting and debris follow in tasks A2 to D)

## Context

PLAN section 5 (subsystem 10) wants a player that is part of the world, with a custom character controller, and M6 (`docs/milestones/M6.md`) builds a survival loop on it: a mass inventory, tools gated by hardness, needs for air, heat, water and food, and hand crafting. The pillars apply to the player as to any other system (PLAN section 1, ADR 0002 and 0005): everything the player takes from or gives to the world goes through the same sims and ledgers, determinism holds, and no material is named in code.

## Decision

### The player is part of the world, not above it

- **Digging** moves the voxel's mass into the inventory and **placing** moves it back (integer milligrams, task B). **Breathing** takes O2 from the atmosphere cell at the head and gives back CO2, vapour and heat through the atmosphere's exact exchange, so a player sealed in a cave uses up its air the way a fire does, with no room or player special case. **Drinking** takes water from hydro or voxel water. **Eating** runs a respiration reaction from `reactions.ron`. Urine goes back as water at the feet. The ledgers of the world therefore include the player (tasks B to D).
- Nothing of that is in task A. Task A fixes the places where it will go: the crate, the ports, the tick order and the file.

### Crate `cw_game`

`cw_game` sits under `cw_app` and above the sims (PLAN section 6). It holds plain structs, no ECS library until creatures need one (M7): the player state (body, mode; later needs, health, inventory), and later the rules for dig, place, drink and eat. It depends on `cw_core`, `cw_data`, `cw_voxel` and `cw_physics` (for the controller), and later `cw_sim` (events and coupling types). **It must not depend on any `cw_sim_*` crate**: what the player needs from a simulation goes through a narrow port defined in `cw_sim` (an atmosphere cell query and exchange, a water query and take), as `cw_sim::coupling` does for water, and `cw_app` wires the two together. Every rule is headless and tested without a window. The one port of task A is the water port of the controller, defined in `cw_physics::character` because the controller is the one that asks it (`trait WaterPort`, a closure works too); `cw_app` passes the voxel water, and task C passes a port that also reads the hydro window.

### The controller: a swept AABB, not rapier

The player is the one body that must never tunnel, stick or fall through the world; a voxel grid makes the exact sweep cheap, and rapier's character helpers are built for triangle meshes. `cw_physics::character` implements:

- **Body:** an AABB of 0.6 x 1.8 x 0.6 m with the eye at 1.65 m, mass 75 kg, all in `assets/data/player.ron` with sources (ANSUR II anthropometry), validated in `cw_data::player`.
- **Solid:** voxels of phase Solid or Granular (read from the registry: `MaterialClasses`; the controller never names a material). Liquids and gases are not solid. The sides and the floor of the world bounds are solid; the sky is open.
- **Sweep:** y, then x, then z, in substeps that move no axis by more than 0.05 m, so a move enters at most one new layer of voxels (half a voxel). That layer is tested as a slab; a blocked move is clamped to the face of the layer exactly. The box is shrunk by a skin of 10 micrometres when mapped onto voxels, so a body resting on a face does not read its neighbour. Positions are `f64` (a world is kilometres wide), velocities `f32`.
- **Step-up:** 3 voxels (data: 0.3 m), only while grounded (or treading water up at the edge of a bank), only if the space above and the layer ahead are free. Four voxels block. A stair riser is 0.15 to 0.2 m; 0.3 m is a high step on a rocky path.
- **Vertical motion:** exact for constant acceleration inside a substep, so the jump apex is that of the continuous parabola (take-off `sqrt(2 g h)` with `g` = `GRAVITY_M_S2` and the 0.5 m of the data) and the landing speed is the speed at contact (`v^2 = v0^2 + 2 a d`), which gives `sqrt(2 g h)` for a fall of `h`. Speeds from data: walk 1.4 m/s, sprint 3.0 m/s. Ground control is instant, air control is a named constant (8 m/s^2) and only along held keys. Fall speed is capped at 55 m/s (terminal velocity).
- **Water:** the controller asks the water port for the immersed fraction of the body and the liquid density. Buoyancy is `g f rho_liquid / rho_body`, drag is linear (`WATER_DRAG_PER_S`, a named constant) towards the velocity the swimmer's effort asks for, and swimming (more than half immersed) uses the swim speeds of the data. The body is treated as a prism of uniform density; its effective density (900 kg/m3) is a tuned model parameter that puts the water at the eye of a floating player (the whole-body density of 985 kg/m3 would put it over the head, because the lungs sit in the upper body, which a prism cannot say). `VoxelWater` answers from voxel liquid (3 x 3 columns, one point per voxel layer, weighted by the height of the box in each layer, so the answer is continuous). **The hydro window's water, which is a height field on the GPU, is not wired in task A**: a river does not float the player yet. Task C extends the port with the hydro readback.
- **Reports** (`StepReport`): landing speed (the caller applies its injury threshold: 7.7 m/s, a 3 m fall, in the data), ground material, immersion, whether the eye is under water, swimming, stepped up, lifted out.
- **Unloaded world:** in a streamed world (`VoxelWorld::edits_need_loaded`, as in ADR 0002) a voxel in an unloaded chunk reads as solid, and while the chunks around the body (grown by the longest move of the tick and the step height) are not loaded the body is **frozen**: no gravity, no movement, velocity zero. It cannot fall through ground that has not arrived. A resident world (the generated test scene, which stores no air chunks) reads missing chunks as air and never freezes.
- **Buried:** a body found inside solid ground (a block placed on it, granular matter settling on it) is lifted out, up to 2 m; if there is no free place it stays and stops.
- **Cost:** 6 to 8 microseconds per tick on the M1 Pro, 15 microseconds in the worst tick of a fall, against a budget of 100 (napkin bound: 650 voxel reads of the penetration check and 170 of the immersion query plus 36 per layer entered, 10 to 20 ns each).

Rigid-body debris (task A2) will give the controller the greedy boxes of bodies to sweep against and put a kinematic capsule into rapier; task A ignores bodies.

### Modes

`Mode::Survival` is the default when a world is opened with `--survival`, later the default. `Mode::Fly` is the free camera of the earlier milestones with the debug brush, kept for development. The key `V` toggles. The debug brush (dig, place, pour, ignite) works only in fly mode; the debug window says which mode is on and that fly mode suspends needs and damage (they arrive in task C). In fly mode the player's body follows the camera (feet at the eye minus 1.65 m), so a save and a switch to survival start from where the camera is; switching to survival drops the body from there, at rest.

### Simulation integration

- The player ticks at 20 Hz **in the simulation tick, after the subsystems** whose state it reads: `SimHost::advance` calls an `after_tick` hook after every tick, where the app steps the player. Input is sampled once per frame (W A S D, Ctrl sprint, Space jump or swim up, Shift swim down; nothing while the mouse is not grabbed) and applied at the next tick, so the same inputs give the same world. A paused simulation freezes the player.
- The camera sits at the eye, **interpolated between the last two ticks** (`SimHost::alpha`), as debris is. Mouse look stays per frame. Streaming follows the camera, which is now at the eye.
- Determinism: the controller reads only the world, the data and the input. There is no `HashMap`, wall-clock or thread dependence. `pose_hash` covers the exact bits of position, velocity and grounded; the same script gives the same hash.
- A headless input script drives the tests and the demos: `PlayerScript` in `cw_game` (`TICK forward=1 yaw=90 sprint=1 jump=1`), run by `cw_headless --player-script FILE`, which prints the pose and a hash of every pose of the run. It is a flag of the headless tool rather than only a test harness so that task E's demos and a reviewer can run the same script; the tests build their own synthetic worlds.

### Spawn point

The first dry, solid, sky-exposed surface near the start, found deterministically from the world plan only: the highest land within 200 m of the world centre, widening until it is more than 2 m above the sea (`cw_app::world::find_spawn_ground`, the search the free camera has always used, now at the ground instead of 20 m up). A new survival player starts 1 m above the plan's height; the body is frozen until the chunks have arrived and then settles on the real surface (and is lifted out of a tree trunk or a crown if the plan's height is lower than the voxels there).

### The player file

`<world>/player.ron`, next to the world metadata and separate from `meta.ron` and the region files: `version`, `mode`, `position_m` (feet), `velocity_m_s` and the view (`yaw_deg`, `pitch_deg`). Written atomically on exit, on a mode switch and every 600 frames; read at start. A world without the file (every world before M6) starts a new player at the spawn point (in the mode `--survival` asks for, else fly mode as before). `--camera` overrides the saved position. A file from a newer build is an error rather than a guess; a broken or non-finite file is ignored with a warning. Version 1 holds the pose only; the tasks that add inventory, needs, health, stashes and the gut bump the version to 2 and migrate 1 (the new fields start empty). The file is not part of the world's region files, so it does not touch the chunk format versions.

## Consequences

- Task A leaves the player without needs, health, inventory or digging: in survival mode the left and right mouse buttons do nothing. Landing speeds and their injury flag are reported as events; nothing consumes them until task C.
- The water port is the one extension point the controller needs from the sims; keeping it a trait in `cw_physics` lets task C implement it over the hydro readback without `cw_physics` knowing hydro.
- A survival world is saved with the player's pose, so reopening a world without `--camera` now restores the last position of the camera instead of the spawn point (the old behaviour is a world without `player.ron`).
- The prism body is simple and wrong in details: a player in water floats upright at 90 % immersion, there is no wading slowdown, no crouching, no swimming strokes, no fall damage reduction by soft ground, no camera smoothing on step-ups (the eye jumps 0.3 m in one tick and the interpolation spreads it over one tick). All of these are data or small additions when they matter.
