# Claudeworld: Microvoxel World Simulator. Master Plan

> Status: planning. Target machine: MacBook Pro M1 Pro, 10 cores (8P+2E), 32 GB unified memory, macOS (Metal).
> This document is the source of truth for architecture and roadmap. Implementation agents must read it before starting any task.

---

## 1. Vision

A world that **runs itself**. The player is one actor in a physically simulated microvoxel world, not the center of a scripted one.

| Inspiration | What we take |
|---|---|
| Minecraft | Voxel world, digging, building, survival loop, exploration |
| GTNH-style tech modpacks | Long, deep tech progression; processing chains; tiered machines; logistics |
| Stationeers | Real atmospheres (pressure, temperature, gas mixtures), pipes, tanks, phase changes, things that explode when you get it wrong |
| Eco | Simulated ecosystem: plant/animal populations, pollution, finite resources, consequences |
| Teardown | Microvoxels, destructible matter, ray-marched rendering, debris as rigid bodies |

### Design pillars (these decide every trade-off)

1. **Simulate, don't script.** Behaviour comes from material properties plus a small set of general rules. "Rivers flood when it rains" is not a feature. It falls out of rain + terrain + water flow. A feature that needs a special case is a smell.
2. **Conservation.** Mass (per element/material), water, and energy are conserved by every system. Nothing spawns from nothing, nothing disappears. Ore is finite. This is enforced by tests.
3. **Data, not code.** Materials, reactions, species, machines and recipes are defined in data files. Adding a new rock, gas or plant should never require Rust changes.
4. **Multi-resolution everything.** Full fidelity near the player, coarser but *still running* simulation everywhere else. The world doesn't freeze when you walk away.
5. **Performance is a feature.** Every system has a budget and a benchmark. We design for the M1 Pro first: Metal, unified memory, 8 performance cores.

### Non-goals (for now)

- Multiplayer (but keep simulation deterministic and state serializable so it stays possible later).
- Photoreal graphics. Aim for a clean, readable, beautifully lit stylized look.
- Platforms other than macOS/Apple Silicon (wgpu keeps Windows/Linux possible, but we don't test them).

---

## 2. Technology choices

### Language: Rust (stable, edition 2024)

- Native performance, real threads, SIMD, no GC pauses in the simulation loop.
- The compiler catches whole classes of mistakes before they ship. This matters a lot when much of the code is written by agents.
- Mature ecosystem for exactly what we need. Already installed (rustc 1.92).

### No Unity/Unreal/Godot. No Bevy renderer.

General-purpose engines are built around triangle meshes and scene graphs. A microvoxel world simulator is built around **huge sparse 3D grids** that are ray-marched on the GPU and mutated by CPU and GPU simulations. We'd fight the engine on rendering, memory layout and the sim loop. We build a focused engine from libraries instead.

### Libraries

| Concern | Choice | Why |
|---|---|---|
| GPU | `wgpu` (Metal backend) | Safe, modern, compute shaders, first-class on Apple Silicon. WGSL shaders. |
| Window/input | `winit` | Standard. |
| Debug UI / tools | `egui` + `egui-wgpu` | Fast immediate-mode inspectors, sim overlays, graphs. |
| ECS (entities only) | `bevy_ecs` (standalone crate) | Mature scheduler and queries for creatures, machines, items, player. **Voxels are never ECS entities.** |
| Math | `glam` | SIMD, fast, matches wgpu. |
| Rigid bodies | `rapier3d` | Debris, falling chunks, vehicles later. Voxel clusters become compound colliders. |
| Parallelism | `rayon` | Chunk-parallel sim passes. |
| Noise / worldgen | `fastnoise-lite` (or hand-rolled SIMD noise) | Speed. |
| Data files | `serde` + `ron` | Human-editable material/reaction/species definitions. |
| Persistence | Custom region files: `bincode` + `zstd` per chunk | Fast, compact, streamable. |
| Audio | `kira` | Spatial, simple. Sounds are synthesized at startup (`cw_audio`), no audio files. |
| Scripting/modding (later) | Lua via `mlua` or WASM via `wasmtime` | Defer decision to M9. Data files cover most needs first. |
| Profiling | `tracy-client` + `puffin` | Frame and sim-tick profiling from day one. |
| Testing | built-in tests, `proptest`, `insta` (snapshots), `criterion` (benches) | Invariant and regression safety. |

---

## 3. World representation

### Scale

- **1 voxel = 10 cm** (Teardown scale). 1 m = 10 voxels. A person is about 18 voxels tall.
- **Brick** = 8×8×8 voxels (0.8 m). Unit of GPU storage, LOD and "is anything here?" skipping.
- **Chunk** = 4×4×4 bricks = 32³ voxels (3.2 m). Unit of simulation scheduling, meshing of colliders, persistence.
- **Region** = 16×16×16 chunks (≈51 m). Unit of file storage and streaming.

### World size

- **Finite world, default 4 km × 4 km × 512 m** (40,000 × 40,000 × 5,120 voxels) with a hard edge (ocean or mountains). Finite is a design choice: finite resources and a closed water cycle only mean something in a closed world. Size is a config value, so we can go larger later.
- Dense storage is impossible (8 trillion voxels), so storage is **sparse and hierarchical**:
  - Uniform bricks (all air, all granite, all water) are stored as a single value. These are the vast majority.
  - Mixed bricks store a palette (≤16 materials → 4 bits/voxel) or full 16-bit material ids.
  - **Untouched regions are not stored at all.** They're regenerated deterministically from the seed. Only modified chunks are saved as diffs.

### Per-voxel data (target 4 bytes per voxel in mixed bricks)

| Field | Bits | Meaning |
|---|---|---|
| material | 12 | index into material registry (4096 materials) |
| state | 4 | material-defined: damage, moisture bucket, compaction, growth stage… |
| fluid/aux | 8 | fluid fill level or per-material extra data |
| temperature | 8 | delta from ambient, quantized. Precise heat lives in the coarse thermal grid |

Anything richer (machine inventories, creature state, gas mixtures) does **not** live in voxels. It lives in coarse grids or ECS entities.

### Coarse simulation grids (layered on top of voxels)

| Grid | Resolution | Holds |
|---|---|---|
| Atmosphere/thermal cells | 1 per brick (0.8 m) | gas mixture (moles per gas species), temperature, pressure |
| Surface hydrology | 2D, 1 cell per 0.4–0.8 m column | water depth, velocity, suspended sediment |
| Soil | 2D per column + depth layers | moisture, nutrients (N, P, K, organic), groundwater level |
| Climate | 2D, 1 cell per ~16 m | wind, humidity, cloud, rain, air temperature |
| Far world | 2D, 1 cell per ~8–32 m | coarse heightmap + water + vegetation for unloaded areas |

---

## 4. Rendering

**Approach: GPU ray marching over a sparse brick map** (Teardown/brickmap style), not triangle meshes. 10 cm voxels produce far too many triangles; ray marching scales with screen pixels, not voxel count.

Pipeline (all wgpu compute + one fullscreen pass):

1. **Upload**: dirty bricks streamed into a GPU brick pool (large storage buffer/3D texture atlas). Top-level grid of brick pointers per loaded area. Unified memory makes these uploads cheap. Budget ~4–8 GB for GPU voxel data.
2. **Primary rays**: hierarchical DDA. Skip empty regions at chunk level → brick level → voxel level. Output G-buffer: depth, normal, material, voxel id.
3. **LOD**: each brick keeps a mip chain (8³ → 4³ → 2³ → 1). Distant rays march coarser levels. Far terrain beyond ~500 m uses a heightfield ray-march of the far-world grid.
4. **Lighting**: sun shadows via secondary rays; ambient occlusion via short rays; emissive materials; later, one-bounce GI with temporal accumulation.
5. **Fluids**: water surface from hydrology/fluid data, rendered with refraction, depth tint and flow-driven normals. Gases visualized optionally (debug overlay plus visible smoke, steam and dust as volumetric density).
6. **Temporal upscaling/denoise**: render at reduced resolution, upscale with TAA. This is the key to hitting 60 fps at Retina resolution.
7. **Entities**: creatures, items and machines are small voxel models rendered through the same ray marcher (per-instance brick sets with transforms).

Target: **60 fps at 1440p-equivalent internal resolution, view distance ≥ 256 m full detail**, on the M1 Pro (16-core GPU).

---

## 5. Simulation architecture

### Tick model

- **Fixed simulation tick: 20 Hz** (50 ms). Rendering is decoupled and interpolates.
- Each subsystem declares a **rate** (every tick, every N ticks) and a **spatial scope** (active zone, near zone, world).
- **Deterministic**: seeded RNG per chunk per tick, stable iteration order. Same seed + same inputs = same world. Required for testing and for multiplayer later.
- Simulation runs on worker threads (`rayon`), rendering on the main thread. They communicate by double-buffered snapshots of dirty data.

### Zones (multi-resolution)

| Zone | Radius from player | Fidelity |
|---|---|---|
| Active | ~64 m | Every system at full voxel resolution, every tick |
| Near | ~256 m | Voxel systems at reduced rate; fluids/gases at coarse grids |
| World | everything | Climate, far hydrology, ecology populations on coarse 2D grids, slow rate |

When a zone is promoted (player approaches), coarse state is **downscaled into voxels** consistently (e.g. far-grid water depth becomes voxel water; vegetation density becomes concrete plants seeded deterministically). When demoted, voxel state is **aggregated** back. Conservation must hold across promotion and demotion. This is one of the hardest parts and gets its own design doc and tests.

### Chunk activity

Chunks sleep when nothing changes. A chunk wakes when a neighbor changes, a fluid enters it, or the player or an entity touches it. Most of the world is asleep most of the time. This is the main performance lever.

### Subsystems

Each is its own crate, communicates through the world data and an event bus, and has a conservation test and a benchmark.

1. **Granular matter (landslides, sand, gravel, soil)**
   - Per-material *angle of repose* and *cohesion*. Cohesion depends on moisture (wet soil holds steeper slopes; saturated soil fails).
   - Cellular-automaton settling: a voxel moves down or diagonally if the slope exceeds its angle of repose. Run on active chunks only, parallel via checkerboard partitioning.
   - Mass failure: when a slope region exceeds its stability threshold (rain-saturated hillside), a whole cluster detaches and moves together. Large slides become rigid-body or particle debris and re-deposit as voxels when they settle.
2. **Structural integrity (rock, built structures)**
   - Rigid materials (stone, wood, metal) don't flow. Each has strength.
   - Connectivity analysis: a cluster of rigid voxels no longer connected to ground becomes a rigid body (rapier). Done incrementally around edits.
   - Simple load approximation: overhangs and long spans fail beyond material-specific limits. Mines need supports, and you can collapse a cave by over-digging.
3. **Surface hydrology + erosion (rivers, floods, trenches)**
   - 2D **shallow-water / virtual pipe model** on the GPU (compute shader) over the terrain heightfield derived from voxels. Handles rivers, lakes, floods, rain runoff, waves, dams breaking.
   - **Hydraulic erosion**: flowing water picks up sediment based on velocity and soil erodibility, deposits it when slowing. Rivers carve and meander over time. Deltas form.
   - Terrain edits (digging a trench) update the heightfield immediately, so water follows trenches naturally. No special-case code.
   - Infiltration into soil and groundwater; springs where groundwater meets the surface.
4. **3D fluids (caves, tanks, pipes, overhangs)**
   - Where water is under overhangs, in caves, in built structures, a 3D voxel fluid cellular automaton (fill levels, pressure-driven flow) takes over from the 2D model. A coupling layer hands water between 2D and 3D domains, conserving volume.
   - Multiple liquids (water, oil, lava, molten metals, chemicals) with density and viscosity; immiscible liquids layer.
5. **Atmosphere & gases (Stationeers-style)**
   - Per-cell gas mixture (O₂, N₂, CO₂, H₂O vapor, CH₄, H₂, Cl₂, smoke… all data-defined) with temperature. Pressure from the ideal gas law.
   - Flow between cells driven by pressure difference. Solid voxels block it. **Sealed rooms emerge automatically**: a cell fully enclosed by solids is a room, with no "room" concept in code.
   - Phase changes: water vapor condenses to liquid, liquids boil, CO₂ freezes, using material phase data.
   - Combustion and reactions happen in cells (see chemistry). Explosions are fast pressure spikes that push the structural and rigid-body systems.
6. **Heat**
   - Conduction through voxels (via coarse thermal grid plus material conductivity), convection via gas flow, radiation approximated for hot sources. Sun heating and night cooling from climate.
   - Drives melting, freezing (rivers freeze in winter), fire spread, machine overheating.
7. **Chemistry & materials (the GTNH backbone)**
   - Materials have a composition (elements/compounds), phase data, density, hardness, conductivity, flammability, and so on.
   - **Reactions** are data rules: reactants + conditions (temperature, pressure, catalyst) → products + energy. Smelting, combustion, electrolysis, alloying and corrosion are all the same rule engine.
   - Machines are mostly *containers that create conditions* (a furnace is hot, an electrolyzer adds current, a pressure vessel holds pressure), so processing chains emerge from physics. Hand-authored machine recipes remain possible where emergence becomes unfun.
8. **Climate & weather**
   - Coarse 2D atmosphere: sun angle, seasons, temperature, humidity, evaporation from water surfaces and plants, cloud formation, rain/snow where humidity condenses (orographic rain on mountains emerges).
   - Closed water cycle: evaporation = precipitation over time, enforced by tests.
   - Severe events (storms, cloudbursts, snowmelt floods, droughts) are sampled from a tunable distribution (see 10.1). They are the main driver of visible landscape change.
9. **Ecology (Eco-style)**
   - **Plants**: species defined in data (moisture/temperature/light/soil-nutrient tolerances, growth rate, spread method, root depth, what they drop). At the world zone they're population densities per cell; in the active zone they become actual voxel plants. Roots stabilize soil (fewer landslides), plants transpire (climate), dead matter feeds soil organic content.
   - **Animals**: population dynamics at coarse scale (herbivores ↔ plants ↔ predators); individual agents (ECS) with simple needs-based behaviour in the active zone. Overhunting and habitat loss have real consequences.
   - **Pollution**: gases and runoff from industry harm species with low tolerance. Deforestation causes erosion. Consequences emerge from the systems above.
10. **Rigid bodies (Teardown-style debris)**
    - Detached voxel clusters → rapier bodies with compound colliders. On sleep, they're re-voxelized into the world.
    - Player/creature character controller against the voxel world uses a custom swept-AABB collider (fast, no rapier needed for terrain).

### Player interaction

- Mining removes voxels and yields **their actual material and mass** (inventory is mass-based: "12.4 kg of granite rubble", "3 kg iron ore"). Tools have material hardness; you can't dig granite with a wooden stick.
- Placing builds voxel structures. Small tools let you shape terrain (shovel moves soil, it doesn't delete it).
- Survival needs: breathable atmosphere, temperature, food, water. All read from the same sims.

---

## 6. Code architecture

Cargo workspace. Strict layering: lower crates never depend on higher ones. Each crate has a README with its responsibility and public API.

```
claudeworld/
├── Cargo.toml                  # workspace
├── docs/                       # this plan, design docs per system, ADRs (decision records)
├── assets/
│   ├── data/                   # *.ron: materials, gases, reactions, species, worldgen presets
│   └── shaders/                # *.wgsl
├── crates/
│   ├── cw_core/                # ids, math re-exports, coords (voxel/brick/chunk/region), RNG, events, time
│   ├── cw_data/                # data registries: load + validate RON definitions, hot reload
│   ├── cw_voxel/               # brick/chunk/region storage, palettes, edits, dirty tracking, queries, raycast
│   ├── cw_worldgen/            # deterministic generation: geology, terrain, rivers, ores, initial biomes
│   ├── cw_persist/             # region files, diff saving, world metadata, versioned migrations
│   ├── cw_sim/                 # scheduler, zones, chunk activity, tick loop, Subsystem trait
│   ├── cw_sim_granular/
│   ├── cw_sim_structural/
│   ├── cw_sim_hydro/           # 2D shallow water + erosion (GPU)
│   ├── cw_sim_fluid3d/
│   ├── cw_sim_atmos/           # gases + heat
│   ├── cw_sim_chem/
│   ├── cw_sim_climate/
│   ├── cw_sim_ecology/
│   ├── cw_physics/             # rapier integration, character controller
│   ├── cw_gpu/                 # wgpu device, buffer pools, compute dispatch helpers (shared by render + GPU sims)
│   ├── cw_render/              # brick pool upload, ray marcher, lighting, TAA, debug views
│   ├── cw_game/                # ECS: player, inventory, tools, machines, creatures
│   ├── cw_audio/               # procedural spatial audio (kira): synth bank, ambience, engine
│   ├── cw_ui/                  # egui HUD + debug inspectors
│   └── cw_app/                 # binary: window, main loop, wiring
└── tools/
    ├── cw_headless/            # run the simulation without graphics: fast-forward years, dump stats
    └── cw_bench/               # criterion benchmarks + perf regression thresholds
```

### Key abstractions

- `trait Subsystem { fn tick(&mut self, ctx: &mut SimContext, scope: Scope); fn invariants(&self, world: &World) -> InvariantReport; }`. Every sim plugs into the scheduler the same way.
- **Material registry** is the only place material behaviour is defined. Systems query properties (`angle_of_repose`, `erodibility`, `conductivity`…); they never match on specific material ids.
- **Event bus** for cross-system effects (explosion → structural + atmos + rigid body) without direct dependencies.
- **Headless mode** is a first-class citizen. Every sim works without a window, which makes testing and "simulate 50 years of erosion" possible.

### Quality rules (for every agent, every commit)

- `cargo fmt`, `cargo clippy -D warnings`, and `cargo test` pass before every commit. A pre-commit hook enforces it.
- No `unwrap()` outside tests and startup; errors via `thiserror`/`anyhow`.
- Every subsystem ships with: unit tests, a **conservation test** (mass/water/energy before == after over N ticks), a determinism test (same seed → identical hash), and a benchmark with a time budget.
- No magic numbers for physical behaviour. They go in data files or named constants with units in the name (`density_kg_m3`).
- `unsafe` only in `cw_voxel`/`cw_gpu` hot paths, each block commented with its safety argument.
- Public APIs documented. Each crate README stays current.
- Architecture changes get a short ADR in `docs/adr/`.

---

## 7. Performance budget (M1 Pro)

| Item | Budget |
|---|---|
| Frame (render) | ≤ 16.6 ms, GPU ray march ≤ 8 ms at reduced internal res + TAA |
| Sim tick (20 Hz) | ≤ 40 ms wall on 7 worker threads (1 P-core reserved for main/render) |
| RAM, CPU side | ≤ 12 GB for loaded world + sims |
| GPU voxel pool | ≤ 6 GB |
| World save | streamed. Only modified chunks, zstd compressed |
| Load/stream | new chunks generated faster than walking/flying speed (target: 200 chunks/s generated across workers) |

### Subsystem budgets (re-baselined 2026-11-25 from M4 measurements)

The M4 specs set budgets before the designs were measured; several were below their own napkin floor. These replace them. "Storm" means a 100 mm/h storm over the whole 384 m hydro window in the real world (seed 1), the worst case we run.

| Item | Old budget | Napkin floor | Measured (M4) | New budget |
|---|---|---|---|---|
| GPU frame, render scale 0.5 | ray march ≤ 8 ms | — | 9.6-11.5 ms flight; 14.2 ms close-up storm view at 3200×1800 (primary 5.3, shadow 1.9, lighting with water 4.9, TAA 2.1) | ≤ 12 ms (60 fps needs the CPU frame below 16.6 ms too) |
| Hydro GPU per tick | 2 ms | ≈ 1.2 ms per substep with the whole window wet (bandwidth-bound) | dry 0.6 ms; storm p50 5.4-7.7, p95 13-15 ms at 4 substeps | dry ≤ 1 ms; storm p50 ≤ 6 ms, p95 ≤ 10 ms (p95 missed today) |
| Sediment GPU per tick | 1 ms | 1.9 ms whole window wet | 0.45 ms typical, 2.6 ms whole window wet | ≤ 0.5 ms typical, ≤ 3 ms whole window wet |
| Water rendering GPU | 0.8 ms | march ≈ 1.1 ms + shading ≈ 0.8 ms in water-filled views | +0.6 to +2.4 ms | ≤ 2 ms in water-filled views |
| Voxel water (fluid3d) per tick | 5 ms p95 | 3 ms per 1 M liquid voxels per sweep | p50 10-12, p95 13-19 ms sampled in the wet storm (9-9.3 ms of it the 2D↔3D interface); mean 20 ms over a wet-storm span (M5 P1) | ≤ 5 ms p95 (missed in storms; the interface cost is the gap) |
| Granular scan per tick | — | 0.33 ms memory floor for 500 awake chunks; compute-bound at ≈ 200 ns per exposed voxel | 7-18 ms sampled in storms; 22-27 ms granular per tick over a wet-storm span. After M5 P2 (scan memo): 8-9 ms wet storm, 6.6-7.4 ms early storm | ≤ 9 ms per tick in a wet storm, ≤ 5 ms typical (algorithmic floor about 3-4 ms) |
| Whole tick (all subsystems) | ≤ 40 ms | — | mean 26 ms early storm, 61 ms wet storm (M5 P1 `perf span`; granular 24, voxel water 20, hydro 9 ms); the simulation is ≈ 90 % of the frame, so a running app reaches 0.7-1.7x real time in storms. After M5 P2: wet storm 42-43 ms, 1.03-1.07x | ≤ 40 ms p95 in a storm; achieved speed ≥ 1x real time in a storm (0.4-1.6x in M4) |

Benchmarks run in CI-like local scripts. A PR that regresses a budget by >10% must justify it.

Every budget is checked against a **napkin bound** first: the theoretical floor of the chosen design (bytes and steps per item × items × rate, against the hardware limits). A budget below the floor of a design means changing the design, not tuning it. Milestone specs state the bound next to each performance target, and outcomes report achieved vs bound.

---

## 8. Roadmap

Each milestone ends with something **runnable and visible**, plus green tests and benchmarks. Milestones are broken into tasks of roughly 1–3 hours of agent work, each with a written spec and acceptance criteria, before any code is written.

| # | Milestone | Deliverable you can see |
|---|---|---|
| **M0** | Foundations | Workspace, CI script, pre-commit hooks, logging, profiling, `cw_core`, `cw_data` with first materials. A window opens with a clear color and an egui FPS panel. |
| **M1** | Voxels on screen | `cw_voxel` storage + `cw_render` brick ray marcher. Fly camera over a procedurally filled test world, place/remove voxels, sun shadows + AO. Benchmark the ray marcher. |
| **M2** | A real world | `cw_worldgen`: geology strata, terrain, caves, ore bodies, initial rivers/lakes, biomes. Chunk streaming + LOD + persistence (save/load diffs). Fly across a 4 km world at 60 fps. |
| **M3** | Earth moves | Granular sim + structural connectivity + rapier debris. Dig under a cliff and watch it collapse. Pour sand. Undermine a hill and trigger a slide. |
| **M4** | Water | GPU shallow water + erosion + rain + infiltration; 3D fluid for caves/tanks; coupling. Rain storm → rivers swell → floods → banks collapse, the channel shifts. Dig a trench and divert a river. Fast-forward erosion in headless mode; worldgen pre-ages terrain. |
| **M5** | Air & heat | Atmosphere cells, gas mixtures, pressure, sealed rooms, heat conduction, phase changes, fire. Seal a cave and run out of oxygen. Burn a forest and watch the smoke. |
| **M6** | Survival | Player body + character controller, mass-based inventory, tools by hardness, needs (air, temp, food, water), basic crafting by hand. A playable survival loop. |
| **M7a** | Living world: climate and plants | Climate (seasons, weather, water cycle), plants (growth, spread, roots stabilize soil), soil nutrients, inside the simulated window. Watch a valley green after rain, erode after deforestation. |
| **M7b** | Living world: animals | Animals (populations + active agents) on top of M7a's plants. |
| **M8** | Industry | Reaction engine, machines as condition-containers (furnace, crusher, electrolyzer, boiler), pipes & tanks, power (mechanical → steam → electric), first tech tiers. Pollution feeding ecology. |
| **M9** | Depth & polish | Deeper tech tree (GTNH-scale tiers), logistics, audio, better lighting/GI, modding (data + script), save versioning, settings, a real game loop. |

Rough order of difficulty: M1 and M4 are the technical risks (rendering perf, fluid coupling). Zone promotion/demotion (section 5) is the design risk. Prototype it early (spike during M2) before the systems depend on it.

---

## 9. How we'll build it (agent workflow)

- **Opus (this session) = architect + reviewer.** Writes the per-milestone design docs and task specs, reviews every diff against this plan, runs benchmarks, keeps docs current, makes architectural decisions (ADRs).
- **Sonnet agents = implementers.** Each gets one task spec: goal, files/crates in scope, interfaces to implement, acceptance tests, performance budget, "do not touch" list. Independent tasks run in parallel in separate git worktrees. Tasks touching the same crate run sequentially.
- **Git**: `main` is always green. One branch per task (`m1/brick-storage`, …), small commits, conventional commit messages. Merged after review + all checks pass. Tag each milestone (`v0.1-m1`).
- **Verification**: tests and invariant checks run automatically; for visual milestones, Opus runs the app and checks screenshots before declaring a milestone done.
- **Honesty about "no mistakes"**: bugs will happen in a project this size. The defense is layered: Rust's type system, strict lints, conservation/determinism invariants, benchmarks, snapshot tests, and review of every diff. A mistake should be caught by a test, not by you.

---

## 10. Decisions (confirmed 2026-10-30)

1. **Voxel size**: 10 cm.
2. **World**: finite, 4 km × 4 km × 512 m, size configurable.
3. **Multiplayer**: not planned, but simulation stays deterministic and state serializable so it remains possible.
4. **Art direction**: clean voxels with good lighting. Revised 2026-12-09 (M7a decisions 7 and 8): the simulation stays at 10 cm and finer detail is render-only near the camera; the bar is the placement and geometric accuracy of hand-built open-world maps; the surface look (realism or stylisation) is still open, with realism as the user's first instinct; nights are pitch black.
5. **Game framing**: open sandbox survival for now. An end goal may be added later.
6. **Time scale**: realistic physics. Long-term change comes from fast-forward, and visible short-term change from storm frequency (see 10.1).

### 10.1 Time scale model

- **Physics rates are realistic and never fudged**: flow velocities, sediment transport, infiltration and slope failure use physically based parameters.
- **Erosion is threshold-driven** (Shields-style critical shear stress): slow water moves almost nothing, flood water moves a lot. This non-linearity is what makes a single severe storm visibly reshape a river: bank undercutting → collapse via the granular sim, avulsion, meander cutoffs, bar migration, landslide dams.
- **Weather severity/frequency is a world setting.** The climate samples extreme events from a tunable distribution (default: a significant storm every few in-game weeks, not every few decades). This is the knob for "how dynamic is the world", not the erosion rate.
- **Fast-forward**: the headless sim can run any region at many times real speed (e.g. while sleeping, or via a debug/world option). Worldgen uses the same path to **pre-age** the world (centuries of erosion on a coarse grid) so rivers, valleys and soils start out believable.
- **Day/season length** is a separate setting from physics time (e.g. a 40-minute day with a 120-day year), with sims scaled consistently so conservation still holds.
