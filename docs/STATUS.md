# Claudeworld — Project Status

> Last updated: 2026-12-26 · `main` at Round 10 complete, Round 11 Stages 1 to 4 merged, Stage 5 on `feat/r11-s5-daycycle-huts-rain` · **1,344 passing tests**, 0 clippy warnings.
> Target hardware: MacBook Pro M1 Pro (10 cores, 32 GB unified memory, macOS Metal).

---

## Quick Start

```bash
# Play survival in a smooth-rendered world (spatial audio on, F1 for controls, F3 for debug)
cargo run --release -p cw_app -- --renderer smooth --world worlds/dev --seed 1 --survival

# Open the visual/engineering Lab (sun, weather, micro-voxel workbench, fauna, stream)
cargo run --release -p cw_app -- --renderer smooth --lab

# Dusk hillside factory demo (bloomery + piped boiler + turbine + wired micro-lamp)
cargo run --release -p cw_app -- --renderer smooth --world /tmp/cw_factory_demo --seed 1 --set industry_world_demo=1

# Run the full quality gate (fmt, clippy -D warnings, nextest, doc tests)
./scripts/check.sh
```

## Key Controls (Smooth Survival Mode)

| Key | Action |
|---|---|
| `WASD` / `Shift` / `Space` | Smooth walk / Sprint (FOV kick + energy) / Jump |
| `V` | Toggle Survival walk vs. Fly mode |
| `Q` / `1–9` | Cycle tools (hand, starter, sculpted) / select placement material |
| `H` | Pick berries / clear understory shrub (conserved biomass, persisted), pick up loose stones and sticks |
| `E` | Use the aimed machine, else pick up the aimed loose stone or stick, else drink |
| `Z` | Zoom into 3D in-world `32³` micro-sculpting workspace (`T` = Take Tool, `X` = Carve, `A`/`P` = Ports) |
| `K` / `Shift+K` / `U` | String 3D copper wire / remove wires / flip knife switch |
| `N` / `Shift+N` | Build / dismantle `cw_sim_chem` machines (`E` load/collect/ignite, `O` vent, `J` link) |
| `C` / `X` | Roast raw food at the aimed fire or hot machine / eat the richest food |
| `L` / `M` | Toggle handheld lantern / open Micro-Voxel Workbench window |
| `Tab` / `F1` / `Esc` / `F3` | Inventory / Controls & Audio Volume / Pause & Save / Debug windows |

---

## Completed Milestones & Rounds

### Core Simulation & Voxel Foundation (M0 – M8)
- **M0–M2:** Workspace, `cw_core`, `cw_data` (RON registries), `cw_voxel` (10 cm sparse bricks), `cw_render` (GPU brick raymarcher), `cw_worldgen` (geology, strata, ores, rivers, biomes), chunk streaming & diff saves.
- **M3–M5:** Granular landslides (`cw_sim_granular`), structural collapse & Rapier rigid debris (`cw_sim_structural`, `cw_physics`), GPU shallow water + hydraulic erosion + 3D fluid coupling (`cw_sim_hydro`, `cw_sim_fluid3d`), Stationeers-style gas mixtures/pressure/heat/fire (`cw_sim_atmos`).
- **M6–M8:** Survival player body, mass inventory, tools, needs (`cw_game`), climate/plants/soil nutrients (`cw_sim_climate`, `cw_sim_plants`), autonomous fauna (`cw_sim_animals`), chemistry reaction engine, machines, pipes & power (`cw_sim_chem`).

### Smooth Renderer, Micro-Engineering & Playable Loop (Rounds 1 – 10)
- **Rounds 1–4:** `cw_render_smooth` (Surface Nets, CC0 BC3/BC5 triplanar scans, GTAO, f16 TAA), botanical `cw_flora` trees & octahedral impostors, 18-bone procedural skinned quadrupeds (rabbits, deer, wolves).
- **Round 5:** `sccache` + `cargo-nextest` dev speedup; locked-60 fps pacing, async far clipmap & cliff fin fix; Eco-style destructible trees/logs with end-grain caps & voxel boulders (ADR 0009); 0.11 ms volumetric cumulus clouds & Beer–Lambert river optics; **32³ Micro-Voxel Workbench v1** & Kirchhoff black-box compiler (`cw_sim_industry`, ADR 0010).
- **Round 6:** 11-layer procedural botanical card atlas; 9 mid-story & floor-clutter species with canopy/wood/rock clustering; backlit SSS & contact AO; coherent wind waves & 16-actor bend capsules; 0.02 ms ambient woodland particles (pollen, falling leaves, dusk fireflies); fauna shrub cover & browsing; **~13× faster async background meshing** (`mesh_worker.rs`, frustum-first `DirtyQueue`, coarse-first LOD, uniform skip).
- **Round 7:** Seamless 144 m voxel-to-far terrain (far meso-cliff relief, outer-ring height morph, far photoscan shading); climate-driven rain/snow particles, wet glossy surfaces, rain ripples, slope snow & seasonal foliage (8 specialized terrain pipelines); starry night sky, moonlit clouds, moonlight shadows, Purkinje shift & 32 dynamic local `PointLight`s.
- **Round 8:** World-placed 32³ micro-devices with Planck blackbody incandescent glow, turbine power taps & `micro_devices.ron` persistence; 3D noise-intersection caves & cliff grottoes with per-vertex underground sky-occlusion (`sky_vis`, +0.02 ms GPU); 2D topography-channeled climate wind & C/N/P/K-conserved `H` harvesting (`understory_edits.ron`).
- **Round 9:** 3D in-world zoom-in micro-sculpting (`Z`, exact 3D DDA raycaster, ghost/grid overlay); shape-evaluated physical tool crafting (`T`, mass-conserving survival sculpting); 3D catenary copper wires (`K`), multi-device Kirchhoff circuit solver & knife switch (`U`).
- **Round 10:** In-world machine building, tended hearths, overhead pipes & `machines.ron` saves (`N`/`E`/`O`/`J`); `malachite` copper ore & bloomery copper smelting; `ThermalRelay` bimetallic thermostat (420 K trip, 30 K hysteresis); smooth non-snappy walking, `Shift` sprinting, sculpted tool wear & clean player HUD; procedural spatial audio crate (`cw_audio` on `kira`, zero external audio files).

### Survival Depth & Living World (Round 11)
- **Round 11, Stage 1:** loose stones and fallen sticks to pick up (`E`/`H`, `pickup` in `scatter.ron`), so bare hands can start the tool chain; `Wooden shovel` blueprint and `durability_j` on the crafted tools; placed `ThermalRelay`s trip at 420 K; machines at human scale that stop the player; local lights fade in daylight.
- **Round 11, Stage 2:** five procedural bark styles per species (`bark_style`), buttress roots, limb collars and dead stubs within the old triangle budgets; autumn, evergreen and blossom colours per species and scatter rule; vines hanging over cliff lips and cave mouths.
- **Round 11, Stage 3:** plants, animals and sound settings survive a restart (`plants_state.ron`, `animals_state.ron`, `audio_settings.ron`; unreadable files are set aside as `.bad`); wind, rain and wet clothes chill the player, roofs, walls and caves shelter, fires and hot machines warm and dry; food roasts at a fire (`C`); `Sheltered` and `Warm` pills.
- **Round 11, Stage 4:** a living soundscape, still without audio files: leaves rustle with the wind and the foliage around the ears, crickets sing on mild dry evenings, birds call in the woods by day (most with a low sun), an owl hoots on calm nights, caves drip with echoes (`AmbientScheduler` in `cw_audio`, deterministic; silent when muted or scripted).
- **Round 11, Stage 5:** the sun of a persistent world follows the climate's clock through dawn, noon, dusk and night (`day_sun.rs`; `--sun` and the debug sliders pin it); wood laid by hand is drawn in the smooth renderer (`PLACED_STATE_BIT`), natural trees still only once; no rain or snow under roofs and in caves (`roof.rs`); with the atmosphere simulation off the open air refills the oxygen store and only water takes the breath.

---

## Known Open Loops & Future Candidates
- Wood laid before Round 11 Stage 5 carries no placed mark and stays invisible in the smooth renderer until it is laid again; so do logs of felled trees that return to the voxel grid (ADR 0009).
- Smoke and steam of machines are drawn through roofs.
- Expand `assets/data/` scientific catalog (more plant/tree species inspired by MIT `ProcThreeTree`, minerals/alloys, chemistry chains, fauna).
