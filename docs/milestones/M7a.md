# M7a: climate and plants

Goal (PLAN §8, M7 split by the user on 2026-11-29): a living world inside the simulated window.
- Seasons, weather and a closed water cycle.
- Trees and plants that grow, spread, burn and die.
- Roots that hold soil.
- Soil nutrients that plants take up and give back.

**The deliverable you can see:** a valley greens after rain, and erodes after deforestation. Animals are M7b.

**Scope (user decision 2):** window first. Climate, plants and soil live in the simulated window (the hydro window, about 384 m). Outside it, the world keeps the coarse vegetation map that worldgen derives from the plan, and nothing grows there. Promotion and demotion of living state get their own design doc later, as PLAN §5 asks.

## Design

### Time

PLAN §10.1 has the day length as a separate setting: a 40-minute day and a 120-day year, so a year is 80 hours of play.
- **Physics stays physical:** flow, infiltration, erosion, heat and air run at their real rates.
- **Slow living processes run at game time,** as food and water do in M6 (decision 1 there). These are plant growth, nutrient cycling and seasons. The rates are physical rates times the day length factor `F` (36), in data with sources.
- **Water a plant takes up stays physical.** It is mass taken from the soil store, so a game day of transpiration costs the soil a game day's water. This is the M6 store-scaling argument: transpiration rates are physical per real second and are scaled by `F` only where a test proves the books still close.

  *Decided: see decision 3.*

### Climate (new crate `cw_sim_climate`, or a module in `cw_sim`: task A decides by the layering)

- **Grid:** a 2D climate grid over the window, 1 cell per 16 m (PLAN §3), with air temperature, humidity, cloud water and rain/snow rate per cell.
- **Driving:**
  - sun angle from the day of the year and the hour, at the world's latitude (from the plan);
  - the plan's mean temperature and precipitation per cell as the climatology;
  - a seasonal and daily cycle on top.
- **Weather:**
  - The storm schedule of `cw_sim_hydro::weather` moves under the climate. Events are sampled from the tunable distribution of PLAN §10.1: storms, cloudbursts, droughts, and snowmelt floods once snow exists.
  - Rain becomes a field over the window, not one number. The hydro reads it per cell: today it takes one rate, and task A extends the port.
  - Snow falls below 0 C and lies as a snow store per column. It melts into the hydro.
- **Closed water cycle (PLAN §5):** what leaves the window's surface and soil as evaporation and transpiration goes into the climate's humidity, and precipitation comes back out of it.
  - Exchange with the air outside the window is an explicit border flux, booked like the atmosphere's border.
  - The test: over a scripted year, evaporation plus transpiration plus import equals precipitation plus export plus the change of the stores, exactly in integer units.
- **Coupling to the atmosphere (M5):** the atmosphere's ambient air (`AmbientConfig`, the border reservoir) follows the climate cell's temperature and humidity instead of a constant. The demo option `--set ambient_sea_level_c` then becomes a climate override.
- **Coupling to the hydro:** rain and snowmelt in; evaporation out (the hydro has an `evaporated` term today, which becomes a flux into the climate).

### Soil (the soil grid of PLAN §3)

- **Resolution:** per hydro column, the existing hydro cells, so no new grid is needed for moisture.
- **Nutrients:** a few depth layers of nitrogen, phosphorus, potassium and organic matter, as integer masses.
- **Sources:** weathering of the rock and soil material (data rates), litter and dead plants (organic, then mineralised at a temperature- and moisture-dependent rate), ash from fires (the M5 `ash` material gives its composition).
- **Sinks:** plant uptake, and leaching with drainage water (concentration times the drained volume, which the hydro already counts).
- **Ledger:** nutrients are conserved exactly per element, across plants, soil, litter, ash and the drained export.

### Plants (new crate `cw_sim_plants`)

- **Data:** species in `assets/data/plants.ron`.
  - Tolerances: moisture, temperature, light and nutrients.
  - Growth rate, spread method (seed rain radius, runners), root depth, and the materials and masses a plant is made of and drops.
  - Example species: an oak-like tree, a conifer, a grass, the berry bush of M6, and a shrub.
  - No species is named in code.
- **Representation (decision 4):**
  - A population layer per hydro column. It holds biomass per species and an age class, and it does the growth, spread, competition, death and nutrient uptake cheaply on the CPU at a slow rate.
  - **Plus** a deterministic voxel materialisation of the larger plants. A tree of a given biomass is a trunk of wood voxels and a crown of foliage voxels, at stages, so it grows in steps you can see, and chopping it gives its real mass as M6 digging does.
  - Materialisation and dematerialisation are exact in mass: biomass in the layer equals voxel mass plus the rest. This is a small, local form of promotion and demotion, inside the window only.
- **Worldgen trees:** forest biomes get trees at their density, from the same species data.
  - This finally gives M5's fire and M6's wood a real source. The woodpile of the M6 demo goes away.
  - The recorded chunk hashes change.
- **Growth:** biomass grows by a light- and water-limited rate.
  - Light comes from the sun angle, cloud and canopy shading.
  - Water is the soil saturation from `cw_sim::SoilMoisture`.
  - Nutrients follow a Liebig minimum.
  - Each kg of growth takes its water and nutrients from the soil (books) and CO2 from the air. The CO2 goes through the atmosphere where the plant is in the atmosphere window, else into the climate's carbon store. The whole carbon book closes either way.
- **Fire:** burning voxels of a plant (M5 combustion) remove their mass from the plant. A burnt-out plant dies, and its ash feeds the soil.
- **Regrowth:** berry bushes regrow their fruit (M6's food is no longer finite).

### Roots, soil strength and erosion

- **Root cohesion:** roots add cohesion to soil voxels down to the root depth, in proportion to the root biomass.
  - Published through a port in `cw_sim`, like `SoilMoisture`.
  - Read by granular stability, so there are fewer slides on vegetated slopes, and by the hydro's critical shear stress, so vegetated ground erodes less.
  - Values from the root-reinforcement literature (cohesion of a few kPa), cited.
- **Deforestation:** removing the plants removes the cohesion over the root decay time (data). A storm then erodes the bare slope more than a forested control. That is the second half of the deliverable.
- **Transpiration:** plants draw soil water and give vapour to the climate (through the atmosphere where present), booked in both ledgers.

### Fast-forward

The valley greening over a season, at real time, is days of play.
- `cw_headless` gets a fast-forward of climate, hydro, soil and plants over a region. PLAN §10.1 names this for sleeping and pre-ageing.
- The demos run there and in the app at `sim_speed`.
- An in-app "sleep" is later (decision 5).

## Budgets and napkin bounds (to be refined in task A from measurements)

There is little room in the tick: walking measured 36 to 45 ms of 50 ms per tick in M6. M7a must stay inside about 5 ms per tick in total, and budgets below a design's floor change the design.

| Item | Bound (estimate) | Budget |
|---|---|---|
| Climate | 24 x 24 cells, about 50 flops per cell, every 20 ticks: about 0.1 µs per tick | 0.2 ms per tick (amortised) |
| Plant layer | 900 x 900 hydro columns, most bare; about 100 ns per vegetated column every 100 ticks: 0.3 to 1 ms per update, under 0.05 ms per tick amortised | 0.5 ms per tick (amortised), no spike over 5 ms |
| Materialisation | voxels of the trees that change stage: rare, tens to thousands of voxels | as a dig (task B of M6) |
| Root cohesion port | a byte per column, published with the moisture mirror | 0.05 ms per tick |
| Soil nutrients | with the plant layer | included above |

## Tasks (draft)

| Task | Branch | Depends on |
|---|---|---|
| A: climate grid, seasons, weather events, closed water cycle, hydro rain field and evaporation, atmosphere ambient coupling, ADR 0007 | `m7/climate` | `main` (merged) |
| R1-B: Option B look (crisp 4x4 quantized 2.5 cm sub-voxels, macro variation, richer lighting, far-mountain & water polish) + headless GPU timer | `m7/look-b` | `main` |
| S: sim headroom prep: canopy-safe 2D hydro heightfield + CPU/GPU sim overlap | `m7/sim-headroom` | `main` |
| L: the flora and fauna lab (decision 9): a fast-loading scene, RON/WGSL hot reload, fast time, side-by-side species, camera presets and screenshots | `m7/lab` | A |
| R2: prototype of render-only micro-voxels for plants, measured (decision 7) | `m7/micro-voxels` | L |
| B: soil nutrients grid and ledger, `plants.ron`, the plant population layer (growth, spread, competition, death, uptake), transpiration | `m7/plants` | A, S, and L (plants are tuned in the lab first) |
| C: worldgen trees, voxel materialisation of plants (stages, exact mass), chopping, fire on plants, bush regrowth | `m7/trees` | B |
| D: root cohesion port, granular and hydro reading it, deforestation decay | `m7/roots` | B |
| E: fast-forward, demos (valley greening; deforested against forested slope in a storm; a year of the water cycle), acceptance | `m7/demos` | all |

## Acceptance (draft)

- **Closed water cycle:** exact over a scripted year in the window, including the border flux.
- **Seasons:** temperature, snow and growth follow them. Rivers freeze in winter (M5 phase changes) where the climate gets cold enough.
- **Greening:** a valley greens after rain. Vegetated cover rises measurably over a fast-forwarded season after a wet spell against a dry control, with screenshots.
- **Erosion:** a deforested slope erodes measurably more than a forested control in the same storm, and the difference comes from the root cohesion.
- **Trees and plants are real material:** chopping a tree gives its real mass, fire burns it, and ash feeds the soil.
- **Ledgers:** carbon, nutrients and water are exact across plants, soil, air and climate.
- **Budgets:** met as measured in the window, against the napkin bounds.

## Decisions (user, 2026-11-29)

1. **Split:** M7 is split into M7a (climate and plants) and M7b (animals).
2. **Reach:** window first. Living state stays inside the simulated window; the far world keeps worldgen's vegetation map. Promotion and demotion of living state come later, with their own design doc.
3. **Plant time scale:** growth, nutrient cycling and seasons run at game time (physical rates times the day length factor, 36). The water and nutrients per kg grown stay physical, so the books close.
4. **Plant representation:** a population layer per hydro column (biomass per species, age class), plus voxel trees materialised in stages, exact in mass.
5. **Sleeping:** headless fast-forward only for now; an in-app sleep is later.
6. **Year length:** 120 days of 40 minutes (80 hours of play per year, a season about every 20 hours).

## Decisions (user, 2026-12-09)

7. **Detail below a voxel is for drawing only.** The simulation stays at 10 cm: a plant, grass or flower voxel is one voxel, with mass, water and fire. Finer detail is render-only, near the camera:
   - **R1, procedural surface detail** in the shader, per material (grain in rock, specks in soil, bark in wood). No memory cost; a small renderer task; any time.
   - **R2, render-only micro-voxels for plants:** within about 20 to 30 m, a grass, leaf or flower voxel is drawn as a 1 cm grid generated from its material and position (blades, leaves, petals), fading back to the 10 cm voxel further away. Nothing extra is stored. This is the target look for plants, but it is first a prototype (one meadow, measured against the frame budget) and then a decision.
   - Sprites or other non-voxel geometry are not used.
   - Consequence for plants: grass, leaves, flowers and wood are their own materials, not one generic "foliage", so the renderer can give each its own detail.
8. **What "looks right" means:** the bar is the placement and geometric accuracy of hand-built open-world maps (the user's references: GTA 6 and Far Cry; procedural: the better Minecraft worldgen mods). Plants grow where they would really grow, in real mixtures of species, and landforms have believable shapes for their rock and history. That is a worldgen and simulation goal, not a texture goal. The surface look (realism or stylisation of colours and materials) is not decided yet; the user's first instinct is realism. Nights are pitch black (light comes from fires and other sources, the moon and stars). A minimal HUD is an option, to be revisited.
9. **A flora and fauna lab before any plant work.** Before task B, a separate mode or environment for fast iteration on plants (and later animals): a small scene that loads fast, plant data reloaded without restarting, time that can be run fast, species placed and compared side by side, and fixed camera views for screenshots. Plants are tuned there with the user's feedback before they go into the world.

## Decisions (user, 2026-12-12)

10. **Surface look direction: Option B (crisp quantized 2.5 cm sub-voxels + richer lighting).** Smooth Perlin/value-noise surface detail (the original `m7/surface-detail` branch) was dropped after side-by-side comparison. Instead, full-detail terrain uses clean low-frequency macro variation, softened 10 cm riser AO, warmer sun / cooler sky bounce + PBR-lite specular + aerial perspective, and a crisp discrete `4x4` (2.5 cm) quantized micro-texel grid per voxel face that fades cleanly with distance. This stays visually consistent with 10 cm voxel geometry and with R2's micro-voxel plants.

## Task A outcome (branch `m7/climate`)

Climate grid, seasons, weather events, the closed water cycle, the hydro's rain and evaporation as fields, the atmosphere's ambient air, the debug window and the save. ADR 0007 records the architecture; read it first.

### Built

- **`cw_sim_climate`** (new crate, depends on `cw_core`, `cw_sim`, `cw_voxel`; nothing above it): `Climate` (a `Subsystem`, name `climate`, register before hydro and atmosphere) and `ClimateHandle`. Grid of blocks of 32 x 32 hydro cells (12.8 m) with air temperature, vapour, cloud, snow, rain/snow rate; driven by the sun (declination from the day of the year, elevation from the hour and the latitude), the plan's annual mean temperature and precipitation per block through the `Climatology` trait, a seasonal cycle (amplitude by latitude, lag of the warmest day, opposite in the south) and a daily cycle damped by cloud. Weather events (storms from the old schedule with the same draws, cloudbursts, droughts) with place and shape; the debug "start a storm" kept (it goes hydro handle, port, climate). Snow (a ramp from -0.5 C to +1.5 C) as a store per block that melts at a degree-day rate (game time) into the hydro. Integer water ledger. State save (`state.rs`), HUD snapshot (`handle.rs`).
- **`cw_sim::climate`**: `ClimatePort` and its types (see the ADR).
- **`cw_sim_hydro`**: rain, snowmelt and evaporation demand per block from the port (`Hydro::set_climate`), window snapped to 16 cells, the window posted to the port, rain and evaporation really delivered posted per block from per-tile GPU counters (no new readback). `weather.rs` moved to `cw_sim_climate` (the hydro re-exports `Weather`, `Storm`, `WeatherConfig` and uses them without a climate). Shader: binding 16 and the field lookup in `source_cell`.
- **`cw_sim_atmos`**: the ambient air follows the climate (`Atmos::set_climate`, `Ambient::set_conditions`); the recent-ambient band for the store; stats of the ambient.
- **`cw_app`**: `sim_climate.rs` (plan climatology, creation, `--set climate_off|climate_day|climate_hour|climate_map`, the debug section with the climate at the player and a block map, save), `ambient_sea_level_c` now sets a constant climate, the climate registered before the hydro and the atmosphere in `app.rs`, saved with the world.
- **Data**: `assets/data/climate.ron` (values with sources or marked "check").
- Docs: ADR 0007, READMEs of `cw_sim_climate` (new), `cw_sim`, `cw_sim_hydro`, `cw_sim_atmos`, `cw_app`.

### Tests

Required tests and where they are:

| Required | Test |
|---|---|
| Closed water cycle exact over a scripted year, with the border flux | `cw_sim_climate/tests/climate.rs::closed_water_cycle_is_exact_over_a_scripted_year`: a stand-in hydro with a tank per block that dithers the rain like the GPU does; one game year is 5.76 M ticks; the window scrolls by a block and a half in the middle; `check_ledger` every 20 000 ticks and at the end; the identity of the task in integers; the stand-in's own books. Also `the_climate_alone_closes_its_books_too`. With the real hydro: `cw_sim_hydro/tests/climate.rs` (`climate.to_hydro == hydro.rain_hu` exactly). |
| Seasons: temperature follows the cycle (amplitude and phase from data) and the daily cycle | `temperature_follows_the_seasonal_and_the_daily_cycle` (a year of daily means: amplitude and mean within 0.8 K of the data, warmest day within 3 days, the daily amplitude and the warmest hour), `the_southern_hemisphere_has_opposite_seasons` |
| Determinism | `same_seed_same_climate` (hash of the state, the ledger and the delivered water; another seed differs), `events::tests::schedule_is_deterministic_and_ordered`, the state round trip |
| The hydro gets the rain field (storm over half the window rains on that half) | `a_storm_over_half_the_window_rains_on_that_half` (the field, and the depth that fell within 5 % of the analytic depth), and on the real hydro `cw_sim_hydro/tests/climate.rs::a_storm_over_half_the_window_rains_on_that_half_and_the_books_agree` and `climate_field.rs` (GPU: rain per block and per 16 x 16 tile) |
| The atmosphere's ambient follows the climate (cold night) | `cw_sim_atmos/tests/climate.rs::a_cold_night_lowers_the_ambient_air` (a real `Climate` and `Atmos` in one `Sim`: ambient at 14:00 against 03:00, the air ledger stays exact and the store stays small while the window moves) and `the_ambient_air_follows_a_cold_night` (port level) |
| Snow accumulates below 0 C and melts into the hydro, water conserved | `snow_accumulates_in_the_cold_and_melts_into_the_hydro` (a storm in a -8 C constant climate is all snow, exactly the imported amount; after the thaw the hydro received what melted; the stand-in's books close) |

More: cloudburst footprint, drought, transpiration booking, state round trip and damaged file, the event schedule equals the old storm schedule, the Magnus constants equal the water material's, sun geometry (solstice elevations), the background drizzle without events stays below 100 mm per game year in four climates, and the GPU per-tile counters add up to the totals (checked every hydro tick as a ledger violation).

### Measured against the napkin bounds (CLAUDE.md)

- **Grid**: the spec's napkin (24 x 24 cells, 50 flops, every 20 ticks: 0.1 us per tick) counted flops for 576 cells of 16 m. The real grid has 900 blocks (the 960-cell window) and about 6 transcendental calls per block (two `exp` for the saturation column, the evaporation `exp`, `cos` and `sin` of the clock, `pow` of the cloud), so the napkin is 70 to 90 ns per block: **4 to 5 us per tick; measured 3.6 us per tick amortised (71.6 us per update of 900 blocks)** with `bench_update_cost` (single thread), against the budget of 0.2 ms per tick: 55 times under it.
- **Hydro, source field**: napkin +0.04 ms per tick (one 8-byte read per source cell, 921 600 cells at 200 GB/s) plus 29 KB of readback. Interleaved pairs (A uniform, B field; 7 pairs, 960 cells, 60 ticks each, `bench_field_cost`): median difference -0.11 ms per tick wall and -0.07 ms in the sources pass, scatter of the pairs +-1 ms and +-0.15 ms: **not measurable against the noise** (the machine was shared with other sessions). CPU side per tick (not timed separately): summing 3600 tiles into blocks, the mean rain over the window and a lock on the port, about 15 us by count.
- **No new synchronous GPU readback**: the per-tile counters live in the buffer that the hydro already reads back every tick (one tick late). The field upload is a `write_buffer` of at most 4 KB every 20 ticks.
- A game year of a 900-block window costs 5.76 M x 3.6 us = 21 s on one thread (for fast-forward).

### Numbers from the scripted year (seed 11, default data, uniform climate 283 K, 800 mm, 45 N, 4 blocks)

Rain 742 mm, evaporation 5 mm (physical rates: 3 mm per real day, a game year is 3.3 real days), vapour imported 334 mm and exported 322 mm, event convergence 761 mm (some of it snow), entered 37 mm and exited 23 mm when the window scrolled. Without events the same year gives 0 to 34 mm of drizzle (wet climates only). The cycle of the window is carried by the border flux, not by its own evaporation: that follows from "physics stays physical" and a 40-minute day. `evaporation_time_scale` in `climate.ron` switches evaporation to game time (a decision for the reviewer; the books close either way).

### Decisions where the spec was silent or needed a local choice

1. **Own crate `cw_sim_climate`**, coupled through `cw_sim::ClimatePort` (ADR 0007, 1).
2. **Block size 12.8 m (32 cells), not 16 m**, and the **hydro window origin aligned to 16 cells** while a climate is attached, so that per-tile GPU counters can be added up per block and evaporation reaches the climate with no new readback (ADR 0007, 2). The window of the app scrolls in steps of 6.4 m instead of 3.2 m.
3. **Hydro window and climate grid are aligned, not resampled**: the grid is exactly the blocks the window touches; the climate follows the hydro window, and has its own window around the player when there is none.
4. **The hydro dithers; the climate books what really fell** (one tick late, per block), with an explicit `import_overdraft` for a store that the dither overdraws.
5. **Events are fed from outside** (import), not from the local vapour: a 384 m window holds 25 mm of vapour and a storm drops 45. The plan's precipitation sets the humidity of the place and scales the intensity of events (square root, 0.3 to 3); it is not a rain total.
6. **Snow store per block, uniform, over everything**, not per hydro column: per-column snow would need a per-cell GPU buffer or a CPU scatter of 900 000 cells; per block it is exact and rides the same field. The spec's "per-column snow store" is coarser than asked.
7. **The seasonal cycle comes from the data table (amplitude by latitude, lag), not integrated from the sun**; the sun drives insolation (evaporation demand, daily range with cloud, HUD) and the declination. A purely sun-driven seasonal cycle would not have "amplitude and phase from data".
8. **Latitude** is a data range (58 N to 32 N from the north to the south edge) because the plan has none; the plan's sea-level gradient (274 to 296 K) is consistent with it (check).
9. **Rain, evaporation, cloud conversion and the vapour exchange at physical rates; seasons, daily cycle, the anomalies' relaxation and snowmelt at game time** (ADR 0007, 4).
10. **The atmosphere's ambient is the window mean** of the climate (one temperature, one humidity), not per column.
11. **A recent-ambient band in the atmosphere's store test** (ADR 0007, 6): otherwise a moving ambient would store every cell that leaves the window.
12. **`ambient_sea_level_c` is a constant climate** (no seasons, no daily cycle, no event anomalies) so that the M5 and M6 demos behave as before.
13. **The hydro keeps the storm schedule without a climate** (moved to `cw_sim_climate`; `cw_sim_hydro` depends on that crate for it) instead of dropping it: headless tools and ten test files use `cfg.weather`.
14. **Climate start**: day 35 (just after the summer solstice of the north), 9:00; `--set climate_day/climate_hour` for demos. A saved world keeps its clock.

### Limits and stubs

- No wind, no cloud rendering, no rain shadow inside the window; storms are discs (smaller ones cover the 384 m window only partly).
- Snow is uniform per block over water and rock; no sublimation; rivers do not freeze yet (evaporation stops below 0 C, nothing else).
- The ambient vapour of the atmosphere is not in the climate's ledger (about 15 m3 in the default window); the atmosphere books its own border.
- Cells of a block that are blocked or not yet loaded get no rain; the climate keeps that water and commands it again.
- A hydro window that scrolls leaves the late flows of departed blocks as `import_late` / `export_late`: exact, not attributed.
- Not run: the app window (display asleep, no window benchmarks). The climate map and the HUD were compiled and reasoned about, not looked at; no headless run of the whole app with a climate was made either.

### Data values to check (`assets/data/climate.ron`, marked "check" there)

Latitude range of the world; annual amplitude table by latitude; warmest-day lag (0.1 year); daily amplitude (5 K) and warmest hour (14:00); cloud damping of the daily range; storm cooling (4 K), drought warming (2.5 K) and their relaxation (2 h); relative humidity of the outside air (0.35 to 0.85, 800 mm scale); vapour exchange time (30 min); cloud threshold (0.2 mm), conversion time (30 min) and full cover (1 mm); snow and rain temperature thresholds (-0.5 and +1.5 C); degree-day factor (3.5 mm/K/day, WMO range 2 to 6); evaporation reference (FAO-56), its temperature gain (6 %/K), night fraction and clear-sky transmittance; storm radius (4 km); cloudburst frequency (45 days), intensity (90 mm/h), duration (20 min) and radius (150 m); drought frequency (150 days), duration (15 days) and factors; wetness scale (800 mm).

### Hashes changed

None. Nothing in `cw_worldgen` was touched, and the hydro without a climate takes the unchanged uniform path of the shader.

### Review fix: the climate kept every chunk awake

Found in the window A/B of the review: with the climate the simulation ran at 0.55 to 0.87x (granular scan 34 ms against 9 ms on main). Cause: `Climate::tick` never settled the chunks woken for it, so no chunk ever slept for any subsystem and granular matter scanned all awake chunks every tick (see the end of ADR 0007). The suspected cause, drizzle or evaporation changing the soil saturation and defeating the scan memo, was measured and ruled out (`cw_sim_hydro/tests/moisture_churn.rs`: no changed saturation byte with or without the climate on a loam plateau with a pond; same signature churn from the pond surface in all runs). Fix: the climate settles `pending_chunks()` every tick. Headless measurement (`bench_granular_next_to_climate`, granular matter on a sand plane edited all over): granular 0.123 ms per tick without the climate, 0.099 ms with the fixed climate (8 chunks awake at the end in both), 0.517 ms and 200 chunks awake with the climate as first committed. Not changed: no quantisation of saturation and no intermittent drizzle were needed (options a and b of the review): they would not have changed anything measured. `scripts/check.sh` passed before the commit.

### Review fix 2: scroll hysteresis with the 16-cell alignment

The window A/B showed 0.79 to 0.85x for the first 20 to 30 s (hydro rescan 21 against 16 ms, 334 against 200 slow ticks). Not the step size (a steady walk scrolls 36 times with and without the climate) but the lost hysteresis: the origin quantum (16) equalled the scroll threshold (16), so a sway across a boundary moved the window back and forth. Measured headless (`scroll_cost.rs`, swaying walk): 58 scrolls without the climate, 130 with the first version, 36 after the fix; hydro CPU +20 % with the first version, equal or lower after. Other candidates (climate bookkeeping marking columns dirty, the field upload, the climate window) do not touch the rescan path: the steady walk shows identical scroll counts, slow ticks and CPU (2.78 s against 2.79 s over 1500 ticks). Fix: with a climate the scroll test uses the unquantised window centre (ADR 0007, review finding 2).

### Review fix 3: the atmosphere followed the ambient every second

The third A/B (hydro p50 28.5 against 20.5 ms, same rescan work, longer GPU waits) was the atmosphere, not the hydro: its GPU time rose from 0.43 to 1.83 ms per tick (awake tiles 166 to 1451 of 6000) because the ambient changed every second. The hydro GPU time and readback are identical with and without the climate. Fix: the ambient follows in steps of 1 K (`ambient_step_k`), after which the stack costs the same as without the climate (harness `cw_sim_atmos/tests/climate_cost.rs`, ignored; numbers in ADR 0007, review finding 3). Napkin for the per-tile counters themselves: 29 KB per tick in a readback buffer that already carried them (0 extra bytes).

### Review fix 4: the first window was built before the climate's ambient

Real-world bisection (table in ADR 0007, review finding 4): only the atmosphere following the climate cost anything. Its first window was built at the default ambient at tick 1, the climate's ambient arrived at tick 20 and was 9 K different: 3600 of 6000 tiles awake, 8 to 15 ms of GPU, a store of 400 000 cells; the hydro waited behind it. Fix: the atmosphere takes the climate's ambient before it builds its window. After the fix the all-on case matches `climate_off=1` (hydro p50 21.3 against 22.2 ms, 1.000x, `sim_ms_per_frame` 0.10 against 0.11). The `climate_*` diagnostic switches stay (app README) and the app logs an `atmosphere load` line every 10 s.


## Task E outcome (branch `m7/demos`): fast-forward, tree crowns, acceptance demos

Run 2026-12-12, seed 1, release build, `scripts/demo_m7a.sh water|greening|erosion|forest` (outputs in `target/demo/m7a/`, not in git: CSV, `summary.txt`, `run.log`, maps, screenshot). The three simulation demos are `cw_headless --m7-water-year | --m7-greening | --m7-erosion` (`tools/cw_headless/src/m7a.rs`, `--m7-quick` for the smoke variants).

### Tree crowns clipped at a chunk border: the cause was the streamer

The crowns that Task C saw cut flat were not cut by the generator. `PlanChunkSource` already added the tallest tree to its own "certainly air" test, but `cw_stream`'s `ColumnSurface::max_surface_m` (plan height plus 3.9 m) did not: chunks from `air_lo` up were marked loaded air without being generated, and a 9 to 12 m tree on a column whose ground is near a chunk top lost its crown above that line. Fix: `PlanChunkSource::max_tree_m()` and `max_surface_m = hi + MAX_MARGIN_M + max_tree_m()` in `cw_stream/src/surface.rs`. Regression test `cw_stream/tests/surface_tier.rs::chunks_above_the_air_line_hold_no_tree`: every chunk the streamer calls certainly air, in every other column of the 1536 m test world, generates empty. It fails without the fix (chunk (52,28,100) held a voxel above its air line) and passes with it. A statistical check in `cw_worldgen/tests/worldgen.rs` (`tree_crowns_are_not_truncated_at_chunk_boundaries`: crown tops at `y % 32 == 31` are not a spike against the other layers) passes, but it passed before the fix too, because the generator was never the culprit; the stream test is the real guard.

Shapes (`cw_worldgen/src/chunk/mod.rs::place_tree`): trees of 7 m or more get a 2 x 2 trunk foot for the lower third of the trunk (starting one voxel low to meet falling ground), tapering to 1 x 1; the crown is the same ellipsoid with a horizontal radius of 70 to 100 % per three-voxel layer plus one overlapping side lobe (half the radius, centred half a radius out, direction by layer group). All of it is a pure function of the tree's shape hash and the column offset, so crowns still match across chunk borders. A first version that jittered the radius per 2 x 2 patch left floating leaf islands (the structural test `generated_faces_ledges_and_overhangs_do_not_detach` caught them), hence the layer plus lobe form, which stays connected. The surface-sample hash changed (the underground one did not): now `0x39f0_097d_1572_ccaf`. Screenshot of the result: `target/demo/m7a/forest_fixed.png` (seed 1 world, camera 960,158,2018, yaw 90): round, lobed crowns, no flat tops. It shows the crowns only; the terrain around is the world's own.

### New API for the fast-forward

`PlantLayer::fell` / `fell_all` and `PlantsHandle::fell_all()` clear-fell stands (elements booked as `harvested`, roots turn into dead roots that decay); used to deforest a scene. Test `felling_a_forest_books_it_as_harvested_and_its_roots_decay`. Nothing else in the sim crates changed.

### How the demos compress time

The plants, snow melt and evaporation run at game time; rain, hydro, granular matter stay physical. The game day is 100 s (water year) or 120 s (greening) of simulated time instead of 2400 s, so a storm of minutes is a large part of a game day. Each demo prints its compression. Rain intensities are therefore a design choice of the demo (80 mm/h storms of 200 s every two game days in the greening demo), not a climate of the world.

### Demo 1: a scripted game year of the water cycle (`--m7-water-year`)

Hydro window of 64 cells (25.6 m) on a 3 % loam slope with a 20 x 20 cell meadow, climate (uniform 283 K, 45 N, start day 60), a 60 mm/h storm every ten game days (the three of days 90 to 110 fall as snow), 240 000 ticks = 120 game days.
- Seasons: daily mean air temperature 271.6 K to 294.0 K (swing 22.5 K); the meadow dies back in the winter (30 kg of living biomass on day 72, 3.8 kg on day 120) and regrows to 44.8 kg by day 180; snow peaks at 4.9 mm of water on day 105.4 and is gone at the end.
- Water (m3): rain 62.82, evaporated 11.78, transpired and debited from the soil 50.48 (the plants asked 50.47 at the last snapshot), drained 0.27, out of the border 26.18; the climate's border exchange (vapour and events) imported 2947.52 and exported 2920.96 (net 26.56), stores 26.01.
- Exactness: 21 invariant checks (climate ledger, hydro ledger, plants C N P K and water) clean. At all 200 sampled climate updates the climate's delivered rain, evaporation and transpiration equal the hydro's own totals after the previous tick, in integer HU; at the end the transpiration debit is equal, the rain and evaporation differences are 0 and the whole-system identity (climate stores + hydro grid = border flows) has residual 0.
- Verdict: **met** for the closed water cycle in the window and for the seasonal swing and snow accumulation and melt. Rivers do not freeze (Task A limit); not shown here.
- Not independent of the model: the first version of the final check compared the ledgers at an arbitrary tick and found 0.1 to 0.2 % of the rain "missing": that was water the hydro had posted and the climate books at its next update (up to 20 ticks). Comparing at the climate's update tick closes it exactly; the check does that now.

### Demo 2: valley greening, wet against dry (`--m7-greening`)

A 51.2 m bare loam valley floor (0.2 m of loam on granite in a closed bowl; saturation 0.3 at the start), a strip of founder grass (30 g per 0.16 m2 cell, a young sward at 23 % of capacity) and flowers (4 g, one cell in five), 8 bushes and 4 young oaks, plants with voxel stands, 60 game days of 120 s. Wet: an 80 mm/h storm of 200 s every two game days (176.9 m3 in the season); dry control: none (the rain field delivers 0.35 m3 by itself).

Tuning (M7a polish, `plants.ron`, `m7a.rs`): `soil.maturity_fraction` 0.25 to 0.15 (a stand seeds above 15 % of its carrying capacity; 0.10 made a single wet column of `wet_soil_grows_more_than_dry` give up too much mass to seed and fail that test), `meadow_grass.moisture_min` 0.15 to 0.10, `wildflower.moisture_min` 0.20 to 0.15, founder grass 20 to 30 g. Seed rates and radii are unchanged. The demo's acceptance now also requires the wet valley to hold more than 20 % more vegetated columns than the dry one.

| | wet (before tuning) | wet | dry (before tuning) | dry |
|---|---|---|---|---|
| living biomass at the end | 11.08 kg | 10.59 kg | 1.52 kg | 1.87 kg |
| vegetated columns | 524 | 839 | 524 | 671 |
| plant voxels | 374 | 374 | 0 | 0 |
| cover (top voxel is a plant) | 0.14 % | 0.14 % | 0 % | 0 % |
| ledger checks / violations | 19 / 0 | 19 / 0 | 19 / 0 | 19 / 0 |

Start (after tuning): 16.1 kg, 512 plant voxels, 524 vegetated columns, 0.20 % cover in both (the "before tuning" start was 10.4 kg). Wet over dry: biomass x5.67, vegetated columns x1.25. Verdict: **met.** The wet valley colonises bare soil: vegetated columns grow from the 524 of the founder strip to 839 (+60 %), steadily over the season (625 at day 11, 786 at day 41), while the dry control reaches 671 and dies back to 12 % of its biomass. Caveats, not hidden: (1) the dry control also gains columns (+28 %): the founders seed in the first days, before the dry soil has thinned them below the seeding share, and a seedling that dies back keeps its column while any biomass is left; the wet-over-dry margin is the extra seeding of stands that stay mature. (2) The wet valley still loses founders early (16.1 kg to 10.5 kg at day 51, then flat): the soil nitrogen the founders take is not replaced at this rate, so biomass is below the start while the area grows. (3) Cover by the voxel top view stays 0.14 % (the new columns hold seedlings too small to have voxels yet). The maps (`{wet,dry}_{before,after}.png`) are top-down albedo maps of the voxel world; the numbers are the evidence. Release run, 547 s wall.

### Demo 3: forested against deforested slope, same storm (`--m7-erosion`)

A V-shaped loam gully (51.2 m, floor falling 15 % to the east, sides 30 %, loam 1.2 m on granite), hydro with erosion and granular matter, plants as stands without voxel crowns (the hydro still takes crown tops as ground, see STATUS), then a 120 mm/h storm of 20 minutes and 5 minutes of recession. Three runs: forested (stands at 60 to 80 % of capacity of oak, shrub and grass, mean root cohesion 13.7 kPa), deforested (`fell_all`, then 240 game days = four root decay times, 0.3 kPa left) and a control: the same forest with its cohesion not connected to the hydro and granular matter.

| | roots (Pa) | bed removed (voxels) | net soil loss (m3) | out of the border (m3) | wedge failures |
|---|---|---|---|---|---|
| forested | 13 736 | 1 303 | 1.265 | 1.285 | 0 |
| deforested | 300 | 2 224 | 2.094 | 2.119 | 0 |
| forest without root cohesion | 13 736 | 2 233 | 2.101 | 2.133 | 0 |

The deforested slope loses x1.66 the soil of the forested one (x1.71 in bed voxels), and the forest with the roots switched off loses x1.00 of the deforested slope: the difference is the root cohesion (through the critical shear stress in the hydro; no slope failed in any run). Sediment books exact per channel against the voxel census; water, sediment and plants ledgers: 0 violations. Verdict: **met.** Limits: a gully with concentrated flow, because sheet flow on a loam hillside eroded nothing (0 voxels in a first, planar scene), which is itself the measured effect of the loam's 12 Pa critical shear; the roots decay during the storm too (the plants run at the fast clock); trees are stands, not voxels.

### Acceptance outcome (M7a)

| Sentence | Verdict | Evidence |
|---|---|---|
| Closed water cycle exact over a scripted year, border flux included | met | demo 1 |
| Seasons: temperature, snow and growth follow them; rivers freeze | partly met | temperature swing and snow met; growth follows the seasons: the meadow's living biomass falls from 30 kg (day 72) to 3.8 kg at the coldest (day 120) and regrows to 44.8 kg by day 180 (CSV); rivers do not freeze (Task A limit) |
| Greening: vegetated cover rises measurably against a dry control | met (polish) | demo 2: vegetated columns 524 to 839 wet against 671 dry, biomass x5.67; voxel cover of the seedlings not yet visible |
| Erosion: deforested slope erodes more, the difference is the roots | met | demo 3 and the root-blind control |
| Trees and plants are real material (chop, fire, ash) | met in Task C tests; not re-run here | `cw_sim_plants/tests/materialize.rs` |
| Ledgers exact across plants, soil, air and climate | met in the window | all three demos, every check; the atmosphere's own books are not in these scenes |
| Budgets | not re-measured here | Task B and D benchmarks stand; the water-year rig ran at 1.8 ms per tick with hydro, climate and plants on a 25.6 m window |

### Found on the way

- The hydro publishes its soil moisture mirror (which the plants and granular matter read) only when the sediment bed is on (`collect_sediment` returns early otherwise). A hydro with `erosion: false` gives the plants no moisture. The app always has it on; the demos turn it on.
- The soil store has no evaporation or root uptake except through the plants' debit, so a soil only dries by drainage above field capacity.
- Loam under 100 mm/h infiltrates 11 mm/h (K 3e-6 m/s); the rest runs off. A flat bowl keeps it on the map.


## M7a polish (branch `m7a/polish`)

- **Conifers:** the boreal biome's trees have `shape: Conifer`: a cone of 6-layer whorls from 30 % of the height to a one-voxel tip, per-whorl width from the tree's shape hash, solid trunk axis (connected, chunk-border safe). Broadleaf stays the default. Surface hash re-recorded `0xcb13_311f_714c_8439`. Screenshot `target/m7a_polish/boreal_conifers.png` (seed 1, camera 1030,102,580, yaw 90, pitch -6: the Task E camera 960,158,2018 is not boreal).
- **`cw_ui`:** new crate (egui only) with the formatting helpers, `stat_row`, `bar_gauge`, `ledger_badge`, `section_header` and the Lab window (`LabPanelState` / `LabPanelOutput`); `cw_app/src/lab.rs` uses it.
- **Greening tuning:** see Demo 2.
