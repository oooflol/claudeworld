# ADR 0007: The climate: its own crate, a port, blocks aligned to the hydro window

Status: accepted (2026-11-29, M7a task A).

## Context

M7a wants seasons, weather and a closed water cycle inside the simulated window (PLAN section 5, subsystem 8; `docs/milestones/M7a.md`, "Climate"). Three things already exist that the climate has to couple to:

- The hydro window (ADR 0003): 0.4 m cells on the GPU, rain as one number per tick (`rain_um` uniform), a constant evaporation, a storm schedule inside `cw_sim_hydro::weather`. Its counters (`rain_hu`, `evaporated_hu`) are read back every tick, one tick late, as the sums of per-tile partials.
- The atmosphere (ADR 0005): its border reservoir (`Ambient`) is a fixed standard atmosphere, and cells that leave the window are stored unless they equal that ambient.
- The ports of `cw_sim` (`CouplingPort`, `AirPort`, `SoilMoisture`): mailboxes that let two subsystem crates talk without depending on each other.

Open questions of the spec that this ADR settles: where the climate lives, how its grid is aligned to the hydro window, how evaporation reaches the climate without a new GPU readback, what "closed" means with an open window, and how the atmosphere follows without filling its store.

## Decision

### 1. A new crate `cw_sim_climate`, coupled through a port in `cw_sim`

`cw_sim_climate` depends on `cw_core`, `cw_sim` and `cw_voxel` (for the `Subsystem` trait) and on neither the hydro nor the atmosphere. `cw_sim::climate` holds the port (`ClimatePort`) and its plain-data types (`SourceField`, `BlockFlow`, `ClimateWindow`, `AmbientAir`, `StormRequest`), like `coupling` and `body`. The hydro and the atmosphere depend on `cw_sim` only for this. The one exception is that `cw_sim_hydro` depends on `cw_sim_climate` for the storm schedule (`Weather`, `Storm`, `WeatherConfig`), which moved from the hydro into the climate crate ("the storm schedule moves under the climate") and which the hydro keeps using alone when it runs without a climate (`cw_headless`, the many hydro tests). The climate is the lower crate of that pair: it does not know the hydro.

The place-dependent annual means (temperature, precipitation, latitude, ground height) come through a trait, `Climatology`, implemented in the app on `WorldPlan` (`cw_app::sim_climate::PlanClimatology`), so the climate does not depend on `cw_worldgen`.

### 2. The grid is made of blocks of 32 x 32 hydro cells (12.8 m), and the hydro window is aligned to 16 cells

PLAN section 3 says "about 16 m". 16 m is 40 hydro cells, which does not divide the GPU tiles (16 cells) and so cannot be summed from the per-tile partials the GPU already reads back. A block of 32 cells (12.8 m, 4 chunks) is two tiles and a multiple of the chunk. While a climate is attached the hydro window origin is snapped to multiples of **16** cells (instead of 8) so that no 16 x 16 tile of the window ever straddles two blocks (`cw_sim::climate::WINDOW_ALIGN_CELLS`). The window covers `n/32` or `n/32 + 1` blocks per axis; the grid is exactly the blocks the window touches.

**Rain and evaporation as fields.** The climate publishes, per block, the expected rain-and-snowmelt and the evaporation demand in um per tick (`SourceField`). The hydro lays it out for its current origin (a local grid of blocks plus the offset of local cell 0 inside the first block) and uploads it to a small storage buffer (binding 16, at most `(n/32 + 2)^2` entries of 8 bytes) when the field or the origin changes. The `sources` kernel reads `fld[(oz + lz) / 32 * stride + (ox + lx) / 32]` instead of the uniform rates when `field_stride != 0`; without a field the uniform path is untouched, so every hydro run without a climate is bit-identical to before.

**Evaporation needs no new readback.** The `sources` kernel already writes per-tile partial sums of rain, evaporation, drainage and infiltration; `finish` summed them over all tiles. With a field it now also returns them per tile (`TickOutput::tile_sources`, 2 words per tile, 29 KB for 960 cells). A tile lies inside one block, so the hydro adds the tiles per block and posts `BlockFlow { block, liquid_hu, evaporated_hu, transpired_hu }` to the port. These are the integers the GPU really delivered and took (the rain is dithered per cell), one tick late like all hydro counters, with no new synchronisation point. A check that the tiles add up to the totals runs every tick (a ledger violation otherwise).

### 3. The climate state is integer water in HU, and the ledger is exact

Per block the climate keeps `vapour`, `cloud` and `snow` (snow water equivalent) as `i64` HU (1 um over one 0.4 m cell, 1.6e-7 m3; 1 mm over a block is 1 024 000 HU). Every transfer is computed once as an integer and applied to both sides:

- vapour relaxes towards the outside air (the border flux, booked as `import_relax` / `export_relax`), condenses to cloud above saturation (Magnus, scale height 2 km: a saturated column at 15 C holds 20 to 25 mm) and cloud evaporates back;
- cloud above a threshold rains out slowly (Kessler-style autoconversion); snow goes straight to the snow store, rain is commanded to the hydro through the field and **debited when it falls**, from the actual flow of the hydro (so the dither of the hydro never creates or destroys water; an overdraw of a store by the dither is taken as an explicit `import_overdraft`);
- storms and cloudbursts are fed from outside their cell (the moisture convergence that feeds a real storm: a window of 384 m holds 25 mm of vapour and a storm brings 45): their rain is the `import_event` flux, their snow is added to the snow store as exact integers with a carried fraction;
- snow melts at the degree-day rate into the field (the hydro delivers it as part of the liquid input) and is debited the same way;
- evaporation and transpiration flows add to the vapour; a block that left the window books what arrives late as import/export (`import_late`, `export_late`); blocks that enter bring their initial vapour (`entered`), blocks that leave take their stores with them (`exited`).

The identity, checked in tests every 20 000 ticks over a scripted year and at the end, and by `Climate::check_ledger` / `Subsystem::invariants`: `vapour + cloud + snow = evaporated + transpired + import_relax + import_event + import_overdraft + import_late + entered - to_hydro - export_relax - export_late - exited`. `to_hydro` equals the rain the hydro ledger counts (tested exactly, after the last flows land).

Without a hydro attached the climate settles its own flows (what it commanded, rounded with a carried fraction), so the identity holds there too. Transpiration (task B of M7a) posts `transpired_hu` through the same `BlockFlow`; `Climate::book_transpiration` is the entry for a caller that took the water from a soil store.

### 4. Time scales

The climate clock is its own tick count (saved with the state), starting at a configured day and hour. Seasons, the daily cycle, the anomalies' relaxation and **snowmelt (degree-day factor per game day)** run at game time (`86400 / day_length_s` = 36 faster than a physical day); rain, cloud conversion, evaporation and the exchange of vapour with the outside run at physical rates. Evaporation is therefore about 10 mm per game year (3 mm per real day, a game year is 80 hours) against hundreds of millimetres of rain, and the water cycle of the window is carried by the border flux. This is a design decision to review: `evaporation_time_scale` in `climate.ron` (1 = physical, 36 = game time) switches it without code changes, and the books close either way.

### 5. Events

`EventSchedule` draws storms (the old schedule, same stream, same draws), cloudbursts (short, intense, local) and droughts (long; drier air, higher evaporation demand, warmer, less rain from events) deterministically from the world seed. An event has a footprint in world metres (everywhere, a soft-edged disc, a rectangle) and a sin^2 hyetograph. A scheduled event is placed relative to the window when it starts (so a cloudburst is likely to be seen) and the place is saved. The intensity at a block scales with the wetness of the place (plan precipitation over a reference, to the power one half, limited to 0.3 .. 3). A storm, a cloudburst and a drought cool or warm the air (an anomaly that relaxes in two hours). The debug "Storm now" request goes through the hydro handle to the port to the climate.

### 6. The atmosphere follows the climate

The climate publishes `AmbientAir { sea_level_temperature_k, relative_humidity }`: the mean over the blocks of the air temperature reduced to sea level with the lapse rate of the data, and the vapour over the saturation column. Once a second the atmosphere reads it, calls `Ambient::set_conditions` (the sea-level temperature and the mole fraction of the vapour species, `RH p_sat(T) / p_sea` with the Magnus curve of the water material; the other species keep their proportions) and uploads the ambient table. The atmosphere's own ledger counts everything that crosses its border; the vapour of its ambient is **not** booked in the climate's water ledger (documented limit: about 15 m3 of vapour in the default atmosphere window).

Following a changing ambient would make every cell that leaves the window "non-ambient" (the air of the window lags the border by minutes) and fill the store of out-of-window cells. The atmosphere therefore keeps the coolest and the warmest sea-level temperature of the last five minutes and counts air that lies between the ambient states of that band as ambient (`differs_from_ambient`); the books stay exact because a leaving state is booked as exported with its real values either way. The demo option `ambient_sea_level_c` becomes a climate override: a constant climate (no seasons, no daily cycle, no anomalies) with that temperature at sea level.

### 7. Save

`climate_state.bin` next to the world: a magic, a format version (1), the clock, the window, the state of every block, the ledger, events started by hand and the places of placed events. Versions up to the current one are read; the file is written atomically at the autosave interval (1200 ticks), on request and at exit. A world without the file (made before the climate) starts a fresh climate at the configured day; a damaged file is an error at load, not a panic.

## Consequences

- One field upload per climate update (20 ticks) and one 29 KB per-tile readback per tick that is part of the existing readback buffer: no new synchronisation. Measured and napkin costs are in `docs/milestones/M7a.md` ("Task A outcome").
- The hydro window of the app now scrolls in steps of 16 cells (6.4 m) instead of 8 when a climate is attached.
- The hydro without a climate is unchanged (same shaders path, same hashes).
- The plants of task B add a transpiration flow to `BlockFlow` and a vegetation-dependent evaporation if they want one; the ground temperature of the soil is not modelled by the climate (the atmosphere's heat pass gives the ground the ambient temperature of its height when it enters).

## Limits and open points

- Spatially the climate is coarse: one air state per 12.8 m block, no wind, no orographic effects inside the window (the plan's precipitation sets the wetness and humidity of the place, not the rain of the day).
- Snow lies as a uniform depth per block, also over water and rock; melting and sublimation do not depend on slope, aspect or canopy. It melts into the hydro as rain does.
- Rivers do not freeze yet: the climate gives the air temperature but no ice cover (M5 phase changes act on voxels; the hydro surface has no ice). Evaporation stops below 0 C.
- Cloud cover is a function of the cloud store; there is no cloud rendering, only a reduction of sunlight and of the daily temperature range.
- The values in `assets/data/climate.ron` marked "check" are plausible, not sourced.

## Review finding: a subsystem must settle the chunks woken for it

The first version of the climate never called `ctx.settle` (it reads no voxels, so it thought it had nothing to settle). The scheduler sleeps a chunk only when **every** subsystem has settled it, so every chunk that anything woke stayed awake for ever, and granular matter scanned (or memo-checked) all of them every tick: in a window run the granular scan cost 34 ms per tick against 9 ms on main and the simulation ran at 0.55 to 0.87x. The first diagnosis (tiny changes of soil saturation invalidating the scan memo through `columns_signature`) was measured and **not** the cause: `tests/moisture_churn.rs` (ignored, 26 s) counts the changed saturation bytes and moisture signatures per publish on a loam plateau with a pond, with and without the climate: 0 bytes changed with and without it, and the same 0.1 to 0.5 % of the signatures (pond surface) in all four runs. The climate does not churn the moisture (its rain is zero away from events, its evaporation acts only on surface water as before).

Fix: `Climate::tick` settles `ctx.pending_chunks()`. Test `the_climate_does_not_keep_chunks_awake` (16 chunks stayed awake before) and the headless benchmark `bench_granular_next_to_climate` (sand edited over a 10 x 10 chunk plane, 400 ticks, granular next to the climate): no climate 0.123 ms granular per tick and 8 chunks awake at the end; climate 0.099 ms and 8; the unfixed climate 0.517 ms and 200 chunks awake (4 to 5 times the cost). Rule for every new subsystem: settle what you were woken for, even if you do nothing with it.

## Review finding 2: the 16-cell alignment needs its own hysteresis

The first version snapped the origin to 16 cells and kept the old test `|want - origin| >= 16` on the snapped values. With a quantum equal to the hysteresis the window follows every sway across a step boundary: it moves back as soon as the player does. In the window A/B this showed as 334 against 200 slow hydro ticks (rescan 21 against 16 ms) while the walk streamed new ground. Headless measurement (`cw_sim_hydro/tests/scroll_cost.rs`, ignored: a loam plateau of 410 m, window 256 cells, 1500 ticks): a steady walk scrolls 36 times with and without the climate (so the step size itself, 16 against 8 cells, costs nothing: the hydro moves in steps of at least 16 cells either way), a walk that sways by 3 m scrolls 58 times without the climate and **130 times with the first version** (hydro CPU +20 %, slow ticks 129 against 57). Fix: with a climate the distance is measured on the unquantised centre (`|raw - origin| >= 16`), the new origin is still snapped down to 16; the sway case then scrolls 36 times, fewer than without the climate. Trade-off kept from the decision above: the origin still moves in multiples of 16 cells (so tiles lie in one block) and the window lags the player by up to 16 cells (6.4 m), like before (up to 16 plus the 8-cell quantum); the alternative of resampling the field to an unaligned origin would need per-cell block lookups in the readback (the per-tile sums could not be assigned to blocks) and was not taken.

## Review finding 3: the ambient must follow in steps

After the first two fixes the window A/B still showed the hydro 8 ms slower per tick (p50 28.5 against 20.5 ms) and the sections that wait on GPU readbacks longer, with the same rescan work. The hydro itself is not slower: its GPU time with and without a climate is identical (0.53 against 0.55 ms per tick on a 256-cell window, `scroll_cost.rs`), the source field costs nothing measurable (`bench_field_cost`) and the readback is the same size (the per-tile source partials were already in it; the counters add no bytes). The cost is the **atmosphere**: following the climate's ambient every second sends a pressure wave in from the window border every second (hydrostatic pressure at height depends on the sea-level temperature) and keeps tiles awake. `cw_sim_atmos/tests/climate_cost.rs` (ignored; granular, hydro 480 cells and atmosphere 160 x 120 x 160 on a walk over a plateau with ponds, 900 ticks, interleaved with and without the climate) measured: atmosphere GPU 0.43 ms without the climate, **1.83 ms with the ambient following every second** (awake tiles 166 of 6000 against 1451, CPU of the atmosphere 2.0 against 3.8 ms); the GPU queue the hydro waits behind is longer. Napkin: a smooth change of 0.016 K/s changes the pressure at 100 m by 0.06 Pa per second, under the dead band of 0.1 Pa per face, so it accumulates and trips whole tiles in turn; a step lets the air settle between steps.

Fix: `AtmosConfig::ambient_step_k` (default 1 K): the ambient follows the climate when its sea-level temperature differs from the applied one by at least that much (the humidity follows with it). Measured with the same harness: step 0 K 1.83 ms GPU (atmosphere), 0.25 K 0.92, 0.5 K 0.51, **1 K 0.40-0.42 ms, equal to no climate** (awake tiles 166 of 6000, total CPU of the stack 3.5 ms in both). The cost of a step is that the ambient lags the climate by up to 1 K; the store test of the recent ambient band is unchanged. The hydro GPU time then equals the one without the climate (0.88 to 0.94 against 0.93 to 1.0 ms).

## Review finding 4: the first window was built before the climate's ambient arrived

The A/B after the step fix still showed the hydro p50 at 28 ms against 20 ms and `sim_ms_per_frame` 1.0 against 0.1. Bisection in the real world (a copy of `play_water`, `player_walk_90s.txt`, 70 s span, AC power, instance check before every run; the first rounds were taken on low battery and are discarded). Hydro p50 in ms, speed in x, `sim_ms_per_frame`:

| Case (one climate coupling off) | hydro p50 | speed | sim_ms/frame |
|---|---|---|---|
| `climate_off=1` | 21.7 to 22.2 | 0.997 to 1.000 | 0.10 |
| all on (before the fix) | 28 to 31.6 | 0.93 | 0.57 |
| `climate_idle=1` (registered, does nothing) | 21.6 | 0.996 | 0.11 |
| `climate_hydro=0` (hydro not coupled at all) | 30.1 | 0.933 | 0.39 |
| `climate_field=0`, `climate_flows=0`, `climate_align=0`, `climate_window=0` | 30.8 to 31.3 | 0.923 to 0.929 | 0.36 to 0.42 |
| `climate_atmos=0` (atmosphere does not follow) | 21.6 to 22.8 | 0.994 to 0.996 | 0.08 to 0.09 |
| all on, after the fix | 21.3 | 1.000 | 0.10 |

(The runs of the first cut that were taken on mains power: `climate_off`, `climate_atmos=0` and the all-on case agree with the table; the other rows were read before the battery pause and are shown for the pattern only.) Every hydro-side coupling is innocent; only the atmosphere following the climate costs, and it costs GPU time that the hydro's synchronous readbacks queue behind, which the CPU time of the atmosphere (1.0 ms either way) hides. A new `atmosphere load` log line (every 10 s: awake tiles, heat tiles, GPU ms, store cells, ambient) showed it: **3600 of 6000 tiles awake, 8 to 15 ms of GPU and a store that grew to 400 000 cells in 30 s** with the climate, against 210 to 310 tiles, 0.5 to 2 ms and 8 cells without it.

Cause: the atmosphere polled the climate every 20 ticks, but its first window is built at tick 1 (when the focus arrives). That window was built at the default ambient (288 K) and the climate's ambient (297 K at that place and hour) arrived at tick 20: every cell of the window was 9 K away from the border reservoir, the border drove a wave in for minutes, tiles stayed awake and every cell that left the window differed from the (new) ambient and was stored (a debug print of leaving cells showed air with 5 % more moles than the ambient: 282 K air against a 297 K ambient). The plateau stack test did not show it because its window was built after the first poll.

Fix: while a climate is attached and has not yet given an ambient (up to the first poll tick), the atmosphere polls every tick and **does not build its window until it has the climate's ambient**. Test `the_first_window_is_built_at_the_climates_ambient`. Napkin: the cost of a window that starts 9 K off is the wave through 3 million cells (the awake-tile floor of 3 us per tile for 3600 tiles = 11 ms); built in equilibrium the window sleeps (200 to 500 tiles). After the fix: atmosphere load 339 to 557 awake tiles, 0.6 to 1.2 ms GPU, 8 store cells with the climate (ambient 297.4 K), against 217 to 286 tiles, 0.5 to 1.7 ms and 8 cells without; hydro p50 21.3 ms against 22.2 and `sim_ms_per_frame` 0.10 against 0.11 with `climate_off=1` (two runs each, alternating).

The switches that found it stay: `--set climate_idle=1`, `climate_hydro=0`, `climate_field=0`, `climate_flows=0`, `climate_align=0`, `climate_window=0`, `climate_atmos=0`, `climate_ui=0` (all couplings on by default; documented in the app README).

