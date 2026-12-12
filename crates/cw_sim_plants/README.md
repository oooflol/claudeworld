# cw_sim_plants

Plants (PLAN section 5; M7a task B): soil nutrients with an exact integer ledger and a plant population layer, growing at game time.

**Responsibility.** Biomass per species in every hydro column (0.4 m), the soil nutrient stocks under it, and the cycle between them: uptake, growth, competition for light, seeding, death into litter, mineralisation, leaching, weathering, ash. No voxel is touched: voxel trees, chopping and fire are task C, root cohesion is task D.

**Public API**
- `Plants::new(Arc<PlantRegistry>, PlantsConfig) -> (Plants, PlantsHandle)`: a `cw_sim::Subsystem` (name `plants`, rate 1; **register it after the hydro and the climate**). One slice of the layer is updated per tick (`PlantsConfig::period_ticks`, default 100, so a column is updated every 5 s of simulated time and no tick has a spike). It settles every chunk it is woken for (it reads no voxels), implements `invariants()` (exact C, N, P, K and water ledgers), `state_hash()` and `summary()`.
  - `set_soil_moisture(Arc<dyn SoilMoisture>)` (the hydro window; a column without data is dry; without a field, `PlantsConfig::standalone_moisture`), `set_climate(ClimatePort)` (air temperature in: the window's sea-level ambient; transpired water out as `BlockFlow::transpired_hu`), `set_habitat(Arc<dyn Habitat>)` (where seeds may establish), `layer_mut()` (plant the initial patches before the run).
- `PlantLayer`: the engine, usable without a `Sim` (tests and benchmarks): `plant`, `add_column`, `add_ash`, `update_slice`, `update_all`, `take_transpired`, `check`, `totals`, `ledger`, `water`, `state_hash`, queries.
- `PlantsHandle` (thread safe): `snapshot() -> Arc<PlantsSnapshot>` (vegetated and soil columns, biomass per species, mean soil N/P/K, ledger status, transpired water), `set_controls(Controls)` (overrides of temperature, soil saturation and light for the Lab), `reload(Arc<PlantRegistry>)` (hot reload of `plants.ron`, applied at the next tick if the species are unchanged).
- `soil`: `SoilColumn` (available N/P/K and organic C/N/P/K in integer micrograms), `SoilRates`, `NutrientLedger`, `Totals`.

**Model.**
- Time: growth, mortality, nutrient cycling run at game time, `dt` = a period of simulated time x `DAY_LENGTH_FACTOR` (36) in game days (M7a decision 3).
- Growth: `dB = B dt r_max f_temp f_moisture f_light f_npk (1 - B/B_max)`. `f_temp` and `f_moisture` are smooth tolerance curves (0 at the limits, 1 at the optimum). `f_light` is the light left after Beer-Lambert shading by the leaf area of all taller species in the column, against the species' minimum light. `f_npk` is a Liebig minimum of Michaelis-Menten terms on the available pools. The realised growth is also capped by what the soil holds, so no pool goes negative.
- Every milligram of growth moves its carbon, nitrogen, phosphorus and potassium (parts per million of the dry mass, with carried remainders so no bias) from the available pools (carbon: from the air, `co2_in`) into the stand's `living_ug`, and books `transpiration_l_per_kg_growth` of water in nanolitres, released as whole hydro units.
- Death: senescence times `1 + gain x stress` (stress = 1 minus the smallest of temperature, moisture and light factors: drought, frost, drowning, deep shade) moves biomass and its elements proportionally to the column's organic pool.
- Spread: stands above the maturity share of the carrying capacity seed `seed_rate_per_day` times per game day into a random cell within `seed_radius_cells`, moving `seed_biomass_kg` and its elements from the parent stand to the child (new columns get the default soil, booked as initial stock). Seeds stay inside the world bounds and the habitat.
- Soil: mineral supply (weathering, deposition) by exact integer increments; organic pools mineralise at a Q10 and moisture dependent rate (carbon leaves as CO2); the available pools leach with the drainage (saturation above field capacity).
- Ledger per element: `initial + weathering + ash_in + co2_in == available + organic + living + leached + co2_out`, exact in integers, checked by `PlantLayer::check`.

**Depends on:** `cw_core`, `cw_data`, `cw_sim`, `cw_voxel`, `tracing`.

**Limits.**
- Temperature is the window mean sea-level ambient of the climate (no lapse rate yet); light is a constant share (daily mean), set in the config or the Lab.
- The hydro does not yet take the transpired water out of its soil store: the vapour is booked in the climate and in the plants' water ledger, not subtracted from the hydro. Wiring that is a follow-up.
- Leaching follows the saturation, not the hydro's drained volume (the hydro does not publish it through a port yet).
- Where the soil really is (rock, water, sand) is not read: seeds land anywhere the `Habitat` allows (the lab limits them to its meadow zone; the world has no habitat yet, task C adds the ground check).

**Tests.** `tests/plants.rs`: a simulated season (growth, spread, mortality, litter, mineralisation, weathering, leaching, transpiration, ash, frost, drought, flood) closes C, N, P, K and water exactly at every update; wet against dry; drought; Liebig; shading; spread with exact mass transfer; bounds and habitat; determinism; chunk sleep; handle snapshot. Ignored benchmark `bench_plants_tick` (`cargo test --release -p cw_sim_plants --test plants bench_plants_tick -- --ignored --nocapture`).
