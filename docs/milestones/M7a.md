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
| A: climate grid, seasons, weather events, closed water cycle, hydro rain field and evaporation, atmosphere ambient coupling, ADR 0007 | `m7/climate` | `main` |
| B: soil nutrients grid and ledger, `plants.ron`, the plant population layer (growth, spread, competition, death, uptake), transpiration | `m7/plants` | A (climate inputs; can start on a stub) |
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
