# cw_data

Data-driven registries. Loads and validates RON definitions from `assets/data/`.

**Public API**
- `MaterialRegistry::load_dir` / `load_bundled`, `get(id)`, `id_of(name)`, `iter()`.
- `Material`, `Phase`, `Thermal`, `Granular`, `Strength`: the RON schema (`deny_unknown_fields`). `strength` (`compressive_pa`, `tensile_pa`) is required for solids and forbidden otherwise; values carry a source comment in the data files.
- `DataError`, `ValidationKind`: errors naming file and material. At most `cw_core::consts::MAX_MATERIALS` (4096, 12-bit voxel ids) materials may be loaded.
- `assets_dir()`, `materials_dir()`: dev-time asset location (relative to the workspace root).

Each material file is a RON list of materials. `air` is mandatory and is id 0; the rest get ids in sorted name order (save files must persist a name-to-id table).

**Texture sets (Round-3 #4):** `TextureSetRegistry::load_bundled` / `load_file` / `parse`, `get(name)`, `index_of(name)`, `iter()` (file order), `validate(&MaterialRegistry)` for `assets/data/texture_sets.ron`: photoscan sets (`TextureSetDef`: provenance `TextureSource`, packed PNG paths, `tile_m`, `hex_rotation_deg`, optional `top_set`). `validate` rejects duplicate names, `tile_m <= 0`, rotation outside `[0, 180]`, unknown or nested `top_set`, and any material whose `detail.texture_set` is unknown. `SurfaceDetail::texture_set` (optional, default none) selects the set; the procedural `pattern` remains the far/fallback look. `DataError::BadTextureSet`.

**Depends on:** `cw_core`, `serde`, `ron`, `thiserror`, `tracing`.

## M4 task A

- Hydraulic data (all sourced in the RON comments): `Granular` gains `hydraulic_conductivity_m_s` (saturated `K_s`), `porosity`, `grain_diameter_m` (d50, for Shields) and `cohesion_saturated_pa` (`<= cohesion_wet_pa`); solids get a `hydraulic` group (`Hydraulic { hydraulic_conductivity_m_s, porosity }`, required for solids, forbidden otherwise). `Material::hydraulic_conductivity_m_s()` / `porosity()` give the value for either phase. Validation: `MissingHydraulic`, `UnexpectedHydraulic`, `BadHydraulic`, plus the new granular checks under `BadGranular`.

**M4 task F addition:** `Granular::critical_shear_stress_pa` (`tau_c`, strictly positive, `BadGranular` otherwise): the threshold of the erosion of bank faces by flowing water, `E = k_d (tau - tau_c)` with `k_d = 0.2 tau_c^-0.5` cm3/(N s) (Hanson and Simon 2001). Sand and gravel carry their Shields stress `theta_c (rho_s - rho) g d`, the cohesive soils the silt-clay relation of Julian and Torres (2006) with the percent of silt and clay noted per material in `soils.ron`.

## M5 task A: gases

- `GasRegistry::load_bundled` / `load_file` / `parse`, `get(GasId)`, `id_of(name)`, `iter()`, `mole_fractions(&Material)`: the species of `assets/data/gases.ron` (N2, O2, Ar, CO2, H2O, CO, soot). `Gas` carries `formula` (element counts), `molar_mass_g_mol`, `cp_j_molk`, `diffusivity_m2_s` and `kind` (`Gas` has a partial pressure, `Aerosol` such as soot has none and `cv = cp`); `cv_j_molk()` is `cp - R` for gases.
- Validation (`GasValidation`, `GasError`): at most `MAX_GAS_SPECIES` (8) species, unique alphanumeric names, positive values, `cp > R` for gases, known elements, molar mass within 0.5 % of the formula weight, and every entry of a material composition passed to `mole_fractions` (the ambient air, from `air.ron`) must be a species. `mole_fractions` converts the mass fractions of `air.ron` to the mole fractions the atmosphere holds.

## M5 task D: optical data of aerosols

- `Particle` (the `particle` group of an aerosol in `gases.ron`) also carries `mass_extinction_m2_kg` (m2/kg at visible wavelengths, default 0 = invisible) and `single_scattering_albedo` (0 to 1). Soot has 8700 m2/kg (flaming smoke, Mulholland and Croarkin 2000) and 0.25. Validated (`0..=MAX_MASS_EXTINCTION_M2_KG`, albedo in 0..=1). `Gas::extinction_m2_per_mol()` is `k M`; the smoke renderer draws every aerosol for which it is non-zero and names no species. Tests: `tests/optics.rs`.

**M5 task E addition:** the material `foliage` (dry broadleaf leaves and twigs, a bulk fuel for the grove demo) and its reaction `foliage_flaming`; `ReactionRegistry::scale_burn_rates` (a demo hook, logged by the caller).

## M6 task A: the player

- `PlayerData::load_bundled` / `load_file` / `parse` (`assets/data/player.ron`, with the sources in comments): `body` (`width_m`, `height_m`, `eye_height_m`, `mass_kg`, `density_kg_m3`, the effective density of the uniform prism the controller floats), `movement` (`walk_speed_m_s`, `sprint_speed_m_s`, `jump_height_m`, `step_up_height_m`, `swim_speed_m_s`, `swim_vertical_speed_m_s`) `injury` (`fall_injury_speed_m_s`; task A2: `impact_injury_energy_j` and `impact_lethal_energy_j`, with `InjuryData::damage_fraction(energy_j)`) and `debris` (task A2: `max_push_mass_kg`, `capsule_max_speed_m_s`). The sources in the file are recalled from memory and flagged as such. All values are validated (positive and finite, eye below the top of the box, sprint not below walking, step below half the height). `deny_unknown_fields`. Tests: `tests/player.rs`.

## M6 task B: voxel mass, tools

- `MaterialRegistry::voxel_mass_mg(id)` and `voxel_mass_mg(density_kg_m3)`: the mass of one voxel in integer milligrams, `round(density x 1e-3 m3 x 1e6)`, computed once at load. The inventory counts in these integers, so digging and placing are exact moves. The density of a granular material is the dry bulk density: the water a soil holds is not in its voxel mass.
- `ToolsData::load_bundled(&MaterialRegistry)` / `load_file` / `parse` (`assets/data/tools.ron`, sources and `CHECK` marks in the comments, all recalled from memory): `hand` (`HandDef`: `hardness_mohs` 2.5, `dig_rate_kg_s`, `reach_m`) and `tools` (`ToolDef`: `name`, `display_name`, a `head` and a `handle` as a `MaterialRole` (`Material(name)` or `Tag(tag)`, matching solids only) with masses in kg, `dig_rate_kg_s`, `reach_m`, `footprint_voxels` (default 1x1x1; the shovel is 2x2x1)). The hardness of a tool is that of the material its head is made of. Validation checks that every role matches a solid material and that every possible head has a positive hardness. `tool(name)`, `head_candidates(def, registry)`.
- `CarryData` (`carry.limit_kg` in `player.ron`, 40 kg, source recalled from memory): `speed_factor(mass_kg)` is 1 up to the limit and falls linearly to 0 at twice the limit.
- Tests: `tests/tools.rs`.

- M6 task C: `NeedsData` (the `needs` section of `player.ron`: metabolism, air, heat, water, health; sources and `CHECK` marks in the file) with validation; `PlayerData` is `Clone`, no longer `Copy`; `injury` unchanged.

## M6 task D: food, respiration, recipes

- `Material::food_energy_j_kg` (optional, validated: positive, and the material needs `elements`): the energy released when the material is eaten, per kg as it lies in the world (water included). The new material `berries` (raw blueberries, USDA values from memory, `CHECK`) is the food of M6 decision 2.
- `reactions.ron` is a list of `Rule`s: `Combustion(Reaction)` (as before) and one `Respiration(Respiration)`: oxidiser, the species the carbon and the hydrogen become, the residue material, and a window of energy per mole of oxidiser. `Respiration::stoichiometry(elements, energy_j_kg, &GasRegistry)` gives per kg of food the oxidiser it takes, the CO2 and H2O it gives, the residue (nitrogen and minerals) and the heat, and rejects a food whose carbon, hydrogen and oxygen are under 90 % of its mass, that needs no oxidiser, or whose energy per mole of O2 is outside the window (380-520 kJ; organic matter is about 450). `ReactionRegistry::parse` checks that every material with `food_energy_j_kg` is accepted; `respiration()`, `food_stoichiometry(material, gases)`; `iter`/`for_fuel`/`len` are the combustion reactions as before.
- `NeedsData::food` (`player.ron`): `gut_capacity_kg`, `bite_kg`, `energy_store_mj`, `absorption_w`, `starvation_damage_hp_per_s` and the body's `reserve` (elements and energy per kg, checked against the same rule). The stores are physical values; `cw_game` divides them by the day length factor.
- `RecipesData` (`assets/data/recipes.ron`): `time` (`Physical`: seconds of work, run at game time over `ToolsData::game_time_factor`, or `Game`) and `recipes` (`RecipeDef`: inputs of a `MaterialRole` and a mass, an output `Tool(name)` or `Material(name)`, a time). A tool recipe has a `Head` and a `Handle` input whose roles and masses are the tool's own (`tools.ron`); a material recipe gives exactly the mass it takes. `game_time_s(recipe, factor)`.
- `ToolDef::action` (`Dig` by default, `Ignite` for the fire starter). `MaterialRole::matches` accepts solids and granular materials (the pebbles of `gravel`, tagged `knappable` with `basalt`), never liquids or gases. New tools `stone_axe` and `fire_starter`.
- Tests: `tests/food.rs`.

## M7a look: surface detail

- `Material::detail` (`SurfaceDetail`, optional, defaults to flat colour with roughness 0.85): `pattern` (`DetailPattern`: `None`, `Grain`, `Speckle`, `Banded`, `Streak`; `gpu_index()` is what the shader switches on), `contrast` (amplitude of the 2.5 cm micro-texel variation, `[0, 0.5]`, default 0.12) and `roughness` (specular and Fresnel response, `[0.05, 1]`, default 0.85). Render only: simulation never reads it. Out-of-range values fail with `ValidationKind::BadDetail`. Tests: `tests/detail.rs`.

## Canopy-permeable materials

- `Material::canopy_permeable` (optional, default `false`): top-down surface hydrology (`cw_sim_hydro::columns`, `cw_sim_fluid3d::ground`) sees through the material when it looks for the ground, so an overhanging crown or bush neither raises the 2D ground nor makes a cave under it. Set on `foliage` and `berries`; the voxels stay solid for everything else (structure, fire, 3D water walls).

## M7a task R2: micro shapes

- `SurfaceDetail::micro_shape` (`MicroShape`: `None` default, `Grass`, `Leaves`, `Flower`, `Berries`; `gpu_index()` is what the shader switches on) names the render-only 1.25 cm geometry a plant voxel is drawn with close to the camera. Nothing is stored and the simulation never reads it. Set on `foliage` (`Leaves`), `berries` and the new `grass` and `wildflower` materials (`wildflower` is meadow green: the petals come from the shader, so far away it blends into the grass). Material ids follow sorted names, so the two new materials shifted the ids after them (the recorded worldgen chunk hashes were re-recorded).

## M7a task B: plants (`plant.rs`, `assets/data/plants.ron`)

- `PlantRegistry` (loaded and validated like the tools: `load_bundled(&MaterialRegistry)`, `load_file`, `parse`; `id_of`, `get`, `species`, `iter`, `soil`) holds the `PlantSpecies` of the file in order (`SpeciesId` is the index) and the `SoilData` of the nutrient grid. A species carries its tolerances (temperature, soil saturation, light), nutrient half-saturations, growth, carrying capacity, mortality, canopy height and leaf area, root depth, seeding, the element fractions of its dry mass (C, N, P, K, sum at most 1), transpiration per kg grown, and the materials it is made of (`foliage_material`, optional `trunk_material` and `fruit_material`, checked against the `MaterialRegistry`). All structs deny unknown fields; out-of-range or unordered values, a seed that does not fit in a cell, duplicate names and unknown materials are `PlantsError::Invalid` (a parse error is `PlantsError::Data`). Nothing reads a species by name except the data and the lab's patch table.
- `plants.ron` has `oak`, `conifer`, `meadow_grass`, `wildflower`, `berry_bush` with literature ranges quoted in comments (values marked `CHECK` are plausible and need a source), and the `soil` group: initial and organic stocks, weathering, mineralisation (Q10), field capacity and leaching, light extinction, stress mortality and the maturity share. Rates are per game day (decisions 3 and 6: a 120-day year).
- Tests: `tests/plants.rs` (bundled data loads and names real materials; unknown materials, out-of-range values, duplicate and non-snake_case names and unknown fields are rejected).

## M7b task A: animals (`animal.rs`, `assets/data/animals.ron`)

- `AnimalRegistry` (mirrors `PlantRegistry`: `load_bundled`, `parse`, `get`, `id_of`, `iter`), `AnimalSpecies`, `AnimalBody` (box size and two sRGB colours), `Diet` (`Herbivore`, `Predator`, `Omnivore`), `AnimalId`. All structs are `deny_unknown_fields`; every value is range-checked (masses, speeds, metabolism, efficiency and reproduction in (0, 1), `prey_max_mass_kg` 0 for herbivores and positive for hunters, element fractions summing to at most 1, snake_case and unique names).
- `animals.ron` has `rabbit`, `deer`, `wolf` with literature sources quoted in comments (Kleiber for metabolism, Nagy for intake, Garland for speeds; `CHECK` marks assumed values such as the detection ranges). Metabolism, hunger, reproduction and ageing are per game day; speeds are physical.
- `PlantSpecies::edible_fraction` (new in `plants.ron`): the share of the standing biomass grazers can take (grass and wildflowers 0.8, the berry bush 0.25, trees 0).
- `QuadrupedAnatomy` (`#[serde(default)]` field `anatomy` of a species): proportions relative to the trunk length and shoulder height, ear, tail and leg shape, `antler_scale`, four sRGB coat colours (`coat`, `belly`, `accent`, `extremity`), tail and rump markings, `coat_roughness` and a `GaitKind` (`Bound`, `Trot`, `BoundHop`). The smooth renderer builds and animates the animals from it; `validate` range-checks every field.
- Tests: `tests/animals.rs`.

## M8 task A: industry data

- `Rule::Process(ProcessReaction)` in `reactions.ron` (`deny_unknown_fields`): `solid_reactants` / `solid_products` (kg per batch), `gas_reactants` / `gas_products` (mol per batch), `min_temp_k`, `max_temp_k`, `min_pressure_pa`, `max_o2_fraction` (mole fraction of the gas `O2`), `power_w` (at the full rate), `enthalpy_j` (positive: endothermic), `rate_per_s`. Validated at load: every material and gas exists, amounts positive, ranges sane, mass balance within 2 % and every element within 2 % (solids need `elements`). `conditions_hold(T, P, x_O2)`, `work_per_batch_j()` (`power_w / rate_per_s`), `net_heat_j()` (`enthalpy_j` less the work). `ReactionRegistry::processes()` / `process(name)`; `len` / `iter` / `for_fuel` still count the combustion reactions only. Bundled: `wood_pyrolysis`, `limestone_calcination`, `hematite_smelting`, `water_electrolysis` (steam; the liquid has no element analysis), and the combustion `charcoal_flaming`. Tests: `tests/process_reactions.rs`.
- `MachineRegistry::load_bundled` / `load_file` / `parse`, `get(name)`, `iter()`, `with_role(role)` (`assets/data/machines.ron`): `MachineDef` (`name`, `display_name`, `role: MachineRole` (`Kiln`, `Furnace`, `Boiler`, `Turbine`, `Electrolyzer`, `Crusher`, `Tank`, `Pipe`), `chamber_volume_m3`, `max_pressure_pa`, `max_temp_k`, `thermal_mass_j_k`, `heat_loss_w_k`, `max_power_in_w`, `max_power_out_w`, `efficiency`, `size_voxels`, `color_srgb`). Validated: ranges, the chamber fits in the box (1 dm3 voxels), output power at most input times efficiency, tanks and pipes have no power ports. Machines carry no recipe. Tests: `tests/machines.rs`.
- Materials `charcoal`, `quicklime`, `iron_ingot`, `slag` (`resources.ron`); `hematite` and `limestone` gain `elements`. `atomic_mass_g_mol` knows Na, Mg, Al, Si, P, K, Ca and Fe too. Gas `H2` is the eighth and last species (`MAX_GAS_SPECIES`), appended so existing indices are unchanged.
- `PollutionData` (`soil.pollution` in `plants.ron`, required): `washout_days`, `threshold_g_m2`, `tolerance_g_m2` (see `cw_sim_plants`).

## Round-4 #5: scatter rules (`scatter.rs`, `assets/data/scatter.ron`)

- `ScatterRegistry` (`load_bundled`, `load_file`, `parse`, `len`, `iter`, `validate(&MaterialRegistry)`, `resolve(&MaterialRegistry)` -> `Vec<ResolvedScatterRule>` with material indices). `ScatterRule` (`deny_unknown_fields`): `name`, `kind` (`Boulder`, `FallenLog`, `Snag`, `Shrub`), `surface_materials`, `slope_range_deg`, `near_water_m`, `near_steep_m`, `density_per_100m2`, `scale_range`, `align_to_normal`, `sink_m`, `tint_srgb`, `roughness`. Unknown materials, inverted ranges, duplicate or non-snake_case names are `DataError::BadScatter`. The renderer never names a rule or material; everything comes from this file.
- Bundled: `scattered_boulders`, `cliff_foot_talus`, `riverside_cobbles`, `fallen_logs`, `snags`, `woody_shrubs`.

## Round-5 Stage 3: physical props, carrying and chopping (ADR 0009)

- `stamp.rs`: `StampShape` (`FacetedRock`), `FacetedRock::variant(i)` (the three faceted rock polytopes the smooth renderer draws: `radial(dir)`, `contains_mesh(p)`, `lift_m()`, `mesh_bounds()`), and `PropStamp { shape, variant, pos_m, rot, scale }` with `contains_m`, `contains_cell`, `cell_bounds` and `cells`. Worldgen stamps and the renderer's proxies read the same geometry.
- `ScatterRule::physical: Option<PhysicalProp { material, stamp }>`: the rule's props are stamped into voxels at generation. Validation (`BadScatter`): the material exists and is `Solid`, a `FacetedRock` stamp needs kind `Boulder`, and `scale_range.0 >= MIN_PHYSICAL_SCALE` (0.5). `ResolvedScatterRule::physical_material` / `is_physical()`. Bundled: `scattered_boulders` are granite stamps; talus, cobbles, logs, snags and shrubs stay render-only.
- `CarryData::max_carry_kg` (`player.ron`, 50 kg): heaviest body picked up whole.
- `ToolDef::chop_radius_m` (optional, `MIN_CHOP_RADIUS_M..=MAX_CHOP_RADIUS_M`): a chopping tool cuts a sphere of the hit material per stroke. The stone axe has 0.12 m.

## R5 Stage 4: cloud layer and water optics

- `CloudsData` (`assets/data/clouds.ron`, `load_bundled` / `load_file` / `parse`, `validate`, `thickness_m`; every field `#[serde(default)]`, `deny_unknown_fields`): the cumulus layer the smooth renderer draws: base and top (1200 / 2600 m), extinction (1/m), the dual-lobe Henyey-Greenstein phase (forward g, back g, forward weight), powder strength, ambient scale, climatology coverage (used outside the climate window), the weight of the climate's cloud fraction, wind (m/s), shape and detail noise scales. Sources in the RON comments. Errors: `DataError::BadClouds`.
- `Optics` on a liquid `Material` (`optics: Some(..)`, forbidden on non-liquids, `ValidationKind::BadOptics`): `absorption_per_m` and `scattering_per_m` (rgb, 1/m), `backscatter_ratio` (default 0.019, Petzold) and `suspended_absorption_ratio` (rgb, absorption of suspended mineral sediment relative to its scattering). Water carries Pope and Fry 1997 / Morel 1974 values (cited in `water.ron`). `Optics::attenuation_per_m`. Tests: `tests/optics.rs`, unit tests in `clouds.rs`.

## R5 Stage 5: electrical properties

- `ElectricalProps` on a solid `Material` (`electrical: Some(..)`, forbidden on non-solids, `ValidationKind::BadElectrical`): `resistivity_ohm_m` (> 0, at 293 K), `melt_temp_k` (> 0, the temperature at which a conductor fails open) and `luminous_efficacy_lm_per_w` (default 0, at most `MAX_LUMINOUS_EFFICACY_LM_PER_W` = 683 lm/W). Materials without it are insulators. Bundled conductors: `copper` (new, 1.68e-8 ohm m, 1358 K), `iron_ingot` (9.7e-8, 1811 K) and carbonised `charcoal` (3.5e-5, 3800 K, 2.5 lm/W as an incandescent filament), cited in `resources.ron`. The micro-voxel compiler of `cw_sim_industry` reads only these properties. Tests: `tests/materials.rs` (`electrical_data_orders_the_conductors`, `bad_electrical_values_are_rejected`).

## R6 Stage 1: understory scatter schema

- `ScatterKind` adds `HazelShrub`, `JuniperShrub`, `BerryBush`, `Bracken`, `Sapling`, `MossCushion`, `FloorFungi`, `LeafLitter` and `SedgeClump`.
- `ScatterRule` adds optional (`#[serde(default)]`, so older files load unchanged) predicates: `near_wood_m` and `near_rock_m` (both within `(0, MAX_NEAR_M]`, 32 m), `under_canopy: Option<bool>` (shade or open sky), `elevation_range_m` (min <= max), `cluster_count` + `cluster_radius_m` (given together; `1 <= min <= max <= MAX_CLUSTER_COUNT`, radius in `(0, MAX_CLUSTER_RADIUS_M]`) and a `style_layer` hint below `MAX_STYLE_LAYERS` (16). `ScatterRule::has_understory_predicates()`. Physical rules may not use them (worldgen does not evaluate them). Tests: `understory_kinds_and_predicates_parse_and_validate`, `bad_understory_values_are_rejected`.

## R6 Stage 2: understory rules

- `ScatterRule::accent_tint_srgb: Option<[u8; 3]>` (`#[serde(default)]`): the colour of berries, florets and fungus stems; `accent_srgb()` falls back to `tint_srgb`.
- `style_layer` now replaces the mesh's leaf-card layer (renderers clamp it to their atlas).
- Bundled understory rules: `hazel_understory`, `woodland_bracken`, `woodland_saplings`, `conifer_saplings` (layer 4), `canopy_leaf_litter`, `root_moss_cushions`, `woodland_fungi` (under a canopy or near wood); `berry_bushes` (woodland edge: near wood but open sky, bilberry accent), `tall_meadow_plumes` and `meadow_lilac_plumes` (open sky, layer 10, cream or lilac accent); `rock_juniper`, `highland_juniper` (290 m and up), `rock_moss`; `riverbank_sedges` and `streamside_bracken` (near water). `elevation_range_m` is absolute world y (sea level is 80 m by default). With a clump, `density_per_100m2` counts clumps.

## R6 Stage 4: cover and browse flags

- `AnimalSpecies::seeks_shrub_cover` and `browses_shrubs` (`#[serde(default)]`, false): fleeing into shrub cover and browsing shrubs (see `cw_sim_animals`). Bundled: rabbit seeks cover, deer browses (Hofmann 1989, intermediate feeder).
- `ScatterRule::animal_cover` and `browse` (`#[serde(default)]`, false): the rule's items count as cover or browse for animals. Bundled: woody shrubs, hazel and berry bushes are both; bracken and junipers are cover; saplings are browse.

## R11 Stage 1: loose items (`scatter.rs`)

- `ScatterRule::pickup: Option<ScatterPickup { material, mass_kg, label }>`: the player can take the rule's items with bare hands and gets `mass_kg` of `material` each, whatever their drawn size. `ResolvedPickup` holds the material id and the mass in whole mg. Not together with `physical`.
- Placement rolls depend on the index of a rule: add new rules at the end of `scatter.ron`, or the items of worlds move.

## R11 Stage 2: bark, seasons, hanging vines

- `PlantSpecies::bark_style` (`BarkStyle`: `Furrowed` default, `Peeling`, `Scaly`, `Smooth`, `Grooved`; `ALL`, `layer()` is the texture layer the renderer paints it in).
- Season colours of a species, all optional: `evergreen`, `autumn_tint_srgb`, `blossom_tint_srgb`. Without them the foliage follows the season class of its leaf style; an evergreen with an autumn tint is rejected. `ScatterRule` has the same two tints.
- `ScatterKind::HangingVine`: hangs over a lip or from the edge of a ceiling. For it `slope_range_deg` is the steepness of the face it hangs in front of. Bundled: `cliff_hanging_vines`. Rules roll by their index in the file, so append new ones.

**R11 stage 3.** `Material::roasts_to: Option<Roasting { into, mass_yield }>` and `served_k` (a food that is served warm). `MaterialRegistry::load_dir` checks that the product exists, feeds more per kg of raw food and holds no more of any element than the raw food did (`DataError::BadRoasting`). `NeedsData::exposure: ExposureData` (wind, rain, wet clothes, fires, shelter) and `FoodData::roast_kg`. New material `roasted_berries`; it is a `Solid` like `berries`, because the hydro carries at most eight granular materials.
