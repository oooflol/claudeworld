# cw_data

Data-driven registries. Loads and validates RON definitions from `assets/data/`.

**Public API**
- `MaterialRegistry::load_dir` / `load_bundled`, `get(id)`, `id_of(name)`, `iter()`.
- `Material`, `Phase`, `Thermal`, `Granular`, `Strength`: the RON schema (`deny_unknown_fields`). `strength` (`compressive_pa`, `tensile_pa`) is required for solids and forbidden otherwise; values carry a source comment in the data files.
- `DataError`, `ValidationKind`: errors naming file and material. At most `cw_core::consts::MAX_MATERIALS` (4096, 12-bit voxel ids) materials may be loaded.
- `assets_dir()`, `materials_dir()`: dev-time asset location (relative to the workspace root).

Each material file is a RON list of materials. `air` is mandatory and is id 0; the rest get ids in sorted name order (save files must persist a name-to-id table).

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
