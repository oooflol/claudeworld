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
