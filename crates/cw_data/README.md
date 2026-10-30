# cw_data

Data-driven registries. Loads and validates RON definitions from `assets/data/`.

**Public API**
- `MaterialRegistry::load_dir` / `load_bundled`, `get(id)`, `id_of(name)`, `iter()`.
- `Material`, `Phase`, `Thermal`, `Granular`: the RON schema (`deny_unknown_fields`).
- `DataError`, `ValidationKind`: errors naming file and material. At most `cw_core::consts::MAX_MATERIALS` (4096, 12-bit voxel ids) materials may be loaded.
- `assets_dir()`, `materials_dir()`: dev-time asset location (relative to the workspace root).

Each material file is a RON list of materials. `air` is mandatory and is id 0; the rest get ids in sorted name order (save files must persist a name-to-id table).

**Depends on:** `cw_core`, `serde`, `ron`, `thiserror`, `tracing`.
