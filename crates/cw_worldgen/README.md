# cw_worldgen

Deterministic world generation. Two stages: a **world plan** (coarse 2D maps of the whole world, generated once and cached) and a **chunk generator** that turns the plan into voxels for any chunk independently, in any order, on any thread. The M1 `test_scene` is kept for the render benchmark.

**Public API**
- `WorldConfig { seed, size_m, height_m, sea_level_m, plan_cell_m }` (serde, `Default` = 4096 x 4096 x 512 m, sea level 80 m, 4 m cells), `validate()`, `hash()`.
- `WorldgenData::load_dir / load_bundled(&MaterialRegistry)`: the data files in `assets/data/worldgen/` (`terrain.ron`, `hydrology.ron`, `biomes.ron`, `geology.ron`, `ores.ron`), `deny_unknown_fields`, validated against the registry.
- `WorldPlan::generate(&config, &registry, &data)`; `save(path)` / `load(path)` (versioned binary, LZ4); samplers `height_m`, `water_level_m`, `discharge_m3_s`, `sediment_m`, `temperature_k`, `precipitation_mm`, `slope`, `biome_id`, `rock_id`, `flags_at`; map accessors `*_grid()`; `summary()`, `timings()`, `content_hash()`, `memory_bytes()`.
- `PlanChunkSource::new(Arc<WorldPlan>, &registry, &data)` implements `cw_voxel::ChunkSource` (`generate_column_chunks` shares the per-column work between the chunks of a column and is what the streamer uses); `ore_tonnage()`, `ore_bodies()`.
- `test_scene::generate` (M1), `WorldgenError`.

**Plan pipeline** (`plan/`): `relief` (warped fBm hills, ridged mountain ranges, continental mask: the world edge is always sea) -> `climate` (preliminary, for runoff weights) -> `erosion` (pre-aging: priority-flood routing, precipitation-weighted drainage area, implicit stream-power incision `K A^m S`, sediment routing with deposition where transport capacity drops, hillslope diffusion and talus creep; ocean cells are base-level sinks; volumes are conserved) -> `climate` (temperature from a latitude gradient and lapse rate; precipitation from a moisture budget swept along the wind with orographic loss and rain shadow) -> `hydrology` (lakes at depression spill height, pits filled, rivers from discharge with hydraulic geometry, monotone water surface, channels stamped into the terrain) -> `classify` (biomes from a data table, rock provinces from warped cellular noise). Erosion and routing are sequential, everything else per-cell parallel with order-independent results.

**Chunk generator** (`chunk/`): per column bicubic plan height plus <= 0.9 m detail, water up to the plan surface, snow / biome soil / alluvium / river-lake-sea beds, folded strata of the local rock province at absolute elevations (layer thickness varies laterally with two noise fields incl. pinch-outs, each province dips 0.3-1.4 degrees; `geology.ron` `variation`), soil patches by slope / moisture / noise replacing the biome soil (`biomes.ron` `soil_patches`), ore bodies (lens, seam, vein) enumerated per plan cell from `derive_seed`, worm caves (never within a roof thickness of the surface or a water bed; flooded below the water table, a surface falling by `caves.groundwater.gradient` per metre from the nearest river, lake or sea). 3D fields are sampled on a 0.4 m lattice at absolute positions and interpolated, so chunk borders agree.

**Review tools** (examples): `plan_maps` (PNG maps and a printed summary incl. ore tonnage), `chunk_view` (cross-section PNG, `--bench` throughput), `test_scene`.

**Determinism**: every stage is a pure function of seed, config and data; tests check identical plan and chunk hashes across runs and 1/2/8 threads.

**Depends on:** `cw_core`, `cw_data`, `cw_voxel`, `fastnoise-lite`, `lz4_flex`, `rayon`, `ron`, `serde`, `thiserror`, `tracing`.
