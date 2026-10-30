# cw_worldgen

Deterministic world generation. **M1 contains only the throwaway test scene; M2 replaces it** with the real geology/terrain generator.

**Public API**
- `test_scene::generate(registry, seed, size_m) -> Result<VoxelWorld, WorldgenError>` (also re-exported as `cw_worldgen::generate`). Default size `DEFAULT_SIZE_M` = 256 m x 256 m, fixed height 102.4 m (1024 voxels). Edges are rounded up to whole chunks (3.2 m).
- `WorldgenError`: missing material, invalid size.

**The scene**: fractal-noise hills (about 20 to 70 m, a few higher), sheer terrace cliffs, a meandering valley flooded to 26 m (opaque `water`), `sand`/`gravel` on the valley floor, `topsoil` (0.3 m) over `loam` (1.5 m) over wavy `sandstone`/`limestone` bands over `granite` (from 10 to 18 m depth), 3D-noise pockets and overhangs near the surface, and (scenes >= 64 m) a flattened pad with an `oak_wood` frame and a `granite` arch. Requires materials `water`, `topsoil`, `loam`, `sand`, `gravel`, `sandstone`, `limestone`, `granite`, `oak_wood`.

**Determinism**: parallel over chunk columns with rayon; every brick is a pure function of `(seed, position)` and results are collected in column order, so output is identical for any thread count (tested via `VoxelWorld::content_hash`).

**Performance** (M1 Pro, release, `cargo run --release -p cw_worldgen --example test_scene`): 256 m x 256 m scene in about 2.3 s; 88,425 chunks, 4.53 M uniform + 1.13 M palette + 0 dense bricks, 440 MiB.

**Depends on:** `cw_core`, `cw_data`, `cw_voxel`, `fastnoise-lite`, `rayon`, `thiserror`, `tracing`.
