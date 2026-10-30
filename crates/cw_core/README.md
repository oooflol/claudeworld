# cw_core

Foundation crate at the bottom of the layering. No heavy dependencies (`glam`, `serde`, `thiserror`).

**Public API**
- `consts`: voxel/brick/chunk/region sizes, tick rate, `MAX_MATERIALS` (4096).
- `coords`: `VoxelPos`, `BrickPos`, `ChunkPos`, `RegionPos` (floor-division conversions, local offsets, x-fastest index helpers, world-metre conversion).
- `rng`: `SplitMix64`, `Pcg32`, `derive_seed`. Output is frozen and pinned by golden tests.
- `time`: `SimTick`, `TICK_DT_S`.
- `ids`: `define_id!` macro and `MaterialId` (`MaterialId::AIR` is 0).

**Depends on:** nothing in the workspace.
