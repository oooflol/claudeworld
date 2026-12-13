# cw_flora

Procedural plant architecture. Grows a branching skeleton from a species' `PlantMorphology`
(`assets/data/plants.ron`) and rasterizes it into 10 cm voxels. No species is named in code:
every shape comes from data.

- **Responsibility:** `generate_skeleton` (axes, whorls, gravitropism, pipe-model radii, response
  to `EnvFactors`: crowding, wind, slope, vigor), `voxelize` (tapered wood capsules, foliage and
  fruit tufts) and `stamp_into_world`.
- **Public API:** `EnvFactors`, `PlantMaterials`, `BranchSegment`, `PlantSkeleton`,
  `generate_skeleton`, `voxelize`, `stamp_into_world`.
- **Dependencies:** `cw_core`, `cw_data`, `cw_voxel`.
- **Determinism:** all randomness comes from `cw_core::rng::Pcg32` or a position hash; the same
  inputs give the same voxels.
