# R6 vegetation audit: the gap between canopy and grass

Baseline: `main` at `d78e65d`, smooth renderer, game tier. Shots (not committed):
`/tmp/cw_shots/r6_s1_before_lab1.png` (lab close-up, meadow under the oak),
`r6_s1_before_lab2.png` (lab stream bank and outcrop), `r6_s1_before_lab3.png` (lab overview) and
`r6_s1_before_world.png` (world seed 1, forested hillside above a lake).

## What is there

- Canopy trees (oak, birch, conifer, willow, ...) with five leaf-card styles, bark textures, wind.
- Ankle-height ground cover: grass blades, wildflowers, reeds, cattails on the banks.
- In between: one generic `woody_shrubs` mesh from `scatter.ron` (0.55 per 100 m2), a few logs,
  snags and boulders. `plants.ron` already defines `berry_bush`, `hazel`, `juniper`, `fern` and
  `heather` with morphology, but the renderer has nothing of their own to draw them with.

## Gaps

1. **Bare lower trunks.** In the close-up, the oak trunk rises out of short grass with nothing
   around it from 0.3 m to the first branch at about 4 m. There are no saplings, ferns or hazel
   below the crown. The forest reads as park trees standing on a lawn.
2. **Flat forest floor.** On the world hillside, ground under the trees is the same textured
   soil-and-clover mix as the open slope. There are no shade plants, moss, litter or fungi, and
   nothing marks the drip line. Ground under a canopy looks just like the open meadow.
3. **Uniform shrubs.** All the shrubs in the lab close-up are the same rounded broadleaf ball,
   in the same green, at the same density everywhere. Juniper on the rocky outcrop and hazel
   along the woodland edge would look exactly the same.
4. **Sparse riverbanks.** In the stream shot, the bank is gravel, evenly spaced cattails and
   single grass blades. There are no sedge tussocks, ferns or bramble along the water, and the
   reeds stand in a regular row, not in clumps.
5. **Meadow height is all one level.** Grass and flowers sit at 0.2-0.5 m, and the next layer
   up is the shrubs at 1 m. There are no tall grasses, seed heads or umbels in between.
6. **Pasted-on contact.** Shrubs, logs and snags meet the ground with a hard line: no contact
   darkening, no litter or grass leaning against them. The snag on the world hillside stands
   like a post. Scatter shrubs cast no shadows.
7. **Everything is a singleton.** Each scatter rule rolls independently per 0.4 m cell, so
   shrubs and boulders are spread evenly. Real understory grows in clumps (bracken stands,
   mushroom rings, juniper patches on rock).

## Targets

**Stage 1 (this stage): atlas and schema.**
- Six new card layers (bracken, hazel, juniper, berry cane, berry fruit, meadow plume) with crisp
  silhouettes, normal maps and coverage-preserving mips. Fruit and flower texels get a separate
  accent channel so they can be tinted on their own. The style byte now holds the layer index,
  so any layer up to 255 works and tree styles 0-4 stay bit-identical.
- `ScatterKind` gets nine understory kinds, and `ScatterRule` gets wood, rock, canopy, elevation,
  cluster and style predicates as optional, validated data.

**Stage 2: mid-story meshes and placement.**
- Each understory kind gets its own mesh: an arching fern rosette built from layer 5, a
  multi-stem hazel (6), a low juniper mound (7), an arching cane bush (8) with toggleable fruit
  cards (9), meadow plume tufts (10), plus sapling, sedge and floor-clutter meshes.
- Evaluate `near_wood_m` (tree trunks, logs, snags), `near_rock_m`, `under_canopy` (the tree
  instance grid), `elevation_range_m` and clumping, all deterministically and per chunk.
- Assign layers through data (`style_layer`, plant morphology). Fill the 0.5-3 m band under
  canopies to about 30-50 % cover, and grow clumps of 3-7 on banks and around trunks.

**Stage 3: life and light.**
- Wind sway scaled by stem height and stiffness, with leaf rustle (flutter) on cards.
- Backlit subsurface transmission for thin leaves and fronds, and a darker, less translucent
  look for juniper.
- Contact AO and darkening where trunks, shrubs and logs meet the ground, plus shadows from
  mid-story shrubs in the near cascades.
- Berry tint from data via the accent channel.

## Stage 2 results

Shots (not committed): `/tmp/cw_shots/r6_s2_lab_close.png`, `r6_s2_lab_stream.png` and
`r6_s2_world_forest.png` (world seed 1, camera `2222,181.2,2634,80,-8`, a mixed stand above a ravine).

- Gaps 1, 3, 4, 5 and 7 are addressed. The oak in the Lab now stands in hazel, bracken, saplings and
  leaf litter. Juniper mounds sit on the outcrop and around rock, berry bushes along woodland edges,
  sedge tussocks in clumps along the banks, and cream and lilac plumes in the meadow between the
  grass and the shrubs.
- Gap 2 is partly addressed: under crowns there is litter, moss at trunks and fungi near wood. The
  ground texture under a canopy is still the meadow mix.
- Gap 6 is partly addressed: the woody mid-story casts shadows. Contact darkening is left for Stage 3.
- Worldgen forests are open (about 100 trees per hectare, crowns of 2-4 m radius), so shade covers
  only part of a stand. A crown counts as shade out to 110 % of its radius, and the shade rules are
  denser per shaded square metre to make up for it.

Notes for Stage 3:
- Backlit cards facing away from the sun render near black. This shows on the botanical trees
  (worldgen's hazel species, the Lab oak), not on the scatter cards, which no longer flip their
  normals. Transmission for thin leaves should fix both.
- Harvest: clear `ScatterPoint::fruit` for a picked bush. Fruit is its own instance bucket
  (`MESH_BERRY_FRUIT`), so nothing else changes.
- Wind: scatter leaf cards still use the old height-scaled sway; stems and cards have no per-kind
  stiffness yet.

## Stage 3 results

Shots (not committed): `/tmp/cw_shots/r6_s3_lab_close.png`, `r6_s3_lab_stream.png`,
`r6_s3_world_forest.png` (same world camera as Stage 2) and `r6_s3_lab_backlit.png`
(`--lab --camera 12,11.8,28,215,2 --sun 215,22`, looking into the sun). The Stage 2 baselines of the
same views are `r6_s3_before_*.png`.

- Back-lit black foliage is fixed on the scatter cards and the botanical trees. The cause was the
  ambient occlusion, not the sun term: a card seen from behind wrote a normal facing away from the
  camera, which GTAO reads as fully occluded. In the world shot the foreground hazel had dozens of
  black leaf clusters; now they are shaded green. Looking into the sun, hazel and oak leaves glow
  yellow-green, bracken transmits, and juniper stays dark and dense.
- Contact darkening grounds trunks, shrubs, logs and rocks (gap 6 is closed).
- Wind: one coherent gust field drives the grass, the understory and the botanical crowns. The
  climate has no wind of its own, so the app derives the near-ground wind from the cloud-layer wind
  with the log profile, plus rain gusts.
- Rustling: grass, flowers, ferns and shrub tips part around animals and the walking player. In the
  Lab close-up, flowers that clipped through a rabbit now bend out of its body.
- Harvest: `H` takes the berries off an understory bush or clears a shrub. Checked in the Lab with a
  throwaway sweep: the foreground bush lost its berry clusters and kept its canes.
- GPU cost against Stage 2 (interleaved, 3 pairs, medians): Lab +0.22 ms total, world forest
  +0.10 ms total with +0.26 ms in the primary pass. Details are in the renderer README.

Open points and notes for Stage 4:
- (Closed in R8 stage 3, see the `cw_app` README.) Harvesting the understory yields nothing: it is render-only clutter (ADR 0009), and berries in
  the inventory would be mass from nothing. Real yield needs voxel-backed understory, or for it to
  hand over to the simulated `cw_sim_plants` berry bushes. That is an architecture decision.
- (Closed in R8 stage 3.) The edits live in the renderer only, so they are lost on reload.
- (R8 stage 3 adds a closed-form one.) A real wind field in `cw_sim_climate` (pressure gradients, fronts) would make the gusts follow
  the weather; today the direction is the climatology's.
- The shadow passes do not sway (as before); with stronger storm winds the leaf shadows will lag
  the leaves.
- Stage 4: woodland particles (pollen, drifting leaves, midges in back-light) can reuse `Env.wind`.
  For fauna cover and browsing, the bend actors already give the animals a footprint in the
  vegetation, and `scatter_pick`/`ScatterKey` give browsing a way to address an item.

## Stage 4 results

Shots (not committed): `/tmp/cw_shots/r6_s4_lab_day.png` (`--lab --lab-preset 1 --camera
12,11.8,28,215,2 --sun 215,22`), `r6_s4_lab_dusk.png` (`--sun 250,3`) and `r6_s4_world_dusk.png`
(`--world /tmp/cw_r6_s4_world --seed 1 --camera 2222,181.2,2634,80,-8 --sun 260,3`).

- Ambient particles: pollen motes in the sunlit air, leaves falling from broadleaf crowns, and
  fireflies over the understory at dusk. One instanced draw, 0.017 to 0.024 ms GPU (target
  0.15 ms). Details are in the renderer README.
- The first version was invisible: the TAA resolve treated the small moving quads as noise and
  clamped them away. The pass now writes motion vectors.
- Fauna: rabbits (`seeks_shrub_cover`) bolt into bramble, bracken, hazel and juniper, away from
  the threat, then freeze there and only flee again when a predator comes close. Deer
  (`browses_shrubs`) walk to the edge of hazel, bramble and saplings and browse through the
  existing graze port, so the C, N, P, K books still close exactly. The renderer's understory
  reaches the simulation as plain `UnderstorySpot`s, sent by the app every 30 frames when changed.

Open points:
- Browsing takes forage from the ground cell at the shrub's edge (the plants' forage map), not
  from the shrub: the understory is render-only (see Stage 3). Browsing that thins the shrub needs
  voxel-backed or simulated understory.
- Spots come from the scatter within 64 m of the camera, so animals farther away see no cover.
  Placing scatter in the simulation's window would fix that.
- Day pollen is sparse by design (320 motes within 12 m). It reads best against the light.
- Particles cast no shadows and are not drawn into reflections.
