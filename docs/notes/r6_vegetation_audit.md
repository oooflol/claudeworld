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
