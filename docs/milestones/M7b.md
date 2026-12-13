# M7b: living world, animals

Goal (PLAN §8, M7 split by the user on 2026-11-29): animals that live in the simulated window, graze the plants of M7a, hunt each other, die and fertilise the soil.

**The deliverable you can see:** rabbits and deer graze a meadow, wolves thin them out, and the grass, the herds and the wolves rise and fall together. Overhunting visibly empties the valley.

**Scope:** window first, like M7a. Active agents live in the simulated window and are coupled to `cw_sim_plants` and `cw_sim_hydro`. Promotion and demotion of animals outside the window get their own design doc later (PLAN §5).

## Design

### Time

- **Living processes run at game time** (`F = 36`, as M6 and M7a): metabolism, hunger, thirst, reproduction cooldowns and ageing. Rates are per game day in the data, with sources.
- **Movement stays physical:** walking and running speeds are in m/s and are not scaled by `F`.
- Water drunk comes out of the hydro as physical mass, as the player's does (M6).

### Data (task A)

- `assets/data/animals.ron`, `cw_data::AnimalRegistry`: `rabbit`, `deer`, `wolf`.
- Per species: diet (`Herbivore`, `Predator`, `Omnivore`), masses, maximum age, speeds, vision and flee radii, basal metabolic rate, food and water need per game day, assimilation efficiency, reproduction (energy threshold, cooldown, litter), `prey_max_mass_kg` (a predator hunts species whose adult mass is at most this), element fractions of the body (C, N, P, K) and the box it is drawn as.
- No species is named in code. Plants get an `edible_fraction` in `plants.ron` (share of the standing biomass grazers can take).

### Ports (task A)

`cw_sim_animals` must not depend on `cw_sim_plants`. They talk through `cw_sim::ForagePort`, a mailbox like `ClimatePort`:

- plants to animals: `ForageMap`, the edible living biomass per hydro cell, republished once per plant period (it can be one period stale; the plants cap a request at what is really there);
- animals to plants: `request_graze(cell, max_mg)`; the plants take edible biomass from the living stands of the cell and answer with `GrazeResult { cell, biomass_mg, elements_ug }`;
- animals to plants: `deposit_organic(cell, [C, N, P, K] ug)` puts manure and carcasses into the soil organic pool.

Requests, deposits and results are merged per cell in sorted maps and served in cell order, so posting order and threads never change the outcome.

### Conservation

Exact integer micrograms of C, N, P, K across plants, animals and soil. Nothing is made or lost between the ledgers:

- grazing debits living plant biomass and books the elements as `grazed` in the plant `NutrientLedger`; the animals credit the same amounts to their body and gut stores;
- respiration moves carbon from the animal store to `co2_out` of the animal ledger (a sink of the whole carbon book, like decomposition);
- excretion and carcasses are `deposit_organic`, booked as `organic_in` in the plant ledger; the animals debit the same amounts;
- plant identity: `initial + weathering + ash_in + organic_in + co2_in == available + organic + living + leached + co2_out + harvested + combusted + grazed`;
- animal identity: `grazed + hunted_in + birth_in == body + gut + deposited + respired + harvested`, where a kill moves body mass between animals and births move mass from the mother to the young.

### Behaviour (task B)

A small state machine per agent (rest, wander, forage, drink, flee, hunt, mate) with needs from the data. Cheap steering, no per-agent pathfinding; a coarse height query for walkable ground. Reproduction needs the energy threshold and the cooldown. Death by starvation, thirst, age or predation.

### Rendering and interaction (task C)

Animals are drawn as `DynamicBox` bodies from the species `body` data (two colours). They appear in the lab (`--lab`). Hunting and harvesting by the player: a kill leaves a carcass that holds the animal's real mass and elements (butchering gives food as M6 digging gives material), and an uneaten carcass decays into the soil through `deposit_organic`.

## Budgets and napkin bounds

Target: **at most 0.5 ms per tick for 200 active agents**, which is 2.5 µs per agent.

Floor for the design: per agent per tick about 200 flops of needs and steering and a sensing query over its neighbours (say 30 candidates, 16 bytes each: about 0.5 KB): 200 agents touch about 100 KB, far below L2, so the bound is about 0.3 µs per agent (60 µs per tick), a factor 8 below budget. Sensing is the risk: it must use a spatial hash of cells rather than all pairs (all pairs would be 40 000 pairs, about 0.1 ms, still inside but quadratic). Graze requests are one map insert per grazing agent per tick, merged and served once per plant tick.

| Item | Bound (estimate) | Budget |
|---|---|---|
| Needs, steering, state machine | 200 agents, about 200 flops each: 10 µs | 0.2 ms per tick |
| Sensing | spatial hash, about 30 candidates per agent: 60 µs | 0.2 ms per tick |
| Port traffic and ledgers | under 200 map inserts per tick | 0.1 ms per tick |

## Tasks

| Task | Branch | Depends on |
|---|---|---|
| A: this doc, `animals.ron`, `AnimalRegistry`, `ForagePort`, forage and organic deposit served by `Plants` | `m7b/data-and-ports` | `main` (M7a merged) |
| B: `cw_sim_animals` core (agents, needs, behaviour, reproduction, death) and its ledgers | `m7b/animals-core` | A |
| C: `DynamicBox` rendering, `--lab` integration, hunting and harvesting | `m7b/animals-render` | B |
| D: fast-forward ecosystem demo (grass, herbivores, wolves), overhunting demo, acceptance | `m7b/demos` | B, C |

## Acceptance (draft)

- **Ledgers:** C, N, P, K exact across plants, animals and soil over a fast-forwarded season, with zero drift.
- **Zero coupling:** `cw_sim_animals` has no dependency on `cw_sim_plants`.
- **Grazing:** a grazed meadow loses biomass and regrows; manure and carcasses raise the soil organic pool where they land.
- **Ecosystem:** herbivores, predators and grass coexist over a fast-forwarded run, with the predator-prey oscillation visible.
- **Overhunting:** removing the wolves lets the herds overshoot and the meadow collapse; overhunting the herds starves the wolves.
- **Budget:** 200 agents inside 0.5 ms per tick, measured against the napkin bound.
