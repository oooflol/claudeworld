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

## M7b acceptance outcome (Task D)

Two headless fast-forward demos (`tools/cw_headless/src/m7b.rs`, `scripts/demo_m7b.sh ecosystem|cascade|all`, output in `target/demo/m7b/<demo>/`: `*.csv`, `summary.txt`, `run.log`; `--m7b-quick` for smoke variants; a quick run is also a unit test). Both run plants (`meadow_grass`, rich soil) and animals on a flat 48 x 48 m soil meadow (120 x 120 cells of 0.4 m, 14 400 columns) coupled through `ForagePort`, with no hydro or climate (water needs are off: `needs_water: false`). A game day lasts 50 s of simulated time (time factor 1728, 1000 ticks), plant period 10 ticks, 120 game days (one game year), seed 1, release build, about 75 to 90 s wall per run (the two cascade meadows run on two threads). Founders: 299 rabbits, 3 wolves, no deer (the wolves eat the few deer of a small scene in the first days, which only adds noise). At every plant period (12 000 checks per run) the demo runs `Sim::check_invariants` (plants' C, N, P, K and water books, the animals' books), requires `plants.grazed == animals.foraged_in` and `plants.organic_in + in transit == animals.deposited_out` exactly, and records the residual in micrograms.

### Ecosystem (`--m7b-ecosystem`): met, with limits

Combined C, N, P, K ledger: 12 000 checks, **0 violations, residual 0 ug at every check**. Herbivores graze (2053 kg of grass eaten), reproduce when fed (1710 births), and the predators hunt (1400 kills) and hold the herd down: the rabbits peak at 832 on day 30 and fall to 202 by day 119, and the grass falls from 1440 to 455 kg (the herd is still shrinking and the grass is still being eaten down at day 119: no steady state within a game year).

| Day | Grass kg | Rabbits | Wolves | Grazed kg | Predated | Born | Died |
|---|---|---|---|---|---|---|---|
| 0 | 1440 | 299 | 3 | 0 | 1 | 0 | 1 |
| 10 | 1439 | 521 | 3 | 155 | 79 | 370 | 149 |
| 30 | 1299 | 828 | 3 | 516 | 364 | 1000 | 472 |
| 60 | 998 | 630 | 3 | 1125 | 803 | 1415 | 1085 |
| 100 | 579 | 330 | 3 | 1845 | 1237 | 1640 | 1610 |
| 119 | 455 | 202 | 3 | 2053 | 1400 | 1710 | 1808 |

Limits (honest):
- **Predator-prey oscillation is only half visible:** the herd rises and falls with the wolves, but the wolf count stays at 3. Wolves breed once per 120 game days (`repro_cooldown_days`) and none reproduced in the year, so there is no predator numerical response and no full cycle.
- Other founder sets failed before this one was chosen: a few wolves on a small meadow (2 wolves, 24 rabbits, 4 deer, 32 m) ate everything within 15 days and then starved; one wolf on 60 rabbits lost its prey on day 70. The demo's coexistence depends on the herd being large next to the wolves (299 to 3), not on a self-regulating balance. Data tuning of predator efficiency was not attempted.
- No deer in the scene; rabbits are the only herbivores shown.

### Trophic cascade (`--m7b-trophic-cascade`): met

The same meadow twice; in the second all predators are culled on game day 5 (`cull_species(.., CullMode::Soil)` on every species with `Diet::Predator`; 32 kills happened before).

| Day | Grass kg (control / no wolves) | Rabbits (control / no wolves) |
|---|---|---|
| 0 | 1440 / 1440 | 299 / 299 |
| 10 | 1439 / 1427 | 521 / 643 |
| 20 | 1385 / 1328 | 721 / 1058 |
| 30 | 1299 / 1142 | 828 / 1543 |
| 40 | 1211 / 845 | 659 / 1933 |
| 50 | 1110 / 385 | 665 / 1998 |
| 60 | 998 / 1 | 630 / 0 |
| 100 | 579 / 34 | 330 / 0 |
| 119 | 455 / 204 | 202 / 0 |

- Without wolves the herd peaks at **1998** (control 832), grazes the meadow down to **0.47 kg on day 57** (control's lowest: 455 kg), then starves out completely on day 60 (2055 deaths in all: 32 kills before the cull, the rest starvation or old age); the grass is regrowing (204 kg) at day 119 but still below the control (455 kg). Overgrazing and collapse are far stronger than "measurably lower": the verdict line in `summary.txt` is the grass trough (below half of the control's lowest).
- Ledger: 12 000 checks per run, 0 violations, residual 0 ug in both runs.
- Not shown: the second half of the PLAN sentence, "overhunting the herds starves the wolves" (no herd-culling demo).

### Acceptance (draft list) against the outcome

| Item | Verdict |
|---|---|
| Ledgers exact across plants, animals and soil, zero drift | Met (4 runs, 0 violations, residual 0 ug) |
| Zero coupling (`cw_sim_animals` independent of `cw_sim_plants`) | Met (tools depend on both; the crate has the plants as a dev-dependency of its tests only) |
| Grazing: a grazed meadow loses biomass and regrows; manure and carcasses feed the soil | Met (grass falls under grazing and regrows once the herd is gone; deposits booked as `organic_in`) |
| Ecosystem: herbivores, predators and grass coexist, oscillation visible | Partly met: they coexist for a game year; the herd oscillates, but no wolf numerical response |
| Overhunting: removing wolves lets the herds overshoot and the meadow collapse | Met; "overhunting the herds starves the wolves" not demonstrated |
| Budget: 200 agents inside 0.5 ms per tick | Not measured in this task (see the benchmark `bench_animals_tick` of Task B) |

Files: `target/demo/m7b/ecosystem/`, `target/demo/m7b/cascade/` (not in git).
