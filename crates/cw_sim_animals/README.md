# cw_sim_animals

Animals (PLAN section 5; M7b task B): needs-driven agents in the simulated window that graze, hunt, drink, flee, reproduce and die, with exact integer C, N, P, K books.

**Responsibility.** Agents (position, age, energy, hydration, body elements), terrain-following movement, a priority-list AI, and the element ledger that closes across plants, animals and soil. Rendering and hunting by the player are task C.

**Public API**
- `Animals::new(&AnimalRegistry, AnimalsConfig, ForagePort) -> (Animals, AnimalsHandle)`: a `cw_sim::Subsystem` (name `animals`, rate 1; **register it after the plants**, so graze results arrive in the tick they are served). Settles every chunk it is woken for. Implements `invariants()` (exact books, ids sorted, sane state), `state_hash()` and `summary()`. `spawn` / `animal_mut` set a scene up before the run; `set_soil_moisture` adds the hydro's surface water to the liquid voxels as drinking places.
- `AnimalsHandle` (thread safe, cheap to clone): `snapshot() -> Arc<AnimalsSnapshot>` (`AnimalView` per animal for the renderer, counts per species, ledger, stats), commands `spawn`, `cull`, `cull_species` (`CullMode::Soil` or `Harvest`), applied at the next tick.
- `locomotion::Terrain`: `footing`, `advance`, `snap`, `has_water`. Ground is solid or granular and not `canopy_permeable`, so animals walk through grass and under crowns, not through trunks or rock. Steps of up to 3 voxels, free space as tall as the body (at most 6 voxels), wading up to 0.3 m, never outside the loaded world.
- `ai`: `Grid` (spatial hash, sorted entries) and `decide` (flee, drink, eat or hunt, wander).
- `AnimalLedger`, `AnimalStats`, `split_intake`.

**Model.**
- Time: ageing, hunger, thirst, metabolism and cooldowns at game time (`AnimalsConfig::time_factor`, default 36); walking and running are physical m/s.
- Needs: energy falls by `1 / energy_reserve_days` per game day, hydration by `1 / hydration_reserve_days`. Eating `food_need_kg_per_day` a day holds energy steady (a bite is `intake_multiplier` times the daily rate while grazing). Starvation, thirst and old age kill; so does a predator.
- Behaviour, in priority order, once per `decide_period_ticks` (staggered by id, randomness from `SimContext::rng`): flee the nearest animal whose `prey_max_mass_kg` covers me (within `flee_radius_m`); drink when hydration < 0.45 (until 0.95); eat when energy < 0.75 (until 0.95): predators chase the nearest valid prey of another species (they give up after `max_chase_s` and rest), grazers walk to the nearest cell of the forage map found by random look-outs (or to where they last grazed); reproduce when adult, fed, hydrated and off cooldown; else wander or stand. No pathfinding, no all-pairs sensing.
- Body: element stock grows from birth to the full-grown stock at `maturity_frac_of_lifespan` of the lifespan; mass is read from the nitrogen held.
- Books, per element in micrograms: `spawned + foraged_in == living + deposited_out + respired_out + harvested_out`, exact at every tick.
  - Eating: `assimilation_efficiency` of each element is digested; the body takes it up to its stock for its age, surplus carbon is respired, surplus N, P, K and the undigested part are deposited to the soil (`ForagePort::deposit_organic`).
  - Predation: the prey's whole stock is the intake of the predator (same rule); the rest, carcass and bones, goes to the soil where the prey stood.
  - Metabolism: carbon is burnt from the body into `respired_out`.
  - Birth: the mother hands each young exactly the stock of a newborn; nothing is created.
  - Death and culls: the whole body goes to the soil (or to `harvested_out` for `CullMode::Harvest`).
- Port timing: graze results are split among the requesters of a cell in id order with integer remainders. With the plants registered first, `plants.grazed == animals.foraged_in` at the end of every tick and `plants.organic_in + deposit_in_transit_ug == animals.deposited_out`.
- Water drunk is only counted (`drunk_l`): the hydro offers no port to take it from yet.

**Dependencies.** `cw_core`, `cw_data`, `cw_voxel`, `cw_sim`, `glam`, `ron`, `serde`, `thiserror`. No dependency on `cw_sim_plants`, `cw_sim_hydro` or `cw_render`; the plants are a dev-dependency of the tests only.

**Tests.** `cargo test -p cw_sim_animals`; benchmark: `cargo test -p cw_sim_animals --release --test animals -- --ignored --nocapture bench_animals_tick`.

**Harvesting and reload (M7b task C).** `AnimalsHandle::harvest_id(id)` and `harvest_near(pos_m, radius_m)` queue a `CullMode::Harvest` for the next tick and return a `HarvestedAnimal` (state at the last snapshot; `None` if it is not alive in the snapshot or a harvest of it is already queued). The whole body is booked as `harvested_out_ug`, so the books stay exact. `AnimalView` now carries `elements_ug`. `AnimalsHandle::reload` / `take_reload_result` hand over reloaded `animals.ron` data, applied at the next tick if the species and their order are unchanged. `Animals::publish_initial` publishes animals added before the run, so a paused simulation can still be drawn.

**Understory cover and browsing (R6 Stage 4).** `UnderstorySpot { pos_xz, y_m, radius_m, cover, browseable }` and `UnderstoryIndex` (an 8 m grid, sorted into canonical order and deduplicated, so the order the spots come in never matters; radius clamped to 4 m). The app fills it through `AnimalsHandle::set_understory(spots)` (applied at the next tick; included in `state_hash`); this crate never sees the renderer. Behaviour is chosen by species flags in `animals.ron`, never by name:
- `seeks_shrub_cover`: a fleeing animal runs for the nearest cover spot within `cover_search_m` that does not lie towards the threat (`cover_max_threat_cos`) and is farther from it than the shrunk alert radius. Once inside (`cover_margin_m`) it switches to `BehaviorState::Hide`: it creeps (`hide_speed_frac` of walking) towards the centre and only flees again when a threat comes within `hide_alert_frac` of `flee_radius_m`. It does not reproduce while hiding.
- `browses_shrubs`: a hungry grazer first looks for the nearest browseable spot within `browse_search_m` with edible forage at its edge, walks to the perimeter (`SeekFood`) and browses there (`BehaviorState::Browse`, within `browse_reach_m` of the edge). Browsing takes forage through the same `ForagePort` graze requests as grazing, so the books are unchanged.
- Tests: `tests/understory.rs` (hide, alert radius, browse, exact C/N/P/K books with hiding and browsing, determinism whatever the order of the spots); the shared scenes are in `tests/common/mod.rs`.

**Saving (R11 stage 3, `save.rs`).** `Animals::to_save() -> AnimalsSave` and `restore(&AnimalsSave)`; while the simulation runs, `AnimalsHandle::request_save` and `take_save`. Versioned RON with the species by name, every living agent, the ledger, the counters, and the bites and deposits on their way through the forage port. `restore` checks the books and changes nothing on an error (`AnimalsSaveError`). Tests: `tests/save.rs`.
