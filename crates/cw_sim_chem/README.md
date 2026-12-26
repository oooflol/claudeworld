# cw_sim_chem

Industry (PLAN section 5.7; M8 task B): machines as condition containers, the general reaction engine, pipes and pressurised tanks with rupture, power networks, and exact ledgers.

**Responsibility.** A machine is a chamber (integer mg of solids per material, integer µmol of gas per species, a temperature) defined by `machines.ron`. It creates conditions; the engine runs whatever `Process` rules of `reactions.ron` those conditions allow. Nothing here names a material, a species (apart from the `O2` the rules themselves refer to) or a recipe.

**Public API**
- `Industry::new(materials, gases, machines, &reactions, IndustryConfig) -> (Industry, IndustryHandle)`: a `cw_sim::Subsystem` named `industry` (rate 1). It reads no voxels and settles every chunk it is woken for; a rupture wakes the chunk around the vessel. `set_pollution(PollutionPort)` posts the soot of the exhaust. Implements `invariants()` (exact ledgers), `state_hash()` and `summary()`.
- `IndustryHandle` (thread safe): command queue applied at the start of the next tick (`place_machine`, `connect_pipe`, `connect_power`, `load_solid`, `load_gas`, `extract_solid`, `set_vent`, `set_firebox_w`, `add_heat_j`, `set_power_tap_w`) and `reload(machines, &reactions)` (hot reload: new rules and limits at the next tick, placed machines keep their state; refused if the machine names or their order changed) and `snapshot() -> Arc<IndustrySnapshot>` (the pipe and power links as machine id pairs, for drawing; per machine: id, definition, position, `temp_k`, `pressure_pa`, `ruptured`, power in and out, the power and cumulative energy handed to its external tap (`power_exported_w`, `exported_j`), solids and gas inventories and totals; the rupture events; both ledgers; `ledger_ok`).
- Player actions of `IndustryHandle` take effect at once and return exactly what moved, in mg: `plan_charge` (what of the given stock a machine can use), `charge` (all of it or nothing, and lights the fire), `set_lit`, `withdraw`, `collect` (products and ash), `remove` (contents and what `place_built` was told it is built of). `to_save` / `restore` with `IndustrySave::{to_ron, from_ron}` keep a factory as `machines.ron`.
- `Hearth`: the tended fire of kilns, furnaces and boilers. It burns fuel in open air (oxygen and flue gas booked), holds the charge just above the temperature of its process, damps a boiler at 60 % of its rating and is banked when there is nothing to do. `IndustryConfig::fire_time_factor` speeds up the warm-up and unpowered processes over a lit hearth (default 1; the app passes the `game_time_factor` of `tools.ron`).
- `Factory`: the engine without the scheduler (tests, benchmarks). `ChemTables`: the compiled data.

**Model**
- Gas: `P = n R T / V` over the species that exert a pressure (aerosols such as soot do not). Heat capacity is walls + gas (cv) + solids (specific heat).
- Heat: a firebox (`set_firebox_w`, limited by `max_power_in_w`, times the machine `efficiency`) and the combustion of any fuel with a `Combustion` rule (burn rate = `max_power_in_w / heat_of_reaction`, scaled by the rule's oxidiser and temperature factors; needs ignition temperature and oxidiser fraction). Newton cooling `heat_loss_w_k (T - ambient)`.
- Phase change: liquids with `boils_to`, `latent_heat_vaporization_j_kg` and a vapour pressure curve evaporate or condense towards the saturation pressure at the chamber temperature, taking or giving latent heat (a boiler builds real steam pressure; steam condenses on cold walls).
- Process rules: conditions (`min_temp_k`, `max_temp_k`, `min_pressure_pa`, `max_o2_fraction`, power), reactants, then whole milli-batches paced by an integer micro-batch accumulator at `rate_per_s` (scaled by available power). Amounts are whole mg and µmol per batch, booked exactly; the heat taken is `enthalpy_j - work`.
- Vents: a machine with an open vent releases the gas above ambient pressure and a share of its aerosols per second; the soot is posted as `PollutionDeposit` on the hydro cell of the machine.
- Pipes: sorted undirected links with a conductance in mol/(s Pa); the step moves `min(c dP dt, limit x equalising amount)` from high to low pressure in whole µmol, by composition, source loses exactly what the sink gains; the gas carries its enthalpy. A turbine on a link takes `efficiency x dP x Q` as shaft work (at most its rated power) out of its chamber.
- Rupture: a vessel above `max_pressure_pa` or `max_temp_k` releases all its gas (booked as vented), is marked `ruptured` and a `RuptureEvent` is recorded; its solids stay.
- Power: links form networks (union-find); each step the turbines' shaft energy first serves the external taps of the network (`set_power_tap_w` on any of its machines: loads outside the factory, such as placed micro-components), then the electrolysers and crushers in id order; no network hands out more than it produced and no reaction uses more than it was handed.

**Conservation.** For every material `loaded + reacted_delta == in_machines + extracted` and for every gas species `loaded + reacted_delta == in_machines + vented`, in integer mg / µmol, checked by `invariants()` (`reacted_delta` is the signed sum of all batches, combustions and phase changes; the data balance within 2 %, so it is known, not zero). Energy: `work_done <= power_allocated` and `power_allocated + power_exported <= shaft_generated` in joules.

**Not modelled yet.** Per-element ledgers (the mass ledger above closes; the element balance is validated in the data at load), release of a ruptured machine's gas into the atmosphere cell (`AirPort`; it is booked as vented), zone promotion and logistics (M9). Chemistry is looked up per machine every tick; the machine does not remember a recipe.

**Dependencies.** `cw_core`, `cw_data`, `cw_voxel`, `cw_sim` only (dev: `cw_sim_plants` for the pollution test).

**Tests and benchmark.** `cargo test -p cw_sim_chem` (pyrolysis, smelting, calcination, boiler-turbine-electrolyser, power taps, rupture, pollution against real plants, determinism and chunk sleep). `cargo test -p cw_sim_chem --release --test industry bench_industry_tick -- --ignored --nocapture`: 100 machines and 500 pipe links, about 0.04 ms/tick against a napkin floor of about 0.02 ms and a budget of 0.5 ms.

`IndustryHandle::machines()` gives the definitions in use, the new ones after a `reload`.
