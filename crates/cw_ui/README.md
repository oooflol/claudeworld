# cw_ui

Pure egui widgets, formatting helpers and panels (PLAN section 6). Depends only on `egui`: no simulation, render or game crates, so panels take plain values and return what the user asked for. `cw_app` owns the wiring (reading a snapshot, applying the output).

**Public API**
- Formatting (pure, unit tested): `gauge_fraction`, `format_quantity`, `ledger_status` / `LedgerStatus`.
- Widgets: `section_header`, `stat_row`, `bar_gauge`, `ledger_badge`.
- `LabPanelState` (what the Lab window shows and edits: preset, time speed, sun, look mode, status or error) and `LabPanelOutput` (what happened this frame: a preset picked, a speed change, a reload or screenshot request). `LabPanelState::show(ctx, speeds, extra)` draws the window; `extra` draws an app-owned section below (the Plants & Soil section).

**Dependencies.** `egui`.

New panels (animals, industry) go here as a state struct, an output struct and a `show` function.

**Animals section (M7b task C).** `animals_section(ui, &AnimalsPanelData) -> AnimalsPanelOutput`: living total, one row per species (`AnimalsSpeciesRow`: count and biomass) with `spawn` and `cull` buttons, the harvested mass, the C/N/P/K ledger badge and a red line for a refused data reload. The output lists the species indices whose buttons were clicked; `cw_app` maps them to `AnimalsHandle` commands. `total_animals` is the pure helper behind the total.

**Industry section (M8 task C).** `industry_section(ui, &IndustryPanelData) -> IndustryPanelOutput`: machine, pipe and power-link counts, a red warning when vessels have ruptured, one row per machine (`IndustryMachineRow`: temperature in K, pressure in kPa, power in and out in W, vent state, `RUPTURED`) with a per-row `vent` button, the hottest temperature, the buttons *Load Furnace*, *Toggle Furnace Vent* and *Test Overpressure*, the ledger badge and a red line for a refused data reload. The output carries the clicks; `cw_app` maps them to `IndustryHandle` commands.
