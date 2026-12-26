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

**Sculpting strip (R9 Stage 1).** `sculpt_hud(ctx, &SculptHudData) -> SculptHudOutput`: the bar at the bottom of the screen while sculpting in the world: material swatches, `SculptMode` tools, undo, blueprints, power switch and the live figures. `SculptToolFigures` (R9 Stage 2) shows the piece as a hand tool with a *Take Tool (T)* button (`SculptHudOutput::take_tool`); the electrical figures show only when `circuit` is set.

**Micro-Voxel Workbench window (R5 Stage 5).** `workbench_window(ctx, &mut WorkbenchPanelState, &WorkbenchPanelData) -> WorkbenchPanelOutput`: blueprint picker with *Load* and *Clear*, a z-slice slider, the tools *Paint* and *Port A/B/...*, a material brush picker (`WorkbenchBrush`, conductors marked), a 32 x 32 slice editor painted with egui shapes (left button places or adds a terminal, right button erases or removes it; terminals are outlined in the port colour; hover shows the cell and material), *Compile Black Box* with the compiled figures (`WorkbenchCompiled`: resistance, mass, triangles, fuse limit and the part that fails, light share, thermal nodes, CG iterations, compile time, hash), and the live bench tester (supply voltage 0-24 V, source resistance, `WorkbenchBench` readouts, a red **FUSE BLOWN** label, *Reset*, the energy ledger badge). A *Placed in world* section (R8 Stage 1) has *Place in World*, *Toggle Power*, *Reset*, *Clear Placed*, the bench battery checkbox, a status line and a table of `WorkbenchPlaced` rows. The output carries `CellEdit`s and clicks; `cw_app` owns the grid and the placed devices. `format_si` is the engineering-notation helper.

**Controls card.** `controls_card(ctx, &mut SoundSettings) -> ControlsOutput`: the key list, the buttons, and the sound row (volume slider, *Mute*); the row is disabled when `SoundSettings::available` is false. `cw_app` copies the settings from and to its audio engine.

**Comforts (R11 stage 3).** `PlayerVitals::{sheltered, warmed}` show the pills `Sheltered` and `Warm` above the vitals; out in the open there are none.
