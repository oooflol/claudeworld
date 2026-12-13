# cw_ui

Pure egui widgets, formatting helpers and panels (PLAN section 6). Depends only on `egui`: no simulation, render or game crates, so panels take plain values and return what the user asked for. `cw_app` owns the wiring (reading a snapshot, applying the output).

**Public API**
- Formatting (pure, unit tested): `gauge_fraction`, `format_quantity`, `ledger_status` / `LedgerStatus`.
- Widgets: `section_header`, `stat_row`, `bar_gauge`, `ledger_badge`.
- `LabPanelState` (what the Lab window shows and edits: preset, time speed, sun, look mode, status or error) and `LabPanelOutput` (what happened this frame: a preset picked, a speed change, a reload or screenshot request). `LabPanelState::show(ctx, speeds, extra)` draws the window; `extra` draws an app-owned section below (the Plants & Soil section).

**Dependencies.** `egui`.

New panels (animals, industry) go here as a state struct, an output struct and a `show` function.
