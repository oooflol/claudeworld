//! Pure egui widgets, formatting helpers and panels. Depends only on `egui`.

mod animals_panel;
mod industry_panel;
mod lab_panel;
mod player_hud;
mod sculpt_hud;
mod widgets;
mod workbench_panel;

pub use animals_panel::{
    AnimalsPanelData, AnimalsPanelOutput, AnimalsSpeciesRow, animals_section, total_animals,
};
pub use industry_panel::{
    IndustryMachineRow, IndustryPanelData, IndustryPanelOutput, industry_section,
};
pub use lab_panel::{LabPanelOutput, LabPanelState};
pub use player_hud::{
    CONTROLS, ControlsOutput, HandTool, PlaceSlot, PlayerHudData, PlayerVitals, SoundSettings,
    controls_card, controls_hint, crosshair_prompt, crosshair_toast, player_hud,
};
pub use sculpt_hud::{
    SculptHudData, SculptHudOutput, SculptLive, SculptMode, SculptToolFigures, sculpt_hud,
};
pub use widgets::{
    LedgerStatus, bar_gauge, dark_glass, format_quantity, gauge_fraction, ledger_badge,
    ledger_status, section_header, stat_row,
};
pub use workbench_panel::{
    CellEdit, WORKBENCH_DIM, WorkbenchBench, WorkbenchBrush, WorkbenchCompiled, WorkbenchPanelData,
    WorkbenchPanelOutput, WorkbenchPanelState, WorkbenchPlaced, WorkbenchTool, format_si,
    workbench_window,
};
