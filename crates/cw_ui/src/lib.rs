//! Pure egui widgets, formatting helpers and panels. Depends only on `egui`.

mod lab_panel;
mod widgets;

pub use lab_panel::{LabPanelOutput, LabPanelState};
pub use widgets::{
    LedgerStatus, bar_gauge, format_quantity, gauge_fraction, ledger_badge, ledger_status,
    section_header, stat_row,
};
