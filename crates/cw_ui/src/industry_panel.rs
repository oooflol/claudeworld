//! The "Industry" section of the Lab window: machine count, one row per machine (temperature,
//! pressure, power), rupture warnings, the ledger badge and quick-action buttons. Pure data in,
//! button clicks out; the app maps them to the industry handle.

use crate::widgets::{LedgerStatus, format_quantity, ledger_badge, section_header, stat_row};
use egui::{Color32, Ui};

/// One machine row of the Industry section.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IndustryMachineRow {
    /// Identity number of the machine (as the industry numbers them).
    pub id: u64,
    /// Name shown to the player.
    pub display_name: String,
    /// Temperature of the chamber in K.
    pub temp_k: f64,
    /// Pressure of the chamber in Pa.
    pub pressure_pa: f64,
    /// Power taken in, W.
    pub power_in_w: f64,
    /// Power given out, W.
    pub power_out_w: f64,
    /// Whether the vent is open.
    pub vent_open: bool,
    /// Whether the vessel failed.
    pub ruptured: bool,
}

/// What the Industry section shows.
#[derive(Clone, Debug, PartialEq)]
pub struct IndustryPanelData {
    /// One row per machine, in id order.
    pub machines: Vec<IndustryMachineRow>,
    /// Number of pipe links.
    pub pipe_links: usize,
    /// Number of power links.
    pub power_links: usize,
    /// Vessels that failed so far.
    pub ruptures: usize,
    /// State of the inventory books.
    pub ledger: LedgerStatus,
    /// Violations of the books, shown on drift.
    pub details: String,
    /// Result of the last reload of machines or reactions (an error is shown in red).
    pub reload_error: Option<String>,
}

/// The buttons clicked this frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IndustryPanelOutput {
    /// Reload the furnace with ore and charcoal.
    pub load_furnace: bool,
    /// Toggle the vent of the furnace.
    pub toggle_furnace_vent: bool,
    /// Push hydrogen into the pressure tank until it ruptures.
    pub test_overpressure: bool,
    /// Machine whose vent was toggled in its own row.
    pub toggle_vent_of: Vec<u64>,
}

/// Draws the section and returns the clicks.
pub fn industry_section(ui: &mut Ui, data: &IndustryPanelData) -> IndustryPanelOutput {
    let mut out = IndustryPanelOutput::default();
    section_header(ui, "Industry");
    stat_row(
        ui,
        "machines",
        &format!(
            "{} ({} pipes, {} power links)",
            data.machines.len(),
            data.pipe_links,
            data.power_links
        ),
    );
    if data.ruptures > 0 {
        ui.colored_label(
            Color32::LIGHT_RED,
            format!("WARNING: {} vessel(s) ruptured", data.ruptures),
        );
    }
    for m in &data.machines {
        ui.horizontal(|ui| {
            let label = format!(
                "#{} {}: {:.0} K  {:.1} kPa  in {:.0} W  out {:.0} W{}",
                m.id,
                m.display_name,
                m.temp_k,
                m.pressure_pa / 1000.0,
                m.power_in_w,
                m.power_out_w,
                if m.vent_open { "  [vent]" } else { "" }
            );
            if m.ruptured {
                ui.colored_label(Color32::LIGHT_RED, format!("{label}  RUPTURED"));
            } else {
                ui.label(label);
            }
            if !m.ruptured && ui.small_button("vent").clicked() {
                out.toggle_vent_of.push(m.id);
            }
        });
    }
    stat_row(
        ui,
        "hottest",
        &format_quantity(
            data.machines
                .iter()
                .map(|m| m.temp_k)
                .fold(0.0_f64, f64::max),
            "K",
            0,
        ),
    );
    ui.horizontal(|ui| {
        out.load_furnace = ui.button("Load Furnace").clicked();
        out.toggle_furnace_vent = ui.button("Toggle Furnace Vent").clicked();
        out.test_overpressure = ui.button("Test Overpressure").clicked();
    });
    ledger_badge(
        ui,
        "industry ledger (mass, gas)",
        data.ledger,
        &data.details,
    );
    if let Some(e) = &data.reload_error {
        ui.colored_label(
            Color32::LIGHT_RED,
            format!("industry data not applied: {e}"),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_section_draws_without_clicks_when_nothing_is_pressed() {
        let ctx = egui::Context::default();
        let data = IndustryPanelData {
            machines: vec![IndustryMachineRow {
                id: 3,
                display_name: "Boiler".to_owned(),
                temp_k: 450.0,
                pressure_pa: 2.0e5,
                ruptured: true,
                ..IndustryMachineRow::default()
            }],
            pipe_links: 1,
            power_links: 0,
            ruptures: 1,
            ledger: LedgerStatus::Exact,
            details: String::new(),
            reload_error: Some("boom".to_owned()),
        };
        let mut out = None;
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            out = Some(industry_section(ui, &data));
        });
        assert_eq!(out, Some(IndustryPanelOutput::default()));
    }
}
