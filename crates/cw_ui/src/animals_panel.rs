//! The "Animals" section of the Lab window: counts per species, spawn and cull buttons and the
//! ledger status. Pure data in, button clicks out; the app maps them to the simulation.

use crate::widgets::{LedgerStatus, format_quantity, ledger_badge, section_header, stat_row};
use egui::Ui;

/// One species row of the Animals section.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnimalsSpeciesRow {
    /// Name shown to the player.
    pub display_name: String,
    /// Living animals of the species.
    pub count: u32,
    /// Their mass together, kg.
    pub biomass_kg: f64,
}

/// What the Animals section shows.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimalsPanelData {
    /// One row per species, in the order of the data.
    pub species: Vec<AnimalsSpeciesRow>,
    /// Game days the animals have lived through.
    pub game_days: f64,
    /// State of the C/N/P/K books.
    pub ledger: LedgerStatus,
    /// Violations of the books, shown on drift.
    pub details: String,
    /// Mass of the animals the player harvested, kg.
    pub harvested_kg: f64,
    /// Result of the last reload of the species data (an error is shown in red).
    pub reload_error: Option<String>,
}

/// The buttons clicked this frame; the numbers index [`AnimalsPanelData::species`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AnimalsPanelOutput {
    /// Species to add one animal of.
    pub spawn: Vec<usize>,
    /// Species to remove every animal of (the bodies go to the soil).
    pub cull: Vec<usize>,
}

/// Total number of living animals in `species`.
pub fn total_animals(species: &[AnimalsSpeciesRow]) -> u32 {
    species.iter().map(|s| s.count).sum()
}

/// Draws the section and returns the clicks.
pub fn animals_section(ui: &mut Ui, data: &AnimalsPanelData) -> AnimalsPanelOutput {
    let mut out = AnimalsPanelOutput::default();
    section_header(ui, "Animals");
    stat_row(
        ui,
        "living",
        &format!(
            "{} in {:.1} game days",
            total_animals(&data.species),
            data.game_days
        ),
    );
    for (i, s) in data.species.iter().enumerate() {
        ui.horizontal(|ui| {
            ui.label(format!(
                "{}: {} ({})",
                s.display_name,
                s.count,
                format_quantity(s.biomass_kg, "kg", 1)
            ));
            if ui.small_button("spawn").clicked() {
                out.spawn.push(i);
            }
            if ui.small_button("cull").clicked() {
                out.cull.push(i);
            }
        });
    }
    stat_row(
        ui,
        "harvested",
        &format_quantity(data.harvested_kg, "kg", 2),
    );
    ledger_badge(ui, "animal ledger (C N P K)", data.ledger, &data.details);
    if let Some(e) = &data.reload_error {
        ui.colored_label(
            egui::Color32::LIGHT_RED,
            format!("animal data not applied: {e}"),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(count: u32) -> AnimalsSpeciesRow {
        AnimalsSpeciesRow {
            display_name: "x".to_owned(),
            count,
            biomass_kg: 1.0,
        }
    }

    #[test]
    fn totals_add_up() {
        assert_eq!(total_animals(&[]), 0);
        assert_eq!(total_animals(&[row(6), row(3), row(1)]), 10);
    }

    #[test]
    fn the_section_draws_without_clicks_when_nothing_is_pressed() {
        let ctx = egui::Context::default();
        let data = AnimalsPanelData {
            species: vec![row(2)],
            game_days: 1.0,
            ledger: LedgerStatus::Exact,
            details: String::new(),
            harvested_kg: 0.0,
            reload_error: Some("boom".to_owned()),
        };
        let mut out = None;
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            out = Some(animals_section(ui, &data));
        });
        assert_eq!(out, Some(AnimalsPanelOutput::default()));
    }
}
