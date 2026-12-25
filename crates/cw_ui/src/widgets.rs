//! Small widgets and the pure helpers behind them.

use egui::{Color32, RichText, Ui};

/// `value / max` clamped to `0..=1`; zero for a non-positive, NaN or infinite `max`, or a NaN
/// `value`.
pub fn gauge_fraction(value: f64, max: f64) -> f32 {
    if !(max > 0.0 && max.is_finite()) || value.is_nan() {
        return 0.0;
    }
    (value / max).clamp(0.0, 1.0) as f32
}

/// A quantity with its unit and `decimals` decimals: `format_quantity(0.1234, "kg", 2)` is
/// `"0.12 kg"`. A non-finite value shows as `"n/a"` (without the unit).
pub fn format_quantity(value: f64, unit: &str, decimals: usize) -> String {
    if value.is_finite() {
        format!("{value:.decimals$} {unit}")
    } else {
        "n/a".to_owned()
    }
}

/// State of an exact ledger as shown to the user.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerStatus {
    /// No check has run yet.
    Unchecked,
    /// Every check passed.
    Exact,
    /// Some check failed.
    Drift,
}

/// The status of a ledger from "a check has run" and "all checks passed".
pub fn ledger_status(checked: bool, ok: bool) -> LedgerStatus {
    match (checked, ok) {
        (false, _) => LedgerStatus::Unchecked,
        (true, true) => LedgerStatus::Exact,
        (true, false) => LedgerStatus::Drift,
    }
}

/// Switches `ui` to light text and returns the dark translucent frame the player's panels share:
/// they sit on the landscape, whatever the system theme.
pub fn dark_glass(ui: &mut Ui) -> egui::Frame {
    ui.set_style(egui::Style {
        visuals: egui::Visuals {
            override_text_color: Some(Color32::from_gray(225)),
            ..egui::Visuals::dark()
        },
        ..(**ui.style()).clone()
    });
    egui::Frame::popup(ui.style())
        .fill(Color32::from_black_alpha(215))
        .stroke(egui::Stroke::NONE)
        .shadow(egui::Shadow::NONE)
}

/// A bold section title.
pub fn section_header(ui: &mut Ui, title: &str) {
    ui.label(RichText::new(title).strong());
}

/// A `label: value` row.
pub fn stat_row(ui: &mut Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.label(RichText::new(value).monospace());
    });
}

/// A labelled bar filled to `value / max` (see [`gauge_fraction`]), with `text` inside.
pub fn bar_gauge(ui: &mut Ui, label: &str, value: f64, max: f64, text: &str) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(egui::ProgressBar::new(gauge_fraction(value, max)).text(text));
    });
}

/// A coloured one-line ledger status: grey while unchecked, green when exact, red on drift with
/// the `details` (for example the violations joined by `"; "`).
pub fn ledger_badge(ui: &mut Ui, name: &str, status: LedgerStatus, details: &str) {
    match status {
        LedgerStatus::Unchecked => {
            ui.label(format!("{name}: not checked yet"));
        }
        LedgerStatus::Exact => {
            ui.colored_label(Color32::LIGHT_GREEN, format!("{name} OK"));
        }
        LedgerStatus::Drift => {
            ui.colored_label(Color32::LIGHT_RED, format!("{name} DRIFT: {details}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauge_fraction_clamps_and_survives_bad_input() {
        assert_eq!(gauge_fraction(5.0, 10.0), 0.5);
        assert_eq!(gauge_fraction(-1.0, 10.0), 0.0);
        assert_eq!(gauge_fraction(20.0, 10.0), 1.0);
        assert_eq!(gauge_fraction(1.0, 0.0), 0.0);
        assert_eq!(gauge_fraction(1.0, f64::NAN), 0.0);
        assert_eq!(gauge_fraction(f64::NAN, 1.0), 0.0);
        assert_eq!(gauge_fraction(1.0, f64::INFINITY), 0.0);
    }

    #[test]
    fn quantities_carry_their_unit() {
        assert_eq!(format_quantity(0.1234, "kg", 2), "0.12 kg");
        assert_eq!(format_quantity(12.0, "m3", 0), "12 m3");
        assert_eq!(format_quantity(f64::NAN, "kg", 2), "n/a");
    }

    #[test]
    fn ledger_status_needs_a_check_first() {
        assert_eq!(ledger_status(false, true), LedgerStatus::Unchecked);
        assert_eq!(ledger_status(true, true), LedgerStatus::Exact);
        assert_eq!(ledger_status(true, false), LedgerStatus::Drift);
    }
}
