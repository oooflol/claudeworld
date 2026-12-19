//! The Lab window: camera presets, time speed, sun, look mode, reload and screenshot buttons.

use egui::{Color32, Context, Ui};

/// What the Lab window shows and edits. The app copies its settings in, calls
/// [`LabPanelState::show`] and copies the edited values back.
#[derive(Clone, Debug, PartialEq)]
pub struct LabPanelState {
    /// Camera preset applied last (1 to 4).
    pub preset: u8,
    /// Index into the speeds passed to [`LabPanelState::show`].
    pub speed_index: usize,
    /// Time of day in hours, shown only.
    pub time_h: f64,
    /// Sun azimuth in degrees.
    pub sun_azimuth_deg: f32,
    /// Sun elevation in degrees.
    pub sun_elevation_deg: f32,
    /// Render look mode (0 baseline, 1 option A, 2 option B).
    pub look_mode: u32,
    /// Result of the last reload or screenshot.
    pub status: String,
    /// Error of the last reload, shown in red until the next success.
    pub error: Option<String>,
}

/// What the user did in the Lab window this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LabPanelOutput {
    /// A camera preset button was clicked (1 to 4).
    pub preset_picked: Option<u8>,
    /// The time speed changed.
    pub speed_changed: bool,
    /// The reload button was clicked.
    pub reload_requested: bool,
    /// The screenshot button was clicked.
    pub shot_requested: bool,
}

impl LabPanelState {
    /// Draws the window. `speeds` are the multipliers of the time buttons; `extra` draws an
    /// app-owned section below the buttons (it is called every frame; it draws its own separator).
    pub fn show(
        &mut self,
        ctx: &Context,
        speeds: &[f64],
        extra: impl FnOnce(&mut Ui),
    ) -> LabPanelOutput {
        let mut out = LabPanelOutput::default();
        let max_panel_h = (ctx.content_rect().height() - 48.0).max(240.0);
        egui::Window::new("Lab")
            .resizable([false, true])
            .vscroll(true)
            .default_height(max_panel_h)
            .max_height(max_panel_h)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    for n in 1..=4u8 {
                        if ui
                            .selectable_label(self.preset == n, format!("{n}"))
                            .clicked()
                        {
                            out.preset_picked = Some(n);
                        }
                    }
                    ui.label("camera presets (keys 1-4)");
                });
                ui.horizontal(|ui| {
                    ui.label("time");
                    for (i, s) in speeds.iter().enumerate() {
                        if ui
                            .selectable_value(&mut self.speed_index, i, format!("{s}x"))
                            .changed()
                        {
                            out.speed_changed = true;
                        }
                    }
                });
                ui.label(format!("time of day {:.1} h", self.time_h));
                ui.add(
                    egui::Slider::new(&mut self.sun_azimuth_deg, 0.0..=360.0).text("sun azimuth"),
                );
                ui.add(
                    egui::Slider::new(&mut self.sun_elevation_deg, -30.0..=90.0)
                        .text("sun elevation"),
                );
                ui.horizontal(|ui| {
                    ui.label("look");
                    for (mode, name) in [(0, "0 Baseline"), (1, "1 Option A"), (2, "2 Option B")] {
                        ui.selectable_value(&mut self.look_mode, mode, name);
                    }
                });
                ui.horizontal(|ui| {
                    out.reload_requested |= ui.button("Reload Data & Shaders (R)").clicked();
                    out.shot_requested |= ui.button("Save Screenshot (F12)").clicked();
                });
                if let Some(e) = &self.error {
                    ui.colored_label(Color32::LIGHT_RED, e);
                } else if !self.status.is_empty() {
                    ui.label(&self.status);
                }
                extra(ui);
            });
        out
    }
}
