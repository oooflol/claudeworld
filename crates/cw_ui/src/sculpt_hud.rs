//! The strip at the bottom of the screen while sculpting a micro-component in the world:
//! material swatches, tools, undo, blueprints, the power switch and the live compiled figures.
//! Data in, clicks out.

use crate::widgets::format_quantity;
use crate::workbench_panel::{WorkbenchBrush, WorkbenchCompiled, format_si};
use egui::{Align2, Color32, Context, CornerRadius, RichText, Sense, Stroke, Vec2};

/// Edge of a material swatch, points.
const SWATCH_PT: f32 = 26.0;
/// A hot spot above this glows visibly (the Draper point), K.
const GLOW_K: f64 = 798.0;

/// What a click on a voxel does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SculptMode {
    /// Puts a voxel of the active material on the face (with Shift: repaints the voxel).
    #[default]
    Add,
    /// Removes the voxel.
    Carve,
    /// Makes the voxel a terminal of port `n`, or takes the terminal away.
    Port(usize),
}

impl SculptMode {
    /// Every tool with its label and key, in display order.
    pub const ALL: [(Self, &'static str); 4] = [
        (Self::Add, "Add"),
        (Self::Carve, "Carve (X)"),
        (Self::Port(0), "Port A (A)"),
        (Self::Port(1), "Port B (P)"),
    ];
}

/// Live figures of the device in the world.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SculptLive {
    /// Electrical power, W.
    pub power_w: f64,
    /// Luminous flux, lm.
    pub light_lm: f64,
    /// Hot-spot temperature, K.
    pub hot_spot_k: f64,
    /// The fuse has blown.
    pub blown: bool,
}

/// The piece read as a hand tool.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SculptToolFigures {
    /// What it is good for.
    pub name: &'static str,
    /// It can be taken in hand.
    pub ready: bool,
    /// Keenness of the edge, 0 to 1.
    pub sharpness: f32,
    /// Hardness the edge brings to bear (Mohs).
    pub hardness_mohs: f32,
    /// Dig rate, kg/s of game time.
    pub dig_rate_kg_s: f32,
    /// Mass, kg.
    pub mass_kg: f32,
    /// Voxels that do not hang together with it.
    pub loose_voxels: u32,
}

/// What the strip shows.
#[derive(Clone, Copy, Debug, Default)]
pub struct SculptHudData<'a> {
    /// Every sculpting material.
    pub materials: &'a [WorkbenchBrush],
    /// The materials on the number keys, as indices into `materials`.
    pub slots: &'a [usize],
    /// The active slot.
    pub selected: usize,
    /// The active tool.
    pub mode: SculptMode,
    /// Steps that can be undone.
    pub undo_steps: usize,
    /// Starter blueprints.
    pub blueprints: &'a [&'a str],
    /// The device is switched on.
    pub powered: bool,
    /// Figures of the last compilation (`None`: nothing built yet).
    pub compiled: Option<&'a WorkbenchCompiled>,
    /// The piece has terminals: show its electrical figures.
    pub circuit: bool,
    /// The piece as a hand tool (`None`: do not show).
    pub tool: Option<SculptToolFigures>,
    /// Why the component has no working ports yet, or what the last click could not do.
    pub note: &'a str,
    /// The device's last step.
    pub live: SculptLive,
}

/// What the user clicked this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SculptHudOutput {
    /// Make this slot active.
    pub select: Option<usize>,
    /// Put this material on the active slot.
    pub assign: Option<usize>,
    /// Take this tool.
    pub mode: Option<SculptMode>,
    /// Undo the last edit.
    pub undo: bool,
    /// Load this blueprint into the workspace.
    pub load_blueprint: Option<usize>,
    /// Switch the device on or off.
    pub toggle_power: bool,
    /// Take the tool in hand.
    pub take_tool: bool,
    /// Leave the workspace.
    pub exit: bool,
}

/// Draws the strip.
pub fn sculpt_hud(ctx: &Context, data: &SculptHudData<'_>) -> SculptHudOutput {
    let mut out = SculptHudOutput::default();
    egui::Area::new(egui::Id::new("sculpt_hud"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -14.0))
        .show(ctx, |ui| {
            // Dark glass whatever the system theme: it sits on the landscape.
            ui.set_style(egui::Style {
                visuals: egui::Visuals {
                    override_text_color: Some(Color32::from_gray(225)),
                    ..egui::Visuals::dark()
                },
                ..(**ui.style()).clone()
            });
            let glass = egui::Frame::popup(ui.style())
                .fill(Color32::from_black_alpha(215))
                .stroke(Stroke::NONE)
                .shadow(egui::Shadow::NONE);
            glass.show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (slot, material) in data.slots.iter().enumerate() {
                        if let Some(m) = data.materials.get(*material)
                            && swatch(ui, slot, m, slot == data.selected)
                        {
                            out.select = Some(slot);
                        }
                    }
                    ui.menu_button("more", |ui| {
                        egui::ScrollArea::vertical()
                            .max_height(260.0)
                            .show(ui, |ui| {
                                for (i, m) in data.materials.iter().enumerate() {
                                    if ui.button(&m.name).clicked() {
                                        out.assign = Some(i);
                                        ui.close();
                                    }
                                }
                            });
                    });
                    ui.separator();
                    for (mode, label) in SculptMode::ALL {
                        if ui.selectable_label(data.mode == mode, label).clicked() {
                            out.mode = Some(mode);
                        }
                    }
                    ui.separator();
                    let undo = egui::Button::new(format!("Undo ({})", data.undo_steps));
                    out.undo = ui.add_enabled(data.undo_steps > 0, undo).clicked();
                    ui.menu_button("Blueprint", |ui| {
                        for (i, b) in data.blueprints.iter().enumerate() {
                            if ui.button(*b).clicked() {
                                out.load_blueprint = Some(i);
                                ui.close();
                            }
                        }
                    });
                    let power = if data.powered {
                        "Power On"
                    } else {
                        "Power Off"
                    };
                    out.toggle_power = ui.selectable_label(data.powered, power).clicked();
                    out.exit = ui.button("Done (Esc)").clicked();
                });
                ui.horizontal(|ui| out.take_tool = figures(ui, data));
            });
        });
    out
}

fn swatch(ui: &mut egui::Ui, slot: usize, m: &WorkbenchBrush, active: bool) -> bool {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(SWATCH_PT), Sense::click());
    let [r, g, b] = m.color_srgb;
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(r, g, b));
    let ring = if active {
        Stroke::new(2.5, Color32::WHITE)
    } else {
        Stroke::new(1.0, Color32::from_gray(90))
    };
    painter.rect_stroke(rect, CornerRadius::same(4), ring, egui::StrokeKind::Inside);
    // Readable on pale and dark materials alike.
    let bright = 3 * u32::from(r) + 6 * u32::from(g) + u32::from(b) > 1400;
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        slot + 1,
        egui::FontId::proportional(13.0),
        if bright {
            Color32::BLACK
        } else {
            Color32::WHITE
        },
    );
    let kind = if m.conductor {
        "conductor"
    } else {
        "insulator"
    };
    response
        .on_hover_text(format!("{} ({kind})", m.name))
        .clicked()
}

/// The second line; returns whether the tool is to be taken.
fn figures(ui: &mut egui::Ui, data: &SculptHudData<'_>) -> bool {
    let mut take = false;
    if let Some(m) = data
        .slots
        .get(data.selected)
        .and_then(|i| data.materials.get(*i))
    {
        ui.label(RichText::new(&m.name).strong());
        ui.separator();
    }
    let mono = |v: String| RichText::new(v).monospace();
    if let Some(t) = &data.tool {
        ui.label(RichText::new(t.name).strong());
        ui.label(mono(tool_line(t)));
        if t.loose_voxels > 0 {
            ui.label(RichText::new(format!("{} loose", t.loose_voxels)).color(Color32::YELLOW));
        }
        if t.ready {
            take = ui.button("Take Tool (T)").clicked();
        } else {
            ui.label(RichText::new("carve an edge, a point or a blade").weak());
        }
        if data.circuit {
            ui.separator();
        }
    }
    if let Some(c) = data.compiled.filter(|_| data.circuit) {
        let resistance = if c.nodes > 0 && c.resistance_ohm.is_finite() && c.resistance_ohm > 0.0 {
            format_si(c.resistance_ohm, "Ohm")
        } else {
            "open".to_owned()
        };
        ui.label(mono(format!("R {resistance}")));
        ui.label(mono(format_quantity(c.mass_g, "g", 2)));
        let fuse = c
            .fuse_current_a
            .map_or_else(|| "none".to_owned(), |a| format_si(a, "A"));
        ui.label(mono(format!("fuse {fuse}")));
        ui.separator();
        if data.live.blown {
            ui.label(
                RichText::new("FUSE BLOWN")
                    .color(Color32::WHITE)
                    .background_color(Color32::from_rgb(170, 20, 20)),
            );
        }
        ui.label(mono(format_si(data.live.power_w, "W")));
        ui.label(mono(format_quantity(data.live.light_lm, "lm", 0)));
        let hot = mono(format!(
            "hot {}",
            format_quantity(data.live.hot_spot_k, "K", 0)
        ));
        ui.label(if data.live.hot_spot_k > GLOW_K && !data.live.blown {
            hot.color(Color32::from_rgb(255, 150, 60))
        } else {
            hot
        });
    } else if data.compiled.is_none() {
        ui.label(RichText::new("click the work surface to place a voxel").weak());
    }
    if !data.note.is_empty() {
        ui.separator();
        ui.colored_label(Color32::YELLOW, data.note);
    }
    take
}

/// `sharp 88% | hard 6.5 | 2.8 kg/s | 0.82 kg`.
fn tool_line(t: &SculptToolFigures) -> String {
    format!(
        "sharp {:.0}% | hard {:.1} | {:.1} kg/s | {:.2} kg",
        t.sharpness * 100.0,
        t.hardness_mohs,
        t.dig_rate_kg_s,
        t.mass_kg
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_runs_headless_and_reports_nothing_without_input() {
        let ctx = Context::default();
        let materials = [WorkbenchBrush {
            name: "Copper".into(),
            color_srgb: [184, 115, 51],
            conductor: true,
        }];
        let compiled = WorkbenchCompiled::default();
        let axe = SculptToolFigures {
            name: "Axe",
            ready: true,
            sharpness: 0.88,
            hardness_mohs: 6.5,
            dig_rate_kg_s: 2.8,
            mass_kg: 0.82,
            loose_voxels: 1,
        };
        assert_eq!(tool_line(&axe), "sharp 88% | hard 6.5 | 2.8 kg/s | 0.82 kg");
        for (compiled, tool) in [(None, None), (Some(&compiled), Some(axe))] {
            let data = SculptHudData {
                materials: &materials,
                // A slot without a material is skipped.
                slots: &[0, 7],
                blueprints: &["bar"],
                compiled,
                circuit: true,
                tool,
                note: "port B has no terminal",
                live: SculptLive {
                    hot_spot_k: 2000.0,
                    ..SculptLive::default()
                },
                ..SculptHudData::default()
            };
            let mut out = None;
            let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
                out = Some(sculpt_hud(ui.ctx(), &data));
            });
            assert_eq!(out, Some(SculptHudOutput::default()));
        }
    }
}
