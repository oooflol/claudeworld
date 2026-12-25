//! The "Micro-Voxel Workbench" window: blueprint loader, a 2D z-slice editor of the 32^3 grid
//! (paint, erase, port terminals), the black-box compile figures, the live bench tester and the
//! devices placed in the world (place, power, readout). Data in, clicks and edits out; the app
//! owns the grid, the compiler and the placed devices.

use crate::widgets::{format_quantity, section_header};
use egui::{Color32, Context, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, Vec2};

/// Edge of the grid in cells.
pub const WORKBENCH_DIM: usize = 32;
/// Screen size of one slice cell, points.
const CELL_PT: f32 = 9.0;
/// Outline colours of the port terminals, by port index.
const PORT_COLORS: [Color32; 4] = [
    Color32::from_rgb(255, 80, 80),
    Color32::from_rgb(80, 160, 255),
    Color32::from_rgb(120, 230, 120),
    Color32::from_rgb(240, 200, 60),
];

/// A material the brush can paint.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkbenchBrush {
    /// Display name.
    pub name: String,
    /// Base colour, sRGB.
    pub color_srgb: [u8; 3],
    /// Whether it conducts.
    pub conductor: bool,
}

/// What a click on the slice does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorkbenchTool {
    /// Left button paints the brush material, right button erases.
    #[default]
    Paint,
    /// Left button makes the cell a terminal of port `n`, right button removes it.
    Port(usize),
}

/// Settings the user edits; the app keeps them between frames.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkbenchPanelState {
    /// Selected blueprint.
    pub blueprint: usize,
    /// Z slice shown, `0..32`.
    pub slice_z: u8,
    /// Selected brush.
    pub brush: usize,
    /// Active tool.
    pub tool: WorkbenchTool,
    /// Open-circuit voltage of the bench supply, V.
    pub voltage_v: f32,
    /// Internal resistance of the bench supply, mOhm.
    pub source_resistance_mohm: f32,
}

impl Default for WorkbenchPanelState {
    fn default() -> Self {
        Self {
            blueprint: 0,
            slice_z: 16,
            brush: 0,
            tool: WorkbenchTool::Paint,
            voltage_v: 0.0,
            source_resistance_mohm: 20.0,
        }
    }
}

/// Figures of the last compilation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkbenchCompiled {
    /// Resistance between ports 0 and 1, ohm.
    pub resistance_ohm: f64,
    /// Mass, g.
    pub mass_g: f64,
    /// Triangles of the baked mesh.
    pub triangles: usize,
    /// Steady fuse current, A (`None`: never fails or no current path).
    pub fuse_current_a: Option<f64>,
    /// What melts first at the fuse current.
    pub fuse_part: String,
    /// Wall time of compile + bake, ms.
    pub compile_ms: f64,
    /// Thermal nodes.
    pub nodes: usize,
    /// Conjugate gradient iterations.
    pub cg_iterations: usize,
    /// Share of the power that leaves as light at full glow.
    pub luminous_fraction: f64,
    /// Compiled hash.
    pub hash: u64,
}

/// Live reading of the bench tester.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkbenchBench {
    /// Voltage across the component, V.
    pub terminal_v: f64,
    /// Current, A.
    pub current_a: f64,
    /// Electrical power, W.
    pub power_w: f64,
    /// Joule heat, W.
    pub heat_w: f64,
    /// Luminous flux, lm.
    pub light_lm: f64,
    /// Hot spot temperature, K.
    pub hot_spot_temp_k: f64,
    /// Hottest node, K.
    pub max_temp_k: f64,
    /// The fuse has blown.
    pub blown: bool,
    /// What melted.
    pub failed_part: String,
    /// The energy books close.
    pub ledger_ok: bool,
}

/// One device placed in the world.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkbenchPlaced {
    /// Device id.
    pub id: u32,
    /// What feeds it (`"bench 12.0 V"`, `"turbine #3"`, `"off"`, `"blown"`).
    pub feed: String,
    /// Current, A.
    pub current_a: f64,
    /// Electrical power, W.
    pub power_w: f64,
    /// Luminous flux, lm.
    pub light_lm: f64,
    /// Hot-spot temperature, K.
    pub hot_spot_k: f64,
    /// The fuse has blown.
    pub blown: bool,
}

/// What the window shows.
#[derive(Clone, Debug, Default)]
pub struct WorkbenchPanelData<'a> {
    /// Blueprint labels.
    pub blueprints: &'a [&'a str],
    /// Paintable materials.
    pub brushes: &'a [WorkbenchBrush],
    /// Port names.
    pub port_names: &'a [String],
    /// Brush index of every cell of the slice, `x + 32 y` (`None` = empty).
    pub slice: &'a [Option<usize>],
    /// Port index of every terminal cell of the slice, `x + 32 y`.
    pub slice_ports: &'a [Option<usize>],
    /// Occupied cells of the whole grid.
    pub occupied: usize,
    /// Last compilation.
    pub compiled: Option<&'a WorkbenchCompiled>,
    /// The grid changed since the last compilation.
    pub stale: bool,
    /// Last compile error.
    pub error: Option<&'a str>,
    /// Bench reading (with a compiled component).
    pub bench: Option<&'a WorkbenchBench>,
    /// Devices placed in the world.
    pub placed: &'a [WorkbenchPlaced],
    /// The portable bench battery that feeds placed devices away from a turbine is on.
    pub bench_supply_on: bool,
    /// Last placement or fuse message.
    pub world_status: &'a str,
}

/// One cell edit of the slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellEdit {
    /// Column.
    pub x: u8,
    /// Row (y up).
    pub y: u8,
    /// Left button (paint / add terminal) or right button (erase / remove terminal).
    pub add: bool,
}

/// What the user did this frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkbenchPanelOutput {
    /// Load this blueprint.
    pub load_blueprint: Option<usize>,
    /// Empty the grid.
    pub clear: bool,
    /// Cell edits with the current tool.
    pub edits: Vec<CellEdit>,
    /// Compile the grid.
    pub compile: bool,
    /// Cool the component and close the fuse.
    pub reset_bench: bool,
    /// Place the compiled component on the surface under the crosshair.
    pub place: bool,
    /// Remove every placed device.
    pub clear_placed: bool,
    /// Switch every placed device on (or off if any is on).
    pub toggle_power: bool,
    /// Switch the portable bench battery on or off.
    pub toggle_bench_supply: bool,
    /// Cool the placed devices and close their fuses.
    pub reset_placed: bool,
}

/// Engineering notation with three significant digits and an `n`, `u`, `m`, `k` or `M`
/// prefix: `format_si(3.255e-5, "Ohm")` is `"32.5 uOhm"`.
pub fn format_si(value: f64, unit: &str) -> String {
    if !value.is_finite() {
        return "n/a".to_owned();
    }
    if value == 0.0 {
        return format!("0 {unit}");
    }
    let prefixes = [
        (1e6, "M"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "u"),
        (1e-9, "n"),
    ];
    let (scale, p) = prefixes
        .iter()
        .find(|(s, _)| value.abs() >= *s)
        .copied()
        .unwrap_or((1e-9, "n"));
    let v = value / scale;
    let decimals = if v.abs() >= 100.0 {
        0
    } else if v.abs() >= 10.0 {
        1
    } else {
        2
    };
    format!("{v:.decimals$} {p}{unit}")
}

fn color(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

/// Draws the workbench window.
pub fn workbench_window(
    ctx: &Context,
    state: &mut WorkbenchPanelState,
    data: &WorkbenchPanelData<'_>,
) -> WorkbenchPanelOutput {
    let mut out = WorkbenchPanelOutput::default();
    let max_h = (ctx.content_rect().height() - 48.0).max(240.0);
    egui::Window::new("Micro-Voxel Workbench")
        .default_pos([ctx.content_rect().width() - 330.0, 24.0])
        .resizable([false, true])
        .vscroll(true)
        .default_height(max_h)
        .max_height(max_h)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("wb_blueprint")
                    .selected_text(data.blueprints.get(state.blueprint).copied().unwrap_or("?"))
                    .show_ui(ui, |ui| {
                        for (i, b) in data.blueprints.iter().enumerate() {
                            ui.selectable_value(&mut state.blueprint, i, *b);
                        }
                    });
                if ui.button("Load").clicked() {
                    out.load_blueprint = Some(state.blueprint);
                }
                out.clear |= ui.button("Clear").clicked();
            });
            ui.add(
                egui::Slider::new(&mut state.slice_z, 0..=(WORKBENCH_DIM as u8 - 1))
                    .text("z slice"),
            );
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.tool, WorkbenchTool::Paint, "Paint");
                for (i, name) in data.port_names.iter().enumerate() {
                    let text = RichText::new(format!("Port {name}"))
                        .color(PORT_COLORS[i % PORT_COLORS.len()]);
                    ui.selectable_value(&mut state.tool, WorkbenchTool::Port(i), text);
                }
            });
            if state.tool == WorkbenchTool::Paint {
                brush_picker(ui, state, data.brushes);
            }
            slice_editor(ui, state, data, &mut out);
            ui.label(
                RichText::new("left: place / add terminal, right: erase / remove")
                    .small()
                    .weak(),
            );
            ui.separator();
            ui.horizontal(|ui| {
                out.compile |= ui
                    .button(RichText::new("Compile Black Box").strong())
                    .clicked();
                ui.label(format!("{} cells", data.occupied));
            });
            if let Some(e) = data.error {
                ui.colored_label(Color32::LIGHT_RED, e);
            } else if data.stale && data.compiled.is_some() {
                ui.colored_label(Color32::YELLOW, "grid changed: recompile");
            }
            if let Some(c) = data.compiled {
                compiled_figures(ui, c);
            }
            if let Some(b) = data.bench {
                ui.separator();
                bench_tester(ui, state, b, &mut out);
            }
            ui.separator();
            placed_devices(ui, data, &mut out);
        });
    out
}

fn placed_devices(
    ui: &mut egui::Ui,
    data: &WorkbenchPanelData<'_>,
    out: &mut WorkbenchPanelOutput,
) {
    section_header(ui, "Placed in world");
    ui.horizontal_wrapped(|ui| {
        out.place |= ui
            .add_enabled(data.compiled.is_some(), egui::Button::new("Place in World"))
            .on_hover_text("at the crosshair, on the bench supply settings above")
            .clicked();
        out.toggle_power |= ui.button("Toggle Power").clicked();
        out.reset_placed |= ui.button("Reset").clicked();
        out.clear_placed |= ui.button("Clear Placed").clicked();
    });
    let mut bench = data.bench_supply_on;
    if ui
        .checkbox(&mut bench, "bench battery (devices out of turbine reach)")
        .changed()
    {
        out.toggle_bench_supply = true;
    }
    if !data.world_status.is_empty() {
        ui.label(RichText::new(data.world_status).small().weak());
    }
    if data.placed.is_empty() {
        ui.label(RichText::new("none placed").weak());
        return;
    }
    egui::Grid::new("wb_placed")
        .num_columns(6)
        .striped(true)
        .show(ui, |ui| {
            for h in ["#", "feed", "I", "P", "light", "hot"] {
                ui.label(RichText::new(h).small().strong());
            }
            ui.end_row();
            for p in data.placed {
                ui.label(format!("{}", p.id));
                if p.blown {
                    ui.label(
                        RichText::new("FUSE BLOWN")
                            .color(Color32::WHITE)
                            .background_color(Color32::from_rgb(170, 20, 20)),
                    );
                } else {
                    ui.label(&p.feed);
                }
                let mono = |v: String| RichText::new(v).monospace();
                ui.label(mono(format_si(p.current_a, "A")));
                ui.label(mono(format_si(p.power_w, "W")));
                ui.label(mono(format_quantity(p.light_lm, "lm", 0)));
                let hot = RichText::new(format_quantity(p.hot_spot_k, "K", 0)).monospace();
                ui.label(if p.hot_spot_k > 798.0 && !p.blown {
                    hot.color(Color32::from_rgb(255, 150, 60))
                } else {
                    hot
                });
                ui.end_row();
            }
        });
}

fn brush_picker(ui: &mut egui::Ui, state: &mut WorkbenchPanelState, brushes: &[WorkbenchBrush]) {
    let label = |b: &WorkbenchBrush| {
        format!(
            "{} {}",
            b.name,
            if b.conductor { "(conductor)" } else { "" }
        )
    };
    ui.horizontal(|ui| {
        if let Some(b) = brushes.get(state.brush) {
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
            ui.painter()
                .rect_filled(rect, CornerRadius::same(2), color(b.color_srgb));
        }
        egui::ComboBox::from_id_salt("wb_brush")
            .selected_text(brushes.get(state.brush).map_or_else(String::new, label))
            .show_ui(ui, |ui| {
                for (i, b) in brushes.iter().enumerate() {
                    let text = RichText::new(label(b)).color(color(b.color_srgb));
                    ui.selectable_value(&mut state.brush, i, text);
                }
            });
    });
}

fn slice_editor(
    ui: &mut egui::Ui,
    state: &WorkbenchPanelState,
    data: &WorkbenchPanelData<'_>,
    out: &mut WorkbenchPanelOutput,
) {
    let n = WORKBENCH_DIM;
    let size = Vec2::splat(CELL_PT * n as f32);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    // A mid-grey checker, so near-black materials (carbon) stand out as well as pale ones.
    painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_gray(92));
    let cell_rect = |x: usize, y: usize| {
        let min = Pos2::new(
            rect.min.x + x as f32 * CELL_PT,
            rect.min.y + (n - 1 - y) as f32 * CELL_PT,
        );
        Rect::from_min_size(min, Vec2::splat(CELL_PT))
    };
    for y in 0..n {
        for x in 0..n {
            let i = x + n * y;
            let r = cell_rect(x, y);
            match data.slice.get(i).copied().flatten() {
                Some(b) => {
                    let c = data.brushes.get(b).map_or([255, 0, 255], |b| b.color_srgb);
                    painter.rect_filled(r, CornerRadius::ZERO, Color32::from_gray(16));
                    painter.rect_filled(r.shrink(0.75), CornerRadius::ZERO, color(c));
                }
                None if (x + y) % 2 == 0 => {
                    painter.rect_filled(r, CornerRadius::ZERO, Color32::from_gray(104));
                }
                None => {}
            }
            if let Some(p) = data.slice_ports.get(i).copied().flatten() {
                painter.rect_stroke(
                    r.shrink(1.0),
                    CornerRadius::ZERO,
                    Stroke::new(1.5, PORT_COLORS[p % PORT_COLORS.len()]),
                    egui::StrokeKind::Inside,
                );
            }
        }
    }
    let Some(pos) = response.hover_pos() else {
        return;
    };
    let x = ((pos.x - rect.min.x) / CELL_PT).floor();
    let y = n as f32 - 1.0 - ((pos.y - rect.min.y) / CELL_PT).floor();
    if !(0.0..n as f32).contains(&x) || !(0.0..n as f32).contains(&y) {
        return;
    }
    let (x, y) = (x as u8, y as u8);
    painter.rect_stroke(
        cell_rect(usize::from(x), usize::from(y)),
        CornerRadius::ZERO,
        Stroke::new(1.0, Color32::WHITE),
        egui::StrokeKind::Inside,
    );
    let i = usize::from(x) + n * usize::from(y);
    let what = data
        .slice
        .get(i)
        .copied()
        .flatten()
        .and_then(|b| data.brushes.get(b))
        .map_or("empty", |b| b.name.as_str());
    response
        .clone()
        .on_hover_text(format!("({x}, {y}, {}) {what}", state.slice_z));
    let (primary, secondary) = ui.input(|i| (i.pointer.primary_down(), i.pointer.secondary_down()));
    if response.is_pointer_button_down_on() || response.clicked() || response.secondary_clicked() {
        if primary || response.clicked() {
            out.edits.push(CellEdit { x, y, add: true });
        } else if secondary || response.secondary_clicked() {
            out.edits.push(CellEdit { x, y, add: false });
        }
    }
}

fn compiled_figures(ui: &mut egui::Ui, c: &WorkbenchCompiled) {
    section_header(ui, "Compiled black box");
    egui::Grid::new("wb_compiled")
        .num_columns(2)
        .show(ui, |ui| {
            let mut row = |k: &str, v: String| {
                ui.label(k);
                ui.label(RichText::new(v).monospace());
                ui.end_row();
            };
            row("Resistance A-B", format_si(c.resistance_ohm, "Ohm"));
            row("Mass", format_quantity(c.mass_g, "g", 3));
            row("Mesh", format!("{} triangles", c.triangles));
            row(
                "Fuse limit",
                c.fuse_current_a
                    .map_or_else(|| "none".to_owned(), |a| format_si(a, "A")),
            );
            if c.fuse_current_a.is_some() {
                row("Fails at", c.fuse_part.clone());
            }
            row(
                "Light share",
                format!("{:.2} %", 100.0 * c.luminous_fraction),
            );
            row(
                "Model",
                format!("{} thermal nodes, {} CG it.", c.nodes, c.cg_iterations),
            );
            row("Compile time", format_quantity(c.compile_ms, "ms", 2));
            row("Hash", format!("{:016x}", c.hash));
        });
}

fn bench_tester(
    ui: &mut egui::Ui,
    state: &mut WorkbenchPanelState,
    b: &WorkbenchBench,
    out: &mut WorkbenchPanelOutput,
) {
    section_header(ui, "Live bench tester");
    ui.add(egui::Slider::new(&mut state.voltage_v, 0.0..=24.0).text("supply V"));
    ui.add(
        egui::Slider::new(&mut state.source_resistance_mohm, 1.0..=1000.0)
            .logarithmic(true)
            .text("source mOhm"),
    );
    egui::Grid::new("wb_bench").num_columns(2).show(ui, |ui| {
        let mut row = |k: &str, v: String| {
            ui.label(k);
            ui.label(RichText::new(v).monospace());
            ui.end_row();
        };
        row("Terminal", format_si(b.terminal_v, "V"));
        row("Current", format_si(b.current_a, "A"));
        row("Power", format_si(b.power_w, "W"));
        row("Heat", format_si(b.heat_w, "W"));
        row("Light", format_quantity(b.light_lm, "lm", 1));
        row("Hot spot", format_quantity(b.hot_spot_temp_k, "K", 0));
        row("Hottest", format_quantity(b.max_temp_k, "K", 0));
    });
    if b.blown {
        ui.label(
            RichText::new(format!("FUSE BLOWN ({})", b.failed_part))
                .color(Color32::WHITE)
                .background_color(Color32::from_rgb(170, 20, 20))
                .strong()
                .size(16.0),
        );
    } else if b.max_temp_k > 798.0 {
        ui.colored_label(Color32::from_rgb(255, 150, 60), "glowing");
    }
    ui.horizontal(|ui| {
        out.reset_bench |= ui.button("Reset").clicked();
        if b.ledger_ok {
            ui.colored_label(Color32::LIGHT_GREEN, "energy ledger OK");
        } else {
            ui.colored_label(Color32::LIGHT_RED, "energy ledger DRIFT");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn si_prefixes() {
        assert_eq!(format_si(3.255e-5, "Ohm"), "32.5 uOhm");
        assert_eq!(format_si(0.84, "Ohm"), "840 mOhm");
        assert_eq!(format_si(1511.7, "A"), "1.51 kA");
        assert_eq!(format_si(12.0, "V"), "12.0 V");
        assert_eq!(format_si(0.0, "W"), "0 W");
        assert_eq!(format_si(f64::INFINITY, "A"), "n/a");
    }

    #[test]
    fn window_runs_headless_and_reports_nothing_without_input() {
        let ctx = Context::default();
        let brushes = vec![WorkbenchBrush {
            name: "Copper".into(),
            color_srgb: [184, 115, 51],
            conductor: true,
        }];
        let slice = vec![Some(0); WORKBENCH_DIM * WORKBENCH_DIM];
        let ports = vec![None; WORKBENCH_DIM * WORKBENCH_DIM];
        let names = vec!["A".to_owned(), "B".to_owned()];
        let compiled = WorkbenchCompiled::default();
        let bench = WorkbenchBench {
            blown: true,
            ..WorkbenchBench::default()
        };
        let data = WorkbenchPanelData {
            blueprints: &["bar"],
            brushes: &brushes,
            port_names: &names,
            slice: &slice,
            slice_ports: &ports,
            occupied: 1024,
            compiled: Some(&compiled),
            stale: true,
            error: None,
            bench: Some(&bench),
            placed: &[WorkbenchPlaced {
                id: 1,
                feed: "bench 12.0 V".into(),
                blown: true,
                ..WorkbenchPlaced::default()
            }],
            bench_supply_on: true,
            world_status: "placed device 1",
        };
        let mut state = WorkbenchPanelState::default();
        let mut out = None;
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            out = Some(workbench_window(ui.ctx(), &mut state, &data));
        });
        assert_eq!(out, Some(WorkbenchPanelOutput::default()));
    }
}
