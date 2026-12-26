//! What the walking player sees: vitals at the bottom left, the tool in hand and the materials to
//! place at the bottom centre, one line under the crosshair and the controls card. Data in,
//! clicks out; dark glass on the landscape like the sculpting strip.

use crate::widgets::{dark_glass, gauge_fraction};
use egui::{Align2, Color32, Context, CornerRadius, FontId, RichText, Sense, Stroke, Ui, Vec2};

/// Distance of the panels from the screen edge, points.
const MARGIN_PT: f32 = 14.0;
/// A bar, points.
const BAR_PT: Vec2 = Vec2::new(120.0, 7.0);
/// Edge of a material slot, points.
const SLOT_PT: f32 = 24.0;
/// The air bar shows below this share.
const AIR_SHOWN_BELOW: f32 = 0.95;
/// A bar turns red below this share.
const LOW: f32 = 0.2;
const TEXT: Color32 = Color32::from_gray(225);
/// Secondary text; still bright enough for the dark glass over a sunlit meadow.
const SOFT: Color32 = Color32::from_gray(205);
const RED: Color32 = Color32::from_rgb(225, 70, 60);
const AMBER: Color32 = Color32::from_rgb(240, 180, 70);

/// How the body does; shares are 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlayerVitals<'a> {
    /// Health.
    pub health: f32,
    /// Oxygen in the body.
    pub air: f32,
    /// Water reserve.
    pub water: f32,
    /// Energy store.
    pub energy: f32,
    /// The player sprints.
    pub sprinting: bool,
    /// Core temperature, degrees Celsius.
    pub core_c: f32,
    /// The core temperatures that need no attention, degrees Celsius.
    pub comfort_c: (f32, f32),
    /// A roof keeps the rain off.
    pub sheltered: bool,
    /// A fire near by warms.
    pub warmed: bool,
    /// Warnings: what hurts, a load that slows the walk.
    pub warnings: &'a [String],
}

impl PlayerVitals<'_> {
    /// Whether the air needs attention.
    pub fn shows_air(&self) -> bool {
        self.air < AIR_SHOWN_BELOW
    }

    /// `Cold` or `Hot` outside the comfort band.
    pub fn temperature_label(&self) -> Option<&'static str> {
        if self.core_c < self.comfort_c.0 {
            Some("Cold")
        } else if self.core_c > self.comfort_c.1 {
            Some("Hot")
        } else {
            None
        }
    }

    /// The pills of what does the body good, with their colours; none out in the open.
    fn comforts(&self) -> impl Iterator<Item = (&'static str, Color32)> {
        [
            (
                self.sheltered,
                "Sheltered",
                Color32::from_rgb(165, 200, 175),
            ),
            (self.warmed, "Warm", Color32::from_rgb(255, 175, 95)),
        ]
        .into_iter()
        .filter_map(|(on, label, color)| on.then_some((label, color)))
    }
}

/// The tool in hand.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HandTool<'a> {
    /// Its name.
    pub name: &'a str,
    /// Mohs hardness.
    pub hardness_mohs: f32,
    /// Dig rate, kg/s of game time.
    pub dig_rate_kg_s: f32,
    /// What is left of its durability, 0 to 1 (`None`: it does not wear).
    pub wear: Option<f32>,
}

/// A material that can be selected with a number key.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlaceSlot<'a> {
    /// Its name.
    pub name: &'a str,
    /// Its colour.
    pub color_srgb: [u8; 3],
    /// Mass carried, kg.
    pub mass_kg: f64,
    /// It is the one that is placed.
    pub selected: bool,
}

/// What the HUD shows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlayerHudData<'a> {
    /// The body (`None`: it has no needs).
    pub vitals: Option<PlayerVitals<'a>>,
    /// The tool in hand.
    pub tool: HandTool<'a>,
    /// The materials on the number keys, in order.
    pub slots: &'a [PlaceSlot<'a>],
    /// What the hands do or cannot do, with the progress.
    pub work: Option<(&'a str, Option<f32>)>,
    /// Something that just happened.
    pub notice: Option<&'a str>,
}

/// What was clicked on the controls card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ControlsOutput {
    /// Back to the game.
    pub resume: bool,
    /// Leave the game.
    pub quit: bool,
}

/// The sound settings on the controls card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundSettings {
    /// Master volume, 0 to 1.
    pub volume: f32,
    /// Nothing sounds.
    pub muted: bool,
    /// There is a device to play on (without one the card says so instead).
    pub available: bool,
}

/// The controls of the player: titled groups of key and action.
pub const CONTROLS: [(&str, &[(&str, &str)]); 4] = [
    (
        "Move",
        &[
            ("W A S D", "Walk"),
            ("Shift", "Sprint (swim down in water)"),
            ("Space", "Jump, swim up"),
            ("V", "Fly / walk"),
        ],
    ),
    (
        "Hands",
        &[
            ("Left click", "Dig, chop (hold)"),
            ("Right click", "Place the selected material"),
            ("1 - 9", "Select a material"),
            ("Q", "Cycle tool"),
            ("H", "Harvest shrubs, pick up loose stones, sticks"),
            ("G", "Pick up a log or rock"),
            ("E", "Drink, use a machine, pick up"),
            ("X", "Eat"),
            ("C", "Roast food at a fire"),
            ("Tab", "Inventory and crafting"),
            ("B", "Cancel crafting"),
        ],
    ),
    (
        "Build",
        &[
            ("Z", "3D sculpt tools and devices"),
            ("K", "Wire devices (Shift+K unwire)"),
            ("U", "Flip a switch"),
            ("M", "Workbench"),
            ("N", "Build a machine (Shift+N take apart)"),
            ("O", "Machine vent"),
            ("J", "Link machines"),
        ],
    ),
    (
        "Other",
        &[
            ("L", "Lantern"),
            ("F1", "This card"),
            ("Esc", "Menu, free the mouse"),
            ("F3", "Debug panel"),
        ],
    ),
];

/// Draws the vitals, the tool strip, the work line under the crosshair and the notice.
pub fn player_hud(ctx: &Context, data: &PlayerHudData<'_>) {
    if let Some(v) = &data.vitals {
        panel(
            ctx,
            "player_vitals",
            Align2::LEFT_BOTTOM,
            Vec2::new(MARGIN_PT, -MARGIN_PT),
            |ui| vitals(ui, v),
        );
    }
    panel(
        ctx,
        "player_hands",
        Align2::CENTER_BOTTOM,
        Vec2::new(0.0, -MARGIN_PT),
        |ui| hands(ui, data),
    );
    if let Some((text, progress)) = data.work {
        line(ctx, "player_work", 66.0, |ui| {
            ui.vertical_centered(|ui| {
                ui.add(egui::Label::new(text).extend());
                if let Some(f) = progress {
                    bar(ui, f, TEXT, false);
                }
            });
        });
    }
    if let Some(text) = data.notice {
        line(ctx, "player_notice", -90.0, |ui| {
            ui.add(egui::Label::new(RichText::new(text).color(AMBER).strong()).extend());
        });
    }
}

/// The one line right under the crosshair: what the keys do to what the player looks at.
pub fn crosshair_prompt(ctx: &Context, text: &str) {
    line(ctx, "crosshair_prompt", 30.0, |ui| {
        ui.add(egui::Label::new(text).extend());
    });
}

/// A passing message under the crosshair, below the prompt and the work line.
pub fn crosshair_toast(ctx: &Context, id: &str, text: &str) {
    line(ctx, id, 110.0, |ui| {
        ui.add(egui::Label::new(text).extend());
    });
}

/// The small reminder in the corner.
pub fn controls_hint(ctx: &Context) {
    panel(
        ctx,
        "controls_hint",
        Align2::RIGHT_BOTTOM,
        Vec2::splat(-MARGIN_PT),
        |ui| {
            ui.label(RichText::new("F1  Controls").color(SOFT));
        },
    );
}

/// The controls card in the middle of the screen; the `sound` settings can be changed on it.
pub fn controls_card(ctx: &Context, sound: &mut SoundSettings) -> ControlsOutput {
    let mut out = ControlsOutput::default();
    egui::Area::new(egui::Id::new("controls_card"))
        .order(egui::Order::Foreground)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            dark_glass(ui).inner_margin(16.0).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Controls").size(18.0).strong());
                    ui.add_space(12.0);
                    out.resume = ui.button("Resume (Esc)").clicked();
                    out.quit = ui.button("Save and quit").clicked();
                });
                ui.add_space(6.0);
                sound_row(ui, sound);
                ui.add_space(6.0);
                ui.horizontal_top(|ui| {
                    for groups in CONTROLS.chunks(2) {
                        ui.vertical(|ui| {
                            for (title, rows) in groups {
                                controls_group(ui, title, rows);
                            }
                        });
                        ui.add_space(18.0);
                    }
                });
            });
        });
    out
}

/// The volume slider and the mute toggle.
fn sound_row(ui: &mut Ui, sound: &mut SoundSettings) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Sound").color(AMBER).strong());
        if !sound.available {
            ui.label(RichText::new("off in this run").color(SOFT));
            return;
        }
        let slider = egui::Slider::new(&mut sound.volume, 0.0..=1.0)
            .custom_formatter(|v, _| format!("{:.0}%", 100.0 * v))
            .custom_parser(|text| {
                let percent: f64 = text.trim().trim_end_matches('%').trim().parse().ok()?;
                Some(percent / 100.0)
            });
        ui.add_enabled(!sound.muted, slider);
        ui.checkbox(&mut sound.muted, "Mute");
    });
}

fn controls_group(ui: &mut Ui, title: &str, rows: &[(&str, &str)]) {
    ui.add_space(6.0);
    ui.label(RichText::new(title).color(AMBER).strong());
    egui::Grid::new(title)
        .num_columns(2)
        .spacing([14.0, 3.0])
        .show(ui, |ui| {
            for (key, action) in rows {
                ui.label(RichText::new(*key).monospace().strong());
                ui.add(egui::Label::new(*action).extend());
                ui.end_row();
            }
        });
}

fn panel(ctx: &Context, id: &str, anchor: Align2, offset: Vec2, content: impl FnOnce(&mut Ui)) {
    egui::Area::new(egui::Id::new(id))
        .anchor(anchor, offset)
        .interactable(false)
        .show(ctx, |ui| dark_glass(ui).show(ui, content));
}

/// A centred line `y` points below the crosshair.
fn line(ctx: &Context, id: &str, y: f32, content: impl FnOnce(&mut Ui)) {
    panel(ctx, id, Align2::CENTER_CENTER, Vec2::new(0.0, y), content);
}

/// A thin bar; it glows at its edge while `active`.
fn bar(ui: &mut Ui, share: f32, color: Color32, active: bool) {
    let (rect, _) = ui.allocate_exact_size(BAR_PT, Sense::hover());
    let round = CornerRadius::same(3);
    let painter = ui.painter();
    painter.rect_filled(rect, round, Color32::from_white_alpha(56));
    let mut filled = rect;
    filled.set_width(rect.width() * share.clamp(0.0, 1.0));
    painter.rect_filled(filled, round, color);
    if active {
        let glow = Stroke::new(1.5, Color32::from_rgb(255, 240, 170));
        painter.rect_stroke(rect.expand(1.5), round, glow, egui::StrokeKind::Outside);
    }
}

fn vital(ui: &mut Ui, label: &str, share: f32, color: Color32, active: bool) {
    let low = share < LOW;
    ui.horizontal(|ui| {
        let name = RichText::new(label).color(if low { RED } else { Color32::WHITE });
        // A fixed width, so the bars line up.
        ui.allocate_ui_with_layout(
            Vec2::new(46.0, 14.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_width(46.0);
                ui.label(name);
            },
        );
        bar(ui, share, if low { RED } else { color }, active);
        let percent = format!("{:>3.0}", share.clamp(0.0, 1.0) * 100.0);
        ui.label(RichText::new(percent).small().monospace().color(SOFT));
    });
}

fn vitals(ui: &mut Ui, v: &PlayerVitals<'_>) {
    ui.spacing_mut().item_spacing.y = 3.0;
    for warning in v.warnings {
        ui.label(RichText::new(warning).small().color(RED));
    }
    if let Some(label) = v.temperature_label() {
        let color = if v.core_c < v.comfort_c.0 {
            Color32::from_rgb(130, 190, 255)
        } else {
            Color32::from_rgb(255, 140, 70)
        };
        let text = format!("{label}  {:.1} °C", v.core_c);
        ui.label(RichText::new(text).small().color(color));
    }
    if v.comforts().next().is_some() {
        ui.horizontal(|ui| {
            for (label, color) in v.comforts() {
                pill(ui, label, color);
            }
        });
    }
    if v.shows_air() {
        vital(ui, "Air", v.air, Color32::from_rgb(150, 200, 235), false);
    }
    let energy = if v.sprinting { "Sprint" } else { "Energy" };
    for (label, share, color, active) in [
        ("Health", v.health, Color32::from_rgb(205, 75, 70), false),
        ("Water", v.water, Color32::from_rgb(75, 155, 215), false),
        (
            energy,
            v.energy,
            Color32::from_rgb(220, 180, 75),
            v.sprinting,
        ),
    ] {
        vital(ui, label, share, color, active);
    }
}

/// A small rounded badge.
fn pill(ui: &mut Ui, label: &str, color: Color32) {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.16))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.55)))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(7, 1))
        .show(ui, |ui| ui.label(RichText::new(label).small().color(color)));
}

/// `hard 7.0   3.6 kg/s`.
fn tool_figures(t: &HandTool<'_>) -> String {
    format!("hard {:.1}   {:.1} kg/s", t.hardness_mohs, t.dig_rate_kg_s)
}

/// Green when fresh, amber when half worn, red near the end.
fn wear_color(left: f32) -> Color32 {
    if left < LOW {
        RED
    } else if left < 0.5 {
        AMBER
    } else {
        Color32::from_rgb(120, 190, 110)
    }
}

fn hands(ui: &mut Ui, data: &PlayerHudData<'_>) {
    ui.horizontal(|ui| {
        let t = &data.tool;
        ui.label(RichText::new(t.name).strong());
        ui.label(RichText::new(tool_figures(t)).color(SOFT));
        if let Some(left) = t.wear {
            bar(ui, left, wear_color(left), false);
            let percent = format!("{:.0}%", (left * 100.0).ceil());
            ui.label(RichText::new(percent).small().monospace());
        }
    });
    if data.slots.is_empty() {
        ui.label(RichText::new("nothing to place").small().color(SOFT));
        return;
    }
    ui.horizontal(|ui| {
        for (i, s) in data.slots.iter().enumerate() {
            slot(ui, i, s);
        }
        let text = match data.slots.iter().find(|s| s.selected) {
            Some(s) => format!("{}  {:.1} kg", s.name, s.mass_kg),
            None => "1-9 selects".to_owned(),
        };
        ui.add(egui::Label::new(text).extend());
    });
}

fn slot(ui: &mut Ui, index: usize, s: &PlaceSlot<'_>) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(SLOT_PT), Sense::hover());
    let [r, g, b] = s.color_srgb;
    let painter = ui.painter();
    let round = CornerRadius::same(4);
    painter.rect_filled(rect, round, Color32::from_rgb(r, g, b));
    let ring = if s.selected {
        Stroke::new(2.5, Color32::WHITE)
    } else {
        Stroke::new(1.0, Color32::from_gray(90))
    };
    painter.rect_stroke(rect, round, ring, egui::StrokeKind::Inside);
    // Readable on pale and dark materials alike.
    let luma = gauge_fraction(
        f64::from(3 * u32::from(r) + 6 * u32::from(g) + u32::from(b)),
        2550.0,
    );
    let ink = if luma > 0.55 {
        Color32::BLACK
    } else {
        Color32::WHITE
    };
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        index + 1,
        FontId::proportional(12.0),
        ink,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const FINE: PlayerVitals<'_> = PlayerVitals {
        health: 1.0,
        air: 1.0,
        water: 0.8,
        energy: 0.6,
        sprinting: false,
        core_c: 37.0,
        comfort_c: (36.0, 38.5),
        sheltered: false,
        warmed: false,
        warnings: &[],
    };

    const SOUND: SoundSettings = SoundSettings {
        volume: 0.7,
        muted: false,
        available: true,
    };

    /// Every text the closure draws.
    fn texts(draw: impl Fn(&Context)) -> String {
        let ctx = Context::default();
        let mut out = String::new();
        // Areas learn their size in a first, invisible pass.
        for _ in 0..2 {
            let shapes = ctx
                .run_ui(egui::RawInput::default(), |ui| draw(ui.ctx()))
                .shapes;
            out = (shapes.iter())
                .filter_map(|s| match &s.shape {
                    egui::Shape::Text(t) => Some(t.galley.text().to_owned() + "\n"),
                    _ => None,
                })
                .collect();
        }
        out
    }

    #[test]
    fn air_and_temperature_show_only_when_they_need_attention() {
        assert!(!FINE.shows_air() && FINE.temperature_label().is_none());
        let bad = PlayerVitals {
            air: 0.94,
            core_c: 35.2,
            ..FINE
        };
        assert!(bad.shows_air());
        assert_eq!(bad.temperature_label(), Some("Cold"));
        let hot = PlayerVitals {
            core_c: 39.0,
            ..FINE
        };
        assert_eq!(hot.temperature_label(), Some("Hot"));
        let shown = |v| {
            let data = PlayerHudData {
                vitals: Some(v),
                ..PlayerHudData::default()
            };
            texts(|ctx| player_hud(ctx, &data))
        };
        let fine = shown(FINE);
        assert!(fine.contains("Health") && fine.contains("Water") && fine.contains("Energy"));
        assert!(!fine.contains("Sheltered") && !fine.contains("Warm"));
        for (sheltered, warmed) in [(true, false), (false, true), (true, true)] {
            let v = PlayerVitals {
                sheltered,
                warmed,
                ..FINE
            };
            let text = shown(v);
            assert_eq!(text.contains("Sheltered"), sheltered, "{text}");
            assert_eq!(text.contains("Warm"), warmed, "{text}");
        }
        assert!(!fine.contains("Air") && !fine.contains("°C"), "{fine}");
        let bad = shown(bad);
        assert!(bad.contains("Air") && bad.contains("Cold  35.2"), "{bad}");
    }

    #[test]
    fn the_strip_names_the_tool_its_wear_and_the_material_to_place() {
        let slots = [
            PlaceSlot {
                name: "Loam",
                mass_kg: 3.0,
                ..PlaceSlot::default()
            },
            PlaceSlot {
                name: "Slate",
                mass_kg: 12.34,
                selected: true,
                ..PlaceSlot::default()
            },
        ];
        let data = PlayerHudData {
            tool: HandTool {
                name: "Sculpted Axe",
                hardness_mohs: 7.0,
                dig_rate_kg_s: 3.6,
                wear: Some(0.618),
            },
            slots: &slots,
            work: Some(("Digging", Some(0.5))),
            notice: Some("It broke"),
            ..PlayerHudData::default()
        };
        let shown = texts(|ctx| player_hud(ctx, &data));
        for want in [
            "Sculpted Axe",
            "hard 7.0   3.6 kg/s",
            "62%",
            "Slate  12.3 kg",
            "Digging",
            "It broke",
        ] {
            assert!(shown.contains(want), "{want} in {shown}");
        }
        let hand = PlayerHudData::default();
        let shown = texts(|ctx| player_hud(ctx, &hand));
        assert!(shown.contains("nothing to place") && !shown.contains('%'));
    }

    #[test]
    fn the_card_lists_every_control_and_no_key_twice() {
        let shown = texts(|ctx| {
            let mut sound = SOUND;
            assert_eq!(controls_card(ctx, &mut sound), ControlsOutput::default());
            assert_eq!(sound, SOUND, "drawing changes nothing");
            controls_hint(ctx);
            crosshair_prompt(ctx, "[U] Flip switch");
        });
        let mut keys: Vec<&str> = Vec::new();
        for (key, action) in CONTROLS.iter().flat_map(|(_, rows)| *rows) {
            assert!(shown.contains(key) && shown.contains(action), "{action}");
            assert!(!keys.contains(key), "{key}");
            keys.push(key);
        }
        for key in ["V", "Q", "H", "Z", "N", "E", "K", "U", "L", "M", "Shift"] {
            assert!(keys.contains(&key), "{key}");
        }
        assert!(shown.contains("F1  Controls") && shown.contains("Flip switch"));
        assert!(shown.contains("70%") && shown.contains("Mute"), "{shown}");
        let silent = texts(|ctx| {
            let mut sound = SoundSettings {
                available: false,
                ..SOUND
            };
            controls_card(ctx, &mut sound);
        });
        assert!(silent.contains("off in this run") && !silent.contains("Mute"));
    }
}
