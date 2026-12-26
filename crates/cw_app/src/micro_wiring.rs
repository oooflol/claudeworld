//! Wiring placed micro-components in the world (R9 Stage 3): `K` at a device takes its terminal
//! nearest the crosshair and hangs a live wire from it, `K` at another device joins the two;
//! `Shift+K` takes a device's wires off and `U` flips a device open or closed as a switch. In
//! survival mode a wire costs its own mass of metal and gives it back when it is taken off.

use crate::audio::Cue;
use crate::camera::FlyCamera;
use crate::micro_sculpt::{REACH_M, SculptHands, aimed_device, aimed_surface, refusal};
use crate::micro_world::{DEMO_AHEAD_M, MicroWorldTool, build_part, facing_yaw, support_top_m};
use cw_audio::SfxKind;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::glam::{DVec3, Vec3};
use cw_data::MaterialRegistry;
use cw_render_smooth::WireSpan;
use cw_render_smooth::wind::BendActor;
use cw_sim_industry::{
    BenchSupply, Blueprint, DEFAULT_DEVICE_SCALE_M, DEFAULT_SOURCE_RESISTANCE_OHM, DevicePose, Pin,
    PinRef, PlacedMicroDevice, WIRE_SLACK,
};
use cw_voxel::VoxelWorld;
use std::sync::Arc;
use winit::keyboard::KeyCode;

/// Strings a wire from or to the device under the crosshair; with Shift takes its wires off.
pub const WIRE_KEY: KeyCode = KeyCode::KeyK;
/// Flips the device under the crosshair open or closed as a switch.
pub const SWITCH_KEY: KeyCode = KeyCode::KeyU;
/// `--set` key: 1 or 2 stands a switch, a fuse heater and a lamp ahead of the camera, wired in
/// series and running for a minute, for screenshots by night (1) and by day (2).
pub const DEMO_KEY: &str = "wire_demo";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 1] = [DEMO_KEY];
/// How long a message stays, s.
const TOAST_S: f32 = 2.5;
/// The loose end hangs this far ahead when the crosshair meets nothing, m.
const LOOSE_END_M: f32 = 1.5;
/// Id of the wire being strung among the drawn wires.
const PREVIEW_ID: u32 = u32::MAX >> 1;
/// Supply of the demo, V: the lamp near full glow behind the heater and the wires.
const DEMO_V: f64 = 12.5;
/// The demo devices: to the side and beyond [`DEMO_AHEAD_M`], m.
const DEMO_SPOTS: [(Blueprint, f64, f64); 3] = [
    (Blueprint::KnifeSwitch, -0.02, 0.0),
    (Blueprint::FuseHeater, 0.55, 0.15),
    (Blueprint::MicroLamp, 1.1, 0.05),
];

/// Plants part this far around the demo devices, m.
const DEMO_CLEARING_M: f32 = 0.35;

/// Something to do at the crosshair as soon as the world is at hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireAction {
    /// Take a terminal, or join the taken one to this device.
    String,
    /// Take the wires off.
    Remove,
    /// Flip the switch.
    Flip,
}

/// The wiring tool of the app.
pub struct WiringTool {
    registry: Arc<MaterialRegistry>,
    /// The terminal the wire in hand hangs from.
    from: Option<PinRef>,
    actions: Vec<WireAction>,
    demo_pending: bool,
    /// The plants around the demo devices part.
    clearings: Vec<BendActor>,
    /// What the wire in hand would take.
    hint: String,
    note: String,
    toast_s: f32,
}

impl WiringTool {
    /// The tool, and the demo the `--set` overrides ask for.
    pub fn new(registry: Arc<MaterialRegistry>, overrides: &[(String, f32)]) -> Self {
        let demo = crate::sim_hydro::override_value(overrides, DEMO_KEY).unwrap_or(0.0);
        Self {
            registry,
            from: None,
            actions: Vec::new(),
            demo_pending: demo >= 0.5,
            clearings: Vec::new(),
            hint: String::new(),
            note: String::new(),
            toast_s: 0.0,
        }
    }

    /// Asks for `action` at the crosshair (`drawable`: the renderer can show it).
    pub fn request(&mut self, action: WireAction, drawable: bool) {
        if drawable {
            self.actions.push(action);
        } else {
            self.toast("wiring needs --renderer smooth");
        }
    }

    /// Drops the wire in hand; returns whether there was one.
    pub fn cancel(&mut self) -> bool {
        self.from.take().is_some()
    }

    fn toast(&mut self, text: impl Into<String>) {
        self.note = text.into();
        self.toast_s = TOAST_S;
    }

    /// Runs the tool for a frame of `dt_s` on the loaded `world`.
    pub fn frame(
        &mut self,
        world: &VoxelWorld,
        camera: &FlyCamera,
        micro: &mut MicroWorldTool,
        hands: &dyn SculptHands,
        dt_s: f32,
    ) {
        self.toast_s = (self.toast_s - dt_s).max(0.0);
        if self.demo_pending {
            self.demo_pending = !place_demo(world, camera, micro, &self.registry);
            let devices = micro.world().devices().iter();
            self.clearings = devices
                .map(|d| BendActor {
                    pos_m: d.pose.pos_m,
                    radius_m: DEMO_CLEARING_M,
                })
                .collect();
        }
        self.from = (self.from).filter(|p| micro.world().device(p.device).is_some());
        if self.from.is_some() || !self.actions.is_empty() {
            let (eye, dir) = (camera.position_m, camera.forward());
            let surface = aimed_surface(world, &self.registry, eye, dir).map(|s| s.0);
            let blocked_m = surface.unwrap_or(f32::INFINITY);
            for action in std::mem::take(&mut self.actions) {
                let aimed = aimed_device(micro.world().devices(), eye, dir, blocked_m);
                let Some(at) = aimed.map(|d| (d.id, aimed_pin(d, eye, dir))) else {
                    self.toast(format!("no device under the crosshair within {REACH_M} m"));
                    continue;
                };
                self.act(action, at, micro, hands);
            }
            micro.preview = self.preview(eye, dir, surface, micro);
        } else {
            micro.preview = None;
        }
        // Metal of wires that came off, or went with their device.
        let back = micro.take_salvage();
        if !back.is_empty()
            && !hands.is_free()
            && let Err((id, why)) = hands.exchange(&[], &back)
        {
            tracing::error!("wire metal lost: {}", refusal(&self.registry, id, &why));
        }
    }

    fn act(
        &mut self,
        action: WireAction,
        (id, pin): (u32, Option<Pin>),
        micro: &mut MicroWorldTool,
        hands: &dyn SculptHands,
    ) {
        match (action, pin) {
            (WireAction::Remove, _) => {
                let n = micro.disconnect(id);
                if n > 0 {
                    micro.cues.push(Cue::hand(SfxKind::WireClick));
                }
                self.toast(format!("{n} wires taken off device {id}"));
            }
            (_, None) => self.toast("it has no terminals: pin ports A and B first (Z)"),
            (WireAction::Flip, _) => {
                let on = micro.flip(id);
                micro.cues.push(Cue::hand(SfxKind::SwitchSnap));
                self.toast(if on { "switch closed" } else { "switch open" });
            }
            (WireAction::String, Some(pin)) => match self.from {
                // Again at the same device: its other terminal.
                Some(from) if from.device == id => {
                    self.from = Some(PinRef {
                        pin: from.pin.other(),
                        ..from
                    });
                }
                Some(from) => self.join(from, PinRef { device: id, pin }, micro, hands),
                None => {
                    self.from = Some(PinRef { device: id, pin });
                    micro.cues.push(Cue::hand(SfxKind::WireClick));
                }
            },
        }
        micro.save_if_dirty();
    }

    /// Joins two terminals if the player has the metal for it; the wire stays in hand if not.
    fn join(
        &mut self,
        from: PinRef,
        to: PinRef,
        micro: &mut MicroWorldTool,
        hands: &dyn SculptHands,
    ) {
        let length_m = match micro.world().wire_length_m(from, to) {
            Ok(l) => l,
            Err(e) => return self.toast(e.to_string()),
        };
        let Some(stock) = micro.wire_stock() else {
            return self.toast("there is no metal for wires");
        };
        let cost = [(stock.material, stock.mass_mg(length_m))];
        if !hands.is_free()
            && let Err((id, why)) = hands.exchange(&cost, &[])
        {
            return self.toast(refusal(&self.registry, id, &why));
        }
        // The length was accepted above, so this wire is, too.
        match micro.connect(from, to) {
            Ok(()) => {
                self.from = None;
                micro.cues.push(Cue::hand(SfxKind::WireClick));
                self.toast(format!("wired: {}", self.price(length_m, micro)));
            }
            Err(e) => self.toast(e),
        }
    }

    fn price(&self, length_m: f32, micro: &MicroWorldTool) -> String {
        micro.wire_stock().map_or_else(String::new, |s| {
            let name = self.registry.get(s.material);
            let name = name.map_or("?", |m| m.display_name.as_str());
            let grams = s.mass_mg(length_m) as f64 * 1.0e-3;
            format!("{length_m:.2} m, {grams:.1} g {name}")
        })
    }

    /// The wire in hand: to the terminal it would join, else to where the crosshair points.
    fn preview(
        &mut self,
        eye: DVec3,
        dir: Vec3,
        surface_m: Option<f32>,
        micro: &MicroWorldTool,
    ) -> Option<WireSpan> {
        let from = self.from?;
        let device = micro.world().device(from.device)?;
        let start = device.pin_position_m(from.pin)?;
        let ground = device.pose.pos_m.y;
        let blocked_m = surface_m.unwrap_or(f32::INFINITY);
        let other = aimed_device(micro.world().devices(), eye, dir, blocked_m)
            .filter(|d| d.id != from.device)
            .and_then(|d| Some((d, aimed_pin(d, eye, dir)?)));
        let (end, end_ground) = other
            .and_then(|(d, pin)| Some((d.pin_position_m(pin)?, d.pose.pos_m.y)))
            .unwrap_or_else(|| {
                let end = eye + (dir * surface_m.unwrap_or(LOOSE_END_M)).as_dvec3();
                let ground = if surface_m.is_some() { end.y } else { ground };
                (end, ground.min(end.y))
            });
        let length_m = (start.distance(end) * WIRE_SLACK) as f32;
        let pin = |p: Pin| if p == Pin::A { "A" } else { "B" };
        let to = other.map_or_else(String::new, |(d, p)| format!(" to {} of {}", pin(p), d.id));
        self.hint = format!(
            "wire from {} of {}{to}: {}   [K] join   [Esc] drop",
            pin(from.pin),
            from.device,
            self.price(length_m, micro)
        );
        Some(WireSpan {
            id: PREVIEW_ID,
            ends_m: [start, end],
            ground_m: [ground, end_ground],
            length_m,
            material: micro.wire_stock()?.material,
            temp_k: 0.0,
        })
    }

    /// The plants around the demo part.
    pub fn bend_actors(&self) -> &[BendActor] {
        &self.clearings
    }

    /// Draws what the wire in hand takes, or a passing message.
    pub fn hud(&self, ctx: &egui::Context) {
        let text = match (self.toast_s > 0.0, self.from) {
            (true, _) => &self.note,
            (false, Some(_)) => &self.hint,
            (false, None) => return,
        };
        egui::Area::new(egui::Id::new("wiring_hint"))
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -110.0))
            .show(ctx, |ui| {
                cw_ui::dark_glass(ui).show(ui, |ui| ui.label(text));
            });
    }
}

/// The terminal of `d` that lies nearest the ray.
fn aimed_pin(d: &PlacedMicroDevice, eye: DVec3, dir: Vec3) -> Option<Pin> {
    let off = |pin: &Pin| {
        let to = (d.pin_position_m(*pin)? - eye).as_vec3();
        Some((to - dir * to.dot(dir)).length())
    };
    Pin::BOTH
        .into_iter()
        .filter_map(|p| Some((p, off(&p)?)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(p, _)| p)
}

/// Stands the demo circuit on the ground ahead of the camera and runs it warm; returns whether
/// the ground was there.
fn place_demo(
    world: &VoxelWorld,
    camera: &FlyCamera,
    micro: &mut MicroWorldTool,
    registry: &MaterialRegistry,
) -> bool {
    let fwd = camera.forward();
    let ahead = fwd.with_y(0.0).normalize_or(Vec3::Z).as_dvec3();
    let right = DVec3::new(-ahead.z, 0.0, ahead.x);
    let top = (camera.position_m.y / f64::from(VOXEL_SIZE_M)).floor() as i32 + 2;
    let spots = DEMO_SPOTS.map(|(bp, side_m, beyond_m)| {
        let p = camera.position_m + ahead * (DEMO_AHEAD_M + beyond_m) + right * side_m;
        support_top_m(world, registry, p.x, p.z, top).map(|y| (bp, DVec3::new(p.x, y, p.z)))
    });
    let [Some(a), Some(b), Some(c)] = spots else {
        return false;
    };
    let supply = BenchSupply {
        emf_v: DEMO_V,
        source_resistance_ohm: DEFAULT_SOURCE_RESISTANCE_OHM,
    };
    let mut ids = Vec::new();
    for (bp, pos_m) in [a, b, c] {
        match build_part(bp, registry) {
            Ok(part) => {
                // Port A to the left.
                let pose = DevicePose {
                    pos_m,
                    yaw_rad: facing_yaw(fwd) + std::f32::consts::PI,
                    scale_m: DEFAULT_DEVICE_SCALE_M,
                };
                ids.push(micro.place(part, pose, supply));
            }
            Err(e) => tracing::error!("wiring demo: {e}"),
        }
    }
    let pin = |device, pin| PinRef { device, pin };
    for pair in ids.windows(2) {
        if let Err(e) = micro.connect(pin(pair[0], Pin::B), pin(pair[1], Pin::A)) {
            tracing::error!("wiring demo: {e}");
        }
    }
    for id in ids {
        micro.set_power(id, true);
    }
    micro.warm_up();
    for d in micro.world().devices() {
        tracing::info!(id = d.id, reading = ?d.reading(), "wired demo device");
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::micro_sculpt::Mass;
    use cw_core::coords::VoxelPos;
    use cw_core::ids::MaterialId;
    use cw_game::InventoryError;
    use cw_sim_industry::refractory_insulator;
    use cw_voxel::{Voxel, VoxelBounds};
    use std::cell::RefCell;

    /// A purse of loose material.
    struct Purse(RefCell<cw_game::Inventory>);

    impl SculptHands for Purse {
        fn is_free(&self) -> bool {
            false
        }
        fn exchange(
            &self,
            take: &[Mass],
            give: &[Mass],
        ) -> Result<(), (MaterialId, InventoryError)> {
            self.0.borrow_mut().exchange(take, give)
        }
        fn wield(&self, _: cw_game::ToolItem, _: &[Mass]) {}
        fn hand_reach_m(&self) -> f32 {
            2.0
        }
        fn dig_time_factor(&self) -> f32 {
            1.0
        }
    }

    struct Rig {
        tool: WiringTool,
        micro: MicroWorldTool,
        world: VoxelWorld,
        camera: FlyCamera,
        purse: Purse,
    }

    impl Rig {
        /// The demo circuit on a stone floor, its wires taken off.
        fn new() -> Self {
            let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
            let mut world = VoxelWorld::new(VoxelBounds::new(
                VoxelPos::new(-32, -32, -32),
                VoxelPos::new(32, 32, 32),
            ));
            let stone = refractory_insulator(&reg).expect("stone");
            for x in -32..32 {
                for z in -32..32 {
                    world.set(VoxelPos::new(x, -1, z), Voxel::from_material(stone));
                }
            }
            let mut r = Self {
                tool: WiringTool::new(Arc::clone(&reg), &[(DEMO_KEY.to_owned(), 1.0)]),
                micro: MicroWorldTool::new(reg, None, &[]),
                world,
                camera: FlyCamera::new(DVec3::new(0.05, 1.0, 0.05), 20.0, -20.0),
                purse: Purse(RefCell::default()),
            };
            r.frame();
            r
        }

        fn frame(&mut self) {
            self.tool.frame(
                &self.world,
                &self.camera,
                &mut self.micro,
                &self.purse,
                1.0 / 60.0,
            );
            self.micro.step(None, 1.0 / 60.0);
        }

        fn aim(&mut self, device: u32, pin: Pin) {
            let d = self.micro.world().device(device).expect("device");
            let to = (d.pin_position_m(pin).expect("pin") - self.camera.position_m).as_vec3();
            self.camera.pitch = (to.y / to.length()).asin();
            self.camera.yaw = facing_yaw(to);
        }

        fn at(&mut self, action: WireAction, device: u32, pin: Pin) {
            self.aim(device, pin);
            self.tool.request(action, true);
            self.frame();
        }

        fn metal_mg(&self) -> u64 {
            let id = self.micro.wire_stock().expect("metal").material;
            self.purse.0.borrow().material_mg(id)
        }

        fn lumens(&self, device: u32) -> f64 {
            let d = self.micro.world().device(device).expect("device");
            d.reading().light_lm
        }
    }

    #[test]
    fn the_demo_runs_and_its_switch_works() {
        let mut r = Rig::new();
        assert_eq!(r.micro.world().wires().len(), 2);
        assert_eq!(r.micro.instances().len(), 5, "devices and wires");
        let lit = r.lumens(3);
        assert!(lit > 100.0, "{lit} lm");
        r.at(WireAction::Flip, 1, Pin::A);
        assert!(r.tool.note.contains("open"));
        assert_eq!(r.micro.cues, [Cue::hand(SfxKind::SwitchSnap)]);
        assert_eq!(r.lumens(3), 0.0);
        let up = r.micro.instances()[0].mesh.key;
        r.at(WireAction::Flip, 1, Pin::A);
        assert!(r.lumens(3) > 0.0);
        assert_ne!(r.micro.instances()[0].mesh.key, up, "the lever moves");
        // A circuit nobody switched on is switched on by its switch.
        for id in 1..=3 {
            r.micro.set_power(id, false);
        }
        r.frame();
        assert_eq!(r.lumens(3), 0.0);
        r.at(WireAction::Flip, 1, Pin::A);
        assert!(r.lumens(3) > 0.0);
    }

    #[test]
    fn wires_cost_their_metal_and_give_it_back() {
        let mut r = Rig::new();
        r.at(WireAction::Remove, 1, Pin::A);
        r.at(WireAction::Remove, 3, Pin::A);
        assert!(r.micro.world().wires().is_empty());
        assert!(r.metal_mg() > 5_000, "{} mg", r.metal_mg());
        // Some more, for a longer wire than those of the demo.
        let metal = r.micro.wire_stock().expect("metal").material;
        r.purse.0.borrow_mut().add(metal, 50_000).expect("add");
        let all = r.metal_mg();
        // A terminal, a live wire, the other device.
        r.at(WireAction::String, 1, Pin::B);
        assert_eq!(r.tool.from.map(|p| p.pin), Some(Pin::B));
        r.aim(3, Pin::A);
        r.frame();
        let hanging = r.micro.preview.expect("preview");
        let pin = |id: u32, pin| r.micro.world().device(id).expect("d").pin_position_m(pin);
        assert_eq!(Some(hanging.ends_m[0]), pin(1, Pin::B));
        assert_eq!(Some(hanging.ends_m[1]), pin(3, Pin::A));
        r.micro.cues.clear();
        r.at(WireAction::String, 3, Pin::A);
        assert_eq!(r.micro.cues, [Cue::hand(SfxKind::WireClick)]);
        let wire = r.micro.world().wires()[0];
        assert_eq!((wire.from.pin, wire.to.pin), (Pin::B, Pin::A));
        let cost = r.micro.wire_stock().expect("metal").mass_mg(wire.length_m);
        assert_eq!(r.metal_mg(), all - cost);
        assert!(r.tool.from.is_none());
        // The same device twice changes the terminal; dropping costs nothing.
        r.at(WireAction::String, 1, Pin::B);
        r.at(WireAction::String, 1, Pin::B);
        assert_eq!(r.tool.from.map(|p| p.pin), Some(Pin::A));
        assert!(r.tool.cancel() && !r.tool.cancel());
        r.frame();
        assert!(r.micro.preview.is_none());
        assert_eq!(r.metal_mg(), all - cost);
        // Taking the device away gives the metal of its wire back.
        r.micro.remove(3);
        r.frame();
        assert_eq!(r.metal_mg(), all);
        // Without metal there is no wire, and it stays in hand.
        r.purse = Purse(RefCell::default());
        r.at(WireAction::String, 1, Pin::B);
        r.at(WireAction::String, 2, Pin::A);
        assert!(r.tool.note.contains("not enough"), "{}", r.tool.note);
        assert!(r.micro.world().wires().is_empty() && r.tool.from.is_some());
        // Nothing under the crosshair.
        r.camera.pitch = 1.2;
        r.tool.request(WireAction::String, true);
        r.frame();
        assert!(r.tool.note.contains("no device"));
    }
}
