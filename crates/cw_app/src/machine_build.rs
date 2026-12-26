//! Building and working machines in the world (R10 Stage 1). `N` opens the machine picker and
//! goes through the definitions, a click puts the machine on the ground under the crosshair;
//! `Shift+N` takes the aimed machine apart. At a machine a line under the crosshair tells how it
//! does: `E` collects or charges it, `O` works its vent, `J` links it to another.

use crate::audio::Cue;
use crate::camera::FlyCamera;
use crate::machine_ops::{self, Hands};
use crate::micro_world::{support_top_m, supports};
use crate::sim_industry::{IndustryTool, corner_m, size_m};
use cw_audio::SfxKind;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, IVec3, Quat, Vec3};
use cw_data::{MachineDef, MachineRole, MaterialRegistry};
use cw_render::DynamicBox;
use cw_render_smooth::machines::FOOTING_M;
use cw_render_smooth::wind::BendActor;
use cw_sim_chem::{MachineId, MachineSnapshot};
use cw_voxel::{UnloadedPolicy, VoxelWorld};
use std::sync::Arc;
use winit::keyboard::KeyCode;

/// Opens the picker and takes the next machine; with Shift takes the aimed machine apart.
pub const BUILD_KEY: KeyCode = KeyCode::KeyN;
/// Collects from, charges and lights the aimed machine.
pub const USE_KEY: KeyCode = KeyCode::KeyE;
/// Opens and closes the vent of the aimed machine.
pub const VENT_KEY: KeyCode = KeyCode::KeyO;
/// Links the aimed machine to the next one it is pressed at, or parts them.
pub const LINK_KEY: KeyCode = KeyCode::KeyJ;
/// How near a machine is worked, m.
pub const REACH_M: f64 = 4.0;
/// How near one is placed, m.
const PLACE_REACH_M: f32 = 8.0;
/// How long a message stays, s.
const TOAST_S: f32 = 3.5;
/// Rows above the aimed surface where the ground may still rise under the footprint.
const RISE_VOXELS: i32 = 4;
/// Half thickness of the edges of the preview, m.
const EDGE_M: f32 = 0.012;
const PREVIEW_ID_BASE: u32 = 0x5C00_0000;

/// Something to do at the crosshair as soon as the world is at hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildAction {
    /// Put the picked machine down.
    Place,
    /// Collect or charge.
    Use,
    /// Open or close the vent.
    Vent,
    /// Take this machine for a link, or link the taken one to it.
    Link,
    /// Take it apart.
    Dismantle,
}

/// Where a picked machine would stand.
#[derive(Clone, Debug, PartialEq)]
pub struct Spot {
    /// Minimum corner.
    pub min: VoxelPos,
    size: Vec3,
    /// Why it cannot stand there.
    pub refused: Option<&'static str>,
}

/// The build tool of the app.
pub struct BuildTool {
    registry: Arc<MaterialRegistry>,
    /// Index of the picked definition while the picker is open, and the last one picked.
    picking: bool,
    picked: usize,
    actions: Vec<BuildAction>,
    /// The machine a link starts from.
    link_from: Option<MachineId>,
    spot: Option<Spot>,
    /// The machine under the crosshair, and its line.
    aimed: Option<(MachineId, String)>,
    hint: String,
    note: String,
    toast_s: f32,
    /// What there is to hear, until the app plays it.
    pub cues: Vec<Cue>,
}

impl BuildTool {
    /// The tool with nothing picked.
    pub fn new(registry: Arc<MaterialRegistry>) -> Self {
        Self {
            registry,
            picking: false,
            picked: 0,
            actions: Vec::new(),
            link_from: None,
            spot: None,
            aimed: None,
            hint: String::new(),
            note: String::new(),
            toast_s: 0.0,
            cues: Vec::new(),
        }
    }

    /// Opens the picker, or takes the next definition of `count`.
    pub fn pick_next(&mut self, count: usize) {
        if self.picking {
            self.picked = (self.picked + 1) % count.max(1);
        }
        self.picking = count > 0;
    }

    /// The picker is open: a click places.
    pub fn is_picking(&self) -> bool {
        self.picking
    }

    /// A machine is under the crosshair.
    pub fn is_aimed(&self) -> bool {
        self.aimed.is_some()
    }

    /// Asks for `action` at the crosshair.
    pub fn request(&mut self, action: BuildAction) {
        self.actions.push(action);
    }

    /// Closes the picker and drops a begun link; returns whether there was one.
    pub fn cancel(&mut self) -> bool {
        let busy = self.picking || self.link_from.is_some();
        self.picking = false;
        self.link_from = None;
        busy
    }

    fn toast(&mut self, text: impl Into<String>) {
        self.note = text.into();
        self.toast_s = TOAST_S;
    }

    /// Runs the tool for a frame of `dt_s` on the loaded `world`; returns whether mass or a
    /// machine changed hands (so both sides are saved together).
    pub fn frame(
        &mut self,
        world: &VoxelWorld,
        camera: &FlyCamera,
        industry: &IndustryTool,
        hands: &mut Hands<'_>,
        dt_s: f32,
    ) -> bool {
        self.toast_s = (self.toast_s - dt_s).max(0.0);
        let (eye, dir) = (camera.position_m, camera.forward());
        let hit = crate::editing::pick(world, &self.registry, eye, dir, UnloadedPolicy::Hit)
            .filter(|h| world.is_loaded(h.voxel.chunk()));
        let ground_m = hit
            .as_ref()
            .map_or(f64::INFINITY, |h| f64::from(h.distance_m));
        let aimed = industry
            .pick(eye, dir.as_dvec3(), REACH_M)
            .filter(|(_, t)| *t <= ground_m)
            .map(|(id, _)| id);
        let snap = industry.handle.snapshot();
        let gone = |id: MachineId| snap.tick > 0 && snap.machine(id).is_none();
        self.link_from = self.link_from.filter(|id| !gone(*id));

        let defs = industry.definitions();
        let def = (defs.iter().nth(self.picked)).filter(|_| self.picking);
        self.spot = def.and_then(|def| {
            let hit = hit.as_ref().filter(|h| h.distance_m <= PLACE_REACH_M)?;
            let at = eye + dir.as_dvec3() * f64::from(hit.distance_m);
            let row = hit.previous.0.y + RISE_VOXELS;
            let mut spot = find_spot(world, &self.registry, def, at, row)?;
            if spot.refused.is_none() && overlaps(industry, &spot) {
                spot.refused = Some("another machine stands there");
            }
            Some(spot)
        });
        if let Some(def) = def {
            let (price, paid) = machine_ops::price(hands, &def.name);
            let state = match &self.spot {
                None => "aim at the ground",
                Some(s) => s
                    .refused
                    .unwrap_or(if paid { "ready" } else { "not enough" }),
            };
            self.hint = format!(
                "Build: {}  ({price})  -  {state}\n[N] next   [click] place   [right click] close",
                def.display_name
            );
        }

        let mut changed = false;
        for action in std::mem::take(&mut self.actions) {
            changed |= self.act(action, aimed, industry, hands);
        }
        self.aimed = aimed.and_then(|id| {
            let m = snap.machine(id)?;
            let def = defs.get(&m.def_name)?;
            Some((id, status_line(m, def, self.link_from, hands)))
        });
        changed
    }

    fn act(
        &mut self,
        action: BuildAction,
        aimed: Option<MachineId>,
        industry: &IndustryTool,
        hands: &mut Hands<'_>,
    ) -> bool {
        if action == BuildAction::Place {
            return self.place(industry, hands);
        }
        let Some(id) = aimed else {
            self.toast(format!(
                "no machine under the crosshair within {REACH_M:.0} m"
            ));
            return false;
        };
        let note = match action {
            BuildAction::Place => return false,
            BuildAction::Use => machine_ops::use_machine(industry, id, hands),
            BuildAction::Dismantle => machine_ops::dismantle(industry, id, hands),
            BuildAction::Vent => {
                let snap = industry.handle.snapshot();
                let open = !snap.machine(id).is_some_and(|m| m.vent_open);
                industry.handle.set_vent(id, open);
                if open { "vent open" } else { "vent shut" }.into()
            }
            BuildAction::Link => match self.link_from.take() {
                Some(from) if from != id => crate::machine_links::toggle(industry, from, id),
                Some(_) => "link dropped".into(),
                None => {
                    self.link_from = Some(id);
                    "now [J] at the other machine".into()
                }
            },
        };
        self.toast(note);
        true
    }

    fn place(&mut self, industry: &IndustryTool, hands: &mut Hands<'_>) -> bool {
        let Some(spot) = self.spot.clone() else {
            self.toast("no ground under the crosshair");
            return false;
        };
        if let Some(why) = spot.refused {
            self.toast(why);
            return false;
        }
        let defs = Arc::clone(industry.definitions());
        let Some(def) = defs.iter().nth(self.picked) else {
            return false;
        };
        match machine_ops::build(industry, &def.name, spot.min, hands) {
            Ok(id) => {
                tracing::info!(id = id.0, kind = def.name, pos = ?spot.min.0, "machine built");
                self.picking = false;
                let middle_m = corner_m(spot.min) + (0.5 * spot.size).as_dvec3();
                self.cues.push(Cue::at(SfxKind::MachinePlace, middle_m));
                self.toast(format!("{} built", def.display_name));
                true
            }
            Err(why) => {
                self.toast(why);
                false
            }
        }
    }

    /// Appends the outline of the machine that would be placed.
    pub fn append_preview(&self, industry: &IndustryTool, out: &mut Vec<DynamicBox>) {
        let Some(spot) = self.spot.as_ref().filter(|_| self.picking) else {
            return;
        };
        let material = industry.signal(spot.refused.is_none());
        let half = 0.5 * spot.size;
        let centre = corner_m(spot.min) + half.as_dvec3();
        for i in 0..12u32 {
            // Four edges along each axis.
            let (axis, corner) = ((i / 4) as usize, i % 4);
            let side = |bit: u32| if corner >> bit & 1 == 1 { 1.0f32 } else { -1.0 };
            let mut at = Vec3::ZERO;
            at[(axis + 1) % 3] = side(0) * half[(axis + 1) % 3];
            at[(axis + 2) % 3] = side(1) * half[(axis + 2) % 3];
            let mut edge = Vec3::splat(EDGE_M);
            edge[axis] = half[axis] + EDGE_M;
            out.push(DynamicBox::new(
                centre + at.as_dvec3(),
                edge,
                Quat::IDENTITY,
                material,
                PREVIEW_ID_BASE + i,
            ));
        }
    }

    /// The line of the picker, or of the aimed machine, for the prompt under the crosshair.
    pub fn line(&self) -> Option<&str> {
        if self.picking {
            return Some(&self.hint);
        }
        self.aimed.as_ref().map(|(_, line)| line.as_str())
    }

    /// Draws passing messages.
    pub fn hud(&self, ctx: &egui::Context) {
        if self.toast_s > 0.0 {
            cw_ui::crosshair_toast(ctx, "machine_note", &self.note);
        }
    }
}

/// The plants around the machines part.
pub fn clearings(industry: &IndustryTool) -> Vec<BendActor> {
    let snap = industry.handle.snapshot();
    let clear = |m: &MachineSnapshot| {
        let size = size_m(industry.definitions().get(&m.def_name)?);
        Some(BendActor {
            pos_m: corner_m(m.pos_voxel) + (0.5 * size).with_y(0.0).as_dvec3(),
            radius_m: 0.9 * size.x.max(size.z),
        })
    };
    snap.machines.iter().filter_map(clear).collect()
}

/// What machine `m` does and what the keys do to it, in one line.
fn status_line(
    m: &MachineSnapshot,
    def: &MachineDef,
    link_from: Option<MachineId>,
    hands: &Hands<'_>,
) -> String {
    let name = &def.display_name;
    if m.ruptured {
        return format!("{name} | BURST | [Shift+N] take apart");
    }
    let mut line = format!(
        "{name} | {:.0} K | {:.0} kPa",
        m.temp_k,
        m.pressure_pa * 1.0e-3
    );
    if def.role == MachineRole::Turbine {
        line += &format!(" | {:.1} kW", m.power_out_w * 1.0e-3);
    }
    let burns = matches!(
        def.role,
        MachineRole::Kiln | MachineRole::Furnace | MachineRole::Boiler
    );
    if burns {
        line += if m.lit {
            " | burning"
        } else {
            " | cold hearth"
        };
        let made: u64 = m.products_mg.iter().map(|p| p.1).sum();
        let main = m.products_mg.iter().max_by_key(|p| (p.1, p.0));
        let what = main.and_then(|p| hands.registry.get(p.0));
        line += &match what {
            Some(what) if !(m.lit && m.charged) => {
                let kg = made as f64 * 1.0e-6;
                format!("   [E] Collect {kg:.1} kg ({})", what.display_name)
            }
            _ => "   [E] Load/Collect".to_owned(),
        };
    }
    line += if m.vent_open {
        "  [O] Shut vent"
    } else {
        "  [O] Open vent"
    };
    line += match link_from {
        Some(from) if from != m.id => "  [J] Link here",
        Some(_) => "  [J] Drop link",
        None => "  [J] Link",
    };
    line
}

/// The spot for `def` centred on `at`: its floor level with the highest ground under it at or
/// below voxel row `from_y`, on a footing where the ground falls away.
pub fn find_spot(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    def: &MachineDef,
    at: DVec3,
    from_y: i32,
) -> Option<Spot> {
    let voxel_m = f64::from(VOXEL_SIZE_M);
    let [w, h, d] = def.size_voxels.map(i32::from);
    let least = |m: f64, n: i32| (m / voxel_m - 0.5 * f64::from(n)).round() as i32;
    let (x0, z0) = (least(at.x, w), least(at.z, d));
    let columns = || (0..d).flat_map(move |z| (0..w).map(move |x| (x0 + x, z0 + z)));
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for (x, z) in columns() {
        let mid = |v: i32| (f64::from(v) + 0.5) * voxel_m;
        let top = support_top_m(world, registry, mid(x), mid(z), from_y)?;
        (low, high) = (low.min(top), high.max(top));
    }
    let y0 = (high / voxel_m).round() as i32;
    let blocked = columns()
        .any(|(x, z)| (0..h).any(|y| supports(registry, world.get(VoxelPos::new(x, y0 + y, z)))));
    let refused = if blocked {
        Some("no room there")
    } else if high - low > f64::from(FOOTING_M) {
        Some("the ground is too steep")
    } else {
        None
    };
    Some(Spot {
        min: VoxelPos::new(x0, y0, z0),
        size: size_m(def),
        refused,
    })
}

/// Whether a machine stands in the spot already.
fn overlaps(industry: &IndustryTool, spot: &Spot) -> bool {
    let cells = |size: Vec3| (size / VOXEL_SIZE_M).round().as_ivec3();
    let (min, max) = (spot.min.0, spot.min.0 + cells(spot.size));
    industry.handle.to_save().machines.iter().any(|m| {
        let Some(def) = industry.definitions().get(&m.kind) else {
            return false;
        };
        let lo = IVec3::from(m.pos_voxel);
        let hi = lo + cells(size_m(def));
        min.cmplt(hi).all() && lo.cmplt(max).all()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::micro_world::{DEMO_LAMP_V, MicroWorldTool, build_part};
    use crate::sim_industry::rig::Rig;
    use cw_data::{RecipesData, ToolsData};
    use cw_game::Inventory;
    use cw_sim_industry::{BenchSupply, Blueprint, DEFAULT_DEVICE_SCALE_M, DevicePose, Feed};
    use cw_voxel::Voxel;

    struct Game {
        rig: Rig,
        tool: BuildTool,
        camera: FlyCamera,
        inventory: Inventory,
        recipes: RecipesData,
        free: bool,
    }

    impl Game {
        fn new() -> Self {
            let rig = Rig::new(None);
            let tools = ToolsData::load_bundled(&rig.materials).expect("tools");
            Self {
                tool: BuildTool::new(Arc::clone(&rig.materials)),
                camera: FlyCamera::new(DVec3::new(0.0, 1.6, 0.0), 0.0, -40.0),
                inventory: Inventory::new(),
                recipes: RecipesData::load_bundled(&rig.materials, &tools).expect("recipes"),
                rig,
                free: true,
            }
        }

        fn frame(&mut self) -> bool {
            let mut hands = Hands {
                free: self.free,
                inventory: &mut self.inventory,
                selected: None,
                registry: &self.rig.materials,
                recipes: &self.recipes,
            };
            let (world, tool) = (&self.rig.world, &self.rig.tool);
            let changed = (self.tool).frame(world, &self.camera, tool, &mut hands, 0.02);
            self.rig.run(1);
            changed
        }

        fn at(&mut self, action: BuildAction) {
            self.tool.request(action);
            self.frame();
            self.frame();
        }

        /// Looks at the point.
        fn aim(&mut self, at: DVec3) {
            let to = (at - self.camera.position_m).as_vec3();
            self.camera.pitch = (to.y / to.length()).asin();
            self.camera.yaw = to.x.atan2(to.z);
        }

        fn pick(&mut self, name: &str) {
            let defs = Arc::clone(self.rig.tool.definitions());
            self.tool.picking = true;
            self.tool.picked = defs
                .iter()
                .position(|d| d.name == name)
                .expect("definition");
        }

        /// Builds machine `name` on the ground at (x, z).
        fn build(&mut self, name: &str, x: f64, z: f64) -> MachineId {
            self.pick(name);
            self.aim(DVec3::new(x, 0.0, z));
            self.frame();
            self.at(BuildAction::Place);
            assert!(!self.tool.is_picking(), "{}", self.tool.note);
            let snap = self.rig.tool.handle.snapshot();
            snap.machines.last().expect("built").id
        }
    }

    #[test]
    fn the_picker_goes_round_and_places_level_with_the_ground() {
        let mut g = Game::new();
        let count = g.rig.tool.definitions().iter().count();
        assert!(!g.tool.cancel());
        for _ in 0..=count {
            g.tool.pick_next(count);
        }
        assert_eq!(g.tool.picked, 0);
        g.frame();
        let spot = g.tool.spot.clone().expect("ground ahead");
        assert_eq!((spot.min.0.y, spot.refused), (0, None));
        let mut boxes = Vec::new();
        g.tool.append_preview(&g.rig.tool, &mut boxes);
        assert_eq!(boxes.len(), 12);
        g.at(BuildAction::Place);
        assert_eq!(g.rig.run(1).machines[0].pos_voxel, spot.min);
        assert_eq!(g.tool.cues.len(), 1);
        // Not twice in one place, nor where nothing is.
        g.tool.pick_next(count);
        g.at(BuildAction::Place);
        assert!(g.tool.note.contains("another machine"), "{}", g.tool.note);
        g.camera.pitch = 1.0;
        g.at(BuildAction::Place);
        assert!(g.tool.note.contains("no ground"));
        assert!(g.tool.cancel());
        assert_eq!(g.rig.run(1).machines.len(), 1);
        assert_eq!(g.tool.cues.len(), 1, "a refusal is silent");
    }

    #[test]
    fn steep_ground_and_walls_are_refused_and_steps_get_a_footing() {
        let mut g = Game::new();
        let stone = g.rig.world.get(VoxelPos::new(0, -1, 0));
        let defs = Arc::clone(g.rig.tool.definitions());
        let def = defs.get("boiler").expect("boiler");
        let raise = |world: &mut VoxelWorld, to: i32| {
            for y in 0..to {
                for z in 10..14 {
                    world.set(VoxelPos::new(10, y, z), stone);
                }
            }
        };
        let at = DVec3::new(1.2, 0.0, 1.2);
        let spot = |world: &VoxelWorld, reg: &MaterialRegistry, row| {
            find_spot(world, reg, def, at, row).expect("spot")
        };
        raise(&mut g.rig.world, 2);
        let s = spot(&g.rig.world, &g.rig.materials, 5);
        assert_eq!((s.min.0.y, s.refused), (2, None));
        raise(&mut g.rig.world, 8);
        let s = spot(&g.rig.world, &g.rig.materials, 9);
        assert_eq!(s.refused, Some("the ground is too steep"));
        // Its foot is in reach of the row, the wall goes on above.
        let s = spot(&g.rig.world, &g.rig.materials, 3);
        assert_eq!(s.refused, Some("no room there"));
        assert_ne!(stone, Voxel::AIR);
    }

    #[test]
    fn keys_work_the_aimed_machine_and_link_by_hand() {
        let mut g = Game::new();
        let boiler = g.build("boiler", 0.0, 2.0);
        let turbine = g.build("steam_turbine", 1.6, 2.0);
        let snap = g.rig.run(1);
        assert_eq!(snap.pipes, vec![(boiler, turbine)], "linked by itself");
        let (b, t) = (DVec3::new(0.0, 0.2, 2.0), DVec3::new(1.6, 0.15, 2.0));
        g.aim(b);
        g.frame();
        g.frame();
        let line = g.tool.aimed.clone().expect("aimed").1;
        assert!(
            line.contains("Boiler | ") && line.contains(" K | "),
            "{line}"
        );
        assert!(line.contains("[E]") && line.contains("Open vent"), "{line}");
        g.at(BuildAction::Use);
        g.at(BuildAction::Vent);
        let snap = g.rig.run(1);
        let m = snap.machine(boiler).expect("boiler");
        assert!(m.lit && m.vent_open);
        for linked in [false, true] {
            g.aim(b);
            g.at(BuildAction::Link);
            g.aim(t);
            g.at(BuildAction::Link);
            assert_eq!(
                g.rig.run(1).pipes.len(),
                usize::from(linked),
                "{}",
                g.tool.note
            );
        }
        g.at(BuildAction::Dismantle);
        let snap = g.rig.run(1);
        assert!(snap.machine(turbine).is_none() && snap.pipes.is_empty());
        g.camera.pitch = 1.2;
        g.at(BuildAction::Use);
        assert!(g.tool.note.contains("no machine") && !g.tool.is_aimed());
    }

    #[test]
    fn a_boiler_and_a_turbine_built_in_the_world_light_a_micro_lamp() {
        let mut g = Game::new();
        let mut micro = MicroWorldTool::new(Arc::clone(&g.rig.materials), None, &[]);
        let pose = DevicePose {
            pos_m: DVec3::new(2.4, 0.0, 1.0),
            yaw_rad: 0.0,
            scale_m: DEFAULT_DEVICE_SCALE_M,
        };
        let supply = BenchSupply {
            emf_v: DEMO_LAMP_V,
            source_resistance_ohm: 0.02,
        };
        let part = build_part(Blueprint::MicroLamp, &g.rig.materials).expect("lamp");
        let lamp = micro.place(part, pose, supply);
        let boiler = g.build("boiler", 0.0, 2.0);
        let turbine = g.build("steam_turbine", 1.6, 2.0);
        micro.step(Some(&g.rig.tool), 0.05);
        let reading = |micro: &MicroWorldTool| *micro.world().device(lamp).expect("lamp").reading();
        assert_eq!(reading(&micro).feed, Feed::None);
        assert!(micro.feed_points().is_empty());
        g.aim(DVec3::new(0.0, 0.2, 2.0));
        g.frame();
        g.at(BuildAction::Use);
        // From cold water to light, at the pace of the game.
        let lit = (0..12_000).any(|_| {
            g.rig.run(1);
            micro.step(Some(&g.rig.tool), 0.05);
            reading(&micro).light_lm > 100.0
        });
        let snap = g.rig.run(1);
        assert!(lit, "{:?} {:?}", reading(&micro), snap.machines);
        assert_eq!(reading(&micro).feed, Feed::Generator(turbine.0));
        let feed = micro.feed_points();
        assert_eq!((feed.len(), feed[0].generator), (1, turbine.0));
        let t = snap.machine(turbine).expect("turbine");
        assert!(t.exported_j > 0.0 && t.power_out_w > 0.0);
        // The turbine loses its boiler: the light goes out.
        g.rig.tool.handle.remove(boiler);
        let dark = (0..4_000).any(|_| {
            g.rig.run(1);
            micro.step(Some(&g.rig.tool), 0.05);
            reading(&micro).light_lm < 1.0
        });
        assert!(dark, "{:?}", reading(&micro));
    }
}
