//! Sculpting micro-components in the world (R9 Stage 1). The zoom key glides the camera onto a
//! 0.32 m workspace on the surface under the crosshair, or onto a placed device; pointing at its
//! 32^3 voxels adds, carves, paints and pins them. Every edit compiles and bakes the component at
//! once and swaps it in the world, so mesh, glow and figures are live. The first-person camera
//! stays where it was: only the drawn view moves. The same shape is read as a hand tool: `T`
//! takes it off the ground into the hand. In survival mode every voxel comes out of the
//! inventory and goes back there.

mod orbit;
mod tool;
mod workspace;

use crate::audio::Cue;
use crate::camera::FlyCamera;
use crate::micro_world::{self, MicroWorldTool, facing_yaw, support_top_m};
use crate::workbench::{CompiledPart, WorkbenchTool, compile_part};
use cw_audio::SfxKind;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::glam::{DVec3, Vec2, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, MicroShape, Phase};
use cw_render::CameraView;
use cw_render_smooth::wind::BendActor;
use cw_render_smooth::{PORT_COLORS_SRGB, SculptHighlight, SculptOverlay};
use cw_sim_industry::{
    BenchSupply, Blueprint, DEFAULT_SOURCE_RESISTANCE_OHM, MicroGrid, MicroRayHit, ToolArchetype,
    best_handle, hardest_rock, raycast_micro_grid, toughest_rock,
};
use cw_ui::{SculptHudData, SculptLive, SculptMode, SculptToolFigures, WorkbenchBrush};
use cw_voxel::VoxelWorld;
use orbit::{Glide, Lens, Orbit, START_PITCH_RAD};
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
pub use tool::{Mass, SculptHands, refusal, take as take_tool_item};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::keyboard::KeyCode;
pub use workspace::{REACH_M, aimed_device, aimed_surface, empty_grid};
use workspace::{Stroke, Workspace};

/// Opens the workspace under the crosshair and closes it again.
pub const SCULPT_KEY: KeyCode = KeyCode::KeyZ;
/// `--set` key: 1 opens the workspace on a placed micro-lamp ahead of the camera with a voxel
/// highlighted, for screenshots; 2 with the lamp lit; 3 on a knapped axe and 4 on a stone pick.
pub const DEMO_KEY: &str = "sculpt_demo";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 1] = [DEMO_KEY];
/// Undo steps kept.
const UNDO_STEPS: usize = 32;
/// Materials on the number keys, and how many of them are conductors at most.
const SLOTS: usize = 6;
const CONDUCTOR_SLOTS: usize = 4;
/// Height the camera looks at, in workspace edges.
const LOOK_AT_HEIGHT: f32 = 0.36;
/// Plants part this far around the workspace, m.
const CLEARING_RADIUS_M: f32 = 0.45;
/// How long a message without a workspace stays, s.
const TOAST_S: f32 = 2.5;
/// Pitch of the demo camera, radians: flat enough to see the woods behind the workspace.
const DEMO_PITCH_RAD: f32 = 0.3;
/// Turn of the demo camera off the lamp's front, radians.
const DEMO_YAW_RAD: f32 = 0.45;
/// The same for a tool: from above on its working edge, so the taper shows.
const TOOL_DEMO_PITCH_RAD: f32 = 0.5;
const TOOL_DEMO_YAW_RAD: f32 = -0.6;

/// What `--set sculpt_demo` opens.
#[derive(Clone, Copy, Debug)]
struct Demo {
    blueprint: Blueprint,
    lit: bool,
    /// Where a ray straight down meets the highlighted voxel, cells.
    over: (f32, f32),
}

impl Demo {
    fn of(value: f32) -> Option<Self> {
        // On the filament, or on a lead where a lit filament would outshine it; behind the edge
        // of the axe and on the arm of the pick.
        let (blueprint, over) = match value.round() as i32 {
            1 => (Blueprint::MicroLamp, (16.5, 16.5)),
            2 => (Blueprint::MicroLamp, (3.5, 16.5)),
            3 => (Blueprint::KnappedAxe, (18.5, 15.5)),
            4 => (Blueprint::StonePick, (15.5, 15.5)),
            _ => return None,
        };
        Some(Self {
            blueprint,
            lit: value.round() as i32 == 2,
            over,
        })
    }
}

/// Something to do in the next frame, when the devices are at hand.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Command {
    Click,
    Undo,
    Load(usize),
    TogglePower,
    TakeTool,
    Leave,
}

/// Pointer state while a workspace is open.
#[derive(Clone, Copy, Debug, Default)]
struct Pointer {
    /// Last position, px.
    at_px: Option<Vec2>,
    /// Position on the screen, -1..1, y up (`None` over a panel).
    ndc: Option<Vec2>,
    /// The right or middle button is held.
    orbiting: bool,
}

/// An open workspace.
struct Session {
    space: Workspace,
    grid: MicroGrid,
    /// The compiled grid (`None`: empty).
    part: Option<CompiledPart>,
    /// The device standing in the world (`None`: nothing built yet).
    device: Option<u32>,
    supply: BenchSupply,
    powered: bool,
    undo: VecDeque<MicroGrid>,
    orbit: Orbit,
    glide: Glide,
    leaving: bool,
    hover: Option<MicroRayHit>,
    /// The demo's highlighted voxel stays whatever the pointer does.
    pinned_hover: bool,
    /// The workbench window was open before.
    workbench_was_visible: bool,
    /// The workbench supply when last seen: a change there goes to the device.
    bench_supply: Option<BenchSupply>,
}

/// The sculpting tool of the app.
pub struct SculptTool {
    registry: Arc<MaterialRegistry>,
    materials: Vec<WorkbenchBrush>,
    material_ids: Vec<MaterialId>,
    /// Index into `materials` of every number key.
    slots: Vec<usize>,
    selected: usize,
    mode: SculptMode,
    /// Shift is held: Add repaints.
    paint: bool,
    session: Option<Session>,
    pointer: Pointer,
    lens: Lens,
    commands: Vec<Command>,
    enter_requested: bool,
    demo: Option<Demo>,
    /// Game time factor of dig rates, for the figures.
    dig_time_factor: f32,
    note: String,
    toast_s: f32,
    /// The mouse should be grabbed (or freed) after this frame.
    grab: Option<bool>,
}

impl SculptTool {
    /// The tool with a palette from `registry`, and the demo the `--set` overrides ask for.
    pub fn new(registry: Arc<MaterialRegistry>, overrides: &[(String, f32)]) -> Self {
        let (material_ids, conductors) = palette(&registry);
        let materials = material_ids
            .iter()
            .filter_map(|id| registry.get(*id))
            .map(|m| WorkbenchBrush {
                name: m.display_name.clone(),
                color_srgb: [m.color_srgb.0, m.color_srgb.1, m.color_srgb.2],
                conductor: m.electrical.is_some(),
            })
            .collect();
        // Conductors, then what tools are made of, then the rest.
        let craft = [
            toughest_rock(&registry),
            hardest_rock(&registry),
            best_handle(&registry),
        ];
        let craft = craft
            .into_iter()
            .flatten()
            .filter_map(|id| material_ids.iter().position(|m| *m == id));
        let mut slots: Vec<usize> = Vec::with_capacity(SLOTS);
        for i in (0..conductors.min(CONDUCTOR_SLOTS))
            .chain(craft)
            .chain(conductors..material_ids.len())
        {
            if slots.len() < SLOTS && !slots.contains(&i) {
                slots.push(i);
            }
        }
        let demo = crate::sim_hydro::override_value(overrides, DEMO_KEY).unwrap_or(0.0);
        Self {
            registry,
            materials,
            material_ids,
            slots,
            selected: 0,
            mode: SculptMode::Add,
            paint: false,
            session: None,
            pointer: Pointer::default(),
            lens: Lens {
                tan_y: 0.7,
                aspect: 1.6,
            },
            commands: Vec::new(),
            enter_requested: false,
            demo: Demo::of(demo),
            dig_time_factor: 1.0,
            note: String::new(),
            toast_s: 0.0,
            grab: None,
        }
    }

    /// A workspace has the mouse and the keys (not while gliding back).
    pub fn captures_input(&self) -> bool {
        self.session.as_ref().is_some_and(|s| !s.leaving)
    }

    /// Whether to grab (`true`) or free the mouse now, once per change.
    pub fn take_grab(&mut self) -> Option<bool> {
        self.grab.take()
    }

    /// Asks for a workspace at the crosshair (`drawable`: the renderer can show it).
    pub fn request_enter(&mut self, drawable: bool) {
        if drawable {
            self.enter_requested = self.session.is_none();
        } else {
            self.toast("sculpting needs --renderer smooth");
        }
    }

    fn toast(&mut self, text: &str) {
        self.note = text.to_owned();
        self.toast_s = TOAST_S;
    }

    /// Handles a key while a workspace is open (`command`: Cmd or Ctrl is held).
    pub fn key(&mut self, key: KeyCode, command: bool) {
        let toggled = |mode, now| if now == mode { SculptMode::Add } else { mode };
        match key {
            KeyCode::KeyZ if command => self.commands.push(Command::Undo),
            _ if command => {}
            KeyCode::Escape | SCULPT_KEY => self.commands.push(Command::Leave),
            KeyCode::KeyT => self.commands.push(Command::TakeTool),
            KeyCode::KeyX => self.mode = toggled(SculptMode::Carve, self.mode),
            KeyCode::KeyA => self.mode = toggled(SculptMode::Port(0), self.mode),
            KeyCode::KeyP => self.mode = toggled(SculptMode::Port(1), self.mode),
            KeyCode::Digit1 => self.select(0),
            KeyCode::Digit2 => self.select(1),
            KeyCode::Digit3 => self.select(2),
            KeyCode::Digit4 => self.select(3),
            KeyCode::Digit5 => self.select(4),
            KeyCode::Digit6 => self.select(5),
            _ => {}
        }
    }

    fn select(&mut self, slot: usize) {
        if slot < self.slots.len() {
            self.selected = slot;
            self.mode = SculptMode::Add;
        }
    }

    /// Handles a pointer event of a window of `size_px` while a workspace is open; `over_panel`:
    /// a panel is under the pointer.
    pub fn pointer_event(&mut self, event: &WindowEvent, over_panel: bool, size_px: (u32, u32)) {
        let Some(orbit) = self.session.as_mut().map(|s| &mut s.orbit) else {
            return;
        };
        let p = &mut self.pointer;
        match event {
            WindowEvent::CursorMoved { position, .. } => {
                let at = Vec2::new(position.x as f32, position.y as f32);
                if p.orbiting
                    && let Some(from) = p.at_px
                {
                    orbit.drag(at - from);
                }
                let size = Vec2::new(size_px.0.max(1) as f32, size_px.1.max(1) as f32);
                p.at_px = Some(at);
                p.ndc = (!over_panel).then(|| (at / size * 2.0 - 1.0) * Vec2::new(1.0, -1.0));
            }
            WindowEvent::CursorLeft { .. } => p.ndc = None,
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = *state == ElementState::Pressed;
                match button {
                    MouseButton::Left if pressed && !over_panel => {
                        self.commands.push(Command::Click);
                    }
                    MouseButton::Right | MouseButton::Middle => {
                        p.orbiting = pressed && !over_panel;
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !over_panel => orbit.zoom(match delta {
                MouseScrollDelta::LineDelta(_, y) => *y,
                MouseScrollDelta::PixelDelta(d) => d.y as f32 / 40.0,
            }),
            WindowEvent::Focused(false) => *p = Pointer::default(),
            _ => {}
        }
    }

    /// The part of a frame that needs the world: the demo, opening a workspace, and the ground
    /// under the eye.
    pub fn update_world(
        &mut self,
        world: &VoxelWorld,
        camera: &FlyCamera,
        micro: &mut MicroWorldTool,
        workbench: Option<&mut WorkbenchTool>,
    ) {
        if let Some(demo) = self.demo {
            self.open_demo(world, camera, micro, workbench, demo);
        } else if std::mem::take(&mut self.enter_requested) {
            self.enter(world, camera, micro, workbench);
        }
        if let Some(s) = self.session.as_mut() {
            let eye = s.orbit.view().position_m;
            let row = ((s.space.pos_m.y + 1.0) / f64::from(VOXEL_SIZE_M)) as i32;
            s.orbit
                .set_ground(support_top_m(world, &self.registry, eye.x, eye.z, row));
        }
    }

    fn enter(
        &mut self,
        world: &VoxelWorld,
        camera: &FlyCamera,
        micro: &MicroWorldTool,
        workbench: Option<&mut WorkbenchTool>,
    ) {
        let (eye, dir) = (camera.position_m, camera.forward());
        let surface = workspace::aimed_surface(world, &self.registry, eye, dir);
        let blocked_at = surface.map_or(f32::INFINITY, |s| s.0);
        let devices = micro.world().devices();
        if let Some(d) = workspace::aimed_device(devices, eye, dir, blocked_at) {
            let mut grid = d.grid.seated();
            workspace::ensure_ports(&mut grid);
            let mut s = Session::new(Workspace::around(&d.pose, &grid), camera.yaw, grid);
            s.device = Some(d.id);
            s.powered = d.powered;
            s.supply = BenchSupply {
                emf_v: f64::from(d.supply_v),
                source_resistance_ohm: f64::from(d.source_r_ohm),
            };
            self.open(s, workbench);
            return;
        }
        let spot = surface.and_then(|(t, normal)| {
            let at = eye + dir.as_dvec3() * f64::from(t);
            workspace::stand_on(world, &self.registry, at, normal)
        });
        match spot {
            Some(at) => {
                let yaw = facing_yaw(dir);
                let mut s = Session::new(Workspace::new(at, yaw), yaw, empty_grid());
                if let Some(bench) = workbench.as_ref().map(|w| w.supply())
                    && bench.emf_v > 0.0
                {
                    s.supply = bench;
                }
                self.open(s, workbench);
            }
            None => self.toast("nothing to sculpt on within reach"),
        }
    }

    fn open(&mut self, mut s: Session, workbench: Option<&mut WorkbenchTool>) {
        if s.part.is_none() {
            s.part = self.compile(&s.grid);
        }
        if let Some(w) = workbench {
            s.workbench_was_visible = std::mem::replace(&mut w.visible, false);
            s.bench_supply = Some(w.supply());
            // An empty workspace leaves the design in the workbench alone until the first edit.
            if s.part.is_some() {
                w.show_sculpted(&s.grid, s.part.as_ref());
            }
            w.take_edit();
        }
        tracing::info!(pos = ?s.space.pos_m, device = ?s.device, "sculpting workspace opened");
        self.note.clear();
        self.pointer = Pointer::default();
        self.commands.clear();
        self.mode = SculptMode::Add;
        self.grab = Some(false);
        self.session = Some(s);
        self.offer_materials();
    }

    /// Opens the workspace on the demo piece ahead of the camera once the ground there is loaded.
    fn open_demo(
        &mut self,
        world: &VoxelWorld,
        camera: &FlyCamera,
        micro: &mut MicroWorldTool,
        workbench: Option<&mut WorkbenchTool>,
        demo: Demo,
    ) {
        let dir = camera.forward();
        let ahead = dir.with_y(0.0).normalize_or(Vec3::Z).as_dvec3();
        let at = camera.position_m + ahead * micro_world::DEMO_AHEAD_M;
        let Some(at) = workspace::stand_on(world, &self.registry, at, Vec3::ZERO) else {
            return;
        };
        self.demo = None;
        let grid = match demo.blueprint.build(&self.registry) {
            Ok(g) => g,
            Err(e) => {
                tracing::error!("sculpting demo: {e}");
                return;
            }
        };
        let yaw = facing_yaw(dir);
        let mut s = Session::new(Workspace::new(at, yaw), yaw, grid);
        let (turn, pitch) = if Blueprint::TOOLS.contains(&demo.blueprint) {
            (TOOL_DEMO_YAW_RAD, TOOL_DEMO_PITCH_RAD)
        } else {
            (DEMO_YAW_RAD, DEMO_PITCH_RAD)
        };
        s.orbit = Orbit::new(s.look_at(), yaw + turn, pitch);
        s.glide = Glide::ARRIVED;
        s.powered = demo.lit;
        s.part = self.compile(&s.grid);
        let (x, z) = demo.over;
        s.hover = raycast_micro_grid(&s.grid, [x, 40.0, z], [0.0, -1.0, 0.0]);
        s.pinned_hover = true;
        s.show_in_world(micro);
        if demo.lit {
            micro.warm_up();
        }
        self.open(s, workbench);
        // A scripted run leaves the mouse alone.
        self.grab = None;
    }

    fn compile(&mut self, grid: &MicroGrid) -> Option<CompiledPart> {
        if grid.occupied() == 0 {
            return None;
        }
        match compile_part(grid, &self.registry) {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::error!("cannot compile the sculpted component: {e}");
                self.note = e.to_string();
                None
            }
        }
    }

    /// Runs the workspace for `dt_s`: camera, pointer, and what was clicked since the last
    /// frame. `fov_y_deg` and `size_px` describe the drawn view.
    #[allow(clippy::too_many_arguments)]
    pub fn frame(
        &mut self,
        dt_s: f32,
        keys: &HashSet<KeyCode>,
        fov_y_deg: f32,
        size_px: (u32, u32),
        micro: &mut MicroWorldTool,
        mut workbench: Option<&mut WorkbenchTool>,
        hands: &dyn SculptHands,
    ) {
        self.dig_time_factor = hands.dig_time_factor();
        self.toast_s = (self.toast_s - dt_s).max(0.0);
        self.lens = Lens {
            tan_y: (0.5 * fov_y_deg.to_radians()).tan(),
            aspect: size_px.0.max(1) as f32 / size_px.1.max(1) as f32,
        };
        let Some(s) = self.session.as_mut() else {
            return;
        };
        let held = |k| f32::from(u8::from(keys.contains(&k)));
        self.paint = held(KeyCode::ShiftLeft) + held(KeyCode::ShiftRight) > 0.0;
        s.glide.step(s.leaving, dt_s);
        if s.leaving && s.glide.is_home() {
            self.session = None;
            return;
        }
        s.orbit.steer(
            Vec2::new(
                held(KeyCode::ArrowRight) - held(KeyCode::ArrowLeft),
                held(KeyCode::ArrowUp) - held(KeyCode::ArrowDown),
            ),
            dt_s,
        );
        s.orbit.step(dt_s);
        if s.leaving {
            return;
        }
        // "Clear Placed" in the workbench took the device away: nothing left to edit.
        if s.device
            .is_some_and(|id| micro.world().device(id).is_none())
        {
            self.commands.push(Command::Leave);
        } else if let Some(d) = s.device.and_then(|id| micro.world().device(id)) {
            s.powered = d.powered;
        }
        if let Some(w) = workbench.as_deref_mut() {
            let bench = w.supply();
            if s.bench_supply.replace(bench).is_some_and(|b| b != bench) {
                s.supply = bench;
                if let Some(id) = s.device {
                    micro.set_supply(id, bench);
                }
            }
            if let Some(mut grid) = w.take_edit() {
                workspace::ensure_ports(&mut grid);
                self.commit(grid, true, micro, Some(w), hands);
            }
        }
        self.update_hover();
        for c in std::mem::take(&mut self.commands) {
            self.run(c, micro, workbench.as_deref_mut(), hands);
            self.update_hover();
        }
    }

    fn update_hover(&mut self) {
        if let Some(s) = self.session.as_mut().filter(|s| !s.pinned_hover) {
            let view = s.orbit.view();
            s.hover = self.pointer.ndc.and_then(|ndc| {
                let dir = self.lens.ray(view.forward, ndc);
                s.space.raycast(&s.grid, view.position_m, dir)
            });
        }
    }

    fn stroke(&self) -> Option<Stroke> {
        let material = *self.material_ids.get(*self.slots.get(self.selected)?)?;
        Some(Stroke {
            mode: self.mode,
            paint: self.paint,
            material,
        })
    }

    fn run(
        &mut self,
        command: Command,
        micro: &mut MicroWorldTool,
        workbench: Option<&mut WorkbenchTool>,
        hands: &dyn SculptHands,
    ) {
        let stroke = self.stroke();
        let Some(s) = self.session.as_mut().filter(|s| !s.leaving) else {
            return;
        };
        match command {
            Command::Click => {
                let (Some(hit), Some(stroke)) = (s.hover, stroke) else {
                    return;
                };
                match stroke.apply(&s.grid, &hit, &self.registry) {
                    Ok(Some(grid)) => {
                        self.commit(grid, true, micro, workbench, hands);
                    }
                    Ok(None) => {}
                    Err(e) => self.note = e,
                }
            }
            Command::Undo => {
                if let Some(grid) = s.undo.pop_back() {
                    let step = grid.clone();
                    if !self.commit(grid, false, micro, workbench, hands)
                        && let Some(s) = self.session.as_mut()
                    {
                        s.undo.push_back(step);
                    }
                }
            }
            Command::Load(i) => {
                let Some(bp) = Blueprint::ALL.get(i) else {
                    return;
                };
                match bp.build(&self.registry) {
                    Ok(grid) => {
                        if self.commit(grid.seated(), true, micro, workbench, hands) {
                            self.offer_materials();
                        }
                    }
                    Err(e) => self.note = e.to_string(),
                }
            }
            Command::TogglePower => {
                s.powered = !s.powered;
                if let Some(id) = s.device {
                    micro.set_power(id, s.powered);
                }
            }
            Command::TakeTool => self.take_tool(micro, workbench, hands),
            Command::Leave => self.leave(micro, workbench),
        }
    }

    fn leave(&mut self, micro: &mut MicroWorldTool, workbench: Option<&mut WorkbenchTool>) {
        let Some(s) = self.session.as_mut() else {
            return;
        };
        s.leaving = true;
        s.hover = None;
        if let Some(w) = workbench {
            w.visible = s.workbench_was_visible;
        }
        micro.save_if_dirty();
        self.note.clear();
        self.commands.clear();
        self.grab = Some(true);
    }

    /// Takes the piece off the ground into the player's hand and goes back to first person.
    fn take_tool(
        &mut self,
        micro: &mut MicroWorldTool,
        mut workbench: Option<&mut WorkbenchTool>,
        hands: &dyn SculptHands,
    ) {
        let Some(s) = self.session.as_mut() else {
            return;
        };
        let shape = s.part.as_ref().and_then(|p| p.tool.as_ref());
        let Some(shape) = shape.filter(|t| t.archetype != ToolArchetype::Unshaped) else {
            self.note = "not a tool yet: shape an edge, a point or a blade".into();
            return;
        };
        let (item, chips) = tool::take(shape, &s.grid, &self.registry, hands.hand_reach_m());
        let taken = format!("{} in hand (Q changes tools)", item.tool);
        tracing::info!(tool = ?shape, "sculpted tool taken");
        hands.wield(item, &chips);
        s.grid = empty_grid();
        s.part = None;
        s.undo.clear();
        s.show_in_world(micro);
        if let Some(w) = workbench.as_deref_mut() {
            w.show_sculpted(&s.grid, None);
        }
        self.leave(micro, workbench);
        self.toast(&taken);
    }

    /// Puts the materials of the sculpted piece on the number keys, the last keys first, and
    /// selects the head material of a tool.
    fn offer_materials(&mut self) {
        let Some(s) = self.session.as_ref() else {
            return;
        };
        let used: Vec<usize> = (0..self.material_ids.len())
            .filter(|i| s.grid.cells().contains(&Some(self.material_ids[*i])))
            .collect();
        let missing: Vec<usize> = used
            .iter()
            .copied()
            .filter(|i| !self.slots.contains(i))
            .collect();
        let spare = self.slots.iter_mut().rev().filter(|i| !used.contains(i));
        for (slot, material) in spare.zip(missing) {
            *slot = material;
        }
        let shape = s.part.as_ref().and_then(|p| p.tool.as_ref());
        if let Some(t) = shape.filter(|t| t.archetype != ToolArchetype::Unshaped) {
            let is_head = |i: &usize| self.material_ids[*i] == t.head_material;
            self.selected = self.slots.iter().position(is_head).unwrap_or(self.selected);
        }
    }

    /// Makes `grid` the sculpted component: compiled, baked, standing in the world and shown in
    /// the workbench. `undoable` remembers the grid before it. Unless sculpting is free, the
    /// voxels it gains come out of the player's inventory and those it loses go back there.
    /// Returns whether it was done; the note says why not.
    fn commit(
        &mut self,
        grid: MicroGrid,
        undoable: bool,
        micro: &mut MicroWorldTool,
        workbench: Option<&mut WorkbenchTool>,
        hands: &dyn SculptHands,
    ) -> bool {
        self.note.clear();
        let part = self.compile(&grid);
        let Some(s) = self.session.as_mut() else {
            return false;
        };
        if part.is_none() && grid.occupied() > 0 {
            // It cannot be compiled at all (the note says why): the last component stays.
            return false;
        }
        if !hands.is_free() {
            let (take, give) = tool::edit_masses(&s.grid, &grid, &self.registry);
            if let Err((id, why)) = hands.exchange(&take, &give) {
                self.note = tool::refusal(&self.registry, id, &why);
                if let Some(w) = workbench {
                    // An edit in the workbench window is taken back there too.
                    w.show_sculpted(&s.grid, s.part.as_ref());
                }
                return false;
            }
        }
        let carved = grid.occupied() < s.grid.occupied();
        micro.cues.push(Cue::hand(if carved {
            SfxKind::SculptCarve
        } else {
            SfxKind::SculptAdd
        }));
        let before = std::mem::replace(&mut s.grid, grid);
        if undoable {
            if s.undo.len() == UNDO_STEPS {
                s.undo.pop_front();
            }
            s.undo.push_back(before);
        }
        s.part = part;
        s.show_in_world(micro);
        if let Some(w) = workbench {
            w.show_sculpted(&s.grid, s.part.as_ref());
        }
        true
    }

    /// The view to draw: the first-person `camera`, the workspace's orbit or the glide between.
    pub fn view(&self, camera: &FlyCamera) -> CameraView {
        let home = camera.view();
        self.session
            .as_ref()
            .map_or(home, |s| s.glide.view(&home, &s.orbit.view(), s.leaving))
    }

    /// The guides to draw over the workspace.
    pub fn overlay(&self) -> Option<SculptOverlay> {
        let s = self.session.as_ref().filter(|s| !s.leaving)?;
        let stroke = self.stroke()?;
        let highlight = s
            .hover
            .and_then(|hit| stroke.target(&s.grid, &hit))
            .map(|cell| match self.mode {
                SculptMode::Add => {
                    let m = self.slots.get(self.selected).map(|i| &self.materials[*i]);
                    SculptHighlight::Add(cell, m.map_or([255; 3], |m| m.color_srgb))
                }
                SculptMode::Carve => SculptHighlight::Carve(cell),
                SculptMode::Port(k) => SculptHighlight::Port(cell, k),
            });
        Some(SculptOverlay {
            pos_m: s.space.pos_m,
            yaw_rad: s.space.yaw_rad,
            scale_m: s.space.scale_m,
            highlight,
            terminals: s
                .grid
                .ports()
                .iter()
                .map(|p| p.cells.iter().map(|c| [c.0, c.1, c.2]).collect())
                .collect(),
        })
    }

    /// The plants around an open workspace part.
    pub fn bend_actor(&self) -> Option<BendActor> {
        self.session.as_ref().map(|s| BendActor {
            pos_m: s.space.pos_m,
            radius_m: CLEARING_RADIUS_M,
        })
    }

    /// Draws the strip and the port names of an open workspace, or a passing message.
    pub fn hud(&mut self, ctx: &egui::Context, micro: &MicroWorldTool) {
        let Some(s) = self.session.as_ref().filter(|s| !s.leaving) else {
            if self.toast_s > 0.0 {
                egui::Area::new(egui::Id::new("sculpt_toast"))
                    .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -110.0))
                    .show(ctx, |ui| {
                        cw_ui::dark_glass(ui).show(ui, |ui| ui.label(&self.note));
                    });
            }
            return;
        };
        s.port_names(ctx, &self.lens);
        let device = s.device.and_then(|id| micro.world().device(id));
        let labels = Blueprint::ALL.map(Blueprint::label);
        // Without a pin it is a shape, not a circuit.
        let pinned = s.grid.ports().iter().any(|p| !p.cells.is_empty());
        let not_ready = s
            .part
            .as_ref()
            .filter(|_| pinned)
            .and_then(|p| p.error.as_deref());
        let tool = s.part.as_ref().and_then(|p| p.tool.as_ref()).map(|t| {
            let ready = t.archetype != ToolArchetype::Unshaped;
            SculptToolFigures {
                name: t.archetype.label(),
                ready,
                sharpness: t.sharpness,
                hardness_mohs: t.effective_hardness,
                dig_rate_kg_s: t.dig_rate_kg_s * self.dig_time_factor,
                mass_kg: t.mass_kg,
                loose_voxels: t.disconnected_voxels,
            }
        });
        let out = cw_ui::sculpt_hud(
            ctx,
            &SculptHudData {
                materials: &self.materials,
                slots: &self.slots,
                selected: self.selected,
                mode: self.mode,
                undo_steps: s.undo.len(),
                blueprints: &labels,
                powered: s.powered,
                compiled: s.part.as_ref().map(|p| &p.figures),
                circuit: pinned,
                tool: tool.filter(|t| t.ready || !pinned),
                note: if self.note.is_empty() {
                    not_ready.unwrap_or("")
                } else {
                    &self.note
                },
                live: device.map_or_else(SculptLive::default, |d| SculptLive {
                    power_w: d.reading().power_w,
                    light_lm: d.reading().light_lm,
                    hot_spot_k: d.reading().hot_k,
                    blown: d.state().blown,
                }),
            },
        );
        if let Some(slot) = out.select {
            self.select(slot);
        }
        if let (Some(i), Some(slot)) = (out.assign, self.slots.get_mut(self.selected)) {
            *slot = i;
            self.mode = SculptMode::Add;
        }
        self.mode = out.mode.unwrap_or(self.mode);
        for (on, command) in [
            (out.undo, Command::Undo),
            (out.toggle_power, Command::TogglePower),
            (out.take_tool, Command::TakeTool),
            (out.exit, Command::Leave),
        ] {
            if on {
                self.commands.push(command);
            }
        }
        self.commands.extend(out.load_blueprint.map(Command::Load));
    }
}

impl Session {
    fn new(space: Workspace, view_yaw: f32, grid: MicroGrid) -> Self {
        let mut s = Self {
            space,
            grid,
            part: None,
            device: None,
            supply: BenchSupply {
                emf_v: micro_world::DEMO_LAMP_V,
                source_resistance_ohm: DEFAULT_SOURCE_RESISTANCE_OHM,
            },
            powered: false,
            undo: VecDeque::new(),
            orbit: Orbit::new(space.pos_m, view_yaw, START_PITCH_RAD),
            glide: Glide::default(),
            leaving: false,
            hover: None,
            pinned_hover: false,
            workbench_was_visible: false,
            bench_supply: None,
        };
        s.orbit = Orbit::new(s.look_at(), view_yaw, START_PITCH_RAD);
        s
    }

    fn look_at(&self) -> DVec3 {
        self.space.pos_m + DVec3::Y * f64::from(LOOK_AT_HEIGHT * self.space.scale_m)
    }

    /// Puts the compiled component into the world where the workspace shows it; an empty one
    /// leaves nothing behind.
    fn show_in_world(&mut self, micro: &mut MicroWorldTool) {
        let Some(p) = self.part.as_ref() else {
            if let Some(id) = self.device.take() {
                micro.remove(id);
            }
            return;
        };
        let part = (
            Arc::clone(&p.grid),
            Arc::clone(&p.model),
            Arc::clone(&p.mesh),
        );
        let pose = self.space.device_pose(&self.grid);
        match self.device {
            Some(id) => {
                micro.replace(id, part, pose);
            }
            None => {
                let id = micro.place(part, pose, self.supply);
                micro.set_power(id, self.powered);
                self.device = Some(id);
            }
        }
    }

    /// Writes the name of every port over its terminals.
    fn port_names(&self, ctx: &egui::Context, lens: &Lens) {
        let view = self.orbit.view();
        let screen = ctx.content_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Background,
            egui::Id::new("sculpt_ports"),
        ));
        for (k, port) in self.grid.ports().iter().enumerate() {
            let sum = port.cells.iter().fold(Vec3::ZERO, |s, c| {
                s + Vec3::new(f32::from(c.0), f32::from(c.1), f32::from(c.2)) + 0.5
            });
            let at = self
                .space
                .to_world(sum / port.cells.len().max(1) as f32 + Vec3::Y * 1.5);
            let Some(p) = lens.project(&view, at).filter(|_| !port.cells.is_empty()) else {
                continue;
            };
            let at = screen.center() + egui::vec2(p.x, -p.y) * screen.size() * 0.5;
            let [r, g, b] = PORT_COLORS_SRGB[k % PORT_COLORS_SRGB.len()];
            painter.circle_filled(at, 9.0, egui::Color32::from_rgb(r, g, b));
            painter.text(
                at,
                egui::Align2::CENTER_CENTER,
                &port.name,
                egui::FontId::proportional(12.0),
                egui::Color32::WHITE,
            );
        }
    }
}

/// The sculpting materials: solids that are not a plant's render shape, conductors by rising
/// resistivity, then the others by falling melting point (ties in id order); and the number of
/// conductors.
fn palette(registry: &MaterialRegistry) -> (Vec<MaterialId>, usize) {
    let mut conductors = Vec::new();
    let mut others = Vec::new();
    for (id, m) in registry.iter().filter(|(_, m)| {
        m.phase == Phase::Solid
            && m.detail.micro_shape == MicroShape::None
            && (m.electrical.is_some() || m.strength.is_some())
    }) {
        match m.electrical {
            Some(e) => conductors.push((e.resistivity_ohm_m, id)),
            None => others.push((-m.thermal.melting_point_k.unwrap_or(0.0), id)),
        }
    }
    for list in [&mut conductors, &mut others] {
        list.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    }
    let n = conductors.len();
    let ids = conductors.into_iter().chain(others).map(|(_, id)| id);
    (ids.collect(), n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_voxel::{Voxel, VoxelBounds};

    const SIZE: (u32, u32) = (1600, 900);

    /// A stone floor with its top at y = 0 under a camera looking down at it.
    fn scene() -> (Arc<MaterialRegistry>, VoxelWorld, FlyCamera) {
        let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-32, -32, -32),
            VoxelPos::new(32, 32, 32),
        ));
        let stone = cw_sim_industry::refractory_insulator(&reg).expect("stone");
        for x in -32..32 {
            for z in -32..32 {
                for y in -4..0 {
                    world.set(VoxelPos::new(x, y, z), Voxel::from_material(stone));
                }
            }
        }
        (
            reg,
            world,
            FlyCamera::new(DVec3::new(0.05, 1.5, 0.05), 20.0, -50.0),
        )
    }

    /// A player without the app around it.
    struct TestHands(std::cell::RefCell<cw_game::Player>);

    impl SculptHands for TestHands {
        fn is_free(&self) -> bool {
            self.0.borrow().mode() == cw_game::Mode::Fly
        }
        fn exchange(
            &self,
            take: &[Mass],
            give: &[Mass],
        ) -> Result<(), (MaterialId, cw_game::InventoryError)> {
            self.0.borrow_mut().inventory_mut().exchange(take, give)
        }
        fn wield(&self, tool: cw_game::ToolItem, chips: &[Mass]) {
            let mut p = self.0.borrow_mut();
            p.inventory_mut().exchange(&[], chips).expect("chips");
            p.wield(tool);
        }
        fn hand_reach_m(&self) -> f32 {
            2.0
        }
        fn dig_time_factor(&self) -> f32 {
            36.0
        }
    }

    fn hands(mode: cw_game::Mode) -> TestHands {
        let data = cw_data::PlayerData::load_bundled().expect("player");
        TestHands(cw_game::Player::new(&data, DVec3::ZERO, mode).into())
    }

    struct Rig {
        tool: SculptTool,
        hands: TestHands,
        micro: MicroWorldTool,
        workbench: WorkbenchTool,
        world: VoxelWorld,
        camera: FlyCamera,
    }

    impl Rig {
        fn new(overrides: &[(String, f32)]) -> Self {
            let (reg, world, camera) = scene();
            Self {
                tool: SculptTool::new(Arc::clone(&reg), overrides),
                hands: hands(cw_game::Mode::Fly),
                micro: MicroWorldTool::new(Arc::clone(&reg), None, &[]),
                workbench: WorkbenchTool::new(reg, &[]),
                world,
                camera,
            }
        }

        fn frames(&mut self, n: usize) {
            for _ in 0..n {
                self.tool.update_world(
                    &self.world,
                    &self.camera,
                    &mut self.micro,
                    Some(&mut self.workbench),
                );
                self.tool.frame(
                    1.0 / 60.0,
                    &HashSet::new(),
                    70.0,
                    SIZE,
                    &mut self.micro,
                    Some(&mut self.workbench),
                    &self.hands,
                );
            }
        }

        /// Runs a command at once.
        fn command(&mut self, c: Command) {
            self.tool.commands.push(c);
            self.frames(1);
        }

        /// Mass of `id` in the player's inventory (tools included) and in the workspace, mg.
        fn total_mg(&self, id: MaterialId) -> u64 {
            let cells = self.tool.session.as_ref().map_or(0, |s| {
                s.grid.cells().iter().filter(|c| **c == Some(id)).count()
            });
            let cell_mg = self.tool.registry.voxel_mass_mg(id) / 1000;
            self.hands.0.borrow().inventory().total_material_mg(id) + cells as u64 * cell_mg
        }

        fn click_middle(&mut self) {
            self.tool.pointer.ndc = Some(Vec2::new(0.0, -0.2));
            self.tool.commands.push(Command::Click);
            self.frames(1);
        }

        fn grid(&self) -> &MicroGrid {
            &self.tool.session.as_ref().expect("open").grid
        }
    }

    #[test]
    fn the_palette_is_built_from_properties() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let tool = SculptTool::new(Arc::new(reg), &[]);
        assert_eq!(tool.slots.len(), SLOTS);
        assert_eq!(tool.slots[0], 0);
        assert!(tool.materials[0].conductor);
        let conductor = |slot: usize| tool.materials[tool.slots[slot]].conductor;
        assert!(!conductor(SLOTS - 1), "an insulator is on the keys too");
    }

    #[test]
    fn zooming_in_sculpting_undoing_and_leaving() {
        let mut r = Rig::new(&[]);
        r.workbench.visible = true;
        assert!(r.tool.overlay().is_none() && !r.tool.captures_input());
        r.tool.request_enter(false);
        r.frames(1);
        assert!(r.tool.session.is_none(), "not without the smooth renderer");
        r.tool.request_enter(true);
        r.frames(1);
        assert!(r.tool.captures_input() && !r.workbench.visible);
        assert_eq!(r.tool.take_grab(), Some(false));
        r.frames(20);
        let view = r.tool.view(&r.camera);
        let space = r.tool.session.as_ref().expect("open").space;
        assert!(space.pos_m.y.abs() < 1e-9, "on the floor: {space:?}");
        assert!((view.position_m - space.pos_m).length() < 0.8);
        // Three voxels, one on the other; the device appears and grows.
        for n in 1..=3 {
            r.click_middle();
            assert_eq!(r.grid().occupied(), n);
            assert_eq!(r.micro.world().devices().len(), 1);
            assert_eq!(*r.micro.world().devices()[0].grid, *r.grid());
        }
        assert_eq!(r.micro.cues, [Cue::hand(SfxKind::SculptAdd); 3]);
        assert!(r.tool.overlay().expect("overlay").highlight.is_some());
        assert_eq!(r.workbench.take_edit(), None, "shown there, not edited");
        r.tool.key(KeyCode::KeyA, false);
        r.click_middle();
        assert_eq!(r.grid().ports()[0].cells.len(), 1);
        r.tool.key(KeyCode::KeyX, false);
        r.click_middle();
        assert_eq!(r.grid().occupied(), 2);
        // Back to nothing: the device is gone, and leaving leaves none behind.
        for _ in 0..5 {
            r.tool.key(KeyCode::KeyZ, true);
        }
        r.frames(1);
        assert_eq!(r.grid().occupied(), 0);
        assert!(r.micro.world().devices().is_empty());
        r.tool.key(KeyCode::Escape, false);
        r.frames(1);
        assert_eq!(r.tool.take_grab(), Some(true));
        assert!(!r.tool.captures_input() && r.tool.overlay().is_none());
        assert!(r.workbench.visible);
        r.frames(20);
        assert!(r.tool.session.is_none());
        assert_eq!(r.tool.view(&r.camera).position_m, r.camera.position_m);
    }

    #[test]
    fn leaving_saves_what_was_built() {
        let dir = std::env::temp_dir().join(format!("cw_micro_sculpt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let mut r = Rig::new(&[]);
        let load = |r: &Rig| MicroWorldTool::new(Arc::clone(&r.tool.registry), Some(&dir), &[]);
        r.micro = load(&r);
        r.tool.request_enter(true);
        r.frames(20);
        // One voxel without any pin: saved all the same.
        r.click_middle();
        r.tool.key(SCULPT_KEY, false);
        r.frames(1);
        let saved = load(&r);
        assert_eq!(saved.world().devices().len(), 1);
        assert_eq!(saved.world().devices()[0].grid.occupied(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_undo_stack_is_bounded() {
        let mut r = Rig::new(&[]);
        r.tool.request_enter(true);
        r.frames(20);
        for i in 0..UNDO_STEPS + 5 {
            r.tool.commands.push(Command::Load(i % 2));
        }
        r.frames(1);
        assert_eq!(
            r.tool.session.as_ref().expect("open").undo.len(),
            UNDO_STEPS
        );
    }

    #[test]
    fn the_demo_device_is_edited_in_place_after_zooming_out() {
        let mut r = Rig::new(&[(DEMO_KEY.to_owned(), 2.0)]);
        r.camera = FlyCamera::new(DVec3::new(0.05, 1.0, 0.05), 20.0, -6.0);
        r.frames(1);
        let o = r.tool.overlay().expect("overlay");
        assert!(matches!(
            o.highlight,
            Some(SculptHighlight::Add([3, 25, 16], _))
        ));
        assert!(o.terminals.len() == 2 && o.terminals.iter().all(|t| !t.is_empty()));
        r.micro.step(None, 1.0 / 60.0);
        let lamp = &r.micro.world().devices()[0];
        assert!(lamp.reading().light_lm > 100.0, "{:?}", lamp.reading());
        let (id, pose) = (lamp.id, lamp.pose);
        r.tool.commands.push(Command::Leave);
        r.frames(30);
        // Aim at the lamp: its own workspace opens, and an edit keeps the device and its switch.
        let to = (pose.pos_m + DVec3::Y * 0.12 - r.camera.position_m).as_vec3();
        r.camera.pitch = (to.y / to.length()).asin();
        r.camera.yaw = facing_yaw(to);
        r.tool.request_enter(true);
        r.frames(1);
        assert_eq!(r.tool.session.as_ref().expect("open").device, Some(id));
        let space = r.tool.session.as_ref().expect("open").space;
        assert!((space.device_pose(r.grid()).pos_m - pose.pos_m).length() < 1e-5);
        r.tool.key(KeyCode::KeyX, false);
        r.tool.session.as_mut().expect("open").pinned_hover = true;
        r.tool.session.as_mut().expect("open").hover =
            raycast_micro_grid(r.grid(), [16.5, 40.0, 16.5], [0.0, -1.0, 0.0]);
        r.tool.commands.push(Command::Click);
        r.frames(1);
        r.micro.step(None, 1.0 / 60.0);
        let d = r.micro.world().device(id).expect("same device");
        assert!(
            d.powered && d.reading().power_w < 1e-6,
            "the filament is cut: {:?}",
            d.reading()
        );
        // Taking the device away in the workbench closes the workspace.
        r.micro.remove(id);
        r.frames(30);
        assert!(r.tool.session.is_none());
    }

    #[test]
    fn a_sculpted_axe_is_taken_in_hand_and_leaves_the_ground() {
        let mut r = Rig::new(&[(DEMO_KEY.to_owned(), 3.0)]);
        r.camera = FlyCamera::new(DVec3::new(0.05, 1.0, 0.05), 20.0, -6.0);
        r.frames(1);
        let o = r.tool.overlay().expect("overlay");
        assert!(matches!(o.highlight, Some(SculptHighlight::Add(..))));
        assert_eq!(r.micro.world().devices().len(), 1);
        // A loose chip does not go with the tool, but is not lost either.
        let mut chipped = r.grid().clone();
        let stone = toughest_rock(&r.tool.registry).expect("rock");
        chipped.set((30, 0, 30), Some(stone)).expect("cell");
        let free = hands(cw_game::Mode::Fly);
        assert!(
            r.tool
                .commit(chipped, true, &mut r.micro, Some(&mut r.workbench), &free)
        );
        r.tool.key(KeyCode::KeyT, false);
        // Pressing twice takes it once.
        r.tool.key(KeyCode::KeyT, false);
        r.frames(1);
        {
            let player = r.hands.0.borrow();
            let inv = player.inventory();
            assert_eq!((inv.tools().len(), player.active_tool()), (1, Some(0)));
            assert_eq!(inv.tools()[0].tool, "Sculpted Axe");
            assert_eq!(inv.tools()[0].head_material(), Some(stone));
            assert_eq!(
                inv.material_mg(stone),
                r.tool.registry.voxel_mass_mg(stone) / 1000
            );
            let tools = cw_data::ToolsData::load_bundled(&r.tool.registry).expect("tools");
            let tool = player.resolved_tool(&r.tool.registry, &tools);
            assert!(tool.efficiency.wood > 1.0 && tool.chop_radius_m.is_some());
        }
        assert!(r.micro.world().devices().is_empty());
        assert!(!r.tool.captures_input() && r.tool.note.contains("Sculpted Axe"));
        assert_eq!(r.tool.take_grab(), Some(true));
        r.frames(30);
        assert!(r.tool.session.is_none());
    }

    #[test]
    fn an_unshaped_lump_stays_on_the_ground() {
        let mut r = Rig::new(&[]);
        r.tool.request_enter(true);
        r.frames(20);
        r.command(Command::TakeTool);
        assert!(r.tool.captures_input() && !r.tool.note.is_empty());
        r.click_middle();
        r.command(Command::TakeTool);
        assert!(r.tool.captures_input() && !r.tool.note.is_empty());
        assert!(r.hands.0.borrow().inventory().tools().is_empty());
    }

    #[test]
    fn survival_sculpting_conserves_mass() {
        let mut r = Rig::new(&[]);
        r.hands = hands(cw_game::Mode::Survival);
        r.tool.request_enter(true);
        r.frames(20);
        let reg = Arc::clone(&r.tool.registry);
        let (stone, wood) = (
            toughest_rock(&reg).expect("rock"),
            best_handle(&reg).expect("wood"),
        );
        let slot = |r: &Rig, id| {
            let is = |i: &usize| r.tool.material_ids[*i] == id;
            r.tool.slots.iter().position(is).expect("on a key")
        };
        // Empty hands place nothing and say why.
        r.tool.select(slot(&r, stone));
        r.click_middle();
        assert_eq!(r.grid().occupied(), 0);
        assert!(r.tool.note.contains("not enough"), "{}", r.tool.note);
        let cell_mg = reg.voxel_mass_mg(stone) / 1000;
        let give = |r: &Rig, id, mg| {
            let mut p = r.hands.0.borrow_mut();
            p.inventory_mut().add(id, mg).expect("add");
        };
        // Two voxels and a bit: the third is refused.
        give(&r, stone, 2 * cell_mg + 1);
        for n in [1, 2, 2] {
            r.click_middle();
            assert_eq!(r.grid().occupied(), n);
            assert_eq!(r.total_mg(stone), 2 * cell_mg + 1);
        }
        r.tool.key(KeyCode::KeyX, false);
        r.click_middle();
        let held = |r: &Rig, id| r.hands.0.borrow().inventory().material_mg(id);
        assert_eq!(held(&r, stone), cell_mg + 1, "carved mass comes back");
        // Undoing the carving costs it again; without the mass the step is kept.
        let mut p = r.hands.0.borrow_mut();
        p.inventory_mut().take(stone, cell_mg).expect("spend");
        drop(p);
        let steps = |r: &Rig| r.tool.session.as_ref().expect("open").undo.len();
        let before = steps(&r);
        r.command(Command::Undo);
        assert_eq!((r.grid().occupied(), steps(&r)), (1, before));
        give(&r, stone, cell_mg);
        r.command(Command::Undo);
        assert_eq!((r.grid().occupied(), steps(&r)), (2, before - 1));
        // A whole blueprint is paid for, and the tool in hand weighs what it cost.
        let axe = Blueprint::ALL
            .iter()
            .position(|b| *b == Blueprint::KnappedAxe);
        let load = Command::Load(axe.expect("listed"));
        r.command(load);
        assert_eq!(r.grid().occupied(), 2, "too dear");
        give(&r, stone, 2_000_000);
        give(&r, wood, 1_000_000);
        let totals = (r.total_mg(stone), r.total_mg(wood));
        r.command(load);
        assert!(r.grid().occupied() > 300);
        assert_eq!((r.total_mg(stone), r.total_mg(wood)), totals);
        r.command(Command::TakeTool);
        assert_eq!(r.hands.0.borrow().inventory().tools().len(), 1);
        assert_eq!((r.total_mg(stone), r.total_mg(wood)), totals);
        // Flying, voxels are free.
        r.frames(30);
        r.hands = hands(cw_game::Mode::Fly);
        r.tool.request_enter(true);
        r.frames(20);
        r.click_middle();
        assert_eq!(r.grid().occupied(), 1);
    }
}
