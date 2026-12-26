//! The player: body, mode and per-tick input.

use crate::crafting;
use crate::interaction::{
    ActiveTool, Aim, BodyBox, DigStatus, Hands, InteractEnv, Interaction, PlaceBlock, PlaceRequest,
};
use crate::inventory::{Crafted, Inventory, InventoryError, ToolItem};
use crate::life::{EatError, Life, LifeInput, LiveEnv, Roasted};
use crate::needs::{Activity, Hazard, NeedsParams};
use crate::save::PlayerSave;
use cw_core::glam::{DVec3, Vec2, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{
    CarryData, InjuryData, MaterialRegistry, PlayerData, RecipesData, ToolAction, ToolsData,
};
use cw_physics::{
    BodyObstacle, CharacterInput, CharacterParams, CharacterState, MaterialClasses, PlayerCapsule,
    PlayerHit, StepReport, WaterPort, step_character,
};
use cw_sim::SimEvent;
use cw_voxel::VoxelWorld;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Arc;

/// A landing slower than this is not reported as an event, in m/s (stepping off a kerb, a
/// jump of a few centimetres).
pub const LANDING_REPORT_MIN_M_S: f32 = 1.0;

/// How the player moves through the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    /// A body with a character controller: gravity, collision, swimming. The default of a
    /// survival world.
    Survival,
    /// The free camera with the debug brush, for development. Suspends needs and damage.
    Fly,
}

/// What the player asks for during one tick. The app samples it once per frame and applies it
/// at the next tick, so the same inputs give the same world.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlayerInput {
    /// Forward (+1) or back (-1) along the view direction on the ground plane.
    pub forward: f32,
    /// Right (+1) or left (-1) of the view direction.
    pub right: f32,
    /// Yaw of the view in radians: 0 looks along +z, positive turns towards +x.
    pub yaw_rad: f32,
    /// Sprint: takes effect while walking forward with energy to spare
    /// ([`Player::is_sprinting`]).
    pub sprint: bool,
    /// Jump, or swim up.
    pub jump: bool,
    /// Swim down.
    pub swim_down: bool,
    /// Pitch of the view in radians: positive looks up.
    pub pitch_rad: f32,
    /// The dig button is held (survival mode).
    pub dig: bool,
    /// The place button is held (survival mode).
    pub place: bool,
    /// The use key is held: drink from the water in reach (survival mode).
    pub drink: bool,
}

impl PlayerInput {
    /// The controller input: the keys turned into a world direction by the yaw.
    pub fn to_character(&self) -> CharacterInput {
        let (s, c) = self.yaw_rad.sin_cos();
        // Forward is (sin, cos); right is forward x up, which is (-cos, sin) on the plane.
        let wish = Vec2::new(s, c) * self.forward + Vec2::new(-c, s) * self.right;
        CharacterInput {
            wish,
            sprint: self.sprint,
            jump: self.jump,
            swim_down: self.swim_down,
        }
    }
}

/// What hurt the player in a blunt impact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InjuryCause {
    /// A body hit the player (a falling block, a rolling boulder).
    Impact {
        /// Mass of the body in kg.
        body_mass_kg: f32,
    },
    /// A body pinned the player against the world.
    Crush {
        /// Mass of the body in kg.
        body_mass_kg: f32,
    },
}

/// Something that happened to the player during a tick, for the health model of task C and the
/// sounds later.
#[derive(Clone, Debug, PartialEq)]
pub enum PlayerEvent {
    /// Blunt injury from debris: the energy absorbed is above the injury threshold of the data
    /// (`injury.impact_injury_energy_j`). Falls are [`PlayerEvent::Landed`].
    Injured {
        /// Energy the contact absorbed in joules.
        energy_j: f32,
        /// The damage as a fraction of the whole health (`InjuryData::damage_fraction`, not
        /// clamped: above one is more than a lethal blow).
        damage_fraction: f32,
        /// What hurt the player.
        cause: InjuryCause,
    },
    /// The body landed. `injurious` when the speed is above the data's fall injury speed.
    Landed {
        /// Vertical speed at contact in m/s.
        impact_speed_m_s: f32,
        /// Above `injury.fall_injury_speed_m_s`.
        injurious: bool,
    },
    /// Health reached zero (task C). The inventory was put back into the world and the player
    /// starts a new life at the spawn point (see [`PlayerEvent::Respawned`]).
    Died {
        /// What did the most damage in the tick of the death.
        hazard: Hazard,
        /// Where the player fell (the feet), in world metres.
        position_m: [f64; 3],
        /// Voxels of the inventory placed in the world.
        voxels_dropped: u32,
        /// Mass left as a stash in milligrams.
        stash_mg: u64,
    },
    /// The player started a new life.
    Respawned {
        /// The spawn point in world metres.
        position_m: [f64; 3],
    },
    /// The player ate: food moved from the inventory into the gut.
    Ate {
        /// The food.
        material: MaterialId,
        /// Mass moved in milligrams.
        mass_mg: u64,
    },
    /// The player roasted a portion of raw food.
    Roasted(Roasted),
    /// A crafting job started (index into the recipe list of `recipes.ron`).
    CraftStarted {
        /// The recipe.
        recipe: usize,
    },
    /// A crafting job finished and its output is in the inventory.
    Crafted {
        /// The recipe.
        recipe: usize,
    },
    /// A crafting job was cancelled and its inputs are back in the inventory.
    CraftCancelled {
        /// The recipe.
        recipe: usize,
    },
    /// A fire starter was used on a voxel: the app passes it to the fire's ignition request.
    Ignite {
        /// The voxel at the crosshair, in absolute voxel coordinates.
        voxel: [i32; 3],
    },
    /// The tool in hand broke; its parts are loose materials of the inventory now.
    ToolBroke {
        /// Name of its definition, or the name of a sculpted tool ([`ToolItem::tool`]).
        tool: String,
    },
}

/// Something the player asked for that is not a held key: queued by the interface (a button,
/// a key press) and carried out at the start of the next tick, so the same inputs give the same
/// world whatever the frame rate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlayerAction {
    /// Eat a bite of a food of the inventory.
    Eat(MaterialId),
    /// Roast a portion of a raw food of the inventory (at a fire within reach: the caller sees to
    /// that).
    Roast(MaterialId),
    /// Start the recipe of that name.
    Craft(String),
    /// Cancel the crafting job; its inputs come back.
    CancelCraft,
}

/// What the actions of a tick need to know besides the player.
#[derive(Clone, Copy)]
pub struct ActionEnv<'a> {
    /// The materials.
    pub registry: &'a MaterialRegistry,
    /// The tools.
    pub tools: &'a ToolsData,
    /// The recipes.
    pub recipes: &'a RecipesData,
}

/// The player: a body, a mode and the data that shaped the body.
#[derive(Clone, Debug)]
pub struct Player {
    mode: Mode,
    body: CharacterState,
    previous_position_m: DVec3,
    params: CharacterParams,
    injury: InjuryData,
    carry: CarryData,
    capsule_max_speed_m_s: f32,
    report: StepReport,
    sprinting: bool,
    /// Exhausted in this sprint: no new one until the sprint input is released.
    winded: bool,
    sprint_min_energy: f64,
    events: Vec<PlayerEvent>,
    inventory: Inventory,
    /// Index into the inventory's tools of the tool in hand; `None` is the bare hand.
    active_tool: Option<usize>,
    selected_material: Option<MaterialId>,
    interaction: Interaction,
    /// Needs, health and the water port; `None` until [`Player::enable_life`] (the tests of the
    /// body alone, and the app before its first tick, run without).
    life: Option<Life>,
    /// Damage events of the body since the last life tick (also in `events`, for the app).
    life_events: Vec<PlayerEvent>,
    /// Actions asked for since the last tick.
    actions: VecDeque<PlayerAction>,
    /// How the last eat action went, for the HUD.
    last_eat: Option<Result<u64, EatError>>,
    /// Why the last craft action did not start, for the HUD.
    last_craft_error: Option<String>,
}

impl Player {
    /// A player with the feet at `feet_m`, at rest (it settles on the ground as soon as the
    /// chunks under it are loaded).
    pub fn new(data: &PlayerData, feet_m: DVec3, mode: Mode) -> Self {
        Self {
            mode,
            body: CharacterState::new(feet_m),
            previous_position_m: feet_m,
            params: CharacterParams::from_data(data),
            injury: data.injury,
            carry: data.carry,
            capsule_max_speed_m_s: data.debris.capsule_max_speed_m_s,
            report: StepReport::default(),
            sprinting: false,
            winded: false,
            sprint_min_energy: f64::from(data.movement.sprint_min_energy_fraction),
            events: Vec::new(),
            inventory: Inventory::new(),
            active_tool: None,
            selected_material: None,
            interaction: Interaction::new(),
            life: None,
            life_events: Vec::new(),
            actions: VecDeque::new(),
            last_eat: None,
            last_craft_error: None,
        }
    }

    /// A player restored from its file.
    pub fn from_save(data: &PlayerData, save: &PlayerSave) -> Self {
        let mut p = Self::new(data, DVec3::from_array(save.position_m), save.mode);
        p.body.velocity_m_s = Vec3::from_array(save.velocity_m_s);
        p
    }

    /// The state to write to the player file; `yaw_deg` and `pitch_deg` are the view, which the
    /// camera owns. The inventory is written with the names of `registry`.
    pub fn to_save(&self, yaw_deg: f32, pitch_deg: f32, registry: &MaterialRegistry) -> PlayerSave {
        let mut save = PlayerSave::new(
            self.mode,
            self.body.position_m,
            self.body.velocity_m_s,
            yaw_deg,
            pitch_deg,
        );
        save.life = self.life.as_ref().map(|l| l.to_save(registry));
        save.inventory = self.inventory.to_save(registry);
        save.active_tool = self.active_tool;
        save.selected_material = self
            .selected_material
            .and_then(|id| registry.get(id))
            .map(|m| m.name.clone());
        save
    }

    /// Restores the inventory and the selection from the player file. On an error (a material
    /// or tool the data no longer has) nothing is changed, so the caller can report it and
    /// keep the empty inventory rather than drop mass silently.
    pub fn restore_inventory(
        &mut self,
        save: &PlayerSave,
        registry: &MaterialRegistry,
        tools: &ToolsData,
    ) -> Result<(), InventoryError> {
        let inventory =
            Inventory::from_save(&save.inventory, registry, |n| tools.tool(n).is_some())?;
        self.active_tool = save.active_tool.filter(|&i| i < inventory.tools().len());
        self.selected_material = save
            .selected_material
            .as_deref()
            .and_then(|name| registry.id_of(name));
        self.inventory = inventory;
        Ok(())
    }

    /// The inventory.
    pub fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    /// The inventory, for the app's debug grants and for crafting later.
    pub fn inventory_mut(&mut self) -> &mut Inventory {
        &mut self.inventory
    }

    /// Index into [`Inventory::tools`] of the tool in hand; `None` is the bare hand.
    pub fn active_tool(&self) -> Option<usize> {
        self.active_tool
            .filter(|&i| i < self.inventory.tools().len())
    }

    /// Takes the next tool in hand: hand, tool 0, tool 1, ... and back to the hand.
    pub fn cycle_tool(&mut self) {
        let n = self.inventory.tools().len();
        self.active_tool = match self.active_tool() {
            None if n > 0 => Some(0),
            Some(i) if i + 1 < n => Some(i + 1),
            _ => None,
        };
        self.interaction.reset_dig();
    }

    /// Adds `tool` to the inventory and takes it in hand.
    pub fn wield(&mut self, tool: ToolItem) {
        self.inventory.add_tool(tool);
        self.active_tool = Some(self.inventory.tools().len() - 1);
        self.interaction.reset_dig();
    }

    /// Wears the tool in hand by `work_j` of its durability (the bare hand never wears). A tool
    /// that breaks leaves its parts in the inventory and the hand takes the next tool, as
    /// [`Player::cycle_tool`] would; the event is [`PlayerEvent::ToolBroke`].
    pub fn wear_active_tool(&mut self, work_j: f64, tools: &ToolsData) {
        let Some(index) = self.active_tool().filter(|_| work_j > 0.0) else {
            return;
        };
        if let Some(broken) = self.inventory.wear_tool(index, work_j, tools) {
            // The next tool has moved up to this index; after the last one comes the hand.
            self.active_tool = (index < self.inventory.tools().len()).then_some(index);
            self.interaction.reset_dig();
            self.events
                .push(PlayerEvent::ToolBroke { tool: broken.tool });
        }
    }

    /// Takes the first tool of the inventory made from definition `name` in hand (`None`: the
    /// bare hand). Returns whether there was such a tool; the hand is always available.
    pub fn select_tool_named(&mut self, name: Option<&str>) -> bool {
        let found = match name {
            None => Some(None),
            Some(n) => self
                .inventory
                .tools()
                .iter()
                .position(|t| t.tool == n)
                .map(Some),
        };
        if let Some(index) = found {
            self.active_tool = index;
            self.interaction.reset_dig();
        }
        found.is_some()
    }

    /// Selects the material that placing uses (`None` for nothing).
    pub fn select_material(&mut self, material: Option<MaterialId>) {
        self.selected_material = material;
    }

    /// The material that placing uses.
    pub fn selected_material(&self) -> Option<MaterialId> {
        self.selected_material
    }

    /// What the dig is doing (for the HUD).
    pub fn dig_status(&self) -> DigStatus {
        self.interaction.dig_status()
    }

    /// The result of the last place attempt (for the HUD): the voxel or why not.
    pub fn last_place(&self) -> Option<Result<cw_core::coords::VoxelPos, PlaceBlock>> {
        self.interaction.last_place()
    }

    /// The carry limits of the data (the walking-speed limit and the heaviest liftable body).
    pub fn carry(&self) -> &CarryData {
        &self.carry
    }

    /// The factor on the walking speed that the carried mass gives: 1 up to the carry limit of
    /// the data, falling linearly to 0 at twice the limit.
    pub fn carry_speed_factor(&self) -> f32 {
        self.carry.speed_factor(self.inventory.mass_kg())
    }

    /// The tool in hand, resolved from data: the hand, or the active tool item (the hand if the
    /// item is not in the data).
    pub fn resolved_tool(&self, registry: &MaterialRegistry, tools: &ToolsData) -> ActiveTool {
        self.active_tool()
            .and_then(|i| self.inventory.tools().get(i))
            .and_then(|item| ActiveTool::of_item(item, tools, registry))
            .unwrap_or_else(|| ActiveTool::hand(tools))
    }

    /// The box of the body, in world metres.
    pub fn body_box(&self) -> BodyBox {
        let (p, hw) = (self.body.position_m, self.params.half_width_m);
        BodyBox {
            min_m: DVec3::new(p.x - hw, p.y, p.z - hw),
            max_m: DVec3::new(p.x + hw, p.y + self.params.height_m, p.z + hw),
        }
    }

    /// One 20 Hz tick of the hands, after [`Player::tick`]: digs while the dig input is held and
    /// places while the place input is held. Returns the events for the simulations, to be
    /// emitted for the next tick. Nothing happens in fly mode (the debug brush works there).
    /// The aim is from the eye of this tick's state along the view of the input.
    pub fn interact(
        &mut self,
        input: &PlayerInput,
        world: &mut cw_voxel::VoxelWorld,
        env: InteractEnv<'_>,
        dt_s: f32,
    ) -> Vec<SimEvent> {
        let mut events = Vec::new();
        if self.mode != Mode::Survival {
            self.interaction.reset_dig();
            return events;
        }
        let tool = self.resolved_tool(env.registry, env.tools);
        let aim = Aim::from_view(self.eye_m(), input.yaw_rad, input.pitch_rad);
        let body = self.body_box();
        let request = PlaceRequest {
            reach_m: tool.reach_m,
            selected: self.selected_material,
            aim,
            body,
        };
        if tool.action == ToolAction::Ignite
            && let Some(v) = self
                .interaction
                .ignite_tick(world, &env, &tool, &aim, input.dig, dt_s)
        {
            self.events.push(PlayerEvent::Ignite {
                voxel: [v.0.x, v.0.y, v.0.z],
            });
        }
        let mut hands = Hands {
            world,
            inventory: &mut self.inventory,
            env,
        };
        if tool.action == ToolAction::Dig {
            events.extend(self.interaction.dig_tick(
                &mut hands,
                &tool,
                &aim,
                input.dig,
                f64::from(dt_s),
            ));
        }
        let place = self
            .interaction
            .place_tick(&mut hands, &request, input.place, dt_s);
        let work_j = self.interaction.take_work_j();
        self.wear_active_tool(work_j, env.tools);
        events.extend(place);
        // The first material dug becomes the one that placing uses.
        if self.selected_material.is_none() {
            self.selected_material = self.inventory.materials().next().map(|(id, _)| id);
        }
        events
    }

    /// A scripted build (the `build` action of the player script, M6 task E): places the
    /// material into every air cell of the box `[lo, hi)` (voxel coordinates) that the body does
    /// not occupy, one voxel mass from the inventory per cell, in the order of x, then y, then z
    /// (the exact moves of the hands, without aiming). Stops when the inventory runs short.
    /// Returns the number of cells filled and the event for the simulations.
    pub fn build_box(
        &mut self,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        unloaded: cw_voxel::UnloadedPolicy,
        (lo, hi): ([i32; 3], [i32; 3]),
        material: MaterialId,
    ) -> (u32, Option<SimEvent>) {
        if self.mode != Mode::Survival {
            return (0, None);
        }
        let solid = registry
            .get(material)
            .is_some_and(|m| matches!(m.phase, cw_data::Phase::Solid | cw_data::Phase::Granular));
        if !solid {
            return (0, None);
        }
        let need_mg = registry.voxel_mass_mg(material);
        let body = self.body_box();
        let mut filled: Vec<cw_core::coords::VoxelPos> = Vec::new();
        'fill: for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                for x in lo[0]..hi[0] {
                    let pos = cw_core::coords::VoxelPos::new(x, y, z);
                    let free = registry
                        .get(world.get(pos).material())
                        .is_some_and(|m| m.phase == cw_data::Phase::Gas);
                    let unloaded_hit =
                        unloaded == cw_voxel::UnloadedPolicy::Hit && !world.is_loaded(pos.chunk());
                    if !free || body.overlaps_voxel(pos) || unloaded_hit {
                        continue;
                    }
                    if self.inventory.take(material, need_mg).is_err() {
                        break 'fill;
                    }
                    world.set(pos, crate::interaction::laid_voxel(registry, material));
                    filled.push(pos);
                }
            }
        }
        let event = crate::interaction::event_region(filled.iter().copied())
            .map(|region| SimEvent::VoxelsAdded { region });
        (filled.len() as u32, event)
    }

    /// Asks for something at the next tick (see [`PlayerAction`]).
    pub fn queue_action(&mut self, action: PlayerAction) {
        if self.actions.len() < 16 {
            self.actions.push_back(action);
        }
    }

    /// How the last eat action went: the mass eaten in mg, or why not.
    pub fn last_eat(&self) -> Option<Result<u64, EatError>> {
        self.last_eat
    }

    /// Why the last craft action did not start.
    pub fn last_craft_error(&self) -> Option<&str> {
        self.last_craft_error.as_deref()
    }

    /// One 20 Hz tick of eating and crafting, after [`Player::live`]: carries out the actions
    /// asked for since the last tick, then runs the crafting job for `dt_s` seconds of game
    /// time. Nothing happens in fly mode (the queue is emptied) or for a player without
    /// [`Player::enable_life`] (it cannot eat; it can craft).
    pub fn act(&mut self, env: &ActionEnv<'_>, dt_s: f32) {
        if self.mode != Mode::Survival {
            self.actions.clear();
            return;
        }
        while let Some(action) = self.actions.pop_front() {
            match action {
                PlayerAction::Eat(material) => {
                    self.last_eat = None;
                    if let Some(life) = self.life.as_mut() {
                        let r = life.eat(&mut self.inventory, material);
                        if let Ok(mass_mg) = r {
                            self.events.push(PlayerEvent::Ate { material, mass_mg });
                        }
                        self.last_eat = Some(r);
                    }
                }
                PlayerAction::Roast(raw) => {
                    let life = self.life.as_mut();
                    let done = life.and_then(|l| l.roast(&mut self.inventory, env.registry, raw));
                    self.events.extend(done.map(PlayerEvent::Roasted));
                }
                PlayerAction::Craft(name) => {
                    match crafting::start(
                        &mut self.inventory,
                        env.recipes,
                        env.tools,
                        env.registry,
                        &name,
                    ) {
                        Ok(()) => {
                            self.last_craft_error = None;
                            if let Some(i) = env.recipes.recipes.iter().position(|r| r.name == name)
                            {
                                self.events.push(PlayerEvent::CraftStarted { recipe: i });
                            }
                        }
                        Err(e) => self.last_craft_error = Some(e.to_string()),
                    }
                }
                PlayerAction::CancelCraft => {
                    if let Some(name) = crafting::cancel(&mut self.inventory)
                        && let Some(i) = env.recipes.recipes.iter().position(|r| r.name == name)
                    {
                        self.events.push(PlayerEvent::CraftCancelled { recipe: i });
                    }
                }
            }
        }
        if let Some((name, made)) = crafting::advance(&mut self.inventory, f64::from(dt_s)) {
            if let Some(i) = env.recipes.recipes.iter().position(|r| r.name == name) {
                self.events.push(PlayerEvent::Crafted { recipe: i });
            }
            if let Crafted::Material(id, _) = made
                && self.selected_material.is_none()
            {
                self.selected_material = Some(id);
            }
        }
    }

    /// The current mode.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// The body state (feet position, velocity, grounded).
    pub fn body(&self) -> &CharacterState {
        &self.body
    }

    /// Dimensions and speeds of the body.
    pub fn params(&self) -> &CharacterParams {
        &self.params
    }

    /// What the last tick reported (immersion, ground material, frozen).
    pub fn report(&self) -> &StepReport {
        &self.report
    }

    /// Eye position at the last tick.
    pub fn eye_m(&self) -> DVec3 {
        self.body.eye_m(&self.params)
    }

    /// Eye position `alpha` (0 to 1) of the way from the previous tick to the last one, for
    /// drawing between ticks.
    pub fn eye_interpolated_m(&self, alpha: f32) -> DVec3 {
        let feet = self
            .previous_position_m
            .lerp(self.body.position_m, f64::from(alpha.clamp(0.0, 1.0)));
        feet + DVec3::new(0.0, self.params.eye_height_m, 0.0)
    }

    /// Switches to the other mode. Entering fly mode keeps the body where it is; entering
    /// survival mode drops the body from where the camera is (`eye_m`), at rest.
    pub fn toggle_mode(&mut self, eye_m: DVec3) {
        match self.mode {
            Mode::Survival => self.mode = Mode::Fly,
            Mode::Fly => {
                self.mode = Mode::Survival;
                let feet = eye_m - DVec3::new(0.0, self.params.eye_height_m, 0.0);
                self.body = CharacterState::new(feet);
                self.previous_position_m = feet;
            }
        }
        self.sprinting = false;
    }

    /// Whether the player sprints: the sprint input was held while walking forward, with energy
    /// above the exhaustion limit of the data, since the feet last pushed off the ground.
    pub fn is_sprinting(&self) -> bool {
        self.sprinting
    }

    /// Starts, keeps up or ends the sprint for this tick. It starts on the ground, lasts through
    /// a jump, and an exhausted player has to let go of the input before the next one.
    fn update_sprint(&mut self, input: &PlayerInput) {
        let energy = (self.life.as_ref()).map_or(1.0, |l| l.needs().energy_fraction(l.params()));
        self.winded = input.sprint && (self.winded || energy <= self.sprint_min_energy);
        self.sprinting = input.sprint
            && input.forward > 0.0
            && !self.winded
            && !self.report.swimming
            && (self.sprinting || self.body.grounded);
    }

    /// In fly mode: keeps the body under the camera, so a save and a switch to survival start
    /// from where the camera is.
    pub fn follow_camera(&mut self, eye_m: DVec3) {
        let feet = eye_m - DVec3::new(0.0, self.params.eye_height_m, 0.0);
        self.body.position_m = feet;
        self.previous_position_m = feet;
    }

    /// The player's capsule for the physics world (survival mode only; the pose after the last
    /// tick, which the physics world uses in its next tick).
    pub fn capsule(&self) -> Option<PlayerCapsule> {
        (self.mode == Mode::Survival).then_some(PlayerCapsule {
            feet_m: self.body.position_m,
            radius_m: self.params.half_width_m as f32,
            height_m: self.params.height_m as f32,
            max_speed_m_s: self.capsule_max_speed_m_s,
        })
    }

    /// Takes the hits of bodies on the capsule (`PlayerHit`, from the physics world): those with
    /// an energy above the injury threshold become [`PlayerEvent::Injured`]. Nothing happens in
    /// fly mode (damage is suspended).
    pub fn apply_hits(&mut self, hits: &[PlayerHit]) {
        if self.mode != Mode::Survival {
            return;
        }
        for hit in hits {
            if hit.energy_j >= self.injury.impact_injury_energy_j {
                let e = PlayerEvent::Injured {
                    energy_j: hit.energy_j,
                    damage_fraction: self.injury.damage_fraction(hit.energy_j),
                    cause: InjuryCause::Impact {
                        body_mass_kg: hit.mass_kg,
                    },
                };
                self.events.push(e.clone());
                self.life_events.push(e);
            }
        }
    }

    /// One 20 Hz tick. Does nothing in fly mode. `bodies` are the rigid bodies near the player
    /// after the tick's physics step (the controller treats the heavy ones as obstacles, see
    /// `cw_physics::character`). The events of the tick are kept until [`Player::take_events`].
    pub fn tick(
        &mut self,
        input: &PlayerInput,
        world: &VoxelWorld,
        classes: &MaterialClasses,
        water: &dyn WaterPort,
        bodies: &[BodyObstacle],
        dt_s: f32,
    ) {
        self.previous_position_m = self.body.position_m;
        if self.mode != Mode::Survival {
            return;
        }
        let mut character = input.to_character();
        character.wish *= self.carry_speed_factor();
        self.update_sprint(input);
        character.sprint = self.sprinting;
        self.report = step_character(
            &mut self.body,
            &character,
            &self.params,
            world,
            classes,
            water,
            bodies,
            dt_s,
        );
        if let Some(speed) = self.report.impact_speed_m_s
            && speed >= LANDING_REPORT_MIN_M_S
        {
            let e = PlayerEvent::Landed {
                impact_speed_m_s: speed,
                injurious: speed > self.injury.fall_injury_speed_m_s,
            };
            self.events.push(e.clone());
            self.life_events.push(e);
        }
        if let Some(crush) = self.report.crush
            && crush.energy_j >= self.injury.impact_injury_energy_j
        {
            let e = PlayerEvent::Injured {
                energy_j: crush.energy_j,
                damage_fraction: self.injury.damage_fraction(crush.energy_j),
                cause: InjuryCause::Crush {
                    body_mass_kg: crush.mass_kg,
                },
            };
            self.events.push(e.clone());
            self.life_events.push(e);
        }
    }

    /// Gives the player needs and health (task C). `spawn_m` is where a new life starts. A
    /// player without them (the body tests of tasks A to B) neither breathes nor takes damage.
    pub fn enable_life(&mut self, params: Arc<NeedsParams>, spawn_m: DVec3) {
        self.life = Some(Life::new(params, spawn_m));
    }

    /// Restores the life from the player file (a file without one keeps the new life). On an
    /// error (a stash of a material the data no longer has) nothing is changed and the caller
    /// reports it.
    pub fn restore_life(
        &mut self,
        save: &PlayerSave,
        registry: &MaterialRegistry,
    ) -> Result<(), String> {
        let (Some(life), Some(saved)) = (self.life.as_ref(), save.life.as_ref()) else {
            return Ok(());
        };
        let restored = Life::from_save(life.params_arc(), saved, registry)?;
        self.life = Some(restored);
        Ok(())
    }

    /// The life: needs, health, the water port and the stashes (`None` without
    /// [`Player::enable_life`]).
    pub fn life(&self) -> Option<&Life> {
        self.life.as_ref()
    }

    /// The life, for tests and the debug tools.
    pub fn life_mut(&mut self) -> Option<&mut Life> {
        self.life.as_mut()
    }

    /// What the body is doing, for the metabolic rate.
    pub fn activity(&self, input: &PlayerInput) -> Activity {
        if self.report.swimming {
            Activity::Swimming
        } else if self.sprinting {
            Activity::Sprinting
        } else if matches!(self.interaction.dig_status(), DigStatus::Digging { .. }) {
            Activity::Digging
        } else if input.forward != 0.0 || input.right != 0.0 {
            Activity::Walking
        } else {
            Activity::Idle
        }
    }

    /// One 20 Hz tick of the needs, after [`Player::tick`] and before [`Player::interact`]:
    /// breathing, body heat, water, drinking, health and, at zero health, death (the inventory
    /// goes back into the world and the player starts again at the spawn point). Returns the
    /// events for the simulations (the voxels the player changed). Nothing happens in fly mode
    /// (needs and damage are suspended) or without [`Player::enable_life`].
    pub fn live(
        &mut self,
        input: &PlayerInput,
        world: &mut VoxelWorld,
        env: &LiveEnv<'_>,
        dt_s: f32,
    ) -> Vec<SimEvent> {
        let events = std::mem::take(&mut self.life_events);
        let activity = self.activity(input);
        let body = self.body_box();
        let eye_m = self.body.eye_m(&self.params);
        let Some(life) = self.life.as_mut() else {
            return Vec::new();
        };
        if self.mode != Mode::Survival {
            env.air.set_head(None);
            return Vec::new();
        }
        let out = life.tick(
            env,
            &LifeInput {
                activity,
                drink: input.drink,
                report: &self.report,
                feet_m: self.body.position_m,
                eye_m,
                view: (input.yaw_rad, input.pitch_rad),
                body_box: (body.min_m, body.max_m),
                events: &events,
                dt_s: f64::from(dt_s),
            },
            world,
            &mut self.inventory,
        );
        self.events.extend(out.events);
        if let Some(spawn) = out.respawn {
            // A new life: a body at rest at the spawn point (it waits there for the chunks to
            // load, like a new player), an empty inventory (already emptied by the drop).
            self.body = CharacterState::new(spawn);
            self.previous_position_m = spawn;
            self.sprinting = false;
            self.active_tool = None;
            self.selected_material = None;
            self.interaction.reset_dig();
        }
        out.sim_events
    }

    /// The events since the last call, oldest first.
    pub fn take_events(&mut self) -> Vec<PlayerEvent> {
        std::mem::take(&mut self.events)
    }

    /// A hash of the mode and the exact pose, for determinism tests.
    pub fn pose_hash(&self) -> u64 {
        self.body.pose_hash() ^ u64::from(self.mode == Mode::Fly)
    }
}
