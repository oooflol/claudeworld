//! Game rules above the simulations (PLAN section 6, M6 `docs/milestones/M6.md`).
//!
//! Task A holds the player: the body and its modes ([`Player`]), the per-tick input
//! ([`PlayerInput`]), the versioned player file ([`PlayerSave`]) and the headless input script
//! ([`PlayerScript`]). Task A2 adds the meeting with rigid-body debris: the capsule for the
//! physics world ([`Player::capsule`]), the hits on it ([`Player::apply_hits`]) and the blunt
//! injury event ([`PlayerEvent::Injured`]). Inventory, needs and crafting follow in later tasks
//! of M6.
//!
//! Plain structs, no ECS (M7 brings one if creatures need it). The crate depends on `cw_core`,
//! `cw_data`, `cw_voxel` and `cw_physics`, never on a `cw_sim_*` crate: what the player needs
//! from a simulation arrives through a narrow port (today the water port of
//! `cw_physics::character`). Everything here is headless and tested without a window.

mod crafting;
mod death;
mod exposure;
mod felling;
mod interaction;
mod inventory;
mod life;
mod needs;
mod player;
mod save;
mod script;
mod water;

pub use crafting::{
    CraftError, advance as advance_craft, can_craft, cancel as cancel_craft, craftable,
    pick_inputs, start as start_craft,
};
pub use death::{DropReport, Stash, StashSave, drop_inventory};
pub use exposure::{
    Exposure, HeatSource, LOOK_AROUND_INTERVAL_TICKS, UNDER_COVER, Weather, glow_w_m2, shelter,
};
pub use felling::{BodyTarget, Felling, LiftBlock, chop_cells};
pub use interaction::{
    ActiveTool, Aim, BodyBox, DigBlock, DigPlan, DigStatus, DisplaceLiquid, EVENT_MARGIN_VOXELS,
    Efficiency, Hands, IGNITE_INTERVAL_S, InteractEnv, Interaction, PLACE_INTERVAL_S, PlaceBlock,
    PlaceRequest, dig_work_j, footprint_cells, laid_voxel, pick, plan_dig, voxel_dig_time_s,
};
pub use inventory::{
    CraftJob, Crafted, HeldInput, Inventory, InventoryError, InventorySave, JobOutput, JobSave,
    LogItem, LogSave, MG_PER_KG, MachineItem, MachineSave, PartRole, SculptedStats, ToolItem,
    ToolPart, ToolSave,
};
pub use life::{
    CONTACT_BURN_INTERVAL_TICKS, CONTACT_BURN_MARGIN_M, EatError, Life, LifeInput, LifeOutput,
    LifeSave, LiveEnv, Roasted,
};
pub use needs::{
    Activity, AirSense, FoodSpec, HAZARDS, Hazard, Needs, NeedsError, NeedsParams, NeedsSave,
    NeedsTotals, StepInput, StepOutput, WASTE_DROP_PHYSICAL_MG,
};
pub use player::{
    ActionEnv, InjuryCause, LANDING_REPORT_MIN_M_S, Mode, Player, PlayerAction, PlayerEvent,
    PlayerInput,
};
pub use save::{PLAYER_FILE, PLAYER_FILE_VERSION, PlayerFileError, PlayerSave};
pub use script::{ARRIVAL_RADIUS_M, PlayerScript, SLOW_RADIUS_M, ScriptAction, ScriptError};
pub use water::{
    DrinkStatus, DrinkTarget, SurfaceWater, WaterLane, WaterOutput, find_drink_target,
    touches_burning,
};
