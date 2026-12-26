//! Dig and place: the player's hands in the world (M6 task B, ADR 0006).
//!
//! **Dig.** Holding the button builds progress on the voxel under the crosshair; when the
//! progress reaches the time of the dig, the voxel (and the rest of the tool's footprint) is
//! removed and its mass goes into the inventory. The time and the gate come from data:
//!
//! - a Solid voxel can be dug only if the tool's hardness is at least the voxel's
//!   `hardness_mohs`; the time is `voxel mass / dig rate x (1 + (h_material / h_tool)^2)`
//!   (the `1 +` is the soft-material case, the square is a documented, tunable scaling: the
//!   harder the material is compared with the tool, the more strokes it takes);
//! - a Granular voxel is scooped, not cut: its grains' hardness does not gate it, and the time
//!   is `voxel mass / dig rate`;
//! - a tool that suits the ground is faster: the rate is multiplied by its [`Efficiency`] on wood,
//!   rock or loose ground (1 for the hand and the tools of `tools.ron`);
//! - liquids and gases are not dug (drinking is the water port of task C).
//!
//! **Wear.** Every voxel dug takes durability from the tool in hand ([`dig_work_j`]: its mass
//! times its hardness, by `tools.ron`); [`crate::Player::wear_active_tool`] books it.
//!
//! **Footprint.** The tool takes `(a, b, d)` voxels: `a x b` in the plane of the face that was
//! hit (placed so that the voxel under the crosshair is one of them, on the side of the hit
//! point) and `d` deep. The progress is on the whole set: its time is the sum of the times of
//! its voxels, and the voxels the tool cannot dig (air, liquid, a solid that is too hard) are
//! left out of the set. Only the voxel under the crosshair can block the dig.
//!
//! **Place.** One voxel per press (and per [`PLACE_INTERVAL_S`] while held) from the selected
//! material: it needs at least one voxel mass of it and takes exactly that. Placing into
//! liquid displaces the liquid as the debug brush does (the caller supplies the displacement,
//! `cw_sim_structural::displace_liquid`, which this crate may not depend on).
//!
//! **Water of wet soil.** A voxel of soil holds no water of its own: the moisture of the soil
//! is a store per hydro column. The voxel mass is the dry bulk mass, so the inventory takes the
//! dry mass, and the water stays in the hydro (the `VoxelsRemoved` event makes the hydro rescan
//! the column; the water that the lost soil can no longer hold surfaces, counted in the hydro's
//! ledger). See ADR 0006.

use crate::inventory::{Inventory, ToolItem};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, IVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{Material, MaterialRegistry, Phase, ToolAction, ToolsData};
use cw_sim::{SimEvent, VoxelBox};
use cw_voxel::{RayHit, UnloadedPolicy, Voxel, VoxelWorld, raycast_with};
use serde::{Deserialize, Serialize};

/// Seconds between two voxels placed while the place button is held.
pub const PLACE_INTERVAL_S: f32 = 0.25;
/// Voxels added around the changed voxels in the event that wakes the simulations.
pub const EVENT_MARGIN_VOXELS: i32 = 2;
/// Skin in metres used when testing a voxel against the body, so a body that rests on a face
/// does not count as inside the voxel next to it.
const BODY_SKIN_M: f64 = 1.0e-4;

/// Where the player looks from and in which direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aim {
    /// The eye in world metres.
    pub eye_m: DVec3,
    /// Unit view direction.
    pub forward: Vec3,
}

impl Aim {
    /// The aim from the eye and the view angles (yaw 0 looks along +z and turns towards +x;
    /// positive pitch looks up), as `FlyCamera::forward` computes it.
    pub fn from_view(eye_m: DVec3, yaw_rad: f32, pitch_rad: f32) -> Self {
        Self {
            eye_m,
            forward: Vec3::new(
                pitch_rad.cos() * yaw_rad.sin(),
                pitch_rad.sin(),
                pitch_rad.cos() * yaw_rad.cos(),
            ),
        }
    }
}

/// A box in world metres (the player's body, for refusing to place a block into it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyBox {
    /// Smallest corner.
    pub min_m: DVec3,
    /// Largest corner.
    pub max_m: DVec3,
}

impl BodyBox {
    /// Whether the voxel overlaps the box (touching faces do not count).
    pub fn overlaps_voxel(&self, pos: VoxelPos) -> bool {
        let size = f64::from(VOXEL_SIZE_M);
        let lo = pos.0.as_dvec3() * size;
        let hi = lo + DVec3::splat(size);
        (0..3).all(|a| lo[a] < self.max_m[a] - BODY_SKIN_M && hi[a] > self.min_m[a] + BODY_SKIN_M)
    }
}

/// Factors on the dig rate by the kind of ground.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Efficiency {
    /// On solids tagged `wood`.
    pub wood: f32,
    /// On solids tagged `rock`, `stone` or `ore`.
    pub rock: f32,
    /// On granular materials.
    pub soil: f32,
}

impl Default for Efficiency {
    fn default() -> Self {
        Self {
            wood: 1.0,
            rock: 1.0,
            soil: 1.0,
        }
    }
}

impl Efficiency {
    /// The factor on `material` (1 for solids that are neither wood nor rock).
    pub fn on(&self, material: &Material) -> f32 {
        let tagged = |tags: &[&str]| material.tags.iter().any(|t| tags.contains(&t.as_str()));
        if material.phase == Phase::Granular {
            self.soil
        } else if tagged(&["wood"]) {
            self.wood
        } else if tagged(&["rock", "stone", "ore"]) {
            self.rock
        } else {
            1.0
        }
    }
}

/// The tool in use, resolved from data: the hand, or a tool item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveTool {
    /// Hardness of the tool (Mohs): the head material's, or the hand's.
    pub hardness_mohs: f32,
    /// Dig rate on soft material in kg per second of game time: the data's physical rate times
    /// [`ToolsData::game_time_factor`].
    pub dig_rate_kg_s: f32,
    /// Reach from the eye in metres.
    pub reach_m: f32,
    /// Footprint of a dig in voxels.
    pub footprint_voxels: (u8, u8, u8),
    /// What the dig button does with it: dig, or light the voxel under the crosshair.
    pub action: ToolAction,
    /// Radius of the chop sphere in metres for a tool that chops (an axe, ADR 0009): a stroke
    /// on a solid takes the voxels of the hit material within this radius of the hit voxel
    /// instead of the footprint.
    pub chop_radius_m: Option<f32>,
    /// Factors on the dig rate by the kind of ground.
    pub efficiency: Efficiency,
    /// What is left of its durability, 1 fresh to 0 broken; `None` if it does not wear.
    pub wear_fraction: Option<f32>,
}

impl ActiveTool {
    /// The hand.
    pub fn hand(tools: &ToolsData) -> Self {
        Self {
            hardness_mohs: tools.hand.hardness_mohs,
            dig_rate_kg_s: tools.hand.dig_rate_kg_s * tools.game_time_factor,
            reach_m: tools.hand.reach_m,
            footprint_voxels: (1, 1, 1),
            action: ToolAction::Dig,
            chop_radius_m: None,
            efficiency: Efficiency::default(),
            wear_fraction: None,
        }
    }

    /// A tool item: the figures of its own shape if it was sculpted, otherwise the hardness of its
    /// head's material and the rate, reach and footprint of its definition. `None` if the tool is not in the data or its head has no hardness.
    pub fn of_item(
        item: &ToolItem,
        tools: &ToolsData,
        registry: &MaterialRegistry,
    ) -> Option<Self> {
        if let Some(s) = &item.sculpted {
            return Some(Self {
                hardness_mohs: s.hardness_mohs,
                dig_rate_kg_s: s.dig_rate_kg_s * tools.game_time_factor,
                reach_m: s.reach_m,
                footprint_voxels: s.footprint_voxels,
                action: ToolAction::Dig,
                chop_radius_m: s.chop_radius_m,
                efficiency: s.efficiency,
                wear_fraction: item.wear_fraction(tools),
            });
        }
        let def = tools.tool(&item.tool)?;
        let head = registry.get(item.head_material()?)?;
        Some(Self {
            hardness_mohs: head.hardness_mohs?,
            dig_rate_kg_s: def.dig_rate_kg_s * tools.game_time_factor,
            reach_m: def.reach_m,
            footprint_voxels: def.footprint_voxels,
            action: def.action,
            chop_radius_m: def.chop_radius_m,
            efficiency: Efficiency::default(),
            wear_fraction: item.wear_fraction(tools),
        })
    }
}

/// Liquid displacement for placing into water: the voxels to write for the liquid in the cells
/// before they are overwritten, or `None` if the liquid finds no room (then nothing is placed).
/// `cw_sim_structural::displace_liquid` is the implementation.
pub type DisplaceLiquid<'a> =
    &'a dyn Fn(&VoxelWorld, &[VoxelPos]) -> Option<Vec<(VoxelPos, Voxel)>>;

/// What the interaction needs from the app besides the world.
#[derive(Clone, Copy)]
pub struct InteractEnv<'a> {
    /// The materials.
    pub registry: &'a MaterialRegistry,
    /// The tools.
    pub tools: &'a ToolsData,
    /// How picking treats chunks that are not loaded (`Hit` in a streamed world).
    pub unloaded: UnloadedPolicy,
    /// How liquid is displaced when a block is placed into it; without it, nothing is placed
    /// into liquid.
    pub displace: Option<DisplaceLiquid<'a>>,
}

/// Why a dig does not progress.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DigBlock {
    /// The crosshair is on nothing within reach.
    NothingThere,
    /// What is under the crosshair has not been loaded yet.
    NotLoaded,
    /// The voxel is a liquid or a gas: not dug.
    NotDiggable(MaterialId),
    /// The voxel is a solid harder than the tool.
    TooHard {
        /// The material.
        material: MaterialId,
        /// Its Mohs hardness.
        voxel_hardness: f32,
        /// The tool's.
        tool_hardness: f32,
    },
}

/// The dig the crosshair would do: the voxels, with their materials, and the time in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct DigPlan {
    /// The voxel under the crosshair.
    pub target: VoxelPos,
    /// The voxels the dig removes, in a fixed order (depth, then the two plane axes), with the
    /// materials they have now. The target is among them.
    pub voxels: Vec<(VoxelPos, MaterialId)>,
    /// Time to dig all of them in seconds.
    pub time_s: f64,
}

/// What the dig is doing, for the HUD.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DigStatus {
    /// The dig button is not held.
    #[default]
    Idle,
    /// Held, but nothing can be dug.
    Blocked(DigBlock),
    /// Digging.
    Digging {
        /// Fraction of the time done, 0 to 1.
        progress: f32,
        /// Time of the whole dig in seconds.
        time_s: f32,
        /// The voxel under the crosshair.
        target: VoxelPos,
        /// Its material.
        material: MaterialId,
        /// Voxels the dig takes.
        voxels: usize,
    },
}

/// Why nothing was placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceBlock {
    /// No material is selected.
    NoSelection,
    /// The selected material is not a solid or granular one (liquids and gases are not placed).
    NotPlaceable,
    /// The inventory holds less than one voxel of the material.
    NotEnough {
        /// Held in milligrams.
        have_mg: u64,
        /// One voxel in milligrams.
        need_mg: u64,
    },
    /// The crosshair is on nothing within reach.
    NothingThere,
    /// The cell is not loaded or outside the world.
    NotLoaded,
    /// The cell is taken (or the ray started inside the material).
    Occupied,
    /// The player stands in the cell.
    InsideBody,
    /// Liquid in the cell could not be displaced.
    NoRoomForLiquid,
}

/// Picks the first voxel that is not a gas within `reach_m` along the aim.
pub fn pick(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    aim: &Aim,
    reach_m: f32,
    unloaded: UnloadedPolicy,
) -> Option<RayHit> {
    raycast_with(
        world,
        aim.eye_m.as_vec3(),
        aim.forward,
        reach_m,
        |v| {
            registry
                .get(v.material())
                .is_none_or(|m| m.phase != Phase::Gas)
        },
        unloaded,
    )
}

/// Whether an edit at `pos` may be made: inside the world and, in a streamed world, loaded.
fn editable(world: &VoxelWorld, pos: VoxelPos) -> bool {
    world.bounds().contains(pos) && (!world.edits_need_loaded() || world.is_loaded(pos.chunk()))
}

/// Time in seconds to dig one voxel of `material` with `tool`, or why it cannot be dug.
/// Solid: `mass / rate x (1 + (h_material / h_tool)^2)` when the tool is at least as hard;
/// granular: `mass / rate`.
pub fn voxel_dig_time_s(
    registry: &MaterialRegistry,
    material: MaterialId,
    tool: &ActiveTool,
) -> Result<f64, DigBlock> {
    let Some(m) = registry.get(material) else {
        return Err(DigBlock::NotDiggable(material));
    };
    let mass_kg = registry.voxel_mass_mg(material) as f64 / crate::inventory::MG_PER_KG;
    let base_s = mass_kg / f64::from(tool.dig_rate_kg_s * tool.efficiency.on(m));
    match m.phase {
        Phase::Granular => Ok(base_s),
        Phase::Solid => {
            let h_material = f64::from(m.hardness_mohs.unwrap_or(0.0));
            let h_tool = f64::from(tool.hardness_mohs);
            if h_tool <= 0.0 || h_tool < h_material {
                return Err(DigBlock::TooHard {
                    material,
                    voxel_hardness: h_material as f32,
                    tool_hardness: tool.hardness_mohs,
                });
            }
            let ratio = h_material / h_tool;
            Ok(base_s * (1.0 + ratio * ratio))
        }
        Phase::Liquid | Phase::Gas => Err(DigBlock::NotDiggable(material)),
    }
}

/// Durability that digging one voxel of `material` takes from a tool, in joules.
pub fn dig_work_j(registry: &MaterialRegistry, tools: &ToolsData, material: MaterialId) -> f64 {
    let mass_kg = registry.voxel_mass_mg(material) as f64 / crate::inventory::MG_PER_KG;
    registry
        .get(material)
        .map_or(0.0, |m| tools.wear.work_j(m, mass_kg))
}

/// The voxels of a footprint around `hit`, in the fixed order: the depth along the inward
/// normal, then the first and the second axis of the face plane. `point_m` is the hit point,
/// which decides on which side of the target a side of two voxels extends.
pub fn footprint_cells(hit: &RayHit, point_m: DVec3, footprint: (u8, u8, u8)) -> Vec<VoxelPos> {
    let n = if hit.normal == IVec3::ZERO {
        IVec3::Y
    } else {
        hit.normal
    };
    let axis = (0..3).find(|&a| n[a] != 0).unwrap_or(1);
    let (t1, t2) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let size = f64::from(VOXEL_SIZE_M);
    // First offset along a tangent axis: the side of two voxels lies on the side of the hit
    // point within the target voxel.
    let first = |t: usize, extent: u8| -> i32 {
        if extent <= 1 {
            return 0;
        }
        let p = point_m[t] / size;
        let upper_half = p - p.floor() >= 0.5;
        let e = i32::from(extent);
        if upper_half { -((e - 1) / 2) } else { -(e / 2) }
    };
    let (a, b, d) = footprint;
    let (lo1, lo2) = (first(t1, a), first(t2, b));
    let mut cells = Vec::with_capacity(usize::from(a) * usize::from(b) * usize::from(d));
    for k in 0..i32::from(d) {
        for i in lo1..lo1 + i32::from(a) {
            for j in lo2..lo2 + i32::from(b) {
                let mut off = -n * k;
                off[t1] += i;
                off[t2] += j;
                cells.push(VoxelPos(hit.voxel.0 + off));
            }
        }
    }
    cells
}

/// The dig the aim would do with `tool`: what the crosshair is on, then the footprint.
pub fn plan_dig(
    world: &VoxelWorld,
    env: &InteractEnv<'_>,
    tool: &ActiveTool,
    aim: &Aim,
) -> Result<DigPlan, DigBlock> {
    let hit =
        pick(world, env.registry, aim, tool.reach_m, env.unloaded).ok_or(DigBlock::NothingThere)?;
    if !editable(world, hit.voxel) {
        return Err(DigBlock::NotLoaded);
    }
    let point = aim.eye_m + aim.forward.as_dvec3() * f64::from(hit.distance_m);
    let target_material = world.get(hit.voxel).material();
    let chop = tool.chop_radius_m.filter(|_| {
        env.registry
            .get(target_material)
            .is_some_and(|m| m.phase == Phase::Solid)
    });
    let cells = match chop {
        Some(r) => crate::felling::chop_cells(world, hit.voxel, r),
        None => footprint_cells(&hit, point, tool.footprint_voxels),
    };
    let mut voxels = Vec::new();
    let mut time_s = 0.0;
    for pos in cells {
        let is_target = pos == hit.voxel;
        if !editable(world, pos) {
            continue;
        }
        let material = world.get(pos).material();
        match voxel_dig_time_s(env.registry, material, tool) {
            Ok(t) => {
                voxels.push((pos, material));
                time_s += t;
            }
            Err(block) if is_target => return Err(block),
            Err(_) => {}
        }
    }
    Ok(DigPlan {
        target: hit.voxel,
        voxels,
        time_s,
    })
}

/// The box that wakes the simulations after the changes at `positions`.
pub(crate) fn event_region(positions: impl IntoIterator<Item = VoxelPos>) -> Option<VoxelBox> {
    let mut region: Option<VoxelBox> = None;
    for p in positions {
        let b = VoxelBox::single(p);
        region = Some(region.map_or(b, |r| r.union(b)));
    }
    region.map(|r| {
        VoxelBox::new(
            VoxelPos(r.min.0 - IVec3::splat(EVENT_MARGIN_VOXELS)),
            VoxelPos(r.max.0 + IVec3::splat(EVENT_MARGIN_VOXELS)),
        )
    })
}

/// The progress of the dig and the place cooldown. One per player.
#[derive(Clone, Debug, Default)]
pub struct Interaction {
    plan: Option<DigPlan>,
    progress_s: f64,
    status: DigStatus,
    place_cooldown_s: f32,
    last_place: Option<Result<VoxelPos, PlaceBlock>>,
    ignite_cooldown_s: f32,
    /// Durability the finished digs took since [`Interaction::take_work_j`].
    work_j: f64,
}

/// Seconds between two lightings while the button is held with a fire starter in hand.
pub const IGNITE_INTERVAL_S: f32 = 1.0;

impl Interaction {
    /// A fresh interaction.
    pub fn new() -> Self {
        Self::default()
    }

    /// What the dig is doing, for the HUD.
    pub fn dig_status(&self) -> DigStatus {
        self.status
    }

    /// The wear of the digs finished since the last call, in joules of durability
    /// ([`dig_work_j`]).
    pub fn take_work_j(&mut self) -> f64 {
        std::mem::take(&mut self.work_j)
    }

    /// The result of the last place attempt: the voxel placed or why not.
    pub fn last_place(&self) -> Option<Result<VoxelPos, PlaceBlock>> {
        self.last_place
    }

    /// One tick of a fire starter in hand: with the button held, the voxel under the crosshair
    /// within the reach of the tool is the one to light, now and then every
    /// [`IGNITE_INTERVAL_S`] while held. Returns it (the app passes it to the fire's ignition
    /// request); nothing is dug, so the dig progress is forgotten.
    pub fn ignite_tick(
        &mut self,
        world: &VoxelWorld,
        env: &InteractEnv<'_>,
        tool: &ActiveTool,
        aim: &Aim,
        held: bool,
        dt_s: f32,
    ) -> Option<VoxelPos> {
        self.reset_dig();
        if !held {
            self.ignite_cooldown_s = 0.0;
            return None;
        }
        self.ignite_cooldown_s -= dt_s;
        if self.ignite_cooldown_s > 0.0 {
            return None;
        }
        let hit = pick(world, env.registry, aim, tool.reach_m, env.unloaded)?;
        if !editable(world, hit.voxel) {
            return None;
        }
        self.ignite_cooldown_s = IGNITE_INTERVAL_S;
        Some(hit.voxel)
    }

    /// Forgets the progress (the button was released, the tool changed or the mode switched).
    pub fn reset_dig(&mut self) {
        self.plan = None;
        self.progress_s = 0.0;
        self.status = DigStatus::Idle;
    }

    /// One tick of digging: with the button held, builds progress on the voxel under the
    /// crosshair for `dt_s` seconds; when the time is up, removes the voxels, moves their mass
    /// into the inventory and returns the event for the simulations. Progress is kept while the
    /// plan (target, voxels and their materials) stays the same, and starts again when it
    /// changes or the button is released.
    pub fn dig_tick(
        &mut self,
        hands: &mut Hands<'_>,
        tool: &ActiveTool,
        aim: &Aim,
        held: bool,
        dt_s: f64,
    ) -> Option<SimEvent> {
        if !held {
            self.reset_dig();
            return None;
        }
        let plan = match plan_dig(hands.world, &hands.env, tool, aim) {
            Ok(plan) => plan,
            Err(block) => {
                self.plan = None;
                self.progress_s = 0.0;
                self.status = DigStatus::Blocked(block);
                return None;
            }
        };
        if self.plan.as_ref() != Some(&plan) {
            self.progress_s = 0.0;
        }
        self.progress_s += dt_s;
        if self.progress_s < plan.time_s {
            let material = hands.world.get(plan.target).material();
            self.status = DigStatus::Digging {
                progress: (self.progress_s / plan.time_s) as f32,
                time_s: plan.time_s as f32,
                target: plan.target,
                material,
                voxels: plan.voxels.len(),
            };
            self.plan = Some(plan);
            return None;
        }
        // Done. The inventory is credited first: if it could overflow nothing is removed.
        for &(_, material) in &plan.voxels {
            if hands
                .inventory
                .add(material, hands.env.registry.voxel_mass_mg(material))
                .is_err()
            {
                self.reset_dig();
                return None;
            }
        }
        for &(pos, material) in &plan.voxels {
            hands.world.set(pos, Voxel::AIR);
            self.work_j += dig_work_j(hands.env.registry, hands.env.tools, material);
        }
        self.reset_dig();
        event_region(plan.voxels.iter().map(|&(p, _)| p))
            .map(|region| SimEvent::VoxelsRemoved { region })
    }

    /// Tries to place one voxel of the selected material from the inventory where the aim
    /// points: into the empty cell in front of the face that was hit, or into liquid that is
    /// hit (the liquid is displaced). The voxel mass is taken from the inventory exactly.
    /// Returns the event for the simulations, or why nothing was placed.
    pub fn place(
        &mut self,
        hands: &mut Hands<'_>,
        request: &PlaceRequest,
    ) -> Result<SimEvent, PlaceBlock> {
        let result = place_voxel(hands, request);
        self.last_place = Some(result.as_ref().map(|(pos, _)| *pos).map_err(|e| *e));
        result.map(|(_, event)| event)
    }

    /// One tick of placing: with the button held, places a voxel at most every
    /// [`PLACE_INTERVAL_S`].
    pub fn place_tick(
        &mut self,
        hands: &mut Hands<'_>,
        request: &PlaceRequest,
        held: bool,
        dt_s: f32,
    ) -> Option<SimEvent> {
        self.place_cooldown_s = (self.place_cooldown_s - dt_s).max(0.0);
        if !held || self.place_cooldown_s > 0.0 {
            return None;
        }
        self.place_cooldown_s = PLACE_INTERVAL_S;
        self.place(hands, request).ok()
    }
}

/// Where a voxel is placed from and what with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaceRequest {
    /// Reach in metres (the tool in hand's).
    pub reach_m: f32,
    /// The material to place.
    pub selected: Option<MaterialId>,
    /// Where the player looks.
    pub aim: Aim,
    /// The player's body: nothing is placed into it.
    pub body: BodyBox,
}

/// What the hands work on: the world, the inventory and the data.
pub struct Hands<'a> {
    /// The world that is dug and built in.
    pub world: &'a mut VoxelWorld,
    /// Where the mass goes to and comes from.
    pub inventory: &'a mut Inventory,
    /// The data and the app's hooks.
    pub env: InteractEnv<'a>,
}

/// The voxel a hand, a brush or a dropped pile lays: solids carry the mark of the placed
/// ([`cw_voxel::PLACED_STATE_BIT`]), loose ground and the rest do not.
pub fn laid_voxel(registry: &MaterialRegistry, material: MaterialId) -> Voxel {
    let solid = registry
        .get(material)
        .is_some_and(|m| m.phase == Phase::Solid);
    if solid {
        Voxel::placed(material)
    } else {
        Voxel::from_material(material)
    }
}

fn place_voxel(
    hands: &mut Hands<'_>,
    request: &PlaceRequest,
) -> Result<(VoxelPos, SimEvent), PlaceBlock> {
    let Hands {
        world,
        inventory,
        env,
    } = hands;
    let PlaceRequest {
        reach_m,
        selected,
        aim,
        body,
    } = *request;
    let material = selected.ok_or(PlaceBlock::NoSelection)?;
    let placeable = env
        .registry
        .get(material)
        .is_some_and(|m| matches!(m.phase, Phase::Solid | Phase::Granular));
    if !placeable {
        return Err(PlaceBlock::NotPlaceable);
    }
    let need_mg = env.registry.voxel_mass_mg(material);
    let have_mg = inventory.material_mg(material);
    if have_mg < need_mg {
        return Err(PlaceBlock::NotEnough { have_mg, need_mg });
    }
    let hit =
        pick(world, env.registry, &aim, reach_m, env.unloaded).ok_or(PlaceBlock::NothingThere)?;
    if hit.distance_m <= 0.0 {
        return Err(PlaceBlock::Occupied);
    }
    // Where the voxel goes: the empty cell before the face that was hit, or the liquid voxel
    // that was hit (the water is pushed aside).
    let hit_liquid = env
        .registry
        .get(world.get(hit.voxel).material())
        .is_some_and(|m| m.phase == Phase::Liquid);
    let cell = if hit_liquid { hit.voxel } else { hit.previous };
    if cell == hit.voxel && !hit_liquid {
        return Err(PlaceBlock::Occupied);
    }
    if !editable(world, cell) {
        return Err(PlaceBlock::NotLoaded);
    }
    if body.overlaps_voxel(cell) {
        return Err(PlaceBlock::InsideBody);
    }
    let here = env
        .registry
        .get(world.get(cell).material())
        .map(|m| m.phase);
    let mut writes: Vec<(VoxelPos, Voxel)> = Vec::new();
    match here {
        Some(Phase::Gas) => {}
        Some(Phase::Liquid) => {
            let displace = env.displace.ok_or(PlaceBlock::NoRoomForLiquid)?;
            writes = displace(world, &[cell]).ok_or(PlaceBlock::NoRoomForLiquid)?;
        }
        _ => return Err(PlaceBlock::Occupied),
    }
    inventory
        .take(material, need_mg)
        .map_err(|_| PlaceBlock::NotEnough { have_mg, need_mg })?;
    for &(pos, v) in &writes {
        world.set(pos, v);
    }
    world.set(cell, laid_voxel(env.registry, material));
    let region = event_region(writes.iter().map(|&(p, _)| p).chain(std::iter::once(cell)))
        .unwrap_or_else(|| VoxelBox::single(cell));
    Ok((cell, SimEvent::VoxelsAdded { region }))
}
