//! The inventory: material mass in integer milligrams, plus tool items (M6 task B).
//!
//! Everything the player carries is a mass of some material. Digging moves the mass of a voxel
//! (`MaterialRegistry::voxel_mass_mg`, an integer) from the world into the inventory and placing
//! moves it back, so `voxels x voxel mass + inventory` is conserved exactly per material. A tool
//! item keeps the masses of the materials it was made of; they count in the inventory's mass.
//! A crafting job in progress holds the masses it took (see [`CraftJob`]); they count too, in the
//! mass, in the ledger of a material and in what a death drops, so crafting never makes or loses
//! mass.

use crate::interaction::Efficiency;
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, ToolDef, ToolsData};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Milligrams in a kilogram.
pub const MG_PER_KG: f64 = 1.0e6;

/// Errors of inventory moves and of loading a saved inventory.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum InventoryError {
    /// A take asked for more than the inventory holds.
    #[error("the inventory holds {have_mg} mg of the material, {wanted_mg} mg were asked for")]
    NotEnough {
        /// Mass held in milligrams.
        have_mg: u64,
        /// Mass asked for in milligrams.
        wanted_mg: u64,
    },
    /// The total mass overflowed 64 bits (about 1.8e13 tonnes).
    #[error("the inventory mass overflows")]
    Overflow,
    /// A crafting job is running already.
    #[error("a crafting job is already running")]
    JobRunning,
    /// A saved inventory names a material the registry does not have.
    #[error("the saved inventory names the unknown material `{0}`")]
    UnknownMaterial(String),
    /// A saved tool names a tool the data does not have.
    #[error("the saved inventory names the unknown tool `{0}`")]
    UnknownTool(String),
}

/// What a part of a tool is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartRole {
    /// The working end: its material gives the tool its hardness.
    Head,
    /// The handle.
    Handle,
}

/// One part of a tool item: a mass of a material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolPart {
    /// Head or handle.
    pub role: PartRole,
    /// What it is made of.
    pub material: MaterialId,
    /// Its mass in milligrams.
    pub mass_mg: u64,
}

/// A tool the player holds: a definition from `tools.ron` (by name) or a shape the player
/// sculpted, and the masses it was made of. The hardness of a defined tool is that of the head's
/// material, a sculpted one brings its own figures.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolItem {
    /// Name of the tool definition (`ToolDef::name`), or the display name of a sculpted tool.
    pub tool: String,
    /// The parts, head first.
    pub parts: Vec<ToolPart>,
    /// The figures of a sculpted tool (`None`: the definition has them).
    pub sculpted: Option<SculptedStats>,
    /// Durability used up so far, in joules.
    pub worn_j: f32,
}

/// What a sculpted tool does, read from its shape by the caller (this crate does not know how).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SculptedStats {
    /// Hardness its edge brings to bear (Mohs).
    pub hardness_mohs: f32,
    /// Physical dig rate on soft material in kg/s (before the game time factor).
    pub dig_rate_kg_s: f32,
    /// Reach from the eye in metres.
    pub reach_m: f32,
    /// Footprint of a dig in voxels.
    pub footprint_voxels: (u8, u8, u8),
    /// Radius of the chop sphere in metres, if it chops.
    pub chop_radius_m: Option<f32>,
    /// How well it works on each kind of ground.
    pub efficiency: Efficiency,
    /// Work it can do before it breaks when fresh, in joules ([`ToolItem::worn_j`] is used up).
    pub durability_j: f32,
}

impl SculptedStats {
    /// Whether every figure can be dug with (a player file may hold anything).
    fn is_valid(&self) -> bool {
        let e = &self.efficiency;
        let positive = [
            self.hardness_mohs,
            self.dig_rate_kg_s,
            self.reach_m,
            e.wood,
            e.rock,
            e.soil,
        ];
        let (a, b, d) = self.footprint_voxels;
        positive.iter().all(|v| v.is_finite() && *v > 0.0)
            && [a, b, d]
                .iter()
                .all(|s| (1..=cw_data::MAX_FOOTPRINT_VOXELS).contains(s))
            && self.durability_j.is_finite()
            && self.durability_j >= 0.0
            && self.chop_radius_m.is_none_or(|r| {
                (cw_data::MIN_CHOP_RADIUS_M..=cw_data::MAX_CHOP_RADIUS_M).contains(&r)
            })
    }
}

fn kg_to_mg(kg: f32) -> u64 {
    (f64::from(kg) * MG_PER_KG).round() as u64
}

impl ToolItem {
    /// A tool of definition `def` with the given head and handle materials and the masses of the
    /// definition. (Crafting, which takes the masses from the inventory, comes in task D; this
    /// builds the item itself.)
    pub fn new(def: &ToolDef, head: MaterialId, handle: MaterialId) -> Self {
        Self {
            tool: def.name.clone(),
            sculpted: None,
            worn_j: 0.0,
            parts: vec![
                ToolPart {
                    role: PartRole::Head,
                    material: head,
                    mass_mg: kg_to_mg(def.head_mass_kg),
                },
                ToolPart {
                    role: PartRole::Handle,
                    material: handle,
                    mass_mg: kg_to_mg(def.handle_mass_kg),
                },
            ],
        }
    }

    /// A tool of definition `def` made of the hardest material that fits its head role (the
    /// lowest id among equals) and the first that fits its handle role, or `None` if either
    /// role matches nothing. A debug grant of the app uses it; crafting (task D) chooses from
    /// the inventory instead.
    pub fn with_hardest_head(def: &ToolDef, registry: &MaterialRegistry) -> Option<Self> {
        let hardness = |m: &cw_data::Material| m.hardness_mohs.unwrap_or(0.0);
        let head = registry
            .iter()
            .filter(|(_, m)| def.head.matches(m))
            .fold(None::<(MaterialId, f32)>, |best, (id, m)| match best {
                Some((_, h)) if h >= hardness(m) => best,
                _ => Some((id, hardness(m))),
            })?
            .0;
        let handle = registry.iter().find(|(_, m)| def.handle.matches(m))?.0;
        Some(Self::new(def, head, handle))
    }

    /// Work the fresh tool can do before it breaks, in joules: of its shape, or of its definition;
    /// `None` if it does not wear.
    pub fn durability_j(&self, tools: &ToolsData) -> Option<f32> {
        match &self.sculpted {
            Some(s) => Some(s.durability_j),
            None => tools.tool(&self.tool)?.durability_j,
        }
    }

    /// What is left of the durability, 1 fresh to 0 broken; `None` if the tool does not wear.
    pub fn wear_fraction(&self, tools: &ToolsData) -> Option<f32> {
        let full = self.durability_j(tools)?;
        Some(if full > 0.0 {
            (1.0 - self.worn_j / full).clamp(0.0, 1.0)
        } else {
            0.0
        })
    }

    /// The material of the head, which gives the hardness.
    pub fn head_material(&self) -> Option<MaterialId> {
        self.parts
            .iter()
            .find(|p| p.role == PartRole::Head)
            .map(|p| p.material)
    }

    /// Total mass of the parts in milligrams.
    pub fn mass_mg(&self) -> u64 {
        self.parts.iter().map(|p| p.mass_mg).sum()
    }
}

/// A placeable machine carried in the inventory: a definition from `machines.ron` (by name) and
/// the exact masses of the materials it was built from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineItem {
    /// Name of the machine definition (`MachineDef::name`).
    pub machine: String,
    /// Material masses that make up the machine's walls, in milligrams.
    pub parts: Vec<(MaterialId, u64)>,
}

impl MachineItem {
    /// Total mass of the machine's parts in milligrams.
    pub fn mass_mg(&self) -> u64 {
        self.parts.iter().map(|&(_, mg)| mg).sum()
    }
}

/// A log (or any body small enough to lift, ADR 0009) carried whole: the exact masses of the
/// voxels of the body that was picked up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogItem {
    /// Material masses of the body's voxels in milligrams, ascending by material id.
    pub parts: Vec<(MaterialId, u64)>,
    /// Voxels the body held.
    pub voxels: u32,
}

impl LogItem {
    /// Total mass in milligrams.
    pub fn mass_mg(&self) -> u64 {
        self.parts.iter().map(|&(_, mg)| mg).sum()
    }
}

/// An input a crafting job holds: a mass of a material taken from the inventory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldInput {
    /// The part of the tool it becomes (tool recipes), or none.
    pub part: Option<PartRole>,
    /// What it is.
    pub material: MaterialId,
    /// Its mass in milligrams.
    pub mass_mg: u64,
}

/// What a crafting job makes when it is done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobOutput {
    /// A tool of that definition, made of the held inputs as its parts.
    Tool(String),
    /// A material: the mass of all the held inputs.
    Material(MaterialId),
    /// A placeable machine of that definition, keeping the held inputs as its parts.
    Machine(String),
}

/// A crafting job in progress. The inputs were taken out of the inventory's loose materials
/// when it started and are held here, so the inventory's ledger still holds them. Time is in
/// whole microseconds, so progress is exact and reproducible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CraftJob {
    /// Name of the recipe.
    pub recipe: String,
    /// What it will make.
    pub output: JobOutput,
    /// What it holds.
    pub held: Vec<HeldInput>,
    /// Game time the whole job takes, in microseconds.
    pub total_us: u64,
    /// Game time done, in microseconds.
    pub elapsed_us: u64,
}

impl CraftJob {
    /// Fraction done, 0 to 1.
    pub fn progress(&self) -> f32 {
        (self.elapsed_us as f64 / self.total_us.max(1) as f64).min(1.0) as f32
    }

    /// Mass held in milligrams.
    pub fn mass_mg(&self) -> u64 {
        self.held.iter().map(|h| h.mass_mg).sum()
    }
}

/// What a finished job made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Crafted {
    /// A tool was added to the inventory.
    Tool(String),
    /// A mass of a material was added.
    Material(MaterialId, u64),
    /// A placeable machine was added to the inventory.
    Machine(String),
}

/// The player's inventory.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Inventory {
    materials: BTreeMap<MaterialId, u64>,
    tools: Vec<ToolItem>,
    machines: Vec<MachineItem>,
    logs: Vec<LogItem>,
    job: Option<CraftJob>,
}

impl Inventory {
    /// An empty inventory.
    pub fn new() -> Self {
        Self::default()
    }

    /// Mass held of a material, in milligrams.
    pub fn material_mg(&self, id: MaterialId) -> u64 {
        self.materials.get(&id).copied().unwrap_or(0)
    }

    /// The materials held (loose, not in tools) in id order, each with its mass in milligrams.
    pub fn materials(&self) -> impl Iterator<Item = (MaterialId, u64)> + '_ {
        self.materials.iter().map(|(&id, &mg)| (id, mg))
    }

    /// The tools held.
    pub fn tools(&self) -> &[ToolItem] {
        &self.tools
    }

    /// The crafted, unplaced machines held.
    pub fn machines(&self) -> &[MachineItem] {
        &self.machines
    }

    /// The logs carried whole.
    pub fn logs(&self) -> &[LogItem] {
        &self.logs
    }

    /// Adds a log.
    pub fn add_log(&mut self, log: LogItem) {
        self.logs.push(log);
    }

    /// Removes and returns the log at `index`.
    pub fn take_log(&mut self, index: usize) -> Option<LogItem> {
        (index < self.logs.len()).then(|| self.logs.remove(index))
    }

    /// Adds a crafted machine item.
    pub fn add_machine(&mut self, item: MachineItem) {
        self.machines.push(item);
    }

    /// Removes and returns the machine item at `index` (when placing it into the world).
    pub fn take_machine(&mut self, index: usize) -> Option<MachineItem> {
        if index < self.machines.len() {
            Some(self.machines.remove(index))
        } else {
            None
        }
    }

    /// Adds `mass_mg` of a material.
    pub fn add(&mut self, id: MaterialId, mass_mg: u64) -> Result<(), InventoryError> {
        if mass_mg == 0 {
            return Ok(());
        }
        let held = self.materials.entry(id).or_insert(0);
        *held = held.checked_add(mass_mg).ok_or(InventoryError::Overflow)?;
        Ok(())
    }

    /// Takes `mass_mg` of a material; nothing changes when the inventory holds less.
    pub fn take(&mut self, id: MaterialId, mass_mg: u64) -> Result<(), InventoryError> {
        let have_mg = self.material_mg(id);
        let left = have_mg
            .checked_sub(mass_mg)
            .ok_or(InventoryError::NotEnough {
                have_mg,
                wanted_mg: mass_mg,
            })?;
        if left == 0 {
            self.materials.remove(&id);
        } else {
            self.materials.insert(id, left);
        }
        Ok(())
    }

    /// Takes and gives masses of loose materials in one move, all of it or nothing. On an error
    /// nothing changes and the material that is short (or overflows) is named. A material may
    /// stand in both lists.
    pub fn exchange(
        &mut self,
        take: &[(MaterialId, u64)],
        give: &[(MaterialId, u64)],
    ) -> Result<(), (MaterialId, InventoryError)> {
        let mut after = self.materials.clone();
        for &(id, mg) in give {
            let held = after.entry(id).or_insert(0);
            *held = held.checked_add(mg).ok_or((id, InventoryError::Overflow))?;
        }
        for &(id, mg) in take {
            let have_mg = after.get(&id).copied().unwrap_or(0);
            let left = have_mg.checked_sub(mg).ok_or((
                id,
                InventoryError::NotEnough {
                    have_mg,
                    wanted_mg: mg,
                },
            ))?;
            after.insert(id, left);
        }
        after.retain(|_, mg| *mg > 0);
        self.materials = after;
        Ok(())
    }

    /// The crafting job in progress.
    pub fn job(&self) -> Option<&CraftJob> {
        self.job.as_ref()
    }

    /// Starts a job: takes each input's mass out of the loose materials and holds it. Nothing
    /// happens (and an error says why) when a job is already running or an input is short; the
    /// inventory is unchanged then.
    pub fn start_job(&mut self, job: CraftJob) -> Result<(), InventoryError> {
        if self.job.is_some() {
            return Err(InventoryError::JobRunning);
        }
        let mut need: BTreeMap<MaterialId, u64> = BTreeMap::new();
        for h in &job.held {
            *need.entry(h.material).or_insert(0) += h.mass_mg;
        }
        for (&id, &mg) in &need {
            let have_mg = self.material_mg(id);
            if have_mg < mg {
                return Err(InventoryError::NotEnough {
                    have_mg,
                    wanted_mg: mg,
                });
            }
        }
        for (id, mg) in need {
            self.take(id, mg)?;
        }
        self.job = Some(job);
        Ok(())
    }

    /// Cancels the job: everything it held goes back among the loose materials. Returns the
    /// job.
    pub fn cancel_job(&mut self) -> Option<CraftJob> {
        let job = self.job.take()?;
        for h in &job.held {
            // The masses were in this inventory a moment ago, so they cannot overflow it.
            let _ = self.add(h.material, h.mass_mg);
        }
        Some(job)
    }

    /// Advances the job by `dt_us` microseconds of game time. When it is done its output is
    /// made: a tool keeps exactly the masses held as its parts (head first), a material is the
    /// sum of the held masses. Returns what was made.
    pub fn advance_job(&mut self, dt_us: u64) -> Option<Crafted> {
        let job = self.job.as_mut()?;
        job.elapsed_us = job.elapsed_us.saturating_add(dt_us);
        if job.elapsed_us < job.total_us {
            return None;
        }
        let job = self.job.take()?;
        match job.output {
            JobOutput::Tool(name) => {
                let mut parts: Vec<ToolPart> = job
                    .held
                    .iter()
                    .map(|h| ToolPart {
                        role: h.part.unwrap_or(PartRole::Handle),
                        material: h.material,
                        mass_mg: h.mass_mg,
                    })
                    .collect();
                // Head first (stable: the recipe's order among equals).
                parts.sort_by_key(|p| p.role != PartRole::Head);
                self.tools.push(ToolItem {
                    tool: name.clone(),
                    parts,
                    sculpted: None,
                    worn_j: 0.0,
                });
                Some(Crafted::Tool(name))
            }
            JobOutput::Material(material) => {
                let mg = job.mass_mg();
                let _ = self.add(material, mg);
                Some(Crafted::Material(material, mg))
            }
            JobOutput::Machine(name) => {
                let parts = job.held.iter().map(|h| (h.material, h.mass_mg)).collect();
                self.machines.push(MachineItem {
                    machine: name.clone(),
                    parts,
                });
                Some(Crafted::Machine(name))
            }
        }
    }

    /// Empties the inventory and returns everything it held as masses per material, tool parts,
    /// carried machines and the inputs of a crafting job included.
    pub fn drain_all(&mut self) -> BTreeMap<MaterialId, u64> {
        let mut all = std::mem::take(&mut self.materials);
        if let Some(job) = self.job.take() {
            for h in &job.held {
                *all.entry(h.material).or_insert(0) += h.mass_mg;
            }
        }
        for part in std::mem::take(&mut self.tools)
            .iter()
            .flat_map(|t| &t.parts)
        {
            *all.entry(part.material).or_insert(0) += part.mass_mg;
        }
        for (material, mass_mg) in std::mem::take(&mut self.machines)
            .into_iter()
            .flat_map(|m| m.parts)
            .chain(
                std::mem::take(&mut self.logs)
                    .into_iter()
                    .flat_map(|l| l.parts),
            )
        {
            *all.entry(material).or_insert(0) += mass_mg;
        }
        all.retain(|_, mg| *mg > 0);
        all
    }

    /// Adds a tool item.
    pub fn add_tool(&mut self, tool: ToolItem) {
        self.tools.push(tool);
    }

    /// Wears the tool at `index` by `work_j`. When its durability is used up it breaks: its parts
    /// go among the loose materials, to the milligram, and the broken tool is returned.
    pub fn wear_tool(&mut self, index: usize, work_j: f64, tools: &ToolsData) -> Option<ToolItem> {
        let tool = self.tools.get_mut(index)?;
        let full_j = tool.durability_j(tools)?;
        tool.worn_j += work_j as f32;
        if tool.worn_j < full_j {
            return None;
        }
        let parts: Vec<_> = (tool.parts.iter().map(|p| (p.material, p.mass_mg))).collect();
        // Only an overflow of the 64 bit mass refuses the parts; the tool then stays whole.
        self.exchange(&[], &parts).ok()?;
        Some(self.tools.remove(index))
    }

    /// Mass of all loose materials in milligrams.
    pub fn loose_mass_mg(&self) -> u64 {
        self.materials.values().sum()
    }

    /// Total mass in milligrams: loose materials, the parts of the tools, carried machines and
    /// logs, and the inputs of a crafting job.
    pub fn mass_mg(&self) -> u64 {
        self.loose_mass_mg()
            + self.tools.iter().map(ToolItem::mass_mg).sum::<u64>()
            + self.machines.iter().map(MachineItem::mass_mg).sum::<u64>()
            + self.logs.iter().map(LogItem::mass_mg).sum::<u64>()
            + self.job.as_ref().map_or(0, CraftJob::mass_mg)
    }

    /// Total mass in kilograms.
    pub fn mass_kg(&self) -> f64 {
        self.mass_mg() as f64 / MG_PER_KG
    }

    /// Mass of a material in milligrams counting the parts of tools, carried machines and the
    /// inputs of a crafting job (the ledger of a material: voxels x voxel mass + this is constant).
    pub fn total_material_mg(&self, id: MaterialId) -> u64 {
        self.material_mg(id)
            + self
                .job
                .iter()
                .flat_map(|j| j.held.iter())
                .filter(|h| h.material == id)
                .map(|h| h.mass_mg)
                .sum::<u64>()
            + self
                .tools
                .iter()
                .flat_map(|t| t.parts.iter())
                .filter(|p| p.material == id)
                .map(|p| p.mass_mg)
                .sum::<u64>()
            + self
                .machines
                .iter()
                .flat_map(|m| m.parts.iter())
                .chain(self.logs.iter().flat_map(|l| l.parts.iter()))
                .filter(|&&(mat, _)| mat == id)
                .map(|&(_, mg)| mg)
                .sum::<u64>()
    }

    /// The inventory as it is written to the player file (materials by name, so a save survives
    /// a change of the material ids).
    pub fn to_save(&self, registry: &MaterialRegistry) -> InventorySave {
        let name = |id: MaterialId| {
            registry
                .get(id)
                .map_or_else(|| format!("#{}", id.0), |m| m.name.clone())
        };
        InventorySave {
            materials: self.materials().map(|(id, mg)| (name(id), mg)).collect(),
            job: self.job.as_ref().map(|j| JobSave {
                recipe: j.recipe.clone(),
                output: match &j.output {
                    JobOutput::Tool(t) => (true, t.clone()),
                    JobOutput::Material(m) => (false, name(*m)),
                    JobOutput::Machine(m) => (false, m.clone()),
                },
                is_machine: matches!(j.output, JobOutput::Machine(_)),
                held: j
                    .held
                    .iter()
                    .map(|h| (h.part, name(h.material), h.mass_mg))
                    .collect(),
                total_us: j.total_us,
                elapsed_us: j.elapsed_us,
            }),
            tools: self
                .tools
                .iter()
                .map(|t| ToolSave {
                    tool: t.tool.clone(),
                    sculpted: t.sculpted,
                    worn_j: t.worn_j,
                    parts: t
                        .parts
                        .iter()
                        .map(|p| (p.role, name(p.material), p.mass_mg))
                        .collect(),
                })
                .collect(),
            machines: self
                .machines
                .iter()
                .map(|m| MachineSave {
                    machine: m.machine.clone(),
                    parts: m.parts.iter().map(|&(id, mg)| (name(id), mg)).collect(),
                })
                .collect(),
            logs: self
                .logs
                .iter()
                .map(|l| LogSave {
                    voxels: l.voxels,
                    parts: l.parts.iter().map(|&(id, mg)| (name(id), mg)).collect(),
                })
                .collect(),
        }
    }

    /// Restores an inventory from the player file. `known_tool` says whether a tool name is in
    /// the tool data. An unknown material or tool is an error: the caller decides what to do
    /// with the player (mass is never dropped silently).
    pub fn from_save(
        save: &InventorySave,
        registry: &MaterialRegistry,
        known_tool: impl Fn(&str) -> bool,
    ) -> Result<Self, InventoryError> {
        let id_of = |name: &str| {
            registry
                .id_of(name)
                .ok_or_else(|| InventoryError::UnknownMaterial(name.to_string()))
        };
        let mut inv = Self::new();
        for (name, mg) in &save.materials {
            inv.add(id_of(name)?, *mg)?;
        }
        for t in &save.tools {
            let usable = match &t.sculpted {
                Some(stats) => stats.is_valid(),
                None => known_tool(&t.tool),
            };
            if !usable || !t.worn_j.is_finite() || t.worn_j < 0.0 {
                return Err(InventoryError::UnknownTool(t.tool.clone()));
            }
            let parts = t
                .parts
                .iter()
                .map(|(role, name, mass_mg)| {
                    Ok(ToolPart {
                        role: *role,
                        material: id_of(name)?,
                        mass_mg: *mass_mg,
                    })
                })
                .collect::<Result<Vec<_>, InventoryError>>()?;
            inv.tools.push(ToolItem {
                tool: t.tool.clone(),
                parts,
                sculpted: t.sculpted,
                worn_j: t.worn_j,
            });
        }
        for m in &save.machines {
            let parts = m
                .parts
                .iter()
                .map(|(name, mass_mg)| Ok((id_of(name)?, *mass_mg)))
                .collect::<Result<Vec<_>, InventoryError>>()?;
            inv.machines.push(MachineItem {
                machine: m.machine.clone(),
                parts,
            });
        }
        for l in &save.logs {
            let parts = l
                .parts
                .iter()
                .map(|(name, mass_mg)| Ok((id_of(name)?, *mass_mg)))
                .collect::<Result<Vec<_>, InventoryError>>()?;
            inv.logs.push(LogItem {
                parts,
                voxels: l.voxels,
            });
        }
        if let Some(j) = &save.job {
            let output = if j.is_machine {
                JobOutput::Machine(j.output.1.clone())
            } else if j.output.0 {
                if !known_tool(&j.output.1) {
                    return Err(InventoryError::UnknownTool(j.output.1.clone()));
                }
                JobOutput::Tool(j.output.1.clone())
            } else {
                JobOutput::Material(id_of(&j.output.1)?)
            };
            let held = j
                .held
                .iter()
                .map(|(part, name, mass_mg)| {
                    Ok(HeldInput {
                        part: *part,
                        material: id_of(name)?,
                        mass_mg: *mass_mg,
                    })
                })
                .collect::<Result<Vec<_>, InventoryError>>()?;
            inv.job = Some(CraftJob {
                recipe: j.recipe.clone(),
                output,
                held,
                total_us: j.total_us,
                elapsed_us: j.elapsed_us,
            });
        }
        Ok(inv)
    }
}

/// A crafting job in the player file (version 4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobSave {
    /// Name of the recipe.
    pub recipe: String,
    /// `(true, tool name)` or `(false, material or machine name)`.
    pub output: (bool, String),
    /// Whether `output.1` names a machine instead of a tool or material.
    #[serde(default)]
    pub is_machine: bool,
    /// What the job holds: part, material name, mass in milligrams.
    pub held: Vec<(Option<PartRole>, String, u64)>,
    /// Game time of the whole job in microseconds.
    pub total_us: u64,
    /// Game time done in microseconds.
    pub elapsed_us: u64,
}

/// A tool item in the player file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolSave {
    /// Name of the tool definition.
    pub tool: String,
    /// Role, material name and mass in milligrams of each part.
    pub parts: Vec<(PartRole, String, u64)>,
    /// The figures of a sculpted tool (R9; absent for a defined one).
    #[serde(default)]
    pub sculpted: Option<SculptedStats>,
    /// Durability used up, in joules (R10; absent for a fresh tool).
    #[serde(default)]
    pub worn_j: f32,
}

/// A crafted, unplaced machine item in the player file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineSave {
    /// Name of the machine definition.
    pub machine: String,
    /// Material name and mass in milligrams of each part.
    pub parts: Vec<(String, u64)>,
}

/// A carried log in the player file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogSave {
    /// Voxels of the body it was.
    pub voxels: u32,
    /// Material name and mass in milligrams of each part.
    pub parts: Vec<(String, u64)>,
}

/// The inventory in the player file (version 2). Materials are named, not numbered.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InventorySave {
    /// Loose materials: name and mass in milligrams, in id order.
    #[serde(default)]
    pub materials: Vec<(String, u64)>,
    /// The tools.
    #[serde(default)]
    pub tools: Vec<ToolSave>,
    /// Crafted, unplaced machines.
    #[serde(default)]
    pub machines: Vec<MachineSave>,
    /// The crafting job in progress (version 4; older files have none).
    #[serde(default)]
    pub job: Option<JobSave>,
    /// Logs carried whole (Round-5 Stage 3; older files have none).
    #[serde(default)]
    pub logs: Vec<LogSave>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> MaterialRegistry {
        MaterialRegistry::load_bundled().expect("materials")
    }

    #[test]
    fn add_and_take_are_exact_and_refuse_to_overdraw() {
        let mut inv = Inventory::new();
        let id = MaterialId(3);
        inv.add(id, 1_000).expect("add");
        inv.add(id, 234).expect("add");
        assert_eq!(inv.material_mg(id), 1_234);
        assert_eq!(
            inv.take(id, 2_000),
            Err(InventoryError::NotEnough {
                have_mg: 1_234,
                wanted_mg: 2_000
            })
        );
        assert_eq!(inv.material_mg(id), 1_234, "a refused take changes nothing");
        inv.take(id, 1_234).expect("take all");
        assert_eq!(inv.materials().count(), 0, "an empty entry is removed");
        assert_eq!(inv.mass_mg(), 0);
    }

    #[test]
    fn tools_count_in_the_mass_and_the_material_ledger() {
        let reg = registry();
        let tools = cw_data::ToolsData::load_bundled(&reg).expect("tools");
        let def = &tools.tools[0];
        let head = tools.head_candidates(def, &reg)[0];
        let handle = reg
            .iter()
            .find(|(_, m)| def.handle.matches(m))
            .map(|(id, _)| id)
            .expect("a handle material");
        let item = ToolItem::new(def, head, handle);
        let mut inv = Inventory::new();
        inv.add_tool(item.clone());
        inv.add(head, 5_000).expect("add");
        assert_eq!(inv.mass_mg(), item.mass_mg() + 5_000);
        assert!(inv.total_material_mg(head) >= 5_000 + item.parts[0].mass_mg);
        assert_eq!(item.head_material(), Some(head));
    }

    #[test]
    fn the_save_round_trips_and_names_materials() {
        let reg = registry();
        let tools = cw_data::ToolsData::load_bundled(&reg).expect("tools");
        let def = &tools.tools[0];
        let head = tools.head_candidates(def, &reg)[0];
        let mut inv = Inventory::new();
        inv.add(head, 42).expect("add");
        inv.add_tool(ToolItem::new(def, head, head));
        let save = inv.to_save(&reg);
        assert!(
            save.materials[0]
                .0
                .chars()
                .all(|c| c.is_ascii_lowercase() || c == '_')
        );
        let back = Inventory::from_save(&save, &reg, |n| tools.tool(n).is_some()).expect("load");
        assert_eq!(back, inv);
        let mut bad = save.clone();
        bad.materials[0].0 = "no_such_material".to_string();
        assert_eq!(
            Inventory::from_save(&bad, &reg, |_| true),
            Err(InventoryError::UnknownMaterial("no_such_material".into()))
        );
        assert!(matches!(
            Inventory::from_save(&save, &reg, |_| false),
            Err(InventoryError::UnknownTool(_))
        ));
    }
}
