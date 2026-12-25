//! Felling, cutting and carrying (Round-5 Stage 3, ADR 0009).
//!
//! **Chop.** A tool with a `chop_radius_m` (an axe) takes, per stroke on a solid, the voxels of
//! the hit material within that radius of the hit voxel ([`chop_cells`], used by
//! [`crate::plan_dig`]): a notch and a back cut through a standing trunk are a few strokes, and
//! the structural subsystem detaches what is above. A stroke on a body (a felled trunk, a log)
//! cannot be planned voxel by voxel here, since the body lives in the structural subsystem; it
//! becomes a `SimEvent::DigBody` with a request id ([`Felling::chop_tick`]), and the voxels it
//! removed come back as a report the app passes to [`Felling::on_dug`], which credits their
//! exact voxel masses to the inventory. The time of a stroke is the dig time of the hit
//! material for the volume of the chop sphere.
//!
//! **Carry.** A body no heavier than `CarryData::max_carry_kg` can be picked up whole
//! ([`Felling::lift`] gives the `SimEvent::TakeBody`); the report of the voxels it held becomes a
//! [`LogItem`] with their exact masses ([`Felling::on_taken`]).
//!
//! Request ids are this player's own (1, 2, ...; 0 means "no report"); reports of requests that
//! are not outstanding are ignored, so nothing is credited twice.

use crate::interaction::{ActiveTool, DigBlock, dig_work_j, voxel_dig_time_s};
use crate::inventory::{Inventory, InventoryError, LogItem};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{IVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{CarryData, MaterialRegistry, ToolsData};
use cw_sim::SimEvent;
use cw_voxel::VoxelWorld;
use std::collections::BTreeSet;

/// The cells within `radius_m` (centre to centre) of `centre` that hold the same material as
/// `centre`, in (y, z, x) order; `centre` is always among them.
pub fn chop_cells(world: &VoxelWorld, centre: VoxelPos, radius_m: f32) -> Vec<VoxelPos> {
    let material = world.get(centre).material();
    let r = (radius_m / VOXEL_SIZE_M).max(0.0);
    let ri = r.floor() as i32;
    let r2 = r * r;
    let mut cells = Vec::new();
    for dy in -ri..=ri {
        for dz in -ri..=ri {
            for dx in -ri..=ri {
                let d = IVec3::new(dx, dy, dz);
                if d.as_vec3().length_squared() > r2 {
                    continue;
                }
                let p = VoxelPos(centre.0 + d);
                if d == IVec3::ZERO || world.get(p).material() == material {
                    cells.push(p);
                }
            }
        }
    }
    cells
}

/// A body under the crosshair, as the app's pick of the structural view gives it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyTarget {
    /// The body id.
    pub body: u32,
    /// The hit point in body-local metres.
    pub local_m: Vec3,
    /// The material of the voxel that was hit.
    pub material: MaterialId,
    /// The body's mass in kg.
    pub mass_kg: f32,
}

/// Why a body cannot be picked up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LiftBlock {
    /// Heavier than the data's `max_carry_kg`: cut it smaller first.
    TooHeavy {
        /// The body's mass.
        mass_kg: f32,
        /// The limit.
        max_kg: f32,
    },
}

/// Strokes into bodies and lifts in flight, for one player.
#[derive(Clone, Debug, Default)]
pub struct Felling {
    next_request: u32,
    digs: BTreeSet<u32>,
    takes: BTreeSet<u32>,
    target: Option<(u32, MaterialId)>,
    progress_s: f64,
}

impl Felling {
    /// No requests in flight.
    pub fn new() -> Self {
        Self::default()
    }

    fn request(&mut self) -> u32 {
        self.next_request = self.next_request.wrapping_add(1).max(1);
        self.next_request
    }

    /// Requests whose reports have not arrived yet.
    pub fn in_flight(&self) -> usize {
        self.digs.len() + self.takes.len()
    }

    /// Fraction of the current stroke done, 0 to 1 (0 when idle).
    pub fn progress(&self, registry: &MaterialRegistry, tool: &ActiveTool) -> f32 {
        let Some((_, material)) = self.target else {
            return 0.0;
        };
        stroke_time_s(registry, tool, material)
            .map_or(0.0, |t| (self.progress_s / t).min(1.0) as f32)
    }

    /// Durability one stroke of `tool` on `material` takes, in joules: like its time, that of the
    /// volume of the chop sphere.
    pub fn stroke_work_j(
        registry: &MaterialRegistry,
        tools: &ToolsData,
        tool: &ActiveTool,
        material: MaterialId,
    ) -> f64 {
        dig_work_j(registry, tools, material) * stroke_voxels(tool)
    }

    /// Forgets the stroke in progress.
    pub fn reset(&mut self) {
        self.target = None;
        self.progress_s = 0.0;
    }

    /// One tick of chopping a body: with the button held on `target`, builds progress for
    /// `dt_s`; when a stroke is done returns the `DigBody` (a sphere of the tool's chop radius,
    /// one voxel for a tool without one). Progress starts again when the body or the material
    /// under the crosshair changes. Errors when the tool cannot cut the material.
    pub fn chop_tick(
        &mut self,
        registry: &MaterialRegistry,
        tool: &ActiveTool,
        target: Option<&BodyTarget>,
        held: bool,
        dt_s: f64,
    ) -> Result<Option<SimEvent>, DigBlock> {
        let Some(t) = target.filter(|_| held) else {
            self.reset();
            return Ok(None);
        };
        let time_s = match stroke_time_s(registry, tool, t.material) {
            Ok(time_s) => time_s,
            Err(e) => {
                self.reset();
                return Err(e);
            }
        };
        if self.target != Some((t.body, t.material)) {
            self.target = Some((t.body, t.material));
            self.progress_s = 0.0;
        }
        self.progress_s += dt_s;
        if self.progress_s < time_s {
            return Ok(None);
        }
        self.progress_s = 0.0;
        let request = self.request();
        self.digs.insert(request);
        let mm = |m: f32| (m * 1000.0).round() as i32;
        Ok(Some(SimEvent::DigBody {
            body: t.body,
            x_mm: mm(t.local_m.x),
            y_mm: mm(t.local_m.y),
            z_mm: mm(t.local_m.z),
            radius_mm: (chop_radius_m(tool) * 1000.0).round() as u32,
            request,
        }))
    }

    /// The `TakeBody` that picks `target` up whole, or why not.
    pub fn lift(&mut self, carry: &CarryData, target: &BodyTarget) -> Result<SimEvent, LiftBlock> {
        if target.mass_kg.is_nan() || target.mass_kg > carry.max_carry_kg {
            return Err(LiftBlock::TooHeavy {
                mass_kg: target.mass_kg,
                max_kg: carry.max_carry_kg,
            });
        }
        let request = self.request();
        self.takes.insert(request);
        Ok(SimEvent::TakeBody {
            body: target.body,
            request,
            max_mass_g: (f64::from(carry.max_carry_kg) * 1000.0).floor() as u32,
        })
    }

    /// The report of a body dig: if `request` is one of this player's strokes, credits the
    /// exact voxel masses of `removed` (voxels per material) to the inventory and returns the
    /// mass credited in milligrams; other requests give `Ok(None)`.
    pub fn on_dug(
        &mut self,
        request: u32,
        removed: &[(MaterialId, u32)],
        inventory: &mut Inventory,
        registry: &MaterialRegistry,
    ) -> Result<Option<u64>, InventoryError> {
        if !self.digs.remove(&request) {
            return Ok(None);
        }
        let mut total = 0u64;
        for &(m, n) in removed {
            let mg = registry
                .voxel_mass_mg(m)
                .checked_mul(u64::from(n))
                .ok_or(InventoryError::Overflow)?;
            inventory.add(m, mg)?;
            total += mg;
        }
        Ok(Some(total))
    }

    /// The report of a lift: if `request` is one of this player's lifts and the body was
    /// taken (`voxels` per material), adds it as a [`LogItem`] with the exact voxel masses and
    /// returns a copy. A refused or foreign lift adds nothing.
    pub fn on_taken(
        &mut self,
        request: u32,
        voxels: Option<&[(MaterialId, u32)]>,
        inventory: &mut Inventory,
        registry: &MaterialRegistry,
    ) -> Option<LogItem> {
        if !self.takes.remove(&request) {
            return None;
        }
        let voxels = voxels?;
        let log = LogItem {
            parts: voxels
                .iter()
                .map(|&(m, n)| (m, registry.voxel_mass_mg(m).saturating_mul(u64::from(n))))
                .collect(),
            voxels: voxels.iter().map(|&(_, n)| n).sum(),
        };
        inventory.add_log(log.clone());
        Some(log)
    }
}

/// The chop radius of `tool`, or one voxel.
fn chop_radius_m(tool: &ActiveTool) -> f32 {
    tool.chop_radius_m.unwrap_or(VOXEL_SIZE_M)
}

/// Time of one stroke on `material`: the dig time of the voxels a chop sphere holds (at least
/// one).
fn stroke_time_s(
    registry: &MaterialRegistry,
    tool: &ActiveTool,
    material: MaterialId,
) -> Result<f64, DigBlock> {
    Ok(voxel_dig_time_s(registry, material, tool)? * stroke_voxels(tool))
}

/// Voxels the chop sphere of `tool` holds, at least one.
fn stroke_voxels(tool: &ActiveTool) -> f64 {
    let r = f64::from(chop_radius_m(tool) / VOXEL_SIZE_M);
    (4.0 / 3.0 * std::f64::consts::PI * r * r * r).max(1.0)
}
