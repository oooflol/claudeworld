//! The player's water port (M6 task C): what the body takes from and gives to the water of the
//! world, and the water the player floats in.
//!
//! Two kinds of water exist and each has its own exact exchange:
//!
//! - **Voxel water** (caves, ponds outside the hydro window, a poured bucket): a liquid voxel
//!   holds a fill of 1 to 255 steps of `W_PER_FILL` water units each. Drinking takes whole
//!   steps from the voxel the player looks at; giving puts steps into the voxel at the feet.
//!   The player edits the voxels, as the hands do.
//! - **Hydro water** (rivers and lakes in the hydro window, a height field on the GPU). The
//!   body posts exchanges on the player's lane of the `cw_sim::CouplingPort`; the hydro applies
//!   them exactly at the start of its next tick in the readback it already makes for the voxel
//!   water (a take is limited to what the cell holds), and the player books the *applied*
//!   amounts when the result arrives one tick later. No extra readback happens in a tick
//!   without a request. Where the water is deep enough to float the player comes from the soil
//!   moisture mirror the hydro already publishes (surface elevation per column, at most 10
//!   ticks old), not from a new readback ([`SurfaceWater`]).
//!
//! Units: the water of the body is counted in `W` (1/255 of a hydro unit, 1/6250 of a fill
//! step), which every water ledger of the world can be converted to exactly.

use crate::interaction::{Aim, pick};
use crate::needs::{Needs, NeedsParams};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::DVec3;
use cw_data::{MaterialRegistry, Phase};
use cw_physics::{Immersion, MaterialClass, MaterialClasses, VoxelWater, WaterPort};
use cw_sim::units::{FULL_FILL, W_PER_FILL, W_PER_HU, fill_of_aux};
use cw_sim::{CouplingPort, Exchange, ExchangeResult, SimEvent, SoilMoisture, VoxelBox};
use cw_voxel::{UnloadedPolicy, Voxel, VoxelWorld};
use std::collections::VecDeque;

/// Hydro cells are 0.4 m.
const HYDRO_CELL_M: f64 = cw_sim::units::CELL_SIZE_M;
/// Step of the ray marched against the surface of the hydro water, in m.
const SURFACE_MARCH_STEP_M: f64 = 0.05;
/// Most voxels scanned upwards from a point to the surface of the water over it, to see
/// whether the column is open (water over ground) or roofed (a cave under the water).
const OPEN_COLUMN_SCAN_VOXELS: i32 = 400;
/// Columns sampled across the box in each direction when asking the hydro surface for the
/// immersion (3 x 3, as the voxel water does).
const SURFACE_SAMPLES: i32 = 3;
/// Most requests of the lane in flight (one take and one give).
const MAX_FLIGHTS: usize = 2;
/// Voxels above the feet tried for putting urine into the voxel water.
const VOID_TRIES: i32 = 3;

/// The water that the player drinks from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrinkTarget {
    /// A liquid voxel.
    Voxel(VoxelPos),
    /// A hydro cell (absolute cell coordinates).
    Hydro((i32, i32)),
}

/// What the drinking is doing, for the HUD.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DrinkStatus {
    /// The use key is not held.
    #[default]
    Idle,
    /// Water is being taken.
    Drinking,
    /// The key is held and no water is within reach.
    NoWater,
    /// The key is held and the body cannot take more.
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlightKind {
    Take,
    Give,
}

/// An exchange posted to the hydro whose result has not arrived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Flight {
    kind: FlightKind,
    /// Hydro units asked for (positive).
    hu: u64,
}

/// What the water port of the player did in a tick.
#[derive(Default)]
pub struct WaterOutput {
    /// Events for the simulations (the voxels the player changed).
    pub events: Vec<SimEvent>,
}

/// The state of the player's water port: the carry of the drinking rate, the requests in flight
/// to the hydro and the HUD status.
#[derive(Clone, Debug, Default)]
pub struct WaterLane {
    carry_w: f64,
    flights: VecDeque<Flight>,
    status: DrinkStatus,
}

impl WaterLane {
    /// A lane with nothing in flight.
    pub fn new() -> Self {
        Self::default()
    }

    /// What the drinking is doing.
    pub fn status(&self) -> DrinkStatus {
        self.status
    }

    /// Water on its way to or from the hydro that is owed to the body or the world, in `W`:
    /// asked for and not yet delivered (takes) and handed over and not yet confirmed (gives,
    /// which the body counts as the world's from the request on).
    pub fn in_flight_w(&self) -> (u64, u64) {
        let sum = |k: FlightKind| {
            self.flights
                .iter()
                .filter(|f| f.kind == k)
                .map(|f| f.hu * W_PER_HU)
                .sum()
        };
        (sum(FlightKind::Take), sum(FlightKind::Give))
    }

    /// Books the results of the lane (the hydro applied or refused the requests in order).
    pub fn settle(&mut self, p: &NeedsParams, needs: &mut Needs, results: &[ExchangeResult]) {
        for r in results {
            let Some(f) = self.flights.pop_front() else {
                continue;
            };
            match f.kind {
                FlightKind::Take => {
                    let got = (-r.applied_hu).clamp(0, f.hu as i64) as u64 * W_PER_HU;
                    // Water the reserve has no room for goes to the bladder: it stays the
                    // body's and leaves again as urine, never vanishes.
                    let over = needs.credit_water(p, got);
                    needs.bladder_w += over;
                }
                FlightKind::Give => {
                    let applied = r.applied_hu.clamp(0, f.hu as i64) as u64;
                    needs.settle_void(f.hu * W_PER_HU, applied * W_PER_HU);
                }
            }
        }
    }

    /// Drinks from `target` for one tick, `drink_w` being the water the rate allows in the tick.
    /// Voxel water is edited in the world; hydro water is requested on the lane.
    #[allow(clippy::too_many_arguments)]
    pub fn drink(
        &mut self,
        p: &NeedsParams,
        needs: &mut Needs,
        world: &mut VoxelWorld,
        port: Option<&CouplingPort>,
        target: Option<DrinkTarget>,
        dt_s: f64,
        out: &mut WaterOutput,
    ) {
        let Some(target) = target else {
            self.status = DrinkStatus::NoWater;
            self.carry_w = 0.0;
            return;
        };
        let (taking_w, _) = self.in_flight_w();
        let room_w = needs.water_room_w(p).saturating_sub(taking_w);
        if room_w < W_PER_HU {
            self.status = DrinkStatus::Full;
            self.carry_w = 0.0;
            return;
        }
        self.status = DrinkStatus::Drinking;
        self.carry_w += f64::from(p.data.water.drink_rate_kg_s) * dt_s * p.w_per_kg;
        match target {
            DrinkTarget::Voxel(pos) => {
                let v = world.get(pos);
                let fill = u64::from(fill_of_aux(v.aux()));
                let steps = ((self.carry_w / W_PER_FILL as f64).floor() as u64)
                    .min(fill)
                    .min(room_w / W_PER_FILL);
                if steps == 0 {
                    return;
                }
                let left = fill - steps;
                let new = if left == 0 {
                    Voxel::AIR
                } else {
                    v.with_aux(left as u8)
                };
                if !world.set(pos, new) {
                    return;
                }
                self.carry_w -= (steps * W_PER_FILL) as f64;
                let over = needs.credit_water(p, steps * W_PER_FILL);
                debug_assert_eq!(over, 0);
                needs.bladder_w += over;
                out.events.push(SimEvent::VoxelsRemoved {
                    region: margin(pos),
                });
            }
            DrinkTarget::Hydro(cell) => {
                let Some(port) = port else {
                    return;
                };
                if self.flights.len() >= MAX_FLIGHTS {
                    return;
                }
                let hu = ((self.carry_w / W_PER_HU as f64).floor() as u64).min(room_w / W_PER_HU);
                if hu == 0 {
                    return;
                }
                self.carry_w -= (hu * W_PER_HU) as f64;
                port.submit_body([Exchange {
                    cell,
                    delta_hu: -(hu as i64),
                }]);
                self.flights.push_back(Flight {
                    kind: FlightKind::Take,
                    hu,
                });
            }
        }
    }

    /// Forgets the carry of the drinking rate and the status (the use key was let go).
    pub fn reset_drinking(&mut self) {
        self.carry_w = 0.0;
        self.status = DrinkStatus::Idle;
    }

    /// Gives `w` water units of a dead body to the world at `feet_m`: to the hydro when its
    /// window holds the place (whole hydro units, as a request on the lane that settles into
    /// the next body's bladder if refused), else as liquid voxels placed around the feet with
    /// the placement rule of the re-voxelisation. Returns what could not be given (below a unit,
    /// or no room), which the caller counts as discarded.
    #[allow(clippy::too_many_arguments)]
    pub fn release(
        &mut self,
        p: &NeedsParams,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        port: Option<&CouplingPort>,
        feet_m: DVec3,
        w: u64,
        events: &mut Vec<SimEvent>,
    ) -> u64 {
        let cell = (
            (feet_m.x / HYDRO_CELL_M).floor() as i32,
            (feet_m.z / HYDRO_CELL_M).floor() as i32,
        );
        if let Some(port) = port.filter(|port| port.window().is_some_and(|win| win.contains(cell)))
        {
            let hu = w / W_PER_HU;
            if hu > 0 {
                port.submit_body([Exchange {
                    cell,
                    delta_hu: hu as i64,
                }]);
                self.flights.push_back(Flight {
                    kind: FlightKind::Give,
                    hu,
                });
            }
            return w - hu * W_PER_HU;
        }
        let steps = w / W_PER_FILL;
        let mut voxels = Vec::new();
        let mut left = steps;
        while left > 0 {
            let fill = left.min(u64::from(FULL_FILL));
            let aux = if fill == u64::from(FULL_FILL) {
                0
            } else {
                fill as u8
            };
            voxels.push(Voxel::from_material(p.water_material).with_aux(aux));
            left -= fill;
        }
        let centers = vec![DVec3::ZERO; voxels.len()];
        let bounds = world.bounds();
        let placement = cw_physics::place_voxels(
            &voxels,
            &centers,
            feet_m + DVec3::new(0.0, 0.05, 0.0),
            cw_core::glam::DQuat::IDENTITY,
            &mut |pos: VoxelPos| {
                bounds.contains(pos)
                    && (!world.edits_need_loaded() || world.is_loaded(pos.chunk()))
                    && registry
                        .get(world.get(pos).material())
                        .is_some_and(|m| m.phase == Phase::Gas)
            },
        );
        let mut placed_w = 0;
        if let Some(placement) = placement {
            for (pos, voxel) in placement.cells {
                if world.set(pos, voxel) {
                    placed_w += u64::from(fill_of_aux(voxel.aux())) * W_PER_FILL;
                    events.push(SimEvent::VoxelsAdded {
                        region: margin(pos),
                    });
                }
            }
        }
        w - placed_w
    }

    /// Gives the urine of a full bladder to the world at the feet: to the hydro when its window
    /// holds the place, else into the voxel water. Nothing is given while a give is in flight.
    #[allow(clippy::too_many_arguments)]
    pub fn void(
        &mut self,
        p: &NeedsParams,
        needs: &mut Needs,
        world: &mut VoxelWorld,
        port: Option<&CouplingPort>,
        feet_m: DVec3,
        out: &mut WaterOutput,
    ) {
        if needs.bladder_w < p.bladder_void_w
            || self.flights.iter().any(|f| f.kind == FlightKind::Give)
        {
            return;
        }
        let cell = (
            (feet_m.x / HYDRO_CELL_M).floor() as i32,
            (feet_m.z / HYDRO_CELL_M).floor() as i32,
        );
        let hydro = port.filter(|port| port.window().is_some_and(|w| w.contains(cell)));
        if let Some(port) = hydro {
            if self.flights.len() >= MAX_FLIGHTS {
                return;
            }
            let w = needs.take_bladder(W_PER_HU);
            if w == 0 {
                return;
            }
            let hu = w / W_PER_HU;
            port.submit_body([Exchange {
                cell,
                delta_hu: hu as i64,
            }]);
            self.flights.push_back(Flight {
                kind: FlightKind::Give,
                hu,
            });
            return;
        }
        // The voxel water: whole fill steps into the cell at the feet (or one of the three
        // above it) that is air or not yet full of water.
        let steps_all = needs.bladder_w / W_PER_FILL;
        if steps_all == 0 {
            return;
        }
        let base = VoxelPos::new(
            (feet_m.x / f64::from(VOXEL_SIZE_M)).floor() as i32,
            ((feet_m.y + 0.05) / f64::from(VOXEL_SIZE_M)).floor() as i32,
            (feet_m.z / f64::from(VOXEL_SIZE_M)).floor() as i32,
        );
        let water = p.water_material;
        for dy in 0..VOID_TRIES {
            let pos = VoxelPos::new(base.0.x, base.0.y + dy, base.0.z);
            if !world.bounds().contains(pos)
                || (world.edits_need_loaded() && !world.is_loaded(pos.chunk()))
            {
                continue;
            }
            let v = world.get(pos);
            let (room, new) = if v.is_air() {
                (u64::from(FULL_FILL), Voxel::from_material(water))
            } else if v.material() == water {
                (
                    u64::from(FULL_FILL) - u64::from(fill_of_aux(v.aux())),
                    v.with_aux(0),
                )
            } else {
                continue;
            };
            let steps = steps_all.min(room);
            if steps == 0 {
                continue;
            }
            let fill = if v.is_air() {
                steps
            } else {
                u64::from(fill_of_aux(v.aux())) + steps
            };
            let new = new.with_aux(if fill >= u64::from(FULL_FILL) {
                0
            } else {
                fill as u8
            });
            if world.set(pos, new) {
                needs.bladder_w -= steps * W_PER_FILL;
                needs.totals.voided_w += steps * W_PER_FILL;
                out.events.push(SimEvent::VoxelsAdded {
                    region: margin(pos),
                });
                return;
            }
        }
    }
}

fn margin(pos: VoxelPos) -> VoxelBox {
    let m = cw_core::glam::IVec3::splat(crate::interaction::EVENT_MARGIN_VOXELS);
    VoxelBox::new(
        VoxelPos(pos.0 - m),
        VoxelPos(pos.0 + m + cw_core::glam::IVec3::ONE),
    )
}

/// Whether the voxel column over `(vx, vz)` from the voxel layer `from_y` up to `to_y` holds no
/// solid (so water standing at `to_y` really covers `from_y`).
fn column_open(
    world: &VoxelWorld,
    classes: &MaterialClasses,
    vx: i32,
    vz: i32,
    from_y: i32,
    to_y: i32,
) -> bool {
    let to_y = to_y.min(from_y + OPEN_COLUMN_SCAN_VOXELS);
    (from_y..=to_y).all(|y| {
        !matches!(
            classes.class(world.get(VoxelPos::new(vx, y, vz)).material()),
            MaterialClass::Solid
        )
    })
}

/// The water the player drinks from, along the aim within `reach_m`: the first liquid voxel
/// that is the drinking water, or the surface of the hydro water, whichever comes first before a
/// solid blocks the way.
#[allow(clippy::too_many_arguments)]
pub fn find_drink_target(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    classes: &MaterialClasses,
    water_material: cw_core::ids::MaterialId,
    moisture: Option<&dyn SoilMoisture>,
    aim: &Aim,
    reach_m: f32,
    unloaded: UnloadedPolicy,
) -> Option<DrinkTarget> {
    let hit = pick(world, registry, aim, reach_m, unloaded);
    let hit_m = hit.map_or(f64::from(reach_m), |h| f64::from(h.distance_m));
    let voxel = hit.and_then(|h| {
        (registry.get(world.get(h.voxel).material()).map(|m| m.phase) == Some(Phase::Liquid)
            && world.get(h.voxel).material() == water_material)
            .then_some(DrinkTarget::Voxel(h.voxel))
    });
    let (Some(moisture), true) = (moisture, hit_m > 0.0) else {
        return voxel;
    };
    let vs = f64::from(VOXEL_SIZE_M);
    let dir = aim.forward.as_dvec3();
    let mut d = 0.0;
    while d <= hit_m {
        let p = aim.eye_m + dir * d;
        let (vx, vz) = ((p.x / vs).floor() as i32, (p.z / vs).floor() as i32);
        if let Some(surface) = moisture.water_surface_at_voxel(vx, vz) {
            let surface_m = f64::from(surface) * vs;
            let y = (p.y / vs).floor() as i32;
            if p.y <= surface_m
                && column_open(world, classes, vx, vz, y, (surface_m / vs).floor() as i32)
            {
                // A voxel of liquid in front of the surface wins.
                if voxel.is_some() && f64::from(hit.map_or(0.0, |h| h.distance_m)) <= d {
                    return voxel;
                }
                return Some(DrinkTarget::Hydro((
                    (p.x / HYDRO_CELL_M).floor() as i32,
                    (p.z / HYDRO_CELL_M).floor() as i32,
                )));
            }
        }
        d += SURFACE_MARCH_STEP_M;
    }
    voxel
}

/// The water that floats the player: the voxel water, and the hydro water where the soil
/// moisture mirror knows a surface over the columns of the box. The larger immersion of the two
/// wins (the hydro window holds the sky-exposed water, the voxels the water in caves).
pub struct SurfaceWater<'a> {
    voxel: VoxelWater<'a>,
    world: &'a VoxelWorld,
    classes: &'a MaterialClasses,
    surface: Option<&'a dyn SoilMoisture>,
    water_density_kg_m3: f32,
}

impl<'a> SurfaceWater<'a> {
    /// Water port over the voxels and, when there is one, the surface field of the hydro.
    pub fn new(
        world: &'a VoxelWorld,
        classes: &'a MaterialClasses,
        surface: Option<&'a dyn SoilMoisture>,
        water_density_kg_m3: f32,
    ) -> Self {
        Self {
            voxel: VoxelWater::new(world, classes),
            world,
            classes,
            surface,
            water_density_kg_m3,
        }
    }

    /// The fraction of the box under the hydro water.
    fn hydro_fraction(&self, surface: &dyn SoilMoisture, min_m: DVec3, max_m: DVec3) -> f64 {
        let vs = f64::from(VOXEL_SIZE_M);
        let height = max_m.y - min_m.y;
        if height <= 0.0 {
            return 0.0;
        }
        let n = SURFACE_SAMPLES;
        let mut sum = 0.0;
        for iz in 0..n {
            for ix in 0..n {
                let x = min_m.x + (max_m.x - min_m.x) * (f64::from(ix) + 0.5) / f64::from(n);
                let z = min_m.z + (max_m.z - min_m.z) * (f64::from(iz) + 0.5) / f64::from(n);
                let (vx, vz) = ((x / vs).floor() as i32, (z / vs).floor() as i32);
                let Some(s) = surface.water_surface_at_voxel(vx, vz) else {
                    continue;
                };
                let surface_m = f64::from(s) * vs;
                let wet = (surface_m - min_m.y).clamp(0.0, height);
                if wet <= 0.0 {
                    continue;
                }
                // Water over ground only: nothing solid between the wet part of the box and
                // the surface (a cave under a lake is not under water).
                let top = min_m.y + wet;
                let from = ((top - 1.0e-9) / vs).floor() as i32;
                let to = (surface_m / vs).floor() as i32;
                if column_open(self.world, self.classes, vx, vz, from, to) {
                    sum += wet / height;
                }
            }
        }
        sum / f64::from(n * n)
    }
}

impl WaterPort for SurfaceWater<'_> {
    fn immersion(&self, min_m: DVec3, max_m: DVec3) -> Immersion {
        let v = self.voxel.immersion(min_m, max_m);
        let Some(surface) = self.surface else {
            return v;
        };
        let h = self.hydro_fraction(surface, min_m, max_m) as f32;
        if h > v.fraction {
            Immersion {
                fraction: h,
                density_kg_m3: self.water_density_kg_m3,
            }
        } else {
            v
        }
    }
}

/// Whether any voxel the body's box touches (grown by `margin_m`) is burning.
pub fn touches_burning(world: &VoxelWorld, min_m: DVec3, max_m: DVec3, margin_m: f64) -> bool {
    let vs = f64::from(VOXEL_SIZE_M);
    let lo = ((min_m - DVec3::splat(margin_m)) / vs).floor().as_ivec3();
    let hi = ((max_m + DVec3::splat(margin_m)) / vs).floor().as_ivec3();
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let v = world.get(VoxelPos::new(x, y, z));
                if !v.is_air() && v.state() & cw_voxel::BURNING_STATE_BIT != 0 {
                    return true;
                }
            }
        }
    }
    false
}
