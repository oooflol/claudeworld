//! `--set industry_world_demo=1` (R10 Stage 1): a small works on the ground ahead of the camera.
//! A bloomery smelts, a boiler drives a turbine, and the turbine lights a micro-lamp through a
//! switch. All of it is built, charged and wired as a player in fly mode would do it; only the
//! warm-up is skipped.

use crate::camera::FlyCamera;
use crate::machine_build::{Spot, find_spot};
use crate::machine_ops::{self, Hands};
use crate::micro_world::{MicroWorldTool, build_part, facing_yaw, support_top_m};
use crate::sim_industry::{IndustryTool, corner_m};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::DVec3;
use cw_data::MachineRole;
use cw_render_smooth::wind::BendActor;
use cw_sim_chem::MachineId;
use cw_sim_industry::{
    BenchSupply, Blueprint, DEFAULT_DEVICE_SCALE_M, DEFAULT_SOURCE_RESISTANCE_OHM, DevicePose, Pin,
    PinRef,
};
use cw_voxel::VoxelWorld;

/// `--set` key of the demo.
pub const DEMO_KEY: &str = "industry_world_demo";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 1] = [DEMO_KEY];
/// The machines: role, to the right of the view and beyond [`AHEAD_M`], m.
const MACHINES: [(MachineRole, f64, f64); 3] = [
    (MachineRole::Furnace, -1.9, 0.2),
    (MachineRole::Boiler, 0.0, 0.8),
    (MachineRole::Turbine, 1.75, 0.3),
];
/// The circuit the turbine feeds, likewise.
const DEVICES: [(Blueprint, f64, f64); 2] = [
    (Blueprint::KnifeSwitch, 0.8, -1.1),
    (Blueprint::MicroLamp, 1.4, -1.15),
];
const AHEAD_M: f64 = 4.2;
/// Ground too steep or taken: the works move on by this much, this often.
const SHIFT_M: f64 = 0.4;
const SHIFTS: usize = 12;
/// Temperatures the machines start at (warming the walls from cold takes minutes), K.
const START_K: [f64; 3] = [1280.0, 440.0, 420.0];
/// Supply of the lamp behind the switch, V.
const SUPPLY_V: f64 = 12.5;
/// The lamp counts as lit from here, lm.
const LIT_LM: f64 = 100.0;
/// Seconds the lit works run before the picture (the plumes and the exposure settle).
const SETTLE_S: f64 = 4.0;
/// Plants part this far around the lamp and the switch, m.
const CLEARING_M: f32 = 0.35;

/// Progress of the demo.
enum Stage {
    Place,
    Charge([MachineId; 3]),
    Run { lit_s: f64 },
}

/// The scripted works.
pub struct IndustryDemo {
    stage: Stage,
    clearings: Vec<BendActor>,
}

impl IndustryDemo {
    /// The demo if the `--set` overrides ask for it.
    pub fn from_overrides(overrides: &[(String, f32)]) -> Option<Self> {
        crate::sim_hydro::override_value(overrides, DEMO_KEY)
            .is_some_and(|v| v >= 0.5)
            .then_some(Self {
                stage: Stage::Place,
                clearings: Vec::new(),
            })
    }

    /// The lamp burns on the turbine and the picture can be taken.
    pub fn shot_ready(&self) -> bool {
        matches!(self.stage, Stage::Run { lit_s } if lit_s >= SETTLE_S)
    }

    /// The plants around the devices part.
    pub fn bend_actors(&self) -> &[BendActor] {
        &self.clearings
    }

    /// One frame with the settled world.
    pub fn frame(
        &mut self,
        world: &VoxelWorld,
        camera: &FlyCamera,
        industry: &IndustryTool,
        micro: &mut MicroWorldTool,
        hands: &mut Hands<'_>,
        dt_s: f64,
    ) {
        hands.free = true;
        match &mut self.stage {
            Stage::Place => {
                let Some((spots, ahead_m)) = find_spots(world, camera, industry, hands) else {
                    return;
                };
                let ids = spots.map(|(name, spot)| {
                    machine_ops::build(industry, &name, spot.min, hands)
                        .map_err(|e| tracing::error!("industry demo: {name}: {e}"))
                });
                if let [Ok(a), Ok(b), Ok(c)] = ids {
                    self.stage = Stage::Charge([a, b, c]);
                    self.wire(world, camera, micro, hands, ahead_m);
                }
            }
            Stage::Charge(ids) => {
                let snap = industry.handle.snapshot();
                if ids.iter().any(|id| snap.machine(*id).is_none()) {
                    return;
                }
                for (id, to_k) in ids.iter().zip(START_K) {
                    tracing::info!(
                        id = id.0,
                        "{}",
                        machine_ops::use_machine(industry, *id, hands)
                    );
                    preheat(industry, *id, to_k);
                }
                self.stage = Stage::Run { lit_s: 0.0 };
            }
            Stage::Run { lit_s } => {
                let lit = |d: &cw_sim_industry::PlacedMicroDevice| d.reading().light_lm > LIT_LM;
                if micro.world().devices().iter().any(lit) {
                    *lit_s += dt_s;
                }
            }
        }
    }

    /// Stands the switch and the lamp up and wires them in series.
    fn wire(
        &mut self,
        world: &VoxelWorld,
        camera: &FlyCamera,
        micro: &mut MicroWorldTool,
        hands: &Hands<'_>,
        ahead_m: f64,
    ) {
        let mut ids = Vec::new();
        for (blueprint, right_m, beyond_m) in DEVICES {
            let at = place_m(camera, right_m, ahead_m + beyond_m);
            let Some(y) = support_top_m(world, hands.registry, at.x, at.z, top_row(camera)) else {
                continue;
            };
            let pos_m = at.with_y(y);
            let part = match build_part(blueprint, hands.registry) {
                Ok(part) => part,
                Err(e) => {
                    tracing::error!("industry demo: {e:#}");
                    continue;
                }
            };
            let pose = DevicePose {
                pos_m,
                yaw_rad: facing_yaw(camera.forward()) + std::f32::consts::PI,
                scale_m: DEFAULT_DEVICE_SCALE_M,
            };
            let supply = BenchSupply {
                emf_v: SUPPLY_V,
                source_resistance_ohm: DEFAULT_SOURCE_RESISTANCE_OHM,
            };
            ids.push(micro.place(part, pose, supply));
            self.clearings.push(BendActor {
                pos_m,
                radius_m: CLEARING_M,
            });
        }
        let pin = |device, pin| PinRef { device, pin };
        if let [switch, lamp] = ids[..]
            && let Err(e) = micro.connect(pin(switch, Pin::B), pin(lamp, Pin::A))
        {
            tracing::error!("industry demo: {e}");
        }
    }
}

/// The point `right_m` to the right of the view and `ahead_m` before the camera.
pub(crate) fn place_m(camera: &FlyCamera, right_m: f64, ahead_m: f64) -> DVec3 {
    let fwd = camera.forward();
    let ahead = fwd
        .with_y(0.0)
        .normalize_or(cw_core::glam::Vec3::Z)
        .as_dvec3();
    let right = DVec3::new(-ahead.z, 0.0, ahead.x);
    camera.position_m + ahead * ahead_m + right * right_m
}

pub(crate) fn top_row(camera: &FlyCamera) -> i32 {
    (camera.position_m.y / f64::from(VOXEL_SIZE_M)).floor() as i32 + 2
}

/// Free ground for all machines, and how far ahead it is.
fn find_spots(
    world: &VoxelWorld,
    camera: &FlyCamera,
    industry: &IndustryTool,
    hands: &Hands<'_>,
) -> Option<([(String, Spot); 3], f64)> {
    (0..SHIFTS)
        .map(|i| AHEAD_M + i as f64 * SHIFT_M)
        .find_map(|ahead_m| {
            let spot = |(role, right_m, beyond_m): (MachineRole, f64, f64)| {
                let def = industry.definitions().iter().find(|d| d.role == role)?;
                let at = place_m(camera, right_m, ahead_m + beyond_m);
                let spot = find_spot(world, hands.registry, def, at, top_row(camera))?;
                (spot.refused.is_none()).then(|| (def.name.clone(), spot))
            };
            let [Some(a), Some(b), Some(c)] = MACHINES.map(spot) else {
                return None;
            };
            tracing::info!(ahead_m, at = ?corner_m(VoxelPos(a.1.min.0)), "industry demo placed");
            Some(([a, b, c], ahead_m))
        })
}

/// Warms the walls and the charge of a machine to `to_k`.
pub(crate) fn preheat(industry: &IndustryTool, id: MachineId, to_k: f64) {
    let save = industry.handle.to_save();
    let Some(m) = save.machines.iter().find(|m| m.id == id.0) else {
        return;
    };
    let Some(def) = industry.definitions().get(&m.kind) else {
        return;
    };
    // The charge takes heat, too: about that of water per kg covers any.
    const CHARGE_J_KG_K: f64 = 4186.0;
    let liquid = def.role == MachineRole::Boiler;
    let charge_kg = m.solids_mg.values().sum::<u64>() as f64 * 1.0e-6;
    let extra = if liquid {
        charge_kg * CHARGE_J_KG_K
    } else {
        0.0
    };
    let joules = (to_k - m.temp_k) * (f64::from(def.thermal_mass_j_k) + extra);
    industry.handle.add_heat_j(id, joules.max(0.0));
}
