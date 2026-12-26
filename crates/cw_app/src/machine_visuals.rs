//! The placed machines as the smooth renderer draws them (R10 Stage 1): a mesh per definition,
//! the pipes and wires between them, the glow of their fires, and their smoke and steam.

use crate::micro_world::FeedPoint;
use crate::sim_industry::{IndustryTool, corner_m, ember_temp_k, size_m};
use cw_core::glam::{DVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{MachineDef, MachineRole, MaterialRegistry};
use cw_render_smooth::machines::{
    EMBERS, MachineLook, fittings, machine_mesh, outlet_m, pipe_mesh, top_m,
};
use cw_render_smooth::plumes::Plume;
use cw_render_smooth::{MaterialGlow, MicroDeviceInstance, MicroDeviceMesh, WireMeshes, WireSpan};
use cw_sim_chem::{IndustrySnapshot, MachineId, MachineSnapshot};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Ids of the drawn machines, pipes and wires, apart from those of the micro-devices.
const MACHINE_IDS: u32 = 1 << 28;
const PIPE_IDS: u32 = 2 << 28;
const WIRE_IDS: u32 = 1 << 24;
/// Wires of machines are strung nearly taut, clear of the ground.
const SLACK: f64 = 1.004;
/// Emissivity of glowing coals.
const EMBERS_EMISSIVITY: f32 = 0.12;
/// Smoke at the chimney of a fire at its rating: extinction, 1/m.
const SMOKE_PER_M: f32 = 13.0;
/// A banked fire smokes this share of it.
const BANKED_SMOKE: f32 = 0.22;
/// Steam at the vent, 1/m, and the flow that gives a full plume, mol/s.
const STEAM_PER_M: f32 = 22.0;
const STEAM_FULL_MOL_S: f32 = 1.5;
/// Under this no steam is seen, mol/s.
const STEAM_FROM_MOL_S: f64 = 0.02;

/// Keeps the meshes from frame to frame.
#[derive(Default)]
pub struct MachineVisuals {
    machines: BTreeMap<String, (MachineLook, Arc<MicroDeviceMesh>)>,
    pipes: BTreeMap<(MachineId, MachineId), Arc<MicroDeviceMesh>>,
    wires: WireMeshes,
}

/// A machine with its definition and the centre of its base.
type Placed<'a> = (&'a MachineSnapshot, &'a MachineDef, DVec3);

fn placed<'a>(industry: &'a IndustryTool, m: &'a MachineSnapshot) -> Option<Placed<'a>> {
    let def = industry.definitions().get(&m.def_name)?;
    let foot = corner_m(m.pos_voxel) + (0.5 * size_m(def)).with_y(0.0).as_dvec3();
    (!m.ruptured).then_some((m, def, foot))
}

impl MachineVisuals {
    /// Appends the machines, their pipes, and the wires of `metal` between them and to the
    /// circuits they feed.
    pub fn append(
        &mut self,
        industry: &IndustryTool,
        feeds: &[FeedPoint],
        metal: Option<MaterialId>,
        registry: &MaterialRegistry,
        out: &mut Vec<MicroDeviceInstance>,
    ) {
        let snap = industry.handle.snapshot();
        let instance = |id: u32, pos_m: DVec3, mesh: &Arc<MicroDeviceMesh>| MicroDeviceInstance {
            id,
            pos_m,
            yaw_rad: 0.0,
            scale_m: 1.0,
            mesh: Arc::clone(mesh),
            glow: Vec::new(),
            lumens: 0.0,
            blown: false,
        };
        for (m, def, foot) in snap.machines.iter().filter_map(|m| placed(industry, m)) {
            let look = MachineLook {
                role: def.role,
                size_m: size_m(def),
                color_srgb: [def.color_srgb[0], def.color_srgb[1], def.color_srgb[2]],
            };
            let build = || (look, Arc::new(machine_mesh(&look)));
            let kept = self.machines.entry(def.name.clone()).or_insert_with(build);
            if kept.0 != look {
                *kept = build();
            }
            let mut drawn = instance(MACHINE_IDS | m.id.0 as u32, foot, &kept.1);
            drawn.glow.push(MaterialGlow {
                material: EMBERS,
                temp_k: ember_temp_k(m, def.max_power_in_w),
                emissivity: EMBERS_EMISSIVITY,
            });
            out.push(drawn);
        }
        let find = |id: MachineId| placed(industry, snap.machine(id)?);
        let end = |id: MachineId| find(id).map(|(_, def, foot)| (def.role, size_m(def), foot));
        self.pipes.retain(|pair, _| snap.pipes.contains(pair));
        for (i, pair) in snap.pipes.iter().enumerate() {
            let (Some(a), Some(b)) = (end(pair.0), end(pair.1)) else {
                continue;
            };
            let mesh = self.pipes.entry(*pair);
            let mesh = mesh.or_insert_with(|| Arc::new(pipe_mesh(a, b)));
            out.push(instance(PIPE_IDS | i as u32, a.2, mesh));
        }
        let spans = metal.map_or_else(Vec::new, |material| {
            wire_ends(industry, &snap, feeds)
                .into_iter()
                .enumerate()
                .map(|(i, (ends_m, ground_m))| WireSpan {
                    id: WIRE_IDS | i as u32,
                    ends_m,
                    ground_m,
                    length_m: (ends_m[0].distance(ends_m[1]) * SLACK) as f32,
                    material,
                    temp_k: 0.0,
                })
                .collect()
        });
        self.wires.append(&spans, registry, out);
    }
}

/// Ends and ground heights of the wires from machine to machine and from generators to circuits.
fn wire_ends(
    industry: &IndustryTool,
    snap: &IndustrySnapshot,
    feeds: &[FeedPoint],
) -> Vec<([DVec3; 2], [f64; 2])> {
    let find = |id: MachineId| placed(industry, snap.machine(id)?);
    // The terminals are on top.
    let terminal =
        |(_, def, foot): Placed<'_>| foot + (size_m(def) * Vec3::new(0.3, 1.02, 0.0)).as_dvec3();
    let between = snap.power_pairs.iter().filter_map(|(a, b)| {
        let (a, b) = (find(*a)?, find(*b)?);
        Some(([terminal(a), terminal(b)], [a.2.y, b.2.y]))
    });
    let to_circuits = feeds.iter().filter_map(|f| {
        let g = find(MachineId(f.generator))?;
        // The ground may rise between them: over the higher end it is clear.
        Some(([terminal(g), f.pin_m], [g.2.y.max(f.ground_m); 2]))
    });
    between.chain(to_circuits).collect()
}

/// The smoke of the fires and the steam of the vents.
pub fn plumes(industry: &IndustryTool) -> Vec<Plume> {
    let snap = industry.handle.snapshot();
    let mut out = Vec::new();
    for (m, def, foot) in snap.machines.iter().filter_map(|m| placed(industry, m)) {
        let size = size_m(def);
        let wide = fittings(size);
        let outlet = foot + outlet_m(def.role, size).as_dvec3();
        if m.lit {
            let draught = (m.burn_w as f32 / def.max_power_in_w.max(1.0)).clamp(0.0, 1.0);
            let share = BANKED_SMOKE + (1.0 - BANKED_SMOKE) * draught.sqrt();
            out.push(Plume {
                base_m: outlet,
                radius_m: 0.09 * wide,
                height_m: 2.2 + 2.6 * share,
                density_per_m: SMOKE_PER_M * share,
                albedo: 0.38,
            });
        }
        if m.vent_steam_mol_s > STEAM_FROM_MOL_S {
            let share = (m.vent_steam_mol_s as f32 / STEAM_FULL_MOL_S)
                .clamp(0.05, 1.0)
                .sqrt();
            // A boiler blows off beside its chimney.
            let base_m = match def.role {
                MachineRole::Boiler => foot + Vec3::Y.as_dvec3() * f64::from(1.25 * size.y),
                _ => {
                    foot + outlet_m(def.role, size)
                        .with_y(top_m(def.role, size))
                        .as_dvec3()
                }
            };
            out.push(Plume {
                base_m,
                radius_m: 0.05 * wide,
                height_m: 0.9 + 1.5 * share,
                density_per_m: STEAM_PER_M * share,
                albedo: 0.93,
            });
        }
    }
    out
}
