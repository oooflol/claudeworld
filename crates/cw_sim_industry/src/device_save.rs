//! Saving the placed micro-devices of a world: each device keeps its source grid (materials by
//! name, cells run-length encoded), its pose, supply, switches and trip point, and its thermal
//! state with its fuse and trip; each wire its ends and its length (its resistance follows from
//! the registry).
//! Loading compiles and bakes the grids again (deterministic, so the compiled hash must match;
//! otherwise the device starts cold).

use crate::bench::BenchSupply;
use crate::circuit_net::{CopperWire, PinRef, WireId, WireStock};
use crate::error::{BlueprintError, CompileError, GridError};
use crate::micro_compile::compile_or_inert;
use crate::micro_grid::{MICRO_CELLS, MicroGrid, cell_pos};
use crate::micro_mesh::bake_micro_mesh;
use crate::micro_thermal::BlackBoxState;
use crate::world_devices::{DevicePose, MicroDeviceWorld};
use cw_core::glam::DVec3;
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

/// Version of the save format.
pub const MICRO_SAVE_VERSION: u32 = 1;

/// A micro grid in a save.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridSave {
    /// Cell edge, m.
    pub cell_m: f32,
    /// Material names; a run's palette index `k > 0` is `materials[k - 1]`.
    pub materials: Vec<String>,
    /// The cells in index order as (count, palette index; 0 = empty).
    pub runs: Vec<(u32, u16)>,
    /// Ports in order: name and terminal cells.
    pub ports: Vec<(String, Vec<[u8; 3]>)>,
}

/// One placed device in a save.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroDeviceSave {
    /// Device id.
    pub id: u32,
    /// Position, world m.
    pub pos_m: [f64; 3],
    /// Yaw, rad.
    pub yaw_rad: f32,
    /// World length of the grid edge, m.
    pub scale_m: f32,
    /// Supply voltage, V.
    pub supply_v: f32,
    /// Supply resistance, ohm.
    pub source_r_ohm: f32,
    /// Switched on.
    pub powered: bool,
    /// Flipped open as a switch.
    #[serde(default)]
    pub switch_open: bool,
    /// Opens by itself at this hot-spot temperature, K (`None`: never).
    #[serde(default)]
    pub trip_temp_k: Option<f32>,
    /// The thermal trip is open.
    #[serde(default)]
    pub tripped: bool,
    /// Compiled hash when saved (the state is restored only if it matches).
    pub compiled_hash: u64,
    /// Node temperatures, K.
    pub node_temp_k: Vec<f64>,
    /// The fuse is open.
    pub blown: bool,
    /// The node that melted.
    pub failed_node: Option<usize>,
    /// The source grid.
    pub grid: GridSave,
}

/// One wire in a save.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireSave {
    /// Wire id.
    pub id: WireId,
    /// One end.
    pub from: PinRef,
    /// The other end.
    pub to: PinRef,
    /// Length, m.
    pub length_m: f32,
}

/// The placed devices of a world.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroWorldSave {
    /// [`MICRO_SAVE_VERSION`].
    pub version: u32,
    /// The bench battery is on.
    pub bench_on: bool,
    /// Next device id.
    pub next_id: u32,
    /// The devices in id order.
    pub devices: Vec<MicroDeviceSave>,
    /// Next wire id.
    #[serde(default)]
    pub next_wire_id: u32,
    /// The wires in id order.
    #[serde(default)]
    pub wires: Vec<WireSave>,
}

/// A save could not be read.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum PersistError {
    /// Not valid RON for a [`MicroWorldSave`].
    #[error("cannot parse the micro-device save: {0}")]
    Parse(String),
    /// Cannot write RON.
    #[error("cannot write the micro-device save: {0}")]
    Write(String),
    /// A newer or unknown format.
    #[error("unsupported micro-device save version {0}")]
    Version(u32),
    /// A material the registry does not have.
    #[error("the save names material `{0}`, which is not in the registry")]
    UnknownMaterial(String),
    /// The runs do not cover the grid, or a palette index is out of range.
    #[error("corrupt grid: {0}")]
    CorruptGrid(String),
    /// A wire has an impossible length, or an end on no device or on the same one.
    #[error("corrupt wire {}", .0.0)]
    CorruptWire(WireId),
    /// The registry has nothing to make wires of.
    #[error(transparent)]
    Wire(#[from] BlueprintError),
    /// Rebuilding the grid failed.
    #[error(transparent)]
    Grid(#[from] GridError),
    /// Compiling the grid failed.
    #[error(transparent)]
    Compile(#[from] CompileError),
}

impl MicroWorldSave {
    /// Pretty RON text.
    pub fn to_ron(&self) -> Result<String, PersistError> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| PersistError::Write(e.to_string()))
    }

    /// Parses RON text.
    pub fn from_ron(text: &str) -> Result<Self, PersistError> {
        ron::from_str(text).map_err(|e| PersistError::Parse(e.to_string()))
    }
}

/// The save form of a grid.
pub fn grid_to_save(grid: &MicroGrid, registry: &MaterialRegistry) -> GridSave {
    let mut palette: Vec<MaterialId> = grid.cells().iter().flatten().copied().collect();
    palette.sort_unstable();
    palette.dedup();
    let index = |c: &Option<MaterialId>| {
        c.and_then(|m| palette.binary_search(&m).ok())
            .map_or(0, |k| k as u16 + 1)
    };
    let mut runs: Vec<(u32, u16)> = Vec::new();
    for c in grid.cells() {
        let k = index(c);
        match runs.last_mut() {
            Some((n, last)) if *last == k => *n += 1,
            _ => runs.push((1, k)),
        }
    }
    GridSave {
        cell_m: grid.cell_m(),
        materials: palette
            .iter()
            .map(|m| {
                registry
                    .get(*m)
                    .map_or_else(String::new, |x| x.name.clone())
            })
            .collect(),
        runs,
        ports: grid
            .ports()
            .iter()
            .map(|p| {
                (
                    p.name.clone(),
                    p.cells.iter().map(|c| [c.0, c.1, c.2]).collect(),
                )
            })
            .collect(),
    }
}

/// Rebuilds a grid from its save form.
pub fn grid_from_save(
    save: &GridSave,
    registry: &MaterialRegistry,
) -> Result<MicroGrid, PersistError> {
    let palette: Vec<MaterialId> = save
        .materials
        .iter()
        .map(|n| {
            registry
                .id_of(n)
                .ok_or_else(|| PersistError::UnknownMaterial(n.clone()))
        })
        .collect::<Result<_, _>>()?;
    let mut grid = MicroGrid::new(save.cell_m)?;
    let mut i = 0usize;
    for &(n, k) in &save.runs {
        let m = match k {
            0 => None,
            k => Some(*palette.get(usize::from(k) - 1).ok_or_else(|| {
                PersistError::CorruptGrid(format!("palette index {k} out of range"))
            })?),
        };
        let end = i + n as usize;
        if end > MICRO_CELLS {
            return Err(PersistError::CorruptGrid("runs exceed the grid".into()));
        }
        if m.is_some() {
            for c in i..end {
                grid.set(cell_pos(c), m)?;
            }
        }
        i = end;
    }
    if i != MICRO_CELLS {
        return Err(PersistError::CorruptGrid(format!(
            "runs cover {i} of {MICRO_CELLS} cells"
        )));
    }
    for (name, cells) in &save.ports {
        let id = grid.add_port(name)?;
        for c in cells {
            grid.set_port_cell(id, (c[0], c[1], c[2]), true)?;
        }
    }
    Ok(grid)
}

impl MicroDeviceWorld {
    /// The save form of every device.
    pub fn to_save(&self, registry: &MaterialRegistry) -> MicroWorldSave {
        MicroWorldSave {
            version: MICRO_SAVE_VERSION,
            bench_on: self.bench_on,
            next_id: self.next_id(),
            devices: self
                .devices()
                .iter()
                .map(|d| {
                    let s = d.state();
                    MicroDeviceSave {
                        id: d.id,
                        pos_m: d.pose.pos_m.to_array(),
                        yaw_rad: d.pose.yaw_rad,
                        scale_m: d.pose.scale_m,
                        supply_v: d.supply_v,
                        source_r_ohm: d.source_r_ohm,
                        powered: d.powered,
                        switch_open: d.switch_open,
                        trip_temp_k: d.trip_temp_k,
                        tripped: d.tripped,
                        compiled_hash: d.compiled.compiled_hash,
                        node_temp_k: s.node_temp_k.clone(),
                        blown: s.blown,
                        failed_node: s.failed_node,
                        grid: grid_to_save(&d.grid, registry),
                    }
                })
                .collect(),
            next_wire_id: self.net.next_id(),
            wires: self
                .wires()
                .iter()
                .map(|w| WireSave {
                    id: w.id,
                    from: w.from,
                    to: w.to,
                    length_m: w.length_m,
                })
                .collect(),
        }
    }

    /// Rebuilds the devices of a save: grids compiled and baked once per distinct grid, thermal
    /// state, fuse and trip restored where the compiled model is unchanged.
    pub fn from_save(
        save: &MicroWorldSave,
        registry: &MaterialRegistry,
        ambient_k: f32,
    ) -> Result<Self, PersistError> {
        if save.version != MICRO_SAVE_VERSION {
            return Err(PersistError::Version(save.version));
        }
        let mut world = Self::new(ambient_k);
        world.bench_on = save.bench_on;
        type Built = (
            Arc<MicroGrid>,
            Arc<crate::CompiledBlackBox>,
            Arc<crate::MicroMesh>,
        );
        let mut built: BTreeMap<u64, Built> = BTreeMap::new();
        for d in &save.devices {
            let grid = grid_from_save(&d.grid, registry)?;
            let key = grid.content_hash();
            let (grid, compiled, mesh) = match built.get(&key) {
                Some(b) => b.clone(),
                None => {
                    let compiled = Arc::new(compile_or_inert(&grid, registry)?.0);
                    let mesh = Arc::new(bake_micro_mesh(&grid, registry));
                    let b = (Arc::new(grid), compiled, mesh);
                    built.insert(key, b.clone());
                    b
                }
            };
            let same_model = compiled.compiled_hash == d.compiled_hash;
            let pose = DevicePose {
                pos_m: DVec3::from_array(d.pos_m),
                yaw_rad: d.yaw_rad,
                scale_m: d.scale_m,
            };
            let supply = BenchSupply {
                emf_v: f64::from(d.supply_v),
                source_resistance_ohm: f64::from(d.source_r_ohm),
            };
            let device = world.insert(d.id, grid, compiled, mesh, pose, supply, d.powered);
            device.supply_v = d.supply_v;
            device.source_r_ohm = d.source_r_ohm;
            device.switch_open = d.switch_open;
            device.trip_temp_k = d.trip_temp_k;
            if same_model {
                Self::restore_state(
                    device,
                    BlackBoxState {
                        node_temp_k: d.node_temp_k.clone(),
                        blown: d.blown,
                        failed_node: d.failed_node,
                    },
                );
                // The trip belongs to the heat it kept; a device that starts cold starts
                // closed. One saved open without a trip point closes again in its first step.
                device.tripped = d.tripped;
            }
        }
        world.set_next_id(save.next_id);
        if !save.wires.is_empty() {
            let stock = WireStock::from_registry(registry)?;
            for w in &save.wires {
                let known = [w.from, w.to]
                    .iter()
                    .all(|p| world.device(p.device).is_some());
                let long = w.length_m.is_finite() && w.length_m > 0.0;
                let taken = world.wires().iter().any(|o| o.id == w.id);
                if !known || !long || taken || w.from.device == w.to.device {
                    return Err(PersistError::CorruptWire(w.id));
                }
                let wire = CopperWire {
                    id: w.id,
                    from: w.from,
                    to: w.to,
                    length_m: w.length_m,
                    resistance_ohm: stock.resistance_ohm(w.length_m),
                };
                world.net.insert(wire, &stock, ambient_k);
            }
        }
        world.net.set_next_id(save.next_wire_id);
        Ok(world)
    }
}
