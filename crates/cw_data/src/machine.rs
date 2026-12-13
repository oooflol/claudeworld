//! Machines as condition containers (`assets/data/machines.ron`, M8).
//!
//! A machine does not know a recipe. It is a chamber that creates conditions: a temperature
//! (a firebox heating thick walls), a pressure (a sealed vessel), a closed atmosphere (no
//! air), or power (electrical, mechanical, steam). The general reaction engine then runs
//! whatever [`crate::ProcessReaction`] rules the conditions of the chamber allow. The data here
//! gives the chamber's size, its limits, its thermal mass and its power ports; the simulation
//! never matches on a machine's name, only on its numbers (and its [`MachineRole`], which tells
//! the UI and the power networks what ports it has).

use crate::error::DataError;
use cw_core::consts::VOXEL_SIZE_M;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Largest side of a machine in voxels.
pub const MAX_MACHINE_SIDE_VOXELS: u8 = 16;
/// Largest chamber a machine may have, in m3.
const MAX_CHAMBER_M3: f32 = 100.0;
/// Highest temperature a machine may be rated for, in K.
const MAX_RATED_TEMP_K: f32 = 3000.0;
/// Highest pressure a machine may be rated for, in Pa (1 GPa: a unit mistake guard).
const MAX_RATED_PRESSURE_PA: f32 = 1.0e9;
/// Largest power of a port, in W (a unit mistake guard: 1 GW).
const MAX_POWER_W: f32 = 1.0e9;
/// Slack of the energy check `power_out <= power_in * efficiency` (rounding of authored values).
const POWER_SLACK: f32 = 1.0e-3;

/// What a machine is for: the ports it has and how the interface presents it. The simulation
/// does not branch on it for chemistry; reactions are looked up by the conditions of the chamber.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MachineRole {
    /// A closed, heated chamber for processes that need no air (charcoal, lime).
    Kiln,
    /// A hot chamber for smelting.
    Furnace,
    /// Turns heat into steam (a pressure vessel with a heat port).
    Boiler,
    /// Turns the heat of steam into shaft power.
    Turbine,
    /// A chamber with an electrical port for electrochemical reactions.
    Electrolyzer,
    /// A chamber with a mechanical port for size reduction.
    Crusher,
    /// A pressure vessel that stores gas.
    Tank,
    /// A segment of a gas pipe.
    Pipe,
}

/// A machine as authored in RON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineDef {
    /// Stable key, lowercase snake_case.
    pub name: String,
    /// Human-readable name.
    pub display_name: String,
    /// What it is for.
    pub role: MachineRole,
    /// Volume of the gas and solids chamber in m3 (it must fit in `size_voxels`).
    pub chamber_volume_m3: f32,
    /// Pressure at which the vessel ruptures, in Pa (absolute).
    pub max_pressure_pa: f32,
    /// Temperature the machine withstands, in K; above it the machine is damaged.
    pub max_temp_k: f32,
    /// Heat capacity of the walls and fittings, in J/K (the chamber's gas and charge come on
    /// top of it).
    pub thermal_mass_j_k: f32,
    /// Heat lost to the surroundings per kelvin of difference, in W/K.
    pub heat_loss_w_k: f32,
    /// Most power the machine takes in, in W: the heat of a firebox or of steam, the electrical
    /// power of an electrolyser, the shaft power of a crusher.
    pub max_power_in_w: f32,
    /// Most power the machine gives out, in W: the steam of a boiler, the shaft of a turbine.
    pub max_power_out_w: f32,
    /// Share of the input power passed on as output power (0 to 1). Machines whose losses are
    /// in the `power_w` of their reactions use 1.
    pub efficiency: f32,
    /// Size in voxels (x, y, z).
    pub size_voxels: [u8; 3],
    /// Colour of the box it is drawn as (sRGB).
    pub color_srgb: [u8; 3],
}

fn is_snake_case(s: &str) -> bool {
    !s.is_empty()
        && s.starts_with(|c: char| c.is_ascii_lowercase())
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

impl MachineDef {
    /// Volume of the box of the machine in m3.
    pub fn box_volume_m3(&self) -> f32 {
        let [x, y, z] = self.size_voxels.map(f32::from);
        x * y * z * VOXEL_SIZE_M.powi(3)
    }

    /// Checks the ranges and the consistency of the numbers.
    fn validate(&self) -> Result<(), String> {
        let positive_up_to = |label: &str, v: f32, max: f32| {
            if v.is_finite() && v > 0.0 && v <= max {
                Ok(())
            } else {
                Err(format!("{label} must be in (0, {max}], got {v}"))
            }
        };
        let non_negative_up_to = |label: &str, v: f32, max: f32| {
            if v.is_finite() && (0.0..=max).contains(&v) {
                Ok(())
            } else {
                Err(format!("{label} must be in [0, {max}], got {v}"))
            }
        };
        if !is_snake_case(&self.name) {
            return Err("name must be non-empty snake_case".into());
        }
        if self.display_name.trim().is_empty() {
            return Err("empty display_name".into());
        }
        positive_up_to("chamber_volume_m3", self.chamber_volume_m3, MAX_CHAMBER_M3)?;
        positive_up_to(
            "max_pressure_pa",
            self.max_pressure_pa,
            MAX_RATED_PRESSURE_PA,
        )?;
        positive_up_to("max_temp_k", self.max_temp_k, MAX_RATED_TEMP_K)?;
        positive_up_to("thermal_mass_j_k", self.thermal_mass_j_k, 1.0e9)?;
        non_negative_up_to("heat_loss_w_k", self.heat_loss_w_k, 1.0e6)?;
        non_negative_up_to("max_power_in_w", self.max_power_in_w, MAX_POWER_W)?;
        non_negative_up_to("max_power_out_w", self.max_power_out_w, MAX_POWER_W)?;
        if !(self.efficiency.is_finite() && self.efficiency > 0.0 && self.efficiency <= 1.0) {
            return Err(format!(
                "efficiency must be in (0, 1], got {}",
                self.efficiency
            ));
        }
        if self
            .size_voxels
            .iter()
            .any(|&s| s == 0 || s > MAX_MACHINE_SIDE_VOXELS)
        {
            return Err(format!(
                "size_voxels must be within 1..={MAX_MACHINE_SIDE_VOXELS}"
            ));
        }
        if self.chamber_volume_m3 > self.box_volume_m3() {
            return Err(format!(
                "chamber of {} m3 does not fit in a box of {} m3",
                self.chamber_volume_m3,
                self.box_volume_m3()
            ));
        }
        // Energy: a machine cannot give out more than it takes in.
        if self.max_power_out_w > self.max_power_in_w * self.efficiency * (1.0 + POWER_SLACK) {
            return Err(format!(
                "max_power_out_w {} exceeds max_power_in_w {} x efficiency {}",
                self.max_power_out_w, self.max_power_in_w, self.efficiency
            ));
        }
        match self.role {
            MachineRole::Tank | MachineRole::Pipe => {
                if self.max_power_in_w != 0.0 || self.max_power_out_w != 0.0 {
                    return Err("a tank or a pipe has no power ports".into());
                }
            }
            MachineRole::Turbine | MachineRole::Boiler => {
                if self.max_power_in_w <= 0.0 || self.max_power_out_w <= 0.0 {
                    return Err("a boiler or a turbine needs power in and power out".into());
                }
            }
            MachineRole::Kiln
            | MachineRole::Furnace
            | MachineRole::Electrolyzer
            | MachineRole::Crusher => {
                if self.max_power_in_w <= 0.0 {
                    return Err("this role needs a power or heat input".into());
                }
            }
        }
        Ok(())
    }
}

/// Errors loading machines.
#[derive(Debug, Error)]
pub enum MachineError {
    /// Reading or parsing the file failed.
    #[error(transparent)]
    Data(#[from] DataError),
    /// A machine failed validation.
    #[error("{} (machine `{machine}`): {message}", file.display())]
    Invalid {
        /// The file.
        file: PathBuf,
        /// The machine.
        machine: String,
        /// What is wrong.
        message: String,
    },
}

/// All machines, in file order.
#[derive(Clone, Debug)]
pub struct MachineRegistry {
    machines: Vec<MachineDef>,
    by_name: HashMap<String, usize>,
}

impl MachineRegistry {
    /// Parses and validates RON text (`origin` only names the file in errors).
    pub fn parse(text: &str, origin: &Path) -> Result<Self, MachineError> {
        let machines: Vec<MachineDef> = ron::from_str(text).map_err(|source| DataError::Parse {
            path: origin.to_path_buf(),
            source: Box::new(source),
        })?;
        let mut by_name = HashMap::new();
        for (i, m) in machines.iter().enumerate() {
            let invalid = |message: String| MachineError::Invalid {
                file: origin.to_path_buf(),
                machine: m.name.clone(),
                message,
            };
            m.validate().map_err(invalid)?;
            if by_name.insert(m.name.clone(), i).is_some() {
                return Err(MachineError::Invalid {
                    file: origin.to_path_buf(),
                    machine: m.name.clone(),
                    message: "defined twice".into(),
                });
            }
        }
        Ok(Self { machines, by_name })
    }

    /// Loads and validates one file.
    pub fn load_file(path: &Path) -> Result<Self, MachineError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let reg = Self::parse(&text, path)?;
        tracing::info!(count = reg.len(), file = %path.display(), "loaded machines");
        Ok(reg)
    }

    /// Loads `assets/data/machines.ron`.
    pub fn load_bundled() -> Result<Self, MachineError> {
        Self::load_file(&crate::assets_dir().join("data").join("machines.ron"))
    }

    /// Number of machines.
    pub fn len(&self) -> usize {
        self.machines.len()
    }

    /// Whether there are no machines.
    pub fn is_empty(&self) -> bool {
        self.machines.is_empty()
    }

    /// Machines in file order.
    pub fn iter(&self) -> impl Iterator<Item = &MachineDef> {
        self.machines.iter()
    }

    /// The machine called `name`.
    pub fn get(&self, name: &str) -> Option<&MachineDef> {
        self.by_name.get(name).map(|&i| &self.machines[i])
    }

    /// The machines of one role, in file order.
    pub fn with_role(&self, role: MachineRole) -> impl Iterator<Item = &MachineDef> {
        self.machines.iter().filter(move |m| m.role == role)
    }
}
