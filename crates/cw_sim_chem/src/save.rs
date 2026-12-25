//! The factory as a save file (`machines.ron` in a world directory): every machine with its
//! contents, fire and rate limiters, and the links. Kinds, materials, species and rules are
//! named, so a save survives a change of their order; fields added later have defaults.
//!
//! The books are not saved: a loaded factory opens new ones with what the machines hold as their
//! opening balance, so they close from the first step on.

use crate::hearth::Hearth;
use crate::machine::{ChemError, ChemTables, Factory, Machine, MachineId};
use cw_core::coords::VoxelPos;
use cw_core::ids::MaterialId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Version of the format this build writes.
const VERSION: u32 = 1;

fn default_temp_k() -> f64 {
    293.15
}

/// One machine of a save.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MachineSave {
    /// Its id.
    pub id: u64,
    /// Name of its definition.
    pub kind: String,
    /// Minimum corner, voxels.
    pub pos_voxel: (i32, i32, i32),
    /// Temperature, K.
    #[serde(default = "default_temp_k")]
    pub temp_k: f64,
    /// The vent is open.
    #[serde(default)]
    pub vent_open: bool,
    /// The vessel has failed.
    #[serde(default)]
    pub ruptured: bool,
    /// Solids and liquids in the chamber, mg.
    #[serde(default)]
    pub solids_mg: BTreeMap<String, u64>,
    /// Gas in the chamber, µmol.
    #[serde(default)]
    pub gases_umol: BTreeMap<String, u64>,
    /// Fuel and ash in the hearth, mg.
    #[serde(default)]
    pub hearth_mg: BTreeMap<String, u64>,
    /// The fire burns.
    #[serde(default)]
    pub lit: bool,
    /// Heat fed from outside, W.
    #[serde(default)]
    pub firebox_w: f64,
    /// What it was built of, mg.
    #[serde(default)]
    pub built_of_mg: Vec<(String, u64)>,
    /// Started batches per process, µbatches.
    #[serde(default)]
    pub credit_ubatch: BTreeMap<String, u64>,
    /// Power its reactions asked for, W.
    #[serde(default)]
    pub power_demand_w: f64,
    /// Energy its power tap delivered so far, J.
    #[serde(default)]
    pub exported_j: f64,
}

/// A saved factory.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct IndustrySave {
    /// Format version.
    pub version: u32,
    /// The id the next machine gets.
    #[serde(default)]
    pub next_id: u64,
    /// The machines, in id order.
    pub machines: Vec<MachineSave>,
    /// Pipes: two machine ids and the conductance, mol/(s Pa).
    #[serde(default)]
    pub pipes: Vec<(u64, u64, f64)>,
    /// Power links: two machine ids.
    #[serde(default)]
    pub power: Vec<(u64, u64)>,
}

impl IndustrySave {
    /// The save as RON text.
    pub fn to_ron(&self) -> Result<String, ChemError> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| ChemError::Save(e.to_string()))
    }

    /// Parses RON text.
    pub fn from_ron(text: &str) -> Result<Self, ChemError> {
        let save: Self = ron::from_str(text).map_err(|e| ChemError::Save(e.to_string()))?;
        if save.version > VERSION {
            return Err(ChemError::Save(format!(
                "version {} is newer than this build ({VERSION})",
                save.version
            )));
        }
        Ok(save)
    }
}

/// `finite` or an error naming the machine.
fn finite(v: f64, id: u64) -> Result<f64, ChemError> {
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(ChemError::Save(format!(
            "machine {id} holds the number {v}"
        )))
    }
}

impl ChemTables {
    fn save_machine(&self, m: &Machine) -> MachineSave {
        let name =
            |id: MaterialId| (self.materials.get(id)).map_or_else(String::new, |d| d.name.clone());
        let named = |masses: &BTreeMap<MaterialId, u64>| {
            masses.iter().map(|(id, mg)| (name(*id), *mg)).collect()
        };
        let gases = self.gases.iter().zip(&m.gases_umol);
        let credits = self.processes.iter().zip(&m.credit_ubatch);
        MachineSave {
            id: m.id.0,
            kind: self.def(m).name.clone(),
            pos_voxel: m.pos_voxel.0.into(),
            temp_k: m.temp_k,
            vent_open: m.vent_open,
            ruptured: m.ruptured,
            solids_mg: named(&m.solids_mg),
            gases_umol: (gases.filter(|(_, n)| **n > 0))
                .map(|((_, g), n)| (g.name.clone(), *n))
                .collect(),
            hearth_mg: named(&m.hearth.solids_mg),
            lit: m.hearth.lit,
            firebox_w: m.firebox_w,
            built_of_mg: m.built_of.iter().map(|(id, mg)| (name(*id), *mg)).collect(),
            credit_ubatch: (credits.filter(|(_, c)| **c > 0))
                .map(|(p, c)| (p.name.clone(), *c))
                .collect(),
            power_demand_w: m.power_demand_w,
            exported_j: m.exported_j,
        }
    }

    fn material(&self, name: &str) -> Result<MaterialId, ChemError> {
        (self.materials.id_of(name)).ok_or_else(|| ChemError::UnknownMaterial(name.to_owned()))
    }

    fn masses(
        &self,
        saved: &BTreeMap<String, u64>,
    ) -> Result<BTreeMap<MaterialId, u64>, ChemError> {
        (saved.iter())
            .filter(|(_, mg)| **mg > 0)
            .map(|(n, mg)| Ok((self.material(n)?, *mg)))
            .collect()
    }
}

impl Factory {
    /// The factory as a save.
    pub fn to_save(&self) -> IndustrySave {
        let t = self.tables();
        let ids = |i: usize| self.machines()[i].id.0;
        IndustrySave {
            version: VERSION,
            next_id: self.next_id().0,
            machines: self.machines().iter().map(|m| t.save_machine(m)).collect(),
            pipes: (self.pipes().iter())
                .map(|p| (p.a.0, p.b.0, p.conductance_mol_s_pa))
                .collect(),
            power: (self.power().links().iter())
                .map(|l| (ids(l.0), ids(l.1)))
                .collect(),
        }
    }

    /// A factory from a save. Anything it names that the data do not have is an error (nothing
    /// is dropped silently).
    pub fn from_save(
        tables: std::sync::Arc<ChemTables>,
        save: &IndustrySave,
    ) -> Result<Self, ChemError> {
        let t = std::sync::Arc::clone(&tables);
        let mut f = Self::new(tables);
        let mut saved: Vec<&MachineSave> = save.machines.iter().collect();
        saved.sort_by_key(|m| m.id);
        for s in saved {
            let def =
                (t.def_id_of(&s.kind)).ok_or_else(|| ChemError::UnknownMachine(s.kind.clone()))?;
            let (x, y, z) = s.pos_voxel;
            let id = MachineId(s.id);
            if !f.place_with_id(id, def, VoxelPos::new(x, y, z)) {
                return Err(ChemError::Save(format!("machine {} stands twice", s.id)));
            }
            let mut gases_umol = vec![0; t.gas_count];
            for (name, n) in &s.gases_umol {
                let gas =
                    (t.gases.id_of(name)).ok_or_else(|| ChemError::UnknownGas(name.clone()))?;
                gases_umol[gas.index()] = *n;
            }
            let credit = |p: &crate::reaction_engine::CompiledProcess| {
                s.credit_ubatch.get(&p.name).copied().unwrap_or(0)
            };
            let solids_mg = t.masses(&s.solids_mg)?;
            let hearth_mg = t.masses(&s.hearth_mg)?;
            let built_of = (s.built_of_mg.iter())
                .map(|(n, mg)| Ok((t.material(n)?, *mg)))
                .collect::<Result<_, ChemError>>()?;
            let (temp_k, firebox_w) = (finite(s.temp_k, s.id)?, finite(s.firebox_w, s.id)?);
            let (demand_w, exported_j) =
                (finite(s.power_demand_w, s.id)?, finite(s.exported_j, s.id)?);
            f.fill(id, |m| {
                m.temp_k = temp_k.max(crate::machine::MIN_TEMP_K);
                m.vent_open = s.vent_open;
                m.ruptured = s.ruptured;
                m.solids_mg = solids_mg;
                m.gases_umol = gases_umol;
                m.hearth = Hearth {
                    lit: s.lit,
                    solids_mg: hearth_mg,
                    burn_w: 0.0,
                };
                m.firebox_w = firebox_w;
                m.built_of = built_of;
                m.credit_ubatch = t.processes.iter().map(credit).collect();
                m.power_demand_w = demand_w;
                m.exported_j = exported_j;
            });
        }
        f.skip_ids(save.next_id);
        for &(a, b, c) in &save.pipes {
            if !f.connect_pipe(MachineId(a), MachineId(b), c) {
                return Err(ChemError::Save(format!("bad pipe between {a} and {b}")));
            }
        }
        for &(a, b) in &save.power {
            if !f.connect_power(MachineId(a), MachineId(b)) {
                return Err(ChemError::Save(format!(
                    "bad power link between {a} and {b}"
                )));
            }
        }
        Ok(f)
    }
}
