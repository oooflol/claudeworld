//! Exact books of the industry: integer milligrams of solids and micromoles of gas, and the
//! energy in joules.
//!
//! Every change of an inventory goes through one of the entries here, so that for every material
//! and every gas species
//!
//! ```text
//! loaded + reacted_delta == in_machines + extracted (solids) / vented (gas)
//! ```
//!
//! holds to the last milligram and micromole. `reacted_delta` is the signed sum over all process
//! batches, combustions and phase changes of (amount made - amount consumed); the data balance
//! mass and elements within 2 %, so the delta is not zero, but it is *known*: a leak or an
//! invented micromole anywhere else shows up as a violation.

use crate::machine::Machine;
use cw_core::ids::MaterialId;
use std::collections::BTreeMap;

/// Relative slack of the float energy checks.
const ENERGY_REL_TOL: f64 = 1.0e-9;
/// Absolute slack of the float energy checks, in J.
const ENERGY_ABS_TOL_J: f64 = 1.0e-6;

/// Integer inventory books.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IndustryLedger {
    /// Solids put into machines by the player, per material, in mg.
    pub loaded_solid_mg: BTreeMap<MaterialId, u128>,
    /// Gas put into machines, per species (registry index), in µmol.
    pub loaded_gas_umol: Vec<u128>,
    /// Solids taken out of machines by the player, per material, in mg.
    pub extracted_solid_mg: BTreeMap<MaterialId, u128>,
    /// Gas released to the atmosphere (open vents and ruptures), per species, in µmol.
    pub vented_umol: Vec<u128>,
    /// Signed sum of (made - consumed) of every reaction and phase change, per material, in mg.
    pub reacted_solid_mg: BTreeMap<MaterialId, i128>,
    /// Same for the gas species, in µmol.
    pub reacted_gas_umol: Vec<i128>,
    /// Soot (every aerosol) released with the vented gas, as the deposit on the cells, in µg.
    pub pollution_ug: u128,
}

impl IndustryLedger {
    /// Empty books for `gas_count` species.
    pub fn new(gas_count: usize) -> Self {
        Self {
            loaded_gas_umol: vec![0; gas_count],
            vented_umol: vec![0; gas_count],
            reacted_gas_umol: vec![0; gas_count],
            ..Self::default()
        }
    }

    /// Solid mass the books expect in the machines, per material, in mg.
    pub fn expected_solid_mg(&self, id: MaterialId) -> i128 {
        let get = |m: &BTreeMap<MaterialId, u128>| m.get(&id).copied().unwrap_or(0) as i128;
        get(&self.loaded_solid_mg) + self.reacted_solid_mg.get(&id).copied().unwrap_or(0)
            - get(&self.extracted_solid_mg)
    }

    /// Gas the books expect in the machines, per species, in µmol.
    pub fn expected_gas_umol(&self, gas: usize) -> i128 {
        self.loaded_gas_umol[gas] as i128 + self.reacted_gas_umol[gas]
            - self.vented_umol[gas] as i128
    }

    /// Compares the books with what the machines hold; returns the violations.
    pub fn check(&self, machines: &[Machine]) -> Vec<String> {
        let mut violations = Vec::new();
        let mut solids: BTreeMap<MaterialId, u128> = BTreeMap::new();
        let mut gas = vec![0u128; self.loaded_gas_umol.len()];
        for m in machines {
            for (id, mg) in m.solids_mg.iter().chain(&m.hearth.solids_mg) {
                *solids.entry(*id).or_default() += u128::from(*mg);
            }
            for (s, n) in m.gases_umol.iter().enumerate() {
                if let Some(g) = gas.get_mut(s) {
                    *g += u128::from(*n);
                }
            }
        }
        let mut ids: Vec<MaterialId> = solids
            .keys()
            .chain(self.loaded_solid_mg.keys())
            .chain(self.reacted_solid_mg.keys())
            .chain(self.extracted_solid_mg.keys())
            .copied()
            .collect();
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let held = solids.get(&id).copied().unwrap_or(0) as i128;
            let expected = self.expected_solid_mg(id);
            if held != expected {
                violations.push(format!(
                    "solid material {}: machines hold {held} mg, the books expect {expected} mg",
                    id.index()
                ));
            }
        }
        for (s, held) in gas.iter().enumerate() {
            let expected = self.expected_gas_umol(s);
            if *held as i128 != expected {
                violations.push(format!(
                    "gas species {s}: machines hold {held} umol, the books expect {expected} umol"
                ));
            }
        }
        violations
    }
}

/// Energy books in joules (floating point; the checks allow rounding only).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnergyLedger {
    /// Heat of the fuel burnt in the machines.
    pub fuel_heat_j: f64,
    /// Of it, the share that did not reach the chamber (the exhaust of the firebox).
    pub fuel_heat_lost_j: f64,
    /// Heat put into the machines from outside (a firebox set by the player, a fire around).
    pub external_heat_j: f64,
    /// Heat lost through the walls.
    pub wall_loss_j: f64,
    /// Heat taken from the chambers by reactions (negative: they warmed the chamber).
    pub reaction_heat_j: f64,
    /// Latent heat taken from the chambers by evaporation (negative: condensation).
    pub latent_heat_j: f64,
    /// Shaft work the turbines took from the gas.
    pub shaft_generated_j: f64,
    /// Power the networks handed to consumers.
    pub power_allocated_j: f64,
    /// Power the networks handed to external taps (loads outside the factory).
    pub power_exported_j: f64,
    /// Work the reactions consumed.
    pub work_done_j: f64,
}

impl EnergyLedger {
    /// The rules that hold by construction: no network hands out (to consumers and external
    /// taps) more than it produced and no machine consumes more than it was handed.
    pub fn check(&self) -> Vec<String> {
        let mut v = Vec::new();
        let slack = |x: f64| x * (1.0 + ENERGY_REL_TOL) + ENERGY_ABS_TOL_J;
        let handed_out = self.power_allocated_j + self.power_exported_j;
        if handed_out > slack(self.shaft_generated_j) {
            v.push(format!(
                "power handed out {:.6} J ({:.6} J to taps) exceeds the {:.6} J generated",
                handed_out, self.power_exported_j, self.shaft_generated_j
            ));
        }
        if self.work_done_j > slack(self.power_allocated_j) {
            v.push(format!(
                "work done {:.6} J exceeds the {:.6} J of power handed out",
                self.work_done_j, self.power_allocated_j
            ));
        }
        v
    }
}

/// Everything the engine books while it runs.
#[derive(Clone, Debug)]
pub struct Books {
    /// Inventory books.
    pub ledger: IndustryLedger,
    /// Energy books.
    pub energy: EnergyLedger,
    /// Soot released during the tick being executed, per hydro cell, in µg (taken by the
    /// subsystem at the end of the tick).
    pub(crate) deposits: BTreeMap<(i32, i32), u64>,
}

impl Books {
    /// Empty books for `gas_count` species.
    pub fn new(gas_count: usize) -> Self {
        Self {
            ledger: IndustryLedger::new(gas_count),
            energy: EnergyLedger::default(),
            deposits: BTreeMap::new(),
        }
    }

    /// Books a reaction's change of a solid (signed, in mg).
    pub(crate) fn react_solid(&mut self, id: MaterialId, delta_mg: i128) {
        *self.ledger.reacted_solid_mg.entry(id).or_insert(0) += delta_mg;
    }

    /// Books a reaction's change of a gas species (signed, in µmol).
    pub(crate) fn react_gas(&mut self, gas: usize, delta_umol: i128) {
        self.ledger.reacted_gas_umol[gas] += delta_umol;
    }
}
