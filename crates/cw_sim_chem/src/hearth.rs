//! The hearth of a kiln, furnace or boiler: a tended fire beside the chamber that burns the fuel
//! the player stokes in the open air and passes the machine's `efficiency` of the heat on.
//!
//! The oxygen comes from the atmosphere and the flue gas goes back to it, so both are booked
//! (`loaded_gas_umol`, `vented_umol`) and the ledger closes to the micromole; ash stays in the
//! hearth. The fire is damped by what the chamber needs: a charge is held just above the
//! temperature its process starts at, a liquid is kept boiling below a safe share of the vessel's
//! rating, and without either the fire is banked and burns nothing.

use crate::charge::milli_batches;
use crate::ledger::Books;
use crate::machine::{ChemTables, Machine};
use crate::reaction_engine::{CompiledProcess, add_heat};
use cw_core::ids::MaterialId;
use std::collections::BTreeMap;

/// A charge is held this much above the lowest temperature of its process.
const HOLD_ABOVE: f64 = 1.08;
/// Highest share of the vessel's temperature rating a tended fire goes to.
const SAFE_TEMP_SHARE: f64 = 0.95;
/// Share of the vessel's pressure rating at which a boiler's fire is damped.
const SAFE_PRESSURE_SHARE: f64 = 0.6;

/// The fire of a machine.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hearth {
    /// Whether it burns (or is banked): it goes out when the fuel is used up.
    pub lit: bool,
    /// Fuel and ash, in mg per material.
    pub solids_mg: BTreeMap<MaterialId, u64>,
    /// Heat of the fuel burnt in the last step, in W.
    pub burn_w: f64,
}

impl Hearth {
    /// Adds matter (no books: callers book it).
    pub(crate) fn add(&mut self, id: MaterialId, mg: u64) {
        if mg > 0 {
            *self.solids_mg.entry(id).or_insert(0) += mg;
        }
    }

    /// Takes up to `mg` of a material out; returns the amount.
    pub(crate) fn take(&mut self, id: MaterialId, mg: u64) -> u64 {
        let have = self.solids_mg.get(&id).copied().unwrap_or(0);
        let take = have.min(mg);
        if take == have {
            self.solids_mg.remove(&id);
        } else {
            self.solids_mg.insert(id, have - take);
        }
        take
    }
}

impl ChemTables {
    /// Whether a material burns (a combustion rule has it as its fuel).
    pub fn is_fuel(&self, id: MaterialId) -> bool {
        self.combustions.iter().any(|c| c.fuel == id)
    }

    /// Fuel in the hearth, in mg.
    pub fn hearth_fuel_mg(&self, m: &Machine) -> u64 {
        let held = |c: &crate::reaction_engine::CompiledCombustion| m.hearth.solids_mg.get(&c.fuel);
        self.combustions.iter().filter_map(held).sum()
    }

    /// Temperature a process is held at in this vessel; `None` when the vessel cannot reach it.
    pub(crate) fn hold_temp_k(&self, m: &Machine, p: &CompiledProcess) -> Option<f64> {
        let safe = SAFE_TEMP_SHARE * f64::from(self.def(m).max_temp_k);
        let hold = (p.min_temp_k * HOLD_ABOVE)
            .min(0.5 * (p.min_temp_k + p.max_temp_k))
            .min(safe);
        (hold >= p.min_temp_k).then_some(hold)
    }

    /// The processes a fire can run on the solids in the chamber: there is at least the smallest
    /// step of a batch.
    pub(crate) fn active_processes<'a, 'm>(
        &'a self,
        m: &'m Machine,
    ) -> impl Iterator<Item = (&'a CompiledProcess, f64)> + use<'a, 'm> {
        let held = |id: MaterialId| m.solids_mg.get(&id).copied().unwrap_or(0);
        self.fired_processes(m)
            .filter(move |(p, _)| milli_batches(p, held) > 0)
    }

    /// The processes on solids alone that this machine's fire can reach, with their hold
    /// temperature.
    pub(crate) fn fired_processes<'a, 'm>(
        &'a self,
        m: &'m Machine,
    ) -> impl Iterator<Item = (&'a CompiledProcess, f64)> + use<'a, 'm> {
        self.processes
            .iter()
            .filter(|p| p.power_w <= 0.0 && !p.solids_in.is_empty() && p.gases_in.is_empty())
            .filter_map(|p| Some((p, self.hold_temp_k(m, p)?)))
    }

    /// Heat the chamber wants from its fire in a step, in J.
    fn wanted_heat_j(&self, m: &Machine, dt_s: f64) -> f64 {
        let def = self.def(m);
        let rated_j = f64::from(def.max_power_in_w) * f64::from(def.efficiency) * dt_s;
        let forced_j = rated_j * self.config.fire_time_factor;
        let hold = (self.active_processes(m).map(|(_, hold)| hold)).min_by(f64::total_cmp);
        if let Some(hold) = hold {
            return ((hold - m.temp_k) * self.heat_capacity_j_k(m)).clamp(0.0, forced_j);
        }
        let boils = (self.liquids.iter()).any(|l| m.solids_mg.contains_key(&l.material));
        let pressure = self.pressure_pa(m);
        if !boils
            || pressure >= SAFE_PRESSURE_SHARE * f64::from(def.max_pressure_pa)
            || m.temp_k >= SAFE_TEMP_SHARE * f64::from(def.max_temp_k)
        {
            0.0
        } else if pressure < self.config.ambient_pressure_pa {
            forced_j
        } else {
            rated_j
        }
    }
}

/// Burns the hearth for a step: the draught follows what the chamber wants.
pub(crate) fn tend(t: &ChemTables, m: &mut Machine, books: &mut Books, dt_s: f64) {
    m.hearth.burn_w = 0.0;
    if !m.hearth.lit {
        return;
    }
    let efficiency = f64::from(t.def(m).efficiency);
    let mut wanted_j = t.wanted_heat_j(m, dt_s) / efficiency;
    let mut burnt_j = 0.0;
    let cell = ChemTables::cell_of(m.pos_voxel);
    for c in &t.combustions {
        if wanted_j <= 0.0 {
            break;
        }
        let heat_j_mg = f64::from(c.reaction.heat_of_reaction_j_kg) * 1.0e-6;
        let mg = m.hearth.take(c.fuel, (wanted_j / heat_j_mg).ceil() as u64);
        if mg == 0 {
            continue;
        }
        books.react_solid(c.fuel, -i128::from(mg));
        // mol per kg is µmol per mg.
        let amount = |per_kg: f64| (per_kg * mg as f64).round() as u64;
        for (g, per_kg) in &c.gases_in {
            let n = amount(*per_kg);
            books.ledger.loaded_gas_umol[*g] += u128::from(n);
            books.react_gas(*g, -i128::from(n));
        }
        for (g, per_kg) in &c.gases_out {
            let n = amount(*per_kg);
            books.react_gas(*g, i128::from(n));
            t.book_vented(books, cell, *g, n);
        }
        for (id, per_kg) in &c.solids_out {
            let n = amount(*per_kg);
            m.hearth.add(*id, n);
            books.react_solid(*id, i128::from(n));
        }
        let q = mg as f64 * heat_j_mg;
        wanted_j -= q;
        burnt_j += q;
    }
    books.energy.fuel_heat_j += burnt_j;
    books.energy.fuel_heat_lost_j += burnt_j * (1.0 - efficiency);
    add_heat(t, m, burnt_j * efficiency);
    m.hearth.burn_w = burnt_j / dt_s;
    m.hearth.lit = t.hearth_fuel_mg(m) > 0;
}
