//! What a player puts into a machine and takes out of it, read from the reaction rules: which
//! solids of a chamber are finished products, and which reactants and fuel make a useful charge
//! of what the player carries.

use crate::machine::{ChemTables, Machine};
use crate::reaction_engine::CompiledProcess;
use cw_core::ids::MaterialId;
use cw_data::MachineRole;

/// Most batches one charge adds (a batch is 1 kg of the main reactant).
const CHARGE_BATCHES: u64 = 10;
/// Milli-batches per batch.
const MILLI: u64 = 1000;
/// Liquid one charge adds at most, in mg.
const CHARGE_LIQUID_MG: u64 = 10_000_000;
/// Share of the chamber a charge may fill (the rest is for the gas).
const FILL_SHARE: f64 = 0.8;
/// Fuel put in over the computed need, for the losses through the walls.
const FUEL_RESERVE: f64 = 1.25;
/// Tries at a smaller charge that leaves enough fuel, each half of the one before.
const CHARGE_TRIES: usize = 6;

/// Masses to put into a machine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Charge {
    /// Into the chamber, in mg.
    pub chamber: Vec<(MaterialId, u64)>,
    /// Fuel into the hearth, in mg.
    pub hearth: Vec<(MaterialId, u64)>,
}

impl Charge {
    /// Nothing to put in.
    pub fn is_empty(&self) -> bool {
        self.chamber.is_empty() && self.hearth.is_empty()
    }

    /// Everything it takes from the player.
    pub fn masses(&self) -> Vec<(MaterialId, u64)> {
        self.chamber.iter().chain(&self.hearth).copied().collect()
    }
}

/// Batches (in thousandths) that `have` allows of a process.
pub(crate) fn milli_batches(p: &CompiledProcess, have: impl Fn(MaterialId) -> u64) -> u64 {
    let of = |(id, a): &(MaterialId, u64)| {
        (u128::from(have(*id)) * u128::from(MILLI) / u128::from((*a).max(1))) as u64
    };
    p.solids_in.iter().map(of).min().unwrap_or(0)
}

/// Mass of `per_batch` in `milli` thousandths of a batch.
fn part(per_batch: u64, milli: u64) -> u64 {
    (u128::from(per_batch) * u128::from(milli) / u128::from(MILLI)) as u64
}

impl ChemTables {
    /// The finished products in the chamber: what a rule makes and no process that can still run
    /// on the charge needs.
    pub fn products_mg(&self, m: &Machine) -> Vec<(MaterialId, u64)> {
        let made = |id: MaterialId| {
            let processes = self.processes.iter().flat_map(|p| &p.solids_out);
            let burnt = self.combustions.iter().flat_map(|c| &c.solids_out);
            processes.map(|s| s.0).any(|i| i == id) || burnt.map(|s| s.0).any(|i| i == id)
        };
        let needed = |id: MaterialId| {
            self.active_processes(m)
                .any(|(p, _)| p.solids_in.iter().any(|s| s.0 == id))
        };
        let solids = m.solids_mg.iter().map(|(id, mg)| (*id, *mg));
        solids.filter(|(id, _)| made(*id) && !needed(*id)).collect()
    }

    /// The ash in the hearth (all that does not burn).
    pub fn ash_mg(&self, m: &Machine) -> Vec<(MaterialId, u64)> {
        let solids = m.hearth.solids_mg.iter().map(|(id, mg)| (*id, *mg));
        solids.filter(|(id, _)| !self.is_fuel(*id)).collect()
    }

    /// Volume left for solids and liquids, in m3.
    fn room_m3(&self, m: &Machine) -> f64 {
        let used: f64 = m
            .solids_mg
            .iter()
            .map(|(id, mg)| self.volume_m3(*id, *mg))
            .sum();
        (f64::from(self.def(m).chamber_volume_m3) * FILL_SHARE - used).max(0.0)
    }

    fn volume_m3(&self, id: MaterialId, mg: u64) -> f64 {
        let density = (self.materials.get(id)).map_or(1.0e3, |d| f64::from(d.density_kg_m3));
        mg as f64 * 1.0e-6 / density.max(1.0)
    }

    /// The charge a player who holds `have` of every material puts into the machine: reactants of
    /// the process already in it, else of the one with the material `prefer`, else of the hottest
    /// one it can run; the liquid of a boiler; and the fuel that takes it there.
    pub fn plan_charge(
        &self,
        m: &Machine,
        have: &dyn Fn(MaterialId) -> u64,
        prefer: Option<MaterialId>,
    ) -> Charge {
        let role = self.def(m).role;
        if m.ruptured || !Self::has_firebox(role) {
            return Charge::default();
        }
        if role == MachineRole::Boiler {
            let liquid = self.liquids.iter().find(|l| have(l.material) > 0);
            let room = |id| (self.room_m3(m) / self.volume_m3(id, 1)) as u64;
            let chamber: Vec<_> = liquid
                .map(|l| l.material)
                .map(|id| (id, have(id).min(room(id)).min(CHARGE_LIQUID_MG)))
                .filter(|(_, mg)| *mg > 0)
                .into_iter()
                .collect();
            return self.with_fuel(m, chamber, have).0;
        }
        let Some(p) = self.process_to_charge(m, have, prefer) else {
            return self.with_fuel(m, Vec::new(), have).0;
        };
        let per_batch_m3: f64 = (p.solids_in.iter())
            .map(|(id, a)| self.volume_m3(*id, *a))
            .sum();
        let mut milli = milli_batches(p, have)
            .min(CHARGE_BATCHES * MILLI)
            .min((self.room_m3(m) / per_batch_m3 * MILLI as f64) as u64);
        let mut charge = Charge::default();
        for _ in 0..CHARGE_TRIES {
            let chamber = (p.solids_in.iter())
                .map(|(id, a)| (*id, part(*a, milli)))
                .filter(|(_, mg)| *mg > 0)
                .collect();
            let (next, enough) = self.with_fuel(m, chamber, have);
            charge = next;
            if enough {
                break;
            }
            // The reactant burns, too: less of it in the chamber leaves more for the fire.
            if !p.solids_in.iter().any(|(id, _)| self.is_fuel(*id)) {
                break;
            }
            milli /= 2;
        }
        charge
    }

    fn process_to_charge(
        &self,
        m: &Machine,
        have: &dyn Fn(MaterialId) -> u64,
        prefer: Option<MaterialId>,
    ) -> Option<&CompiledProcess> {
        if let Some((p, _)) = self.active_processes(m).next() {
            return Some(p);
        }
        let wanted = |p: &CompiledProcess| p.solids_in.iter().any(|s| Some(s.0) == prefer);
        self.fired_processes(m)
            .map(|(p, _)| p)
            .filter(|p| milli_batches(p, have) > 0)
            .max_by(|a, b| (wanted(a).cmp(&wanted(b))).then(a.min_temp_k.total_cmp(&b.min_temp_k)))
    }

    /// Adds the fuel `chamber` needs (as far as `have` goes); returns whether it is enough.
    fn with_fuel(
        &self,
        m: &Machine,
        chamber: Vec<(MaterialId, u64)>,
        have: &dyn Fn(MaterialId) -> u64,
    ) -> (Charge, bool) {
        let mut charged = m.clone();
        for (id, mg) in &chamber {
            charged.add_solid(*id, *mg);
        }
        let heat_j = |id: MaterialId, mg: u64| {
            let rule = self.combustions.iter().find(|c| c.fuel == id);
            rule.map_or(0.0, |c| {
                f64::from(c.reaction.heat_of_reaction_j_kg) * mg as f64 * 1.0e-6
            })
        };
        let in_hearth: f64 = (m.hearth.solids_mg.iter())
            .map(|(id, mg)| heat_j(*id, *mg))
            .sum();
        let efficiency = f64::from(self.def(m).efficiency);
        let mut need_j = self.heat_to_finish_j(&charged) / efficiency * FUEL_RESERVE - in_hearth;
        // What is left of the player's stock, the fuel with the most heat in it first.
        let left = |id: MaterialId| {
            let used: u64 = (chamber.iter())
                .filter(|(i, _)| *i == id)
                .map(|(_, mg)| *mg)
                .sum();
            have(id).saturating_sub(used)
        };
        let mut fuels: Vec<(f64, MaterialId)> = (self.combustions.iter())
            .map(|c| (heat_j(c.fuel, left(c.fuel)), c.fuel))
            .filter(|(j, _)| *j > 0.0)
            .collect();
        fuels.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut hearth = Vec::new();
        for (_, id) in fuels {
            if need_j <= 0.0 {
                break;
            }
            let mg = left(id).min((need_j / heat_j(id, 1)).ceil() as u64);
            need_j -= heat_j(id, mg);
            hearth.push((id, mg));
        }
        (Charge { chamber, hearth }, need_j <= 0.0)
    }

    /// Heat that brings the chamber to its process and through it (or boils its liquid away), J.
    fn heat_to_finish_j(&self, m: &Machine) -> f64 {
        let c = self.heat_capacity_j_k(m);
        let up_to = |temp_k: f64| (temp_k - m.temp_k).max(0.0) * c;
        let first = (self.active_processes(m)).min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((p, hold)) = first {
            let of = |id: MaterialId| m.solids_mg.get(&id).copied().unwrap_or(0);
            let batches = milli_batches(p, of) as f64 / MILLI as f64;
            return up_to(hold) + batches * p.net_heat_j.max(0.0);
        }
        (self.liquids.iter())
            .filter_map(|l| Some((l, *m.solids_mg.get(&l.material)?)))
            .map(|(l, mg)| {
                let boiling = (self.materials.get(l.material))
                    .and_then(|d| d.thermal.boiling_point_k)
                    .map_or(m.temp_k, f64::from);
                up_to(boiling) + mg as f64 * 1.0e-6 * l.latent_j_kg
            })
            .sum()
    }
}
