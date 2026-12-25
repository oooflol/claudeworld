//! Machines as condition containers: the state of a placed machine, the compiled data tables
//! the engine reads, and the [`Factory`] that owns the machines, pipes, power links and books and
//! advances them one step at a time.
//!
//! A machine holds integer inventories (solids in mg per material, gas in µmol per species) and a
//! temperature. Pressure is `P = n R T / V` over the species that exert one (aerosols do not).
//! Nothing here names a material, a species (apart from the `O2` the process rules themselves
//! refer to) or a machine; the chemistry is in [`crate::reaction_engine`].

use crate::charge::Charge;
use crate::config::IndustryConfig;
use crate::hearth::Hearth;
use crate::ledger::Books;
use crate::pipe::{self, PipeLink};
use crate::power::PowerGrid;
use crate::reaction_engine::{
    CompiledCombustion, CompiledProcess, Liquid, compile_combustions, compile_liquids,
    compile_processes, step_machine,
};
use cw_core::coords::VoxelPos;
use cw_core::ids::MaterialId;
use cw_data::{
    GasKind, GasRegistry, MachineDef, MachineRegistry, MachineRole, MaterialRegistry,
    ReactionRegistry,
};
use cw_sim::units::CELL_VOXELS;
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

/// Universal gas constant in J/(mol K).
pub const R_GAS: f64 = 8.314_462_618;
/// Lowest temperature a chamber may reach, in K (a guard against runaway cooling).
pub(crate) const MIN_TEMP_K: f64 = 1.0;

/// Errors of the industry crate.
#[derive(Debug, Error)]
pub enum ChemError {
    /// No machine of this name in the registry.
    #[error("unknown machine `{0}`")]
    UnknownMachine(String),
    /// No material of this name in the registry.
    #[error("unknown material `{0}`")]
    UnknownMaterial(String),
    /// No gas species of this name in the registry.
    #[error("unknown gas species `{0}`")]
    UnknownGas(String),
    /// The data are inconsistent with what the engine needs.
    #[error("bad industry data: {0}")]
    BadData(String),
    /// A save cannot be read or written.
    #[error("bad industry save: {0}")]
    Save(String),
}

/// Identity of a placed machine: monotonic, never reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MachineId(pub u64);

/// Index of a machine definition in the [`MachineRegistry`] (file order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MachineDefId(pub u16);

/// The state of one placed machine.
#[derive(Clone, Debug, PartialEq)]
pub struct Machine {
    /// Identity.
    pub id: MachineId,
    /// What it is.
    pub def_id: MachineDefId,
    /// Where it stands.
    pub pos_voxel: VoxelPos,
    /// Solids and liquids inside, in mg per material.
    pub solids_mg: BTreeMap<MaterialId, u64>,
    /// Gas inside, in µmol per species (indexed like the `GasRegistry`).
    pub gases_umol: Vec<u64>,
    /// Temperature of the chamber and its walls, in K.
    pub temp_k: f64,
    /// Whether the vessel has failed (it stays where it is and holds no gas).
    pub ruptured: bool,
    /// Electrical or shaft power handed to the machine this tick, in W.
    pub power_in_w: f64,
    /// Shaft power the machine gives out this tick, in W.
    pub power_out_w: f64,
    /// Whether the vent is open (the chamber releases gas above ambient pressure).
    pub vent_open: bool,
    /// The materials it was built of, in mg (given back by [`Factory::remove`]; empty for a
    /// machine that cost nothing).
    pub built_of: Vec<(MaterialId, u64)>,
    /// Its fire (kilns, furnaces and boilers).
    pub hearth: Hearth,
    /// Gas that left through the vent in the last step, in mol/s.
    pub vent_mol_s: f64,
    /// Of it, vapour of a liquid (steam).
    pub vent_steam_mol_s: f64,
    /// Heat fed to the firebox from outside without fuel, in W (clamped to the machine's `max_power_in_w`).
    pub firebox_w: f64,
    /// Electrical power an external tap on this machine's network asks for, in W (loads
    /// outside the factory, such as placed micro-components; set by
    /// [`Factory::set_power_tap_w`]).
    pub power_tap_w: f64,
    /// Of it, the power the network handed to the tap this tick, in W.
    pub power_exported_w: f64,
    /// Energy handed to the tap since the machine was placed, in J.
    pub exported_j: f64,
    /// Batches accumulated per process rule, in µbatches (rate limiter).
    pub(crate) credit_ubatch: Vec<u64>,
    /// Power the reactions that could run now would draw, in W.
    pub(crate) power_demand_w: f64,
    /// Shaft work taken in this tick, in J.
    pub(crate) shaft_j: f64,
}

impl Machine {
    /// Total solids and liquids inside, in mg.
    pub fn solid_total_mg(&self) -> u64 {
        self.solids_mg.values().sum()
    }

    /// Total gas inside, in µmol.
    pub fn gas_total_umol(&self) -> u64 {
        self.gases_umol.iter().sum()
    }

    /// Adds `mg` of a material (no books: callers book it).
    pub(crate) fn add_solid(&mut self, id: MaterialId, mg: u64) {
        if mg > 0 {
            *self.solids_mg.entry(id).or_insert(0) += mg;
        }
    }

    /// Removes `mg` of a material; the caller checked that it is there.
    pub(crate) fn remove_solid(&mut self, id: MaterialId, mg: u64) {
        if mg == 0 {
            return;
        }
        if let Some(e) = self.solids_mg.get_mut(&id) {
            *e = e.saturating_sub(mg);
            if *e == 0 {
                self.solids_mg.remove(&id);
            }
        }
    }
}

/// How a vessel failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuptureCause {
    /// The pressure went above the rating.
    Overpressure,
    /// The temperature went above the rating.
    Overtemperature,
}

/// A vessel failed: recorded on the handle, the chunk around it is woken.
#[derive(Clone, Debug, PartialEq)]
pub struct RuptureEvent {
    /// The machine.
    pub machine: MachineId,
    /// Its definition name.
    pub def_name: String,
    /// The step (tick count of the factory) at which it failed.
    pub tick: u64,
    /// Where it stood.
    pub pos_voxel: VoxelPos,
    /// Why.
    pub cause: RuptureCause,
    /// Pressure at the moment, in Pa.
    pub pressure_pa: f64,
    /// Temperature at the moment, in K.
    pub temp_k: f64,
    /// Gas released, in µmol (all species).
    pub released_umol: u64,
}

/// The data the engine reads, compiled once: species constants, rules with whole-unit amounts.
pub struct ChemTables {
    /// Settings.
    pub config: IndustryConfig,
    /// Materials.
    pub materials: Arc<MaterialRegistry>,
    /// Gas species.
    pub gases: Arc<GasRegistry>,
    /// Machine definitions.
    pub machine_registry: Arc<MachineRegistry>,
    pub(crate) defs: Vec<MachineDef>,
    pub(crate) gas_count: usize,
    pub(crate) molar_mass_g_mol: Vec<f64>,
    pub(crate) cp_j_molk: Vec<f64>,
    pub(crate) cv_j_molk: Vec<f64>,
    pub(crate) is_aerosol: Vec<bool>,
    pub(crate) o2: Option<usize>,
    pub(crate) specific_heat_j_kgk: Vec<f64>,
    pub(crate) processes: Vec<CompiledProcess>,
    pub(crate) combustions: Vec<CompiledCombustion>,
    pub(crate) liquids: Vec<Liquid>,
}

impl ChemTables {
    /// Compiles the registries.
    pub fn new(
        materials: Arc<MaterialRegistry>,
        gases: Arc<GasRegistry>,
        machine_registry: Arc<MachineRegistry>,
        reactions: &ReactionRegistry,
        config: IndustryConfig,
    ) -> Result<Self, ChemError> {
        let gas_count = gases.len();
        let mut molar_mass_g_mol = Vec::with_capacity(gas_count);
        let mut cp_j_molk = Vec::with_capacity(gas_count);
        let mut cv_j_molk = Vec::with_capacity(gas_count);
        let mut is_aerosol = Vec::with_capacity(gas_count);
        for (id, g) in gases.iter() {
            if id.index() != molar_mass_g_mol.len() {
                return Err(ChemError::BadData("gas ids are not dense".into()));
            }
            molar_mass_g_mol.push(f64::from(g.molar_mass_g_mol));
            cp_j_molk.push(f64::from(g.cp_j_molk));
            cv_j_molk.push(g.cv_j_molk());
            is_aerosol.push(g.kind == GasKind::Aerosol);
        }
        let mut specific_heat_j_kgk = vec![0.0; materials.len()];
        for (id, m) in materials.iter() {
            if let Some(slot) = specific_heat_j_kgk.get_mut(id.index()) {
                *slot = f64::from(m.thermal.specific_heat_j_kgk);
            }
        }
        let o2 = gases.id_of("O2").map(|g| g.index());
        let processes = compile_processes(reactions, &materials, &gases)?;
        let combustions = compile_combustions(reactions, &materials, &gases)?;
        let liquids = compile_liquids(&materials, &gases)?;
        let defs: Vec<MachineDef> = machine_registry.iter().cloned().collect();
        Ok(Self {
            config,
            materials,
            gases,
            machine_registry,
            defs,
            gas_count,
            molar_mass_g_mol,
            cp_j_molk,
            cv_j_molk,
            is_aerosol,
            o2,
            specific_heat_j_kgk,
            processes,
            combustions,
            liquids,
        })
    }

    /// The definition of a machine.
    pub fn def(&self, m: &Machine) -> &MachineDef {
        &self.defs[usize::from(m.def_id.0)]
    }

    /// Definition id of the machine called `name`.
    pub fn def_id_of(&self, name: &str) -> Option<MachineDefId> {
        self.defs
            .iter()
            .position(|d| d.name == name)
            .map(|i| MachineDefId(i as u16))
    }

    /// Whether the role has a firebox (heat from burning fuel or from a fire set by the player).
    pub(crate) fn has_firebox(role: MachineRole) -> bool {
        matches!(
            role,
            MachineRole::Kiln | MachineRole::Furnace | MachineRole::Boiler
        )
    }

    /// Gas that exerts a pressure in the chamber, in µmol (aerosols do not).
    pub fn pressure_umol(&self, m: &Machine) -> u64 {
        m.gases_umol
            .iter()
            .zip(&self.is_aerosol)
            .filter(|(_, aerosol)| !**aerosol)
            .map(|(n, _)| *n)
            .sum()
    }

    /// Pressure of the chamber in Pa: `P = n R T / V`.
    pub fn pressure_pa(&self, m: &Machine) -> f64 {
        let v = f64::from(self.def(m).chamber_volume_m3);
        self.pressure_umol(m) as f64 * 1.0e-6 * R_GAS * m.temp_k / v
    }

    /// Heat capacity of the chamber in J/K: walls, gas (at constant volume) and solids.
    pub fn heat_capacity_j_k(&self, m: &Machine) -> f64 {
        let mut c = f64::from(self.def(m).thermal_mass_j_k);
        for (s, n) in m.gases_umol.iter().enumerate() {
            c += *n as f64 * 1.0e-6 * self.cv_j_molk[s];
        }
        for (id, mg) in &m.solids_mg {
            c += *mg as f64 * 1.0e-6 * self.specific_heat_j_kgk[id.index()];
        }
        c
    }

    /// Mass of the gas of a chamber in kg.
    pub fn gas_mass_kg(&self, gases_umol: &[u64]) -> f64 {
        gases_umol
            .iter()
            .enumerate()
            .map(|(s, n)| *n as f64 * 1.0e-9 * self.molar_mass_g_mol[s])
            .sum()
    }

    /// Hydro cell of a voxel position (the cell the soot of a machine settles on).
    pub(crate) fn cell_of(pos: VoxelPos) -> (i32, i32) {
        (
            pos.0.x.div_euclid(CELL_VOXELS),
            pos.0.z.div_euclid(CELL_VOXELS),
        )
    }

    /// Takes `amounts` (µmol per species) out of the chamber: books them as vented, cools the
    /// remaining gas as a discharging vessel does (the gas leaves with its enthalpy `cp T`) and
    /// turns the aerosols into a soot deposit on the cell of the machine.
    pub(crate) fn release_gas(&self, m: &mut Machine, amounts: &[u64], books: &mut Books) {
        let c = self.heat_capacity_j_k(m);
        let (mut mcp, mut mcv) = (0.0, 0.0);
        for (s, a) in amounts.iter().enumerate() {
            mcp += *a as f64 * 1.0e-6 * self.cp_j_molk[s];
            mcv += *a as f64 * 1.0e-6 * self.cv_j_molk[s];
        }
        if c - mcv > 0.0 {
            m.temp_k = (m.temp_k * ((c - mcp) / (c - mcv)).clamp(0.5, 1.0)).max(MIN_TEMP_K);
        }
        let cell = Self::cell_of(m.pos_voxel);
        for (s, a) in amounts.iter().enumerate() {
            if *a == 0 {
                continue;
            }
            m.gases_umol[s] -= *a;
            self.book_vented(books, cell, s, *a);
        }
    }

    /// Books `umol` of species `s` as released to the atmosphere over `cell`; an aerosol settles
    /// there as soot.
    pub(crate) fn book_vented(&self, books: &mut Books, cell: (i32, i32), s: usize, umol: u64) {
        books.ledger.vented_umol[s] += u128::from(umol);
        if self.is_aerosol[s] {
            // 1 g/mol is exactly 1 µg per µmol.
            let ug = (umol as f64 * self.molar_mass_g_mol[s]).round() as u64;
            if ug > 0 {
                *books.deposits.entry(cell).or_insert(0) += ug;
                books.ledger.pollution_ug += u128::from(ug);
            }
        }
    }
}

/// What one step of the factory produced.
#[derive(Clone, Debug, Default)]
pub struct StepOutput {
    /// Vessels that failed during the step.
    pub ruptures: Vec<RuptureEvent>,
    /// Soot released during the step, per hydro cell, in µg.
    pub deposits: BTreeMap<(i32, i32), u64>,
}

/// The machines, their pipes and power links and their books: the engine without the scheduler.
pub struct Factory {
    tables: Arc<ChemTables>,
    machines: Vec<Machine>,
    pipes: Vec<PipeLink>,
    power: PowerGrid,
    books: Books,
    tick: u64,
    /// The next id: ids are never used again, not even those of removed machines.
    next_id: u64,
}

impl Factory {
    /// An empty factory.
    pub fn new(tables: Arc<ChemTables>) -> Self {
        let books = Books::new(tables.gas_count);
        Self {
            tables,
            machines: Vec::new(),
            pipes: Vec::new(),
            power: PowerGrid::default(),
            books,
            tick: 0,
            next_id: 0,
        }
    }

    /// The compiled tables.
    pub fn tables(&self) -> &Arc<ChemTables> {
        &self.tables
    }

    /// Replaces the compiled tables (hot reload of the data). The caller has checked that the
    /// machine definitions and the gas species are the same, so placed machines stay valid.
    pub fn set_tables(&mut self, tables: Arc<ChemTables>) {
        self.tables = tables;
    }

    /// The machines, in id order.
    pub fn machines(&self) -> &[Machine] {
        &self.machines
    }

    /// The pipe links, sorted.
    pub fn pipes(&self) -> &[PipeLink] {
        &self.pipes
    }

    /// The power links.
    pub fn power(&self) -> &PowerGrid {
        &self.power
    }

    /// The books.
    pub fn books(&self) -> &Books {
        &self.books
    }

    /// Steps executed so far.
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Index of a machine in [`Factory::machines`].
    pub fn index_of(&self, id: MachineId) -> Option<usize> {
        self.machines.binary_search_by_key(&id, |m| m.id).ok()
    }

    /// The machine with this id.
    pub fn machine(&self, id: MachineId) -> Option<&Machine> {
        self.index_of(id).map(|i| &self.machines[i])
    }

    /// The id the next machine placed by [`Factory::place`] gets.
    pub fn next_id(&self) -> MachineId {
        MachineId(self.next_id)
    }

    /// Places a machine with the next id.
    pub fn place(&mut self, def_id: MachineDefId, pos_voxel: VoxelPos) -> Option<MachineId> {
        let id = self.next_id();
        self.place_with_id(id, def_id, pos_voxel).then_some(id)
    }

    /// Places a machine with a given id (it must exceed every id so far: ids are monotonic).
    pub fn place_with_id(&mut self, id: MachineId, def_id: MachineDefId, pos: VoxelPos) -> bool {
        if usize::from(def_id.0) >= self.tables.defs.len() || id.0 < self.next_id {
            return false;
        }
        self.next_id = id.0 + 1;
        self.machines.push(Machine {
            id,
            def_id,
            pos_voxel: pos,
            solids_mg: BTreeMap::new(),
            gases_umol: vec![0; self.tables.gas_count],
            temp_k: self.tables.config.ambient_k,
            ruptured: false,
            power_in_w: 0.0,
            power_out_w: 0.0,
            vent_open: false,
            built_of: Vec::new(),
            hearth: Hearth::default(),
            vent_mol_s: 0.0,
            vent_steam_mol_s: 0.0,
            firebox_w: 0.0,
            power_tap_w: 0.0,
            power_exported_w: 0.0,
            exported_j: 0.0,
            credit_ubatch: vec![0; self.tables.processes.len()],
            power_demand_w: 0.0,
            shaft_j: 0.0,
        });
        true
    }

    /// Sets the state of a machine from a save and books what it holds as loaded.
    pub(crate) fn fill(&mut self, id: MachineId, set: impl FnOnce(&mut Machine)) {
        let Some(i) = self.index_of(id) else { return };
        set(&mut self.machines[i]);
        let m = &self.machines[i];
        let solids: Vec<_> = (m.solids_mg.iter().chain(&m.hearth.solids_mg))
            .map(|(id, mg)| (*id, *mg))
            .collect();
        for (gas, n) in m.gases_umol.iter().enumerate() {
            self.books.ledger.loaded_gas_umol[gas] += u128::from(*n);
        }
        for (material, mg) in solids {
            self.book_loaded(material, mg);
        }
    }

    /// Leaves out every id below `next_id`.
    pub(crate) fn skip_ids(&mut self, next_id: u64) {
        self.next_id = self.next_id.max(next_id);
    }

    /// Connects two machines with a pipe of conductance `c` in mol/(s Pa). Returns whether the
    /// link was made (both machines exist, they differ, `c` is positive and finite).
    pub fn connect_pipe(&mut self, a: MachineId, b: MachineId, c_mol_s_pa: f64) -> bool {
        let (Some(ia), Some(ib)) = (self.index_of(a), self.index_of(b)) else {
            return false;
        };
        if ia == ib || !(c_mol_s_pa.is_finite() && c_mol_s_pa > 0.0) {
            return false;
        }
        let (lo, hi) = (ia.min(ib), ia.max(ib));
        let link = PipeLink {
            a: self.machines[lo].id,
            b: self.machines[hi].id,
            conductance_mol_s_pa: c_mol_s_pa,
            ia: lo,
            ib: hi,
        };
        let at = self.pipes.partition_point(|p| (p.ia, p.ib) <= (lo, hi));
        self.pipes.insert(at, link);
        true
    }

    /// Connects two machines with a power link (shaft or wire). Returns whether it was made.
    pub fn connect_power(&mut self, a: MachineId, b: MachineId) -> bool {
        let (Some(ia), Some(ib)) = (self.index_of(a), self.index_of(b)) else {
            return false;
        };
        if ia == ib {
            return false;
        }
        self.power.connect(ia.min(ib), ia.max(ib));
        true
    }

    /// Takes the pipe and power links between two machines off. Returns whether there were any.
    pub fn disconnect(&mut self, a: MachineId, b: MachineId) -> bool {
        let (Some(ia), Some(ib)) = (self.index_of(a), self.index_of(b)) else {
            return false;
        };
        let (lo, hi) = (ia.min(ib), ia.max(ib));
        let before = self.pipes.len();
        self.pipes.retain(|p| (p.ia, p.ib) != (lo, hi));
        self.power.disconnect(lo, hi) || self.pipes.len() != before
    }

    /// Takes a machine apart: its links go, its gas escapes, and everything solid (the charge,
    /// the hearth and what it was built of) is returned, in mg per material.
    pub fn remove(&mut self, id: MachineId) -> Option<BTreeMap<MaterialId, u64>> {
        let i = self.index_of(id)?;
        let t = Arc::clone(&self.tables);
        let mut m = self.machines.remove(i);
        self.pipes.retain(|p| p.ia != i && p.ib != i);
        for p in &mut self.pipes {
            p.ia -= usize::from(p.ia > i);
            p.ib -= usize::from(p.ib > i);
        }
        self.power.remove_machine(i);
        let gas = m.gases_umol.clone();
        t.release_gas(&mut m, &gas, &mut self.books);
        let mut out = BTreeMap::new();
        for (material, mg) in m.solids_mg.into_iter().chain(m.hearth.solids_mg) {
            self.book_extracted(material, mg);
            *out.entry(material).or_insert(0) += mg;
        }
        // The walls are not in the books of the chambers.
        for (material, mg) in m.built_of {
            *out.entry(material).or_insert(0) += mg;
        }
        Some(out)
    }

    /// Notes what a machine was built of (for [`Factory::remove`]).
    pub fn set_built_of(&mut self, id: MachineId, parts: Vec<(MaterialId, u64)>) -> bool {
        self.index_of(id)
            .map(|i| self.machines[i].built_of = parts)
            .is_some()
    }

    /// Puts a charge in (chamber and hearth) and lights the fire if there is fuel. Returns
    /// whether it was done: nothing changes if the machine is gone or burst, or the fuel is none.
    pub fn charge(&mut self, id: MachineId, charge: &Charge) -> bool {
        let t = Arc::clone(&self.tables);
        let Some(i) = self.index_of(id).filter(|i| !self.machines[*i].ruptured) else {
            return false;
        };
        let has_fire = ChemTables::has_firebox(t.def(&self.machines[i]).role);
        let known = |id: MaterialId| id.index() < t.specific_heat_j_kgk.len();
        if !charge.chamber.iter().all(|c| known(c.0))
            || !charge.hearth.iter().all(|c| has_fire && t.is_fuel(c.0))
        {
            return false;
        }
        for (material, mg) in &charge.chamber {
            self.load_solid(id, *material, *mg);
        }
        for (material, mg) in &charge.hearth {
            self.machines[i].hearth.add(*material, *mg);
            self.book_loaded(*material, *mg);
        }
        self.set_lit(id, true);
        true
    }

    /// Lights the fire (it needs fuel) or puts it out; returns whether it burns now.
    pub fn set_lit(&mut self, id: MachineId, lit: bool) -> bool {
        let t = Arc::clone(&self.tables);
        let Some(i) = self.index_of(id) else {
            return false;
        };
        let m = &mut self.machines[i];
        m.hearth.lit = lit && !m.ruptured && t.hearth_fuel_mg(m) > 0;
        m.hearth.lit
    }

    /// Takes the finished products out of the chamber and the ash out of the hearth; returns
    /// exactly what was taken, in mg per material.
    pub fn collect(&mut self, id: MachineId) -> BTreeMap<MaterialId, u64> {
        let t = Arc::clone(&self.tables);
        let mut out = BTreeMap::new();
        let Some(i) = self.index_of(id) else {
            return out;
        };
        for (material, mg) in t.products_mg(&self.machines[i]) {
            *out.entry(material).or_insert(0) += self.extract_solid(id, material, mg);
        }
        for (material, mg) in t.ash_mg(&self.machines[i]) {
            let taken = self.machines[i].hearth.take(material, mg);
            self.book_extracted(material, taken);
            *out.entry(material).or_insert(0) += taken;
        }
        out
    }

    fn book_loaded(&mut self, material: MaterialId, mg: u64) {
        let books = &mut self.books.ledger.loaded_solid_mg;
        *books.entry(material).or_default() += u128::from(mg);
    }

    fn book_extracted(&mut self, material: MaterialId, mg: u64) {
        let books = &mut self.books.ledger.extracted_solid_mg;
        *books.entry(material).or_default() += u128::from(mg);
    }

    /// Puts solid (or liquid) matter into a machine. Returns whether it was done.
    pub fn load_solid(&mut self, id: MachineId, material: MaterialId, mg: u64) -> bool {
        let Some(i) = self.index_of(id) else {
            return false;
        };
        if material.index() >= self.tables.specific_heat_j_kgk.len() {
            return false;
        }
        self.machines[i].add_solid(material, mg);
        self.book_loaded(material, mg);
        true
    }

    /// Puts gas (at the temperature of the chamber) into a machine. Returns whether it was done.
    pub fn load_gas(&mut self, id: MachineId, gas: usize, umol: u64) -> bool {
        let Some(i) = self.index_of(id) else {
            return false;
        };
        if gas >= self.tables.gas_count {
            return false;
        }
        self.machines[i].gases_umol[gas] += umol;
        self.books.ledger.loaded_gas_umol[gas] += u128::from(umol);
        true
    }

    /// Takes up to `mg` of a material out of a machine; returns the amount taken.
    pub fn extract_solid(&mut self, id: MachineId, material: MaterialId, mg: u64) -> u64 {
        let Some(i) = self.index_of(id) else {
            return 0;
        };
        let have = self.machines[i]
            .solids_mg
            .get(&material)
            .copied()
            .unwrap_or(0);
        let take = have.min(mg);
        self.machines[i].remove_solid(material, take);
        self.book_extracted(material, take);
        take
    }

    /// Opens or closes the vent of a machine.
    pub fn set_vent(&mut self, id: MachineId, open: bool) -> bool {
        self.index_of(id)
            .map(|i| self.machines[i].vent_open = open)
            .is_some()
    }

    /// Sets the heat a firebox is fed, in W (clamped to the rating at every step).
    pub fn set_firebox_w(&mut self, id: MachineId, watts: f64) -> bool {
        self.index_of(id)
            .map(|i| self.machines[i].firebox_w = watts.max(0.0))
            .is_some()
    }

    /// Sets the power an external tap on the machine's power network asks for, in W (0 closes
    /// the tap). Taps are served first each step, from what the network's producers made.
    pub fn set_power_tap_w(&mut self, id: MachineId, watts: f64) -> bool {
        let w = if watts.is_finite() {
            watts.max(0.0)
        } else {
            0.0
        };
        self.index_of(id)
            .map(|i| self.machines[i].power_tap_w = w)
            .is_some()
    }

    /// Puts `joules` of heat into a machine from outside (a fire lit around it, preheating) and
    /// books them as external heat.
    pub fn add_heat_j(&mut self, id: MachineId, joules: f64) -> bool {
        let Some(i) = self.index_of(id) else {
            return false;
        };
        if !(joules.is_finite() && joules > 0.0) {
            return false;
        }
        let c = self.tables.heat_capacity_j_k(&self.machines[i]);
        self.machines[i].temp_k += joules / c;
        self.books.energy.external_heat_j += joules;
        true
    }

    /// Advances the factory by `dt_s` seconds: pipes, power networks, then every machine, then
    /// the rupture check.
    pub fn step(&mut self, dt_s: f64) -> StepOutput {
        self.tick += 1;
        let t = Arc::clone(&self.tables);
        pipe::step_pipes(&t, &mut self.machines, &self.pipes, dt_s);
        self.power
            .allocate(&t, &mut self.machines, &mut self.books, dt_s);
        for m in &mut self.machines {
            if !m.ruptured {
                step_machine(&t, m, &mut self.books, dt_s);
            }
        }
        let ruptures = pipe::check_ruptures(&t, &mut self.machines, &mut self.books, self.tick);
        StepOutput {
            ruptures,
            deposits: std::mem::take(&mut self.books.deposits),
        }
    }

    /// Violations of the exact books (empty when they close).
    pub fn invariants(&self) -> Vec<String> {
        let mut v = self.books.ledger.check(&self.machines);
        v.extend(self.books.energy.check());
        for m in &self.machines {
            if !(m.temp_k.is_finite() && m.temp_k >= MIN_TEMP_K) {
                v.push(format!("machine {} has temperature {} K", m.id.0, m.temp_k));
            }
            if m.ruptured && m.gas_total_umol() != 0 {
                v.push(format!("ruptured machine {} still holds gas", m.id.0));
            }
        }
        v
    }

    /// Hash of the whole state (machines, links, books), for determinism tests.
    pub fn state_hash(&self) -> u64 {
        fn mix(h: u64, x: u64) -> u64 {
            const K: u64 = 0x517c_c1b7_2722_0a95;
            (h.rotate_left(5) ^ x).wrapping_mul(K)
        }
        let mut h = mix(0, self.tick);
        for m in &self.machines {
            h = mix(h, m.id.0);
            h = mix(h, u64::from(m.def_id.0));
            h = mix(h, m.temp_k.to_bits());
            h = mix(h, u64::from(m.ruptured) | u64::from(m.vent_open) << 1);
            h = mix(h, m.power_in_w.to_bits());
            h = mix(h, m.power_out_w.to_bits());
            h = mix(h, m.exported_j.to_bits());
            h = mix(h, u64::from(m.hearth.lit));
            for (id, mg) in m.solids_mg.iter().chain(&m.hearth.solids_mg) {
                h = mix(h, id.index() as u64);
                h = mix(h, *mg);
            }
            for n in &m.gases_umol {
                h = mix(h, *n);
            }
            for c in &m.credit_ubatch {
                h = mix(h, *c);
            }
        }
        for p in &self.pipes {
            h = mix(h, p.a.0);
            h = mix(h, p.b.0);
        }
        let l = &self.books.ledger;
        for v in &l.vented_umol {
            h = mix(h, *v as u64);
        }
        h = mix(h, l.pollution_ug as u64);
        h = mix(h, self.books.energy.shaft_generated_j.to_bits());
        h
    }
}
