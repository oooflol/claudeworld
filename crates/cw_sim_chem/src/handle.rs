//! The thread-safe handle of the industry: a command queue in, a snapshot out.
//!
//! Commands are applied in order at the start of the next tick, so what the player does between
//! ticks never races the simulation. What moves mass between the player and a machine
//! ([`IndustryHandle::charge`], [`IndustryHandle::withdraw`], [`IndustryHandle::collect`],
//! [`IndustryHandle::remove`]) is done at once instead, between two ticks and after the queued
//! commands, and returns the exact masses. The snapshot is replaced at the end of a tick (every
//! `snapshot_every_ticks`) and shared as an `Arc`, so readers never block the tick for long.

use crate::charge::Charge;
use crate::ledger::{EnergyLedger, IndustryLedger};
use crate::machine::{ChemError, ChemTables, Factory, MachineDefId, MachineId, RuptureEvent};
use crate::save::IndustrySave;
use cw_core::coords::VoxelPos;
use cw_core::ids::MaterialId;
use cw_data::{MachineRegistry, ReactionRegistry};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// One machine as the interface sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct MachineSnapshot {
    /// Identity.
    pub id: MachineId,
    /// Definition index.
    pub def_id: MachineDefId,
    /// Definition name.
    pub def_name: String,
    /// Position.
    pub pos_voxel: VoxelPos,
    /// Temperature in K.
    pub temp_k: f64,
    /// Pressure of the chamber in Pa.
    pub pressure_pa: f64,
    /// Whether the vessel failed.
    pub ruptured: bool,
    /// Whether the vent is open.
    pub vent_open: bool,
    /// Power handed to the machine in W.
    pub power_in_w: f64,
    /// Shaft power it gives out in W.
    pub power_out_w: f64,
    /// Power handed to the external tap on it this tick, in W.
    pub power_exported_w: f64,
    /// Energy handed to that tap since the machine was placed, in J.
    pub exported_j: f64,
    /// Solids inside, in mg per material (sorted by material).
    pub solids_mg: Vec<(MaterialId, u64)>,
    /// Gas inside, in µmol per species.
    pub gases_umol: Vec<u64>,
    /// The fire burns or is banked.
    pub lit: bool,
    /// Heat of the fuel it burnt in the last step, in W.
    pub burn_w: f64,
    /// Fuel left in the hearth, in mg.
    pub fuel_mg: u64,
    /// Finished products in the chamber, in mg per material.
    pub products_mg: Vec<(MaterialId, u64)>,
    /// A process has its reactants in the chamber.
    pub charged: bool,
    /// Gas leaving through the vent, in mol/s.
    pub vent_mol_s: f64,
    /// Of it, steam.
    pub vent_steam_mol_s: f64,
    /// Total solids in mg.
    pub solid_total_mg: u64,
    /// Total gas in µmol.
    pub gas_total_umol: u64,
}

/// What the industry published at the end of a tick.
#[derive(Clone, Debug, Default)]
pub struct IndustrySnapshot {
    /// Steps the factory has executed.
    pub tick: u64,
    /// The machines, in id order.
    pub machines: Vec<MachineSnapshot>,
    /// Pipe links.
    pub pipe_links: usize,
    /// Power links.
    pub power_links: usize,
    /// The pipe links as machine id pairs (low, high), in link order (for drawing).
    pub pipes: Vec<(MachineId, MachineId)>,
    /// The power links as machine id pairs (low, high).
    pub power_pairs: Vec<(MachineId, MachineId)>,
    /// Every vessel that failed so far.
    pub ruptures: Vec<RuptureEvent>,
    /// The inventory books.
    pub ledger: IndustryLedger,
    /// The energy books.
    pub energy: EnergyLedger,
    /// Whether the books closed at the last check.
    pub ledger_ok: bool,
    /// The violations of the last check.
    pub violations: Vec<String>,
    /// Commands that named a machine or species that does not exist.
    pub commands_rejected: u64,
}

impl IndustrySnapshot {
    /// The snapshot of a machine.
    pub fn machine(&self, id: MachineId) -> Option<&MachineSnapshot> {
        self.machines
            .binary_search_by_key(&id, |m| m.id)
            .ok()
            .map(|i| &self.machines[i])
    }
}

/// An action of the player, applied at the start of the next tick.
#[derive(Clone, Debug)]
pub(crate) enum Command {
    Place {
        id: MachineId,
        def: MachineDefId,
        pos: VoxelPos,
        built_of: Vec<(MaterialId, u64)>,
    },
    ConnectPipe {
        a: MachineId,
        b: MachineId,
        conductance_mol_s_pa: f64,
    },
    ConnectPower {
        a: MachineId,
        b: MachineId,
    },
    Disconnect {
        a: MachineId,
        b: MachineId,
    },
    LoadSolid {
        id: MachineId,
        material: MaterialId,
        mg: u64,
    },
    LoadGas {
        id: MachineId,
        gas: usize,
        umol: u64,
    },
    ExtractSolid {
        id: MachineId,
        material: MaterialId,
        mg: u64,
    },
    SetVent {
        id: MachineId,
        open: bool,
    },
    SetFirebox {
        id: MachineId,
        watts: f64,
    },
    AddHeat {
        id: MachineId,
        joules: f64,
    },
    SetPowerTap {
        id: MachineId,
        watts: f64,
    },
}

impl Command {
    /// Applies the command; returns whether it was valid.
    pub(crate) fn apply(self, f: &mut Factory) -> bool {
        match self {
            Self::Place {
                id,
                def,
                pos,
                built_of,
            } => f.place_with_id(id, def, pos) && f.set_built_of(id, built_of),
            Self::Disconnect { a, b } => f.disconnect(a, b),
            Self::ConnectPipe {
                a,
                b,
                conductance_mol_s_pa,
            } => f.connect_pipe(a, b, conductance_mol_s_pa),
            Self::ConnectPower { a, b } => f.connect_power(a, b),
            Self::LoadSolid { id, material, mg } => f.load_solid(id, material, mg),
            Self::LoadGas { id, gas, umol } => f.load_gas(id, gas, umol),
            Self::ExtractSolid { id, material, mg } => {
                f.index_of(id).is_some() && {
                    f.extract_solid(id, material, mg);
                    true
                }
            }
            Self::SetVent { id, open } => f.set_vent(id, open),
            Self::SetFirebox { id, watts } => f.set_firebox_w(id, watts),
            Self::AddHeat { id, joules } => f.add_heat_j(id, joules),
            Self::SetPowerTap { id, watts } => f.set_power_tap_w(id, watts),
        }
    }
}

pub(crate) struct Shared {
    pub commands: Vec<Command>,
    pub next_id: u64,
    /// Commands that could not be carried out.
    pub commands_rejected: u64,
    pub snapshot: Arc<IndustrySnapshot>,
    /// The tables name lookups use (replaced at once by a reload).
    pub tables: Arc<ChemTables>,
    /// Reloaded tables the factory takes over at the start of the next tick.
    pub pending_tables: Option<Arc<ChemTables>>,
}

pub(crate) fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Thread-safe handle to the industry subsystem. Cheap to clone.
#[derive(Clone)]
pub struct IndustryHandle {
    shared: Arc<Mutex<Shared>>,
    factory: Arc<Mutex<Factory>>,
}

/// Locks the factory and brings it up to date with the reload and the commands that wait. Every
/// caller locks the factory before the shared state.
pub(crate) fn lock_current<'a>(
    factory: &'a Mutex<Factory>,
    shared: &Mutex<Shared>,
) -> MutexGuard<'a, Factory> {
    let mut f = factory.lock().unwrap_or_else(PoisonError::into_inner);
    let mut s = lock(shared);
    if let Some(t) = s.pending_tables.take() {
        f.set_tables(t);
    }
    for c in std::mem::take(&mut s.commands) {
        if !c.apply(&mut f) {
            s.commands_rejected += 1;
        }
    }
    drop(s);
    f
}

impl IndustryHandle {
    pub(crate) fn new(shared: Arc<Mutex<Shared>>, factory: Arc<Mutex<Factory>>) -> Self {
        Self { shared, factory }
    }

    fn current(&self) -> MutexGuard<'_, Factory> {
        lock_current(&self.factory, &self.shared)
    }

    /// The factory as a save, the commands that wait included.
    pub fn to_save(&self) -> IndustrySave {
        self.current().to_save()
    }

    /// Replaces the factory by a saved one (when a world is opened).
    pub fn restore(&self, save: &IndustrySave) -> Result<(), ChemError> {
        let mut f = self.current();
        *f = Factory::from_save(Arc::clone(f.tables()), save)?;
        lock(&self.shared).next_id = f.next_id().0;
        Ok(())
    }

    /// What a player who holds `have` of every material would put into machine `id` (see
    /// [`ChemTables::plan_charge`]).
    pub fn plan_charge(
        &self,
        id: MachineId,
        have: &dyn Fn(MaterialId) -> u64,
        prefer: Option<MaterialId>,
    ) -> Charge {
        let f = self.current();
        (f.machine(id)).map_or_else(Charge::default, |m| f.tables().plan_charge(m, have, prefer))
    }

    /// Puts `charge` in and lights the fire; returns whether the machine took it (all of it or
    /// nothing).
    pub fn charge(&self, id: MachineId, charge: &Charge) -> bool {
        self.current().charge(id, charge)
    }

    /// Lights the fire of a machine (it needs fuel) or puts it out; returns whether it burns now.
    pub fn set_lit(&self, id: MachineId, lit: bool) -> bool {
        self.current().set_lit(id, lit)
    }

    /// Takes up to `mg` of a material out of the chamber; returns the amount taken.
    pub fn withdraw(&self, id: MachineId, material: MaterialId, mg: u64) -> u64 {
        self.current().extract_solid(id, material, mg)
    }

    /// Takes the finished products and the ash out; returns what was taken, in mg.
    pub fn collect(&self, id: MachineId) -> BTreeMap<MaterialId, u64> {
        self.current().collect(id)
    }

    /// Takes a machine apart; returns everything solid in it and what it was built of, in mg
    /// (`None`: there is no such machine).
    pub fn remove(&self, id: MachineId) -> Option<BTreeMap<MaterialId, u64>> {
        self.current().remove(id)
    }

    fn tables(&self) -> Arc<ChemTables> {
        Arc::clone(&lock(&self.shared).tables)
    }

    /// The machine definitions in use (new ones after a [`Self::reload`]).
    pub fn machines(&self) -> Arc<MachineRegistry> {
        Arc::clone(&lock(&self.shared).tables.machine_registry)
    }

    /// Hot reload: compiles new machine definitions and reactions against the same materials,
    /// gases and settings, and hands them to the factory for the next tick. Placed machines keep
    /// their state. The machine names must be the same, in the same order, as before (placed
    /// machines refer to them by index); otherwise nothing changes and the error says why.
    pub fn reload(
        &self,
        machines: Arc<MachineRegistry>,
        reactions: &ReactionRegistry,
    ) -> Result<(), ChemError> {
        let old = self.tables();
        let names_old = old.defs.iter().map(|d| d.name.as_str());
        let names_new = machines.iter().map(|d| d.name.as_str());
        if !names_old.eq(names_new) {
            return Err(ChemError::BadData(
                "the machine names or their order changed; restart to apply".into(),
            ));
        }
        let new = Arc::new(ChemTables::new(
            Arc::clone(&old.materials),
            Arc::clone(&old.gases),
            machines,
            reactions,
            old.config.clone(),
        )?);
        let mut s = lock(&self.shared);
        s.tables = Arc::clone(&new);
        s.pending_tables = Some(new);
        Ok(())
    }

    fn push(&self, c: Command) {
        lock(&self.shared).commands.push(c);
    }

    /// The statistics of the last published tick.
    pub fn snapshot(&self) -> Arc<IndustrySnapshot> {
        Arc::clone(&lock(&self.shared).snapshot)
    }

    /// Id of a material by name.
    pub fn material_id(&self, name: &str) -> Result<MaterialId, ChemError> {
        self.tables()
            .materials
            .id_of(name)
            .ok_or_else(|| ChemError::UnknownMaterial(name.to_owned()))
    }

    /// Index of a gas species by name.
    pub fn gas_index(&self, name: &str) -> Result<usize, ChemError> {
        self.tables()
            .gases
            .id_of(name)
            .map(|g| g.index())
            .ok_or_else(|| ChemError::UnknownGas(name.to_owned()))
    }

    /// Places a machine of the definition `def_name`; the id is final at once, the machine
    /// exists from the next tick on.
    pub fn place_machine(
        &self,
        def_name: &str,
        pos_voxel: VoxelPos,
    ) -> Result<MachineId, ChemError> {
        self.place_built(def_name, pos_voxel, Vec::new())
    }

    /// Places a machine built of these masses (mg), which [`IndustryHandle::remove`] gives back.
    pub fn place_built(
        &self,
        def_name: &str,
        pos_voxel: VoxelPos,
        built_of: Vec<(MaterialId, u64)>,
    ) -> Result<MachineId, ChemError> {
        let def = self
            .tables()
            .def_id_of(def_name)
            .ok_or_else(|| ChemError::UnknownMachine(def_name.to_owned()))?;
        let mut s = lock(&self.shared);
        let id = MachineId(s.next_id);
        s.next_id += 1;
        s.commands.push(Command::Place {
            id,
            def,
            pos: pos_voxel,
            built_of,
        });
        Ok(id)
    }

    /// Joins two machines with a pipe of conductance `conductance_mol_s_pa` in mol/(s Pa).
    pub fn connect_pipe(&self, a: MachineId, b: MachineId, conductance_mol_s_pa: f64) {
        self.push(Command::ConnectPipe {
            a,
            b,
            conductance_mol_s_pa,
        });
    }

    /// Joins two machines with a power link (a shaft or a wire).
    pub fn connect_power(&self, a: MachineId, b: MachineId) {
        self.push(Command::ConnectPower { a, b });
    }

    /// Takes the pipe and power links between two machines off.
    pub fn disconnect(&self, a: MachineId, b: MachineId) {
        self.push(Command::Disconnect { a, b });
    }

    /// Puts `mg` of a solid or liquid material into a machine.
    pub fn load_solid(&self, id: MachineId, material: MaterialId, mg: u64) {
        self.push(Command::LoadSolid { id, material, mg });
    }

    /// Puts `umol` of a gas species (index) into a machine.
    pub fn load_gas(&self, id: MachineId, gas: usize, umol: u64) {
        self.push(Command::LoadGas { id, gas, umol });
    }

    /// Takes up to `mg` of a material out of a machine (the amount shows in the ledger).
    pub fn extract_solid(&self, id: MachineId, material: MaterialId, mg: u64) {
        self.push(Command::ExtractSolid { id, material, mg });
    }

    /// Opens or closes the vent of a machine.
    pub fn set_vent(&self, id: MachineId, open: bool) {
        self.push(Command::SetVent { id, open });
    }

    /// Sets the heat fed to a firebox in W (limited by the machine's rating).
    pub fn set_firebox_w(&self, id: MachineId, watts: f64) {
        self.push(Command::SetFirebox { id, watts });
    }

    /// Sets the power an external tap on the network of machine `id` asks for, in W (0 closes
    /// it). Each tick the tap is served first from what the network's producers made; the
    /// snapshot reports what it got (`power_exported_w`, cumulative `exported_j`).
    pub fn set_power_tap_w(&self, id: MachineId, watts: f64) {
        self.push(Command::SetPowerTap { id, watts });
    }

    /// Puts `joules` of heat into a machine from outside (preheating, a fire around it).
    pub fn add_heat_j(&self, id: MachineId, joules: f64) {
        self.push(Command::AddHeat { id, joules });
    }
}
