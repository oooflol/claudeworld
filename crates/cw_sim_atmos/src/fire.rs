//! Fire (ADR 0005, M5 task C): burning voxels on the CPU, driven by the reactions of the data.
//!
//! The rules read the data and name no material and no species:
//!
//! - a voxel of a material that a reaction burns **ignites** when one of its faces touches a gas
//!   voxel whose cell is above the ignition temperature of the reaction and holds enough of the
//!   oxidiser ([`Fire::ignite_scan`]);
//! - a burning voxel **burns** at a rate per exposed face area (`kg/m2/s`, from the reaction as a
//!   function of the oxidiser fraction and the temperature of the cell at that face), takes the
//!   reactants from the cells it touches and gives them the products and the heat as per-cell
//!   source terms ([`Fire::burn`]), applied once per tick by the atmosphere;
//! - when its fuel is used up the voxel turns into the solid product of the reaction.
//!
//! Spread, starvation and going out are not coded: the cell next to a fire is heated by it and
//! ignites its fuel; a cell that is out of oxidiser has a burn rate of 0 and the voxels in it
//! go out.
//!
//! # State of a burning voxel
//!
//! - voxel `state` bit 3 ([`BURNING_STATE_BIT`]): the voxel burns. The renderer reads it (flames,
//!   emissive glow); nothing else uses the `state` of fuel;
//! - voxel `aux`: whole burn steps consumed, 0 to 254 (a voxel has 255, like the fill steps of a
//!   liquid), written when the number changes;
//! - on the CPU (this module), the sparse set `burning` in the order of the voxel coordinates:
//!   the progress in micro steps (4096 per step, so a slow burn is not lost to rounding) and the
//!   fraction of a micro step carried to the next tick. The fraction and the micro steps are not
//!   saved (a reload restores the whole steps from `aux`); the set itself is not rebuilt from the
//!   voxels after a reload (documented limit).
//!
//! # Exact books
//!
//! The amount of a reactant or product released by a voxel up to progress `C` (micro steps of
//! `TOTAL_MICRO`) is `floor(C * N_s / TOTAL_MICRO)` with `N_s` the whole micromoles of the species
//! in the whole voxel. What a tick releases is the difference of two such values, so the amounts
//! telescope: a voxel that is used up has released exactly `N_s`, whatever the tick sizes. The
//! element inventory of a voxel of fuel is *defined* as the atoms of the products less the atoms
//! of the oxidiser (an integer per element), so the burning conserves every element exactly;
//! at load it is checked against the ultimate analysis (`elements`) of the fuel material.

use crate::gas::{GasTables, SLOTS};
use crate::plume::{CONVECTIVE_FRACTION, Placed, Plume, PlumeEnv, PlumeStats, Source};
use crate::units::{CELL_VOXELS, TICK_DT_S};
use cw_core::coords::{BrickPos, VoxelPos};
use cw_core::ids::MaterialId;
use cw_data::{GasKind, GasRegistry, MaterialRegistry, Reaction, ReactionRegistry};
use cw_voxel::{Brick, Voxel, VoxelWorld};
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};

/// Bit of the voxel `state` that marks a burning voxel (the renderer reads it; defined in
/// `cw_voxel`, which the renderer depends on).
pub use cw_voxel::BURNING_STATE_BIT;
/// Burn steps of a voxel: the `aux` of a burning voxel counts the steps consumed.
pub const BURN_STEPS: u32 = 255;
/// Micro steps per burn step (the resolution of the progress on the CPU).
pub const MICRO_PER_STEP: u32 = 4096;
/// Micro steps of a whole voxel.
pub const TOTAL_MICRO: u32 = BURN_STEPS * MICRO_PER_STEP;
/// Area of one voxel face in m2.
const FACE_AREA_M2: f64 = 0.01;
/// Share of the oxidiser in a cell that fire may take in one tick (the rest is the margin
/// against the flow that moved it since the state was read).
const OXIDISER_SHARE: f64 = 0.5;
/// Micromoles kept back of the budget of a cell (rounding of the shares between faces).
const OXIDISER_MARGIN_UMOL: f64 = 16.0;
/// Weights of the faces of a voxel are integers out of this (2^20).
const WEIGHT_ONE: u64 = 1 << 20;
/// Most cells a tick of fire probes (the readback of their state is the one-tick latency of the
/// coupling).
pub const MAX_PROBES: usize = 60_000;
/// Ticks a burning voxel may stay without oxidiser before it goes out (the flame is out but
/// the char glows: it burns again as soon as air returns). 5 s.
const STARVE_TICKS: u16 = 100;
/// Ticks the cells of a fire that went out are still probed, so that fuel next to gas that is
/// still hot lights again when air returns. 20 s.
const EMBER_TICKS: u64 = 400;
/// Cells above a burning cell that are probed for the ignition of fuel in the plume.
const PROBE_UP_CELLS: i32 = 2;
/// The six face neighbours.
const DIRS: [[i32; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

/// Why the fire tables could not be built.
#[derive(Debug, thiserror::Error)]
pub enum FireError {
    /// The reaction data does not fit the species or the fuel.
    #[error("reaction `{reaction}`: {message}")]
    Data {
        /// Name of the reaction.
        reaction: String,
        /// What is wrong.
        message: String,
    },
}

/// One reaction as the rules use it: the amounts of a whole voxel in whole micromoles.
#[derive(Clone, Debug)]
pub struct ReactionTable {
    /// The data.
    pub reaction: Reaction,
    /// Material index of the fuel.
    pub fuel: usize,
    /// The material a used-up voxel becomes.
    pub residue: MaterialId,
    /// Mass of a voxel of the fuel in kg.
    pub voxel_mass_kg: f64,
    /// Slot of the oxidiser.
    pub oxidiser: usize,
    /// Gas consumed by a whole voxel: species slot and micromoles.
    pub reactants: Vec<(usize, u64)>,
    /// Gas released by a whole voxel: species slot and micromoles.
    pub products: Vec<(usize, u64)>,
    /// Oxidiser consumed by a whole voxel, in micromoles.
    pub oxidiser_umol: u64,
    /// Heat released by a whole voxel in mJ.
    pub heat_mj: u64,
    /// Atoms of each element (order of [`FireTables::elements`]) in a whole voxel of the fuel, in
    /// micromoles of atoms: the atoms of the products less those of the reactants.
    pub fuel_atoms_umol: Vec<u64>,
}

/// Everything fire needs to know, derived from the registries.
#[derive(Clone, Debug)]
pub struct FireTables {
    /// Symbols of the elements of the gas species, in the order of the element ledger.
    pub elements: Vec<String>,
    /// Atoms of each element in one molecule of each species slot: `[element][slot]`.
    pub atoms: Vec<[u32; SLOTS]>,
    /// The reactions.
    pub reactions: Vec<ReactionTable>,
    /// Reaction of a material index (`u16::MAX` for none).
    by_fuel: Vec<u16>,
    /// Material indices that are gas.
    gas: Vec<bool>,
    /// `cv` of the species in J/(mol K).
    cv_j_molk: [f64; SLOTS],
    /// Species that exert a pressure (the oxidiser fraction is taken over them).
    pressure: [bool; SLOTS],
    /// Lowest ignition temperature of any reaction in K.
    pub min_ignition_k: f32,
}

impl FireTables {
    /// Builds the tables. Fails when a reaction names a species the cell cannot hold or when the
    /// fuel's element inventory (from the products) disagrees with its analysis by more than 2 %.
    pub fn new(
        reactions: &ReactionRegistry,
        gases: &GasRegistry,
        materials: &MaterialRegistry,
        tables: &GasTables,
    ) -> Result<Self, FireError> {
        let mut elements: Vec<String> = gases
            .iter()
            .flat_map(|(_, g)| g.formula.iter().map(|(e, _)| e.clone()))
            .collect();
        elements.sort();
        elements.dedup();
        let atoms: Vec<[u32; SLOTS]> = elements
            .iter()
            .map(|e| {
                let mut a = [0u32; SLOTS];
                for (id, g) in gases.iter() {
                    a[id.index()] = g.element_count(e);
                }
                a
            })
            .collect();
        let mut gas = vec![false; materials.len()];
        for (id, m) in materials.iter() {
            gas[id.index()] = m.phase == cw_data::Phase::Gas;
        }
        let mut by_fuel = vec![u16::MAX; materials.len()];
        let mut tabs = Vec::new();
        for r in reactions.iter() {
            let bad = |message: String| FireError::Data {
                reaction: r.name.clone(),
                message,
            };
            let fuel_id = materials
                .id_of(&r.fuel)
                .ok_or_else(|| bad("unknown fuel".into()))?;
            let fuel = materials
                .get(fuel_id)
                .ok_or_else(|| bad("unknown fuel".into()))?;
            let residue = materials
                .id_of(&r.solid_products[0].0)
                .ok_or_else(|| bad("unknown solid product".into()))?;
            let voxel_mass_kg = f64::from(fuel.density_kg_m3) * 1.0e-3;
            let slot = |name: &str| {
                gases
                    .id_of(name)
                    .map(|id| id.index())
                    .ok_or_else(|| bad(format!("unknown species `{name}`")))
            };
            let umol =
                |mol_per_kg: f32| (f64::from(mol_per_kg) * voxel_mass_kg * 1.0e6).round() as u64;
            let reactants = r
                .gas_reactants
                .iter()
                .map(|(n, m)| Ok((slot(n)?, umol(*m))))
                .collect::<Result<Vec<_>, FireError>>()?;
            let products = r
                .gas_products
                .iter()
                .map(|(n, m)| Ok((slot(n)?, umol(*m))))
                .collect::<Result<Vec<_>, FireError>>()?;
            let mut fuel_atoms_umol = Vec::new();
            for (k, e) in elements.iter().enumerate() {
                let out: u64 = products
                    .iter()
                    .map(|&(s, n)| n * u64::from(atoms[k][s]))
                    .sum();
                let inn: u64 = reactants
                    .iter()
                    .map(|&(s, n)| n * u64::from(atoms[k][s]))
                    .sum();
                let Some(fuel_atoms) = out.checked_sub(inn) else {
                    return Err(bad(format!("{e} atoms are consumed more than released")));
                };
                let analysis = fuel
                    .elements
                    .iter()
                    .filter(|(name, _)| name == e)
                    .map(|(_, f)| f64::from(*f))
                    .sum::<f64>()
                    * voxel_mass_kg
                    / (cw_data::atomic_mass_g_mol(e).unwrap_or(f64::INFINITY) * 1.0e-3)
                    * 1.0e6;
                let scale = analysis.max(fuel_atoms as f64);
                if scale > 0.0 && (analysis - fuel_atoms as f64).abs() / scale > 0.02 {
                    return Err(bad(format!(
                        "element {e}: the products say {fuel_atoms} umol of atoms in a voxel, the analysis of `{}` says {analysis:.0}",
                        r.fuel
                    )));
                }
                fuel_atoms_umol.push(fuel_atoms);
            }
            let oxidiser = slot(&r.oxidiser)?;
            if by_fuel[fuel_id.index()] != u16::MAX {
                return Err(bad("two reactions burn the same material".into()));
            }
            by_fuel[fuel_id.index()] = tabs.len() as u16;
            tabs.push(ReactionTable {
                reaction: r.clone(),
                fuel: fuel_id.index(),
                residue,
                voxel_mass_kg,
                oxidiser,
                oxidiser_umol: reactants
                    .iter()
                    .find(|(s, _)| *s == oxidiser)
                    .map_or(0, |r| r.1),
                reactants,
                products,
                heat_mj: (f64::from(r.heat_of_reaction_j_kg) * voxel_mass_kg * 1.0e3).round()
                    as u64,
                fuel_atoms_umol,
            });
        }
        let mut pressure = [false; SLOTS];
        for (id, g) in gases.iter() {
            pressure[id.index()] = g.kind == GasKind::Gas;
        }
        let min_ignition_k = tabs
            .iter()
            .map(|t| t.reaction.ignition_temperature_k)
            .fold(f32::INFINITY, f32::min);
        Ok(Self {
            elements,
            atoms,
            reactions: tabs,
            by_fuel,
            gas,
            cv_j_molk: tables.cv_j_molk,
            pressure,
            min_ignition_k,
        })
    }

    /// The reaction that burns a voxel of the material index.
    fn reaction_of(&self, material_index: usize) -> Option<usize> {
        self.by_fuel
            .get(material_index)
            .copied()
            .filter(|&r| r != u16::MAX)
            .map(usize::from)
    }

    fn is_gas(&self, v: Voxel) -> bool {
        self.gas.get(v.material().index()).copied().unwrap_or(false)
    }

    /// Atoms of each element in amounts of the species (in micromoles of species), as micromoles
    /// of atoms.
    pub fn element_umol(&self, moles: &[u64; SLOTS]) -> Vec<u128> {
        self.atoms
            .iter()
            .map(|a| {
                (0..SLOTS)
                    .map(|s| u128::from(a[s]) * u128::from(moles[s]))
                    .sum()
            })
            .collect()
    }

    /// The amount released by a voxel of `total_umol` (whole micromoles) at progress `micro`.
    fn released(total_umol: u64, micro: u32) -> u64 {
        total_umol * u64::from(micro) / u64::from(TOTAL_MICRO)
    }
}

/// Reads voxels with the chunk of the last read at hand (a burning voxel and its neighbours
/// are nearly always in one chunk).
struct Reader<'a> {
    world: &'a VoxelWorld,
    cp: cw_core::coords::ChunkPos,
    slot: Option<&'a cw_voxel::ChunkSlot>,
}

impl<'a> Reader<'a> {
    fn new(world: &'a VoxelWorld) -> Self {
        Self {
            world,
            cp: cw_core::coords::ChunkPos::new(i32::MIN, 0, 0),
            slot: None,
        }
    }

    fn get(&mut self, p: [i32; 3]) -> Voxel {
        let v = voxel_pos(p);
        if !self.world.bounds().contains(v) {
            return Voxel::AIR;
        }
        let cp = v.chunk();
        if cp != self.cp {
            self.cp = cp;
            self.slot = self.world.slot(cp);
        }
        match self.slot {
            Some(cw_voxel::ChunkSlot::Mixed(c)) => c.get(v.local_in_chunk()),
            Some(cw_voxel::ChunkSlot::Uniform(u)) => *u,
            None => Voxel::AIR,
        }
    }
}

/// What fire knows of one cell: its gas as the GPU read it back.
#[derive(Clone, Copy, Debug)]
pub struct CellView {
    /// Absolute cell coordinates.
    pub cell: [i32; 3],
    /// Slot in the window.
    pub slot: u32,
    /// Gas voxels of the cell.
    pub gas_voxels: u32,
    /// Amounts in micromoles.
    pub moles: [u32; SLOTS],
    /// Temperature of the gas in K.
    pub temperature_k: f32,
    /// Amount of the species that exert a pressure, in micromoles.
    pub ngas_umol: u64,
    /// Whether fire may use the cell this tick (it holds gas and nothing else writes to it).
    pub usable: bool,
}

impl CellView {
    /// Builds the view from a cell's state; `cv` are the heat capacities of the species.
    pub fn new(
        tables: &FireTables,
        cell: [i32; 3],
        slot: u32,
        gas_voxels: u32,
        moles: [u32; SLOTS],
        energy_mj: u32,
    ) -> Self {
        let mut cv_total = 0.0;
        let mut ngas = 0u64;
        for (s, &n) in moles.iter().enumerate() {
            cv_total += f64::from(n) * 1.0e-6 * tables.cv_j_molk[s];
            if tables.pressure[s] {
                ngas += u64::from(n);
            }
        }
        let t = if cv_total > 0.0 {
            f64::from(energy_mj) * 1.0e-3 / cv_total
        } else {
            0.0
        };
        Self {
            cell,
            slot,
            gas_voxels,
            moles,
            temperature_k: t as f32,
            ngas_umol: ngas,
            usable: false,
        }
    }

    /// Mole fraction of a species slot among the species that exert a pressure.
    pub fn fraction(&self, slot: usize) -> f32 {
        if self.ngas_umol == 0 {
            0.0
        } else {
            (f64::from(self.moles[slot]) / self.ngas_umol as f64) as f32
        }
    }
}

/// The cells of the last readback, in the order they were asked for.
#[derive(Clone, Debug, Default)]
pub struct CellViews {
    list: Vec<CellView>,
    index: FxHashMap<[i32; 3], u32>,
}

impl CellViews {
    /// Builds the set from a list of views.
    pub fn new(list: Vec<CellView>) -> Self {
        let index = list
            .iter()
            .enumerate()
            .map(|(i, v)| (v.cell, i as u32))
            .collect();
        Self { list, index }
    }

    /// The view of a cell.
    pub fn get(&self, cell: [i32; 3]) -> Option<&CellView> {
        self.index.get(&cell).map(|&i| &self.list[i as usize])
    }

    /// The views in order.
    pub fn iter(&self) -> impl Iterator<Item = &CellView> {
        self.list.iter()
    }

    /// Marks every view usable or not with `f`.
    pub fn mark_usable(&mut self, mut f: impl FnMut(&CellView) -> bool) {
        for v in &mut self.list {
            v.usable = f(v);
        }
    }

    /// Number of views.
    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// Whether there are no views.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
}

/// A source term for one cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellDelta {
    /// Absolute cell coordinates.
    pub cell: [i32; 3],
    /// Signed change of the amounts in micromoles.
    pub delta_umol: [i32; SLOTS],
    /// Signed change of the gas energy in mJ.
    pub energy_mj: i32,
}

/// A burning voxel.
#[derive(Clone, Copy, Debug)]
struct Burning {
    reaction: u16,
    /// Progress in micro steps of the whole voxel.
    consumed_micro: u32,
    /// Fraction of a micro step to add at the next tick.
    carry: f32,
    /// Ticks in a row without oxidiser at any exposed face.
    starved: u16,
}

/// Cumulative books of fire: what it released and took, in micromoles per species slot, and
/// counters.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FireBooks {
    /// Gas released into the cells.
    pub released_umol: [u64; SLOTS],
    /// Gas taken from the cells.
    pub consumed_umol: [u64; SLOTS],
    /// Heat released in J.
    pub heat_j: f64,
    /// Fuel burnt in kg.
    pub fuel_kg: f64,
    /// Voxels used up.
    pub burnt_voxels: u64,
    /// Voxels that ignited.
    pub ignitions: u64,
    /// Voxels that went out with fuel left (starved).
    pub extinguished: u64,
    /// Atoms of each element in the fuel burnt so far (partial voxels included), micromoles.
    pub fuel_atoms_umol: Vec<u128>,
}

/// What one tick of burning produced.
#[derive(Clone, Debug, Default)]
pub struct BurnOutput {
    /// Source terms per cell, in the order of the cell coordinates.
    pub deltas: Vec<CellDelta>,
    /// Fuel burnt in this tick in kg.
    pub fuel_kg: f64,
    /// Heat released in this tick in J.
    pub heat_j: f64,
    /// What the plume did this tick.
    pub plume: PlumeStats,
    /// CPU time of the plume in ms.
    pub plume_ms: f64,
}

/// Burning voxels.
pub struct Fire {
    tables: FireTables,
    burning: BTreeMap<[i32; 3], Burning>,
    /// Burning voxels per cell, to know when the probe list changes.
    per_cell: BTreeMap<[i32; 3], u32>,
    probes: Vec<[i32; 3]>,
    probes_stale: bool,
    /// Cells whose fire went out, with the tick until which they are still probed.
    embers: BTreeMap<[i32; 3], u64>,
    tick: u64,
    books: FireBooks,
    /// Voxels waiting to be lit by the tool (absolute voxel coordinates, radius in voxels).
    ignition_requests: Vec<([i32; 3], i32)>,
    /// The plumes of the cell columns with fire.
    plume: Plume,
}

/// Accumulator of the source terms of one cell.
#[derive(Default)]
struct Acc {
    /// Reactants taken (negative micromoles).
    delta: [i64; SLOTS],
    /// Products released (micromoles).
    prod: [i64; SLOTS],
    /// Heat of the reaction in mJ.
    heat_mj: f64,
    /// Sensible energy of the reactants taken (negative) in mJ.
    sens_react_mj: f64,
    /// Sensible energy of the products at the temperature of the cell in mJ.
    sens_prod_mj: f64,
    /// Oxidiser taken from the cell so far in this tick, in micromoles.
    o2_taken: f64,
}

fn cell_of_voxel(p: [i32; 3]) -> [i32; 3] {
    p.map(|v| v.div_euclid(CELL_VOXELS))
}

fn voxel_pos(p: [i32; 3]) -> VoxelPos {
    VoxelPos::new(p[0], p[1], p[2])
}

impl Fire {
    /// Creates the fire with no burning voxel.
    pub fn new(tables: FireTables) -> Self {
        let elements = tables.elements.len();
        Self {
            tables,
            burning: BTreeMap::new(),
            per_cell: BTreeMap::new(),
            probes: Vec::new(),
            probes_stale: false,
            embers: BTreeMap::new(),
            tick: 0,
            books: FireBooks {
                fuel_atoms_umol: vec![0; elements],
                ..FireBooks::default()
            },
            ignition_requests: Vec::new(),
            plume: Plume::default(),
        }
    }

    /// The plumes of the columns with fire.
    pub fn plume(&self) -> &Plume {
        &self.plume
    }

    /// The tables.
    pub fn tables(&self) -> &FireTables {
        &self.tables
    }

    /// Cumulative books.
    pub fn books(&self) -> &FireBooks {
        &self.books
    }

    /// Burning voxels.
    pub fn burning_voxels(&self) -> usize {
        self.burning.len()
    }

    /// Burning voxels in the order of their coordinates (tests and statistics).
    pub fn burning_positions(&self) -> impl Iterator<Item = [i32; 3]> + '_ {
        self.burning.keys().copied()
    }

    /// Burning voxels per cell (cells with fire).
    pub fn burning_cells(&self) -> usize {
        self.per_cell.len()
    }

    /// Progress of every burning voxel as (voxel, micro steps): for the element inventory of the
    /// fuel that is still in the world.
    pub fn progress(&self) -> impl Iterator<Item = ([i32; 3], usize, u32)> + '_ {
        self.burning
            .iter()
            .map(|(p, b)| (*p, usize::from(b.reaction), b.consumed_micro))
    }

    /// Asks to light the fuel within `radius_voxels` of the voxel (the debug tool).
    pub fn request_ignition(&mut self, centre: [i32; 3], radius_voxels: i32) {
        self.ignition_requests.push((centre, radius_voxels));
    }

    fn add_burning(&mut self, p: [i32; 3], b: Burning) {
        if self.burning.insert(p, b).is_none() {
            let count = self.per_cell.entry(cell_of_voxel(p)).or_insert(0);
            if *count == 0 {
                self.probes_stale = true;
                self.embers.remove(&cell_of_voxel(p));
            }
            *count += 1;
        }
    }

    fn remove_burning(&mut self, p: [i32; 3]) {
        if self.burning.remove(&p).is_some() {
            let cell = cell_of_voxel(p);
            if let Some(count) = self.per_cell.get_mut(&cell) {
                *count -= 1;
                if *count == 0 {
                    self.per_cell.remove(&cell);
                    self.embers.insert(cell, self.tick + EMBER_TICKS);
                    self.probes_stale = true;
                }
            }
        }
    }

    /// The cells whose state the GPU reads back at the end of the tick: every cell with burning
    /// voxels, its neighbours (the faces of its voxels look into them, and fuel there may
    /// ignite) and the cells above (the plume), in the order of their coordinates. Rebuilt only
    /// when a cell gains or loses its fire.
    pub fn probe_cells(&mut self) -> &[[i32; 3]] {
        if self.probes_stale {
            let mut set: BTreeSet<[i32; 3]> = BTreeSet::new();
            for c in self.per_cell.keys().chain(self.embers.keys()) {
                for dx in -1..=1 {
                    for dz in -1..=1 {
                        for dy in -1..=PROBE_UP_CELLS {
                            set.insert([c[0] + dx, c[1] + dy, c[2] + dz]);
                        }
                    }
                }
            }
            self.probes = set.into_iter().take(MAX_PROBES).collect();
            self.probes_stale = false;
        }
        &self.probes
    }

    /// Whether the tool asked to light something.
    pub fn ignition_pending(&self) -> bool {
        !self.ignition_requests.is_empty()
    }

    /// Whether anything is burning or waits to be lit.
    pub fn active(&self) -> bool {
        !self.burning.is_empty() || !self.embers.is_empty() || !self.ignition_requests.is_empty()
    }

    /// One tick of burning: every burning voxel takes the reactants from the cells it touches
    /// and gives them the products and the heat. `views` hold the state of the cells as of the
    /// last readback; cells that are not `usable` are left alone (the voxel waits).
    pub fn burn(
        &mut self,
        world: &mut VoxelWorld,
        views: &CellViews,
        plume_env: Option<&PlumeEnv>,
    ) -> BurnOutput {
        let mut out = BurnOutput::default();
        self.tick += 1;
        let now = self.tick;
        let before = self.embers.len();
        self.embers.retain(|_, until| *until > now);
        if self.embers.len() != before {
            self.probes_stale = true;
        }
        if self.burning.is_empty() {
            self.plume.clear();
            return out;
        }
        let dt = TICK_DT_S;
        let Self {
            tables,
            burning,
            books,
            ..
        } = &mut *self;
        let tables = &*tables;
        // Per cell: the index of its accumulator.
        let mut index: FxHashMap<[i32; 3], u32> = FxHashMap::default();
        let mut acc: Vec<([i32; 3], Acc)> = Vec::new();
        let mut finished: Vec<([i32; 3], bool)> = Vec::new();
        let mut edits: Vec<([i32; 3], Voxel)> = Vec::new();
        {
            let mut reader = Reader::new(world);
            // The last cell looked up: most faces of a voxel look into the cell it is in.
            let mut last: ([i32; 3], usize, Option<&CellView>, f64) =
                ([i32::MIN; 3], usize::MAX, None, 0.0);
            for (&p, b) in burning.iter_mut() {
                let reaction = usize::from(b.reaction);
                let table = &tables.reactions[reaction];
                let voxel = reader.get(p);
                if tables.reaction_of(voxel.material().index()) != Some(reaction)
                    || voxel.state() & BURNING_STATE_BIT == 0
                {
                    // The voxel was removed or replaced.
                    finished.push((p, false));
                    continue;
                }
                // The faces: the gas voxels it touches and the cells they are in.
                let mut faces: [([i32; 3], f64); 6] = [([0; 3], 0.0); 6];
                let mut n_faces = 0usize;
                let mut waiting = false;
                for d in DIRS {
                    let q = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
                    if !tables.is_gas(reader.get(q)) {
                        continue;
                    }
                    let cell = cell_of_voxel(q);
                    if last.0 != cell || last.1 != reaction {
                        let view = views.get(cell);
                        let rate = view.map_or(0.0, |v| {
                            f64::from(
                                table
                                    .reaction
                                    .burn_rate_at(v.fraction(table.oxidiser), v.temperature_k),
                            )
                        });
                        last = (cell, reaction, view, rate);
                    }
                    match last.2 {
                        Some(view) if view.usable => {
                            let rate = last.3;
                            if rate > 0.0 {
                                faces[n_faces] = (cell, rate);
                                n_faces += 1;
                            }
                        }
                        _ => waiting = true,
                    }
                }
                if n_faces == 0 {
                    if !waiting {
                        // No gas to burn in (buried, or every face is out of oxidiser): it goes
                        // out after a while.
                        b.starved += 1;
                        if b.starved >= STARVE_TICKS {
                            finished.push((p, true));
                        }
                    }
                    continue;
                }
                b.starved = 0;
                // Faces in the same cell share their share.
                let mut cells: [([i32; 3], f64); 6] = [([0; 3], 0.0); 6];
                let mut n_cells = 0usize;
                let mut total_rate = 0.0;
                for &(cell, rate) in &faces[..n_faces] {
                    total_rate += rate;
                    match cells[..n_cells].iter_mut().find(|c| c.0 == cell) {
                        Some(c) => c.1 += rate,
                        None => {
                            cells[n_cells] = (cell, rate);
                            n_cells += 1;
                        }
                    }
                }
                let real = total_rate * FACE_AREA_M2 * dt / table.voxel_mass_kg
                    * f64::from(TOTAL_MICRO)
                    + f64::from(b.carry);
                let step = real.floor().min(f64::from(TOTAL_MICRO - b.consumed_micro));
                // Integer weights of the cells.
                let mut weights = [0u64; 6];
                let mut weight_sum = 0u64;
                for i in 0..n_cells {
                    weights[i] = if n_cells == 1 {
                        WEIGHT_ONE
                    } else {
                        ((cells[i].1 / total_rate) * WEIGHT_ONE as f64).round() as u64
                    };
                    weight_sum += weights[i];
                }
                if weight_sum == 0 {
                    continue;
                }
                // The oxidiser each cell can give.
                let mut scale = 1.0f64;
                for i in 0..n_cells {
                    let Some(view) = views.get(cells[i].0) else {
                        continue;
                    };
                    let want =
                        step * (weights[i] as f64 / weight_sum as f64) * table.oxidiser_umol as f64
                            / f64::from(TOTAL_MICRO)
                            + 2.0;
                    let granted = index
                        .get(&cells[i].0)
                        .map_or(0.0, |&k| acc[k as usize].1.o2_taken);
                    let have = f64::from(view.moles[table.oxidiser]) * OXIDISER_SHARE
                        - OXIDISER_MARGIN_UMOL
                        - granted;
                    if want > have {
                        scale = scale.min((have / want).max(0.0));
                    }
                }
                let micro = (step * scale).floor() as u32;
                b.carry = (real - real.floor()) as f32;
                if micro == 0 {
                    continue;
                }
                let from = b.consumed_micro;
                let to = from + micro;
                // What this step releases, per species, shared among the cells.
                let heat_mj = FireTables::released(table.heat_mj, to)
                    - FireTables::released(table.heat_mj, from);
                let mut share_cells: [[i64; SLOTS]; 6] = [[0; SLOTS]; 6];
                let mut share_prod: [[i64; SLOTS]; 6] = [[0; SLOTS]; 6];
                let mut share_heat: [u64; 6] = [0; 6];
                // `total` split among the cells by weight, the last cell gets the rest.
                let split = |total: u64, i: usize, given: u64| -> u64 {
                    if i + 1 == n_cells {
                        total - given
                    } else {
                        total * weights[i] / weight_sum
                    }
                };
                for &(s, n) in &table.reactants {
                    let d = FireTables::released(n, to) - FireTables::released(n, from);
                    let mut given = 0;
                    for (i, row) in share_cells.iter_mut().enumerate().take(n_cells) {
                        let part = split(d, i, given);
                        given += part;
                        row[s] -= part as i64;
                    }
                    books.consumed_umol[s] += d;
                }
                for &(s, n) in &table.products {
                    let d = FireTables::released(n, to) - FireTables::released(n, from);
                    let mut given = 0;
                    for (i, row) in share_prod.iter_mut().enumerate().take(n_cells) {
                        let part = split(d, i, given);
                        given += part;
                        row[s] += part as i64;
                    }
                    books.released_umol[s] += d;
                }
                let mut given = 0;
                for (i, h) in share_heat.iter_mut().enumerate().take(n_cells) {
                    let part = split(heat_mj, i, given);
                    given += part;
                    *h = part;
                }
                for i in 0..n_cells {
                    let cell = cells[i].0;
                    let Some(view) = views.get(cell) else {
                        continue;
                    };
                    let k = *index.entry(cell).or_insert_with(|| {
                        acc.push((cell, Acc::default()));
                        (acc.len() - 1) as u32
                    }) as usize;
                    let a = &mut acc[k].1;
                    let mut sens_react = 0.0;
                    let mut sens_prod = 0.0;
                    for s in 0..SLOTS {
                        a.delta[s] += share_cells[i][s];
                        a.prod[s] += share_prod[i][s];
                        sens_react += share_cells[i][s] as f64 * tables.cv_j_molk[s];
                        sens_prod += share_prod[i][s] as f64 * tables.cv_j_molk[s];
                    }
                    // Products and reactants are at the temperature of the cell: their sensible
                    // energy comes and goes with them; the heat of the reaction is added on top.
                    let kelvin_mj = f64::from(view.temperature_k) * 1.0e-3;
                    a.heat_mj += share_heat[i] as f64;
                    a.sens_react_mj += sens_react * kelvin_mj;
                    a.sens_prod_mj += sens_prod * kelvin_mj;
                    a.o2_taken += (-share_cells[i][table.oxidiser]).max(0) as f64;
                }
                let mass = f64::from(micro) / f64::from(TOTAL_MICRO) * table.voxel_mass_kg;
                let heat_j = heat_mj as f64 * 1.0e-3;
                books.fuel_kg += mass;
                books.heat_j += heat_j;
                out.fuel_kg += mass;
                out.heat_j += heat_j;
                for (k, a) in table.fuel_atoms_umol.iter().enumerate() {
                    books.fuel_atoms_umol[k] +=
                        u128::from(FireTables::released(*a, to) - FireTables::released(*a, from));
                }
                b.consumed_micro = to;
                if to >= TOTAL_MICRO {
                    edits.push((p, Voxel::from_material(table.residue)));
                    books.burnt_voxels += 1;
                    finished.push((p, false));
                } else if from / MICRO_PER_STEP != to / MICRO_PER_STEP {
                    edits.push((p, voxel.with_aux((to / MICRO_PER_STEP) as u8)));
                }
            }
        }
        for (p, v) in edits {
            world.set(voxel_pos(p), v);
        }
        for (p, starved) in finished {
            if starved {
                self.books.extinguished += 1;
                let v = world.get(voxel_pos(p));
                if v.state() & BURNING_STATE_BIT != 0 {
                    world.set(voxel_pos(p), v.with_state(v.state() & !BURNING_STATE_BIT));
                }
            }
            self.remove_burning(p);
        }
        acc.sort_unstable_by_key(|(cell, _)| *cell);
        // The plume takes the products and the convective heat of the cells it reaches and
        // places them along the column above them.
        let plume_started = std::time::Instant::now();
        let mut moved = vec![false; acc.len()];
        let mut placed: &[Placed] = &[];
        if let Some(env) = plume_env {
            let mut sources: Vec<Source> = acc
                .iter()
                .map(|(cell, a)| Source {
                    cell: *cell,
                    prod: a.prod,
                    heat_mj: a.heat_mj,
                    sens_prod_mj: a.sens_prod_mj,
                    moved: false,
                })
                .collect();
            let (p, stats) = self.plume.distribute(env, now, &mut sources);
            placed = p;
            out.plume = stats;
            for (m, s) in moved.iter_mut().zip(&sources) {
                *m = s.moved;
            }
        }
        // One row per cell: its own source term, then the plume's, merged by cell.
        let mut rows: Vec<([i32; 3], [i64; SLOTS], i64)> =
            Vec::with_capacity(acc.len() + placed.len());
        // The radiative share of the heat that the plume left (see `RADIATIVE_VIEW_FACTORS`).
        let mut radiant: Vec<([i32; 3], i64)> = Vec::new();
        for ((cell, a), &moved) in acc.iter().zip(&moved) {
            let mut delta = a.delta;
            let energy = if moved {
                radiant.push((
                    *cell,
                    ((1.0 - CONVECTIVE_FRACTION) * a.heat_mj).round() as i64,
                ));
                a.sens_react_mj
            } else {
                for (d, &p) in delta.iter_mut().zip(&a.prod) {
                    *d += p;
                }
                a.sens_react_mj + a.heat_mj + a.sens_prod_mj
            };
            rows.push((*cell, delta, energy.round() as i64));
        }
        rows.extend(placed.iter().map(|p| (p.cell, p.delta, p.energy_mj)));
        // Flame radiation heats the fuel around the flame (the way fire spreads along a surface),
        // not the air of the cell it burns in: each of the six faces of the cell sees one sixth of
        // the radiation; a face towards a cell that holds fuel gives its sixth to the gas of that
        // cell (where the ignition looks), and the rest, towards air, stays in the cell.
        if let Some(env) = plume_env {
            for (cell, rad) in radiant {
                let mut targets: [[i32; 3]; 6] = [[0; 3]; 6];
                let mut n_targets = 0usize;
                for d in DIRS {
                    let n = [cell[0] + d[0], cell[1] + d[1], cell[2] + d[2]];
                    if env.writable(n) && Self::cell_has_fuel(&self.tables, world, n) {
                        targets[n_targets] = n;
                        n_targets += 1;
                    }
                }
                let mut kept = rad;
                if n_targets > 0 {
                    let part = rad / n_targets as i64;
                    for &n in &targets[..n_targets] {
                        rows.push((n, [0; SLOTS], part));
                        kept -= part;
                    }
                }
                rows.push((cell, [0; SLOTS], kept));
            }
        } else {
            debug_assert!(radiant.is_empty());
        }
        let mut order: Vec<(u64, u32)> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                // Packs the cell into one word (21 bits per axis) in the order of its coordinates.
                let key =
                    r.0.iter()
                        .fold(0u64, |k, &c| (k << 21) | (i64::from(c) + (1 << 20)) as u64);
                (key, i as u32)
            })
            .collect();
        order.sort_unstable();
        let clamp32 = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let mut k = 0;
        while k < order.len() {
            let key = order[k].0;
            let cell = rows[order[k].1 as usize].0;
            let mut delta = [0i64; SLOTS];
            let mut energy = 0i64;
            while k < order.len() && order[k].0 == key {
                let row = &rows[order[k].1 as usize];
                for (d, &v) in delta.iter_mut().zip(&row.1) {
                    *d += v;
                }
                energy += row.2;
                k += 1;
            }
            out.deltas.push(CellDelta {
                cell,
                delta_umol: delta.map(clamp32),
                energy_mj: clamp32(energy),
            });
        }
        out.plume_ms = plume_started.elapsed().as_secs_f64() * 1.0e3;
        out
    }

    /// Whether the brick of a cell holds a material that some reaction burns.
    fn cell_has_fuel(tables: &FireTables, world: &mut VoxelWorld, cell: [i32; 3]) -> bool {
        let brick = world.brick(BrickPos::new(cell[0], cell[1], cell[2]));
        match &*brick {
            Brick::Uniform(v) => tables.reaction_of(v.material().index()).is_some(),
            Brick::Palette(p) => p
                .entries()
                .iter()
                .any(|v| tables.reaction_of(v.material().index()).is_some()),
            Brick::Dense(_) => true,
        }
    }

    /// Lights fuel: voxels that the tool asked for, and fuel whose faces touch hot gas with
    /// enough oxidiser. Returns the voxels that ignited.
    pub fn ignite_scan(&mut self, world: &mut VoxelWorld, views: &CellViews) -> usize {
        let before = self.burning.len();
        for (centre, radius) in std::mem::take(&mut self.ignition_requests) {
            for dz in -radius..=radius {
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        if dx * dx + dy * dy + dz * dz > radius * radius {
                            continue;
                        }
                        self.light(world, [centre[0] + dx, centre[1] + dy, centre[2] + dz]);
                    }
                }
            }
        }
        // Hot cells: above the ignition temperature of some reaction and with its oxidiser.
        let mut hot: BTreeSet<[i32; 3]> = BTreeSet::new();
        for v in views.iter().filter(|v| v.usable) {
            if v.temperature_k >= self.tables.min_ignition_k {
                hot.insert(v.cell);
            }
        }
        if !hot.is_empty() {
            let mut bricks: BTreeSet<[i32; 3]> = BTreeSet::new();
            for c in &hot {
                bricks.insert(*c);
                for d in DIRS {
                    bricks.insert([c[0] + d[0], c[1] + d[1], c[2] + d[2]]);
                }
            }
            for cell in bricks {
                self.ignite_brick(world, views, cell);
            }
        }
        self.burning.len() - before
    }

    /// Lights one voxel if it is fuel and not burning (no check of the gas around it).
    fn light(&mut self, world: &mut VoxelWorld, p: [i32; 3]) -> bool {
        let v = world.get(voxel_pos(p));
        let Some(r) = self.tables.reaction_of(v.material().index()) else {
            return false;
        };
        if v.state() & BURNING_STATE_BIT != 0 || self.burning.contains_key(&p) {
            return false;
        }
        // At least one face must touch gas.
        let exposed = DIRS.iter().any(|d| {
            self.tables
                .is_gas(world.get(voxel_pos([p[0] + d[0], p[1] + d[1], p[2] + d[2]])))
        });
        if !exposed {
            return false;
        }
        if !world.set(voxel_pos(p), v.with_state(v.state() | BURNING_STATE_BIT)) {
            return false;
        }
        self.books.ignitions += 1;
        self.add_burning(
            p,
            Burning {
                reaction: r as u16,
                consumed_micro: u32::from(v.aux()) * MICRO_PER_STEP,
                carry: 0.0,
                starved: 0,
            },
        );
        true
    }

    fn ignite_brick(&mut self, world: &mut VoxelWorld, views: &CellViews, cell: [i32; 3]) {
        let candidates: Vec<[i32; 3]> = {
            let brick = world.brick(BrickPos::new(cell[0], cell[1], cell[2]));
            let has_fuel = match &*brick {
                Brick::Uniform(v) => self.tables.reaction_of(v.material().index()).is_some(),
                Brick::Palette(p) => p
                    .entries()
                    .iter()
                    .any(|v| self.tables.reaction_of(v.material().index()).is_some()),
                Brick::Dense(_) => true,
            };
            if !has_fuel {
                return;
            }
            let base = cell.map(|c| c * CELL_VOXELS);
            brick
                .iter()
                .filter(|(_, v)| {
                    v.state() & BURNING_STATE_BIT == 0
                        && self.tables.reaction_of(v.material().index()).is_some()
                })
                .map(|(l, _)| {
                    [
                        base[0] + l.x as i32,
                        base[1] + l.y as i32,
                        base[2] + l.z as i32,
                    ]
                })
                .collect()
        };
        for p in candidates {
            let v = world.get(voxel_pos(p));
            let Some(r) = self.tables.reaction_of(v.material().index()) else {
                continue;
            };
            let reaction = &self.tables.reactions[r].reaction;
            let hot = DIRS.iter().any(|d| {
                let q = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
                if !self.tables.is_gas(world.get(voxel_pos(q))) {
                    return false;
                }
                views.get(cell_of_voxel(q)).is_some_and(|view| {
                    view.usable
                        && view.temperature_k >= reaction.ignition_temperature_k
                        && view.fraction(self.tables.reactions[r].oxidiser)
                            >= reaction.min_oxidiser_fraction
                })
            });
            if hot {
                self.light(world, p);
            }
        }
    }
}
