//! The plant population layer: biomass per species in every hydro column, growing, competing,
//! spreading and dying at game time, with every milligram accounted for.
//!
//! # Representation
//!
//! The layer is sparse: a column exists only where soil was created (a seed landed, a patch was
//! planted, a test added it). Columns are spread over `period_ticks` *slices* by a hash of their
//! cell; the subsystem updates one slice per tick, so a column is updated once per period with
//! `dt` = a period of game time, and no tick has a spike. Columns live in `BTreeMap`s: iteration
//! order never depends on hashing.
//!
//! A [`Stand`] holds the biomass of one species in one column in integer milligrams and the
//! carbon, nitrogen, phosphorus and potassium it contains in integer micrograms (its
//! `living_ug`). Growth moves those micrograms from the available soil pool (N, P, K) and from
//! the air (C, booked as `co2_in`); death moves them to the column's organic litter; seeding
//! moves them from the parent stand to the child stand. See [`crate::soil`] for the ledger.
//!
//! # Growth
//!
//! `dB = B * dt * r_max * f_temp * f_moisture * f_light * f_npk * (1 - B / B_max)` with `dt` in
//! game days. `f_light` follows Beer-Lambert shading by the leaf area of all taller species in
//! the column. `f_npk` is a Liebig minimum of Michaelis-Menten terms on the available pools and
//! the realised growth is also capped by what the soil actually holds.

use crate::config::PlantsConfig;
use crate::soil::{C, ELEMENTS, N, NutrientLedger, SoilColumn, SoilRates, Totals};
use cw_core::rng::Pcg32;
use cw_data::{CELL_AREA_M2, PlantRegistry, SpeciesId};
use cw_sim::SoilMoisture;
use cw_sim::climate::block_of_cell;
use std::collections::BTreeMap;
use std::sync::Arc;

#[path = "materialize.rs"]
mod materialize;
pub use materialize::MaterializeStats;
#[path = "harvest.rs"]
mod harvest;
pub use harvest::{HarvestedPart, MAX_HARVEST_RADIUS_M, UnderstoryHarvest};

/// A hydro column: absolute cell coordinates `(x, z)`, 0.4 m wide.
pub type Cell = (i32, i32);
/// Voxel columns along one side of a cell.
pub const CELL_VOXELS: i32 = 4;
/// Largest root cohesion a column can have, live and dead roots together, in Pa (M7a task D:
/// root reinforcement of forest soil is 1.5 to 15 kPa [Schmidt et al. 2001]).
pub const ROOT_COHESION_CEILING_PA: f32 = 20_000.0;
/// Milli-pascals per pascal (the roots of a column are kept in integers).
const MPA_PER_PA: f64 = 1000.0;
/// Nanolitres in one hydro unit of water (1.6e-7 m^3 = 0.16 mL).
pub const NL_PER_HU: u64 = 160_000;

/// Where plants may live. The default is everywhere; the app narrows it to ground that can hold
/// them.
pub trait Habitat: Send + Sync {
    /// Whether a seed that lands in `cell` may establish there.
    fn is_habitable(&self, cell: Cell) -> bool;
}

/// How the soil water of a column is known.
#[derive(Clone, Copy)]
pub enum Moisture<'a> {
    /// The same saturation everywhere.
    Uniform(f32),
    /// A field (the hydro window); a column without data is dry.
    Field(&'a dyn SoilMoisture),
}

impl Moisture<'_> {
    /// Saturation of the soil under `cell`, 0 to 1.
    pub fn at(&self, cell: Cell) -> f64 {
        match self {
            Self::Uniform(s) => f64::from(*s),
            Self::Field(f) => f64::from(
                f.saturation_at_voxel(
                    cell.0 * CELL_VOXELS + CELL_VOXELS / 2,
                    cell.1 * CELL_VOXELS + CELL_VOXELS / 2,
                )
                .unwrap_or(0.0),
            ),
        }
    }
}

/// What the plants feel during one update.
#[derive(Clone, Copy)]
pub struct Environment<'a> {
    /// Air temperature in K.
    pub temperature_k: f64,
    /// Share of the open-sky light above the tallest canopy, 0 to 1.
    pub light: f32,
    /// Soil saturation.
    pub moisture: Moisture<'a>,
}

/// Most species that establish by natural seeding in one column.
pub const MAX_STANDS_PER_CELL: usize = 6;

/// The biomass of one species in one column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stand {
    /// The species.
    pub species: SpeciesId,
    /// Dry biomass in milligrams.
    pub biomass_mg: u64,
    /// Mass-weighted age in updates of the layer.
    pub age_updates: u32,
    /// Carbon, nitrogen, phosphorus and potassium in the living tissue, in micrograms.
    pub living_ug: [u64; ELEMENTS],
    /// Fractions of a microgram (in thousandths) not yet charged to the soil, per element.
    elem_rem_milli_ug: [u32; ELEMENTS],
    /// Fractional milligrams (in micrograms) of growth not yet realised.
    grow_acc_ug: u32,
    /// Fractional milligrams (in micrograms) of loss not yet realised.
    loss_acc_ug: u32,
    /// Materialisation stage, 0 (no voxels) to 3 (see [`crate::materialize`]).
    pub(crate) stage: u8,
    /// Height of the ground voxel under the anchor column of a shrub or tree, once found.
    pub(crate) anchor_y: Option<i32>,
    /// The voxels of this stand that stand in the world.
    pub(crate) placed: Vec<Placed>,
    /// Plan voxels that were chopped, burned or blocked: never placed again.
    pub(crate) lost: Vec<u32>,
    /// Plan voxels that burned (a subset of `lost`).
    pub(crate) burned: u32,
    /// Picked fruit: plan index and the biomass at which it grows back.
    pub(crate) pending_fruit: Vec<(u32, u64)>,
    /// The plant is drawn by something else (a hand-built scene): no voxels are placed for it.
    pub(crate) no_voxels: bool,
}

/// A voxel of a stand that was placed in the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    /// Index into the species plan.
    pub(crate) idx: u32,
    /// Voxel coordinates.
    pub pos: [i32; 3],
    /// Biomass this voxel accounts for, in milligrams.
    pub mass_mg: u64,
}

impl Stand {
    fn new(species: SpeciesId) -> Self {
        Self {
            species,
            biomass_mg: 0,
            age_updates: 0,
            living_ug: [0; ELEMENTS],
            elem_rem_milli_ug: [0; ELEMENTS],
            grow_acc_ug: 0,
            loss_acc_ug: 0,
            stage: 0,
            anchor_y: None,
            placed: Vec::new(),
            lost: Vec::new(),
            burned: 0,
            pending_fruit: Vec::new(),
            no_voxels: false,
        }
    }

    /// Materialisation stage: 0 when no voxel stands, up to 3.
    pub fn stage(&self) -> u8 {
        self.stage
    }

    /// The voxels of this stand that stand in the world.
    pub fn placed(&self) -> &[Placed] {
        &self.placed
    }

    /// Biomass the standing voxels account for, in milligrams.
    pub fn placed_mass_mg(&self) -> u64 {
        self.placed.iter().map(|p| p.mass_mg).sum()
    }
}

/// One hydro column: its soil and the stands that grow on it, tallest species first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Column {
    /// Nutrient stocks.
    pub soil: SoilColumn,
    /// Stands, ordered by canopy height (tallest first), then species id.
    pub stands: Vec<Stand>,
    /// Transpired water not yet a whole hydro unit, nanolitres.
    water_rem_nl: u64,
    /// Cohesion of the living roots at the last update, milli-pascals.
    live_root_mpa: u32,
    /// Cohesion of the roots of plants that died or were removed, milli-pascals, decaying.
    dead_root_mpa: u32,
    /// Depth of the deepest roots the column has had, in steps of [`crate::DEPTH_STEP_M`].
    root_depth_q: u8,
    /// Industrial pollution (soot) lying on the column, micrograms; washes out over game days.
    /// It is a stress, not a nutrient: it is outside the C, N, P, K ledger.
    soot_ug: u64,
}

impl Column {
    /// Cohesion the roots add to the soil of the column in Pa, live and dead roots together
    /// (as of the last update of the column).
    pub fn root_cohesion_pa(&self) -> f32 {
        let total = u64::from(self.live_root_mpa) + u64::from(self.dead_root_mpa);
        ((total as f64 / MPA_PER_PA) as f32).min(ROOT_COHESION_CEILING_PA)
    }

    /// The part of [`Column::root_cohesion_pa`] that belongs to dead roots, in Pa.
    pub fn dead_root_cohesion_pa(&self) -> f32 {
        (f64::from(self.dead_root_mpa) / MPA_PER_PA) as f32
    }

    /// Depth of the roots in m.
    pub fn root_depth_m(&self) -> f32 {
        f32::from(self.root_depth_q) * crate::roots::DEPTH_STEP_M
    }

    /// The stand of `species`, if any.
    pub fn stand(&self, species: SpeciesId) -> Option<&Stand> {
        self.stands.iter().find(|s| s.species == species)
    }
}

/// Water the plants drew, in integers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaterLedger {
    /// Everything booked, in nanolitres (exact: litres per kg of growth times the growth).
    pub booked_nl: u128,
    /// Whole hydro units (1.6e-7 m^3) transpired.
    pub transpired_hu: u64,
    /// Hydro units handed to the climate (or released to the open air with none attached).
    pub released_hu: u64,
}

#[derive(Default)]
struct Books {
    ledger: NutrientLedger,
    water: WaterLedger,
    /// Transpired hydro units per climate block that were not released yet.
    pending_hu: BTreeMap<(i32, i32), u64>,
    /// The quantised roots of the columns, as last updated (see `update_roots`).
    roots: crate::roots::RootStore,
}

struct SpeciesCache {
    ppm: [u64; ELEMENTS],
    nl_per_mg: u64,
    bmax_mg: f64,
    seed_mg: u64,
    edible_ppm: u64,
    height_m: f32,
    root_max_mpa: f64,
    root_depth_q: u8,
}

struct Params {
    registry: Arc<PlantRegistry>,
    species: Vec<SpeciesCache>,
    rates: SoilRates,
    dt_days: f64,
    period: u64,
    k_ext: f64,
    stress_gain: f64,
    /// Pollution burden of a column below which there is no stress, micrograms.
    soot_threshold_ug: f64,
    /// Burden above the threshold at which the stress is complete, micrograms.
    soot_tolerance_ug: f64,
    /// Share of the burden left after one update (washout).
    soot_decay_factor: f64,
    maturity: f64,
    /// Share of the dead-root cohesion left after one update.
    root_decay_factor: f64,
}

impl Params {
    fn new(registry: Arc<PlantRegistry>, cfg: &PlantsConfig) -> Self {
        let soil = registry.soil();
        let dt_days = cfg.dt_days();
        let species = registry
            .species()
            .iter()
            .map(|s| {
                let ppm = s.element_ppm();
                SpeciesCache {
                    ppm: [
                        u64::from(ppm[0]),
                        u64::from(ppm[1]),
                        u64::from(ppm[2]),
                        u64::from(ppm[3]),
                    ],
                    nl_per_mg: s.transpiration_nl_per_mg(),
                    bmax_mg: s.max_biomass_mg_per_cell(),
                    seed_mg: (f64::from(s.seed_biomass_kg) * 1.0e6).round() as u64,
                    edible_ppm: s.edible_ppm(),
                    height_m: s.canopy_height_m,
                    root_max_mpa: f64::from(s.root_cohesion_max_pa) * MPA_PER_PA,
                    root_depth_q: (s.root_depth_m / crate::roots::DEPTH_STEP_M)
                        .round()
                        .clamp(0.0, 255.0) as u8,
                }
            })
            .collect();
        Self {
            rates: SoilRates::new(soil, dt_days),
            k_ext: f64::from(soil.light_extinction),
            stress_gain: f64::from(soil.stress_mortality_gain),
            soot_threshold_ug: f64::from(soil.pollution.threshold_g_m2) * CELL_AREA_M2 * 1.0e6,
            soot_tolerance_ug: f64::from(soil.pollution.tolerance_g_m2) * CELL_AREA_M2 * 1.0e6,
            soot_decay_factor: (-dt_days / f64::from(soil.pollution.washout_days)).exp(),
            maturity: f64::from(soil.maturity_fraction),
            root_decay_factor: (-dt_days / f64::from(soil.root_decay_days)).exp(),
            species,
            registry,
            dt_days,
            period: u64::from(cfg.period_ticks.max(1)),
        }
    }
}

/// What one slice update saw, for the statistics of the app (summed over the slices of a period).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SliceStats {
    /// Columns updated.
    pub columns: u64,
    /// Columns with at least one stand.
    pub vegetated: u64,
    /// Biomass per species in milligrams.
    pub biomass_mg: Vec<u64>,
    /// Columns with the species per species.
    pub species_columns: Vec<u64>,
    /// Available N, P, K (and C = 0) over the columns, micrograms.
    pub available_ug: [u128; ELEMENTS],
    /// Organic stocks over the columns.
    pub organic_ug: [u128; ELEMENTS],
}

impl SliceStats {
    /// Empty statistics for `species` species.
    pub fn new(species: usize) -> Self {
        Self {
            biomass_mg: vec![0; species],
            species_columns: vec![0; species],
            ..Self::default()
        }
    }

    /// Adds `other` to `self`.
    pub fn merge(&mut self, other: &SliceStats) {
        self.columns += other.columns;
        self.vegetated += other.vegetated;
        for (a, b) in self.biomass_mg.iter_mut().zip(&other.biomass_mg) {
            *a += b;
        }
        for (a, b) in self.species_columns.iter_mut().zip(&other.species_columns) {
            *a += b;
        }
        for e in 0..ELEMENTS {
            self.available_ug[e] += other.available_ug[e];
            self.organic_ug[e] += other.organic_ug[e];
        }
    }
}

struct SeedIntent {
    from: Cell,
    to: Cell,
    species: SpeciesId,
    mg: u64,
}

/// Rises smoothly from 0 at `min` to 1 at `opt` and falls to 0 at `max` (a flat top, no kinks).
pub fn tolerance_response(x: f64, min: f64, opt: f64, max: f64) -> f64 {
    if x <= min || x >= max {
        return 0.0;
    }
    let t = if x < opt {
        (x - min) / (opt - min)
    } else {
        (max - x) / (max - opt)
    };
    t * (2.0 - t)
}

/// The plant population layer. See the module documentation.
pub struct PlantLayer {
    params: Params,
    cfg: PlantsConfig,
    slices: Vec<BTreeMap<Cell, Column>>,
    books: Books,
    habitat: Option<Arc<dyn Habitat>>,
    /// Cell bounds seeds must stay inside (min inclusive, max exclusive).
    bounds: Option<(Cell, Cell)>,
    /// Voxel plans of the species, once materials are attached.
    mat: Option<materialize::MatTables>,
    mat_stats: materialize::MaterializeStats,
}

impl PlantLayer {
    /// An empty layer.
    pub fn new(registry: Arc<PlantRegistry>, cfg: PlantsConfig) -> Self {
        let params = Params::new(registry, &cfg);
        let slices = (0..params.period).map(|_| BTreeMap::new()).collect();
        Self {
            params,
            cfg,
            slices,
            books: Books::default(),
            habitat: None,
            bounds: None,
            mat: None,
            mat_stats: materialize::MaterializeStats::default(),
        }
    }

    /// The species data.
    pub fn registry(&self) -> &Arc<PlantRegistry> {
        &self.params.registry
    }

    /// The settings.
    pub fn config(&self) -> &PlantsConfig {
        &self.cfg
    }

    /// Replaces the species data with a reloaded copy. The species must be the same, in the same
    /// order (stands refer to them by index).
    pub fn set_registry(&mut self, registry: Arc<PlantRegistry>) -> Result<(), String> {
        let same = registry.len() == self.params.registry.len()
            && registry
                .species()
                .iter()
                .zip(self.params.registry.species())
                .all(|(a, b)| a.name == b.name);
        if !same {
            return Err("the species changed; restart to apply".to_owned());
        }
        self.params = Params::new(registry, &self.cfg);
        if let Some(m) = self.mat.take() {
            self.mat = Some(materialize::MatTables::new(
                &self.params.registry,
                m.materials(),
                &self.params,
            )?);
        }
        Ok(())
    }

    /// Limits where seeds may land.
    pub fn set_habitat(&mut self, habitat: Option<Arc<dyn Habitat>>) {
        self.habitat = habitat;
    }

    /// Limits seeds to cells inside `bounds` (min inclusive, max exclusive); `None` for no limit.
    pub fn set_bounds(&mut self, bounds: Option<(Cell, Cell)>) {
        self.bounds = bounds;
    }

    /// Game days between two updates of a column.
    pub fn dt_days(&self) -> f64 {
        self.params.dt_days
    }

    fn slice_of(&self, cell: Cell) -> usize {
        let h = i64::from(cell.0) * 7 + i64::from(cell.1) * 13;
        h.rem_euclid(self.params.period as i64) as usize
    }

    /// Number of columns.
    pub fn column_count(&self) -> usize {
        self.slices.iter().map(BTreeMap::len).sum()
    }

    /// The column at `cell`.
    pub fn column(&self, cell: Cell) -> Option<&Column> {
        self.slices[self.slice_of(cell)].get(&cell)
    }

    /// Every column (slice by slice, each in cell order).
    pub fn columns(&self) -> impl Iterator<Item = (Cell, &Column)> {
        self.slices
            .iter()
            .flat_map(|m| m.iter().map(|(&c, col)| (c, col)))
    }

    /// Biomass of `species` in `cell` in milligrams.
    pub fn biomass_mg(&self, cell: Cell, species: SpeciesId) -> u64 {
        self.column(cell)
            .and_then(|c| c.stand(species))
            .map_or(0, |s| s.biomass_mg)
    }

    /// Total biomass of `species` in milligrams.
    pub fn total_biomass_mg(&self, species: SpeciesId) -> u64 {
        self.columns()
            .filter_map(|(_, c)| c.stand(species))
            .map(|s| s.biomass_mg)
            .sum()
    }

    /// Creates the column at `cell` with explicit soil stocks (booked as initial). Returns
    /// `false` and changes nothing when the column exists.
    pub fn add_column(&mut self, cell: Cell, soil: SoilColumn) -> bool {
        let i = self.slice_of(cell);
        if self.slices[i].contains_key(&cell) {
            return false;
        }
        soil.book_initial(&mut self.books.ledger);
        self.slices[i].insert(
            cell,
            Column {
                soil,
                ..Column::default()
            },
        );
        true
    }

    fn ensure_column(&mut self, cell: Cell) -> &mut Column {
        let i = self.slice_of(cell);
        if !self.slices[i].contains_key(&cell) {
            let soil = SoilColumn::fresh(self.params.registry.soil(), &mut self.books.ledger);
            self.slices[i].insert(
                cell,
                Column {
                    soil,
                    ..Column::default()
                },
            );
        }
        self.slices[i].entry(cell).or_default()
    }

    /// Puts ash on the soil of `cell` (carbon, nitrogen, phosphorus, potassium in micrograms),
    /// creating the column if needed. Booked as a source of the ledger.
    pub fn add_ash(&mut self, cell: Cell, ash_ug: [u64; ELEMENTS]) {
        self.ensure_column(cell);
        let i = self.slice_of(cell);
        if let Some(col) = self.slices[i].get_mut(&cell) {
            col.soil.add_ash(ash_ug, &mut self.books.ledger);
        }
    }

    /// Puts organic matter (manure, a carcass) in micrograms of C, N, P and K into the soil
    /// organic pool of `cell`, creating the column if needed. Booked as `organic_in`.
    pub fn deposit_organic(&mut self, cell: Cell, organic_ug: [u64; ELEMENTS]) {
        self.ensure_column(cell);
        let i = self.slice_of(cell);
        if let Some(col) = self.slices[i].get_mut(&cell) {
            col.soil.add_organic(organic_ug, &mut self.books.ledger);
        }
    }

    /// Adds `soot_ug` micrograms of industrial pollution to the burden of `cell`, creating the
    /// column if needed (a fresh soil, booked as initial stock like any new column). The burden
    /// stresses the stands of the column (see [`PlantLayer::soot_stress`]) and washes out; it is
    /// outside the nutrient ledger.
    pub fn add_pollution(&mut self, cell: Cell, soot_ug: u64) {
        if soot_ug == 0 {
            return;
        }
        let col = self.ensure_column(cell);
        col.soot_ug = col.soot_ug.saturating_add(soot_ug);
    }

    /// Pollution burden of `cell` in micrograms.
    pub fn pollution_ug(&self, cell: Cell) -> u64 {
        self.column(cell).map_or(0, |c| c.soot_ug)
    }

    /// Stress (0 to 1) that the pollution burden of `cell` puts on its plants now.
    pub fn soot_stress(&self, cell: Cell) -> f64 {
        soot_stress_of(&self.params, self.pollution_ug(cell))
    }

    /// Edible living biomass of `cell` in milligrams: the edible share of every stand.
    pub fn edible_mg(&self, cell: Cell) -> u64 {
        self.column(cell).map_or(0, |c| {
            c.stands
                .iter()
                .map(|s| edible_of(&self.params.species[s.species.index()], s))
                .sum()
        })
    }

    /// The edible biomass of every column that has any, sorted by cell.
    pub fn edible_map(&self) -> BTreeMap<Cell, u64> {
        let mut out = BTreeMap::new();
        for (cell, col) in self.columns() {
            let mg: u64 = col
                .stands
                .iter()
                .map(|s| edible_of(&self.params.species[s.species.index()], s))
                .sum();
            if mg > 0 {
                out.insert(cell, mg);
            }
        }
        out
    }

    /// Grazes up to `max_mg` milligrams of living biomass from `cell`, taking the edible share of
    /// the stands in column order (tallest first). The biomass and its exact elements leave the
    /// living plants and are booked as `grazed`; they are returned to the caller, who owns them.
    /// Returns the biomass in mg and the C, N, P, K micrograms.
    pub fn graze(&mut self, cell: Cell, max_mg: u64) -> (u64, [u64; ELEMENTS]) {
        let i = self.slice_of(cell);
        let Some(col) = self.slices[i].get_mut(&cell) else {
            return (0, [0; ELEMENTS]);
        };
        let mut left = max_mg;
        let mut taken_mg = 0u64;
        let mut taken = [0u64; ELEMENTS];
        for stand in &mut col.stands {
            if left == 0 {
                break;
            }
            let take = edible_of(&self.params.species[stand.species.index()], stand).min(left);
            if take == 0 {
                continue;
            }
            for e in 0..ELEMENTS {
                let amount = if take >= stand.biomass_mg {
                    stand.living_ug[e]
                } else {
                    (u128::from(stand.living_ug[e]) * u128::from(take)
                        / u128::from(stand.biomass_mg)) as u64
                };
                stand.living_ug[e] -= amount;
                taken[e] += amount;
            }
            stand.biomass_mg -= take;
            taken_mg += take;
            left -= take;
        }
        col.stands.retain(|s| s.biomass_mg > 0);
        for e in 0..ELEMENTS {
            self.books.ledger.grazed[e] += u128::from(taken[e]);
        }
        (taken_mg, taken)
    }

    /// Plants `biomass_mg` of `species` in `cell`, as far as the soil can pay for it (the
    /// nutrients come out of the available pools, the carbon from the air). Returns the biomass
    /// really planted.
    pub fn plant(&mut self, cell: Cell, species: SpeciesId, biomass_mg: u64) -> u64 {
        if species.index() >= self.params.species.len() {
            return 0;
        }
        self.ensure_column(cell);
        let i = self.slice_of(cell);
        let Self {
            params,
            slices,
            books,
            ..
        } = self;
        let Some(col) = slices[i].get_mut(&cell) else {
            return 0;
        };
        let idx = insert_stand(params, col, species);
        let cache = &params.species[species.index()];
        let room = (cache.bmax_mg as u64).saturating_sub(col.stands[idx].biomass_mg);
        let grown = grow_stand(
            cache,
            books,
            cell,
            &mut col.soil,
            &mut col.stands[idx],
            &mut col.water_rem_nl,
            biomass_mg.min(room),
        );
        col.stands.retain(|s| s.biomass_mg > 0);
        grown
    }

    /// Like [`PlantLayer::plant`], for a plant whose voxels are drawn by something else (a
    /// hand-built scene): the stand takes part in the ecology but never places voxels of its own.
    /// Its seedlings are ordinary stands.
    pub fn plant_without_voxels(&mut self, cell: Cell, species: SpeciesId, biomass_mg: u64) -> u64 {
        let grown = self.plant(cell, species, biomass_mg);
        let i = self.slice_of(cell);
        if let Some(s) = self.slices[i]
            .get_mut(&cell)
            .and_then(|c| c.stands.iter_mut().find(|s| s.species == species))
        {
            s.no_voxels = true;
        }
        grown
    }

    /// Clear-fells the stand of `species` in `cell` (deforestation of a scene): its whole biomass
    /// and elements leave the layer as `harvested`, and its roots become dead roots that decay
    /// with the root decay time of the data. Returns the biomass removed in mg. Voxels the stand
    /// placed stay where they are (chop them in the world to remove them); for the stands of a
    /// layer without materials there are none.
    pub fn fell(&mut self, cell: Cell, species: SpeciesId) -> u64 {
        let i = self.slice_of(cell);
        let Some(col) = self.slices[i].get_mut(&cell) else {
            return 0;
        };
        let Some(at) = col.stands.iter().position(|s| s.species == species) else {
            return 0;
        };
        let stand = col.stands.remove(at);
        for e in 0..ELEMENTS {
            self.books.ledger.harvested[e] += u128::from(stand.living_ug[e]);
        }
        stand.biomass_mg
    }

    /// Clear-fells every stand of the layer (see [`PlantLayer::fell`]); returns the biomass
    /// removed in mg.
    pub fn fell_all(&mut self) -> u64 {
        let mut felled = 0;
        for slice in &mut self.slices {
            for col in slice.values_mut() {
                for stand in std::mem::take(&mut col.stands) {
                    for e in 0..ELEMENTS {
                        self.books.ledger.harvested[e] += u128::from(stand.living_ug[e]);
                    }
                    felled += stand.biomass_mg;
                }
            }
        }
        felled
    }

    /// The transpired water per climate block since the last call, in hydro units. The caller
    /// hands it to the climate (or discards it); either way it is booked as released.
    pub fn take_transpired(&mut self) -> Vec<((i32, i32), u64)> {
        let out: Vec<_> = std::mem::take(&mut self.books.pending_hu)
            .into_iter()
            .collect();
        self.books.water.released_hu += out.iter().map(|(_, hu)| hu).sum::<u64>();
        out
    }

    /// The root cohesion of every column as of its last update (live and dead roots), for
    /// publication. Only what changed since the last call costs anything.
    pub fn root_snapshot(&mut self) -> crate::roots::RootSnapshot {
        self.books.roots.publish()
    }

    /// The nutrient ledger (sources and sinks).
    pub fn ledger(&self) -> &NutrientLedger {
        &self.books.ledger
    }

    /// The water ledger.
    pub fn water(&self) -> &WaterLedger {
        &self.books.water
    }

    /// The stocks summed over all columns.
    pub fn totals(&self) -> Totals {
        let mut t = Totals::default();
        for (_, col) in self.columns() {
            for e in 0..ELEMENTS {
                t.available[e] += u128::from(col.soil.available_ug[e]);
                t.organic[e] += u128::from(col.soil.organic_ug[e]);
            }
            for s in &col.stands {
                for e in 0..ELEMENTS {
                    t.living[e] += u128::from(s.living_ug[e]);
                }
            }
        }
        t
    }

    /// Checks the nutrient ledger (carbon, nitrogen, phosphorus and potassium), the water ledger
    /// and the consistency of the stands. Empty when everything is exact.
    pub fn check(&self) -> Vec<String> {
        let mut v = self.books.ledger.violations(&self.totals());
        let w = &self.books.water;
        let pending: u64 = self.books.pending_hu.values().sum();
        if w.transpired_hu != w.released_hu + pending {
            v.push(format!(
                "water: transpired {} HU, released {} + pending {pending}",
                w.transpired_hu, w.released_hu
            ));
        }
        let rem: u128 = self
            .columns()
            .map(|(_, c)| u128::from(c.water_rem_nl))
            .sum();
        let whole = u128::from(w.transpired_hu) * u128::from(NL_PER_HU);
        if w.booked_nl != whole + rem {
            v.push(format!(
                "water: booked {} nL, whole units {whole} + remainders {rem}",
                w.booked_nl
            ));
        }
        for (cell, col) in self.columns() {
            for s in &col.stands {
                if s.biomass_mg == 0 {
                    v.push(format!("cell {cell:?}: an empty stand"));
                }
                if s.species.index() >= self.params.species.len() {
                    v.push(format!("cell {cell:?}: unknown species {}", s.species.0));
                }
            }
            if col.stands.windows(2).any(|w| {
                self.params.species[w[0].species.index()].height_m
                    < self.params.species[w[1].species.index()].height_m
            }) {
                v.push(format!("cell {cell:?}: stands out of height order"));
            }
        }
        v
    }

    /// A fingerprint of the whole state for determinism tests.
    pub fn state_hash(&self) -> u64 {
        let mut h = Fnv::new();
        for e in 0..ELEMENTS {
            for x in [
                self.books.ledger.initial[e],
                self.books.ledger.weathering[e],
                self.books.ledger.ash_in[e],
                self.books.ledger.co2_in[e],
                self.books.ledger.leached[e],
                self.books.ledger.co2_out[e],
                self.books.ledger.harvested[e],
                self.books.ledger.combusted[e],
                self.books.ledger.organic_in[e],
                self.books.ledger.grazed[e],
            ] {
                h.u128(x);
            }
        }
        h.u128(self.books.water.booked_nl);
        h.u64(self.books.water.transpired_hu);
        h.u64(self.books.water.released_hu);
        for (&b, &hu) in &self.books.pending_hu {
            h.u64(b.0 as u64);
            h.u64(b.1 as u64);
            h.u64(hu);
        }
        for slice in &self.slices {
            for (&cell, col) in slice {
                h.u64(cell.0 as u64);
                h.u64(cell.1 as u64);
                for e in 0..ELEMENTS {
                    h.u64(col.soil.available_ug[e]);
                    h.u64(col.soil.organic_ug[e]);
                }
                h.u64(col.water_rem_nl);
                h.u64(col.soot_ug);
                h.u64(u64::from(col.live_root_mpa) << 32 | u64::from(col.dead_root_mpa));
                h.u64(u64::from(col.root_depth_q));
                for s in &col.stands {
                    h.u64(u64::from(s.species.0));
                    h.u64(s.biomass_mg);
                    h.u64(u64::from(s.age_updates));
                    h.u64(u64::from(s.grow_acc_ug) << 32 | u64::from(s.loss_acc_ug));
                    h.u64(u64::from(s.stage));
                    h.u64(u64::from(s.burned));
                    h.u64(u64::from(s.no_voxels));
                    for p in &s.placed {
                        h.u64(u64::from(p.idx));
                        h.u64(p.pos[0] as u64 ^ (p.pos[1] as u64) << 21 ^ (p.pos[2] as u64) << 42);
                        h.u64(p.mass_mg);
                    }
                    for &l in &s.lost {
                        h.u64(u64::from(l));
                    }
                    for &(i, t) in &s.pending_fruit {
                        h.u64(u64::from(i));
                        h.u64(t);
                    }
                    for e in 0..ELEMENTS {
                        h.u64(s.living_ug[e]);
                        h.u64(u64::from(s.elem_rem_milli_ug[e]));
                    }
                }
            }
        }
        h.finish()
    }

    /// Updates the columns of the slice that belongs to `tick` (`tick % period_ticks`), `dt` being
    /// one period of game time. Seeds are drawn from `rng`.
    pub fn update_slice(
        &mut self,
        tick: u64,
        env: &Environment<'_>,
        rng: &mut Pcg32,
    ) -> SliceStats {
        let slice = (tick % self.params.period) as usize;
        let period_index = tick / self.params.period;
        let weathering = self.params.rates.weathering_increment(period_index);
        let mut stats = SliceStats::new(self.params.species.len());
        let mut seeds = Vec::new();
        {
            let Self {
                params,
                slices,
                books,
                ..
            } = self;
            for (&cell, col) in slices[slice].iter_mut() {
                update_column(
                    params, books, cell, col, env, weathering, rng, &mut seeds, &mut stats,
                );
            }
        }
        for s in seeds {
            self.apply_seed(&s);
        }
        stats
    }

    /// Updates every column once (all slices of one period starting at `first_tick`, which must
    /// be a multiple of the period). Convenience for tests and benchmarks.
    pub fn update_all(&mut self, first_tick: u64, env: &Environment<'_>, seed: u64) -> SliceStats {
        let mut total = SliceStats::new(self.params.species.len());
        for k in 0..self.params.period {
            let tick = first_tick + k;
            let mut rng = Pcg32::from_seed(seed ^ tick.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let s = self.update_slice(tick, env, &mut rng);
            total.merge(&s);
        }
        total
    }

    fn allowed(&self, cell: Cell) -> bool {
        if let Some((lo, hi)) = self.bounds
            && (cell.0 < lo.0 || cell.1 < lo.1 || cell.0 >= hi.0 || cell.1 >= hi.1)
        {
            return false;
        }
        self.habitat.as_ref().is_none_or(|h| h.is_habitable(cell))
    }

    fn apply_seed(&mut self, seed: &SeedIntent) {
        if !self.allowed(seed.to) {
            return;
        }
        // A column that is full does not take a new species (nothing is taken from the parent).
        let sto = self.slice_of(seed.to);
        if let Some(c) = self.slices[sto].get(&seed.to)
            && c.stands.len() >= MAX_STANDS_PER_CELL
            && !c.stands.iter().any(|s| s.species == seed.species)
        {
            return;
        }
        // Take the seed out of the parent first: if the parent cannot pay, nothing happens.
        let from = self.slice_of(seed.from);
        let Some(parent) = self.slices[from]
            .get_mut(&seed.from)
            .and_then(|c| c.stands.iter_mut().find(|s| s.species == seed.species))
        else {
            return;
        };
        if parent.biomass_mg < seed.mg.saturating_mul(2) || seed.mg == 0 {
            return;
        }
        let mut moved = [0u64; ELEMENTS];
        for e in 0..ELEMENTS {
            moved[e] = (u128::from(parent.living_ug[e]) * u128::from(seed.mg)
                / u128::from(parent.biomass_mg)) as u64;
            parent.living_ug[e] -= moved[e];
        }
        parent.biomass_mg -= seed.mg;
        self.ensure_column(seed.to);
        let to = self.slice_of(seed.to);
        let Self { params, slices, .. } = self;
        let Some(col) = slices[to].get_mut(&seed.to) else {
            return;
        };
        let idx = insert_stand(params, col, seed.species);
        let child = &mut col.stands[idx];
        let total = child.biomass_mg + seed.mg;
        // The seed is new (age 0): the stand's age is the mass-weighted mean.
        child.age_updates = (u128::from(child.age_updates) * u128::from(child.biomass_mg)
            / u128::from(total)) as u32;
        child.biomass_mg = total;
        for e in 0..ELEMENTS {
            child.living_ug[e] += moved[e];
        }
    }
}

/// The index of the stand of `species` in `col`, created (empty) in height order if missing.
/// Edible share of a stand's biomass in milligrams.
fn edible_of(cache: &SpeciesCache, stand: &Stand) -> u64 {
    (u128::from(stand.biomass_mg) * u128::from(cache.edible_ppm) / 1_000_000) as u64
}

fn insert_stand(params: &Params, col: &mut Column, species: SpeciesId) -> usize {
    if let Some(i) = col.stands.iter().position(|s| s.species == species) {
        return i;
    }
    col.stands.push(Stand::new(species));
    let cache = &params.species;
    col.stands.sort_by(|a, b| {
        cache[b.species.index()]
            .height_m
            .total_cmp(&cache[a.species.index()].height_m)
            .then(a.species.cmp(&b.species))
    });
    col.stands
        .iter()
        .position(|s| s.species == species)
        .unwrap_or(0)
}

/// Grows `stand` by up to `mg` milligrams: the largest amount the available soil can pay for.
/// Charges the soil and the ledger and books the water. Returns the milligrams grown.
fn grow_stand(
    cache: &SpeciesCache,
    books: &mut Books,
    cell: Cell,
    soil: &mut SoilColumn,
    stand: &mut Stand,
    water_rem_nl: &mut u64,
    mg: u64,
) -> u64 {
    let mut mg = mg;
    for e in N..ELEMENTS {
        let ppm = u128::from(cache.ppm[e]);
        if ppm == 0 {
            continue;
        }
        // (ppm * m + rem) / 1000 <= available  <=>  m <= ((available + 1) * 1000 - rem - 1) / ppm
        let limit = ((u128::from(soil.available_ug[e]) + 1) * 1000
            - u128::from(stand.elem_rem_milli_ug[e])
            - 1)
            / ppm;
        mg = mg.min(limit.min(u128::from(u64::MAX)) as u64);
    }
    if mg == 0 {
        return 0;
    }
    for e in 0..ELEMENTS {
        let total = cache.ppm[e] * mg + u64::from(stand.elem_rem_milli_ug[e]);
        let need = total / 1000;
        stand.elem_rem_milli_ug[e] = (total % 1000) as u32;
        if e == C {
            books.ledger.co2_in[C] += u128::from(need);
        } else {
            soil.available_ug[e] -= need;
        }
        stand.living_ug[e] += need;
    }
    stand.biomass_mg += mg;
    let nl = mg * cache.nl_per_mg;
    books.water.booked_nl += u128::from(nl);
    *water_rem_nl += nl;
    let hu = *water_rem_nl / NL_PER_HU;
    *water_rem_nl %= NL_PER_HU;
    if hu > 0 {
        books.water.transpired_hu += hu;
        let block = (block_of_cell(cell.0), block_of_cell(cell.1));
        *books.pending_hu.entry(block).or_default() += hu;
    }
    mg
}

/// Stress from a pollution burden of `soot_ug`: 0 below the threshold, rising linearly to 1 over
/// the tolerance.
fn soot_stress_of(params: &Params, soot_ug: u64) -> f64 {
    ((soot_ug as f64 - params.soot_threshold_ug) / params.soot_tolerance_ug).clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn update_column(
    params: &Params,
    books: &mut Books,
    cell: Cell,
    col: &mut Column,
    env: &Environment<'_>,
    weathering: [u64; ELEMENTS],
    rng: &mut Pcg32,
    seeds: &mut Vec<SeedIntent>,
    stats: &mut SliceStats,
) {
    let saturation = env.moisture.at(cell);
    let temperature = env.temperature_k;
    // Soil first: supply, decomposition, drainage.
    col.soil.weather(weathering, &mut books.ledger);
    col.soil.mineralise(
        params
            .rates
            .mineralisation_fraction(temperature, saturation),
        &mut books.ledger,
    );
    col.soil
        .leach(params.rates.leach_fractions(saturation), &mut books.ledger);

    let dt = params.dt_days;
    // Pollution: the stress of the burden as it lies now, then the washout.
    let f_soot = 1.0 - soot_stress_of(params, col.soot_ug);
    col.soot_ug = (col.soot_ug as f64 * params.soot_decay_factor) as u64;
    let mut lai_taller = 0.0f64;
    let mut lai_same = 0.0f64;
    let mut group_height = f32::INFINITY;
    for i in 0..col.stands.len() {
        let species = col.stands[i].species;
        let data = &params.registry.species()[species.index()];
        let cache = &params.species[species.index()];
        if cache.height_m < group_height {
            lai_taller += lai_same;
            lai_same = 0.0;
            group_height = cache.height_m;
        }
        let b0 = col.stands[i].biomass_mg as f64;
        lai_same += b0 / 1.0e6 / CELL_AREA_M2 * f64::from(data.lai_per_kg_m2);

        let f_temp = tolerance_response(
            temperature,
            f64::from(data.temp_min_k),
            f64::from(data.temp_opt_k),
            f64::from(data.temp_max_k),
        );
        let f_moist = tolerance_response(
            saturation,
            f64::from(data.moisture_min),
            f64::from(data.moisture_opt),
            f64::from(data.moisture_max),
        );
        let light = f64::from(env.light) * (-params.k_ext * lai_taller).exp();
        let light_min = f64::from(data.light_min);
        let f_light = ((light - light_min) / (1.0 - light_min)).clamp(0.0, 1.0);
        let half = [
            0.0,
            f64::from(data.n_half_sat_g_m2),
            f64::from(data.p_half_sat_g_m2),
            f64::from(data.k_half_sat_g_m2),
        ];
        let f_npk = (N..ELEMENTS)
            .map(|e| {
                let x = col.soil.available_g_m2(e);
                x / (x + half[e])
            })
            .fold(1.0f64, f64::min);

        // Growth.
        let crowd = (1.0 - b0 / cache.bmax_mg).max(0.0);
        let g_mg = b0
            * dt
            * f64::from(data.max_growth_rate_per_day)
            * f_temp
            * f_moist
            * f_light
            * f_npk
            * f_soot
            * crowd;
        let stand = &mut col.stands[i];
        let total_ug = u64::from(stand.grow_acc_ug) + (g_mg * 1000.0) as u64;
        let want = total_ug / 1000;
        stand.grow_acc_ug = (total_ug % 1000) as u32;
        if want > 0 {
            let room = (cache.bmax_mg as u64).saturating_sub(stand.biomass_mg);
            let got = grow_stand(
                cache,
                books,
                cell,
                &mut col.soil,
                stand,
                &mut col.water_rem_nl,
                want.min(room),
            );
            if got < want {
                stand.grow_acc_ug = 0;
            }
        }

        // Senescence and stress mortality: drought, frost, drowning and deep shade.
        let stand = &mut col.stands[i];
        let stress = 1.0 - f_temp.min(f_moist).min(f_light).min(f_soot);
        let rate = f64::from(data.mortality_rate_per_day) * (1.0 + params.stress_gain * stress);
        let loss_ug =
            u64::from(stand.loss_acc_ug) + (stand.biomass_mg as f64 * dt * rate * 1000.0) as u64;
        let lost = (loss_ug / 1000).min(stand.biomass_mg);
        stand.loss_acc_ug = (loss_ug % 1000) as u32;
        if lost > 0 {
            for e in 0..ELEMENTS {
                let amount = if lost >= stand.biomass_mg {
                    stand.living_ug[e]
                } else {
                    (u128::from(stand.living_ug[e]) * u128::from(lost)
                        / u128::from(stand.biomass_mg)) as u64
                };
                stand.living_ug[e] -= amount;
                col.soil.organic_ug[e] += amount;
            }
            stand.biomass_mg -= lost;
        }
        stand.age_updates = stand.age_updates.saturating_add(1);

        // Seeds from a mature stand.
        if data.seed_rate_per_day > 0.0
            && cache.seed_mg > 0
            && data.seed_radius_cells > 0
            && stand.biomass_mg as f64 >= params.maturity * cache.bmax_mg
            && stand.biomass_mg >= cache.seed_mg * 2
        {
            let expected = f64::from(data.seed_rate_per_day) * dt;
            let mut n = expected.floor() as u32;
            if f64::from(rng.next_f32()) < expected - expected.floor() {
                n += 1;
            }
            let r = data.seed_radius_cells as i32;
            for _ in 0..n.min(16) {
                let dx = rng.range_i32(-r, r + 1);
                let dz = rng.range_i32(-r, r + 1);
                if dx == 0 && dz == 0 {
                    continue;
                }
                seeds.push(SeedIntent {
                    from: cell,
                    to: (cell.0 + dx, cell.1 + dz),
                    species,
                    mg: cache.seed_mg,
                });
            }
        }
    }
    col.stands.retain(|s| s.biomass_mg > 0);
    update_roots(params, col);
    books
        .roots
        .set(cell, col.root_cohesion_pa(), col.root_depth_m());

    stats.columns += 1;
    for e in 0..ELEMENTS {
        stats.available_ug[e] += u128::from(col.soil.available_ug[e]);
        stats.organic_ug[e] += u128::from(col.soil.organic_ug[e]);
    }
    if !col.stands.is_empty() {
        stats.vegetated += 1;
        for s in &col.stands {
            stats.biomass_mg[s.species.index()] += s.biomass_mg;
            stats.species_columns[s.species.index()] += 1;
        }
    }
}

/// Roots of one column after an update: the living roots follow the stands (the root mass of a
/// stand grows with its biomass, the cohesion with the square root of the filled share of its
/// carrying capacity, which saturates early like the root area ratio of a young stand); what the
/// living roots lost since the last update (chopping, fire, death) moves to the dead pool, and
/// the dead pool decays exponentially.
fn update_roots(params: &Params, col: &mut Column) {
    let mut live = 0.0f64;
    for s in &col.stands {
        let cache = &params.species[s.species.index()];
        let fill = (s.biomass_mg as f64 / cache.bmax_mg).clamp(0.0, 1.0);
        live += cache.root_max_mpa * fill.sqrt();
        col.root_depth_q = col.root_depth_q.max(cache.root_depth_q);
    }
    let live = (live as u64).min((f64::from(ROOT_COHESION_CEILING_PA) * MPA_PER_PA) as u64) as u32;
    let decayed = (f64::from(col.dead_root_mpa) * params.root_decay_factor) as u32;
    col.dead_root_mpa = decayed.saturating_add(col.live_root_mpa.saturating_sub(live));
    col.live_root_mpa = live;
    if col.live_root_mpa == 0 && col.dead_root_mpa == 0 {
        col.root_depth_q = 0;
    }
}

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn u64(&mut self, x: u64) {
        for b in x.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn u128(&mut self, x: u128) {
        self.u64(x as u64);
        self.u64((x >> 64) as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
