//! The thread-safe handle of the plant layer: controls from the app and the statistics it
//! publishes for the Lab panel.

use crate::plants::{PlantsSave, UnderstoryHarvest};
use crate::roots::{LiveRoots, RootSnapshot};
use crate::soil::{ELEMENTS, NutrientLedger};
use cw_data::PlantRegistry;
use cw_sim::RootCohesion;
use std::sync::{Arc, Mutex, MutexGuard};

/// Totals of one species.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeciesStat {
    /// Stable name.
    pub name: String,
    /// Name shown to the player.
    pub display_name: String,
    /// Standing dry biomass in kg.
    pub biomass_kg: f64,
    /// Columns that hold the species.
    pub columns: u64,
}

/// What the plant layer published at the end of its last period.
#[derive(Clone, Debug, Default)]
pub struct PlantsSnapshot {
    /// Tick of the publication.
    pub tick: u64,
    /// Periods completed (every column was updated that many times).
    pub periods: u64,
    /// Game days the layer has run.
    pub game_days: f64,
    /// Columns with soil.
    pub soil_columns: u64,
    /// Columns with at least one stand.
    pub vegetated_columns: u64,
    /// Totals per species, in the order of the data.
    pub species: Vec<SpeciesStat>,
    /// Mean available N, P and K (index 1 to 3; 0 is carbon, always 0) over the soil columns,
    /// g per m^2.
    pub mean_available_g_m2: [f64; ELEMENTS],
    /// Mean organic C, N, P and K over the soil columns, g per m^2.
    pub mean_organic_g_m2: [f64; ELEMENTS],
    /// Whether the last full check of the nutrient and water ledgers found no drift.
    pub ledger_ok: bool,
    /// Whether any full check has run yet.
    pub ledger_checked: bool,
    /// The violations of the last check.
    pub violations: Vec<String>,
    /// Sources and sinks of the nutrients.
    pub ledger: NutrientLedger,
    /// Water transpired so far, m^3.
    pub transpired_m3: f64,
    /// Air temperature, K, the plants felt in the last update.
    pub temperature_k: f64,
    /// Saturation the plants felt if it is uniform (a control or no field attached).
    pub uniform_moisture: Option<f32>,
    /// Light share of the last update.
    pub light: f32,
}

/// Overrides set from the UI. `None` leaves the value to the climate and the hydro (or the
/// defaults of the config when none is attached).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Controls {
    /// Air temperature in K.
    pub temperature_k: Option<f64>,
    /// Soil saturation, 0 to 1, the same everywhere.
    pub moisture: Option<f32>,
    /// Share of the open-sky light.
    pub light: Option<f32>,
}

/// A request to harvest the understory by hand (see
/// [`crate::PlantLayer::harvest_understory_at`]), served at the start of the next tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HarvestRequest {
    /// Chosen by the caller to match the result.
    pub id: u64,
    /// World position (x, z) of the plant, m.
    pub x_m: f64,
    /// See `x_m`.
    pub z_m: f64,
    /// Radius around it, m.
    pub radius_m: f64,
    /// Most dry biomass to take, kg.
    pub max_kg: f64,
    /// Pick fruit (true) or clear the shrub (false).
    pub prefer_fruit: bool,
}

/// What a [`HarvestRequest`] gave. The mass left the plants (booked as `harvested`) and belongs
/// to the caller now.
#[derive(Clone, Debug, PartialEq)]
pub struct HarvestResult {
    /// The id of the request.
    pub id: u64,
    /// The biomass taken, per species and material (empty when there was none).
    pub harvest: UnderstoryHarvest,
}

#[derive(Default)]
pub(crate) struct Shared {
    pub snapshot: Arc<PlantsSnapshot>,
    pub roots: Arc<RootSnapshot>,
    pub controls: Controls,
    pub fell_all: bool,
    pub new_registry: Option<Arc<PlantRegistry>>,
    pub reload_result: Option<Result<(), String>>,
    pub harvest_requests: Vec<HarvestRequest>,
    pub harvest_results: Vec<HarvestResult>,
    pub save_wanted: bool,
    pub save: Option<PlantsSave>,
}

pub(crate) fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Thread-safe handle to the plant subsystem. Cheap to clone.
#[derive(Clone)]
pub struct PlantsHandle {
    shared: Arc<Mutex<Shared>>,
}

impl PlantsHandle {
    pub(crate) fn new(shared: Arc<Mutex<Shared>>) -> Self {
        Self { shared }
    }

    /// The statistics of the last completed period.
    pub fn snapshot(&self) -> Arc<PlantsSnapshot> {
        Arc::clone(&lock(&self.shared).snapshot)
    }

    /// The root cohesion of the soil as a field for granular matter and the hydro erosion: it
    /// always answers from the latest snapshot the plants published (once per period). Readers
    /// call [`RootCohesion::frozen`] once per tick and query the lock-free copy.
    pub fn root_cohesion_source(&self) -> Arc<dyn RootCohesion> {
        Arc::new(LiveRoots {
            shared: Arc::clone(&self.shared),
        })
    }

    /// The overrides in force.
    pub fn controls(&self) -> Controls {
        lock(&self.shared).controls
    }

    /// Sets the overrides.
    pub fn set_controls(&self, controls: Controls) {
        lock(&self.shared).controls = controls;
    }

    /// Hands the plants reloaded species data; the subsystem applies it at its next tick if the
    /// species are the same.
    pub fn reload(&self, registry: Arc<PlantRegistry>) {
        lock(&self.shared).new_registry = Some(registry);
    }

    /// Clear-fells every stand at the next tick (deforestation of a scene; the roots turn into
    /// dead roots and decay). The stands' elements are booked as `harvested`.
    pub fn fell_all(&self) {
        lock(&self.shared).fell_all = true;
    }

    /// Asks for a harvest of the understory at the next tick; its result comes back through
    /// [`PlantsHandle::take_harvests`].
    pub fn request_harvest(&self, request: HarvestRequest) {
        lock(&self.shared).harvest_requests.push(request);
    }

    /// Takes the results of the harvests served since the last call, in request order. Their
    /// mass has left the plants: the caller must keep it (an inventory), or it is gone.
    pub fn take_harvests(&self) -> Vec<HarvestResult> {
        std::mem::take(&mut lock(&self.shared).harvest_results)
    }

    /// Asks for the state of the plants at the end of the next tick; it comes back through
    /// [`PlantsHandle::take_save`].
    pub fn request_save(&self) {
        lock(&self.shared).save_wanted = true;
    }

    /// The state asked for with [`PlantsHandle::request_save`], once the tick has run.
    pub fn take_save(&self) -> Option<PlantsSave> {
        lock(&self.shared).save.take()
    }

    /// The result of the last reload, once the subsystem has applied it (taken: `None` after).
    pub fn take_reload_result(&self) -> Option<Result<(), String>> {
        lock(&self.shared).reload_result.take()
    }
}
