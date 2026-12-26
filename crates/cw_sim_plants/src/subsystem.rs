//! `cw_sim::Subsystem` for the plants.

use crate::config::PlantsConfig;
use crate::handle::{HarvestResult, PlantsHandle, PlantsSnapshot, Shared, SpeciesStat, lock};
use crate::plants::{
    CELL_VOXELS, Environment, Habitat, Moisture, PlantLayer, PlantsSave, PlantsSaveError,
    SliceStats,
};
use crate::soil::{ELEMENTS, ug_to_g_m2};
use cw_core::rng::Pcg32;
use cw_data::PlantRegistry;
use cw_sim::climate::ClimatePort;
use cw_sim::forage::{ForagePort, GrazeResult};
use cw_sim::pollution::PollutionPort;
use cw_sim::{InvariantReport, SimContext, SoilMoisture, Subsystem, WakePolicy};
use std::sync::{Arc, Mutex};

/// The plants (name `plants`, rate 1; register it after the hydro, whose soil moisture it
/// reads, and the climate, whose air temperature it reads). One slice of the plant layer is
/// updated per tick.
pub struct Plants {
    layer: PlantLayer,
    shared: Arc<Mutex<Shared>>,
    moisture: Option<Arc<dyn SoilMoisture>>,
    port: Option<ClimatePort>,
    forage: Option<ForagePort>,
    pollution: Option<PollutionPort>,
    /// The materials harvests are returned as (attached with the voxel plans).
    materials: Option<Arc<cw_data::MaterialRegistry>>,
    acc: SliceStats,
    periods: u64,
    last_violations: Option<Vec<String>>,
    felt: (f64, Option<f32>, f32),
}

impl Plants {
    /// A plant subsystem with an empty layer and its handle.
    pub fn new(registry: Arc<PlantRegistry>, cfg: PlantsConfig) -> (Self, PlantsHandle) {
        let n = registry.len();
        let shared = Arc::new(Mutex::new(Shared::default()));
        let handle = PlantsHandle::new(Arc::clone(&shared));
        let ambient = cfg.ambient_temperature_k;
        let light = cfg.light;
        (
            Self {
                layer: PlantLayer::new(registry, cfg),
                shared,
                moisture: None,
                port: None,
                forage: None,
                pollution: None,
                materials: None,
                acc: SliceStats::new(n),
                periods: 0,
                last_violations: None,
                felt: (ambient, None, light),
            },
            handle,
        )
    }

    /// The population layer (to plant the initial patches before the simulation starts).
    pub fn layer_mut(&mut self) -> &mut PlantLayer {
        &mut self.layer
    }

    /// The population layer.
    pub fn layer(&self) -> &PlantLayer {
        &self.layer
    }

    /// The plants as a save.
    pub fn to_save(&self) -> PlantsSave {
        self.layer.to_save(self.periods)
    }

    /// Replaces the plants with those of `save` (before the simulation starts, after
    /// [`Plants::set_materials`]). On an error nothing has changed.
    ///
    /// The edible map and the roots are published at once: the animals and the slopes need not
    /// wait for the first period.
    pub fn restore(&mut self, save: &PlantsSave) -> Result<(), PlantsSaveError> {
        self.periods = self.layer.restore(save)?;
        lock(&self.shared).roots = Arc::new(self.layer.root_snapshot());
        if let Some(f) = &self.forage {
            f.publish_map(self.layer.edible_map());
        }
        Ok(())
    }

    /// Reads the soil saturation of the columns from `field` (the hydro window).
    pub fn set_soil_moisture(&mut self, field: Arc<dyn SoilMoisture>) {
        self.moisture = Some(field);
    }

    /// Couples the plants to the climate: its air temperature in, the transpired water out.
    pub fn set_climate(&mut self, port: ClimatePort) {
        self.port = Some(port);
    }

    /// Couples the plants to the animals: the edible biomass out (once per period), graze
    /// requests and organic deposits in, graze results back.
    pub fn set_forage(&mut self, port: ForagePort) {
        self.forage = Some(port);
    }

    /// Couples the plants to industry: soot deposits posted through the port are added to the
    /// pollution burden of their cells at the start of every tick. The burden washes out over
    /// game days (`soil.pollution` in `plants.ron`) and above its threshold slows the growth
    /// and raises the mortality of every species alike; it is outside the nutrient ledger.
    pub fn set_pollution(&mut self, port: PollutionPort) {
        self.pollution = Some(port);
    }

    /// Adds the deposits of the industry to the burden of their cells, in sorted cell order.
    fn serve_pollution(&mut self) {
        let Some(port) = &self.pollution else { return };
        for d in port.take_deposits() {
            self.layer.add_pollution(d.cell, d.soot_ug);
        }
    }

    /// Settles the animals' requests in sorted cell order: deposits first (so manure of this tick
    /// is soil before anything is grazed), then grazing, whose results go back through the port.
    fn serve_forage(&mut self) {
        let Some(port) = &self.forage else { return };
        for (cell, ug) in port.take_deposits() {
            self.layer.deposit_organic(cell, ug);
        }
        let results: Vec<_> = port
            .take_graze_requests()
            .into_iter()
            .map(|r| {
                let (biomass_mg, elements_ug) = self.layer.graze(r.cell, r.max_mg);
                GrazeResult {
                    cell: r.cell,
                    biomass_mg,
                    elements_ug,
                }
            })
            .filter(|r| r.biomass_mg > 0)
            .collect();
        port.post_graze_results(results);
    }

    /// Turns on the voxel plans: stands are drawn into the world in stages, and chopping,
    /// picking and fire are read back (see [`crate::PlantLayer::materialize_slice`]).
    pub fn set_materials(
        &mut self,
        materials: Arc<cw_data::MaterialRegistry>,
    ) -> Result<(), String> {
        self.layer.set_materials(Arc::clone(&materials))?;
        self.materials = Some(materials);
        Ok(())
    }

    /// Serves the hand harvests asked through the handle, in request order. Without materials
    /// nothing can be returned, so nothing is taken.
    fn serve_harvests(&mut self) {
        let requests = std::mem::take(&mut lock(&self.shared).harvest_requests);
        if requests.is_empty() {
            return;
        }
        let results: Vec<HarvestResult> = requests
            .into_iter()
            .map(|r| HarvestResult {
                id: r.id,
                harvest: match &self.materials {
                    Some(m) => self.layer.harvest_understory_at(
                        m,
                        r.x_m,
                        r.z_m,
                        r.radius_m,
                        r.max_kg,
                        r.prefer_fruit,
                    ),
                    None => Default::default(),
                },
            })
            .collect();
        lock(&self.shared).harvest_results.extend(results);
    }

    /// Limits where seeds may establish.
    pub fn set_habitat(&mut self, habitat: Option<Arc<dyn Habitat>>) {
        self.layer.set_habitat(habitat);
    }

    fn publish(&mut self, tick: u64) {
        let registry = Arc::clone(self.layer.registry());
        let a = &self.acc;
        let n = a.columns.max(1) as f64;
        let mut mean_avail = [0.0; ELEMENTS];
        let mut mean_org = [0.0; ELEMENTS];
        for e in 0..ELEMENTS {
            mean_avail[e] = ug_to_g_m2((a.available_ug[e] / u128::from(a.columns.max(1))) as u64);
            mean_org[e] = ug_to_g_m2((a.organic_ug[e] / u128::from(a.columns.max(1))) as u64);
        }
        let _ = n;
        let species = registry
            .iter()
            .map(|(id, s)| SpeciesStat {
                name: s.name.clone(),
                display_name: s.display_name.clone(),
                biomass_kg: a.biomass_mg[id.index()] as f64 * 1.0e-6,
                columns: a.species_columns[id.index()],
            })
            .collect();
        let violations = self.last_violations.clone();
        let roots = Arc::new(self.layer.root_snapshot());
        let mut s = lock(&self.shared);
        s.roots = roots;
        s.snapshot = Arc::new(PlantsSnapshot {
            tick,
            periods: self.periods,
            game_days: self.periods as f64 * self.layer.dt_days(),
            soil_columns: a.columns,
            vegetated_columns: a.vegetated,
            species,
            mean_available_g_m2: mean_avail,
            mean_organic_g_m2: mean_org,
            ledger_ok: violations.as_ref().is_none_or(Vec::is_empty),
            ledger_checked: violations.is_some(),
            violations: violations.unwrap_or_default(),
            ledger: *self.layer.ledger(),
            transpired_m3: self.layer.water().transpired_hu as f64 * cw_sim::units::HU_M3,
            temperature_k: self.felt.0,
            uniform_moisture: self.felt.1,
            light: self.felt.2,
        });
    }
}

impl Subsystem for Plants {
    fn name(&self) -> &str {
        "plants"
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        // The plants look at their voxels on their own schedule (one slice per tick), not when a
        // chunk changes: they have nothing to do in any chunk. A chunk that is not settled stays
        // awake for every subsystem (granular matter and the fluids then rescan it every tick).
        for c in ctx.pending_chunks() {
            ctx.settle(c);
        }
        let (controls, new_registry, fell_all) = {
            let mut s = lock(&self.shared);
            (
                s.controls,
                s.new_registry.take(),
                std::mem::take(&mut s.fell_all),
            )
        };
        if fell_all {
            let mg = self.layer.fell_all();
            tracing::info!(
                biomass_kg = mg as f64 * 1.0e-6,
                "plants: every stand felled"
            );
        }
        if let Some(r) = new_registry {
            let result = self.layer.set_registry(r);
            if let Err(e) = &result {
                tracing::warn!(error = %e, "plants: reload rejected");
            }
            lock(&self.shared).reload_result = Some(result);
        }
        self.serve_pollution();
        self.serve_forage();
        self.serve_harvests();
        let b = ctx.world.bounds();
        if self.layer.config().bound_to_world {
            self.layer.set_bounds(Some((
                (
                    b.min.0.x.div_euclid(CELL_VOXELS),
                    b.min.0.z.div_euclid(CELL_VOXELS),
                ),
                (
                    (b.max.0.x + CELL_VOXELS - 1).div_euclid(CELL_VOXELS),
                    (b.max.0.z + CELL_VOXELS - 1).div_euclid(CELL_VOXELS),
                ),
            )));
        }

        let cfg = self.layer.config();
        let ambient = self
            .port
            .as_ref()
            .and_then(|p| p.ambient())
            .map(|a| a.sea_level_temperature_k);
        let temperature_k = controls
            .temperature_k
            .or(ambient)
            .unwrap_or(cfg.ambient_temperature_k);
        let light = controls.light.unwrap_or(cfg.light);
        let frozen = self.moisture.as_ref().and_then(|m| m.frozen());
        let field = frozen.as_ref().or(self.moisture.as_ref());
        let uniform = controls
            .moisture
            .or_else(|| field.is_none().then_some(cfg.standalone_moisture));
        let moisture = match (uniform, field) {
            (Some(s), _) => Moisture::Uniform(s),
            (None, Some(f)) => Moisture::Field(f.as_ref()),
            (None, None) => Moisture::Uniform(cfg.standalone_moisture),
        };
        self.felt = (temperature_k, uniform, light);
        let env = Environment {
            temperature_k,
            light,
            moisture,
        };
        let period = u64::from(cfg.period_ticks.max(1));
        let tick = ctx.tick.0;
        let mut rng: Pcg32 = ctx.rng(&[tick % period]);
        let stats = self.layer.update_slice(tick, &env, &mut rng);
        self.acc.merge(&stats);
        self.layer.materialize_slice(tick, ctx.world);

        // The water the plants want to transpire is asked of the climate port: with a hydro it
        // debits its soil store and the vapour of the climate gains only what it took.
        let demand = self.layer.take_transpired();
        if let Some(p) = &self.port {
            for (block, hu) in demand {
                p.post_transpiration(block, hu);
            }
        }

        if tick % period == period - 1 {
            self.periods += 1;
            let every = u64::from(self.layer.config().check_every_periods.max(1));
            if self.periods == 1 || self.periods.is_multiple_of(every) {
                self.last_violations = Some(self.layer.check());
            }
            self.publish(tick);
            if let Some(f) = &self.forage {
                f.publish_map(self.layer.edible_map());
            }
            let n = self.layer.registry().len();
            self.acc = SliceStats::new(n);
        }
        if std::mem::take(&mut lock(&self.shared).save_wanted) {
            let save = self.to_save();
            lock(&self.shared).save = Some(save);
        }
    }

    fn wake_policy(&self) -> WakePolicy {
        // The plants read no voxels: edits wake nothing for them.
        WakePolicy {
            reach_voxels: 0,
            own_reach_voxels: 0,
            on_value_changes: false,
        }
    }

    fn invariants(&self, _world: &cw_voxel::VoxelWorld) -> InvariantReport {
        InvariantReport {
            violations: self.layer.check(),
        }
    }

    fn state_hash(&self) -> u64 {
        self.layer.state_hash()
    }

    fn summary(&self) -> Option<String> {
        let t = self.layer.totals();
        let l = self.layer.ledger();
        let mg: u64 = self
            .layer
            .registry()
            .iter()
            .map(|(id, _)| self.layer.total_biomass_mg(id))
            .sum();
        Some(format!(
            "{} columns, {:.3} kg biomass, soil N {:.1} g P {:.2} g K {:.1} g, living N {:.1} g, leached N {:.2} g, CO2 in {:.1} g out {:.1} g, transpired {:.3} m3",
            self.layer.column_count(),
            mg as f64 * 1.0e-6,
            t.available[1] as f64 * 1.0e-6,
            t.available[2] as f64 * 1.0e-6,
            t.available[3] as f64 * 1.0e-6,
            t.living[1] as f64 * 1.0e-6,
            l.leached[1] as f64 * 1.0e-6,
            l.co2_in[0] as f64 * 1.0e-6,
            l.co2_out[0] as f64 * 1.0e-6,
            self.layer.water().transpired_hu as f64 * cw_sim::units::HU_M3,
        ))
    }
}
