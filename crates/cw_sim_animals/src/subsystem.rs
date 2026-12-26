//! `cw_sim::Subsystem` for the animals.

use crate::agent::{Animal, AnimalId, AnimalSpeciesId, DeathCause, SpeciesInfo};
use crate::ai::Grid;
use crate::config::AnimalsConfig;
use crate::handle::{
    AnimalView, AnimalsHandle, AnimalsSnapshot, Command, CullMode, Shared, SpeciesCount, lock,
};
use crate::ledger::{AnimalLedger, AnimalStats, ELEMENTS};
use crate::locomotion::Terrain;
use crate::step::Env;
use crate::understory::{UnderstoryIndex, UnderstorySpot};
use cw_data::AnimalRegistry;
use cw_sim::{
    ForageCell, ForagePort, InvariantReport, SimContext, SoilMoisture, Subsystem, WakePolicy,
};
use glam::DVec3;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

pub(crate) type Requests = BTreeMap<ForageCell, Vec<(AnimalId, u64)>>;

/// The animals (name `animals`, rate 1). Register it **after** the plants: it then receives the
/// graze results of a tick in the same tick, so `plants.grazed == animals.foraged_in` holds at
/// the end of every tick, and the plants book what it deposits one tick later (see
/// [`AnimalLedger::deposit_in_transit_ug`]).
pub struct Animals {
    pub(crate) cfg: AnimalsConfig,
    pub(crate) species: Vec<SpeciesInfo>,
    pub(crate) forage: ForagePort,
    moisture: Option<Arc<dyn SoilMoisture>>,
    pub(crate) agents: Vec<Animal>,
    pub(crate) births: Vec<Animal>,
    pub(crate) next_id: u64,
    pub(crate) ledger: AnimalLedger,
    pub(crate) stats: AnimalStats,
    /// Graze requests posted during this tick and during the one before.
    pub(crate) pending_now: Requests,
    pub(crate) pending_prev: Requests,
    shared: Arc<Mutex<Shared>>,
    pub(crate) game_days: f64,
    understory: UnderstoryIndex,
}

struct Fnv(u64);

impl Fnv {
    fn u64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

impl Animals {
    /// An empty animal world over `registry`, grazing and fertilising through `forage`.
    pub fn new(
        registry: &AnimalRegistry,
        cfg: AnimalsConfig,
        forage: ForagePort,
    ) -> (Self, AnimalsHandle) {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let handle = AnimalsHandle::new(Arc::clone(&shared));
        let species = registry
            .species()
            .iter()
            .map(|s| SpeciesInfo::new(s, &cfg))
            .collect();
        (
            Self {
                cfg,
                species,
                forage,
                moisture: None,
                agents: Vec::new(),
                births: Vec::new(),
                next_id: 1,
                ledger: AnimalLedger::default(),
                stats: AnimalStats::default(),
                pending_now: Requests::new(),
                pending_prev: Requests::new(),
                shared,
                game_days: 0.0,
                understory: UnderstoryIndex::default(),
            },
            handle,
        )
    }

    /// Reads standing water from `field` (the hydro window), besides the liquid voxels.
    pub fn set_soil_moisture(&mut self, field: Arc<dyn SoilMoisture>) {
        self.moisture = Some(field);
    }

    /// Replaces the shrubs and saplings the animals hide in and browse at (to set up a scene;
    /// the app hands them over with [`AnimalsHandle::set_understory`]).
    pub fn set_understory(&mut self, spots: Vec<UnderstorySpot>) {
        self.understory = UnderstoryIndex::new(spots);
    }

    /// The understory spots in use.
    pub fn understory(&self) -> &UnderstoryIndex {
        &self.understory
    }

    /// One animal, to set up a scene before the run (hunger, age); the books are not touched,
    /// so leave `elements_ug` alone.
    pub fn animal_mut(&mut self, id: AnimalId) -> Option<&mut Animal> {
        let i = self.index_of(id)?;
        self.agents.get_mut(i)
    }

    /// The living animals, sorted by id.
    pub fn animals(&self) -> &[Animal] {
        &self.agents
    }

    /// The element books.
    pub fn ledger(&self) -> &AnimalLedger {
        &self.ledger
    }

    /// Adds an animal of `age_days` before the run (its feet are placed on the ground at the
    /// first tick). Its elements are booked as spawned. `None` for an unknown species.
    pub fn spawn(
        &mut self,
        species: AnimalSpeciesId,
        pos_m: DVec3,
        age_days: f64,
    ) -> Option<AnimalId> {
        let info = self.species.get(species.index())?;
        let stock = info.stock_at_age(age_days);
        let id = AnimalId(self.next_id);
        self.next_id += 1;
        let mut a = Animal::new(id, species, pos_m, age_days, stock);
        // A deterministic spread of the first litters over the cooldown.
        let mut h = cw_core::rng::SplitMix64::new(id.0);
        a.repro_cooldown_days =
            ((h.next_u64() >> 40) as f32 / 16_777_216.0) * info.spec.repro_cooldown_days;
        for e in 0..ELEMENTS {
            self.ledger.spawned_ug[e] += u128::from(stock[e]);
        }
        self.agents.push(a);
        Some(id)
    }

    /// Publishes the animals added before the run, so the renderer and the Lab see them before
    /// the first tick (a paused simulation never ticks).
    pub fn publish_initial(&self) {
        self.publish(0);
    }

    pub(crate) fn index_of(&self, id: AnimalId) -> Option<usize> {
        self.agents.binary_search_by_key(&id, |a| a.id).ok()
    }

    /// Gives elements to the soil through the port and books them.
    pub(crate) fn deposit(&mut self, cell: ForageCell, ug: [u64; ELEMENTS]) {
        if ug == [0; ELEMENTS] {
            return;
        }
        for e in 0..ELEMENTS {
            self.ledger.deposited_out_ug[e] += u128::from(ug[e]);
            self.ledger.deposit_in_transit_ug[e] += u128::from(ug[e]);
        }
        self.forage.deposit_organic(cell, ug);
    }

    /// Takes reloaded species data if it names the same species in the same order, and keeps the
    /// running data otherwise. Animals hold their elements, so the books are untouched.
    fn apply_reload(&mut self) {
        let Some(registry) = lock(&self.shared).new_registry.take() else {
            return;
        };
        let same = registry.len() == self.species.len()
            && registry
                .species()
                .iter()
                .zip(&self.species)
                .all(|(new, old)| new.name == old.spec.name);
        let result = if same {
            self.species = registry
                .species()
                .iter()
                .map(|s| SpeciesInfo::new(s, &self.cfg))
                .collect();
            Ok(())
        } else {
            Err("the species or their order changed; restart to apply".to_owned())
        };
        lock(&self.shared).reload_result = Some(result);
    }

    fn apply_commands(&mut self) {
        let spots = lock(&self.shared).new_understory.take();
        if let Some(spots) = spots {
            self.set_understory(spots);
        }
        let commands = std::mem::take(&mut lock(&self.shared).commands);
        for c in commands {
            match c {
                Command::Spawn {
                    species,
                    pos_m,
                    age_days,
                } => {
                    self.spawn(species, pos_m, age_days);
                }
                Command::CullSpecies(species, mode) => {
                    for i in 0..self.agents.len() {
                        if self.agents[i].species == species && self.agents[i].died.is_none() {
                            self.remove_body(i, DeathCause::Cull, mode == CullMode::Harvest);
                        }
                    }
                }
                Command::Cull(id, mode) => {
                    if let Some(i) = self.index_of(id).filter(|&i| self.agents[i].died.is_none()) {
                        self.remove_body(i, DeathCause::Cull, mode == CullMode::Harvest);
                    }
                }
            }
        }
    }

    /// Hands what the plants gave up last tick to the animals that asked for it: each cell's
    /// result is split among its requesters in proportion to their requests, in id order, with
    /// the integer remainder to the last. A share whose animal is gone goes straight back to
    /// the soil.
    fn take_results(&mut self) {
        let results = self.forage.take_graze_results();
        let pending = std::mem::take(&mut self.pending_prev);
        for r in results {
            for e in 0..ELEMENTS {
                self.ledger.foraged_in_ug[e] += u128::from(r.elements_ug[e]);
            }
            self.stats.grazed_mg += r.biomass_mg;
            let reqs = pending.get(&r.cell).map_or(&[][..], Vec::as_slice);
            let total: u128 = reqs.iter().map(|&(_, mg)| u128::from(mg)).sum();
            if total == 0 {
                self.deposit(r.cell, r.elements_ug);
                continue;
            }
            let (mut left_mg, mut left_ug) = (r.biomass_mg, r.elements_ug);
            for (k, &(id, req)) in reqs.iter().enumerate() {
                let last = k + 1 == reqs.len();
                let part = |v: u64| (u128::from(v) * u128::from(req) / total) as u64;
                let share_mg = if last { left_mg } else { part(r.biomass_mg) };
                let share_ug: [u64; ELEMENTS] = std::array::from_fn(|e| {
                    if last {
                        left_ug[e]
                    } else {
                        part(r.elements_ug[e])
                    }
                });
                left_mg -= share_mg;
                for e in 0..ELEMENTS {
                    left_ug[e] -= share_ug[e];
                }
                match self.index_of(id).filter(|&j| self.agents[j].died.is_none()) {
                    Some(j) => self.eat(j, share_ug, share_mg as f64 * 1.0e-6, r.cell),
                    None => self.deposit(r.cell, share_ug),
                }
            }
        }
    }

    pub(crate) fn living_ug(&self) -> [u128; ELEMENTS] {
        let mut sum = [0u128; ELEMENTS];
        for a in &self.agents {
            for e in 0..ELEMENTS {
                sum[e] += u128::from(a.elements_ug[e]);
            }
        }
        sum
    }

    fn publish(&self, tick: u64) {
        let mut species: Vec<SpeciesCount> = self
            .species
            .iter()
            .map(|s| SpeciesCount {
                name: s.spec.name.clone(),
                display_name: s.spec.display_name.clone(),
                ..SpeciesCount::default()
            })
            .collect();
        let animals = self
            .agents
            .iter()
            .map(|a| {
                let mass_kg = a.mass_kg(&self.species[a.species.index()]);
                let c = &mut species[a.species.index()];
                c.count += 1;
                c.biomass_kg += mass_kg;
                AnimalView {
                    id: a.id,
                    species: a.species,
                    pos_m: a.pos_m,
                    yaw_rad: a.yaw_rad,
                    walk_phase: a.walk_phase,
                    state: a.state,
                    mass_kg: mass_kg as f32,
                    energy_frac: a.energy_frac,
                    elements_ug: a.elements_ug,
                }
            })
            .collect();
        let living_ug = self.living_ug();
        lock(&self.shared).snapshot = Arc::new(AnimalsSnapshot {
            tick,
            game_days: self.game_days,
            animals,
            species,
            ledger: self.ledger,
            living_ug,
            ledger_ok: self.ledger.check(&living_ug).is_empty(),
            stats: self.stats,
        });
    }
}

impl Subsystem for Animals {
    fn name(&self) -> &str {
        "animals"
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        // The animals look at voxels where they walk, not when a chunk changes; a chunk that is
        // not settled would stay awake for every subsystem.
        for c in ctx.pending_chunks() {
            ctx.settle(c);
        }
        let ctx = &*ctx;
        self.ledger.deposit_in_transit_ug = [0; ELEMENTS];
        self.apply_reload();
        self.apply_commands();
        self.take_results();
        let dt_days = self.cfg.days(ctx.dt_s);
        self.game_days += dt_days;

        let map = self.forage.map();
        let field = self.moisture.clone();
        let frozen = field.as_ref().and_then(|m| m.frozen());
        let moisture: Option<&dyn SoilMoisture> = frozen.as_deref().or(field.as_deref());
        let cell_m = self.cfg.grid_cell_m;
        let hunters = Grid::build(cell_m, &self.agents, |a| {
            self.species[a.species.index()].hunts
        });
        let everyone = Grid::build(cell_m, &self.agents, |_| true);
        // Lent to the steps (they borrow the animals mutably) and put back after them.
        let understory = std::mem::take(&mut self.understory);
        let rng = |parts: &[u64]| ctx.rng(parts);
        let env = Env {
            terrain: Terrain {
                world: &*ctx.world,
                registry: ctx.registry,
                moisture,
                step_voxels: self.cfg.step_voxels,
                max_wade_depth_m: self.cfg.max_wade_depth_m,
            },
            map: &map,
            hunters: &hunters,
            everyone: &everyone,
            understory: &understory,
            rng: &rng,
            tick: ctx.tick.0,
            dt_s: ctx.dt_s,
            dt_days,
        };
        for i in 0..self.agents.len() {
            self.step(i, &env);
        }
        self.understory = understory;
        self.agents.append(&mut self.births);
        self.agents.retain(|a| a.died.is_none());
        self.pending_prev = std::mem::take(&mut self.pending_now);
        self.publish(ctx.tick.0);
        if std::mem::take(&mut lock(&self.shared).save_wanted) {
            let save = self.to_save();
            lock(&self.shared).save = Some(save);
        }
    }

    fn wake_policy(&self) -> WakePolicy {
        WakePolicy {
            reach_voxels: 0,
            own_reach_voxels: 0,
            on_value_changes: false,
        }
    }

    fn invariants(&self, _world: &cw_voxel::VoxelWorld) -> InvariantReport {
        let mut violations = self.ledger.check(&self.living_ug());
        if !self.agents.windows(2).all(|w| w[0].id < w[1].id) {
            violations.push("animals are not sorted by id".to_owned());
        }
        for a in &self.agents {
            let ok = a.pos_m.is_finite()
                && (0.0..=1.0).contains(&a.energy_frac)
                && (0.0..=1.0).contains(&a.hydration_frac);
            if !ok {
                violations.push(format!("animal {} has an invalid state", a.id.0));
            }
        }
        InvariantReport { violations }
    }

    fn state_hash(&self) -> u64 {
        let mut h = Fnv(0xcbf2_9ce4_8422_2325);
        h.u64(self.next_id);
        h.u64(self.understory.hash());
        for a in &self.agents {
            h.u64(a.id.0);
            h.u64(u64::from(a.species.0));
            for v in [a.pos_m.x, a.pos_m.y, a.pos_m.z, a.age_days] {
                h.u64(v.to_bits());
            }
            for v in [
                a.energy_frac,
                a.hydration_frac,
                a.yaw_rad,
                a.repro_cooldown_days,
            ] {
                h.u64(u64::from(v.to_bits()));
            }
            h.u64(u64::from(a.state.code()));
            for e in a.elements_ug {
                h.u64(e);
            }
        }
        for l in [
            &self.ledger.spawned_ug,
            &self.ledger.foraged_in_ug,
            &self.ledger.deposited_out_ug,
            &self.ledger.respired_out_ug,
            &self.ledger.harvested_out_ug,
        ] {
            for v in l {
                h.u64(*v as u64);
                h.u64((*v >> 64) as u64);
            }
        }
        h.0
    }

    fn summary(&self) -> Option<String> {
        let s = &self.stats;
        Some(format!(
            "{} animals, {} births, {} kills, {} starved, {} dehydrated, {} old, {} culled, grazed {:.3} kg, C living {:.1} g respired {:.1} g deposited {:.1} g",
            self.agents.len(),
            s.births,
            s.kills,
            s.starved,
            s.dehydrated,
            s.aged,
            s.culled,
            s.grazed_mg as f64 * 1.0e-6,
            self.living_ug()[0] as f64 * 1.0e-6,
            self.ledger.respired_out_ug[0] as f64 * 1.0e-6,
            self.ledger.deposited_out_ug[0] as f64 * 1.0e-6,
        ))
    }
}
