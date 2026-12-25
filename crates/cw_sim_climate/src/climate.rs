//! The climate model: a 2D grid of blocks of 12.8 m over the simulated window, with air
//! temperature, water vapour, cloud water, snow and the liquid water sent to the ground, driven by
//! the sun, the plan's annual means and weather events. See ADR 0007.
//!
//! Water is counted in hydro units (HU: 1 um of depth over one 0.4 m hydro cell, 1.6e-7 m3), as
//! integers, and every move is booked once: the [`Ledger`] closes exactly, at every update.

use crate::air::{
    Climatology, FREEZING_POINT_K, SolarTime, cloud_fraction, outside_humidity,
    saturation_column_mm, snow_fraction,
};
use crate::config::ClimateConfig;
use crate::events::{EventId, EventKind, EventSchedule, Footprint, WeatherEvent};
use crate::handle::{ClimateHandle, ClimateSnapshot, Shared};
use crate::wind::{BlockTerrain, block_wind_m_s, gust_m_s, synoptic_wind_m_s};
use cw_core::time::TICK_DT_S;
use cw_sim::climate::{
    AmbientAir, BLOCK_CELLS, BlockFlow, ClimatePort, ClimateWindow, SourceField,
    WINDOW_ALIGN_CELLS, block_of_cell,
};
use cw_sim::units::CELL_SIZE_M;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Hydro cells in one block.
pub const CELLS_PER_BLOCK: f64 = (BLOCK_CELLS * BLOCK_CELLS) as f64;
/// HU in one millimetre of water over a block (1000 um times the cells of the block).
pub const HU_PER_MM: f64 = 1000.0 * CELLS_PER_BLOCK;
/// Block width in metres.
pub const BLOCK_SIZE_M: f64 = BLOCK_CELLS as f64 * CELL_SIZE_M;
/// A snow store below this many HU melts completely in one update (otherwise at most half).
const MELT_REMAINDER_HU: f64 = 2048.0;
/// Largest ratio of the evaporation demand to its reference (a bone-dry day).
const MAX_DRYNESS_RATIO: f64 = 2.5;
/// Share of the sunlight a full overcast removes (Kasten and Czeplak 1980: `1 - 0.75 n^3.4`).
const OVERCAST_REMOVAL: f64 = 0.75;
/// Exponent of the cloud cover in the same law.
const OVERCAST_EXPONENT: f64 = 3.4;

/// Where all the water went, in HU, since the climate began. Every move is booked once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    /// Evaporated from the surface water of the hydro window into the air (reported by the hydro).
    pub evaporated_hu: u64,
    /// Transpired by plants into the air (reported through the port; task B of M7a).
    pub transpired_hu: u64,
    /// Vapour that flowed into the window from the outside air (relaxation to the outside humidity).
    pub import_relax_hu: u64,
    /// Vapour that flowed out of the window to the outside air.
    pub export_relax_hu: u64,
    /// Water that storms and cloudbursts bring in from outside their cells: the moisture
    /// convergence that feeds them (rain that falls from it, and its snow).
    pub import_event_hu: u64,
    /// Water the stores could not give for a delivery that exceeded them (the hydro dithers its
    /// rain; never more than a few HU, counted as imported).
    pub import_overdraft_hu: u64,
    /// Water delivered to a block that had left the window (counted as imported when it lands).
    pub import_late_hu: u64,
    /// Water evaporated or transpired into a block that had left the window (counted as exported).
    pub export_late_hu: u64,
    /// Content of blocks that entered the window.
    pub entered_hu: u64,
    /// Content of blocks that left the window.
    pub exited_hu: u64,
    /// Liquid water delivered to the ground (equals the rain of the hydro ledger once settled).
    pub to_hydro_hu: u64,
}

impl Ledger {
    /// Everything that came into the stores.
    pub fn inflow_hu(&self) -> u64 {
        self.evaporated_hu
            + self.transpired_hu
            + self.import_relax_hu
            + self.import_event_hu
            + self.import_overdraft_hu
            + self.import_late_hu
            + self.entered_hu
    }

    /// Everything that went out of the stores.
    pub fn outflow_hu(&self) -> u64 {
        self.to_hydro_hu + self.export_relax_hu + self.export_late_hu + self.exited_hu
    }

    /// Border flux: what crossed the edge of the window or of the cell of the event in both
    /// directions, net inflow.
    pub fn border_net_hu(&self) -> i64 {
        (self.import_relax_hu
            + self.import_event_hu
            + self.import_overdraft_hu
            + self.import_late_hu
            + self.entered_hu) as i64
            - (self.export_relax_hu + self.export_late_hu + self.exited_hu) as i64
    }
}

/// Water held by the climate, in HU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stores {
    /// Water vapour.
    pub vapour_hu: i64,
    /// Cloud water.
    pub cloud_hu: i64,
    /// Snow (water equivalent).
    pub snow_hu: i64,
}

impl Stores {
    /// All of it.
    pub fn total_hu(&self) -> i64 {
        self.vapour_hu + self.cloud_hu + self.snow_hu
    }
}

/// What the climate says about one block.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlockReading {
    /// Air temperature in K at the ground.
    pub temperature_k: f32,
    /// Relative humidity, 0 to 1.
    pub relative_humidity: f32,
    /// Cloud water as a column depth in mm.
    pub cloud_mm: f32,
    /// Snow on the ground in mm of water.
    pub snow_mm: f32,
    /// Precipitation (rain and snow) over the last update in mm/h.
    pub precipitation_mm_h: f32,
    /// Evaporation demand of open water in mm/day.
    pub evaporation_mm_day: f32,
    /// Sunlight at the ground in W/m2 (0 at night).
    pub insolation_w_m2: f32,
    /// Surface wind (x, z) in m/s: the synoptic wind with gusts, storm downdrafts and the
    /// channelling of the terrain (see `crate::wind`).
    pub wind_xz: [f32; 2],
}

#[derive(Clone, Debug)]
struct Block {
    // Fixed by the place (recomputed when the block enters, not saved).
    centre_m: (f64, f64),
    latitude_deg: f64,
    mean_t_k: f64,
    ground_m: f64,
    terrain: BlockTerrain,
    wet_factor: f64,
    rh_outside: f64,
    // State (saved).
    temp_k: f64,
    anomaly_k: f64,
    vapour_hu: i64,
    cloud_hu: i64,
    snow_hu: i64,
    snow_carry: f64,
    cmd_event_hu: f64,
    cmd_drizzle_hu: f64,
    cmd_melt_hu: f64,
    /// Fraction of an HU commanded and not yet settled while no hydro is attached.
    virtual_carry: f64,
    // Outputs of the last update.
    reading: BlockReading,
}

/// A block's coordinates and the grid they belong to.
#[derive(Clone, Debug, Default)]
struct Grid {
    block0: (i32, i32),
    size: (i32, i32),
    blocks: Vec<Block>,
}

impl Grid {
    fn index(&self, block: (i32, i32)) -> Option<usize> {
        let (x, z) = (block.0 - self.block0.0, block.1 - self.block0.1);
        if x < 0 || z < 0 || x >= self.size.0 || z >= self.size.1 {
            return None;
        }
        Some((z * self.size.0 + x) as usize)
    }
}

/// The climate subsystem state. `cw_sim::Subsystem` is implemented in [`crate::subsystem`].
pub struct Climate {
    pub(crate) cfg: ClimateConfig,
    climatology: Arc<dyn Climatology>,
    seed: u64,
    events: EventSchedule,
    /// Footprints of events that were placed when they started.
    placed: BTreeMap<EventId, Footprint>,
    pub(crate) port: Option<ClimatePort>,
    window: Option<ClimateWindow>,
    grid: Grid,
    /// Ticks the climate has run.
    pub(crate) ticks: u64,
    /// Diagnostic: the climate does nothing at all (a subsystem that is registered and idle).
    idle: bool,
    ledger: Ledger,
    fixed_sea_level_k: Option<f64>,
    focus_m: (f64, f64),
    own_window_cells: i32,
    pending_virtual: Vec<BlockFlow>,
    /// The window was set by hand and stays (unless a hydro window exists).
    window_pinned: bool,
    field_version: u64,
    ambient_version: u64,
    pub(crate) shared: Arc<Mutex<Shared>>,
    last_update_s: f64,
}

/// Largest window in cells the climate makes for itself without a hydro.
const DEFAULT_OWN_WINDOW_CELLS: i32 = 960;

impl Climate {
    /// A climate for a world, starting at the configured day and hour.
    pub fn new(
        cfg: ClimateConfig,
        climatology: Arc<dyn Climatology>,
        seed: u64,
    ) -> (Self, ClimateHandle) {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let events = EventSchedule::new(&cfg, seed);
        let climate = Self {
            cfg,
            climatology,
            seed,
            events,
            placed: BTreeMap::new(),
            port: None,
            window: None,
            grid: Grid::default(),
            ticks: 0,
            idle: false,
            ledger: Ledger::default(),
            fixed_sea_level_k: None,
            focus_m: (0.0, 0.0),
            own_window_cells: DEFAULT_OWN_WINDOW_CELLS,
            pending_virtual: Vec::new(),
            window_pinned: false,
            field_version: 0,
            ambient_version: 0,
            shared: Arc::clone(&shared),
            last_update_s: 0.0,
        };
        (climate, ClimateHandle::new(shared))
    }

    /// Connects the climate to the hydro and the atmosphere.
    pub fn set_port(&mut self, port: ClimatePort) {
        self.port = Some(port);
    }

    /// The seed of the world.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The parameters.
    pub fn config(&self) -> &ClimateConfig {
        &self.cfg
    }

    /// Sets the size of the window the climate makes for itself when no hydro window exists
    /// (cells of 0.4 m, rounded to a multiple of 16).
    pub fn set_own_window_cells(&mut self, cells: i32) {
        self.own_window_cells =
            (cells.max(WINDOW_ALIGN_CELLS) / WINDOW_ALIGN_CELLS) * WINDOW_ALIGN_CELLS;
    }

    /// Sets the window directly (tests; with a hydro the window follows the hydro's).
    pub fn set_window(&mut self, window: ClimateWindow) {
        self.window_pinned = true;
        self.change_window(Some(window));
    }

    /// The window of the grid.
    pub fn window(&self) -> Option<ClimateWindow> {
        self.window
    }

    /// Centre of the player's interest in world metres: the window follows it when there is no
    /// hydro window.
    pub fn set_focus(&mut self, x_m: f64, z_m: f64) {
        self.focus_m = (x_m, z_m);
    }

    /// Makes the climate a constant one with this air temperature at sea level in K (no seasons,
    /// no daily cycle, no weather anomalies), or restores the normal climate with `None`
    /// (the demo option `ambient_sea_level_c`).
    pub fn set_fixed_sea_level_temperature_k(&mut self, t_k: Option<f64>) {
        self.fixed_sea_level_k = t_k;
    }

    /// Simulated seconds on the climate clock.
    pub fn time_s(&self) -> f64 {
        self.ticks as f64 * TICK_DT_S
    }

    /// Ticks the climate has run.
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    /// The booked water.
    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// Water held now.
    pub fn stores(&self) -> Stores {
        let mut s = Stores::default();
        for b in &self.grid.blocks {
            s.vapour_hu += b.vapour_hu;
            s.cloud_hu += b.cloud_hu;
            s.snow_hu += b.snow_hu;
        }
        s
    }

    /// Checks that the stores equal inflow minus outflow of the ledger, and that no store is
    /// negative.
    pub fn check_ledger(&self) -> Result<(), String> {
        let stores = self.stores().total_hu();
        let expected = self.ledger.inflow_hu() as i128 - self.ledger.outflow_hu() as i128;
        if i128::from(stores) != expected {
            return Err(format!(
                "stores hold {stores} HU, the ledger expects {expected} (in {}, out {})",
                self.ledger.inflow_hu(),
                self.ledger.outflow_hu()
            ));
        }
        for (i, b) in self.grid.blocks.iter().enumerate() {
            if b.vapour_hu < 0 || b.cloud_hu < 0 || b.snow_hu < 0 {
                return Err(format!(
                    "block {i} has a negative store (vapour {}, cloud {}, snow {})",
                    b.vapour_hu, b.cloud_hu, b.snow_hu
                ));
            }
        }
        Ok(())
    }

    /// The readings of the blocks, row-major from the first block, with the grid description.
    pub fn readings(&self) -> (ClimateWindow, (i32, i32), (i32, i32), Vec<BlockReading>) {
        (
            self.window.unwrap_or(ClimateWindow {
                origin_cell: (0, 0),
                cells: 0,
            }),
            self.grid.block0,
            self.grid.size,
            self.grid.blocks.iter().map(|b| b.reading).collect(),
        )
    }

    /// The reading of the block that contains the world position, if it is in the grid.
    pub fn reading_at(&self, x_m: f64, z_m: f64) -> Option<BlockReading> {
        let cell = |m: f64| block_of_cell((m / CELL_SIZE_M).floor() as i32);
        self.grid
            .index((cell(x_m), cell(z_m)))
            .map(|i| self.grid.blocks[i].reading)
    }

    /// Starts an event at absolute simulated time (see [`WeatherEvent`]).
    pub fn trigger_event(&mut self, event: WeatherEvent) {
        self.events.add_manual(event);
    }

    /// Starts a storm over the whole window now: peak in mm/h, duration in seconds.
    pub fn trigger_storm_now(&mut self, peak_mm_h: f64, duration_s: f64) {
        let e = WeatherEvent::storm(self.time_s(), duration_s, peak_mm_h, Footprint::Everywhere);
        self.events.add_manual(e);
    }

    /// Books water transpired by plants into a block (the caller took it from the soil store);
    /// delivered like a flow of the hydro at the next update.
    pub fn book_transpiration(&mut self, block: (i32, i32), hu: u64) {
        self.pending_virtual.push(BlockFlow {
            block,
            transpired_hu: hu,
            ..BlockFlow::default()
        });
    }

    /// Makes the climate do nothing (a diagnostic of what registering it costs).
    pub fn set_idle(&mut self, idle: bool) {
        self.idle = idle;
    }

    /// Advances the climate by one simulation tick.
    pub fn tick(&mut self) {
        if self.idle {
            return;
        }
        if self
            .ticks
            .is_multiple_of(u64::from(self.cfg.update_interval_ticks))
        {
            self.update();
        }
        self.ticks += 1;
        let checkpoint = {
            let mut s = crate::handle::lock(&self.shared);
            let interval = s.checkpoint_interval_ticks;
            let due = interval > 0 && self.ticks.is_multiple_of(interval);
            std::mem::take(&mut s.want_checkpoint) || due
        };
        if checkpoint {
            let bytes = self.encode_state();
            crate::handle::lock(&self.shared).checkpoint = Some(bytes);
        }
    }

    /// Advances by `n` ticks.
    pub fn run_ticks(&mut self, n: u64) {
        for _ in 0..n {
            self.tick();
        }
    }

    // ---- window -----------------------------------------------------------------------------

    fn own_window(&self) -> ClimateWindow {
        let n = self.own_window_cells;
        let align = |m: f64| {
            let c = (m / CELL_SIZE_M).floor() as i32 - n / 2;
            c.div_euclid(WINDOW_ALIGN_CELLS) * WINDOW_ALIGN_CELLS
        };
        ClimateWindow {
            origin_cell: (align(self.focus_m.0), align(self.focus_m.1)),
            cells: n,
        }
    }

    fn desired_window(&self) -> ClimateWindow {
        if let Some(w) = self.port.as_ref().and_then(ClimatePort::hydro_window) {
            return w;
        }
        if let (true, Some(w)) = (self.window_pinned, self.window) {
            return w;
        }
        // Without a hydro window the climate keeps its own window until the focus is a quarter
        // of the window away from its centre (hysteresis).
        let own = self.own_window();
        match self.window {
            Some(w) if w.cells == own.cells => {
                let dx = (own.origin_cell.0 - w.origin_cell.0).abs();
                let dz = (own.origin_cell.1 - w.origin_cell.1).abs();
                if dx.max(dz) < w.cells / 4 { w } else { own }
            }
            _ => own,
        }
    }

    fn make_block(&self, block: (i32, i32), t_s: f64) -> Block {
        let centre = (
            f64::from(block.0 * BLOCK_CELLS + BLOCK_CELLS / 2) * CELL_SIZE_M,
            f64::from(block.1 * BLOCK_CELLS + BLOCK_CELLS / 2) * CELL_SIZE_M,
        );
        let cl = &self.climatology;
        let ground_m = cl.ground_height_m(centre.0, centre.1);
        let precip = cl.annual_precipitation_mm(centre.0, centre.1);
        let mut b = Block {
            centre_m: centre,
            latitude_deg: cl.latitude_deg(centre.0, centre.1),
            mean_t_k: cl.mean_temperature_k(centre.0, centre.1),
            ground_m,
            terrain: BlockTerrain::sample(
                |x, z| cl.ground_height_m(x, z),
                centre.0,
                centre.1,
                BLOCK_SIZE_M,
            ),
            wet_factor: (precip / self.cfg.wetness_reference_mm)
                .max(0.0)
                .sqrt()
                .clamp(0.3, 3.0),
            rh_outside: outside_humidity(&self.cfg, precip),
            temp_k: 0.0,
            anomaly_k: 0.0,
            vapour_hu: 0,
            cloud_hu: 0,
            snow_hu: 0,
            snow_carry: 0.0,
            cmd_event_hu: 0.0,
            cmd_drizzle_hu: 0.0,
            cmd_melt_hu: 0.0,
            virtual_carry: 0.0,
            reading: BlockReading::default(),
        };
        let time = SolarTime::at(&self.cfg, t_s);
        let t_out = self.outside_temperature(&b, &time);
        b.temp_k = t_out;
        let cap = saturation_column_mm(&self.cfg, t_out) * HU_PER_MM;
        b.vapour_hu = (b.rh_outside * cap) as i64;
        b
    }

    fn change_window(&mut self, window: Option<ClimateWindow>) {
        if window == self.window {
            return;
        }
        let t_s = self.time_s();
        let mut old = std::mem::take(&mut self.grid);
        self.window = window;
        let Some(w) = window else {
            for b in &old.blocks {
                self.ledger.exited_hu += (b.vapour_hu + b.cloud_hu + b.snow_hu) as u64;
            }
            return;
        };
        let size = w.blocks();
        let block0 = w.first_block();
        let mut blocks = Vec::with_capacity((size.0 * size.1) as usize);
        let mut kept = vec![false; old.blocks.len()];
        for bz in 0..size.1 {
            for bx in 0..size.0 {
                let id = (block0.0 + bx, block0.1 + bz);
                if let Some(i) = old.index(id) {
                    kept[i] = true;
                    blocks.push(old.blocks[i].clone());
                } else {
                    let b = self.make_block(id, t_s);
                    self.ledger.entered_hu += b.vapour_hu as u64;
                    blocks.push(b);
                }
            }
        }
        for (i, b) in old.blocks.drain(..).enumerate() {
            if !kept[i] {
                self.ledger.exited_hu += (b.vapour_hu + b.cloud_hu + b.snow_hu) as u64;
            }
        }
        self.grid = Grid {
            block0,
            size,
            blocks,
        };
    }

    // ---- physics ----------------------------------------------------------------------------

    /// Air temperature outside the window (closed form: the annual mean, the seasonal cycle and
    /// the clear-sky daily cycle).
    fn outside_temperature(&self, b: &Block, time: &SolarTime) -> f64 {
        if let Some(sea) = self.fixed_sea_level_k {
            return sea
                - self.cfg.lapse_rate_k_per_m * (b.ground_m - self.climatology.sea_level_y_m());
        }
        let amplitude = self.cfg.annual_amplitude_at(b.latitude_deg);
        let hemisphere = if b.latitude_deg < 0.0 { -1.0 } else { 1.0 };
        b.mean_t_k
            + hemisphere * amplitude * time.season_cos(&self.cfg)
            + self.cfg.daily_amplitude_k * time.day_cos(&self.cfg)
    }

    /// Settles what the hydro (or the climate itself) reports as delivered and taken.
    fn apply_flows(&mut self, flows: Vec<BlockFlow>) {
        for f in flows {
            let liquid = f.liquid_hu as i64;
            let Some(i) = self.grid.index(f.block) else {
                // A block that left the window: the water it had was exported with it.
                self.ledger.to_hydro_hu += f.liquid_hu;
                self.ledger.import_late_hu += f.liquid_hu;
                self.ledger.evaporated_hu += f.evaporated_hu;
                self.ledger.transpired_hu += f.transpired_hu;
                self.ledger.export_late_hu += f.evaporated_hu + f.transpired_hu;
                continue;
            };
            let b = &mut self.grid.blocks[i];
            if liquid > 0 {
                let total = b.cmd_event_hu + b.cmd_drizzle_hu + b.cmd_melt_hu;
                let (melt, event) = if total > 0.0 {
                    let melt = ((liquid as f64) * b.cmd_melt_hu / total).round() as i64;
                    let melt = melt.clamp(0, liquid);
                    let event = ((liquid as f64) * b.cmd_event_hu / total).round() as i64;
                    (melt, event.clamp(0, liquid - melt))
                } else {
                    (0, liquid)
                };
                let drizzle = liquid - melt - event;
                let take_melt = melt.min(b.snow_hu.max(0));
                b.snow_hu -= take_melt;
                let take_drizzle = drizzle.min(b.cloud_hu.max(0));
                b.cloud_hu -= take_drizzle;
                self.ledger.to_hydro_hu += f.liquid_hu;
                self.ledger.import_event_hu += event as u64;
                self.ledger.import_overdraft_hu +=
                    ((melt - take_melt) + (drizzle - take_drizzle)) as u64;
            }
            b.vapour_hu += (f.evaporated_hu + f.transpired_hu) as i64;
            self.ledger.evaporated_hu += f.evaporated_hu;
            self.ledger.transpired_hu += f.transpired_hu;
        }
    }

    fn update(&mut self) {
        let dt_s = f64::from(self.cfg.update_interval_ticks) * TICK_DT_S;
        let t_s = self.time_s();
        // Controls from the handle and the port.
        self.read_shared();
        if let Some(port) = &self.port {
            for r in port.take_storm_requests() {
                let e = WeatherEvent::storm(t_s, r.duration_s, r.peak_mm_h, Footprint::Everywhere);
                self.events.add_manual(e);
            }
        }
        // Window.
        let want = self.desired_window();
        self.change_window(Some(want));
        // Flows of the last interval.
        let mut flows = self
            .port
            .as_ref()
            .map(ClimatePort::take_flows)
            .unwrap_or_default();
        flows.append(&mut std::mem::take(&mut self.pending_virtual));
        self.apply_flows(flows);
        self.step_blocks(t_s, dt_s);
        self.last_update_s = t_s;
        self.publish(t_s);
    }

    fn read_shared(&mut self) {
        let (focus, events, storms, fixed) = {
            let mut s = crate::handle::lock(&self.shared);
            (
                s.focus.take(),
                std::mem::take(&mut s.events),
                std::mem::take(&mut s.storms),
                s.fixed.take(),
            )
        };
        let now_s = self.time_s();
        for r in storms {
            let e = WeatherEvent::storm(now_s, r.duration_s, r.peak_mm_h, Footprint::Everywhere);
            self.events.add_manual(e);
        }
        if let Some(f) = focus {
            self.focus_m = f;
        }
        for e in events {
            self.events.add_manual(e);
        }
        if let Some(f) = fixed {
            self.fixed_sea_level_k = f;
        }
    }

    /// The footprints and weights of the events active in `[t0, t0 + dt)`, resolved against the
    /// window.
    fn active_events(&mut self, t0_s: f64, dt_s: f64) -> Vec<(WeatherEvent, Footprint)> {
        let (centre, half) = match self.window {
            Some(w) => (
                (
                    (f64::from(w.origin_cell.0) + 0.5 * f64::from(w.cells)) * CELL_SIZE_M,
                    (f64::from(w.origin_cell.1) + 0.5 * f64::from(w.cells)) * CELL_SIZE_M,
                ),
                0.5 * f64::from(w.cells) * CELL_SIZE_M,
            ),
            None => (self.focus_m, 0.0),
        };
        let mut out = Vec::new();
        for (id, e) in self.events.events_between(t0_s, t0_s + dt_s) {
            let fp = *self
                .placed
                .entry(id)
                .or_insert_with(|| e.footprint.placed(centre, half));
            out.push((e, fp));
        }
        // Forget the places of events that ended.
        if self.placed.len() > 64 {
            let live: Vec<EventId> = self
                .events
                .events_between(t0_s, t0_s + dt_s)
                .iter()
                .map(|(id, _)| *id)
                .collect();
            self.placed.retain(|id, _| live.contains(id));
        }
        out
    }

    fn step_blocks(&mut self, t_s: f64, dt_s: f64) {
        let cfg = self.cfg.clone();
        let t_mid = t_s + 0.5 * dt_s;
        let time = SolarTime::at(&cfg, t_mid);
        let events = self.active_events(t_s, dt_s);
        let fixed = self.fixed_sea_level_k.is_some();
        let ticks_per_update = f64::from(cfg.update_interval_ticks);
        let relax_k = 1.0 - (-dt_s / cfg.vapour_exchange_time_s).exp();
        let convert_k = 1.0 - (-dt_s / cfg.cloud_conversion_time_s).exp();
        let anomaly_k = 1.0 - (-dt_s / cfg.anomaly_relax_time_s).exp();
        let threshold_hu = cfg.cloud_threshold_mm * HU_PER_MM;
        let ddf_hu_per_k_s = cfg.degree_day_mm_per_k_day / cfg.day_length_s * HU_PER_MM;
        let synoptic = synoptic_wind_m_s(&cfg.wind, self.seed, t_mid / cfg.day_length_s);
        // Drought factors are the same everywhere.
        let (mut rain_scale, mut humidity_scale, mut evap_scale, mut drought) =
            (1.0f64, 1.0f64, 1.0f64, 0.0f64);
        for (e, _) in &events {
            if e.kind == EventKind::Drought {
                let s = e.shape(t_mid);
                rain_scale *= 1.0 - s * (1.0 - cfg.drought.rain_factor);
                humidity_scale *= 1.0 - s * (1.0 - cfg.drought.humidity_factor);
                evap_scale *= 1.0 + s * (cfg.drought.evaporation_factor - 1.0);
                drought = drought.max(s);
            }
        }
        let mut field = SourceField {
            version: self.field_version + 1,
            block0: self.grid.block0,
            blocks: self.grid.size,
            liquid_um: Vec::with_capacity(self.grid.blocks.len()),
            evap_um: Vec::with_capacity(self.grid.blocks.len()),
        };
        let mut ledger = self.ledger;
        let mut virtual_flows = Vec::new();
        let hydro_attached = self.port.as_ref().is_some_and(ClimatePort::hydro_attached);
        let block0 = self.grid.block0;
        let size = self.grid.size;
        let mut blocks = std::mem::take(&mut self.grid.blocks);
        for (n, b) in blocks.iter_mut().enumerate() {
            let id = (block0.0 + n as i32 % size.0, block0.1 + n as i32 / size.0);
            // Rain of events at the block, in m/s, and the cooling they bring.
            let mut event_m_s = 0.0;
            let mut cooling = 0.0;
            for (e, fp) in &events {
                if e.kind == EventKind::Drought {
                    continue;
                }
                let w = fp.weight(b.centre_m.0, b.centre_m.1);
                if w > 0.0 {
                    event_m_s += e.rate_m_s(t_mid) * w * b.wet_factor * rain_scale;
                    cooling += e.shape(t_mid) * w;
                }
            }
            // Temperature.
            let t_out = self.outside_temperature(b, &time);
            let cloud_mm = b.cloud_hu as f64 / HU_PER_MM;
            let cloud = cloud_fraction(&cfg, cloud_mm);
            let diurnal_damp = if fixed {
                0.0
            } else {
                cfg.daily_amplitude_k * time.day_cos(&cfg) * cfg.daily_cloud_damping * cloud
            };
            if fixed {
                b.anomaly_k = 0.0;
            } else {
                let target =
                    -cfg.storm_cooling_k * cooling.min(1.0) + cfg.drought_warming_k * drought;
                b.anomaly_k += (target - b.anomaly_k) * anomaly_k;
            }
            b.temp_k = t_out - diurnal_damp + b.anomaly_k;
            // Vapour: relaxation to the outside air, then condensation.
            let cap_out = saturation_column_mm(&cfg, t_out) * HU_PER_MM;
            let v_out = b.rh_outside * humidity_scale * cap_out;
            let flux = ((v_out - b.vapour_hu as f64) * relax_k) as i64;
            b.vapour_hu += flux;
            if flux >= 0 {
                ledger.import_relax_hu += flux as u64;
            } else {
                ledger.export_relax_hu += (-flux) as u64;
            }
            let cap = (saturation_column_mm(&cfg, b.temp_k) * HU_PER_MM) as i64;
            if b.vapour_hu > cap {
                b.cloud_hu += b.vapour_hu - cap;
                b.vapour_hu = cap;
            } else if b.cloud_hu > 0 {
                let back = b.cloud_hu.min(cap - b.vapour_hu);
                b.vapour_hu += back;
                b.cloud_hu -= back;
            }
            // Drizzle from the cloud: snow goes to the ground store at once, rain is commanded
            // to the hydro and debited when it falls.
            let snow_share = snow_fraction(&cfg, b.temp_k);
            let mut drizzle_hu = 0.0;
            let c = b.cloud_hu as f64;
            if c > threshold_hu {
                let p = ((c - threshold_hu) * convert_k).floor();
                let snow = (p * snow_share).floor() as i64;
                b.cloud_hu -= snow;
                b.snow_hu += snow;
                drizzle_hu = p - snow as f64;
            }
            // Rain and snow of events come from outside (the convergence that feeds them).
            let event_hu = event_m_s * dt_s * 1.0e6 * CELLS_PER_BLOCK;
            let snow_exact = event_hu * snow_share + b.snow_carry;
            let snow_event = snow_exact.floor();
            b.snow_carry = snow_exact - snow_event;
            b.snow_hu += snow_event as i64;
            ledger.import_event_hu += snow_event as u64;
            b.cmd_event_hu = event_hu * (1.0 - snow_share);
            b.cmd_drizzle_hu = drizzle_hu;
            // Snowmelt at the degree-day rate.
            let melt_potential = ddf_hu_per_k_s * (b.temp_k - cfg.melt_above_k).max(0.0) * dt_s;
            let snow = b.snow_hu as f64;
            let limit = if snow > MELT_REMAINDER_HU {
                0.5 * snow
            } else {
                snow
            };
            b.cmd_melt_hu = melt_potential.min(limit);
            // Output to the hydro.
            let liquid = b.cmd_event_hu + b.cmd_drizzle_hu + b.cmd_melt_hu;
            field
                .liquid_um
                .push((liquid / (CELLS_PER_BLOCK * ticks_per_update)) as f32);
            // Evaporation demand of open water.
            let sin_e = time.sin_elevation(&cfg, b.latitude_deg).max(0.0);
            let clear = cfg.solar_constant_w_m2 * cfg.clear_sky_transmittance * sin_e;
            let insolation = clear * (1.0 - OVERCAST_REMOVAL * cloud.powf(OVERCAST_EXPONENT));
            let sun = (insolation / (cfg.solar_constant_w_m2 * cfg.clear_sky_transmittance))
                .clamp(0.0, 1.0);
            let sun_factor =
                cfg.evaporation_night_fraction + (1.0 - cfg.evaporation_night_fraction) * sun;
            let rh = (b.vapour_hu as f64 / cap.max(1) as f64).clamp(0.0, 1.0);
            let dryness =
                ((1.0 - rh) / (1.0 - cfg.evaporation_reference_rh)).clamp(0.0, MAX_DRYNESS_RATIO);
            let evap_mm_day = if b.temp_k < FREEZING_POINT_K {
                0.0
            } else {
                cfg.evaporation_reference_mm_per_day
                    * (cfg.evaporation_gain_per_k
                        * (b.temp_k - cfg.evaporation_reference_temperature_k))
                        .exp()
                    * dryness
                    * sun_factor
                    * evap_scale
                    * cfg.evaporation_time_scale
            };
            field
                .evap_um
                .push((evap_mm_day * 1000.0 / 86_400.0 * TICK_DT_S) as f32);
            let precipitation_mm_h = (liquid + snow_event) / HU_PER_MM / (dt_s / 3600.0);
            let wind = block_wind_m_s(
                &cfg.wind,
                synoptic,
                gust_m_s(&cfg.wind, self.seed, id, t_mid),
                precipitation_mm_h,
                &b.terrain,
            );
            b.reading = BlockReading {
                temperature_k: b.temp_k as f32,
                relative_humidity: rh as f32,
                cloud_mm: (b.cloud_hu as f64 / HU_PER_MM) as f32,
                snow_mm: (b.snow_hu as f64 / HU_PER_MM) as f32,
                precipitation_mm_h: precipitation_mm_h as f32,
                evaporation_mm_day: evap_mm_day as f32,
                insolation_w_m2: insolation as f32,
                wind_xz: [wind[0] as f32, wind[1] as f32],
            };
            if !hydro_attached {
                // Without a hydro the water lands on nothing: settle it exactly as commanded
                // (carrying the fraction), at the next update.
                let exact = liquid + b.virtual_carry;
                let whole = exact.floor();
                b.virtual_carry = exact - whole;
                if whole > 0.0 {
                    virtual_flows.push(BlockFlow {
                        block: id,
                        liquid_hu: whole as u64,
                        ..BlockFlow::default()
                    });
                }
            }
        }
        self.grid.blocks = blocks;
        self.ledger = ledger;
        self.pending_virtual.append(&mut virtual_flows);
        self.field_version = field.version;
        if let Some(port) = &self.port {
            port.publish_field(field);
        }
    }

    /// The air of the window for the atmosphere: mean sea-level temperature and humidity.
    fn ambient(&self) -> Option<(f64, f64)> {
        if self.grid.blocks.is_empty() {
            return None;
        }
        let sea_y = self.climatology.sea_level_y_m();
        let n = self.grid.blocks.len() as f64;
        let t = self
            .grid
            .blocks
            .iter()
            .map(|b| b.temp_k + self.cfg.lapse_rate_k_per_m * (b.ground_m - sea_y))
            .sum::<f64>()
            / n;
        let (mut v, mut cap) = (0.0, 0.0);
        for b in &self.grid.blocks {
            v += b.vapour_hu as f64;
            cap += saturation_column_mm(&self.cfg, b.temp_k) * HU_PER_MM;
        }
        Some((t, (v / cap.max(1.0)).clamp(0.0, 1.0)))
    }

    fn publish(&mut self, t_s: f64) {
        let ambient = self.ambient();
        if let (Some(port), Some((t, rh))) = (&self.port, ambient) {
            self.ambient_version += 1;
            port.publish_ambient(AmbientAir {
                version: self.ambient_version,
                sea_level_temperature_k: t,
                relative_humidity: rh,
            });
        }
        let t_mid = t_s + 0.5 * f64::from(self.cfg.update_interval_ticks) * TICK_DT_S;
        let time = SolarTime::at(&self.cfg, t_mid);
        let latitude = self.grid.blocks.first().map_or(45.0, |b| b.latitude_deg);
        let (window, block0, size, readings) = self.readings();
        let synoptic = synoptic_wind_m_s(&self.cfg.wind, self.seed, t_mid / self.cfg.day_length_s);
        let snapshot = ClimateSnapshot {
            tick: self.ticks,
            time_s: t_s,
            game_day: t_s / self.cfg.day_length_s,
            synoptic_wind_xz: [synoptic[0] as f32, synoptic[1] as f32],
            day_of_year: time.day_of_year,
            hour: time.hour,
            season: time.season_name(&self.cfg, latitude),
            year_days: self.cfg.year_days,
            window: Some(window),
            block0,
            blocks: size,
            readings,
            ledger: self.ledger,
            stores: self.stores(),
            ambient_sea_level_k: ambient.map(|a| a.0),
        };
        crate::handle::lock(&self.shared).snapshot = Arc::new(snapshot);
    }

    /// A hash of the state (clock, stores, temperatures) for determinism tests.
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(self.ticks);
        for b in &self.grid.blocks {
            mix(b.vapour_hu as u64);
            mix(b.cloud_hu as u64);
            mix(b.snow_hu as u64);
            mix(b.temp_k.to_bits());
        }
        for v in [
            self.ledger.evaporated_hu,
            self.ledger.import_relax_hu,
            self.ledger.export_relax_hu,
            self.ledger.import_event_hu,
            self.ledger.to_hydro_hu,
        ] {
            mix(v);
        }
        h
    }

    // ---- save -------------------------------------------------------------------------------

    /// The state as bytes (see `crate::state`).
    pub fn encode_state(&self) -> Vec<u8> {
        crate::state::encode(&crate::state::Saved {
            ticks: self.ticks,
            window: self.window,
            block0: self.grid.block0,
            size: self.grid.size,
            blocks: self
                .grid
                .blocks
                .iter()
                .map(|b| crate::state::SavedBlock {
                    temp_k: b.temp_k,
                    anomaly_k: b.anomaly_k,
                    vapour_hu: b.vapour_hu,
                    cloud_hu: b.cloud_hu,
                    snow_hu: b.snow_hu,
                    snow_carry: b.snow_carry,
                    cmd: [b.cmd_event_hu, b.cmd_drizzle_hu, b.cmd_melt_hu],
                })
                .collect(),
            ledger: self.ledger,
            manual: self.events.manual().to_vec(),
            placed: self.placed.iter().map(|(k, v)| (*k, *v)).collect(),
        })
    }

    /// Restores a state written by [`Climate::encode_state`].
    pub fn load_state(&mut self, bytes: &[u8]) -> Result<(), crate::config::ClimateError> {
        let s = crate::state::decode(bytes)?;
        self.ticks = s.ticks;
        self.ledger = s.ledger;
        self.events.set_manual(s.manual);
        self.placed = s.placed.into_iter().collect();
        self.window = s.window;
        let t_s = self.time_s();
        let mut blocks = Vec::with_capacity(s.blocks.len());
        for (n, sb) in s.blocks.iter().enumerate() {
            let id = (
                s.block0.0 + n as i32 % s.size.0.max(1),
                s.block0.1 + n as i32 / s.size.0.max(1),
            );
            let mut b = self.make_block(id, t_s);
            b.temp_k = sb.temp_k;
            b.anomaly_k = sb.anomaly_k;
            b.vapour_hu = sb.vapour_hu;
            b.cloud_hu = sb.cloud_hu;
            b.snow_hu = sb.snow_hu;
            b.snow_carry = sb.snow_carry;
            b.cmd_event_hu = sb.cmd[0];
            b.cmd_drizzle_hu = sb.cmd[1];
            b.cmd_melt_hu = sb.cmd[2];
            blocks.push(b);
        }
        self.grid = Grid {
            block0: s.block0,
            size: s.size,
            blocks,
        };
        self.pending_virtual.clear();
        Ok(())
    }
}
