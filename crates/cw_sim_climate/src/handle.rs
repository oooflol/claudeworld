//! The thread-safe handle of the climate: controls from the app, and the state it publishes for
//! the HUD and the debug window.

use crate::climate::{BLOCK_SIZE_M, BlockReading, Ledger, Stores};
use crate::events::WeatherEvent;
use cw_sim::climate::{ClimateWindow, StormRequest};
use std::sync::{Arc, Mutex, MutexGuard};

/// Ticks between checkpoints of the climate state (the app writes them with its autosave).
pub const CHECKPOINT_INTERVAL_TICKS: u64 = 1200;

/// What the climate published at its last update.
#[derive(Clone, Debug, Default)]
pub struct ClimateSnapshot {
    /// Ticks the climate has run.
    pub tick: u64,
    /// Climate clock in simulated seconds.
    pub time_s: f64,
    /// Game days since the start of the world (the climate clock over the day length).
    pub game_day: f64,
    /// The synoptic wind over the window (x, z) in m/s, before gusts, storms and terrain: the
    /// wind the clouds drift with.
    pub synoptic_wind_xz: [f32; 2],
    /// Days since the March equinox.
    pub day_of_year: f64,
    /// Solar hour, 0 to 24.
    pub hour: f64,
    /// Season name at the first block's latitude.
    pub season: &'static str,
    /// Days per year.
    pub year_days: f64,
    /// The window of the grid, if any.
    pub window: Option<ClimateWindow>,
    /// Block indices of the first reading.
    pub block0: (i32, i32),
    /// Blocks per axis.
    pub blocks: (i32, i32),
    /// Readings of the blocks, row-major.
    pub readings: Vec<BlockReading>,
    /// The water ledger.
    pub ledger: Ledger,
    /// Water in the stores.
    pub stores: Stores,
    /// Air temperature of the window reduced to sea level, K.
    pub ambient_sea_level_k: Option<f64>,
}

impl ClimateSnapshot {
    /// The reading of the block that contains a world position.
    pub fn reading_at(&self, x_m: f64, z_m: f64) -> Option<BlockReading> {
        let block = |m: f64| (m / BLOCK_SIZE_M).floor() as i32;
        let (x, z) = (block(x_m) - self.block0.0, block(z_m) - self.block0.1);
        if x < 0 || z < 0 || x >= self.blocks.0 || z >= self.blocks.1 {
            return None;
        }
        self.readings.get((z * self.blocks.0 + x) as usize).copied()
    }
}

#[derive(Default)]
pub(crate) struct Shared {
    pub focus: Option<(f64, f64)>,
    pub events: Vec<WeatherEvent>,
    pub storms: Vec<StormRequest>,
    pub fixed: Option<Option<f64>>,
    pub snapshot: Arc<ClimateSnapshot>,
    pub want_checkpoint: bool,
    pub checkpoint: Option<Vec<u8>>,
    pub checkpoint_interval_ticks: u64,
}

pub(crate) fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Thread-safe handle to the climate subsystem. Cheap to clone.
#[derive(Clone)]
pub struct ClimateHandle {
    shared: Arc<Mutex<Shared>>,
}

impl ClimateHandle {
    pub(crate) fn new(shared: Arc<Mutex<Shared>>) -> Self {
        lock(&shared).checkpoint_interval_ticks = CHECKPOINT_INTERVAL_TICKS;
        Self { shared }
    }

    /// Where the player is, in world metres (the climate's own window follows it when there is
    /// no hydro window).
    pub fn set_focus(&self, x_m: f64, z_m: f64) {
        lock(&self.shared).focus = Some((x_m, z_m));
    }

    /// Starts a storm over the whole window now (debug UI).
    pub fn trigger_storm(&self, peak_mm_h: f64, duration_s: f64) {
        lock(&self.shared).storms.push(StormRequest {
            peak_mm_h,
            duration_s,
        });
    }

    /// Starts an event at absolute climate time (tests, scripted scenes).
    pub fn trigger_event(&self, event: WeatherEvent) {
        lock(&self.shared).events.push(event);
    }

    /// A constant climate with this sea-level air temperature in K, or the normal climate with
    /// `None` (the demo option `ambient_sea_level_c`).
    pub fn set_fixed_sea_level_temperature_k(&self, t_k: Option<f64>) {
        lock(&self.shared).fixed = Some(t_k);
    }

    /// What the climate published at its last update.
    pub fn snapshot(&self) -> Arc<ClimateSnapshot> {
        Arc::clone(&lock(&self.shared).snapshot)
    }

    /// Ticks between checkpoints (0 = only on request).
    pub fn set_checkpoint_interval_ticks(&self, ticks: u64) {
        lock(&self.shared).checkpoint_interval_ticks = ticks;
    }

    /// Asks for a checkpoint at the next update.
    pub fn request_checkpoint(&self) {
        lock(&self.shared).want_checkpoint = true;
    }

    /// Takes the latest checkpoint (the serialised state), if one was produced since the last
    /// call.
    pub fn take_checkpoint(&self) -> Option<Vec<u8>> {
        lock(&self.shared).checkpoint.take()
    }
}
