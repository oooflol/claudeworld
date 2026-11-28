//! The coupling port between the hydro grid and the voxel water of `cw_sim_fluid3d` (M4 task D).
//!
//! It lives in `cw_sim`, below both subsystem crates, so neither depends on the other (the hydro
//! drains it with [`CouplingPort::drain_for_tick`] and answers with [`CouplingPort::publish`]).
//!
//! The voxel side watches a set of grid cells (the cells beside a cave mouth) and asks for water
//! to be added to or taken from them. The hydro applies the requests at the start of its next
//! tick, from the exact depth of the cell after the previous tick (the GPU is idle then, one
//! small readback), and publishes the cell states and what was really applied. Nothing is
//! created or destroyed: a take is limited to the water the cell holds, a request for a cell
//! that is outside the window, not ready or being rewritten is rejected (applied = 0) and the
//! caller keeps the water.
//!
//! Latency is one hydro tick in each direction and does not depend on timing: requests posted
//! during a tick are applied by the next hydro tick, whatever the order of the subsystems.

use std::sync::{Arc, Mutex, MutexGuard};

/// A request to change the water of one grid cell, in hydro units (HU, see [`crate::units`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exchange {
    /// Absolute cell coordinates (cell = 0.4 m).
    pub cell: (i32, i32),
    /// Positive: add this much water to the cell. Negative: take up to this much.
    pub delta_hu: i64,
}

/// What the hydro did with an [`Exchange`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeResult {
    /// The cell.
    pub cell: (i32, i32),
    /// The requested change (same sign convention).
    pub requested_hu: i64,
    /// The change applied, same sign as the request and no larger in magnitude; 0 when the
    /// request was rejected.
    pub applied_hu: i64,
}

/// The state of a watched cell after the hydro applied the requests of a tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellState {
    /// Absolute cell coordinates.
    pub cell: (i32, i32),
    /// Mean ground height in um.
    pub ground_um: i32,
    /// Water depth in um (= HU).
    pub depth_hu: i64,
}

/// The window the hydro currently owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowInfo {
    /// Absolute cell coordinates of the window's local cell (0, 0).
    pub origin_cell: (i32, i32),
    /// Cells per side.
    pub cells: i32,
}

impl WindowInfo {
    /// Whether the absolute cell lies in the window.
    pub fn contains(&self, cell: (i32, i32)) -> bool {
        cell.0 >= self.origin_cell.0
            && cell.1 >= self.origin_cell.1
            && cell.0 < self.origin_cell.0 + self.cells
            && cell.1 < self.origin_cell.1 + self.cells
    }
}

#[derive(Default)]
struct PortState {
    watch: Vec<(i32, i32)>,
    requests: Vec<Exchange>,
    states: Arc<Vec<CellState>>,
    results: Vec<ExchangeResult>,
    window: Option<WindowInfo>,
    /// Hydro tick that produced `states` (`u64::MAX`: none yet).
    state_tick: u64,
    /// The player's lane (M6 task C): requests of the body (drinking, urine), applied by the
    /// hydro in the same readback as the voxel water's, after them.
    body_requests: Vec<Exchange>,
    body_results: Vec<ExchangeResult>,
    /// Requests of the last drain that came from the voxel side (the rest are the body's), so
    /// that [`CouplingPort::publish`] can split the results, which come in request order.
    last_voxel_requests: usize,
}

/// Shared mailbox between a the hydro and a voxel water simulation. Cheap to clone.
#[derive(Clone, Default)]
pub struct CouplingPort {
    inner: Arc<Mutex<PortState>>,
}

impl CouplingPort {
    /// A new, empty port.
    pub fn new() -> Self {
        let port = Self::default();
        port.lock().state_tick = u64::MAX;
        port
    }

    fn lock(&self) -> MutexGuard<'_, PortState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    // ---- voxel side -------------------------------------------------------------------------

    /// Sets the cells the hydro reports (sorted and deduplicated here).
    pub fn set_watch(&self, mut cells: Vec<(i32, i32)>) {
        cells.sort_unstable();
        cells.dedup();
        self.lock().watch = cells;
    }

    /// Queues requests for the next hydro tick.
    pub fn submit(&self, requests: impl IntoIterator<Item = Exchange>) {
        self.lock().requests.extend(requests);
    }

    /// Takes the requests that the hydro has not applied yet (a shutdown path).
    pub fn cancel_requests(&self) -> Vec<Exchange> {
        std::mem::take(&mut self.lock().requests)
    }

    /// Takes the results of the requests applied since the last call, in request order.
    pub fn take_results(&self) -> Vec<ExchangeResult> {
        std::mem::take(&mut self.lock().results)
    }

    /// Copies of the requests not yet applied and of the results not yet taken (for exact
    /// accounting in tests and tools; consumes nothing).
    pub fn pending(&self) -> (Vec<Exchange>, Vec<ExchangeResult>) {
        let s = self.lock();
        (s.requests.clone(), s.results.clone())
    }

    /// The latest states of the watched cells (sorted by cell) and the hydro tick they belong
    /// to.
    pub fn states(&self) -> (u64, Arc<Vec<CellState>>) {
        let s = self.lock();
        (s.state_tick, Arc::clone(&s.states))
    }

    /// The hydro window, `None` while there is none (or no hydro).
    pub fn window(&self) -> Option<WindowInfo> {
        self.lock().window
    }

    // ---- player side ------------------------------------------------------------------------

    /// The player's lane: queues requests for the next hydro tick. They are applied exactly
    /// like the voxel side's (a take is limited to what the cell holds; a request for a cell
    /// outside the window, not ready or being rewritten is rejected with applied 0), after the
    /// voxel side's requests of the tick, and cost the hydro a readback only on the ticks that
    /// have a request.
    pub fn submit_body(&self, requests: impl IntoIterator<Item = Exchange>) {
        self.lock().body_requests.extend(requests);
    }

    /// The player's lane: takes the results of its requests since the last call, in request
    /// order.
    pub fn take_body_results(&self) -> Vec<ExchangeResult> {
        std::mem::take(&mut self.lock().body_results)
    }

    /// The player's lane: requests not yet applied and results not yet taken (accounting in
    /// tests and tools; consumes nothing).
    pub fn pending_body(&self) -> (Vec<Exchange>, Vec<ExchangeResult>) {
        let s = self.lock();
        (s.body_requests.clone(), s.body_results.clone())
    }

    /// The state of a cell published by the last hydro tick, if the cell was read (the cells
    /// that were watched or had a request).
    pub fn cell_state(&self, cell: (i32, i32)) -> Option<CellState> {
        let s = self.lock();
        s.states
            .binary_search_by_key(&cell, |c| c.cell)
            .ok()
            .map(|i| s.states[i])
    }

    // ---- hydro side -------------------------------------------------------------------------

    /// Hydro side: the cells to report, and the requests to apply (drained): the voxel side's,
    /// then the player's. Results are published in the same order.
    pub fn drain_for_tick(&self) -> (Vec<(i32, i32)>, Vec<Exchange>) {
        let mut s = self.lock();
        let mut requests = std::mem::take(&mut s.requests);
        s.last_voxel_requests = requests.len();
        requests.append(&mut s.body_requests);
        (s.watch.clone(), requests)
    }

    /// Hydro side: publishes the outcome of a hydro tick.
    pub fn publish(
        &self,
        tick: u64,
        window: Option<WindowInfo>,
        states: Vec<CellState>,
        results: Vec<ExchangeResult>,
    ) {
        let mut s = self.lock();
        s.window = window;
        s.states = Arc::new(states);
        s.state_tick = tick;
        // Results come in request order: the voxel side's first, then the player's.
        let split = s.last_voxel_requests.min(results.len());
        s.last_voxel_requests = 0;
        let mut results = results;
        let body = results.split_off(split);
        s.results.extend(results);
        s.body_results.extend(body);
    }
}
