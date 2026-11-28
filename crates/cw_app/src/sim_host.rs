//! Hosts the simulation in the app (ADR 0004): the fixed-timestep accounting, pause / step /
//! speed, the debug panel, and the world with the scheduler that ticks it. Subsystems are
//! registered in [`register_subsystems`] (one line per subsystem, kept here so milestone tasks do
//! not touch the main loop).
//!
//! The world and the scheduler live in one [`State`] behind one mutex. Two modes:
//!
//! - **Inline** (scripted runs, demos, benchmarks, `--set sim_thread=0`): the frame takes a
//!   [`Lease`] and runs the owed ticks itself ([`Lease::run_inline`]), as before.
//! - **Threaded** (the default in interactive play): a `sim` thread runs the owed ticks, so
//!   the frame does not wait for them. The frame asks for the world with [`SimHost::try_lease`]
//!   and, when a tick is in flight, skips the work that needs it (streaming, the upload of
//!   edited chunks, picking, edits) for that frame; the renderer draws what is already on the
//!   GPU. After [`MAX_FRAMES_WITHOUT_WORLD`] such frames the frame waits for the tick instead,
//!   so the world is never starved.
//!
//! Real-time accounting (the accumulator, owed ticks, pause, speed) is separate from the world
//! (the `timing` mutex), so the frame advances time without waiting for a tick. Ticks never run
//! during a lease: the world a frame sees is always between ticks.

use crate::bench::{SimCounters, TickSample};
use anyhow::{Result, anyhow};
use cw_core::time::{SimTick, TICK_DT_S};
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent, SimStats};
use cw_sim_granular::{Granular, GranularHandle};
use cw_sim_structural::StructuralView;
use cw_voxel::VoxelWorld;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Tick rate multipliers offered by the debug UI (fast-forward of the active zone).
pub const SPEEDS: [u32; 3] = [1, 4, 16];
/// How far the drawn moment aims to lie behind the newest finished tick, in ticks: one tick
/// of states to interpolate between, so a tick that finishes a little late does not stall it.
const DISPLAY_BEHIND_TICKS: f64 = 1.0;
/// The drawn moment never lies further behind the newest finished tick than this, in ticks
/// (users keep that many ticks of states).
pub const DISPLAY_MAX_BEHIND_TICKS: f64 = 3.0;
/// Time constant of the pull of the drawn moment towards its aim, in seconds.
const DISPLAY_PULL_S: f64 = 0.5;

/// Upper bound on owed simulation ticks per rendered frame and unit of speed (prevents a spiral
/// of death when the simulation is slower than real time).
const MAX_TICKS_PER_FRAME_PER_SPEED: u32 = 5;
/// Wall-clock budget per frame for extra ticks in inline mode: once the first tick of a frame has
/// run, more ticks start only while the frame's simulation time is below this (milliseconds).
const SIM_FRAME_BUDGET_MS: f64 = 40.0;
/// Consecutive frames that may go without the world (a tick was in flight each time) before the
/// next one waits for it.
pub const MAX_FRAMES_WITHOUT_WORLD: u32 = 12;
/// Frames in a row without the world after which the sim thread, between two ticks, waits for
/// the frame to take its turn (at most [`HANDOFF_WAIT`]) before it starts the next tick.
const HANDOFF_AFTER_FRAMES: u32 = 5;
/// Longest the sim thread waits for the frame at a handoff.
const HANDOFF_WAIT: Duration = Duration::from_millis(8);
/// Minimum wall time between two samples of the achieved speed (seconds).
const SPEED_SAMPLE_S: f64 = 0.5;
/// Tick samples kept for the perf logs when nobody collects them.
const MAX_SAMPLES: usize = 4096;

/// Locks a mutex, ignoring poisoning (a panicked tick is reported through the failure state).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Registers the subsystems of the game, in execution order. M3 tasks B and C add theirs here
/// with `sim.add_subsystem(Box::new(...), rate_divisor)`.
fn register_subsystems(sim: &mut Sim) -> StructuralView {
    crate::sim_structural::register(sim)
}

/// What runs after every tick, once the subsystems have edited the world (the player ticks
/// there, and digs and places with the world it gets). The second argument is the index of the
/// next tick: the tick number the state after this tick belongs to in
/// [`SimHost::display_tick`]. The events it returns are emitted for the next tick, like the
/// events of an edit of the frame.
pub type AfterTick = Box<dyn FnMut(&mut VoxelWorld, u64) -> Vec<SimEvent> + Send>;

/// The world, the scheduler and what the ticks need, behind the lease mutex.
struct State {
    sim: Sim,
    world: VoxelWorld,
    registry: Arc<MaterialRegistry>,
    granular: GranularHandle,
    after_tick: Option<AfterTick>,
}

/// The real-time accounting and the controls, behind their own mutex (and the condition variable
/// of the sim thread) so the frame never waits for a tick to use them.
struct Timing {
    /// Simulated time not yet turned into ticks, in seconds.
    accumulator_s: f64,
    /// Whole ticks the sim thread still has to run (threaded mode).
    owed: u32,
    /// The sim thread may run one tick before its time is owed (see [`SimHost::set_lookahead`]).
    lookahead: bool,
    /// One tick has run ahead of the owed time; the next whole tick of time pays for it.
    ahead: bool,
    /// A tick whose time is already taken out of `owed` (or `ahead`) is running.
    in_flight: bool,
    /// Index of the next tick, i.e. the number of ticks finished (published after every tick).
    finished: u64,
    /// The moment drawn, in ticks (see [`SimHost::display_tick`]).
    display_tick: f64,
    paused: bool,
    step_requested: bool,
    speed: u32,
    /// Extra multiplier from `--set sim_speed` (1 = none).
    speed_factor: f64,
    /// Simulated time per real time over the last sample interval, smoothed.
    achieved_speed: f64,
    speed_mark: (Instant, u64),
    /// The frame is waiting for the world: the sim thread must not start a tick.
    main_waiting: bool,
    shutdown: bool,
    /// Set when a tick panicked.
    failure: Option<String>,
    /// Ticks finished since the previous frame, and the main-thread time spent on the
    /// simulation (waiting for the world, or ticking inline) in that frame, in milliseconds.
    ticks_since_frame: u32,
    sim_ms_this_frame: f64,
    last_frame: (f64, u32),
    /// Slowest tick so far.
    worst_tick_ms: f64,
    /// Frames in a row that went without the world.
    frames_without_world: u32,
    /// When the last frame went without the world.
    last_skip: Option<Instant>,
}

impl Timing {
    /// Whether the sim thread has a tick to run.
    fn wants_tick(&self) -> bool {
        if self.paused {
            self.step_requested
        } else {
            self.owed > 0 || (self.lookahead && !self.ahead)
        }
    }
}

struct Shared {
    state: Mutex<State>,
    timing: Mutex<Timing>,
    /// Signalled when the sim thread may have work (owed ticks, a step, shutdown) or may resume
    /// (the lease ended). Paired with `timing`.
    wake: Condvar,
    /// Cumulative counters, readable without the state lock.
    counters: Mutex<SimCounters>,
    /// Statistics of the last tick, readable without the state lock.
    stats: Mutex<SimStats>,
    /// Ticks finished since the last [`SimHost::take_tick_samples`].
    samples: Mutex<Vec<TickSample>>,
    /// Whether a sim thread runs the ticks.
    threaded: bool,
}

impl State {
    /// Runs one tick, then the after-tick hook, and publishes the counters and statistics.
    fn tick(&mut self, shared: &Shared) {
        let started = Instant::now();
        let tick = self.sim.tick_index().0;
        self.sim.tick(&mut self.world, &self.registry);
        if let Some(hook) = self.after_tick.as_mut() {
            for event in hook(&mut self.world, self.sim.tick_index().0) {
                self.sim.emit(event);
            }
        }
        let stats = self.sim.stats();
        {
            let mut t = lock(&shared.timing);
            t.in_flight = false;
            t.finished = self.sim.tick_index().0;
            t.worst_tick_ms = t.worst_tick_ms.max(stats.last_tick_ms);
            t.ticks_since_frame += 1;
        }
        {
            let mut samples = lock(&shared.samples);
            if samples.len() < MAX_SAMPLES {
                samples.push(TickSample {
                    tick,
                    total_ms: stats.last_tick_ms,
                    overhead_ms: stats.last_overhead_ms,
                    subsystem_ms: stats.subsystems.iter().map(|s| s.last_ms).collect(),
                });
            }
        }
        if stats.last_tick_ms > crate::bench::SLOW_TICK_MS {
            let g = self.granular.stats();
            tracing::info!(
                tick,
                active_chunks = stats.active_chunks,
                events_in = stats.events_in,
                granular_scanned = g.scanned_chunks,
                granular_busy = g.busy_chunks,
                granular_skipped = g.skipped_chunks,
                granular_grains = g.grains,
                grain_ms = format!("{:.1}", g.grain_ms),
                scan_ms = format!("{:.1}", g.scan_ms),
                apply_ms = format!("{:.1}", g.apply_ms),
                "slow tick detail"
            );
        }
        {
            let mut c = lock(&shared.counters);
            c.ticks += 1;
            c.tick_index = self.sim.tick_index().0;
            c.tick_ms_sum += stats.last_tick_ms;
            c.tick_wall_ms_sum += started.elapsed().as_secs_f64() * 1e3;
            c.overhead_ms_sum += stats.last_overhead_ms;
        }
        lock(&shared.stats).clone_from(stats);
        self.probe();
    }

    /// Every 100 ticks, logs (at debug level) the activity of the simulation: awake chunks, the
    /// granular scan and where the chunk wakes come from.
    fn probe(&self) {
        let t = self.sim.tick_index().0;
        if !t.is_multiple_of(100) || !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let s = self.sim.stats();
        let g = self.granular.stats();
        tracing::debug!(
            tick = t,
            active = s.active_chunks,
            tick_ms = s.last_tick_ms,
            scanned = g.scanned_chunks,
            busy = g.busy_chunks,
            skipped = g.skipped_chunks,
            scan_ms = g.scan_ms,
            wedge_total = g.wedge_failures_total,
            moved = g.moved_voxels,
            "sim activity"
        );
        for w in &s.wake_sources {
            tracing::debug!(
                source = %w.name,
                edited_chunks = w.chunks,
                material_chunks = w.material_chunks,
                direct_wakes = w.direct_wakes,
                wake_targets = w.wake_targets,
                "wake source"
            );
        }
    }
}

/// The sim thread's loop: wait until a tick is owed and nobody wants the world, run it, repeat.
fn sim_thread(shared: &Shared) {
    loop {
        {
            let mut t = lock(&shared.timing);
            loop {
                if t.shutdown {
                    return;
                }
                if t.failure.is_none() && !t.main_waiting && t.wants_tick() {
                    break;
                }
                t = shared.wake.wait(t).unwrap_or_else(PoisonError::into_inner);
            }
            // The frames have been without the world for a while (ticks follow each other
            // closely): let the next one in before this tick starts.
            if t.frames_without_world >= HANDOFF_AFTER_FRAMES
                && t.last_skip
                    .is_some_and(|at| at.elapsed() < HANDOFF_WAIT * 2)
            {
                let (guard, _) = shared
                    .wake
                    .wait_timeout_while(t, HANDOFF_WAIT, |t| {
                        t.frames_without_world >= HANDOFF_AFTER_FRAMES && !t.shutdown
                    })
                    .unwrap_or_else(PoisonError::into_inner);
                t = guard;
                if t.shutdown {
                    return;
                }
                if t.main_waiting || !t.wants_tick() {
                    continue;
                }
            }
            if t.paused {
                t.step_requested = false;
            } else if t.owed > 0 {
                t.owed -= 1;
                t.in_flight = true;
            } else {
                t.ahead = true;
                t.in_flight = true;
            }
        }
        // May wait for a lease taken with `try_lease` (the tick starts when it is dropped).
        let mut state = lock(&shared.state);
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| state.tick(shared)));
        if let Err(payload) = result {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_owned());
            tracing::error!(%message, "the simulation thread panicked");
            lock(&shared.timing).failure = Some(message);
        }
    }
}

/// The simulation scheduler plus the real-time controls around it.
pub struct SimHost {
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
    structural: StructuralView,
    granular: GranularHandle,
}

impl SimHost {
    /// Creates the scheduler for a world with the given seed, registers the subsystems and, if
    /// `threaded`, starts the sim thread. The host owns the world from now on: reach it through
    /// [`SimHost::lease`].
    pub fn new(
        world_seed: u64,
        world: VoxelWorld,
        registry: Arc<MaterialRegistry>,
        threaded: bool,
    ) -> Result<Self> {
        let mut sim = Sim::new(world_seed);
        // Granular matter first: later subsystems see its edits of the same tick.
        let granular = Granular::new();
        let granular_handle = granular.handle();
        sim.add_subsystem(Box::new(granular), 1);
        let structural = register_subsystems(&mut sim);
        let sim_start_tick = sim.tick_index().0;
        let shared = Arc::new(Shared {
            stats: Mutex::new(sim.stats().clone()),
            state: Mutex::new(State {
                sim,
                world,
                registry,
                granular: granular_handle.clone(),
                after_tick: None,
            }),
            timing: Mutex::new(Timing {
                accumulator_s: 0.0,
                owed: 0,
                lookahead: false,
                ahead: false,
                in_flight: false,
                finished: sim_start_tick,
                display_tick: sim_start_tick as f64 - DISPLAY_BEHIND_TICKS,
                paused: false,
                step_requested: false,
                speed: 1,
                speed_factor: 1.0,
                achieved_speed: 0.0,
                speed_mark: (Instant::now(), 0),
                main_waiting: false,
                shutdown: false,
                failure: None,
                ticks_since_frame: 0,
                sim_ms_this_frame: 0.0,
                last_frame: (0.0, 0),
                worst_tick_ms: 0.0,
                frames_without_world: 0,
                last_skip: None,
            }),
            wake: Condvar::new(),
            counters: Mutex::new(SimCounters::default()),
            samples: Mutex::new(Vec::new()),
            threaded,
        });
        let thread = if threaded {
            let shared = Arc::clone(&shared);
            Some(
                std::thread::Builder::new()
                    .name("sim".to_owned())
                    .spawn(move || sim_thread(&shared))
                    .map_err(|e| anyhow!("cannot start the simulation thread: {e}"))?,
            )
        } else {
            None
        };
        Ok(Self {
            shared,
            thread: Mutex::new(thread),
            structural,
            granular: granular_handle,
        })
    }

    /// Whether the simulation runs on its own thread.
    pub fn is_threaded(&self) -> bool {
        self.shared.threaded
    }

    /// Takes the world: waits for the tick in flight (if any), then no tick runs until the lease
    /// is dropped. Fails if a tick panicked.
    pub fn lease(&self) -> Result<Lease<'_>> {
        let started = Instant::now();
        lock(&self.shared.timing).main_waiting = true;
        let guard = lock(&self.shared.state);
        let lease = Lease {
            shared: &self.shared,
            guard,
            waited: started.elapsed(),
        };
        // Dropping the lease on the error path clears the flag.
        if let Some(message) = lock(&self.shared.timing).failure.clone() {
            return Err(anyhow!("the simulation thread panicked: {message}"));
        }
        lock(&self.shared.timing).frames_without_world = 0;
        Ok(lease)
    }

    /// Takes the world if no tick is in flight; `None` (and the count of frames without it goes
    /// up) when one is, unless [`MAX_FRAMES_WITHOUT_WORLD`] frames in a row have gone without
    /// it, which waits like [`SimHost::lease`]. Fails if a tick panicked.
    pub fn try_lease(&self) -> Result<Option<Lease<'_>>> {
        if let Some(message) = lock(&self.shared.timing).failure.clone() {
            return Err(anyhow!("the simulation thread panicked: {message}"));
        }
        let skipped = lock(&self.shared.timing).frames_without_world;
        if skipped >= MAX_FRAMES_WITHOUT_WORLD || !self.shared.threaded {
            return self.lease().map(Some);
        }
        match self.shared.state.try_lock() {
            Ok(guard) => {
                lock(&self.shared.timing).frames_without_world = 0;
                Ok(Some(Lease {
                    shared: &self.shared,
                    guard,
                    waited: Duration::ZERO,
                }))
            }
            Err(std::sync::TryLockError::Poisoned(e)) => Ok(Some(Lease {
                shared: &self.shared,
                guard: e.into_inner(),
                waited: Duration::ZERO,
            })),
            Err(std::sync::TryLockError::WouldBlock) => {
                let mut t = lock(&self.shared.timing);
                t.frames_without_world += 1;
                t.last_skip = Some(Instant::now());
                Ok(None)
            }
        }
    }

    /// Registers another subsystem after the built-in ones (hydro).
    pub fn add_subsystem(&self, subsystem: Box<dyn cw_sim::Subsystem>) -> Result<()> {
        let mut lease = self.lease()?;
        let state = lease.state_mut();
        state.sim.add_subsystem(subsystem, 1);
        lock(&self.shared.stats).clone_from(state.sim.stats());
        Ok(())
    }

    /// Sets what runs after every tick (the player ticks there).
    pub fn set_after_tick(&self, hook: AfterTick) -> Result<()> {
        self.lease()?.state_mut().after_tick = Some(hook);
        Ok(())
    }

    /// Sets the speed multiplier of the real-time accumulator (any positive number).
    pub fn set_speed(&self, speed: f64) {
        lock(&self.shared.timing).speed_factor = speed.max(0.01);
    }

    /// The structural subsystem's published state (debris to draw, counters).
    pub fn structural(&self) -> &StructuralView {
        &self.structural
    }

    /// The statistics and grain snapshots of the granular subsystem.
    pub fn granular(&self) -> &GranularHandle {
        &self.granular
    }

    /// Cumulative tick counters for the perf logs (does not wait for a tick in flight).
    pub fn counters(&self) -> SimCounters {
        *lock(&self.shared.counters)
    }

    /// The next tick to run (number of ticks executed so far), as of the last finished tick.
    pub fn tick_index(&self) -> SimTick {
        SimTick(lock(&self.shared.counters).tick_index)
    }

    /// The names of the subsystems, in registration order (the order of `TickSample::subsystem_ms`).
    pub fn subsystem_names(&self) -> Vec<String> {
        lock(&self.shared.stats)
            .subsystems
            .iter()
            .map(|s| s.name.clone())
            .collect()
    }

    /// The ticks that finished since the last call, for the perf logs.
    pub fn take_tick_samples(&self) -> Vec<TickSample> {
        std::mem::take(&mut *lock(&self.shared.samples))
    }

    /// Mean milliseconds per run of every subsystem (over all runs since the start), `name=ms ...` (perf logs).
    pub fn subsystem_summary(&self) -> String {
        lock(&self.shared.stats)
            .subsystems
            .iter()
            .map(|s| format!("{}={:.2}", s.name, s.total_ms / s.runs.max(1) as f64))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Main-thread milliseconds spent on the simulation during the last frame (ticking inline, or
    /// waiting for the tick in flight), and the ticks that finished in it.
    pub fn last_frame(&self) -> (f64, u32) {
        lock(&self.shared.timing).last_frame
    }

    /// Turns the elapsed render time (times the speed) into ticks: owed to the sim thread
    /// (threaded), or left in the accumulator for [`Lease::run_inline`]. Capped per frame; the
    /// backlog beyond is dropped. Call once per frame, before taking the lease.
    pub fn advance(&self, dt_s: f64) {
        let mut t = lock(&self.shared.timing);
        // Close the previous frame's books.
        t.last_frame = (t.sim_ms_this_frame, t.ticks_since_frame);
        t.sim_ms_this_frame = 0.0;
        t.ticks_since_frame = 0;
        // The drawn moment runs at simulated real time and is pulled gently towards one tick
        // behind the newest state: smooth while the ticks finish unevenly, late or ahead.
        let rate = if t.paused {
            0.0
        } else {
            f64::from(t.speed) * t.speed_factor
        };
        let newest = t.finished as f64;
        let pull = 1.0 - (-dt_s / DISPLAY_PULL_S).exp();
        t.display_tick += dt_s * rate / TICK_DT_S;
        t.display_tick += (newest - DISPLAY_BEHIND_TICKS - t.display_tick) * pull;
        t.display_tick = t
            .display_tick
            .clamp(newest - DISPLAY_MAX_BEHIND_TICKS, newest);
        if t.paused {
            t.accumulator_s = 0.0;
            t.owed = 0;
        } else {
            t.accumulator_s += dt_s * rate;
            if self.shared.threaded {
                let cap = (f64::from(MAX_TICKS_PER_FRAME_PER_SPEED * t.speed) * t.speed_factor)
                    .ceil() as u32;
                let whole = (t.accumulator_s / TICK_DT_S).floor();
                if whole >= 1.0 {
                    t.accumulator_s -= whole * TICK_DT_S;
                    let mut whole = whole as u32;
                    if t.ahead {
                        // The tick that ran ahead is paid for by the first whole tick of time.
                        t.ahead = false;
                        whole -= 1;
                    }
                    t.owed = t.owed.saturating_add(whole).min(cap);
                }
            }
        }
        // Achieved speed from tick indices over wall time.
        let ticks = lock(&self.shared.counters).tick_index;
        let (mark_at, mark_ticks) = t.speed_mark;
        let elapsed_s = mark_at.elapsed().as_secs_f64();
        if elapsed_s >= SPEED_SAMPLE_S {
            let now = ticks.saturating_sub(mark_ticks) as f64 * TICK_DT_S / elapsed_s;
            t.achieved_speed += 0.2 * (now - t.achieved_speed);
            t.speed_mark = (Instant::now(), ticks);
        }
        drop(t);
        self.shared.wake.notify_all();
    }

    /// How far simulated time is into the next tick, in `0..1`: the interpolation factor between
    /// the last two ticks for drawing moving things. A sim thread that lags behind reads as 1;
    /// a tick that ran ahead (lookahead) reads as 0.
    pub fn alpha(&self) -> f32 {
        (self.pending_s() / TICK_DT_S).clamp(0.0, 1.0) as f32
    }

    /// The moment to draw, as a fractional tick number (the state after tick `n - 1` is at
    /// `n`), for things that keep the states of the last few ticks and interpolate there (the
    /// player's camera). It advances at simulated real time with every [`SimHost::advance`]
    /// and is pulled gently towards one tick behind the newest finished state, so it stays
    /// smooth while ticks finish unevenly, late or ahead (unlike [`SimHost::alpha`]); it never
    /// passes the newest state and never lies more than [`DISPLAY_MAX_BEHIND_TICKS`] behind.
    pub fn display_tick(&self) -> f64 {
        let t = lock(&self.shared.timing);
        let newest = t.finished as f64;
        t.display_tick
            .clamp(newest - DISPLAY_MAX_BEHIND_TICKS, newest)
    }

    /// Lets the sim thread run one tick before its time is owed (threaded mode), so the next
    /// state is ready before the frame needs it and [`SimHost::display_tick`] never waits for a
    /// tick in flight. Off by default; the interactive app turns it on. Which tick a frame's
    /// edit lands on depends on timing either way; results for the same events at the same
    /// ticks do not change.
    pub fn set_lookahead(&self, on: bool) {
        lock(&self.shared.timing).lookahead = on;
        self.shared.wake.notify_all();
    }

    /// Simulated time since the last tick in seconds (0 when paused), to extrapolate moving
    /// objects between ticks.
    pub fn since_tick_s(&self) -> f64 {
        if lock(&self.shared.timing).paused {
            0.0
        } else {
            self.pending_s().clamp(0.0, TICK_DT_S)
        }
    }

    /// Simulated time beyond the state of the last finished tick (accumulated, owed and in
    /// flight, less a tick that ran ahead); negative after a tick ran ahead.
    fn pending_s(&self) -> f64 {
        Self::pending_of(&lock(&self.shared.timing))
    }

    fn pending_of(t: &Timing) -> f64 {
        let ticks =
            f64::from(t.owed) + f64::from(u8::from(t.in_flight)) - f64::from(u8::from(t.ahead));
        t.accumulator_s + ticks * TICK_DT_S
    }

    /// Stops the sim thread and joins it. Idempotent. Returns an error if a tick panicked.
    /// Leases still work afterwards; no further ticks run except through [`Lease::run_ticks`].
    pub fn stop(&self) -> Result<()> {
        lock(&self.shared.timing).shutdown = true;
        self.shared.wake.notify_all();
        let handle = lock(&self.thread).take();
        if let Some(handle) = handle
            && handle.join().is_err()
        {
            return Err(anyhow!("the simulation thread panicked"));
        }
        match lock(&self.shared.timing).failure.clone() {
            Some(message) => Err(anyhow!("the simulation thread panicked: {message}")),
            None => Ok(()),
        }
    }

    /// The simulation section of the debug window: controls, tick time per subsystem, activity.
    /// Reads published statistics, so it never waits for a tick.
    pub fn ui(&self, ui: &mut egui::Ui) {
        let (paused, speed) = {
            let t = lock(&self.shared.timing);
            (t.paused, t.speed)
        };
        let mut toggle_pause = false;
        let mut step = false;
        let mut new_speed = speed;
        ui.horizontal(|ui| {
            ui.label("Sim:");
            toggle_pause = ui
                .selectable_label(paused, if paused { "paused" } else { "pause" })
                .clicked();
            step = ui.add_enabled(paused, egui::Button::new("step")).clicked();
            for s in SPEEDS {
                if ui.selectable_label(speed == s, format!("{s}x")).clicked() {
                    new_speed = s;
                }
            }
        });
        {
            let mut t = lock(&self.shared.timing);
            if toggle_pause {
                t.paused = !t.paused;
            }
            if step {
                t.step_requested = true;
            }
            t.speed = new_speed;
        }
        if toggle_pause || step {
            self.shared.wake.notify_all();
        }
        let t = lock(&self.shared.timing);
        let s = lock(&self.shared.stats);
        // `--set sim_speed` multiplies the buttons; show what is asked for and what the
        // simulation manages.
        ui.label(format!(
            "speed: requested {:.0}x, achieved {:.1}x real time{}",
            f64::from(t.speed) * t.speed_factor,
            t.achieved_speed,
            if self.shared.threaded {
                "  (sim thread)"
            } else {
                ""
            }
        ));
        ui.label(format!(
            "tick {}  last {:.3} ms (framework {:.3})  worst {:.2} ms  {} tick(s) in the last frame, {} owed, {:.2} ms on the main thread",
            s.ticks,
            s.last_tick_ms,
            s.last_overhead_ms,
            t.worst_tick_ms,
            t.last_frame.1,
            t.owed,
            t.last_frame.0
        ));
        ui.label(format!(
            "active chunks {}   events in/out {}/{}",
            s.active_chunks, s.events_in, s.events_out
        ));
        crate::sim_structural::ui(&self.structural, ui);
        for sub in &s.subsystems {
            ui.label(format!(
                "  {}: {:.3} ms (avg {:.3}, max {:.2})",
                sub.name, sub.last_ms, sub.avg_ms, sub.max_ms
            ));
        }
    }
}

impl Drop for SimHost {
    fn drop(&mut self) {
        if let Err(e) = self.stop() {
            tracing::error!("simulation thread: {e:#}");
        }
    }
}

/// Exclusive access to the world for the main thread (see [`SimHost::lease`]). No tick runs while
/// it exists.
pub struct Lease<'a> {
    shared: &'a Shared,
    guard: MutexGuard<'a, State>,
    waited: Duration,
}

/// Queues player and scripted edits as simulation events (delivered at the next tick).
pub struct Events<'a> {
    sim: &'a mut Sim,
}

impl Events<'_> {
    /// Queues an event for the subsystems.
    pub fn emit(&mut self, event: SimEvent) {
        self.sim.emit(event);
    }

    /// The next tick to run.
    pub fn tick_index(&self) -> SimTick {
        self.sim.tick_index()
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        lock(&self.shared.timing).main_waiting = false;
        // The guard is released after this body; the sim thread then wakes up and takes the lock.
        self.shared.wake.notify_all();
    }
}

impl Lease<'_> {
    fn state(&self) -> &State {
        &self.guard
    }

    fn state_mut(&mut self) -> &mut State {
        &mut self.guard
    }

    /// The world, between ticks.
    pub fn world(&mut self) -> &mut VoxelWorld {
        &mut self.state_mut().world
    }

    /// The world and the event queue together (for code that edits and emits in one go).
    pub fn parts(&mut self) -> (&mut VoxelWorld, Events<'_>) {
        let state = self.state_mut();
        (
            &mut state.world,
            Events {
                sim: &mut state.sim,
            },
        )
    }

    /// Queues an event (a player edit) for the subsystems.
    pub fn emit(&mut self, event: SimEvent) {
        self.state_mut().sim.emit(event);
    }

    /// The next tick to run (number of ticks executed so far).
    pub fn tick_index(&self) -> SimTick {
        self.state().sim.tick_index()
    }

    /// Hash of the whole simulation state (voxels, subsystems, tick counter).
    #[cfg(test)]
    pub fn state_hash(&self) -> u64 {
        let state = self.state();
        state.sim.state_hash(&state.world)
    }

    /// Adds the time this lease waited for the world to the frame's simulation time (the perf
    /// logs).
    pub fn note_wait(&self) {
        let ms = self.waited.as_secs_f64() * 1e3;
        lock(&self.shared.timing).sim_ms_this_frame += ms;
    }

    /// Runs `n` ticks right now, synchronously, outside the real-time accounting (shutdown and
    /// scripted setup).
    pub fn run_ticks(&mut self, n: u32) {
        let shared = self.shared;
        let state = self.state_mut();
        for _ in 0..n {
            state.tick(shared);
        }
    }

    /// Inline mode: runs as many fixed steps as the accumulated time requires, capped per frame
    /// and by the frame budget, or a single step when paused and one was requested.
    pub fn run_inline(&mut self) {
        let started = Instant::now();
        let shared = self.shared;
        let mut ticks = 0;
        let (paused, step) = {
            let mut t = lock(&shared.timing);
            (t.paused, std::mem::take(&mut t.step_requested))
        };
        if paused {
            if step {
                self.state_mut().tick(shared);
            }
        } else {
            loop {
                let (due, cap) = {
                    let t = lock(&shared.timing);
                    let cap = (f64::from(MAX_TICKS_PER_FRAME_PER_SPEED * t.speed) * t.speed_factor)
                        .ceil() as u32;
                    (t.accumulator_s >= TICK_DT_S, cap)
                };
                if !due || ticks >= cap {
                    break;
                }
                if ticks > 0 && started.elapsed().as_secs_f64() * 1e3 > SIM_FRAME_BUDGET_MS {
                    break;
                }
                self.state_mut().tick(shared);
                lock(&shared.timing).accumulator_s -= TICK_DT_S;
                ticks += 1;
            }
            let mut t = lock(&shared.timing);
            if t.accumulator_s >= TICK_DT_S {
                // Fell behind: drop the backlog rather than spiralling.
                t.accumulator_s = t.accumulator_s.min(TICK_DT_S);
            }
        }
        lock(&shared.timing).sim_ms_this_frame += started.elapsed().as_secs_f64() * 1e3;
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use cw_core::coords::{ChunkPos, VoxelPos};
    use cw_core::ids::MaterialId;
    use cw_sim::{SimContext, Subsystem, VoxelBox};
    use cw_voxel::{Voxel, VoxelBounds};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

    /// Counts its ticks and flags any that start while the test holds a lease.
    #[derive(Clone, Default)]
    struct Probe {
        in_lease: Arc<AtomicBool>,
        violations: Arc<AtomicU32>,
        ticks: Arc<AtomicU32>,
        panic_at: Option<u32>,
    }

    impl Subsystem for Probe {
        fn name(&self) -> &str {
            "probe"
        }
        fn tick(&mut self, _ctx: &mut SimContext<'_>) {
            if self.in_lease.load(Ordering::SeqCst) {
                self.violations.fetch_add(1, Ordering::SeqCst);
            }
            let n = self.ticks.fetch_add(1, Ordering::SeqCst) + 1;
            assert!(self.panic_at != Some(n), "probe panics on request");
        }
    }

    /// Writes one voxel per tick and one per delivered event: state depends on both.
    struct Writer;

    impl Subsystem for Writer {
        fn name(&self) -> &str {
            "writer"
        }
        fn tick(&mut self, ctx: &mut SimContext<'_>) {
            let t = ctx.tick.0 as i32;
            ctx.world
                .set(VoxelPos::new(t, 1, 1), Voxel::from_material(MaterialId(1)));
            let events = ctx.events().len() as i32;
            ctx.world.set(
                VoxelPos::new(t, 2, 1),
                Voxel::from_material(MaterialId(2 + events as u16)),
            );
        }
    }

    fn world() -> VoxelWorld {
        let mut w = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-256, -256, -256),
            VoxelPos::new(256, 256, 256),
        ));
        for x in -2..2 {
            for y in -2..2 {
                for z in -2..2 {
                    w.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        w
    }

    fn registry() -> Arc<MaterialRegistry> {
        Arc::new(MaterialRegistry::load_bundled().expect("bundled materials"))
    }

    fn host(probe: Option<Probe>, threaded: bool) -> SimHost {
        let host = SimHost::new(7, world(), registry(), threaded).expect("host");
        if let Some(p) = probe {
            host.add_subsystem(Box::new(p)).expect("add");
        }
        host
    }

    /// Polls `done` for up to ten seconds.
    fn wait_for(mut done: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if done() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        false
    }

    #[test]
    fn ticks_run_only_outside_leases_and_owed_count_is_respected() {
        let probe = Probe::default();
        let host = host(Some(probe.clone()), true);
        let lease = host.lease().expect("lease");
        probe.in_lease.store(true, Ordering::SeqCst);
        host.advance(0.26); // five ticks owed
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            probe.ticks.load(Ordering::SeqCst),
            0,
            "ticked during a lease"
        );
        probe.in_lease.store(false, Ordering::SeqCst);
        drop(lease);
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) == 5));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(probe.ticks.load(Ordering::SeqCst), 5, "ran more than owed");
        // Leases taken while ticks are owed never overlap a tick.
        for _ in 0..20 {
            host.advance(0.1);
            let _lease = host.lease().expect("lease");
            probe.in_lease.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(2));
            probe.in_lease.store(false, Ordering::SeqCst);
        }
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) > 5));
        std::thread::sleep(Duration::from_millis(200));
        assert!(probe.ticks.load(Ordering::SeqCst) <= 45);
        assert_eq!(probe.violations.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn the_backlog_is_capped() {
        let probe = Probe::default();
        let host = host(Some(probe.clone()), true);
        host.advance(100.0);
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) >= 5));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            probe.ticks.load(Ordering::SeqCst),
            MAX_TICKS_PER_FRAME_PER_SPEED
        );
    }

    #[test]
    fn lookahead_runs_at_most_one_tick_ahead_and_the_next_tick_of_time_pays_for_it() {
        let probe = Probe::default();
        let host = host(Some(probe.clone()), true);
        host.set_lookahead(true);
        // Nothing owed: one tick runs ahead, and no more.
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) == 1));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            probe.ticks.load(Ordering::SeqCst),
            1,
            "ran more than one ahead"
        );
        // Five ticks of time: the first pays for the tick ahead, then four owed and one ahead.
        host.advance(5.2 * TICK_DT_S);
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) == 6));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(probe.ticks.load(Ordering::SeqCst), 6);
        assert!(
            host.alpha() == 0.0,
            "a tick ahead reads as the start of the interval"
        );
    }

    /// The drawn moment advances smoothly at real time between ticks that finish in bursts,
    /// never passes the newest state and stays within the kept states.
    #[test]
    fn the_display_tick_is_smooth_and_bounded() {
        let host = host(None, false);
        let frame_s = 1.0 / 60.0;
        let mut last = host.display_tick();
        let mut steps = Vec::new();
        for frame in 0..600 {
            host.advance(frame_s);
            // Ticks land in bursts: nothing for a while, then all owed at once.
            if frame % 9 == 8 {
                host.lease().expect("lease").run_inline();
            }
            let now = host.display_tick();
            let newest = host.tick_index().0 as f64;
            assert!(now <= newest + 1e-9, "passed the newest state");
            assert!(now >= newest - DISPLAY_MAX_BEHIND_TICKS - 1e-9);
            assert!(now >= last - 1e-9, "went backwards at frame {frame}");
            if frame >= 120 {
                steps.push(now - last);
            }
            last = now;
        }
        // After settling, every frame moves forward by about one frame of time.
        let per_frame = frame_s / TICK_DT_S;
        for step in &steps {
            assert!(
                (step - per_frame).abs() < 0.5 * per_frame,
                "uneven step {step} (expected {per_frame})"
            );
        }
    }

    #[test]
    fn pause_owes_nothing_and_step_runs_one_tick() {
        let probe = Probe::default();
        let host = host(Some(probe.clone()), true);
        lock(&host.shared.timing).paused = true;
        host.advance(1.0);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(probe.ticks.load(Ordering::SeqCst), 0);
        lock(&host.shared.timing).step_requested = true;
        host.advance(0.0);
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) == 1));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(probe.ticks.load(Ordering::SeqCst), 1, "one step, one tick");
        lock(&host.shared.timing).paused = false;
        host.advance(0.11);
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) == 3));
    }

    #[test]
    fn try_lease_skips_while_a_tick_is_in_flight_and_waits_after_too_many_skips() {
        /// A tick that takes a while, so the test can find it in flight.
        struct Slow(Arc<AtomicBool>);
        impl Subsystem for Slow {
            fn name(&self) -> &str {
                "slow"
            }
            fn tick(&mut self, _ctx: &mut SimContext<'_>) {
                self.0.store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(300));
                self.0.store(false, Ordering::SeqCst);
            }
        }
        let running = Arc::new(AtomicBool::new(false));
        let host = SimHost::new(7, world(), registry(), true).expect("host");
        host.add_subsystem(Box::new(Slow(Arc::clone(&running))))
            .expect("add");
        host.advance(0.06);
        assert!(wait_for(|| running.load(Ordering::SeqCst)));
        // In flight: every try skips, until the cap, which waits for the tick and gets the world.
        let started = Instant::now();
        for _ in 0..MAX_FRAMES_WITHOUT_WORLD {
            assert!(host.try_lease().expect("try").is_none());
        }
        assert!(started.elapsed() < Duration::from_millis(100));
        let lease = host
            .try_lease()
            .expect("try")
            .expect("waited for the world");
        assert!(!running.load(Ordering::SeqCst), "no tick runs in a lease");
        drop(lease);
        // Idle: the world is there at once.
        assert!(host.try_lease().expect("try").is_some());
    }

    #[test]
    fn stop_joins_the_thread_and_later_leases_still_work() {
        let probe = Probe::default();
        let host = host(Some(probe.clone()), true);
        host.stop().expect("stop");
        host.stop().expect("stop again");
        host.advance(1.0);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(probe.ticks.load(Ordering::SeqCst), 0, "ticked after stop");
        let mut lease = host.lease().expect("lease");
        lease.run_ticks(2);
        assert_eq!(lease.tick_index().0, 2);
        assert_eq!(probe.ticks.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_panic_in_a_tick_surfaces_as_an_error() {
        let probe = Probe {
            panic_at: Some(2),
            ..Probe::default()
        };
        let host = host(Some(probe.clone()), true);
        host.advance(0.26);
        assert!(wait_for(|| host.lease().is_err()));
        assert!(host.stop().is_err());
    }

    /// Scripted events at fixed ticks, and a scripted player ticking after every tick, with the
    /// structural subsystem and a falling block in the player's way (the player collides with
    /// it through the structural view, as in the app): the threaded host (owed ticks, real sim
    /// thread) and the inline host give the same hash of the world and the simulation, and of
    /// the player's pose.
    #[test]
    fn threaded_and_inline_hosts_give_the_same_hash() {
        use cw_data::PlayerData;
        use cw_game::{Mode, Player, PlayerScript};
        use cw_physics::{MaterialClasses, VoxelWater};
        use cw_sim_structural::{Structural, StructuralView};
        const TICKS: u64 = 80;
        let registry = registry();
        let data = PlayerData::load_bundled().expect("player data");
        let classes = MaterialClasses::from_registry(&registry);
        let script = PlayerScript::parse(
            "0 forward=1 yaw=90\n30 forward=1 yaw=45 jump=1\n31 forward=1 yaw=45\n60 right=1 yaw=0\n",
        )
        .expect("script");
        let event = |t: u64| SimEvent::VoxelsAdded {
            region: VoxelBox::single(VoxelPos::new(t as i32, 3, 1)),
        };
        // A stone floor under the player (id 1 is any solid material of the bundled set).
        let rock = Voxel::from_material(registry.id_of("granite").expect("granite"));
        // A 1 m cube of rock floating 1 m up in the player's way (x = 2 to 3 m): it detaches at
        // the first tick, falls and rests on the floor, where the player cannot step onto it.
        let block = VoxelBox::new(VoxelPos::new(20, 10, -5), VoxelPos::new(30, 20, 5));
        let floor_world = || {
            let mut w = world();
            w.fill_box(
                VoxelPos::new(-60, -8, -60),
                VoxelPos::new(60, -1, 60),
                Voxel::from_material(MaterialId(1)),
            );
            w.fill_box(block.min, block.max, rock);
            w
        };
        let make_player = || {
            let player = Player::new(
                &data,
                cw_core::glam::DVec3::new(0.0, 0.5, 0.0),
                Mode::Survival,
            );
            Arc::new(Mutex::new((player, 0_u64)))
        };
        let hook = |player: &Arc<Mutex<(Player, u64)>>,
                    view: StructuralView,
                    seen: Arc<AtomicU64>|
         -> AfterTick {
            let player = Arc::clone(player);
            let mut bodies = Vec::new();
            let classes = classes.clone();
            let script = script.clone();
            Box::new(move |world: &mut VoxelWorld, _next_tick: u64| {
                let world = &*world;
                let mut p = lock(&player);
                let (body, tick) = &mut *p;
                let water = VoxelWater::new(world, &classes);
                view.bodies_near(body.body().position_m, 5.0, &mut bodies);
                seen.fetch_add(bodies.len() as u64, Ordering::SeqCst);
                body.apply_hits(&view.take_player_hits());
                body.tick(
                    &script.input_at(*tick),
                    world,
                    &classes,
                    &water,
                    &bodies,
                    TICK_DT_S as f32,
                );
                view.set_player_capsule(body.capsule());
                *tick += 1;
                Vec::new()
            })
        };

        let seen = Arc::new(AtomicU64::new(0));
        let inline_player = make_player();
        let inline = SimHost::new(7, floor_world(), Arc::clone(&registry), false).expect("host");
        inline.add_subsystem(Box::new(Writer)).expect("add");
        let (structural, view) = Structural::new();
        inline.add_subsystem(Box::new(structural)).expect("add");
        inline
            .set_after_tick(hook(&inline_player, view, Arc::clone(&seen)))
            .expect("after tick");
        for t in 0..TICKS {
            if t % 7 == 0 {
                inline.lease().expect("lease").emit(event(t));
            }
            if t == 0 {
                inline
                    .lease()
                    .expect("lease")
                    .emit(SimEvent::VoxelsAdded { region: block });
            }
            inline.advance(TICK_DT_S);
            inline.lease().expect("lease").run_inline();
        }
        let direct = inline.lease().expect("lease").state_hash();
        let direct_pose = lock(&inline_player).0.pose_hash();
        assert_eq!(inline.tick_index().0, TICKS);

        let threaded_player = make_player();
        let host = SimHost::new(7, floor_world(), registry, true).expect("host");
        host.add_subsystem(Box::new(Writer)).expect("add");
        let (structural, view) = Structural::new();
        host.add_subsystem(Box::new(structural)).expect("add");
        host.set_after_tick(hook(&threaded_player, view, Arc::new(AtomicU64::new(0))))
            .expect("after tick");
        let reached = AtomicU64::new(0);
        for t in 0..TICKS {
            if t % 7 == 0 {
                host.lease().expect("lease").emit(event(t));
            }
            if t == 0 {
                host.lease()
                    .expect("lease")
                    .emit(SimEvent::VoxelsAdded { region: block });
            }
            host.advance(TICK_DT_S);
            assert!(wait_for(|| {
                reached.store(host.counters().tick_index, Ordering::SeqCst);
                reached.load(Ordering::SeqCst) == t + 1
            }));
        }
        assert_eq!(host.lease().expect("lease").state_hash(), direct);
        assert_eq!(lock(&threaded_player).0.pose_hash(), direct_pose);
        // The script moved the player, and the falling block was among the bodies it saw.
        assert_ne!(direct_pose, lock(&make_player()).0.pose_hash());
        assert!(seen.load(Ordering::SeqCst) > 3, "the player met the debris");
    }
}
