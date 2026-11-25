//! Hosts the simulation in the app (ADR 0004): a dedicated `sim` thread owns the ticking, the main
//! thread leases the world once per frame. Also the real-time accounting (fixed timestep,
//! pause / step / speed) and the debug panel. Subsystems are registered in
//! [`register_subsystems`] (one line per subsystem, kept here so milestone tasks do not touch the
//! main loop).
//!
//! The world, the scheduler and the controls live in one [`State`] behind one mutex. The sim
//! thread runs one tick at a time while it owes ticks, is not paused and the main thread is not
//! waiting; the main thread's [`Lease`] holds the mutex, so ticks never run during a lease and
//! the world the frame sees is always between ticks.

use crate::bench::SimCounters;
use anyhow::{Result, anyhow};
use cw_core::time::{SimTick, TICK_DT_S};
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent};
use cw_sim_granular::{Granular, GranularHandle};
use cw_sim_structural::StructuralView;
use cw_voxel::VoxelWorld;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Tick rate multipliers offered by the debug UI (fast-forward of the active zone).
pub const SPEEDS: [u32; 3] = [1, 4, 16];
/// Upper bound on owed simulation ticks per unit of speed (prevents a spiral of death when the
/// simulation is slower than real time: the backlog beyond is dropped).
const MAX_TICKS_PER_FRAME_PER_SPEED: u32 = 5;
/// Minimum wall time between two samples of the achieved speed (seconds).
const SPEED_SAMPLE_S: f64 = 0.5;

/// Registers the subsystems of the game, in execution order. M3 tasks B and C add theirs here
/// with `sim.add_subsystem(Box::new(...), rate_divisor)`.
fn register_subsystems(sim: &mut Sim) -> StructuralView {
    crate::sim_structural::register(sim)
}

/// Everything the sim thread and the lease holder share, behind the mutex of [`Shared`].
struct State {
    sim: Sim,
    world: VoxelWorld,
    registry: Arc<MaterialRegistry>,
    granular: GranularHandle,
    /// Simulated time not yet turned into owed ticks, in seconds.
    accumulator_s: f64,
    /// Whole ticks the sim thread still has to run.
    owed: u32,
    paused: bool,
    step_requested: bool,
    speed: u32,
    /// Extra multiplier from `--set sim_speed` (1 = none).
    speed_factor: f64,
    /// Ticks the sim thread finished since the previous frame's lease.
    ticks_since_frame: u32,
    /// Simulated time per real time over the last sample interval, smoothed.
    achieved_speed: f64,
    speed_mark: (Instant, u64),
    /// Slowest tick executed through this host so far.
    worst_tick_ms: f64,
    /// Main-thread time spent waiting for the lease at the last frame, ms.
    lease_wait_ms: f64,
    shutdown: bool,
    /// Set when the sim thread caught a panic in a tick.
    failure: Option<String>,
}

impl State {
    /// Whether the sim thread has a tick to run.
    fn wants_tick(&self) -> bool {
        if self.paused {
            self.step_requested
        } else {
            self.owed > 0
        }
    }

    /// Runs one tick and updates the published counters.
    fn tick(&mut self, shared: &Shared) {
        let started = Instant::now();
        self.sim.tick(&mut self.world, &self.registry);
        let stats = self.sim.stats();
        self.worst_tick_ms = self.worst_tick_ms.max(stats.last_tick_ms);
        self.ticks_since_frame += 1;
        if let Ok(mut c) = shared.counters.lock() {
            c.ticks += 1;
            c.tick_index = self.sim.tick_index().0;
            c.tick_ms_sum += stats.last_tick_ms;
            c.tick_wall_ms_sum += started.elapsed().as_secs_f64() * 1e3;
        }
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

struct Shared {
    state: Mutex<State>,
    /// Signalled when the sim thread may have work (owed ticks, step, shutdown) or may resume
    /// (the lease ended).
    wake: Condvar,
    /// Set by the main thread before it asks for the lock, so the sim thread yields at the next
    /// tick boundary instead of relying on mutex fairness.
    main_waiting: AtomicBool,
    /// Cumulative tick counters, readable without the state lock.
    counters: Mutex<SimCounters>,
    /// Lease wait (ms) and ticks finished between the last two frames, readable without the lock.
    frame: Mutex<(f64, u32)>,
}

/// The sim thread's loop: wait until a tick is owed and nobody wants the world, run it, repeat.
fn sim_thread(shared: &Shared) {
    let Ok(mut guard) = shared.state.lock() else {
        return;
    };
    loop {
        guard = match shared.wake.wait_while(guard, |s| {
            !s.shutdown
                && (!s.wants_tick()
                    || s.failure.is_some()
                    || shared.main_waiting.load(Ordering::SeqCst))
        }) {
            Ok(g) => g,
            Err(_) => return,
        };
        if guard.shutdown {
            return;
        }
        let state = &mut *guard;
        if state.paused {
            state.step_requested = false;
        } else {
            state.owed -= 1;
        }
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| state.tick(shared)));
        if let Err(payload) = result {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_owned());
            tracing::error!(%message, "the simulation thread panicked");
            state.failure = Some(message);
        }
    }
}

/// The simulation scheduler plus the real-time controls around it, running on its own thread.
pub struct SimHost {
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
    structural: StructuralView,
    granular: GranularHandle,
}

impl SimHost {
    /// Creates the scheduler for a world with the given seed, registers the subsystems and starts
    /// the sim thread. The host owns the world from now on: reach it through [`SimHost::lease`].
    pub fn new(
        world_seed: u64,
        world: VoxelWorld,
        registry: Arc<MaterialRegistry>,
    ) -> Result<Self> {
        let mut sim = Sim::new(world_seed);
        // Granular matter first: later subsystems see its edits of the same tick.
        let granular = Granular::new();
        let granular_handle = granular.handle();
        sim.add_subsystem(Box::new(granular), 1);
        let structural = register_subsystems(&mut sim);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                sim,
                world,
                registry,
                granular: granular_handle.clone(),
                accumulator_s: 0.0,
                owed: 0,
                paused: false,
                step_requested: false,
                speed: 1,
                speed_factor: 1.0,
                ticks_since_frame: 0,
                achieved_speed: 0.0,
                speed_mark: (Instant::now(), 0),
                worst_tick_ms: 0.0,
                lease_wait_ms: 0.0,
                shutdown: false,
                failure: None,
            }),
            wake: Condvar::new(),
            main_waiting: AtomicBool::new(false),
            counters: Mutex::new(SimCounters::default()),
            frame: Mutex::new((0.0, 0)),
        });
        let thread = {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("sim".to_owned())
                .spawn(move || sim_thread(&shared))
                .map_err(|e| anyhow!("cannot start the simulation thread: {e}"))?
        };
        Ok(Self {
            shared,
            thread: Mutex::new(Some(thread)),
            structural,
            granular: granular_handle,
        })
    }

    /// Takes the world for the main thread: waits for the tick in flight (if any), then no tick
    /// runs until the lease is dropped. Fails if the simulation thread has panicked.
    pub fn lease(&self) -> Result<Lease<'_>> {
        let started = Instant::now();
        self.shared.main_waiting.store(true, Ordering::SeqCst);
        let guard = self.shared.state.lock();
        let lease = match guard {
            Ok(guard) => Lease {
                shared: &self.shared,
                guard,
                waited: started.elapsed(),
            },
            Err(_) => {
                self.shared.main_waiting.store(false, Ordering::SeqCst);
                return Err(anyhow!("the simulation state is poisoned"));
            }
        };
        // Dropping the lease on the error path clears the flag.
        if let Some(message) = lease.state().failure.clone() {
            return Err(anyhow!("the simulation thread panicked: {message}"));
        }
        Ok(lease)
    }

    /// Registers another subsystem after the built-in ones (hydro).
    pub fn add_subsystem(&self, subsystem: Box<dyn cw_sim::Subsystem>) -> Result<()> {
        self.lease()?.state_mut().sim.add_subsystem(subsystem, 1);
        Ok(())
    }

    /// Sets the speed multiplier of the real-time accumulator (any positive number).
    pub fn set_speed(&self, speed: f64) -> Result<()> {
        self.lease()?.state_mut().speed_factor = speed.max(0.01);
        Ok(())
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
        self.shared.counters.lock().map(|c| *c).unwrap_or_default()
    }

    /// Main-thread milliseconds spent waiting for the simulation during the last frame, and the
    /// ticks the simulation finished between the last two frames.
    pub fn last_frame(&self) -> (f64, u32) {
        self.shared.frame.lock().map(|f| *f).unwrap_or_default()
    }

    /// Stops the sim thread and joins it. Idempotent. Returns an error if the thread panicked.
    /// Leases still work afterwards; no further ticks run except through [`Lease::run_ticks`].
    pub fn stop(&self) -> Result<()> {
        if let Ok(mut state) = self.shared.state.lock() {
            state.shutdown = true;
        }
        self.shared.wake.notify_all();
        let handle = self.thread.lock().ok().and_then(|mut t| t.take());
        if let Some(handle) = handle
            && handle.join().is_err()
        {
            return Err(anyhow!("the simulation thread panicked"));
        }
        let failure = self
            .shared
            .state
            .lock()
            .ok()
            .and_then(|s| s.failure.clone());
        match failure {
            Some(message) => Err(anyhow!("the simulation thread panicked: {message}")),
            None => Ok(()),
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
    structural: &'a StructuralView,
}

impl Events<'_> {
    /// Queues an event for the subsystems.
    pub fn emit(&mut self, event: SimEvent) {
        self.sim.emit(event);
    }

    /// The structural subsystem's published state.
    pub fn structural(&self) -> &StructuralView {
        self.structural
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.shared.main_waiting.store(false, Ordering::SeqCst);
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
    pub fn parts<'s>(
        &'s mut self,
        structural: &'s StructuralView,
    ) -> (&'s mut VoxelWorld, Events<'s>) {
        let state = self.state_mut();
        (
            &mut state.world,
            Events {
                sim: &mut state.sim,
                structural,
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

    /// Pauses or resumes the real-time accounting (a paused simulation owes no ticks).
    pub fn set_paused(&mut self, paused: bool) {
        self.state_mut().paused = paused;
    }

    /// Asks for one tick while paused.
    pub fn request_step(&mut self) {
        self.state_mut().step_requested = true;
    }

    /// Hash of the whole simulation state (voxels, subsystems, tick counter).
    #[cfg(test)]
    pub fn state_hash(&self) -> u64 {
        let state = self.state();
        state.sim.state_hash(&state.world)
    }

    /// Runs `n` ticks right now, synchronously, outside the real-time accounting (tests and
    /// scripted setup).
    pub fn run_ticks(&mut self, n: u32) {
        let shared = self.shared;
        let state = self.state_mut();
        for _ in 0..n {
            state.tick(shared);
        }
    }

    /// Turns the elapsed render time (times the speed) into owed ticks for the sim thread,
    /// capped at [`MAX_TICKS_PER_FRAME_PER_SPEED`] per unit of speed; the backlog beyond is
    /// dropped. When paused, owes nothing (a requested step still runs).
    pub fn advance(&mut self, dt_s: f64) {
        let waited_ms = self.waited.as_secs_f64() * 1e3;
        let shared = self.shared;
        let state = self.state_mut();
        state.lease_wait_ms = waited_ms;
        if state.paused {
            state.accumulator_s = 0.0;
            state.owed = 0;
        } else {
            state.accumulator_s += dt_s * f64::from(state.speed) * state.speed_factor;
            let cap = (f64::from(MAX_TICKS_PER_FRAME_PER_SPEED * state.speed) * state.speed_factor)
                .ceil() as u32;
            let whole = (state.accumulator_s / TICK_DT_S).floor();
            if whole >= 1.0 {
                state.accumulator_s -= whole * TICK_DT_S;
                state.owed = state.owed.saturating_add(whole as u32).min(cap);
            }
        }
        // Achieved speed from tick indices over wall time.
        let ticks = state.sim.tick_index().0;
        let (mark_at, mark_ticks) = state.speed_mark;
        let elapsed_s = mark_at.elapsed().as_secs_f64();
        if elapsed_s >= SPEED_SAMPLE_S {
            let now = (ticks - mark_ticks) as f64 * TICK_DT_S / elapsed_s;
            state.achieved_speed += 0.2 * (now - state.achieved_speed);
            state.speed_mark = (Instant::now(), ticks);
        }
        if let Ok(mut frame) = shared.frame.lock() {
            *frame = (waited_ms, state.ticks_since_frame);
        }
        state.ticks_since_frame = 0;
    }

    /// How far simulated time is into the next tick, in `0..1`: the interpolation factor between
    /// the last two ticks for drawing moving things. A sim thread that lags behind reads as 1.
    pub fn alpha(&self) -> f32 {
        let state = self.state();
        ((state.accumulator_s + f64::from(state.owed) * TICK_DT_S) / TICK_DT_S).clamp(0.0, 1.0)
            as f32
    }

    /// Simulated time since the last tick in seconds (0 when paused), to extrapolate moving
    /// objects between ticks.
    pub fn since_tick_s(&self) -> f64 {
        let state = self.state();
        if state.paused {
            0.0
        } else {
            (state.accumulator_s + f64::from(state.owed) * TICK_DT_S).clamp(0.0, TICK_DT_S)
        }
    }

    /// The simulation section of the debug window: controls, tick time per subsystem, activity.
    pub fn ui(&mut self, structural: &StructuralView, ui: &mut egui::Ui) {
        let (paused, speed) = (self.state().paused, self.state().speed);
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
        if toggle_pause {
            self.set_paused(!paused);
        }
        if step {
            self.request_step();
        }
        self.state_mut().speed = new_speed;
        let state = self.state();
        let s = state.sim.stats();
        // `--set sim_speed` multiplies the buttons; show what is asked for and what the
        // simulation thread manages.
        ui.label(format!(
            "speed: requested {:.0}x, achieved {:.1}x real time",
            f64::from(state.speed) * state.speed_factor,
            state.achieved_speed
        ));
        ui.label(format!(
            "tick {}  last {:.3} ms (framework {:.3})  worst {:.2} ms  {} tick(s) since the last frame, {} owed, waited {:.2} ms for the tick in flight",
            s.ticks,
            s.last_tick_ms,
            s.last_overhead_ms,
            state.worst_tick_ms,
            state.ticks_since_frame,
            state.owed,
            state.lease_wait_ms
        ));
        ui.label(format!(
            "active chunks {}   events in/out {}/{}",
            s.active_chunks, s.events_in, s.events_out
        ));
        crate::sim_structural::ui(structural, ui);
        for sub in &s.subsystems {
            ui.label(format!(
                "  {}: {:.3} ms (avg {:.3}, max {:.2})",
                sub.name, sub.last_ms, sub.avg_ms, sub.max_ms
            ));
        }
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
    use std::sync::atomic::{AtomicU32, AtomicU64};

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

    fn host(probe: Option<Probe>) -> SimHost {
        let registry = Arc::new(MaterialRegistry::load_bundled().expect("bundled materials"));
        let host = SimHost::new(7, world(), registry).expect("host");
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
        let host = host(Some(probe.clone()));
        let mut lease = host.lease().expect("lease");
        probe.in_lease.store(true, Ordering::SeqCst);
        lease.advance(0.26); // five ticks owed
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
            let mut lease = host.lease().expect("lease");
            probe.in_lease.store(true, Ordering::SeqCst);
            lease.advance(0.1);
            std::thread::sleep(Duration::from_millis(2));
            probe.in_lease.store(false, Ordering::SeqCst);
        }
        // Two ticks owed per round: the sim thread catches up in the gaps (the cap may drop some).
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) > 5));
        std::thread::sleep(Duration::from_millis(200));
        assert!(probe.ticks.load(Ordering::SeqCst) <= 45);
        assert_eq!(probe.violations.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn the_backlog_is_capped() {
        let probe = Probe::default();
        let host = host(Some(probe.clone()));
        host.lease().expect("lease").advance(100.0);
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) >= 5));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            probe.ticks.load(Ordering::SeqCst),
            MAX_TICKS_PER_FRAME_PER_SPEED
        );
    }

    #[test]
    fn pause_owes_nothing_and_step_runs_one_tick() {
        let probe = Probe::default();
        let host = host(Some(probe.clone()));
        {
            let mut lease = host.lease().expect("lease");
            lease.set_paused(true);
            lease.advance(1.0);
        }
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(probe.ticks.load(Ordering::SeqCst), 0);
        host.lease().expect("lease").request_step();
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) == 1));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(probe.ticks.load(Ordering::SeqCst), 1, "one step, one tick");
        {
            let mut lease = host.lease().expect("lease");
            lease.set_paused(false);
            lease.advance(0.11);
        }
        assert!(wait_for(|| probe.ticks.load(Ordering::SeqCst) == 3));
    }

    #[test]
    fn stop_joins_the_thread_and_later_leases_still_work() {
        let probe = Probe::default();
        let host = host(Some(probe.clone()));
        host.stop().expect("stop");
        host.stop().expect("stop again");
        host.lease().expect("lease").advance(1.0);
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
        let host = host(Some(probe.clone()));
        host.lease().expect("lease").advance(0.26);
        assert!(wait_for(|| host.lease().is_err()));
        assert!(host.stop().is_err());
    }

    /// Scripted events at fixed ticks: the threaded host (owed ticks, real sim thread) and plain
    /// `Sim::tick` calls give the same state hash.
    #[test]
    fn threaded_host_matches_direct_ticks() {
        const TICKS: u64 = 60;
        let registry = Arc::new(MaterialRegistry::load_bundled().expect("bundled materials"));
        let event = |t: u64| SimEvent::VoxelsAdded {
            region: VoxelBox::single(VoxelPos::new(t as i32, 3, 1)),
        };

        let mut sim = Sim::new(7);
        let granular = Granular::new();
        sim.add_subsystem(Box::new(granular), 1);
        let _ = register_subsystems(&mut sim);
        sim.add_subsystem(Box::new(Writer), 1);
        let mut direct_world = world();
        for t in 0..TICKS {
            if t % 7 == 0 {
                sim.emit(event(t));
            }
            sim.tick(&mut direct_world, &registry);
        }
        let direct = sim.state_hash(&direct_world);

        let host = SimHost::new(7, world(), registry).expect("host");
        host.add_subsystem(Box::new(Writer)).expect("add");
        let reached = AtomicU64::new(0);
        for t in 0..TICKS {
            {
                let mut lease = host.lease().expect("lease");
                if t % 7 == 0 {
                    lease.emit(event(t));
                }
                lease.advance(TICK_DT_S);
            }
            assert!(wait_for(|| {
                reached.store(host.counters().tick_index, Ordering::SeqCst);
                reached.load(Ordering::SeqCst) == t + 1
            }));
        }
        assert_eq!(host.lease().expect("lease").state_hash(), direct);
    }
}
