//! Hosts the simulation in the app: the fixed-timestep accumulator, pause / step / speed and the
//! debug panel. Subsystems are registered in [`register_subsystems`] (one line per subsystem,
//! kept here so milestone tasks do not touch the main loop).

use crate::bench::{SimCounters, TickSample};
use cw_core::time::{SimTick, TICK_DT_S};
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent};
use cw_sim_granular::{Granular, GranularHandle};
use cw_sim_structural::StructuralView;
use cw_voxel::VoxelWorld;
use std::time::Instant;

/// Tick rate multipliers offered by the debug UI (fast-forward of the active zone).
pub const SPEEDS: [u32; 3] = [1, 4, 16];
/// Upper bound on simulation ticks per rendered frame and unit of speed (prevents a spiral of
/// death when the simulation is slower than real time).
const MAX_TICKS_PER_FRAME_PER_SPEED: u32 = 5;
/// Wall-clock budget per frame for extra ticks: once the first tick of a frame has run, more
/// ticks start only while the frame's simulation time is below this (milliseconds).
const SIM_FRAME_BUDGET_MS: f64 = 40.0;

/// Registers the subsystems of the game, in execution order. M3 tasks B and C add theirs here
/// with `sim.add_subsystem(Box::new(...), rate_divisor)`.
fn register_subsystems(sim: &mut Sim) -> StructuralView {
    crate::sim_structural::register(sim)
}

/// The simulation scheduler plus the real-time controls around it.
pub struct SimHost {
    sim: Sim,
    structural: StructuralView,
    granular: GranularHandle,
    accumulator_s: f64,
    paused: bool,
    step_requested: bool,
    speed: u32,
    /// Extra multiplier from `--set sim_speed` (1 = none).
    speed_factor: f64,
    ticks_last_frame: u32,
    sim_ms_last_frame: f64,
    /// Simulated time per real time, smoothed over about 50 frames (what the speed achieves).
    achieved_speed: f64,
    /// Slowest tick executed through this host so far.
    worst_tick_ms: f64,
    counters: SimCounters,
    /// Ticks finished since the last [`SimHost::take_tick_samples`].
    tick_samples: Vec<TickSample>,
}

impl SimHost {
    /// Creates the scheduler for a world with the given seed and registers the subsystems.
    pub fn new(world_seed: u64) -> Self {
        let mut sim = Sim::new(world_seed);
        // Granular matter first: later subsystems see its edits of the same tick.
        let granular = Granular::new();
        let granular_handle = granular.handle();
        sim.add_subsystem(Box::new(granular), 1);
        let structural = register_subsystems(&mut sim);
        Self {
            sim,
            structural,
            granular: granular_handle,
            accumulator_s: 0.0,
            paused: false,
            step_requested: false,
            speed: 1,
            speed_factor: 1.0,
            ticks_last_frame: 0,
            sim_ms_last_frame: 0.0,
            achieved_speed: 0.0,
            worst_tick_ms: 0.0,
            counters: SimCounters::default(),
            tick_samples: Vec::new(),
        }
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

    /// Registers another subsystem after the built-in ones (hydro).
    pub fn add_subsystem(&mut self, subsystem: Box<dyn cw_sim::Subsystem>) {
        self.sim.add_subsystem(subsystem, 1);
    }

    /// Sets the speed multiplier of the real-time accumulator (any positive number).
    pub fn set_speed(&mut self, speed: f64) {
        self.speed_factor = speed.max(0.01);
    }

    /// Runs `n` ticks right now, outside the real-time accumulator.
    pub fn run_ticks(&mut self, n: u32, world: &mut VoxelWorld, registry: &MaterialRegistry) {
        for _ in 0..n {
            self.timed_tick(world, registry);
        }
    }

    /// One tick, with the counters of the perf logs updated.
    fn timed_tick(&mut self, world: &mut VoxelWorld, registry: &MaterialRegistry) {
        let started = Instant::now();
        let tick = self.sim.tick_index().0;
        self.sim.tick(world, registry);
        let stats = self.sim.stats();
        self.tick_samples.push(TickSample {
            tick,
            total_ms: stats.last_tick_ms,
            overhead_ms: stats.last_overhead_ms,
            subsystem_ms: stats.subsystems.iter().map(|s| s.last_ms).collect(),
        });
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
        self.counters.ticks += 1;
        self.counters.tick_ms_sum += self.sim.stats().last_tick_ms;
        self.counters.tick_wall_ms_sum += started.elapsed().as_secs_f64() * 1e3;
        self.counters.overhead_ms_sum += self.sim.stats().last_overhead_ms;
    }

    /// Mean milliseconds per run of every subsystem (over all runs since the start), `name=ms ...` (perf logs).
    pub fn subsystem_summary(&self) -> String {
        self.sim
            .stats()
            .subsystems
            .iter()
            .map(|s| format!("{}={:.2}", s.name, s.total_ms / s.runs.max(1) as f64))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The names of the subsystems, in registration order (the order of `TickSample::subsystem_ms`).
    pub fn subsystem_names(&self) -> Vec<String> {
        self.sim
            .stats()
            .subsystems
            .iter()
            .map(|s| s.name.clone())
            .collect()
    }

    /// The ticks that finished since the last call, for the perf logs.
    pub fn take_tick_samples(&mut self) -> Vec<TickSample> {
        std::mem::take(&mut self.tick_samples)
    }

    /// Cumulative tick counters for the perf logs.
    pub fn counters(&self) -> SimCounters {
        SimCounters {
            tick_index: self.sim.tick_index().0,
            ..self.counters
        }
    }

    /// The next tick to run (number of ticks executed so far).
    pub fn tick_index(&self) -> SimTick {
        self.sim.tick_index()
    }

    /// Main-thread milliseconds spent in the simulation during the last frame, and the ticks run.
    pub fn last_frame(&self) -> (f64, u32) {
        (self.sim_ms_last_frame, self.ticks_last_frame)
    }

    /// The structural subsystem's published state (debris to draw, counters).
    pub fn structural(&self) -> &StructuralView {
        &self.structural
    }

    /// How far the fixed-step accumulator is into the next tick, in `0..1`: the interpolation
    /// factor between the last two ticks for drawing moving things.
    pub fn alpha(&self) -> f32 {
        (self.accumulator_s / TICK_DT_S).clamp(0.0, 1.0) as f32
    }

    /// The statistics and grain snapshots of the granular subsystem.
    pub fn granular(&self) -> &GranularHandle {
        &self.granular
    }

    /// Simulated time since the last tick in seconds (0 when paused), to extrapolate moving
    /// objects between ticks.
    pub fn since_tick_s(&self) -> f64 {
        if self.paused {
            0.0
        } else {
            self.accumulator_s.clamp(0.0, TICK_DT_S)
        }
    }

    /// Queues an event (a player edit) for the subsystems.
    pub fn emit(&mut self, event: SimEvent) {
        self.sim.emit(event);
    }

    /// Runs as many fixed steps as the elapsed render time (times the speed) requires, capped per
    /// frame, or a single step when paused and one was requested.
    ///
    /// `after_tick` runs after every tick, once the subsystems have edited the world: the player
    /// ticks there.
    pub fn advance(
        &mut self,
        dt_s: f64,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        after_tick: &mut dyn FnMut(&VoxelWorld),
    ) {
        let started = Instant::now();
        let mut ticks = 0;
        if self.paused {
            self.accumulator_s = 0.0;
            if std::mem::take(&mut self.step_requested) {
                self.timed_tick(world, registry);
                after_tick(world);
                ticks = 1;
            }
        } else {
            self.accumulator_s += dt_s * f64::from(self.speed) * self.speed_factor;
            let cap = (f64::from(MAX_TICKS_PER_FRAME_PER_SPEED * self.speed) * self.speed_factor)
                .ceil() as u32;
            while self.accumulator_s >= TICK_DT_S && ticks < cap {
                if ticks > 0 && started.elapsed().as_secs_f64() * 1e3 > SIM_FRAME_BUDGET_MS {
                    break;
                }
                self.timed_tick(world, registry);
                after_tick(world);
                self.probe();
                self.accumulator_s -= TICK_DT_S;
                ticks += 1;
                self.worst_tick_ms = self.worst_tick_ms.max(self.sim.stats().last_tick_ms);
            }
            if self.accumulator_s >= TICK_DT_S {
                // Fell behind: drop the backlog rather than spiralling.
                self.accumulator_s = self.accumulator_s.min(TICK_DT_S);
            }
        }
        self.ticks_last_frame = ticks;
        self.sim_ms_last_frame = started.elapsed().as_secs_f64() * 1e3;
        if dt_s > 0.0 {
            let now = f64::from(ticks) * TICK_DT_S / dt_s;
            self.achieved_speed += 0.02 * (now - self.achieved_speed);
        }
    }

    /// The simulation section of the debug window: controls, tick time per subsystem, activity.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let s = self.sim.stats();
        ui.horizontal(|ui| {
            ui.label("Sim:");
            if ui
                .selectable_label(self.paused, if self.paused { "paused" } else { "pause" })
                .clicked()
            {
                self.paused = !self.paused;
            }
            if ui
                .add_enabled(self.paused, egui::Button::new("step"))
                .clicked()
            {
                self.step_requested = true;
            }
            for speed in SPEEDS {
                if ui
                    .selectable_label(self.speed == speed, format!("{speed}x"))
                    .clicked()
                {
                    self.speed = speed;
                }
            }
        });
        // `--set sim_speed` multiplies the buttons; show what is asked for and what the frame
        // budget lets through.
        ui.label(format!(
            "speed: requested {:.0}x, achieved {:.1}x real time",
            f64::from(self.speed) * self.speed_factor,
            self.achieved_speed
        ));
        ui.label(format!(
            "tick {}  last {:.3} ms (framework {:.3})  worst {:.2} ms  {} tick(s) in {:.2} ms this frame",
            s.ticks,
            s.last_tick_ms,
            s.last_overhead_ms,
            self.worst_tick_ms,
            self.ticks_last_frame,
            self.sim_ms_last_frame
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
