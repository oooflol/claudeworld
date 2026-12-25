//! The `industry` subsystem: runs the [`Factory`] on the scheduler's clock, posts the soot to the
//! pollution port, wakes the chunks around a failed vessel and publishes the snapshot.

use crate::config::IndustryConfig;
use crate::handle::{IndustryHandle, IndustrySnapshot, MachineSnapshot, Shared, lock};
use crate::machine::{ChemError, ChemTables, Factory, RuptureEvent};
use cw_data::{GasRegistry, MachineRegistry, MaterialRegistry, ReactionRegistry};
use cw_sim::{InvariantReport, PollutionDeposit, PollutionPort, SimContext, Subsystem, WakePolicy};
use cw_voxel::VoxelWorld;
use std::sync::{Arc, Mutex};

/// The industry: machines, pipes and power networks as a scheduler subsystem.
pub struct Industry {
    factory: Factory,
    shared: Arc<Mutex<Shared>>,
    pollution: Option<PollutionPort>,
    ruptures: Vec<RuptureEvent>,
    commands_rejected: u64,
    ledger_ok: bool,
    violations: Vec<String>,
    steps_since_snapshot: u32,
    soot_posted_ug: u128,
}

impl Industry {
    /// Builds the industry from the registries (`reactions` supplies the `Process` and
    /// `Combustion` rules).
    pub fn new(
        materials: Arc<MaterialRegistry>,
        gases: Arc<GasRegistry>,
        machines: Arc<MachineRegistry>,
        reactions: &ReactionRegistry,
        config: IndustryConfig,
    ) -> Result<(Self, IndustryHandle), ChemError> {
        let tables = Arc::new(ChemTables::new(
            materials, gases, machines, reactions, config,
        )?);
        let factory = Factory::new(Arc::clone(&tables));
        let shared = Arc::new(Mutex::new(Shared {
            commands: Vec::new(),
            next_id: 0,
            tables: Arc::clone(&tables),
            pending_tables: None,
            snapshot: Arc::new(IndustrySnapshot {
                ledger: factory.books().ledger.clone(),
                ledger_ok: true,
                ..IndustrySnapshot::default()
            }),
        }));
        let handle = IndustryHandle::new(Arc::clone(&shared));
        Ok((
            Self {
                factory,
                shared,
                pollution: None,
                ruptures: Vec::new(),
                commands_rejected: 0,
                ledger_ok: true,
                violations: Vec::new(),
                steps_since_snapshot: 0,
                soot_posted_ug: 0,
            },
            handle,
        ))
    }

    /// Connects the pollution port: the soot of the exhaust is posted to it every tick.
    pub fn set_pollution(&mut self, port: PollutionPort) {
        self.pollution = Some(port);
    }

    /// The engine (read-only).
    pub fn factory(&self) -> &Factory {
        &self.factory
    }

    fn publish(&mut self, tick: u64) {
        let t = Arc::clone(self.factory.tables());
        let cfg = &t.config;
        self.steps_since_snapshot += 1;
        if self.steps_since_snapshot < cfg.snapshot_every_ticks.max(1) {
            return;
        }
        self.steps_since_snapshot = 0;
        if tick.is_multiple_of(u64::from(cfg.check_every_ticks.max(1))) {
            self.violations = self.factory.invariants();
            self.ledger_ok = self.violations.is_empty();
        }
        let machines = self
            .factory
            .machines()
            .iter()
            .map(|m| MachineSnapshot {
                id: m.id,
                def_id: m.def_id,
                def_name: t.def(m).name.clone(),
                pos_voxel: m.pos_voxel,
                temp_k: m.temp_k,
                pressure_pa: t.pressure_pa(m),
                ruptured: m.ruptured,
                vent_open: m.vent_open,
                power_in_w: m.power_in_w,
                power_out_w: m.power_out_w,
                power_exported_w: m.power_exported_w,
                exported_j: m.exported_j,
                solids_mg: m.solids_mg.iter().map(|(k, v)| (*k, *v)).collect(),
                gases_umol: m.gases_umol.clone(),
                solid_total_mg: m.solid_total_mg(),
                gas_total_umol: m.gas_total_umol(),
            })
            .collect();
        let snapshot = Arc::new(IndustrySnapshot {
            tick,
            machines,
            pipe_links: self.factory.pipes().len(),
            power_links: self.factory.power().links().len(),
            pipes: self.factory.pipes().iter().map(|l| (l.a, l.b)).collect(),
            power_pairs: self
                .factory
                .power()
                .links()
                .iter()
                .filter_map(|&(lo, hi)| {
                    Some((
                        self.factory.machines().get(lo)?.id,
                        self.factory.machines().get(hi)?.id,
                    ))
                })
                .collect(),
            ruptures: self.ruptures.clone(),
            ledger: self.factory.books().ledger.clone(),
            energy: self.factory.books().energy,
            ledger_ok: self.ledger_ok,
            violations: self.violations.clone(),
            commands_rejected: self.commands_rejected,
        });
        lock(&self.shared).snapshot = snapshot;
    }
}

impl Subsystem for Industry {
    fn name(&self) -> &str {
        "industry"
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        // The machines read no voxels: they have nothing to do in any chunk.
        for c in ctx.pending_chunks() {
            ctx.settle(c);
        }
        let (commands, new_tables) = {
            let mut s = lock(&self.shared);
            (std::mem::take(&mut s.commands), s.pending_tables.take())
        };
        if let Some(t) = new_tables {
            self.factory.set_tables(t);
        }
        for c in commands {
            if !c.apply(&mut self.factory) {
                self.commands_rejected += 1;
            }
        }
        let out = self.factory.step(ctx.dt_s);
        if let Some(port) = &self.pollution {
            for (cell, soot_ug) in out.deposits {
                self.soot_posted_ug += u128::from(soot_ug);
                port.post(PollutionDeposit { cell, soot_ug });
            }
        }
        for r in out.ruptures {
            tracing::warn!(machine = r.machine.0, def = %r.def_name, cause = ?r.cause, "vessel ruptured");
            ctx.wake(r.pos_voxel.chunk());
            self.ruptures.push(r);
        }
        self.publish(self.factory.tick());
    }

    fn wake_policy(&self) -> WakePolicy {
        // The machines read no voxels: edits wake nothing for them.
        WakePolicy {
            reach_voxels: 0,
            own_reach_voxels: 0,
            on_value_changes: false,
        }
    }

    fn invariants(&self, _world: &VoxelWorld) -> InvariantReport {
        InvariantReport {
            violations: self.factory.invariants(),
        }
    }

    fn state_hash(&self) -> u64 {
        self.factory.state_hash()
    }

    fn summary(&self) -> Option<String> {
        let m = self.factory.machines();
        let books = self.factory.books();
        let vented: u128 = books.ledger.vented_umol.iter().sum();
        Some(format!(
            "{} machines ({} ruptured), {} pipes, {} power links, vented {:.3} mol, soot {:.3} g, shaft {:.1} kJ, work {:.1} kJ, books {}",
            m.len(),
            m.iter().filter(|x| x.ruptured).count(),
            self.factory.pipes().len(),
            self.factory.power().links().len(),
            vented as f64 * 1.0e-6,
            books.ledger.pollution_ug as f64 * 1.0e-6,
            books.energy.shaft_generated_j * 1.0e-3,
            books.energy.work_done_j * 1.0e-3,
            if self.factory.invariants().is_empty() {
                "closed"
            } else {
                "VIOLATED"
            },
        ))
    }
}
