//! A compiled component in use: [`BlackBoxNode`] holds the shared model, its state and an
//! exact energy ledger; [`BenchSupply`] is the voltage source of the workbench tester.

use crate::micro_compile::CompiledBlackBox;
use crate::micro_thermal::{BlackBoxState, Evaluation};
use std::sync::Arc;

/// Internal resistance of the bench source, ohm: a lead-acid starter battery, 5-20 mOhm
/// (a 12 V car battery delivers 600-1000 A cold cranking current), so millimetre copper can
/// really be overloaded.
pub const DEFAULT_SOURCE_RESISTANCE_OHM: f64 = 0.02;
/// Relative tolerance of the energy ledger (rounding of the thermal solves).
const LEDGER_TOLERANCE: f64 = 1.0e-9;

/// A voltage source with internal resistance, wired across ports 0 (+) and 1 (-).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchSupply {
    /// Open-circuit voltage, V.
    pub emf_v: f64,
    /// Internal resistance, ohm (positive).
    pub source_resistance_ohm: f64,
}

/// The energy books of a component since its last reset, J.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnergyLedger {
    /// Electrical energy taken in.
    pub electrical_in_j: f64,
    /// Visible light radiated away.
    pub light_out_j: f64,
    /// Heat given to the surroundings.
    pub heat_to_ambient_j: f64,
    /// Heat stored in the component (relative to the reset temperatures).
    pub stored_heat_j: f64,
}

impl EnergyLedger {
    /// `in - light - ambient - stored`: zero up to rounding.
    pub fn residual_j(&self) -> f64 {
        self.electrical_in_j - self.light_out_j - self.heat_to_ambient_j - self.stored_heat_j
    }

    /// Whether the books close within the tolerance.
    pub fn balanced(&self) -> bool {
        let scale = self
            .electrical_in_j
            .abs()
            .max(self.heat_to_ambient_j.abs())
            .max(self.stored_heat_j.abs())
            .max(1.0);
        self.residual_j().abs() <= LEDGER_TOLERANCE * scale
    }
}

/// One reading of the bench tester.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchReading {
    /// Voltage across the component's ports 0 and 1, V.
    pub terminal_voltage_v: f64,
    /// Current through the component from port 0 to port 1, A.
    pub current_a: f64,
    /// The component's evaluation.
    pub eval: Evaluation,
}

/// A compiled component placed in the industry: a shared, immutable model plus its state.
#[derive(Clone, Debug)]
pub struct BlackBoxNode {
    model: Arc<CompiledBlackBox>,
    state: BlackBoxState,
    ledger: EnergyLedger,
    ambient_temp_k: f32,
}

impl BlackBoxNode {
    /// A cold, intact component in surroundings at `ambient_temp_k`.
    pub fn new(model: Arc<CompiledBlackBox>, ambient_temp_k: f32) -> Self {
        Self {
            state: model.initial_state(ambient_temp_k),
            model,
            ledger: EnergyLedger::default(),
            ambient_temp_k,
        }
    }

    /// The compiled model.
    pub fn model(&self) -> &Arc<CompiledBlackBox> {
        &self.model
    }

    /// Node temperatures and the fuse.
    pub fn state(&self) -> &BlackBoxState {
        &self.state
    }

    /// Energy books since the last reset.
    pub fn ledger(&self) -> &EnergyLedger {
        &self.ledger
    }

    /// Cools to ambient, closes the fuse and clears the books.
    pub fn reset(&mut self) {
        self.state = self.model.initial_state(self.ambient_temp_k);
        self.ledger = EnergyLedger::default();
    }

    /// Replaces the node temperatures and the fuse (a restored save of the same model); the
    /// books count from here.
    pub fn set_state(&mut self, state: BlackBoxState) {
        self.state = state;
        self.state
            .node_temp_k
            .resize(self.model.nodes.len(), f64::from(self.ambient_temp_k));
        self.ledger = EnergyLedger::default();
    }

    /// Advances by `dt_s` with the ports at `port_voltages_v`.
    pub fn step(&mut self, port_voltages_v: &[f64], dt_s: f32) -> Evaluation {
        let e = self
            .model
            .evaluate(&mut self.state, port_voltages_v, self.ambient_temp_k, dt_s);
        let dt = f64::from(dt_s.max(0.0));
        self.ledger.electrical_in_j += e.electrical_power_w * dt;
        self.ledger.light_out_j += e.light_power_w * dt;
        self.ledger.heat_to_ambient_j += e.heat_to_ambient_j;
        self.ledger.stored_heat_j += e.stored_heat_change_j;
        e
    }

    /// Advances by `dt_s` on the bench supply: port 0 at `V`, port 1 (and any others) at 0 V,
    /// with `V = E / (1 + R_s Y_00)` the divider of the source resistance and the component.
    pub fn step_bench(&mut self, supply: BenchSupply, dt_s: f32) -> BenchReading {
        let y00 = if self.state.blown {
            0.0
        } else {
            self.model.conductance_s(0, 0)
        };
        let r_s = supply.source_resistance_ohm.max(0.0);
        let v = supply.emf_v / (1.0 + r_s * y00);
        let eval = self.step(&[v, 0.0], dt_s);
        BenchReading {
            terminal_voltage_v: v,
            current_a: eval.port_currents_a.first().copied().unwrap_or(0.0),
            eval,
        }
    }

    /// The books close (electrical in = light + heat to ambient + stored heat).
    pub fn invariants(&self) -> Result<(), String> {
        if self.ledger.balanced() {
            Ok(())
        } else {
            Err(format!(
                "energy ledger off by {:e} J ({:?})",
                self.ledger.residual_j(),
                self.ledger
            ))
        }
    }
}
