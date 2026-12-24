//! Running a compiled black box: port currents, the energy split into heat and light, the
//! lumped thermal network and the fuse (ADR 0010).
//!
//! Each node `n` obeys `C_n dT_n/dt = J_n - L_n - sum_m G_nm (T_n - T_m) - A_n q_n(T_n)`, with
//! `J_n = V^T Q_n V` its Joule power, `L_n` the visible light it emits and
//! `q_n(T) = h (T - T_amb) + eps_n sigma (T^4 - T_amb^4)` the convection and radiation of its
//! open faces. One step is backward Euler with `q` linearised at the start of each sub-step,
//! so it is stable at any `dt` and the books close: electrical energy in = light out + heat to
//! the surroundings + change of stored heat.

use crate::micro_compile::CompiledBlackBox;
use crate::micro_solve::solve_dense;
use cw_data::MAX_LUMINOUS_EFFICACY_LM_PER_W;

/// Stefan-Boltzmann constant in W/(m^2 K^4) (CODATA 2018).
pub const STEFAN_BOLTZMANN_W_M2K4: f64 = 5.670_374_419e-8;
/// Natural convection coefficient of small bodies in still air, W/(m^2 K) (free convection in
/// gases 2-25, Incropera, Fundamentals of Heat and Mass Transfer, table 1.1; millimetre parts
/// sit at the upper end).
pub const NATURAL_CONVECTION_W_M2K: f64 = 20.0;
/// The Draper point: every solid starts to glow visibly at about 798 K (Draper 1847).
pub const DRAPER_POINT_K: f64 = 798.0;
/// Temperature from which an incandescent filament gives its rated luminous efficacy (carbon
/// lamps ran at 1800-2100 K). Between the Draper point and this the light ramps up linearly.
pub const FULL_GLOW_K: f64 = 1800.0;
/// Ambient temperature of the fuse rating, K (20 C).
pub const REFERENCE_AMBIENT_K: f64 = 293.15;
/// Most sub-steps of one evaluation.
const MAX_SUBSTEPS: usize = 64;
/// Highest current the fuse search tries, A.
const MAX_FUSE_SEARCH_A: f64 = 1.0e7;

/// Share of the rated luminous efficacy a filament gives at `temp_k`.
pub fn glow_factor(temp_k: f64) -> f64 {
    ((temp_k - DRAPER_POINT_K) / (FULL_GLOW_K - DRAPER_POINT_K)).clamp(0.0, 1.0)
}

fn glow_slope(temp_k: f64) -> f64 {
    if (DRAPER_POINT_K..FULL_GLOW_K).contains(&temp_k) {
        1.0 / (FULL_GLOW_K - DRAPER_POINT_K)
    } else {
        0.0
    }
}

/// The changing state of one component: node temperatures and whether it has blown.
#[derive(Clone, Debug, PartialEq)]
pub struct BlackBoxState {
    /// Temperature of every thermal node, K.
    pub node_temp_k: Vec<f64>,
    /// A conductor reached its melt temperature: the component is open-circuit until reset.
    pub blown: bool,
    /// The node that melted first.
    pub failed_node: Option<usize>,
}

/// What one evaluation did (powers are averages over the step).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Evaluation {
    /// Current into each port, A (`I = Y V`; zero once blown).
    pub port_currents_a: Vec<f64>,
    /// Electrical power taken, W.
    pub electrical_power_w: f64,
    /// Of it, Joule heat left in the component, W.
    pub heat_power_w: f64,
    /// Of it, visible light radiated away, W.
    pub light_power_w: f64,
    /// Luminous flux, lm.
    pub luminous_flux_lm: f64,
    /// Temperature of the hot spot at the end of the step, K.
    pub hot_spot_temp_k: f64,
    /// Hottest node at the end of the step, K.
    pub max_temp_k: f64,
    /// The component is blown at the end of the step.
    pub blown: bool,
    /// It blew during this step.
    pub just_blew: bool,
    /// Heat given to the surroundings (convection and radiation), J.
    pub heat_to_ambient_j: f64,
    /// Change of the heat stored in the nodes, J.
    pub stored_heat_change_j: f64,
}

fn surface_loss_w_m2(temp_k: f64, ambient_k: f64, emissivity: f64) -> (f64, f64) {
    let rad = emissivity * STEFAN_BOLTZMANN_W_M2K4;
    let q = NATURAL_CONVECTION_W_M2K * (temp_k - ambient_k)
        + rad * (temp_k.powi(4) - ambient_k.powi(4));
    let dq = NATURAL_CONVECTION_W_M2K + 4.0 * rad * temp_k.powi(3);
    (q, dq)
}

fn quad(m: &[f64], v: &[f64]) -> f64 {
    let p = v.len();
    let mut s = 0.0;
    for i in 0..p {
        for j in 0..p {
            s += v[i] * m[i * p + j] * v[j];
        }
    }
    s
}

impl CompiledBlackBox {
    /// A fresh state: every node at `ambient_temp_k`, not blown.
    pub fn initial_state(&self, ambient_temp_k: f32) -> BlackBoxState {
        BlackBoxState {
            node_temp_k: vec![f64::from(ambient_temp_k); self.nodes.len()],
            blown: false,
            failed_node: None,
        }
    }

    /// Advances `state` by `dt_s` with the ports held at `port_voltages_v` (missing entries are
    /// 0 V): currents `I = Y V`, power `P = V . I` split into heat and light (`heat + light =
    /// P`), node temperatures, and the fuse: once a conductor on the network reaches its melt
    /// temperature the component is open for the rest of the step and after.
    pub fn evaluate(
        &self,
        state: &mut BlackBoxState,
        port_voltages_v: &[f64],
        ambient_temp_k: f32,
        dt_s: f32,
    ) -> Evaluation {
        let p = self.port_count();
        let n = self.nodes.len();
        let ambient = f64::from(ambient_temp_k);
        let dt = f64::from(dt_s).max(0.0);
        state.node_temp_k.resize(n, ambient);
        let v: Vec<f64> = (0..p)
            .map(|i| port_voltages_v.get(i).copied().unwrap_or(0.0))
            .collect();
        let was_blown = state.blown;
        let joule: Vec<f64> = self
            .nodes
            .iter()
            .map(|m| quad(&m.joule_matrix_s, &v))
            .collect();
        let lumens_full: Vec<f64> = self
            .nodes
            .iter()
            .map(|m| quad(&m.luminous_matrix_lm_per_v2, &v))
            .collect();
        let mut out = Evaluation {
            port_currents_a: vec![0.0; p],
            ..Evaluation::default()
        };
        if dt > 0.0 && n > 0 {
            let substeps = self.substeps(&state.node_temp_k, ambient, dt);
            let h = dt / substeps as f64;
            let mut a = vec![0.0; n * n];
            let mut b = vec![0.0; n];
            let mut energized_s = 0.0;
            for _ in 0..substeps {
                let on = !state.blown;
                if on {
                    energized_s += h;
                }
                a.fill(0.0);
                for (k, node) in self.nodes.iter().enumerate() {
                    let t = state.node_temp_k[k];
                    let (q, dq) = surface_loss_w_m2(t, ambient, node.emissivity);
                    let lm = if on {
                        glow_factor(t) * lumens_full[k]
                    } else {
                        0.0
                    };
                    let light = lm / f64::from(MAX_LUMINOUS_EFFICACY_LM_PER_W);
                    let j = if on { joule[k] } else { 0.0 };
                    out.electrical_power_w += j * h;
                    out.light_power_w += light * h;
                    out.luminous_flux_lm += lm * h;
                    let c = node.capacity_j_per_k / h;
                    let area = node.surface_area_m2;
                    let mut diag = c + area * dq;
                    for m in 0..n {
                        let g = self.node_coupling_w_per_k[k * n + m];
                        if m != k && g != 0.0 {
                            diag += g;
                            a[k * n + m] = -g;
                        }
                    }
                    a[k * n + k] = diag;
                    b[k] = c * t + (j - light) - area * (q - dq * t);
                }
                let before = state.node_temp_k.clone();
                solve_dense(&mut a, &mut b);
                for (k, node) in self.nodes.iter().enumerate() {
                    let (t0, t1) = (before[k], b[k]);
                    let (q, dq) = surface_loss_w_m2(t0, ambient, node.emissivity);
                    out.heat_to_ambient_j += node.surface_area_m2 * (q + dq * (t1 - t0)) * h;
                    out.stored_heat_change_j += node.capacity_j_per_k * (t1 - t0);
                    state.node_temp_k[k] = t1;
                }
                if !state.blown
                    && let Some(k) = self.melted_node(&state.node_temp_k)
                {
                    state.blown = true;
                    state.failed_node = Some(k);
                }
            }
            // Report the energized share of the step as currents.
            let share = energized_s / dt;
            for (i, cur) in out.port_currents_a.iter_mut().enumerate() {
                *cur = share * (0..p).map(|j| self.conductance_s(i, j) * v[j]).sum::<f64>();
            }
            out.electrical_power_w /= dt;
            out.light_power_w /= dt;
            out.luminous_flux_lm /= dt;
            out.heat_power_w = out.electrical_power_w - out.light_power_w;
        }
        out.blown = state.blown;
        out.just_blew = state.blown && !was_blown;
        out.max_temp_k = state.node_temp_k.iter().copied().fold(ambient, f64::max);
        out.hot_spot_temp_k = self
            .hot_spot_node
            .and_then(|k| state.node_temp_k.get(k).copied())
            .unwrap_or(ambient);
        out
    }

    /// The first node (by id) whose conductor is at or above its melt temperature.
    pub(crate) fn melted_node(&self, temps_k: &[f64]) -> Option<usize> {
        self.nodes
            .iter()
            .zip(temps_k)
            .position(|(node, t)| node.melt_temp_k.is_some_and(|m| *t >= m))
    }

    fn melted(&self, temps_k: &[f64]) -> bool {
        self.melted_node(temps_k).is_some()
    }

    /// Sub-steps so each is no longer than the fastest node's time constant.
    fn substeps(&self, temps_k: &[f64], ambient: f64, dt: f64) -> usize {
        let n = self.nodes.len();
        let mut tau_min = f64::INFINITY;
        for (k, node) in self.nodes.iter().enumerate() {
            let (_, dq) = surface_loss_w_m2(temps_k[k], ambient, node.emissivity);
            let g: f64 = (0..n).map(|m| self.node_coupling_w_per_k[k * n + m]).sum();
            let loss = g + node.surface_area_m2 * dq;
            if loss > 0.0 {
                tau_min = tau_min.min(node.capacity_j_per_k / loss);
            }
        }
        ((dt / tau_min).ceil() as usize).clamp(1, MAX_SUBSTEPS)
    }

    /// Steady node temperatures with port 0 at `sqrt(v0_sq)` volts and the others at 0 V
    /// (Newton's method from far above: the balance is concave, so it descends monotonically).
    pub(crate) fn steady_state_k(&self, v0_sq: f64, ambient: f64) -> Vec<f64> {
        let n = self.nodes.len();
        let p = self.port_count();
        let mut t = vec![1.0e5_f64.max(ambient); n];
        if p == 0 {
            return vec![ambient; n];
        }
        let joule: Vec<f64> = self
            .nodes
            .iter()
            .map(|m| v0_sq * m.joule_matrix_s[0])
            .collect();
        let light_full: Vec<f64> = self
            .nodes
            .iter()
            .map(|m| {
                v0_sq * m.luminous_matrix_lm_per_v2[0] / f64::from(MAX_LUMINOUS_EFFICACY_LM_PER_W)
            })
            .collect();
        let mut jac = vec![0.0; n * n];
        let mut f = vec![0.0; n];
        for _ in 0..200 {
            jac.fill(0.0);
            for (k, node) in self.nodes.iter().enumerate() {
                let (q, dq) = surface_loss_w_m2(t[k], ambient, node.emissivity);
                let mut fk =
                    joule[k] - glow_factor(t[k]) * light_full[k] - node.surface_area_m2 * q;
                let mut diag = glow_slope(t[k]) * light_full[k] + node.surface_area_m2 * dq;
                for m in (0..n).filter(|&m| m != k) {
                    let g = self.node_coupling_w_per_k[k * n + m];
                    fk -= g * (t[k] - t[m]);
                    diag += g;
                    jac[k * n + m] = -g;
                }
                jac[k * n + k] = diag;
                f[k] = fk;
            }
            // Newton step: (-J) dT = F.
            solve_dense(&mut jac, &mut f);
            let mut largest = 0.0_f64;
            for k in 0..n {
                let next = (t[k] + f[k]).max(ambient);
                largest = largest.max((next - t[k]).abs());
                t[k] = next;
            }
            if largest < 1.0e-6 {
                break;
            }
        }
        t
    }

    /// The steady current from port 0 at which the component fails, the hot spot's Joule power
    /// then and the node that fails (bisection on the current).
    pub(crate) fn fuse_limit(&self) -> Option<(f64, f64, usize)> {
        let y00 = self.conductance_s(0, 0);
        if self.port_count() < 2 || y00 <= 0.0 {
            return None;
        }
        let blows = |current_a: f64| {
            let v0 = current_a / y00;
            self.melted(&self.steady_state_k(v0 * v0, REFERENCE_AMBIENT_K))
        };
        let mut hi = 1.0;
        while !blows(hi) {
            hi *= 2.0;
            if hi > MAX_FUSE_SEARCH_A {
                return None;
            }
        }
        let mut lo = 0.0;
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            if blows(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let v0 = hi / y00;
        let hot_w = self
            .hot_spot_node
            .map_or(0.0, |k| v0 * v0 * self.nodes[k].joule_matrix_s[0]);
        let failed = self
            .melted_node(&self.steady_state_k(v0 * v0, REFERENCE_AMBIENT_K))
            .unwrap_or(0);
        Some((hi, hot_w, failed))
    }

    /// Light share of the electrical power at full glow under the reference excitation.
    pub(crate) fn reference_luminous_fraction(&self) -> f64 {
        let y00 = self.conductance_s(0, 0);
        if self.port_count() == 0 || y00 <= 0.0 {
            return 0.0;
        }
        let lm: f64 = self
            .nodes
            .iter()
            .map(|m| m.luminous_matrix_lm_per_v2[0])
            .sum();
        lm / f64::from(MAX_LUMINOUS_EFFICACY_LM_PER_W) / y00
    }
}
