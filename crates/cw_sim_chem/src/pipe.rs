//! Pipes and pressurised tanks: an ideal-gas network and the rupture of vessels.
//!
//! Every chamber (tank, pipe segment, machine) holds integer µmol per species and a
//! temperature. A link between two chambers has a conductance `c` in mol/(s Pa); each step the
//! links are visited in sorted order and move `min(c ΔP dt, limit × the amount that would
//! equalise the two)` from the higher to the lower pressure, in proportion to the composition of
//! the source and in whole micromoles: the source loses exactly what the sink gains, to the last
//! µmol, per species (aerosols ride along in proportion). The gas carries its enthalpy: the
//! source cools as a discharging vessel does, the sink mixes at constant energy.
//!
//! A turbine on a link takes `efficiency × ΔP × Q` of shaft work out of its own chamber (`Q` the
//! volume moved, at the source), up to its rated shaft power.

use crate::ledger::Books;
use crate::machine::{ChemTables, Machine, MachineId, R_GAS, RuptureCause, RuptureEvent};
use cw_data::MachineRole;

/// An undirected link between two chambers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipeLink {
    /// The lower-id machine.
    pub a: MachineId,
    /// The higher-id machine.
    pub b: MachineId,
    /// Flow per pressure difference, in mol/(s Pa).
    pub conductance_mol_s_pa: f64,
    pub(crate) ia: usize,
    pub(crate) ib: usize,
}

/// Two distinct elements of a slice, `lo < hi`.
fn two_mut(machines: &mut [Machine], lo: usize, hi: usize) -> (&mut Machine, &mut Machine) {
    let (left, right) = machines.split_at_mut(hi);
    (&mut left[lo], &mut right[0])
}

/// Moves gas along every link, in sorted order; turbines take their shaft work.
pub(crate) fn step_pipes(t: &ChemTables, machines: &mut [Machine], pipes: &[PipeLink], dt_s: f64) {
    for m in machines.iter_mut() {
        m.shaft_j = 0.0;
        m.power_out_w = 0.0;
    }
    for link in pipes {
        let (ma, mb) = two_mut(machines, link.ia, link.ib);
        if ma.ruptured || mb.ruptured {
            continue;
        }
        let (pa, pb) = (t.pressure_pa(ma), t.pressure_pa(mb));
        let dp = pa - pb;
        if dp.abs() < 1.0e-6 {
            continue;
        }
        let (src, dst, p_src) = if dp > 0.0 { (ma, mb, pa) } else { (mb, ma, pb) };
        flow(
            t,
            src,
            dst,
            p_src,
            dp.abs(),
            link.conductance_mol_s_pa,
            dt_s,
        );
    }
}

/// One link: moves gas from `src` to `dst`.
fn flow(
    t: &ChemTables,
    src: &mut Machine,
    dst: &mut Machine,
    p_src: f64,
    dp: f64,
    conductance: f64,
    dt_s: f64,
) {
    let (v_src, v_dst) = (
        f64::from(t.def(src).chamber_volume_m3),
        f64::from(t.def(dst).chamber_volume_m3),
    );
    // Moles that equalise the two at their own temperatures, and what the pipe lets through.
    let equalise_mol = dp / (R_GAS * src.temp_k / v_src + R_GAS * dst.temp_k / v_dst);
    let mol = (conductance * dp * dt_s).min(t.config.pipe_equalisation_limit * equalise_mol);
    let n_press = t.pressure_umol(src);
    let n_move = ((mol * 1.0e6).floor() as u64).min(n_press);
    if n_move == 0 {
        return;
    }
    // Whole micromoles in proportion to the composition, the rest by the largest species first
    // index order (deterministic).
    let mut moved = [0u64; cw_data::MAX_GAS_SPECIES];
    let species = src.gases_umol.len().min(moved.len());
    let mut sum_pressure_species = 0u64;
    for (s, slot) in moved.iter_mut().enumerate().take(species) {
        let n = src.gases_umol[s];
        *slot = (u128::from(n) * u128::from(n_move) / u128::from(n_press)) as u64;
        if !t.is_aerosol[s] {
            sum_pressure_species += *slot;
        }
    }
    let mut rest = n_move - sum_pressure_species;
    while rest > 0 {
        let before = rest;
        for (s, slot) in moved.iter_mut().enumerate().take(species) {
            if rest > 0 && !t.is_aerosol[s] && src.gases_umol[s] > *slot {
                *slot += 1;
                rest -= 1;
            }
        }
        if rest == before {
            break;
        }
    }
    // Energy: the source loses the enthalpy of what leaves, the sink gains it.
    let c_src = t.heat_capacity_j_k(src);
    let c_dst = t.heat_capacity_j_k(dst);
    let (mut mcp, mut mcv, mut moved_mol) = (0.0, 0.0, 0.0);
    for (s, amount) in moved.iter().enumerate().take(species) {
        let n = *amount as f64 * 1.0e-6;
        mcp += n * t.cp_j_molk[s];
        mcv += n * t.cv_j_molk[s];
        if !t.is_aerosol[s] {
            moved_mol += n;
        }
    }
    let t_src = src.temp_k;
    if c_src - mcv > 0.0 {
        src.temp_k = (t_src * ((c_src - mcp) / (c_src - mcv)).clamp(0.5, 1.0)).max(1.0);
    }
    dst.temp_k = (c_dst * dst.temp_k + mcp * t_src) / (c_dst + mcv);
    for (s, amount) in moved.iter().enumerate().take(species) {
        src.gases_umol[s] -= *amount;
        dst.gases_umol[s] += *amount;
    }
    // Shaft work of a turbine at either end: efficiency x dP x volume moved (at the source).
    let q_vol_m3 = moved_mol * R_GAS * t_src / p_src;
    for turbine in [src, dst] {
        let def = t.def(turbine);
        if def.role != MachineRole::Turbine {
            continue;
        }
        let rated_j = f64::from(def.max_power_out_w) * dt_s;
        let c = t.heat_capacity_j_k(turbine);
        let available_j = c * (turbine.temp_k - t.config.ambient_k).max(0.0);
        let work = (f64::from(def.efficiency) * dp * q_vol_m3)
            .min(rated_j - turbine.shaft_j)
            .min(available_j)
            .max(0.0);
        turbine.temp_k -= work / c;
        turbine.shaft_j += work;
    }
}

/// Fails every vessel above its pressure or temperature rating: all its gas is released (booked
/// as vented, soot posted), it is marked `ruptured` and an event is returned.
pub(crate) fn check_ruptures(
    t: &ChemTables,
    machines: &mut [Machine],
    books: &mut Books,
    tick: u64,
) -> Vec<RuptureEvent> {
    let mut events = Vec::new();
    for m in machines.iter_mut() {
        if m.ruptured {
            continue;
        }
        let def = t.def(m);
        let pressure_pa = t.pressure_pa(m);
        let cause = if pressure_pa > f64::from(def.max_pressure_pa) {
            RuptureCause::Overpressure
        } else if m.temp_k > f64::from(def.max_temp_k) {
            RuptureCause::Overtemperature
        } else {
            continue;
        };
        let (def_name, temp_k) = (def.name.clone(), m.temp_k);
        let amounts = m.gases_umol.clone();
        let released_umol: u64 = amounts.iter().sum();
        t.release_gas(m, &amounts, books);
        m.ruptured = true;
        m.hearth.lit = false;
        m.hearth.burn_w = 0.0;
        m.vent_mol_s = 0.0;
        m.vent_steam_mol_s = 0.0;
        m.power_in_w = 0.0;
        m.power_out_w = 0.0;
        events.push(RuptureEvent {
            machine: m.id,
            def_name,
            tick,
            pos_voxel: m.pos_voxel,
            cause,
            pressure_pa,
            temp_k,
            released_umol,
        });
    }
    events
}
