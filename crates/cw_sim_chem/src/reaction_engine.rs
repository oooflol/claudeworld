//! The general reaction engine: one pass per machine and step runs the firebox, combustion of
//! fuel (the `Combustion` rules), phase change of liquids, `Process` rules and wall losses, then
//! the open vent. No recipe, material or machine is named here; everything is read from the
//! compiled tables.
//!
//! **Whole units.** Process amounts are rounded once, at load, to whole mg of a material and
//! whole µmol of a gas *per batch*. A rule runs in whole milli-batches (`k / 1000` of a batch,
//! amounts rounded to the nearest unit), paced by an integer accumulator of micro-batches so that
//! slow rules (an electrolyser at 0.0025 batch/s) still run at their rate. Every change is booked
//! in the [`Books`], so the ledger closes exactly whatever the rounding.

use crate::ledger::Books;
use crate::machine::{ChemError, ChemTables, MIN_TEMP_K, Machine, R_GAS};
use cw_core::ids::MaterialId;
use cw_data::{GasRegistry, Magnus, MaterialRegistry, ProcessReaction, Reaction, ReactionRegistry};

/// Milli-batches per batch: the finest step a rule runs in.
const MILLI: u64 = 1000;
/// Micro-batches per batch (the unit of the rate accumulator).
const MICRO: f64 = 1.0e6;
/// Floor of the cap of the rate accumulator, in µbatches (a few milli-batches).
const CREDIT_CAP_FLOOR_UBATCH: u64 = 4000;

/// A process rule with whole-unit amounts per batch.
#[derive(Clone, Debug)]
pub struct CompiledProcess {
    /// The rule's name (rules run in sorted name order).
    pub name: String,
    pub(crate) solids_in: Vec<(MaterialId, u64)>,
    pub(crate) gases_in: Vec<(usize, u64)>,
    pub(crate) solids_out: Vec<(MaterialId, u64)>,
    pub(crate) gases_out: Vec<(usize, u64)>,
    pub(crate) min_temp_k: f64,
    pub(crate) max_temp_k: f64,
    pub(crate) min_pressure_pa: Option<f64>,
    pub(crate) max_o2_fraction: Option<f64>,
    pub(crate) power_w: f64,
    pub(crate) rate_per_s: f64,
    pub(crate) work_per_batch_j: f64,
    pub(crate) net_heat_j: f64,
}

/// A combustion rule with indices resolved.
#[derive(Clone, Debug)]
pub struct CompiledCombustion {
    pub(crate) fuel: MaterialId,
    pub(crate) reaction: Reaction,
    /// Gas consumed, in mol per kg of fuel (= µmol per mg).
    pub(crate) gases_in: Vec<(usize, f64)>,
    pub(crate) gases_out: Vec<(usize, f64)>,
    pub(crate) solids_out: Vec<(MaterialId, f64)>,
    pub(crate) oxidiser: usize,
}

/// A liquid that boils to a gas species.
#[derive(Clone, Debug)]
pub struct Liquid {
    pub(crate) material: MaterialId,
    pub(crate) gas: usize,
    pub(crate) latent_j_kg: f64,
    pub(crate) vapour_pressure: Magnus,
}

fn material_id(m: &MaterialRegistry, name: &str) -> Result<MaterialId, ChemError> {
    m.id_of(name)
        .ok_or_else(|| ChemError::UnknownMaterial(name.to_owned()))
}

fn gas_index(g: &GasRegistry, name: &str) -> Result<usize, ChemError> {
    g.id_of(name)
        .map(|id| id.index())
        .ok_or_else(|| ChemError::UnknownGas(name.to_owned()))
}

/// Whole units of an amount: kg to mg or mol to µmol (both 1e6), zero entries dropped.
fn whole<T>(
    list: &[(String, f32)],
    resolve: impl Fn(&str) -> Result<T, ChemError>,
) -> Result<Vec<(T, u64)>, ChemError> {
    let mut out = Vec::new();
    for (name, amount) in list {
        let units = (f64::from(*amount) * 1.0e6).round() as u64;
        if units > 0 {
            out.push((resolve(name)?, units));
        }
    }
    Ok(out)
}

/// Compiles the `Process` rules, in sorted name order.
pub(crate) fn compile_processes(
    reactions: &ReactionRegistry,
    materials: &MaterialRegistry,
    gases: &GasRegistry,
) -> Result<Vec<CompiledProcess>, ChemError> {
    let mut out = Vec::new();
    for p in reactions.processes() {
        out.push(compile_process(p, materials, gases)?);
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

fn compile_process(
    p: &ProcessReaction,
    materials: &MaterialRegistry,
    gases: &GasRegistry,
) -> Result<CompiledProcess, ChemError> {
    let solid = |n: &str| material_id(materials, n);
    let gas = |n: &str| gas_index(gases, n);
    Ok(CompiledProcess {
        name: p.name.clone(),
        solids_in: whole(&p.solid_reactants, solid)?,
        gases_in: whole(&p.gas_reactants, gas)?,
        solids_out: whole(&p.solid_products, solid)?,
        gases_out: whole(&p.gas_products, gas)?,
        min_temp_k: f64::from(p.min_temp_k),
        max_temp_k: p.max_temp_k.map_or(f64::INFINITY, f64::from),
        min_pressure_pa: p.min_pressure_pa.map(f64::from),
        max_o2_fraction: p.max_o2_fraction.map(f64::from),
        power_w: f64::from(p.power_w),
        rate_per_s: f64::from(p.rate_per_s),
        work_per_batch_j: p.work_per_batch_j(),
        net_heat_j: p.net_heat_j(),
    })
}

/// Compiles the combustion rules, in fuel id order.
pub(crate) fn compile_combustions(
    reactions: &ReactionRegistry,
    materials: &MaterialRegistry,
    gases: &GasRegistry,
) -> Result<Vec<CompiledCombustion>, ChemError> {
    let mut out = Vec::new();
    for r in reactions.iter() {
        let mol = |list: &[(String, f32)]| -> Result<Vec<(usize, f64)>, ChemError> {
            list.iter()
                .map(|(n, a)| Ok((gas_index(gases, n)?, f64::from(*a))))
                .collect()
        };
        out.push(CompiledCombustion {
            fuel: material_id(materials, &r.fuel)?,
            gases_in: mol(&r.gas_reactants)?,
            gases_out: mol(&r.gas_products)?,
            solids_out: r
                .solid_products
                .iter()
                .map(|(n, a)| Ok((material_id(materials, n)?, f64::from(*a))))
                .collect::<Result<_, ChemError>>()?,
            oxidiser: gas_index(gases, &r.oxidiser)?,
            reaction: r.clone(),
        });
    }
    out.sort_by_key(|c| c.fuel);
    Ok(out)
}

/// Compiles the liquids that boil to a gas species.
pub(crate) fn compile_liquids(
    materials: &MaterialRegistry,
    gases: &GasRegistry,
) -> Result<Vec<Liquid>, ChemError> {
    let mut out = Vec::new();
    for (id, m) in materials.iter() {
        let t = &m.thermal;
        if let (Some(gas), Some(latent), Some(vp)) = (
            t.boils_to.as_deref(),
            t.latent_heat_vaporization_j_kg,
            t.vapour_pressure,
        ) {
            out.push(Liquid {
                material: id,
                gas: gas_index(gases, gas)?,
                latent_j_kg: f64::from(latent),
                vapour_pressure: vp,
            });
        }
    }
    Ok(out)
}

/// Adds `dq_j` of heat to the chamber (negative: removes), keeping the temperature above the
/// floor.
pub(crate) fn add_heat(t: &ChemTables, m: &mut Machine, dq_j: f64) {
    let c = t.heat_capacity_j_k(m);
    m.temp_k = (m.temp_k + dq_j / c).max(MIN_TEMP_K);
}

/// Advances one machine by `dt_s`: firebox, fuel, phase change, process rules, wall losses, vent.
pub(crate) fn step_machine(t: &ChemTables, m: &mut Machine, books: &mut Books, dt_s: f64) {
    let def = t.def(m);
    let (role, volume_m3) = (def.role, f64::from(def.chamber_volume_m3));
    let (max_power_in_w, efficiency) = (f64::from(def.max_power_in_w), f64::from(def.efficiency));
    let heat_loss_w_k = f64::from(def.heat_loss_w_k);
    m.power_demand_w = 0.0;
    m.vent_mol_s = 0.0;
    m.vent_steam_mol_s = 0.0;
    let has_matter = !m.solids_mg.is_empty() || m.gases_umol.iter().any(|n| *n > 0);

    if ChemTables::has_firebox(role) {
        let w = m.firebox_w.min(max_power_in_w);
        if w > 0.0 {
            let q = w * efficiency * dt_s;
            add_heat(t, m, q);
            books.energy.external_heat_j += q;
        }
        crate::hearth::tend(t, m, books, dt_s);
        if has_matter {
            burn_fuel(t, m, books, dt_s, max_power_in_w, efficiency);
        }
    }
    if has_matter {
        change_phase(t, m, books, volume_m3);
        run_processes(t, m, books, dt_s, volume_m3);
    }
    // Newton cooling towards the ambient temperature (never past it).
    let c = t.heat_capacity_j_k(m);
    let excess = m.temp_k - t.config.ambient_k;
    if excess > 0.0 {
        let q = (heat_loss_w_k * excess * dt_s).min(c * excess);
        m.temp_k -= q / c;
        books.energy.wall_loss_j += q;
    }
    if m.vent_open && has_matter {
        vent(t, m, books, dt_s, volume_m3);
    }
}

/// Mole fraction of species `gas` among the species that exert a pressure.
fn fraction_of(t: &ChemTables, m: &Machine, gas: usize) -> f64 {
    let n = t.pressure_umol(m);
    if n == 0 {
        0.0
    } else {
        m.gases_umol[gas] as f64 / n as f64
    }
}

/// Burns the fuels of the chamber (rules from the data): a firebox burns at most as much fuel as
/// its `max_power_in_w` takes, scaled by the rule's oxidiser and temperature factors.
fn burn_fuel(
    t: &ChemTables,
    m: &mut Machine,
    books: &mut Books,
    dt_s: f64,
    max_power_in_w: f64,
    efficiency: f64,
) {
    for c in &t.combustions {
        let Some(&fuel_mg) = m.solids_mg.get(&c.fuel) else {
            continue;
        };
        let r = &c.reaction;
        if m.temp_k < f64::from(r.ignition_temperature_k) {
            continue;
        }
        let x = fraction_of(t, m, c.oxidiser);
        if x < f64::from(r.min_oxidiser_fraction) {
            continue;
        }
        let factor =
            f64::from(r.burn_rate_at(x as f32, m.temp_k as f32)) / f64::from(r.burn_rate_kg_m2s);
        let heat_j_kg = f64::from(r.heat_of_reaction_j_kg);
        let kg_s = max_power_in_w / heat_j_kg * factor.clamp(0.0, 1.0);
        let mut mg = (kg_s * dt_s * 1.0e6).round() as u64;
        mg = mg.min(fuel_mg);
        // The gas reactants limit the burn: mol per kg is µmol per mg.
        for (g, per_kg) in &c.gases_in {
            if *per_kg > 0.0 {
                mg = mg.min((m.gases_umol[*g] as f64 / per_kg).floor() as u64);
            }
        }
        if mg == 0 {
            continue;
        }
        let amount = |per_kg: f64| (per_kg * mg as f64).round() as u64;
        m.remove_solid(c.fuel, mg);
        books.react_solid(c.fuel, -(mg as i128));
        for (g, per_kg) in &c.gases_in {
            let n = amount(*per_kg).min(m.gases_umol[*g]);
            m.gases_umol[*g] -= n;
            books.react_gas(*g, -(n as i128));
        }
        for (g, per_kg) in &c.gases_out {
            let n = amount(*per_kg);
            m.gases_umol[*g] += n;
            books.react_gas(*g, n as i128);
        }
        for (id, per_kg) in &c.solids_out {
            let n = amount(*per_kg);
            m.add_solid(*id, n);
            books.react_solid(*id, n as i128);
        }
        let q = mg as f64 * 1.0e-6 * heat_j_kg;
        books.energy.fuel_heat_j += q;
        books.energy.fuel_heat_lost_j += q * (1.0 - efficiency);
        add_heat(t, m, q * efficiency);
    }
}

/// Evaporates or condenses liquids towards the saturation vapour pressure of the chamber
/// temperature (a boiler builds real steam pressure: at 453 K the water holds 10 bar).
fn change_phase(t: &ChemTables, m: &mut Machine, books: &mut Books, volume_m3: f64) {
    for liq in &t.liquids {
        let liquid_mg = m.solids_mg.get(&liq.material).copied().unwrap_or(0);
        let vapour_umol = m.gases_umol[liq.gas];
        if liquid_mg == 0 && vapour_umol == 0 {
            continue;
        }
        let rt = R_GAS * m.temp_k;
        let p_sat = liq.vapour_pressure.pressure_pa(m.temp_k);
        let p_part = vapour_umol as f64 * 1.0e-6 * rt / volume_m3;
        let gap_mol = (p_sat - p_part) * volume_m3 / rt * t.config.phase_relaxation;
        let molar_g = t.molar_mass_g_mol[liq.gas];
        if gap_mol > 0.0 {
            // Evaporation: whole mg of liquid to the micromoles they make.
            let want_mg = (gap_mol * molar_g * 1.0e3).round() as u64;
            let mg = want_mg.min(liquid_mg);
            let umol = (mg as f64 * 1.0e3 / molar_g).round() as u64;
            if mg == 0 || umol == 0 {
                continue;
            }
            m.remove_solid(liq.material, mg);
            m.gases_umol[liq.gas] += umol;
            books.react_solid(liq.material, -(mg as i128));
            books.react_gas(liq.gas, umol as i128);
            let q = mg as f64 * 1.0e-6 * liq.latent_j_kg;
            books.energy.latent_heat_j += q;
            add_heat(t, m, -q);
        } else if gap_mol < 0.0 {
            // Condensation of the excess vapour.
            let want_mg = (-gap_mol * molar_g * 1.0e3).floor() as u64;
            let mg = want_mg.min((vapour_umol as f64 * molar_g * 1.0e-3).floor() as u64);
            let umol = ((mg as f64 * 1.0e3 / molar_g).round() as u64).min(vapour_umol);
            if mg == 0 || umol == 0 {
                continue;
            }
            m.gases_umol[liq.gas] -= umol;
            m.add_solid(liq.material, mg);
            books.react_gas(liq.gas, -(umol as i128));
            books.react_solid(liq.material, mg as i128);
            let q = mg as f64 * 1.0e-6 * liq.latent_j_kg;
            books.energy.latent_heat_j -= q;
            add_heat(t, m, q);
        }
    }
}

/// Amount of `per_batch` for `k` milli-batches, rounded to the nearest unit.
fn scaled(per_batch: u64, k: u64) -> u64 {
    ((u128::from(per_batch) * u128::from(k) + u128::from(MILLI / 2)) / u128::from(MILLI)) as u64
}

/// Runs every process rule whose conditions the chamber meets, in sorted name order.
fn run_processes(t: &ChemTables, m: &mut Machine, books: &mut Books, dt_s: f64, volume_m3: f64) {
    for (ci, p) in t.processes.iter().enumerate() {
        if m.temp_k < p.min_temp_k || m.temp_k > p.max_temp_k {
            m.credit_ubatch[ci] = 0;
            continue;
        }
        if let Some(min_p) = p.min_pressure_pa {
            let pressure = t.pressure_umol(m) as f64 * 1.0e-6 * R_GAS * m.temp_k / volume_m3;
            if pressure < min_p {
                m.credit_ubatch[ci] = 0;
                continue;
            }
        }
        if let (Some(max_x), Some(o2)) = (p.max_o2_fraction, t.o2)
            && fraction_of(t, m, o2) > max_x
        {
            m.credit_ubatch[ci] = 0;
            continue;
        }
        // Whole milli-batches the reactants allow.
        let mut k_avail = u64::MAX;
        for (id, a) in &p.solids_in {
            let have = m.solids_mg.get(id).copied().unwrap_or(0);
            k_avail = k_avail.min((u128::from(have) * u128::from(MILLI) / u128::from(*a)) as u64);
        }
        for (g, a) in &p.gases_in {
            let have = m.gases_umol[*g];
            k_avail = k_avail.min((u128::from(have) * u128::from(MILLI) / u128::from(*a)) as u64);
        }
        if k_avail == 0 {
            continue;
        }
        let power_factor = if p.power_w > 0.0 {
            m.power_demand_w += p.power_w;
            (m.power_in_w / p.power_w).min(1.0)
        } else {
            1.0
        };
        // A tended fire works at game time; what runs on power keeps the time of its supply.
        let pace = if m.hearth.lit && p.power_w <= 0.0 {
            t.config.fire_time_factor
        } else {
            1.0
        };
        let inc = (p.rate_per_s * power_factor * pace * dt_s * MICRO).floor() as u64;
        let cap = CREDIT_CAP_FLOOR_UBATCH.max(2 * inc);
        let credit = (m.credit_ubatch[ci] + inc).min(cap);
        let k = (credit / MILLI).min(k_avail);
        m.credit_ubatch[ci] = credit - k * MILLI;
        if k == 0 {
            continue;
        }
        for (id, a) in &p.solids_in {
            let n = scaled(*a, k);
            m.remove_solid(*id, n);
            books.react_solid(*id, -(n as i128));
        }
        for (g, a) in &p.gases_in {
            let n = scaled(*a, k).min(m.gases_umol[*g]);
            m.gases_umol[*g] -= n;
            books.react_gas(*g, -(n as i128));
        }
        for (id, a) in &p.solids_out {
            let n = scaled(*a, k);
            m.add_solid(*id, n);
            books.react_solid(*id, n as i128);
        }
        for (g, a) in &p.gases_out {
            let n = scaled(*a, k);
            m.gases_umol[*g] += n;
            books.react_gas(*g, n as i128);
        }
        let batches = k as f64 / MILLI as f64;
        let heat = p.net_heat_j * batches;
        books.energy.reaction_heat_j += heat;
        books.energy.work_done_j += p.work_per_batch_j * batches;
        add_heat(t, m, -heat);
    }
    m.power_demand_w = m.power_demand_w.min(f64::from(t.def(m).max_power_in_w));
}

/// Releases the gas above ambient pressure of an open vent, and the share of the aerosols (smoke)
/// that leaves with the draught. Proportional by species; whole micromoles.
fn vent(t: &ChemTables, m: &mut Machine, books: &mut Books, dt_s: f64, volume_m3: f64) {
    let pressure = t.pressure_umol(m) as f64 * 1.0e-6 * R_GAS * m.temp_k / volume_m3;
    let excess_share = if pressure > t.config.ambient_pressure_pa {
        1.0 - t.config.ambient_pressure_pa / pressure
    } else {
        0.0
    };
    let aerosol_share = 1.0 - (-t.config.aerosol_vent_rate_per_s * dt_s).exp();
    let mut amounts = [0u64; cw_data::MAX_GAS_SPECIES];
    let mut any = false;
    for (s, n) in m.gases_umol.iter().enumerate().take(amounts.len()) {
        let a = if t.is_aerosol[s] {
            let drift = (*n as f64 * aerosol_share).ceil() as u64;
            drift.max((*n as f64 * excess_share).floor() as u64)
        } else {
            (*n as f64 * excess_share).floor() as u64
        };
        amounts[s] = a.min(*n);
        any |= amounts[s] > 0;
    }
    if any {
        let mol_s = |umol: u64| umol as f64 * 1.0e-6 / dt_s;
        m.vent_mol_s = mol_s(amounts.iter().sum());
        m.vent_steam_mol_s = mol_s(t.liquids.iter().map(|l| amounts[l.gas]).sum());
        t.release_gas(m, &amounts[..m.gases_umol.len().min(amounts.len())], books);
    }
}
