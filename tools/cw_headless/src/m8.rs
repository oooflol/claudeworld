//! The M8 acceptance demos (`--m8-smelting`, `--m8-steam-power`, `--m8-pollution`): the industry
//! of `cw_sim_chem` run headless on a small scene, with CSV time series, a summary and the exact
//! inventory books checked every 10 ticks.
//!
//! Machines are fed by hand (the commands of `IndustryHandle`) the way the player does it in the
//! Industry Lab; the chemistry is whatever the data allows. Nothing here names a recipe: scenes
//! pick machine and material names, the engine runs the rules.

use anyhow::{Context, Result, bail};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::ids::MaterialId;
use cw_data::{GasRegistry, MachineRegistry, MaterialRegistry, PlantRegistry, ReactionRegistry};
use cw_sim::{PollutionPort, Sim};
use cw_sim_chem::{Industry, IndustryConfig, IndustryHandle, IndustrySnapshot, MachineId};
use cw_sim_plants::{Plants, PlantsConfig, PlantsHandle, SoilColumn};
use cw_voxel::{VoxelBounds, VoxelWorld};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Ticks between two ledger checks and CSV rows.
const CHECK_TICKS: u64 = 10;
/// Simulated seconds per tick.
const TICK_S: f64 = cw_core::time::TICK_DT_S;

/// Which demo to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Demo {
    /// Oak to charcoal in a kiln, hematite and charcoal to iron in a bloomery.
    Smelting,
    /// Boiler, steam pipe, turbine, electrolyzer, and an overpressure rupture.
    SteamPower,
    /// A smoking furnace beside a meadow against a clean control.
    Pollution,
}

/// Options of a demo run.
#[derive(Clone, Debug)]
pub struct Options {
    /// The demo.
    pub demo: Demo,
    /// Output directory (default `target/demo/m8/<demo>`).
    pub out: Option<PathBuf>,
    /// Short variant for smoke tests.
    pub quick: bool,
}

/// Runs the demo.
pub fn run(o: &Options, mats: &Arc<MaterialRegistry>) -> Result<()> {
    let dir = o.out.clone().unwrap_or_else(|| {
        PathBuf::from(match o.demo {
            Demo::Smelting => "target/demo/m8/smelting",
            Demo::SteamPower => "target/demo/m8/steam",
            Demo::Pollution => "target/demo/m8/pollution",
        })
    });
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    match o.demo {
        Demo::Smelting => smelting(o, mats, &dir),
        Demo::SteamPower => steam(o, mats, &dir),
        Demo::Pollution => pollution(o, mats, &dir),
    }
}

fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(64, 64, 64),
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

/// The industry on a scheduler, with the books it is checked against.
struct Rig {
    sim: Sim,
    world: VoxelWorld,
    mats: Arc<MaterialRegistry>,
    gases: Arc<GasRegistry>,
    h: IndustryHandle,
    port: PollutionPort,
    checks: u64,
    violations: u64,
}

impl Rig {
    fn new(mats: &Arc<MaterialRegistry>) -> Result<Self> {
        let gases = Arc::new(GasRegistry::load_bundled().context("gases")?);
        let machines = MachineRegistry::load_bundled().context("machines")?;
        let reactions = ReactionRegistry::load_bundled(mats, &gases).context("reactions")?;
        let (mut industry, h) = Industry::new(
            Arc::clone(mats),
            Arc::clone(&gases),
            Arc::new(machines),
            &reactions,
            IndustryConfig::default(),
        )
        .context("industry")?;
        let port = PollutionPort::new();
        industry.set_pollution(port.clone());
        let mut sim = Sim::new(8);
        sim.add_subsystem(Box::new(industry), 1);
        Ok(Self {
            sim,
            world: world(),
            mats: Arc::clone(mats),
            gases,
            h,
            port,
            checks: 0,
            violations: 0,
        })
    }

    fn tick(&mut self) {
        self.sim.tick(&mut self.world, &self.mats);
    }

    fn snap(&self) -> Arc<IndustrySnapshot> {
        self.h.snapshot()
    }

    fn mat(&self, name: &str) -> Result<MaterialId> {
        self.h
            .material_id(name)
            .with_context(|| format!("material `{name}`"))
    }

    fn gas(&self, name: &str) -> Result<usize> {
        self.h
            .gas_index(name)
            .with_context(|| format!("gas `{name}`"))
    }

    fn place(&self, def: &str, x: i32) -> Result<MachineId> {
        self.h
            .place_machine(def, VoxelPos::new(x, 0, 1))
            .with_context(|| format!("machine `{def}`"))
    }

    fn solid_mg(&self, id: MachineId, mat: MaterialId) -> u64 {
        self.snap()
            .machine(id)
            .and_then(|m| m.solids_mg.iter().find(|(x, _)| *x == mat))
            .map_or(0, |(_, mg)| *mg)
    }

    fn total_gas(&self, g: usize) -> u64 {
        self.snap().machines.iter().map(|m| m.gases_umol[g]).sum()
    }

    /// Runs the invariants of every subsystem and the industry's own books; counts violations.
    fn check(&mut self, label: &str) {
        self.checks += 1;
        let reports = self.sim.check_invariants(&self.world);
        let s = self.snap();
        let ok = reports.iter().all(|(_, r)| r.is_ok()) && s.ledger_ok;
        if !ok {
            self.violations += 1;
            if self.violations <= 5 {
                eprintln!(
                    "[{label}] ledger violation at tick {}: {:?} {:?}",
                    s.tick,
                    s.violations,
                    reports
                        .iter()
                        .filter(|(_, r)| !r.is_ok())
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    /// Ticks `n` times, checking the books every `CHECK_TICKS`; `row` is called after each check.
    fn run(&mut self, label: &str, n: u64, mut row: impl FnMut(&Self)) {
        for t in 1..=n {
            self.tick();
            if t % CHECK_TICKS == 0 {
                self.check(label);
                row(self);
            }
        }
    }

    /// Mass of what was loaded against the mass now in the machines, the atmosphere and the
    /// extracted pile, in mg: (before, after). The data balance within 2 %, so they differ a
    /// little by design.
    fn mass_mg(&self) -> (f64, f64) {
        let s = self.snap();
        let gas_mg = |umol: &dyn Fn(usize) -> f64| -> f64 {
            (0..self.gases.len())
                .map(|i| {
                    let molar = self
                        .gases
                        .get(cw_data::GasId(i as u8))
                        .map_or(0.0, |g| f64::from(g.molar_mass_g_mol));
                    umol(i) * molar * 1.0e-3
                })
                .sum()
        };
        let solids = |m: &std::collections::BTreeMap<MaterialId, u128>| -> f64 {
            m.values().map(|v| *v as f64).sum()
        };
        let before =
            solids(&s.ledger.loaded_solid_mg) + gas_mg(&|i| s.ledger.loaded_gas_umol[i] as f64);
        let after = s
            .machines
            .iter()
            .map(|m| m.solid_total_mg as f64)
            .sum::<f64>()
            + gas_mg(&|i| self.total_gas(i) as f64 + s.ledger.vented_umol[i] as f64)
            + solids(&s.ledger.extracted_solid_mg);
        (before, after)
    }
}

fn verdict(ok: bool) -> &'static str {
    if ok { "MET" } else { "NOT MET" }
}

fn finish(dir: &Path, csv: &str, summary: &str, violations: u64) -> Result<()> {
    std::fs::write(dir.join("series.csv"), csv)?;
    std::fs::write(dir.join("summary.txt"), summary)?;
    print!("{summary}");
    println!("outputs: {}", dir.display());
    if violations > 0 {
        bail!("{violations} ledger violations");
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Demo 1: charcoal and iron
// ---------------------------------------------------------------------------------------------

fn smelting(o: &Options, mats: &Arc<MaterialRegistry>, dir: &Path) -> Result<()> {
    let mut r = Rig::new(mats)?;
    let (oak, charcoal, hematite, iron, slag) = (
        r.mat("oak_wood")?,
        r.mat("charcoal")?,
        r.mat("hematite")?,
        r.mat("iron_ingot")?,
        r.mat("slag")?,
    );
    let kiln = r.place("kiln", 0)?;
    let furnace = r.place("bloomery_furnace", 8)?;
    let (kiln_ticks, furnace_ticks) = if o.quick { (200, 300) } else { (400, 600) };
    let oak_mg: u64 = 36_700;
    let started = Instant::now();
    let gas_names: Vec<String> = r.gases.iter().map(|(_, g)| g.name.clone()).collect();
    let mut csv = String::from(
        "tick,phase,kiln_temp_k,kiln_oak_mg,kiln_charcoal_mg,furnace_temp_k,furnace_hematite_mg,furnace_charcoal_mg,furnace_iron_mg,furnace_slag_mg",
    );
    for g in &gas_names {
        let _ = write!(csv, ",vented_{g}_umol");
    }
    csv.push_str(",checks,violations\n");

    // Phase 1: pyrolysis, the vent shut? No: the kiln vents its gas (it holds no air; the data's
    // O2 limit keeps the wood from burning), and the heat is given from outside.
    r.h.load_solid(kiln, oak, oak_mg);
    r.h.set_vent(kiln, true);
    r.h.add_heat_j(kiln, 1.5e7);
    let peak_furnace_k = std::cell::Cell::new(0.0f64);
    let sample = |r: &Rig, phase: &str, csv: &mut String| {
        let s = r.snap();
        peak_furnace_k.set(
            peak_furnace_k
                .get()
                .max(s.machine(furnace).map_or(0.0, |m| m.temp_k)),
        );
        let (k, f) = (s.machine(kiln), s.machine(furnace));
        let _ = write!(
            csv,
            "{},{phase},{:.2},{},{},{:.2},{},{},{},{}",
            s.tick,
            k.map_or(0.0, |m| m.temp_k),
            r.solid_mg(kiln, oak),
            r.solid_mg(kiln, charcoal),
            f.map_or(0.0, |m| m.temp_k),
            r.solid_mg(furnace, hematite),
            r.solid_mg(furnace, charcoal),
            r.solid_mg(furnace, iron),
            r.solid_mg(furnace, slag),
        );
        for v in &s.ledger.vented_umol {
            let _ = write!(csv, ",{v}");
        }
        let _ = writeln!(csv, ",{},{}", r.checks, r.violations);
    };
    r.tick(); // commands apply at the start of a tick
    r.run("kiln", kiln_ticks, |r| sample(r, "kiln", &mut csv));
    let made_mg = r.solid_mg(kiln, charcoal);
    let oak_left_mg = r.solid_mg(kiln, oak);

    // Phase 2: the charcoal goes to the bloomery with hematite in the mass ratio of the data's
    // smelting charge (50 g of ore per 11 g of charcoal).
    r.h.extract_solid(kiln, charcoal, made_mg);
    let ore_mg = made_mg * 50 / 11;
    r.h.load_solid(furnace, hematite, ore_mg);
    r.h.load_solid(furnace, charcoal, made_mg);
    r.h.set_vent(furnace, true);
    r.h.add_heat_j(furnace, 1.5e8);
    r.run("bloomery", furnace_ticks, |r| {
        sample(r, "bloomery", &mut csv)
    });

    let s = r.snap();
    let iron_mg = r.solid_mg(furnace, iron);
    let slag_mg = r.solid_mg(furnace, slag);
    let (m0, m1) = r.mass_mg();
    let mass_err = (m1 - m0) / m0;
    let peak = |name: &str| -> Result<u64> {
        let g = r.gas(name)?;
        Ok(s.ledger.vented_umol[g] as u64 + r.total_gas(g))
    };
    let met = made_mg > 0
        && iron_mg > 0
        && slag_mg > 0
        && r.violations == 0
        && mass_err.abs() < 0.02
        && r.solid_mg(furnace, hematite) * 100 <= ore_mg;
    let mut sum = String::new();
    let _ = writeln!(
        sum,
        "M8 smelting: oak -> charcoal (kiln) -> iron (bloomery)"
    );
    let _ = writeln!(
        sum,
        "kiln: {oak_mg} mg oak, {kiln_ticks} ticks ({:.0} s), {oak_left_mg} mg oak left, {made_mg} mg charcoal ({:.4} per mg oak)",
        kiln_ticks as f64 * TICK_S,
        made_mg as f64 / oak_mg as f64
    );
    let _ = writeln!(
        sum,
        "bloomery: {ore_mg} mg hematite + {made_mg} mg charcoal, {furnace_ticks} ticks ({:.0} s): {iron_mg} mg iron_ingot ({:.4} per mg ore), {slag_mg} mg slag ({:.4}), hematite left {} mg, charcoal left {} mg",
        furnace_ticks as f64 * TICK_S,
        iron_mg as f64 / ore_mg.max(1) as f64,
        slag_mg as f64 / ore_mg.max(1) as f64,
        r.solid_mg(furnace, hematite),
        r.solid_mg(furnace, charcoal)
    );
    let _ = write!(sum, "gases made (vented + still inside, umol):");
    for name in &gas_names {
        let _ = write!(sum, " {name}={}", peak(name)?);
    }
    let _ = writeln!(sum);
    let _ = writeln!(
        sum,
        "furnace temperature: peak {:.0} K, end {:.0} K (the last sub-batch of ore and charcoal, under one batch, stays unreacted)",
        peak_furnace_k.get(),
        s.machine(furnace).map_or(0.0, |m| m.temp_k)
    );
    let _ = writeln!(
        sum,
        "ledger checks {} violations {} (integer mg and umol, loaded + reacted == in machines + extracted / vented)",
        r.checks, r.violations
    );
    let _ = writeln!(
        sum,
        "mass: {m0:.1} mg in, {m1:.1} mg accounted, difference {:+.3} % (data balance within 2 %)",
        mass_err * 100.0
    );
    let _ = writeln!(
        sum,
        "wall {:.2} s. Verdict: {}",
        started.elapsed().as_secs_f64(),
        verdict(met)
    );
    finish(dir, &csv, &sum, r.violations)
}

// ---------------------------------------------------------------------------------------------
// Demo 2: steam power and rupture
// ---------------------------------------------------------------------------------------------

fn steam(o: &Options, mats: &Arc<MaterialRegistry>, dir: &Path) -> Result<()> {
    let mut r = Rig::new(mats)?;
    let boiler = r.place("boiler", 0)?;
    let turbine = r.place("steam_turbine", 4)?;
    let electrolyzer = r.place("electrolyzer", 8)?;
    let tank = r.place("pressure_tank", 12)?;
    let exhaust = r.place("gas_pipe", 16)?;
    r.h.connect_pipe(boiler, turbine, 5.0e-6);
    r.h.connect_pipe(turbine, exhaust, 5.0e-6);
    r.h.connect_pipe(boiler, electrolyzer, 5.0e-6);
    r.h.connect_pipe(electrolyzer, tank, 5.0e-6);
    r.h.connect_power(turbine, electrolyzer);
    r.h.set_vent(exhaust, true);
    let water = r.mat("water")?;
    r.h.load_solid(boiler, water, 2_000_000);
    r.h.set_firebox_w(boiler, 20_000.0);
    // The plant is pre-warmed: steam condenses on cold walls, as it should.
    r.h.add_heat_j(boiler, 1.7e7);
    r.h.add_heat_j(turbine, 2.0e6);
    r.h.add_heat_j(electrolyzer, 1.0e6);
    r.h.add_heat_j(tank, 2.6e6);
    let (h2, o2) = (r.gas("H2")?, r.gas("O2")?);
    let ticks: u64 = if o.quick { 600 } else { 2400 };
    let started = Instant::now();
    let mut csv = String::from(
        "time_s,boiler_temp_k,boiler_pressure_pa,turbine_power_out_w,electrolyzer_power_in_w,tank_pressure_pa,h2_umol,o2_umol,h2_vented_umol,shaft_generated_j,power_allocated_j,work_done_j,external_heat_j,wall_loss_j,gas_check_h2_residual_umol,checks,violations\n",
    );
    let (mut peak_boiler_pa, mut peak_tank_pa) = (0.0f64, 0.0f64);
    r.tick();
    r.run("steam", ticks, |r| {
        let s = r.snap();
        let m = |id| s.machine(id);
        let b = m(boiler);
        let bp = b.map_or(0.0, |x| x.pressure_pa);
        let tp = m(tank).map_or(0.0, |x| x.pressure_pa);
        peak_boiler_pa = peak_boiler_pa.max(bp);
        peak_tank_pa = peak_tank_pa.max(tp);
        let e = &s.energy;
        // reacted == in machines + vented, in integer umol (the gas books of the hydrogen).
        let res = s.ledger.reacted_gas_umol[h2]
            - (i128::from(r.total_gas(h2)) + s.ledger.vented_umol[h2] as i128);
        let _ = writeln!(
            csv,
            "{:.2},{:.2},{:.0},{:.1},{:.1},{:.0},{},{},{},{:.3},{:.3},{:.3},{:.1},{:.1},{res},{},{}",
            s.tick as f64 * TICK_S,
            b.map_or(0.0, |x| x.temp_k),
            bp,
            m(turbine).map_or(0.0, |x| x.power_out_w),
            m(electrolyzer).map_or(0.0, |x| x.power_in_w),
            tp,
            r.total_gas(h2),
            r.total_gas(o2),
            s.ledger.vented_umol[h2],
            e.shaft_generated_j,
            e.power_allocated_j,
            e.work_done_j,
            e.external_heat_j,
            e.wall_loss_j,
            r.checks,
            r.violations
        );
    });
    let s = r.snap();
    let e = s.energy;
    let energy_ok = e.check().is_empty();
    let h2_res = s.ledger.reacted_gas_umol[h2]
        - (i128::from(r.total_gas(h2)) + s.ledger.vented_umol[h2] as i128);
    let chain_ok = s.ruptures.is_empty()
        && e.shaft_generated_j > 1.0e3
        && e.work_done_j > 1.0e3
        && r.total_gas(h2) > 0
        && r.total_gas(o2) > 0
        && energy_ok
        && h2_res == 0;
    let chain_violations = r.violations;
    let chain_checks = r.checks;

    // Rupture: a separate sealed tank is overfilled with hydrogen 2 mol at a time.
    let mut t = Rig::new(mats)?;
    let sealed = t.place("pressure_tank", 0)?;
    let h2t = t.gas("H2")?;
    t.tick();
    let mut loaded_umol: u64 = 0;
    let mut last_pa = 0.0f64;
    let mut ruptured_at_umol = None;
    let mut csv_r = String::from("loaded_umol,pressure_pa\n");
    for _ in 0..200 {
        t.h.load_gas(sealed, h2t, 2_000_000);
        loaded_umol += 2_000_000;
        for _ in 0..CHECK_TICKS {
            t.tick();
        }
        t.check("tank");
        let sn = t.snap();
        let m = sn.machine(sealed);
        if m.is_some_and(|m| m.ruptured) {
            ruptured_at_umol = Some(loaded_umol);
            break;
        }
        last_pa = m.map_or(0.0, |m| m.pressure_pa);
        let _ = writeln!(csv_r, "{loaded_umol},{last_pa:.0}");
    }
    let rs = t.snap();
    let (rupture_ok, released) = match (ruptured_at_umol, rs.ruptures.first()) {
        (Some(l), Some(ev)) => (
            ev.released_umol == l && rs.ledger.vented_umol[h2t] == u128::from(l),
            ev.released_umol,
        ),
        _ => (false, 0),
    };
    std::fs::write(dir.join("rupture.csv"), &csv_r)?;
    let violations = chain_violations + t.violations;
    let mut sum = String::new();
    let _ = writeln!(
        sum,
        "M8 steam power: boiler -> turbine -> electrolyzer -> tank"
    );
    let _ = writeln!(
        sum,
        "chain: {ticks} ticks ({:.0} s); boiler peak {:.0} Pa, shaft {:.1} J generated, {:.1} J handed out, {:.1} J of work, firebox heat {:.0} J, wall loss {:.0} J",
        ticks as f64 * TICK_S,
        peak_boiler_pa,
        e.shaft_generated_j,
        e.power_allocated_j,
        e.work_done_j,
        e.external_heat_j,
        e.wall_loss_j
    );
    let _ = writeln!(
        sum,
        "energy: work <= handed out <= generated: {}; H2 made {} umol (in tank/machines {} + vented {}), residual {h2_res} umol; O2 in machines {} umol; tank peak {:.0} Pa; ruptures in chain: {}",
        energy_ok,
        s.ledger.reacted_gas_umol[h2],
        r.total_gas(h2),
        s.ledger.vented_umol[h2],
        r.total_gas(o2),
        peak_tank_pa,
        s.ruptures.len()
    );
    let _ = writeln!(
        sum,
        "rupture: sealed pressure_tank overfilled 2 mol at a time: last intact pressure {last_pa:.0} Pa, ruptured after {} umol loaded, released {released} umol (exactly the load: {})",
        ruptured_at_umol.unwrap_or(0),
        rupture_ok
    );
    if let Some(ev) = rs.ruptures.first() {
        let _ = writeln!(
            sum,
            "rupture event: {} at {:.0} Pa, {:.0} K, cause {:?}",
            ev.def_name, ev.pressure_pa, ev.temp_k, ev.cause
        );
    }
    let _ = writeln!(
        sum,
        "ledger checks {} (chain) + {} (rupture), violations {violations}",
        chain_checks, t.checks
    );
    let met = chain_ok && rupture_ok && violations == 0;
    let _ = writeln!(
        sum,
        "wall {:.2} s. Verdict: {}",
        started.elapsed().as_secs_f64(),
        verdict(met)
    );
    finish(dir, &csv, &sum, violations)
}

// ---------------------------------------------------------------------------------------------
// Demo 3: pollution against a clean control
// ---------------------------------------------------------------------------------------------

/// Ticks per plant period.
const PERIOD: u32 = 4;
/// Game days per plant period (as in the `cw_sim_chem` acceptance test).
const DT_DAYS: f64 = 0.1;
/// Furnaces on the polluted cell: together they smoke well above the tolerance of the plants.
const FURNACES: usize = 5;

struct Meadow {
    r: Rig,
    plants: PlantsHandle,
}

/// A meadow on cell (0, 0); with `furnaces` the cell also holds that many smoking furnaces.
fn meadow(mats: &Arc<MaterialRegistry>, furnaces: usize) -> Result<(Meadow, Vec<MachineId>)> {
    let reg = Arc::new(PlantRegistry::load_bundled(mats).context("plants")?);
    let cfg = PlantsConfig {
        period_ticks: PERIOD,
        time_factor: DT_DAYS * 86_400.0 / (TICK_S * f64::from(PERIOD)),
        check_every_periods: 1,
        ..PlantsConfig::default()
    };
    let (mut plants, handle) = Plants::new(Arc::clone(&reg), cfg);
    let mut r = Rig::new(mats)?;
    plants.set_pollution(r.port.clone());
    plants.layer_mut().add_column(
        (0, 0),
        SoilColumn {
            available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
            organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
        },
    );
    let grass = reg.id_of("meadow_grass").context("no `meadow_grass`")?;
    plants.layer_mut().plant((0, 0), grass, 100_000);
    r.sim.add_subsystem(Box::new(plants), 1);
    let oak = r.mat("oak_wood")?;
    let mut ids = Vec::new();
    for _ in 0..furnaces {
        let f = r.place("bloomery_furnace", 1)?;
        r.h.load_solid(f, oak, 300_000);
        r.h.set_vent(f, true);
        r.h.add_heat_j(f, 7.5e7);
        ids.push(f);
    }
    Ok((Meadow { r, plants: handle }, ids))
}

fn grass_kg(h: &PlantsHandle) -> f64 {
    h.snapshot()
        .species
        .iter()
        .find(|s| s.name == "meadow_grass")
        .map_or(0.0, |s| s.biomass_kg)
}

fn pollution(o: &Options, mats: &Arc<MaterialRegistry>, dir: &Path) -> Result<()> {
    let (mut sooty, furnaces) = meadow(mats, FURNACES)?;
    let (mut clean, _) = meadow(mats, 0)?;
    let o2 = sooty.r.gas("O2")?;
    let soot = sooty.r.gas("soot")?;
    let ticks: u64 = if o.quick { 400 } else { 2000 };
    let blower_ticks: u64 = if o.quick { 400 } else { 800 };
    let started = Instant::now();
    let mut csv = String::from(
        "game_day,clean_grass_kg,sooty_grass_kg,ratio_sooty_to_clean,soot_posted_ug,soot_pending_ug,soot_vented_umol,plants_ledger_ok_clean,plants_ledger_ok_sooty,industry_checks,violations\n",
    );
    let (mut peak_clean, mut min_ratio) = (0.0f64, f64::MAX);
    let mut plant_checks = 0u64;
    let mut plant_violations = 0u64;
    sooty.r.tick();
    clean.r.tick();
    let mut t = 1u64;
    while t < ticks {
        // A blower feeds the furnaces air for the first part of the run; later they burn out.
        for _ in 0..CHECK_TICKS {
            if t < blower_ticks {
                for f in &furnaces {
                    sooty.r.h.load_gas(*f, o2, 8_000);
                }
            }
            sooty.r.tick();
            clean.r.tick();
            t += 1;
        }
        sooty.r.check("sooty");
        clean.r.check("clean");
        for m in [&sooty, &clean] {
            let p = m.plants.snapshot();
            plant_checks += 1;
            if p.ledger_checked && !p.ledger_ok {
                plant_violations += 1;
                eprintln!("plants ledger violation: {:?}", p.violations);
            }
        }
        let (c, s) = (grass_kg(&clean.plants), grass_kg(&sooty.plants));
        peak_clean = peak_clean.max(c);
        let ratio = if c > 0.0 { s / c } else { 1.0 };
        min_ratio = min_ratio.min(ratio);
        let ss = sooty.r.snap();
        let _ = writeln!(
            csv,
            "{:.2},{c:.6},{s:.6},{ratio:.4},{},{},{},{},{},{},{}",
            sooty.plants.snapshot().game_days,
            ss.ledger.pollution_ug,
            sooty.r.port.pending_ug(),
            ss.ledger.vented_umol[soot],
            clean.plants.snapshot().ledger_ok,
            sooty.plants.snapshot().ledger_ok,
            sooty.r.checks,
            sooty.r.violations + clean.r.violations + plant_violations
        );
    }
    let (c, s) = (grass_kg(&clean.plants), grass_kg(&sooty.plants));
    let ss = sooty.r.snap();
    let cs = clean.r.snap();
    let violations = sooty.r.violations + clean.r.violations + plant_violations;
    let days = sooty.plants.snapshot().game_days;
    let met =
        ss.ledger.pollution_ug > 0 && cs.ledger.pollution_ug == 0 && s < 0.8 * c && violations == 0;
    let mut sum = String::new();
    let _ = writeln!(
        sum,
        "M8 pollution: {FURNACES} smoking furnaces on the meadow cell against a clean control"
    );
    let _ = writeln!(
        sum,
        "{ticks} ticks, {days:.1} game days ({DT_DAYS} days per plant period), blower on for {blower_ticks} ticks"
    );
    let _ = writeln!(
        sum,
        "soot posted by the industry: {} ug ({} ug still pending in the port); control posted {} ug; soot vented {} umol",
        ss.ledger.pollution_ug,
        sooty.r.port.pending_ug(),
        cs.ledger.pollution_ug,
        ss.ledger.vented_umol[soot]
    );
    let _ = writeln!(
        sum,
        "grass biomass at the end: clean {c:.4} kg, sooty {s:.4} kg ({:.1} % of the control); lowest ratio {:.3}; control peak {peak_clean:.4} kg",
        100.0 * s / c.max(f64::MIN_POSITIVE),
        min_ratio
    );
    let _ = writeln!(
        sum,
        "ledger checks: industry {} (sooty) + {} (control), plants {plant_checks}; violations {violations} (industry books and plant C, N, P, K books; the soot burden is outside the nutrient ledger by design)",
        sooty.r.checks, clean.r.checks
    );
    let _ = writeln!(
        sum,
        "wall {:.2} s. Verdict: {}",
        started.elapsed().as_secs_f64(),
        verdict(met)
    );
    finish(dir, &csv, &sum, violations)
}
