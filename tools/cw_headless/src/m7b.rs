//! The M7b acceptance demos (`--m7b-ecosystem`, `--m7b-trophic-cascade`): plants and animals
//! coupled through the forage port, fast-forwarded over a small synthetic meadow, with CSV time
//! series, a summary and the exact C, N, P, K books of plants and animals checked at every plant
//! period.
//!
//! Time is compressed the way the living layers allow: a game day lasts `DAY_S` seconds of
//! simulated time instead of 2400 (plants and animals run at game time, walking is physical).
//! Every run prints the compression it used.

use anyhow::{Context, Result, anyhow, bail};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_data::{AnimalRegistry, Diet, MaterialRegistry, PlantRegistry};
use cw_sim::{ForagePort, Sim};
use cw_sim_animals::{Animals, AnimalsConfig, AnimalsHandle, CullMode};
use cw_sim_plants::soil::ELEMENTS;
use cw_sim_plants::{Plants, PlantsConfig, PlantsHandle, SoilColumn};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use glam::DVec3;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Ticks per plant period.
const PERIOD: u32 = 10;
/// Seconds per game day on a real clock.
const GAME_DAY_S: f64 = 86_400.0;
/// Simulated seconds per game day in the demos (50 s: an animal can cross the meadow in a day).
const DAY_S: f64 = 50.0;
/// Simulated seconds per tick.
const TICK_S: f64 = cw_core::time::TICK_DT_S;
/// Name of the grass the meadow is sown with (a scene choice, not simulation logic).
const GRASS: &str = "meadow_grass";

/// Which demo to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Demo {
    /// Grass, herbivores and predators over a season.
    Ecosystem,
    /// A balanced meadow against one whose predators are removed.
    TrophicCascade,
}

/// Options of a demo run.
#[derive(Clone, Debug)]
pub struct Options {
    /// The demo.
    pub demo: Demo,
    /// Output directory (default `target/demo/m7b/<demo>`).
    pub out: Option<PathBuf>,
    /// Seed.
    pub seed: u64,
    /// Short variant for smoke tests.
    pub quick: bool,
}

/// Runs the demo.
pub fn run(o: &Options, registry: &Arc<MaterialRegistry>) -> Result<()> {
    let dir = o.out.clone().unwrap_or_else(|| {
        PathBuf::from(match o.demo {
            Demo::Ecosystem => "target/demo/m7b/ecosystem",
            Demo::TrophicCascade => "target/demo/m7b/cascade",
        })
    });
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    match o.demo {
        Demo::Ecosystem => ecosystem(o, registry, &dir),
        Demo::TrophicCascade => cascade(o, registry, &dir),
    }
}

fn fmt(x: f64) -> String {
    format!("{x:.6}")
}

/// Fertile soil that pays for a full stand (micrograms).
fn rich_soil() -> SoilColumn {
    SoilColumn {
        available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
        organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
    }
}

/// A flat soil plain whose top face is at y = 0, with loaded air above it.
fn plain(registry: &MaterialRegistry) -> Result<VoxelWorld> {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-320, -32, -320),
        VoxelPos::new(320, 64, 320),
    ));
    for x in -10..10 {
        for y in -1..2 {
            for z in -10..10 {
                w.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    let soil = Voxel::from_material(registry.id_of("topsoil").context("no material `topsoil`")?);
    w.fill_box(
        VoxelPos::new(-320, -8, -320),
        VoxelPos::new(320, 0, 320),
        soil,
    );
    let _ = w.take_edited_chunks();
    Ok(w)
}

/// What one meadow is started with.
#[derive(Clone, Copy, Debug)]
struct Scene {
    /// Half side of the sown meadow in cells of 0.4 m.
    meadow_half_cells: i32,
    /// Founders per species, in the order of the data.
    founders: [u32; 3],
    /// Game days to run.
    days: u32,
    /// Game day at which every predator is removed (`None`: never).
    cull_predators_day: Option<u32>,
    seed: u64,
}

/// One CSV sample of a run.
#[derive(Clone, Debug, Default)]
struct Sample {
    day: f64,
    plant_kg: f64,
    counts: Vec<u32>,
    biomass_kg: Vec<f64>,
    grazed_kg: f64,
    kills: u64,
    births: u64,
    deaths: u64,
    residual_ug: u128,
}

/// What a run measured.
#[derive(Clone, Debug, Default)]
struct Outcome {
    species: Vec<String>,
    diets: Vec<Diet>,
    samples: Vec<Sample>,
    checks: u64,
    violations: u64,
    max_residual_ug: u128,
    start_plant_kg: f64,
}

impl Outcome {
    fn last(&self) -> &Sample {
        &self.samples[self.samples.len() - 1]
    }

    /// Index of the first species with `diet`.
    fn species_of(&self, diet: Diet) -> Vec<usize> {
        (0..self.diets.len())
            .filter(|&i| self.diets[i] == diet)
            .collect()
    }

    /// Population (animals) of the species with `diet` at sample `s`.
    fn count_of(&self, s: &Sample, diet: Diet) -> u32 {
        self.species_of(diet).iter().map(|&i| s.counts[i]).sum()
    }

    /// Largest population of the species with `diet` over the run.
    fn peak_of(&self, diet: Diet) -> u32 {
        self.samples
            .iter()
            .map(|s| self.count_of(s, diet))
            .max()
            .unwrap_or(0)
    }

    fn header(&self, with_run: bool) -> String {
        let mut h = String::new();
        if with_run {
            h.push_str("run,");
        }
        h.push_str("game_day,plant_biomass_kg");
        for n in &self.species {
            let _ = write!(h, ",{n}_count,{n}_biomass_kg");
        }
        h.push_str(",grazed_kg,predated,born,died,ledger_residual_ug");
        h
    }

    fn rows(&self, run: Option<&str>, csv: &mut String) {
        for s in &self.samples {
            if let Some(r) = run {
                let _ = write!(csv, "{r},");
            }
            let _ = write!(csv, "{},{}", fmt(s.day), fmt(s.plant_kg));
            for i in 0..self.species.len() {
                let _ = write!(csv, ",{},{}", s.counts[i], fmt(s.biomass_kg[i]));
            }
            let _ = writeln!(
                csv,
                ",{},{},{},{},{}",
                fmt(s.grazed_kg),
                s.kills,
                s.births,
                s.deaths,
                s.residual_ug
            );
        }
    }
}

/// The combined residual of plants and animals in micrograms: how far the plants' `grazed` is
/// from the animals' `foraged_in`, and the plants' `organic_in` (plus what is on its way) from
/// the animals' `deposited_out`, over all four elements.
fn residual_ug(p: &cw_sim_plants::PlantsSnapshot, a: &cw_sim_animals::AnimalsSnapshot) -> u128 {
    let mut r = 0u128;
    for e in 0..ELEMENTS {
        r += p.ledger.grazed[e].abs_diff(a.ledger.foraged_in_ug[e]);
        r += (p.ledger.organic_in[e] + a.ledger.deposit_in_transit_ug[e])
            .abs_diff(a.ledger.deposited_out_ug[e]);
    }
    r
}

/// Runs one meadow and samples it once per game day.
fn meadow_run(
    label: &str,
    sc: &Scene,
    registry: &Arc<MaterialRegistry>,
    log_every_days: u32,
) -> Result<Outcome> {
    let plant_reg = Arc::new(PlantRegistry::load_bundled(registry).context("plants")?);
    let animal_reg = AnimalRegistry::load_bundled().context("animals")?;
    let factor = GAME_DAY_S / DAY_S;
    let port = ForagePort::new();
    let (mut plants, plants_handle): (Plants, PlantsHandle) = Plants::new(
        Arc::clone(&plant_reg),
        PlantsConfig {
            period_ticks: PERIOD,
            time_factor: factor,
            check_every_periods: 1,
            ..PlantsConfig::default()
        },
    );
    plants.set_forage(port.clone());
    let grass = plant_reg
        .id_of(GRASS)
        .with_context(|| format!("no plant `{GRASS}`"))?;
    let n = sc.meadow_half_cells;
    for x in -n..n {
        for z in -n..n {
            plants.layer_mut().add_column((x, z), rich_soil());
            plants.layer_mut().plant((x, z), grass, 100_000);
        }
    }
    let (mut animals, animals_handle): (Animals, AnimalsHandle) = Animals::new(
        &animal_reg,
        AnimalsConfig {
            time_factor: factor,
            needs_water: false,
            ..AnimalsConfig::default()
        },
        port,
    );
    // Founders: spread over the meadow on a deterministic lattice, predators on one side.
    let half_m = f64::from(n) * 0.4;
    let species: Vec<_> = animal_reg
        .iter()
        .map(|(id, s)| (id, s.name.clone(), s.diet, s.max_age_days))
        .collect();
    for (si, (id, _, diet, max_age)) in species.iter().enumerate() {
        let count = sc.founders.get(si).copied().unwrap_or(0);
        for k in 0..count {
            let t = f64::from(k) / f64::from(count.max(1));
            let (x, z) = if *diet == Diet::Predator {
                (-0.8 * half_m, (t - 0.5) * 1.2 * half_m)
            } else {
                (
                    (t - 0.5) * 1.6 * half_m,
                    0.5 * half_m * (f64::from(k % 3) - 1.0) * 0.5,
                )
            };
            let age = f64::from(*max_age) * 0.3;
            let spawned = animals.spawn(*id, DVec3::new(x, 0.5, z), age);
            if spawned.is_none() {
                bail!("cannot spawn species {si}");
            }
            if *diet == Diet::Predator
                && let Some(a) = spawned.and_then(|i| animals.animal_mut(i))
            {
                a.energy_frac = 0.5;
            }
        }
    }
    let mut sim = Sim::new(sc.seed);
    sim.add_subsystem(Box::new(plants), 1);
    sim.add_subsystem(Box::new(animals), 1);
    let mut world = plain(registry)?;

    let ticks_per_day = (DAY_S / TICK_S).round() as u64;
    let mut out = Outcome {
        species: species.iter().map(|s| s.1.clone()).collect(),
        diets: species.iter().map(|s| s.2).collect(),
        ..Outcome::default()
    };
    let started = Instant::now();
    let total_ticks = u64::from(sc.days) * ticks_per_day;
    let mut next_sample = 0u64;
    let mut culled = false;
    for t in 0..=total_ticks {
        if t > 0 {
            sim.tick(&mut world, registry);
        }
        if sc
            .cull_predators_day
            .is_some_and(|d| !culled && t >= u64::from(d) * ticks_per_day)
        {
            culled = true;
            for (id, _, diet, _) in &species {
                if *diet == Diet::Predator {
                    animals_handle.cull_species(*id, CullMode::Soil);
                }
            }
        }
        // Checks and samples sit on the end of a plant period, where the plants publish.
        if t == 0 || !t.is_multiple_of(u64::from(PERIOD)) {
            continue;
        }
        let reports = sim.check_invariants(&world);
        let p = plants_handle.snapshot();
        let a = animals_handle.snapshot();
        let res = residual_ug(&p, &a);
        let ok = reports.iter().all(|(_, r)| r.is_ok())
            && p.ledger_checked
            && p.ledger_ok
            && a.ledger_ok
            && res == 0;
        out.checks += 1;
        if !ok {
            out.violations += 1;
            if out.violations <= 5 {
                eprintln!(
                    "[{label}] ledger violation at tick {t}: residual {res} ug, plants {:?}, animals ok {}, {:?}",
                    p.violations,
                    a.ledger_ok,
                    reports
                        .iter()
                        .filter(|(_, r)| !r.is_ok())
                        .collect::<Vec<_>>()
                );
            }
        }
        out.max_residual_ug = out.max_residual_ug.max(res);
        if t >= next_sample {
            next_sample = t + ticks_per_day;
            let plant_kg: f64 = p.species.iter().map(|s| s.biomass_kg).sum();
            if out.samples.is_empty() {
                out.start_plant_kg = plant_kg;
            }
            let st = a.stats;
            let s = Sample {
                day: t as f64 / ticks_per_day as f64,
                plant_kg,
                counts: a.species.iter().map(|s| s.count).collect(),
                biomass_kg: a.species.iter().map(|s| s.biomass_kg).collect(),
                grazed_kg: st.grazed_mg as f64 * 1e-6,
                kills: st.kills,
                births: st.births,
                deaths: st.starved + st.dehydrated + st.aged + st.kills,
                residual_ug: res,
            };
            if log_every_days > 0 && (s.day as u32).is_multiple_of(log_every_days) {
                println!(
                    "[{label}] day {:>3.0}: plants {:>8.2} kg, animals {:?}, grazed {:.2} kg, predated {}, born {}, died {}, residual {} ug",
                    s.day,
                    s.plant_kg,
                    s.counts,
                    s.grazed_kg,
                    s.kills,
                    s.births,
                    s.deaths,
                    s.residual_ug
                );
            }
            out.samples.push(s);
        }
    }
    println!(
        "[{label}] {} game days in {:.0} s wall; {} ledger checks, {} violations, max residual {} ug",
        sc.days,
        started.elapsed().as_secs_f64(),
        out.checks,
        out.violations,
        out.max_residual_ug
    );
    if out.samples.is_empty() {
        bail!("run `{label}` produced no samples");
    }
    Ok(out)
}

/// The founders and size of the demo meadow.
fn demo_scene(o: &Options, cull_day: Option<u32>) -> Scene {
    Scene {
        meadow_half_cells: if o.quick { 20 } else { 60 },
        founders: if o.quick { [30, 0, 1] } else { [300, 0, 3] },
        days: if o.quick { 8 } else { 120 },
        cull_predators_day: cull_day,
        seed: o.seed,
    }
}

// ---------------------------------------------------------------------------------------------
// Demo 1: the ecosystem
// ---------------------------------------------------------------------------------------------

fn ecosystem(o: &Options, registry: &Arc<MaterialRegistry>, dir: &Path) -> Result<()> {
    let sc = demo_scene(o, None);
    println!(
        "M7b ecosystem: {} x {} m meadow, {} game days at {DAY_S} s per game day (time factor {:.0}), seed {}",
        f64::from(sc.meadow_half_cells) * 0.8,
        f64::from(sc.meadow_half_cells) * 0.8,
        sc.days,
        GAME_DAY_S / DAY_S,
        sc.seed
    );
    let r = meadow_run("ecosystem", &sc, registry, 5)?;
    let mut csv = format!("{}\n", r.header(false));
    r.rows(None, &mut csv);
    std::fs::write(dir.join("ecosystem.csv"), csv)?;

    let last = r.last();
    let herb = r.species_of(Diet::Herbivore);
    let pred = r.species_of(Diet::Predator);
    let herb_start: u32 = herb.iter().map(|&i| r.samples[0].counts[i]).sum();
    let herb_peak = r.peak_of(Diet::Herbivore);
    let pred_start = r.count_of(&r.samples[0], Diet::Predator);
    let pred_end = r.count_of(last, Diet::Predator);
    let herb_end = r.count_of(last, Diet::Herbivore);
    let grazes = last.grazed_kg > 0.0;
    let reproduces = last.births > 0;
    let hunts = last.kills > 0;
    // Regulation: predators eat enough that the herbivores do not simply grow as they would
    // unchecked; reported as the numbers, the verdict is "kills happened".
    let exact = r.violations == 0 && r.max_residual_ug == 0 && r.checks > 0;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "M7b ecosystem (seed {}, {} game days, {} species: {})",
        sc.seed,
        sc.days,
        r.species.len(),
        r.species.join(", ")
    );
    let _ = writeln!(
        s,
        "plants: {:.2} kg at the start, {:.2} kg at the end ({} herbivore species, {} predator species)",
        r.start_plant_kg,
        last.plant_kg,
        herb.len(),
        pred.len()
    );
    let _ = writeln!(
        s,
        "herbivores: {herb_start} founders, peak {herb_peak}, {herb_end} at the end; predators: {pred_start} founders, {pred_end} at the end"
    );
    let _ = writeln!(
        s,
        "totals: grazed {:.2} kg, predated {}, born {}, died {}",
        last.grazed_kg, last.kills, last.births, last.deaths
    );
    let _ = writeln!(
        s,
        "herbivores graze: {}; reproduce when fed: {}; predators hunt: {}",
        verdict(grazes),
        verdict(reproduces),
        verdict(hunts)
    );
    let _ = writeln!(
        s,
        "ledger C, N, P, K (plants + animals): {} checks, {} violations, max residual {} ug: {}",
        r.checks,
        r.violations,
        r.max_residual_ug,
        if exact { "exact" } else { "BROKEN" }
    );
    print!("{s}");
    std::fs::write(dir.join("summary.txt"), &s)?;
    if !(exact && (o.quick || (grazes && reproduces && hunts))) {
        bail!("ecosystem demo failed its acceptance (see summary)");
    }
    Ok(())
}

fn verdict(ok: bool) -> &'static str {
    if ok { "yes" } else { "NO" }
}

// ---------------------------------------------------------------------------------------------
// Demo 2: the trophic cascade
// ---------------------------------------------------------------------------------------------

fn cascade(o: &Options, registry: &Arc<MaterialRegistry>, dir: &Path) -> Result<()> {
    // The predators are removed after a few game days, before they have shaped the herds.
    let cull_day = if o.quick { 1 } else { 5 };
    // The two meadows are independent: run them side by side.
    let (control, culled) = std::thread::scope(|scope| {
        let a = scope.spawn(|| meadow_run("control", &demo_scene(o, None), registry, 10));
        let b = scope
            .spawn(|| meadow_run("no-predators", &demo_scene(o, Some(cull_day)), registry, 10));
        (a.join(), b.join())
    });
    let control = control.map_err(|_| anyhow!("control run panicked"))??;
    let culled = culled.map_err(|_| anyhow!("no-predators run panicked"))??;
    let mut csv = format!("{}\n", control.header(true));
    control.rows(Some("control"), &mut csv);
    culled.rows(Some("no_predators"), &mut csv);
    std::fs::write(dir.join("cascade.csv"), csv)?;

    let (c, k) = (control.last(), culled.last());
    let herb_c = control.count_of(c, Diet::Herbivore);
    let herb_k = culled.count_of(k, Diet::Herbivore);
    let herb_biomass = |o: &Outcome, s: &Sample| -> f64 {
        o.species_of(Diet::Herbivore)
            .iter()
            .map(|&i| s.biomass_kg[i])
            .sum()
    };
    let (hb_c, hb_k) = (herb_biomass(&control, c), herb_biomass(&culled, k));
    let peak_c = control.peak_of(Diet::Herbivore);
    let peak_k = culled.peak_of(Diet::Herbivore);
    // Lowest standing grass over the run, and the day it happened.
    let trough = |o: &Outcome| -> (f64, f64) {
        o.samples
            .iter()
            .map(|s| (s.plant_kg, s.day))
            .fold((f64::INFINITY, 0.0), |m, x| if x.0 < m.0 { x } else { m })
    };
    let ((trough_c, day_c), (trough_k, day_k)) = (trough(&control), trough(&culled));
    // The first day the herbivores are all gone (an overshoot ends in starvation).
    let herds_gone = |o: &Outcome| -> Option<f64> {
        o.samples
            .iter()
            .find(|s| s.day > 0.0 && o.count_of(s, Diet::Herbivore) == 0)
            .map(|s| s.day)
    };
    let more_herbs = herb_biomass(&culled, culled.last()) > hb_c || peak_k > peak_c;
    let less_grass = trough_k < 0.5 * trough_c;
    let exact = control.violations + culled.violations == 0
        && control.max_residual_ug + culled.max_residual_ug == 0
        && control.checks > 0
        && culled.checks > 0;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "M7b trophic cascade: balanced meadow against predators removed at game day {cull_day} (seed {}, {} game days)",
        o.seed,
        demo_scene(o, None).days
    );
    for (name, r) in [("control", &control), ("no predators", &culled)] {
        let l = r.last();
        let _ = writeln!(
            s,
            "{name}: plants {:.2} kg at the end (start {:.2}); herbivores {} animals / {:.2} kg at the end, peak {}; predators {} at the end; grazed {:.2} kg, predated {}, born {}, died {}; {} ledger checks, {} violations, max residual {} ug",
            l.plant_kg,
            r.start_plant_kg,
            r.count_of(l, Diet::Herbivore),
            herb_biomass(r, l),
            r.peak_of(Diet::Herbivore),
            r.count_of(l, Diet::Predator),
            l.grazed_kg,
            l.kills,
            l.births,
            l.deaths,
            r.checks,
            r.violations,
            r.max_residual_ug
        );
    }
    let _ = writeln!(
        s,
        "no predators / control: herbivore peak {peak_k} against {peak_c}, herbivores at the end {herb_k} against {herb_c} ({:.2} kg against {:.2} kg): {}",
        hb_k,
        hb_c,
        verdict_more(more_herbs)
    );
    let _ = writeln!(
        s,
        "lowest grass over the run: {trough_k:.2} kg on day {day_k:.0} without predators against {trough_c:.2} kg on day {day_c:.0} in the control (x{:.3}); herds all gone: {} without predators, {} in the control; grass at the end {:.2} kg against {:.2} kg: {}",
        trough_k / trough_c.max(1e-9),
        herds_gone(&culled).map_or("never".to_owned(), |d| format!("day {d:.0}")),
        herds_gone(&control).map_or("never".to_owned(), |d| format!("day {d:.0}")),
        k.plant_kg,
        c.plant_kg,
        if less_grass {
            "the meadow without predators is overgrazed (below half the control's lowest)"
        } else {
            "NOT measurably overgrazed"
        }
    );
    let _ = writeln!(
        s,
        "ledger C, N, P, K (plants + animals): {}",
        if exact {
            "exact at every check, both runs"
        } else {
            "BROKEN"
        }
    );
    print!("{s}");
    std::fs::write(dir.join("summary.txt"), &s)?;
    if !(exact && (o.quick || (more_herbs && less_grass))) {
        bail!("cascade demo failed its acceptance (see summary)");
    }
    Ok(())
}

fn verdict_more(ok: bool) -> &'static str {
    if ok {
        "the herds are larger without predators"
    } else {
        "NOT larger"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_meadow_closes_the_combined_books_exactly() {
        let registry = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let o = Options {
            demo: Demo::Ecosystem,
            out: None,
            seed: 1,
            quick: true,
        };
        let r = meadow_run("test", &demo_scene(&o, None), &registry, 0).expect("run");
        assert!(r.checks > 0);
        assert_eq!(r.violations, 0);
        assert_eq!(r.max_residual_ug, 0);
        assert!(r.last().grazed_kg > 0.0);
    }
}
