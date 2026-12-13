//! `cw_headless`: runs the simulation without a window. Generates the M1 test scene, applies a
//! scripted edit list, runs N ticks of the registered subsystems and prints per-tick timing and
//! the final state hash. Used by the milestone tasks for tests and benchmarks.

mod bank;
mod erosion;
mod m7a;
mod m7b;
mod m8;
mod player;
mod script;
mod subsystems;

use anyhow::{Context, Result, anyhow, bail};
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use std::time::Instant;
use tracing_subscriber::EnvFilter;

fn usage() -> String {
    format!(
        "\
cw_headless [options]
  --ticks N              number of ticks to run (default 100)
  --script FILE          scripted edits, see tools/cw_headless/src/script.rs
  --subsystems a,b       subsystems to register, in order (known: {})
  --size X,Z             test scene size in metres (default 64,64)
  --seed N               scene and RNG seed (default 1)
  --threads N            rayon worker threads (default: all)
  --rain-mm-h R          constant rain for the hydro subsystem (default: the weather)
  --hydro-cells N        hydro window size in cells (default 160)
  --atmos-cells X,Y,Z    atmosphere window size in cells (multiples of 8, default 160,120,160)
  --erosion-years N      fast-forward N storm-years of hydro + erosion + granular over a synthetic
                         alluvial valley (ignores the options above), print the sediment balance;
                         with --storms-per-year K (4), --storm-mm-h R (80), --storm-minutes M (20),
                         --recession-minutes M (5), --valley-size M (128 m), --png PREFIX (height
                         maps before / after / diff)
  --bank-scenario        the bank regression scenario of M4 task F (2 h of bankfull flood and 30 min
                         of recession over a bending channel cut into loam banks), prints bank
                         retreat, wedge failures, thalweg shift and the conservation check;
                         --bank-quick runs the short variant, --png PREFIX writes height maps and
                         cross sections
  --m7-water-year        M7a acceptance demo: a scripted game year of climate + hydro + plants in a
                         compact window (seasons, snow, storms, soil-debited transpiration), CSV and
                         the exactness checks of the water books
  --m7-greening          M7a acceptance demo: a bare fertile valley fast-forwarded through a season,
                         wet (regular storms) against a dry control, CSV, cover maps, exact ledgers
  --m7-erosion           M7a acceptance demo: the same storm on a forested, a deforested and a
                         root-blind forested loam slope, CSV and exact water / sediment / nutrient books
  --m7-out DIR           output directory of the M7a demos (default target/demo/m7a/<demo>)
  --m7-quick             short variants of the M7a demos (smoke tests)
  --m7b-ecosystem        M7b acceptance demo: grass, herbivores and predators on a meadow over a
                         fast-forwarded season, CSV and the exact C, N, P, K books of plants + animals
  --m7b-trophic-cascade  M7b acceptance demo: a balanced meadow against one whose predators are
                         removed early (overgrazing), side-by-side CSV and exact books
  --m7b-out DIR          output directory of the M7b demos (default target/demo/m7b/<demo>)
  --m7b-quick            short variants of the M7b demos (smoke tests)
  --m8-smelting          M8 acceptance demo: oak pyrolysed to charcoal in a kiln, hematite and charcoal
                         smelted to iron and slag in a bloomery, CSV and exact mass / gas books
  --m8-steam-power       M8 acceptance demo: boiler, steam pipe, turbine, electrolyzer and tank, plus
                         the rupture of a sealed tank, CSV and exact gas / energy checks
  --m8-pollution         M8 acceptance demo: a meadow beside smoking furnaces against a clean control
  --m8-out DIR           output directory of the M8 demos (default target/demo/m8/<demo>)
  --m8-quick             short variants of the M8 demos (smoke tests)
  --player-script FILE   a player with the character controller on the scene, driven by the input
                         script of cw_game::PlayerScript (see tools/cw_headless/README.md); prints
                         its pose every --print-every ticks and a hash of every pose at the end
  --print-every N        print a line every N ticks (default 10, 0 = only the summary)
  --help                 this text",
        if subsystems::NAMES.is_empty() {
            "none yet".to_owned()
        } else {
            subsystems::NAMES.join(", ")
        }
    )
}

struct Options {
    ticks: u64,
    script: Option<String>,
    player_script: Option<String>,
    subsystems: Vec<String>,
    size_m: (f32, f32),
    seed: u64,
    threads: Option<usize>,
    print_every: u64,
    rain_mm_h: Option<f64>,
    hydro_cells: u32,
    atmos_cells: [u32; 3],
    atmos_focus_y_m: f64,
    erosion: Option<erosion::Options>,
    bank: Option<bank::Options>,
    png: Option<std::path::PathBuf>,
    m7a: Option<m7a::Demo>,
    m7a_out: Option<std::path::PathBuf>,
    m7a_quick: bool,
    m7b: Option<m7b::Demo>,
    m7b_out: Option<std::path::PathBuf>,
    m7b_quick: bool,
    m8: Option<m8::Demo>,
    m8_out: Option<std::path::PathBuf>,
    m8_quick: bool,
}

fn parse_args(args: impl Iterator<Item = String>) -> Result<Options> {
    let mut o = Options {
        ticks: 100,
        script: None,
        player_script: None,
        subsystems: Vec::new(),
        size_m: (64.0, 64.0),
        seed: 1,
        threads: None,
        print_every: 10,
        rain_mm_h: None,
        hydro_cells: 160,
        atmos_cells: [160, 120, 160],
        atmos_focus_y_m: 90.0,
        erosion: None,
        bank: None,
        png: None,
        m7a: None,
        m7a_out: None,
        m7a_quick: false,
        m7b: None,
        m7b_out: None,
        m7b_quick: false,
        m8: None,
        m8_out: None,
        m8_quick: false,
    };
    let mut args = args;
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or_else(|| anyhow!("{flag} needs a value"));
        match arg.as_str() {
            "--ticks" => o.ticks = value("--ticks")?.parse().context("--ticks")?,
            "--script" => o.script = Some(value("--script")?),
            "--player-script" => o.player_script = Some(value("--player-script")?),
            "--subsystems" => {
                o.subsystems = value("--subsystems")?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
            }
            "--size" => {
                let text = value("--size")?;
                let (x, z) = text
                    .split_once(',')
                    .ok_or_else(|| anyhow!("--size expects X,Z"))?;
                o.size_m = (
                    x.parse().context("--size x")?,
                    z.parse().context("--size z")?,
                );
            }
            "--seed" => o.seed = value("--seed")?.parse().context("--seed")?,
            "--threads" => o.threads = Some(value("--threads")?.parse().context("--threads")?),
            "--rain-mm-h" => {
                o.rain_mm_h = Some(value("--rain-mm-h")?.parse().context("--rain-mm-h")?)
            }
            "--hydro-cells" => {
                o.hydro_cells = value("--hydro-cells")?.parse().context("--hydro-cells")?
            }
            "--atmos-cells" => {
                let [x, y, z] = o.atmos_cells;
                let text = value("--atmos-cells")?;
                let mut it = text.split(',').map(str::parse::<u32>);
                let mut next = |d: u32| -> Result<u32> {
                    it.next().map_or(Ok(d), |r| r.context("--atmos-cells"))
                };
                o.atmos_cells = [next(x)?, next(y)?, next(z)?];
            }
            "--erosion-years" => {
                let e = o.erosion.get_or_insert_with(erosion::Options::default);
                e.years = value("--erosion-years")?
                    .parse()
                    .context("--erosion-years")?;
            }
            "--storms-per-year" => {
                let e = o.erosion.get_or_insert_with(erosion::Options::default);
                e.storms_per_year = value("--storms-per-year")?
                    .parse()
                    .context("--storms-per-year")?;
            }
            "--storm-mm-h" => {
                let e = o.erosion.get_or_insert_with(erosion::Options::default);
                e.storm_peak_mm_h = value("--storm-mm-h")?.parse().context("--storm-mm-h")?;
            }
            "--storm-minutes" => {
                let e = o.erosion.get_or_insert_with(erosion::Options::default);
                e.storm_minutes = value("--storm-minutes")?
                    .parse()
                    .context("--storm-minutes")?;
            }
            "--recession-minutes" => {
                let e = o.erosion.get_or_insert_with(erosion::Options::default);
                e.recession_minutes = value("--recession-minutes")?
                    .parse()
                    .context("--recession-minutes")?;
            }
            "--valley-size" => {
                let e = o.erosion.get_or_insert_with(erosion::Options::default);
                e.size_m = value("--valley-size")?.parse().context("--valley-size")?;
            }
            "--m7-water-year" => o.m7a = Some(m7a::Demo::WaterYear),
            "--m7-greening" => o.m7a = Some(m7a::Demo::Greening),
            "--m7-erosion" => o.m7a = Some(m7a::Demo::Erosion),
            "--m7-out" => o.m7a_out = Some(value("--m7-out")?.into()),
            "--m7-quick" => o.m7a_quick = true,
            "--m7b-ecosystem" => o.m7b = Some(m7b::Demo::Ecosystem),
            "--m7b-trophic-cascade" => o.m7b = Some(m7b::Demo::TrophicCascade),
            "--m7b-out" => o.m7b_out = Some(value("--m7b-out")?.into()),
            "--m7b-quick" => o.m7b_quick = true,
            "--m8-smelting" => o.m8 = Some(m8::Demo::Smelting),
            "--m8-steam-power" => o.m8 = Some(m8::Demo::SteamPower),
            "--m8-pollution" => o.m8 = Some(m8::Demo::Pollution),
            "--m8-out" => o.m8_out = Some(value("--m8-out")?.into()),
            "--m8-quick" => o.m8_quick = true,
            "--png" => o.png = Some(value("--png")?.into()),
            "--bank-scenario" => o.bank = Some(o.bank.take().unwrap_or_else(bank::Options::full)),
            "--bank-quick" => o.bank = Some(bank::Options::quick()),
            "--print-every" => {
                o.print_every = value("--print-every")?.parse().context("--print-every")?;
            }
            "--help" | "-h" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other => bail!("unknown argument `{other}`\n{}", usage()),
        }
    }
    Ok(o)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

fn run(o: &Options) -> Result<()> {
    let registry = MaterialRegistry::load_bundled().context("cannot load materials")?;
    if let Some(demo) = o.m8 {
        let registry = std::sync::Arc::new(registry);
        return m8::run(
            &m8::Options {
                demo,
                out: o.m8_out.clone(),
                quick: o.m8_quick,
            },
            &registry,
        );
    }
    if let Some(demo) = o.m7b {
        let registry = std::sync::Arc::new(registry);
        return m7b::run(
            &m7b::Options {
                demo,
                out: o.m7b_out.clone(),
                seed: o.seed,
                quick: o.m7b_quick,
            },
            &registry,
        );
    }
    if let Some(demo) = o.m7a {
        let registry = std::sync::Arc::new(registry);
        return m7a::run(
            &m7a::Options {
                demo,
                out: o.m7a_out.clone(),
                seed: o.seed,
                quick: o.m7a_quick,
            },
            &registry,
        );
    }
    if let Some(b) = &o.bank {
        let mut b = b.clone();
        b.seed = o.seed;
        b.png_prefix = o.png.clone();
        let report = bank::run(&b, &registry)?;
        bank::print(&report);
        return Ok(());
    }
    if let Some(e) = &o.erosion {
        let mut e = e.clone();
        e.seed = o.seed;
        e.png_prefix = o.png.clone();
        return erosion::run(&e, &registry);
    }
    let gen_start = Instant::now();
    let mut world = cw_worldgen::generate(&registry, o.seed, o.size_m)
        .context("cannot generate the test scene")?;
    println!(
        "world: {:.0} x {:.0} m, {} chunks, generated in {:.2} s",
        o.size_m.0,
        o.size_m.1,
        world.chunk_count(),
        gen_start.elapsed().as_secs_f64()
    );

    // The generated scene is the initial state, not an edit: only scripted edits wake chunks.
    let _ = world.take_edited_chunks();
    let mut sim = Sim::new(o.seed);
    let mut hydro_handle = None;
    let mut atmos_handle = None;
    let mut structural_view = None;
    // `fluid3d` listed before `hydro` is coupled to it through a port.
    let port = cw_sim::CouplingPort::new();
    let coupled = o.subsystems.iter().position(|n| n == "fluid3d")
        < o.subsystems.iter().position(|n| n == "hydro")
        && o.subsystems.iter().any(|n| n == "hydro");
    for name in &o.subsystems {
        if name == "fluid3d" && coupled {
            let (fluid, _) = cw_sim_fluid3d::Fluid3d::new(cw_sim_fluid3d::Fluid3dConfig::default());
            sim.add_subsystem(Box::new(fluid.with_port(port.clone())), 1);
            continue;
        }
        if name == "structural" {
            // Keep the view: a scripted player collides with the bodies through it.
            let (structural, view) = cw_sim_structural::Structural::new();
            sim.add_subsystem(Box::new(structural), 1);
            structural_view = Some(view);
            continue;
        }
        if name == "atmos" {
            let gpu = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig {
                optional_features: wgpu::Features::TIMESTAMP_QUERY,
                ..cw_gpu::GpuConfig::default()
            })
            .context("no GPU for the atmosphere subsystem")?;
            let gases = cw_data::GasRegistry::load_bundled().context("cannot load the gases")?;
            let cfg = cw_sim_atmos::AtmosConfig {
                window_cells: o.atmos_cells,
                ..cw_sim_atmos::AtmosConfig::default()
            };
            let (atmos, handle) =
                cw_sim_atmos::Atmos::new(gpu.device, gpu.queue, cfg, &gases, &registry)
                    .context("cannot create the atmosphere subsystem")?;
            handle.set_focus(
                f64::from(o.size_m.0) * 0.5,
                o.atmos_focus_y_m,
                f64::from(o.size_m.1) * 0.5,
            );
            sim.add_subsystem(Box::new(atmos), 1);
            atmos_handle = Some(handle);
            continue;
        }
        if name == "hydro" {
            let gpu = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig {
                optional_features: wgpu::Features::TIMESTAMP_QUERY,
                ..cw_gpu::GpuConfig::default()
            })
            .context("no GPU for the hydro subsystem")?;
            let cfg = cw_sim_hydro::HydroConfig {
                window_cells: o.hydro_cells,
                ..cw_sim_hydro::HydroConfig::default()
            };
            let (mut hydro, handle) = cw_sim_hydro::Hydro::new(gpu.device, gpu.queue, cfg, o.seed)
                .context("cannot create the hydro subsystem")?;
            if coupled {
                hydro.set_coupling(port.clone());
            }
            handle.set_focus(f64::from(o.size_m.0) * 0.5, f64::from(o.size_m.1) * 0.5);
            handle.set_rain_override_mm_h(o.rain_mm_h);
            sim.add_subsystem(Box::new(hydro), 1);
            hydro_handle = Some(handle);
            continue;
        }
        let (subsystem, divisor) =
            subsystems::build(name).ok_or_else(|| anyhow!("unknown subsystem `{name}`"))?;
        sim.add_subsystem(subsystem, divisor);
    }
    let edits = match &o.script {
        Some(path) => script::parse(
            &std::fs::read_to_string(path).with_context(|| format!("cannot read {path}"))?,
            &registry,
        )?,
        None => Vec::new(),
    };
    let mut scripted_player = match &o.player_script {
        Some(path) => {
            let mut p = player::ScriptedPlayer::new(path, &world, &registry)?;
            if let Some(view) = structural_view.take() {
                p.attach_structural(view);
            }
            Some(p)
        }
        None => None,
    };
    let mut next_edit = 0;
    let mut tick_ms = Vec::with_capacity(o.ticks as usize);
    println!("hash before: {:016x}", sim.state_hash(&world));

    for t in 0..o.ticks {
        while let Some(e) = edits.get(next_edit).filter(|e| e.tick <= t) {
            sim.emit(script::apply(&e.edit, &mut world));
            next_edit += 1;
        }
        sim.tick(&mut world, &registry);
        if let Some(p) = scripted_player.as_mut() {
            p.tick(t, &world);
            if o.print_every != 0 && t % o.print_every == 0 {
                println!("tick {t:5}: {}", p.line());
            }
        }
        let s = sim.stats();
        tick_ms.push(s.last_tick_ms);
        if o.print_every != 0 && t % o.print_every == 0 {
            let per: Vec<String> = s
                .subsystems
                .iter()
                .map(|x| format!("{} {:.3}", x.name, x.last_ms))
                .collect();
            println!(
                "tick {t:5}: {:7.3} ms (overhead {:.3}) active {:4} chunks, events {}/{} [{}]",
                s.last_tick_ms,
                s.last_overhead_ms,
                s.active_chunks,
                s.events_in,
                s.events_out,
                per.join(", ")
            );
        }
    }

    tick_ms.sort_by(f64::total_cmp);
    let mean = tick_ms.iter().sum::<f64>() / tick_ms.len().max(1) as f64;
    println!(
        "ticks: {} | tick ms: mean {:.4}, p50 {:.4}, p95 {:.4}, max {:.4}",
        o.ticks,
        mean,
        percentile(&tick_ms, 0.5),
        percentile(&tick_ms, 0.95),
        tick_ms.last().copied().unwrap_or(0.0)
    );
    for (name, line) in sim.summaries() {
        println!("{name}: {line}");
    }
    for (name, report) in sim.check_invariants(&world) {
        println!("INVARIANT VIOLATIONS in {name}:");
        for v in &report.violations {
            println!("  {v}");
        }
    }
    if let Some(h) = &hydro_handle {
        let s = h.stats();
        println!(
            "hydro: gpu {:?}, cpu {:?}, ledger exact: {}",
            h.gpu_timing(),
            h.cpu_timing(),
            s.ledger_ok
        );
    }
    if let Some(h) = &atmos_handle {
        let s = h.stats();
        println!(
            "atmos: gpu {:?}, cpu {:?}, awake tiles {}/{}, ledger exact: {}",
            h.gpu_timing(),
            h.cpu_timing(),
            s.awake_tiles,
            s.tiles,
            s.ledger_ok
        );
    }
    if let Some(p) = &scripted_player {
        println!("{}", p.summary());
    }
    println!("state hash: {:016x}", sim.state_hash(&world));
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .init();
    let opts = parse_args(std::env::args().skip(1))?;
    if let Some(n) = opts.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .context("cannot configure rayon")?;
    }
    run(&opts)
}
