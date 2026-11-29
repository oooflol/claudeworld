//! `--set m6_demo=1|2|3`: the scripted demos of milestone M6 (survival), each from one command
//! line (M6.md, task E): 1 = survival loop, 2 = sealed shelter, 3 = fire and cold.
//!
//! The play is the player script (`--player-script`, format in `cw_game::script`): this module
//! only **observes** it. It
//! - places the demo's woodpile (the one world edit: the generator has no trees, so there is no
//!   wood to make a tool or a fire from; see the M6 outcome of task E),
//! - writes a CSV time series (`<demo>.csv`: the player's needs, the air at its head, the
//!   inventory per material, the atmosphere's ledger, every `demo_sample_ticks` script ticks),
//! - takes the screenshots and notes the events (`shot` and `mark` lines of the script),
//! - counts the voxels of the world around the start per material at the start and at the end,
//!   and writes the books (`<demo>_books.txt`): world plus inventory per material, the atmosphere
//!   ledger, the water ledger with the player, and the element books of food,
//! - ends the run at the `end` line of the script or at `demo_end_s`.
//!
//! The names of materials appear in the placing of the woodpile and in the printing of the
//! books; no system reads them.
//!
//! Options (`--set key=value`): `demo_end_s` (script seconds, default 0 = the script's `end`),
//! `demo_sample_ticks` (CSV interval, default 20), `demo_shots` (0 = no screenshots),
//! `wood_x`, `wood_z`, `wood_n` (the woodpile: world metres of its corner on the ground and its
//! number of voxels, default 0 = none), `demo_perf_from_s`, `demo_perf_to_s` (a perf span in
//! script seconds). The output directory is `--demo-out`.

use crate::m5_demo::{DemoOutput, RenderRequest};
use crate::sim_atmos::AtmosTool;
use crate::sim_host::Events;
use crate::survival::{DemoNote, DemoSample, SharedPlayer};
use anyhow::{Context, Result};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::IVec3;
use cw_data::MaterialRegistry;
use cw_sim::{SimEvent, VoxelBox};
use cw_sim_atmos::AtmosLedger;
use cw_sim_atmos::units::MOLE_UNIT_MOL;
use cw_sim_hydro::{HydroHandle, HydroStats};
use cw_voxel::{Voxel, VoxelWorld};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;

/// `--set` key: which demo (1 = survival loop, 2 = sealed shelter, 3 = fire and cold).
pub const DEMO_KEY: &str = "m6_demo";
/// `--set` key: the script second at which the run ends (0 = at the script's `end`).
pub const END_KEY: &str = "demo_end_s";
/// `--set` key: script ticks between CSV rows.
pub const SAMPLE_KEY: &str = "demo_sample_ticks";
/// `--set` key: 0 = no screenshots.
pub const SHOTS_KEY: &str = "demo_shots";
/// `--set` keys: the woodpile, x and z in metres and the number of voxels.
pub const WOOD_X_KEY: &str = "wood_x";
/// See [`WOOD_X_KEY`].
pub const WOOD_Z_KEY: &str = "wood_z";
/// See [`WOOD_X_KEY`].
pub const WOOD_N_KEY: &str = "wood_n";
/// `--set` keys: a perf span, script seconds.
pub const PERF_FROM_KEY: &str = "demo_perf_from_s";
/// See [`PERF_FROM_KEY`].
pub const PERF_TO_KEY: &str = "demo_perf_to_s";
/// `--set` key: half the side in metres of the box (around the start) in which the voxels are
/// counted for the books (default 40; the box is 40 m high above and below the start).
pub const BOX_KEY: &str = "demo_box_m";

/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 9] = [
    DEMO_KEY,
    END_KEY,
    SAMPLE_KEY,
    SHOTS_KEY,
    WOOD_X_KEY,
    WOOD_Z_KEY,
    WOOD_N_KEY,
    PERF_FROM_KEY,
    PERF_TO_KEY,
];

/// Ticks per second of simulated time.
const TICKS_PER_S: f64 = 20.0;
/// Frames between a shot request and the capture (the image settles).
const SHOT_WAIT_FRAMES: u32 = 6;
/// Half the height in metres of the counting box.
const BOX_HALF_HEIGHT_M: f64 = 20.0;
/// Ticks the run goes on after the first death (the inventory+tools drops, the player respawns).
const AFTER_DEATH_TICKS: u64 = 400;
/// Edge in voxels of the woodpile.
const WOOD_EDGE_VOXELS: i32 = 5;

fn value(overrides: &[(String, f32)], key: &str) -> Option<f32> {
    overrides
        .iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| *v)
}

/// What a frame hands to the demo.
pub struct Ctx<'a, 'e> {
    /// The voxel world.
    pub world: &'a mut VoxelWorld,
    /// The materials.
    pub registry: &'a MaterialRegistry,
    /// The simulation (events).
    pub sim: &'a mut Events<'e>,
    /// The atmosphere, if there is one.
    pub atmos: Option<&'a AtmosTool>,
    /// The hydro, if it runs.
    pub hydro: Option<&'a HydroHandle>,
    /// The player.
    pub player: &'a SharedPlayer,
    /// Whether the world has streamed in.
    pub ready: bool,
    /// Height of the highest non-air voxel at world (x, z) in metres.
    pub ground_m: &'a dyn Fn(&VoxelWorld, f64, f64) -> f64,
}

/// Counts and totals at one moment, for the books.
#[derive(Clone, Debug)]
struct Books {
    script_tick: u64,
    /// Voxels per material (by name) in the loaded chunks of the counting box, and how many chunks.
    voxels: BTreeMap<String, u64>,
    chunks: BTreeMap<[i32; 3], ()>,
    ledger: Option<AtmosLedger>,
    fire: Option<cw_sim_atmos::fire::FireBooks>,
    hydro: Option<HydroStats>,
    sample: DemoSample,
    /// Woodpile voxels placed so far (mass made by the demo).
    wood_voxels: u64,
}

/// The scripted demo.
pub struct M6Demo {
    name: &'static str,
    out_dir: PathBuf,
    end_script_tick: Option<u64>,
    sample_ticks: u64,
    shots: bool,
    perf: Option<(u64, u64)>,
    perf_requested: bool,
    wood: Option<(f64, f64, u32)>,
    wood_voxels: u64,
    box_half_m: f64,
    t0_tick: Option<u64>,
    csv: Option<std::io::BufWriter<std::fs::File>>,
    next_sample: u64,
    shot_queue: std::collections::VecDeque<String>,
    shot_wait: u32,
    marks: Vec<(String, u64)>,
    books_start: Option<Books>,
    last_sample: Option<DemoSample>,
    material_names: Vec<String>,
    done: bool,
    ending: bool,
    script_held: bool,
    /// Script tick of the first death, if any: the run ends [`AFTER_DEATH_TICKS`] later.
    death_tick: Option<u64>,
}

/// Builds the demo from the `--set` overrides, if `m6_demo` is set.
pub fn from_overrides(
    overrides: &[(String, f32)],
    registry: &MaterialRegistry,
    out_dir: Option<&std::path::Path>,
) -> Result<Option<M6Demo>> {
    let Some(kind) = value(overrides, DEMO_KEY) else {
        return Ok(None);
    };
    let name = match kind as u32 {
        1 => "survival",
        2 => "shelter",
        3 => "cold",
        other => anyhow::bail!("m6_demo={other}: expected 1, 2 or 3"),
    };
    let out_dir = out_dir
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(format!("target/demo/m6/{name}")));
    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("cannot create {}", out_dir.display()))?;
    let secs = |k: &str| value(overrides, k).map(|s| (f64::from(s) * TICKS_PER_S) as u64);
    let wood_n = value(overrides, WOOD_N_KEY).unwrap_or(0.0) as u32;
    let wood = (wood_n > 0).then(|| {
        (
            f64::from(value(overrides, WOOD_X_KEY).unwrap_or(0.0)),
            f64::from(value(overrides, WOOD_Z_KEY).unwrap_or(0.0)),
            wood_n,
        )
    });
    let perf = match (secs(PERF_FROM_KEY), secs(PERF_TO_KEY)) {
        (Some(a), Some(b)) => Some((a, b)),
        _ => None,
    };
    Ok(Some(M6Demo {
        name,
        out_dir,
        end_script_tick: secs(END_KEY).filter(|&t| t > 0),
        sample_ticks: value(overrides, SAMPLE_KEY).map_or(20, |v| v.max(0.0) as u64),
        shots: value(overrides, SHOTS_KEY).is_none_or(|v| v >= 0.5),
        perf,
        perf_requested: false,
        wood,
        wood_voxels: 0,
        box_half_m: f64::from(value(overrides, BOX_KEY).unwrap_or(40.0)),
        t0_tick: None,
        csv: None,
        next_sample: 0,
        shot_queue: Default::default(),
        shot_wait: 0,
        marks: Vec::new(),
        books_start: None,
        last_sample: None,
        material_names: registry
            .iter()
            .filter(|(_, m)| m.phase != cw_data::Phase::Gas)
            .map(|(_, m)| m.name.clone())
            .collect(),
        done: false,
        ending: false,
        script_held: true,
        death_tick: None,
    }))
}

impl M6Demo {
    /// One frame of the demo (call after the simulation's ticks, before rendering).
    pub fn frame(&mut self, ctx: &mut Ctx<'_, '_>) -> DemoOutput {
        let mut out = DemoOutput::default();
        if self.done {
            out.exit = true;
            return out;
        }
        let sim_tick = ctx.sim.tick_index().0;
        let sample = ctx.player.demo_sample();
        if self.t0_tick.is_none() {
            // The script is held until the world has streamed in; then it starts.
            if !ctx.ready {
                return out;
            }
            if self.script_held {
                self.script_held = false;
                ctx.player.hold_script(false);
                return out;
            }
            if sample.script_tick == 0 {
                return out;
            }
            self.t0_tick = Some(sim_tick);
            self.place_wood(ctx);
            self.books_start = Some(self.take_books(ctx, &sample));
            tracing::info!(demo = self.name, sim_tick, "m6 demo starts");
            if let Some((a, b)) = self.perf {
                out.perf_span = Some((sim_tick + a, sim_tick + b));
                self.perf_requested = true;
            }
            let path = self.out_dir.join(format!("{}.csv", self.name));
            match std::fs::File::create(&path) {
                Ok(f) if self.sample_ticks > 0 => {
                    let mut w = std::io::BufWriter::new(f);
                    let _ = writeln!(w, "{}", self.csv_header());
                    self.csv = Some(w);
                }
                Ok(_) => {}
                Err(e) => tracing::error!("cannot create {}: {e}", path.display()),
            }
        }
        for note in ctx.player.take_notes() {
            match note {
                DemoNote::Shot(name, _) => {
                    if self.shots {
                        self.shot_queue.push_back(name);
                    }
                }
                DemoNote::Mark(name, tick) => {
                    tracing::info!(mark = %name, tick, "m6 demo: mark");
                    self.marks.push((name, tick));
                }
                DemoNote::End(_) => self.ending = true,
            }
        }
        // A shot: one request per frame, after a short wait.
        if self.shot_wait > 0 {
            self.shot_wait -= 1;
        } else if let Some(name) = self.shot_queue.pop_front() {
            out.render = Some(RenderRequest {
                path: self.out_dir.join(format!("{name}.png")),
            });
            self.shot_wait = SHOT_WAIT_FRAMES;
        }
        // The CSV.
        if self.sample_ticks > 0 && sample.script_tick >= self.next_sample {
            self.next_sample = sample.script_tick + self.sample_ticks;
            self.write_row(ctx, sim_tick, &sample);
        }
        if sample.deaths > 0 && self.death_tick.is_none() {
            self.death_tick = Some(sample.script_tick);
            tracing::info!(tick = sample.script_tick, "m6 demo: the player died");
        }
        self.ending |= self
            .death_tick
            .is_some_and(|t| sample.script_tick >= t + AFTER_DEATH_TICKS);
        self.last_sample = Some(sample.clone());
        let past_end = self
            .end_script_tick
            .is_some_and(|end| sample.script_tick >= end);
        if (self.ending || past_end) && self.shot_queue.is_empty() && self.shot_wait == 0 {
            self.finish(ctx, &sample);
            out.exit = true;
        }
        out
    }

    /// Places the woodpile: a block of oak on the ground at the configured corner.
    fn place_wood(&mut self, ctx: &mut Ctx<'_, '_>) {
        let Some((x, z, n)) = self.wood else {
            return;
        };
        let Some(oak) = ctx.registry.id_of("oak_wood") else {
            tracing::error!("m6 demo: no oak_wood in the materials");
            return;
        };
        let ground = (ctx.ground_m)(ctx.world, x, z);
        let base = IVec3::new(
            (x * 10.0).floor() as i32,
            (ground * 10.0).round() as i32,
            (z * 10.0).floor() as i32,
        );
        let mut placed = 0u32;
        'pile: for dy in 0..WOOD_EDGE_VOXELS {
            for dz in 0..WOOD_EDGE_VOXELS {
                for dx in 0..WOOD_EDGE_VOXELS {
                    if placed >= n {
                        break 'pile;
                    }
                    let p = VoxelPos(base + IVec3::new(dx, dy, dz));
                    if ctx.world.get(p).is_air() && ctx.world.set(p, Voxel::from_material(oak)) {
                        placed += 1;
                    }
                }
            }
        }
        ctx.sim.emit(SimEvent::VoxelsAdded {
            region: VoxelBox::new(
                VoxelPos(base - IVec3::ONE),
                VoxelPos(base + IVec3::splat(WOOD_EDGE_VOXELS + 1)),
            ),
        });
        self.wood_voxels = u64::from(placed);
        tracing::info!(
            placed,
            ?base,
            "m6 demo: woodpile placed (the generator has no trees)"
        );
    }

    fn csv_header(&self) -> String {
        let mut h = String::from(
            "t_s,sim_tick,x_m,y_m,z_m,health_hp,o2_store_l,core_c,water_kg,reserve_kg,bladder_kg,energy_mj,gut_g,\
             head_o2_kpa,head_o2_pct,head_co2_pct,head_temp_c,damage_hp_s,deaths,loose_kg,tools_kg,stash_kg,tool,craft,dig,\
             o2_taken_mol,co2_given_mol,heat_given_kj,drunk_kg,voided_kg,eaten_g,atmos_ledger_ok,atmos_checks,\
             fire_fuel_kg,fire_burnt_voxels",
        );
        for n in &self.material_names {
            let _ = write!(h, ",inv_{n}_kg");
        }
        h
    }

    fn write_row(&mut self, ctx: &Ctx<'_, '_>, sim_tick: u64, s: &DemoSample) {
        let Some(w) = self.csv.as_mut() else {
            return;
        };
        let t = s.script_tick as f64 / TICKS_PER_S;
        let (ledger_ok, checks) = ctx.atmos.map_or((1, 0), |a| {
            let l = a.handle.ledger();
            (u8::from(l.is_exact()), l.checks)
        });
        let fire = ctx.atmos.map(|a| a.handle.fire_summary().books);
        let tot = s.totals.unwrap_or_default();
        let kg = |w: u64| w as f64 / s.w_per_kg.max(1.0);
        let loose_mg: u64 = s.inventory_mg.iter().map(|(_, m)| m).sum();
        let mut row = format!(
            "{t:.2},{sim_tick},{:.3},{:.3},{:.3},{:.2},{:.4},{:.3},{:.4},{:.4},{:.4},{:.5},{:.2},\
             {:.3},{:.4},{:.4},{:.2},{:.3},{},{:.3},{:.3},{:.3},{},{},{},\
             {:.6},{:.6},{:.3},{:.4},{:.4},{:.2},{ledger_ok},{checks},{:.4},{}",
            s.feet_m[0],
            s.feet_m[1],
            s.feet_m[2],
            s.health_hp,
            s.o2_store_l,
            s.core_k - 273.15,
            s.water_kg,
            s.reserve_kg,
            s.bladder_kg,
            s.energy_mj,
            s.gut_g,
            s.head_o2_kpa,
            s.head_o2_pct,
            s.head_co2_pct,
            s.head_temperature_k - 273.15,
            s.damage_hp_per_s,
            s.deaths,
            loose_mg as f64 * 1.0e-6,
            s.tool_mg as f64 * 1.0e-6,
            s.stash_mg as f64 * 1.0e-6,
            s.tool,
            s.craft.clone().unwrap_or_default(),
            s.dig,
            tot.o2_taken_umol as f64 * 1.0e-6,
            tot.co2_given_umol as f64 * 1.0e-6,
            tot.heat_given_mj as f64 * 1.0e-6,
            kg(tot.drunk_w),
            kg(tot.voided_w),
            tot.eaten_mg as f64 * 1.0e-3,
            fire.as_ref().map_or(0.0, |f| f.fuel_kg),
            fire.as_ref().map_or(0, |f| f.burnt_voxels),
        );
        for n in &self.material_names {
            let mg = s
                .inventory_mg
                .iter()
                .find(|(m, _)| m == n)
                .map_or(0, |(_, mg)| *mg);
            let _ = write!(row, ",{:.4}", mg as f64 * 1.0e-6);
        }
        let _ = writeln!(w, "{row}");
    }

    /// The loaded chunks of the counting box around `centre`.
    fn count_box(&self, centre: [f64; 3]) -> (IVec3, IVec3) {
        let chunk_m = 3.2;
        let lo = IVec3::new(
            ((centre[0] - self.box_half_m) / chunk_m).floor() as i32,
            ((centre[1] - BOX_HALF_HEIGHT_M) / chunk_m).floor() as i32,
            ((centre[2] - self.box_half_m) / chunk_m).floor() as i32,
        );
        let hi = IVec3::new(
            ((centre[0] + self.box_half_m) / chunk_m).ceil() as i32,
            ((centre[1] + BOX_HALF_HEIGHT_M) / chunk_m).ceil() as i32,
            ((centre[2] + self.box_half_m) / chunk_m).ceil() as i32,
        );
        (lo, hi)
    }

    fn take_books(&self, ctx: &Ctx<'_, '_>, sample: &DemoSample) -> Books {
        let centre = self
            .books_start
            .as_ref()
            .map_or(sample.feet_m, |b| b.sample.feet_m);
        let (lo, hi) = self.count_box(centre);
        let mut voxels: BTreeMap<String, u64> = BTreeMap::new();
        let mut chunks = BTreeMap::new();
        let only: Option<&BTreeMap<[i32; 3], ()>> = self.books_start.as_ref().map(|b| &b.chunks);
        let mut by_id: BTreeMap<usize, u64> = BTreeMap::new();
        for cz in lo.z..hi.z {
            for cy in lo.y..hi.y {
                for cx in lo.x..hi.x {
                    if only.is_some_and(|o| !o.contains_key(&[cx, cy, cz]))
                        || !ctx.world.is_loaded(ChunkPos::new(cx, cy, cz))
                    {
                        continue;
                    }
                    chunks.insert([cx, cy, cz], ());
                    let base = IVec3::new(cx, cy, cz) * 32;
                    for z in 0..32 {
                        for y in 0..32 {
                            for x in 0..32 {
                                let m = ctx
                                    .world
                                    .get(VoxelPos(base + IVec3::new(x, y, z)))
                                    .material();
                                if !ctx
                                    .registry
                                    .get(m)
                                    .is_some_and(|d| d.phase == cw_data::Phase::Gas)
                                {
                                    *by_id.entry(m.index()).or_default() += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (id, n) in by_id {
            let name = ctx
                .registry
                .iter()
                .find(|(mid, _)| mid.index() == id)
                .map_or_else(|| format!("#{id}"), |(_, m)| m.name.clone());
            voxels.insert(name, n);
        }
        Books {
            script_tick: sample.script_tick,
            voxels,
            chunks,
            ledger: ctx.atmos.map(|a| a.handle.ledger()),
            fire: ctx.atmos.map(|a| a.handle.fire_summary().books),
            hydro: ctx.hydro.map(HydroHandle::stats),
            sample: sample.clone(),
            wood_voxels: self.wood_voxels,
        }
    }

    fn finish(&mut self, ctx: &mut Ctx<'_, '_>, sample: &DemoSample) {
        self.done = true;
        let end = self.take_books(ctx, sample);
        let start = self.books_start.clone().unwrap_or_else(|| end.clone());
        let text = self.books_text(ctx, &start, &end);
        let path = self.out_dir.join(format!("{}_books.txt", self.name));
        if let Err(e) = std::fs::write(&path, &text) {
            tracing::error!("cannot write {}: {e}", path.display());
        }
        for line in text.lines() {
            tracing::info!("books: {line}");
        }
        let marks: String = self
            .marks
            .iter()
            .map(|(n, t)| format!("{n}={:.1}", *t as f64 / TICKS_PER_S))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = std::fs::write(
            self.out_dir.join(format!("{}_marks.txt", self.name)),
            &marks,
        );
        tracing::info!(marks, perf_span = self.perf_requested, "m6 demo finished");
    }

    #[allow(clippy::too_many_lines)]
    fn books_text(&self, ctx: &Ctx<'_, '_>, a: &Books, b: &Books) -> String {
        let mut o = String::new();
        let secs = (b.script_tick.saturating_sub(a.script_tick)) as f64 / TICKS_PER_S;
        let _ = writeln!(
            o,
            "M6 demo `{}`: books from script tick {} to {} ({secs:.0} s simulated, {} chunks counted)",
            self.name,
            a.script_tick,
            b.script_tick,
            b.chunks.len()
        );
        let reg = ctx.registry;
        // World plus inventory per material.
        let _ = writeln!(
            o,
            "\nMaterial ledger: voxels x voxel mass (world, counting box) + inventory + tool parts + stash, per material, kg"
        );
        let _ = writeln!(
            o,
            "{:>12} {:>10} {:>10} {:>12} {:>12} {:>12} {:>12}",
            "material", "voxels d", "world d", "inventory+tools d", "woodpile", "sum", "of start"
        );
        let mut names: Vec<&String> = a.voxels.keys().chain(b.voxels.keys()).collect();
        names.sort();
        names.dedup();
        let inv = |s: &DemoSample, n: &str| {
            s.total_mg
                .iter()
                .find(|(m, _)| m == n)
                .map_or(0u64, |(_, mg)| *mg)
        };
        for n in names {
            let Some(id) = reg.id_of(n) else { continue };
            let vm = reg.voxel_mass_mg(id) as f64;
            let dv = *b.voxels.get(n).unwrap_or(&0) as f64 - *a.voxels.get(n).unwrap_or(&0) as f64;
            let world_d = dv * vm * 1.0e-6;
            let inv_d = (inv(&b.sample, n) as f64 - inv(&a.sample, n) as f64) * 1.0e-6;
            let wood = if n == "oak_wood" {
                (b.wood_voxels - a.wood_voxels) as f64 * vm * 1.0e-6
            } else {
                0.0
            };
            // The stash holds the dropped remainder of a death; it is not split by material in
            // the sample, so it is shown in total below.
            let start_mass = *a.voxels.get(n).unwrap_or(&0) as f64 * vm * 1.0e-6;
            let sum = world_d + inv_d - wood;
            let _ = writeln!(
                o,
                "{n:>12} {dv:>10.0} {world_d:>10.2} {inv_d:>12.2} {wood:>12.2} {sum:>12.3} {:>12.2e}",
                if start_mass > 0.0 {
                    sum / start_mass
                } else {
                    0.0
                }
            );
        }
        let _ = writeln!(
            o,
            "(`sum` = world d + inventory+tools d - woodpile made by the demo; it is zero for a material that only the player moves. \
             Fire turns oak into ash and gas; erosion and the granular sim move soil across the box edge.)"
        );
        let _ = writeln!(
            o,
            "stashes: {:.3} kg at the start, {:.3} kg at the end (not waste), waste piles {:.3} kg; tools hold {:.3} kg",
            a.sample.stash_mg as f64 * 1.0e-6,
            b.sample.stash_mg as f64 * 1.0e-6,
            b.sample.waste_mg as f64 * 1.0e-6,
            b.sample.tool_mg as f64 * 1.0e-6
        );
        // Atmosphere ledger.
        if let (Some(la), Some(lb)) = (&a.ledger, &b.ledger) {
            let _ = writeln!(
                o,
                "\natmosphere ledger: {} ({} checks, {} violations)",
                if lb.is_exact() { "EXACT" } else { "BROKEN" },
                lb.checks,
                lb.violations.len()
            );
            for v in lb.violations.iter().take(10) {
                let _ = writeln!(o, "  violation: {v}");
            }
            if let Some(atmos) = ctx.atmos {
                let (tables, _) = atmos.probe_tables();
                let mol = |u: u64| u as f64 * MOLE_UNIT_MOL;
                let _ = writeln!(
                    o,
                    "gas, mol per species: window+store delta, imported - exported (source terms and border), and the player's totals"
                );
                for i in 0..tables.count.min(8) {
                    let w = |l: &AtmosLedger| mol(l.window[i] + l.store[i]);
                    let delta = w(lb) - w(la);
                    let net = (mol(lb.imported[i]) - mol(la.imported[i]))
                        - (mol(lb.exported[i]) - mol(la.exported[i]));
                    let _ = writeln!(
                        o,
                        "{:>6} delta {delta:>14.4}  imported - exported {net:>14.4}",
                        tables.names[i]
                    );
                }
            }
        }
        // The player's air and water books.
        let (ta, tb) = (
            a.sample.totals.unwrap_or_default(),
            b.sample.totals.unwrap_or_default(),
        );
        let d = |x: u64, y: u64| y as f64 - x as f64;
        let _ = writeln!(o, "\nplayer's books (needs totals, over the run):");
        let _ = writeln!(
            o,
            "O2 burnt {:.6} mol, taken from the air {:.6} mol (store change {:+.6} mol), CO2 produced {:.6} mol, given to the air {:.6} mol (owed {:.6} mol), RQ {:.4}",
            d(ta.o2_burnt_umol, tb.o2_burnt_umol) * 1e-6,
            d(ta.o2_taken_umol, tb.o2_taken_umol) * 1e-6,
            (b.sample.o2_store_l - a.sample.o2_store_l) / 22.414,
            d(ta.co2_produced_umol, tb.co2_produced_umol) * 1e-6,
            d(ta.co2_given_umol, tb.co2_given_umol) * 1e-6,
            (d(ta.co2_produced_umol, tb.co2_produced_umol)
                - d(ta.co2_given_umol, tb.co2_given_umol))
                * 1e-6,
            d(ta.co2_produced_umol, tb.co2_produced_umol)
                / d(ta.o2_burnt_umol, tb.o2_burnt_umol).max(1.0)
        );
        let _ = writeln!(
            o,
            "food: eaten {:.1} g, burnt from the gut {:.1} g, absorbed {:.1} g, energy drawn from the gut {:.1} kJ and from the store {:.1} kJ; H2O made by burning {:.6} mol; reserve burnt {:.1} g",
            d(ta.eaten_mg, tb.eaten_mg) * 1e-3,
            d(ta.gut_burnt_mg, tb.gut_burnt_mg) * 1e-3,
            d(ta.absorbed_mg, tb.absorbed_mg) * 1e-3,
            d(ta.gut_energy_j, tb.gut_energy_j) * 1e-3,
            d(ta.reserve_energy_j, tb.reserve_energy_j) * 1e-3,
            d(ta.h2o_umol, tb.h2o_umol) * 1e-6,
            d(ta.reserve_burnt_mg, tb.reserve_burnt_mg) * 1e-3,
        );
        let kgw = |x: u64, y: u64| d(x, y) / b.sample.w_per_kg.max(1.0);
        let _ = writeln!(
            o,
            "water, kg: drunk {:.4}, voided (urine to the world) {:.4}, vapour to the air {:.4}, game-time rest as liquid {:.4}, created at respawns {:.4}, discarded {:.4}; body now {:.4} kg (start {:.4} kg)",
            kgw(ta.drunk_w, tb.drunk_w),
            kgw(ta.voided_w, tb.voided_w),
            kgw(ta.vapour_produced_w, tb.vapour_produced_w),
            kgw(ta.time_scale_liquid_w, tb.time_scale_liquid_w),
            kgw(ta.created_w, tb.created_w),
            kgw(ta.discarded_water_w, tb.discarded_water_w),
            b.sample.water_kg,
            a.sample.water_kg
        );
        let _ = writeln!(
            o,
            "heat given to the air {:.1} kJ; discarded: CO2 {} umol, vapour {} W, heat {} mJ",
            d(
                ta.heat_given_mj.max(0) as u64,
                tb.heat_given_mj.max(0) as u64
            ) * 1e-6,
            tb.discarded_co2_umol,
            tb.discarded_vapour_w,
            tb.discarded_heat_mj
        );
        if let Some(h) = &b.hydro {
            let _ = writeln!(
                o,
                "\nhydro ledger: {} (surface {:.3} m3, soil {:.3} m3, store {:.3} m3, rain {:.3}, evaporated {:.3}, drained {:.3}, boundary out {:.3}, inflow {:.3} m3){}",
                if h.ledger_ok { "OK" } else { "BROKEN" },
                h.surface_m3,
                h.soil_m3,
                h.store_m3,
                h.rain_m3,
                h.evaporated_m3,
                h.drained_m3,
                h.boundary_out_m3,
                h.inflow_m3,
                h.violation
                    .as_deref()
                    .map_or(String::new(), |v| format!(": {v}"))
            );
        }
        if let (Some(fa), Some(fb)) = (&a.fire, &b.fire) {
            let _ = writeln!(
                o,
                "fire: fuel burnt {:.3} kg, {} voxels used up, {} ignitions, heat {:.2} MJ",
                fb.fuel_kg - fa.fuel_kg,
                fb.burnt_voxels - fa.burnt_voxels,
                fb.ignitions - fa.ignitions,
                (fb.heat_j - fa.heat_j) * 1e-6
            );
        }
        let _ = writeln!(
            o,
            "\nplayer at the end: health {:.1} hp, deaths {}, core {:.2} C, water {:.3} kg, energy {:.4} MJ, gut {:.1} g, O2 store {:.3} L",
            b.sample.health_hp,
            b.sample.deaths,
            b.sample.core_k - 273.15,
            b.sample.water_kg,
            b.sample.energy_mj,
            b.sample.gut_g,
            b.sample.o2_store_l
        );
        o
    }
}
