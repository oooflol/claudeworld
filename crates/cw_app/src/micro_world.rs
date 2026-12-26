//! Placed micro-components in the app (R8 Stage 1): owns the `cw_sim_industry`
//! [`MicroDeviceWorld`], places what the workbench compiled on the surface under the crosshair,
//! wires the devices to the industry's running turbines (power taps, booked by the industry),
//! hands them to the smooth renderer (meshes, glow, point lights), flashes a spark when a fuse
//! blows and keeps `micro_devices.ron` in the world directory. The wires between them
//! (`crate::micro_wiring` strings them) are drawn, saved and given back here too.

use crate::audio::Cue;
use crate::camera::FlyCamera;
use crate::sim_industry::IndustryTool;
use cw_audio::SfxKind;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, Vec3};
use cw_data::{MaterialRegistry, MicroShape, Phase};
use cw_render::PointLight;
use cw_render_smooth::{MaterialGlow, MicroDeviceInstance, MicroDeviceMesh, WireMeshes, WireSpan};
use cw_sim_industry::{
    BenchSupply, Blueprint, CompiledBlackBox, DEFAULT_DEVICE_SCALE_M, DevicePose, Feed,
    MicroDeviceWorld, MicroGrid, MicroMesh, MicroWorldSave, Pin, PinRef, REFERENCE_AMBIENT_K,
    WireStock, bake_micro_mesh, compile_blackbox, knife_switch,
};
use cw_ui::WorkbenchPlaced;
use cw_voxel::{UnloadedPolicy, VoxelWorld};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// `--set` key: 1 places a lit micro-lamp and a glowing fuse heater (60 s warmed up, on the
/// bench battery) on the ground ahead of the camera at start, for screenshots; 2 places them
/// cold and switched off (to see their materials in daylight).
pub const PLACE_DEMO_KEY: &str = "place_micro_demo";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 1] = [PLACE_DEMO_KEY];
/// Opens and closes the Micro-Voxel Workbench window (mouse grabbed).
pub const WORKBENCH_KEY: winit::keyboard::KeyCode = winit::keyboard::KeyCode::KeyM;
/// The save next to the world's other files.
pub const SAVE_FILE: &str = "micro_devices.ron";
/// Demo supplies: the lamp near full glow, the heater cherry red (its 20 mOhm battery limits
/// the current below the fuse's 855 A).
pub const DEMO_LAMP_V: f64 = 12.0;
const DEMO_HEATER_V: f64 = 16.0;
/// Simulated warm-up of the demo devices, s.
const DEMO_WARM_S: f64 = 60.0;
/// Where the demo devices stand: ahead of the eye (m) and to its side (m).
pub const DEMO_AHEAD_M: f64 = 1.3;
const DEMO_SIDE_M: f64 = 0.36;
/// How long the spark of a blown fuse lasts, s.
const SPARK_S: f32 = 0.35;

/// A terminal fed by a turbine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedPoint {
    /// The generator.
    pub generator: u64,
    /// The terminal, world metres.
    pub pin_m: DVec3,
    /// Height of the ground there, m.
    pub ground_m: f64,
}

/// The placed devices of the app.
pub struct MicroWorldTool {
    world: MicroDeviceWorld,
    registry: Arc<MaterialRegistry>,
    /// Drawable meshes by grid content hash.
    meshes: BTreeMap<u64, Arc<MicroDeviceMesh>>,
    save_path: Option<PathBuf>,
    dirty: bool,
    demo_pending: bool,
    /// The demo devices start switched off and cold.
    demo_cold: bool,
    /// Sparks of fuses that just blew: where, and their age (s).
    sparks: Vec<(DVec3, f32)>,
    /// What wires are made of (`None`: the registry has no conductor).
    stock: Option<WireStock>,
    wire_meshes: WireMeshes,
    /// The wire being strung.
    pub preview: Option<WireSpan>,
    /// Metal of wires taken off, mg, until it is fetched.
    salvage_mg: u64,
    /// The closed and the open knife switch: a device of the first grid is drawn as the second
    /// while it is open.
    switch_grids: Option<(u64, u64, Arc<MicroDeviceMesh>)>,
    /// The grids of the blueprints that open of their own heat, and where they do, K.
    trip_grids: BTreeMap<u64, f32>,
    /// What there is to hear of the devices, their sculpting and wiring, until the app plays it.
    pub cues: Vec<Cue>,
    /// Last placement or fuse message, for the panel.
    pub status: String,
}

impl MicroWorldTool {
    /// The devices saved in `dir` (none without a directory or a save), and the demo the
    /// `--set` overrides ask for.
    pub fn new(
        registry: Arc<MaterialRegistry>,
        dir: Option<&Path>,
        overrides: &[(String, f32)],
    ) -> Self {
        let ambient = REFERENCE_AMBIENT_K as f32;
        let save_path = dir.map(|d| d.join(SAVE_FILE));
        let mut status = String::new();
        let world = save_path
            .as_deref()
            .filter(|p| p.exists())
            .and_then(|p| match load(p, &registry, ambient) {
                Ok(w) => {
                    tracing::info!(devices = w.devices().len(), path = %p.display(), "micro-devices loaded");
                    Some(w)
                }
                Err(e) => {
                    tracing::error!("cannot load {}: {e:#}", p.display());
                    status = format!("save not loaded: {e}");
                    None
                }
            })
            .unwrap_or_else(|| MicroDeviceWorld::new(ambient));
        let demo_value = crate::sim_hydro::override_value(overrides, PLACE_DEMO_KEY).unwrap_or(0.0);
        let demo = demo_value >= 0.5;
        let stock = WireStock::from_registry(&registry).ok();
        let switch_grids = switch_grids(&registry);
        let trip_grids = trip_grids(&registry);
        Self {
            world,
            registry,
            meshes: BTreeMap::new(),
            save_path,
            dirty: false,
            demo_pending: demo,
            demo_cold: demo_value >= 1.5,
            sparks: Vec::new(),
            stock,
            wire_meshes: WireMeshes::default(),
            preview: None,
            salvage_mg: 0,
            switch_grids,
            trip_grids,
            cues: Vec::new(),
            status,
        }
    }

    /// The devices.
    pub fn world(&self) -> &MicroDeviceWorld {
        &self.world
    }

    /// Places a compiled component at `pose` on `supply`; returns its id. One built from a
    /// blueprint with a trip point gets it.
    pub fn place(
        &mut self,
        part: (Arc<MicroGrid>, Arc<CompiledBlackBox>, Arc<MicroMesh>),
        pose: DevicePose,
        supply: BenchSupply,
    ) -> u32 {
        let (grid, compiled, mesh) = part;
        let id = self.world.place(grid, compiled, mesh, pose, supply);
        self.set_trip(id);
        self.dirty = true;
        tracing::info!(id, pos = ?pose.pos_m, "micro-device placed");
        id
    }

    /// Swaps the component of device `id` (its supply and switch stay, its trip point follows the
    /// new grid).
    pub fn replace(
        &mut self,
        id: u32,
        part: (Arc<MicroGrid>, Arc<CompiledBlackBox>, Arc<MicroMesh>),
        pose: DevicePose,
    ) -> bool {
        self.dirty = true;
        let replaced = self.world.replace(id, part, pose);
        self.set_trip(id);
        replaced
    }

    /// Gives device `id` the trip point of the blueprint its grid is.
    fn set_trip(&mut self, id: u32) {
        if let Some(d) = self.world.device_mut(id) {
            d.trip_temp_k = self.trip_grids.get(&d.grid.content_hash()).copied();
        }
    }

    /// Takes device `id` and its wires out of the world.
    pub fn remove(&mut self, id: u32) {
        self.disconnect(id);
        self.dirty |= self.world.remove(id);
    }

    /// What wires are made of.
    pub fn wire_stock(&self) -> Option<&WireStock> {
        self.stock.as_ref()
    }

    /// Joins two terminals with a wire.
    pub fn connect(&mut self, from: PinRef, to: PinRef) -> Result<(), String> {
        let stock = self.stock.as_ref().ok_or("there is no metal for wires")?;
        let wire = self.world.connect(from, to, stock);
        let wire = wire.map_err(|e| e.to_string())?;
        self.dirty = true;
        tracing::info!(?wire, "wire strung");
        Ok(())
    }

    /// Takes the wires off device `id`; returns how many. Their metal waits in
    /// [`MicroWorldTool::take_salvage`].
    pub fn disconnect(&mut self, id: u32) -> usize {
        let off = self.world.disconnect(id);
        if let Some(stock) = &self.stock {
            self.salvage_mg += off.iter().map(|w| stock.mass_mg(w.length_m)).sum::<u64>();
        }
        self.dirty |= !off.is_empty();
        off.len()
    }

    /// The metal of the wires taken off since the last call.
    pub fn take_salvage(&mut self) -> Vec<crate::micro_sculpt::Mass> {
        let mg = std::mem::take(&mut self.salvage_mg);
        let stock = self.stock.as_ref().filter(|_| mg > 0);
        stock.map(|s| (s.material, mg)).into_iter().collect()
    }

    /// Whether `device` is one of the knife switches, open or closed.
    pub fn is_switch(&self, device: &cw_sim_industry::PlacedMicroDevice) -> bool {
        let hash = device.grid.content_hash();
        (self.switch_grids.as_ref())
            .is_some_and(|(closed, open, _)| [*closed, *open].contains(&hash))
    }

    /// Flips device `id` as a switch; returns whether it is closed now. Closing it in a circuit
    /// switches the circuit on as well: a closed switch in one that has no supply is not "on".
    pub fn flip(&mut self, id: u32) -> bool {
        let wired = self.world.wires_on(id).next().is_some();
        let Some(d) = self.world.device_mut(id) else {
            return false;
        };
        let off = d.switch_open || (wired && d.reading().feed == Feed::None);
        d.switch_open = !off;
        self.dirty = true;
        if off && wired {
            self.set_power(id, true);
        }
        off
    }

    /// Switches device `id`; switching on turns the bench battery on as well, for devices no
    /// turbine reaches.
    pub fn set_power(&mut self, id: u32, on: bool) {
        if let Some(d) = self.world.device_mut(id) {
            d.powered = on;
            self.world.bench_on |= on;
            self.dirty = true;
        }
    }

    /// Changes the supply of device `id`.
    pub fn set_supply(&mut self, id: u32, supply: BenchSupply) {
        if let Some(d) = self.world.device_mut(id) {
            d.supply_v = supply.emf_v as f32;
            d.source_r_ohm = supply.source_resistance_ohm as f32;
            self.dirty = true;
        }
    }

    /// Runs the devices for a minute on the bench battery (scripted scenes start warm).
    pub fn warm_up(&mut self) {
        let steps = (DEMO_WARM_S / f64::from(cw_sim_industry::MAX_DEVICE_STEP_S)).ceil() as usize;
        for _ in 0..steps {
            self.world.step(&[], cw_sim_industry::MAX_DEVICE_STEP_S);
        }
    }

    /// Places `part` on the surface under the crosshair, facing the camera.
    pub fn place_at_crosshair(
        &mut self,
        world: &VoxelWorld,
        camera: &FlyCamera,
        part: (Arc<MicroGrid>, Arc<CompiledBlackBox>, Arc<MicroMesh>),
        supply: BenchSupply,
    ) {
        let fwd = camera.forward();
        let hit = crate::editing::pick(
            world,
            &self.registry,
            camera.position_m,
            fwd,
            UnloadedPolicy::Hit,
        );
        let Some(hit) = hit.filter(|h| world.is_loaded(h.voxel.chunk())) else {
            self.status = "nothing to place on under the crosshair".into();
            return;
        };
        let at = camera.position_m + fwd.as_dvec3() * f64::from(hit.distance_m);
        let ground = support_top_m(world, &self.registry, at.x, at.z, hit.previous.0.y + 1);
        let Some(y) = ground else {
            self.status = "no ground under the crosshair".into();
            return;
        };
        let pose = DevicePose {
            pos_m: DVec3::new(at.x, y, at.z),
            yaw_rad: facing_yaw(fwd),
            scale_m: DEFAULT_DEVICE_SCALE_M,
        };
        let id = self.place(part, pose, supply);
        self.status = format!("placed device {id}");
    }

    /// Places the `--set place_micro_demo=1` devices once the ground ahead of the camera is
    /// there.
    pub fn place_demo(&mut self, world: &VoxelWorld, camera: &FlyCamera) {
        if !self.demo_pending {
            return;
        }
        let fwd = camera.forward();
        let ahead = DVec3::new(f64::from(fwd.x), 0.0, f64::from(fwd.z)).normalize_or(DVec3::Z);
        let side = DVec3::new(ahead.z, 0.0, -ahead.x);
        let top = (camera.position_m.y / f64::from(VOXEL_SIZE_M)).floor() as i32 + 2;
        let spots = [
            (Blueprint::MicroLamp, DEMO_LAMP_V, -DEMO_SIDE_M),
            (Blueprint::FuseHeater, DEMO_HEATER_V, DEMO_SIDE_M),
        ];
        let mut placed = Vec::new();
        for (bp, volts, side_m) in spots {
            let p = camera.position_m + ahead * DEMO_AHEAD_M + side * side_m;
            let Some(y) = support_top_m(world, &self.registry, p.x, p.z, top) else {
                return;
            };
            placed.push((bp, volts, DVec3::new(p.x, y, p.z)));
        }
        self.demo_pending = false;
        for (bp, volts, pos_m) in placed {
            let part = match build_part(bp, &self.registry) {
                Ok(p) => p,
                Err(e) => {
                    tracing::error!("demo device: {e}");
                    continue;
                }
            };
            let pose = DevicePose {
                pos_m,
                yaw_rad: facing_yaw(fwd),
                scale_m: DEFAULT_DEVICE_SCALE_M,
            };
            self.place(
                part,
                pose,
                BenchSupply {
                    emf_v: volts,
                    source_resistance_ohm: cw_sim_industry::DEFAULT_SOURCE_RESISTANCE_OHM,
                },
            );
        }
        self.world.bench_on = true;
        if self.demo_cold {
            self.world.set_powered_all(false);
            self.dirty = false;
            return;
        }
        self.warm_up();
        self.dirty = false;
    }

    /// Runs the devices for `dt_s` on the industry's turbines (or the bench battery) and asks
    /// the turbines' taps for what they want next.
    pub fn step(&mut self, industry: Option<&IndustryTool>, dt_s: f64) {
        if self.world.devices().is_empty() && self.sparks.is_empty() {
            return;
        }
        let generators = industry.map(IndustryTool::generators).unwrap_or_default();
        let taps = self.world.step(&generators, dt_s as f32);
        if let Some(industry) = industry {
            industry.set_power_taps(&taps);
        }
        for d in self.world.devices() {
            if d.reading().just_blew {
                let top = d.pose.pos_m + DVec3::Y * f64::from(d.pose.scale_m * 0.5);
                self.sparks.push((top, 0.0));
                self.cues.push(Cue::at(SfxKind::FusePop, top));
                self.status = format!("device {}: FUSE BLOWN", d.id);
                tracing::info!(id = d.id, "micro-device fuse blew");
                self.dirty = true;
            }
        }
        let dt = dt_s.max(0.0) as f32;
        for s in &mut self.sparks {
            s.1 += dt;
        }
        self.sparks.retain(|s| s.1 < SPARK_S);
    }

    /// What the renderer draws this frame.
    pub fn instances(&mut self) -> Vec<MicroDeviceInstance> {
        let mut out = Vec::with_capacity(self.world.devices().len());
        for d in self.world.devices() {
            let key = d.grid.content_hash();
            let lever_up = (self.switch_grids.as_ref())
                .filter(|(closed, open, _)| d.switch_open && [*closed, *open].contains(&key));
            let mesh = lever_up.map(|(_, _, mesh)| Arc::clone(mesh));
            let mesh = mesh.unwrap_or_else(|| {
                Arc::clone(self.meshes.entry(key).or_insert_with(|| {
                    Arc::new(drawable_mesh(key, &d.mesh, d.grid.cell_m(), &self.registry))
                }))
            });
            let r = d.reading();
            out.push(MicroDeviceInstance {
                id: d.id,
                pos_m: d.pose.pos_m,
                yaw_rad: d.pose.yaw_rad,
                scale_m: d.pose.scale_m,
                mesh,
                glow: d
                    .material_temperatures()
                    .into_iter()
                    .map(|(material, t, eps)| MaterialGlow {
                        material,
                        temp_k: t as f32,
                        emissivity: eps as f32,
                    })
                    .collect(),
                lumens: r.light_lm as f32,
                blown: d.state().blown,
            });
        }
        let live: Vec<u64> = self
            .world
            .devices()
            .iter()
            .map(|d| d.grid.content_hash())
            .collect();
        self.meshes.retain(|k, _| live.contains(k));
        let spans: Vec<WireSpan> = self.wire_spans().chain(self.preview).collect();
        self.wire_meshes.append(&spans, &self.registry, &mut out);
        out
    }

    /// Where the turbines' supply comes in: one terminal per circuit that runs on one now.
    pub fn feed_points(&self) -> Vec<FeedPoint> {
        // Every device stands for the circuit under the lowest id wired to it.
        let mut circuit: BTreeMap<u32, u32> =
            self.world.devices().iter().map(|d| (d.id, d.id)).collect();
        for _ in 0..circuit.len() {
            let mut changed = false;
            for w in self.world.wires() {
                let ends = [w.from.device, w.to.device];
                let Some(low) = ends.iter().filter_map(|d| circuit.get(d)).min().copied() else {
                    continue;
                };
                for d in ends {
                    changed |= circuit.insert(d, low) != Some(low);
                }
            }
            if !changed {
                break;
            }
        }
        let first = |d: &&cw_sim_industry::PlacedMicroDevice| circuit.get(&d.id) == Some(&d.id);
        (self.world.devices().iter().filter(first))
            .filter_map(|d| {
                let Feed::Generator(generator) = d.reading().feed else {
                    return None;
                };
                let taken = |p: &Pin| {
                    let at = PinRef {
                        device: d.id,
                        pin: *p,
                    };
                    self.world
                        .wires()
                        .iter()
                        .any(|w| w.from == at || w.to == at)
                };
                let pin = Pin::BOTH.into_iter().find(|p| !taken(p)).unwrap_or(Pin::A);
                Some(FeedPoint {
                    generator,
                    pin_m: d.pin_position_m(pin)?,
                    ground_m: d.pose.pos_m.y,
                })
            })
            .collect()
    }

    fn wire_spans(&self) -> impl Iterator<Item = WireSpan> {
        let end = |p: PinRef| {
            let d = self.world.device(p.device)?;
            // A terminal that was carved away leaves its wire on the foot of the device.
            let at = d.pin_position_m(p.pin).unwrap_or(d.pose.pos_m);
            Some((at, d.pose.pos_m.y))
        };
        (self.world.wires().iter().zip(self.world.wire_readings())).filter_map(move |(w, r)| {
            let (a, b) = (end(w.from)?, end(w.to)?);
            Some(WireSpan {
                id: w.id.0,
                ends_m: [a.0, b.0],
                ground_m: [a.1, b.1],
                length_m: w.length_m,
                material: self.stock.as_ref()?.material,
                temp_k: r.temp_k as f32,
            })
        })
    }

    /// The flashes of fuses that just blew: a bright blue-white point light fading in
    /// [`SPARK_S`].
    pub fn append_lights(&self, out: &mut Vec<PointLight>) {
        for (pos, age) in &self.sparks {
            let fade = (1.0 - age / SPARK_S).clamp(0.0, 1.0);
            out.push(PointLight {
                position_m: pos.to_array(),
                radius_m: 6.0,
                color: [0.75, 0.85, 1.0],
                intensity: 8.0 * fade * fade,
                flicker: 1.0,
            });
        }
    }

    /// The readout rows of the workbench window.
    pub fn rows(&self) -> Vec<WorkbenchPlaced> {
        self.world
            .devices()
            .iter()
            .map(|d| {
                let r = d.reading();
                WorkbenchPlaced {
                    id: d.id,
                    feed: match r.feed {
                        Feed::None if d.state().blown => "blown".into(),
                        _ if d.switch_open => "switch open".into(),
                        Feed::None if !d.powered => "off".into(),
                        Feed::None => "no supply".into(),
                        Feed::Bench => format!("bench {:.1} V", d.supply_v),
                        Feed::Generator(g) => format!("turbine #{g}"),
                    },
                    current_a: r.current_a,
                    power_w: r.power_w,
                    light_lm: r.light_lm,
                    hot_spot_k: r.hot_k,
                    blown: d.state().blown,
                }
            })
            .collect()
    }

    /// Applies the window's requests: clear, switch all on/off, bench battery, reset.
    pub fn apply(&mut self, out: &cw_ui::WorkbenchPanelOutput) {
        if out.clear_placed {
            let ids: Vec<u32> = self.world.devices().iter().map(|d| d.id).collect();
            for id in ids {
                self.disconnect(id);
            }
            self.world.clear();
            self.status = "cleared".into();
            self.dirty = true;
        }
        if out.toggle_power {
            let on = !self.world.any_powered();
            self.world.set_powered_all(on);
            self.status = if on { "switched on" } else { "switched off" }.into();
            self.dirty = true;
        }
        if out.toggle_bench_supply {
            self.world.bench_on = !self.world.bench_on;
            self.dirty = true;
        }
        if out.reset_placed {
            self.world.reset_all();
            self.dirty = true;
        }
        if self.dirty {
            self.save();
        }
    }

    /// Writes the save (persistent worlds only).
    pub fn save(&mut self) {
        self.dirty = false;
        let Some(path) = self.save_path.as_deref() else {
            return;
        };
        let result = self
            .world
            .to_save(&self.registry)
            .to_ron()
            .map_err(anyhow::Error::from)
            .and_then(|text| {
                let tmp = path.with_extension("ron.tmp");
                std::fs::write(&tmp, text)?;
                std::fs::rename(&tmp, path)?;
                Ok(())
            });
        if let Err(e) = result {
            tracing::error!("cannot save the micro-devices to {}: {e:#}", path.display());
        }
    }

    /// Saves if a device was placed, removed or switched since the last save.
    pub fn save_if_dirty(&mut self) {
        if self.dirty {
            self.save();
        }
    }
}

fn load(
    path: &Path,
    registry: &MaterialRegistry,
    ambient_k: f32,
) -> anyhow::Result<MicroDeviceWorld> {
    let text = std::fs::read_to_string(path)?;
    let save = MicroWorldSave::from_ron(&text)?;
    Ok(MicroDeviceWorld::from_save(&save, registry, ambient_k)?)
}

/// Compiles and bakes a starter blueprint.
pub fn build_part(
    bp: Blueprint,
    registry: &MaterialRegistry,
) -> anyhow::Result<(Arc<MicroGrid>, Arc<CompiledBlackBox>, Arc<MicroMesh>)> {
    let grid = bp.build(registry)?;
    let compiled = compile_blackbox(&grid, registry)?;
    let mesh = bake_micro_mesh(&grid, registry);
    Ok((Arc::new(grid), Arc::new(compiled), Arc::new(mesh)))
}

/// The closed and the open knife switch: their content hashes and the open one's mesh.
fn switch_grids(registry: &MaterialRegistry) -> Option<(u64, u64, Arc<MicroDeviceMesh>)> {
    let closed = knife_switch(registry, false).ok()?.content_hash();
    let grid = knife_switch(registry, true).ok()?;
    let (open, mesh) = (grid.content_hash(), bake_micro_mesh(&grid, registry));
    let mesh = drawable_mesh(open, &mesh, grid.cell_m(), registry);
    Some((closed, open, Arc::new(mesh)))
}

/// Content hashes of the grids that trip, as built and as the sculpting seats them.
fn trip_grids(registry: &MaterialRegistry) -> BTreeMap<u64, f32> {
    let grids = Blueprint::ALL.into_iter().filter_map(|bp| {
        let trip_k = bp.trip_temp_k()?;
        let grid = bp.build(registry).ok()?;
        Some([&grid, &grid.seated()].map(|g| (g.content_hash(), trip_k)))
    });
    grids.flatten().collect()
}

/// The drawable form of a baked mesh.
fn drawable_mesh(
    key: u64,
    mesh: &MicroMesh,
    cell_m: f32,
    registry: &MaterialRegistry,
) -> MicroDeviceMesh {
    MicroDeviceMesh::build(
        key,
        mesh.vertices
            .iter()
            .map(|v| (v.position_m, v.normal, v.material)),
        mesh.indices.clone(),
        mesh.bounds_m,
        cell_m * cw_sim_industry::MICRO_DIM as f32,
        registry,
    )
}

/// Yaw that turns a device's +z towards the view direction `fwd` (its x side faces the eye).
pub fn facing_yaw(fwd: Vec3) -> f32 {
    fwd.x.atan2(fwd.z)
}

/// Whether a voxel of this material can carry a device: a solid or granular voxel that is not
/// a plant's render shape (grass, leaves, flowers).
pub fn supports(registry: &MaterialRegistry, v: cw_voxel::Voxel) -> bool {
    registry.get(v.material()).is_some_and(|m| {
        matches!(m.phase, Phase::Solid | Phase::Granular)
            && m.detail.micro_shape == MicroShape::None
    })
}

/// Top (m) of the highest supporting voxel at `(x, z)` at or below voxel row `from_y`.
pub fn support_top_m(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    x_m: f64,
    z_m: f64,
    from_y: i32,
) -> Option<f64> {
    let v = f64::from(VOXEL_SIZE_M);
    let (vx, vz) = ((x_m / v).floor() as i32, (z_m / v).floor() as i32);
    let lo = world.bounds().min.0.y;
    (lo..=from_y)
        .rev()
        .map(|y| VoxelPos::new(vx, y, vz))
        .find(|p| world.is_loaded(p.chunk()) && supports(registry, world.get(*p)))
        .map(|p| f64::from(p.0.y + 1) * v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devices_face_the_view_and_the_demo_waits_for_ground() {
        assert!((facing_yaw(Vec3::Z)).abs() < 1e-6);
        assert!((facing_yaw(Vec3::X) - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let on = vec![(PLACE_DEMO_KEY.to_owned(), 1.0)];
        let mut tool = MicroWorldTool::new(Arc::clone(&reg), None, &on);
        assert!(tool.demo_pending);
        // A world of air: nothing to stand on yet.
        let world = VoxelWorld::new(cw_voxel::VoxelBounds::new(
            VoxelPos::new(-32, -32, -32),
            VoxelPos::new(32, 32, 32),
        ));
        let camera = FlyCamera::new(DVec3::new(0.0, 1.0, 0.0), 0.0, -10.0);
        tool.place_demo(&world, &camera);
        assert!(tool.demo_pending && tool.world().devices().is_empty());
        assert!(tool.instances().is_empty());
    }

    #[test]
    fn a_placed_thermal_relay_trips_and_other_devices_do_not() {
        let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let mut tool = MicroWorldTool::new(Arc::clone(&reg), None, &[]);
        let pose = DevicePose {
            pos_m: DVec3::ZERO,
            yaw_rad: 0.0,
            scale_m: DEFAULT_DEVICE_SCALE_M,
        };
        let supply = BenchSupply {
            emf_v: DEMO_LAMP_V,
            source_resistance_ohm: 0.02,
        };
        let part = |bp| build_part(bp, &reg).expect("part");
        let trip = |tool: &MicroWorldTool, id| tool.world().device(id).expect("placed").trip_temp_k;
        for bp in Blueprint::CIRCUITS {
            let id = tool.place(part(bp), pose, supply);
            assert_eq!(trip(&tool, id), bp.trip_temp_k(), "{bp:?}");
        }
        // The sculpting stands a grid on the floor of its block before it places it.
        let relay = Blueprint::ThermalRelay;
        let (grid, compiled, mesh) = part(relay);
        let seated = (Arc::new(grid.seated()), compiled, mesh);
        let id = tool.place(seated, pose, supply);
        assert!(relay.trip_temp_k().is_some());
        assert_eq!(trip(&tool, id), relay.trip_temp_k());
        // Another component in its place takes the trip point away, and the relay brings it back.
        assert!(tool.replace(id, part(Blueprint::ResistorBar), pose));
        assert_eq!(trip(&tool, id), None);
        assert!(tool.replace(id, part(relay), pose));
        assert_eq!(trip(&tool, id), relay.trip_temp_k());
    }

    #[test]
    fn the_demo_glows_and_lights_and_saves_round_trip() {
        let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let dir = std::env::temp_dir().join(format!("cw_micro_world_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let mut tool = MicroWorldTool::new(Arc::clone(&reg), Some(&dir), &[]);
        for (bp, v, x) in [
            (Blueprint::MicroLamp, DEMO_LAMP_V, 0.0),
            (Blueprint::FuseHeater, DEMO_HEATER_V, 0.5),
        ] {
            let part = build_part(bp, &reg).expect("part");
            let pose = DevicePose {
                pos_m: DVec3::new(x, 10.0, 0.0),
                yaw_rad: 0.0,
                scale_m: DEFAULT_DEVICE_SCALE_M,
            };
            tool.place(
                part,
                pose,
                BenchSupply {
                    emf_v: v,
                    source_resistance_ohm: 0.02,
                },
            );
        }
        tool.world.bench_on = true;
        for _ in 0..600 {
            tool.step(None, 0.1);
        }
        let inst = tool.instances();
        assert_eq!(inst.len(), 2);
        assert!(
            inst[0].lumens > 100.0 && inst[0].light().is_some(),
            "{:?}",
            inst[0].lumens
        );
        assert!(
            inst[1].glow.iter().any(|g| g.temp_k > 900.0),
            "{:?}",
            inst[1].glow
        );
        assert!(inst[1].slot_emission().iter().any(|e| e[0] > 0.0));
        tool.save();
        let loaded = MicroWorldTool::new(Arc::clone(&reg), Some(&dir), &[]);
        assert_eq!(loaded.world().devices().len(), 2);
        assert_eq!(
            loaded.world().devices()[1].state(),
            tool.world().devices()[1].state()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
