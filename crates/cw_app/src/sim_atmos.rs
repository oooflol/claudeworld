//! App side of the atmosphere (`cw_sim_atmos`): registration, the window that follows the camera,
//! the debug panel (slices of the gas fractions, temperature, pressure and smoke, horizontal or
//! vertical, and a 3D overlay of one field in the world view), the smoke the renderer draws from
//! the window's GPU buffers, and the save of the air that is held outside the window.

use anyhow::{Context, Result};
use cw_data::{GasRegistry, MaterialRegistry};
use cw_render::{OverlayKind, SmokeGrid, SmokeOverlay, SmokeSpecies};
use cw_sim_atmos::{Atmos, AtmosConfig, AtmosHandle, MinimapSetting};
use std::path::{Path, PathBuf};

/// `--set` key: 0 turns the atmosphere off (it is on by default).
pub const ATMOS_KEY: &str = "atmos";
/// `--set` key: slice from the start (0 = off, 1 = O2 fraction, 2 = temperature of the gas,
/// 3 = pressure relative to the hydrostatic ambient pressure, 4 = temperature of the matter,
/// 5 = CO2, 6 = H2O, 7 = soot).
pub const MAP_KEY: &str = "atmos_map";
/// `--set` key: plane of the slice (0 = horizontal, 1 = vertical across z, 2 = vertical across x).
pub const AXIS_KEY: &str = "atmos_axis";
/// `--set` key: 3D overlay in the world view from the start (0 = off, 1 = O2 deficit, 2 = CO2,
/// 3 = H2O, 4 = temperature of the gas).
pub const OVERLAY_KEY: &str = "atmos_overlay";
/// `--set` key: window size in cells along x and z.
pub const XZ_KEY: &str = "atmos_xz";
/// `--set` key: window size in cells along y.
pub const Y_KEY: &str = "atmos_y";

/// `--set` key: height of the slice relative to the camera in metres.
pub const SLICE_KEY: &str = "atmos_slice";

/// `--set` keys: world position in metres where the fuel is lit once the world has loaded
/// (x, y, z; `ignite_at=x,y,z` on the command line).
pub const IGNITE_KEY: &str = "ignite_at";
/// See [`IGNITE_KEY`].
pub const IGNITE_Y_KEY: &str = "ignite_at_y";
/// See [`IGNITE_KEY`].
pub const IGNITE_Z_KEY: &str = "ignite_at_z";
/// `--set` keys: world position in metres (x, height above the ground, z) of a debug stack of
/// oak that is placed once the terrain is there (`fuel_pile=x,y,z`).
pub const FUEL_KEY: &str = "fuel_pile";
/// See [`FUEL_KEY`].
pub const FUEL_Y_KEY: &str = "fuel_pile_y";
/// See [`FUEL_KEY`].
pub const FUEL_Z_KEY: &str = "fuel_pile_z";
/// `--set` keys: like `fuel_pile`, but `y` is an absolute world height in metres (to put the pile
/// into a cave or a tunnel: `fuel_pile_abs=x,y,z`).
pub const FUEL_ABS_KEY: &str = "fuel_pile_abs";
/// See [`FUEL_ABS_KEY`].
pub const FUEL_ABS_Y_KEY: &str = "fuel_pile_abs_y";
/// See [`FUEL_ABS_KEY`].
pub const FUEL_ABS_Z_KEY: &str = "fuel_pile_abs_z";
/// `--set` key: multiplies the reference burn rate of every reaction by this factor (default 1,
/// the data as it is). A demo option, logged at warn level: a fire in 0.8 m cells has no flame
/// and spreads only at 10 times the burn rate of the data (M5 task C, finding 4).
pub const BURN_RATE_SCALE_KEY: &str = "burn_rate_scale";
/// `--set` key: the sea-level temperature of the ambient atmosphere in degrees Celsius (default
/// 15 C = 288 K, the value of `air.ron`; the ISA lapse applies above it). A demo option for the
/// cold night of M6 demo 3, logged at warn level: the atmosphere has no climate before M7, so the
/// air and the ground of the whole window start at this temperature.
pub const AMBIENT_C_KEY: &str = "ambient_sea_level_c";
/// Frames after the start at which the fuel pile is placed.
const FUEL_AFTER_FRAMES: u32 = 120;
/// Frames after the start at which a scripted ignition happens (the terrain and the window need
/// to be there).
const IGNITE_AFTER_FRAMES: u32 = 300;
/// Radius in voxels of what the ignition tool lights (0.4 m).
pub const IGNITE_RADIUS_VOXELS: i32 = 4;

/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 18] = [
    BURN_RATE_SCALE_KEY,
    AMBIENT_C_KEY,
    FUEL_ABS_KEY,
    FUEL_ABS_Y_KEY,
    FUEL_ABS_Z_KEY,
    AXIS_KEY,
    OVERLAY_KEY,
    FUEL_KEY,
    FUEL_Y_KEY,
    FUEL_Z_KEY,
    ATMOS_KEY,
    MAP_KEY,
    XZ_KEY,
    Y_KEY,
    SLICE_KEY,
    IGNITE_KEY,
    IGNITE_Y_KEY,
    IGNITE_Z_KEY,
];

/// File name of the air held outside the window inside the save directory.
const STATE_FILE: &str = "atmos_state.bin";
/// Pixels per cell of the slice in the panel.
const MAP_SCALE: f32 = 2.0;

/// Smallest extinction cross-section of all the aerosol in the window (m2) for which the smoke is
/// drawn: 1 m2 is 0.1 g of soot in the whole window, far below what the eye can see. Below it the
/// renderer gets no grid and the smoke costs nothing.
const MIN_CROSS_SECTION_M2: f64 = 1.0;

/// One slice of the panel: label, `--set atmos_map` value, minimap mode (0 = fraction of a
/// species, 1 = gas temperature, 2 = pressure minus the ambient hydrostatic pressure, 3 = matter
/// temperature), the species of mode 0, and the range of the colour ramp.
type Slice = (&'static str, u32, u32, Option<&'static str>, f32, f32);

/// The slices, in the order of the panel's buttons.
const SLICES: [Slice; 7] = [
    ("O2", 1, 0, Some("O2"), 0.0, 0.3),
    ("CO2", 5, 0, Some("CO2"), 0.0, 0.05),
    ("H2O", 6, 0, Some("H2O"), 0.0, 0.05),
    ("soot", 7, 0, Some("soot"), 0.0, 5.0e-4),
    ("T", 2, 1, None, 260.0, 380.0),
    ("P - hydrostatic", 3, 2, None, -60.0, 60.0),
    ("T matter", 4, 3, None, 250.0, 450.0),
];

/// Planes of the slice, as the panel's buttons name them.
const AXES: [&str; 3] = ["horizontal", "vertical (across z)", "vertical (across x)"];

/// A 3D overlay of the panel: label, species of a fraction (`None`: the temperature of the gas),
/// the show-as-deficit flag, and the difference from the ambient value at which it starts to
/// show and at which the colour ramp ends (fractions, or K).
type OverlayDef = (&'static str, Option<&'static str>, bool, f32, f32);

/// The overlays, selected by `--set atmos_overlay` (1 based) and by the panel.
const OVERLAYS: [OverlayDef; 4] = [
    ("O2 deficit", Some("O2"), true, 0.003, 0.08),
    ("CO2 excess", Some("CO2"), false, 0.0005, 0.05),
    ("H2O excess", Some("H2O"), false, 0.003, 0.05),
    ("T excess", None, false, 4.0, 150.0),
];
/// Ambient temperature the temperature overlay measures from (K, sea level standard).
const OVERLAY_T_REFERENCE_K: f32 = 288.0;

fn value(overrides: &[(String, f32)], key: &str) -> Option<f32> {
    overrides
        .iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| *v)
}

/// The atmosphere as the app uses it.
pub struct AtmosTool {
    /// Thread-safe handle.
    pub handle: AtmosHandle,
    state_path: PathBuf,
    texture: Option<egui::TextureHandle>,
    texture_tick: u64,
    /// 0 = no slice, else the `atmos_map` value of the slice.
    map_mode: u32,
    /// Plane of the slice: 0 horizontal, 1 vertical across z, 2 vertical across x.
    axis: u32,
    o2_slot: u32,
    /// Slot of every species by name.
    slots: Vec<(String, u32)>,
    /// Constants of the species slots (for the demo's temperature and pressure probes).
    gas_tables: cw_sim_atmos::GasTables,
    /// Elements of the species formulas, sorted, with the atoms of each per molecule of every
    /// species slot (for the element books of the demos).
    elements: Vec<(String, [u32; 8])>,
    /// Ambient mole fraction of every species slot (the air of `air.ron`).
    ambient_fraction: [f32; 8],
    /// What the renderer needs to know of every species slot, and the single scattering albedo
    /// of the smoke.
    smoke_species: Vec<SmokeSpecies>,
    smoke_albedo: f32,
    /// Extinction cross-section per mole of every species slot (m2), for the gate.
    extinction_m2_per_mol: [f64; 8],
    /// Overlay in the world view (index into `OVERLAYS`), if any.
    overlay: Option<usize>,
    /// Whether the smoke was handed to the renderer in the last frame.
    smoke_drawn: bool,
    camera_m: [f64; 3],
    /// Height of the slice relative to the camera in metres.
    slice_offset_m: f64,
    /// Absolute plane of the slice in metres (a demo shot), instead of the camera plus the offset.
    slice_abs_m: Option<f64>,
    /// A scripted ignition (world metres) and the frames left until it happens.
    scripted_ignition: Option<([f64; 3], u32)>,
    /// A debug pile of fuel to place (x, y above the ground, z in metres) and the frames left.
    fuel_pile: Option<([f64; 3], u32)>,
    /// The pile's y is an absolute world height, not a height above the ground.
    fuel_abs: bool,
}

/// Creates the subsystem for the world in `dir` (`None` with `--set atmos=0`).
#[allow(clippy::too_many_arguments)]
pub fn create(
    device: wgpu::Device,
    queue: wgpu::Queue,
    dir: &Path,
    registry: &MaterialRegistry,
    overrides: &[(String, f32)],
    focus_m: [f64; 3],
    sea_level_y_m: f64,
) -> Result<Option<(Atmos, AtmosTool)>> {
    if value(overrides, ATMOS_KEY).is_some_and(|v| v < 0.5) {
        return Ok(None);
    }
    let mut cfg = AtmosConfig::default();
    cfg.ambient.sea_level_y_m = sea_level_y_m;
    if let Some(c) = value(overrides, AMBIENT_C_KEY) {
        cfg.ambient.sea_level_temperature_k = 273.15 + f64::from(c);
        tracing::warn!(
            sea_level_c = c,
            "demo option ambient_sea_level_c: the ambient air and ground start at this temperature"
        );
    }
    if let Some(v) = value(overrides, XZ_KEY) {
        cfg.window_cells[0] = v as u32;
        cfg.window_cells[2] = v as u32;
    }
    if let Some(v) = value(overrides, Y_KEY) {
        cfg.window_cells[1] = v as u32;
    }
    // `--set plume=0` puts the products of fire into the cells at the burning faces (no plume).
    if value(overrides, "plume").is_some_and(|v| v < 0.5) {
        cfg.fire_plume = false;
    }
    let gases = GasRegistry::load_bundled().context("cannot load the gas species")?;
    let (mut atmos, handle) =
        Atmos::new(device, queue, cfg, &gases, registry).context("cannot create the atmosphere")?;
    let mut reactions = cw_data::ReactionRegistry::load_bundled(registry, &gases)
        .context("cannot load the reactions")?;
    if let Some(scale) = value(overrides, BURN_RATE_SCALE_KEY).filter(|&f| f > 0.0 && f != 1.0) {
        reactions.scale_burn_rates(scale);
        tracing::warn!(
            scale,
            "demo option burn_rate_scale: the reference burn rates of every reaction are multiplied; the data files are unchanged"
        );
    }
    atmos
        .set_reactions(&reactions, &gases, registry)
        .context("cannot set up the fire")?;
    let state_path = dir.join(STATE_FILE);
    if state_path.exists() {
        let bytes = std::fs::read(&state_path)
            .with_context(|| format!("cannot read {}", state_path.display()))?;
        atmos
            .load_state(&bytes)
            .with_context(|| format!("cannot parse {}", state_path.display()))?;
        tracing::info!(bytes = bytes.len(), "loaded the atmosphere state");
    }
    let o2_slot = atmos.tables().index_of("O2").unwrap_or(1) as u32;
    let mut slots = Vec::new();
    let mut smoke_species = vec![SmokeSpecies::default(); gases.len().min(8)];
    let mut extinction_m2_per_mol = [0.0; 8];
    let mut ambient_fraction = [0.0f32; 8];
    let mut smoke_albedo = 0.0f32;
    let mut best_extinction = 0.0f64;
    let air = registry
        .get(cw_core::ids::MaterialId::AIR)
        .context("the material registry has no air")?;
    let fractions = gases
        .mole_fractions(air)
        .context("cannot compute the mole fractions of the air")?;
    for (id, gas) in gases.iter() {
        let i = id.index();
        let Some(slot) = atmos.tables().index_of(&gas.name) else {
            continue;
        };
        slots.push((gas.name.clone(), slot as u32));
        if slot >= 8 {
            continue;
        }
        let per_mol = gas.extinction_m2_per_mol();
        extinction_m2_per_mol[slot] = per_mol;
        ambient_fraction[slot] = fractions.get(i).copied().unwrap_or(0.0) as f32;
        smoke_species[slot] = SmokeSpecies {
            extinction_m2_per_umol: (per_mol * cw_sim_atmos::units::MOLE_UNIT_MOL) as f32,
            is_gas: gas.kind == cw_data::GasKind::Gas,
            cv_j_molk: gas.cv_j_molk() as f32,
        };
        if per_mol > best_extinction
            && let Some(p) = gas.particle
        {
            best_extinction = per_mol;
            smoke_albedo = p.single_scattering_albedo;
        }
    }
    handle.set_focus(focus_m[0], focus_m[1], focus_m[2]);
    let map_mode = value(overrides, MAP_KEY)
        .map_or(0, |v| v as u32)
        .min(SLICES.len() as u32);
    let mut elements: Vec<(String, [u32; 8])> = Vec::new();
    {
        let mut names: Vec<String> = gases
            .iter()
            .flat_map(|(_, g)| g.formula.iter().map(|(e, _)| e.clone()))
            .collect();
        names.sort();
        names.dedup();
        for e in names {
            let mut per_slot = [0u32; 8];
            for (_, gas) in gases.iter() {
                if let Some(slot) = atmos.tables().index_of(&gas.name)
                    && slot < 8
                {
                    per_slot[slot] = gas.element_count(&e);
                }
            }
            elements.push((e, per_slot));
        }
    }
    let tool = AtmosTool {
        gas_tables: atmos.tables().clone(),
        elements,
        slice_abs_m: None,
        axis: value(overrides, AXIS_KEY).map_or(0, |v| v as u32).min(2),
        slots,
        ambient_fraction,
        smoke_species,
        smoke_albedo,
        extinction_m2_per_mol,
        overlay: value(overrides, OVERLAY_KEY)
            .map(|v| v as usize)
            .filter(|&v| v >= 1 && v <= OVERLAYS.len())
            .map(|v| v - 1),
        smoke_drawn: false,
        camera_m: focus_m,
        handle,
        state_path,
        texture: None,
        texture_tick: u64::MAX,
        map_mode,
        o2_slot,
        slice_offset_m: f64::from(value(overrides, SLICE_KEY).unwrap_or(0.0)),
        fuel_abs: value(overrides, FUEL_ABS_KEY).is_some(),
        fuel_pile: match (
            value(overrides, FUEL_KEY).or(value(overrides, FUEL_ABS_KEY)),
            value(overrides, FUEL_Y_KEY).or(value(overrides, FUEL_ABS_Y_KEY)),
            value(overrides, FUEL_Z_KEY).or(value(overrides, FUEL_ABS_Z_KEY)),
        ) {
            (Some(x), Some(y), Some(z)) => Some((
                [f64::from(x), f64::from(y), f64::from(z)],
                FUEL_AFTER_FRAMES,
            )),
            _ => None,
        },
        scripted_ignition: match (
            value(overrides, IGNITE_KEY),
            value(overrides, IGNITE_Y_KEY),
            value(overrides, IGNITE_Z_KEY),
        ) {
            (Some(x), Some(y), Some(z)) => Some((
                [f64::from(x), f64::from(y), f64::from(z)],
                IGNITE_AFTER_FRAMES,
            )),
            _ => None,
        },
    };
    tool.apply_map();
    Ok(Some((atmos, tool)))
}

impl AtmosTool {
    /// The slot of a species by name.
    fn slot_of(&self, name: &str) -> Option<u32> {
        self.slots.iter().find(|(n, _)| n == name).map(|(_, s)| *s)
    }

    fn apply_map(&self) {
        let setting =
            SLICES
                .iter()
                .find(|s| s.1 == self.map_mode)
                .map(|&(_, _, mode, species, lo, hi)| MinimapSetting {
                    mode,
                    species: species
                        .and_then(|n| self.slot_of(n))
                        .unwrap_or(self.o2_slot),
                    slice_m: self.slice_abs_m.unwrap_or(
                        self.camera_m[[1, 2, 0][self.axis as usize]] + self.slice_offset_m,
                    ),
                    axis: self.axis,
                    lo,
                    hi,
                });
        self.handle.set_minimap(setting);
    }

    /// The overlay of the world view as the renderer wants it.
    fn overlay_params(&self) -> Option<SmokeOverlay> {
        let (_, species, invert, lo, hi) = OVERLAYS[self.overlay?];
        Some(match species {
            Some(name) => {
                let slot = self.slot_of(name)?;
                SmokeOverlay {
                    kind: OverlayKind::Fraction,
                    species_slot: slot,
                    reference: self.ambient_fraction[slot as usize & 7],
                    lo,
                    hi,
                    invert,
                }
            }
            None => SmokeOverlay {
                kind: OverlayKind::Temperature,
                species_slot: 0,
                reference: OVERLAY_T_REFERENCE_K,
                lo,
                hi,
                invert,
            },
        })
    }

    /// The window as the renderer binds it to draw the smoke, or `None` when there is nothing to
    /// draw: no overlay and less than [`MIN_CROSS_SECTION_M2`] of aerosol in the window (then the
    /// renderer does no work at all). Call once per frame.
    pub fn smoke_grid(&mut self) -> Option<SmokeGrid> {
        let overlay = self.overlay_params();
        let present = overlay.is_some() || {
            let s = self.handle.stats();
            s.window_moles
                .iter()
                .zip(&self.extinction_m2_per_mol)
                .map(|(mol, per_mol)| mol * per_mol)
                .sum::<f64>()
                >= MIN_CROSS_SECTION_M2
        };
        self.smoke_drawn = false;
        if !present {
            return None;
        }
        let view = self.handle.grid_view()?;
        self.smoke_drawn = true;
        Some(SmokeGrid {
            moles: view.moles,
            energy: view.energy,
            stat: view.stat,
            dims: view.dims,
            origin_slot: view.origin_slot,
            origin_cell: view.origin_cell,
            cell_size_m: view.cell_size_m,
            voxel_volume_m3: view.voxel_volume_m3,
            gas_voxel_mask: view.gas_voxel_mask,
            species: self.smoke_species.clone(),
            single_scattering_albedo: self.smoke_albedo,
            overlay,
        })
    }

    /// Shows a slice from now on (a demo shot): `mode` is an `atmos_map` value (0 = off), `axis`
    /// the plane (0 = horizontal, 1 = across z, 2 = across x) and `plane_m` its absolute position
    /// in metres along the normal.
    pub fn set_slice(&mut self, mode: u32, axis: u32, plane_m: f64) {
        self.map_mode = mode;
        self.axis = axis.min(2);
        self.slice_abs_m = Some(plane_m);
        self.apply_map();
    }

    /// Constants of the species slots and the elements, for probes of a snapshot of the window.
    pub fn probe_tables(&self) -> (&cw_sim_atmos::GasTables, &[(String, [u32; 8])]) {
        (&self.gas_tables, &self.elements)
    }

    /// The slot of a species by name (probes).
    pub fn slot_by_name(&self, name: &str) -> Option<usize> {
        self.slot_of(name).map(|s| s as usize)
    }

    /// The position of the debug fuel pile once it is due (once), and whether its y is an
    /// absolute height.
    pub fn take_fuel_pile(&mut self) -> Option<([f64; 3], bool)> {
        match self.fuel_pile.as_mut() {
            Some((at, 0)) => {
                let at = *at;
                self.fuel_pile = None;
                Some((at, self.fuel_abs))
            }
            Some((_, frames)) => {
                *frames -= 1;
                None
            }
            None => None,
        }
    }

    /// Once per rendered frame: moves the window with the camera and writes checkpoints.
    pub fn frame(&mut self, camera_m: [f64; 3]) {
        self.camera_m = camera_m;
        self.handle.set_focus(camera_m[0], camera_m[1], camera_m[2]);
        // Every 10 s at 60 fps: what the atmosphere keeps awake (the GPU time that the hydro's
        // readbacks queue behind).
        static FRAMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if FRAMES
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .is_multiple_of(600)
        {
            let s = self.handle.stats();
            tracing::info!(
                awake_tiles = s.awake_tiles,
                tiles = s.tiles,
                heat_tiles = s.heat_tiles,
                gpu_ms = ?s.gpu_ms,
                heat_gpu_ms = ?s.heat_gpu_ms,
                substeps = s.substeps,
                store_cells = s.store_cells,
                ambient_k = s.ambient_sea_level_k,
                "atmosphere load"
            );
        }
        if let Some((at, frames)) = self.scripted_ignition.as_mut() {
            if *frames == 0 {
                let v = at.map(|m| (m * 10.0).floor() as i32);
                self.handle.ignite_at(v, IGNITE_RADIUS_VOXELS);
                self.scripted_ignition = None;
            } else {
                *frames -= 1;
            }
        }
        if self.map_mode != 0 {
            self.apply_map();
        }
        if let Some(bytes) = self.handle.take_checkpoint()
            && let Err(e) = self.write_state(&bytes)
        {
            tracing::error!("cannot save the atmosphere state: {e:#}");
        }
    }

    /// Writes the state file atomically (a crash never leaves half a file).
    fn write_state(&self, bytes: &[u8]) -> Result<()> {
        let tmp = self.state_path.with_extension("bin.tmp");
        std::fs::write(&tmp, bytes).with_context(|| format!("cannot write {}", tmp.display()))?;
        std::fs::rename(&tmp, &self.state_path)
            .with_context(|| format!("cannot replace {}", self.state_path.display()))
    }

    /// Writes the final state next to the save (call after `flush_and_stop` and a tick).
    pub fn save_state(&self) -> Result<()> {
        let bytes = self
            .handle
            .take_checkpoint()
            .context("the atmosphere produced no final state")?;
        self.write_state(&bytes)
    }

    /// The latest slice enlarged by `factor` (nearest neighbour), as `(width, height, RGBA)`.
    pub fn minimap_rgba(&self, factor: u32) -> Option<(u32, u32, Vec<u8>)> {
        let m = self.handle.minimap()?;
        let f = factor.max(1) as usize;
        let (w, h) = (m.dim.0 as usize, m.dim.1 as usize);
        let mut out = vec![0u8; w * f * h * f * 4];
        for y in 0..h * f {
            for x in 0..w * f {
                let src = ((y / f) * w + x / f) * 4;
                let dst = (y * w * f + x) * 4;
                out[dst..dst + 4].copy_from_slice(&m.rgba[src..src + 4]);
            }
        }
        Some(((w * f) as u32, (h * f) as u32, out))
    }

    /// The "Atmosphere" section of the debug window.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let s = self.handle.stats();
        ui.separator();
        ui.label(format!(
            "Atmosphere: tick {}  substeps {}  tiles awake {}/{}  gpu {}  cpu {:.2} ms",
            s.tick,
            s.substeps,
            s.awake_tiles,
            s.tiles,
            s.gpu_ms.map_or("n/a".to_owned(), |g| format!("{g:.2} ms")),
            s.cpu_ms
        ));
        ui.label(format!(
            "  heat: {} tiles ran in {}, {} voxels melted, {} steps boiled, {} condensed, {} owed to the world",
            s.heat_tiles,
            s.heat_gpu_ms.map_or("n/a".to_owned(), |g| format!("{g:.2} ms")),
            s.melted_voxels, s.boiled_steps, s.condensed_steps, s.water_debt_steps
        ));
        ui.label(format!(
            "  fire: {} voxels burning in {} cells ({} probed), {} used up, {} lit, {} out for lack of air; {:.2} kg burnt, {:.1} kW, {:.2} ms; smoke deposited {:.2} mol; plume {} columns, {} cells, top {:.1} m",
            s.burning_voxels,
            s.burning_cells,
            s.fire_probes,
            s.burnt_voxels,
            s.ignitions,
            s.starved_voxels,
            s.fuel_burnt_kg,
            s.fire_power_w * 1.0e-3,
            s.fire_ms,
            s.deposited_mol,
            s.plume_columns,
            s.plume_cells,
            s.plume_top_m
        ));
        let total_moles: f64 = s.window_moles.iter().sum();
        let o2 = s.window_moles[self.o2_slot as usize];
        ui.label(format!(
            "  window {:.3e} mol of gas, O2 {:.2} %, {:.3e} J; stored cells {}, backlog {} chunks, {} unloaded; ledger {}{}",
            total_moles,
            if total_moles > 0.0 { 100.0 * o2 / total_moles } else { 0.0 },
            s.window_energy_j,
            s.store_cells,
            s.backlog_chunks,
            s.unloaded_chunks,
            if s.ledger_ok { "exact" } else { "BROKEN" },
            if s.capped_substeps > 0 || s.saturations > 0 {
                format!(" ({} capped, {} saturated)", s.capped_substeps, s.saturations)
            } else {
                String::new()
            }
        ));
        ui.horizontal_wrapped(|ui| {
            ui.label("Slice:");
            if ui.selectable_label(self.map_mode == 0, "off").clicked() {
                self.map_mode = 0;
                self.apply_map();
            }
            for (label, id, ..) in SLICES {
                if ui.selectable_label(self.map_mode == id, label).clicked() {
                    self.map_mode = id;
                    self.apply_map();
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Plane:");
            for (axis, label) in AXES.iter().enumerate() {
                if ui
                    .selectable_label(self.axis == axis as u32, *label)
                    .clicked()
                {
                    self.axis = axis as u32;
                    self.apply_map();
                }
            }
            if ui
                .add(
                    egui::Slider::new(&mut self.slice_offset_m, -60.0..=60.0).text("m from camera"),
                )
                .changed()
            {
                self.apply_map();
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("3D overlay:");
            if ui.selectable_label(self.overlay.is_none(), "off").clicked() {
                self.overlay = None;
            }
            for (i, (label, ..)) in OVERLAYS.iter().enumerate() {
                if ui
                    .selectable_label(self.overlay == Some(i), *label)
                    .clicked()
                {
                    self.overlay = Some(i);
                }
            }
            ui.label(if self.smoke_drawn {
                "(volume drawn)"
            } else {
                "(no smoke in the window)"
            });
        });
        if self.map_mode != 0
            && let Some(m) = self.handle.minimap()
        {
            let size = [m.dim.0 as usize, m.dim.1 as usize];
            let image = egui::ColorImage::from_rgba_unmultiplied(size, &m.rgba);
            match self.texture.as_mut() {
                Some(tex) if self.texture_tick != m.tick => {
                    tex.set(image, egui::TextureOptions::NEAREST);
                }
                None => {
                    self.texture = Some(ui.ctx().load_texture(
                        "atmos slice",
                        image,
                        egui::TextureOptions::NEAREST,
                    ));
                }
                _ => {}
            }
            self.texture_tick = m.tick;
            if let Some(tex) = &self.texture {
                ui.image((
                    tex.id(),
                    egui::vec2(m.dim.0 as f32 * MAP_SCALE, m.dim.1 as f32 * MAP_SCALE),
                ));
                let normal = [1usize, 2, 0][m.axis.min(2) as usize];
                let cell = f64::from(m.origin_cell[normal]) + f64::from(m.level);
                ui.label(format!(
                    "  slice {} = {:.1} m (cell {}), window from cell {:?}, tick {}",
                    ["y", "z", "x"][m.axis.min(2) as usize],
                    (cell + 0.5) * 0.8,
                    cell,
                    m.origin_cell,
                    m.tick
                ));
            }
        }
    }
}
