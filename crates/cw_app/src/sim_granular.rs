//! Granular matter in the app: the pour tool, drawing the grains through the dynamic box pass,
//! the debug section and the scripted `--set granular_demo=N` scenes.
//!
//! The subsystem itself is registered in `sim_host.rs`; this module only talks to it through its
//! `GranularHandle` (statistics, grain snapshots) and `SimEvent::PourStream`.

use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, IVec3, Quat, Vec3};
use cw_data::{MaterialRegistry, Phase};
use cw_render::DynamicBox;
use cw_sim::{SimEvent, VoxelBox};
use cw_sim_granular::GranularHandle;
use cw_voxel::{Voxel, VoxelWorld};

/// `--set` key of the scripted scenes (1 = sand pour, 2 = undermined loam embankment slides,
/// 3 = a wall of sand slumps).
pub const DEMO_KEY: &str = "granular_demo";

/// Most grains drawn per frame: the dynamic pass costs about 2 ms at 200 000 boxes and the
/// conversion and upload a few ms, so the budget is 50 000. Beyond it every `k`-th grain (by
/// stable id) is drawn as one box of `k` voxels volume (edge scaled by `k^(1/3)`), so a big
/// slide is still a recognisable cloud at the right density and colour.
pub const MAX_DRAWN_GRAINS: usize = 50_000;
/// Ticks a pour event lasts; the tool re-issues it so the stream follows the cursor.
const POUR_BATCH_TICKS: u64 = 4;
/// Release height above the surface under the cursor, metres.
const POUR_HEIGHT_M: f32 = 1.5;
/// Pour rate range of the slider, kg/s.
const POUR_RATE_RANGE_KG_S: (f32, f32) = (10.0, 5000.0);
/// Half extent of a one-voxel grain, metres.
const GRAIN_HALF_M: f32 = 0.05;

/// Which scripted scene runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemoKind {
    /// A stream of sand from 3 m above the ground.
    Pour,
    /// A loam embankment that is dug free at one side and slides.
    Slide,
    /// A wall of sand that slumps.
    Wall,
}

/// The demo requested by `--set granular_demo=N`.
pub fn demo_kind(overrides: &[(String, f32)]) -> Option<DemoKind> {
    overrides
        .iter()
        .rev()
        .find(|(k, _)| k == DEMO_KEY)
        .and_then(|(_, v)| match *v as i32 {
            1 => Some(DemoKind::Pour),
            2 => Some(DemoKind::Slide),
            3 => Some(DemoKind::Wall),
            _ => None,
        })
}

/// What the scripted scenes need to know about the current frame.
#[derive(Clone, Copy, Debug)]
pub struct DemoFrame {
    /// The next simulation tick.
    pub tick: u64,
    /// Whether the terrain around the camera is loaded and uploaded.
    pub ready: bool,
    /// Camera position in metres.
    pub camera_m: DVec3,
    /// Camera forward vector.
    pub forward: Vec3,
}

/// A scripted scene: built once near the camera, then a timeline of sim ticks.
struct Demo {
    kind: DemoKind,
    anchor_voxel: IVec3,
    built_tick: u64,
    dug: bool,
}

/// Pour tool state, grain drawing and the scripted scenes.
pub struct GranularTool {
    handle: GranularHandle,
    /// Left click pours the selected material instead of digging (toggled with `P`).
    pub pour_mode: bool,
    /// Pour rate in kg/s.
    pub rate_kg_s: f32,
    pour_until_tick: u64,
    demo: Option<Demo>,
    demo_kind: Option<DemoKind>,
}

impl GranularTool {
    /// A tool for the subsystem behind `handle`; `demo` is the scripted scene to run, if any.
    pub fn new(handle: GranularHandle, demo: Option<DemoKind>) -> Self {
        Self {
            handle,
            pour_mode: false,
            rate_kg_s: 300.0,
            pour_until_tick: 0,
            demo: None,
            demo_kind: demo,
        }
    }

    /// Issues a pour at `point_m` (the release point) with the current rate if the previous
    /// pour event has run out. Returns the event to emit.
    pub fn pour(
        &mut self,
        tick: u64,
        point_m: Vec3,
        material: cw_core::ids::MaterialId,
    ) -> Option<SimEvent> {
        if tick < self.pour_until_tick {
            return None;
        }
        self.pour_until_tick = tick + POUR_BATCH_TICKS;
        Some(pour_event(
            point_m,
            material,
            self.rate_kg_s,
            POUR_BATCH_TICKS as u16,
        ))
    }

    /// Release point for a pour aimed at the surface voxel `previous` (the free voxel in front
    /// of the hit face).
    pub fn release_point(previous: VoxelPos) -> Vec3 {
        previous.center_world_m() + Vec3::new(0.0, POUR_HEIGHT_M, 0.0)
    }

    /// Appends the grains as dynamic boxes, extrapolated by `since_tick_s` along their
    /// velocity, within [`MAX_DRAWN_GRAINS`].
    pub fn append_boxes(&self, since_tick_s: f32, out: &mut Vec<DynamicBox>) {
        let grains = self.handle.grains();
        if grains.is_empty() {
            return;
        }
        let stride = grains.len().div_ceil(MAX_DRAWN_GRAINS) as u64;
        let half = Vec3::splat(GRAIN_HALF_M * (stride as f32).cbrt());
        for g in grains.iter() {
            if g.id % stride != 0 {
                continue;
            }
            let v = Vec3::from_array(g.vel_m_s);
            let p = Vec3::from_array(g.pos_m) + v * since_tick_s;
            out.push(
                DynamicBox::new(
                    DVec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z)),
                    half,
                    Quat::IDENTITY,
                    g.material,
                    g.id as u32,
                )
                .with_velocity(v, Vec3::ZERO),
            );
        }
    }

    /// The pour controls and the statistics, for the debug window.
    pub fn ui(&mut self, ui: &mut egui::Ui, material_name: &str) {
        let s = self.handle.stats();
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.pour_mode, "pour tool (P)");
            ui.add(
                egui::Slider::new(
                    &mut self.rate_kg_s,
                    POUR_RATE_RANGE_KG_S.0..=POUR_RATE_RANGE_KG_S.1,
                )
                .logarithmic(true)
                .text("kg/s"),
            );
        });
        if self.pour_mode {
            ui.label(format!("left click pours {material_name} (granular only)"));
        }
        ui.label(format!(
            "granular: {} grains in flight, moved {}, released {}, landed {} (rerolled {}), wedge failures {} ({} total), {} / {} chunks busy",
            s.grains,
            s.moved_voxels,
            s.released_voxels,
            s.landed_voxels,
            s.rerolled_landings,
            s.wedge_failures,
            s.wedge_failures_total,
            s.busy_chunks,
            s.scanned_chunks
        ));
        ui.label(format!(
            "  grains {:.2} ms, scan {:.2} ms, apply {:.2} ms; poured {} voxels{}",
            s.grain_ms,
            s.scan_ms,
            s.apply_ms,
            s.poured_voxels_total,
            if s.grains > MAX_DRAWN_GRAINS {
                format!("; drawing 1 in {}", s.grains.div_ceil(MAX_DRAWN_GRAINS))
            } else {
                String::new()
            }
        ));
    }

    /// Runs the scripted scene: builds it 14 m ahead of the camera once the terrain is ready,
    /// then follows its timeline. Returns the events the edits and pours produce.
    pub fn run_demo(
        &mut self,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        frame: &DemoFrame,
        ground_m: fn(&VoxelWorld, f64, f64) -> f64,
        out: &mut Vec<SimEvent>,
    ) {
        let DemoFrame {
            tick,
            ready,
            camera_m,
            forward,
        } = *frame;
        let Some(kind) = self.demo_kind else {
            return;
        };
        if self.demo.is_none() {
            if !ready {
                return;
            }
            let flat =
                DVec3::new(f64::from(forward.x), 0.0, f64::from(forward.z)).normalize_or(DVec3::Z);
            let at = camera_m + flat * DEMO_AHEAD_M;
            let ground = ground_m(world, at.x, at.z);
            let anchor = IVec3::new(
                (at.x / 0.1).floor() as i32,
                (ground / 0.1).round() as i32,
                (at.z / 0.1).floor() as i32,
            );
            self.demo = Some(Demo {
                kind,
                anchor_voxel: anchor,
                built_tick: tick,
                dug: false,
            });
            tracing::info!(?kind, anchor = ?anchor, tick, "granular demo scene built");
            build_scene(world, registry, kind, anchor, out);
        }
        if tick % 40 == 0 {
            let st = self.handle.stats();
            tracing::info!(
                tick,
                grains = st.grains,
                moved = st.moved_voxels,
                landed = st.landed_voxels,
                wedges = st.wedge_failures_total,
                "granular demo"
            );
        }
        let Some(demo) = self.demo.as_mut() else {
            return;
        };
        let age = tick.saturating_sub(demo.built_tick);
        match demo.kind {
            DemoKind::Pour => {
                if age == DEMO_PREROLL_TICKS {
                    let at = (demo.anchor_voxel.as_vec3() + Vec3::new(0.5, 0.0, 0.5)) * 0.1
                        + Vec3::new(0.0, 3.0, 0.0);
                    if let Some(sand) = registry.id_of("sand") {
                        out.push(pour_event(at, sand, 400.0, 240));
                    }
                }
            }
            DemoKind::Slide => {
                if age >= DEMO_PREROLL_TICKS && !demo.dug {
                    demo.dug = true;
                    // Dig the apron away along the +x side: the embankment face is now 2.8 m.
                    let a = demo.anchor_voxel;
                    let min = VoxelPos(a + IVec3::new(80, 0, -90));
                    let max = VoxelPos(a + IVec3::new(121, 13, 91));
                    world.fill_box(min, max, Voxel::AIR);
                    out.push(SimEvent::VoxelsRemoved {
                        region: VoxelBox::new(min, max),
                    });
                }
            }
            DemoKind::Wall => {}
        }
    }
}

/// Distance of the scripted scenes from the camera, metres.
const DEMO_AHEAD_M: f64 = 14.0;
/// Ticks between building a scene and its first action (lets the frame render the start).
const DEMO_PREROLL_TICKS: u64 = 30;

fn pour_event(
    point_m: Vec3,
    material: cw_core::ids::MaterialId,
    rate_kg_s: f32,
    ticks: u16,
) -> SimEvent {
    SimEvent::PourStream {
        x_mm: (point_m.x * 1000.0).round() as i32,
        y_mm: (point_m.y * 1000.0).round() as i32,
        z_mm: (point_m.z * 1000.0).round() as i32,
        material,
        rate_g_s: (rate_kg_s * 1000.0) as u32,
        duration_ticks: ticks,
    }
}

/// Builds the static part of a scene on a levelled granite pad at `anchor` (the ground voxel
/// under the scene centre).
fn build_scene(
    world: &mut VoxelWorld,
    registry: &MaterialRegistry,
    kind: DemoKind,
    anchor: IVec3,
    out: &mut Vec<SimEvent>,
) {
    let solid = |name: &str| {
        registry
            .id_of(name)
            .filter(|&id| registry.get(id).is_some_and(|m| m.phase != Phase::Gas))
            .map_or(Voxel::AIR, Voxel::from_material)
    };
    let mut fill = |lo: IVec3, hi: IVec3, v: Voxel| {
        let (min, max) = (VoxelPos(anchor + lo), VoxelPos(anchor + hi));
        world.fill_box(min, max, v);
        out.push(if v.is_air() {
            SimEvent::VoxelsRemoved {
                region: VoxelBox::new(min, max),
            }
        } else {
            SimEvent::VoxelsAdded {
                region: VoxelBox::new(min, max),
            }
        });
    };
    // A 40 m x 40 m pad flush with the ground, clear air above it.
    fill(
        IVec3::new(-200, -6, -200),
        IVec3::new(200, 0, 200),
        solid("granite"),
    );
    fill(
        IVec3::new(-200, 0, -200),
        IVec3::new(200, 60, 200),
        Voxel::AIR,
    );
    match kind {
        DemoKind::Pour => {}
        DemoKind::Slide => {
            // Embankment 16 m x 8 m, 2.8 m high, inside an apron 1.2 m high: the visible face
            // is 1.6 m (below the critical height of loam, 1.7 m) until the apron is dug away.
            fill(
                IVec3::new(-120, 0, -100),
                IVec3::new(120, 12, 100),
                solid("loam"),
            );
            fill(
                IVec3::new(-80, 12, -40),
                IVec3::new(80, 28, 40),
                solid("loam"),
            );
        }
        DemoKind::Wall => {
            fill(
                IVec3::new(-100, 0, -20),
                IVec3::new(100, 40, 20),
                solid("sand"),
            );
        }
    }
}
