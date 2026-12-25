//! `--lab` Micro-Voxel Workbench (R5 Stage 5, ADR 0010): owns a 32^3 `MicroGrid`, applies the
//! edits of the `cw_ui` window, compiles the black box and bakes its mesh on request, and runs
//! the compiled component on the bench supply every frame. Its "Placed in world" section places
//! the compiled component in the world (`crate::micro_world`).

use crate::micro_sculpt::empty_grid;
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase};
use cw_sim_industry::{
    BenchSupply, BlackBoxNode, Blueprint, CompileError, CompiledBlackBox, CompiledTool, MICRO_DIM,
    MicroGrid, MicroMesh, REFERENCE_AMBIENT_K, bake_micro_mesh, compile_or_inert, compile_tool,
};
use cw_ui::{
    WorkbenchBench, WorkbenchBrush, WorkbenchCompiled, WorkbenchPanelData, WorkbenchPanelOutput,
    WorkbenchPanelState, WorkbenchPlaced, WorkbenchTool as Tool,
};
use std::sync::Arc;
use std::time::Instant;

/// `--set` key: blueprint loaded and compiled at start (1-based menu index; 0 = empty grid).
pub const BLUEPRINT_KEY: &str = "wb_blueprint";
/// `--set` key: bench supply voltage at start, V.
pub const VOLTS_KEY: &str = "wb_volts";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 2] = [BLUEPRINT_KEY, VOLTS_KEY];
/// Longest bench step of one frame, s (a stalled frame does not jump the temperatures).
const MAX_BENCH_STEP_S: f64 = 0.1;

/// The workbench of the lab.
pub struct WorkbenchTool {
    registry: Arc<MaterialRegistry>,
    grid: MicroGrid,
    panel: WorkbenchPanelState,
    brushes: Vec<WorkbenchBrush>,
    brush_ids: Vec<MaterialId>,
    /// Brush index of every material id.
    brush_of: Vec<Option<usize>>,
    compiled: Option<(Arc<CompiledBlackBox>, WorkbenchCompiled)>,
    /// The grid and baked mesh of the last compilation (what "Place in World" places).
    compiled_part: Option<(Arc<MicroGrid>, Arc<MicroMesh>)>,
    /// The window is shown (always in the lab; `M` toggles it in a world).
    pub visible: bool,
    node: Option<BlackBoxNode>,
    bench: Option<WorkbenchBench>,
    stale: bool,
    /// The window changed the grid since [`WorkbenchTool::take_edit`].
    edited: bool,
    error: Option<String>,
}

/// A compiled and baked grid with its figures.
#[derive(Clone)]
pub struct CompiledPart {
    /// The source grid.
    pub grid: Arc<MicroGrid>,
    /// The model (an inert body if `error` is set).
    pub model: Arc<CompiledBlackBox>,
    /// The surface mesh.
    pub mesh: Arc<MicroMesh>,
    /// The figures the panels show.
    pub figures: WorkbenchCompiled,
    /// The shape read as a hand tool.
    pub tool: Option<CompiledTool>,
    /// Why the ports do not work yet.
    pub error: Option<String>,
}

/// Compiles and bakes `grid`; ports that do not work yet leave an inert body.
pub fn compile_part(
    grid: &MicroGrid,
    registry: &MaterialRegistry,
) -> Result<CompiledPart, CompileError> {
    let started = Instant::now();
    let (bb, error) = compile_or_inert(grid, registry)?;
    let mesh = bake_micro_mesh(grid, registry);
    let compile_ms = started.elapsed().as_secs_f64() * 1e3;
    let fuse_part = bb
        .fuse_node
        .and_then(|k| bb.nodes.get(k))
        .map_or_else(String::new, |node| {
            let name = registry
                .get(node.material)
                .map_or("?", |m| m.display_name.as_str());
            if node.hot_spot {
                format!("{name} hot spot")
            } else {
                name.to_owned()
            }
        });
    let figures = WorkbenchCompiled {
        resistance_ohm: bb.port_to_port_resistance_ohm(0, 1),
        mass_g: bb.total_mass_kg * 1e3,
        triangles: mesh.triangle_count(),
        fuse_current_a: bb.fuse_current_a,
        fuse_part,
        compile_ms,
        nodes: bb.nodes.len(),
        cg_iterations: bb.stats.cg_iterations,
        luminous_fraction: bb.luminous_fraction,
        hash: bb.compiled_hash,
    };
    tracing::info!(
        resistance_ohm = figures.resistance_ohm,
        mass_g = figures.mass_g,
        triangles = figures.triangles,
        fuse_a = ?figures.fuse_current_a,
        compile_ms,
        "micro-component compiled"
    );
    Ok(CompiledPart {
        grid: Arc::new(grid.clone()),
        model: Arc::new(bb),
        mesh: Arc::new(mesh),
        figures,
        tool: compile_tool(grid, registry),
        error: error.map(|e| e.to_string()),
    })
}

impl WorkbenchTool {
    /// A workbench with the brushes of `registry` (solid materials, conductors first by
    /// resistivity) and the blueprint or voltage the `--set` overrides ask for.
    pub fn new(registry: Arc<MaterialRegistry>, overrides: &[(String, f32)]) -> Self {
        let mut solids: Vec<(MaterialId, Option<f32>)> = registry
            .iter()
            .filter(|(_, m)| m.phase == Phase::Solid)
            .map(|(id, m)| (id, m.electrical.map(|e| e.resistivity_ohm_m)))
            .collect();
        // Conductors (ascending resistivity) first, then insulators in id order.
        solids.sort_by(|a, b| match (a.1, b.1) {
            (Some(x), Some(y)) => x.total_cmp(&y).then(a.0.cmp(&b.0)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.0.cmp(&b.0),
        });
        let mut brush_of = vec![None; registry.len()];
        let mut brushes = Vec::new();
        let mut brush_ids = Vec::new();
        for (i, (id, rho)) in solids.iter().enumerate() {
            if let Some(m) = registry.get(*id) {
                brush_of[id.index()] = Some(i);
                brushes.push(WorkbenchBrush {
                    name: m.display_name.clone(),
                    color_srgb: [m.color_srgb.0, m.color_srgb.1, m.color_srgb.2],
                    conductor: rho.is_some(),
                });
                brush_ids.push(*id);
            }
        }
        let value = |key| crate::sim_hydro::override_value(overrides, key);
        let mut tool = Self {
            grid: empty_grid(),
            registry,
            panel: WorkbenchPanelState {
                voltage_v: value(VOLTS_KEY).unwrap_or(0.0).clamp(0.0, 24.0),
                ..WorkbenchPanelState::default()
            },
            brushes,
            brush_ids,
            brush_of,
            compiled: None,
            compiled_part: None,
            visible: true,
            node: None,
            bench: None,
            stale: false,
            edited: false,
            error: None,
        };
        let pick = value(BLUEPRINT_KEY).map_or(0, |v| v.round().max(0.0) as usize);
        if let Some(i) = pick.checked_sub(1).filter(|i| *i < Blueprint::ALL.len()) {
            tool.panel.blueprint = i;
            tool.load(i);
            tool.compile();
        }
        tool
    }

    fn load(&mut self, index: usize) {
        let Some(bp) = Blueprint::ALL.get(index) else {
            return;
        };
        match bp.build(&self.registry) {
            Ok(g) => {
                self.grid = g;
                self.stale = true;
                self.error = None;
            }
            Err(e) => self.error = Some(format!("blueprint: {e}")),
        }
    }

    fn compile(&mut self) {
        match compile_part(&self.grid, &self.registry) {
            Ok(CompiledPart { error: Some(e), .. }) => self.error = Some(format!("compile: {e}")),
            Ok(part) => self.adopt_part(&part),
            Err(e) => self.error = Some(format!("compile: {e}")),
        }
    }

    fn adopt_part(&mut self, part: &CompiledPart) {
        self.compiled_part = Some((Arc::clone(&part.grid), Arc::clone(&part.mesh)));
        self.node = Some(BlackBoxNode::new(
            Arc::clone(&part.model),
            REFERENCE_AMBIENT_K as f32,
        ));
        self.compiled = Some((Arc::clone(&part.model), part.figures.clone()));
        self.stale = false;
        self.error = None;
    }

    /// Shows `grid` as it is sculpted in the world, with its compilation if the ports work.
    pub fn show_sculpted(&mut self, grid: &MicroGrid, part: Option<&CompiledPart>) {
        self.grid = grid.clone();
        self.edited = false;
        match part {
            Some(p) if p.error.is_none() => self.adopt_part(p),
            _ => {
                self.stale = true;
                self.error = part.and_then(|p| p.error.clone());
            }
        }
    }

    /// The grid, if the window changed it since the last call.
    pub fn take_edit(&mut self) -> Option<MicroGrid> {
        std::mem::take(&mut self.edited).then(|| self.grid.clone())
    }

    /// The last compiled component (grid, model, mesh), if any.
    pub fn compiled_part(&self) -> Option<(Arc<MicroGrid>, Arc<CompiledBlackBox>, Arc<MicroMesh>)> {
        let (bb, _) = self.compiled.as_ref()?;
        let (grid, mesh) = self.compiled_part.as_ref()?;
        Some((Arc::clone(grid), Arc::clone(bb), Arc::clone(mesh)))
    }

    /// The bench supply settings of the window.
    pub fn supply(&self) -> BenchSupply {
        BenchSupply {
            emf_v: f64::from(self.panel.voltage_v),
            source_resistance_ohm: f64::from(self.panel.source_resistance_mohm) * 1e-3,
        }
    }

    /// Runs the bench for `dt_s` real seconds and draws the window (when visible) with the
    /// placed devices `placed`; returns the window's requests for them.
    pub fn ui(
        &mut self,
        ctx: &egui::Context,
        dt_s: f64,
        placed: &[WorkbenchPlaced],
        bench_supply_on: bool,
        world_status: &str,
    ) -> WorkbenchPanelOutput {
        self.step_bench(dt_s);
        if !self.visible {
            return WorkbenchPanelOutput::default();
        }
        let n = MICRO_DIM;
        let z = self.panel.slice_z.min(n as u8 - 1);
        let mut slice = vec![None; n * n];
        let mut slice_ports = vec![None; n * n];
        for y in 0..n {
            for x in 0..n {
                slice[x + n * y] = self
                    .grid
                    .get((x as u8, y as u8, z))
                    .and_then(|m| self.brush_of.get(m.index()).copied().flatten());
            }
        }
        for (k, port) in self.grid.ports().iter().enumerate() {
            for c in port.cells.iter().filter(|c| c.2 == z) {
                slice_ports[usize::from(c.0) + n * usize::from(c.1)] = Some(k);
            }
        }
        let port_names: Vec<String> = self.grid.ports().iter().map(|p| p.name.clone()).collect();
        let labels: Vec<&str> = Blueprint::ALL.iter().map(|b| b.label()).collect();
        let data = WorkbenchPanelData {
            blueprints: &labels,
            brushes: &self.brushes,
            port_names: &port_names,
            slice: &slice,
            slice_ports: &slice_ports,
            occupied: self.grid.occupied(),
            compiled: self.compiled.as_ref().map(|(_, f)| f),
            stale: self.stale,
            error: self.error.as_deref(),
            bench: self.bench.as_ref(),
            placed,
            bench_supply_on,
            world_status,
        };
        let out = cw_ui::workbench_window(ctx, &mut self.panel, &data);
        if let Some(i) = out.load_blueprint {
            self.load(i);
            self.edited |= self.error.is_none();
        }
        if out.clear {
            self.grid = empty_grid();
            self.stale = true;
            self.edited = true;
        }
        for e in &out.edits {
            let p = (e.x, e.y, z);
            let changed = match self.panel.tool {
                Tool::Paint => {
                    let m = e
                        .add
                        .then(|| self.brush_ids.get(self.panel.brush).copied())
                        .flatten();
                    let before = self.grid.get(p);
                    before != m && self.grid.set(p, m).is_ok()
                }
                Tool::Port(k) => match self.grid.ports().get(k).map(|port| port.id) {
                    Some(id) => self.grid.set_port_cell(id, p, e.add).is_ok(),
                    None => false,
                },
            };
            self.stale |= changed;
            self.edited |= changed;
        }
        if out.compile {
            self.compile();
        }
        if out.reset_bench
            && let Some(node) = self.node.as_mut()
        {
            node.reset();
        }
        out
    }

    /// Luminous flux (lm) the component on the bench gave off in its last step (0 when nothing
    /// runs or it blew).
    pub fn lamp_lumens(&self) -> f64 {
        self.bench
            .as_ref()
            .filter(|b| !b.blown)
            .map_or(0.0, |b| b.light_lm)
    }

    fn step_bench(&mut self, dt_s: f64) {
        let Some(node) = self.node.as_mut() else {
            self.bench = None;
            return;
        };
        let supply = BenchSupply {
            emf_v: f64::from(self.panel.voltage_v),
            source_resistance_ohm: f64::from(self.panel.source_resistance_mohm) * 1e-3,
        };
        let r = node.step_bench(supply, dt_s.clamp(0.0, MAX_BENCH_STEP_S) as f32);
        let failed_part = node
            .state()
            .failed_node
            .and_then(|k| node.model().nodes.get(k))
            .and_then(|n| self.registry.get(n.material))
            .map_or_else(String::new, |m| m.display_name.clone());
        self.bench = Some(WorkbenchBench {
            terminal_v: r.terminal_voltage_v,
            current_a: r.current_a,
            power_w: r.eval.electrical_power_w,
            heat_w: r.eval.heat_power_w,
            light_lm: r.eval.luminous_flux_lm,
            hot_spot_temp_k: r.eval.hot_spot_temp_k,
            max_temp_k: r.eval.max_temp_k,
            blown: r.eval.blown,
            failed_part,
            ledger_ok: node.invariants().is_ok(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workbench_loads_compiles_and_runs_the_lamp() {
        let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let overrides = vec![
            (BLUEPRINT_KEY.to_owned(), 3.0),
            (VOLTS_KEY.to_owned(), 12.0),
        ];
        let mut wb = WorkbenchTool::new(reg, &overrides);
        assert!(wb.error.is_none(), "{:?}", wb.error);
        let (_, figures) = wb.compiled.as_ref().expect("compiled");
        assert!(figures.resistance_ohm > 0.1 && figures.triangles > 0);
        for _ in 0..120 {
            wb.step_bench(1.0 / 60.0);
        }
        let b = wb.bench.as_ref().expect("bench");
        assert!(
            b.current_a > 1.0 && b.light_lm > 0.0 && b.ledger_ok,
            "{b:?}"
        );
        assert!(wb.brushes.first().is_some_and(|b| b.conductor));
    }
}
