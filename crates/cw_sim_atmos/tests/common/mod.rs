//! Shared helpers of the GPU tests: a bare atmosphere grid without a voxel world.

#![allow(dead_code, clippy::expect_used)]

use cw_data::{GAS_CONSTANT_J_MOLK, GasRegistry, MaterialRegistry};
use cw_gpu::{GpuConfig, HeadlessGpu};
use cw_sim_atmos::config::AmbientConfig;
use cw_sim_atmos::units::{CELL_SIZE_M, ENERGY_UNIT_J, MOLE_UNIT_MOL, VOXEL_VOLUME_M3};
use cw_sim_atmos::{
    Ambient, AtmosConfig, AtmosGpu, CellRecord, CellState, GasTables, GridSnapshot, LedgerSample,
    MATTER_ENERGY, MatterStatics, MinimapRequest, QUANTITIES, SLOTS, StepInput, TickOutput,
};

pub mod scene;

/// A GPU device, or `None` (the test is then skipped with a message).
pub fn headless() -> Option<HeadlessGpu> {
    match HeadlessGpu::new_blocking(GpuConfig {
        optional_features: wgpu::Features::TIMESTAMP_QUERY,
        ..GpuConfig::default()
    }) {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("no GPU adapter ({e}); skipping");
            None
        }
    }
}

/// What a test wants a cell to be.
#[derive(Clone, Copy, Debug)]
pub struct RigCell {
    /// Gas voxels (0..=512).
    pub vox: u32,
    /// Open voxel faces towards +x, +y, +z.
    pub plus: [u8; 3],
    /// Open voxel faces towards -x, -y, -z (used at the window border only).
    pub minus: [u8; 3],
    /// Initial state.
    pub state: CellState,
    /// The matter of the cell: statics and enthalpy in J.
    pub matter: Option<(MatterStatics, u32)>,
    /// Statics of the matter without matter (a gas cell with contacts to matter next to it).
    pub matter_statics_only: Option<MatterStatics>,
}

impl RigCell {
    /// A solid cell.
    pub fn solid() -> Self {
        Self {
            vox: 0,
            plus: [0; 3],
            minus: [0; 3],
            state: CellState::default(),
            matter: None,
            matter_statics_only: None,
        }
    }

    /// A gas cell, all faces open.
    pub fn open(state: CellState) -> Self {
        Self {
            vox: 512,
            plus: [64; 3],
            minus: [64; 3],
            state,
            matter: None,
            matter_statics_only: None,
        }
    }

    /// With matter of these statics at the temperature `t_k`.
    pub fn with_matter(mut self, statics: MatterStatics, t_k: f64) -> Self {
        let e = statics.enthalpy_j(t_k).round() as u32;
        self.matter = Some((statics, e));
        self
    }
}

/// A bare grid: `n` cells, origin slot (0, 0, 0), driven tick by tick.
/// Buffers drained between a tick's step and finish, as a function of the tick.
pub type DrainsPerTick = fn(u32) -> usize;

pub struct Rig {
    pub gpu: AtmosGpu,
    pub n: [u32; 3],
    pub tick: u32,
    pub substeps: u32,
    /// Use this many substeps every tick instead of following the CFL fraction.
    pub fixed_substeps: Option<u32>,
    pub gases: GasTables,
    pub ambient: Ambient,
    /// Height of the bottom of the window in metres above sea level.
    pub base_m: f64,
    pub ledger_totals: LedgerSample,
    /// Run the heat pass every this many ticks with this step in seconds.
    pub heat: Option<(u32, f32)>,
    pub heat_events: Vec<cw_sim_atmos::HeatEvents>,
    /// A deferred submit queue and the number of buffers drained (one per call, as render
    /// frames would) between each tick's step and finish, as a function of the tick.
    pub deferred: Option<(cw_gpu::SimSubmitQueue, DrainsPerTick)>,
    _keep: HeadlessGpu,
}

impl Rig {
    /// Builds the grid with a standard atmosphere of the given lapse rate whose sea level is at
    /// the bottom of the window plus `base_m`... the window's local level `y` has its centre
    /// `(y + 0.5) * 0.8 + base_m` metres above sea level.
    pub fn new(gpu: HeadlessGpu, n: [u32; 3], lapse_k_m: f64, base_m: f64) -> Self {
        Self::with_config(gpu, n, lapse_k_m, base_m, |_| {})
    }

    /// Routes the ticks through a deferred submit queue drained `drains(tick)` buffers a tick.
    pub fn defer(&mut self, drains: fn(u32) -> usize) {
        let q = cw_gpu::SimSubmitQueue::deferred();
        self.gpu.set_submit_queue(q.clone());
        self.deferred = Some((q, drains));
    }

    /// Like [`Rig::new`] with changes to the configuration.
    pub fn with_config(
        gpu: HeadlessGpu,
        n: [u32; 3],
        lapse_k_m: f64,
        base_m: f64,
        tweak: impl FnOnce(&mut AtmosConfig),
    ) -> Self {
        let gases_reg = GasRegistry::load_bundled().expect("gases");
        let materials = MaterialRegistry::load_bundled().expect("materials");
        let air = materials
            .get(materials.id_of("air").expect("air"))
            .expect("air");
        let x = gases_reg.mole_fractions(air).expect("composition");
        let gases = GasTables::new(&gases_reg);
        let mut cfg = AtmosConfig {
            window_cells: n,
            ambient: AmbientConfig {
                lapse_k_m,
                sea_level_y_m: 0.0,
                ..AmbientConfig::default()
            },
            ..AtmosConfig::default()
        };
        tweak(&mut cfg);
        let ambient = Ambient::new(cfg.ambient.clone(), &gases, &x);
        let mut gpu_grid =
            AtmosGpu::new(gpu.device.clone(), gpu.queue.clone(), &cfg, &gases).expect("grid");
        let levels: Vec<_> = (-1..=n[1] as i32)
            .map(|y| ambient.level((f64::from(y) + 0.5) * CELL_SIZE_M + base_m))
            .collect();
        gpu_grid.set_ambient(&levels);
        Self {
            gpu: gpu_grid,
            n,
            tick: 0,
            substeps: 1,
            fixed_substeps: None,
            gases,
            ambient,
            base_m,
            ledger_totals: LedgerSample::default(),
            heat: None,
            heat_events: Vec::new(),
            deferred: None,
            _keep: gpu,
        }
    }

    /// The world height of the centre of local level `y`.
    pub fn level_m(&self, y: u32) -> f64 {
        (f64::from(y) + 0.5) * CELL_SIZE_M + self.base_m
    }

    /// Slot of local cell `c`.
    pub fn slot(&self, c: [u32; 3]) -> u32 {
        (c[2] * self.n[1] + c[1]) * self.n[0] + c[0]
    }

    /// Ambient air filling a whole cell at local level `y`.
    pub fn ambient_state(&self, y: u32, vox: u32) -> CellState {
        self.ambient.fill(self.level_m(y), vox)
    }

    /// Sets every cell, with the closure telling what it is.
    pub fn init(&mut self, f: impl Fn([u32; 3]) -> RigCell) {
        let mut records = Vec::new();
        for z in 0..self.n[2] {
            for y in 0..self.n[1] {
                for x in 0..self.n[0] {
                    let c = f([x, y, z]);
                    let s0 = c.vox
                        | (u32::from(c.minus[0]) << 10)
                        | (u32::from(c.minus[1]) << 17)
                        | (u32::from(c.minus[2]) << 24);
                    let s1 = u32::from(c.plus[0])
                        | (u32::from(c.plus[1]) << 8)
                        | (u32::from(c.plus[2]) << 16);
                    let mut r = CellRecord {
                        slot: self.slot([x, y, z]),
                        mode: CellRecord::INIT | CellRecord::STATIC,
                        s0,
                        s1,
                        energy: c.state.energy,
                        ..CellRecord::default()
                    };
                    r.n = c.state.moles;
                    if let Some((m, e)) = c.matter {
                        r.matter_statics = m.words();
                        r.mode |= CellRecord::INIT_MATTER;
                        r.matter = e;
                    } else if let Some(m) = c.matter_statics_only {
                        r.matter_statics = m.words();
                    }
                    records.push(r);
                }
            }
        }
        self.gpu
            .apply_updates(&records, [0, 0, 0], false)
            .expect("init");
    }

    /// Runs one tick (substeps follow the largest fraction seen) and returns its results.
    pub fn step(&mut self, with_ledger: bool) -> TickOutput {
        self.step_with(with_ledger, None)
    }

    /// Like [`Rig::step`] with a debug slice.
    pub fn step_with(&mut self, with_ledger: bool, minimap: Option<MinimapRequest>) -> TickOutput {
        let substeps = self.fixed_substeps.unwrap_or(self.substeps);
        let pending = self.gpu.step(&StepInput {
            tick: self.tick,
            substeps,
            origin_slot: [0, 0, 0],
            with_ledger,
            minimap,
            heat_dt_s: self
                .heat
                .filter(|(n, _)| self.tick.is_multiple_of(*n))
                .map(|(_, dt)| dt),
            probes: Vec::new(),
        });
        if let Some((q, drains)) = &self.deferred {
            for _ in 0..drains(self.tick) {
                q.drain(&self._keep.queue, 0.0, std::time::Duration::MAX);
            }
        }
        self.tick += 1;
        let out = self.gpu.finish(pending).expect("tick results");
        let per_tick = out.max_fraction * substeps as f32;
        let want = (per_tick / 0.25).ceil().clamp(1.0, 8.0) as u32;
        self.substeps = self.fixed_substeps.unwrap_or(want);
        if let Some(e) = &out.heat_events {
            self.heat_events.push(e.clone());
        }
        if let Some(l) = &out.ledger {
            for q in 0..QUANTITIES {
                self.ledger_totals.exported[q] += l.exported[q];
                self.ledger_totals.imported[q] += l.imported[q];
            }
            self.ledger_totals.totals = l.totals;
        }
        out
    }

    /// Adds a source term to a cell (applied at the next scatter).
    pub fn add(&mut self, c: [u32; 3], deltas: [i32; SLOTS], energy_mj: i32) {
        let r = CellRecord::add(self.slot(c), deltas, energy_mj);
        self.gpu.apply_updates(&[r], [0, 0, 0], false).expect("add");
    }

    pub fn snapshot(&self) -> GridSnapshot {
        self.gpu.snapshot().expect("snapshot")
    }

    /// Pressure in Pa of a cell of a snapshot.
    pub fn pressure_pa(&self, s: &GridSnapshot, c: [u32; 3]) -> f64 {
        let slot = self.slot(c) as usize;
        let cell = s.cell(slot);
        let vox = f64::from(cell.s0 & 1023);
        let t = self.temperature_k(s, c);
        let n_gas: f64 = (0..SLOTS)
            .map(|i| f64::from(cell.moles[i]) * self.gases.pressure_weight[i])
            .sum::<f64>()
            * MOLE_UNIT_MOL;
        n_gas * GAS_CONSTANT_J_MOLK * t / (vox * VOXEL_VOLUME_M3)
    }

    /// Temperature in K of a cell of a snapshot.
    pub fn temperature_k(&self, s: &GridSnapshot, c: [u32; 3]) -> f64 {
        let cell = s.cell(self.slot(c) as usize);
        let cv: f64 = (0..SLOTS)
            .map(|i| f64::from(cell.moles[i]) * MOLE_UNIT_MOL * self.gases.cv_j_molk[i])
            .sum();
        f64::from(cell.energy) * ENERGY_UNIT_J / cv
    }

    /// Totals of the window by quantity (species slots, then energy).
    pub fn totals(s: &GridSnapshot) -> [u64; QUANTITIES] {
        let mut t = [0u64; QUANTITIES];
        for (i, &m) in s.moles.iter().enumerate() {
            t[i % SLOTS] += u64::from(m);
        }
        t[SLOTS] = s.energy.iter().map(|&e| u64::from(e)).sum();
        t[MATTER_ENERGY] = s.matter.iter().map(|&e| u64::from(e)).sum();
        t
    }

    /// Tells the kernels which vapour condenses.
    pub fn set_vapour(&mut self, vapour: &cw_sim_atmos::heat::Vapour) {
        self.gpu.set_vapour(Some(vapour));
    }

    /// Temperature in K of the matter of a cell of a snapshot (0 where there is none).
    pub fn matter_temperature_k(&self, s: &GridSnapshot, c: [u32; 3]) -> f64 {
        let slot = self.slot(c) as usize;
        let m = MatterStatics::from_words(&s.matter_stat[slot * 8..slot * 8 + 8]);
        m.temperature_k(f64::from(s.matter[slot]))
    }

    /// Enthalpy of the matter of a cell in J.
    pub fn matter_j(&self, s: &GridSnapshot, c: [u32; 3]) -> u64 {
        u64::from(s.matter[self.slot(c) as usize])
    }
}

/// What a cell of a heat scene is made of: a full cell of gas, or a full cell of matter.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// Gas in this state.
    Gas(CellState),
    /// Matter with these statics (contacts are filled in from the neighbours) at this
    /// temperature in K.
    Matter(MatterStatics, f64),
}

impl Rig {
    /// Fills the window with a scene of whole cells of gas and matter. The contacts between the
    /// cells (open faces for gas, gas-matter, matter-gas and matter-matter for the heat
    /// exchange) follow from the kinds of neighbours; the border of the window is closed.
    pub fn init_scene(&mut self, kind: impl Fn([i32; 3]) -> Kind) {
        let n = self.n;
        let at = |c: [i32; 3]| -> Option<Kind> {
            let inside = (0..3).all(|a| c[a] >= 0 && c[a] < n[a] as i32);
            inside.then(|| kind(c))
        };
        self.init(|c| {
            let ci = [c[0] as i32, c[1] as i32, c[2] as i32];
            let me = kind(ci);
            let mut cell = match me {
                Kind::Gas(state) => RigCell::open(state),
                Kind::Matter(..) => RigCell::solid(),
            };
            cell.minus = [0; 3];
            let mut m = match me {
                Kind::Matter(statics, _) => statics,
                Kind::Gas(_) => MatterStatics::default(),
            };
            m.mm = [0; 3];
            m.gm = [0; 3];
            m.mg = [0; 3];
            for a in 0..3 {
                let mut o = ci;
                o[a] += 1;
                let other = at(o);
                cell.plus[a] = 0;
                match (me, other) {
                    (Kind::Gas(_), Some(Kind::Gas(_))) => cell.plus[a] = 64,
                    (Kind::Gas(_), Some(Kind::Matter(..))) => m.gm[a] = 64,
                    (Kind::Matter(..), Some(Kind::Gas(_))) => m.mg[a] = 64,
                    (Kind::Matter(..), Some(Kind::Matter(..))) => m.mm[a] = 64,
                    _ => {}
                }
            }
            if let Kind::Matter(statics, t) = me {
                cell.matter = Some((m, statics.enthalpy_j(t).round() as u32));
            } else {
                // A cell of gas has no matter, but its contacts with matter are listed.
                cell.matter = None;
                if m.gm != [0; 3] {
                    cell.matter_statics_only = Some(m);
                }
            }
            cell
        });
    }
}
