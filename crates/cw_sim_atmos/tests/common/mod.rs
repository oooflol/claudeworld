//! Shared helpers of the GPU tests: a bare atmosphere grid without a voxel world.

#![allow(dead_code, clippy::expect_used)]

use cw_data::{GAS_CONSTANT_J_MOLK, GasRegistry, MaterialRegistry};
use cw_gpu::{GpuConfig, HeadlessGpu};
use cw_sim_atmos::config::AmbientConfig;
use cw_sim_atmos::units::{CELL_SIZE_M, ENERGY_UNIT_J, MOLE_UNIT_MOL, VOXEL_VOLUME_M3};
use cw_sim_atmos::{
    Ambient, AtmosConfig, AtmosGpu, CellRecord, CellState, GasTables, GridSnapshot, LedgerSample,
    MinimapRequest, QUANTITIES, SLOTS, StepInput, TickOutput,
};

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
}

impl RigCell {
    /// A solid cell.
    pub fn solid() -> Self {
        Self {
            vox: 0,
            plus: [0; 3],
            minus: [0; 3],
            state: CellState::default(),
        }
    }

    /// A gas cell, all faces open.
    pub fn open(state: CellState) -> Self {
        Self {
            vox: 512,
            plus: [64; 3],
            minus: [64; 3],
            state,
        }
    }
}

/// A bare grid: `n` cells, origin slot (0, 0, 0), driven tick by tick.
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
    _keep: HeadlessGpu,
}

impl Rig {
    /// Builds the grid with a standard atmosphere of the given lapse rate whose sea level is at
    /// the bottom of the window plus `base_m`... the window's local level `y` has its centre
    /// `(y + 0.5) * 0.8 + base_m` metres above sea level.
    pub fn new(gpu: HeadlessGpu, n: [u32; 3], lapse_k_m: f64, base_m: f64) -> Self {
        Self::with_config(gpu, n, lapse_k_m, base_m, |_| {})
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
        });
        self.tick += 1;
        let out = self.gpu.finish(pending).expect("tick results");
        let per_tick = out.max_fraction * substeps as f32;
        let want = (per_tick / 0.25).ceil().clamp(1.0, 8.0) as u32;
        self.substeps = self.fixed_substeps.unwrap_or(want);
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
        t
    }
}
