//! Shared helpers of the GPU tests: a bare hydro grid without a voxel world.

#![allow(dead_code, clippy::expect_used)]

use cw_gpu::{GpuConfig, HeadlessGpu};
use cw_sim_hydro::{CellUpdate, GridSnapshot, HydroGpu, TickInput, TickOutput};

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

/// Soil parameters of a cell.
#[derive(Clone, Copy, Debug, Default)]
pub struct Soil {
    pub cap_hu: u32,
    pub ks_um_s: f32,
    pub kb_um_s: f32,
}

/// A bare grid: `n x n` cells, origin (0, 0), driven tick by tick.
pub struct Rig {
    pub gpu: HydroGpu,
    pub n: u32,
    pub tick: u32,
    pub manning: f32,
    _keep: HeadlessGpu,
}

impl Rig {
    /// Builds the grid; `cell(x, z)` gives `(ground_um, depth_hu, soil)` of every cell.
    pub fn new(
        gpu: HeadlessGpu,
        n: u32,
        manning: f32,
        cell: impl Fn(u32, u32) -> (i32, i32, Soil),
    ) -> Self {
        let mut hg = HydroGpu::new(gpu.device.clone(), gpu.queue.clone(), n);
        let mut updates = Vec::new();
        for z in 0..n {
            for x in 0..n {
                let (ground, depth, soil) = cell(x, z);
                updates.push(CellUpdate {
                    slot: z * n + x,
                    mode: CellUpdate::INIT | CellUpdate::STATIC,
                    ground_um: ground,
                    depth_hu: depth,
                    soil_w_hu: 0,
                    soil_cap_hu: soil.cap_hu,
                    ks_bits: soil.ks_um_s.to_bits(),
                    kb_bits: soil.kb_um_s.to_bits(),
                    flags: 0,
                    add_depth_hu: 0,
                    pad: [0; 2],
                });
            }
        }
        hg.apply_updates(&updates);
        Self {
            gpu: hg,
            n,
            tick: 0,
            manning,
            _keep: gpu,
        }
    }

    /// Runs one tick and returns its results.
    pub fn step(&mut self, substeps: u32, rain_um: f32, evap_um: f32) -> TickOutput {
        let pending = self.gpu.step(&TickInput {
            tick: self.tick,
            seed: 12345,
            origin: (0, 0),
            substeps,
            tick_dt_s: 0.05,
            rain_um,
            evap_um,
            manning_n: self.manning,
            min_flow_depth_um: 100,
            minimap_mode: None,
            all_tiles_active: self.tick == 0 || std::env::var("HYDRO_FORCE").is_ok(),
            wave_depth_cap_m: 1000.0,
        });
        self.tick += 1;
        self.gpu.finish(pending).expect("tick results")
    }

    pub fn snapshot(&self) -> GridSnapshot {
        self.gpu.snapshot().expect("snapshot")
    }
}
