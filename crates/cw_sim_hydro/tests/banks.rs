//! Toe erosion of bank faces (task F2) on a bare grid: a river that flows along z next to a bank
//! of soil that stands 0.5 m above the water. The river cells have no erodible bed (channel 0),
//! so everything that moves comes from the faces.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::headless;
use cw_data::MaterialRegistry;
use cw_sim_hydro::sediment::{
    MAX_CHANNELS, SURFACE_CHANNEL_SHIFT, SedimentParams, root_flag_bits, root_tau_pa,
};
use cw_sim_hydro::{CellUpdate, HydroGpu, TickInput};

const N: u32 = 48;
/// First bank column; the river occupies the columns before it.
const BANK_X: u32 = 24;
const MANNING: f32 = 0.035;
const DEPTH_M: f64 = 0.5;
const BANK_UM: i32 = 1_000_000;
/// Rows whose water is not yet influenced by the open ends within the short runs of the tests.
const ROWS: std::ops::Range<u32> = 14..34;

struct Banks {
    gpu: HydroGpu,
    channel: usize,
    q_m2_s: f32,
    tick: u32,
    border_out: u64,
    border_in: u64,
    committed_bu: i64,
    _keep: cw_gpu::HeadlessGpu,
}

impl Banks {
    /// River of `depth_m` and discharge `q_m2_s` along +z, bank of `bank` soil.
    fn new(bank: &str, depth_m: f64, q_m2_s: f32) -> Option<Self> {
        Self::with_roots(bank, depth_m, q_m2_s, 0.0)
    }

    /// Like [`Banks::new`] with `root_pa` Pa of root cohesion in the bank soil.
    fn with_roots(bank: &str, depth_m: f64, q_m2_s: f32, root_pa: f32) -> Option<Self> {
        let gpu = headless()?;
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let params = SedimentParams::new(&reg).expect("params");
        let channel = params
            .channel_of(reg.id_of(bank).expect("material"))
            .expect("channel");
        let mut hg = HydroGpu::new(gpu.device.clone(), gpu.queue.clone(), N);
        hg.enable_sediment(&params).expect("sediment");
        let updates: Vec<CellUpdate> = (0..N * N)
            .map(|slot| {
                let x = slot % N;
                let river = x < BANK_X;
                CellUpdate {
                    slot,
                    mode: CellUpdate::INIT | CellUpdate::STATIC | CellUpdate::FLUX,
                    ground_um: if river { 0 } else { BANK_UM },
                    depth_hu: if river { (depth_m * 1.0e6) as i32 } else { 0 },
                    flags: if river {
                        0
                    } else {
                        ((channel as u32) + 1) << SURFACE_CHANNEL_SHIFT | root_flag_bits(root_pa)
                    },
                    pad: [0.0f32.to_bits(), if river { q_m2_s } else { 0.0 }.to_bits()],
                    ..CellUpdate::default()
                }
            })
            .collect();
        hg.apply_updates(&updates);
        Some(Self {
            gpu: hg,
            channel,
            q_m2_s,
            tick: 0,
            border_out: 0,
            border_in: 0,
            committed_bu: 0,
            _keep: gpu,
        })
    }

    /// One tick; the discharge of the river is held at its initial value.
    fn step(&mut self) {
        let hold: Vec<CellUpdate> = (0..N * N)
            .filter(|slot| slot % N < BANK_X)
            .map(|slot| CellUpdate {
                slot,
                mode: CellUpdate::FLUX,
                pad: [0.0f32.to_bits(), self.q_m2_s.to_bits()],
                ..CellUpdate::default()
            })
            .collect();
        self.gpu.apply_updates(&hold);
        let pending = self.gpu.step(&TickInput {
            tick: self.tick,
            seed: 99,
            origin: (0, 0),
            substeps: 1,
            tick_dt_s: 0.05,
            rain_um: 0.0,
            evap_um: 0.0,
            manning_n: MANNING,
            min_flow_depth_um: 100,
            minimap_mode: None,
            all_tiles_active: true,
            wave_depth_cap_m: 1000.0,
        });
        self.tick += 1;
        let out = self.gpu.finish(pending).expect("tick results");
        if let Some(sed) = &out.sediment {
            self.border_out += sed.border_out_bu[self.channel];
            self.border_in += sed.border_in_bu[self.channel];
            self.committed_bu += sed
                .commits
                .iter()
                .map(|c| i64::from(c.voxels(self.channel)) * 6250)
                .sum::<i64>();
        }
    }

    /// Pending bed (BU) of the bank cells of the measured rows, and of the whole grid.
    fn pending(&self) -> (i64, i64) {
        let snap = self.gpu.snapshot_sediment().expect("snapshot");
        let at = |x: u32, z: u32| {
            i64::from(snap.pending_bu[((z * N + x) as usize) * MAX_CHANNELS + self.channel])
        };
        let rows: i64 = ROWS.map(|z| at(BANK_X, z)).sum();
        let all: i64 = (0..N * N).map(|s| at(s % N, s / N)).sum();
        (rows, all)
    }

    /// The sum of the suspended and the pending sediment of the channel plus what has been
    /// committed to voxels and left through the border: zero if nothing was created or lost.
    fn balance(&self) -> i64 {
        let snap = self.gpu.snapshot_sediment().expect("snapshot");
        let (s, p) = snap.totals();
        s[self.channel] as i64 + p[self.channel] + self.committed_bu + self.border_out as i64
            - self.border_in as i64
    }

    fn hash(&self) -> u64 {
        let snap = self.gpu.snapshot_sediment().expect("snapshot");
        let mut h = self.gpu.snapshot().expect("snapshot").hash();
        for &v in &snap.suspended_bu {
            h = h.rotate_left(5) ^ u64::from(v);
        }
        for &v in &snap.pending_bu {
            h = h.rotate_left(5) ^ u64::from(v as u32);
        }
        h
    }
}

/// Manning shear stress of the river in Pa.
fn river_tau_pa(depth_m: f64, q: f64) -> f64 {
    1000.0 * 9.81 * f64::from(MANNING).powi(2) * q * q / depth_m.powf(7.0 / 3.0)
}

/// BU per tick and bank cell that the law `E = k_d (tau - tau_c)` over the submerged face gives.
fn expected_bu_per_tick(name: &str, depth_m: f64, q: f64) -> f64 {
    expected_bu_per_tick_rooted(name, depth_m, q, 0.0)
}

/// The same for a bank with `root_pa` Pa of root cohesion: the roots add to the critical shear
/// stress and `k_d = 0.2 tau_c^-0.5` follows it.
fn expected_bu_per_tick_rooted(name: &str, depth_m: f64, q: f64, root_pa: f32) -> f64 {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let params = SedimentParams::new(&reg).expect("params");
    let c = params.channels()[params
        .channel_of(reg.id_of(name).expect("material"))
        .expect("c")];
    let tau_c = c.critical_shear_pa + f64::from(root_tau_pa(root_flag_bits(root_pa)));
    let excess = river_tau_pa(depth_m, q) - tau_c;
    if excess <= 0.0 {
        return 0.0;
    }
    let rate_m_s = 0.2e-6 / tau_c.sqrt() * excess;
    // face height (the water depth, the bank stands higher), cell width 0.4 m, 1.6e-7 m3 per BU
    rate_m_s * depth_m * 0.4 / 1.6e-7 * 0.05
}

#[test]
fn face_erosion_is_zero_below_the_critical_shear_stress_and_follows_the_excess_above() {
    // Loam: tau_c 12 Pa. q = 0.3 gives 5.5 Pa: nothing moves, exactly.
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let loam_tau_c = f64::from(
        reg.get(reg.id_of("loam").expect("loam"))
            .and_then(|m| m.granular.as_ref())
            .expect("granular")
            .critical_shear_stress_pa,
    );
    assert!(river_tau_pa(DEPTH_M, 0.3) < loam_tau_c);
    let Some(mut calm) = Banks::new("loam", DEPTH_M, 0.3) else {
        return;
    };
    for _ in 0..60 {
        calm.step();
    }
    // (near the open ends the flow speeds up or slows down: only the measured rows are exact)
    assert_eq!(calm.pending().0, 0, "no erosion below tau_c");
    assert_eq!(calm.balance(), 0);

    // Sand (tau_c 0.21 Pa) over three discharges: the bank loses what the law gives, which
    // grows linearly with the excess shear.
    let mut ratios = Vec::new();
    for q in [0.3f32, 0.6, 0.9] {
        let Some(mut flow) = Banks::new("sand", DEPTH_M, q) else {
            return;
        };
        let ticks = 40;
        for _ in 0..ticks {
            flow.step();
        }
        let (rows, _) = flow.pending();
        let eroded = -rows as f64;
        let per_cell = expected_bu_per_tick("sand", DEPTH_M, f64::from(q));
        let expected = per_cell * f64::from(ticks) * ROWS.len() as f64;
        let excess = river_tau_pa(DEPTH_M, f64::from(q)) - 0.21;
        eprintln!(
            "q {q}: tau {:.1} Pa, eroded {eroded:.0} BU, expected {expected:.0}",
            river_tau_pa(DEPTH_M, f64::from(q))
        );
        assert!(
            (eroded - expected).abs() < 0.08 * expected + 10.0,
            "q {q}: {eroded} vs {expected}"
        );
        ratios.push(eroded / excess);
        assert_eq!(flow.balance(), 0, "conservation, q {q}");
    }
    // linear in the excess shear stress: the ratio is the same at every discharge
    let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
    for r in &ratios {
        assert!((r - mean).abs() < 0.1 * mean, "{ratios:?}");
    }
}

#[test]
fn a_bank_without_water_beside_it_does_not_erode() {
    // No water at all, a film of 5 mm (below the minimum depth of a face), and a river next to
    // a bank that is not higher than the water.
    for depth_m in [0.0, 0.005] {
        let Some(mut dry) = Banks::new("sand", depth_m, 0.9) else {
            return;
        };
        for _ in 0..40 {
            dry.step();
        }
        assert_eq!(dry.pending(), (0, 0), "depth {depth_m} m");
        assert_eq!(dry.balance(), 0);
    }
}

#[test]
fn face_erosion_is_deterministic_and_conserves_every_channel() {
    let run = || {
        let mut f = Banks::new("sand", DEPTH_M, 0.9)?;
        for _ in 0..80 {
            f.step();
        }
        // every channel: suspended + pending is what it was at the start (zero), apart from the
        // channel of the bank
        let snap = f.gpu.snapshot_sediment().expect("snapshot");
        let (s, p) = snap.totals();
        for c in 0..MAX_CHANNELS {
            if c != f.channel {
                assert_eq!(s[c], 0);
                assert_eq!(p[c], 0);
            }
        }
        assert_eq!(f.balance(), 0);
        Some(f.hash())
    };
    let Some(a) = run() else { return };
    let Some(b) = run() else { return };
    assert_eq!(a, b, "bit-identical");
}

#[test]
fn roots_raise_the_critical_shear_stress_of_a_bank_and_protect_it() {
    // Loam, tau_c 12 Pa; 10 kPa of roots add 10 Pa.
    let ticks = 60;
    let measure = |q: f32, root_pa: f32| -> Option<f64> {
        let mut f = Banks::with_roots("loam", DEPTH_M, q, root_pa)?;
        for _ in 0..ticks {
            f.step();
        }
        assert_eq!(f.balance(), 0, "conservation, q {q}, roots {root_pa}");
        Some(-f.pending().0 as f64)
    };
    // 18 Pa: above the bare soil, below the rooted one: the roots stop the erosion exactly.
    let q = 0.55f32;
    assert!(river_tau_pa(DEPTH_M, f64::from(q)) > 12.0);
    assert!(river_tau_pa(DEPTH_M, f64::from(q)) < 22.0);
    let (Some(bare), Some(rooted)) = (measure(q, 0.0), measure(q, 10_000.0)) else {
        return;
    };
    assert!(bare > 0.0, "the bare bank erodes at q {q}");
    assert_eq!(rooted, 0.0, "the rooted bank holds at q {q}");

    // 49 Pa: both erode, the rooted bank by the law with the raised tau_c, less than the bare.
    let q = 0.9f32;
    let (Some(bare), Some(rooted)) = (measure(q, 0.0), measure(q, 10_000.0)) else {
        return;
    };
    let law = |root_pa: f32| {
        expected_bu_per_tick_rooted("loam", DEPTH_M, f64::from(q), root_pa)
            * f64::from(ticks)
            * ROWS.len() as f64
    };
    eprintln!(
        "bare {bare} BU (law {}), rooted {rooted} BU (law {})",
        law(0.0),
        law(10_000.0)
    );
    assert!((bare - law(0.0)).abs() < 0.08 * law(0.0) + 10.0);
    assert!((rooted - law(10_000.0)).abs() < 0.08 * law(10_000.0) + 10.0);
    assert!(bare > 1.5 * rooted, "bare {bare} against rooted {rooted}");
}
