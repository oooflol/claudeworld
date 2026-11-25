//! GPU cost of a tick on the default window (160 x 120 x 160 cells): calm, with a slab of tiles
//! awake, and with all of them awake. Run with
//! `cargo test --release -p cw_sim_atmos --test bench -- --ignored --nocapture`.

#![allow(clippy::expect_used)]

mod common;

use common::{Rig, RigCell, headless};
use cw_sim_atmos::CellState;

fn hash(x: u32, y: u32, z: u32) -> u32 {
    let mut h =
        x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ z.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^ (h >> 13)
}

/// `(tiles awake, gpu ms)` of ticks 2 to 5 for a window in which the first `slab_tiles` of the 20
/// tile columns along x carry random energy noise of 0.5 % (one substep per tick, so the noise
/// has not spread far yet).
fn run(slab_tiles: u32) -> Option<Vec<(u32, f32)>> {
    let gpu = headless()?;
    let n = [160u32, 120, 160];
    let mut rig = Rig::new(gpu, n, 0.0065, 80.0);
    let amb: Vec<CellState> = (0..n[1]).map(|y| rig.ambient_state(y, 512)).collect();
    rig.init(|c| {
        let mut state = amb[c[1] as usize];
        if c[0] / 8 < slab_tiles {
            let noise = 1.0 + 0.005 * (f64::from(hash(c[0], c[1], c[2]) % 2001) / 1000.0 - 1.0);
            state.energy = (f64::from(state.energy) * noise) as u32;
        }
        RigCell::open(state)
    });
    rig.fixed_substeps = Some(1);
    let mut out = Vec::new();
    for t in 0..6 {
        let o = rig.step(false);
        if t >= 2 {
            out.push((o.awake_tiles, o.gpu_ms.unwrap_or(0.0)));
        }
    }
    Some(out)
}

#[test]
#[ignore = "benchmark"]
fn bench_window_cost() {
    for slab in [0u32, 1, 2, 4, 20] {
        if let Some(ticks) = run(slab) {
            let line: Vec<String> = ticks
                .iter()
                .map(|(a, ms)| format!("{a} tiles {ms:.3} ms"))
                .collect();
            println!(
                "noise in {slab:>2} of 20 tile columns: {}",
                line.join(" | ")
            );
        }
    }
}
