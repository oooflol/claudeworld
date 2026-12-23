//! Probe: orientation of cliff risers relative to the plan contours ("fins" when they run down
//! the fall line). Samples the surface on a 0.25 m grid; riser samples have |grad h| > 4 on plan
//! slope > 0.6, and their angle to the contour is printed as quartiles.
//!
//! `cargo run --release -p cw_worldgen --example fin_probe -- <plan.bin> <x0_m> <z0_m> <size_m>`
//!
//! Round-5 gate on the seed-1 vista (`plan.bin 1970 1970 260`; main before the fix: p50 34°, 38 % > 45°): median ≤ 16° and share > 45° ≤ 18 %.

use cw_data::MaterialRegistry;
use cw_worldgen::{PlanChunkSource, WorldPlan, WorldgenData};
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [plan_path, x0, z0, size] = args.as_slice() else {
        return Err("usage: fin_probe <plan.bin> <x0_m> <z0_m> <size_m>".into());
    };
    let (x0, z0, size): (f32, f32, f32) = (x0.parse()?, z0.parse()?, size.parse()?);
    let registry = MaterialRegistry::load_bundled()?;
    let data = WorldgenData::load_bundled(&registry)?;
    let plan = Arc::new(WorldPlan::load(std::path::Path::new(plan_path))?);
    let src = PlanChunkSource::new(plan.clone(), &registry, &data)?;
    let d = 0.25f32;
    let n = (size / d) as usize;
    let mut h = vec![0f32; n * n];
    for j in 0..n {
        for i in 0..n {
            h[j * n + i] = src.surface_height_m(x0 + i as f32 * d, z0 + j as f32 * d);
        }
    }
    let mut angles: Vec<f32> = Vec::new();
    let mut base_sum = 0.0f64;
    for j in 1..n - 1 {
        for i in 1..n - 1 {
            let gx = (h[j * n + i + 1] - h[j * n + i - 1]) / (2.0 * d);
            let gz = (h[(j + 1) * n + i] - h[(j - 1) * n + i]) / (2.0 * d);
            let gm = (gx * gx + gz * gz).sqrt();
            if gm < 4.0 {
                continue;
            }
            let (x, z) = (x0 + i as f32 * d, z0 + j as f32 * d);
            if plan.slope(x, z) < 0.6 {
                continue;
            }
            let px = (plan.height_m(x + 2.0, z) - plan.height_m(x - 2.0, z)) / 4.0;
            let pz = (plan.height_m(x, z + 2.0) - plan.height_m(x, z - 2.0)) / 4.0;
            let pm = (px * px + pz * pz).sqrt();
            if pm < 1e-3 {
                continue;
            }
            let c = ((gx * px + gz * pz) / (gm * pm)).abs().min(1.0);
            angles.push(c.acos().to_degrees());
            base_sum += plan.height_m(x, z) as f64;
        }
    }
    angles.sort_by(f32::total_cmp);
    let k = angles.len();
    if k == 0 {
        println!("no riser samples");
        return Ok(());
    }
    let frac45 = angles.iter().filter(|&&a| a > 45.0).count() as f32 / k as f32;
    println!(
        "riser_samples={} mean_base_m={:.0} angle_p25={:.0} p50={:.0} p75={:.0} frac_gt45={:.2}",
        k,
        base_sum / k as f64,
        angles[k / 4],
        angles[k / 2],
        angles[3 * k / 4],
        frac45
    );
    Ok(())
}
