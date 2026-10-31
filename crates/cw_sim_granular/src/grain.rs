//! Falling and sliding grains (B2): particles that left the voxel grid and will come back as
//! exactly one voxel each.

use crate::props::{Class, GRAVITY_M_S2, Props, Reader};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::glam::{IVec3, Vec3};
use cw_voxel::{Voxel, VoxelWorld};

/// Speed cap in m/s. Air drag is neglected below it (a compact grain or clod of 10 cm reaches
/// well over this speed only after more than 80 m of fall, beyond the height of the world's
/// relief); above it the cap bounds the swept distance per tick to 2 m.
pub const TERMINAL_SPEED_M_S: f32 = 40.0;
/// Horizontal speed below which a grain in contact with the ground comes to rest (m/s).
pub const REST_SPEED_M_S: f32 = 0.15;
/// How far above its cell a grain starting inside a solid is searched for free space (voxels).
const UNSTUCK_CELLS: i32 = 64;
/// Nudge that keeps a stopped grain inside the cell it was stopped in (voxels).
const SKIN_CELLS: f32 = 1e-3;

/// A granular voxel in flight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grain {
    /// Creation order; the stable sort key of everything that touches grains.
    pub id: u64,
    /// The voxel it was and will be again (material, aux, temperature; state is set when it
    /// lands).
    pub voxel: Voxel,
    /// Centre in metres.
    pub pos_m: Vec3,
    /// Velocity in m/s.
    pub vel_m_s: Vec3,
}

/// Result of advancing one grain by one tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Still in flight or sliding.
    Moving,
    /// At rest in this (free) cell: deposit it.
    Landed(IVec3),
}

/// Whether the cell blocks grains: anything that is not gas, out of bounds and unloaded space
/// included.
#[inline]
fn blocked(reader: &Reader<'_>, c: IVec3) -> bool {
    reader.class(c) != Class::Gas
}

/// Voxel cell containing a position in voxel units.
#[inline]
fn cell_of(p_vox: Vec3) -> IVec3 {
    p_vox.floor().as_ivec3()
}

/// Moves `p` (voxel units) by `d` (voxel units) until it enters a blocked cell. Returns the end
/// position and the axis and direction of the face that stopped it.
fn sweep(reader: &Reader<'_>, p: Vec3, d: Vec3) -> (Vec3, Option<(usize, i32)>) {
    let mut cell = cell_of(p);
    let step = IVec3::new(sign(d.x), sign(d.y), sign(d.z));
    let mut t_max = Vec3::splat(f32::INFINITY);
    let mut t_delta = Vec3::splat(f32::INFINITY);
    for a in 0..3 {
        if d[a] != 0.0 {
            t_delta[a] = (1.0 / d[a]).abs();
            let next = if d[a] > 0.0 { cell[a] + 1 } else { cell[a] } as f32;
            t_max[a] = (next - p[a]) / d[a];
        }
    }
    loop {
        // Smallest t first; ties resolved x, y, z.
        let axis = if t_max.x <= t_max.y && t_max.x <= t_max.z {
            0
        } else if t_max.y <= t_max.z {
            1
        } else {
            2
        };
        let t = t_max[axis];
        if t > 1.0 {
            return (p + d, None);
        }
        cell[axis] += step[axis];
        if blocked(reader, cell) {
            let mut hit = p + d * t;
            hit[axis] -= step[axis] as f32 * SKIN_CELLS;
            return (hit, Some((axis, step[axis])));
        }
        t_max[axis] += t_delta[axis];
    }
}

fn sign(x: f32) -> i32 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

/// Advances one grain by `dt_s`.
///
/// Free flight: gravity, semi-implicit Euler, speed capped at [`TERMINAL_SPEED_M_S`], the
/// motion of the tick swept cell by cell so a grain never tunnels through a thin layer. A hit on
/// a floor ends the flight; a hit on a wall removes that velocity component. A grain resting on
/// something with horizontal velocity slides, decelerated by Coulomb friction
/// `mu * g` (with `mu = tan(angle of repose)`), and lands when it stops or meets a wall. Grains
/// interact only with the voxel world, never with each other: mass is conserved by
/// deposition, one voxel per grain.
pub fn step_grain(world: &VoxelWorld, props: &Props, grain: &mut Grain, dt_s: f32) -> Outcome {
    let reader = Reader::new(world, props);
    let reader = &reader;
    let to_vox = 1.0 / VOXEL_SIZE_M;
    let mut p = grain.pos_m * to_vox;
    let mut cell = cell_of(p);

    if blocked(reader, cell) {
        // Buried by an edit: surface at the first free cell above.
        let mut c = cell;
        let mut found = false;
        for _ in 0..UNSTUCK_CELLS {
            c.y += 1;
            if !blocked(reader, c) {
                found = true;
                break;
            }
        }
        if !found {
            return Outcome::Moving;
        }
        p = Vec3::new(c.x as f32 + 0.5, c.y as f32 + 0.5, c.z as f32 + 0.5);
        grain.vel_m_s = Vec3::ZERO;
        cell = c;
    }

    let mu = props
        .granular(grain.voxel.material())
        .map_or(0.5, |g| g.friction);
    let supported = blocked(reader, cell - IVec3::Y);
    let mut v = grain.vel_m_s;
    let mut outcome = Outcome::Moving;

    if supported && v.y <= 0.0 {
        // Sliding contact.
        let horizontal = Vec3::new(v.x, 0.0, v.z);
        let speed = horizontal.length();
        let slowed = speed - mu * GRAVITY_M_S2 as f32 * dt_s;
        if slowed <= REST_SPEED_M_S {
            grain.vel_m_s = Vec3::ZERO;
            grain.pos_m = p * VOXEL_SIZE_M;
            return Outcome::Landed(cell);
        }
        v = horizontal / speed * slowed;
        let (end, hit) = sweep(reader, p, v * dt_s * to_vox);
        p = end;
        if hit.is_some() {
            grain.vel_m_s = Vec3::ZERO;
            grain.pos_m = p * VOXEL_SIZE_M;
            return Outcome::Landed(cell_of(p));
        }
    } else {
        v.y = (v.y - GRAVITY_M_S2 as f32 * dt_s).max(-TERMINAL_SPEED_M_S);
        let (end, hit) = sweep(reader, p, v * dt_s * to_vox);
        p = end;
        if let Some((axis, dir)) = hit {
            if axis == 1 && dir < 0 {
                // Floor: keep the horizontal motion as a slide, or land.
                v.y = 0.0;
                let horizontal = Vec3::new(v.x, 0.0, v.z).length();
                if horizontal <= REST_SPEED_M_S {
                    v = Vec3::ZERO;
                    outcome = Outcome::Landed(cell_of(p));
                }
            } else {
                v[axis] = 0.0;
            }
        }
    }
    grain.pos_m = p * VOXEL_SIZE_M;
    grain.vel_m_s = v;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_core::ids::MaterialId;
    use cw_data::MaterialRegistry;
    use cw_voxel::VoxelBounds;

    fn setup() -> (VoxelWorld, Props, MaterialId, MaterialId) {
        let reg = MaterialRegistry::load_bundled().unwrap();
        let props = Props::new(&reg);
        let mut w = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-64, -64, -64),
            VoxelPos::new(64, 64, 64),
        ));
        let granite = reg.id_of("granite").unwrap();
        w.fill_box(
            VoxelPos::new(-64, -64, -64),
            VoxelPos::new(64, 0, 64),
            Voxel::from_material(granite),
        );
        (w, props, reg.id_of("sand").unwrap(), granite)
    }

    #[test]
    fn a_dropped_grain_falls_at_g_and_lands_on_the_floor() {
        let (w, props, sand, _) = setup();
        let mut g = Grain {
            id: 0,
            voxel: Voxel::from_material(sand),
            pos_m: Vec3::new(0.05, 3.05, 0.05),
            vel_m_s: Vec3::ZERO,
        };
        let mut t = 0.0;
        let landed = loop {
            let o = step_grain(&w, &props, &mut g, 0.05);
            t += 0.05;
            if let Outcome::Landed(c) = o {
                break c;
            }
            assert!(t < 2.0, "never landed");
        };
        assert_eq!(landed, IVec3::new(0, 0, 0));
        // Free fall over 3.0 m: 0.78 s ideal; semi-implicit Euler lands within a tick of it.
        assert!((t - 0.78_f32).abs() < 0.12, "fell for {t} s");
    }

    #[test]
    fn a_fast_grain_does_not_tunnel_through_a_thin_floor() {
        let (mut w, props, sand, granite) = setup();
        w.fill_box(
            VoxelPos::new(-64, 20, -64),
            VoxelPos::new(64, 21, 64),
            Voxel::from_material(granite),
        );
        let mut g = Grain {
            id: 0,
            voxel: Voxel::from_material(sand),
            pos_m: Vec3::new(0.05, 5.0, 0.05),
            vel_m_s: Vec3::new(0.0, -39.0, 0.0),
        };
        let mut landed = None;
        for _ in 0..4 {
            if let Outcome::Landed(c) = step_grain(&w, &props, &mut g, 0.05) {
                landed = Some(c);
                break;
            }
        }
        assert_eq!(landed, Some(IVec3::new(0, 21, 0)));
    }

    #[test]
    fn a_sliding_grain_stops_by_friction() {
        let (w, props, sand, _) = setup();
        let mut g = Grain {
            id: 0,
            voxel: Voxel::from_material(sand),
            pos_m: Vec3::new(0.05, 0.05, 0.05),
            vel_m_s: Vec3::new(3.0, 0.0, 0.0),
        };
        let x0 = g.pos_m.x;
        let mut n = 0;
        while step_grain(&w, &props, &mut g, 0.05) == Outcome::Moving {
            n += 1;
            assert!(n < 200);
        }
        // v^2 / (2 mu g) with mu = tan 34 deg.
        let expected = 9.0 / (2.0 * 0.6745 * 9.81);
        let run = g.pos_m.x - x0;
        assert!(
            (run - expected).abs() < 0.2,
            "slid {run} m, expected {expected}"
        );
    }
}
