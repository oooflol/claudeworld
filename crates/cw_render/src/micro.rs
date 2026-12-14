//! Procedural 8 x 8 x 8 (1.25 cm) micro-voxel templates of the plant shapes, computed once on the
//! CPU and uploaded as a 4 KB read-only buffer (`micro_tpl` in `micro_voxels.wgsl`). A plant
//! voxel picks one of [`VARIANTS`] templates of its shape and one of four 90 degree rotations
//! from a hash of its position, so the shader does one table read per sub-cell and no hashing.
//!
//! Layout: template `(shape - 1) * VARIANTS + variant` (shape 1 grass, 2 leaves, 3 flower, 4
//! berries, as `MicroShape::gpu_index`) starts at word `template * TEMPLATE_WORDS`; sub-cell
//! `x + 8 y + 64 z` is the 2-bit code at bit `2 * (i % 16)` of word `i / 16`: 0 empty,
//! 1 primary (blade, leaf, petal, berry), 2 accent (stem, leaf of a bush).

/// Sub-cells per voxel edge.
pub const MICRO_GRID: i32 = 8;
/// Templates per shape.
pub const VARIANTS: usize = 8;
/// Shapes with templates (grass, leaves, flower, berries, needles, frond).
pub const SHAPES: usize = 6;
/// `u32` words of one template (512 cells of 2 bits).
pub const TEMPLATE_WORDS: usize = 32;
/// `u32` words of the whole table.
pub const TABLE_WORDS: usize = SHAPES * VARIANTS * TEMPLATE_WORDS;

const CELLS: usize = 512;
type Cells = [u8; CELLS];

fn mh(x: u32) -> u32 {
    let mut h = x;
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

/// Hash of the `k`-th feature of a template.
fn feature(seed: u32, k: u32) -> u32 {
    mh(seed.wrapping_add((k + 1).wrapping_mul(0x9e37_79b9)))
}

fn set(cells: &mut Cells, x: i32, y: i32, z: i32, code: u8) {
    if (0..MICRO_GRID).contains(&x) && (0..MICRO_GRID).contains(&y) && (0..MICRO_GRID).contains(&z)
    {
        cells[(x + 8 * y + 64 * z) as usize] = code;
    }
}

fn lean(dir: u32) -> (i32, i32) {
    [(1, 0), (-1, 0), (0, 1), (0, -1)][(dir & 3) as usize]
}

/// 4 to 6 blades, 5 to 10 cm tall, leaning 1 to 2 cells.
fn grass(seed: u32) -> Cells {
    let mut c = [0u8; CELLS];
    for k in 0..4 + seed % 3 {
        let h = feature(seed, k);
        let height = 4 + ((h >> 16) % 5) as i32;
        let lean_cells = 1 + ((h >> 20) & 1) as i32;
        let (dx, dz) = lean(h >> 21);
        let (bx, bz) = ((h % 8) as i32, ((h >> 8) % 8) as i32);
        for y in 0..height {
            let off = (2 * y * lean_cells + height) / (2 * height);
            set(&mut c, bx + dx * off, y, bz + dz * off, 1);
        }
    }
    c
}

/// Clustered leaves, about 60 % full, thinning towards the corners of the voxel.
fn leaves(seed: u32) -> Cells {
    let mut c = [0u8; CELLS];
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let q = |v: i32| (v as f32 - 3.5) * 0.25;
                let r = (q(x).powi(2) + q(y).powi(2) + q(z).powi(2)).sqrt();
                let corner = ((r - 1.0) / 0.5).clamp(0.0, 1.0);
                let fill = 0.62 - 0.22 * corner * corner * (3.0 - 2.0 * corner);
                let cell = |s: i32| {
                    f64::from(
                        mh(seed
                            ^ mh((x >> s) as u32
                                | ((y >> s) as u32) << 8
                                | ((z >> s) as u32) << 16
                                | (s as u32) << 24))
                            & 0xFFFF,
                    ) / 65536.0
                };
                let v = 0.6 * cell(0) + 0.4 * cell(1);
                if v < f64::from(fill) {
                    c[(x + 8 * y + 64 * z) as usize] = if cell(2) > 0.8 { 2 } else { 1 };
                }
            }
        }
    }
    c
}

/// 2 to 3 stems (3 to 6 cells) topped by a plus-shaped head two cells tall.
fn flower(seed: u32) -> Cells {
    let mut c = [0u8; CELLS];
    for k in 0..2 + seed % 2 {
        let h = feature(seed, k);
        let top = 3 + ((h >> 16) % 4) as i32;
        let (dx, dz) = lean(h >> 20);
        let (dx, dz) = (dx * ((h >> 22) & 1) as i32, dz * ((h >> 22) & 1) as i32);
        let (sx, sz) = (2 + (h % 4) as i32, 2 + ((h >> 8) % 4) as i32);
        for y in 0..top {
            let bent = y >= top / 2;
            set(
                &mut c,
                sx + if bent { dx } else { 0 },
                y,
                sz + if bent { dz } else { 0 },
                2,
            );
        }
        let (hx, hz) = (sx + dx, sz + dz);
        for (ox, oz) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
            set(&mut c, hx + ox, top, hz + oz, 1);
        }
        set(&mut c, hx, top + 1, hz, 1);
    }
    c
}

/// An open leafy bush with three 2 x 2 x 2 berry clusters on its outer faces.
fn berries(seed: u32) -> Cells {
    let mut c = [0u8; CELLS];
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let h = mh(seed ^ mh((x as u32) | (y as u32) << 8 | (z as u32) << 16));
                if (h & 0xFFFF) < 24_000 {
                    c[(x + 8 * y + 64 * z) as usize] = 2;
                }
            }
        }
    }
    for k in 0..3 {
        let h = feature(seed, k);
        let axis = h % 3;
        let side = if (h >> 2) & 1 == 1 { 6 } else { 0 };
        let (a, b) = (1 + ((h >> 3) % 5) as i32, 1 + ((h >> 7) % 5) as i32);
        let origin = match axis {
            0 => (side, a, b),
            1 => (a, side, b),
            _ => (a, b, side),
        };
        for (dx, dy, dz) in (0..8).map(|i| (i & 1, (i >> 1) & 1, (i >> 2) & 1)) {
            set(&mut c, origin.0 + dx, origin.1 + dy, origin.2 + dz, 1);
        }
    }
    c
}

/// Bristling evergreen needle tufts radiating from 2-3 horizontal/slanted woody twigs.
fn needles(seed: u32) -> Cells {
    let mut c = [0u8; CELLS];
    for k in 0..2 + (seed & 1) {
        let h = feature(seed, k);
        let y0 = 2 + ((h >> 4) % 4) as i32;
        let z0 = 2 + ((h >> 8) % 4) as i32;
        let dy = if (h >> 12) & 1 == 0 { 0 } else { 1 };
        for x in 0..8 {
            let y = (y0 + (x * dy) / 4).clamp(1, 6);
            set(&mut c, x, y, z0, 2);
            // Radiating needle spikes around the twig.
            for (oy, oz) in [
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ] {
                let nh = mh(seed
                    ^ ((x as u32) << 16)
                    ^ ((oy + 2) as u32 * 31)
                    ^ ((oz + 2) as u32 * 97)
                    ^ k);
                if (nh & 7) < 5 {
                    set(&mut c, x, y + oy, z0 + oz, 1);
                    if (nh & 15) < 5 {
                        set(&mut c, x, y + oy * 2, z0 + oz * 2, 1);
                    }
                }
            }
        }
    }
    c
}

/// Tileable multi-voxel pinnate fern foliage spanning the full 8 x 8 x 8 box (0..8 on all axes)
/// so adjacent 10 cm `fern_frond` voxels weave into continuous feathery fronds without gaps.
fn frond(seed: u32) -> Cells {
    let mut c = [0u8; CELLS];
    // Three crossing pinnate ribs spanning the full height (y = 0..8) and width (0..8).
    for k in 0..3u32 {
        let h = feature(seed, k);
        let swap_xz = (h & 1) == 1;
        let flip = (h >> 1) & 1 == 1;
        let z_off = 2 + ((h >> 4) % 4) as i32;
        for step in 0..8i32 {
            let a = if flip { 7 - step } else { step };
            let y = step;
            let z = (z_off + (step / 3) - 1).clamp(0, 7);
            let (rx, rz) = if swap_xz { (z, a) } else { (a, z) };
            set(&mut c, rx, y, rz, 2);
            // Paired pinnate leaflets jutting out perpendicular to the rib.
            let span = if step % 2 == 0 { 2 } else { 3 };
            for w in 1..=span {
                let (lx1, lz1) = if swap_xz { (z + w, a) } else { (a, z + w) };
                let (lx2, lz2) = if swap_xz { (z - w, a) } else { (a, z - w) };
                set(&mut c, lx1, y, lz1, 1);
                set(&mut c, lx2, y, lz2, 1);
                if w == 1 && (step + k as i32) % 2 == 0 {
                    set(&mut c, rx, (y + 1).min(7), rz, 1);
                }
            }
        }
    }
    c
}

/// The whole template table, `TABLE_WORDS` words, ready to upload.
pub fn template_table() -> Vec<u32> {
    let mut table = Vec::with_capacity(TABLE_WORDS);
    for (s, shape) in [grass, leaves, flower, berries, needles, frond]
        .iter()
        .enumerate()
    {
        for v in 0..VARIANTS {
            let cells = shape(mh((s * VARIANTS + v) as u32 + 0x51ED));
            for word in cells.chunks(16) {
                table.push(
                    word.iter()
                        .enumerate()
                        .fold(0u32, |w, (i, &code)| w | u32::from(code) << (2 * i)),
                );
            }
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(table: &[u32], template: usize, i: usize) -> u32 {
        (table[template * TEMPLATE_WORDS + i / 16] >> (2 * (i % 16))) & 3
    }

    #[test]
    fn table_has_the_documented_size_and_is_deterministic() {
        let t = template_table();
        assert_eq!(t.len(), TABLE_WORDS);
        assert_eq!(t, template_table());
    }

    #[test]
    fn shapes_have_plausible_fill_and_variants_differ() {
        let t = template_table();
        for (s, (lo, hi)) in [
            (5, 60),
            (200, 400),
            (8, 60),
            (150, 400),
            (40, 320),
            (60, 260),
        ]
        .into_iter()
        .enumerate()
        {
            for v in 0..VARIANTS {
                let n = (0..CELLS)
                    .filter(|&i| cell(&t, s * VARIANTS + v, i) != 0)
                    .count();
                assert!((lo..=hi).contains(&n), "shape {s} variant {v}: {n} cells");
            }
            let a = &t[s * VARIANTS * TEMPLATE_WORDS..][..TEMPLATE_WORDS];
            let b = &t[(s * VARIANTS + 1) * TEMPLATE_WORDS..][..TEMPLATE_WORDS];
            assert_ne!(a, b);
        }
    }

    #[test]
    fn grass_rises_from_the_bottom_and_berries_exist() {
        let t = template_table();
        for v in 0..VARIANTS {
            // y = 0 cells are those with (i / 8) % 8 == 0.
            assert!(
                (0..CELLS).any(|i| (i / 8) % 8 == 0 && cell(&t, v, i) == 1),
                "blade base"
            );
            let berries = (0..CELLS)
                .filter(|&i| cell(&t, 3 * VARIANTS + v, i) == 1)
                .count();
            assert!(berries >= 8, "berry cluster {berries}");
        }
    }

    #[test]
    fn fronds_start_at_the_ground_and_have_no_floating_layers() {
        let t = template_table();
        for v in 0..VARIANTS {
            let tpl = 5 * VARIANTS + v;
            let filled: Vec<usize> = (0..CELLS).filter(|&i| cell(&t, tpl, i) != 0).collect();
            let at = |i: usize| ((i % 8) as i32, ((i / 8) % 8) as i32, (i / 64) as i32);
            let mut seen: Vec<usize> = filled.iter().copied().filter(|&i| at(i).1 == 0).collect();
            assert!(!seen.is_empty(), "variant {v}: nothing at y = 0");
            let mut k = 0;
            while k < seen.len() {
                let (x, y, z) = at(seen[k]);
                k += 1;
                for &i in &filled {
                    let (a, b, c) = at(i);
                    if (a - x).abs() <= 1
                        && (b - y).abs() <= 1
                        && (c - z).abs() <= 1
                        && !seen.contains(&i)
                    {
                        seen.push(i);
                    }
                }
            }
            assert_eq!(seen.len(), filled.len(), "variant {v}: disconnected cells");
        }
    }
}
