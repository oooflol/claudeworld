//! Greedy merging of labelled cells into axis-aligned boxes.

use cw_core::glam::{IVec3, UVec3};

/// A box of cells, `min` inclusive and `max` exclusive, whose cells all carry `label`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellBox {
    /// Smallest corner (inclusive), in grid cells.
    pub min: IVec3,
    /// Largest corner (exclusive), in grid cells.
    pub max: IVec3,
    /// The label (non-zero) of every cell in the box.
    pub label: u16,
}

impl CellBox {
    /// Number of cells in the box.
    pub fn volume(&self) -> u32 {
        let d = self.max - self.min;
        (d.x * d.y * d.z) as u32
    }
}

/// Merges the non-zero cells of a `dims`-sized grid (index `x + nx * (y + ny * z)`) into boxes.
///
/// A box only contains cells of one label. Boxes are produced in scan order (x fastest, then
/// y, then z): each unused cell starts a box that grows along x, then y, then z as far as every
/// cell matches, so the result is deterministic and covers every labelled cell exactly once.
pub fn greedy_boxes(dims: UVec3, labels: &[u16]) -> Vec<CellBox> {
    let (nx, ny, nz) = (dims.x as usize, dims.y as usize, dims.z as usize);
    debug_assert_eq!(labels.len(), nx * ny * nz);
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let mut used = vec![false; labels.len()];
    let mut boxes = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = idx(x, y, z);
                let label = labels[i];
                if label == 0 || used[i] {
                    continue;
                }
                let free = |j: usize| labels[j] == label && !used[j];
                let mut w = 1;
                while x + w < nx && free(idx(x + w, y, z)) {
                    w += 1;
                }
                let mut h = 1;
                'grow_y: while y + h < ny {
                    for dx in 0..w {
                        if !free(idx(x + dx, y + h, z)) {
                            break 'grow_y;
                        }
                    }
                    h += 1;
                }
                let mut d = 1;
                'grow_z: while z + d < nz {
                    for dy in 0..h {
                        for dx in 0..w {
                            if !free(idx(x + dx, y + dy, z + d)) {
                                break 'grow_z;
                            }
                        }
                    }
                    d += 1;
                }
                for dz in 0..d {
                    for dy in 0..h {
                        for dx in 0..w {
                            used[idx(x + dx, y + dy, z + dz)] = true;
                        }
                    }
                }
                boxes.push(CellBox {
                    min: IVec3::new(x as i32, y as i32, z as i32),
                    max: IVec3::new((x + w) as i32, (y + h) as i32, (z + d) as i32),
                    label,
                });
            }
        }
    }
    boxes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_block_is_one_box() {
        let dims = UVec3::new(4, 3, 5);
        let labels = vec![7u16; 60];
        let boxes = greedy_boxes(dims, &labels);
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].volume(), 60);
    }

    #[test]
    fn boxes_partition_the_cells_and_respect_labels() {
        let dims = UVec3::new(6, 5, 4);
        let mut labels = vec![0u16; 120];
        let mut s = 12345u32;
        for l in &mut labels {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *l = match (s >> 24) % 5 {
                0 => 0,
                1 | 2 => 1,
                _ => 2,
            };
        }
        let boxes = greedy_boxes(dims, &labels);
        let mut covered = [0u8; 120];
        for b in &boxes {
            for z in b.min.z..b.max.z {
                for y in b.min.y..b.max.y {
                    for x in b.min.x..b.max.x {
                        let i = (x + 6 * (y + 5 * z)) as usize;
                        assert_eq!(labels[i], b.label);
                        covered[i] += 1;
                    }
                }
            }
        }
        for (i, &l) in labels.iter().enumerate() {
            assert_eq!(covered[i], u8::from(l != 0), "cell {i}");
        }
    }

    #[test]
    fn empty_grid_gives_no_boxes() {
        assert!(greedy_boxes(UVec3::new(2, 2, 2), &[0; 8]).is_empty());
    }
}
