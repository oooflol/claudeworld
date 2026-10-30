//! The 8x8x8 brick: the unit of sparse storage.

use crate::voxel::Voxel;
use cw_core::consts::BRICK_VOLUME;
use cw_core::coords::{brick_voxel_coords, brick_voxel_index};
use cw_core::glam::UVec3;

/// Maximum number of distinct voxel values in a palette brick (4-bit indices).
pub const PALETTE_CAPACITY: usize = 16;

/// A brick's voxels as a flat array in x-fastest linear order.
pub type BrickArray = [Voxel; BRICK_VOLUME];

/// Payload of a [`Brick::Palette`]: up to 16 distinct values and one 4-bit index per voxel
/// (two voxels per byte, even linear index in the low nibble).
#[derive(Clone, Debug)]
pub struct PaletteBrick {
    entries: [Voxel; PALETTE_CAPACITY],
    len: u8,
    indices: [u8; BRICK_VOLUME / 2],
}

impl PaletteBrick {
    /// A palette brick holding only `v`.
    fn filled(v: Voxel) -> Self {
        let mut entries = [Voxel::AIR; PALETTE_CAPACITY];
        entries[0] = v;
        Self {
            entries,
            len: 1,
            indices: [0; BRICK_VOLUME / 2],
        }
    }

    #[inline]
    fn nibble(&self, i: usize) -> usize {
        debug_assert!(i < BRICK_VOLUME);
        usize::from((self.indices[i >> 1] >> ((i & 1) << 2)) & 0xF)
    }

    #[inline]
    fn set_nibble(&mut self, i: usize, n: usize) {
        debug_assert!(i < BRICK_VOLUME && n < PALETTE_CAPACITY);
        let shift = (i & 1) << 2;
        let byte = &mut self.indices[i >> 1];
        *byte = (*byte & !(0xF << shift)) | ((n as u8) << shift);
    }

    #[inline]
    fn get(&self, i: usize) -> Voxel {
        let n = self.nibble(i);
        debug_assert!(n < usize::from(self.len));
        self.entries[n]
    }

    /// The distinct values currently in the palette (may include unused entries).
    pub fn entries(&self) -> &[Voxel] {
        &self.entries[..usize::from(self.len)]
    }

    fn find(&self, v: Voxel) -> Option<usize> {
        self.entries().iter().position(|&e| e == v)
    }

    /// Bit `n` is set if palette entry `n` is referenced by at least one voxel.
    fn used_mask(&self) -> u16 {
        let mut mask = 0u16;
        for &b in &self.indices {
            mask |= (1 << (b & 0xF)) | (1 << (b >> 4));
        }
        mask
    }

    fn write_to(&self, out: &mut BrickArray) {
        for (pair, &b) in out.chunks_exact_mut(2).zip(&self.indices) {
            pair[0] = self.entries[usize::from(b & 0xF)];
            pair[1] = self.entries[usize::from(b >> 4)];
        }
    }
}

/// Eight-by-eight-by-eight voxels with an automatically chosen representation.
///
/// - [`Brick::Uniform`]: the whole brick is one value (no heap allocation).
/// - [`Brick::Palette`]: at most 16 distinct values with 4-bit indices (about 324 bytes).
/// - [`Brick::Dense`]: all 512 voxels (2 KiB).
///
/// [`Brick::set`] promotes as needed; [`Brick::compact`] demotes to the smallest
/// representation. Both payloads are boxed so a `Brick` is 16 bytes, which keeps chunks of
/// mostly-uniform bricks small.
#[derive(Clone, Debug)]
pub enum Brick {
    /// Every voxel has this value.
    Uniform(Voxel),
    /// Up to 16 distinct values.
    Palette(Box<PaletteBrick>),
    /// Full voxel array.
    Dense(Box<BrickArray>),
}

impl Default for Brick {
    fn default() -> Self {
        Brick::Uniform(Voxel::AIR)
    }
}

/// Builds a palette from a dense array, or `None` if it holds more than 16 distinct values.
fn palette_from_array(a: &BrickArray) -> Option<PaletteBrick> {
    let mut p = PaletteBrick::filled(a[0]);
    let mut last = 0usize;
    for (i, &v) in a.iter().enumerate() {
        let n = if p.entries[last] == v {
            last
        } else if let Some(n) = p.find(v) {
            n
        } else if usize::from(p.len) < PALETTE_CAPACITY {
            let n = usize::from(p.len);
            p.entries[n] = v;
            p.len += 1;
            n
        } else {
            return None;
        };
        last = n;
        if n != 0 {
            p.set_nibble(i, n);
        }
    }
    Some(p)
}

impl Brick {
    /// A brick filled with `v`.
    pub fn uniform(v: Voxel) -> Brick {
        Brick::Uniform(v)
    }

    /// Builds the smallest representation of a dense array without allocating a dense brick
    /// unless it is really needed.
    pub fn from_array(a: &BrickArray) -> Brick {
        if a.iter().all(|&v| v == a[0]) {
            return Brick::Uniform(a[0]);
        }
        match palette_from_array(a) {
            Some(p) => Brick::Palette(Box::new(p)),
            None => Brick::Dense(Box::new(*a)),
        }
    }

    /// Voxel at a linear x-fastest index (`0..512`).
    #[inline]
    pub fn get_index(&self, i: usize) -> Voxel {
        debug_assert!(i < BRICK_VOLUME);
        match self {
            Brick::Uniform(v) => *v,
            Brick::Palette(p) => p.get(i),
            Brick::Dense(d) => d[i],
        }
    }

    /// Voxel at a local offset (each axis `0..8`).
    #[inline]
    pub fn get(&self, local: UVec3) -> Voxel {
        self.get_index(brick_voxel_index(local))
    }

    /// Sets the voxel at a linear index, promoting the representation if needed.
    /// Returns whether the stored value changed.
    #[inline]
    pub fn set_index(&mut self, i: usize, v: Voxel) -> bool {
        debug_assert!(i < BRICK_VOLUME);
        match self {
            Brick::Uniform(u) => {
                if *u == v {
                    return false;
                }
                let mut p = PaletteBrick::filled(*u);
                p.entries[1] = v;
                p.len = 2;
                p.set_nibble(i, 1);
                *self = Brick::Palette(Box::new(p));
                true
            }
            Brick::Palette(p) => {
                if p.get(i) == v {
                    return false;
                }
                if let Some(n) = p.find(v) {
                    p.set_nibble(i, n);
                } else if usize::from(p.len) < PALETTE_CAPACITY {
                    let n = usize::from(p.len);
                    p.entries[n] = v;
                    p.len += 1;
                    p.set_nibble(i, n);
                } else {
                    // Palette is full: reuse an entry no voxel references, else go dense.
                    let free = !p.used_mask();
                    if free != 0 {
                        let n = free.trailing_zeros() as usize;
                        p.entries[n] = v;
                        p.set_nibble(i, n);
                    } else {
                        let mut d = Box::new([Voxel::AIR; BRICK_VOLUME]);
                        p.write_to(&mut d);
                        d[i] = v;
                        *self = Brick::Dense(d);
                    }
                }
                true
            }
            Brick::Dense(d) => {
                if d[i] == v {
                    false
                } else {
                    d[i] = v;
                    true
                }
            }
        }
    }

    /// Sets the voxel at a local offset. Returns whether the stored value changed.
    #[inline]
    pub fn set(&mut self, local: UVec3, v: Voxel) -> bool {
        self.set_index(brick_voxel_index(local), v)
    }

    /// Sets every voxel to `v` (becomes `Uniform`, freeing any heap storage).
    pub fn fill(&mut self, v: Voxel) {
        *self = Brick::Uniform(v);
    }

    /// Sets the box `lo..hi` (exclusive, each axis within `0..=8`) to `v`.
    /// Returns whether anything changed.
    pub fn fill_region(&mut self, lo: UVec3, hi: UVec3, v: Voxel) -> bool {
        debug_assert!(lo.cmple(hi).all() && hi.max_element() <= 8);
        if lo == UVec3::ZERO && hi == UVec3::splat(8) {
            if matches!(self, Brick::Uniform(u) if *u == v) {
                return false;
            }
            self.fill(v);
            return true;
        }
        let mut changed = false;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                let row = brick_voxel_index(UVec3::new(0, y, z));
                for x in lo.x..hi.x {
                    changed |= self.set_index(row + x as usize, v);
                }
            }
        }
        changed
    }

    /// Demotes to the smallest representation and drops unused palette entries.
    /// Never changes the contents.
    pub fn compact(&mut self) {
        match self {
            Brick::Uniform(_) => {}
            Brick::Palette(p) => {
                let used = p.used_mask();
                let count = used.count_ones() as usize;
                if count == 1 {
                    *self = Brick::Uniform(p.entries[used.trailing_zeros() as usize]);
                } else if count < usize::from(p.len) {
                    let mut remap = [0u8; PALETTE_CAPACITY];
                    let mut entries = [Voxel::AIR; PALETTE_CAPACITY];
                    let mut next = 0usize;
                    for (n, &entry) in p.entries().iter().enumerate() {
                        if used & (1 << n) != 0 {
                            remap[n] = next as u8;
                            entries[next] = entry;
                            next += 1;
                        }
                    }
                    for b in &mut p.indices {
                        *b = remap[usize::from(*b & 0xF)] | (remap[usize::from(*b >> 4)] << 4);
                    }
                    p.entries = entries;
                    p.len = next as u8;
                }
            }
            Brick::Dense(d) => {
                *self = Brick::from_array(d);
            }
        }
    }

    /// The single value if every voxel is equal (by content, not representation).
    pub fn is_uniform(&self) -> Option<Voxel> {
        match self {
            Brick::Uniform(v) => Some(*v),
            Brick::Palette(p) => {
                let used = p.used_mask();
                (used.count_ones() == 1).then(|| p.entries[used.trailing_zeros() as usize])
            }
            Brick::Dense(d) => d.iter().all(|&v| v == d[0]).then_some(d[0]),
        }
    }

    /// Whether every voxel is exactly [`Voxel::AIR`] (by content).
    pub fn is_all_air(&self) -> bool {
        self.is_uniform() == Some(Voxel::AIR)
    }

    /// Iterates `(local offset, voxel)` in linear x-fastest order.
    pub fn iter(&self) -> impl Iterator<Item = (UVec3, Voxel)> + '_ {
        (0..BRICK_VOLUME).map(move |i| (brick_voxel_coords(i), self.get_index(i)))
    }

    /// Copies all 512 voxels into `out` in linear order.
    pub fn write_to(&self, out: &mut BrickArray) {
        match self {
            Brick::Uniform(v) => out.fill(*v),
            Brick::Palette(p) => p.write_to(out),
            Brick::Dense(d) => out.copy_from_slice(&d[..]),
        }
    }

    /// Total memory in bytes: the enum itself plus any heap payload.
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Brick>()
            + match self {
                Brick::Uniform(_) => 0,
                Brick::Palette(_) => std::mem::size_of::<PaletteBrick>(),
                Brick::Dense(_) => std::mem::size_of::<BrickArray>(),
            }
    }

    /// Index into [`crate::WorldStats::bricks_by_kind`]: 0 uniform, 1 palette, 2 dense.
    pub fn kind_index(&self) -> usize {
        match self {
            Brick::Uniform(_) => 0,
            Brick::Palette(_) => 1,
            Brick::Dense(_) => 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::ids::MaterialId;
    use proptest::prelude::*;

    fn vox(m: u16) -> Voxel {
        Voxel::from_material(MaterialId(m))
    }

    #[test]
    fn brick_is_small() {
        assert_eq!(std::mem::size_of::<Brick>(), 16);
    }

    #[test]
    fn promotion_chain() {
        let mut b = Brick::default();
        assert!(!b.set(UVec3::ZERO, Voxel::AIR));
        assert!(b.set(UVec3::ZERO, vox(1)));
        assert!(matches!(b, Brick::Palette(_)));
        for m in 2..=15u16 {
            b.set_index(usize::from(m), vox(m));
        }
        assert!(
            matches!(b, Brick::Palette(_)),
            "air + 15 values = 16 entries"
        );
        b.set_index(100, vox(17));
        assert!(matches!(b, Brick::Dense(_)), "17th distinct value");
        b.set_index(16, vox(16));
        assert_eq!(b.get_index(16), vox(16));
        b.compact();
        assert!(
            matches!(b, Brick::Dense(_)),
            "18 distinct values stay dense"
        );
        b.fill(vox(3));
        assert_eq!(b.is_uniform(), Some(vox(3)));
    }

    #[test]
    fn palette_reuses_unused_entries_before_going_dense() {
        let mut b = Brick::default();
        for m in 1..16u16 {
            b.set_index(usize::from(m), vox(m));
        }
        assert!(matches!(b, Brick::Palette(_)));
        // Overwrite voxel 1 (the only user of entry for material 1), freeing that entry.
        b.set_index(1, Voxel::AIR);
        b.set_index(200, vox(99));
        assert!(matches!(b, Brick::Palette(_)));
        assert_eq!(b.get_index(200), vox(99));
        assert_eq!(b.get_index(1), Voxel::AIR);
    }

    #[test]
    fn compact_demotes() {
        let mut b = Brick::default();
        b.set_index(5, vox(1));
        b.set_index(5, Voxel::AIR);
        assert!(matches!(b, Brick::Palette(_)));
        assert_eq!(b.is_uniform(), Some(Voxel::AIR));
        b.compact();
        assert!(matches!(b, Brick::Uniform(v) if v == Voxel::AIR));
        assert!(b.is_all_air());
    }

    #[test]
    fn fill_region_matches_reference() {
        let mut b = Brick::default();
        b.fill_region(UVec3::new(1, 2, 3), UVec3::new(5, 8, 4), vox(7));
        for (p, v) in b.iter() {
            let inside = (1..5).contains(&p.x) && (2..8).contains(&p.y) && p.z == 3;
            assert_eq!(v, if inside { vox(7) } else { Voxel::AIR });
        }
    }

    fn arb_ops() -> impl Strategy<Value = Vec<(usize, u16)>> {
        // Few distinct values most of the time (palette), sometimes many (dense).
        prop_oneof![
            proptest::collection::vec((0usize..512, 0u16..6), 0..300),
            proptest::collection::vec((0usize..512, 0u16..64), 0..600),
        ]
    }

    proptest! {
        #[test]
        fn matches_dense_reference(ops in arb_ops(), compact_at in 0usize..600) {
            let mut b = Brick::default();
            let mut reference = [Voxel::AIR; 512];
            for (n, &(i, m)) in ops.iter().enumerate() {
                let changed = b.set_index(i, vox(m));
                prop_assert_eq!(changed, reference[i] != vox(m));
                reference[i] = vox(m);
                if n == compact_at {
                    b.compact();
                }
            }
            for (i, &want) in reference.iter().enumerate() {
                prop_assert_eq!(b.get_index(i), want);
            }
            let before: Vec<_> = b.iter().collect();
            b.compact();
            prop_assert_eq!(b.iter().collect::<Vec<_>>(), before);
            // Compact is minimal.
            let distinct = {
                let mut v: Vec<u32> = reference.iter().map(|v| v.raw()).collect();
                v.sort_unstable();
                v.dedup();
                v.len()
            };
            match &b {
                Brick::Uniform(_) => prop_assert_eq!(distinct, 1),
                Brick::Palette(p) => {
                    prop_assert!((2..=16).contains(&distinct));
                    prop_assert_eq!(p.entries().len(), distinct);
                }
                Brick::Dense(_) => prop_assert!(distinct > 16),
            }
            let mut out = [Voxel::AIR; 512];
            b.write_to(&mut out);
            prop_assert_eq!(out, reference);
            prop_assert_eq!(Brick::from_array(&reference).iter().collect::<Vec<_>>(), b.iter().collect::<Vec<_>>());
        }
    }
}
