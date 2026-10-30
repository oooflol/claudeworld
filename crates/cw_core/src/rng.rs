//! Deterministic, dependency-free random numbers.
//!
//! The output of everything in this module is part of the save format and must never change.
//! Golden-value tests pin it down.

/// SplitMix64 generator. Used for seed derivation and for seeding other generators.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a generator from a seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Derives an independent seed from a world seed and a list of stream parts (for example
/// chunk coordinates, tick number, subsystem id). Order of parts matters.
pub fn derive_seed(world_seed: u64, parts: &[u64]) -> u64 {
    let mut seed = SplitMix64::new(world_seed).next_u64();
    for &part in parts {
        seed = SplitMix64::new(seed.rotate_left(23) ^ part).next_u64();
    }
    seed
}

/// PCG-XSH-RR 32-bit generator with 64-bit state (reference implementation by M. O'Neill).
#[derive(Clone, Debug)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    const MULT: u64 = 6_364_136_223_846_793_005;

    /// Creates a generator from a seed and a stream selector (matches `pcg32_srandom_r`).
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (stream << 1) | 1,
        };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        rng.next_u32();
        rng
    }

    /// Creates a generator from a single seed, expanding it with [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let (s, t) = (sm.next_u64(), sm.next_u64());
        Self::new(s, t)
    }

    /// Next 32 random bits.
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(Self::MULT).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Next 64 random bits (high word drawn first).
    pub fn next_u64(&mut self) -> u64 {
        let hi = u64::from(self.next_u32());
        let lo = u64::from(self.next_u32());
        (hi << 32) | lo
    }

    /// Uniform float in `[0, 1)` with 24 bits of precision.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform integer in the half-open range `[lo, hi)`, without modulo bias.
    /// Returns `lo` if the range is empty.
    pub fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        if hi <= lo {
            return lo;
        }
        let span = (i64::from(hi) - i64::from(lo)) as u32;
        let threshold = span.wrapping_neg() % span;
        loop {
            let r = self.next_u32();
            if r >= threshold {
                return (i64::from(lo) + i64::from(r % span)) as i32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_golden() {
        let mut r = SplitMix64::new(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(r.next_u64(), 0x06C4_5D18_8009_454F);
    }

    #[test]
    fn pcg32_reference_values() {
        // From the pcg32-demo reference output for seed 42, stream 54.
        let mut r = Pcg32::new(42, 54);
        let expected = [
            0xa15c_02b7u32,
            0x7b47_f409,
            0xba1d_3330,
            0x83d2_f293,
            0xbfa4_784b,
            0xcbed_606e,
        ];
        for e in expected {
            assert_eq!(r.next_u32(), e);
        }
    }

    #[test]
    fn derive_seed_golden() {
        assert_eq!(derive_seed(0, &[]), GOLDEN_DERIVE_EMPTY);
        assert_eq!(derive_seed(12345, &[1, 2, 3]), GOLDEN_DERIVE_123);
        assert_ne!(
            derive_seed(12345, &[1, 2, 3]),
            derive_seed(12345, &[3, 2, 1])
        );
    }

    #[test]
    fn from_seed_golden() {
        let mut r = Pcg32::from_seed(2024);
        let got = [r.next_u32(), r.next_u32(), r.next_u32()];
        assert_eq!(got, GOLDEN_FROM_SEED);
        assert_eq!(r.next_u64(), GOLDEN_U64);
        assert_eq!(r.next_f32(), GOLDEN_F32);
        assert_eq!(r.range_i32(-5, 5), GOLDEN_RANGE);
    }

    #[test]
    fn ranges_and_floats_in_bounds() {
        let mut r = Pcg32::from_seed(7);
        for _ in 0..10_000 {
            let f = r.next_f32();
            assert!((0.0..1.0).contains(&f));
            let i = r.range_i32(-3, 4);
            assert!((-3..4).contains(&i));
        }
        assert_eq!(r.range_i32(5, 5), 5);
        let full = r.range_i32(i32::MIN, i32::MAX);
        assert!(full < i32::MAX);
    }

    const GOLDEN_DERIVE_EMPTY: u64 = 16_294_208_416_658_607_535;
    const GOLDEN_DERIVE_123: u64 = 16_833_623_845_866_583_732;
    const GOLDEN_FROM_SEED: [u32; 3] = [1_747_825_834, 3_805_647_970, 1_740_775_442];
    const GOLDEN_U64: u64 = 341_674_423_369_792_857;
    const GOLDEN_F32: f32 = 0.939_395_96;
    const GOLDEN_RANGE: i32 = 3;
}
