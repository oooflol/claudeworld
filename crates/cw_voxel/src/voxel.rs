//! The packed 32-bit voxel.

use cw_core::consts::MAX_MATERIALS;
use cw_core::ids::MaterialId;

/// Bit of the voxel `state` that marks a burning voxel. Set and cleared by the fire of
/// `cw_sim_atmos`; the renderer draws a voxel with this bit set as glowing.
pub const BURNING_STATE_BIT: u8 = 0b1000;

/// Bit of the voxel `state` that marks a solid voxel laid by hand (a wall, a roof, a dropped pile)
/// rather than grown or stamped by the world generator. It is saved with the voxel and travels
/// with it into rigid bodies. The smooth renderer draws marked wood itself, while the wood of
/// the procedural trees is left to their instanced meshes.
pub const PLACED_STATE_BIT: u8 = 0b0100;

const MATERIAL_MASK: u32 = 0xFFF;
const STATE_SHIFT: u32 = 12;
const AUX_SHIFT: u32 = 16;
const TEMP_SHIFT: u32 = 24;

/// One voxel, packed into 32 bits (see `docs/PLAN.md` section 3).
///
/// | bits  | field |
/// |-------|-------|
/// | 0-11  | material id (index into the material registry, `< 4096`) |
/// | 12-15 | state (material-defined: damage, moisture bucket, ...) |
/// | 16-23 | aux (fluid fill level or per-material extra data) |
/// | 24-31 | temperature delta from ambient, as `i8` |
///
/// The all-zero value is [`Voxel::AIR`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Voxel(u32);

impl Voxel {
    /// Empty space: material 0, all other fields zero.
    pub const AIR: Voxel = Voxel(0);

    /// A voxel of the given material with state, aux and temperature delta all zero.
    #[inline]
    pub fn from_material(material: MaterialId) -> Voxel {
        debug_assert!(
            material.index() < MAX_MATERIALS,
            "material id {} exceeds the 12-bit limit",
            material.0
        );
        Voxel(u32::from(material.0) & MATERIAL_MASK)
    }

    /// A solid voxel of the given material laid by hand (see [`PLACED_STATE_BIT`]).
    #[inline]
    pub fn placed(material: MaterialId) -> Voxel {
        Voxel::from_material(material).with_state(PLACED_STATE_BIT)
    }

    /// Whether the voxel was laid by hand (see [`PLACED_STATE_BIT`]).
    #[inline]
    pub const fn is_placed(self) -> bool {
        self.state() & PLACED_STATE_BIT != 0
    }

    /// Reinterprets raw packed bits as a voxel.
    #[inline]
    pub const fn from_raw(bits: u32) -> Voxel {
        Voxel(bits)
    }

    /// The raw packed bits.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// The material id.
    #[inline]
    pub fn material(self) -> MaterialId {
        MaterialId((self.0 & MATERIAL_MASK) as u16)
    }

    /// The 4-bit state field.
    #[inline]
    pub const fn state(self) -> u8 {
        ((self.0 >> STATE_SHIFT) & 0xF) as u8
    }

    /// The 8-bit aux field.
    #[inline]
    pub const fn aux(self) -> u8 {
        ((self.0 >> AUX_SHIFT) & 0xFF) as u8
    }

    /// The signed temperature delta.
    #[inline]
    pub const fn temp_delta(self) -> i8 {
        (self.0 >> TEMP_SHIFT) as u8 as i8
    }

    /// Whether the material is air (id 0), regardless of the other fields.
    #[inline]
    pub const fn is_air(self) -> bool {
        self.0 & MATERIAL_MASK == 0
    }

    /// Returns this voxel with a different material.
    #[inline]
    pub fn with_material(self, material: MaterialId) -> Voxel {
        debug_assert!(
            material.index() < MAX_MATERIALS,
            "material id {} exceeds the 12-bit limit",
            material.0
        );
        Voxel((self.0 & !MATERIAL_MASK) | (u32::from(material.0) & MATERIAL_MASK))
    }

    /// Returns this voxel with a different state. `state` must be `< 16`.
    #[inline]
    pub fn with_state(self, state: u8) -> Voxel {
        debug_assert!(state < 16, "state {state} does not fit 4 bits");
        Voxel((self.0 & !(0xF << STATE_SHIFT)) | (u32::from(state & 0xF) << STATE_SHIFT))
    }

    /// Returns this voxel with a different aux byte.
    #[inline]
    pub const fn with_aux(self, aux: u8) -> Voxel {
        Voxel((self.0 & !(0xFF << AUX_SHIFT)) | ((aux as u32) << AUX_SHIFT))
    }

    /// Returns this voxel with a different temperature delta.
    #[inline]
    pub const fn with_temp_delta(self, delta: i8) -> Voxel {
        Voxel((self.0 & !(0xFF << TEMP_SHIFT)) | ((delta as u8 as u32) << TEMP_SHIFT))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn air_is_zero() {
        assert_eq!(Voxel::AIR.raw(), 0);
        assert!(Voxel::AIR.is_air());
        assert_eq!(Voxel::default(), Voxel::AIR);
        assert_eq!(Voxel::from_material(MaterialId::AIR), Voxel::AIR);
    }

    #[test]
    fn bit_layout() {
        let v = Voxel::from_material(MaterialId(0xABC))
            .with_state(0x5)
            .with_aux(0x7E)
            .with_temp_delta(-2);
        assert_eq!(v.raw(), 0xFE7E_5ABC);
        assert_eq!(v.material(), MaterialId(0xABC));
        assert_eq!(v.state(), 5);
        assert_eq!(v.aux(), 0x7E);
        assert_eq!(v.temp_delta(), -2);
        assert!(!v.is_air());
        assert!(Voxel::from_raw(0xFFFF_F000).is_air());
    }

    #[test]
    fn a_placed_voxel_keeps_its_material_and_its_mark_while_it_burns() {
        let v = Voxel::placed(MaterialId(7));
        assert!(v.is_placed() && !Voxel::from_material(MaterialId(7)).is_placed());
        assert_eq!(v.material(), MaterialId(7));
        let burning = v.with_state(v.state() | BURNING_STATE_BIT);
        assert!(burning.is_placed());
        assert_eq!(burning.with_state(burning.state() & !BURNING_STATE_BIT), v);
    }

    proptest! {
        #[test]
        fn fields_are_independent(m in 0u16..4096, s in 0u8..16, a: u8, t: i8, m2 in 0u16..4096) {
            let v = Voxel::from_material(MaterialId(m)).with_state(s).with_aux(a).with_temp_delta(t);
            prop_assert_eq!((v.material(), v.state(), v.aux(), v.temp_delta()), (MaterialId(m), s, a, t));
            let w = v.with_material(MaterialId(m2));
            prop_assert_eq!((w.material(), w.state(), w.aux(), w.temp_delta()), (MaterialId(m2), s, a, t));
        }
    }
}
