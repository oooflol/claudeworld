//! Typed integer ids.

/// Defines a transparent, `Copy` id newtype over an unsigned integer.
///
/// The generated type has `index()` and `from_index()` and derives the usual traits plus serde.
/// The calling crate must depend on `serde`. `from_index` returns `None` if the index does not fit the backing integer.
#[macro_export]
macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident, $repr:ty) => {
        $(#[$meta])*
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord,
            ::serde::Serialize, ::serde::Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub $repr);

        impl $name {
            /// The id as an index into a dense table.
            pub fn index(self) -> usize {
                self.0 as usize
            }

            /// Builds an id from a table index, or `None` if it does not fit.
            pub fn from_index(index: usize) -> Option<Self> {
                <$repr>::try_from(index).ok().map(Self)
            }
        }
    };
}

define_id!(
    /// Index of a material in the material registry.
    MaterialId,
    u16
);

impl MaterialId {
    /// The empty material. Always id 0.
    pub const AIR: MaterialId = MaterialId(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_round_trip() {
        assert_eq!(MaterialId::AIR.index(), 0);
        assert_eq!(MaterialId::from_index(17), Some(MaterialId(17)));
        assert_eq!(MaterialId::from_index(70_000), None);
    }
}
