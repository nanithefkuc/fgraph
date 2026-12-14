//! Variable, check, and edge identifiers.
//!
//! A Tanner graph has distinct index spaces for variables, checks, and resident
//! edges. Transparent newtypes prevent mixing them at zero runtime cost.

/// A variable node: one source symbol, known or unknown.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct VarId(pub u64);

/// A check node: one constraint over a set of variables.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct CheckId(pub u64);

/// A resident edge in a static [`TannerGraph`](crate::topology::TannerGraph),
/// numbered in canonical check-row order.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct EdgeId(pub u32);

macro_rules! id_impls {
    ($name:ident, $raw:ty, $what:literal) => {
        impl $name {
            #[doc = concat!("The lowest ", $what, " identifier.")]
            pub const ZERO: Self = Self(0);

            #[doc = concat!("Wrap a raw index as a ", $what, " identifier.")]
            #[inline]
            #[must_use]
            pub const fn new(raw: $raw) -> Self {
                Self(raw)
            }

            /// The underlying index.
            #[inline]
            #[must_use]
            pub const fn get(self) -> $raw {
                self.0
            }
        }

        impl From<$raw> for $name {
            #[inline]
            fn from(raw: $raw) -> Self {
                Self(raw)
            }
        }

        impl From<$name> for $raw {
            #[inline]
            fn from(id: $name) -> Self {
                id.0
            }
        }

        impl core::fmt::Display for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

id_impls!(VarId, u64, "variable");
id_impls!(CheckId, u64, "check");
id_impls!(EdgeId, u32, "edge");

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use core::mem::size_of;

    #[test]
    fn ids_are_transparent() {
        assert_eq!(size_of::<VarId>(), size_of::<u64>());
        assert_eq!(size_of::<CheckId>(), size_of::<u64>());
        assert_eq!(size_of::<EdgeId>(), size_of::<u32>());
    }

    #[test]
    fn conversions_round_trip() {
        for raw in [0u64, 1, 42, u64::MAX] {
            assert_eq!(u64::from(VarId::from(raw)), raw);
            assert_eq!(CheckId::new(raw).get(), raw);
            assert_eq!(format!("{}", VarId::new(raw)), format!("{raw}"));
            assert_eq!(format!("{}", CheckId::new(raw)), format!("{raw}"));
        }
        for raw in [0u32, 1, 42, u32::MAX] {
            assert_eq!(u32::from(EdgeId::from(raw)), raw);
            assert_eq!(EdgeId::new(raw).get(), raw);
            assert_eq!(format!("{}", EdgeId::new(raw)), format!("{raw}"));
        }
        assert_eq!(VarId::ZERO.get(), 0);
        assert_eq!(CheckId::ZERO.get(), 0);
        assert_eq!(EdgeId::ZERO.get(), 0);
    }

    #[test]
    fn ids_order_by_index() {
        assert!(VarId(1) < VarId(2));
        assert!(CheckId(u64::MAX) > CheckId(0));
        assert!(EdgeId(1) < EdgeId(2));
    }
}
