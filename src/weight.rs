//! Orthogonal payload domains and edge coefficients.
//!
//! `fgraph` separates the byte layout of symbols ([`Payload`]) from the
//! per-edge scalar weight ([`Coefficient`]), then pairs compatible domains
//! through the sealed [`PeelAction`] trait:
//!
//! - `(Bits, Unit)` — bit-packed GF(2) symbols folded with `fgf::ops::bits::xor_assign`.
//! - `(Lanes<F>, Unit)` — packed `F` symbols with zero-sized implicit unit
//!   weights, folded with field subtraction `fgf::ops::sub_assign::<F>`.
//! - `(Lanes<F>, Weighted<F>)` — packed `F` symbols with non-zero `Elem<F>`
//!   weights, folded with `fgf::ops::mul_sub::<F>` and peeled with
//!   `fgf::ops::mul_assign::<F>(value, w.inv())`.
//!
//! Invalid pairings such as `(Bits, Weighted<_>)` or mismatched fields fail to
//! compile. Field arithmetic always comes from `fgf`.

use core::marker::PhantomData;
use fgf::{Elem, Field, FieldBuffer, FieldElem};

mod sealed {
    pub trait Sealed {}
}

/// Packed byte-buffer domain for symbol payloads.
///
/// Sealed: [`Bits`] selects bit-packed GF(2) bytes; [`Lanes<F>`] selects
/// packed elements of `F: fgf::FieldBuffer`.
pub trait Payload: sealed::Sealed + Copy + core::fmt::Debug + 'static {
    /// Width in bytes of one packed element.
    ///
    /// A symbol length must be a positive multiple of `ELEMENT_BYTES`.
    const ELEMENT_BYTES: usize;

    /// Returns whether every element in `buf` is zero.
    ///
    /// # Panics
    ///
    /// Panics if `buf.len()` is not a multiple of `ELEMENT_BYTES`.
    fn is_zero(buf: &[u8]) -> bool;
}

/// Bit-packed GF(2) symbol payload: eight GF(2) elements per byte.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
pub struct Bits;

impl sealed::Sealed for Bits {}

impl Payload for Bits {
    const ELEMENT_BYTES: usize = 1;

    #[inline]
    fn is_zero(buf: &[u8]) -> bool {
        if let Some(bits) = buf.len().checked_mul(8) {
            fgf::ops::bits::is_zero(buf, bits)
        } else {
            buf.iter().all(|&byte| byte == 0)
        }
    }
}

/// Packed byte-lane symbol payload over `F: fgf::FieldBuffer`.
pub struct Lanes<F: FieldBuffer>(PhantomData<F>);

impl<F: FieldBuffer> Clone for Lanes<F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: FieldBuffer> Copy for Lanes<F> {}

impl<F: FieldBuffer> PartialEq for Lanes<F> {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<F: FieldBuffer> Eq for Lanes<F> {}

impl<F: FieldBuffer> Default for Lanes<F> {
    #[inline]
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<F: FieldBuffer> core::hash::Hash for Lanes<F> {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, _state: &mut H) {}
}

impl<F: FieldBuffer> core::fmt::Debug for Lanes<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("Lanes").field(&F::NAME).finish()
    }
}

impl<F: FieldBuffer + 'static> sealed::Sealed for Lanes<F> {}

impl<F: FieldBuffer + 'static> Payload for Lanes<F> {
    const ELEMENT_BYTES: usize = F::BYTES;

    #[inline]
    fn is_zero(buf: &[u8]) -> bool {
        fgf::ops::is_zero::<F>(buf)
    }
}

/// Non-zero scalar coefficient attached to a graph edge.
///
/// Sealed: [`Unit`] is zero-sized (implicit coefficient 1); [`Weighted<F>`]
/// stores a validated non-zero [`Elem<F>`] requiring only `F: fgf::Field`.
pub trait Coefficient: sealed::Sealed + Copy + Eq + Default + core::fmt::Debug + 'static {
    /// The multiplicative identity.
    fn one() -> Self;

    /// Returns whether this coefficient is zero.
    fn is_zero(self) -> bool;
}

/// Implicit unit edge coefficient (`1`), zero-sized so parallel weight vectors
/// allocate nothing.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash, PartialOrd, Ord)]
pub struct Unit;

impl sealed::Sealed for Unit {}

impl Coefficient for Unit {
    #[inline]
    fn one() -> Self {
        Self
    }

    #[inline]
    fn is_zero(self) -> bool {
        false
    }
}

/// A validated non-zero edge coefficient over any [`fgf::Field`].
///
/// Construction rejects zero, so a stored weighted edge is always invertible
/// when peeling reaches degree one. `Default` yields the multiplicative
/// identity so generic scratch growth never introduces a zero edge.
#[repr(transparent)]
pub struct Weighted<F: Field> {
    value: Elem<F>,
}

impl<F: Field> Weighted<F> {
    /// Construct a non-zero coefficient, or return `None` for zero.
    #[inline]
    #[must_use]
    pub fn new(value: Elem<F>) -> Option<Self> {
        (!value.is_zero()).then_some(Self { value })
    }

    /// The underlying field element.
    #[inline]
    #[must_use]
    pub const fn get(self) -> Elem<F> {
        self.value
    }
}

impl<F: Field> Clone for Weighted<F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Field> Copy for Weighted<F> {}

impl<F: Field> PartialEq for Weighted<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<F: Field> Eq for Weighted<F> {}

impl<F: Field> Default for Weighted<F> {
    #[inline]
    fn default() -> Self {
        Self {
            value: Elem::<F>::ONE,
        }
    }
}

impl<F: Field> core::hash::Hash for Weighted<F> {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.value.hash(state);
    }
}

impl<F: Field> core::fmt::Debug for Weighted<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("Weighted").field(&self.value).finish()
    }
}

impl<F: Field + 'static> sealed::Sealed for Weighted<F> {}

impl<F: Field + 'static> Coefficient for Weighted<F> {
    #[inline]
    fn one() -> Self {
        Self {
            value: Elem::<F>::ONE,
        }
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.value.is_zero()
    }
}

/// Sealed pairing between a symbol [`Payload`] and a compatible [`Coefficient`]
/// for peeling reduction and degree-one scaling.
///
/// Invalid pairings fail to compile:
///
/// ```compile_fail
/// use fgf::{FiniteField, binary::{AES, Polynomial}};
/// use fgraph::weight::{Bits, PeelAction, Weighted};
///
/// type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
/// fn requires_action<P: fgraph::weight::Payload, W: PeelAction<P>>() {}
/// requires_action::<Bits, Weighted<Gf8>>();
/// ```
///
/// ```compile_fail
/// use fgf::{FiniteField, binary::{AES, Polynomial, Rijndael16}, extension::Extension};
/// use fgraph::weight::{Lanes, PeelAction, Weighted};
///
/// type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
/// type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
/// fn requires_action<P: fgraph::weight::Payload, W: PeelAction<P>>() {}
/// requires_action::<Lanes<Gf8>, Weighted<Gf16>>();
/// ```
pub trait PeelAction<P: Payload>: Coefficient {
    /// Fold a known variable out of a check's right-hand side:
    /// `dst -= weight * src`.
    ///
    /// # Panics
    ///
    /// Panics if `dst` and `src` differ in length or hold a partial element.
    fn fold_known(dst: &mut [u8], weight: Self, src: &[u8]);

    /// Scale a degree-one check's reduced right-hand side by `weight⁻¹`:
    /// `value *= weight⁻¹`.
    ///
    /// # Panics
    ///
    /// Panics if `value` holds a partial element.
    fn scale_inv(value: &mut [u8], weight: Self);

    /// Fold offset-addressed known symbols out of one contiguous backing region:
    /// `dst -= sum(weights[i] * region[offsets[i]..offsets[i] + dst.len()])`.
    #[doc(hidden)]
    fn fold_known_offsets(dst: &mut [u8], offsets: &[u32], weights: &[Self], region: &[u8]);
}

impl PeelAction<Bits> for Unit {
    #[inline]
    fn fold_known(dst: &mut [u8], _weight: Self, src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len(), "fold_known: length mismatch");
        fgf::ops::bits::xor_assign(dst, src);
    }

    #[inline]
    fn scale_inv(_value: &mut [u8], _weight: Self) {}

    #[inline]
    fn fold_known_offsets(dst: &mut [u8], offsets: &[u32], _weights: &[Self], region: &[u8]) {
        fgf::ops::bits::xor_gather_offsets(dst, offsets, region);
    }
}

impl<F: FieldBuffer + 'static> PeelAction<Lanes<F>> for Unit {
    #[inline]
    fn fold_known(dst: &mut [u8], _weight: Self, src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len(), "fold_known: length mismatch");
        fgf::ops::sub_assign::<F>(dst, src);
    }

    #[inline]
    fn scale_inv(_value: &mut [u8], _weight: Self) {}

    #[inline]
    fn fold_known_offsets(dst: &mut [u8], offsets: &[u32], _weights: &[Self], region: &[u8]) {
        fgf::ops::sub_gather_offsets::<F>(dst, offsets, region);
    }
}

impl<F: FieldBuffer + 'static> PeelAction<Lanes<F>> for Weighted<F> {
    #[inline]
    fn fold_known(dst: &mut [u8], weight: Self, src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len(), "fold_known: length mismatch");
        fgf::ops::mul_sub::<F>(dst, weight.value, src);
    }

    #[inline]
    fn scale_inv(value: &mut [u8], weight: Self) {
        debug_assert!(!weight.value.is_zero());
        fgf::ops::mul_assign::<F>(value, weight.value.inv());
    }

    #[inline]
    fn fold_known_offsets(dst: &mut [u8], offsets: &[u32], weights: &[Self], region: &[u8]) {
        debug_assert_eq!(offsets.len(), weights.len());
        const CHUNK: usize = 64;
        let mut coeffs = [Elem::<F>::ONE; CHUNK];
        for (off_chunk, w_chunk) in offsets.chunks(CHUNK).zip(weights.chunks(CHUNK)) {
            let n = off_chunk.len();
            for i in 0..n {
                coeffs[i] = w_chunk[i].value;
            }
            fgf::ops::mul_sub_gather_offsets::<F>(dst, &coeffs[..n], off_chunk, region);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::mem::size_of;
    use fgf::FiniteField;
    use fgf::binary::{AES, Polynomial, Rijndael16};
    use fgf::extension::Extension;
    use fgf::prime::Mersenne31;

    type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    #[test]
    fn unit_is_zero_sized() {
        assert_eq!(size_of::<Unit>(), 0);
        assert_eq!(size_of::<Option<Unit>>(), 1);
        assert_eq!(size_of::<Bits>(), 0);
        assert_eq!(size_of::<Lanes<Gf8>>(), 0);
    }

    #[test]
    fn unit_weight_vectors_never_allocate() {
        let mut v: Vec<Unit> = Vec::new();
        let ptr = v.as_ptr();
        for _ in 0..100_000 {
            v.push(Unit);
        }
        assert_eq!(v.len(), 100_000);
        assert_eq!(v.capacity(), usize::MAX);
        assert_eq!(v.as_ptr(), ptr);
        v.swap_remove(0);
        assert_eq!(v.len(), 99_999);
        assert_eq!(v.as_ptr(), ptr);
    }

    #[test]
    fn bits_fold_is_xor_and_is_zero_checks_all_bytes() {
        let mut dst = [0xF0u8, 0x0F, 0xAA, 0x55, 0x01];
        let src = [0x0Fu8, 0xF0, 0xFF, 0x55, 0x80];
        <Unit as PeelAction<Bits>>::fold_known(&mut dst, Unit::one(), &src);
        assert_eq!(dst, [0xFF, 0xFF, 0x55, 0x00, 0x81]);
        assert!(!Bits::is_zero(&dst));
        let copy = dst;
        <Unit as PeelAction<Bits>>::fold_known(&mut dst, Unit, &copy);
        assert!(Bits::is_zero(&dst));
        <Unit as PeelAction<Bits>>::scale_inv(&mut dst, Unit);
        assert!(Bits::is_zero(&dst));
    }

    #[test]
    fn bits_fold_handles_ragged_lengths() {
        for len in [0usize, 1, 7, 15, 16, 17, 31, 63, 64, 65, 77, 255] {
            let src: Vec<u8> = (0..len).map(|i| (i as u8) ^ 0x5A).collect();
            let mut dst = vec![0u8; len];
            <Unit as PeelAction<Bits>>::fold_known(&mut dst, Unit, &src);
            assert_eq!(dst, src, "at len {len}");
        }
    }

    #[test]
    fn weighted_gf16_fold_and_scale_inv_round_trip() {
        let coeff = Elem::<Gf16>::from_raw(0x1234);
        let weight = Weighted::<Gf16>::new(coeff).unwrap();
        assert!(Weighted::<Gf16>::new(Elem::<Gf16>::ZERO).is_none());
        assert_eq!(weight.get(), coeff);
        assert_eq!(Weighted::<Gf16>::default(), Weighted::one());
        assert!(!weight.is_zero());

        for len in [Gf16::BYTES, 64, 66] {
            let src: Vec<u8> = (0..len)
                .map(|i| (i as u8).wrapping_mul(29).wrapping_add(7))
                .collect();
            let mut rhs = vec![0u8; len];
            fgf::ops::mul_add::<Gf16>(&mut rhs, coeff, &src);
            let mut peeled = rhs.clone();
            <Weighted<Gf16> as PeelAction<Lanes<Gf16>>>::scale_inv(&mut peeled, weight);
            assert_eq!(peeled, src, "scale_inv mismatch at len {len}");

            <Weighted<Gf16> as PeelAction<Lanes<Gf16>>>::fold_known(&mut rhs, weight, &src);
            assert!(
                Lanes::<Gf16>::is_zero(&rhs),
                "fold must cancel at len {len}"
            );
        }
    }

    #[test]
    fn odd_characteristic_fold_subtracts_for_unit_and_weighted() {
        let x0 = Elem::<Mersenne31>::from_raw(7);
        let x1 = Elem::<Mersenne31>::from_raw(19);
        let w0 = Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(3)).unwrap();
        let w1 = Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(5)).unwrap();

        // Unit: rhs = x0 + x1; folding x0 yields x1 (NOT x0 + x1 + x0).
        let x0_bytes = x0.to_raw().to_le_bytes();
        let x1_bytes = x1.to_raw().to_le_bytes();
        let mut unit_rhs = [0u8; 4];
        fgf::ops::add_assign::<Mersenne31>(&mut unit_rhs, &x0_bytes);
        fgf::ops::add_assign::<Mersenne31>(&mut unit_rhs, &x1_bytes);
        <Unit as PeelAction<Lanes<Mersenne31>>>::fold_known(&mut unit_rhs, Unit, &x0_bytes);
        assert_eq!(unit_rhs, x1_bytes);
        <Unit as PeelAction<Lanes<Mersenne31>>>::fold_known(&mut unit_rhs, Unit, &x1_bytes);
        assert!(Lanes::<Mersenne31>::is_zero(&unit_rhs));

        // Weighted: rhs = w0*x0 + w1*x1; folding (w0, x0) then scaling by w1^-1 yields x1.
        let mut rhs = [0u8; 4];
        fgf::ops::mul_add::<Mersenne31>(&mut rhs, w0.get(), &x0_bytes);
        fgf::ops::mul_add::<Mersenne31>(&mut rhs, w1.get(), &x1_bytes);
        <Weighted<Mersenne31> as PeelAction<Lanes<Mersenne31>>>::fold_known(
            &mut rhs, w0, &x0_bytes,
        );
        <Weighted<Mersenne31> as PeelAction<Lanes<Mersenne31>>>::scale_inv(&mut rhs, w1);
        assert_eq!(rhs, x1_bytes);
    }

    #[test]
    #[allow(clippy::clone_on_copy)]
    fn unit_is_never_zero_and_lanes_traits_work() {
        assert!(!Unit.is_zero());
        let a = Lanes::<Gf8>::default();
        let b = a.clone();
        assert_eq!(a, b);
        assert!(!alloc::format!("{a:?}").is_empty());
        let w = Weighted::<Gf8>::new(Elem::<Gf8>::from_raw(1)).unwrap();
        assert_eq!(w.clone(), Weighted::one());
        assert!(!alloc::format!("{w:?}").is_empty());
        let mut h1 = DummyHash(0);
        let mut h2 = DummyHash(0);
        core::hash::Hash::hash(&a, &mut h1);
        core::hash::Hash::hash(&w, &mut h2);
        assert_eq!(h1.0, 0);
    }

    #[test]
    fn fold_known_offsets_matches_scalar_fold_across_domains() {
        const SYM_LEN: usize = 8;
        let mut region = vec![0u8; 4 * SYM_LEN];
        for (i, byte) in region.iter_mut().enumerate() {
            *byte = (i as u8).wrapping_mul(13).wrapping_add(1);
        }
        // Keep Mersenne31 lanes strictly canonical.
        for chunk in region.as_chunks_mut::<4>().0 {
            chunk[3] &= 0x7F;
        }
        let offsets = [
            0u32,
            SYM_LEN as u32,
            (2 * SYM_LEN) as u32,
            (3 * SYM_LEN) as u32,
        ];

        let mut dst_bits = [0xA5u8; SYM_LEN];
        let mut ref_bits = dst_bits;
        <Unit as PeelAction<Bits>>::fold_known_offsets(
            &mut dst_bits,
            &offsets,
            &[Unit; 4],
            &region,
        );
        for &off in &offsets {
            let s = off as usize;
            <Unit as PeelAction<Bits>>::fold_known(&mut ref_bits, Unit, &region[s..s + SYM_LEN]);
        }
        assert_eq!(dst_bits, ref_bits);

        let mut dst_m31_u = [0u8; SYM_LEN];
        let mut ref_m31_u = dst_m31_u;
        <Unit as PeelAction<Lanes<Mersenne31>>>::fold_known_offsets(
            &mut dst_m31_u,
            &offsets,
            &[Unit; 4],
            &region,
        );
        for &off in &offsets {
            let s = off as usize;
            <Unit as PeelAction<Lanes<Mersenne31>>>::fold_known(
                &mut ref_m31_u,
                Unit,
                &region[s..s + SYM_LEN],
            );
        }
        assert_eq!(dst_m31_u, ref_m31_u);

        let ws = [
            Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(3)).unwrap(),
            Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(5)).unwrap(),
            Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(7)).unwrap(),
            Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(11)).unwrap(),
        ];
        let mut dst_m31_w = [1u8, 0, 0, 0, 2, 0, 0, 0];
        let mut ref_m31_w = dst_m31_w;
        <Weighted<Mersenne31> as PeelAction<Lanes<Mersenne31>>>::fold_known_offsets(
            &mut dst_m31_w,
            &offsets,
            &ws,
            &region,
        );
        for (&off, &w) in offsets.iter().zip(&ws) {
            let s = off as usize;
            <Weighted<Mersenne31> as PeelAction<Lanes<Mersenne31>>>::fold_known(
                &mut ref_m31_w,
                w,
                &region[s..s + SYM_LEN],
            );
        }
        assert_eq!(dst_m31_w, ref_m31_w);
    }

    struct DummyHash(u64);
    impl core::hash::Hasher for DummyHash {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(31).wrapping_add(u64::from(b));
            }
        }
    }
}
