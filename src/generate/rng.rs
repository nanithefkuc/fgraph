//! Deterministic PRNG, distinct-k offset sampling, and unbiased non-zero field
//! element sampling.
//!
//! A check symbol travels without its graph: both peers regenerate the identical
//! edge set from the check's id alone. That makes reproducibility a wire
//! property, so everything here is fixed by contract. The fixtures under
//! `tests/data/` pin it.

use crate::error::GraphError;
use crate::weight::Weighted;
use core::num::NonZeroU32;
use fgf::{Elem, Field, FieldElem};

/// `SplitMix64` — a fast, high-quality PRNG with trivial state.
///
/// Suitable for low-entropy seeds such as consecutive check ids, because its
/// increment/mix construction decorrelates nearby seeds.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Seed the generator. Any seed is valid, including zero.
    #[inline]
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Next 64-bit output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `[0, bound)`.
    ///
    /// Lemire's multiply-shift with rejection of the biased low band.
    #[inline]
    pub fn below(&mut self, bound: NonZeroU32) -> u32 {
        let bound = bound.get();
        let mut m = u64::from(self.next_u64() as u32).wrapping_mul(u64::from(bound));
        let mut lo = m as u32;
        if lo < bound {
            let threshold = bound.wrapping_neg() % bound;
            while lo < threshold {
                m = u64::from(self.next_u64() as u32).wrapping_mul(u64::from(bound));
                lo = m as u32;
            }
        }
        (m >> 32) as u32
    }
}

/// Seed the edge stream of check symbol `id` within domain `domain_sep`.
///
/// The domain constant is caller-supplied to keep distinct edge streams
/// independent over the same check ids.
#[inline]
#[must_use]
pub fn seed_for(id: u64, domain_sep: u64) -> u64 {
    id ^ domain_sep
}

/// Fill `out` with `out.len()` **distinct** offsets in `[0, span)`.
///
/// Floyd's algorithm for sampling k distinct values from n: exactly k draws,
/// no allocation for `k <= 1024`, fixed draw order. A request for zero offsets
/// consumes no draws.
///
/// # Errors
///
/// [`GraphError::SampleSpanTooSmall`] when `out.len() > span`. Validated before
/// any draw, so `out` and `rng` remain untouched on error.
pub fn distinct_offsets(
    rng: &mut SplitMix64,
    span: u32,
    out: &mut [u32],
) -> Result<(), GraphError> {
    let requested = out.len();
    if u64::try_from(requested).unwrap_or(u64::MAX) > u64::from(span) {
        return Err(GraphError::SampleSpanTooSmall { span, requested });
    }
    sample_distinct(rng, span, out);
    Ok(())
}

/// [`distinct_offsets`] from a seed, for a caller with no other draws to make.
///
/// # Errors
///
/// As [`distinct_offsets`].
pub fn distinct_offsets_seeded(seed: u64, span: u32, out: &mut [u32]) -> Result<(), GraphError> {
    distinct_offsets(&mut SplitMix64::new(seed), span, out)
}

/// Uniformly sample one non-zero element of `F` by masked rejection over the
/// presentation indices `1..F::ORDER` via [`FieldElem::from_index`].
///
/// Each candidate draws one `u64` when `F::ORDER <= 2^64` and two little-endian
/// `u64` words otherwise, masked to the bit length of `F::ORDER - 1`. Candidates
/// equal to `0` or `>= F::ORDER` are rejected and consume a fresh candidate draw.
/// This is unbiased for every finite field (binary towers, prime fields, and
/// wide extensions alike).
#[must_use]
pub fn sample_nonzero<F: Field>(rng: &mut SplitMix64) -> Weighted<F> {
    const {
        assert!(F::ORDER >= 2, "field order must be at least 2");
    }
    let max_index = F::ORDER - 1;
    let bits = 128 - max_index.leading_zeros();
    let mask: u128 = if bits == 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    loop {
        let candidate = if bits <= 64 {
            u128::from(rng.next_u64()) & mask
        } else {
            let lo = rng.next_u64();
            let hi = rng.next_u64();
            (u128::from(lo) | (u128::from(hi) << 64)) & mask
        };
        if candidate != 0 && candidate < F::ORDER {
            let elem = Elem::<F>::from_index(candidate)
                .expect("masked candidate is strictly below F::ORDER");
            return Weighted::new(elem)
                .expect("non-zero presentation index maps to non-zero field element");
        }
    }
}

const EMPTY_SLOT: u32 = u32::MAX;
const LINEAR_THRESHOLD: usize = 64;

/// Floyd's k-of-n, with the span precondition already established.
///
/// Keeps an inline auto-vectorizable linear scan for `k <= 64` (zero stack
/// overhead, no impact on callers' inlining or frame size), and outlines the
/// open-addressed table path so larger `k` stays linear in `k`. Every `j` and
/// `t` satisfies `val < span <= u32::MAX`, so `u32::MAX` is never a valid
/// sample value.
#[inline]
pub(crate) fn sample_distinct(rng: &mut SplitMix64, span: u32, out: &mut [u32]) {
    let k = out.len();
    debug_assert!(
        u64::from(span) >= k as u64,
        "sample_distinct: span {span} < k {k}"
    );
    if k <= LINEAR_THRESHOLD {
        sample_distinct_linear(rng, span, out);
    } else {
        sample_distinct_hashed(rng, span, out);
    }
}

#[inline(never)]
fn sample_distinct_hashed(rng: &mut SplitMix64, span: u32, out: &mut [u32]) {
    let k = out.len();
    match k {
        65..=128 => {
            let mut table = [EMPTY_SLOT; 256];
            sample_distinct_table(rng, span, out, &mut table, 8);
        }
        129..=256 => {
            let mut table = [EMPTY_SLOT; 512];
            sample_distinct_table(rng, span, out, &mut table, 9);
        }
        257..=1024 => {
            let mut table = [EMPTY_SLOT; 2048];
            sample_distinct_table(rng, span, out, &mut table, 11);
        }
        _ => {
            let cap = k
                .checked_mul(2)
                .and_then(usize::checked_next_power_of_two)
                .expect("sample_distinct: table capacity overflows usize");
            let mut table = alloc::vec![EMPTY_SLOT; cap];
            sample_distinct_table(rng, span, out, &mut table, cap.trailing_zeros());
        }
    }
}

#[inline]
fn sample_distinct_linear(rng: &mut SplitMix64, span: u32, out: &mut [u32]) {
    let k = out.len() as u32;
    if k == 0 {
        return;
    }
    for (count, j) in ((span - k)..span).enumerate() {
        let bound = NonZeroU32::new(j + 1).unwrap_or(NonZeroU32::MIN);
        let t = rng.below(bound);
        out[count] = if out[..count].contains(&t) { j } else { t };
    }
}

#[inline]
fn sample_distinct_table(
    rng: &mut SplitMix64,
    span: u32,
    out: &mut [u32],
    table: &mut [u32],
    bits: u32,
) {
    let k = out.len() as u32;
    let mask = table.len() - 1;
    let shift = 32 - bits;
    for (count, j) in ((span - k)..span).enumerate() {
        let bound = NonZeroU32::new(j + 1).unwrap_or(NonZeroU32::MIN);
        let t = rng.below(bound);
        let mut idx = (t.wrapping_mul(0x9E37_79B1) >> shift) as usize;
        let chosen = loop {
            let slot = table[idx];
            if slot == EMPTY_SLOT {
                table[idx] = t;
                break t;
            }
            if slot == t {
                // `j` strictly increases each step, so it is guaranteed absent.
                let mut j_idx = (j.wrapping_mul(0x9E37_79B1) >> shift) as usize;
                while table[j_idx] != EMPTY_SLOT {
                    j_idx = (j_idx + 1) & mask;
                }
                table[j_idx] = j;
                break j;
            }
            idx = (idx + 1) & mask;
        };
        out[count] = chosen;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::FiniteField;
    use fgf::binary::{AES, Polynomial, Rijndael16};
    use fgf::extension::{Extension, QuadMersenne31};
    use fgf::prime::{Goldilocks, Mersenne31};

    type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    const DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;

    fn nz(n: u32) -> NonZeroU32 {
        NonZeroU32::new(n).expect("test bound must be non-zero")
    }

    #[test]
    fn offsets_are_distinct_and_in_range() {
        let mut out = [0u32; 5];
        for id in 0..1000u64 {
            distinct_offsets_seeded(seed_for(id, DOMAIN), 32, &mut out).unwrap();
            for (i, &v) in out.iter().enumerate() {
                assert!(v < 32, "offset out of range: {v}");
                for &w in &out[..i] {
                    assert_ne!(v, w, "duplicate offset at check {id}");
                }
            }
        }
    }

    #[test]
    fn offsets_are_deterministic() {
        let mut a = [0u32; 4];
        let mut b = [0u32; 4];
        distinct_offsets_seeded(seed_for(42, DOMAIN), 64, &mut a).unwrap();
        distinct_offsets_seeded(seed_for(42, DOMAIN), 64, &mut b).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn span_equal_to_k_selects_all() {
        let mut out = [0u32; 8];
        distinct_offsets_seeded(seed_for(7, DOMAIN), 8, &mut out).unwrap();
        out.sort_unstable();
        assert_eq!(out, [0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn zero_k_draws_nothing() {
        let mut rng = SplitMix64::new(1);
        let before = rng.clone();
        distinct_offsets(&mut rng, 8, &mut []).unwrap();
        assert_eq!(rng.0, before.0);
        distinct_offsets(&mut rng, 0, &mut []).unwrap();
        assert_eq!(rng.0, before.0);
    }

    #[test]
    fn oversized_request_is_rejected() {
        let mut rng = SplitMix64::new(1);
        let mut out = [7u32; 3];
        assert_eq!(
            distinct_offsets(&mut rng, 2, &mut out),
            Err(GraphError::SampleSpanTooSmall {
                span: 2,
                requested: 3
            })
        );
        assert_eq!(out, [7; 3]);
    }

    #[test]
    fn below_is_in_range_and_roughly_uniform() {
        let mut rng = SplitMix64::new(123);
        for bound in [1u32, 2, 3, 7, 255, 256, 1000] {
            for _ in 0..1000 {
                assert!(rng.below(nz(bound)) < bound);
            }
        }
        let mut rng = SplitMix64::new(0);
        for _ in 0..100 {
            assert_eq!(rng.below(NonZeroU32::MIN), 0);
        }

        const BOUND: u32 = 3;
        const DRAWS: u32 = 60_000;
        let mut counts = [0u32; BOUND as usize];
        let mut rng = SplitMix64::new(0xFEED_FACE);
        for _ in 0..DRAWS {
            counts[rng.below(nz(BOUND)) as usize] += 1;
        }
        let expected = DRAWS / BOUND;
        for (v, &c) in counts.iter().enumerate() {
            assert!(c.abs_diff(expected) * 50 < expected, "value {v}: {c}");
        }
    }

    #[test]
    fn draws_before_sampling_shift_the_stream() {
        let mut plain = [0u32; 3];
        distinct_offsets_seeded(seed_for(9, DOMAIN), 64, &mut plain).unwrap();

        let mut shifted = [0u32; 3];
        let mut rng = SplitMix64::new(seed_for(9, DOMAIN));
        let _ = rng.next_u64();
        distinct_offsets(&mut rng, 64, &mut shifted).unwrap();

        assert_ne!(plain, shifted);
    }

    #[test]
    fn sample_nonzero_works_across_binary_prime_and_wide_fields() {
        let mut rng = SplitMix64::new(seed_for(42, 0xD1CE_C0EF_FEE1_DEAD));
        let gf8_draws: [Elem<Gf8>; 4] =
            core::array::from_fn(|_| sample_nonzero::<Gf8>(&mut rng).get());
        assert_eq!(
            gf8_draws,
            [
                Elem::<Gf8>::from_raw(0x5e),
                Elem::<Gf8>::from_raw(0x8e),
                Elem::<Gf8>::from_raw(0xa7),
                Elem::<Gf8>::from_raw(0x47),
            ]
        );

        let mut rng = SplitMix64::new(0x1234_5678);
        for _ in 0..128 {
            assert!(!sample_nonzero::<Gf16>(&mut rng).get().is_zero());
            assert!(!sample_nonzero::<Mersenne31>(&mut rng).get().is_zero());
            assert!(!sample_nonzero::<Goldilocks>(&mut rng).get().is_zero());
            assert!(!sample_nonzero::<QuadMersenne31>(&mut rng).get().is_zero());
        }
    }

    #[test]
    fn sample_distinct_matches_linear_floyd_across_all_tiers() {
        for &k in &[0usize, 1, 2, 8, 9, 32, 33, 64, 65, 256, 257, 1024, 1025] {
            for &span in &[
                k as u32,
                (k as u32).saturating_add(1),
                (k as u32).saturating_mul(3).max(16),
            ] {
                let mut fast = alloc::vec![0u32; k];
                let mut slow = alloc::vec![0u32; k];
                let mut rng_fast = SplitMix64::new(0x1357_2468 ^ (k as u64) ^ u64::from(span));
                let mut rng_slow = rng_fast.clone();
                sample_distinct(&mut rng_fast, span, &mut fast);
                sample_distinct_linear(&mut rng_slow, span, &mut slow);
                assert_eq!(fast, slow, "mismatch for k={k}, span={span}");
                assert_eq!(rng_fast.0, rng_slow.0, "rng drift for k={k}, span={span}");
            }
        }
        // Check upper u32::MAX boundary where `EMPTY_SLOT == u32::MAX` must never collide.
        let mut fast = [0u32; 12];
        let mut slow = [0u32; 12];
        let mut rng_fast = SplitMix64::new(0xCAFE_BABE);
        let mut rng_slow = rng_fast.clone();
        sample_distinct(&mut rng_fast, u32::MAX, &mut fast);
        sample_distinct_linear(&mut rng_slow, u32::MAX, &mut slow);
        assert_eq!(fast, slow);
    }
}
