//! Uniform topology with deterministic non-zero field coefficients.

use super::rng::{SplitMix64, sample_nonzero, seed_for};
use super::uniform::{MAX_DOMAIN, check_degree, draw_offsets};
use super::{NeighborBuf, NeighborGen};
use crate::degree::DegreeDistribution;
use crate::error::GraphError;
use crate::id::{CheckId, VarId};
use crate::weight::Weighted;
use core::marker::PhantomData;
use fgf::Field;

fn fill_weighted<F: Field + 'static>(
    out: &mut NeighborBuf<Weighted<F>>,
    count: usize,
    base: u64,
    id: CheckId,
    weight_domain_sep: u64,
) {
    let mut rng = SplitMix64::new(seed_for(id.get(), weight_domain_sep));
    out.fill_trusted_offsets_with(count, |offset| {
        (
            VarId::new(base + u64::from(offset)),
            sample_nonzero::<F>(&mut rng),
        )
    });
}

/// Distinct uniformly sampled variables over a fixed block, with deterministic
/// non-zero coefficients over any [`fgf::Field`].
///
/// Topology and weights use separate caller-chosen domain separators so the
/// topology stream is byte-identical to [`super::Uniform`].
#[derive(Debug, Clone)]
pub struct WeightedUniform<F, D> {
    span: u32,
    degree: D,
    topology_domain_sep: u64,
    weight_domain_sep: u64,
    max_degree: u32,
    field: PhantomData<F>,
}

impl<F: Field, D: DegreeDistribution> WeightedUniform<F, D> {
    /// A weighted generator over variables `0..domain`.
    ///
    /// # Errors
    ///
    /// Returns the same domain and degree errors as [`super::Uniform::new`].
    pub fn new(
        domain: u64,
        degree: D,
        topology_domain_sep: u64,
        weight_domain_sep: u64,
    ) -> Result<Self, GraphError> {
        let max_degree = check_degree(&degree, domain)?;
        if domain > MAX_DOMAIN {
            return Err(GraphError::DomainTooLarge {
                domain,
                max: MAX_DOMAIN,
            });
        }
        Ok(Self {
            span: domain as u32,
            degree,
            topology_domain_sep,
            weight_domain_sep,
            max_degree,
            field: PhantomData,
        })
    }

    /// Number of variables in the block.
    #[inline]
    #[must_use]
    pub fn domain(&self) -> u64 {
        u64::from(self.span)
    }
}

impl<F: Field + 'static, D: DegreeDistribution> NeighborGen for WeightedUniform<F, D> {
    type Weight = Weighted<F>;

    fn neighbors(
        &self,
        id: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        let count = draw_offsets(
            seed_for(id.get(), self.topology_domain_sep),
            self.span,
            self.max_degree,
            &self.degree,
            out,
        )?;
        fill_weighted(out, count, 0, id, self.weight_domain_sep);
        Ok(())
    }

    #[inline]
    fn max_degree(&self) -> u32 {
        self.max_degree
    }
}

/// Distinct uniformly sampled variables over a sliding window, with
/// deterministic non-zero coefficients over any [`fgf::Field`].
#[derive(Debug, Clone)]
pub struct WeightedWindowedUniform<F, D> {
    base: u64,
    span: u32,
    degree: D,
    topology_domain_sep: u64,
    weight_domain_sep: u64,
    max_degree: u32,
    field: PhantomData<F>,
}

impl<F: Field, D: DegreeDistribution> WeightedWindowedUniform<F, D> {
    /// A weighted generator over variables `base..base + span`.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::EmptyDomain`], [`GraphError::ZeroDegree`], or
    /// [`GraphError::DomainOverflow`] for invalid geometry.
    pub fn new(
        base: u64,
        span: u32,
        degree: D,
        topology_domain_sep: u64,
        weight_domain_sep: u64,
    ) -> Result<Self, GraphError> {
        if span == 0 {
            return Err(GraphError::EmptyDomain);
        }
        if degree.max_degree() == 0 {
            return Err(GraphError::ZeroDegree);
        }
        if base.checked_add(u64::from(span) - 1).is_none() {
            return Err(GraphError::DomainOverflow { base, span });
        }
        let max_degree = degree.max_degree().min(span);
        Ok(Self {
            base,
            span,
            degree,
            topology_domain_sep,
            weight_domain_sep,
            max_degree,
            field: PhantomData,
        })
    }

    /// First variable index of the window.
    #[inline]
    #[must_use]
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Number of variables in the window.
    #[inline]
    #[must_use]
    pub fn span(&self) -> u32 {
        self.span
    }
}

impl<F: Field + 'static, D: DegreeDistribution> NeighborGen for WeightedWindowedUniform<F, D> {
    type Weight = Weighted<F>;

    fn neighbors(
        &self,
        id: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        let count = draw_offsets(
            seed_for(id.get(), self.topology_domain_sep),
            self.span,
            self.max_degree,
            &self.degree,
            out,
        )?;
        fill_weighted(out, count, self.base, id, self.weight_domain_sep);
        Ok(())
    }

    #[inline]
    fn max_degree(&self) -> u32 {
        self.max_degree
    }
}

#[cfg(test)]
mod tests {
    use super::{WeightedUniform, WeightedWindowedUniform};
    use crate::degree::Constant;
    use crate::generate::{NeighborBuf, NeighborGen, Uniform, WindowedUniform};
    use crate::weight::{Coefficient, Unit};
    use crate::{CheckId, GraphError};
    use alloc::vec::Vec;
    use fgf::binary::{AES, Polynomial};
    use fgf::extension::QuadMersenne31;
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FiniteField};

    type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

    const TOPOLOGY_DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;
    const WEIGHT_DOMAIN: u64 = 0xD1CE_C0EF_FEE1_DEAD;

    #[test]
    fn weighted_topology_matches_unit_and_draw_order_is_pinned() {
        let degree = Constant::new(4).unwrap();
        let unit = Uniform::new(64, degree, TOPOLOGY_DOMAIN).unwrap();
        let weighted =
            WeightedUniform::<Gf8, _>::new(64, degree, TOPOLOGY_DOMAIN, WEIGHT_DOMAIN).unwrap();
        assert_eq!(weighted.domain(), 64);
        let mut unit_out: NeighborBuf<Unit> = NeighborBuf::with_capacity(4);
        let mut weighted_out = NeighborBuf::with_capacity(4);
        unit.neighbors(CheckId::new(42), &mut unit_out).unwrap();
        weighted
            .neighbors(CheckId::new(42), &mut weighted_out)
            .unwrap();

        assert_eq!(weighted_out.support(), unit_out.support());
        assert_eq!(
            weighted_out
                .weights()
                .iter()
                .map(|weight| weight.get())
                .collect::<Vec<_>>(),
            [
                Elem::<Gf8>::from_raw(0x5e),
                Elem::<Gf8>::from_raw(0x8e),
                Elem::<Gf8>::from_raw(0xa7),
                Elem::<Gf8>::from_raw(0x47),
            ]
        );
    }

    #[test]
    fn zero_weight_candidate_consumes_a_complete_rejection_draw() {
        let generator = WeightedUniform::<Gf8, _>::new(
            8,
            Constant::new(1).unwrap(),
            TOPOLOGY_DOMAIN,
            WEIGHT_DOMAIN,
        )
        .unwrap();
        let mut out = NeighborBuf::with_capacity(1);
        generator.neighbors(CheckId::new(88), &mut out).unwrap();
        assert_eq!(out.weights()[0].get(), Elem::<Gf8>::from_raw(0x3e));
    }

    #[test]
    fn weighted_window_clamps_degree_and_supports_wide_prime_fields() {
        let degree = Constant::new(8).unwrap();
        let unit = WindowedUniform::new(100, 3, degree, TOPOLOGY_DOMAIN).unwrap();
        let weighted_m31 = WeightedWindowedUniform::<Mersenne31, _>::new(
            100,
            3,
            degree,
            TOPOLOGY_DOMAIN,
            WEIGHT_DOMAIN,
        )
        .unwrap();
        let weighted_qm31 = WeightedWindowedUniform::<QuadMersenne31, _>::new(
            100,
            3,
            degree,
            TOPOLOGY_DOMAIN,
            WEIGHT_DOMAIN,
        )
        .unwrap();
        assert_eq!(weighted_m31.base(), 100);
        assert_eq!(weighted_m31.span(), 3);

        let mut unit_out = NeighborBuf::with_capacity(3);
        let mut m31_out = NeighborBuf::with_capacity(3);
        let mut qm31_out = NeighborBuf::with_capacity(3);
        unit.neighbors(CheckId::new(9), &mut unit_out).unwrap();
        weighted_m31
            .neighbors(CheckId::new(9), &mut m31_out)
            .unwrap();
        weighted_qm31
            .neighbors(CheckId::new(9), &mut qm31_out)
            .unwrap();

        assert_eq!(m31_out.support(), unit_out.support());
        assert_eq!(qm31_out.support(), unit_out.support());
        assert!(m31_out.weights().iter().all(|w| !w.is_zero()));
        assert!(qm31_out.weights().iter().all(|w| !w.get().is_zero()));

        // Error paths on weighted constructors.
        assert_eq!(
            WeightedUniform::<Gf8, _>::new(0, degree, TOPOLOGY_DOMAIN, WEIGHT_DOMAIN).unwrap_err(),
            GraphError::EmptyDomain
        );
        assert_eq!(
            WeightedUniform::<Gf8, _>::new(
                u64::from(u32::MAX) + 1,
                Constant::new(1).unwrap(),
                TOPOLOGY_DOMAIN,
                WEIGHT_DOMAIN
            )
            .unwrap_err(),
            GraphError::DomainTooLarge {
                domain: u64::from(u32::MAX) + 1,
                max: u64::from(u32::MAX),
            }
        );
        assert_eq!(
            WeightedWindowedUniform::<Gf8, _>::new(0, 0, degree, TOPOLOGY_DOMAIN, WEIGHT_DOMAIN)
                .unwrap_err(),
            GraphError::EmptyDomain
        );
        assert_eq!(
            WeightedWindowedUniform::<Gf8, _>::new(
                u64::MAX,
                2,
                degree,
                TOPOLOGY_DOMAIN,
                WEIGHT_DOMAIN
            )
            .unwrap_err(),
            GraphError::DomainOverflow {
                base: u64::MAX,
                span: 2,
            }
        );
    }
}
