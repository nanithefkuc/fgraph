//! Uniform distinct-k edge generators with implicit [`Unit`] coefficients.
//!
//! Both draw a degree, then that many distinct offsets over their domain, from
//! one [`SplitMix64`] stream seeded by `id ^ domain_sep`. [`Uniform`] addresses
//! a fixed block; [`WindowedUniform`] addresses a sliding window and clamps the
//! degree to what the window currently holds.

use super::rng::{SplitMix64, sample_distinct, seed_for};
use super::{NeighborBuf, NeighborGen};
use crate::degree::DegreeDistribution;
use crate::error::GraphError;
use crate::id::{CheckId, VarId};
use crate::weight::{Coefficient, Unit};

/// Largest domain a `u32` offset can address.
pub(super) const MAX_DOMAIN: u64 = u32::MAX as u64;

/// Validate a degree distribution against a domain width.
pub(super) fn check_degree<D: DegreeDistribution>(
    degree: &D,
    domain: u64,
) -> Result<u32, GraphError> {
    if domain == 0 {
        return Err(GraphError::EmptyDomain);
    }
    let max = degree.max_degree();
    if max == 0 {
        return Err(GraphError::ZeroDegree);
    }
    if u64::from(max) > domain {
        return Err(GraphError::DegreeExceedsDomain {
            degree: max,
            domain,
        });
    }
    Ok(max)
}

/// Draw `min(degree, span, cap)` distinct offsets into `out`'s scratch,
/// returning how many landed there.
///
/// Rejects a zero degree sample (from a misbehaving external
/// [`DegreeDistribution`]) with [`GraphError::EmptySupport`] while leaving
/// `out` cleared.
pub(super) fn draw_offsets<D: DegreeDistribution, W: Coefficient>(
    seed: u64,
    span: u32,
    cap: u32,
    degree: &D,
    out: &mut NeighborBuf<W>,
) -> Result<usize, GraphError> {
    let mut rng = SplitMix64::new(seed);
    let drawn = degree.sample(&mut rng);
    let k = drawn.min(span).min(cap) as usize;
    if k == 0 {
        out.clear();
        return Err(GraphError::EmptySupport);
    }
    let scratch = out.offset_scratch(k);
    sample_distinct(&mut rng, span, scratch);
    Ok(k)
}

/// Distinct-k edges over the fixed block `[0, domain)`.
#[derive(Debug, Clone)]
pub struct Uniform<D> {
    span: u32,
    degree: D,
    domain_sep: u64,
    max_degree: u32,
}

impl<D: DegreeDistribution> Uniform<D> {
    /// A generator over variables `0..domain`.
    ///
    /// # Errors
    ///
    /// * [`GraphError::EmptyDomain`] — nothing to draw from.
    /// * [`GraphError::ZeroDegree`] — the distribution can only produce edgeless checks.
    /// * [`GraphError::DegreeExceedsDomain`] — more distinct variables could be requested than exist.
    /// * [`GraphError::DomainTooLarge`] — offsets are `u32`, so the block cannot exceed [`u32::MAX`].
    pub fn new(domain: u64, degree: D, domain_sep: u64) -> Result<Self, GraphError> {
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
            domain_sep,
            max_degree,
        })
    }

    /// Number of variables in the block.
    #[inline]
    #[must_use]
    pub fn domain(&self) -> u64 {
        u64::from(self.span)
    }
}

impl<D: DegreeDistribution> NeighborGen for Uniform<D> {
    type Weight = Unit;

    fn neighbors(&self, id: CheckId, out: &mut NeighborBuf<Unit>) -> Result<(), GraphError> {
        out.clear();
        let k = draw_offsets(
            seed_for(id.get(), self.domain_sep),
            self.span,
            self.max_degree,
            &self.degree,
            out,
        )?;
        out.fill_trusted_offsets(k, Unit::one(), |off| VarId::new(u64::from(off)));
        Ok(())
    }

    #[inline]
    fn max_degree(&self) -> u32 {
        self.max_degree
    }
}

/// Distinct-k edges over the sliding window `[base, base + span)`.
///
/// The degree is clamped to `span`, so an early window produces lower-degree
/// checks rather than failing.
#[derive(Debug, Clone)]
pub struct WindowedUniform<D> {
    base: u64,
    span: u32,
    degree: D,
    domain_sep: u64,
    max_degree: u32,
}

impl<D: DegreeDistribution> WindowedUniform<D> {
    /// A generator over variables `base..base + span`.
    ///
    /// # Errors
    ///
    /// * [`GraphError::EmptyDomain`] — `span` is zero.
    /// * [`GraphError::ZeroDegree`] — the distribution can only produce edgeless checks.
    /// * [`GraphError::DomainOverflow`] — the window's last index would pass [`u64::MAX`].
    pub fn new(base: u64, span: u32, degree: D, domain_sep: u64) -> Result<Self, GraphError> {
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
            domain_sep,
            max_degree,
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

impl<D: DegreeDistribution> NeighborGen for WindowedUniform<D> {
    type Weight = Unit;

    fn neighbors(&self, id: CheckId, out: &mut NeighborBuf<Unit>) -> Result<(), GraphError> {
        out.clear();
        let k = draw_offsets(
            seed_for(id.get(), self.domain_sep),
            self.span,
            self.max_degree,
            &self.degree,
            out,
        )?;
        let base = self.base;
        out.fill_trusted_offsets(k, Unit::one(), |off| VarId::new(base + u64::from(off)));
        Ok(())
    }

    #[inline]
    fn max_degree(&self) -> u32 {
        self.max_degree
    }
}
