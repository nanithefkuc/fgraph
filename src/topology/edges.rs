//! Validated per-check edge slices.

use crate::error::GraphError;
use crate::id::VarId;
use crate::weight::{Coefficient, Unit};

/// A validated view of one check's edges.
///
/// Constructing this establishes the canonical edge invariant: equal lengths,
/// non-empty support, each variable at most once, and no zero coefficients.
/// Generated order is deterministic but not necessarily sorted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edges<'a, W = Unit> {
    support: &'a [VarId],
    weights: &'a [W],
}

impl<'a, W: Coefficient> Edges<'a, W> {
    /// Validate parallel support and weight slices as an edge set.
    ///
    /// # Errors
    ///
    /// * [`GraphError::EdgeLengthMismatch`] — the parallel arrays disagree.
    /// * [`GraphError::EmptySupport`] — a check with no support constrains nothing.
    /// * [`GraphError::DuplicateVariable`] — a repeated variable would fold twice.
    /// * [`GraphError::ZeroWeight`] — a zero coefficient is not an edge.
    pub fn new(support: &'a [VarId], weights: &'a [W]) -> Result<Self, GraphError> {
        if support.len() != weights.len() {
            return Err(GraphError::EdgeLengthMismatch {
                support: support.len(),
                weights: weights.len(),
            });
        }
        if support.is_empty() {
            return Err(GraphError::EmptySupport);
        }
        for (i, &var) in support.iter().enumerate() {
            if support[..i].contains(&var) {
                return Err(GraphError::DuplicateVariable { var: var.get() });
            }
            if weights[i].is_zero() {
                return Err(GraphError::ZeroWeight { var: var.get() });
            }
        }
        Ok(Self { support, weights })
    }

    #[inline]
    pub(crate) fn from_validated_parts(support: &'a [VarId], weights: &'a [W]) -> Self {
        debug_assert!(Self::new(support, weights).is_ok());
        Self { support, weights }
    }

    /// The variables this check constrains.
    #[inline]
    #[must_use]
    pub fn support(&self) -> &'a [VarId] {
        self.support
    }

    /// The coefficients, parallel to [`support`](Self::support).
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &'a [W] {
        self.weights
    }

    /// Number of edges.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.support.len()
    }

    /// Always false; an empty edge set cannot be constructed.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The edges as `(variable, coefficient)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (VarId, W)> + 'a {
        let weights = self.weights;
        self.support
            .iter()
            .copied()
            .enumerate()
            .map(move |(i, v)| (v, weights[i]))
    }

    /// Lowest variable index in the support.
    #[must_use]
    pub fn min_var(&self) -> VarId {
        self.support.iter().copied().min().unwrap_or(VarId::ZERO)
    }
}
