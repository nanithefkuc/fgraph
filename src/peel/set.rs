//! Bounded dense bitmap set of [`VarId`]s with explicit monotone retirement.

use crate::error::GraphError;
use crate::id::VarId;
use crate::index::{IndexSet, Membership};
use core::num::NonZeroUsize;

/// A bounded set of dense [`VarId`]s stored as a bitmap with explicit monotone
/// retirement.
///
/// Membership, insertion, and removal are bit operations, `len` is maintained
/// in `O(1)`, and iteration scans words ascending while skipping empty words.
/// Retired identifiers below [`floor`](Self::floor) cannot be re-inserted.
#[derive(Debug)]
pub struct VariableSet {
    inner: IndexSet,
}

impl VariableSet {
    /// Create an empty set bounded to at most `max_span` simultaneously-live
    /// variable identifiers.
    #[must_use]
    pub fn new(max_span: NonZeroUsize) -> Self {
        Self {
            inner: IndexSet::new(max_span),
        }
    }

    /// Number of member variables.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// True when the set contains no variables.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Highest retirement horizon ever applied.
    #[inline]
    #[must_use]
    pub fn floor(&self) -> VarId {
        VarId::new(self.inner.floor())
    }

    /// Configured maximum live span.
    #[inline]
    #[must_use]
    pub fn max_span(&self) -> NonZeroUsize {
        self.inner.max_span()
    }

    /// Insert `var`, returning whether it was newly added.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::IndexRetired`], [`GraphError::LiveSpanExceeded`],
    /// or [`GraphError::IndexNotRepresentable`] without mutating the set.
    #[inline]
    pub fn insert(&mut self, var: VarId) -> Result<bool, GraphError> {
        self.inner.insert(var.get())
    }

    /// Remove `var`, returning whether it had been present.
    #[inline]
    pub fn remove(&mut self, var: VarId) -> bool {
        self.inner.remove(var.get())
    }

    /// True when `var` is currently a member.
    #[inline]
    #[must_use]
    pub fn contains(&self, var: VarId) -> bool {
        self.inner.contains(var.get())
    }

    /// Membership state of `var`: member, vacant, or retired.
    #[inline]
    #[must_use]
    pub fn status(&self, var: VarId) -> Membership {
        self.inner.status(var.get())
    }

    /// True when `var` lies below [`floor`](Self::floor).
    #[inline]
    #[must_use]
    pub fn is_retired(&self, var: VarId) -> bool {
        self.inner.is_retired(var.get())
    }

    /// Members in `[lo, hi)`, ascending.
    pub fn range(&self, lo: VarId, hi: VarId) -> impl Iterator<Item = VarId> + '_ {
        self.inner.range(lo.get(), hi.get()).map(VarId::new)
    }

    /// Every member, ascending.
    pub fn iter(&self) -> impl Iterator<Item = VarId> + '_ {
        self.inner.iter().map(VarId::new)
    }

    /// Drop every member below `horizon` and advance [`floor`](Self::floor).
    #[inline]
    pub fn retire_below(&mut self, horizon: VarId) {
        self.inner.retire_below(horizon.get());
    }
}
