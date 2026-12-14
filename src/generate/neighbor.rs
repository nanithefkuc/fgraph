//! Check-neighbor generator trait and reusable scratch buffer.

use crate::error::GraphError;
use crate::id::{CheckId, VarId};
use crate::topology::Edges;
use crate::weight::{Coefficient, Unit};
use alloc::vec::Vec;

/// Generates the edges of a check node.
///
/// Implementations MUST be deterministic and free of side effects: the same
/// `(id, parameters)` yields the same edges on every peer, every run, and every
/// platform.
pub trait NeighborGen {
    /// Coefficient type carried by this generator's edges.
    type Weight: Coefficient;

    /// Generate the edges of `id` into `out`, which is cleared first.
    ///
    /// # Errors
    ///
    /// Generator-specific. A finite generator rejects an out-of-domain `id`. On
    /// any error `out` is left **cleared**, not partially filled, so a caller
    /// can reuse the same scratch for the next check without observing debris.
    fn neighbors(&self, id: CheckId, out: &mut NeighborBuf<Self::Weight>)
    -> Result<(), GraphError>;

    /// Largest degree this generator can produce, for sizing scratch once.
    fn max_degree(&self) -> u32;
}

/// Reusable scratch for one check's edges.
///
/// Two parallel vectors rather than a vector of pairs, so that the weight side
/// vanishes entirely when the coefficient type is zero-sized ([`Unit`]).
/// Reused across checks so steady-state generation allocates nothing once sized
/// to [`NeighborGen::max_degree`].
#[derive(Debug)]
pub struct NeighborBuf<W = Unit> {
    support: Vec<VarId>,
    weights: Vec<W>,
    offsets: Vec<u32>,
    /// True only when populated by a crate-internal generator whose invariants
    /// (non-empty, distinct variables, non-zero weights) are established by
    /// construction. Any external mutation clears this flag so external
    /// [`NeighborGen`] implementations are always validated in release builds.
    trusted: bool,
}

impl<W: Coefficient> Default for NeighborBuf<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<W: Coefficient> NeighborBuf<W> {
    /// An empty buffer that will allocate on first use.
    #[must_use]
    pub fn new() -> Self {
        Self {
            support: Vec::new(),
            weights: Vec::new(),
            offsets: Vec::new(),
            trusted: false,
        }
    }

    /// A buffer sized for `degree` edges up front.
    ///
    /// Size it from [`NeighborGen::max_degree`] once and generation never
    /// allocates again.
    #[must_use]
    pub fn with_capacity(degree: usize) -> Self {
        Self {
            support: Vec::with_capacity(degree),
            weights: Vec::with_capacity(degree),
            offsets: Vec::with_capacity(degree),
            trusted: false,
        }
    }

    /// Drop every edge, keeping the allocations.
    #[inline]
    pub fn clear(&mut self) {
        self.support.clear();
        self.weights.clear();
        self.trusted = false;
    }

    /// Append one edge.
    #[inline]
    pub fn push(&mut self, var: VarId, weight: W) {
        self.trusted = false;
        self.support.push(var);
        self.weights.push(weight);
    }

    /// A `len`-element `u32` scratch region for a generator's own sampling.
    pub fn offset_scratch(&mut self, len: usize) -> &mut [u32] {
        self.trusted = false;
        if self.offsets.len() < len {
            self.offsets.resize(len, 0);
        }
        &mut self.offsets[..len]
    }

    /// Replace the edges with the first `count` scratch offsets, each mapped to
    /// a variable by `map` and carrying `weight`.
    ///
    /// # Panics
    ///
    /// Panics if `count` exceeds the current scratch length.
    pub fn fill_from_offsets(&mut self, count: usize, weight: W, map: impl Fn(u32) -> VarId) {
        assert!(
            count <= self.offsets.len(),
            "fill_from_offsets: count {count} past scratch of {}",
            self.offsets.len()
        );
        self.trusted = false;
        let Self {
            support,
            weights,
            offsets,
            ..
        } = self;
        support.clear();
        weights.clear();
        support.extend(offsets[..count].iter().map(|&off| map(off)));
        weights.extend(core::iter::repeat_n(weight, count));
    }

    /// Crate-private trusted fill from validated distinct offsets with uniform
    /// non-zero `weight`.
    pub(super) fn fill_trusted_offsets(
        &mut self,
        count: usize,
        weight: W,
        map: impl Fn(u32) -> VarId,
    ) {
        debug_assert!(count > 0 && count <= self.offsets.len());
        debug_assert!(!weight.is_zero());
        let Self {
            support,
            weights,
            offsets,
            trusted,
        } = self;
        support.clear();
        weights.clear();
        support.extend(offsets[..count].iter().map(|&off| map(off)));
        weights.extend(core::iter::repeat_n(weight, count));
        *trusted = true;
    }

    /// Crate-private trusted fill from validated distinct offsets with per-edge
    /// non-zero weights.
    pub(super) fn fill_trusted_offsets_with(
        &mut self,
        count: usize,
        mut map: impl FnMut(u32) -> (VarId, W),
    ) {
        debug_assert!(count > 0 && count <= self.offsets.len());
        let Self {
            support,
            weights,
            offsets,
            trusted,
        } = self;
        support.clear();
        weights.clear();
        for &offset in &offsets[..count] {
            let (var, weight) = map(offset);
            debug_assert!(!weight.is_zero());
            support.push(var);
            weights.push(weight);
        }
        *trusted = true;
    }

    /// Crate-private trusted fill from a pre-validated CSR row of distinct
    /// columns with uniform non-zero `weight`.
    pub(super) fn fill_trusted_columns(&mut self, columns: &[u64], weight: W) {
        debug_assert!(!columns.is_empty());
        debug_assert!(!weight.is_zero());
        self.support.clear();
        self.weights.clear();
        self.support.extend(columns.iter().map(|&c| VarId::new(c)));
        self.weights
            .extend(core::iter::repeat_n(weight, columns.len()));
        self.trusted = true;
    }

    /// Number of edges held.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.support.len()
    }

    /// True when no edges are held.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.support.is_empty()
    }

    /// The variables, in generated order.
    #[inline]
    #[must_use]
    pub fn support(&self) -> &[VarId] {
        &self.support
    }

    /// The coefficients, parallel to [`support`](Self::support).
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[W] {
        &self.weights
    }

    /// Borrow the contents as a validated edge set.
    ///
    /// Built-in generators establish the edge invariants at generation time;
    /// externally populated buffers are validated in full here.
    ///
    /// # Errors
    ///
    /// As [`Edges::new`].
    #[inline]
    pub fn edges(&self) -> Result<Edges<'_, W>, GraphError> {
        if self.trusted {
            Ok(Edges::from_validated_parts(&self.support, &self.weights))
        } else {
            Edges::new(&self.support, &self.weights)
        }
    }
}
