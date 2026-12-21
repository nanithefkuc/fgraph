//! Residual check rows and their borrowed public view.

use crate::id::{CheckId, VarId};
use crate::weight::{Coefficient, Unit};

pub(super) const NO_SLOT: u32 = u32::MAX;

/// One resident check after every known variable has been folded out.
///
/// Reduced RHS bytes live in `Peeler::symbol_slab` at `rhs_slot` (or `NO_SLOT`
/// once resolved), and active unknown support/weights live contiguously at
/// `edge_off..edge_off + edge_len` in `Peeler::edge_vars` / `Peeler::edge_weights`
/// bucketed under power-of-two capacity class `edge_cls`.
#[derive(Debug)]
pub(super) struct CheckRow {
    pub(super) rhs_slot: u32,
    pub(super) edge_off: u32,
    pub(super) edge_len: u32,
    pub(super) edge_cls: u8,
    pub(super) resolved: bool,
    pub(super) min_var: Option<VarId>,
}

impl CheckRow {
    #[inline]
    pub(super) fn is_unresolved(&self) -> bool {
        !self.resolved && self.edge_len != 0
    }
}

/// One slot in the check-id ring.
#[derive(Debug, Default)]
pub(super) enum RowSlot {
    #[default]
    Vacant,
    Retired,
    Live(CheckRow),
}

/// A borrowed unresolved check equation.
///
/// `rhs` is already reduced against every known variable, and `weights` is
/// parallel to `support`.
#[derive(Debug, Clone, Copy)]
pub struct StalledRow<'a, W = Unit> {
    pub(super) check: CheckId,
    pub(super) support: &'a [VarId],
    pub(super) weights: &'a [W],
    pub(super) rhs: &'a [u8],
}

impl<'a, W: Coefficient> StalledRow<'a, W> {
    /// Check node that owns this equation.
    #[must_use]
    pub fn check(&self) -> CheckId {
        self.check
    }

    /// Variables still unknown in this equation.
    #[must_use]
    pub fn support(&self) -> &'a [VarId] {
        self.support
    }

    /// Coefficients parallel to [`support`](Self::support).
    #[must_use]
    pub fn weights(&self) -> &'a [W] {
        self.weights
    }

    /// Right-hand side after all known variables have been folded out.
    #[must_use]
    pub fn rhs(&self) -> &'a [u8] {
        self.rhs
    }
}
