//! Reusable residual snapshot and `gfm::hybrid::SparseEquationSource` bridge.

use crate::error::GraphError;
use crate::id::{CheckId, VarId};
use crate::peel::{Peeler, VariableSet};
use crate::weight::{Bits, Coefficient, Lanes, Payload, PeelAction, Unit, Weighted};
use alloc::vec::Vec;
use fgf::binary::BinaryField;
use fgf::{Elem, Field, FieldBuffer};
use gfm::dense::Matrix;
use gfm::hybrid::{Solution, SparseEquation, SparseEquationSource};

mod sealed {
    pub trait Sealed {}
}

/// Sealed mapping from an edge [`Coefficient`] to its per-entry storage inside
/// [`ResidualScratch`].
///
/// Zero-sized `()` for [`Unit`]; [`Elem<F>`] for [`Weighted<F>`].
pub trait ResidualWeight: sealed::Sealed + Coefficient {
    /// Stored element type inside [`ResidualScratch`].
    type Storage: Copy + Default + core::fmt::Debug + 'static;

    /// Convert one edge coefficient to its scratch storage value.
    fn to_storage(self) -> Self::Storage;
}

impl sealed::Sealed for Unit {}

impl ResidualWeight for Unit {
    type Storage = ();

    #[inline]
    fn to_storage(self) -> Self::Storage {}
}

impl<F: Field + 'static> sealed::Sealed for Weighted<F> {}

impl<F: Field + 'static> ResidualWeight for Weighted<F> {
    type Storage = Elem<F>;

    #[inline]
    fn to_storage(self) -> Self::Storage {
        self.get()
    }
}

/// Sealed compatibility check between a [`Peeler`]'s `(Payload, Coefficient)`
/// pair and a `gfm::hybrid::Hybrid<F>` solver field `F`.
///
/// Enforces at compile time that bit-packed [`Bits`] residuals bridge strictly
/// into a 1-byte [`BinaryField`] carrier (closing odd-characteristic binary
/// embeddings).
///
/// ```compile_fail
/// use fgf::prime::Mersenne31;
/// use fgraph::residual::ResidualBridge;
/// use fgraph::weight::{Bits, Unit};
///
/// fn requires_bridge<P: fgraph::weight::Payload, W: ResidualBridge<P, F>, F: fgf::FieldBuffer>() {}
/// requires_bridge::<Bits, Unit, Mersenne31>();
/// ```
pub trait ResidualBridge<P: Payload, F: FieldBuffer>: ResidualWeight + PeelAction<P> {
    /// Compile-time invariant check evaluated before bridging.
    const CHECK: ();
}

impl<F: BinaryField + FieldBuffer + 'static> ResidualBridge<Bits, F> for Unit {
    const CHECK: () = {
        assert!(
            F::BYTES == 1,
            "Bits residuals require a 1-byte BinaryField carrier"
        );
    };
}

impl<F: FieldBuffer + 'static> ResidualBridge<Lanes<F>, F> for Unit {
    const CHECK: () = ();
}

impl<F: FieldBuffer + 'static> ResidualBridge<Lanes<F>, F> for Weighted<F> {
    const CHECK: () = ();
}

/// Reusable scratch holding a compact-ordinal snapshot of stalled peeler rows.
///
/// Reusing one `ResidualScratch` across solves avoids reallocating column maps,
/// sorted row supports, and coefficient buffers once warmed to the high-water
/// geometry.
#[derive(Debug)]
pub struct ResidualScratch<W: ResidualWeight = Unit> {
    columns: Vec<VarId>,
    checks: Vec<CheckId>,
    row_offsets: Vec<usize>,
    supports: Vec<u32>,
    weights: Vec<W::Storage>,
    sort_buf: Vec<(u32, W::Storage)>,
}

impl<W: ResidualWeight> Default for ResidualScratch<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<W: ResidualWeight> ResidualScratch<W> {
    /// Create empty scratch that grows on demand.
    #[must_use]
    pub fn new() -> Self {
        Self {
            columns: Vec::new(),
            checks: Vec::new(),
            row_offsets: Vec::new(),
            supports: Vec::new(),
            weights: Vec::new(),
            sort_buf: Vec::new(),
        }
    }

    /// Number of unknown columns in the most recent snapshot.
    #[inline]
    #[must_use]
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    /// Strictly-increasing unknown variable identifiers in ordinal order.
    #[inline]
    #[must_use]
    pub fn columns(&self) -> &[VarId] {
        &self.columns
    }

    /// Compact `u32` column ordinal for `var`, or `None` if absent.
    #[inline]
    #[must_use]
    pub fn ordinal(&self, var: VarId) -> Option<u32> {
        self.columns
            .binary_search(&var)
            .ok()
            .and_then(|idx| u32::try_from(idx).ok())
    }

    /// Number of stalled rows captured in the most recent snapshot.
    #[inline]
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.checks.len()
    }

    fn clear_snapshot(&mut self) {
        self.columns.clear();
        self.checks.clear();
        self.row_offsets.clear();
        self.supports.clear();
        self.weights.clear();
        self.sort_buf.clear();
    }
}

/// Borrowed view of stalled peeler rows implementing
/// [`gfm::hybrid::SparseEquationSource`].
///
/// Leaves wire-generated edge order untouched inside [`Peeler`] while exposing
/// strictly-sorted compact `u32` column ordinals to `gfm::hybrid::Hybrid`.
#[derive(Debug)]
pub struct ResidualView<'a, P: Payload, W: ResidualWeight + PeelAction<P> = Unit> {
    peeler: &'a Peeler<P, W>,
    scratch: &'a ResidualScratch<W>,
}

impl<'a, P: Payload, W: ResidualWeight + PeelAction<P>> ResidualView<'a, P, W> {
    /// Number of unknown columns in this residual system.
    #[inline]
    #[must_use]
    pub fn column_count(&self) -> usize {
        self.scratch.column_count()
    }

    /// Strictly-increasing unknown variable identifiers in ordinal order.
    #[inline]
    #[must_use]
    pub fn columns(&self) -> &[VarId] {
        self.scratch.columns()
    }

    /// Compact `u32` column ordinal for `var`, or `None` if absent.
    ///
    /// Codecs use this to translate deferred dense / HDPC rows into the same
    /// column space before pushing them into `gfm::hybrid::Hybrid`.
    #[inline]
    #[must_use]
    pub fn ordinal(&self, var: VarId) -> Option<u32> {
        self.scratch.ordinal(var)
    }

    /// Number of stalled rows exposed by this view.
    #[inline]
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.scratch.row_count()
    }

    /// Symbol byte length of every equation's right-hand side.
    #[inline]
    #[must_use]
    pub fn symbol_len(&self) -> usize {
        self.peeler.symbol_len()
    }
}

impl<F: BinaryField + FieldBuffer + 'static> SparseEquationSource<F>
    for ResidualView<'_, Bits, Unit>
{
    fn for_each_equation(&self, visit: &mut impl FnMut(SparseEquation<'_, F>)) {
        let () = <Unit as ResidualBridge<Bits, F>>::CHECK;
        for (row_idx, &check) in self.scratch.checks.iter().enumerate() {
            let start = self.scratch.row_offsets[row_idx];
            let end = self.scratch.row_offsets[row_idx + 1];
            let support = &self.scratch.supports[start..end];
            let rhs = self
                .peeler
                .row_rhs(check)
                .expect("snapshot check row remains live while view borrows peeler");
            visit(SparseEquation::Binary { support, rhs });
        }
    }
}

impl<F: FieldBuffer + 'static> SparseEquationSource<F> for ResidualView<'_, Lanes<F>, Unit> {
    fn for_each_equation(&self, visit: &mut impl FnMut(SparseEquation<'_, F>)) {
        for (row_idx, &check) in self.scratch.checks.iter().enumerate() {
            let start = self.scratch.row_offsets[row_idx];
            let end = self.scratch.row_offsets[row_idx + 1];
            let support = &self.scratch.supports[start..end];
            let rhs = self
                .peeler
                .row_rhs(check)
                .expect("snapshot check row remains live while view borrows peeler");
            visit(SparseEquation::Binary { support, rhs });
        }
    }
}

impl<F: FieldBuffer + 'static> SparseEquationSource<F> for ResidualView<'_, Lanes<F>, Weighted<F>> {
    fn for_each_equation(&self, visit: &mut impl FnMut(SparseEquation<'_, F>)) {
        for (row_idx, &check) in self.scratch.checks.iter().enumerate() {
            let start = self.scratch.row_offsets[row_idx];
            let end = self.scratch.row_offsets[row_idx + 1];
            let support = &self.scratch.supports[start..end];
            let coeffs = &self.scratch.weights[start..end];
            let rhs = self
                .peeler
                .row_rhs(check)
                .expect("snapshot check row remains live while view borrows peeler");
            visit(SparseEquation::Field {
                support,
                coeffs,
                rhs,
            });
        }
    }
}

pub(crate) fn build_view_from_set<'a, P, W>(
    peeler: &'a Peeler<P, W>,
    scratch: &'a mut ResidualScratch<W>,
    unknowns: &VariableSet,
) -> Result<ResidualView<'a, P, W>, GraphError>
where
    P: Payload,
    W: ResidualWeight + PeelAction<P>,
{
    if unknowns.len() > u32::MAX as usize {
        return Err(GraphError::GeometryOverflow {
            rows: peeler.unresolved_count() as u64,
            cols: unknowns.len() as u64,
        });
    }
    scratch.clear_snapshot();
    scratch.columns.extend(unknowns.iter());
    populate_rows(peeler, scratch)
}

#[track_caller]
pub(crate) fn build_view_from_columns<'a, P, W>(
    peeler: &'a Peeler<P, W>,
    scratch: &'a mut ResidualScratch<W>,
    columns: &[VarId],
) -> Result<ResidualView<'a, P, W>, GraphError>
where
    P: Payload,
    W: ResidualWeight + PeelAction<P>,
{
    assert!(
        columns.windows(2).all(|pair| pair[0] < pair[1]),
        "Peeler::residual_for_columns: columns must be strictly increasing"
    );
    if columns.len() > u32::MAX as usize {
        return Err(GraphError::GeometryOverflow {
            rows: peeler.unresolved_count() as u64,
            cols: columns.len() as u64,
        });
    }
    scratch.clear_snapshot();
    scratch.columns.extend_from_slice(columns);
    populate_rows(peeler, scratch)
}

fn populate_rows<'a, P, W>(
    peeler: &'a Peeler<P, W>,
    scratch: &'a mut ResidualScratch<W>,
) -> Result<ResidualView<'a, P, W>, GraphError>
where
    P: Payload,
    W: ResidualWeight + PeelAction<P>,
{
    scratch.row_offsets.push(0);
    for row in peeler.stalled_rows() {
        scratch.sort_buf.clear();
        for (&var, &weight) in row.support().iter().zip(row.weights()) {
            let ordinal = scratch
                .columns
                .binary_search(&var)
                .map_err(|_| GraphError::UnknownVariable { var: var.get() })?;
            scratch.sort_buf.push((ordinal as u32, weight.to_storage()));
        }
        scratch.sort_buf.sort_unstable_by_key(|&(ord, _)| ord);
        for &(ord, elem) in &scratch.sort_buf {
            scratch.supports.push(ord);
            scratch.weights.push(elem);
        }
        scratch.checks.push(row.check());
        scratch.row_offsets.push(scratch.supports.len());
    }
    Ok(ResidualView { peeler, scratch })
}

/// Teach every uniquely determined column from a `gfm::hybrid::Solution` back
/// into `peeler`, returning how many determined columns were applied.
///
/// Undetermined columns are skipped.
///
/// # Panics
///
/// Panics if `solution` was solved for a different column count than `scratch`.
///
/// # Errors
///
/// Propagates any [`GraphError`] returned by [`Peeler::learn_copy`].
#[track_caller]
pub fn learn_determined<P, W, F>(
    peeler: &mut Peeler<P, W>,
    scratch: &ResidualScratch<W>,
    solution: &Solution<F>,
) -> Result<usize, GraphError>
where
    P: Payload,
    W: ResidualBridge<P, F>,
    F: FieldBuffer,
{
    let () = <W as ResidualBridge<P, F>>::CHECK;
    let mut learned = 0usize;
    for (col, &var) in scratch.columns().iter().enumerate() {
        if solution.is_determined(col) {
            peeler.learn_copy(var, solution.value(col))?;
            learned += 1;
        }
    }
    Ok(learned)
}

/// Teach every uniquely determined column from a `gfm::hybrid::Hybrid::solve_into`
/// output pair `(values, determined)` back into `peeler`, returning how many
/// determined columns were applied.
///
/// # Panics
///
/// Panics if `values.rows() != scratch.column_count()` or
/// `determined.len() != scratch.column_count()`.
///
/// # Errors
///
/// Propagates any [`GraphError`] returned by [`Peeler::learn_copy`].
#[track_caller]
pub fn learn_determined_from<P, W, F>(
    peeler: &mut Peeler<P, W>,
    scratch: &ResidualScratch<W>,
    values: &Matrix<F>,
    determined: &[bool],
) -> Result<usize, GraphError>
where
    P: Payload,
    W: ResidualBridge<P, F>,
    F: FieldBuffer,
{
    let () = <W as ResidualBridge<P, F>>::CHECK;
    let cols = scratch.column_count();
    assert_eq!(
        values.rows(),
        cols,
        "learn_determined_from: values has {} rows, expected {cols}",
        values.rows()
    );
    assert_eq!(
        determined.len(),
        cols,
        "learn_determined_from: determined has {} entries, expected {cols}",
        determined.len()
    );
    let mut learned = 0usize;
    for (col, (&var, &is_det)) in scratch.columns().iter().zip(determined).enumerate() {
        if is_det {
            peeler.learn_copy(var, values.row(col))?;
            learned += 1;
        }
    }
    Ok(learned)
}
