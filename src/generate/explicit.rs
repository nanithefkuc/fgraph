//! A fixed parity-check matrix, stored as compressed sparse rows.

use super::{NeighborBuf, NeighborGen};
use crate::error::GraphError;
use crate::id::CheckId;
use crate::weight::{Coefficient, Unit};
use alloc::vec::Vec;

/// Reject a column repeated within one row using a scratch sort so the stored
/// order is preserved verbatim.
fn check_distinct(row: &[u64], scratch: &mut Vec<u64>) -> Result<(), GraphError> {
    scratch.clear();
    scratch.extend_from_slice(row);
    scratch.sort_unstable();
    for pair in scratch.windows(2) {
        if pair[0] == pair[1] {
            return Err(GraphError::DuplicateVariable { var: pair[0] });
        }
    }
    Ok(())
}

/// A validated parity-check matrix in compressed sparse row form.
///
/// Row `r` is `columns[offsets[r]..offsets[r + 1]]`, so `offsets` holds
/// `rows + 1` entries. Each row's stored order is preserved verbatim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExplicitMatrix {
    offsets: Vec<usize>,
    columns: Vec<u64>,
    column_count: u64,
    max_degree: u32,
}

impl ExplicitMatrix {
    /// A generator over the CSR matrix `(offsets, columns)` addressing
    /// `column_count` variables.
    ///
    /// # Errors
    ///
    /// * [`GraphError::CsrOffsetsEmpty`] — `offsets` is empty.
    /// * [`GraphError::CsrOffsetsNotMonotone`] — an offset decreased.
    /// * [`GraphError::CsrRowRangePastEnd`] — a row range extends past `columns`.
    /// * [`GraphError::CsrColumnOutOfRange`] — a column is `>= column_count`.
    /// * [`GraphError::EmptySupport`] — a row has no entries.
    /// * [`GraphError::DuplicateVariable`] — a column repeats within one row.
    pub fn new(
        offsets: Vec<usize>,
        columns: Vec<u64>,
        column_count: u64,
    ) -> Result<Self, GraphError> {
        if offsets.is_empty() {
            return Err(GraphError::CsrOffsetsEmpty);
        }
        for (index, pair) in offsets.windows(2).enumerate() {
            if pair[1] < pair[0] {
                return Err(GraphError::CsrOffsetsNotMonotone {
                    row: index + 1,
                    previous: pair[0],
                    current: pair[1],
                });
            }
        }

        let mut scratch = Vec::new();
        let mut max_degree = 0u32;
        for row in 0..offsets.len() - 1 {
            let (start, end) = (offsets[row], offsets[row + 1]);
            if end > columns.len() {
                return Err(GraphError::CsrRowRangePastEnd {
                    row,
                    end,
                    len: columns.len(),
                });
            }
            let entries = &columns[start..end];
            if entries.is_empty() {
                return Err(GraphError::EmptySupport);
            }
            for &column in entries {
                if column >= column_count {
                    return Err(GraphError::CsrColumnOutOfRange {
                        row,
                        column,
                        columns: column_count,
                    });
                }
            }
            check_distinct(entries, &mut scratch)?;
            max_degree = max_degree.max(u32::try_from(entries.len()).unwrap_or(u32::MAX));
        }

        Ok(Self {
            offsets,
            columns,
            column_count,
            max_degree,
        })
    }

    /// Number of check rows.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Number of variables the matrix addresses.
    #[inline]
    #[must_use]
    pub fn columns(&self) -> u64 {
        self.column_count
    }

    /// The columns of one row, in the order supplied, or `None` if `row` is out
    /// of bounds.
    #[inline]
    #[must_use]
    pub fn row(&self, row: usize) -> Option<&[u64]> {
        let end = *self.offsets.get(row.checked_add(1)?)?;
        Some(&self.columns[self.offsets[row]..end])
    }
}

impl NeighborGen for ExplicitMatrix {
    type Weight = Unit;

    fn neighbors(&self, id: CheckId, out: &mut NeighborBuf<Unit>) -> Result<(), GraphError> {
        out.clear();
        let Some(row) = usize::try_from(id.get()).ok().and_then(|row| self.row(row)) else {
            return Err(GraphError::CheckOutOfRange {
                check: id.get(),
                rows: self.rows() as u64,
            });
        };
        out.fill_trusted_columns(row, Unit::one());
        Ok(())
    }

    #[inline]
    fn max_degree(&self) -> u32 {
        self.max_degree
    }
}

#[cfg(test)]
mod tests {
    use super::ExplicitMatrix;
    use crate::error::GraphError;
    use crate::generate::{NeighborBuf, NeighborGen};
    use crate::id::{CheckId, VarId};
    use crate::peel::{Peeler, PoolConfig, VariableState};
    use crate::weight::{Bits, Unit};
    use alloc::vec;
    use alloc::vec::Vec;
    use core::num::NonZeroUsize;

    const HAMMING_OFFSETS: [usize; 4] = [0, 4, 8, 12];
    const HAMMING_COLUMNS: [u64; 12] = [0, 2, 4, 6, 1, 2, 5, 6, 3, 4, 5, 6];
    const HAMMING_ROWS: [&[u64]; 3] = [&[0, 2, 4, 6], &[1, 2, 5, 6], &[3, 4, 5, 6]];
    const HAMMING_VARS: u64 = 7;
    const SYMBOL_LEN: usize = 4;

    fn hamming() -> ExplicitMatrix {
        ExplicitMatrix::new(
            HAMMING_OFFSETS.to_vec(),
            HAMMING_COLUMNS.to_vec(),
            HAMMING_VARS,
        )
        .expect("the Hamming matrix is well formed")
    }

    fn support(columns: &[u64]) -> Vec<VarId> {
        columns.iter().copied().map(VarId::new).collect()
    }

    fn symbol(var: u64) -> [u8; SYMBOL_LEN] {
        let b = var as u8;
        [
            b.wrapping_mul(37).wrapping_add(1),
            b.wrapping_mul(53).wrapping_add(2),
            b.wrapping_mul(97).wrapping_add(3),
            b.wrapping_mul(131).wrapping_add(5),
        ]
    }

    #[test]
    fn hamming_7_4_generates_each_stored_row_verbatim() {
        let matrix = hamming();
        assert_eq!(matrix.rows(), 3);
        assert_eq!(matrix.columns(), 7);
        let mut out = NeighborBuf::<Unit>::with_capacity(4);
        for (row, &expected) in HAMMING_ROWS.iter().enumerate() {
            assert_eq!(matrix.row(row), Some(expected));
            matrix
                .neighbors(CheckId::new(row as u64), &mut out)
                .expect("row is in range");
            assert_eq!(out.support(), support(expected).as_slice());
            assert_eq!(out.weights(), [Unit; 4].as_slice());
        }
        assert_eq!(matrix.row(3), None);
    }

    #[test]
    fn stored_column_order_survives_unsorted() {
        let matrix = ExplicitMatrix::new(vec![0, 4], vec![6, 2, 5, 1], HAMMING_VARS)
            .expect("one unsorted row is well formed");
        let mut out = NeighborBuf::<Unit>::new();
        matrix
            .neighbors(CheckId::new(0), &mut out)
            .expect("row is in range");
        assert_eq!(out.support(), support(&[6, 2, 5, 1]).as_slice());
    }

    #[test]
    fn max_degree_is_the_widest_row() {
        assert_eq!(hamming().max_degree(), 4);
        let irregular = ExplicitMatrix::new(vec![0, 1, 4, 6], vec![0, 1, 2, 3, 4, 5], 6)
            .expect("rows of width 1, 3 and 2 are well formed");
        assert_eq!(irregular.rows(), 3);
        assert_eq!(irregular.max_degree(), 3);
    }

    fn reference_recovers(rows: &[Vec<usize>], erased: u8) -> bool {
        let mut unknown = erased;
        loop {
            let mut progressed = false;
            for row in rows {
                let mut count = 0usize;
                let mut only = 0usize;
                for &column in row {
                    if unknown >> column & 1 == 1 {
                        count += 1;
                        only = column;
                    }
                }
                if count == 1 {
                    unknown &= !(1u8 << only);
                    progressed = true;
                }
            }
            if unknown == 0 {
                return true;
            }
            if !progressed {
                return false;
            }
        }
    }

    fn production_recovers(matrix: &ExplicitMatrix, erased: u8) -> bool {
        let span = NonZeroUsize::new(8).expect("8 is non-zero");
        let mut peeler = Peeler::<Bits>::new(SYMBOL_LEN, PoolConfig::new(span, span))
            .expect("a 4-byte symbol is aligned for Bits");
        for var in 0..HAMMING_VARS {
            if erased >> var & 1 == 0 {
                peeler
                    .learn_copy(VarId::new(var), &symbol(var))
                    .expect("variable is in span");
            }
        }
        for (row, &columns) in HAMMING_ROWS.iter().enumerate() {
            let mut rhs = [0u8; SYMBOL_LEN];
            for &column in columns {
                for (to, from) in rhs.iter_mut().zip(symbol(column)) {
                    *to ^= from;
                }
            }
            peeler
                .push_check_with(CheckId::new(row as u64), matrix, &rhs)
                .expect("row is in range and its support is canonical");
        }
        let recovered = (0..HAMMING_VARS).all(|var| {
            peeler.variable_state(VarId::new(var)) == VariableState::Known(&symbol(var))
        });
        assert_eq!(
            peeler.has_stalled(),
            !recovered,
            "erasure pattern {erased:#09b} disagreed on stalling"
        );
        recovered
    }

    #[test]
    fn every_erasure_pattern_matches_a_naive_reference_peeler() {
        let matrix = hamming();
        let reference: Vec<Vec<usize>> = HAMMING_ROWS
            .iter()
            .map(|row| row.iter().map(|&column| column as usize).collect())
            .collect();

        let mut recovered = Vec::new();
        let mut stalled = Vec::new();
        for erased in 0..128u8 {
            let expected = reference_recovers(&reference, erased);
            assert_eq!(production_recovers(&matrix, erased), expected);
            if expected {
                recovered.push(erased);
            } else {
                stalled.push(erased);
            }
        }
        assert_eq!(recovered.len(), 54);
        assert_eq!(stalled.len(), 74);
        assert!(stalled.contains(&0b111_0000));
    }

    #[test]
    fn invalid_csr_matrices_are_rejected() {
        assert_eq!(
            ExplicitMatrix::new(Vec::new(), vec![0, 1], 7).unwrap_err(),
            GraphError::CsrOffsetsEmpty
        );
        assert_eq!(
            ExplicitMatrix::new(vec![0, 3, 1], vec![0, 1, 2], 7).unwrap_err(),
            GraphError::CsrOffsetsNotMonotone {
                row: 2,
                previous: 3,
                current: 1,
            }
        );
        assert_eq!(
            ExplicitMatrix::new(vec![0, 2, 5], vec![0, 1, 2], 7).unwrap_err(),
            GraphError::CsrRowRangePastEnd {
                row: 1,
                end: 5,
                len: 3,
            }
        );
        assert_eq!(
            ExplicitMatrix::new(vec![0, 2], vec![0, 7], 7).unwrap_err(),
            GraphError::CsrColumnOutOfRange {
                row: 0,
                column: 7,
                columns: 7,
            }
        );
        assert_eq!(
            ExplicitMatrix::new(vec![0, 2, 2], vec![0, 1], 7).unwrap_err(),
            GraphError::EmptySupport
        );
        assert_eq!(
            ExplicitMatrix::new(vec![0, 3], vec![1, 4, 4], 7).unwrap_err(),
            GraphError::DuplicateVariable { var: 4 }
        );
    }

    #[test]
    fn rejected_check_leaves_buffer_cleared_and_reusable() {
        let matrix = hamming();
        let mut out = NeighborBuf::<Unit>::with_capacity(4);
        matrix
            .neighbors(CheckId::new(1), &mut out)
            .expect("row is in range");
        assert_eq!(out.len(), 4);

        assert_eq!(
            matrix.neighbors(CheckId::new(3), &mut out).unwrap_err(),
            GraphError::CheckOutOfRange { check: 3, rows: 3 }
        );
        assert!(out.is_empty());

        matrix
            .neighbors(CheckId::new(0), &mut out)
            .expect("row is in range");
        assert_eq!(out.support(), support(HAMMING_ROWS[0]).as_slice());
    }
}
