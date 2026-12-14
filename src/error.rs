//! Crate error type.
//!
//! Fallibility lives at construction and ingestion boundaries. Rejection never
//! mutates the structure that rejected it.

/// Graph construction, generation, or streaming peeling failed.
///
/// Every variant carries the offending value and, where applicable, the limit
/// it violated.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GraphError {
    /// The index has been retired and can never hold state again.
    ///
    /// Distinct from a vacant index, which was simply never populated.
    IndexRetired {
        /// The rejected index.
        index: u64,
        /// Retirement horizon; every index below it is gone.
        floor: u64,
    },
    /// Storing the index would stretch the live span past its configured limit.
    ///
    /// Dense index storage holds one slot per index across `[base, base + len)`,
    /// so a far-away index would otherwise request a gap-sized allocation. The
    /// limit rejects the input; it never evicts existing state to make room.
    LiveSpanExceeded {
        /// The rejected index.
        index: u64,
        /// Live span that storing it would require.
        required: u64,
        /// Configured maximum live span.
        limit: usize,
    },
    /// The index cannot be addressed on this platform's `usize`.
    ///
    /// Reachable only where `usize` is narrower than 64 bits.
    IndexNotRepresentable {
        /// The rejected index.
        index: u64,
    },
    /// A symbol length of zero has no valid interpretation.
    ZeroSymbolLen,
    /// A symbol does not have the peeler's configured byte length.
    SymbolLengthMismatch {
        /// Configured symbol length.
        expected: usize,
        /// Rejected symbol length.
        actual: usize,
    },
    /// A symbol ends with a partial packed field element.
    SymbolAlignment {
        /// Rejected symbol length.
        length: usize,
        /// Width of one packed field element.
        element_bytes: usize,
    },
    /// A variable retirement horizon moved backwards.
    HorizonRegressed {
        /// Rejected horizon.
        horizon: u64,
        /// Current retirement floor.
        floor: u64,
    },
    /// A check was explicitly retired and cannot be inserted or retired again.
    CheckRetired {
        /// Retired check identifier.
        check: u64,
    },
    /// A check row's support collapsed to empty with a non-zero reduced
    /// right-hand side (`0 = b != 0`).
    InconsistentCheck {
        /// Inconsistent check identifier.
        check: u64,
    },
    /// Fewer distinct offsets are available than were requested.
    SampleSpanTooSmall {
        /// Width of the domain sampled from.
        span: u32,
        /// Number of distinct offsets requested.
        requested: usize,
    },
    /// A degree distribution that can only ever produce zero edges.
    ZeroDegree,
    /// The distribution can ask for more distinct variables than the domain has.
    DegreeExceedsDomain {
        /// Largest degree the distribution can produce.
        degree: u32,
        /// Number of variables available to draw from.
        domain: u64,
    },
    /// A generator was given a domain with no variables in it.
    EmptyDomain,
    /// The domain is wider than this generator's offsets can address.
    DomainTooLarge {
        /// The rejected domain width.
        domain: u64,
        /// Largest addressable width.
        max: u64,
    },
    /// The window's last variable index would pass `u64::MAX`.
    DomainOverflow {
        /// First variable index of the window.
        base: u64,
        /// Number of variables in the window.
        span: u32,
    },
    /// An edge set's support and weight lists disagree in length.
    EdgeLengthMismatch {
        /// Number of variables supplied.
        support: usize,
        /// Number of weights supplied.
        weights: usize,
    },
    /// An edge set or CSR row with no support at all.
    EmptySupport,
    /// A variable occurs more than once in one edge set or CSR row.
    DuplicateVariable {
        /// The repeated variable index.
        var: u64,
    },
    /// An edge carries a zero coefficient.
    ZeroWeight {
        /// Variable index of the offending edge.
        var: u64,
    },
    /// A distribution was asked to cover zero symbols.
    ZeroSymbolCount,
    /// The robust-soliton `c` parameter was zero.
    ZeroSolitonC,
    /// The robust-soliton failure probability was outside `(0, 1)`.
    SolitonDeltaOutOfRange {
        /// The rejected Q32 failure probability.
        delta_q32: u32,
    },
    /// A cumulative distribution table had no entries.
    EmptyCumulative,
    /// A cumulative distribution table decreased.
    CumulativeNotMonotone {
        /// Index of the offending entry.
        index: usize,
        /// Preceding cumulative weight.
        previous: u64,
        /// Rejected cumulative weight.
        current: u64,
    },
    /// Accumulating a distribution's weights passed [`u64::MAX`].
    CumulativeOverflow {
        /// Index at which the accumulation overflowed.
        index: usize,
    },
    /// A CSR parity-check matrix had no row offsets at all.
    CsrOffsetsEmpty,
    /// CSR row offsets decreased.
    CsrOffsetsNotMonotone {
        /// Row whose offset decreased.
        row: usize,
        /// Preceding offset.
        previous: usize,
        /// Rejected offset.
        current: usize,
    },
    /// A CSR row range extends past the column array.
    CsrRowRangePastEnd {
        /// Row whose range is out of bounds.
        row: usize,
        /// End of the rejected range.
        end: usize,
        /// Number of column entries supplied.
        len: usize,
    },
    /// A CSR entry names a column outside the matrix.
    CsrColumnOutOfRange {
        /// Row holding the entry.
        row: usize,
        /// The rejected column.
        column: u64,
        /// Number of columns in the matrix.
        columns: u64,
    },
    /// A finite generator was asked for a check outside its matrix.
    CheckOutOfRange {
        /// The rejected check identifier.
        check: u64,
        /// Number of check rows the generator holds.
        rows: u64,
    },
    /// A static graph or residual system geometry exceeded `u32` or `usize`
    /// index capacity.
    GeometryOverflow {
        /// Row / check / node count.
        rows: u64,
        /// Column / edge count.
        cols: u64,
    },
    /// A stalled residual row references a variable absent from the supplied
    /// unknown column set.
    UnknownVariable {
        /// Variable absent from the unknown column set.
        var: u64,
    },
}

impl core::fmt::Display for GraphError {
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::IndexRetired { index, floor } => {
                write!(f, "index {index} was retired below horizon {floor}")
            }
            Self::LiveSpanExceeded {
                index,
                required,
                limit,
            } => write!(
                f,
                "index {index} needs a live span of {required}, over the limit of {limit}"
            ),
            Self::IndexNotRepresentable { index } => {
                write!(f, "index {index} does not fit this platform's usize")
            }
            Self::ZeroSymbolLen => write!(f, "symbol length must be non-zero"),
            Self::SymbolLengthMismatch { expected, actual } => {
                write!(f, "symbol has length {actual}, expected {expected}")
            }
            Self::SymbolAlignment {
                length,
                element_bytes,
            } => write!(
                f,
                "symbol length {length} is not divisible by element width {element_bytes}"
            ),
            Self::HorizonRegressed { horizon, floor } => write!(
                f,
                "retirement horizon {horizon} is below current floor {floor}"
            ),
            Self::CheckRetired { check } => {
                write!(f, "check {check} was explicitly retired")
            }
            Self::InconsistentCheck { check } => {
                write!(f, "check {check} reduced to 0 = nonzero")
            }
            Self::SampleSpanTooSmall { span, requested } => write!(
                f,
                "cannot draw {requested} distinct offsets from span {span}"
            ),
            Self::ZeroDegree => {
                write!(f, "degree distribution can only produce zero edges")
            }
            Self::DegreeExceedsDomain { degree, domain } => {
                write!(f, "degree {degree} exceeds domain of {domain} variables")
            }
            Self::EmptyDomain => write!(f, "domain contains no variables"),
            Self::DomainTooLarge { domain, max } => {
                write!(f, "domain {domain} exceeds the addressable maximum {max}")
            }
            Self::DomainOverflow { base, span } => {
                write!(f, "window base {base} plus span {span} passes u64::MAX")
            }
            Self::EdgeLengthMismatch { support, weights } => {
                write!(f, "edge set has {support} variables but {weights} weights")
            }
            Self::EmptySupport => write!(f, "edge set has no support"),
            Self::DuplicateVariable { var } => {
                write!(f, "variable {var} occurs more than once in one edge set")
            }
            Self::ZeroWeight { var } => {
                write!(f, "edge on variable {var} has a zero coefficient")
            }
            Self::ZeroSymbolCount => write!(f, "symbol count must be non-zero"),
            Self::ZeroSolitonC => write!(f, "robust-soliton c must be non-zero"),
            Self::SolitonDeltaOutOfRange { delta_q32 } => write!(
                f,
                "robust-soliton delta {delta_q32} is outside the Q32 open interval 1..=u32::MAX"
            ),
            Self::EmptyCumulative => write!(f, "cumulative distribution table is empty"),
            Self::CumulativeNotMonotone {
                index,
                previous,
                current,
            } => write!(
                f,
                "cumulative weight {current} at index {index} is below the preceding {previous}"
            ),
            Self::CumulativeOverflow { index } => {
                write!(f, "cumulative weights overflow u64 at index {index}")
            }
            Self::CsrOffsetsEmpty => write!(f, "CSR row offsets are empty"),
            Self::CsrOffsetsNotMonotone {
                row,
                previous,
                current,
            } => write!(
                f,
                "CSR offset {current} for row {row} is below the preceding {previous}"
            ),
            Self::CsrRowRangePastEnd { row, end, len } => write!(
                f,
                "CSR row {row} ends at {end}, past the {len} column entries supplied"
            ),
            Self::CsrColumnOutOfRange {
                row,
                column,
                columns,
            } => write!(
                f,
                "CSR row {row} names column {column} outside a matrix of {columns} columns"
            ),
            Self::CheckOutOfRange { check, rows } => {
                write!(f, "check {check} is outside a matrix of {rows} rows")
            }
            Self::GeometryOverflow { rows, cols } => {
                write!(f, "graph geometry {rows}x{cols} exceeds index capacity")
            }
            Self::UnknownVariable { var } => {
                write!(f, "residual row references variable {var} outside columns")
            }
        }
    }
}

#[cfg(feature = "std")]
impl ::std::error::Error for GraphError {}

#[cfg(test)]
mod tests {
    use super::GraphError;
    use alloc::format;

    #[test]
    fn every_graph_error_formats_non_empty_display() {
        let cases = [
            GraphError::IndexRetired { index: 1, floor: 2 },
            GraphError::LiveSpanExceeded {
                index: 10,
                required: 11,
                limit: 8,
            },
            GraphError::IndexNotRepresentable { index: u64::MAX },
            GraphError::ZeroSymbolLen,
            GraphError::SymbolLengthMismatch {
                expected: 8,
                actual: 4,
            },
            GraphError::SymbolAlignment {
                length: 6,
                element_bytes: 4,
            },
            GraphError::HorizonRegressed {
                horizon: 1,
                floor: 3,
            },
            GraphError::CheckRetired { check: 7 },
            GraphError::InconsistentCheck { check: 9 },
            GraphError::SampleSpanTooSmall {
                span: 2,
                requested: 5,
            },
            GraphError::ZeroDegree,
            GraphError::DegreeExceedsDomain {
                degree: 5,
                domain: 3,
            },
            GraphError::EmptyDomain,
            GraphError::DomainTooLarge { domain: 10, max: 8 },
            GraphError::DomainOverflow {
                base: u64::MAX,
                span: 2,
            },
            GraphError::EdgeLengthMismatch {
                support: 3,
                weights: 2,
            },
            GraphError::EmptySupport,
            GraphError::DuplicateVariable { var: 4 },
            GraphError::ZeroWeight { var: 5 },
            GraphError::ZeroSymbolCount,
            GraphError::ZeroSolitonC,
            GraphError::SolitonDeltaOutOfRange { delta_q32: 0 },
            GraphError::EmptyCumulative,
            GraphError::CumulativeNotMonotone {
                index: 1,
                previous: 5,
                current: 2,
            },
            GraphError::CumulativeOverflow { index: 2 },
            GraphError::CsrOffsetsEmpty,
            GraphError::CsrOffsetsNotMonotone {
                row: 1,
                previous: 4,
                current: 2,
            },
            GraphError::CsrRowRangePastEnd {
                row: 0,
                end: 5,
                len: 3,
            },
            GraphError::CsrColumnOutOfRange {
                row: 0,
                column: 7,
                columns: 4,
            },
            GraphError::CheckOutOfRange { check: 3, rows: 3 },
            GraphError::GeometryOverflow { rows: 1, cols: 2 },
            GraphError::UnknownVariable { var: 9 },
        ];
        for err in &cases {
            assert!(!format!("{err}").is_empty());
        }
    }
}
