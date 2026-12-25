//! Construction of [`TannerGraph`] and [`WeightedTannerGraph`] from CSR slices
//! and [`NeighborGen`] generators.

use super::{TannerGraph, WeightedTannerGraph};
use crate::error::GraphError;
use crate::generate::{ExplicitMatrix, NeighborBuf, NeighborGen};
use crate::id::{CheckId, EdgeId};
use crate::weight::{Coefficient, Unit, Weighted};
use alloc::vec;
use alloc::vec::Vec;
use fgf::Field;

/// Reusable per-row scratch for materializing static Tanner graphs from a
/// [`NeighborGen`].
///
/// Size once from [`NeighborGen::max_degree`] so row sorting and neighbor
/// generation do not allocate per check.
#[derive(Debug)]
pub struct BuildScratch<W: Coefficient = Unit> {
    neighbors: NeighborBuf<W>,
    row: Vec<(u32, W)>,
}

impl<W: Coefficient> Default for BuildScratch<W> {
    fn default() -> Self {
        Self::new(0)
    }
}

impl<W: Coefficient> BuildScratch<W> {
    /// Create scratch sized for rows of at most `max_degree` edges.
    #[must_use]
    pub fn new(max_degree: usize) -> Self {
        Self {
            neighbors: NeighborBuf::with_capacity(max_degree),
            row: Vec::with_capacity(max_degree),
        }
    }
}

/// Build the inverse variable CSR (`var_ptr`, `var_edge`, `max_var_degree`) from
/// a validated `check_var` array and per-variable degree counts stored in
/// `var_ptr[1..=variables]`.
fn finish_variable_csr(
    variables: usize,
    check_var: &[u32],
    mut var_ptr: Vec<u32>,
) -> Result<(Vec<u32>, Vec<EdgeId>, u32), GraphError> {
    let mut max_var_degree = 0u32;
    for variable in 0..variables {
        max_var_degree = max_var_degree.max(var_ptr[variable + 1]);
        var_ptr[variable + 1] = var_ptr[variable + 1].checked_add(var_ptr[variable]).ok_or(
            GraphError::GeometryOverflow {
                rows: variables as u64,
                cols: check_var.len() as u64,
            },
        )?;
    }

    let mut var_edge = vec![EdgeId::ZERO; check_var.len()];
    for (edge, &variable) in check_var.iter().enumerate() {
        let variable = variable as usize;
        let dst = var_ptr[variable] as usize;
        var_edge[dst] = EdgeId::new(edge as u32);
        var_ptr[variable] += 1;
    }
    for variable in (1..=variables).rev() {
        var_ptr[variable] = var_ptr[variable - 1];
    }
    var_ptr[0] = 0;

    Ok((var_ptr, var_edge, max_var_degree))
}

fn validate_csr_offsets(
    check_offsets: &[usize],
    entry_len: usize,
) -> Result<(u32, usize), GraphError> {
    if check_offsets.is_empty() {
        return Err(GraphError::CsrOffsetsEmpty);
    }
    for (index, pair) in check_offsets.windows(2).enumerate() {
        if pair[1] < pair[0] {
            return Err(GraphError::CsrOffsetsNotMonotone {
                row: index + 1,
                previous: pair[0],
                current: pair[1],
            });
        }
    }
    let checks_usize = check_offsets.len() - 1;
    let check_count = u32::try_from(checks_usize).map_err(|_| GraphError::GeometryOverflow {
        rows: checks_usize as u64,
        cols: entry_len as u64,
    })?;
    if let Some(&last) = check_offsets.last()
        && last > entry_len
    {
        // Report the first row whose end overruns `entry_len`.
        for row in 0..checks_usize {
            let end = check_offsets[row + 1];
            if end > entry_len {
                return Err(GraphError::CsrRowRangePastEnd {
                    row,
                    end,
                    len: entry_len,
                });
            }
        }
    }
    Ok((check_count, checks_usize))
}

/// Core single-pass materialization from any [`NeighborGen`], returning the
/// shared [`TannerGraph`] and parallel `Vec<W>` (zero-sized when `W = Unit`).
fn materialize_generator<G>(
    generator: &G,
    variables: u64,
    checks: u64,
    scratch: &mut BuildScratch<G::Weight>,
) -> Result<(TannerGraph, Vec<G::Weight>), GraphError>
where
    G: NeighborGen,
{
    let variable_count = u32::try_from(variables).map_err(|_| GraphError::GeometryOverflow {
        rows: checks,
        cols: variables,
    })?;
    let check_count = u32::try_from(checks).map_err(|_| GraphError::GeometryOverflow {
        rows: checks,
        cols: variables,
    })?;
    let variables_usize =
        usize::try_from(variable_count).map_err(|_| GraphError::GeometryOverflow {
            rows: checks,
            cols: variables,
        })?;
    let checks_usize = usize::try_from(check_count).map_err(|_| GraphError::GeometryOverflow {
        rows: checks,
        cols: variables,
    })?;
    let check_ptr_len = checks_usize
        .checked_add(1)
        .ok_or(GraphError::GeometryOverflow {
            rows: checks,
            cols: variables,
        })?;
    let var_ptr_len = variables_usize
        .checked_add(1)
        .ok_or(GraphError::GeometryOverflow {
            rows: checks,
            cols: variables,
        })?;

    let mut check_ptr = vec![0u32; check_ptr_len];
    let mut var_ptr = vec![0u32; var_ptr_len];
    let mut check_var = Vec::new();
    let mut weights = Vec::new();
    let mut max_check_degree = 0u32;

    for check in 0..check_count {
        generator.neighbors(CheckId::new(u64::from(check)), &mut scratch.neighbors)?;
        let edges = scratch.neighbors.edges()?;
        scratch.row.clear();
        for (variable, weight) in edges.iter() {
            let raw = variable.get();
            if raw >= variables {
                return Err(GraphError::CsrColumnOutOfRange {
                    row: check as usize,
                    column: raw,
                    columns: variables,
                });
            }
            scratch.row.push((raw as u32, weight));
        }
        scratch.row.sort_unstable_by_key(|&(var, _)| var);
        if let Some(pair) = scratch.row.windows(2).find(|p| p[0].0 == p[1].0) {
            return Err(GraphError::DuplicateVariable {
                var: u64::from(pair[0].0),
            });
        }

        let degree =
            u32::try_from(scratch.row.len()).map_err(|_| GraphError::GeometryOverflow {
                rows: checks,
                cols: scratch.row.len() as u64,
            })?;
        let new_edge_count = u64::try_from(check_var.len())
            .unwrap_or(u64::MAX)
            .checked_add(u64::from(degree))
            .ok_or(GraphError::GeometryOverflow {
                rows: checks,
                cols: u64::MAX,
            })?;
        if new_edge_count > u64::from(u32::MAX) || usize::try_from(new_edge_count).is_err() {
            return Err(GraphError::GeometryOverflow {
                rows: checks,
                cols: new_edge_count,
            });
        }
        max_check_degree = max_check_degree.max(degree);
        check_ptr[check as usize] = check_var.len() as u32;
        for &(var, weight) in &scratch.row {
            check_var.push(var);
            weights.push(weight);
            let slot = var as usize + 1;
            var_ptr[slot] = var_ptr[slot]
                .checked_add(1)
                .ok_or(GraphError::GeometryOverflow {
                    rows: checks,
                    cols: variables,
                })?;
        }
    }
    check_ptr[checks_usize] = check_var.len() as u32;

    let (var_ptr, var_edge, max_var_degree) =
        finish_variable_csr(variables_usize, &check_var, var_ptr)?;

    let graph = TannerGraph {
        check_ptr: check_ptr.into_boxed_slice(),
        check_var: check_var.into_boxed_slice(),
        var_ptr: var_ptr.into_boxed_slice(),
        var_edge: var_edge.into_boxed_slice(),
        edge_check: None,
        variables: variable_count,
        checks: check_count,
        max_check_degree,
        max_var_degree,
    };
    Ok((graph, weights))
}

impl TannerGraph {
    /// Construct a validated bidirectional [`TannerGraph`] from CSR check-row
    /// arrays.
    ///
    /// Check rows are sorted ascending so canonical check-row edge numbering
    /// holds; duplicate variables within a row and empty rows are rejected.
    ///
    /// # Errors
    ///
    /// Returns CSR, range, duplicate, empty-support, or overflow [`GraphError`]
    /// variants when the supplied arrays are malformed.
    pub fn from_csr(
        variables: u32,
        check_offsets: &[usize],
        check_vars: &[u32],
    ) -> Result<Self, GraphError> {
        let (check_count, checks_usize) = validate_csr_offsets(check_offsets, check_vars.len())?;
        let variables_usize =
            usize::try_from(variables).map_err(|_| GraphError::GeometryOverflow {
                rows: u64::from(check_count),
                cols: u64::from(variables),
            })?;
        let check_ptr_len = checks_usize
            .checked_add(1)
            .ok_or(GraphError::GeometryOverflow {
                rows: u64::from(check_count),
                cols: u64::from(variables),
            })?;
        let var_ptr_len = variables_usize
            .checked_add(1)
            .ok_or(GraphError::GeometryOverflow {
                rows: u64::from(check_count),
                cols: u64::from(variables),
            })?;

        let total_edges = check_offsets[checks_usize] - check_offsets[0];
        let total_edges_u32 =
            u32::try_from(total_edges).map_err(|_| GraphError::GeometryOverflow {
                rows: u64::from(check_count),
                cols: total_edges as u64,
            })?;

        let mut check_ptr = vec![0u32; check_ptr_len];
        let mut check_var = Vec::with_capacity(total_edges);
        let mut var_ptr = vec![0u32; var_ptr_len];
        let mut max_check_degree = 0u32;

        let mut start = check_offsets[0];
        for (row, &end) in check_offsets[1..].iter().enumerate() {
            let entries = &check_vars[start..end];
            start = end;
            let Some(&first) = entries.first() else {
                return Err(GraphError::EmptySupport);
            };
            if first >= variables {
                return Err(GraphError::CsrColumnOutOfRange {
                    row,
                    column: u64::from(first),
                    columns: u64::from(variables),
                });
            }
            var_ptr[first as usize + 1] += 1;
            let mut prev = first;
            let mut strictly_sorted = true;
            for &var in &entries[1..] {
                if var >= variables {
                    return Err(GraphError::CsrColumnOutOfRange {
                        row,
                        column: u64::from(var),
                        columns: u64::from(variables),
                    });
                }
                var_ptr[var as usize + 1] += 1;
                strictly_sorted &= var > prev;
                prev = var;
            }
            let row_start = check_var.len();
            check_ptr[row] = row_start as u32;
            max_check_degree = max_check_degree.max(entries.len() as u32);
            check_var.extend_from_slice(entries);
            if !strictly_sorted {
                let row_slice = &mut check_var[row_start..];
                row_slice.sort_unstable();
                if let Some(pair) = row_slice.windows(2).find(|p| p[0] == p[1]) {
                    return Err(GraphError::DuplicateVariable {
                        var: u64::from(pair[0]),
                    });
                }
            }
        }
        check_ptr[checks_usize] = total_edges_u32;
        debug_assert_eq!(check_var.len(), total_edges);

        let (var_ptr, var_edge, max_var_degree) =
            finish_variable_csr(variables_usize, &check_var, var_ptr)?;

        Ok(Self {
            check_ptr: check_ptr.into_boxed_slice(),
            check_var: check_var.into_boxed_slice(),
            var_ptr: var_ptr.into_boxed_slice(),
            var_edge: var_edge.into_boxed_slice(),
            edge_check: None,
            variables,
            checks: check_count,
            max_check_degree,
            max_var_degree,
        })
    }

    /// Materialize a [`TannerGraph`] from a deterministic unit-weight
    /// [`NeighborGen`] in a single pass.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::GeometryOverflow`] when counts exceed `u32`, or
    /// generator/edge validation errors.
    pub fn from_generator<G>(generator: &G, variables: u64, checks: u64) -> Result<Self, GraphError>
    where
        G: NeighborGen<Weight = Unit>,
    {
        let max_degree =
            usize::try_from(generator.max_degree()).map_err(|_| GraphError::GeometryOverflow {
                rows: checks,
                cols: variables,
            })?;
        let mut scratch = BuildScratch::new(max_degree);
        Self::from_generator_with_scratch(generator, variables, checks, &mut scratch)
    }

    /// Materialize a [`TannerGraph`] while reusing caller-owned row scratch.
    ///
    /// # Errors
    ///
    /// As [`Self::from_generator`].
    pub fn from_generator_with_scratch<G>(
        generator: &G,
        variables: u64,
        checks: u64,
        scratch: &mut BuildScratch<Unit>,
    ) -> Result<Self, GraphError>
    where
        G: NeighborGen<Weight = Unit>,
    {
        let (graph, _unit_weights) = materialize_generator(generator, variables, checks, scratch)?;
        Ok(graph)
    }

    /// Materialize a [`TannerGraph`] from an [`ExplicitMatrix`].
    ///
    /// # Errors
    ///
    /// As [`Self::from_generator`].
    pub fn from_explicit(matrix: &ExplicitMatrix) -> Result<Self, GraphError> {
        let checks = u64::try_from(matrix.rows()).map_err(|_| GraphError::GeometryOverflow {
            rows: u64::MAX,
            cols: matrix.columns(),
        })?;
        Self::from_generator(matrix, matrix.columns(), checks)
    }

    /// Transactionally replace this graph from a generator; unchanged on error.
    ///
    /// # Errors
    ///
    /// As [`Self::from_generator`].
    pub fn rebuild_from_generator<G>(
        &mut self,
        generator: &G,
        variables: u64,
        checks: u64,
        scratch: &mut BuildScratch<Unit>,
    ) -> Result<(), GraphError>
    where
        G: NeighborGen<Weight = Unit>,
    {
        let had_index = self.has_edge_check_index();
        let mut next = Self::from_generator_with_scratch(generator, variables, checks, scratch)?;
        if had_index {
            next.precompute_edge_checks();
        }
        *self = next;
        Ok(())
    }
}

impl<F: Field> WeightedTannerGraph<F> {
    /// Construct a validated [`WeightedTannerGraph`] from CSR check-row arrays
    /// and parallel non-zero weights.
    ///
    /// Each check row's `(variable, weight)` pairs are sorted together by
    /// ascending variable index so weights stay aligned with canonical
    /// check-row edge numbering.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::EdgeLengthMismatch`] if `check_vars.len() != check_weights.len()`,
    /// or any CSR validation error from [`TannerGraph::from_csr`].
    pub fn from_csr(
        variables: u32,
        check_offsets: &[usize],
        check_vars: &[u32],
        check_weights: &[Weighted<F>],
    ) -> Result<Self, GraphError> {
        if check_vars.len() != check_weights.len() {
            return Err(GraphError::EdgeLengthMismatch {
                support: check_vars.len(),
                weights: check_weights.len(),
            });
        }
        let (check_count, checks_usize) = validate_csr_offsets(check_offsets, check_vars.len())?;
        let variables_usize =
            usize::try_from(variables).map_err(|_| GraphError::GeometryOverflow {
                rows: u64::from(check_count),
                cols: u64::from(variables),
            })?;
        let check_ptr_len = checks_usize
            .checked_add(1)
            .ok_or(GraphError::GeometryOverflow {
                rows: u64::from(check_count),
                cols: u64::from(variables),
            })?;
        let var_ptr_len = variables_usize
            .checked_add(1)
            .ok_or(GraphError::GeometryOverflow {
                rows: u64::from(check_count),
                cols: u64::from(variables),
            })?;

        let total_edges = check_offsets[checks_usize] - check_offsets[0];
        let total_edges_u32 =
            u32::try_from(total_edges).map_err(|_| GraphError::GeometryOverflow {
                rows: u64::from(check_count),
                cols: total_edges as u64,
            })?;

        let mut check_ptr = vec![0u32; check_ptr_len];
        let mut check_var = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        let mut var_ptr = vec![0u32; var_ptr_len];
        let mut row_buf: Vec<(u32, Weighted<F>)> = Vec::new();
        let mut max_check_degree = 0u32;

        let mut start = check_offsets[0];
        for (row, &end) in check_offsets[1..].iter().enumerate() {
            let entries = &check_vars[start..end];
            let row_weights = &check_weights[start..end];
            start = end;
            let Some(&first) = entries.first() else {
                return Err(GraphError::EmptySupport);
            };
            if first >= variables {
                return Err(GraphError::CsrColumnOutOfRange {
                    row,
                    column: u64::from(first),
                    columns: u64::from(variables),
                });
            }
            var_ptr[first as usize + 1] += 1;
            let mut prev = first;
            let mut strictly_sorted = true;
            for &var in &entries[1..] {
                if var >= variables {
                    return Err(GraphError::CsrColumnOutOfRange {
                        row,
                        column: u64::from(var),
                        columns: u64::from(variables),
                    });
                }
                var_ptr[var as usize + 1] += 1;
                strictly_sorted &= var > prev;
                prev = var;
            }
            check_ptr[row] = check_var.len() as u32;
            max_check_degree = max_check_degree.max(entries.len() as u32);
            if strictly_sorted {
                check_var.extend_from_slice(entries);
                weights.extend_from_slice(row_weights);
            } else {
                row_buf.clear();
                row_buf.extend(entries.iter().copied().zip(row_weights.iter().copied()));
                row_buf.sort_unstable_by_key(|&(var, _)| var);
                if let Some(pair) = row_buf.windows(2).find(|p| p[0].0 == p[1].0) {
                    return Err(GraphError::DuplicateVariable {
                        var: u64::from(pair[0].0),
                    });
                }
                for &(var, weight) in &row_buf {
                    check_var.push(var);
                    weights.push(weight);
                }
            }
        }
        check_ptr[checks_usize] = total_edges_u32;

        let (var_ptr, var_edge, max_var_degree) =
            finish_variable_csr(variables_usize, &check_var, var_ptr)?;

        Ok(Self {
            topology: TannerGraph {
                check_ptr: check_ptr.into_boxed_slice(),
                check_var: check_var.into_boxed_slice(),
                var_ptr: var_ptr.into_boxed_slice(),
                var_edge: var_edge.into_boxed_slice(),
                edge_check: None,
                variables,
                checks: check_count,
                max_check_degree,
                max_var_degree,
            },
            weights: weights.into_boxed_slice(),
        })
    }

    /// Materialize a [`WeightedTannerGraph`] from a weighted [`NeighborGen`] in
    /// a single pass.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::GeometryOverflow`] or generator/edge validation errors.
    pub fn from_generator<G>(generator: &G, variables: u64, checks: u64) -> Result<Self, GraphError>
    where
        G: NeighborGen<Weight = Weighted<F>>,
    {
        let max_degree =
            usize::try_from(generator.max_degree()).map_err(|_| GraphError::GeometryOverflow {
                rows: checks,
                cols: variables,
            })?;
        let mut scratch = BuildScratch::new(max_degree);
        Self::from_generator_with_scratch(generator, variables, checks, &mut scratch)
    }

    /// Materialize a [`WeightedTannerGraph`] while reusing caller-owned row
    /// scratch.
    ///
    /// # Errors
    ///
    /// As [`Self::from_generator`].
    pub fn from_generator_with_scratch<G>(
        generator: &G,
        variables: u64,
        checks: u64,
        scratch: &mut BuildScratch<Weighted<F>>,
    ) -> Result<Self, GraphError>
    where
        G: NeighborGen<Weight = Weighted<F>>,
    {
        let (topology, weights) = materialize_generator(generator, variables, checks, scratch)?;
        Ok(Self {
            topology,
            weights: weights.into_boxed_slice(),
        })
    }

    /// Transactionally replace this weighted graph from a generator; unchanged
    /// on error.
    ///
    /// # Errors
    ///
    /// As [`Self::from_generator`].
    pub fn rebuild_from_generator<G>(
        &mut self,
        generator: &G,
        variables: u64,
        checks: u64,
        scratch: &mut BuildScratch<Weighted<F>>,
    ) -> Result<(), GraphError>
    where
        G: NeighborGen<Weight = Weighted<F>>,
    {
        let had_index = self.has_edge_check_index();
        let mut next = Self::from_generator_with_scratch(generator, variables, checks, scratch)?;
        if had_index {
            next.precompute_edge_checks();
        }
        *self = next;
        Ok(())
    }
}
