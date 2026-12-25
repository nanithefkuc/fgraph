//! Resident two-CSR Tanner graphs and sparse check / syndrome evaluation.

use crate::id::EdgeId;
use crate::weight::Weighted;
use alloc::boxed::Box;
use alloc::vec;
use core::ops::Range;
use fgf::{Elem, Field, FieldBuffer, FieldElem};

const STACK_CHUNK: usize = 64;

/// A field-independent resident bidirectional Tanner graph.
///
/// Edges are numbered contiguously in canonical check-row order (`0..edge_count`)
/// with each check row's adjacent variables sorted ascending. The check CSR
/// maps each check to its variables; the variable CSR maps each variable to
/// its incident [`EdgeId`]s in ascending check order.
#[derive(Debug, Clone)]
pub struct TannerGraph {
    pub(super) check_ptr: Box<[u32]>,
    pub(super) check_var: Box<[u32]>,
    pub(super) var_ptr: Box<[u32]>,
    pub(super) var_edge: Box<[EdgeId]>,
    pub(super) edge_check: Option<Box<[u32]>>,
    pub(super) variables: u32,
    pub(super) checks: u32,
    pub(super) max_check_degree: u32,
    pub(super) max_var_degree: u32,
}

impl PartialEq for TannerGraph {
    fn eq(&self, other: &Self) -> bool {
        // Equality compares graph topology only; `edge_check` is a derived lookup cache.
        self.variables == other.variables
            && self.checks == other.checks
            && self.max_check_degree == other.max_check_degree
            && self.max_var_degree == other.max_var_degree
            && self.check_ptr == other.check_ptr
            && self.check_var == other.check_var
            && self.var_ptr == other.var_ptr
            && self.var_edge == other.var_edge
    }
}

impl Eq for TannerGraph {}

impl TannerGraph {
    /// Number of variable nodes.
    #[inline]
    #[must_use]
    pub const fn variable_count(&self) -> u32 {
        self.variables
    }

    /// Number of check nodes.
    #[inline]
    #[must_use]
    pub const fn check_count(&self) -> u32 {
        self.checks
    }

    /// Number of graph edges.
    #[inline]
    #[must_use]
    pub fn edge_count(&self) -> u32 {
        self.check_ptr.last().copied().unwrap_or(0)
    }

    /// Largest check-node degree.
    #[inline]
    #[must_use]
    pub const fn max_check_degree(&self) -> u32 {
        self.max_check_degree
    }

    /// Largest variable-node degree.
    #[inline]
    #[must_use]
    pub const fn max_variable_degree(&self) -> u32 {
        self.max_var_degree
    }

    /// Variables adjacent to `check`, in ascending order.
    #[must_use]
    pub fn check_neighbors(&self, check: u32) -> Option<&[u32]> {
        let range = self.check_edge_range(check)?;
        Some(&self.check_var[range])
    }

    /// Contiguous edge-index range owned by `check` in canonical check-row order.
    #[must_use]
    pub fn check_edge_range(&self, check: u32) -> Option<Range<usize>> {
        let check = usize::try_from(check).ok()?;
        let end = usize::try_from(*self.check_ptr.get(check.checked_add(1)?)?).ok()?;
        let start = usize::try_from(self.check_ptr[check]).ok()?;
        Some(start..end)
    }

    /// Edges incident to `variable`, in ascending check order.
    #[must_use]
    pub fn variable_edges(&self, variable: u32) -> Option<&[EdgeId]> {
        let range = self.variable_edge_range(variable)?;
        Some(&self.var_edge[range])
    }

    /// Contiguous range in the variable CSR for `variable`.
    #[must_use]
    pub fn variable_edge_range(&self, variable: u32) -> Option<Range<usize>> {
        let variable = usize::try_from(variable).ok()?;
        let end = usize::try_from(*self.var_ptr.get(variable.checked_add(1)?)?).ok()?;
        let start = usize::try_from(self.var_ptr[variable]).ok()?;
        Some(start..end)
    }

    /// Variable endpoint of `edge`.
    #[inline]
    #[must_use]
    pub fn edge_variable(&self, edge: EdgeId) -> Option<u32> {
        self.check_var
            .get(usize::try_from(edge.get()).ok()?)
            .copied()
    }

    /// Check endpoint of `edge`.
    ///
    /// Runs in `O(1)` when the edge-to-check index has been precomputed via
    /// [`Self::with_edge_check_index`] or [`Self::precompute_edge_checks`], and
    /// falls back to binary search over check row offsets otherwise.
    #[inline]
    #[must_use]
    pub fn edge_check(&self, edge: EdgeId) -> Option<u32> {
        let raw = edge.get();
        if let Some(index) = self.edge_check.as_deref() {
            return index.get(raw as usize).copied();
        }
        if raw >= self.edge_count() {
            return None;
        }
        let boundary = self.check_ptr.partition_point(|&start| start <= raw);
        u32::try_from(boundary - 1).ok()
    }

    /// Consume this graph and return it with an `O(1)` edge-to-check lookup
    /// index precomputed.
    #[must_use]
    pub fn with_edge_check_index(mut self) -> Self {
        self.precompute_edge_checks();
        self
    }

    /// Precompute the optional `O(1)` edge-to-check lookup index in place.
    ///
    /// No-op if the index is already present. Empty graphs store an empty
    /// index so [`Self::has_edge_check_index`] reports `true` unambiguously.
    pub fn precompute_edge_checks(&mut self) {
        if self.edge_check.is_some() {
            return;
        }
        let mut index = vec![0u32; self.edge_count() as usize];
        self.edge_checks_into(&mut index);
        self.edge_check = Some(index.into_boxed_slice());
    }

    /// Returns whether the `O(1)` edge-to-check lookup index is precomputed.
    #[inline]
    #[must_use]
    pub const fn has_edge_check_index(&self) -> bool {
        self.edge_check.is_some()
    }

    /// Fill `out` with the check endpoint of every edge in canonical edge order
    /// (`0..edge_count`) in a single `O(E)` linear scan.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != self.edge_count()`.
    #[track_caller]
    pub fn edge_checks_into(&self, out: &mut [u32]) {
        let edge_count = self.edge_count() as usize;
        assert_eq!(
            out.len(),
            edge_count,
            "TannerGraph::edge_checks_into: expected {edge_count} edge slots, got {}",
            out.len()
        );
        let mut start = self.check_ptr[0] as usize;
        for (check, &end_u32) in self.check_ptr[1..].iter().enumerate() {
            let end = end_u32 as usize;
            out[start..end].fill(check as u32);
            start = end;
        }
    }

    /// Fill `out` with the check endpoint of every entry in the variable CSR,
    /// parallel to the concatenated `variable_edges` slices.
    ///
    /// Runs in a single `O(E)` linear scan when the edge-to-check index is
    /// precomputed; otherwise resolves each variable's ascending incident edges
    /// via a zero-allocation monotone search over check row offsets.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != self.edge_count()`.
    #[track_caller]
    pub fn variable_checks_into(&self, out: &mut [u32]) {
        let edge_count = self.edge_count() as usize;
        assert_eq!(
            out.len(),
            edge_count,
            "TannerGraph::variable_checks_into: expected {edge_count} edge slots, got {}",
            out.len()
        );
        if let Some(index) = self.edge_check.as_deref() {
            for (slot, &edge) in out.iter_mut().zip(self.var_edge.iter()) {
                *slot = index[edge.get() as usize];
            }
        } else {
            let mut var_start = self.var_ptr[0] as usize;
            for &var_end_u32 in &self.var_ptr[1..] {
                let var_end = var_end_u32 as usize;
                let mut check = 0usize;
                for (slot, &edge) in out[var_start..var_end]
                    .iter_mut()
                    .zip(&self.var_edge[var_start..var_end])
                {
                    let raw = edge.get();
                    // Incident edges per variable are strictly ascending, so `check` never moves backward.
                    let step = self.check_ptr[check..].partition_point(|&start| start <= raw);
                    check += step - 1;
                    *slot = check as u32;
                }
                var_start = var_end;
            }
        }
    }

    /// Evaluate binary hard-decision syndrome: `out[c] = XOR_{v in N(c)} (bits[v] & 1)`.
    ///
    /// # Panics
    ///
    /// Panics if `bits.len() != self.variable_count()` or
    /// `out.len() != self.check_count()`.
    #[track_caller]
    pub fn syndrome_hard(&self, bits: &[u8], out: &mut [u8]) {
        assert_eq!(
            bits.len(),
            self.variables as usize,
            "TannerGraph::syndrome_hard: expected {} variable bits, got {}",
            self.variables,
            bits.len()
        );
        assert_eq!(
            out.len(),
            self.checks as usize,
            "TannerGraph::syndrome_hard: expected {} check outputs, got {}",
            self.checks,
            out.len()
        );
        let mut start = self.check_ptr[0] as usize;
        for (&end_u32, slot) in self.check_ptr[1..].iter().zip(out.iter_mut()) {
            let end = end_u32 as usize;
            *slot = row_parity_hard(&self.check_var[start..end], bits);
            start = end;
        }
    }

    /// Returns whether every binary check parity is zero on `bits`.
    ///
    /// # Panics
    ///
    /// Panics if `bits.len() != self.variable_count()`.
    #[must_use]
    #[track_caller]
    pub fn is_codeword_hard(&self, bits: &[u8]) -> bool {
        assert_eq!(
            bits.len(),
            self.variables as usize,
            "TannerGraph::is_codeword_hard: expected {} variable bits, got {}",
            self.variables,
            bits.len()
        );
        let mut start = self.check_ptr[0] as usize;
        for &end_u32 in &self.check_ptr[1..] {
            let end = end_u32 as usize;
            if row_parity_hard(&self.check_var[start..end], bits) != 0 {
                return false;
            }
            start = end;
        }
        true
    }

    /// Evaluate one unit-weight scalar check sum `sum_{v in N(check)} values[v]`
    /// over any [`fgf::Field`].
    ///
    /// # Panics
    ///
    /// Panics if `check >= self.check_count()` or
    /// `values.len() != self.variable_count()`.
    #[must_use]
    #[track_caller]
    pub fn eval_check_scalar<F: Field>(&self, check: u32, values: &[Elem<F>]) -> Elem<F> {
        assert!(
            check < self.checks,
            "TannerGraph::eval_check_scalar: check {check} out of bounds for {} checks",
            self.checks
        );
        assert_eq!(
            values.len(),
            self.variables as usize,
            "TannerGraph::eval_check_scalar: expected {} variable values, got {}",
            self.variables,
            values.len()
        );
        let range = self.check_edge_range(check).expect("checked bounds");
        let mut acc = Elem::<F>::ZERO;
        for &var in &self.check_var[range] {
            acc = acc.add(values[var as usize]);
        }
        acc
    }

    /// Evaluate all unit-weight scalar check sums over any [`fgf::Field`].
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != self.variable_count()` or
    /// `out.len() != self.check_count()`.
    #[track_caller]
    pub fn syndrome_scalar<F: Field>(&self, values: &[Elem<F>], out: &mut [Elem<F>]) {
        assert_eq!(
            values.len(),
            self.variables as usize,
            "TannerGraph::syndrome_scalar: expected {} variable values, got {}",
            self.variables,
            values.len()
        );
        assert_eq!(
            out.len(),
            self.checks as usize,
            "TannerGraph::syndrome_scalar: expected {} check outputs, got {}",
            self.checks,
            out.len()
        );
        for (check, slot) in out.iter_mut().enumerate() {
            let start = self.check_ptr[check] as usize;
            let end = self.check_ptr[check + 1] as usize;
            let mut acc = Elem::<F>::ZERO;
            for &var in &self.check_var[start..end] {
                acc = acc.add(values[var as usize]);
            }
            *slot = acc;
        }
    }

    /// Returns whether every unit-weight scalar check sum is zero.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != self.variable_count()`.
    #[must_use]
    #[track_caller]
    pub fn is_codeword_scalar<F: Field>(&self, values: &[Elem<F>]) -> bool {
        assert_eq!(
            values.len(),
            self.variables as usize,
            "TannerGraph::is_codeword_scalar: expected {} variable values, got {}",
            self.variables,
            values.len()
        );
        for check in 0..self.checks as usize {
            let start = self.check_ptr[check] as usize;
            let end = self.check_ptr[check + 1] as usize;
            let mut acc = Elem::<F>::ZERO;
            for &var in &self.check_var[start..end] {
                acc = acc.add(values[var as usize]);
            }
            if !acc.is_zero() {
                return false;
            }
        }
        true
    }

    /// Evaluate one bit-packed GF(2) check symbol over a contiguous variable
    /// slab (`variable_count * symbol_len` bytes), writing the XOR sum into `dst`.
    ///
    /// # Panics
    ///
    /// Panics if `check >= self.check_count()`, `symbol_len == 0`,
    /// `dst.len() != symbol_len`, or `symbols.len() != self.variable_count() * symbol_len`.
    #[track_caller]
    pub fn eval_check_bits(&self, check: u32, symbols: &[u8], symbol_len: usize, dst: &mut [u8]) {
        assert!(
            check < self.checks,
            "TannerGraph::eval_check_bits: check {check} out of bounds for {} checks",
            self.checks
        );
        check_slab_geometry(
            "TannerGraph::eval_check_bits",
            self.variables,
            symbols.len(),
            symbol_len,
            dst.len(),
        );
        let range = self.check_edge_range(check).expect("checked bounds");
        eval_bits_row(&self.check_var[range], symbols, symbol_len, dst);
    }

    /// Evaluate every bit-packed GF(2) check symbol over a contiguous variable
    /// slab into `out` (`check_count * symbol_len` bytes).
    ///
    /// # Panics
    ///
    /// Panics on zero `symbol_len` or slab length mismatch.
    #[track_caller]
    pub fn eval_all_bits(&self, symbols: &[u8], symbol_len: usize, out: &mut [u8]) {
        assert_ne!(
            symbol_len, 0,
            "TannerGraph::eval_all_bits: symbol_len must be non-zero"
        );
        let expected_in = (self.variables as usize)
            .checked_mul(symbol_len)
            .expect("TannerGraph::eval_all_bits: input slab size overflows usize");
        let expected_out = (self.checks as usize)
            .checked_mul(symbol_len)
            .expect("TannerGraph::eval_all_bits: output slab size overflows usize");
        assert_eq!(
            symbols.len(),
            expected_in,
            "TannerGraph::eval_all_bits: expected {expected_in} input bytes, got {}",
            symbols.len()
        );
        assert_eq!(
            out.len(),
            expected_out,
            "TannerGraph::eval_all_bits: expected {expected_out} output bytes, got {}",
            out.len()
        );
        for (check, dst) in out.chunks_exact_mut(symbol_len).enumerate() {
            let start = self.check_ptr[check] as usize;
            let end = self.check_ptr[check + 1] as usize;
            eval_bits_row(&self.check_var[start..end], symbols, symbol_len, dst);
        }
    }

    /// Evaluate one unit-weight packed-lane check symbol over `F: fgf::FieldBuffer`,
    /// writing `sum_{v in N(check)} symbols[v]` into `dst`.
    ///
    /// # Panics
    ///
    /// Panics if `check >= self.check_count()`, `symbol_len == 0`, `symbol_len`
    /// is not a multiple of `F::BYTES`, or buffer lengths disagree.
    #[track_caller]
    pub fn eval_check_lanes<F: FieldBuffer>(
        &self,
        check: u32,
        symbols: &[u8],
        symbol_len: usize,
        dst: &mut [u8],
    ) {
        assert!(
            check < self.checks,
            "TannerGraph::eval_check_lanes: check {check} out of bounds for {} checks",
            self.checks
        );
        assert!(
            symbol_len.is_multiple_of(F::BYTES),
            "TannerGraph::eval_check_lanes: symbol_len {symbol_len} is not a multiple of {}",
            F::BYTES
        );
        check_slab_geometry(
            "TannerGraph::eval_check_lanes",
            self.variables,
            symbols.len(),
            symbol_len,
            dst.len(),
        );
        let range = self.check_edge_range(check).expect("checked bounds");
        eval_unit_lanes_row::<F>(&self.check_var[range], symbols, symbol_len, dst);
    }

    /// Evaluate every unit-weight packed-lane check symbol over `F: fgf::FieldBuffer`.
    ///
    /// # Panics
    ///
    /// Panics on zero/unaligned `symbol_len` or slab length mismatch.
    #[track_caller]
    pub fn eval_all_lanes<F: FieldBuffer>(
        &self,
        symbols: &[u8],
        symbol_len: usize,
        out: &mut [u8],
    ) {
        assert_ne!(
            symbol_len, 0,
            "TannerGraph::eval_all_lanes: symbol_len must be non-zero"
        );
        assert!(
            symbol_len.is_multiple_of(F::BYTES),
            "TannerGraph::eval_all_lanes: symbol_len {symbol_len} is not a multiple of {}",
            F::BYTES
        );
        let expected_in = (self.variables as usize)
            .checked_mul(symbol_len)
            .expect("TannerGraph::eval_all_lanes: input slab size overflows usize");
        let expected_out = (self.checks as usize)
            .checked_mul(symbol_len)
            .expect("TannerGraph::eval_all_lanes: output slab size overflows usize");
        assert_eq!(
            symbols.len(),
            expected_in,
            "TannerGraph::eval_all_lanes: expected {expected_in} input bytes, got {}",
            symbols.len()
        );
        assert_eq!(
            out.len(),
            expected_out,
            "TannerGraph::eval_all_lanes: expected {expected_out} output bytes, got {}",
            out.len()
        );
        for (check, dst) in out.chunks_exact_mut(symbol_len).enumerate() {
            let start = self.check_ptr[check] as usize;
            let end = self.check_ptr[check + 1] as usize;
            eval_unit_lanes_row::<F>(&self.check_var[start..end], symbols, symbol_len, dst);
        }
    }
}

/// A resident bidirectional Tanner graph decorated with one non-zero edge
/// coefficient in `F` per edge.
///
/// Requires only `F: fgf::Field`; packed byte-buffer operations are gated on
/// `F: fgf::FieldBuffer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightedTannerGraph<F: Field> {
    pub(super) topology: TannerGraph,
    pub(super) weights: Box<[Weighted<F>]>,
}

impl<F: Field> WeightedTannerGraph<F> {
    /// Borrow the underlying field-independent topology (weight-stripping projection).
    #[inline]
    #[must_use]
    pub const fn topology(&self) -> &TannerGraph {
        &self.topology
    }

    /// Consume this weighted graph and return its underlying topology.
    #[inline]
    #[must_use]
    pub fn into_topology(self) -> TannerGraph {
        self.topology
    }

    /// Number of variable nodes.
    #[inline]
    #[must_use]
    pub const fn variable_count(&self) -> u32 {
        self.topology.variable_count()
    }

    /// Number of check nodes.
    #[inline]
    #[must_use]
    pub const fn check_count(&self) -> u32 {
        self.topology.check_count()
    }

    /// Number of graph edges.
    #[inline]
    #[must_use]
    pub fn edge_count(&self) -> u32 {
        self.topology.edge_count()
    }

    /// Largest check-node degree.
    #[inline]
    #[must_use]
    pub const fn max_check_degree(&self) -> u32 {
        self.topology.max_check_degree()
    }

    /// Largest variable-node degree.
    #[inline]
    #[must_use]
    pub const fn max_variable_degree(&self) -> u32 {
        self.topology.max_variable_degree()
    }

    /// Consume this weighted graph and return it with an `O(1)` edge-to-check
    /// lookup index precomputed on its topology.
    #[must_use]
    pub fn with_edge_check_index(mut self) -> Self {
        self.topology.precompute_edge_checks();
        self
    }

    /// Precompute the optional `O(1)` edge-to-check lookup index on the
    /// underlying topology in place.
    pub fn precompute_edge_checks(&mut self) {
        self.topology.precompute_edge_checks();
    }

    /// Returns whether the underlying topology has a precomputed `O(1)`
    /// edge-to-check lookup index.
    #[inline]
    #[must_use]
    pub const fn has_edge_check_index(&self) -> bool {
        self.topology.has_edge_check_index()
    }

    /// Fill `out` with the check endpoint of every edge in canonical edge order
    /// (`0..edge_count`).
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != self.edge_count()`.
    #[track_caller]
    pub fn edge_checks_into(&self, out: &mut [u32]) {
        self.topology.edge_checks_into(out);
    }

    /// Fill `out` with the check endpoint of every entry in the variable CSR,
    /// parallel to the concatenated `variable_edges` slices of
    /// [`Self::topology`].
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != self.edge_count()`.
    #[track_caller]
    pub fn variable_checks_into(&self, out: &mut [u32]) {
        self.topology.variable_checks_into(out);
    }

    /// Non-zero weight attached to `edge`.
    #[inline]
    #[must_use]
    pub fn edge_weight(&self, edge: EdgeId) -> Option<Weighted<F>> {
        self.weights.get(usize::try_from(edge.get()).ok()?).copied()
    }

    /// Field element attached to `edge`.
    #[inline]
    #[must_use]
    pub fn edge_coefficient(&self, edge: EdgeId) -> Option<Elem<F>> {
        self.edge_weight(edge).map(Weighted::get)
    }

    /// Weights of `check`'s edges in canonical check-row order.
    #[must_use]
    pub fn check_weights(&self, check: u32) -> Option<&[Weighted<F>]> {
        let range = self.topology.check_edge_range(check)?;
        Some(&self.weights[range])
    }

    /// Every edge weight in canonical check-row order (`0..edge_count`).
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[Weighted<F>] {
        &self.weights
    }

    /// Evaluate one weighted scalar check sum `sum_{e in C(check)} w_e * values[v_e]`.
    ///
    /// # Panics
    ///
    /// Panics if `check >= self.check_count()` or
    /// `values.len() != self.variable_count()`.
    #[must_use]
    #[track_caller]
    pub fn eval_check_scalar(&self, check: u32, values: &[Elem<F>]) -> Elem<F> {
        assert!(
            check < self.topology.checks,
            "WeightedTannerGraph::eval_check_scalar: check {check} out of bounds for {} checks",
            self.topology.checks
        );
        assert_eq!(
            values.len(),
            self.topology.variables as usize,
            "WeightedTannerGraph::eval_check_scalar: expected {} variable values, got {}",
            self.topology.variables,
            values.len()
        );
        let range = self
            .topology
            .check_edge_range(check)
            .expect("checked bounds");
        let mut acc = Elem::<F>::ZERO;
        for (&var, &weight) in self.topology.check_var[range.clone()]
            .iter()
            .zip(&self.weights[range])
        {
            acc = acc.add(weight.get().mul(values[var as usize]));
        }
        acc
    }

    /// Evaluate all weighted scalar check sums into `out`.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != self.variable_count()` or
    /// `out.len() != self.check_count()`.
    #[track_caller]
    pub fn syndrome_scalar(&self, values: &[Elem<F>], out: &mut [Elem<F>]) {
        assert_eq!(
            values.len(),
            self.topology.variables as usize,
            "WeightedTannerGraph::syndrome_scalar: expected {} variable values, got {}",
            self.topology.variables,
            values.len()
        );
        assert_eq!(
            out.len(),
            self.topology.checks as usize,
            "WeightedTannerGraph::syndrome_scalar: expected {} check outputs, got {}",
            self.topology.checks,
            out.len()
        );
        for (check, slot) in out.iter_mut().enumerate() {
            let start = self.topology.check_ptr[check] as usize;
            let end = self.topology.check_ptr[check + 1] as usize;
            let mut acc = Elem::<F>::ZERO;
            for (&var, &weight) in self.topology.check_var[start..end]
                .iter()
                .zip(&self.weights[start..end])
            {
                acc = acc.add(weight.get().mul(values[var as usize]));
            }
            *slot = acc;
        }
    }

    /// Returns whether every weighted scalar check sum is zero.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != self.variable_count()`.
    #[must_use]
    #[track_caller]
    pub fn is_codeword_scalar(&self, values: &[Elem<F>]) -> bool {
        assert_eq!(
            values.len(),
            self.topology.variables as usize,
            "WeightedTannerGraph::is_codeword_scalar: expected {} variable values, got {}",
            self.topology.variables,
            values.len()
        );
        for check in 0..self.topology.checks as usize {
            let start = self.topology.check_ptr[check] as usize;
            let end = self.topology.check_ptr[check + 1] as usize;
            let mut acc = Elem::<F>::ZERO;
            for (&var, &weight) in self.topology.check_var[start..end]
                .iter()
                .zip(&self.weights[start..end])
            {
                acc = acc.add(weight.get().mul(values[var as usize]));
            }
            if !acc.is_zero() {
                return false;
            }
        }
        true
    }
}

impl<F: FieldBuffer> WeightedTannerGraph<F> {
    /// Evaluate one weighted packed-lane check symbol over `F: fgf::FieldBuffer`,
    /// writing `sum_{e in C(check)} w_e * symbols[v_e]` into `dst`.
    ///
    /// # Panics
    ///
    /// Panics if `check >= self.check_count()`, `symbol_len == 0`, `symbol_len`
    /// is not a multiple of `F::BYTES`, or buffer lengths disagree.
    #[track_caller]
    pub fn eval_check_lanes(&self, check: u32, symbols: &[u8], symbol_len: usize, dst: &mut [u8]) {
        assert!(
            check < self.topology.checks,
            "WeightedTannerGraph::eval_check_lanes: check {check} out of bounds for {} checks",
            self.topology.checks
        );
        assert!(
            symbol_len.is_multiple_of(F::BYTES),
            "WeightedTannerGraph::eval_check_lanes: symbol_len {symbol_len} is not a multiple of {}",
            F::BYTES
        );
        check_slab_geometry(
            "WeightedTannerGraph::eval_check_lanes",
            self.topology.variables,
            symbols.len(),
            symbol_len,
            dst.len(),
        );
        let range = self
            .topology
            .check_edge_range(check)
            .expect("checked bounds");
        eval_weighted_lanes_row::<F>(
            &self.topology.check_var[range.clone()],
            &self.weights[range],
            symbols,
            symbol_len,
            dst,
        );
    }

    /// Evaluate every weighted packed-lane check symbol into `out`
    /// (`check_count * symbol_len` bytes).
    ///
    /// # Panics
    ///
    /// Panics on zero/unaligned `symbol_len` or slab length mismatch.
    #[track_caller]
    pub fn eval_all_lanes(&self, symbols: &[u8], symbol_len: usize, out: &mut [u8]) {
        assert_ne!(
            symbol_len, 0,
            "WeightedTannerGraph::eval_all_lanes: symbol_len must be non-zero"
        );
        assert!(
            symbol_len.is_multiple_of(F::BYTES),
            "WeightedTannerGraph::eval_all_lanes: symbol_len {symbol_len} is not a multiple of {}",
            F::BYTES
        );
        let expected_in = (self.topology.variables as usize)
            .checked_mul(symbol_len)
            .expect("WeightedTannerGraph::eval_all_lanes: input slab size overflows usize");
        let expected_out = (self.topology.checks as usize)
            .checked_mul(symbol_len)
            .expect("WeightedTannerGraph::eval_all_lanes: output slab size overflows usize");
        assert_eq!(
            symbols.len(),
            expected_in,
            "WeightedTannerGraph::eval_all_lanes: expected {expected_in} input bytes, got {}",
            symbols.len()
        );
        assert_eq!(
            out.len(),
            expected_out,
            "WeightedTannerGraph::eval_all_lanes: expected {expected_out} output bytes, got {}",
            out.len()
        );
        for (check, dst) in out.chunks_exact_mut(symbol_len).enumerate() {
            let start = self.topology.check_ptr[check] as usize;
            let end = self.topology.check_ptr[check + 1] as usize;
            eval_weighted_lanes_row::<F>(
                &self.topology.check_var[start..end],
                &self.weights[start..end],
                symbols,
                symbol_len,
                dst,
            );
        }
    }
}

#[track_caller]
fn check_slab_geometry(
    op: &str,
    variables: u32,
    symbols_len: usize,
    symbol_len: usize,
    dst_len: usize,
) {
    assert_ne!(symbol_len, 0, "{op}: symbol_len must be non-zero");
    assert_eq!(
        dst_len, symbol_len,
        "{op}: dst has {dst_len} bytes, expected {symbol_len}"
    );
    let expected = (variables as usize)
        .checked_mul(symbol_len)
        .expect("input slab size overflows usize");
    assert_eq!(
        symbols_len, expected,
        "{op}: expected {expected} input bytes, got {symbols_len}"
    );
}

#[inline(always)]
pub(super) fn row_parity_hard(row: &[u32], bits: &[u8]) -> u8 {
    let mut parity = 0u8;
    for &var in row {
        parity ^= bits[var as usize];
    }
    parity & 1
}

pub(super) fn eval_bits_row(vars: &[u32], symbols: &[u8], symbol_len: usize, dst: &mut [u8]) {
    let Some((&first, rest)) = vars.split_first() else {
        dst.fill(0);
        return;
    };
    let first_start = first as usize * symbol_len;
    dst.copy_from_slice(&symbols[first_start..first_start + symbol_len]);
    if rest.is_empty() {
        return;
    }
    if symbols.len() <= u32::MAX as usize {
        let mut offsets = [0u32; STACK_CHUNK];
        for chunk in rest.chunks(STACK_CHUNK) {
            for (slot, &var) in offsets.iter_mut().zip(chunk) {
                *slot = (var as usize * symbol_len) as u32;
            }
            fgf::ops::bits::xor_gather_offsets(dst, &offsets[..chunk.len()], symbols);
        }
    } else {
        let mut slices = [&symbols[..0]; STACK_CHUNK];
        for chunk in rest.chunks(STACK_CHUNK) {
            for (slot, &var) in slices.iter_mut().zip(chunk) {
                let start = var as usize * symbol_len;
                *slot = &symbols[start..start + symbol_len];
            }
            fgf::ops::bits::xor_gather_slices(dst, &slices[..chunk.len()]);
        }
    }
}

pub(super) fn eval_unit_lanes_row<F: FieldBuffer>(
    vars: &[u32],
    symbols: &[u8],
    symbol_len: usize,
    dst: &mut [u8],
) {
    let Some((&first, rest)) = vars.split_first() else {
        dst.fill(0);
        return;
    };
    let first_start = first as usize * symbol_len;
    dst.copy_from_slice(&symbols[first_start..first_start + symbol_len]);
    if rest.is_empty() {
        return;
    }
    if symbols.len() <= u32::MAX as usize {
        let mut offsets = [0u32; STACK_CHUNK];
        for chunk in rest.chunks(STACK_CHUNK) {
            for (slot, &var) in offsets.iter_mut().zip(chunk) {
                *slot = (var as usize * symbol_len) as u32;
            }
            fgf::ops::add_gather_offsets::<F>(dst, &offsets[..chunk.len()], symbols);
        }
    } else {
        let mut slices = [&symbols[..0]; STACK_CHUNK];
        for chunk in rest.chunks(STACK_CHUNK) {
            for (slot, &var) in slices.iter_mut().zip(chunk) {
                let start = var as usize * symbol_len;
                *slot = &symbols[start..start + symbol_len];
            }
            fgf::ops::add_gather::<F>(dst, &slices[..chunk.len()]);
        }
    }
}

pub(super) fn eval_weighted_lanes_row<F: FieldBuffer>(
    vars: &[u32],
    weights: &[Weighted<F>],
    symbols: &[u8],
    symbol_len: usize,
    dst: &mut [u8],
) {
    if vars.is_empty() {
        dst.fill(0);
        return;
    }
    let mut coeffs = [Elem::<F>::ONE; STACK_CHUNK];
    if symbols.len() <= u32::MAX as usize {
        let mut offsets = [0u32; STACK_CHUNK];
        let mut first_chunk = true;
        for (var_chunk, weight_chunk) in vars.chunks(STACK_CHUNK).zip(weights.chunks(STACK_CHUNK)) {
            let n = var_chunk.len();
            for i in 0..n {
                offsets[i] = (var_chunk[i] as usize * symbol_len) as u32;
                coeffs[i] = weight_chunk[i].get();
            }
            if first_chunk {
                fgf::ops::mul_into_gather_offsets::<F>(dst, &coeffs[..n], &offsets[..n], symbols);
                first_chunk = false;
            } else {
                fgf::ops::mul_add_gather_offsets::<F>(dst, &coeffs[..n], &offsets[..n], symbols);
            }
        }
    } else {
        let mut slices = [&symbols[..0]; STACK_CHUNK];
        let mut first_chunk = true;
        for (var_chunk, weight_chunk) in vars.chunks(STACK_CHUNK).zip(weights.chunks(STACK_CHUNK)) {
            let n = var_chunk.len();
            for i in 0..n {
                let start = var_chunk[i] as usize * symbol_len;
                slices[i] = &symbols[start..start + symbol_len];
                coeffs[i] = weight_chunk[i].get();
            }
            if first_chunk {
                fgf::ops::mul_into_gather::<F>(dst, &coeffs[..n], &slices[..n]);
                first_chunk = false;
            } else {
                fgf::ops::mul_add_gather::<F>(dst, &coeffs[..n], &slices[..n]);
            }
        }
    }
}
