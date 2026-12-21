//! Online streaming peeling engine over a shrinking residual graph.

use super::graph::{CheckRow, NO_SLOT, RowSlot, StalledRow};
use super::pool::{Pool, PoolConfig};
use crate::error::GraphError;
use crate::generate::{NeighborBuf, NeighborGen};
use crate::id::{CheckId, VarId};
use crate::index::{Lookup, Ring};
use crate::topology::Edges;
use crate::weight::{Payload, PeelAction, Unit};
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::mem;

const NO_WAIT: u32 = u32::MAX;
const EDGE_CLASSES: usize = 32;
const WAIT_BASE_SHIFT: usize = 4; // class 0 holds 16 checks
const WAIT_CLASSES: usize = 28;

/// Contiguous slice descriptor inside `Peeler::wait_checks`, bucketed by
/// power-of-two capacity `1 << (cls + WAIT_BASE_SHIFT)`.
#[derive(Debug, Clone, Copy)]
struct WaitList {
    off: u32,
    len: u32,
    cls: u8,
}

impl Default for WaitList {
    #[inline]
    fn default() -> Self {
        Self {
            off: NO_WAIT,
            len: 0,
            cls: 0,
        }
    }
}

#[derive(Debug, Default)]
enum KnownEntry {
    #[default]
    Empty,
    Slab(u32),
    Owned(Vec<u8>),
}

/// State of one variable at the peeler boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VariableState<'a> {
    /// The variable is below the explicit retirement horizon and cannot return.
    Retired,
    /// The variable is live but no value is known.
    Unknown,
    /// The variable's value is known, either by arrival or peeling.
    Known(&'a [u8]),
}

/// A residual sparse graph with iterative degree-one peeling.
///
/// Parameterized by the symbol [`Payload`] (`Bits` or `Lanes<F>`) and edge
/// [`PeelAction`] (`Unit` by default, or `Weighted<F>`).
#[derive(Debug)]
pub struct Peeler<P: Payload, W: PeelAction<P> = Unit> {
    symbol_len: usize,
    symbol_slab: Vec<u8>,
    free_symbols: Vec<u32>,
    edge_vars: Vec<VarId>,
    edge_weights: Vec<W>,
    free_edges: [Vec<u32>; EDGE_CLASSES],
    known: Ring<KnownEntry>,
    known_count: usize,
    rows: Ring<RowSlot>,
    row_count: usize,
    /// Conservative lower bound on `min_var` across every live row.
    row_min_low_water: u64,
    waiting: Ring<WaitList>,
    wait_checks: Vec<CheckId>,
    free_waits: [Vec<u32>; WAIT_CLASSES],
    ripple: Vec<CheckId>,
    recovered: Vec<VarId>,
    unresolved: usize,
    neighbor_buf: NeighborBuf<W>,
    fold_buf: Vec<u8>,
    fold_offsets: Vec<u32>,
    fold_weights: Vec<W>,
    fold_owned: Vec<(VarId, W)>,
    pool: Pool,
    payload: PhantomData<P>,
}

impl<P: Payload, W: PeelAction<P>> Peeler<P, W> {
    /// Create an empty peeler with bounded dense index spans.
    ///
    /// # Errors
    ///
    /// * [`GraphError::ZeroSymbolLen`] when `symbol_len == 0`.
    /// * [`GraphError::SymbolAlignment`] when `symbol_len` is not a multiple of
    ///   `P::ELEMENT_BYTES`.
    pub fn new(symbol_len: usize, config: PoolConfig) -> Result<Self, GraphError> {
        if symbol_len == 0 {
            return Err(GraphError::ZeroSymbolLen);
        }
        if !symbol_len.is_multiple_of(P::ELEMENT_BYTES) {
            return Err(GraphError::SymbolAlignment {
                length: symbol_len,
                element_bytes: P::ELEMENT_BYTES,
            });
        }
        let pool_capacity = config.resolved_pool_capacity(symbol_len);
        Ok(Self {
            symbol_len,
            symbol_slab: Vec::new(),
            free_symbols: Vec::new(),
            edge_vars: Vec::new(),
            edge_weights: Vec::new(),
            free_edges: core::array::from_fn(|_| Vec::new()),
            known: Ring::new(config.max_variable_span()),
            known_count: 0,
            rows: Ring::new(config.max_check_span()),
            row_count: 0,
            row_min_low_water: u64::MAX,
            waiting: Ring::new(config.max_variable_span()),
            wait_checks: Vec::new(),
            free_waits: core::array::from_fn(|_| Vec::new()),
            ripple: Vec::new(),
            recovered: Vec::new(),
            unresolved: 0,
            neighbor_buf: NeighborBuf::new(),
            fold_buf: Vec::new(),
            fold_offsets: Vec::new(),
            fold_weights: Vec::new(),
            fold_owned: Vec::new(),
            pool: Pool::new(pool_capacity),
            payload: PhantomData,
        })
    }

    /// Configured symbol length in bytes.
    #[must_use]
    pub fn symbol_len(&self) -> usize {
        self.symbol_len
    }

    /// Number of resident known variables.
    #[must_use]
    pub fn known_count(&self) -> usize {
        self.known_count
    }

    /// Number of retained check rows, resolved or unresolved.
    #[must_use]
    pub fn check_count(&self) -> usize {
        self.row_count
    }

    /// Number of unresolved rows with non-empty support.
    #[must_use]
    pub fn unresolved_count(&self) -> usize {
        self.unresolved
    }

    /// State of `var`, preserving the retired/unknown distinction.
    #[must_use]
    pub fn variable_state(&self, var: VarId) -> VariableState<'_> {
        match self.known.get(var.get()) {
            Lookup::Retired => VariableState::Retired,
            Lookup::Vacant | Lookup::Live(KnownEntry::Empty) => VariableState::Unknown,
            Lookup::Live(KnownEntry::Slab(slot)) => {
                let start = *slot as usize * self.symbol_len;
                VariableState::Known(&self.symbol_slab[start..start + self.symbol_len])
            }
            Lookup::Live(KnownEntry::Owned(value)) => VariableState::Known(value),
        }
    }

    /// Whether peeling is stalled on at least one unresolved check.
    #[must_use]
    pub fn has_stalled(&self) -> bool {
        self.unresolved != 0
    }

    /// Iterate every unresolved residual row in check-id order.
    pub fn stalled_rows(&self) -> impl Iterator<Item = StalledRow<'_, W>> {
        let sym_len = self.symbol_len;
        let symbol_slab = &self.symbol_slab;
        let edge_vars = &self.edge_vars;
        let edge_weights = &self.edge_weights;
        self.rows.iter().filter_map(move |(raw, slot)| {
            let RowSlot::Live(row) = slot else {
                return None;
            };
            if !row.is_unresolved() {
                return None;
            }
            let e_start = row.edge_off as usize;
            let e_end = e_start + row.edge_len as usize;
            let r_start = row.rhs_slot as usize * sym_len;
            Some(StalledRow {
                check: CheckId::new(raw),
                support: &edge_vars[e_start..e_end],
                weights: &edge_weights[e_start..e_end],
                rhs: &symbol_slab[r_start..r_start + sym_len],
            })
        })
    }

    /// Whether peeling has queued at least one undrained recovery.
    #[inline]
    #[must_use]
    pub fn has_recovered(&self) -> bool {
        !self.recovered.is_empty()
    }

    /// Drain variables recovered by peeling, retaining peeler allocation.
    pub fn drain_recovered(&mut self) -> impl Iterator<Item = VarId> + '_ {
        self.recovered.drain(..)
    }

    /// Move variables recovered by peeling since the last drain into `out`.
    pub fn drain_recovered_into(&mut self, out: &mut Vec<VarId>) {
        out.append(&mut self.recovered);
    }

    /// Take one recycled symbol buffer, if retirement or duplicate `learn` has supplied one.
    pub fn take_recycled(&mut self) -> Option<Vec<u8>> {
        self.pool.take_symbol()
    }

    /// Learn an owned variable value without copying it.
    ///
    /// Existing values win: a duplicate is ignored after validation and its
    /// owned buffer enters the recycle pool.
    ///
    /// # Errors
    ///
    /// Returns a geometry, retirement, live-span, or
    /// [`GraphError::InconsistentCheck`] error.
    pub fn learn(&mut self, var: VarId, value: Vec<u8>) -> Result<(), GraphError> {
        self.validate_symbol(&value)?;
        if self.ensure_variable_slot(var)? {
            self.pool.recycle_symbol(value);
            return Ok(());
        }
        self.apply_known(var, KnownEntry::Owned(value))?;
        self.drive_peel()?;
        Ok(())
    }

    /// Learn a borrowed variable value, copying into flat slab storage.
    ///
    /// # Errors
    ///
    /// Returns a geometry, retirement, live-span, or
    /// [`GraphError::InconsistentCheck`] error.
    pub fn learn_copy(&mut self, var: VarId, value: &[u8]) -> Result<(), GraphError> {
        self.validate_symbol(value)?;
        if self.ensure_variable_slot(var)? {
            return Ok(());
        }
        let slot = self.alloc_symbol_copy(value);
        self.apply_known(var, KnownEntry::Slab(slot))?;
        self.drive_peel()?;
        Ok(())
    }

    /// Ingest one validated check equation.
    ///
    /// Known neighbours are folded out in batch (`rhs -= w * value`); only
    /// the residual support is retained. Duplicate check ids are ignored after
    /// full validation.
    ///
    /// # Errors
    ///
    /// Returns a symbol, retirement, live-span, or
    /// [`GraphError::InconsistentCheck`] error.
    pub fn push_check(
        &mut self,
        id: CheckId,
        edges: Edges<'_, W>,
        rhs: &[u8],
    ) -> Result<(), GraphError> {
        self.validate_symbol(rhs)?;
        let duplicate = self.preflight_check(id, edges)?;
        if duplicate {
            return Ok(());
        }
        let min_var = edges.min_var();
        let max_var = edges.support().iter().copied().max().unwrap_or(min_var);
        let _ = self.known.ensure(min_var.get())?;
        let _ = self.known.ensure(max_var.get())?;
        let _ = self.waiting.ensure(min_var.get())?;
        let _ = self.waiting.ensure(max_var.get())?;

        self.fold_offsets.clear();
        self.fold_weights.clear();
        self.fold_owned.clear();
        let sym_len = self.symbol_len;
        let slab_fits_u32 = self.symbol_slab.len() <= u32::MAX as usize;
        let mut first_slab_slot = NO_SLOT;
        let (edge_off, edge_cls) = self.alloc_edge_slot(edges.len());
        let e_start = edge_off as usize;
        let mut unknown_count = 0usize;
        let mut min_var: Option<VarId> = None;

        for (var, weight) in edges.iter() {
            match self.known.get(var.get()) {
                Lookup::Live(KnownEntry::Slab(slot)) => {
                    if slab_fits_u32 {
                        if first_slab_slot == NO_SLOT {
                            first_slab_slot = *slot;
                        }
                        self.fold_offsets.push((*slot as usize * sym_len) as u32);
                        self.fold_weights.push(weight);
                    } else {
                        self.fold_owned.push((var, weight));
                    }
                }
                Lookup::Live(KnownEntry::Owned(_)) => {
                    self.fold_owned.push((var, weight));
                }
                Lookup::Live(KnownEntry::Empty) => {
                    self.edge_vars[e_start + unknown_count] = var;
                    if mem::size_of::<W>() != 0 {
                        self.edge_weights[e_start + unknown_count] = weight;
                    }
                    unknown_count += 1;
                    if min_var.is_none_or(|m| var < m) {
                        min_var = Some(var);
                    }
                    let (waiting, wait_checks, free_waits) = (
                        &mut self.waiting,
                        &mut self.wait_checks,
                        &mut self.free_waits,
                    );
                    if let Lookup::Live(list) = waiting.get_mut(var.get()) {
                        if list.off == NO_WAIT {
                            list.off = alloc_wait_slot(wait_checks, free_waits, 0);
                            list.cls = 0;
                        } else {
                            let cap = 1usize << (list.cls as usize + WAIT_BASE_SHIFT);
                            if list.len as usize == cap {
                                let new_cls = list.cls as usize + 1;
                                let new_off = alloc_wait_slot(wait_checks, free_waits, new_cls);
                                let old_off = list.off as usize;
                                wait_checks.copy_within(
                                    old_off..old_off + list.len as usize,
                                    new_off as usize,
                                );
                                free_waits[list.cls as usize].push(list.off);
                                list.off = new_off;
                                list.cls = new_cls as u8;
                            }
                        }
                        wait_checks[list.off as usize + list.len as usize] = id;
                        list.len += 1;
                    } else {
                        debug_assert!(false, "preflight failed to establish waiting slots");
                    }
                }
                Lookup::Vacant | Lookup::Retired => {
                    debug_assert!(false, "preflight failed to establish variable slots");
                }
            }
        }

        let slab_known = self.fold_offsets.len();
        let owned_known = self.fold_owned.len();

        let rhs_slot = if slab_known == 0 && owned_known == 0 {
            self.alloc_symbol_copy(rhs)
        } else if slab_known == 1 && owned_known == 0 && unknown_count != 0 {
            let slot = self.alloc_symbol_copy(rhs);
            fold_slots::<P, W>(
                &mut self.symbol_slab,
                sym_len,
                slot,
                first_slab_slot,
                self.fold_weights[0],
            );
            slot
        } else {
            self.fold_buf.clear();
            self.fold_buf.extend_from_slice(rhs);
            if slab_known != 0 {
                W::fold_known_offsets(
                    &mut self.fold_buf,
                    &self.fold_offsets,
                    &self.fold_weights,
                    &self.symbol_slab,
                );
            }
            if owned_known != 0 {
                Self::fold_owned_neighbors(
                    &mut self.fold_buf,
                    &self.fold_owned,
                    &self.known,
                    &self.symbol_slab,
                    sym_len,
                );
            }
            if unknown_count == 0 {
                self.free_edge_slot(edge_off, edge_cls);
                if !P::is_zero(&self.fold_buf) {
                    return Err(GraphError::InconsistentCheck { check: id.get() });
                }
                let row = CheckRow {
                    rhs_slot: NO_SLOT,
                    edge_off: NO_SLOT,
                    edge_len: 0,
                    edge_cls: 0,
                    resolved: true,
                    min_var: None,
                };
                *self.rows.ensure(id.get())? = RowSlot::Live(row);
                self.row_count += 1;
                return Ok(());
            }
            let free = self.free_symbols.pop();
            if let Some(slot) = free {
                let start = slot as usize * sym_len;
                self.symbol_slab[start..start + sym_len].copy_from_slice(&self.fold_buf);
                slot
            } else {
                let slot = u32::try_from(self.symbol_slab.len() / sym_len)
                    .expect("Peeler symbol slab slot count exceeds u32::MAX");
                self.symbol_slab.extend_from_slice(&self.fold_buf);
                slot
            }
        };

        let ready = unknown_count == 1;
        if let Some(min) = min_var {
            self.row_min_low_water = self.row_min_low_water.min(min.get());
        }

        let row = CheckRow {
            rhs_slot,
            edge_off,
            edge_len: unknown_count as u32,
            edge_cls,
            resolved: false,
            min_var,
        };
        *self.rows.ensure(id.get())? = RowSlot::Live(row);
        self.row_count += 1;
        self.unresolved += 1;
        if ready {
            self.ripple.push(id);
        }
        self.drive_peel()?;
        Ok(())
    }

    /// Generate and ingest one check with reusable internal neighbour scratch.
    ///
    /// External [`NeighborGen`] outputs are validated in full in release builds.
    ///
    /// # Errors
    ///
    /// Returns generator, edge validation, or [`push_check`](Self::push_check)
    /// errors. Generator scratch is restored on every path.
    pub fn push_check_with<G: NeighborGen<Weight = W>>(
        &mut self,
        id: CheckId,
        generator: &G,
        rhs: &[u8],
    ) -> Result<(), GraphError> {
        let mut scratch = mem::take(&mut self.neighbor_buf);
        let result = match generator.neighbors(id, &mut scratch) {
            Ok(()) => match scratch.edges() {
                Ok(edges) => self.push_check(id, edges, rhs),
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        };
        self.neighbor_buf = scratch;
        result
    }

    /// Retire all variable state below `horizon`.
    ///
    /// Rows still depending on a retired unknown are retired too. Rows whose
    /// old minimum was already folded out remain useful and are retained.
    ///
    /// # Errors
    ///
    /// [`GraphError::HorizonRegressed`] when the horizon moves backwards.
    pub fn retire_below(&mut self, horizon: VarId) -> Result<(), GraphError> {
        let floor = self.known.floor().max(self.waiting.floor());
        if horizon.get() < floor {
            return Err(GraphError::HorizonRegressed {
                horizon: horizon.get(),
                floor,
            });
        }

        let mut dropped_known = 0usize;
        {
            let (known, free_symbols, pool) =
                (&mut self.known, &mut self.free_symbols, &mut self.pool);
            for entry in known.retire_below(horizon.get()) {
                match entry {
                    KnownEntry::Empty => {}
                    KnownEntry::Slab(slot) => {
                        dropped_known += 1;
                        free_symbols.push(slot);
                    }
                    KnownEntry::Owned(value) => {
                        dropped_known += 1;
                        pool.recycle_symbol(value);
                    }
                }
            }
        }
        self.known_count -= dropped_known;
        {
            let (waiting, free_waits) = (&mut self.waiting, &mut self.free_waits);
            for list in waiting.retire_below(horizon.get()) {
                if list.off != NO_WAIT {
                    free_waits[list.cls as usize].push(list.off);
                }
            }
        }

        if self.row_min_low_water < horizon.get() {
            let mut dropped_rows = 0usize;
            let mut dropped_unresolved = 0usize;
            let mut low_water = u64::MAX;
            {
                let (rows, free_symbols, free_edges) =
                    (&mut self.rows, &mut self.free_symbols, &mut self.free_edges);
                for (_, slot) in rows.iter_mut() {
                    let min_var = match slot {
                        RowSlot::Live(row) => row.min_var,
                        RowSlot::Vacant | RowSlot::Retired => continue,
                    };
                    match min_var {
                        Some(var) if var < horizon => {}
                        Some(var) => {
                            low_water = low_water.min(var.get());
                            continue;
                        }
                        None => continue,
                    }
                    let RowSlot::Live(row) = mem::replace(slot, RowSlot::Retired) else {
                        continue;
                    };
                    dropped_rows += 1;
                    dropped_unresolved += usize::from(row.is_unresolved());
                    if row.rhs_slot != NO_SLOT {
                        free_symbols.push(row.rhs_slot);
                    }
                    if row.edge_off != NO_SLOT {
                        free_edges[row.edge_cls as usize].push(row.edge_off);
                    }
                }
            }
            self.row_min_low_water = low_water;
            self.row_count -= dropped_rows;
            self.unresolved -= dropped_unresolved;
        }
        self.trim_rows_front();
        Ok(())
    }

    /// Explicitly retire one check row.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::IndexRetired`] or [`GraphError::CheckRetired`]
    /// when the check was already retired.
    pub fn retire_check(&mut self, id: CheckId) -> Result<(), GraphError> {
        self.rows.check_range(id.get(), id.get())?;
        match self.rows.get(id.get()) {
            Lookup::Retired => {
                return Err(GraphError::IndexRetired {
                    index: id.get(),
                    floor: self.rows.floor(),
                });
            }
            Lookup::Live(RowSlot::Retired) => {
                return Err(GraphError::CheckRetired { check: id.get() });
            }
            Lookup::Vacant | Lookup::Live(RowSlot::Vacant) => {
                *self.rows.ensure(id.get())? = RowSlot::Retired;
                self.trim_rows_front();
                return Ok(());
            }
            Lookup::Live(RowSlot::Live(_)) => {}
        }
        let row = match self.rows.get_mut(id.get()) {
            Lookup::Live(slot @ RowSlot::Live(_)) => {
                let RowSlot::Live(row) = mem::replace(slot, RowSlot::Retired) else {
                    return Ok(());
                };
                row
            }
            Lookup::Live(RowSlot::Vacant | RowSlot::Retired) | Lookup::Vacant | Lookup::Retired => {
                return Ok(());
            }
        };

        self.row_count -= 1;
        if row.is_unresolved() {
            self.unresolved -= 1;
        }
        self.free_symbol_slot(row.rhs_slot);
        self.free_edge_slot(row.edge_off, row.edge_cls);
        self.trim_rows_front();
        Ok(())
    }

    #[cfg(feature = "residual")]
    pub(crate) fn row_rhs(&self, id: CheckId) -> Option<&[u8]> {
        match self.rows.get(id.get()) {
            Lookup::Live(RowSlot::Live(row)) if row.rhs_slot != NO_SLOT => {
                let start = row.rhs_slot as usize * self.symbol_len;
                Some(&self.symbol_slab[start..start + self.symbol_len])
            }
            Lookup::Live(RowSlot::Live(_)) => Some(&[]),
            Lookup::Live(RowSlot::Vacant | RowSlot::Retired) | Lookup::Vacant | Lookup::Retired => {
                None
            }
        }
    }

    /// Snapshot all currently stalled rows into `scratch` indexed over the
    /// ascending unknown variables in `unknowns`, returning a borrowed
    /// [`ResidualView`](crate::residual::ResidualView) implementing
    /// `gfm::hybrid::SparseEquationSource`.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::GeometryOverflow`] if `unknowns.len() > u32::MAX`,
    /// or [`GraphError::UnknownVariable`] if a stalled row mentions a variable
    /// absent from `unknowns`.
    #[cfg(feature = "residual")]
    pub fn residual_into<'a>(
        &'a self,
        scratch: &'a mut crate::residual::ResidualScratch<W>,
        unknowns: &super::VariableSet,
    ) -> Result<crate::residual::ResidualView<'a, P, W>, GraphError>
    where
        W: crate::residual::ResidualWeight,
    {
        crate::residual::build_view_from_set(self, scratch, unknowns)
    }

    /// Snapshot all currently stalled rows into `scratch` indexed over an
    /// explicit strictly-increasing slice of unknown variables.
    ///
    /// # Panics
    ///
    /// Panics if `columns` is not strictly increasing.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::GeometryOverflow`] if `columns.len() > u32::MAX`,
    /// or [`GraphError::UnknownVariable`] if a stalled row mentions a variable
    /// absent from `columns`.
    #[cfg(feature = "residual")]
    #[track_caller]
    pub fn residual_for_columns<'a>(
        &'a self,
        scratch: &'a mut crate::residual::ResidualScratch<W>,
        columns: &[VarId],
    ) -> Result<crate::residual::ResidualView<'a, P, W>, GraphError>
    where
        W: crate::residual::ResidualWeight,
    {
        crate::residual::build_view_from_columns(self, scratch, columns)
    }

    fn alloc_symbol_copy(&mut self, value: &[u8]) -> u32 {
        if let Some(slot) = self.free_symbols.pop() {
            let start = slot as usize * self.symbol_len;
            self.symbol_slab[start..start + self.symbol_len].copy_from_slice(value);
            return slot;
        }
        let slot = u32::try_from(self.symbol_slab.len() / self.symbol_len)
            .expect("Peeler symbol slab slot count exceeds u32::MAX");
        self.symbol_slab.extend_from_slice(value);
        slot
    }

    #[inline]
    fn free_symbol_slot(&mut self, slot: u32) {
        if slot != NO_SLOT {
            self.free_symbols.push(slot);
        }
    }

    #[cold]
    fn fold_owned_neighbors(
        dst: &mut [u8],
        owned: &[(VarId, W)],
        known: &Ring<KnownEntry>,
        symbol_slab: &[u8],
        sym_len: usize,
    ) {
        for &(var, weight) in owned {
            match known.get(var.get()) {
                Lookup::Live(KnownEntry::Owned(value)) => {
                    W::fold_known(dst, weight, value);
                }
                Lookup::Live(KnownEntry::Slab(slot)) => {
                    let start = *slot as usize * sym_len;
                    W::fold_known(dst, weight, &symbol_slab[start..start + sym_len]);
                }
                Lookup::Live(KnownEntry::Empty) | Lookup::Vacant | Lookup::Retired => {}
            }
        }
    }

    fn alloc_edge_slot(&mut self, len: usize) -> (u32, u8) {
        debug_assert!(len > 0);
        let cap = len.next_power_of_two();
        let cls = cap.trailing_zeros() as usize;
        if let Some(off) = self.free_edges[cls].pop() {
            return (off, cls as u8);
        }
        let off = u32::try_from(self.edge_vars.len())
            .expect("Peeler edge arena exceeds u32::MAX entries");
        self.edge_vars
            .resize(self.edge_vars.len() + cap, VarId::ZERO);
        self.edge_weights
            .resize(self.edge_weights.len() + cap, W::one());
        (off, cls as u8)
    }

    #[inline]
    fn free_edge_slot(&mut self, off: u32, cls: u8) {
        if off != NO_SLOT {
            self.free_edges[cls as usize].push(off);
        }
    }

    fn validate_symbol(&self, value: &[u8]) -> Result<(), GraphError> {
        if value.len() != self.symbol_len {
            return Err(GraphError::SymbolLengthMismatch {
                expected: self.symbol_len,
                actual: value.len(),
            });
        }
        Ok(())
    }

    fn ensure_variable_slot(&mut self, var: VarId) -> Result<bool, GraphError> {
        Ok(!matches!(self.known.ensure(var.get())?, KnownEntry::Empty))
    }

    fn preflight_check(&self, id: CheckId, edges: Edges<'_, W>) -> Result<bool, GraphError> {
        self.rows.check_range(id.get(), id.get())?;
        let duplicate = match self.rows.get(id.get()) {
            Lookup::Retired => {
                return Err(GraphError::IndexRetired {
                    index: id.get(),
                    floor: self.rows.floor(),
                });
            }
            Lookup::Live(RowSlot::Retired) => {
                return Err(GraphError::CheckRetired { check: id.get() });
            }
            Lookup::Live(RowSlot::Live(_)) => true,
            Lookup::Live(RowSlot::Vacant) | Lookup::Vacant => false,
        };
        let min_var = edges.min_var().get();
        let max_var = edges
            .support()
            .iter()
            .copied()
            .max()
            .map_or(min_var, VarId::get);
        self.known.check_range(min_var, max_var)?;
        self.waiting.check_range(min_var, max_var)?;
        Ok(duplicate)
    }

    fn apply_known(&mut self, var: VarId, entry: KnownEntry) -> Result<(), GraphError> {
        let list = match self.waiting.get_mut(var.get()) {
            Lookup::Live(list) if list.len != 0 => mem::take(list),
            Lookup::Live(_) | Lookup::Vacant | Lookup::Retired => {
                self.store_known(var, entry);
                return Ok(());
            }
        };
        let sym_len = self.symbol_len;
        let w_start = list.off as usize;
        let w_end = w_start + list.len as usize;
        let mut inconsistent: Option<CheckId> = None;
        let wait_checks = &self.wait_checks;
        let rows = &mut self.rows;
        let edge_vars = &mut self.edge_vars;
        let edge_weights = &mut self.edge_weights;
        let symbol_slab = &mut self.symbol_slab;
        let free_symbols = &mut self.free_symbols;
        let free_edges = &mut self.free_edges;
        let ripple = &mut self.ripple;
        let unresolved = &mut self.unresolved;
        for &check in &wait_checks[w_start..w_end] {
            let mut free_rhs = NO_SLOT;
            let mut free_edge = (NO_SLOT, 0u8);
            let transition = match rows.get_mut(check.get()) {
                Lookup::Live(RowSlot::Live(row)) if row.is_unresolved() => {
                    let e_start = row.edge_off as usize;
                    let e_len = row.edge_len as usize;
                    let active = &mut edge_vars[e_start..e_start + e_len];
                    let Some(pos) = active.iter().position(|candidate| *candidate == var) else {
                        continue;
                    };
                    let new_len = e_len - 1;
                    active[pos] = active[new_len];
                    let weight = if mem::size_of::<W>() != 0 {
                        let w = edge_weights[e_start + pos];
                        edge_weights[e_start + pos] = edge_weights[e_start + new_len];
                        w
                    } else {
                        W::one()
                    };
                    row.edge_len = new_len as u32;

                    match &entry {
                        KnownEntry::Slab(src_slot) => {
                            fold_slots::<P, W>(
                                symbol_slab,
                                sym_len,
                                row.rhs_slot,
                                *src_slot,
                                weight,
                            );
                        }
                        KnownEntry::Owned(value) => {
                            let dst_start = row.rhs_slot as usize * sym_len;
                            W::fold_known(
                                &mut symbol_slab[dst_start..dst_start + sym_len],
                                weight,
                                value,
                            );
                        }
                        KnownEntry::Empty => {
                            debug_assert!(false, "apply_known called with empty entry");
                        }
                    }

                    if new_len != 0 && row.min_var == Some(var) {
                        row.min_var = edge_vars[e_start..e_start + new_len].iter().copied().min();
                    }

                    match new_len {
                        0 => {
                            let dst_start = row.rhs_slot as usize * sym_len;
                            if !P::is_zero(&symbol_slab[dst_start..dst_start + sym_len]) {
                                inconsistent.get_or_insert(check);
                            }
                            row.resolved = true;
                            free_rhs = mem::replace(&mut row.rhs_slot, NO_SLOT);
                            free_edge = (mem::replace(&mut row.edge_off, NO_SLOT), row.edge_cls);
                            2
                        }
                        1 => 1,
                        _ => 0,
                    }
                }
                Lookup::Live(RowSlot::Vacant | RowSlot::Retired | RowSlot::Live(_))
                | Lookup::Vacant
                | Lookup::Retired => 0,
            };
            if free_rhs != NO_SLOT {
                free_symbols.push(free_rhs);
            }
            if free_edge.0 != NO_SLOT {
                free_edges[free_edge.1 as usize].push(free_edge.0);
            }
            if transition == 1 {
                ripple.push(check);
            } else if transition == 2 {
                *unresolved -= 1;
            }
        }
        self.free_waits[list.cls as usize].push(list.off);
        self.store_known(var, entry);
        if let Some(check) = inconsistent {
            return Err(GraphError::InconsistentCheck { check: check.get() });
        }
        Ok(())
    }

    fn store_known(&mut self, var: VarId, entry: KnownEntry) {
        if let Lookup::Live(slot) = self.known.get_mut(var.get()) {
            *slot = entry;
            self.known_count += 1;
        } else {
            match entry {
                KnownEntry::Empty => {}
                KnownEntry::Slab(slot) => self.free_symbols.push(slot),
                KnownEntry::Owned(value) => self.pool.recycle_symbol(value),
            }
        }
    }

    fn drive_peel(&mut self) -> Result<(), GraphError> {
        let sym_len = self.symbol_len;
        while let Some(check) = self.ripple.pop() {
            let peeled = match self.rows.get_mut(check.get()) {
                Lookup::Live(RowSlot::Live(row)) if !row.resolved && row.edge_len == 1 => {
                    let e_start = row.edge_off as usize;
                    let var = self.edge_vars[e_start];
                    let weight = self.edge_weights[e_start];
                    let rhs_slot = mem::replace(&mut row.rhs_slot, NO_SLOT);
                    let edge_off = mem::replace(&mut row.edge_off, NO_SLOT);
                    let edge_cls = row.edge_cls;
                    row.edge_len = 0;
                    // Keep `row.min_var` (`Some(var)`) so `retire_below` reaps
                    // the resolved row slot once `var` falls below the horizon.
                    row.resolved = true;
                    Some((var, weight, rhs_slot, edge_off, edge_cls))
                }
                Lookup::Live(RowSlot::Vacant | RowSlot::Retired | RowSlot::Live(_))
                | Lookup::Vacant
                | Lookup::Retired => None,
            };
            let Some((var, weight, rhs_slot, edge_off, edge_cls)) = peeled else {
                continue;
            };
            self.free_edge_slot(edge_off, edge_cls);
            self.unresolved -= 1;
            let start = rhs_slot as usize * sym_len;
            W::scale_inv(&mut self.symbol_slab[start..start + sym_len], weight);
            self.recovered.push(var);
            self.apply_known(var, KnownEntry::Slab(rhs_slot))?;
        }
        Ok(())
    }

    fn trim_rows_front(&mut self) {
        let prefix = self
            .rows
            .iter()
            .take_while(|(_, slot)| matches!(slot, RowSlot::Retired))
            .count();
        if prefix == 0 {
            return;
        }
        let horizon = self.rows.base().saturating_add(prefix as u64);
        for _ in self.rows.retire_below(horizon) {}
    }
}

#[inline]
fn alloc_wait_slot(
    wait_checks: &mut Vec<CheckId>,
    free_waits: &mut [Vec<u32>; WAIT_CLASSES],
    cls: usize,
) -> u32 {
    if let Some(off) = free_waits[cls].pop() {
        return off;
    }
    let cap = 1usize << (cls + WAIT_BASE_SHIFT);
    let off = u32::try_from(wait_checks.len()).expect("Peeler wait arena exceeds u32::MAX entries");
    wait_checks.resize(wait_checks.len() + cap, CheckId::ZERO);
    off
}

#[inline]
fn fold_slots<P: Payload, W: PeelAction<P>>(
    slab: &mut [u8],
    sym_len: usize,
    dst_slot: u32,
    src_slot: u32,
    weight: W,
) {
    debug_assert_ne!(dst_slot, src_slot);
    let dst_off = dst_slot as usize * sym_len;
    let src_off = src_slot as usize * sym_len;
    if dst_off < src_off {
        let (lo, hi) = slab.split_at_mut(src_off);
        W::fold_known(&mut lo[dst_off..dst_off + sym_len], weight, &hi[..sym_len]);
    } else {
        let (lo, hi) = slab.split_at_mut(dst_off);
        W::fold_known(&mut hi[..sym_len], weight, &lo[src_off..src_off + sym_len]);
    }
}

#[cfg(test)]
mod internal_tests {
    use super::*;
    use crate::weight::{Bits, Unit};
    use core::num::NonZeroUsize;

    #[test]
    fn explicit_retirement_tolerates_stale_adjacency_and_ripple_ids() {
        let span = NonZeroUsize::new(8).unwrap();
        let mut peeler = Peeler::<Bits>::new(1, PoolConfig::new(span, span)).unwrap();
        let support = [VarId::new(0), VarId::new(1)];
        let weights = [Unit; 2];
        let id = CheckId::new(0);
        peeler
            .push_check(id, Edges::new(&support, &weights).unwrap(), &[0xA5])
            .unwrap();
        peeler.ripple.push(id);

        peeler.retire_check(id).unwrap();
        peeler.drive_peel().unwrap();
        peeler.learn_copy(support[0], &[0x11]).unwrap();
        peeler.learn_copy(support[1], &[0x22]).unwrap();

        assert_eq!(peeler.check_count(), 0);
        assert!(peeler.ripple.is_empty());
        assert_eq!(
            peeler.variable_state(support[0]),
            VariableState::Known(&[0x11])
        );
        assert_eq!(
            peeler.variable_state(support[1]),
            VariableState::Known(&[0x22])
        );
    }
}
