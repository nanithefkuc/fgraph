//! Reusable externally owned symbol buffers for the peeling hot path.

use alloc::vec::Vec;
use core::num::NonZeroUsize;

const DEFAULT_POOL_BYTES: usize = 262_144;
const MIN_DEFAULT_POOL_ENTRIES: usize = 8;
const MAX_DEFAULT_POOL_ENTRIES: usize = 256;

/// Peeler storage bounds and recycling policy.
///
/// The two live spans bound dense index storage. Pool capacity is an entry
/// count; when left automatic it targets roughly 256 KiB of symbol buffers,
/// clamped to 8–256 entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolConfig {
    max_variable_span: NonZeroUsize,
    max_check_span: NonZeroUsize,
    pool_capacity: Option<usize>,
}

impl PoolConfig {
    /// Configure the maximum simultaneously-live variable and check spans.
    #[must_use]
    pub const fn new(max_variable_span: NonZeroUsize, max_check_span: NonZeroUsize) -> Self {
        Self {
            max_variable_span,
            max_check_span,
            pool_capacity: None,
        }
    }

    /// Override the number of retired buffers retained for reuse.
    #[must_use]
    pub const fn with_pool_capacity(mut self, entries: usize) -> Self {
        self.pool_capacity = Some(entries);
        self
    }

    /// Maximum simultaneously-live variable span.
    #[must_use]
    pub const fn max_variable_span(self) -> NonZeroUsize {
        self.max_variable_span
    }

    /// Maximum simultaneously-live check span.
    #[must_use]
    pub const fn max_check_span(self) -> NonZeroUsize {
        self.max_check_span
    }

    /// Explicit pool entry limit, or `None` for the symbol-size heuristic.
    #[must_use]
    pub const fn pool_capacity(self) -> Option<usize> {
        self.pool_capacity
    }

    pub(super) fn resolved_pool_capacity(self, symbol_len: usize) -> usize {
        self.pool_capacity.unwrap_or_else(|| {
            (DEFAULT_POOL_BYTES / symbol_len)
                .clamp(MIN_DEFAULT_POOL_ENTRIES, MAX_DEFAULT_POOL_ENTRIES)
        })
    }
}

/// Externally owned `Vec<u8>` symbol buffers reclaimed by duplicate `learn`
/// calls and retirement, exposed via `Peeler::take_recycled`.
#[derive(Debug)]
pub(super) struct Pool {
    cap: usize,
    symbols: Vec<Vec<u8>>,
}

impl Pool {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            cap,
            symbols: Vec::new(),
        }
    }

    pub(super) fn take_symbol(&mut self) -> Option<Vec<u8>> {
        self.symbols.pop()
    }

    pub(super) fn recycle_symbol(&mut self, mut buffer: Vec<u8>) {
        if buffer.capacity() != 0 && self.symbols.len() < self.cap {
            buffer.clear();
            self.symbols.push(buffer);
        }
    }
}
