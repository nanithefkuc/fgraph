//! Online streaming peeling engine, buffer pooling, and bounded variable set.
//!
//! - [`Peeler`] — streaming residual sparse graph with degree-one cascade,
//!   inconsistency detection, buffer recycling, and explicit monotone
//!   retirement.
//! - [`PoolConfig`] — live-span bounds and buffer-pool capacity configuration.
//! - [`StalledRow`] — borrowed view of one unresolved residual check equation.
//! - [`VariableState`] — known, unknown, or retired state of a variable.
//! - [`VariableSet`] and [`Membership`] — bounded dense bitmap set of [`VarId`](crate::VarId)s
//!   with explicit monotone retirement.

mod graph;
mod peeler;
mod pool;
mod set;

#[cfg(test)]
mod tests;

pub use crate::index::Membership;
pub use graph::StalledRow;
pub use peeler::{Peeler, VariableState};
pub use pool::PoolConfig;
pub use set::VariableSet;
