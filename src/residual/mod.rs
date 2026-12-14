//! Thin adapter bridging stalled [`Peeler`](crate::peel::Peeler) rows into
//! `gfm::hybrid::Hybrid`.
//!
//! Available when the opt-in `residual` feature is enabled.
//!
//! 1. Snapshot stalled rows against the current unknown variable set via
//!    [`Peeler::residual_into`](crate::peel::Peeler::residual_into) into a
//!    reusable [`ResidualScratch`].
//! 2. Feed the returned [`ResidualView`] into `gfm::hybrid::Hybrid::extend_equations`
//!    (and optionally map additional codec-owned equations via
//!    [`ResidualView::ordinal`]).
//! 3. Solve with `Hybrid::solve` or `Hybrid::solve_into` and teach uniquely
//!    determined columns back into the peeler via [`learn_determined`] or
//!    [`learn_determined_from`].

mod adapter;

#[cfg(test)]
mod tests;

pub use adapter::{
    ResidualBridge, ResidualScratch, ResidualView, ResidualWeight, learn_determined,
    learn_determined_from,
};
pub(crate) use adapter::{build_view_from_columns, build_view_from_set};
