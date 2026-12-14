//! Deterministic check-neighbor generation and wire-pinned PRNG primitives.
//!
//! A check symbol travels without its graph: both peers regenerate the identical
//! edge set from the check's id and parameters alone.
//!
//! - [`SplitMix64`], [`seed_for`], [`distinct_offsets`],
//!   [`distinct_offsets_seeded`], and [`sample_nonzero`] — deterministic PRNG
//!   and unbiased offset / non-zero field-element samplers.
//! - [`NeighborGen`] and [`NeighborBuf`] — reusable check-neighbor generator
//!   seam and scratch buffer.
//! - [`Uniform`] and [`WindowedUniform`] — unit-coefficient distinct-k
//!   generators over fixed blocks and sliding windows.
//! - [`WeightedUniform`] and [`WeightedWindowedUniform`] — field-weighted
//!   distinct-k generators with separate topology and coefficient domain
//!   separators.
//! - [`ExplicitMatrix`] — validated static CSR parity-check generator.

mod explicit;
mod neighbor;
mod rng;
mod uniform;
mod weighted;

#[cfg(test)]
mod tests;

pub use explicit::ExplicitMatrix;
pub use neighbor::{NeighborBuf, NeighborGen};
pub use rng::{SplitMix64, distinct_offsets, distinct_offsets_seeded, sample_nonzero, seed_for};
pub use uniform::{Uniform, WindowedUniform};
pub use weighted::{WeightedUniform, WeightedWindowedUniform};
