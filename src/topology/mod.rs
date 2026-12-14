//! Resident static Tanner graphs, validated edge slices, and sparse check /
//! syndrome evaluation.
//!
//! - [`TannerGraph`] — field-independent bidirectional two-CSR Tanner graph
//!   with canonical check-row edge numbering (`EdgeId`).
//! - [`WeightedTannerGraph`] — [`TannerGraph`] decorated with one non-zero
//!   [`Weighted<F>`](crate::weight::Weighted) per edge (requiring only
//!   `F: fgf::Field`).
//! - [`BuildScratch`] — reusable per-row scratch for generator materialization.
//! - [`Edges`] — validated parallel support and coefficient slices for one
//!   check.

mod build;
mod csr;
mod edges;

#[cfg(test)]
mod tests;

pub use build::BuildScratch;
pub use csr::{TannerGraph, WeightedTannerGraph};
pub use edges::Edges;
