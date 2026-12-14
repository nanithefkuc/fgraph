//! Factor graph: finite-field Tanner graphs, deterministic generators, and
//! online streaming peeling.
//!
//! `fgraph` owns ordered discrete bipartite incidence structures over finite
//! fields and the shrinking residual graph produced as variables become known:
//!
//! - [`topology`] — resident bidirectional two-CSR [`TannerGraph`] and
//!   [`WeightedTannerGraph`], validated edge slices, and sparse syndrome / check
//!   evaluation.
//! - [`weight`] — orthogonal sealed payload domains ([`Bits`], [`Lanes`]) and
//!   edge coefficients ([`Unit`], [`Weighted`]) paired via [`PeelAction`].
//! - [`degree`] — integer-only, cross-platform degree distributions
//!   ([`Constant`], [`Cumulative`], [`RobustSoliton`]).
//! - [`generate`] — deterministic PRNG ([`SplitMix64`]), unbiased sampling
//!   ([`distinct_offsets`], [`sample_nonzero`]), and check-neighbor generators.
//! - [`peel`] — online streaming [`Peeler`] with pooled buffer reuse, explicit
//!   monotone retirement, and bounded [`VariableSet`].
//! - `residual` *(opt-in feature `residual`)* — thin adapter exposing stalled
//!   peeler equations to `gfm::hybrid::Hybrid`.
//!
//! Field arithmetic and SIMD vector kernels come from `fgf`, and sparse-to-dense
//! elimination comes from `gfm`. This crate carries `#![forbid(unsafe_code)]`.
//!
//! [`TannerGraph`]: topology::TannerGraph
//! [`WeightedTannerGraph`]: topology::WeightedTannerGraph
//! [`Bits`]: weight::Bits
//! [`Lanes`]: weight::Lanes
//! [`Unit`]: weight::Unit
//! [`Weighted`]: weight::Weighted
//! [`PeelAction`]: weight::PeelAction
//! [`Constant`]: degree::Constant
//! [`Cumulative`]: degree::Cumulative
//! [`RobustSoliton`]: degree::RobustSoliton
//! [`SplitMix64`]: generate::SplitMix64
//! [`distinct_offsets`]: generate::distinct_offsets
//! [`sample_nonzero`]: generate::sample_nonzero
//! [`Peeler`]: peel::Peeler
//! [`VariableSet`]: peel::VariableSet

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod error;
mod id;
mod index;

pub mod degree;
pub mod generate;
pub mod peel;
#[cfg(feature = "residual")]
#[cfg_attr(docsrs, doc(cfg(feature = "residual")))]
pub mod residual;
pub mod topology;
pub mod weight;

#[cfg(feature = "internals")]
#[cfg_attr(docsrs, doc(cfg(feature = "internals")))]
#[allow(missing_docs, missing_debug_implementations)]
pub mod internals;

pub use error::GraphError;
pub use id::{CheckId, EdgeId, VarId};
