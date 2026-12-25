# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.2] - 2026-12-25

### Added

- Optional precomputed `O(1)` edge-to-check lookup index on `TannerGraph` and
  forwarding methods on `WeightedTannerGraph<F>`: `with_edge_check_index`,
  `precompute_edge_checks`, `has_edge_check_index`, `edge_checks_into`, and
  `variable_checks_into`. `TannerGraph::edge_check` uses the index when present
  and falls back to binary search otherwise; `rebuild_from_generator` preserves
  whether the index is enabled, and `PartialEq`/`Eq` ignore the derived index
  cache.
- Added `topology/edge_check_traversal/{default,precomputed}` benchmarks at
  `648x324` and `4096x2048` in `benches/graph.rs`.
  [#11](https://github.com/nanithefkuc/fgraph/issues/11).

## [0.1.1] - 2026-12-21

### Changed

- Relaxed `fgf`, `gfm`, and `criterion` dependency constraints from exact `=`
  pins to SemVer caret floors (`4.5.0`, `2.2.3`, and `0.8`) for single-copy
  Cargo unification (`U4`).
- Optimized `TannerGraph::syndrome_hard` and `TannerGraph::is_codeword_hard`
  with hoisted parity masking and unrolled row accumulation while keeping
  early exit intact (`#7`).
- Replaced per-symbol, per-edge-row, and per-adjacency-list `Vec` allocations
  in `Peeler` with flat contiguous slabs and intrusive wait lists, and batched
  slab-resident known-neighbor folding in `push_check` via `fgf` gather
  operations (`#7`).
- Eliminated redundant destination zero-fills in `eval_bits_row`,
  `eval_unit_lanes_row`, and `eval_weighted_lanes_row` by initializing from the
  first variable or `mul_into_gather*` chunk (`#7`).
- Replaced the quadratic duplicate scan in `sample_distinct` with a bounded
  open-addressed table while preserving exact Floyd `k`-of-`n` draw order and
  outputs (`#7`).
- Added a single-pass strictly-ascending fast path in `TannerGraph::from_csr`
  and `WeightedTannerGraph::from_csr` preserving exact validation error order
  (`#7`).

## [0.1.0] - 2026-12-14

### Added

- Renamed crate to `fgraph` with a closed 7-module canonical layout:
  `topology`, `weight`, `degree`, `generate`, `peel`, `residual` (opt-in), and
  `internals` (visibility-only), with root exports `VarId`, `CheckId`, `EdgeId`,
  and `GraphError`.
- Orthogonal sealed `weight::Payload` (`Bits`, `Lanes<F>`) and
  `weight::Coefficient` (`Unit`, `Weighted<F>`) paired through `PeelAction<P>`,
  supporting zero-sized unit weights over both GF(2) and odd-characteristic
  fields.
- Resident bidirectional two-CSR `topology::TannerGraph` and
  `topology::WeightedTannerGraph<F>` (requiring only `F: fgf::Field`), with
  validated CSR construction, single-pass generator materialization,
  weight-stripping projection, and zero-allocation sparse check/syndrome
  evaluation.
- Unbiased field-general weight sampler `generate::sample_nonzero<F: Field>`
  via masked rejection over `1..F::ORDER` and `FieldElem::from_index`.
- Bounded `peel::VariableSet` wrapping dense bitmap storage keyed by `VarId`.
- Opt-in `residual` feature exposing `ResidualScratch`, `ResidualView`
  (`gfm::hybrid::SparseEquationSource`), `learn_determined`, and
  `learn_determined_from`.

### Changed

- Pinned `fgf = "=4.5.0"` and optional `gfm = "=2.2.3"`; raised MSRV to `1.93`.
- Made `Ring<T>` crate-private.

### Fixed

- Odd-characteristic peeling fold sign: folding a known variable out of a check
  now subtracts (`sub_assign` / `mul_sub`) rather than adding.
- Replaced the `Gf8` witness hack for GF(2) XOR with `fgf::ops::bits::xor_assign`.
- Empty-support check rows now verify zero reduced RHS and report
  `GraphError::InconsistentCheck` on `0 = nonzero`.
- External `NeighborGen` outputs are now validated in release builds while
  built-in generators retain a crate-private trusted fast path.
- Restricted `Bits` residual bridging strictly to 1-byte `BinaryField` carriers
  with a compile-time `const` assertion.

### Removed

- Deleted duplicated dense residual elimination (`ResidualBuilder`, `Solver`,
  `DenseRow`, `Row`, `RowSink`, `Report`, `System`, `DenseRows`, `Resolver`,
  and `SolveError`) in favor of the thin `gfm::hybrid` adapter.
- Removed `Rfc5053Triple` and its RFC 5053 fixtures (belongs in a codec crate).
