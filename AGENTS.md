# AGENTS.md — `fgraph`

Crate-local authority for `fgraph` (Layer 1: ordered discrete bipartite
incidence structures over finite fields, deterministic generators, sparse check
evaluation, and online streaming peeling).

## Feature Matrix & Commands

- MSRV: Rust `1.93`, edition `2024`, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.
- Features:
  - `default = ["std", "simd"]`
  - `std` — forwards to `fgf/std` and `gfm?/std`.
  - `simd` — implies `std`, forwards to `fgf/simd` and `gfm?/simd`.
  - `simd512` — implies `simd`, forwards to `fgf/simd512` and `gfm?/simd512`.
  - `residual` *(default-off)* — enables optional `gfm` dependency and `fgraph::residual`.
  - `internals` — visibility-only (`src/internals.rs`), activates no dependencies.
- Validation: `just validate` (`lint`, `doc`, `features`, `coverage`, `cross`).

## Closed Public Module Set (`A1`)

Every stable item has one canonical path; do not add duplicate root re-exports.

| Path | Owned Surface |
| --- | --- |
| `fgraph` (root) | `VarId`, `CheckId`, `EdgeId`, `GraphError` |
| `fgraph::weight` | Sealed `Payload` (`Bits`, `Lanes<F>`), sealed `Coefficient` (`Unit`, `Weighted<F>`), sealed `PeelAction<P>` |
| `fgraph::topology` | `TannerGraph`, `WeightedTannerGraph<F>`, `BuildScratch<W>`, `Edges<'a, W>`, sparse check & syndrome evaluation |
| `fgraph::degree` | Open `DegreeDistribution`, `Constant`, `Cumulative`, `RobustSoliton` |
| `fgraph::generate` | Open `NeighborGen`, `NeighborBuf<W>`, `SplitMix64`, `seed_for`, `distinct_offsets`, `distinct_offsets_seeded`, `sample_nonzero`, `Uniform`, `WindowedUniform`, `WeightedUniform`, `WeightedWindowedUniform`, `ExplicitMatrix` |
| `fgraph::peel` | `Peeler<P, W = Unit>`, `PoolConfig`, `StalledRow<'a, W>`, `VariableState<'a>`, `VariableSet`, `Membership` |
| `fgraph::residual` | *(feature `residual`)* `ResidualScratch<W>`, `ResidualView<'a, P, W>`, `ResidualWeight`, `ResidualBridge`, `learn_determined`, `learn_determined_from` |
| `fgraph::internals` | *(feature `internals`)* Single visibility-only facade (`src/internals.rs`) |

## Error Classification (`A3`)

| Category | Mechanism | Operations |
| --- | --- | --- |
| Type-constant invariants (`E1`) | Compile-time `const` assertion / sealed traits | Invalid `(Payload, Coefficient)` pairs; `Bits` residual carrier with `F::BYTES != 1`; `F::ORDER < 2` |
| Hot-path contract violations (`E3`) | Panic (`#[track_caller]`) | `TannerGraph` / `WeightedTannerGraph` syndrome & check-eval buffer/index mismatches; `NeighborBuf::fill_from_offsets` out-of-range `count`; unsorted slice passed to `Peeler::residual_for_columns`; mismatched `learn_determined*` output dimensions |
| Configuration, ingestion & data outcomes (`E4`) | `Result<_, GraphError>` / `Option<_>` | Degree/generator/CSR/`Edges`/`TannerGraph` constructors; `NeighborGen::neighbors` out-of-range check; `Peeler` capacity, retirement, alignment, and `InconsistentCheck`; `residual_into` unknown variable or `u32` column overflow; `Weighted::new(ZERO) -> None` |

## Crate-Local Invariants

- **Vocabulary:** Graph-theoretic (`variable` / `check` / `edge`), never codec-specific (`source` / `repair`).
- **Wire determinism:** `SplitMix64`, `distinct_offsets`, `sample_nonzero`, `RobustSoliton`, and built-in generators are wire-pinned. Never alter existing fixtures in `tests/data/`. A point-mass `DegreeDistribution` MUST consume zero RNG state. `NeighborGen::neighbors` MUST leave `out` cleared on error.
- **External generator validation:** `NeighborBuf` tracks crate-private trust; external `NeighborGen` outputs are always validated in release builds.
- **Odd-characteristic peeling sign:** Folding a known variable out of $\sum w_j x_j = b$ MUST subtract ($b \leftarrow b - w_i x_i$). Empty-support checks MUST verify zero reduced RHS via `Payload::is_zero` and return `GraphError::InconsistentCheck` when non-zero.
- **Retirement & spans:** `Retired` is never collapsed into `Vacant`. Dense index spans reject out-of-span inputs without mutating state; nothing is implicitly evicted.
- **Allocation proof (`A4`):** Extend `tests/zero_alloc.rs` whenever adding a steady-state hot path.
- **Code layout:** `lib.rs` and `mod.rs` hold declarations and docs only (no `impl` blocks or function bodies). Every `GraphError` variant must be constructed by library code.
