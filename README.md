> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# fgraph — Factor Graph

Finite-field Tanner graphs, wire-deterministic check-neighbor generators,
sparse check/syndrome evaluation, and online streaming peeling.

`fgraph` owns ordered discrete bipartite incidence structures over finite
fields and the shrinking residual graph produced as variables become known:

- **Static bidirectional Tanner graphs (`fgraph::topology`):** Resident two-CSR
  `TannerGraph` and `WeightedTannerGraph<F>` (requiring only `F: fgf::Field`)
  with canonical check-row edge numbering, validated CSR construction,
  weight-stripping projection, and zero-allocation sparse syndrome evaluation.
- **Orthogonal payload and coefficient model (`fgraph::weight`):** Sealed
  `Payload` (`Bits`, `Lanes<F>`) and `Coefficient` (`Unit` ZST, `Weighted<F>`)
  types paired via `PeelAction<P>`. Invalid pairs fail to compile.
- **Wire-deterministic degree distributions (`fgraph::degree`):** Integer-only
  `Constant`, `Cumulative`, and fixed-point `RobustSoliton` distributions.
- **Deterministic edge generation (`fgraph::generate`):** `SplitMix64`,
  unbiased `distinct_offsets` and `sample_nonzero`, fixed/windowed uniform and
  weighted generators, and `ExplicitMatrix`.
- **Online streaming peeling (`fgraph::peel`):** `Peeler<P, W = Unit>` with
  correct subtraction folding over binary and odd-characteristic fields,
  inconsistency detection on empty rows, buffer pooling, explicit monotone
  retirement, and bounded `VariableSet`.
- **Optional residual bridge (`fgraph::residual`):** Default-off adapter
  exposing stalled rows to `gfm::hybrid::Hybrid` via `SparseEquationSource`.

Field arithmetic and SIMD kernels come from
[`fgf`](https://github.com/nanithefkuc/fgf), and sparse-to-dense elimination
comes from [`gfm`](https://github.com/nanithefkuc/gfm). The crate root carries
`#![forbid(unsafe_code)]` and builds under `#![no_std]` with `alloc`.

## Installation

The minimum supported Rust version is `1.93` (edition `2024`).

```toml
[dependencies]
fgraph = "=0.1.0"
fgf = "=4.5.0"
```

### Features

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Runtime CPU detection and caches in `fgf` (and `gfm` when `residual` is enabled) |
| `simd` | Yes | Implies `std`; enables runtime-dispatched SIMD kernels |
| `simd512` | No | Implies `simd`; opts into AVX-512 kernels on capable `x86_64` hosts |
| `residual` | No | Enables `fgraph::residual` and optional `gfm` dependency |
| `internals` | No | Visibility-only unstable internals; no stability guarantees |

## Modules

| Module | Contents |
| --- | --- |
| `fgraph` | `VarId`, `CheckId`, `EdgeId`, `GraphError` |
| `fgraph::weight` | `Payload` (`Bits`, `Lanes<F>`), `Coefficient` (`Unit`, `Weighted<F>`), `PeelAction<P>` |
| `fgraph::topology` | `TannerGraph`, `WeightedTannerGraph<F>`, `BuildScratch`, `Edges`, sparse syndrome evaluation |
| `fgraph::degree` | `DegreeDistribution`, `Constant`, `Cumulative`, `RobustSoliton` |
| `fgraph::generate` | `NeighborGen`, `NeighborBuf`, `SplitMix64`, `seed_for`, `distinct_offsets`, `sample_nonzero`, uniform/weighted generators, `ExplicitMatrix` |
| `fgraph::peel` | `Peeler`, `PoolConfig`, `StalledRow`, `VariableState`, `VariableSet`, `Membership` |
| `fgraph::residual` | *(feature `residual`)* `ResidualScratch`, `ResidualView`, `learn_determined`, `learn_determined_from` |

## Determinism

Check symbols travel without their graph: both peers regenerate the identical
edge set from the check id and parameters alone. The PRNG, sampling algorithms,
and draw order are wire properties pinned by fixtures under `tests/data/`.

```rust
use fgraph::generate::{SplitMix64, distinct_offsets, seed_for};

const DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;

let mut edges = [0u32; 3];
let mut rng = SplitMix64::new(seed_for(42, DOMAIN));
distinct_offsets(&mut rng, 64, &mut edges)?;

let mut peer = [0u32; 3];
let mut peer_rng = SplitMix64::new(seed_for(42, DOMAIN));
distinct_offsets(&mut peer_rng, 64, &mut peer)?;
assert_eq!(edges, peer);
# Ok::<(), fgraph::GraphError>(())
```

## Benchmarks

See [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark surfaces and measurement
methodology.

## License

MIT.
