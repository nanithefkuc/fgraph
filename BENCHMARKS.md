# Benchmarks

## How to Read These Results

- Host order: `Golden Cove / Willow Cove` (`-` means not measured). Each cell reports independent per-host medians, not paired ratios.
- Direction: higher `GiB/s` is better; lower `µs/op` and `ns/op` are better.
- Native best tier: each host runs its runtime-dispatched native `fgf` backend (`V3GfniCrypto` for `GF(2^8)` and `V3` for `Mersenne31` on Golden Cove; `V4x` on Willow Cove).
- Byte accounting: bulk throughput (`GiB/s`, `1 GiB = 2^30` bytes) divides decoded source bytes (`K * symbol_len`) for peeling/LT decode, evaluated check bytes (`M * symbol_len`) for `eval_all`, or solved unknown bytes (`32 * 1024`) for residual handoff by the median wall-clock duration.
- Precision: three significant figures, aggregated as the median of three independent Criterion baseline medians (`pub-1`..`pub-3`).

## Hosts & Provenance

| Host | CPU | Native Tier (`fgf`) | OS | Rust | C++ Compiler | Pinned Core |
| --- | --- | --- | --- | --- | --- | --- |
| Golden Cove | Intel Core i7-12700K | `V3GfniCrypto` (`Gf8`) / `V3` (`Mersenne31`) | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 | CPU 8 (isolated) |
| Willow Cove | Intel Core i5-1135G7 | `V4x` (`Gf8`, `Mersenne31`) | Arch Linux, Linux 7.2.7-arch1-1 | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 | CPU 3 (isolated) |

| Setting | Value |
| --- | --- |
| Crate | `fgraph` `0.1.0` (`fgf = "4.5.0"`, `gfm = "2.2.3"`), features `std,simd,simd512,residual` |
| Harness | Standalone unpublished package `benches/compare/`, Criterion `0.8.2` |
| Build profile | `bench` (`lto = "thin"`, `codegen-units = 1`, no custom `RUSTFLAGS`; AFF3CT C++ built with `-O3 -std=c++17`) |
| Execution | Single-threaded (`RAYON_NUM_THREADS=1`), exclusive host benchmark lock, isolated core pin, ASLR disabled (`setarch -R`) |
| Sampling | 20 samples/case/run, 500 ms warm-up, 1500 ms measurement window, 3 runs (`pub-1`..`pub-3`) |
| Correctness gate | `verify_all()` confirms identical boolean/syndrome/byte-for-byte decoded outputs across every competitor before timing |

### Permissive Competitors

| Library | Version / Pin | License | Entry Points Measured |
| --- | --- | --- | --- |
| `aff3ct` | `v4.8.0` (`0b10f5cc8931c4b8deacdeade303a6bc522260bf`) | MIT | `Sparse_matrix::add_connection`, `LDPC_syndrome::check_hard`, row-wise hard syndrome |
| `ldpc-toolbox` | `0.12.0` | MIT OR Apache-2.0 | `SparseMatrix::insert_row`, `iter_row` codeword check and hard syndrome |
| `sprs` | `0.11.6` (`default-features = false`) | MIT OR Apache-2.0 | `TriMat::to_csr`, `CsMat::outer_iterator` codeword check and hard syndrome |
| `fountain_engine` + `fountain_scheme` + `fountain_operators` | `2.3.0` | MIT | `Decoder::new_with_operator_execute_only` + `SlabDataOperator`, `DeterministicLTCode::new_from_robust_soliton` |
| `fountaincode` | `0.0.8` | MIT/Apache-2.0 | `ltcode::{Encoder, Decoder::catch}` (`EncoderType::Random`) |

## Static Tanner Graph Construction & Binary Checks

Regular `d_c = 6` bipartite graphs (`N` variables, `M` checks, `E = 6M` edges) materialized from identical CSR `(check_offsets, check_vars)` inputs.

### Graph Construction (`µs/op`)

| Geometry (`N x M`) | `fgraph` (`µs/op`) | `sprs` (`µs/op`) | `ldpc-toolbox` (`µs/op`) | `aff3ct` (`µs/op`) |
| --- | ---: | ---: | ---: | ---: |
| `512 x 256` | 3.05† / 5.00 | 9.95 / 21.5 | 34.0 / 60.6 | 47.7 / 80.7 |
| `4096 x 2048` | 33.4 / 62.2 | 84.4 / 169 | 316 / 559 | 447 / 742 |
| `16384 x 8192` | 179 / 365 | 334 / 705 | 1270 / 2190 | 1780 / 2890 |

`fgraph`, `ldpc-toolbox`, and `aff3ct` construct bidirectional check-and-variable incidence structures; `sprs` (`TriMat::to_csr`) constructs a one-directional check CSR only.

### Binary Codeword Check (`µs/op`)

All-zero valid codeword so every library scans all `M` checks and all `6M` edges without early exit.

| Geometry (`N x M`) | `fgraph` (`µs/op`) | `aff3ct` (`µs/op`) | `ldpc-toolbox` (`µs/op`) | `sprs` (`µs/op`) |
| --- | ---: | ---: | ---: | ---: |
| `512 x 256` | 0.503 / 0.915 | 0.617 / 1.29 | 0.617 / 1.40 | 0.667 / 1.43† |
| `4096 x 2048` | 3.99 / 7.27 | 4.88 / 10.8 | 4.88 / 11.7 | 5.26† / 11.4† |
| `16384 x 8192` | 15.9 / 29.0 | 20.9 / 44.0 | 23.6 / 52.2 | 21.0† / 45.7† |

### Full Binary Syndrome (`µs/op`)

Deterministic non-codeword vector producing the full `M`-byte binary parity vector.

| Geometry (`N x M`) | `fgraph` (`µs/op`) | `aff3ct` (`µs/op`) | `sprs` (`µs/op`) | `ldpc-toolbox` (`µs/op`) |
| --- | ---: | ---: | ---: | ---: |
| `512 x 256` | 0.481 / 0.938 | 0.504 / 0.934 | 0.545 / 1.13 | 0.623† / 1.23 |
| `4096 x 2048` | 3.77 / 7.40 | 4.21 / 8.53 | 4.40 / 8.94 | 5.27† / 10.3 |
| `16384 x 8192` | 15.1 / 29.5 | 18.6 / 35.6 | 17.5 / 35.7 | 25.0 / 46.6 |

## Streaming Binary Peeling

### Identical-Edge Peeling Cascade

Both `fgraph::peel::Peeler<Bits>` and `fountain_engine::Decoder` (pure BP peeling, `max_inactive_num = 0`, execute-only `SlabDataOperator`) ingest the exact same deterministic `M`-check edge stream and recover all `K` source symbols byte-for-byte. `fgraph (fresh)` allocates a fresh `Peeler` per block (matching `fountain_engine`); `fgraph (pooled)` reuses one `Peeler` across blocks via `retire_below` and `retire_check`.

| `K` | Symbol (B) | Checks (`M`) | `fgraph` pooled (`µs/op`) | `fgraph` fresh (`µs/op`) | `fountain_engine` (`µs/op`) | `fgraph` pooled (`GiB/s`) | `fgraph` fresh (`GiB/s`) | `fountain_engine` (`GiB/s`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 64 | 97 | 15.8 / 29.1† | 14.0 / 27.1 | 34.3 / 66.3 | 0.241 / 0.131† | 0.273 / 0.141 | 0.111 / 0.0575 |
| 64 | 1024 | 97 | 23.1 / 42.2 | 23.1 / 42.4 | 49.8 / 90.8 | 2.64 / 1.45 | 2.64 / 1.44 | 1.23 / 0.672 |
| 256 | 64 | 305 | 102 / 173 | 98.6 / 203† | 161 / 309 | 0.149 / 0.0880 | 0.155 / 0.0753† | 0.0947 / 0.0495 |
| 256 | 1024 | 305 | 130 / 227 | 130 / 235 | 236 / 431 | 1.87 / 1.07 | 1.88 / 1.04 | 1.03 / 0.566 |

### End-to-End Native LT Block Decode

Each library decodes pre-encoded droplets generated by its own native LT code (`1024 B` symbols, fresh decoder per block) until full byte-for-byte recovery, including neighbor regeneration inside the timed decode path.

| `K` | Symbol (B) | `fgraph` fresh (`µs/op`) | `fountain_engine` (`µs/op`) | `fountaincode` (`µs/op`) | `fgraph` fresh (`GiB/s`) | `fountain_engine` (`GiB/s`) | `fountaincode` (`GiB/s`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1024 | 24.5 / 47.1 | 47.1 / 84.2 | 504 / 947 | 2.49 / 1.30 | 1.30 / 0.725 | 0.121 / 0.0645 |
| 256 | 1024 | 130 / 240 | 246 / 448 | 2770† / 4950 | 1.88 / 1.02 | 0.994 / 0.545 | 0.0882† / 0.0493 |

Droplet counts to full recovery (`M`):
- `K = 64`: `fgraph` (`RobustSoliton`, `c = 0.1, delta = 0.5`) = `97`; `fountain_engine` (`DeterministicLTCode`, `c = 0.1, delta = 0.5`) = `82`; `fountaincode` (`IdealSoliton`, OS-seeded) = median `80–85` across 11 verification trials (range `68–248`).
- `K = 256`: `fgraph` = `305`; `fountain_engine` = `337`; `fountaincode` = median `354–378` across 11 verification trials (range `284–614`).

## `fgraph` Self-Baselines (No Direct Permissive Competitor)

No direct non-copyleft competitor was found for deterministic windowed non-binary neighbor generation, streaming finite-field peeling over `GF(2^8)` and prime fields (`Mersenne31`), weighted two-CSR slab evaluation, or stalled-residual handoff into dense/hybrid elimination.

### Neighbor Generation (`ns/op`)

`WindowedUniform` and `WeightedWindowedUniform` over a 4096-variable sliding window, reusing one `NeighborBuf`.

| Generator | Degree | Time (`ns/op`) |
| --- | ---: | ---: |
| `WindowedUniform` (`Unit`) | 3 | 10.0 / 18.2 |
| `WindowedUniform` (`Unit`) | 8 | 22.1 / 42.0 |
| `WindowedUniform` (`Unit`) | 32 | 122 / 210 |
| `WeightedWindowedUniform<Gf8>` | 8 | 31.3 / 63.4 |
| `WeightedWindowedUniform<Mersenne31>` | 8 | 31.5 / 64.7 |

### 256-Hop Peeling Cascade (`1024 B` symbols)

Pooled `Peeler` resolving a 256-hop chain (257 variables, `257 KiB` total) plus monotone retirement.

| Peeler Domain & Coefficient | Time (`µs/op`) | Throughput (`GiB/s`) |
| --- | ---: | ---: |
| `Peeler<Bits, Unit>` | 19.4 / 37.6 | 12.7 / 6.53 |
| `Peeler<Lanes<Gf8>, Weighted<Gf8>>` | 21.2 / 43.1 | 11.5 / 5.69 |
| `Peeler<Lanes<Mersenne31>, Weighted<Mersenne31>>` | 75.3 / 130 | 3.26 / 1.89 |

### Static Tanner Slab Evaluation (`512 x 256`, `d_c = 6`, `1024 B` symbols)

Full check-slab evaluation (`256 KiB` output across 1536 edges).

| Evaluator | Time (`µs/op`) | Throughput (`GiB/s`) |
| --- | ---: | ---: |
| `TannerGraph::eval_all_bits` | 24.4† / 40.1 | 10.0† / 6.08 |
| `WeightedTannerGraph<Gf8>::eval_all_lanes` | 28.7† / 39.1 | 8.52† / 6.24 |
| `WeightedTannerGraph<Mersenne31>::eval_all_lanes` | 69.1 / 77.2 | 3.53 / 3.16 |

### Stalled Residual Handoff (`residual` feature)

Pre-stalled `Peeler<Bits>` (`K = 256`, 32 unknown variables, 48 stalled binary rows, `1024 B` symbols): `residual_into` snapshot, `gfm::hybrid::Hybrid<Gf8>` solve, and `learn_determined`.

| Workload | Time (`µs/op`) | Throughput (`GiB/s`) |
| --- | ---: | ---: |
| `Peeler<Bits>` → `ResidualView` → `Hybrid<Gf8>` → `learn_determined` | 22.1† / 40.2 | 1.38† / 0.760 |

## Unstable Cells

Cells marked `†` showed `> 10%` relative spread `(max - min) / median` across the three runs:

| Benchmark | Host | Runs (`µs/op`) | Spread | Note |
| --- | --- | --- | ---: | --- |
| `topology_build/512x256/fgraph` | Golden Cove | 3.03, 3.35, 3.05 | 10.5% | Single slow run; median sits at the two-run cluster |
| `topology_codeword/512x256/sprs` | Willow Cove | 1.43, 1.43, 1.82 | 27.5% | Single slow run; median sits at the two-run cluster |
| `topology_codeword/4096x2048/sprs` | Golden Cove / Willow Cove | 6.10, 5.26, 5.26 / 11.4, 11.4, 14.1 | 15.9% / 23.1% | Single slow run per host; median sits at the two-run cluster |
| `topology_codeword/16384x8192/sprs` | Golden Cove / Willow Cove | 23.6, 21.0, 21.0 / 56.5, 45.7, 45.6 | 12.2% / 23.8% | Single slow run per host; median sits at the two-run cluster |
| `topology_syndrome/512x256/ldpc_toolbox` | Golden Cove | 0.771, 0.597, 0.623 | 27.9% | Pointer-chasing `Vec<Vec<usize>>` allocation layout sensitivity |
| `topology_syndrome/4096x2048/ldpc_toolbox` | Golden Cove | 5.84, 4.92, 5.27 | 17.6% | Pointer-chasing `Vec<Vec<usize>>` allocation layout sensitivity |
| `peel_exact/k64_s64/fgraph_pooled` | Willow Cove | 31.9, 29.1, 28.8 | 10.7% | Single slow run; median sits at the two-run cluster |
| `peel_exact/k256_s64/fgraph_fresh` | Willow Cove | 204, 203, 169 | 17.2% | Single fast run; two runs cluster around 203 |
| `lt_decode/k256_s1024/fountaincode` | Golden Cove | 2769, 3055, 2740 | 11.3% | `fountaincode::Encoder::new` is OS-seeded with Ideal Soliton |
| `native_eval_all/bits/512x256_d6_s1024` | Golden Cove | 24.4, 20.1, 25.2 | 20.8% | Working-set slab alignment across process invocations |
| `native_eval_all/weighted_gf8/512x256_d6_s1024` | Golden Cove | 28.7, 25.0, 29.8 | 16.7% | Working-set slab alignment across process invocations |
| `native_residual/handoff_gf8/u32_r48_s1024` | Golden Cove | 22.1, 24.6, 21.8 | 12.6% | Single slow run; median sits at the two-run cluster |

## Unavailable Coverage

| Operation / Surface | Scope | Status |
| --- | --- | --- |
| `fountain_operators` AVX2 `SimdDataOperator` | `fountain_operators 2.3.0` (`simd` feature) | `-` (fails to compile upstream on `x86_64`: missing `super::portable` import in `gf_kernels/avx2.rs`) |
| `fountain-arena-operator` | Arena operator for `fountain_engine` | `-` (excluded: licensed `AGPL-3.0-only`, copyleft) |
| Non-binary / prime-field competitor peeling | `GF(2^8)`, `Mersenne31`, `WeightedTannerGraph<F>` | `-` (no direct permissive competitor found) |
| `fountaincode` identical-edge peeling | Panel 2a (`peel_exact`) | `-` (`fountaincode::ltcode::Droplet` fields are private and non-`Clone`) |
| Soft-decision belief propagation | LDPC message-passing decoders | `-` (out of scope for `fgraph` `0.1.0`) |

## Caveats & Measurement Details

- **License hygiene:** All measured competitors are permissively licensed (`MIT` or `MIT OR Apache-2.0`). `fountain-arena-operator` (`AGPL-3.0-only`) is strictly excluded.
- **AFF3CT standalone build:** `benches/compare/build.rs` checks out `aff3ct/aff3ct` at `0b10f5cc8931c4b8deacdeade303a6bc522260bf` (`v4.8.0`) into `OUT_DIR` and compiles upstream `Matrix.cpp`, `Sparse_matrix.cpp`, and header-only `LDPC_syndrome.hxx` with `g++ -O3 -std=c++17` using a minimal exception-class shim (`native/shim/streampu.hpp`) so the harness builds without CMake or StreamPU.
- **`fountain_operators` kernel:** Because `fountain_operators 2.3.0` fails to compile with `--features simd` on `x86_64` due to an upstream missing import in `gf_kernels/avx2.rs`, `fountain_engine` is measured with `fountain_operators::SlabDataOperator` (its default slab-backed portable kernel compiled at `-O3`/thin-LTO with LLVM autovectorization) in execute-only mode (no operation trace recording).
- **`fountaincode` droplet generation:** `fountaincode::ltcode::Droplet` does not implement `Clone` and `Encoder::new` seeds from the OS RNG. The benchmark pre-generates a droplet batch in Criterion's untimed `iter_batched` setup and times strictly `Decoder::new` and `Decoder::catch` until `CatchResult::Finished`.
- **Packaging isolation:** `benches/compare/` is a standalone unpublished workspace excluded from `fgraph`'s `Cargo.toml` `include` allowlist (`"/benches/*.rs"`).
- **Issue `#7` refresh:** All `fgraph` rows reflect three-round interleaved runs (`final1`..`final3`) after `#7` (`row_parity_hard`, flat-slab `Peeler` with batched `fgf` gather folding, zero-fill elimination in `eval_*_row` including `mul_into_gather*`, outlined `sample_distinct` table path for `k > 64`, and single-pass strictly-ascending `from_csr`). Competitor columns retain their prior published three-round medians; unchanged `sprs` and `fountain_engine_slab` controls were re-measured in the same session.

## Reproduction

Run on an isolated core under the target host benchmark lock from the `fgraph` crate root:

```sh
export ETALE_CORE=<cpu> RAYON_NUM_THREADS=1

# 1. Print resolved backends and verify exact output equivalence across all competitors.
taskset -c "$ETALE_CORE" cargo run --manifest-path benches/compare/Cargo.toml --release

# 2. Run three Criterion baselines with ASLR disabled.
for run in 1 2 3; do
    taskset -c "$ETALE_CORE" setarch -R \
        just bench-compare --bench compare -- --noplot --save-baseline "pub-$run"
done
```

Each reported value is the median across `pub-1`..`pub-3` of `median.point_estimate` (in nanoseconds) from `benches/compare/target/criterion/**/<baseline>/estimates.json`.

Crate-local microbenchmarks (`benches/graph.rs` and `benches/weighted.rs`) can also be run directly via `just bench --bench graph` and `just bench --bench weighted`.
