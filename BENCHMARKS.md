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
| Crate | `fgraph` `0.1.0` (`fgf = "=4.5.0"`, `gfm = "=2.2.3"`), features `std,simd,simd512,residual` |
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
| `512 x 256` | 5.36 / 9.55 | 9.95 / 21.5 | 34.0 / 60.6 | 47.7 / 80.7 |
| `4096 x 2048` | 49.6 / 98.0 | 84.4 / 169 | 316 / 559 | 447 / 742 |
| `16384 x 8192` | 245 / 500 | 334 / 705 | 1270 / 2190 | 1780 / 2890 |

`fgraph`, `ldpc-toolbox`, and `aff3ct` construct bidirectional check-and-variable incidence structures; `sprs` (`TriMat::to_csr`) constructs a one-directional check CSR only.

### Binary Codeword Check (`µs/op`)

All-zero valid codeword so every library scans all `M` checks and all `6M` edges without early exit.

| Geometry (`N x M`) | `fgraph` (`µs/op`) | `aff3ct` (`µs/op`) | `ldpc-toolbox` (`µs/op`) | `sprs` (`µs/op`) |
| --- | ---: | ---: | ---: | ---: |
| `512 x 256` | 0.669 / 1.46 | 0.617 / 1.29 | 0.617 / 1.40 | 0.667 / 1.43† |
| `4096 x 2048` | 5.27 / 11.6 | 4.88 / 10.8 | 4.88 / 11.7 | 5.26† / 11.4† |
| `16384 x 8192` | 21.0 / 46.2 | 20.9 / 44.0 | 23.6 / 52.2 | 21.0† / 45.7† |

### Full Binary Syndrome (`µs/op`)

Deterministic non-codeword vector producing the full `M`-byte binary parity vector.

| Geometry (`N x M`) | `fgraph` (`µs/op`) | `aff3ct` (`µs/op`) | `sprs` (`µs/op`) | `ldpc-toolbox` (`µs/op`) |
| --- | ---: | ---: | ---: | ---: |
| `512 x 256` | 0.563 / 1.13 | 0.504 / 0.934 | 0.545 / 1.13 | 0.623† / 1.23 |
| `4096 x 2048` | 4.45 / 8.92 | 4.21 / 8.53 | 4.40 / 8.94 | 5.27† / 10.3 |
| `16384 x 8192` | 17.8 / 35.6 | 18.6 / 35.6 | 17.5 / 35.7 | 25.0 / 46.6 |

## Streaming Binary Peeling

### Identical-Edge Peeling Cascade

Both `fgraph::peel::Peeler<Bits>` and `fountain_engine::Decoder` (pure BP peeling, `max_inactive_num = 0`, execute-only `SlabDataOperator`) ingest the exact same deterministic `M`-check edge stream and recover all `K` source symbols byte-for-byte. `fgraph (fresh)` allocates a fresh `Peeler` per block (matching `fountain_engine`); `fgraph (pooled)` reuses one `Peeler` across blocks via `retire_below` and `retire_check`.

| `K` | Symbol (B) | Checks (`M`) | `fgraph` pooled (`µs/op`) | `fgraph` fresh (`µs/op`) | `fountain_engine` (`µs/op`) | `fgraph` pooled (`GiB/s`) | `fgraph` fresh (`GiB/s`) | `fountain_engine` (`GiB/s`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 64 | 97 | 12.9 / 24.0 | 20.7 / 38.8 | 34.3 / 66.3 | 0.295 / 0.159 | 0.184 / 0.0984 | 0.111 / 0.0575 |
| 64 | 1024 | 97 | 25.1 / 48.8 | 33.7 / 64.2 | 49.8 / 90.8 | 2.43 / 1.25 | 1.81 / 0.951 | 1.23 / 0.672 |
| 256 | 64 | 305 | 94.3 / 168 | 136 / 239 | 161 / 309 | 0.162 / 0.0906 | 0.112 / 0.0639 | 0.0947 / 0.0495 |
| 256 | 1024 | 305 | 144 / 254 | 183 / 326 | 236 / 431 | 1.69 / 0.960 | 1.33 / 0.749 | 1.03 / 0.566 |

### End-to-End Native LT Block Decode

Each library decodes pre-encoded droplets generated by its own native LT code (`1024 B` symbols, fresh decoder per block) until full byte-for-byte recovery, including neighbor regeneration inside the timed decode path.

| `K` | Symbol (B) | `fgraph` fresh (`µs/op`) | `fountain_engine` (`µs/op`) | `fountaincode` (`µs/op`) | `fgraph` fresh (`GiB/s`) | `fountain_engine` (`GiB/s`) | `fountaincode` (`GiB/s`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1024 | 34.9 / 70.3 | 47.1 / 84.2 | 504 / 947 | 1.75 / 0.868 | 1.30 / 0.725 | 0.121 / 0.0645 |
| 256 | 1024 | 194 / 345 | 246 / 448 | 2770† / 4950 | 1.26 / 0.708 | 0.994 / 0.545 | 0.0882† / 0.0493 |

Droplet counts to full recovery (`M`):
- `K = 64`: `fgraph` (`RobustSoliton`, `c = 0.1, delta = 0.5`) = `97`; `fountain_engine` (`DeterministicLTCode`, `c = 0.1, delta = 0.5`) = `82`; `fountaincode` (`IdealSoliton`, OS-seeded) = median `80–85` across 11 verification trials (range `68–248`).
- `K = 256`: `fgraph` = `305`; `fountain_engine` = `337`; `fountaincode` = median `354–378` across 11 verification trials (range `284–614`).

## `fgraph` Self-Baselines (No Direct Permissive Competitor)

No direct non-copyleft competitor was found for deterministic windowed non-binary neighbor generation, streaming finite-field peeling over `GF(2^8)` and prime fields (`Mersenne31`), weighted two-CSR slab evaluation, or stalled-residual handoff into dense/hybrid elimination.

### Neighbor Generation (`ns/op`)

`WindowedUniform` and `WeightedWindowedUniform` over a 4096-variable sliding window, reusing one `NeighborBuf`.

| Generator | Degree | Time (`ns/op`) |
| --- | ---: | ---: |
| `WindowedUniform` (`Unit`) | 3 | 10.4 / 18.6 |
| `WindowedUniform` (`Unit`) | 8 | 26.4 / 42.1 |
| `WindowedUniform` (`Unit`) | 32 | 126 / 214 |
| `WeightedWindowedUniform<Gf8>` | 8 | 35.5 / 63.8 |
| `WeightedWindowedUniform<Mersenne31>` | 8 | 32.2 / 64.0 |

### 256-Hop Peeling Cascade (`1024 B` symbols)

Pooled `Peeler` resolving a 256-hop chain (257 variables, `257 KiB` total) plus monotone retirement.

| Peeler Domain & Coefficient | Time (`µs/op`) | Throughput (`GiB/s`) |
| --- | ---: | ---: |
| `Peeler<Bits, Unit>` | 21.9 / 42.0 | 11.2 / 5.83 |
| `Peeler<Lanes<Gf8>, Weighted<Gf8>>` | 24.5 / 47.0 | 10.0 / 5.22 |
| `Peeler<Lanes<Mersenne31>, Weighted<Mersenne31>>` | 80.3 / 135 | 3.05 / 1.82 |

### Static Tanner Slab Evaluation (`512 x 256`, `d_c = 6`, `1024 B` symbols)

Full check-slab evaluation (`256 KiB` output across 1536 edges).

| Evaluator | Time (`µs/op`) | Throughput (`GiB/s`) |
| --- | ---: | ---: |
| `TannerGraph::eval_all_bits` | 24.5† / 40.9 | 9.96† / 5.97 |
| `WeightedTannerGraph<Gf8>::eval_all_lanes` | 29.8† / 44.5 | 8.20† / 5.48 |
| `WeightedTannerGraph<Mersenne31>::eval_all_lanes` | 683 / 1120 | 0.358 / 0.218 |

### Stalled Residual Handoff (`residual` feature)

Pre-stalled `Peeler<Bits>` (`K = 256`, 32 unknown variables, 48 stalled binary rows, `1024 B` symbols): `residual_into` snapshot, `gfm::hybrid::Hybrid<Gf8>` solve, and `learn_determined`.

| Workload | Time (`µs/op`) | Throughput (`GiB/s`) |
| --- | ---: | ---: |
| `Peeler<Bits>` → `ResidualView` → `Hybrid<Gf8>` → `learn_determined` | 30.5 / 61.3 | 1.00 / 0.498 |

## Unstable Cells

Cells marked `†` showed `> 10%` relative spread `(max - min) / median` across the three `pub-1`..`pub-3` runs:

| Benchmark | Host | Runs (`µs/op`) | Spread | Note |
| --- | --- | --- | ---: | --- |
| `topology_codeword/512x256/sprs` | Willow Cove | 1.43, 1.43, 1.82 | 27.5% | Single slow run; median sits at the two-run cluster |
| `topology_codeword/4096x2048/sprs` | Golden Cove / Willow Cove | 6.10, 5.26, 5.26 / 11.4, 11.4, 14.1 | 15.9% / 23.1% | Single slow run per host; median sits at the two-run cluster |
| `topology_codeword/16384x8192/sprs` | Golden Cove / Willow Cove | 23.6, 21.0, 21.0 / 56.5, 45.7, 45.6 | 12.2% / 23.8% | Single slow run per host; median sits at the two-run cluster |
| `topology_syndrome/512x256/ldpc_toolbox` | Golden Cove | 0.771, 0.597, 0.623 | 27.9% | Pointer-chasing `Vec<Vec<usize>>` allocation layout sensitivity |
| `topology_syndrome/4096x2048/ldpc_toolbox` | Golden Cove | 5.84, 4.92, 5.27 | 17.6% | Pointer-chasing `Vec<Vec<usize>>` allocation layout sensitivity |
| `lt_decode/k256_s1024/fountaincode` | Golden Cove | 2769, 3055, 2740 | 11.3% | `fountaincode::Encoder::new` is OS-seeded with Ideal Soliton |
| `native_eval_all/bits/512x256_d6_s1024` | Golden Cove | 20.5, 25.8, 24.5 | 21.6% | Working-set slab alignment across process invocations |
| `native_eval_all/weighted_gf8/512x256_d6_s1024` | Golden Cove | 25.4, 29.8, 30.5 | 17.0% | Working-set slab alignment across process invocations |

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
