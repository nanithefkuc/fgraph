# Benchmarks

## Benchmark Surfaces

- `benches/graph.rs` — steady-state `WindowedUniform` neighbor generation,
  `Peeler::<Bits>` ingest (`push_check`) and cascading chain recovery, and
  `TannerGraph::eval_all_bits` sparse check evaluation.
- `benches/weighted.rs` — steady-state `Peeler::<Lanes<Gf8>, Weighted<Gf8>>`
  cascading chain recovery.

## Competitor Baseline

No direct non-copyleft Rust competitor covers finite-field bidirectional Tanner
graphs, wire-deterministic degree/edge generators, and online streaming peeling
over arbitrary finite fields in one crate.

## Running Reproducibly

Run Criterion benchmarks pinned to a single physical core with exclusive host
access and compare only paired before/after runs interleaved in the same
session:

```sh
cargo bench --bench graph
cargo bench --bench weighted
```
