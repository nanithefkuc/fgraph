//! Steady-state throughput of neighbor generation, peeling ingest, peeling
//! cascade, and static Tanner-graph syndrome evaluation.

use criterion::{Criterion, criterion_group, criterion_main};
use fgraph::degree::Constant;
use fgraph::generate::{NeighborBuf, NeighborGen, Uniform, WindowedUniform};
use fgraph::peel::{Peeler, PoolConfig};
use fgraph::topology::{Edges, TannerGraph};
use fgraph::weight::{Bits, Unit};
use fgraph::{CheckId, VarId};
use std::hint::black_box;
use std::num::NonZeroUsize;

const DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;
const SYMBOL_LEN: usize = 1024;

fn neighbors(c: &mut Criterion) {
    let mut group = c.benchmark_group("neighbors");
    for degree in [3u32, 8, 32] {
        let distribution = Constant::new(degree).expect("non-zero degree");
        let generator =
            WindowedUniform::new(0, 4096, distribution, DOMAIN).expect("valid window geometry");
        let mut buf: NeighborBuf<Unit> =
            NeighborBuf::with_capacity(generator.max_degree() as usize);
        generator
            .neighbors(CheckId::new(0), &mut buf)
            .expect("warms the sampling scratch");

        group.throughput(criterion::Throughput::Elements(1));
        group.bench_function(format!("windowed_uniform/d{degree}"), |b| {
            let mut id = 0u64;
            b.iter(|| {
                id += 1;
                generator
                    .neighbors(CheckId::new(id), &mut buf)
                    .expect("generates");
                black_box(buf.support());
            });
        });
    }
    group.finish();
}

fn ingest(c: &mut Criterion) {
    const DEPTH: u64 = 64;

    let mut group = c.benchmark_group("ingest");
    for degree in [3u64, 8, 32] {
        group.throughput(criterion::Throughput::Bytes(SYMBOL_LEN as u64));
        group.bench_function(format!("push_check/d{degree}"), |b| {
            let span = NonZeroUsize::new(4096).expect("non-zero span");
            let config = PoolConfig::new(span, span).with_pool_capacity(256);
            let mut peeler = Peeler::<Bits>::new(SYMBOL_LEN, config).expect("valid peeler");
            let weights = vec![Unit; degree as usize];
            let rhs = [0xA5u8; SYMBOL_LEN];
            let mut support = vec![VarId::ZERO; degree as usize];
            let mut id = 0u64;

            b.iter(|| {
                for (slot, offset) in support.iter_mut().zip(0..degree) {
                    *slot = VarId::new(id + offset);
                }
                peeler
                    .push_check(
                        CheckId::new(id),
                        Edges::new(&support, &weights).expect("valid edges"),
                        &rhs,
                    )
                    .expect("ingests");
                if id >= DEPTH {
                    peeler
                        .retire_below(VarId::new(id - DEPTH))
                        .expect("monotone retirement");
                }
                id += 1;
            });
        });
    }
    group.finish();
}

fn cascade(c: &mut Criterion) {
    let mut group = c.benchmark_group("cascade");
    for hops in [16u64, 256] {
        group.throughput(criterion::Throughput::Elements(hops + 1));
        group.bench_function(format!("chain/{hops}hops"), |b| {
            let span = NonZeroUsize::new(1024).expect("non-zero span");
            let config = PoolConfig::new(span, span).with_pool_capacity(1024);
            let mut peeler = Peeler::<Bits>::new(SYMBOL_LEN, config).expect("valid peeler");
            let rhs = [0xA5u8; SYMBOL_LEN];
            let mut recovered: Vec<VarId> = Vec::with_capacity(hops as usize + 1);
            let mut round = 0u64;

            b.iter(|| {
                let base = round * (hops + 1);
                for hop in 0..hops {
                    let support = [VarId::new(base + hop), VarId::new(base + hop + 1)];
                    peeler
                        .push_check(
                            CheckId::new(base + hop),
                            Edges::new(&support, &[Unit; 2]).expect("valid pair"),
                            &rhs,
                        )
                        .expect("ingests");
                }
                let tail = [VarId::new(base + hops)];
                peeler
                    .push_check(
                        CheckId::new(base + hops),
                        Edges::new(&tail, &[Unit; 1]).expect("valid singleton"),
                        &rhs,
                    )
                    .expect("ingests");
                recovered.clear();
                peeler.drain_recovered_into(&mut recovered);
                black_box(recovered.len());

                round += 1;
                peeler
                    .retire_below(VarId::new(round * (hops + 1)))
                    .expect("monotone retirement");
            });
        });
    }
    group.finish();
}

fn topology_syndrome(c: &mut Criterion) {
    let mut group = c.benchmark_group("topology");
    let generator = Uniform::new(512, Constant::new(6).unwrap(), DOMAIN).unwrap();
    let graph = TannerGraph::from_generator(&generator, 512, 256).unwrap();
    let symbols = vec![0x5Au8; 512 * SYMBOL_LEN];
    let mut out = vec![0u8; 256 * SYMBOL_LEN];

    group.throughput(criterion::Throughput::Bytes((256 * SYMBOL_LEN) as u64));
    group.bench_function("eval_all_bits/512x256_d6", |b| {
        b.iter(|| {
            graph.eval_all_bits(black_box(&symbols), SYMBOL_LEN, &mut out);
            black_box(out[0]);
        });
    });
    group.finish();
}

fn edge_check_traversal(c: &mut Criterion) {
    let mut group = c.benchmark_group("topology");
    for (vars, checks) in [(648u32, 324u32), (4096u32, 2048u32)] {
        let generator = Uniform::new(u64::from(vars), Constant::new(6).unwrap(), DOMAIN).unwrap();
        let default_graph =
            TannerGraph::from_generator(&generator, u64::from(vars), u64::from(checks)).unwrap();
        let precomputed_graph = default_graph.clone().with_edge_check_index();
        group.throughput(criterion::Throughput::Elements(u64::from(
            default_graph.edge_count(),
        )));

        group.bench_function(
            format!("edge_check_traversal/default/{vars}x{checks}"),
            |b| {
                b.iter(|| {
                    let mut acc = 0u64;
                    for v in 0..vars {
                        for &edge in default_graph.variable_edges(v).unwrap() {
                            acc = acc
                                .wrapping_add(u64::from(default_graph.edge_check(edge).unwrap()));
                        }
                    }
                    black_box(acc)
                });
            },
        );

        group.bench_function(
            format!("edge_check_traversal/precomputed/{vars}x{checks}"),
            |b| {
                b.iter(|| {
                    let mut acc = 0u64;
                    for v in 0..vars {
                        for &edge in precomputed_graph.variable_edges(v).unwrap() {
                            acc = acc.wrapping_add(u64::from(
                                precomputed_graph.edge_check(edge).unwrap(),
                            ));
                        }
                    }
                    black_box(acc)
                });
            },
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    neighbors,
    ingest,
    cascade,
    topology_syndrome,
    edge_check_traversal
);
criterion_main!(benches);
