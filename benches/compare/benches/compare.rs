//! Criterion benchmark suite comparing `fgraph` against five permissive
//! competitors (`aff3ct`, `ldpc-toolbox`, `sprs`, `fountain_engine` +
//! `fountain_scheme` + `fountain_operators`, and `fountaincode`) plus `fgraph`
//! self-baselines for field-weighted and residual operations.

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::time::Duration;

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use fgf::Elem;
use fgf::prime::Mersenne31;
use fgraph::generate::{NeighborBuf, NeighborGen};
use fgraph::peel::{Peeler, PoolConfig, VariableState};
use fgraph::residual::{ResidualScratch, learn_determined};
use fgraph::topology::Edges;
use fgraph::weight::{Bits, Lanes, Unit, Weighted};
use fgraph::{CheckId, VarId};
use fgraph_compare::{
    ExactPeelFixture, Gf8, NativeLtFixture, ResidualFixture, TopologyFixture, build_unit_windowed,
    build_weighted_tanner, build_weighted_windowed, deterministic_bytes, deterministic_m31_bytes,
    ldpc_toolbox_is_codeword_hard, ldpc_toolbox_syndrome_hard, sprs_is_codeword_hard,
    sprs_syndrome_hard, verify_all,
};
use fountaincode::ltcode::{
    CatchResult as FcCatchResult, Decoder as FcDecoder, Encoder as FcEncoder,
    EncoderType as FcEncoderType,
};
use gfm::hybrid::Hybrid;

// ============================================================================
// Panel 1: Static Tanner Graph Construction, Codeword Check & Binary Syndrome
// ============================================================================

fn panel1_topology(c: &mut Criterion) {
    let fixtures = [
        TopologyFixture::regular("512x256", 512, 256, 6),
        TopologyFixture::regular("4096x2048", 4096, 2048, 6),
        TopologyFixture::regular("16384x8192", 16384, 8192, 6),
    ];

    {
        let mut group = c.benchmark_group("topology_build");
        for fx in &fixtures {
            group.throughput(Throughput::Elements(fx.vars.len() as u64));
            group.bench_function(format!("{}/fgraph", fx.label), |b| {
                b.iter(|| black_box(fx.build_fgraph()));
            });
            group.bench_function(format!("{}/aff3ct", fx.label), |b| {
                b.iter(|| black_box(fx.build_aff3ct()));
            });
            group.bench_function(format!("{}/ldpc_toolbox", fx.label), |b| {
                b.iter(|| black_box(fx.build_ldpc_toolbox()));
            });
            group.bench_function(format!("{}/sprs", fx.label), |b| {
                b.iter(|| black_box(fx.build_sprs()));
            });
        }
        group.finish();
    }

    {
        let mut group = c.benchmark_group("topology_codeword");
        for fx in &fixtures {
            let fg = fx.build_fgraph();
            let af = fx.build_aff3ct();
            let lt = fx.build_ldpc_toolbox();
            let sp = fx.build_sprs();

            group.throughput(Throughput::Elements(fx.vars.len() as u64));
            group.bench_function(format!("{}/fgraph", fx.label), |b| {
                b.iter(|| black_box(fg.is_codeword_hard(black_box(&fx.valid_codeword))));
            });
            group.bench_function(format!("{}/aff3ct", fx.label), |b| {
                b.iter(|| black_box(af.check_hard(black_box(&fx.valid_codeword))));
            });
            group.bench_function(format!("{}/ldpc_toolbox", fx.label), |b| {
                b.iter(|| {
                    black_box(ldpc_toolbox_is_codeword_hard(
                        &lt,
                        black_box(&fx.valid_codeword),
                    ))
                });
            });
            group.bench_function(format!("{}/sprs", fx.label), |b| {
                b.iter(|| black_box(sprs_is_codeword_hard(&sp, black_box(&fx.valid_codeword))));
            });
        }
        group.finish();
    }

    {
        let mut group = c.benchmark_group("topology_syndrome");
        for fx in &fixtures {
            let fg = fx.build_fgraph();
            let af = fx.build_aff3ct();
            let lt = fx.build_ldpc_toolbox();
            let sp = fx.build_sprs();
            let mut out = vec![0u8; fx.n_checks as usize];

            group.throughput(Throughput::Elements(fx.vars.len() as u64));
            group.bench_function(format!("{}/fgraph", fx.label), |b| {
                b.iter(|| {
                    fg.syndrome_hard(black_box(&fx.non_codeword), &mut out);
                    black_box(out[0]);
                });
            });
            group.bench_function(format!("{}/aff3ct", fx.label), |b| {
                b.iter(|| {
                    af.syndrome_hard(black_box(&fx.non_codeword), &mut out);
                    black_box(out[0]);
                });
            });
            group.bench_function(format!("{}/ldpc_toolbox", fx.label), |b| {
                b.iter(|| {
                    ldpc_toolbox_syndrome_hard(&lt, black_box(&fx.non_codeword), &mut out);
                    black_box(out[0]);
                });
            });
            group.bench_function(format!("{}/sprs", fx.label), |b| {
                b.iter(|| {
                    sprs_syndrome_hard(&sp, black_box(&fx.non_codeword), &mut out);
                    black_box(out[0]);
                });
            });
        }
        group.finish();
    }
}

// ============================================================================
// Panel 2a: Identical-Edge Streaming Binary Peeling
// ============================================================================

fn panel2a_exact_peel(c: &mut Criterion) {
    let mut group = c.benchmark_group("peel_exact");
    for (k, sym_len) in [(64usize, 64usize), (64, 1024), (256, 64), (256, 1024)] {
        let fx = ExactPeelFixture::build(k, sym_len);
        let tag = format!("k{k}_s{sym_len}");
        group.throughput(Throughput::Bytes((k * sym_len) as u64));

        // 1. `fgraph` fresh peeler per block (strictly apples-to-apples with fresh Decoder).
        group.bench_function(format!("{tag}/fgraph_fresh"), |b| {
            let mut out = vec![0u8; k * sym_len];
            b.iter(|| {
                let m = fx.decode_fgraph_fresh(&mut out);
                black_box((m, out[0]));
            });
        });

        // 2. `fgraph` pooled steady-state streaming peeler (monotone `retire_below`).
        group.bench_function(format!("{tag}/fgraph_pooled"), |b| {
            let span = NonZeroUsize::new((fx.edges_var.len() + 64).max(k * 2)).unwrap();
            let config = PoolConfig::new(span, span).with_pool_capacity(k * 2);
            let mut peeler = Peeler::<Bits>::new(sym_len, config).expect("valid peeler");
            let mut out = vec![0u8; k * sym_len];
            let mut shifted_support: Vec<Vec<VarId>> = fx.edges_var.clone();
            let mut round = 0u64;
            let stride_var = k as u64;
            let stride_chk = fx.edges_var.len() as u64;

            b.iter(|| {
                let var_base = round * stride_var;
                let chk_base = round * stride_chk;
                for (i, ((orig, shifted), (units, rhs))) in fx
                    .edges_var
                    .iter()
                    .zip(&mut shifted_support)
                    .zip(fx.weights_unit.iter().zip(&fx.payloads))
                    .enumerate()
                {
                    for (dst, &src) in shifted.iter_mut().zip(orig) {
                        *dst = VarId::new(var_base + src.get());
                    }
                    peeler
                        .push_check(
                            CheckId::new(chk_base + i as u64),
                            Edges::new(shifted, units).expect("valid edges"),
                            rhs,
                        )
                        .expect("ingest check");
                }
                for i in 0..k {
                    if let VariableState::Known(bytes) =
                        peeler.variable_state(VarId::new(var_base + i as u64))
                    {
                        out[i * sym_len..(i + 1) * sym_len].copy_from_slice(bytes);
                    }
                }
                peeler.drain_recovered().for_each(drop);
                round += 1;
                peeler
                    .retire_below(VarId::new(round * stride_var))
                    .expect("monotone retire");
                // Checks that arrived already resolved carry `min_var == None`;
                // explicitly retire any remaining checks from the completed block
                // so the check ring floor advances cleanly.
                for i in 0..stride_chk {
                    let _ = peeler.retire_check(CheckId::new(chk_base + i));
                }
                black_box(out[0]);
            });
        });

        // 3. `fountain_engine` + `fountain_operators::SlabDataOperator` (execute-only).
        group.bench_function(format!("{tag}/fountain_engine_slab"), |b| {
            let mut out = vec![0u8; k * sym_len];
            b.iter(|| {
                let m = fx.decode_fountain_engine_slab(&mut out);
                black_box((m, out[0]));
            });
        });
    }
    group.finish();
}

// ============================================================================
// Panel 2b: End-to-End Native LT Block Decode
// ============================================================================

fn panel2b_native_lt(c: &mut Criterion) {
    let mut group = c.benchmark_group("lt_decode");
    for k in [64usize, 256usize] {
        let sym_len = 1024usize;
        let fx = NativeLtFixture::build(k, sym_len);
        let tag = format!("k{k}_s{sym_len}");
        group.throughput(Throughput::Bytes((k * sym_len) as u64));

        group.bench_function(format!("{tag}/fgraph_fresh"), |b| {
            let mut out = vec![0u8; k * sym_len];
            b.iter(|| {
                fx.decode_fgraph_fresh(&mut out);
                black_box(out[0]);
            });
        });

        group.bench_function(format!("{tag}/fountain_engine_slab"), |b| {
            let mut out = vec![0u8; k * sym_len];
            b.iter(|| {
                fx.decode_fountain_engine_slab(&mut out);
                black_box(out[0]);
            });
        });

        // `fountaincode::ltcode::Droplet` is not `Clone`, so pre-generate a pool of
        // droplets in untimed setup and time strictly `Decoder::new` + `catch`.
        let pregen_drops = k * 12;
        group.bench_function(format!("{tag}/fountaincode"), |b| {
            b.iter_batched(
                || {
                    let mut enc = FcEncoder::new(fx.source.clone(), sym_len, FcEncoderType::Random);
                    let drops: Vec<_> = enc.by_ref().take(pregen_drops).collect();
                    (drops, enc)
                },
                |(drops, mut enc)| {
                    let mut dec = FcDecoder::new(fx.source.len(), sym_len);
                    for drop in drops {
                        if let FcCatchResult::Finished(out, stats) = dec.catch(drop) {
                            return black_box((out[0], stats.cnt_droplets));
                        }
                    }
                    // Extreme Ideal-Soliton tail fallback (rare).
                    for drop in &mut enc {
                        if let FcCatchResult::Finished(out, stats) = dec.catch(drop) {
                            return black_box((out[0], stats.cnt_droplets));
                        }
                    }
                    unreachable!()
                },
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

// ============================================================================
// Panel 3: `fgraph` Native Self-Baselines (No Direct Permissive Competitor)
// ============================================================================

fn panel3_fgraph_native(c: &mut Criterion) {
    // 3a. Neighbor generation (`WindowedUniform` & `WeightedWindowedUniform`).
    {
        let mut group = c.benchmark_group("native_generate");
        group.throughput(Throughput::Elements(1));
        for degree in [3u32, 8, 32] {
            let generator = build_unit_windowed(degree);
            let mut buf = NeighborBuf::<Unit>::with_capacity(degree as usize);
            let _ = generator.neighbors(CheckId::new(0), &mut buf);
            group.bench_function(format!("unit/d{degree}"), |b| {
                let mut id = 0u64;
                b.iter(|| {
                    id += 1;
                    generator.neighbors(CheckId::new(id), &mut buf).unwrap();
                    black_box(buf.support());
                });
            });
        }
        {
            let generator = build_weighted_windowed::<Gf8>(8);
            let mut buf = NeighborBuf::<Weighted<Gf8>>::with_capacity(8);
            let _ = generator.neighbors(CheckId::new(0), &mut buf);
            group.bench_function("weighted_gf8/d8", |b| {
                let mut id = 0u64;
                b.iter(|| {
                    id += 1;
                    generator.neighbors(CheckId::new(id), &mut buf).unwrap();
                    black_box(buf.support());
                });
            });
        }
        {
            let generator = build_weighted_windowed::<Mersenne31>(8);
            let mut buf = NeighborBuf::<Weighted<Mersenne31>>::with_capacity(8);
            let _ = generator.neighbors(CheckId::new(0), &mut buf);
            group.bench_function("weighted_m31/d8", |b| {
                let mut id = 0u64;
                b.iter(|| {
                    id += 1;
                    generator.neighbors(CheckId::new(id), &mut buf).unwrap();
                    black_box(buf.support());
                });
            });
        }
        group.finish();
    }

    // 3b. 256-hop chain cascade (`1024 B` symbols): Bits vs GF(2^8) vs Mersenne31.
    {
        const HOPS: u64 = 256;
        const SYM: usize = 1024;
        let mut group = c.benchmark_group("native_cascade");
        group.throughput(Throughput::Bytes((HOPS + 1) * SYM as u64));

        group.bench_function("bits/256hops_s1024", |b| {
            let span = NonZeroUsize::new(1024).unwrap();
            let config = PoolConfig::new(span, span).with_pool_capacity(1024);
            let mut peeler = Peeler::<Bits>::new(SYM, config).unwrap();
            let rhs = [0xA5u8; SYM];
            let mut rec = Vec::with_capacity(HOPS as usize + 1);
            let mut round = 0u64;
            b.iter(|| {
                let base = round * (HOPS + 1);
                for hop in 0..HOPS {
                    let sup = [VarId::new(base + hop), VarId::new(base + hop + 1)];
                    peeler
                        .push_check(
                            CheckId::new(base + hop),
                            Edges::new(&sup, &[Unit; 2]).unwrap(),
                            &rhs,
                        )
                        .unwrap();
                }
                peeler
                    .push_check(
                        CheckId::new(base + HOPS),
                        Edges::new(&[VarId::new(base + HOPS)], &[Unit; 1]).unwrap(),
                        &rhs,
                    )
                    .unwrap();
                rec.clear();
                peeler.drain_recovered_into(&mut rec);
                black_box(rec.len());
                round += 1;
                peeler.retire_below(VarId::new(round * (HOPS + 1))).unwrap();
            });
        });

        group.bench_function("weighted_gf8/256hops_s1024", |b| {
            let span = NonZeroUsize::new(1024).unwrap();
            let config = PoolConfig::new(span, span).with_pool_capacity(1024);
            let mut peeler = Peeler::<Lanes<Gf8>, Weighted<Gf8>>::new(SYM, config).unwrap();
            let rhs = [0xA5u8; SYM];
            let pw = [
                Weighted::new(Elem::<Gf8>::from_raw(3)).unwrap(),
                Weighted::new(Elem::<Gf8>::from_raw(5)).unwrap(),
            ];
            let sw = [Weighted::new(Elem::<Gf8>::from_raw(7)).unwrap()];
            let mut rec = Vec::with_capacity(HOPS as usize + 1);
            let mut round = 0u64;
            b.iter(|| {
                let base = round * (HOPS + 1);
                for hop in 0..HOPS {
                    let sup = [VarId::new(base + hop), VarId::new(base + hop + 1)];
                    peeler
                        .push_check(
                            CheckId::new(base + hop),
                            Edges::new(&sup, &pw).unwrap(),
                            &rhs,
                        )
                        .unwrap();
                }
                peeler
                    .push_check(
                        CheckId::new(base + HOPS),
                        Edges::new(&[VarId::new(base + HOPS)], &sw).unwrap(),
                        &rhs,
                    )
                    .unwrap();
                rec.clear();
                peeler.drain_recovered_into(&mut rec);
                black_box(rec.len());
                round += 1;
                peeler.retire_below(VarId::new(round * (HOPS + 1))).unwrap();
            });
        });

        group.bench_function("weighted_m31/256hops_s1024", |b| {
            let span = NonZeroUsize::new(1024).unwrap();
            let config = PoolConfig::new(span, span).with_pool_capacity(1024);
            let mut peeler =
                Peeler::<Lanes<Mersenne31>, Weighted<Mersenne31>>::new(SYM, config).unwrap();
            let rhs = deterministic_m31_bytes(SYM, 0x3131_3131);
            let pw = [
                Weighted::new(Elem::<Mersenne31>::from_raw(3)).unwrap(),
                Weighted::new(Elem::<Mersenne31>::from_raw(5)).unwrap(),
            ];
            let sw = [Weighted::new(Elem::<Mersenne31>::from_raw(7)).unwrap()];
            let mut rec = Vec::with_capacity(HOPS as usize + 1);
            let mut round = 0u64;
            b.iter(|| {
                let base = round * (HOPS + 1);
                for hop in 0..HOPS {
                    let sup = [VarId::new(base + hop), VarId::new(base + hop + 1)];
                    peeler
                        .push_check(
                            CheckId::new(base + hop),
                            Edges::new(&sup, &pw).unwrap(),
                            &rhs,
                        )
                        .unwrap();
                }
                peeler
                    .push_check(
                        CheckId::new(base + HOPS),
                        Edges::new(&[VarId::new(base + HOPS)], &sw).unwrap(),
                        &rhs,
                    )
                    .unwrap();
                rec.clear();
                peeler.drain_recovered_into(&mut rec);
                black_box(rec.len());
                round += 1;
                peeler.retire_below(VarId::new(round * (HOPS + 1))).unwrap();
            });
        });

        group.finish();
    }

    // 3c. Static Tanner slab evaluation (`512x256, d=6, 1024 B` symbols).
    {
        const SYM: usize = 1024;
        let fx = TopologyFixture::regular("512x256", 512, 256, 6);
        let bits_graph = fx.build_fgraph();
        let gf8_graph = build_weighted_tanner::<Gf8>(512, 256, 6);
        let m31_graph = build_weighted_tanner::<Mersenne31>(512, 256, 6);

        let sym_bytes = deterministic_bytes(512 * SYM, 0x7777_0001);
        let sym_m31 = deterministic_m31_bytes(512 * SYM, 0x7777_0002);
        let mut out = vec![0u8; 256 * SYM];

        let mut group = c.benchmark_group("native_eval_all");
        group.throughput(Throughput::Bytes((256 * SYM) as u64));

        group.bench_function("bits/512x256_d6_s1024", |b| {
            b.iter(|| {
                bits_graph.eval_all_bits(black_box(&sym_bytes), SYM, &mut out);
                black_box(out[0]);
            });
        });
        group.bench_function("weighted_gf8/512x256_d6_s1024", |b| {
            b.iter(|| {
                gf8_graph.eval_all_lanes(black_box(&sym_bytes), SYM, &mut out);
                black_box(out[0]);
            });
        });
        group.bench_function("weighted_m31/512x256_d6_s1024", |b| {
            b.iter(|| {
                m31_graph.eval_all_lanes(black_box(&sym_m31), SYM, &mut out);
                black_box(out[0]);
            });
        });

        group.finish();
    }

    // 3d. Stalled residual handoff into `gfm::hybrid::Hybrid<Gf8>`.
    {
        let fx = ResidualFixture::build(256, 1024);
        let mut group = c.benchmark_group("native_residual");
        group.throughput(Throughput::Bytes((fx.stalled_unknowns * fx.sym_len) as u64));

        group.bench_function("handoff_gf8/u32_r48_s1024", |b| {
            let mut scratch = ResidualScratch::default();
            b.iter_batched(
                || fx.build_stalled_peeler(),
                |(mut peeler, unknowns)| {
                    let view = peeler.residual_into(&mut scratch, &unknowns).unwrap();
                    let mut hybrid = Hybrid::<Gf8>::new(view.column_count(), view.symbol_len());
                    hybrid.extend_equations(&view);
                    let solution = hybrid.solve().unwrap();
                    let learned = learn_determined(&mut peeler, &scratch, &solution).unwrap();
                    black_box(learned);
                },
                BatchSize::SmallInput,
            );
        });

        group.finish();
    }
}

fn verified_criterion() -> Criterion {
    // Verify exact competitor equivalence once before timing begins.
    let _ = verify_all();
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(1500))
}

criterion_group! {
    name = benches;
    config = verified_criterion();
    targets = panel1_topology, panel2a_exact_peel, panel2b_native_lt, panel3_fgraph_native
}
criterion_main!(benches);
