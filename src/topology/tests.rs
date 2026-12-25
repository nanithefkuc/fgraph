use super::*;
use crate::degree::Constant;
use crate::error::GraphError;
use crate::generate::{ExplicitMatrix, NeighborBuf, NeighborGen, Uniform, WeightedUniform};
use crate::id::{CheckId, EdgeId, VarId};
use crate::weight::{Unit, Weighted};
use alloc::vec;
use alloc::vec::Vec;
use fgf::binary::{AES, FanPaar4, Polynomial};
use fgf::extension::{Extension, QuadMersenne31};
use fgf::prime::Mersenne31;
use fgf::{Elem, FiniteField};

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
type Gf4FieldOnly = FiniteField<2, 4, Extension<FanPaar4, 2>>;

#[test]
fn tanner_graph_from_csr_sorts_rows_and_builds_inverse_csr() {
    // Unsorted check rows: check 0 = {3, 1, 0}, check 1 = {2, 1}.
    let g = TannerGraph::from_csr(4, &[0, 3, 5], &[3, 1, 0, 2, 1]).unwrap();
    assert_eq!(g.variable_count(), 4);
    assert_eq!(g.check_count(), 2);
    assert_eq!(g.edge_count(), 5);
    assert_eq!(g.max_check_degree(), 3);
    assert_eq!(g.max_variable_degree(), 2);

    assert_eq!(g.check_neighbors(0), Some(&[0, 1, 3][..]));
    assert_eq!(g.check_neighbors(1), Some(&[1, 2][..]));
    assert_eq!(g.check_neighbors(2), None);
    assert_eq!(g.check_edge_range(0), Some(0..3));
    assert_eq!(g.check_edge_range(1), Some(3..5));
    assert_eq!(g.check_edge_range(2), None);

    // Variable 1 appears at edge 1 (check 0) and edge 3 (check 1).
    assert_eq!(g.variable_edges(0), Some(&[EdgeId(0)][..]));
    assert_eq!(g.variable_edges(1), Some(&[EdgeId(1), EdgeId(3)][..]));
    assert_eq!(g.variable_edges(2), Some(&[EdgeId(4)][..]));
    assert_eq!(g.variable_edges(3), Some(&[EdgeId(2)][..]));
    assert_eq!(g.variable_edges(4), None);

    for e in 0..5u32 {
        let edge = EdgeId(e);
        let var = g.edge_variable(edge).unwrap();
        let check = g.edge_check(edge).unwrap();
        assert!(g.check_neighbors(check).unwrap().contains(&var));
        assert!(g.variable_edges(var).unwrap().contains(&edge));
    }
    assert_eq!(g.edge_variable(EdgeId(5)), None);
    assert_eq!(g.edge_check(EdgeId(5)), None);
}

#[test]
fn tanner_graph_from_csr_rejects_malformed_inputs() {
    assert_eq!(
        TannerGraph::from_csr(4, &[], &[]),
        Err(GraphError::CsrOffsetsEmpty)
    );
    assert_eq!(
        TannerGraph::from_csr(4, &[0, 2, 1], &[0, 1]),
        Err(GraphError::CsrOffsetsNotMonotone {
            row: 2,
            previous: 2,
            current: 1,
        })
    );
    assert_eq!(
        TannerGraph::from_csr(4, &[0, 3], &[0, 1]),
        Err(GraphError::CsrRowRangePastEnd {
            row: 0,
            end: 3,
            len: 2,
        })
    );
    assert_eq!(
        TannerGraph::from_csr(4, &[0, 0], &[]),
        Err(GraphError::EmptySupport)
    );
    assert_eq!(
        TannerGraph::from_csr(4, &[0, 2], &[0, 4]),
        Err(GraphError::CsrColumnOutOfRange {
            row: 0,
            column: 4,
            columns: 4,
        })
    );
    assert_eq!(
        TannerGraph::from_csr(4, &[0, 2], &[2, 2]),
        Err(GraphError::DuplicateVariable { var: 2 })
    );
}

#[test]
fn tanner_graph_hard_scalar_and_packed_syndromes() {
    // Hamming (7,4) parity-check matrix.
    let matrix = ExplicitMatrix::new(
        vec![0, 4, 8, 12],
        vec![0, 2, 4, 6, 1, 2, 5, 6, 3, 4, 5, 6],
        7,
    )
    .unwrap();
    let g = TannerGraph::from_explicit(&matrix).unwrap();

    // Codeword: [1, 1, 1, 0, 0, 0, 0] satisfies all 3 checks.
    let cw = [1u8, 1, 1, 0, 0, 0, 0];
    assert!(g.is_codeword_hard(&cw));
    let mut syn = [9u8; 3];
    g.syndrome_hard(&cw, &mut syn);
    assert_eq!(syn, [0, 0, 0]);

    // Flip bit 6 (appears in all 3 checks).
    let mut bad = cw;
    bad[6] ^= 1;
    assert!(!g.is_codeword_hard(&bad));
    g.syndrome_hard(&bad, &mut syn);
    assert_eq!(syn, [1, 1, 1]);

    // Packed bit symbols.
    const SYM_LEN: usize = 8;
    let symbols: Vec<u8> = (0..7 * SYM_LEN)
        .map(|i| (i as u8).wrapping_mul(13))
        .collect();
    let mut all_bits = vec![0u8; 3 * SYM_LEN];
    g.eval_all_bits(&symbols, SYM_LEN, &mut all_bits);
    for c in 0..3u32 {
        let mut single = vec![0u8; SYM_LEN];
        g.eval_check_bits(c, &symbols, SYM_LEN, &mut single);
        assert_eq!(
            &single[..],
            &all_bits[c as usize * SYM_LEN..(c as usize + 1) * SYM_LEN]
        );
        let mut expected = [0u8; SYM_LEN];
        for &v in g.check_neighbors(c).unwrap() {
            for (dst, &src) in expected
                .iter_mut()
                .zip(&symbols[v as usize * SYM_LEN..(v as usize + 1) * SYM_LEN])
            {
                *dst ^= src;
            }
        }
        assert_eq!(&single[..], &expected[..]);
    }

    // Odd-characteristic unit scalar & packed lanes over Mersenne31.
    let vals: Vec<Elem<Mersenne31>> = (1..=7u32).map(Elem::<Mersenne31>::from_raw).collect();
    let mut scalar_syn = vec![Elem::<Mersenne31>::ZERO; 3];
    g.syndrome_scalar(&vals, &mut scalar_syn);
    assert!(!g.is_codeword_scalar(&vals));
    assert_eq!(scalar_syn[0], g.eval_check_scalar(0, &vals));
    assert_eq!(scalar_syn[0], Elem::<Mersenne31>::from_raw(1 + 3 + 5 + 7));

    let mut lane_slab = Vec::with_capacity(7 * 4);
    for v in &vals {
        lane_slab.extend_from_slice(&v.to_raw().to_le_bytes());
    }
    let mut all_lanes = vec![0u8; 3 * 4];
    g.eval_all_lanes::<Mersenne31>(&lane_slab, 4, &mut all_lanes);
    for c in 0..3u32 {
        let mut single = [0u8; 4];
        g.eval_check_lanes::<Mersenne31>(c, &lane_slab, 4, &mut single);
        assert_eq!(single, scalar_syn[c as usize].to_raw().to_le_bytes());
        assert_eq!(
            &single[..],
            &all_lanes[c as usize * 4..(c as usize + 1) * 4]
        );
    }
}

#[test]
fn weighted_tanner_graph_aligns_weights_and_supports_non_buffer_fields() {
    let w = |v: u32| Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(v)).unwrap();
    // Row 0 unsorted: (2, w=7), (0, w=3). After sort: (0, w=3), (2, w=7).
    let wg = WeightedTannerGraph::<Mersenne31>::from_csr(
        3,
        &[0, 2, 4],
        &[2, 0, 1, 2],
        &[w(7), w(3), w(5), w(11)],
    )
    .unwrap();
    assert_eq!(wg.variable_count(), 3);
    assert_eq!(wg.check_count(), 2);
    assert_eq!(wg.edge_count(), 4);
    assert_eq!(wg.max_check_degree(), 2);
    assert_eq!(wg.max_variable_degree(), 2);
    assert_eq!(wg.topology().check_neighbors(0), Some(&[0, 2][..]));
    assert_eq!(wg.check_weights(0), Some(&[w(3), w(7)][..]));
    assert_eq!(wg.edge_weight(EdgeId(0)), Some(w(3)));
    assert_eq!(
        wg.edge_coefficient(EdgeId(1)),
        Some(Elem::<Mersenne31>::from_raw(7))
    );
    assert_eq!(wg.weights().len(), 4);

    // Scalar and packed-lane evaluation must agree.
    let vals = [
        Elem::<Mersenne31>::from_raw(2),
        Elem::<Mersenne31>::from_raw(4),
        Elem::<Mersenne31>::from_raw(6),
    ];
    let mut syn = [Elem::<Mersenne31>::ZERO; 2];
    wg.syndrome_scalar(&vals, &mut syn);
    assert_eq!(syn[0], Elem::<Mersenne31>::from_raw(3 * 2 + 7 * 6));
    assert_eq!(syn[1], Elem::<Mersenne31>::from_raw(5 * 4 + 11 * 6));
    assert_eq!(syn[0], wg.eval_check_scalar(0, &vals));
    assert!(!wg.is_codeword_scalar(&vals));

    let mut slab = Vec::new();
    for v in vals {
        slab.extend_from_slice(&v.to_raw().to_le_bytes());
    }
    let mut out = vec![0u8; 8];
    wg.eval_all_lanes(&slab, 4, &mut out);
    let mut c0 = [0u8; 4];
    wg.eval_check_lanes(0, &slab, 4, &mut c0);
    assert_eq!(c0, syn[0].to_raw().to_le_bytes());
    assert_eq!(&out[..4], &c0[..]);
    assert_eq!(&out[4..], &syn[1].to_raw().to_le_bytes());

    // Field-only (FanPaar4 / QuadMersenne31) weighted graph from generator (no FieldBuffer needed).
    let gen_fp4 =
        WeightedUniform::<Gf4FieldOnly, _>::new(8, Constant::new(2).unwrap(), 0x3333, 0x4444)
            .unwrap();
    let fp4_graph = WeightedTannerGraph::from_generator(&gen_fp4, 8, 4).unwrap();
    assert_eq!(fp4_graph.edge_count(), 8);

    let gen_qm =
        WeightedUniform::<QuadMersenne31, _>::new(12, Constant::new(3).unwrap(), 0x1111, 0x2222)
            .unwrap();
    let qg = WeightedTannerGraph::from_generator(&gen_qm, 12, 6).unwrap();
    assert_eq!(qg.edge_count(), 18);
    let zero_vals = vec![Elem::<QuadMersenne31>::ZERO; 12];
    assert!(qg.is_codeword_scalar(&zero_vals));
    let topo = qg.into_topology();
    assert_eq!(topo.edge_count(), 18);
}

#[test]
fn tanner_graph_validates_external_generator_and_supports_rebuild() {
    struct BadExternal;
    impl NeighborGen for BadExternal {
        type Weight = Unit;
        fn neighbors(&self, _id: CheckId, out: &mut NeighborBuf<Unit>) -> Result<(), GraphError> {
            out.clear();
            out.push(VarId::new(1), Unit);
            out.push(VarId::new(1), Unit);
            Ok(())
        }
        fn max_degree(&self) -> u32 {
            2
        }
    }

    assert_eq!(
        TannerGraph::from_generator(&BadExternal, 4, 1),
        Err(GraphError::DuplicateVariable { var: 1 })
    );

    let g1 = Uniform::new(8, Constant::new(2).unwrap(), 1).unwrap();
    let g2 = Uniform::new(10, Constant::new(3).unwrap(), 2).unwrap();
    let mut scratch = BuildScratch::new(3);
    let mut graph = TannerGraph::from_generator_with_scratch(&g1, 8, 4, &mut scratch).unwrap();
    assert_eq!(graph.edge_count(), 8);
    graph
        .rebuild_from_generator(&g2, 10, 5, &mut scratch)
        .unwrap();
    assert_eq!(graph.edge_count(), 15);

    let wg1 = WeightedUniform::<Gf8, _>::new(8, Constant::new(2).unwrap(), 1, 2).unwrap();
    let wg2 = WeightedUniform::<Gf8, _>::new(10, Constant::new(3).unwrap(), 3, 4).unwrap();
    let mut wscratch = BuildScratch::<Weighted<Gf8>>::default();
    let mut wgraph =
        WeightedTannerGraph::from_generator_with_scratch(&wg1, 8, 4, &mut wscratch).unwrap();
    assert_eq!(wgraph.edge_count(), 8);
    wgraph
        .rebuild_from_generator(&wg2, 10, 5, &mut wscratch)
        .unwrap();
    assert_eq!(wgraph.edge_count(), 15);
    assert!(wgraph.edge_coefficient(EdgeId(0)).unwrap() != Elem::<Gf8>::ZERO);

    // Weighted CSR validation error paths.
    let w = |v: u8| Weighted::<Gf8>::new(Elem::<Gf8>::from_raw(v)).unwrap();
    assert_eq!(
        WeightedTannerGraph::<Gf8>::from_csr(4, &[0, 2], &[0, 1], &[w(1)]),
        Err(GraphError::EdgeLengthMismatch {
            support: 2,
            weights: 1,
        })
    );
    assert_eq!(
        WeightedTannerGraph::<Gf8>::from_csr(4, &[], &[], &[]),
        Err(GraphError::CsrOffsetsEmpty)
    );
    assert_eq!(
        WeightedTannerGraph::<Gf8>::from_csr(4, &[0, 2, 1], &[0, 1], &[w(1), w(2)]),
        Err(GraphError::CsrOffsetsNotMonotone {
            row: 2,
            previous: 2,
            current: 1,
        })
    );
    assert_eq!(
        WeightedTannerGraph::<Gf8>::from_csr(4, &[0, 3], &[0, 1], &[w(1), w(2)]),
        Err(GraphError::CsrRowRangePastEnd {
            row: 0,
            end: 3,
            len: 2,
        })
    );
    assert_eq!(
        WeightedTannerGraph::<Gf8>::from_csr(4, &[0, 0], &[], &[]),
        Err(GraphError::EmptySupport)
    );
    assert_eq!(
        WeightedTannerGraph::<Gf8>::from_csr(4, &[0, 2], &[0, 4], &[w(1), w(2)]),
        Err(GraphError::CsrColumnOutOfRange {
            row: 0,
            column: 4,
            columns: 4,
        })
    );
    assert_eq!(
        WeightedTannerGraph::<Gf8>::from_csr(4, &[0, 2], &[2, 2], &[w(1), w(2)]),
        Err(GraphError::DuplicateVariable { var: 2 })
    );

    // Generator out-of-range variable & u32 geometry overflow.
    assert_eq!(
        TannerGraph::from_generator(&g1, 2, 1),
        Err(GraphError::CsrColumnOutOfRange {
            row: 0,
            column: 3,
            columns: 2,
        })
    );
    assert!(matches!(
        TannerGraph::from_generator(&g1, u64::MAX, 1),
        Err(GraphError::GeometryOverflow { .. })
    ));
    assert!(matches!(
        TannerGraph::from_generator(&g1, 8, u64::MAX),
        Err(GraphError::GeometryOverflow { .. })
    ));
}

#[test]
fn csr_fast_path_and_validation_order_match_contract() {
    // Strictly ascending rows take the fast path and match unsorted construction.
    let sorted = TannerGraph::from_csr(6, &[0, 3, 6], &[0, 2, 5, 1, 3, 4]).unwrap();
    let unsorted = TannerGraph::from_csr(6, &[0, 3, 6], &[5, 0, 2, 4, 1, 3]).unwrap();
    assert_eq!(sorted, unsorted);

    // Out-of-range column is reported even when it is the very first entry.
    assert_eq!(
        TannerGraph::from_csr(4, &[0, 1], &[9]),
        Err(GraphError::CsrColumnOutOfRange {
            row: 0,
            column: 9,
            columns: 4,
        })
    );
    // Out-of-range column is reported before duplicate check, even when unsorted.
    assert_eq!(
        TannerGraph::from_csr(4, &[0, 3], &[2, 2, 9]),
        Err(GraphError::CsrColumnOutOfRange {
            row: 0,
            column: 9,
            columns: 4,
        })
    );
    let w = |v: u8| Weighted::<Gf8>::new(Elem::<Gf8>::from_raw(v)).unwrap();
    assert_eq!(
        WeightedTannerGraph::<Gf8>::from_csr(4, &[0, 1], &[9], &[w(1)]),
        Err(GraphError::CsrColumnOutOfRange {
            row: 0,
            column: 9,
            columns: 4,
        })
    );
    assert_eq!(
        WeightedTannerGraph::<Gf8>::from_csr(4, &[0, 3], &[2, 2, 9], &[w(1), w(2), w(3)]),
        Err(GraphError::CsrColumnOutOfRange {
            row: 0,
            column: 9,
            columns: 4,
        })
    );

    // Scalar codeword check true path.
    assert!(sorted.is_codeword_scalar(&[Elem::<Mersenne31>::ZERO; 6]));

    // Weighted strictly ascending vs unsorted with aligned weights.
    let w_sorted =
        WeightedTannerGraph::<Gf8>::from_csr(6, &[0, 3], &[0, 2, 5], &[w(1), w(2), w(3)]).unwrap();
    let w_unsorted =
        WeightedTannerGraph::<Gf8>::from_csr(6, &[0, 3], &[5, 0, 2], &[w(3), w(1), w(2)]).unwrap();
    assert_eq!(w_sorted, w_unsorted);
}

#[test]
fn row_eval_handles_empty_singleton_and_multi_chunk_rows() {
    const SYM_LEN: usize = 8;
    const VARS: usize = 70;
    let symbols: Vec<u8> = (0..VARS * SYM_LEN)
        .map(|i| (i as u8).wrapping_mul(19).wrapping_add(3))
        .collect();
    let all_vars: Vec<u32> = (0..VARS as u32).collect();
    let weights: Vec<Weighted<Gf8>> = (0..VARS)
        .map(|i| Weighted::<Gf8>::new(Elem::<Gf8>::from_raw(((i % 250) + 1) as u8)).unwrap())
        .collect();

    // Empty rows zero-fill non-zero destination buffers.
    let mut dst = [0xFFu8; SYM_LEN];
    csr::eval_bits_row(&[], &symbols, SYM_LEN, &mut dst);
    assert_eq!(dst, [0u8; SYM_LEN]);
    dst.fill(0xFF);
    csr::eval_unit_lanes_row::<Gf8>(&[], &symbols, SYM_LEN, &mut dst);
    assert_eq!(dst, [0u8; SYM_LEN]);
    dst.fill(0xFF);
    csr::eval_weighted_lanes_row::<Gf8>(&[], &[], &symbols, SYM_LEN, &mut dst);
    assert_eq!(dst, [0u8; SYM_LEN]);

    // Singleton rows copy/scale without reading stale destination contents.
    dst.fill(0xAA);
    csr::eval_bits_row(&[5], &symbols, SYM_LEN, &mut dst);
    assert_eq!(dst, symbols[5 * SYM_LEN..6 * SYM_LEN]);
    dst.fill(0xAA);
    csr::eval_unit_lanes_row::<Gf8>(&[5], &symbols, SYM_LEN, &mut dst);
    assert_eq!(dst, symbols[5 * SYM_LEN..6 * SYM_LEN]);
    dst.fill(0xAA);
    csr::eval_weighted_lanes_row::<Gf8>(&[5], &weights[5..6], &symbols, SYM_LEN, &mut dst);
    let mut want = [0u8; SYM_LEN];
    fgf::ops::mul_into::<Gf8>(
        &mut want,
        weights[5].get(),
        &symbols[5 * SYM_LEN..6 * SYM_LEN],
    );
    assert_eq!(dst, want);

    // Multi-chunk (> STACK_CHUNK = 64) rows match elementwise reference.
    dst.fill(0x55);
    csr::eval_bits_row(&all_vars, &symbols, SYM_LEN, &mut dst);
    let mut want_bits = [0u8; SYM_LEN];
    for &v in &all_vars {
        fgf::ops::bits::xor_assign(
            &mut want_bits,
            &symbols[v as usize * SYM_LEN..(v as usize + 1) * SYM_LEN],
        );
    }
    assert_eq!(dst, want_bits);

    dst.fill(0x55);
    csr::eval_unit_lanes_row::<Gf8>(&all_vars, &symbols, SYM_LEN, &mut dst);
    assert_eq!(dst, want_bits);

    dst.fill(0x55);
    csr::eval_weighted_lanes_row::<Gf8>(&all_vars, &weights, &symbols, SYM_LEN, &mut dst);
    let mut want_w = [0u8; SYM_LEN];
    for (&v, &w) in all_vars.iter().zip(&weights) {
        fgf::ops::mul_add::<Gf8>(
            &mut want_w,
            w.get(),
            &symbols[v as usize * SYM_LEN..(v as usize + 1) * SYM_LEN],
        );
    }
    assert_eq!(dst, want_w);

    // Hard-decision parity ignores upper bits and matches every degree 1..=10.
    let bits: Vec<u8> = (0..12u8).map(|i| (i.wrapping_mul(37)) ^ 0xFE).collect();
    for deg in 1..=10usize {
        let row: Vec<u32> = (0..deg as u32).collect();
        let expected = row.iter().fold(0u8, |acc, &v| acc ^ (bits[v as usize] & 1));
        assert_eq!(csr::row_parity_hard(&row, &bits), expected);
    }
}

#[test]
fn edge_check_index_equality_bulk_queries_and_empty_graphs() {
    // Non-trivial graph: verify indexed/unindexed equivalence, symmetry, and bulk fills.
    let generator = Uniform::new(32, Constant::new(5).unwrap(), 0x1234_5678).unwrap();
    let base = TannerGraph::from_generator(&generator, 32, 16).unwrap();
    assert!(!base.has_edge_check_index());

    let mut indexed = base.clone().with_edge_check_index();
    assert!(indexed.has_edge_check_index());
    // Repeated precomputation is an idempotent no-op.
    indexed.precompute_edge_checks();
    assert!(indexed.has_edge_check_index());

    // PartialEq / Eq ignore the derived edge_check cache symmetrically.
    assert_eq!(base, indexed);
    assert_eq!(indexed, base);
    let other = TannerGraph::from_csr(4, &[0, 2], &[0, 1]).unwrap();
    assert_ne!(base, other);
    assert_ne!(indexed, other);

    let edges = base.edge_count();
    let mut base_edge_checks = vec![u32::MAX; edges as usize];
    let mut idx_edge_checks = vec![u32::MAX; edges as usize];
    base.edge_checks_into(&mut base_edge_checks);
    indexed.edge_checks_into(&mut idx_edge_checks);
    assert_eq!(base_edge_checks, idx_edge_checks);

    for e in 0..edges {
        let edge = EdgeId(e);
        let expected = base.edge_check(edge);
        assert_eq!(expected, indexed.edge_check(edge));
        assert_eq!(expected, Some(base_edge_checks[e as usize]));
    }
    assert_eq!(base.edge_check(EdgeId(edges)), None);
    assert_eq!(indexed.edge_check(EdgeId(edges)), None);
    assert_eq!(base.edge_check(EdgeId(u32::MAX)), None);
    assert_eq!(indexed.edge_check(EdgeId(u32::MAX)), None);

    let mut base_var_checks = vec![u32::MAX; edges as usize];
    let mut idx_var_checks = vec![u32::MAX; edges as usize];
    base.variable_checks_into(&mut base_var_checks);
    indexed.variable_checks_into(&mut idx_var_checks);
    assert_eq!(base_var_checks, idx_var_checks);

    for var in 0..base.variable_count() {
        let range = base.variable_edge_range(var).unwrap();
        let var_edges = base.variable_edges(var).unwrap();
        for (offset, &edge) in var_edges.iter().enumerate() {
            assert_eq!(
                Some(base_var_checks[range.start + offset]),
                base.edge_check(edge)
            );
        }
    }

    // Empty graphs: edge_count() == 0 still records Some(Box::from([])) unambiguously.
    let empty = TannerGraph::from_generator(&generator, 32, 0).unwrap();
    assert_eq!(empty.edge_count(), 0);
    assert!(!empty.has_edge_check_index());
    let empty_indexed = empty.clone().with_edge_check_index();
    assert!(empty_indexed.has_edge_check_index());
    assert_eq!(empty, empty_indexed);
    assert_eq!(empty_indexed, empty);
    assert_eq!(empty.edge_check(EdgeId(0)), None);
    assert_eq!(empty_indexed.edge_check(EdgeId(0)), None);
    empty.edge_checks_into(&mut []);
    empty_indexed.edge_checks_into(&mut []);
    empty.variable_checks_into(&mut []);
    empty_indexed.variable_checks_into(&mut []);

    // WeightedTannerGraph forwarding and equality delegation.
    let wgen =
        WeightedUniform::<Mersenne31, _>::new(16, Constant::new(3).unwrap(), 11, 22).unwrap();
    let wg = WeightedTannerGraph::from_generator(&wgen, 16, 8).unwrap();
    assert!(!wg.has_edge_check_index());
    let mut wg_indexed = wg.clone().with_edge_check_index();
    assert!(wg_indexed.has_edge_check_index());
    wg_indexed.precompute_edge_checks();
    assert!(wg_indexed.has_edge_check_index());
    assert_eq!(wg, wg_indexed);
    assert_eq!(wg_indexed, wg);

    let wg_edges = wg.edge_count() as usize;
    let mut wg_ec = vec![u32::MAX; wg_edges];
    let mut wg_ec_idx = vec![u32::MAX; wg_edges];
    let mut wg_vc = vec![u32::MAX; wg_edges];
    let mut wg_vc_idx = vec![u32::MAX; wg_edges];
    wg.edge_checks_into(&mut wg_ec);
    wg_indexed.edge_checks_into(&mut wg_ec_idx);
    wg.variable_checks_into(&mut wg_vc);
    wg_indexed.variable_checks_into(&mut wg_vc_idx);
    assert_eq!(wg_ec, wg_ec_idx);
    assert_eq!(wg_vc, wg_vc_idx);
    for e in 0..wg_edges as u32 {
        assert_eq!(wg.topology().edge_check(EdgeId(e)), Some(wg_ec[e as usize]));
    }
    let wg_empty = WeightedTannerGraph::from_generator(&wgen, 16, 0).unwrap();
    let mut wg_empty_mut = wg_empty.clone();
    wg_empty_mut.precompute_edge_checks();
    assert!(!wg_empty.has_edge_check_index());
    assert!(wg_empty_mut.has_edge_check_index());
    assert_eq!(wg_empty, wg_empty_mut);
    wg_empty_mut.edge_checks_into(&mut []);
    wg_empty_mut.variable_checks_into(&mut []);
}

#[test]
fn rebuild_from_generator_preserves_edge_check_index_flag() {
    let g1 = Uniform::new(8, Constant::new(2).unwrap(), 101).unwrap();
    let g2 = Uniform::new(12, Constant::new(4).unwrap(), 202).unwrap();
    let mut scratch = BuildScratch::new(4);

    // Unindexed remains unindexed.
    let mut plain = TannerGraph::from_generator_with_scratch(&g1, 8, 4, &mut scratch).unwrap();
    assert!(!plain.has_edge_check_index());
    plain
        .rebuild_from_generator(&g2, 12, 6, &mut scratch)
        .unwrap();
    assert!(!plain.has_edge_check_index());

    // Indexed remains indexed with refreshed entries; failed rebuild leaves state intact.
    let mut indexed = TannerGraph::from_generator_with_scratch(&g1, 8, 4, &mut scratch)
        .unwrap()
        .with_edge_check_index();
    assert!(indexed.has_edge_check_index());
    let before = indexed.clone();
    assert!(
        indexed
            .rebuild_from_generator(&g2, 2, 1, &mut scratch)
            .is_err()
    );
    assert!(indexed.has_edge_check_index());
    assert_eq!(indexed, before);
    for e in 0..before.edge_count() {
        assert_eq!(indexed.edge_check(EdgeId(e)), before.edge_check(EdgeId(e)));
    }

    indexed
        .rebuild_from_generator(&g2, 12, 6, &mut scratch)
        .unwrap();
    assert!(indexed.has_edge_check_index());
    assert_eq!(indexed, plain);
    let mut ec = vec![u32::MAX; indexed.edge_count() as usize];
    indexed.edge_checks_into(&mut ec);
    for e in 0..indexed.edge_count() {
        assert_eq!(indexed.edge_check(EdgeId(e)), plain.edge_check(EdgeId(e)));
        assert_eq!(indexed.edge_check(EdgeId(e)), Some(ec[e as usize]));
    }

    // WeightedTannerGraph preserves both states across rebuild.
    let wg1 = WeightedUniform::<Gf8, _>::new(8, Constant::new(2).unwrap(), 1, 2).unwrap();
    let wg2 = WeightedUniform::<Gf8, _>::new(12, Constant::new(3).unwrap(), 3, 4).unwrap();
    let mut wscratch = BuildScratch::<Weighted<Gf8>>::default();

    let mut wplain =
        WeightedTannerGraph::from_generator_with_scratch(&wg1, 8, 4, &mut wscratch).unwrap();
    assert!(!wplain.has_edge_check_index());
    wplain
        .rebuild_from_generator(&wg2, 12, 5, &mut wscratch)
        .unwrap();
    assert!(!wplain.has_edge_check_index());

    let mut windexed = WeightedTannerGraph::from_generator_with_scratch(&wg1, 8, 4, &mut wscratch)
        .unwrap()
        .with_edge_check_index();
    assert!(windexed.has_edge_check_index());
    let wbefore = windexed.clone();
    assert!(
        windexed
            .rebuild_from_generator(&wg2, 2, 1, &mut wscratch)
            .is_err()
    );
    assert!(windexed.has_edge_check_index());
    assert_eq!(windexed, wbefore);

    windexed
        .rebuild_from_generator(&wg2, 12, 5, &mut wscratch)
        .unwrap();
    assert!(windexed.has_edge_check_index());
    assert_eq!(windexed, wplain);
    let mut w_ec = vec![u32::MAX; windexed.edge_count() as usize];
    windexed.edge_checks_into(&mut w_ec);
    for e in 0..windexed.edge_count() {
        assert_eq!(
            windexed.topology().edge_check(EdgeId(e)),
            Some(w_ec[e as usize])
        );
    }
}

#[test]
#[should_panic(expected = "TannerGraph::edge_checks_into: expected 5 edge slots, got 4")]
fn edge_checks_into_panics_on_short_slice() {
    let g = TannerGraph::from_csr(4, &[0, 3, 5], &[0, 1, 3, 1, 2]).unwrap();
    let mut out = [0u32; 4];
    g.edge_checks_into(&mut out);
}

#[test]
#[should_panic(expected = "TannerGraph::variable_checks_into: expected 5 edge slots, got 6")]
fn variable_checks_into_panics_on_long_slice() {
    let g = TannerGraph::from_csr(4, &[0, 3, 5], &[0, 1, 3, 1, 2]).unwrap();
    let mut out = [0u32; 6];
    g.variable_checks_into(&mut out);
}

#[test]
#[should_panic(expected = "TannerGraph::edge_checks_into: expected 4 edge slots, got 3")]
fn weighted_edge_checks_into_panics_on_wrong_slice() {
    let w = |v: u8| Weighted::<Gf8>::new(Elem::<Gf8>::from_raw(v)).unwrap();
    let wg = WeightedTannerGraph::<Gf8>::from_csr(
        3,
        &[0, 2, 4],
        &[0, 2, 1, 2],
        &[w(1), w(2), w(3), w(4)],
    )
    .unwrap();
    let mut out = [0u32; 3];
    wg.edge_checks_into(&mut out);
}

#[test]
#[should_panic(expected = "TannerGraph::variable_checks_into: expected 4 edge slots, got 5")]
fn weighted_variable_checks_into_panics_on_wrong_slice() {
    let w = |v: u8| Weighted::<Gf8>::new(Elem::<Gf8>::from_raw(v)).unwrap();
    let wg = WeightedTannerGraph::<Gf8>::from_csr(
        3,
        &[0, 2, 4],
        &[0, 2, 1, 2],
        &[w(1), w(2), w(3), w(4)],
    )
    .unwrap();
    let mut out = [0u32; 5];
    wg.variable_checks_into(&mut out);
}
