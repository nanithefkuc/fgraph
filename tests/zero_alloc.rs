//! Steady-state allocation proofs, counted via a process-wide global allocator.
//!
//! All cases run sequentially inside one `#[test]` function so parallel threads
//! cannot contaminate the allocation counter.

use core::num::NonZeroUsize;
use fgf::binary::{AES, Polynomial};
use fgf::prime::Mersenne31;
use fgf::{Elem, FiniteField};
use fgraph::degree::Constant;
use fgraph::generate::{NeighborBuf, NeighborGen, WindowedUniform};
use fgraph::peel::{Peeler, PoolConfig, VariableState};
use fgraph::topology::{Edges, TannerGraph};
use fgraph::weight::{Bits, Lanes, Unit, Weighted};
use fgraph::{CheckId, VarId};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

thread_local! {
    // Per-thread tally: libtest runs each `#[test]` on its own worker thread,
    // so a process-global counter would also see the harness thread's
    // allocations and flake. A `const` initializer avoids lazy TLS init so
    // touching it inside the allocator hook never re-enters `alloc`.
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn alloc_count() -> usize {
    ALLOCS.with(Cell::get)
}

fn record_alloc() {
    let _ = ALLOCS.try_with(|n| n.set(n.get().wrapping_add(1)));
}

struct Counting;

// SAFETY:
// ALLOCATION CONTRACT
// SINCE: `alloc`, `alloc_zeroed`, `dealloc`, and `realloc` forward unchanged
//        layouts and pointers to `System`.
// THUS: returned storage and its release satisfy the `GlobalAlloc` contract.
// THREAD SAFETY & UNWINDING
// SINCE: `ALLOCS` is a const-initialized thread-local `Cell` updated via
//        `try_with` and wrapping arithmetic, and `System` is thread-safe.
// THUS: allocator callbacks neither race nor unwind.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

#[test]
fn steady_state_paths_are_allocation_free() {
    growing_a_unit_weight_vector_never_allocates();
    unit_weight_operations_are_free();
    warm_edge_generation_never_allocates();
    warm_bits_peeling_stream_never_allocates();
    warm_weighted_gf8_peeling_stream_never_allocates();
    warm_prime_unit_peeling_stream_never_allocates();
    tanner_graph_syndrome_evaluation_never_allocates();
    tanner_graph_edge_check_queries_never_allocates();
    #[cfg(feature = "residual")]
    warm_residual_snapshot_never_allocates();
    the_counter_observes_a_real_allocation();
}

fn warm_edge_generation_never_allocates() {
    let degree = Constant::new(5).expect("non-zero degree");
    let generator = WindowedUniform::new(1_000, 64, degree, 0xA5A5_5A5A_C3C3_3C3C)
        .expect("valid window geometry");

    let mut buf: NeighborBuf<Unit> = NeighborBuf::with_capacity(generator.max_degree() as usize);
    generator
        .neighbors(CheckId::new(0), &mut buf)
        .expect("generates");

    let before = alloc_count();
    for id in 0..10_000u64 {
        generator
            .neighbors(CheckId::new(id), &mut buf)
            .expect("generates");
        assert_eq!(buf.len(), 5);
        let edges = buf.edges().expect("generated edges validate");
        assert_eq!(edges.len(), 5);
    }
    let counted = alloc_count() - before;
    assert_eq!(
        counted, 0,
        "warm edge generation allocated {counted} times over 10k checks"
    );
}

fn growing_a_unit_weight_vector_never_allocates() {
    let mut weights: Vec<Unit> = Vec::new();
    let before = alloc_count();
    for _ in 0..1_000_000 {
        weights.push(Unit);
    }
    let counted = alloc_count() - before;
    assert_eq!(weights.len(), 1_000_000);
    assert_eq!(counted, 0, "growing Vec<Unit> allocated {counted} times");
}

fn unit_weight_operations_are_free() {
    const DEGREE: usize = 64;
    let mut support: Vec<VarId> = Vec::with_capacity(DEGREE);
    let mut weights: Vec<Unit> = Vec::with_capacity(DEGREE);

    let before = alloc_count();
    for round in 0..10_000u64 {
        support.clear();
        weights.clear();
        for i in 0..DEGREE as u64 {
            support.push(VarId::new(round * DEGREE as u64 + i));
            weights.push(Unit);
        }
        while support.len() > 1 {
            support.swap_remove(0);
            weights.swap_remove(0);
        }
    }
    let counted = alloc_count() - before;
    assert_eq!(
        counted, 0,
        "steady-state support churn allocated {counted} times"
    );
}

fn warm_bits_peeling_stream_never_allocates() {
    const SYMBOL_LEN: usize = 32;
    const WARM_BATCHES: u64 = 32;
    const MEASURED_BATCHES: u64 = 600;

    let span = NonZeroUsize::new(8).expect("non-zero span");
    let config = PoolConfig::new(span, span).with_pool_capacity(8);
    let mut peeler = Peeler::<Bits>::new(SYMBOL_LEN, config).expect("valid peeler");
    let mut recovered = Vec::with_capacity(2);

    for batch in 0..WARM_BATCHES {
        peel_two_bits(&mut peeler, &mut recovered, batch);
    }

    let before = alloc_count();
    for batch in WARM_BATCHES..WARM_BATCHES + MEASURED_BATCHES {
        peel_two_bits(&mut peeler, &mut recovered, batch);
    }
    let counted = alloc_count() - before;
    assert_eq!(
        counted, 0,
        "warmed Bits peeling stream allocated {counted} times"
    );
}

fn warm_weighted_gf8_peeling_stream_never_allocates() {
    const SYMBOL_LEN: usize = 32;
    const WARM_BATCHES: u64 = 32;
    const MEASURED_BATCHES: u64 = 600;

    let span = NonZeroUsize::new(8).expect("non-zero span");
    let config = PoolConfig::new(span, span).with_pool_capacity(8);
    let mut peeler =
        Peeler::<Lanes<Gf8>, Weighted<Gf8>>::new(SYMBOL_LEN, config).expect("valid peeler");
    let mut recovered = Vec::with_capacity(2);

    for batch in 0..WARM_BATCHES {
        peel_two_weighted_gf8(&mut peeler, &mut recovered, batch);
    }

    let before = alloc_count();
    for batch in WARM_BATCHES..WARM_BATCHES + MEASURED_BATCHES {
        peel_two_weighted_gf8(&mut peeler, &mut recovered, batch);
    }
    let counted = alloc_count() - before;
    assert_eq!(
        counted, 0,
        "warmed weighted GF(2^8) peeling stream allocated {counted} times"
    );
}

fn warm_prime_unit_peeling_stream_never_allocates() {
    const SYMBOL_LEN: usize = 32;
    const WARM_BATCHES: u64 = 32;
    const MEASURED_BATCHES: u64 = 600;

    let span = NonZeroUsize::new(8).expect("non-zero span");
    let config = PoolConfig::new(span, span).with_pool_capacity(8);
    let mut peeler = Peeler::<Lanes<Mersenne31>, Unit>::new(SYMBOL_LEN, config).expect("valid");
    let mut recovered = Vec::with_capacity(2);

    for batch in 0..WARM_BATCHES {
        peel_two_prime_unit(&mut peeler, &mut recovered, batch);
    }

    let before = alloc_count();
    for batch in WARM_BATCHES..WARM_BATCHES + MEASURED_BATCHES {
        peel_two_prime_unit(&mut peeler, &mut recovered, batch);
    }
    let counted = alloc_count() - before;
    assert_eq!(
        counted, 0,
        "warmed Mersenne31 unit peeling stream allocated {counted} times"
    );
}

fn peel_two_bits(peeler: &mut Peeler<Bits>, recovered: &mut Vec<VarId>, batch: u64) {
    const SYMBOL_LEN: usize = 32;
    let first = VarId::new(batch * 2);
    let second = VarId::new(batch * 2 + 1);
    let first_value = [batch as u8; SYMBOL_LEN];
    let second_value = [batch.wrapping_mul(17) as u8; SYMBOL_LEN];
    let mut pair_rhs = first_value;
    fgf::ops::bits::xor_assign(&mut pair_rhs, &second_value);

    peeler
        .push_check(
            CheckId::new(batch * 2),
            Edges::new(&[first, second], &[Unit; 2]).expect("valid pair"),
            &pair_rhs,
        )
        .expect("pair ingests");
    peeler
        .push_check(
            CheckId::new(batch * 2 + 1),
            Edges::new(&[first], &[Unit; 1]).expect("valid singleton"),
            &first_value,
        )
        .expect("singleton ingests");
    assert_eq!(
        peeler.variable_state(second),
        VariableState::Known(&second_value)
    );
    recovered.clear();
    peeler.drain_recovered_into(recovered);
    assert_eq!(recovered, &[first, second]);
    peeler
        .retire_below(VarId::new(batch * 2 + 2))
        .expect("monotone retirement");
}

fn peel_two_weighted_gf8(
    peeler: &mut Peeler<Lanes<Gf8>, Weighted<Gf8>>,
    recovered: &mut Vec<VarId>,
    batch: u64,
) {
    const SYMBOL_LEN: usize = 32;
    let first = VarId::new(batch * 2);
    let second = VarId::new(batch * 2 + 1);
    let first_value = [batch as u8; SYMBOL_LEN];
    let second_value = [batch.wrapping_mul(17) as u8; SYMBOL_LEN];
    let pair_weights = [
        Weighted::new(Elem::<Gf8>::from_raw(3)).expect("non-zero"),
        Weighted::new(Elem::<Gf8>::from_raw(5)).expect("non-zero"),
    ];
    let singleton_weight = [Weighted::new(Elem::<Gf8>::from_raw(7)).expect("non-zero")];
    let mut pair_rhs = [0u8; SYMBOL_LEN];
    fgf::ops::mul_add::<Gf8>(&mut pair_rhs, Elem::<Gf8>::from_raw(3), &first_value);
    fgf::ops::mul_add::<Gf8>(&mut pair_rhs, Elem::<Gf8>::from_raw(5), &second_value);
    let mut singleton_rhs = [0u8; SYMBOL_LEN];
    fgf::ops::mul_add::<Gf8>(&mut singleton_rhs, Elem::<Gf8>::from_raw(7), &first_value);

    peeler
        .push_check(
            CheckId::new(batch * 2),
            Edges::new(&[first, second], &pair_weights).expect("valid pair"),
            &pair_rhs,
        )
        .expect("pair ingests");
    peeler
        .push_check(
            CheckId::new(batch * 2 + 1),
            Edges::new(&[first], &singleton_weight).expect("valid singleton"),
            &singleton_rhs,
        )
        .expect("singleton ingests");
    assert_eq!(
        peeler.variable_state(second),
        VariableState::Known(&second_value)
    );
    recovered.clear();
    peeler.drain_recovered_into(recovered);
    assert_eq!(recovered, &[first, second]);
    peeler
        .retire_below(VarId::new(batch * 2 + 2))
        .expect("monotone retirement");
}

fn peel_two_prime_unit(
    peeler: &mut Peeler<Lanes<Mersenne31>, Unit>,
    recovered: &mut Vec<VarId>,
    batch: u64,
) {
    const SYMBOL_LEN: usize = 32;
    let first = VarId::new(batch * 2);
    let second = VarId::new(batch * 2 + 1);
    let mut first_value = [0u8; SYMBOL_LEN];
    let mut second_value = [0u8; SYMBOL_LEN];
    for (idx, chunk) in first_value.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let e = Elem::<Mersenne31>::from_raw(((batch as u32) * 13 + idx as u32 + 1) & 0x7FFF_FFFF);
        *chunk = e.to_raw().to_le_bytes();
    }
    for (idx, chunk) in second_value.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let e = Elem::<Mersenne31>::from_raw(((batch as u32) * 29 + idx as u32 + 3) & 0x7FFF_FFFF);
        *chunk = e.to_raw().to_le_bytes();
    }
    let mut pair_rhs = first_value;
    fgf::ops::add_assign::<Mersenne31>(&mut pair_rhs, &second_value);

    peeler
        .push_check(
            CheckId::new(batch * 2),
            Edges::new(&[first, second], &[Unit; 2]).expect("valid pair"),
            &pair_rhs,
        )
        .expect("pair ingests");
    peeler
        .push_check(
            CheckId::new(batch * 2 + 1),
            Edges::new(&[first], &[Unit; 1]).expect("valid singleton"),
            &first_value,
        )
        .expect("singleton ingests");
    assert_eq!(
        peeler.variable_state(second),
        VariableState::Known(&second_value)
    );
    recovered.clear();
    peeler.drain_recovered_into(recovered);
    assert_eq!(recovered, &[first, second]);
    peeler
        .retire_below(VarId::new(batch * 2 + 2))
        .expect("monotone retirement");
}

fn tanner_graph_syndrome_evaluation_never_allocates() {
    let graph = TannerGraph::from_csr(7, &[0, 4, 8, 12], &[0, 2, 4, 6, 1, 2, 5, 6, 3, 4, 5, 6])
        .expect("valid Hamming graph");
    let symbols = vec![0x5Au8; 7 * 64];
    let mut out = vec![0u8; 3 * 64];
    let bits = [1u8, 0, 1, 0, 1, 0, 1];
    let mut hard = [0u8; 3];

    let before = alloc_count();
    for _ in 0..1_000 {
        graph.syndrome_hard(&bits, &mut hard);
        graph.eval_all_bits(&symbols, 64, &mut out);
        graph.eval_all_lanes::<Gf8>(&symbols, 64, &mut out);
    }
    let counted = alloc_count() - before;
    assert_eq!(
        counted, 0,
        "TannerGraph syndrome evaluation allocated {counted} times"
    );
}

fn tanner_graph_edge_check_queries_never_allocates() {
    use fgraph::EdgeId;

    let graph = TannerGraph::from_csr(7, &[0, 4, 8, 12], &[0, 2, 4, 6, 1, 2, 5, 6, 3, 4, 5, 6])
        .expect("valid Hamming graph");
    let indexed = graph.clone().with_edge_check_index();
    let edges = graph.edge_count();
    let mut edge_checks = vec![0u32; edges as usize];
    let mut var_checks = vec![0u32; edges as usize];

    let before = alloc_count();
    for _ in 0..1_000 {
        for e in 0..edges {
            std::hint::black_box(graph.edge_check(EdgeId::new(e)));
            std::hint::black_box(indexed.edge_check(EdgeId::new(e)));
        }
        graph.edge_checks_into(&mut edge_checks);
        indexed.edge_checks_into(&mut edge_checks);
        graph.variable_checks_into(&mut var_checks);
        indexed.variable_checks_into(&mut var_checks);
        std::hint::black_box((&edge_checks, &var_checks));
    }
    let counted = alloc_count() - before;
    assert_eq!(
        counted, 0,
        "TannerGraph edge_check queries allocated {counted} times"
    );
}

#[cfg(feature = "residual")]
fn warm_residual_snapshot_never_allocates() {
    use fgraph::peel::VariableSet;
    use fgraph::residual::ResidualScratch;
    use gfm::hybrid::SparseEquationSource;

    let span = NonZeroUsize::new(64).expect("non-zero");
    let config = PoolConfig::new(span, span).with_pool_capacity(16);
    let mut peeler = Peeler::<Bits>::new(32, config).expect("valid");
    let mut unknowns = VariableSet::new(span);
    let mut scratch = ResidualScratch::new();

    for round in 0..16u64 {
        let base = round * 2;
        let ids = [VarId::new(base), VarId::new(base + 1)];
        unknowns.insert(ids[0]).expect("insert");
        unknowns.insert(ids[1]).expect("insert");
        peeler
            .push_check(
                CheckId::new(round),
                Edges::new(&ids, &[Unit; 2]).expect("edges"),
                &[0xAA; 32],
            )
            .expect("push");
        let view = peeler
            .residual_into(&mut scratch, &unknowns)
            .expect("snapshot");
        let mut seen = 0usize;
        <fgraph::residual::ResidualView<'_, Bits, Unit> as SparseEquationSource<Gf8>>::for_each_equation(
            &view,
            &mut |_| seen += 1,
        );
        assert_eq!(seen, 1);
        peeler.retire_below(VarId::new(base + 2)).expect("retire");
        unknowns.retire_below(VarId::new(base + 2));
    }

    let before = alloc_count();
    for round in 16..400u64 {
        let base = round * 2;
        let ids = [VarId::new(base), VarId::new(base + 1)];
        unknowns.insert(ids[0]).expect("insert");
        unknowns.insert(ids[1]).expect("insert");
        peeler
            .push_check(
                CheckId::new(round),
                Edges::new(&ids, &[Unit; 2]).expect("edges"),
                &[0xAA; 32],
            )
            .expect("push");
        let view = peeler
            .residual_into(&mut scratch, &unknowns)
            .expect("snapshot");
        let mut seen = 0usize;
        <fgraph::residual::ResidualView<'_, Bits, Unit> as SparseEquationSource<Gf8>>::for_each_equation(
            &view,
            &mut |_| seen += 1,
        );
        assert_eq!(seen, 1);
        peeler.retire_below(VarId::new(base + 2)).expect("retire");
        unknowns.retire_below(VarId::new(base + 2));
    }
    let counted = alloc_count() - before;
    assert_eq!(
        counted, 0,
        "warmed residual snapshot allocated {counted} times"
    );
}

fn the_counter_observes_a_real_allocation() {
    let mut bytes: Vec<u8> = Vec::new();
    let before = alloc_count();
    for i in 0..1_000_000u32 {
        bytes.push(std::hint::black_box(i as u8));
    }
    let bytes = std::hint::black_box(bytes);
    let counted = alloc_count() - before;
    assert_eq!(bytes.len(), 1_000_000);
    assert!(
        counted > 0,
        "a growing Vec<u8> must allocate; the counter is not working"
    );
}
