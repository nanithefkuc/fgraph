use super::{Membership, Peeler, PoolConfig, VariableSet, VariableState};
use crate::degree::Constant;
use crate::error::GraphError;
use crate::generate::{NeighborBuf, NeighborGen, WindowedUniform};
use crate::id::{CheckId, VarId};
use crate::topology::Edges;
use crate::weight::{Bits, Lanes, Unit, Weighted};
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroUsize;
use fgf::binary::{AES, Polynomial, Rijndael16};
use fgf::extension::Extension;
use fgf::prime::Mersenne31;
use fgf::{Elem, FiniteField};

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

const NEIGHBOR_DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;

#[derive(Debug)]
struct Repair {
    id: CheckId,
    base: u64,
    span: u32,
    rhs: Vec<u8>,
}

fn config(span: usize) -> PoolConfig {
    let bound = NonZeroUsize::new(span).unwrap();
    PoolConfig::new(bound, bound).with_pool_capacity(span)
}

fn source_symbols(count: usize, symbol_len: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|i| {
            (0..symbol_len)
                .map(|j| i.wrapping_mul(131).wrapping_add(j.wrapping_mul(17)) as u8)
                .collect()
        })
        .collect()
}

fn xor_assign(dst: &mut [u8], src: &[u8]) {
    for (to, from) in dst.iter_mut().zip(src) {
        *to ^= from;
    }
}

fn encode_stream(
    count: usize,
    symbol_len: usize,
    window: usize,
    degree: u32,
    repairs_per_source: usize,
) -> (Vec<Vec<u8>>, Vec<Repair>) {
    let sources = source_symbols(count, symbol_len);
    let mut repairs = Vec::with_capacity(count * repairs_per_source);
    let mut scratch = NeighborBuf::with_capacity(usize::try_from(degree).unwrap());
    let distribution = Constant::new(degree).unwrap();
    let mut next_check = 0u64;
    for i in 0..count {
        let end = i + 1;
        let base = end.saturating_sub(window);
        let span = u32::try_from(end - base).unwrap();
        for _ in 0..repairs_per_source {
            let id = CheckId::new(next_check);
            next_check += 1;
            let generator =
                WindowedUniform::new(base as u64, span, distribution, NEIGHBOR_DOMAIN).unwrap();
            generator.neighbors(id, &mut scratch).unwrap();
            let edges = scratch.edges().unwrap();
            let mut rhs = vec![0; symbol_len];
            for &var in edges.support() {
                xor_assign(&mut rhs, &sources[usize::try_from(var.get()).unwrap()]);
            }
            repairs.push(Repair {
                id,
                base: base as u64,
                span,
                rhs,
            });
        }
    }
    (sources, repairs)
}

fn push_repairs(peeler: &mut Peeler<Bits>, repairs: &[Repair], degree: u32) {
    let distribution = Constant::new(degree).unwrap();
    for repair in repairs {
        let generator =
            WindowedUniform::new(repair.base, repair.span, distribution, NEIGHBOR_DOMAIN).unwrap();
        peeler
            .push_check_with(repair.id, &generator, &repair.rhs)
            .unwrap();
    }
}

fn assert_full_recovery(peeler: &Peeler<Bits>, sources: &[Vec<u8>]) {
    for (i, source) in sources.iter().enumerate() {
        assert_eq!(
            peeler.variable_state(VarId::new(i as u64)),
            VariableState::Known(source),
            "variable {i} was not recovered exactly"
        );
    }
}

#[test]
fn systematic_no_loss_is_passthrough() {
    let sources = source_symbols(80, 64);
    let mut peeler = Peeler::<Bits>::new(64, config(512)).unwrap();
    for (i, source) in sources.iter().enumerate() {
        peeler.learn(VarId::new(i as u64), source.clone()).unwrap();
    }
    // Duplicate learn recycles the buffer.
    peeler.learn(VarId::new(0), sources[0].clone()).unwrap();
    assert!(peeler.take_recycled().is_some());
    assert_full_recovery(&peeler, &sources);
    assert!(!peeler.has_stalled());
    assert!(!peeler.has_recovered());
}

#[test]
fn peeling_recovers_sparse_reordered_and_cascading_losses() {
    let (sources, repairs) = encode_stream(96, 64, 32, 3, 3);
    let mut peeler = Peeler::<Bits>::new(64, config(512)).unwrap();
    for (i, source) in sources.iter().enumerate() {
        if i != 20 && i != 60 {
            peeler.learn_copy(VarId::new(i as u64), source).unwrap();
        }
    }
    push_repairs(&mut peeler, &repairs, 3);
    assert_full_recovery(&peeler, &sources);

    let mut reordered = Peeler::<Bits>::new(64, config(512)).unwrap();
    push_repairs(&mut reordered, &repairs, 3);
    for (i, source) in sources.iter().enumerate() {
        if i != 15 && i != 60 {
            reordered.learn_copy(VarId::new(i as u64), source).unwrap();
        }
    }
    assert_full_recovery(&reordered, &sources);
}

#[test]
fn stopping_set_exposes_exact_residual_rows() {
    let mut peeler = Peeler::<Bits>::new(2, config(8)).unwrap();
    let support = [VarId::new(0), VarId::new(1)];
    let weights = [Unit; 2];
    let rhs = [0xA5, 0x5A];
    let edges = Edges::new(&support, &weights).unwrap();
    peeler.push_check(CheckId::new(0), edges, &rhs).unwrap();
    peeler.push_check(CheckId::new(1), edges, &rhs).unwrap();

    assert!(peeler.has_stalled());
    assert_eq!(peeler.unresolved_count(), 2);
    assert_eq!(peeler.variable_state(support[0]), VariableState::Unknown);
    assert_eq!(peeler.variable_state(support[1]), VariableState::Unknown);
    let rows: Vec<_> = peeler.stalled_rows().collect();
    assert_eq!(rows.len(), 2);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row.check(), CheckId::new(index as u64));
        assert_eq!(row.support(), support);
        assert_eq!(row.weights(), weights);
        assert_eq!(row.rhs(), rhs);
    }
}

#[test]
fn retirement_uses_current_residual_support() {
    let mut peeler = Peeler::<Bits>::new(2, config(16)).unwrap();
    let values = [[0x11, 0x22], [0x33, 0x44], [0x55, 0x66]];
    let support = [VarId::new(0), VarId::new(2), VarId::new(3)];
    let weights = [Unit; 3];
    let mut rhs = [0u8; 2];
    for value in &values {
        xor_assign(&mut rhs, value);
    }
    peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&support, &weights).unwrap(),
            &rhs,
        )
        .unwrap();
    peeler.learn_copy(support[0], &values[0]).unwrap();
    peeler.retire_below(VarId::new(1)).unwrap();
    assert_eq!(peeler.check_count(), 1);
    peeler.learn_copy(support[1], &values[1]).unwrap();
    assert_eq!(
        peeler.variable_state(support[2]),
        VariableState::Known(&values[2])
    );

    let mut stale = Peeler::<Bits>::new(2, config(16)).unwrap();
    let stale_support = [VarId::new(0), VarId::new(2)];
    stale
        .push_check(
            CheckId::new(0),
            Edges::new(&stale_support, &[Unit; 2]).unwrap(),
            &[0x77, 0x88],
        )
        .unwrap();
    stale.retire_below(VarId::new(1)).unwrap();
    assert_eq!(stale.check_count(), 0);
    assert!(!stale.has_stalled());
    assert_eq!(stale.variable_state(VarId::new(0)), VariableState::Retired);
    assert_eq!(stale.variable_state(VarId::new(2)), VariableState::Unknown);
}

#[test]
fn explicit_check_retirement_is_final() {
    let mut peeler = Peeler::<Bits>::new(1, config(8)).unwrap();
    let support = [VarId::new(0), VarId::new(1)];
    let weights = [Unit; 2];
    peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&support, &weights).unwrap(),
            &[0xAA],
        )
        .unwrap();
    peeler.retire_check(CheckId::new(0)).unwrap();
    assert_eq!(peeler.check_count(), 0);
    peeler.learn_copy(support[0], &[0x10]).unwrap();
    peeler.learn_copy(support[1], &[0x20]).unwrap();
    assert!(matches!(
        peeler.push_check(
            CheckId::new(0),
            Edges::new(&support, &weights).unwrap(),
            &[0xAA],
        ),
        Err(GraphError::IndexRetired { .. } | GraphError::CheckRetired { .. })
    ));

    let mut vacant = Peeler::<Bits>::new(1, config(8)).unwrap();
    let s = [VarId::new(2), VarId::new(3)];
    let e = Edges::new(&s, &weights).unwrap();
    vacant.push_check(CheckId::new(2), e, &[0xAA]).unwrap();
    vacant.retire_check(CheckId::new(0)).unwrap();
    assert!(matches!(
        vacant.push_check(CheckId::new(0), e, &[0xAA]),
        Err(GraphError::IndexRetired { .. } | GraphError::CheckRetired { .. })
    ));
    vacant.push_check(CheckId::new(1), e, &[0xAA]).unwrap();
    assert_eq!(vacant.check_count(), 2);
}

#[test]
fn a_check_naming_an_already_known_variable_still_cascades() {
    let mut peeler = Peeler::<Bits>::new(2, config(16)).unwrap();
    let v0 = [0x11, 0x22];
    let v1 = [0x33, 0x44];
    let v2 = [0x55, 0x66];
    let v5 = [0x77, 0x88];
    let mut recovered = Vec::new();

    peeler.learn_copy(VarId::new(0), &v0).unwrap();
    let mut rhs = v0;
    xor_assign(&mut rhs, &v5);
    peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&[VarId::new(0), VarId::new(5)], &[Unit; 2]).unwrap(),
            &rhs,
        )
        .unwrap();
    assert!(peeler.has_recovered());
    peeler.drain_recovered_into(&mut recovered);
    assert_eq!(recovered, [VarId::new(5)]);

    let mut rhs = v5;
    xor_assign(&mut rhs, &v1);
    xor_assign(&mut rhs, &v2);
    peeler
        .push_check(
            CheckId::new(1),
            Edges::new(&[VarId::new(5), VarId::new(1), VarId::new(2)], &[Unit; 3]).unwrap(),
            &rhs,
        )
        .unwrap();
    assert!(peeler.has_stalled());

    peeler
        .push_check(
            CheckId::new(2),
            Edges::new(&[VarId::new(2)], &[Unit; 1]).unwrap(),
            &v2,
        )
        .unwrap();

    recovered.clear();
    peeler.drain_recovered_into(&mut recovered);
    assert_eq!(recovered, [VarId::new(2), VarId::new(1)]);
    assert_eq!(
        peeler.variable_state(VarId::new(1)),
        VariableState::Known(&v1)
    );
    assert_eq!(peeler.known_count(), 4);
    assert!(!peeler.has_stalled());
}

#[derive(Debug, PartialEq, Eq)]
struct Snapshot {
    known: usize,
    checks: usize,
    unresolved: usize,
    variables: Vec<(u64, Option<Vec<u8>>)>,
    rows: Vec<(u64, Vec<u64>, Vec<u8>)>,
}

fn snapshot(peeler: &Peeler<Bits>, through: u64) -> Snapshot {
    let variables = (0..=through)
        .map(|raw| {
            let value = match peeler.variable_state(VarId::new(raw)) {
                VariableState::Known(value) => Some(value.to_vec()),
                VariableState::Retired | VariableState::Unknown => None,
            };
            (raw, value)
        })
        .collect();
    let rows = peeler
        .stalled_rows()
        .map(|row| {
            (
                row.check().get(),
                row.support().iter().map(|var| var.get()).collect(),
                row.rhs().to_vec(),
            )
        })
        .collect();
    Snapshot {
        known: peeler.known_count(),
        checks: peeler.check_count(),
        unresolved: peeler.unresolved_count(),
        variables,
        rows,
    }
}

#[test]
fn malformed_mutations_leave_observable_state_unchanged() {
    let mut peeler = Peeler::<Bits>::new(4, config(8)).unwrap();
    let support = [VarId::new(3), VarId::new(4)];
    let weights = [Unit; 2];
    peeler.learn_copy(VarId::new(2), &[1, 2, 3, 4]).unwrap();
    peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&support, &weights).unwrap(),
            &[4, 3, 2, 1],
        )
        .unwrap();

    let before = snapshot(&peeler, 8);
    assert_eq!(
        peeler.learn_copy(VarId::new(5), &[1, 2, 3]),
        Err(GraphError::SymbolLengthMismatch {
            expected: 4,
            actual: 3,
        })
    );
    assert_eq!(snapshot(&peeler, 8), before);
    assert!(matches!(
        peeler.learn_copy(VarId::new(20), &[0; 4]),
        Err(GraphError::LiveSpanExceeded { .. })
    ));
    assert_eq!(snapshot(&peeler, 8), before);
    assert!(matches!(
        peeler.push_check(
            CheckId::new(20),
            Edges::new(&support, &weights).unwrap(),
            &[0; 4],
        ),
        Err(GraphError::LiveSpanExceeded { .. })
    ));
    assert_eq!(snapshot(&peeler, 8), before);

    peeler.retire_below(VarId::new(3)).unwrap();
    let retired = snapshot(&peeler, 8);
    assert!(matches!(
        peeler.learn_copy(VarId::new(2), &[0; 4]),
        Err(GraphError::IndexRetired { .. })
    ));
    assert_eq!(snapshot(&peeler, 8), retired);
    assert!(matches!(
        peeler.retire_below(VarId::new(2)),
        Err(GraphError::HorizonRegressed { .. })
    ));
    assert_eq!(snapshot(&peeler, 8), retired);
}

#[test]
fn construction_rejects_invalid_symbol_geometry() {
    assert!(matches!(
        Peeler::<Bits>::new(0, config(8)),
        Err(GraphError::ZeroSymbolLen)
    ));
    assert!(matches!(
        Peeler::<Lanes<Gf16>, Weighted<Gf16>>::new(3, config(8)),
        Err(GraphError::SymbolAlignment {
            length: 3,
            element_bytes: 2,
        })
    ));
    assert!(matches!(
        Peeler::<Lanes<Mersenne31>>::new(6, config(8)),
        Err(GraphError::SymbolAlignment {
            length: 6,
            element_bytes: 4,
        })
    ));
}

fn gf8_weights(values: &[u8]) -> Vec<Weighted<Gf8>> {
    values
        .iter()
        .map(|&v| Weighted::new(Elem::<Gf8>::from_raw(v)).unwrap())
        .collect()
}

fn weighted_gf8_rhs(terms: &[(Elem<Gf8>, &[u8])]) -> Vec<u8> {
    let mut rhs = vec![0; terms[0].1.len()];
    for &(coeff, value) in terms {
        fgf::ops::mul_add::<Gf8>(&mut rhs, coeff, value);
    }
    rhs
}

#[test]
fn weighted_gf8_peeling_folds_scales_and_cascades() {
    let values = [
        vec![0x12, 0x34, 0x56, 0x78],
        vec![0x9a, 0xbc, 0xde, 0xf0],
        vec![0x55, 0xaa, 0x11, 0x22],
    ];
    let ids = [VarId::new(0), VarId::new(1), VarId::new(2)];
    let first_weights = gf8_weights(&[3, 5]);
    let second_weights = gf8_weights(&[7, 11]);
    let singleton_weight = gf8_weights(&[13]);
    let first_rhs = weighted_gf8_rhs(&[
        (Elem::<Gf8>::from_raw(3), &values[0]),
        (Elem::<Gf8>::from_raw(5), &values[1]),
    ]);
    let second_rhs = weighted_gf8_rhs(&[
        (Elem::<Gf8>::from_raw(7), &values[1]),
        (Elem::<Gf8>::from_raw(11), &values[2]),
    ]);
    let singleton_rhs = weighted_gf8_rhs(&[(Elem::<Gf8>::from_raw(13), &values[0])]);

    let mut peeler = Peeler::<Lanes<Gf8>, Weighted<Gf8>>::new(4, config(16)).unwrap();
    peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&ids[..2], &first_weights).unwrap(),
            &first_rhs,
        )
        .unwrap();
    peeler
        .push_check(
            CheckId::new(1),
            Edges::new(&ids[1..], &second_weights).unwrap(),
            &second_rhs,
        )
        .unwrap();
    peeler
        .push_check(
            CheckId::new(2),
            Edges::new(&ids[..1], &singleton_weight).unwrap(),
            &singleton_rhs,
        )
        .unwrap();
    for (id, value) in ids.into_iter().zip(&values) {
        assert_eq!(peeler.variable_state(id), VariableState::Known(value));
    }
}

#[test]
fn odd_characteristic_peeling_recovers_exact_values_for_unit_and_weighted() {
    let x0 = Elem::<Mersenne31>::from_raw(101).to_raw().to_le_bytes();
    let x1 = Elem::<Mersenne31>::from_raw(202).to_raw().to_le_bytes();
    let x2 = Elem::<Mersenne31>::from_raw(303).to_raw().to_le_bytes();
    let ids = [VarId::new(0), VarId::new(1), VarId::new(2)];

    // Unit-weighted prime-field cascade:
    //   c0: x0 + x1
    //   c1: x1 + x2
    //   learn x0 -> peels x1 -> peels x2.
    let mut u0 = [0u8; 4];
    fgf::ops::add_assign::<Mersenne31>(&mut u0, &x0);
    fgf::ops::add_assign::<Mersenne31>(&mut u0, &x1);
    let mut u1 = [0u8; 4];
    fgf::ops::add_assign::<Mersenne31>(&mut u1, &x1);
    fgf::ops::add_assign::<Mersenne31>(&mut u1, &x2);

    let mut unit_peeler = Peeler::<Lanes<Mersenne31>, Unit>::new(4, config(8)).unwrap();
    unit_peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&ids[..2], &[Unit; 2]).unwrap(),
            &u0,
        )
        .unwrap();
    unit_peeler
        .push_check(
            CheckId::new(1),
            Edges::new(&ids[1..], &[Unit; 2]).unwrap(),
            &u1,
        )
        .unwrap();
    unit_peeler.learn_copy(ids[0], &x0).unwrap();
    assert_eq!(
        unit_peeler.variable_state(ids[1]),
        VariableState::Known(&x1)
    );
    assert_eq!(
        unit_peeler.variable_state(ids[2]),
        VariableState::Known(&x2)
    );

    // Weighted prime-field cascade:
    //   c0: 3*x0 + 5*x1
    //   c1: 7*x1 + 11*x2
    //   c2: 13*x0
    let w = |n: u32| Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(n)).unwrap();
    let mut r0 = [0u8; 4];
    fgf::ops::mul_add::<Mersenne31>(&mut r0, w(3).get(), &x0);
    fgf::ops::mul_add::<Mersenne31>(&mut r0, w(5).get(), &x1);
    let mut r1 = [0u8; 4];
    fgf::ops::mul_add::<Mersenne31>(&mut r1, w(7).get(), &x1);
    fgf::ops::mul_add::<Mersenne31>(&mut r1, w(11).get(), &x2);
    let mut r2 = [0u8; 4];
    fgf::ops::mul_add::<Mersenne31>(&mut r2, w(13).get(), &x0);

    let mut weighted =
        Peeler::<Lanes<Mersenne31>, Weighted<Mersenne31>>::new(4, config(8)).unwrap();
    weighted
        .push_check(
            CheckId::new(0),
            Edges::new(&ids[..2], &[w(3), w(5)]).unwrap(),
            &r0,
        )
        .unwrap();
    weighted
        .push_check(
            CheckId::new(1),
            Edges::new(&ids[1..], &[w(7), w(11)]).unwrap(),
            &r1,
        )
        .unwrap();
    weighted
        .push_check(
            CheckId::new(2),
            Edges::new(&ids[..1], &[w(13)]).unwrap(),
            &r2,
        )
        .unwrap();
    assert_eq!(weighted.variable_state(ids[0]), VariableState::Known(&x0));
    assert_eq!(weighted.variable_state(ids[1]), VariableState::Known(&x1));
    assert_eq!(weighted.variable_state(ids[2]), VariableState::Known(&x2));
}

#[test]
fn inconsistent_empty_rows_are_rejected_at_ingest_and_cascade() {
    // At ingest: v0 and v1 known, check claims v0 ^ v1 = wrong.
    let mut peeler = Peeler::<Bits>::new(2, config(8)).unwrap();
    peeler.learn_copy(VarId::new(0), &[0x10, 0x20]).unwrap();
    peeler.learn_copy(VarId::new(1), &[0x01, 0x02]).unwrap();
    // Consistent empty row succeeds.
    peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&[VarId::new(0), VarId::new(1)], &[Unit; 2]).unwrap(),
            &[0x11, 0x22],
        )
        .unwrap();
    // Inconsistent empty row fails and does not register the check.
    assert_eq!(
        peeler.push_check(
            CheckId::new(1),
            Edges::new(&[VarId::new(0), VarId::new(1)], &[Unit; 2]).unwrap(),
            &[0xFF, 0x22],
        ),
        Err(GraphError::InconsistentCheck { check: 1 })
    );
    assert_eq!(peeler.check_count(), 1);

    // Mid-cascade: two conflicting degree-2 checks on {v0, v1}, then learn v0.
    let mut cascade = Peeler::<Lanes<Mersenne31>, Unit>::new(4, config(8)).unwrap();
    let v0 = Elem::<Mersenne31>::from_raw(5).to_raw().to_le_bytes();
    let a = Elem::<Mersenne31>::from_raw(12).to_raw().to_le_bytes();
    let b = Elem::<Mersenne31>::from_raw(99).to_raw().to_le_bytes();
    cascade
        .push_check(
            CheckId::new(0),
            Edges::new(&[VarId::new(0), VarId::new(1)], &[Unit; 2]).unwrap(),
            &a,
        )
        .unwrap();
    cascade
        .push_check(
            CheckId::new(1),
            Edges::new(&[VarId::new(0), VarId::new(1)], &[Unit; 2]).unwrap(),
            &b,
        )
        .unwrap();
    assert!(matches!(
        cascade.learn_copy(VarId::new(0), &v0),
        Err(GraphError::InconsistentCheck { check: 0 | 1 })
    ));
    assert_eq!(cascade.unresolved_count(), 0);
}

#[test]
fn external_generator_duplicates_are_rejected_by_push_check_with() {
    struct DuplicateGen;
    impl NeighborGen for DuplicateGen {
        type Weight = Unit;
        fn neighbors(&self, _id: CheckId, out: &mut NeighborBuf<Unit>) -> Result<(), GraphError> {
            out.clear();
            out.push(VarId::new(2), Unit);
            out.push(VarId::new(2), Unit);
            Ok(())
        }
        fn max_degree(&self) -> u32 {
            2
        }
    }

    let mut peeler = Peeler::<Bits>::new(2, config(8)).unwrap();
    assert_eq!(
        peeler.push_check_with(CheckId::new(0), &DuplicateGen, &[0xAA, 0x55]),
        Err(GraphError::DuplicateVariable { var: 2 })
    );
    assert_eq!(peeler.check_count(), 0);
}

#[test]
fn variable_set_tracks_membership_ranges_and_retirement() {
    let mut set = VariableSet::new(NonZeroUsize::new(128).unwrap());
    assert!(set.is_empty());
    assert_eq!(set.max_span().get(), 128);
    assert_eq!(set.floor(), VarId::ZERO);

    assert!(set.insert(VarId::new(3)).unwrap());
    assert!(!set.insert(VarId::new(3)).unwrap());
    assert!(set.insert(VarId::new(10)).unwrap());
    assert!(set.insert(VarId::new(70)).unwrap());
    assert_eq!(set.len(), 3);
    assert!(set.contains(VarId::new(10)));
    assert_eq!(set.status(VarId::new(10)), Membership::Member);
    assert_eq!(set.status(VarId::new(11)), Membership::Vacant);
    assert_eq!(
        set.iter().collect::<Vec<_>>(),
        [VarId::new(3), VarId::new(10), VarId::new(70)]
    );
    assert_eq!(
        set.range(VarId::new(4), VarId::new(70)).collect::<Vec<_>>(),
        [VarId::new(10)]
    );

    assert!(set.remove(VarId::new(10)));
    assert!(!set.remove(VarId::new(10)));
    set.retire_below(VarId::new(5));
    assert!(set.is_retired(VarId::new(3)));
    assert_eq!(set.status(VarId::new(3)), Membership::Retired);
    assert_eq!(set.floor(), VarId::new(5));
    assert!(matches!(
        set.insert(VarId::new(3)),
        Err(GraphError::IndexRetired { index: 3, floor: 5 })
    ));
}

#[test]
fn batched_gather_fold_preserves_sign_across_slab_and_owned_known_entries() {
    // Mix Owned (`learn`) and Slab (`learn_copy`) known neighbors in the same check
    // over Mersenne31 with both unit and weighted edges.
    let vals: [[u8; 4]; 4] = [
        Elem::<Mersenne31>::from_raw(11).to_raw().to_le_bytes(),
        Elem::<Mersenne31>::from_raw(23).to_raw().to_le_bytes(),
        Elem::<Mersenne31>::from_raw(37).to_raw().to_le_bytes(),
        Elem::<Mersenne31>::from_raw(53).to_raw().to_le_bytes(),
    ];
    let ids = [VarId::new(0), VarId::new(1), VarId::new(2), VarId::new(3)];

    // Unit Mersenne31: v0 (owned), v1 (slab), v2 (slab) known; v3 peeled.
    let mut unit_rhs = [0u8; 4];
    for v in &vals {
        fgf::ops::add_assign::<Mersenne31>(&mut unit_rhs, v);
    }
    let mut unit_peeler = Peeler::<Lanes<Mersenne31>, Unit>::new(4, config(16)).unwrap();
    unit_peeler.learn(ids[0], vals[0].to_vec()).unwrap();
    unit_peeler.learn_copy(ids[1], &vals[1]).unwrap();
    unit_peeler.learn_copy(ids[2], &vals[2]).unwrap();
    unit_peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&ids, &[Unit; 4]).unwrap(),
            &unit_rhs,
        )
        .unwrap();
    assert_eq!(
        unit_peeler.variable_state(ids[3]),
        VariableState::Known(&vals[3])
    );

    // Weighted Mersenne31: v0 (owned), v1 (slab), v2 (slab) known; v3 peeled.
    let w = |n: u32| Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(n)).unwrap();
    let ws = [w(3), w(5), w(7), w(11)];
    let mut w_rhs = [0u8; 4];
    for (wi, vi) in ws.iter().zip(&vals) {
        fgf::ops::mul_add::<Mersenne31>(&mut w_rhs, wi.get(), vi);
    }
    let mut w_peeler =
        Peeler::<Lanes<Mersenne31>, Weighted<Mersenne31>>::new(4, config(16)).unwrap();
    w_peeler.learn(ids[0], vals[0].to_vec()).unwrap();
    w_peeler.learn_copy(ids[1], &vals[1]).unwrap();
    w_peeler.learn_copy(ids[2], &vals[2]).unwrap();
    w_peeler
        .push_check(CheckId::new(0), Edges::new(&ids, &ws).unwrap(), &w_rhs)
        .unwrap();
    assert_eq!(
        w_peeler.variable_state(ids[3]),
        VariableState::Known(&vals[3])
    );

    // Bits with >= 2 slab known neighbors and 1 remaining unknown, plus an empty
    // consistent check and an empty inconsistent check.
    let bvals = [[0x12u8, 0x34], [0x56, 0x78], [0x9A, 0xBC]];
    let mut brhs = [0u8; 2];
    for v in &bvals {
        xor_assign(&mut brhs, v);
    }
    let mut b_peeler = Peeler::<Bits>::new(2, config(16)).unwrap();
    b_peeler.learn_copy(ids[0], &bvals[0]).unwrap();
    b_peeler.learn_copy(ids[1], &bvals[1]).unwrap();
    b_peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&ids[..3], &[Unit; 3]).unwrap(),
            &brhs,
        )
        .unwrap();
    assert_eq!(
        b_peeler.variable_state(ids[2]),
        VariableState::Known(&bvals[2])
    );
    b_peeler
        .push_check(
            CheckId::new(1),
            Edges::new(&ids[..3], &[Unit; 3]).unwrap(),
            &brhs,
        )
        .unwrap();
    let mut bad_rhs = brhs;
    bad_rhs[0] ^= 1;
    assert_eq!(
        b_peeler.push_check(
            CheckId::new(2),
            Edges::new(&ids[..3], &[Unit; 3]).unwrap(),
            &bad_rhs,
        ),
        Err(GraphError::InconsistentCheck { check: 2 })
    );
    assert_eq!(b_peeler.check_count(), 2);

    // Retiring Owned entries recycles them into `take_recycled`.
    unit_peeler.retire_below(VarId::new(1)).unwrap();
    assert!(unit_peeler.take_recycled().is_some());
}

#[test]
fn peeler_edge_cases_cover_owned_apply_duplicates_retirement_and_pool_config() {
    let default_cfg = PoolConfig::new(
        NonZeroUsize::new(16).unwrap(),
        NonZeroUsize::new(16).unwrap(),
    );
    assert_eq!(default_cfg.pool_capacity(), None);
    let explicit_cfg = default_cfg.with_pool_capacity(4);
    assert_eq!(explicit_cfg.pool_capacity(), Some(4));

    let mut peeler = Peeler::<Bits>::new(2, config(16)).unwrap();
    let v0 = VarId::new(0);
    let v1 = VarId::new(1);
    let v2 = VarId::new(2);
    let v3 = VarId::new(3);
    let c0 = CheckId::new(0);
    let c2 = CheckId::new(2);
    let c3 = CheckId::new(3);

    // Push c0 = {v0, v1} and duplicate c0 (ignored).
    peeler
        .push_check(
            c0,
            Edges::new(&[v0, v1], &[Unit; 2]).unwrap(),
            &[0x33, 0xCC],
        )
        .unwrap();
    peeler
        .push_check(
            c0,
            Edges::new(&[v0, v1], &[Unit; 2]).unwrap(),
            &[0xFF, 0xFF],
        )
        .unwrap();
    assert_eq!(peeler.check_count(), 1);

    // Learn v0 as an owned Vec AFTER c0 is waiting on it -> exercises Owned fold in apply_known
    // and peels v1 into `recovered`.
    peeler.learn(v0, vec![0x11, 0x22]).unwrap();
    assert_eq!(
        peeler.variable_state(v1),
        VariableState::Known(&[0x22, 0xEE])
    );
    let rec: Vec<_> = peeler.drain_recovered().collect();
    assert_eq!(rec, [v1]);

    // Push c2 = {v2, v3} leaving c1 vacant, then c3 = {v0, v1} already resolved (min_var = None).
    peeler
        .push_check(
            c2,
            Edges::new(&[v2, v3], &[Unit; 2]).unwrap(),
            &[0xAA, 0x55],
        )
        .unwrap();
    peeler
        .push_check(
            c3,
            Edges::new(&[v0, v1], &[Unit; 2]).unwrap(),
            &[0x33, 0xCC],
        )
        .unwrap();
    // stalled_rows skips resolved c0/c3 and vacant c1, yielding only c2.
    assert_eq!(peeler.stalled_rows().count(), 1);

    // Retire non-front c2 -> CheckRetired on duplicate retire and push.
    peeler.retire_check(c2).unwrap();
    assert_eq!(
        peeler.retire_check(c2),
        Err(GraphError::CheckRetired { check: 2 })
    );
    assert_eq!(
        peeler.push_check(c2, Edges::new(&[v2, v3], &[Unit; 2]).unwrap(), &[0, 0]),
        Err(GraphError::CheckRetired { check: 2 })
    );

    // Retire below v2 exercises Vacant/Retired/min_var==None/min_var>=horizon paths.
    peeler.retire_below(v2).unwrap();
    // c0 was trimmed below floor -> IndexRetired on both retire_check and push_check.
    assert!(matches!(
        peeler.retire_check(c0),
        Err(GraphError::IndexRetired { index: 0, .. })
    ));
    assert!(matches!(
        peeler.push_check(c0, Edges::new(&[v2, v3], &[Unit; 2]).unwrap(), &[0, 0]),
        Err(GraphError::IndexRetired { index: 0, .. })
    ));

    // Failing external generator error propagates cleanly.
    struct ErrGen;
    impl NeighborGen for ErrGen {
        type Weight = Unit;
        fn neighbors(&self, _id: CheckId, out: &mut NeighborBuf<Unit>) -> Result<(), GraphError> {
            out.clear();
            Err(GraphError::EmptyDomain)
        }
        fn max_degree(&self) -> u32 {
            1
        }
    }
    assert_eq!(
        peeler.push_check_with(CheckId::new(4), &ErrGen, &[0, 0]),
        Err(GraphError::EmptyDomain)
    );
}
