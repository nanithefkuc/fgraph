use super::*;
use crate::error::GraphError;
use crate::id::{CheckId, VarId};
use crate::peel::{Peeler, PoolConfig, VariableSet, VariableState};
use crate::topology::Edges;
use crate::weight::{Bits, Lanes, Unit, Weighted};
use alloc::vec;
use core::num::NonZeroUsize;
use fgf::binary::{AES, Polynomial};
use fgf::prime::Mersenne31;
use fgf::{Elem, FieldBuffer, FiniteField};

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
use gfm::dense::Matrix;
use gfm::hybrid::Hybrid;

fn pool(span: usize) -> PoolConfig {
    let nz = NonZeroUsize::new(span).unwrap();
    PoolConfig::new(nz, nz).with_pool_capacity(span)
}

#[test]
fn bits_residual_bridges_into_gf8_hybrid_with_codec_row() {
    let mut peeler = Peeler::<Bits>::new(4, pool(16)).unwrap();
    let v0 = [0x11, 0x22, 0x33, 0x44];
    let v1 = [0x55, 0x66, 0x77, 0x88];
    let mut rhs01 = [0u8; 4];
    fgf::ops::bits::xor_assign(&mut rhs01, &v0);
    fgf::ops::bits::xor_assign(&mut rhs01, &v1);

    // Stopping set: {v0, v1} appears in check 0 only, so peeling stalls.
    peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&[VarId::new(10), VarId::new(20)], &[Unit; 2]).unwrap(),
            &rhs01,
        )
        .unwrap();
    assert!(peeler.has_stalled());

    let mut unknowns = VariableSet::new(NonZeroUsize::new(64).unwrap());
    unknowns.insert(VarId::new(10)).unwrap();
    unknowns.insert(VarId::new(20)).unwrap();

    let mut scratch = ResidualScratch::default();
    let view = peeler.residual_into(&mut scratch, &unknowns).unwrap();
    assert_eq!(view.column_count(), 2);
    assert_eq!(view.columns(), &[VarId::new(10), VarId::new(20)]);
    assert_eq!(view.row_count(), 1);
    assert_eq!(view.symbol_len(), 4);
    assert_eq!(view.ordinal(VarId::new(10)), Some(0));
    assert_eq!(view.ordinal(VarId::new(20)), Some(1));
    assert_eq!(view.ordinal(VarId::new(99)), None);

    let mut hybrid = Hybrid::<Gf8>::new(view.column_count(), view.symbol_len());
    hybrid.extend_equations(&view);
    // Codec contributes a deferred equation pinning v1 via `view.ordinal`.
    let o1 = view.ordinal(VarId::new(20)).unwrap();
    hybrid.push_deferred_field_row(&[o1], &[Elem::<Gf8>::ONE], &v1);
    let solution = hybrid.solve().unwrap();

    let learned = learn_determined(&mut peeler, &scratch, &solution).unwrap();
    assert_eq!(learned, 2);
    assert_eq!(
        peeler.variable_state(VarId::new(10)),
        VariableState::Known(&v0)
    );
    assert_eq!(
        peeler.variable_state(VarId::new(20)),
        VariableState::Known(&v1)
    );
    assert!(!peeler.has_stalled());
}

#[test]
fn odd_characteristic_unit_and_weighted_residuals_solve_via_hybrid() {
    // 2x2 full-rank system over Mersenne31 with weighted equations:
    //   2*x0 + 3*x1 = rhs0
    //   5*x0 + 7*x1 = rhs1
    let x0 = Elem::<Mersenne31>::from_raw(12345).to_raw().to_le_bytes();
    let x1 = Elem::<Mersenne31>::from_raw(67890).to_raw().to_le_bytes();
    let w = |n: u32| Weighted::<Mersenne31>::new(Elem::<Mersenne31>::from_raw(n)).unwrap();

    let mut rhs0 = [0u8; 4];
    fgf::ops::mul_add::<Mersenne31>(&mut rhs0, w(2).get(), &x0);
    fgf::ops::mul_add::<Mersenne31>(&mut rhs0, w(3).get(), &x1);
    let mut rhs1 = [0u8; 4];
    fgf::ops::mul_add::<Mersenne31>(&mut rhs1, w(5).get(), &x0);
    fgf::ops::mul_add::<Mersenne31>(&mut rhs1, w(7).get(), &x1);

    let mut peeler = Peeler::<Lanes<Mersenne31>, Weighted<Mersenne31>>::new(4, pool(16)).unwrap();
    // Deliberately unsorted variable order inside check rows to verify scratch sorting.
    peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&[VarId::new(5), VarId::new(2)], &[w(3), w(2)]).unwrap(),
            &rhs0,
        )
        .unwrap();
    peeler
        .push_check(
            CheckId::new(1),
            Edges::new(&[VarId::new(2), VarId::new(5)], &[w(5), w(7)]).unwrap(),
            &rhs1,
        )
        .unwrap();
    assert!(peeler.has_stalled());

    let cols = [VarId::new(2), VarId::new(5)];
    let mut scratch = ResidualScratch::new();
    let view = peeler.residual_for_columns(&mut scratch, &cols).unwrap();
    let mut hybrid = Hybrid::<Mersenne31>::new(view.column_count(), view.symbol_len());
    hybrid.extend_equations(&view);

    let mut values = Matrix::<Mersenne31>::zeros(2, 4 / Mersenne31::BYTES).unwrap();
    let mut determined = vec![false; 2];
    let rank = hybrid.solve_into(&mut values, &mut determined).unwrap();
    assert_eq!(rank, 2);

    let learned = learn_determined_from(&mut peeler, &scratch, &values, &determined).unwrap();
    assert_eq!(learned, 2);
    assert_eq!(
        peeler.variable_state(VarId::new(2)),
        VariableState::Known(&x0)
    );
    assert_eq!(
        peeler.variable_state(VarId::new(5)),
        VariableState::Known(&x1)
    );

    // Unit-weighted Lanes<Mersenne31> residual (x0 + x1 = sum, x1 given via codec row).
    let mut unit_peeler = Peeler::<Lanes<Mersenne31>, Unit>::new(4, pool(16)).unwrap();
    let mut sum = [0u8; 4];
    fgf::ops::add_assign::<Mersenne31>(&mut sum, &x0);
    fgf::ops::add_assign::<Mersenne31>(&mut sum, &x1);
    unit_peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&[VarId::new(0), VarId::new(1)], &[Unit; 2]).unwrap(),
            &sum,
        )
        .unwrap();
    let mut unit_scratch = ResidualScratch::new();
    let unit_view = unit_peeler
        .residual_for_columns(&mut unit_scratch, &[VarId::new(0), VarId::new(1)])
        .unwrap();
    let mut unit_hybrid = Hybrid::<Mersenne31>::new(2, 4);
    unit_hybrid.extend_equations(&unit_view);
    unit_hybrid.push_field_row(&[1], &[Elem::<Mersenne31>::ONE], &x1);
    let unit_sol = unit_hybrid.solve().unwrap();
    assert_eq!(
        learn_determined(&mut unit_peeler, &unit_scratch, &unit_sol).unwrap(),
        2
    );
    assert_eq!(
        unit_peeler.variable_state(VarId::new(0)),
        VariableState::Known(&x0)
    );
}

#[test]
fn underdetermined_solve_only_teaches_determined_columns_and_rejects_unknown_vars() {
    let mut peeler = Peeler::<Bits>::new(2, pool(16)).unwrap();
    let v0 = [0xAA, 0x55];
    let v1 = [0x12, 0x34];
    let v2 = [0x56, 0x78];
    let mut rhs = [0u8; 2];
    fgf::ops::bits::xor_assign(&mut rhs, &v1);
    fgf::ops::bits::xor_assign(&mut rhs, &v2);

    peeler
        .push_check(
            CheckId::new(0),
            Edges::new(&[VarId::new(1), VarId::new(2)], &[Unit; 2]).unwrap(),
            &rhs,
        )
        .unwrap();

    // Omitting VarId(2) from unknowns must report UnknownVariable.
    let mut scratch = ResidualScratch::new();
    assert_eq!(
        peeler
            .residual_for_columns(&mut scratch, &[VarId::new(0), VarId::new(1)])
            .unwrap_err(),
        GraphError::UnknownVariable { var: 2 }
    );

    // System with v0 determined by codec row, {v1, v2} underdetermined.
    let cols = [VarId::new(0), VarId::new(1), VarId::new(2)];
    let view = peeler.residual_for_columns(&mut scratch, &cols).unwrap();
    let mut hybrid = Hybrid::<Gf8>::new(3, 2);
    hybrid.extend_equations(&view);
    hybrid.push_binary_row(&[0], &v0);
    let sol = hybrid.solve().unwrap();
    assert!(sol.is_determined(0));
    assert!(!sol.is_determined(1));
    assert!(!sol.is_determined(2));

    let learned = learn_determined(&mut peeler, &scratch, &sol).unwrap();
    assert_eq!(learned, 1);
    assert_eq!(
        peeler.variable_state(VarId::new(0)),
        VariableState::Known(&v0)
    );
    assert_eq!(peeler.variable_state(VarId::new(1)), VariableState::Unknown);
    assert_eq!(peeler.variable_state(VarId::new(2)), VariableState::Unknown);
}

#[test]
#[should_panic(expected = "strictly increasing")]
fn residual_for_columns_panics_on_unsorted_columns() {
    let peeler = Peeler::<Bits>::new(2, pool(8)).unwrap();
    let mut scratch = ResidualScratch::new();
    let _ = peeler.residual_for_columns(&mut scratch, &[VarId::new(2), VarId::new(1)]);
}
