use super::*;
use crate::degree::{Constant, DegreeDistribution};
use crate::error::GraphError;
use crate::id::{CheckId, VarId};
use crate::topology::Edges;
use crate::weight::Unit;
use alloc::vec;
use alloc::vec::Vec;

const DOMAIN_SEP: u64 = 0xA5A5_5A5A_C3C3_3C3C;

fn c(d: u32) -> Constant {
    Constant::new(d).expect("non-zero test degree")
}

#[derive(Debug)]
struct ZeroDegree;

impl DegreeDistribution for ZeroDegree {
    fn sample(&self, _rng: &mut SplitMix64) -> u32 {
        0
    }
    fn max_degree(&self) -> u32 {
        0
    }
}

#[derive(Debug)]
struct MisbehavingZeroSample;

impl DegreeDistribution for MisbehavingZeroSample {
    fn sample(&self, _rng: &mut SplitMix64) -> u32 {
        0
    }
    fn max_degree(&self) -> u32 {
        3
    }
}

#[derive(Debug)]
struct DrawingDegree(u32);

impl DegreeDistribution for DrawingDegree {
    fn sample(&self, rng: &mut SplitMix64) -> u32 {
        let _ = rng.next_u64();
        self.0
    }
    fn max_degree(&self) -> u32 {
        self.0
    }
}

#[test]
fn edges_accept_a_well_formed_set() {
    let support = [VarId::new(4), VarId::new(1), VarId::new(9)];
    let weights = [Unit; 3];
    let e = Edges::new(&support, &weights).unwrap();
    assert_eq!(e.len(), 3);
    assert!(!e.is_empty());
    assert_eq!(e.support(), &support);
    assert_eq!(e.min_var(), VarId::new(1));
    assert_eq!(
        e.iter().collect::<Vec<_>>(),
        [
            (VarId::new(4), Unit),
            (VarId::new(1), Unit),
            (VarId::new(9), Unit),
        ]
    );
}

#[test]
fn edges_reject_length_mismatch_empty_and_duplicate() {
    let support = [VarId::new(1), VarId::new(2)];
    let weights = [Unit; 1];
    assert_eq!(
        Edges::new(&support, &weights),
        Err(GraphError::EdgeLengthMismatch {
            support: 2,
            weights: 1,
        })
    );
    assert_eq!(Edges::<Unit>::new(&[], &[]), Err(GraphError::EmptySupport));
    assert_eq!(
        Edges::new(&[VarId::new(3), VarId::new(7), VarId::new(3)], &[Unit; 3]),
        Err(GraphError::DuplicateVariable { var: 3 })
    );
}

#[test]
fn neighbor_buf_round_trips_and_validates_external_mutations() {
    let mut buf: NeighborBuf<Unit> = NeighborBuf::with_capacity(4);
    assert!(buf.is_empty());
    buf.push(VarId::new(2), Unit);
    buf.push(VarId::new(5), Unit);
    assert_eq!(buf.len(), 2);
    assert_eq!(buf.support(), &[VarId::new(2), VarId::new(5)]);
    assert_eq!(buf.weights(), &[Unit, Unit]);
    assert_eq!(buf.edges().unwrap().len(), 2);

    // Duplicate pushed externally must be caught by `edges()`.
    buf.push(VarId::new(2), Unit);
    assert_eq!(buf.edges(), Err(GraphError::DuplicateVariable { var: 2 }));

    buf.clear();
    assert!(buf.is_empty());
    assert_eq!(buf.edges(), Err(GraphError::EmptySupport));
}

#[test]
fn neighbor_buf_scratch_grows_and_persists() {
    let mut buf: NeighborBuf<Unit> = NeighborBuf::new();
    buf.offset_scratch(4).copy_from_slice(&[9, 8, 7, 6]);
    buf.fill_from_offsets(3, Unit, |o| VarId::new(u64::from(o) * 10));
    assert_eq!(
        buf.support(),
        &[VarId::new(90), VarId::new(80), VarId::new(70)]
    );
    assert_eq!(buf.weights().len(), 3);
    let scratch = buf.offset_scratch(2);
    assert_eq!(scratch.len(), 2);
}

#[test]
fn uniform_rejects_bad_geometry_and_zero_sampled_degree() {
    assert_eq!(
        Uniform::new(0, c(1), 0).map(|_| ()),
        Err(GraphError::EmptyDomain)
    );
    assert_eq!(
        Uniform::new(16, ZeroDegree, 0).map(|_| ()),
        Err(GraphError::ZeroDegree)
    );
    assert_eq!(
        Uniform::new(4, c(5), 0).map(|_| ()),
        Err(GraphError::DegreeExceedsDomain {
            degree: 5,
            domain: 4,
        })
    );
    assert_eq!(
        Uniform::new(u64::from(u32::MAX) + 1, c(3), 0).map(|_| ()),
        Err(GraphError::DomainTooLarge {
            domain: u64::from(u32::MAX) + 1,
            max: u64::from(u32::MAX),
        })
    );

    let g = Uniform::new(8, MisbehavingZeroSample, 0).unwrap();
    let mut buf = NeighborBuf::new();
    assert_eq!(
        g.neighbors(CheckId::ZERO, &mut buf),
        Err(GraphError::EmptySupport)
    );
    assert!(buf.is_empty());
}

#[test]
fn uniform_accepts_degree_equal_to_domain() {
    let g = Uniform::new(8, c(8), DOMAIN_SEP).unwrap();
    let mut buf = NeighborBuf::with_capacity(g.max_degree() as usize);
    g.neighbors(CheckId::new(3), &mut buf).unwrap();
    let mut got: Vec<u64> = buf.support().iter().map(|v| v.get()).collect();
    got.sort_unstable();
    assert_eq!(got, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(g.domain(), 8);
    assert_eq!(buf.edges().unwrap().len(), 8);
}

#[test]
fn windowed_uniform_rejects_bad_geometry_and_clamps_degree() {
    assert_eq!(
        WindowedUniform::new(0, 0, c(1), 0).map(|_| ()),
        Err(GraphError::EmptyDomain)
    );
    assert_eq!(
        WindowedUniform::new(0, 8, ZeroDegree, 0).map(|_| ()),
        Err(GraphError::ZeroDegree)
    );
    assert_eq!(
        WindowedUniform::new(u64::MAX, 2, c(1), 0).map(|_| ()),
        Err(GraphError::DomainOverflow {
            base: u64::MAX,
            span: 2,
        })
    );
    let g = WindowedUniform::new(u64::MAX, 1, c(1), DOMAIN_SEP).unwrap();
    let mut buf = NeighborBuf::with_capacity(1);
    g.neighbors(CheckId::new(0), &mut buf).unwrap();
    assert_eq!(buf.support(), &[VarId::new(u64::MAX)]);

    let g = WindowedUniform::new(100, 2, c(5), DOMAIN_SEP).unwrap();
    assert_eq!(g.base(), 100);
    assert_eq!(g.span(), 2);
    assert_eq!(g.max_degree(), 2);
    g.neighbors(CheckId::new(0), &mut buf).unwrap();
    assert_eq!(buf.len(), 2);
    let mut got: Vec<u64> = buf.support().iter().map(|v| v.get()).collect();
    got.sort_unstable();
    assert_eq!(got, [100, 101]);
}

#[test]
fn windowed_uniform_matches_the_frozen_offsets() {
    let cases: &[(u64, u32, usize, &[u64])] = &[
        (5, 16, 3, &[12, 8, 10]),
        (6, 16, 3, &[6, 7, 12]),
        (7, 16, 3, &[3, 8, 15]),
        (42, 64, 3, &[1, 8, 7]),
        (43, 64, 4, &[25, 17, 26, 47]),
        (1000, 64, 1, &[20]),
        (u64::MAX, 64, 3, &[44, 21, 63]),
    ];

    for &(id, span, k, expected) in cases {
        for base in [0u64, 1, 1_000, 1 << 40] {
            let g = WindowedUniform::new(base, span, c(k as u32), DOMAIN_SEP).unwrap();
            let mut buf = NeighborBuf::with_capacity(k);
            g.neighbors(CheckId::new(id), &mut buf).unwrap();

            let got: Vec<u64> = buf.support().iter().map(|v| v.get()).collect();
            let want: Vec<u64> = expected.iter().map(|o| base + o).collect();
            assert_eq!(got, want, "check {id}, span {span}, base {base}");
        }
    }
}

#[test]
fn windowed_uniform_matches_frozen_clamped_offsets() {
    let mut buf = NeighborBuf::with_capacity(8);

    let g = WindowedUniform::new(0, 2, c(3), DOMAIN_SEP).unwrap();
    g.neighbors(CheckId::new(0), &mut buf).unwrap();
    assert_eq!(buf.len(), 2);
    let mut got: Vec<u64> = buf.support().iter().map(|v| v.get()).collect();
    got.sort_unstable();
    assert_eq!(got, [0, 1]);

    let g = WindowedUniform::new(0, 3, c(2), DOMAIN_SEP).unwrap();
    g.neighbors(CheckId::new(0), &mut buf).unwrap();
    let got: Vec<u64> = buf.support().iter().map(|v| v.get()).collect();
    assert_eq!(got, [1, 2]);

    let g = WindowedUniform::new(0, 1, c(4), DOMAIN_SEP).unwrap();
    g.neighbors(CheckId::new(0), &mut buf).unwrap();
    assert_eq!(buf.support(), &[VarId::ZERO]);

    let g = WindowedUniform::new(0, 8, c(40), DOMAIN_SEP).unwrap();
    g.neighbors(CheckId::new(7), &mut buf).unwrap();
    let got: Vec<u64> = buf.support().iter().map(|v| v.get()).collect();
    assert_eq!(got, [0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn uniform_matches_frozen_offsets_and_is_reproducible() {
    let g = Uniform::new(64, c(3), DOMAIN_SEP).unwrap();
    let mut buf = NeighborBuf::with_capacity(3);
    g.neighbors(CheckId::new(42), &mut buf).unwrap();
    assert_eq!(
        buf.support(),
        &[VarId::new(1), VarId::new(8), VarId::new(7)]
    );

    let a = WindowedUniform::new(10, 32, c(4), DOMAIN_SEP).unwrap();
    let b = WindowedUniform::new(10, 32, c(4), DOMAIN_SEP).unwrap();
    let mut buf_a = NeighborBuf::new();
    let mut buf_b = NeighborBuf::new();
    for id in 0..200u64 {
        a.neighbors(CheckId::new(id), &mut buf_a).unwrap();
        b.neighbors(CheckId::new(id), &mut buf_b).unwrap();
        assert_eq!(buf_a.support(), buf_b.support());
    }
}

#[test]
fn domain_separation_and_drawing_degree_shift_offsets() {
    let a = WindowedUniform::new(0, 64, c(3), DOMAIN_SEP).unwrap();
    let b = WindowedUniform::new(0, 64, c(3), !DOMAIN_SEP).unwrap();
    let mut buf_a = NeighborBuf::new();
    let mut buf_b = NeighborBuf::new();
    let mut differ = 0;
    for id in 0..64u64 {
        a.neighbors(CheckId::new(id), &mut buf_a).unwrap();
        b.neighbors(CheckId::new(id), &mut buf_b).unwrap();
        if buf_a.support() != buf_b.support() {
            differ += 1;
        }
    }
    assert!(differ > 50);

    let drawing = WindowedUniform::new(0, 64, DrawingDegree(3), DOMAIN_SEP).unwrap();
    a.neighbors(CheckId::new(42), &mut buf_a).unwrap();
    drawing.neighbors(CheckId::new(42), &mut buf_b).unwrap();
    assert_ne!(buf_a.support(), buf_b.support());
}

#[test]
fn generator_agrees_with_raw_sampling() {
    let g = Uniform::new(1024, c(40), DOMAIN_SEP).unwrap();
    let mut buf = NeighborBuf::new();
    g.neighbors(CheckId::new(12345), &mut buf).unwrap();

    let mut raw = vec![0u32; 40];
    distinct_offsets_seeded(seed_for(12345, DOMAIN_SEP), 1024, &mut raw).unwrap();

    let got: Vec<u32> = buf.support().iter().map(|v| v.get() as u32).collect();
    assert_eq!(got, raw);
}

#[test]
fn failing_generator_leaves_buffer_cleared() {
    struct Failing;

    impl NeighborGen for Failing {
        type Weight = Unit;
        fn neighbors(&self, _id: CheckId, out: &mut NeighborBuf<Unit>) -> Result<(), GraphError> {
            out.clear();
            out.push(VarId::new(1), Unit);
            out.clear();
            Err(GraphError::EmptyDomain)
        }
        fn max_degree(&self) -> u32 {
            2
        }
    }

    let mut buf = NeighborBuf::with_capacity(4);
    buf.push(VarId::new(99), Unit);
    assert_eq!(
        Failing.neighbors(CheckId::new(0), &mut buf),
        Err(GraphError::EmptyDomain)
    );
    assert!(buf.is_empty());
    assert_eq!(buf.edges(), Err(GraphError::EmptySupport));

    let g = Uniform::new(16, c(2), DOMAIN_SEP).unwrap();
    g.neighbors(CheckId::new(1), &mut buf).unwrap();
    assert_eq!(buf.len(), 2);
}
