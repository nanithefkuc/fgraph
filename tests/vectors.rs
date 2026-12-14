//! Frozen vectors for the deterministic edge-generation machinery.
//!
//! Both peers regenerate a check symbol's edge set from its id, so the PRNG,
//! the sampling algorithm, and the draw order are wire properties. **A change
//! that moves a value in `tests/data/` is a format break for every downstream
//! consumer, not a refactor.**

use fgraph::degree::RobustSoliton;
use fgraph::generate::{
    NeighborBuf, NeighborGen, SplitMix64, Uniform, distinct_offsets, distinct_offsets_seeded,
    seed_for,
};
use fgraph::peel::{Peeler, PoolConfig, VariableState};
use fgraph::topology::Edges;
use fgraph::weight::{Bits, Unit};
use fgraph::{CheckId, GraphError, VarId};
use std::num::{NonZeroU32, NonZeroUsize};

const DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;

fn fixture(name: &str) -> Vec<Vec<String>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/");
    let text = std::fs::read_to_string(format!("{path}{name}"))
        .unwrap_or_else(|e| panic!("fixture {name} unreadable: {e}"));
    let rows: Vec<Vec<String>> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.split_whitespace().map(str::to_owned).collect())
        .collect();
    assert!(!rows.is_empty(), "fixture {name} has no data rows");
    rows
}

fn hex(s: &str) -> u64 {
    let body = s.strip_prefix("0x").unwrap_or(s);
    u64::from_str_radix(body, 16).unwrap_or_else(|e| panic!("bad hex {s:?}: {e}"))
}

fn dec<T: std::str::FromStr>(s: &str) -> T
where
    T::Err: std::fmt::Display,
{
    s.parse()
        .unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))
}

#[test]
fn splitmix64_streams_are_frozen() {
    let rows = fixture("splitmix64.txt");
    for row in &rows {
        let seed = hex(&row[0]);
        let expected: Vec<u64> = row[1..].iter().map(|s| hex(s)).collect();
        let mut rng = SplitMix64::new(seed);
        let got: Vec<u64> = (0..expected.len()).map(|_| rng.next_u64()).collect();
        assert_eq!(got, expected, "next_u64 stream changed for seed {seed:#x}");
    }
}

#[test]
fn below_streams_are_frozen() {
    let rows = fixture("below.txt");
    for row in &rows {
        let seed = hex(&row[0]);
        let bound = NonZeroU32::new(dec(&row[1])).expect("fixture bound must be non-zero");
        let expected: Vec<u32> = row[2..].iter().map(|s| dec(s)).collect();
        let mut rng = SplitMix64::new(seed);
        let got: Vec<u32> = (0..expected.len()).map(|_| rng.below(bound)).collect();
        assert_eq!(
            got, expected,
            "below({bound}) stream changed for seed {seed:#x}"
        );
    }
}

#[test]
fn edge_offsets_are_frozen() {
    let rows = fixture("offsets.txt");
    for row in &rows {
        let id: u64 = dec(&row[0]);
        let span: u32 = dec(&row[1]);
        let k: usize = dec(&row[2]);
        let expected: Vec<u32> = row[3..].iter().map(|s| dec(s)).collect();
        assert_eq!(
            expected.len(),
            k,
            "fixture row for id {id} disagrees with k"
        );

        let mut got = vec![0u32; k];
        distinct_offsets_seeded(seed_for(id, DOMAIN), span, &mut got)
            .expect("fixture geometry must be valid");
        assert_eq!(
            got, expected,
            "edge set changed for check {id} over span {span}"
        );
    }
}

#[test]
fn seeded_and_borrowed_sampling_agree() {
    for id in 0..256u64 {
        for span in [1u32, 2, 8, 16, 64, 1024] {
            for k in [0usize, 1, 2, 3, 4] {
                if (span as usize) < k {
                    continue;
                }
                let seed = seed_for(id, DOMAIN);

                let mut via_seed = vec![0u32; k];
                distinct_offsets_seeded(seed, span, &mut via_seed).expect("valid geometry");

                let mut via_borrow = vec![0u32; k];
                let mut rng = SplitMix64::new(seed);
                distinct_offsets(&mut rng, span, &mut via_borrow).expect("valid geometry");

                assert_eq!(via_seed, via_borrow, "id {id}, span {span}, k {k}");
            }
        }
    }
}

#[test]
fn empty_request_consumes_no_draws() {
    let mut rng = SplitMix64::new(seed_for(7, DOMAIN));
    distinct_offsets(&mut rng, 64, &mut []).expect("zero offsets is always satisfiable");

    let mut got = [0u32; 3];
    distinct_offsets(&mut rng, 16, &mut got).expect("valid geometry");
    assert_eq!(got, [3, 8, 15], "an empty request perturbed the stream");
}

#[test]
fn oversized_request_is_rejected_without_output() {
    let mut rng = SplitMix64::new(1);
    let before = rng.next_u64();
    let mut rng = SplitMix64::new(1);

    let mut out = [u32::MAX; 4];
    let err = distinct_offsets(&mut rng, 3, &mut out).expect_err("4 offsets from span 3");
    assert!(matches!(
        err,
        GraphError::SampleSpanTooSmall {
            span: 3,
            requested: 4
        }
    ));
    assert_eq!(out, [u32::MAX; 4], "output was modified on a rejected call");
    assert_eq!(
        rng.next_u64(),
        before,
        "generator was advanced on a rejected call"
    );
}

#[test]
fn robust_soliton_lt_recovery_rate_is_pinned() {
    const K: u64 = 256;
    const SYMBOL_LEN: usize = 8;
    const C_Q32: u32 = 214_748_365;
    const DELTA_Q32: u32 = 1 << 31;

    let degree = RobustSoliton::from_q32(K as u32, C_Q32, DELTA_Q32).expect("valid parameters");
    let generator = Uniform::new(K, degree, DOMAIN).expect("valid geometry");
    let span = NonZeroUsize::new(4096).expect("non-zero span");
    let mut buf = NeighborBuf::<Unit>::with_capacity(K as usize);

    let mut recovered_by_overhead = Vec::new();
    for overhead_percent in [0u64, 5, 10, 20, 40] {
        let checks = K + K * overhead_percent / 100;
        let mut full = 0u32;
        for trial in 0..16u64 {
            let mut peeler =
                Peeler::<Bits>::new(SYMBOL_LEN, PoolConfig::new(span, span)).expect("valid");
            let base = trial * 100_000;
            for j in 0..checks {
                let id = CheckId::new(base + j);
                generator.neighbors(id, &mut buf).expect("valid geometry");
                let mut rhs = [0u8; SYMBOL_LEN];
                for var in buf.support() {
                    for (out, byte) in rhs.iter_mut().zip(symbol(var.get())) {
                        *out ^= byte;
                    }
                }
                let edges = Edges::new(buf.support(), buf.weights()).expect("generated edges");
                peeler.push_check(id, edges, &rhs).expect("bounded ingest");
            }
            let mut known = 0u64;
            for v in 0..K {
                if let VariableState::Known(value) = peeler.variable_state(VarId::new(v)) {
                    assert_eq!(value, symbol(v), "peeling recovered a wrong value for {v}");
                    known += 1;
                }
            }
            full += u32::from(known == K);
        }
        recovered_by_overhead.push((overhead_percent, full));
    }

    assert_eq!(
        recovered_by_overhead,
        vec![(0, 0), (5, 0), (10, 0), (20, 10), (40, 16)],
        "LT recovery rate moved for K={K}"
    );
}

fn symbol(v: u64) -> [u8; 8] {
    (v.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5A5A_A5A5_3C3C_C3C3).to_le_bytes()
}
