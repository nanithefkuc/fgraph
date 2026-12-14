//! Shared fixtures, native AFF3CT bindings, and correctness checks for the
//! `fgraph` permissive competitor comparison suite.

use std::ffi::c_void;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;

use fgf::binary::{AES, Polynomial};
use fgf::prime::Mersenne31;
use fgf::{Elem, Field, FiniteField};
use fgraph::degree::{Constant, RobustSoliton};
use fgraph::generate::{
    NeighborBuf, NeighborGen, SplitMix64, Uniform, WeightedUniform, WeightedWindowedUniform,
    WindowedUniform,
};
use fgraph::peel::{Peeler, PoolConfig, VariableSet, VariableState};
use fgraph::residual::{ResidualScratch, learn_determined};
use fgraph::topology::{Edges, TannerGraph, WeightedTannerGraph};
use fgraph::weight::{Bits, Lanes, Unit, Weighted};
use fgraph::{CheckId, VarId};
use fountain_engine::decoder::Decoder as FeDecoder;
use fountain_engine::encoder::Encoder as FeEncoder;
use fountain_engine::traits::{CodeScheme, HDPC, LDPC};
use fountain_engine::types::{CodeParams, CodeType, DecodeStatus, DecodingConfig};
use fountain_operators::SlabDataOperator;
use fountain_scheme::lt_scheme::DeterministicLTCode;
use fountaincode::ltcode::{
    CatchResult as FcCatchResult, Decoder as FcDecoder, Encoder as FcEncoder,
    EncoderType as FcEncoderType,
};
use gfm::hybrid::Hybrid;
use ldpc_toolbox::sparse::SparseMatrix as LdpcToolboxMatrix;
use sprs::{CsMat, TriMat};

/// AES-polynomial GF(2^8), matching `fgraph` and `gfm` conventions.
pub type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

/// Deterministic topology domain separator.
pub const DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;

/// Deterministic coefficient domain separator.
pub const COEFF_DOMAIN: u64 = 0x5A5A_A5A5_3C3C_C3C3;

/// Pinned `aff3ct` revision built by `build.rs`.
pub const AFF3CT_REVISION: &str = env!("AFF3CT_REVISION");

/// `fgraph` package version read from `../../Cargo.toml`.
pub const FGRAPH_VERSION: &str = env!("FGRAPH_VERSION");

/// UQ0.32 encoding of `0.1` (`round(0.1 * 2^32)`), matching `fountain_scheme`'s
/// `DeterministicLTCode::new_from_robust_soliton` (`c = 0.1`).
pub const SOLITON_C_Q32: u32 = 429_496_730;

/// UQ0.32 encoding of `0.5` (`1 << 31`), matching `fountain_scheme`'s
/// `DeterministicLTCode::new_from_robust_soliton` (`delta = 0.5`).
pub const SOLITON_DELTA_Q32: u32 = 1u32 << 31;

unsafe extern "C" {
    fn aff3ct_sparse_build(
        n_vars: usize,
        n_checks: usize,
        check_offsets: *const usize,
        check_vars: *const u32,
    ) -> *mut c_void;
    fn aff3ct_sparse_free(ptr: *mut c_void);
    fn aff3ct_check_hard(ptr: *const c_void, bits: *const u8) -> u8;
    fn aff3ct_syndrome_hard(ptr: *const c_void, bits: *const u8, out: *mut u8);
}

/// Owned RAII handle to an upstream `aff3ct::tools::Sparse_matrix`.
pub struct Aff3ctSparse {
    ptr: *mut c_void,
    n_vars: usize,
    n_checks: usize,
}

impl Aff3ctSparse {
    /// Build an AFF3CT `Sparse_matrix` from CSR check-row slices.
    #[must_use]
    pub fn build(n_vars: u32, offsets: &[usize], vars: &[u32]) -> Self {
        let n_checks = offsets.len().saturating_sub(1);
        let ptr = unsafe {
            aff3ct_sparse_build(n_vars as usize, n_checks, offsets.as_ptr(), vars.as_ptr())
        };
        assert!(!ptr.is_null(), "aff3ct_sparse_build returned null");
        Self {
            ptr,
            n_vars: n_vars as usize,
            n_checks,
        }
    }

    /// Evaluate `aff3ct::tools::LDPC_syndrome::check_hard`.
    #[must_use]
    pub fn check_hard(&self, bits: &[u8]) -> bool {
        assert_eq!(bits.len(), self.n_vars);
        unsafe { aff3ct_check_hard(self.ptr, bits.as_ptr()) != 0 }
    }

    /// Compute the full binary syndrome vector over `H[c]`.
    pub fn syndrome_hard(&self, bits: &[u8], out: &mut [u8]) {
        assert_eq!(bits.len(), self.n_vars);
        assert_eq!(out.len(), self.n_checks);
        unsafe { aff3ct_syndrome_hard(self.ptr, bits.as_ptr(), out.as_mut_ptr()) };
    }
}

impl Drop for Aff3ctSparse {
    fn drop(&mut self) {
        unsafe { aff3ct_sparse_free(self.ptr) };
    }
}

/// Deterministic byte buffer generator.
#[must_use]
pub fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed);
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        let bytes = rng.next_u64().to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    out
}

/// Deterministic canonical `Mersenne31` packed-lane byte buffer (`len` must be a multiple of 4).
#[must_use]
pub fn deterministic_m31_bytes(len: usize, seed: u64) -> Vec<u8> {
    assert_eq!(len % 4, 0);
    let mut rng = SplitMix64::new(seed);
    let mut out = vec![0u8; len];
    let (chunks, rem) = out.as_chunks_mut::<4>();
    debug_assert!(rem.is_empty());
    for chunk in chunks {
        // Strict canonical representative in `0..2^31 - 1`.
        let val = rng.below(const { NonZeroU32::new(0x7FFF_FFFF).unwrap() });
        *chunk = val.to_le_bytes();
    }
    out
}

// ============================================================================
// Panel 1: Static Tanner Graph Construction, Codeword Check & Binary Syndrome
// ============================================================================

/// Shared CSR graph fixture for Panel 1.
pub struct TopologyFixture {
    pub label: &'static str,
    pub n_vars: u32,
    pub n_checks: u32,
    pub offsets: Vec<usize>,
    pub vars: Vec<u32>,
    /// All-zero valid codeword so `is_codeword_hard` / `check_hard` visits every
    /// check and every edge (no early exit).
    pub valid_codeword: Vec<u8>,
    /// Deterministic non-zero hard-decision vector for full syndrome comparison
    /// and negative codeword-check verification.
    pub non_codeword: Vec<u8>,
}

impl TopologyFixture {
    #[must_use]
    pub fn regular(label: &'static str, n_vars: u32, n_checks: u32, degree: u32) -> Self {
        let generator = Uniform::new(u64::from(n_vars), Constant::new(degree).unwrap(), DOMAIN)
            .expect("valid uniform generator");
        let graph = TannerGraph::from_generator(&generator, u64::from(n_vars), u64::from(n_checks))
            .expect("valid tanner graph");

        let mut offsets = Vec::with_capacity(n_checks as usize + 1);
        let mut vars = Vec::with_capacity(graph.edge_count() as usize);
        offsets.push(0);
        for c in 0..n_checks {
            let row = graph.check_neighbors(c).expect("valid check");
            vars.extend_from_slice(row);
            offsets.push(vars.len());
        }

        let valid_codeword = vec![0u8; n_vars as usize];
        let mut non_codeword =
            deterministic_bytes(n_vars as usize, 0xCAFE_BABE_0001 ^ u64::from(n_vars));
        for b in &mut non_codeword {
            *b &= 1;
        }
        // Guarantee at least one check fails parity.
        if graph.is_codeword_hard(&non_codeword) {
            non_codeword[0] ^= 1;
        }

        Self {
            label,
            n_vars,
            n_checks,
            offsets,
            vars,
            valid_codeword,
            non_codeword,
        }
    }

    #[must_use]
    pub fn build_fgraph(&self) -> TannerGraph {
        TannerGraph::from_csr(self.n_vars, &self.offsets, &self.vars).expect("valid fgraph CSR")
    }

    #[must_use]
    pub fn build_aff3ct(&self) -> Aff3ctSparse {
        Aff3ctSparse::build(self.n_vars, &self.offsets, &self.vars)
    }

    #[must_use]
    pub fn build_ldpc_toolbox(&self) -> LdpcToolboxMatrix {
        let mut mat = LdpcToolboxMatrix::new(self.n_checks as usize, self.n_vars as usize);
        for c in 0..self.n_checks as usize {
            let row = &self.vars[self.offsets[c]..self.offsets[c + 1]];
            mat.insert_row(c, row.iter().map(|&v| v as usize));
        }
        mat
    }

    #[must_use]
    pub fn build_sprs(&self) -> CsMat<u8> {
        let nnz = self.vars.len();
        let mut tri =
            TriMat::<u8>::with_capacity((self.n_checks as usize, self.n_vars as usize), nnz);
        for c in 0..self.n_checks as usize {
            for &v in &self.vars[self.offsets[c]..self.offsets[c + 1]] {
                tri.add_triplet(c, v as usize, 1u8);
            }
        }
        tri.to_csr()
    }
}

/// Codeword parity check on `ldpc_toolbox::sparse::SparseMatrix`.
#[inline]
#[must_use]
pub fn ldpc_toolbox_is_codeword_hard(mat: &LdpcToolboxMatrix, bits: &[u8]) -> bool {
    for c in 0..mat.num_rows() {
        let mut parity = 0u8;
        for &v in mat.iter_row(c) {
            parity ^= bits[v] & 1;
        }
        if parity != 0 {
            return false;
        }
    }
    true
}

/// Full binary syndrome on `ldpc_toolbox::sparse::SparseMatrix`.
#[inline]
pub fn ldpc_toolbox_syndrome_hard(mat: &LdpcToolboxMatrix, bits: &[u8], out: &mut [u8]) {
    assert_eq!(out.len(), mat.num_rows());
    for (c, slot) in out.iter_mut().enumerate() {
        let mut parity = 0u8;
        for &v in mat.iter_row(c) {
            parity ^= bits[v] & 1;
        }
        *slot = parity;
    }
}

/// Codeword parity check on `sprs::CsMat<u8>`.
#[inline]
#[must_use]
pub fn sprs_is_codeword_hard(mat: &CsMat<u8>, bits: &[u8]) -> bool {
    for row in mat.outer_iterator() {
        let mut parity = 0u8;
        for &v in row.indices() {
            parity ^= bits[v] & 1;
        }
        if parity != 0 {
            return false;
        }
    }
    true
}

/// Full binary syndrome on `sprs::CsMat<u8>`.
#[inline]
pub fn sprs_syndrome_hard(mat: &CsMat<u8>, bits: &[u8], out: &mut [u8]) {
    assert_eq!(out.len(), mat.rows());
    for (row, slot) in mat.outer_iterator().zip(out.iter_mut()) {
        let mut parity = 0u8;
        for &v in row.indices() {
            parity ^= bits[v] & 1;
        }
        *slot = parity;
    }
}

// ============================================================================
// Panel 2a: Identical-Edge Streaming Binary Peeling (`fgraph` vs `fountain_engine`)
// ============================================================================

/// Custom `fountain_engine::traits::CodeScheme` serving a precomputed edge list
/// so `fgraph::peel::Peeler<Bits>` and `fountain_engine::Decoder` execute on the
/// exact same check sequence.
#[derive(Clone)]
pub struct PrecomputedScheme {
    k: usize,
    edges: Arc<[Vec<usize>]>,
}

impl CodeScheme for PrecomputedScheme {
    fn get_params(&self) -> CodeParams {
        CodeParams::new(self.k, self.k, 0, 0)
    }

    fn code_type(&self) -> CodeType {
        CodeType::Ordinary
    }

    fn create_degree_set_fn(&self) -> Box<dyn FnMut(usize) -> Vec<usize>> {
        let edges = Arc::clone(&self.edges);
        let k = self.k;
        Box::new(move |coded_id| edges[coded_id - k].clone())
    }

    fn create_precode(&self) -> (Option<Box<dyn HDPC>>, Option<Box<dyn LDPC>>) {
        (None, None)
    }

    fn decoding_config(&self) -> DecodingConfig {
        // Pure BP peeling (`max_inactive_num = 0`), matching `fgraph::peel::Peeler`.
        DecodingConfig::default()
    }
}

/// Identical-edge peeling fixture shared by `fgraph` and `fountain_engine`.
pub struct ExactPeelFixture {
    pub k: usize,
    pub sym_len: usize,
    pub source: Vec<u8>,
    pub edges_var: Vec<Vec<VarId>>,
    pub weights_unit: Vec<Vec<Unit>>,
    pub payloads: Vec<Vec<u8>>,
    pub scheme: PrecomputedScheme,
}

impl ExactPeelFixture {
    #[must_use]
    pub fn build(k: usize, sym_len: usize) -> Self {
        let source = deterministic_bytes(k * sym_len, 0x1122_3344_5566_7788 ^ (k as u64));
        let dist = RobustSoliton::from_q32(k as u32, SOLITON_C_Q32, SOLITON_DELTA_Q32)
            .expect("valid robust soliton");
        let generator = Uniform::new(k as u64, dist, DOMAIN).expect("valid uniform generator");
        let mut nbuf = NeighborBuf::<Unit>::with_capacity(k);

        let span = NonZeroUsize::new((k * 16).max(256)).unwrap();
        let config = PoolConfig::new(span, span).with_pool_capacity(k * 2);
        let mut trial = Peeler::<Bits>::new(sym_len, config).expect("valid trial peeler");

        let mut edges_var = Vec::new();
        let mut edges_usize = Vec::new();
        let mut weights_unit = Vec::new();
        let mut payloads = Vec::new();

        let mut check_id = 0u64;
        while trial.known_count() < k {
            generator
                .neighbors(CheckId::new(check_id), &mut nbuf)
                .expect("generate neighbors");
            let support = nbuf.support();
            let mut rhs = vec![0u8; sym_len];
            for &var in support {
                let idx = var.get() as usize;
                let src = &source[idx * sym_len..(idx + 1) * sym_len];
                fgf::ops::bits::xor_assign(&mut rhs, src);
            }
            let units = vec![Unit; support.len()];
            trial
                .push_check(
                    CheckId::new(check_id),
                    Edges::new(support, &units).expect("valid edges"),
                    &rhs,
                )
                .expect("peel check");

            edges_var.push(support.to_vec());
            edges_usize.push(support.iter().map(|v| v.get() as usize).collect());
            weights_unit.push(units);
            payloads.push(rhs);
            check_id += 1;
            assert!(
                check_id < (k as u64) * 16,
                "peel fixture failed to converge"
            );
        }

        let scheme = PrecomputedScheme {
            k,
            edges: Arc::from(edges_usize),
        };
        Self {
            k,
            sym_len,
            source,
            edges_var,
            weights_unit,
            payloads,
            scheme,
        }
    }

    /// Decode using a fresh `fgraph::Peeler<Bits>`, returning concatenated recovered bytes.
    #[must_use]
    pub fn decode_fgraph_fresh(&self, out: &mut [u8]) -> usize {
        let span = NonZeroUsize::new((self.edges_var.len() + 64).max(self.k * 2)).unwrap();
        let config = PoolConfig::new(span, span).with_pool_capacity(self.k * 2);
        let mut peeler = Peeler::<Bits>::new(self.sym_len, config).expect("valid peeler");
        for (i, ((support, units), rhs)) in self
            .edges_var
            .iter()
            .zip(&self.weights_unit)
            .zip(&self.payloads)
            .enumerate()
        {
            peeler
                .push_check(
                    CheckId::new(i as u64),
                    Edges::new(support, units).expect("valid edges"),
                    rhs,
                )
                .expect("ingest check");
        }
        for i in 0..self.k {
            match peeler.variable_state(VarId::new(i as u64)) {
                VariableState::Known(bytes) => {
                    out[i * self.sym_len..(i + 1) * self.sym_len].copy_from_slice(bytes);
                }
                other => panic!("fgraph fresh failed to recover var {i}: {other:?}"),
            }
        }
        self.edges_var.len()
    }

    /// Decode using a fresh `fountain_engine::Decoder` with slab-backed `SlabDataOperator`
    /// in execute-only mode (no trace recording).
    #[must_use]
    pub fn decode_fountain_engine_slab(&self, out: &mut [u8]) -> usize {
        let op = Box::new(SlabDataOperator::new(self.sym_len));
        let mut dec = FeDecoder::new_with_operator_execute_only(&self.scheme, op);
        for (id, payload) in self.payloads.iter().enumerate() {
            let status = dec.add_coded_vector(self.k + id, payload);
            if status == DecodeStatus::Decoded {
                break;
            }
        }
        assert_eq!(dec.decode_status(), DecodeStatus::Decoded);
        for i in 0..self.k {
            out[i * self.sym_len..(i + 1) * self.sym_len].copy_from_slice(dec.get_data_vector(i));
        }
        self.payloads.len()
    }
}

// ============================================================================
// Panel 2b: End-to-End Native LT Block Decode (`fgraph` vs `fountain_engine` vs `fountaincode`)
// ============================================================================

/// Pre-encoded native LT droplets for `fgraph` and `fountain_engine` on the same
/// deterministic source block (`fountaincode` generates its own non-Clone droplets
/// in untimed batch setup).
pub struct NativeLtFixture {
    pub k: usize,
    pub sym_len: usize,
    pub source: Vec<u8>,
    pub fgraph_gen: Uniform<RobustSoliton>,
    pub fgraph_payloads: Vec<Vec<u8>>,
    pub fe_scheme: DeterministicLTCode,
    pub fe_payloads: Vec<Vec<u8>>,
}

impl NativeLtFixture {
    #[must_use]
    pub fn build(k: usize, sym_len: usize) -> Self {
        let source = deterministic_bytes(k * sym_len, 0x9988_7766_5544_3322 ^ (k as u64));

        // 1. fgraph native RobustSoliton + Uniform stream.
        let dist = RobustSoliton::from_q32(k as u32, SOLITON_C_Q32, SOLITON_DELTA_Q32)
            .expect("valid robust soliton");
        let fgraph_gen = Uniform::new(k as u64, dist, DOMAIN).expect("valid uniform generator");
        let mut nbuf = NeighborBuf::<Unit>::with_capacity(k);
        let span = NonZeroUsize::new((k * 16).max(256)).unwrap();
        let config = PoolConfig::new(span, span).with_pool_capacity(k * 2);
        let mut trial = Peeler::<Bits>::new(sym_len, config).expect("valid trial peeler");
        let mut fgraph_payloads = Vec::new();
        let mut id = 0u64;
        while trial.known_count() < k {
            fgraph_gen
                .neighbors(CheckId::new(id), &mut nbuf)
                .expect("generate neighbors");
            let mut rhs = vec![0u8; sym_len];
            for &var in nbuf.support() {
                let idx = var.get() as usize;
                fgf::ops::bits::xor_assign(&mut rhs, &source[idx * sym_len..(idx + 1) * sym_len]);
            }
            trial
                .push_check_with(CheckId::new(id), &fgraph_gen, &rhs)
                .expect("ingest generated");
            fgraph_payloads.push(rhs);
            id += 1;
            assert!(id < (k as u64) * 16, "fgraph native LT did not converge");
        }

        // 2. fountain_engine + fountain_scheme DeterministicLTCode (Robust Soliton c=0.1, delta=0.5).
        let fe_scheme = DeterministicLTCode::new_from_robust_soliton(k);
        let mut enc_op = SlabDataOperator::new(sym_len);
        for i in 0..k {
            use fountain_engine::traits::DataOperator;
            enc_op.insert_vector(&source[i * sym_len..(i + 1) * sym_len], i);
        }
        let mut fe_enc = FeEncoder::new_with_operator_execute_only(&fe_scheme, Box::new(enc_op));
        let mut fe_dec = FeDecoder::new_with_operator_execute_only(
            &fe_scheme,
            Box::new(SlabDataOperator::new(sym_len)),
        );
        let mut fe_payloads = Vec::new();
        let mut coded_id = k;
        while fe_dec.decode_status() != DecodeStatus::Decoded {
            let mut pkt = vec![0u8; sym_len];
            assert!(fe_enc.encode_into(coded_id, &mut pkt));
            fe_dec.add_coded_vector(coded_id, &pkt);
            fe_payloads.push(pkt);
            coded_id += 1;
            assert!(
                coded_id < k * 17,
                "fountain_engine native LT did not converge"
            );
        }

        Self {
            k,
            sym_len,
            source,
            fgraph_gen,
            fgraph_payloads,
            fe_scheme,
            fe_payloads,
        }
    }

    pub fn decode_fgraph_fresh(&self, out: &mut [u8]) {
        let span = NonZeroUsize::new((self.fgraph_payloads.len() + 64).max(self.k * 2)).unwrap();
        let config = PoolConfig::new(span, span).with_pool_capacity(self.k * 2);
        let mut peeler = Peeler::<Bits>::new(self.sym_len, config).expect("valid peeler");
        for (i, rhs) in self.fgraph_payloads.iter().enumerate() {
            peeler
                .push_check_with(CheckId::new(i as u64), &self.fgraph_gen, rhs)
                .expect("ingest generated");
        }
        for i in 0..self.k {
            match peeler.variable_state(VarId::new(i as u64)) {
                VariableState::Known(bytes) => {
                    out[i * self.sym_len..(i + 1) * self.sym_len].copy_from_slice(bytes);
                }
                other => panic!("fgraph LT failed on var {i}: {other:?}"),
            }
        }
    }

    pub fn decode_fountain_engine_slab(&self, out: &mut [u8]) {
        let mut dec = FeDecoder::new_with_operator_execute_only(
            &self.fe_scheme,
            Box::new(SlabDataOperator::new(self.sym_len)),
        );
        for (id, pkt) in self.fe_payloads.iter().enumerate() {
            if dec.add_coded_vector(self.k + id, pkt) == DecodeStatus::Decoded {
                break;
            }
        }
        assert_eq!(dec.decode_status(), DecodeStatus::Decoded);
        for i in 0..self.k {
            out[i * self.sym_len..(i + 1) * self.sym_len].copy_from_slice(dec.get_data_vector(i));
        }
    }

    /// Run one `fountaincode` Ideal-Soliton random LT decode, returning `(recovered, droplets_used)`.
    #[must_use]
    pub fn decode_fountaincode_once(&self) -> (Vec<u8>, usize) {
        let mut enc = FcEncoder::new(self.source.clone(), self.sym_len, FcEncoderType::Random);
        let mut dec = FcDecoder::new(self.source.len(), self.sym_len);
        for drop in &mut enc {
            if let FcCatchResult::Finished(data, stats) = dec.catch(drop) {
                return (data, stats.cnt_droplets);
            }
        }
        unreachable!("fountaincode Encoder is an infinite iterator")
    }
}

// ============================================================================
// Panel 3: `fgraph` Native Self-Baselines (No Direct Permissive Competitor)
// ============================================================================

/// Stalled-peeler + `gfm::hybrid::Hybrid<Gf8>` residual handoff fixture.
pub struct ResidualFixture {
    pub k: usize,
    pub sym_len: usize,
    pub source: Vec<u8>,
    pub check_supports: Vec<Vec<VarId>>,
    pub check_units: Vec<Vec<Unit>>,
    pub check_payloads: Vec<Vec<u8>>,
    pub stalled_unknowns: usize,
    pub stalled_rows: usize,
}

impl ResidualFixture {
    /// Build a `K = 256, sym_len = 1024` binary peeling problem that stalls on a
    /// compact core (~24–48 unknowns) and is full-rank for `gfm::hybrid::Hybrid<Gf8>`.
    #[must_use]
    pub fn build(k: usize, sym_len: usize) -> Self {
        let source = deterministic_bytes(k * sym_len, 0xDEAD_BEEF_1234_5678 ^ (k as u64));
        // Deterministic regular-ish equations of degree 3 over the last `core` variables
        // plus a peelable chain covering `0..k - core` so peeling resolves the outer
        // variables and stalls cleanly on a dense-enough `core`-unknown residual.
        let core = 32usize;
        assert!(k > core);

        let mut check_supports = Vec::new();
        let mut check_units = Vec::new();
        let mut check_payloads = Vec::new();

        // 1. Peelable prefix: singleton at 0, then pairs (i-1, i) for 1..k-core.
        for i in 0..(k - core) {
            let support = if i == 0 {
                vec![VarId::new(0)]
            } else {
                vec![VarId::new((i - 1) as u64), VarId::new(i as u64)]
            };
            let mut rhs = vec![0u8; sym_len];
            for &v in &support {
                let idx = v.get() as usize;
                fgf::ops::bits::xor_assign(&mut rhs, &source[idx * sym_len..(idx + 1) * sym_len]);
            }
            check_units.push(vec![Unit; support.len()]);
            check_supports.push(support);
            check_payloads.push(rhs);
        }

        // 2. Stalled core: a degree-2 cycle over all `core` unknowns (guarantees
        // every core variable is referenced with degree >= 2 and peeling stalls
        // on all `core` unknowns) plus degree-3 equations until full rank.
        let base_var = (k - core) as u64;
        for i in 0..core {
            let a = base_var + i as u64;
            let b = base_var + ((i + 1) % core) as u64;
            let mut support = vec![VarId::new(a), VarId::new(b)];
            support.sort_unstable();
            let mut rhs = vec![0u8; sym_len];
            for &v in &support {
                let idx = v.get() as usize;
                fgf::ops::bits::xor_assign(&mut rhs, &source[idx * sym_len..(idx + 1) * sym_len]);
            }
            check_units.push(vec![Unit; 2]);
            check_supports.push(support);
            check_payloads.push(rhs);
        }
        let core_gen = Uniform::new(core as u64, Constant::new(3).unwrap(), DOMAIN ^ 0x55AA)
            .expect("valid core gen");
        let mut nbuf = NeighborBuf::<Unit>::with_capacity(3);
        let extra_rows = 16usize;
        for c in 0..extra_rows {
            core_gen
                .neighbors(CheckId::new(c as u64), &mut nbuf)
                .expect("core neighbors");
            let mut support: Vec<VarId> = nbuf
                .support()
                .iter()
                .map(|v| VarId::new(base_var + v.get()))
                .collect();
            support.sort_unstable();
            let mut rhs = vec![0u8; sym_len];
            for &v in &support {
                let idx = v.get() as usize;
                fgf::ops::bits::xor_assign(&mut rhs, &source[idx * sym_len..(idx + 1) * sym_len]);
            }
            check_units.push(vec![Unit; support.len()]);
            check_supports.push(support);
            check_payloads.push(rhs);
        }
        let core_rows = core + extra_rows;

        // Verify the fixture stalls on `core` unknowns and solves completely via `Hybrid<Gf8>`.
        let (stalled_unknowns, stalled_rows, recovered) =
            Self::run_once(k, sym_len, &check_supports, &check_units, &check_payloads);
        assert_eq!(stalled_unknowns, core);
        assert_eq!(stalled_rows, core_rows);
        assert_eq!(recovered, source);

        Self {
            k,
            sym_len,
            source,
            check_supports,
            check_units,
            check_payloads,
            stalled_unknowns,
            stalled_rows,
        }
    }

    /// Run peel + residual snapshot + `Hybrid<Gf8>` solve + `learn_determined`.
    #[must_use]
    pub fn run_once(
        k: usize,
        sym_len: usize,
        supports: &[Vec<VarId>],
        units: &[Vec<Unit>],
        payloads: &[Vec<u8>],
    ) -> (usize, usize, Vec<u8>) {
        let span = NonZeroUsize::new((k * 2).max(256)).unwrap();
        let config = PoolConfig::new(span, span).with_pool_capacity(k * 2);
        let mut peeler = Peeler::<Bits>::new(sym_len, config).expect("valid peeler");
        for (i, ((sup, w), rhs)) in supports.iter().zip(units).zip(payloads).enumerate() {
            peeler
                .push_check(CheckId::new(i as u64), Edges::new(sup, w).unwrap(), rhs)
                .expect("push check");
        }
        let mut unknowns = VariableSet::new(span);
        for i in 0..k {
            let v = VarId::new(i as u64);
            if matches!(peeler.variable_state(v), VariableState::Unknown) {
                unknowns.insert(v).unwrap();
            }
        }
        let mut scratch = ResidualScratch::default();
        let view = peeler.residual_into(&mut scratch, &unknowns).unwrap();
        let cols = view.column_count();
        let rows = view.row_count();
        let mut hybrid = Hybrid::<Gf8>::new(cols, sym_len);
        hybrid.extend_equations(&view);
        let solution = hybrid.solve().expect("residual solve");
        let _learned = learn_determined(&mut peeler, &scratch, &solution).unwrap();
        assert!(!peeler.has_stalled());

        let mut out = vec![0u8; k * sym_len];
        for i in 0..k {
            match peeler.variable_state(VarId::new(i as u64)) {
                VariableState::Known(bytes) => {
                    out[i * sym_len..(i + 1) * sym_len].copy_from_slice(bytes);
                }
                other => panic!("residual failed to recover var {i}: {other:?}"),
            }
        }
        (cols, rows, out)
    }

    /// Prepare a pre-stalled peeler and unknown set so callers can time strictly
    /// the residual snapshot + `Hybrid<Gf8>::solve` + `learn_determined` handoff.
    #[must_use]
    pub fn build_stalled_peeler(&self) -> (Peeler<Bits>, VariableSet) {
        let span = NonZeroUsize::new((self.k * 2).max(256)).unwrap();
        let config = PoolConfig::new(span, span).with_pool_capacity(self.k * 2);
        let mut peeler = Peeler::<Bits>::new(self.sym_len, config).expect("valid peeler");
        for (i, ((sup, w), rhs)) in self
            .check_supports
            .iter()
            .zip(&self.check_units)
            .zip(&self.check_payloads)
            .enumerate()
        {
            peeler
                .push_check(CheckId::new(i as u64), Edges::new(sup, w).unwrap(), rhs)
                .expect("push check");
        }
        let mut unknowns = VariableSet::new(span);
        for i in 0..self.k {
            let v = VarId::new(i as u64);
            if matches!(peeler.variable_state(v), VariableState::Unknown) {
                unknowns.insert(v).unwrap();
            }
        }
        (peeler, unknowns)
    }
}

/// Build a deterministic `WeightedTannerGraph<F>` for Panel 3.
#[must_use]
pub fn build_weighted_tanner<F: Field + 'static>(
    n_vars: u32,
    n_checks: u32,
    degree: u32,
) -> WeightedTannerGraph<F> {
    let generator = WeightedUniform::<F, _>::new(
        u64::from(n_vars),
        Constant::new(degree).unwrap(),
        DOMAIN,
        COEFF_DOMAIN,
    )
    .expect("valid weighted uniform generator");
    WeightedTannerGraph::from_generator(&generator, u64::from(n_vars), u64::from(n_checks))
        .expect("valid weighted tanner graph")
}

/// Build a `WeightedWindowedUniform<F, Constant>` generator for Panel 3.
#[must_use]
pub fn build_weighted_windowed<F: Field + 'static>(
    degree: u32,
) -> WeightedWindowedUniform<F, Constant> {
    WeightedWindowedUniform::<F, _>::new(
        0,
        4096,
        Constant::new(degree).unwrap(),
        DOMAIN,
        COEFF_DOMAIN,
    )
    .expect("valid weighted windowed uniform")
}

/// Build a unit `WindowedUniform<Constant>` generator for Panel 3.
#[must_use]
pub fn build_unit_windowed(degree: u32) -> WindowedUniform<Constant> {
    WindowedUniform::new(0, 4096, Constant::new(degree).unwrap(), DOMAIN)
        .expect("valid windowed uniform")
}

/// Summary printed at verification time so every benchmark record captures
/// resolved backends and exact droplet counts.
pub struct VerificationReport {
    pub exact_peel_counts: Vec<((usize, usize), usize)>,
    pub lt_fgraph_counts: Vec<(usize, usize)>,
    pub lt_fe_counts: Vec<(usize, usize)>,
    pub lt_fc_median_counts: Vec<(usize, usize, usize, usize)>,
    pub residual_unknowns: usize,
    pub residual_rows: usize,
}

/// Verify bit-for-bit and boolean equivalence of EVERY competitor arm before
/// any timing measurement starts.
pub fn verify_all() -> VerificationReport {
    // Panel 1: topology build, codeword check, and binary syndrome across all 4 libraries.
    for (label, n, m) in [
        ("512x256", 512u32, 256u32),
        ("4096x2048", 4096, 2048),
        ("16384x8192", 16384, 8192),
    ] {
        let fx = TopologyFixture::regular(label, n, m, 6);
        let fg = fx.build_fgraph();
        let af = fx.build_aff3ct();
        let lt = fx.build_ldpc_toolbox();
        let sp = fx.build_sprs();

        // Valid codeword check (must return true everywhere).
        assert!(
            fg.is_codeword_hard(&fx.valid_codeword),
            "{label}: fgraph valid"
        );
        assert!(af.check_hard(&fx.valid_codeword), "{label}: aff3ct valid");
        assert!(
            ldpc_toolbox_is_codeword_hard(&lt, &fx.valid_codeword),
            "{label}: ldpc-toolbox valid"
        );
        assert!(
            sprs_is_codeword_hard(&sp, &fx.valid_codeword),
            "{label}: sprs valid"
        );

        // Corrupted codeword check (must return false everywhere).
        assert!(
            !fg.is_codeword_hard(&fx.non_codeword),
            "{label}: fgraph invalid"
        );
        assert!(!af.check_hard(&fx.non_codeword), "{label}: aff3ct invalid");
        assert!(
            !ldpc_toolbox_is_codeword_hard(&lt, &fx.non_codeword),
            "{label}: ldpc-toolbox invalid"
        );
        assert!(
            !sprs_is_codeword_hard(&sp, &fx.non_codeword),
            "{label}: sprs invalid"
        );

        // Full syndrome vector (must agree byte-for-byte across all 4 libraries).
        let mut s_fg = vec![0u8; m as usize];
        let mut s_af = vec![0u8; m as usize];
        let mut s_lt = vec![0u8; m as usize];
        let mut s_sp = vec![0u8; m as usize];
        fg.syndrome_hard(&fx.non_codeword, &mut s_fg);
        af.syndrome_hard(&fx.non_codeword, &mut s_af);
        ldpc_toolbox_syndrome_hard(&lt, &fx.non_codeword, &mut s_lt);
        sprs_syndrome_hard(&sp, &fx.non_codeword, &mut s_sp);
        assert_eq!(s_fg, s_af, "{label}: fgraph vs aff3ct syndrome");
        assert_eq!(s_fg, s_lt, "{label}: fgraph vs ldpc-toolbox syndrome");
        assert_eq!(s_fg, s_sp, "{label}: fgraph vs sprs syndrome");
    }

    // Panel 2a: identical-edge peeling (`fgraph` vs `fountain_engine` SIMD).
    let mut exact_peel_counts = Vec::new();
    for (k, sym_len) in [(64, 64), (64, 1024), (256, 64), (256, 1024)] {
        let fx = ExactPeelFixture::build(k, sym_len);
        let mut out_fg = vec![0u8; k * sym_len];
        let mut out_fe = vec![0u8; k * sym_len];
        let m_fg = fx.decode_fgraph_fresh(&mut out_fg);
        let m_fe = fx.decode_fountain_engine_slab(&mut out_fe);
        assert_eq!(
            out_fg, fx.source,
            "exact peel fgraph mismatch ({k}, {sym_len})"
        );
        assert_eq!(
            out_fe, fx.source,
            "exact peel fountain_engine mismatch ({k}, {sym_len})"
        );
        assert_eq!(m_fg, m_fe);
        exact_peel_counts.push(((k, sym_len), m_fg));
    }

    // Panel 2b: native LT block decode (`fgraph` vs `fountain_engine` vs `fountaincode`).
    let mut lt_fgraph_counts = Vec::new();
    let mut lt_fe_counts = Vec::new();
    let mut lt_fc_median_counts = Vec::new();
    for k in [64usize, 256usize] {
        let fx = NativeLtFixture::build(k, 1024);
        let mut out_fg = vec![0u8; k * 1024];
        let mut out_fe = vec![0u8; k * 1024];
        fx.decode_fgraph_fresh(&mut out_fg);
        fx.decode_fountain_engine_slab(&mut out_fe);
        assert_eq!(out_fg, fx.source, "native LT fgraph mismatch (k={k})");
        assert_eq!(
            out_fe, fx.source,
            "native LT fountain_engine mismatch (k={k})"
        );

        let mut fc_counts = Vec::with_capacity(11);
        for _ in 0..11 {
            let (out_fc, count) = fx.decode_fountaincode_once();
            assert_eq!(out_fc, fx.source, "native LT fountaincode mismatch (k={k})");
            fc_counts.push(count);
        }
        fc_counts.sort_unstable();
        lt_fgraph_counts.push((k, fx.fgraph_payloads.len()));
        lt_fe_counts.push((k, fx.fe_payloads.len()));
        lt_fc_median_counts.push((k, fc_counts[0], fc_counts[5], fc_counts[10]));
    }

    // Panel 3: weighted chain cascade & residual solve correctness.
    let res_fx = ResidualFixture::build(256, 1024);
    verify_weighted_chain_gf8();
    verify_weighted_chain_m31();

    VerificationReport {
        exact_peel_counts,
        lt_fgraph_counts,
        lt_fe_counts,
        lt_fc_median_counts,
        residual_unknowns: res_fx.stalled_unknowns,
        residual_rows: res_fx.stalled_rows,
    }
}

fn verify_weighted_chain_gf8() {
    const HOPS: usize = 32;
    const SYM: usize = 64;
    let source = deterministic_bytes((HOPS + 1) * SYM, 0xABCD_0001);
    let w0 = Weighted::new(Elem::<Gf8>::from_raw(3)).unwrap();
    let w1 = Weighted::new(Elem::<Gf8>::from_raw(5)).unwrap();
    let wt = Weighted::new(Elem::<Gf8>::from_raw(7)).unwrap();
    let span = NonZeroUsize::new(128).unwrap();
    let mut peeler =
        Peeler::<Lanes<Gf8>, Weighted<Gf8>>::new(SYM, PoolConfig::new(span, span)).unwrap();
    let mut rhs = [0u8; SYM];
    for hop in 0..HOPS {
        rhs.fill(0);
        fgf::ops::mul_add::<Gf8>(&mut rhs, w0.get(), &source[hop * SYM..(hop + 1) * SYM]);
        fgf::ops::mul_add::<Gf8>(
            &mut rhs,
            w1.get(),
            &source[(hop + 1) * SYM..(hop + 2) * SYM],
        );
        peeler
            .push_check(
                CheckId::new(hop as u64),
                Edges::new(
                    &[VarId::new(hop as u64), VarId::new((hop + 1) as u64)],
                    &[w0, w1],
                )
                .unwrap(),
                &rhs,
            )
            .unwrap();
    }
    rhs.fill(0);
    fgf::ops::mul_add::<Gf8>(&mut rhs, wt.get(), &source[HOPS * SYM..(HOPS + 1) * SYM]);
    peeler
        .push_check(
            CheckId::new(HOPS as u64),
            Edges::new(&[VarId::new(HOPS as u64)], &[wt]).unwrap(),
            &rhs,
        )
        .unwrap();
    for i in 0..=HOPS {
        assert_eq!(
            peeler.variable_state(VarId::new(i as u64)),
            VariableState::Known(&source[i * SYM..(i + 1) * SYM])
        );
    }
}

fn verify_weighted_chain_m31() {
    const HOPS: usize = 32;
    const SYM: usize = 64;
    let source = deterministic_m31_bytes((HOPS + 1) * SYM, 0xABCD_0002);
    let w0 = Weighted::new(Elem::<Mersenne31>::from_raw(3)).unwrap();
    let w1 = Weighted::new(Elem::<Mersenne31>::from_raw(5)).unwrap();
    let wt = Weighted::new(Elem::<Mersenne31>::from_raw(7)).unwrap();
    let span = NonZeroUsize::new(128).unwrap();
    let mut peeler =
        Peeler::<Lanes<Mersenne31>, Weighted<Mersenne31>>::new(SYM, PoolConfig::new(span, span))
            .unwrap();
    let mut rhs = [0u8; SYM];
    for hop in 0..HOPS {
        rhs.fill(0);
        fgf::ops::mul_add::<Mersenne31>(&mut rhs, w0.get(), &source[hop * SYM..(hop + 1) * SYM]);
        fgf::ops::mul_add::<Mersenne31>(
            &mut rhs,
            w1.get(),
            &source[(hop + 1) * SYM..(hop + 2) * SYM],
        );
        peeler
            .push_check(
                CheckId::new(hop as u64),
                Edges::new(
                    &[VarId::new(hop as u64), VarId::new((hop + 1) as u64)],
                    &[w0, w1],
                )
                .unwrap(),
                &rhs,
            )
            .unwrap();
    }
    rhs.fill(0);
    fgf::ops::mul_add::<Mersenne31>(&mut rhs, wt.get(), &source[HOPS * SYM..(HOPS + 1) * SYM]);
    peeler
        .push_check(
            CheckId::new(HOPS as u64),
            Edges::new(&[VarId::new(HOPS as u64)], &[wt]).unwrap(),
            &rhs,
        )
        .unwrap();
    for i in 0..=HOPS {
        assert_eq!(
            peeler.variable_state(VarId::new(i as u64)),
            VariableState::Known(&source[i * SYM..(i + 1) * SYM])
        );
    }
}
