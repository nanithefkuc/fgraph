//! Standalone verification and environment metadata printer for `fgraph-compare`.

use fgf::prime::Mersenne31;
use fgraph_compare::{AFF3CT_REVISION, FGRAPH_VERSION, Gf8, verify_all};

fn main() {
    println!("fgraph version: {FGRAPH_VERSION}");
    println!("aff3ct revision: {AFF3CT_REVISION} (v4.8.0)");
    println!("fgf backend (global): {:?}", fgf::backend());
    println!("fgf backend (Gf8): {:?}", fgf::backend_for::<Gf8>());
    println!(
        "fgf backend (Mersenne31): {:?}",
        fgf::backend_for::<Mersenne31>()
    );
    println!(
        "fountain_operators kernel: {:?}",
        fountain_operators::selected_kernel_kind()
    );

    let report = verify_all();
    println!("verification: ALL COMPETITOR ARMS PASSED");
    for ((k, sym), m) in &report.exact_peel_counts {
        println!("  peel_exact K={k} sym={sym}B -> M={m} checks");
    }
    for (k, m) in &report.lt_fgraph_counts {
        println!("  lt_decode fgraph K={k} sym=1024B -> M={m} checks");
    }
    for (k, m) in &report.lt_fe_counts {
        println!("  lt_decode fountain_engine K={k} sym=1024B -> M={m} checks");
    }
    for (k, min, med, max) in &report.lt_fc_median_counts {
        println!(
            "  lt_decode fountaincode K={k} sym=1024B -> M(min/med/max)={min}/{med}/{max} drops (11 trials)"
        );
    }
    println!(
        "  residual K=256 sym=1024B -> stalled_unknowns={} stalled_rows={}",
        report.residual_unknowns, report.residual_rows
    );
}
