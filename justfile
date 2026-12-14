# Standalone `fgraph` tooling. Run `just --list` for the public surface.

set shell := ["bash", "-uc"]

_default:
    @just --list --unsorted

# Verify required tools and toolchains are installed on this node.
doctor:
    @command -v cargo >/dev/null || (echo "missing cargo" >&2; exit 1)
    @command -v rustc >/dev/null || (echo "missing rustc" >&2; exit 1)
    @rustc --version
    @cargo --version
    @cargo llvm-cov --version >/dev/null 2>&1 || echo "note: cargo-llvm-cov not installed"

# Run the crate test suite (`--all-features` by default).
test *ARGS:
    cargo test --all-features {{ARGS}}

# Run the PR validation gate (`all`), or one check (lint, doc, features, coverage, cross).
validate CHECK="all":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{CHECK}}" in
        all)
            just validate lint
            just validate doc
            just validate features
            just validate coverage
            echo "fgraph: validated"
            ;;
        lint)
            cargo fmt --all --check
            cargo clippy --all-targets --no-default-features -- -D warnings
            cargo clippy --all-targets -- -D warnings
            cargo clippy --all-targets --features residual -- -D warnings
            cargo clippy --all-targets --all-features -- -D warnings
            ;;
        doc)
            RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
            RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
            ;;
        features)
            cargo test --no-default-features
            cargo test
            cargo test --features residual
            cargo test --all-features
            ;;
        coverage)
            cargo llvm-cov --all-features --summary-only --fail-under-lines 95
            ;;
        cross)
            cargo build --target aarch64-unknown-linux-gnu --no-default-features
            cargo build --target wasm32-wasip1 --no-default-features
            ;;
        *)
            printf 'validate: unknown check "%s"\n' "{{CHECK}}" >&2
            printf 'valid checks: all lint doc features coverage cross\n' >&2
            exit 2
            ;;
    esac

# Run criterion benchmarks (run under the target host benchmark lock and core pin).
bench *ARGS:
    cargo bench {{ARGS}}
