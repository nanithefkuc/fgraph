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
    @command -v cargo-nextest >/dev/null 2>&1 || echo "note: cargo-nextest not installed (falling back to cargo test)"
    @command -v cargo-llvm-cov >/dev/null 2>&1 || echo "note: cargo-llvm-cov not installed"

# Run the crate test suite (`--all-features` by default, using nextest when installed).
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if command -v cargo-nextest >/dev/null 2>&1; then
        cargo nextest run --all-features {{ARGS}}
        cargo test --doc --all-features
    else
        cargo test --all-features {{ARGS}}
    fi

# Run the PR validation gate (`all`), or one check (lint, doc, features, coverage, cross, package, publish-dry).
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
            if command -v cargo-nextest >/dev/null 2>&1; then
                for flags in "--no-default-features" "" "--features residual" "--all-features"; do
                    # shellcheck disable=SC2086
                    cargo nextest run $flags
                    # shellcheck disable=SC2086
                    cargo test --doc $flags
                done
            else
                cargo test --no-default-features
                cargo test
                cargo test --features residual
                cargo test --all-features
            fi
            ;;
        coverage)
            if command -v cargo-nextest >/dev/null 2>&1; then
                cargo llvm-cov nextest --all-features --summary-only --fail-under-lines 95
            else
                cargo llvm-cov --all-features --summary-only --fail-under-lines 95
            fi
            ;;
        cross)
            cargo build --target aarch64-unknown-linux-gnu --no-default-features
            cargo build --target wasm32-wasip1 --no-default-features
            ;;
        package)
            cargo package --locked
            ;;
        publish-dry)
            cargo publish --locked --dry-run
            ;;
        *)
            printf 'validate: unknown check "%s"\n' "{{CHECK}}" >&2
            printf 'valid checks: all lint doc features coverage cross package publish-dry\n' >&2
            exit 2
            ;;
    esac

# Run criterion benchmarks (run under the target host benchmark lock and core pin).
bench *ARGS:
    cargo bench {{ARGS}}

# Run the standalone permissive competitor comparison suite (run under lock + core pin).
bench-compare *ARGS:
    cargo bench --manifest-path benches/compare/Cargo.toml {{ARGS}}
