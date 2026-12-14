# Contributing

Contributions start with an Issue and resolve through a linked Pull Request.
`CHANGELOG.md` is a concise release index, not a decision or implementation log.

## Branch model

`main` is the stable release line and the default branch. It is a release
pointer only: it takes no direct commits and only merges or fast-forwards onto
a released commit.

`v0` is the active `0.x` development and integration line. Target `0.x` changes
at `v0`. A release integrates on `v0`, lands on `main` via a release PR, and is
tagged `vX.Y.Z` on `main`. When a future major line (`v1`, etc.) opens, it
stays current with the prior line through forward-merges.

Releases are gated by `.github/workflows/publish.yml`: tags must match `vX.Y.Z`,
be ancestors of `origin/main`, match `Cargo.toml`, have a completed green CI
run for the exact commit SHA, pass `just validate package` and
`just validate publish-dry`, and publish to crates.io via OIDC under the
`release` environment.

## Issues, resolutions, and release notes

Every substantive change has an Issue describing the problem or specification,
constraints, alternatives, decision rationale, blockers, and observable
acceptance criteria. Keep the Issue current when scope or decisions change.

The PR records the implemented resolution, deviations from the Issue,
tradeoffs, and verification actually exercised. Partial work uses `Refs #N`; a
PR closes an Issue only when all acceptance criteria are resolved.

## Running checks locally

```sh
just doctor
just test
just validate
```

Individual validation checks:

```sh
just validate lint
just validate doc
just validate features
just validate coverage
just validate cross
just validate package
just validate publish-dry
```

`just test`, `just validate features`, and `just validate coverage` use
`cargo-nextest` automatically when installed and fall back to `cargo test`
otherwise.
