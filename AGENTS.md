# AGENTS.md

Instructions for coding agents and contributors working in this repository.

## Project

A narrow GPU layer for the [Rust Motion](https://github.com/rust-motion/rust-motion) renderer,
meant to replace `wgpu` there. Read the design in
[docs/superpowers/specs/2026-12-23-rust-motion-gpu-design.md](docs/superpowers/specs/2026-12-23-rust-motion-gpu-design.md)
before changing the scope.

## Language

- Everything in the repository is written in English: code, comments, documentation, error
  messages, commit messages, pull requests and issues.
- Report progress to the maintainer in the language they ask for.

## Checks

Run these before opening a pull request and report each as passed, failed, skipped or not run:

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
```

On macOS, run tests with `MTL_DEBUG_LAYER=1` (`MTL_DEBUG_LAYER=1 cargo test --locked`).

## Rules

- One crate. Split it only for a real dependency, release or build-time problem. No empty
  directories and no placeholder tests.
- Every `unsafe` block has a `// SAFETY:` comment that says why it is sound, and a test that
  exercises it.
- Rust Motion's CPU reference renderer defines correct output. GPU results are compared with
  it, not with `wgpu`.
- Do not claim a performance improvement without a reproducible measurement: benchmark,
  inputs, machine, before and after numbers, and the spread between runs.
- Every fixed bug gets a regression test that fails without the fix.
- Commit messages use the form `type(scope): summary`.
