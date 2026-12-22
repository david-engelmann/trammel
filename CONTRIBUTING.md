# Contributing to `trammel`

Thank you for contributing to `trammel`.

## Development Setup

Toolchains required to run the full verification gate:
- **Rust:** `>= 1.88` (tested on `1.100.0`) with `wasm32-unknown-unknown`, `rustfmt`, `clippy`, `cargo-deny`, and `wasm-pack`
- **OCaml:** `>= 5.2.0` with `dune >= 3.16`, `cmdliner`, `alcotest`, and `qcheck-core`
- **Python:** `>= 3.11` with `uv` (or `.venv`), `maturin`, `numpy`, `pyarrow`, `pytest`, and `ruff`
- **Web:** Node.js `>= 20` and `pnpm`

## Repository Hygiene Rules

The `.githooks/pre-commit` hook enforces:
1. **ASCII-only source files** for all `.rs`, `.lean`, `.ml`, and `.mli` files.
2. **No agent/IDE config directories** committed to git.
3. **`#![forbid(unsafe_code)]`** in `trammel-ir`, `trammel-bpe`, `trammel-env`, and `trammel-vm`.
4. **Never bypass hooks** with `--no-verify`.

Enable the hook locally with:
```bash
git config core.hooksPath .githooks
```

## Running Verification

Run the full cross-language verification gate before opening a pull request:
```bash
./scripts/verify_gate.sh
```

Update `docs/INVARIANTS.md` whenever adding or modifying invariant tests corresponding to `CONTRACT.md`, and log any specification adjustments or platform deviations in `docs/DEVIATIONS.md`.

## Commit Style

Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `perf:`, `test:`, `chore:`).

## License

All contributions are licensed under Apache-2.0.
