# Reproducibility — `trammel`

## Tested Host & Toolchain Versions

- **Host:** Apple M3 Max (16 cores), macOS 14.6 (arm64, no NVIDIA GPU)
- **Rust:** `rustc 1.100.0` / `cargo 1.100.0` (`wasm32-unknown-unknown` target), `cargo-deny 0.19.9`, `wasm-bindgen 0.2.118`, `wasm-pack 0.14.0`
- **OCaml:** `5.4.1`, `dune 3.25.0`, `cmdliner 2.1.2`, `alcotest 1.10.2`, `qcheck-core 0.91`
- **Python:** `CPython 3.12.13` via `uv 0.10.9`, `maturin 1.17.0`, `numpy 2.5.5`, `pyarrow 27.0.0`, `pytest 9.2.0`, `ruff 0.17.8`
- **Web:** `node v23.4.0`, `pnpm 12.30.1`, React 19, TypeScript 5.7+, Vite 6

## Step-by-Step Verification

### 1. OCaml Compiler & Golden Cross-Language Fixture

```bash
eval "$(opam env)"
dune build --root ocaml
dune runtest --root ocaml

# Regenerate fixtures/golden.trml.bin
dune exec --root ocaml trammelc -- emit-golden -o fixtures/golden.trml.bin --tools 16
```

### 2. Rust Workspace Checks & Invariants

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo deny check licenses advisories sources
cargo test --workspace

# Strict release-mode INV-01 (<40us p99) verification & Criterion benchmark
cargo test --release -p trammel-vm --test invariants -- --nocapture
cargo bench -p trammel-vm --bench bitmask_bench
```

### 3. Python Native Extension & Integration Tests

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy pytest pyarrow maturin ruff twine
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --uv --release
.venv/bin/ruff check python tests
.venv/bin/pytest
.venv/bin/python -m trammel.benchmarks.run_local
```

### 4. WebAssembly Step Debugger

```bash
wasm-pack build crates/trammel-wasm --target web --out-dir ../../web/src/wasm --no-pack
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
```

### 5. Full Gate Script

```bash
./scripts/verify_gate.sh
```

### 6. NVIDIA GPU Validation (Google Colab Tesla T4)

Open and run [notebooks/trammel_colab_gpu_validation.ipynb](../notebooks/trammel_colab_gpu_validation.ipynb) on Google Colab with a **T4 GPU** runtime (`Runtime -> Run all`):
https://colab.research.google.com/github/david-engelmann/trammel/blob/main/notebooks/trammel_colab_gpu_validation.ipynb

Measured environment: NVIDIA Tesla T4 (`sm_75`, `14.56 GiB` VRAM), `torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`, `trammel-vm 0.1.1`, `/usr/local/cuda/bin/nvcc`.

A 12-prompt aligned-vs-mismatched Pass-at-1 & Quotient Probability Distortion study (plus `batch=8` `TrammelLogitsProcessor` CUDA benchmark) is staged at [notebooks/trammel_colab_distortion_study.ipynb](../notebooks/trammel_colab_distortion_study.ipynb):
https://colab.research.google.com/github/david-engelmann/trammel/blob/main/notebooks/trammel_colab_distortion_study.ipynb

Full H100/A10G `vLLM` V1 / `SGLang` serving workloads remain staged in `python/trammel/benchmarks/workload.yaml` as **pending Databricks validation**.
