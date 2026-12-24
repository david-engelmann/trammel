# Deviations from Initial Specification — `trammel`

Every departure from the initial specification targets is logged here transparently.

## 1. Registry Package Name Collisions

Bare `trammel` is already registered by unrelated projects on crates.io, PyPI, and npm:
- **crates.io:** Individual workspace crates are published under their own available names: `trammel-ir`, `trammel-bpe`, `trammel-env`, `trammel-vm`, `trammel-wasm`, and `trammel-py` (all verified HTTP 404 / available on 2026-12-22).
- **PyPI:** Distribution name is `trammel-vm` (`pip install trammel-vm`), providing import package `trammel`.
- **npm:** Web debugger package is scoped as `@trammel-vm/debugger` (marked `private: true` as a static demo app deployed to GitHub Pages).

## 2. Version Pin Adjustments

- **`wasm-bindgen = "=0.2.118"`** (latest on crates.io at build time was `0.2.130`): pinned to exact `=0.2.118` to match the locally installed `wasm-bindgen-cli 0.2.118` binary and avoid schema mismatch errors during `wasm-pack` bundling.
- **`rust-version = "1.88"`** (initially `"1.85"`): `arrow = "60.2"` (specifically `arrow-array 60.2.0`, `arrow-schema 60.2.0`, and `arrow-ipc 60.2.0`) declares MSRV 1.88. Local toolchain is Rust `1.100.0`.
- **Direct Arrow subcrates in `trammel-vm` / `trammel-py`:** `trammel-vm`'s optional `arrow` feature depends directly on `arrow-array`, `arrow-schema`, and `arrow-ipc` (`60.2.0`) rather than the umbrella `arrow` crate, avoiding unused compute/cast/string crates while producing identical `arrow_array::RecordBatch` types consumed by `pyo3-arrow = "0.21.0"`.
- **Zero-dependency CRC32C in `trammel-ir`:** Implemented a pure-Rust `#![forbid(unsafe_code)]` Castagnoli CRC32C lookup table (and mirrored it in pure OCaml in `ocaml/lib/crc32c.ml`) verified against the standard check vector `crc32c("123456789") = 0xe3069283`, avoiding an extra build dependency on `wasm32-unknown-unknown`.

## 3. Hardware & GPU Execution Fallback

Development and local verification ran on an Apple Silicon macOS host with **no NVIDIA GPU**:
- Triton kernel (`_trammel_apply_bitmask_kernel` in `python/trammel/triton_kernel.py`) and reference CUDA C++ kernel (`CUDA_KERNEL_SOURCE`) are implemented cleanly and gated behind CUDA/Triton availability checks.
- All local tests execute the vectorized PyTorch CPU / NumPy fallback paths with identical packed `int32` bit semantics.
- Both kernels were subsequently **GPU-verified** on an NVIDIA **Tesla T4** via Google Colab (`notebooks/trammel_colab_gpu_validation.ipynb`: `12/12` Triton `fp16`/`fp32`/`bf16` checks, `4/4` `nvcc` CUDA C++ checks, `152,064`-vocab latency benchmarks, and `Qwen/Qwen2.5-Coder-0.5B-Instruct` constrained decoding trace).
- Full H100/A10G `vLLM` V1 / `SGLang` serving throughput and multi-prompt pass-at-1 numbers remain explicitly marked **pending Databricks validation** (`python/trammel/benchmarks/workload.yaml`). No `databricks` CLI commands were executed.

## 4. SQL Clause Ordering in `SqlVm`

`SqlVm` enforces pipe/FROM-first clause ordering (`FROM orders AS o JOIN users AS u WHERE o.amount > 100 SELECT o.id;`) so that every alias and column reference in `WHERE` and `SELECT` is constrained strictly left-to-right by tables bound earlier in the same single decode pass without speculative lookahead. `RelationalSchemaEnv` itself supports arbitrary push/pop scopes, CTE declarations, and alias bindings in any order.

## 5. Transitive Advisory Exceptions (`deny.toml`)

`cargo deny check advisories` flags `RUSTSEC-2026-0543` (`chrono`) and `RUSTSEC-2026-0555` (`chrono-tz`) as upstream *unmaintained* (no vulnerability, no safe upgrade published). Both are pulled transitively by `arrow-array 60.2.0` and `pyo3 0.30.1`; they are explicitly allow-listed in `deny.toml` with rationale until upstream migrates off `chrono`.
