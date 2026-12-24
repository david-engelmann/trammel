# trammel

[![CI](https://github.com/david-engelmann/trammel/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/trammel/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/trammel-vm.svg)](https://pypi.org/project/trammel-vm/)
[![crates.io](https://img.shields.io/crates/v/trammel-vm.svg)](https://crates.io/crates/trammel-vm)
[![docs.rs](https://docs.rs/trammel-vm/badge.svg)](https://docs.rs/trammel-vm)
[![GitHub Release](https://img.shields.io/github/v/release/david-engelmann/trammel.svg)](https://github.com/david-engelmann/trammel/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Live Debugger](https://img.shields.io/badge/debugger-WASM%20demo-10b981.svg)](https://david-engelmann.github.io/trammel/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/david-engelmann/trammel/blob/main/notebooks/trammel_colab_gpu_validation.ipynb)

**Compiled binding-aware context-sensitive attribute-grammar and live-symbol-table logit VM for LLM structured decoding.**

`trammel` compiles dynamic file-span, SQL alias/column, receiver-type, and dependent MCP/SDK tool-catalog constraints from OCaml 5.2+ into CRC32C-verified `TrammelIR v1` bytecode executed by a `#![forbid(unsafe_code)]` Rust VM in **~8 microseconds** on a 152,064-token vocabulary — with `O(1)` undo-trail `rollback(k)` / `fork()`, exact `vLLM` V1 / `XGrammar 0.2.9` / `SGLang` parity, and live WebAssembly debugging.

![trammel React 19 WASM Step Debugger showing Suffix-Automaton unique endpos jump-forward and quotient probability distortion](docs/debugger-screenshot.png)

## The Problem & New Ground

Context-free grammar engines (`XGrammar`, `llguidance`) enforce syntax efficiently, while academic type-constrained decoders frequently run over Python or LSP RPC at tens of milliseconds per token and do not track byte-level BPE dead-ends or mid-token probability distortion.

`trammel` bridges that gap in three ways:
1. **Unique-`endpos` Suffix-Automaton Jump-Forward (`INV-03`):** Workspace file buffers are indexed in linear time by a Blumer et al. (1985) Suffix Automaton (`SuffixAutomatonFileEnv`). `SEARCH` hunks stay byte-valid on pass 1 and emit deterministic multi-token `find_jump_forward_string()` continuations the instant active `endpos` cardinality reaches `1`.
2. **Dynamic Binding Environments on a Zero-Allocation Undo Trail (`INV-04`):** `RelationalSchemaEnv` (`FROM`/`JOIN`/`AS`/`WITH` dynamic aliases & typed columns), `TypedToolCatalogEnv` (1,024+ dependent MCP/SDK tools gated by capability handles), and `SymbolScopeEnv` (lexical shadowing & receiver-type member access) all record reversible mutations on a persistent version-tree `TrailArena`.
3. **Quotient Probability Distortion Audit (`trammel.step_trace.v1`):** Every decode step records `pruned_prob_mass = 1 - Z_valid` (computed in `f64` max-shift log-sum-exp), quantifying exact divergence `KL(P_valid || P) = -log(Z_valid)` between base LM logits and active binding rules in a cross-repo Apache Arrow schema consumable by `panegrid`.

## Architecture

```mermaid
flowchart LR
    subgraph Compiler["OCaml 5.2+ Frontend (ocaml/)"]
        AG["Bidirectional Attribute Grammar"]
        DDL["SQL DDL & Arrow JSON Catalog"]
        SC["Module / Receiver & 1k+ Tool Scope"]
        PC["PatchEnv Spec"]
        TC["trammelc"]
        AG --> TC
        DDL --> TC
        SC --> TC
        PC --> TC
    end

    IR["TrammelIR v1<br/>(Big-Endian + CRC32C)"]
    TC --> IR

    subgraph Core["Safe Rust VM (#![forbid(unsafe_code)])"]
        TIR["trammel-ir"]
        BPE["trammel-bpe<br/>Radix Trie + Hierarchical Bitsets"]
        ENV["trammel-env<br/>TrailArena + SAM + SQL + Tools + Symbols"]
        VM["trammel-vm<br/>fill_next_token_bitmask + step_trace.v1"]
        IR --> TIR --> VM
        BPE --> VM
        ENV --> VM
    end

    subgraph Targets["Runtime & Tooling Targets"]
        PY["trammel-py (PyO3 0.30.1 + pyo3-arrow 0.21.0)<br/>vLLM V1 | SGLang | XGrammar 0.2.9"]
        GPU["Triton / CUDA Kernel<br/>(+ PyTorch / NumPy CPU fallback)"]
        WASM["trammel-wasm + web/<br/>React 19 WASM Debugger"]
        ARROW["Apache Arrow IPC / PyCapsule<br/>trammel.step_trace.v1"]
    end

    VM --> PY --> GPU
    VM --> WASM
    VM --> ARROW
```

## Installation

### Rust (crates.io)

```bash
cargo add trammel-vm        # Full safe VM + Patch/SQL/Tool/Symbol engines
cargo add trammel-ir        # TrammelIR v1 bytecode codec & CRC32C validator
cargo add trammel-bpe       # Compressed BPE radix trie & hierarchical bitsets
cargo add trammel-env       # Undo-trail arena & live dynamic environments
```

### Python (PyPI)

```bash
pip install trammel-vm      # Imports as `trammel` (Linux x86_64 & macOS arm64 wheels)
```

Prebuilt wheels (CPython 3.11–3.15, free-threaded `3.14t`/`3.15t`, PyPy 3.11) are live on [PyPI](https://pypi.org/project/trammel-vm/) and attached to every [GitHub Release](https://github.com/david-engelmann/trammel/releases). From source:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy pytest pyarrow maturin ruff
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --uv --release
```

### OCaml Compiler (`trammelc`)

```bash
opam exec -- dune build --root ocaml
opam exec -- dune exec --root ocaml trammelc -- emit-golden -o golden.trml.bin --tools 16
```

## Quickstart (Fresh Clone)

```bash
git clone https://github.com/david-engelmann/trammel.git
cd trammel

# 1. Verify Rust core crates, OCaml compiler, Python package, and Web debugger
./scripts/verify_gate.sh

# 2. Build the native Python extension (requires uv + maturin)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy pytest pyarrow maturin ruff
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --uv --release

# 3. Run Python tests & local jump-forward / distortion study
.venv/bin/pytest
.venv/bin/python -m trammel.benchmarks.run_local

# 4. Run Criterion 152,064-token single-core latency benchmark
cargo bench -p trammel-vm --bench bitmask_bench

# 5. Run end-to-end Rust & Python examples
cargo run -p trammel-vm --example patch_jump_forward
.venv/bin/python examples/vllm_v1_offline.py
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for OCaml `opam`, `wasm-pack`, and `pnpm` setup instructions.

### Python API Example

```python
from trammel import GrammarCompiler, GrammarMatcher, TokenizerInfo

vocab = [b""] + [bytes([b]) for b in range(256)]
compiler = GrammarCompiler(TokenizerInfo(vocab))

file_body = (
    "fn alpha() -> i32 {\n    let x = 1;\n    x\n}\n\n"
    "fn beta_unique(n: i32) -> i32 {\n    let x = 1;\n    n + x\n}\n"
)
grammar = compiler.compile_patch([("src/lib.rs", file_body)], file_idx=0, mode="whole_line")
matcher = GrammarMatcher(grammar)

# Jump deterministically over "<<<<<<< SEARCH\n"
matcher.accept_string(matcher.find_jump_forward_string())
# Once unique endpos is reached, emit the rest of the line in one step
matcher.accept_string("fn beta_")
assert matcher.endpos_count == 1
print(matcher.find_jump_forward_string())  # "unique(n: i32) -> i32 {\n"
```

## Feature & Validation Status

| Component | Status | Notes |
| :--- | :--- | :--- |
| OCaml 5.2+ `trammelc` compiler & `TrammelIR v1` CRC32C codec | **Implemented & verified** | 5/5 `alcotest` + `qcheck-core` tests; golden fixture `fixtures/golden.trml.bin` decoded & run by Rust & Python |
| `#![forbid(unsafe_code)]` Rust core (`trammel-ir`, `trammel-bpe`, `trammel-env`, `trammel-vm`) | **Implemented & verified** | `INV-01`..`INV-05` mapped in [docs/INVARIANTS.md](docs/INVARIANTS.md); zero `clippy -D warnings` |
| BPE radix-trie soundness (`INV-02`) | **Implemented & verified** | 6,000+ random multi-terminal splits (2,500 `PatchVm` + 2,500 `SqlVm` + 500 `ToolVm` + 500 `SymbolVm`) vs. brute-force oracle |
| Suffix-Automaton unique-`endpos` jump-forward (`INV-03`) | **Implemented & verified** | Blumer et al. (1985) bounds asserted; `WholeLineSearch` & `ExactAnchoredToEnd` modes |
| `O(1)` undo-trail `rollback(k)` / `fork()` (`INV-04`) | **Implemented & verified** | `TrailArena` tested across Patch, SQL (`AS`/`JOIN`/CTE), Tool Catalog (1,024 tools), and Symbol Scope |
| `PyO3 0.30.1` + `pyo3-arrow 0.21.0` native bindings | **Implemented & verified** | Exports `trammel.step_trace.v1` via Arrow IPC & PyCapsule |
| `vLLM` V1 `LogitsProcessor` (`removed -> added -> moved`) | **Implemented (unit-tested)** | Tested offline with `UNIDIRECTIONAL` / `SWAP` updates; live GPU serving pending Databricks validation |
| `XGrammar 0.2.9` & `SGLang` `BaseGrammarObject` parity | **Implemented (unit-tested)** | Packed `int32` bitmask layout verified on non-multiples of 32 |
| Triton `@triton.jit` & CUDA C++ in-place bitmask kernel | **Implemented & GPU-verified (Tesla T4)** | `12/12` Triton (`fp16`/`fp32`/`bf16`) and `4/4` `nvcc` CUDA C++ bit-exact checks passed on Colab NVIDIA Tesla T4 (`152,064` & `152,065` vocabs, full & partial batch `indices`); CPU PyTorch/NumPy fallback tested locally |
| Live `vLLM` V1 / `SGLang` H100/A10G pass-at-1 distortion study | **Pending Databricks validation** | Kernel & `Qwen/Qwen2.5-Coder-0.5B-Instruct` trace verified on Colab Tesla T4; H100/A10G serving workload staged at `python/trammel/benchmarks/workload.yaml` |
| React 19 + WASM step debugger (`web/`) | **Implemented & deployed** | Live static demo runs `trammel-vm` compiled to `wasm32-unknown-unknown` |

## Measured NVIDIA GPU Benchmarks (Google Colab Tesla T4)

Reproduce via [notebooks/trammel_colab_gpu_validation.ipynb](notebooks/trammel_colab_gpu_validation.ipynb) ([Open In Colab](https://colab.research.google.com/github/david-engelmann/trammel/blob/main/notebooks/trammel_colab_gpu_validation.ipynb)).

**Environment:** NVIDIA **Tesla T4** (`sm_75`, `14.56 GiB` VRAM), `torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`, `trammel-vm 0.1.1` (from PyPI), `/usr/local/cuda/bin/nvcc`.

### Bit-Exactness (`INV-05`)
- **Triton `@triton.jit`:** `12/12` checks **bit-exact** (`torch.equal`) vs. CPU reference across `vocab_size` `152,064` & `152,065`, dtypes `float32` / `float16` / `bfloat16`, and full + partial `indices=[0, 3, 7]`.
- **CUDA C++ (`nvcc -O3`):** `4/4` checks **bit-exact** vs. CPU reference across `vocab_size` `152,064` & `152,065` (full & partial `row_indices`).
- **`TrammelLogitsProcessor` (`removed -> added -> moved`) + `trammel.step_trace.v1` Arrow IPC:** verified on CUDA logits tensor.

### In-Place Bitmask Kernel Latency (`vocab_size = 152,064`, 200 iters, `torch.cuda.Event`)

| `dtype` | `batch_size` | Triton GPU p50 (µs) | Triton GPU p99 (µs) | Pinned H2D + Triton p50 (µs) | Pinned H2D + Triton p99 (µs) | PyTorch Baseline p50 (µs) | Speedup vs. PyTorch (p50) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `float16` | `1` | `79.87` | `4,168.65` | `195.09` | `2,264.00` | `206.86` | `2.6x` |
| `float16` | `8` | **`38.94`** | `68.38` | `111.26` | `182.32` | `949.78` | **`24.4x`** |
| `float16` | `32` | **`137.20`** | `174.23` | `279.10` | `332.59` | `1,919.82` | **`14.0x`** |
| `float16` | `64` | **`194.21`** | `236.35` | `348.38` | `468.67` | `3,576.05` | **`18.4x`** |
| `float16` | `128` | **`370.21`** | `416.51` | `624.34` | `776.70` | `18,604.24` | **`50.3x`** |
| `float32` | `1` | `73.71` | `2,154.53` | `204.32` | `7,210.32` | `336.26` | `4.6x` |
| `float32` | `8` | **`94.21`** | `3,111.51` | `216.59` | `4,929.19` | `1,181.84` | **`12.5x`** |
| `float32` | `32` | **`238.58`** | `274.49` | `371.09` | `1,421.16` | `3,934.40` | **`16.5x`** |
| `float32` | `64` | **`405.55`** | `468.07` | `611.49` | `2,656.26` | `6,217.46` | **`15.3x`** |
| `float32` | `128` | **`747.74`** | `786.53` | `1,050.05` | `2,741.16` | `12,650.40` | **`16.9x`** |

### Real Code LM Trace (`Qwen/Qwen2.5-Coder-0.5B-Instruct`, `151,936`-token BPE vocab on Tesla T4)

| Metric | Measured Value |
| :--- | ---: |
| `SEARCH` block bytes + opening marker | `60 B` + `15 B` (`75 B` total) |
| Target tokens without jump-forward | `23` |
| Steps with unique-`endpos` jump-forward | **`4`** (`66 B` jumped deterministically: `15 B` marker + `51 B` suffix) |
| Unique-`endpos` continuation emitted | `"_order_unique(order_id: u64, amount: u64) -> u64 {\n"` |
| Mean / max pruned probability mass (`1 - Z_valid`) | `0.354486` / `0.707664` |
| Mean allowed vocabulary | `11.0 / 151,936` |
| Unconstrained argmax valid steps | `2/2` |
| Rust `fill_next_token_bitmask` on Colab CPU (`p50` / `p99`) | `156.63 µs` / `168.96 µs` |
| Unwarmed Triton e2e step (`p50` / `p99`, includes first JIT compile) | `29,564.66 µs` / `58,356.13 µs` |

*Additional staged benchmarks:*
- 12-prompt aligned-vs-mismatched Pass-at-1 & Quotient Distortion study (`Qwen/Qwen2.5-Coder-0.5B-Instruct` + `batch=8` `TrammelLogitsProcessor` CUDA): [notebooks/trammel_colab_distortion_study.ipynb](notebooks/trammel_colab_distortion_study.ipynb) ([Open In Colab](https://colab.research.google.com/github/david-engelmann/trammel/blob/main/notebooks/trammel_colab_distortion_study.ipynb)).
- Full H100/A10G `vLLM` V1 / `SGLang` serving throughput and multi-prompt pass-at-1 distortion curves remain **pending Databricks validation** (`python/trammel/benchmarks/workload.yaml`).

## Benchmarks (Measured Locally Only)

**Hardware & environment:** Apple M3 Max (16 cores, macOS 14.6), Rust `1.100.0`, single-threaded release/bench profile, synthetic 152,064-token BPE vocabulary (`DEFAULT_LARGE_VOCAB_SIZE = 152_064`). Runs executed while sibling repositories were building on the same machine.

### Single-Core `fill_next_token_bitmask` Latency (Criterion 0.8.2, Uncached)

| Workload (152,064-token vocab) | Lower 95% CI | Median / Estimate | Upper 95% CI | Target (`INV-01`) |
| :--- | ---: | ---: | ---: | ---: |
| `patch_unique_endpos` | `7.79 µs` | **`8.47 µs`** | `9.23 µs` | `< 40 µs` |
| `sql_where_alias_column` | `7.87 µs` | **`8.39 µs`** | `8.92 µs` | `< 40 µs` |
| `tool_catalog_1024_name` | `7.54 µs` | **`7.93 µs`** | `8.37 µs` | `< 40 µs` |

### Release Invariant Test (`inv01_fill_bitmask_152k_latency_budget`, 200 samples, v0.1.1)

- `PatchVm` (unique `endpos`, 152,064 tokens): `min = 2.88 µs`, `p50 = 2.96 µs`, `p99 = 12.54 µs` (under concurrent host load; `< 40 µs` budget asserted).
- Full H100/A10G Databricks cluster `vLLM` V1 / `SGLang` serving throughput: **pending Databricks validation** (see [python/trammel/benchmarks/workload.yaml](python/trammel/benchmarks/workload.yaml); zero Databricks spend incurred).

### Offline Unique-`endpos` Jump-Forward & Quotient Distortion Study (`run_local.py`)

| Metric | Measured Value |
| :--- | ---: |
| `SEARCH` hunk body + opening marker bytes | `97 B` (`15 B` marker + `82 B` code) |
| Byte-level steps without jump-forward | `97` |
| Steps with unique-`endpos` jump-forward | **`6`** (`93 B` jumped deterministically) |
| Pruned probability mass (random aligned logits) | `0.982065` |
| Pruned probability mass (mismatched logits, `+12.0` on illegal byte) | `0.999801` |

## Documentation

- [CONTRACT.md](CONTRACT.md) — Hard invariants (`INV-01`..`INV-05`)
- [docs/INVARIANTS.md](docs/INVARIANTS.md) — Invariant-to-test mapping
- [docs/THEORY.md](docs/THEORY.md) — Suffix Automaton bounds, unique-`endpos` optimality, quotient probability distortion, and BPE prefix soundness
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, `TrammelIR v1` wire format, and `trammel.step_trace.v1` schema
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — Exact toolchain versions and reproduction commands
- [docs/DEVIATIONS.md](docs/DEVIATIONS.md) — Package naming, version pin adjustments, CPU fallback, and advisory exceptions
- [CHANGELOG.md](CHANGELOG.md) — Release history
- [CITATION.cff](CITATION.cff) — Citation metadata (GitHub "Cite this repository" widget)

## Package Naming

Because bare `trammel` is already registered on crates.io, PyPI, and npm by unrelated projects:
- **crates.io (`0.1.1`):** `trammel-ir`, `trammel-bpe`, `trammel-env`, `trammel-vm` (`trammel-wasm` and `trammel-py` are workspace crates marked `publish = false`)
- **PyPI (`0.1.1`):** `trammel-vm` (`pip install trammel-vm`, imports as `trammel`)
- **npm:** `@trammel-vm/debugger` (private static WASM demo)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
