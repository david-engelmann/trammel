# Architecture — `trammel`

`trammel` compiles context-sensitive attribute grammars, SQL DDL / Arrow JSON schemas, polyglot receiver-type scopes, and dependent MCP/SDK tool catalogs into CRC32C-verified `TrammelIR v1` bytecode executed by a `#![forbid(unsafe_code)]` Rust logit-masking VM.

## Component Layout

| Layer | Path | Responsibility |
| :--- | :--- | :--- |
| Compiler (OCaml 5.2+) | `ocaml/` | Bidirectional attribute-grammar checker, SQL DDL / Arrow JSON loader, receiver-scope & 1k+ tool catalog compiler, `trammelc` CLI emitting big-endian CRC32C-verified `TrammelIR v1`. |
| IR Wire Format | `crates/trammel-ir` | `#![forbid(unsafe_code)]` zero-dependency `TrammelIR v1` definitions, big-endian encoder/decoder, pure-Rust Castagnoli CRC32C verification, structural validator. |
| BPE Radix Trie | `crates/trammel-bpe` | `#![forbid(unsafe_code)]` compressed byte-level BPE radix trie, 256-bit `ByteSet`, two-level hierarchical `VocabBitset` (`u64` words + summary layer), packed `i32` ABI export, synthetic 152,064-token generator. |
| Live Environments | `crates/trammel-env` | `#![forbid(unsafe_code)]` persistent version-tree `TrailArena`, linear-time `SuffixAutomaton` & `SuffixAutomatonFileEnv`, `RelationalSchemaEnv`, `TypedToolCatalogEnv`, `SymbolScopeEnv`. |
| Attribute-Automaton VM | `crates/trammel-vm` | `#![forbid(unsafe_code)]` `TrammelVm` unifying `PatchVm`, `SqlVm`, `ToolVm`, `SymbolVm`, and generic `IrVm`; exact quotient distortion audit (`trammel.step_trace.v1`) with optional Arrow IPC feature. |
| WASM Bridge | `crates/trammel-wasm` | `wasm-bindgen = "=0.2.118"` facade exposing `TrammelDebugger` to the React 19 step debugger. |
| Python Native Ext | `crates/trammel-py` | `PyO3 0.30.1` + `pyo3-arrow 0.21.0` + `arrow 60.2` extension module (`trammel._native`). |
| Python Integrations | `python/trammel/` | `vLLM` V1 `LogitsProcessor` (`removed -> added -> moved`), `XGrammar 0.2.9` parity, `SGLang` `BaseGrammarObject` parity, Triton CUDA kernel + PyTorch/NumPy CPU fallback, `trammel.step_trace.v1` helpers, local benchmarks. |
| Web Step Debugger | `web/` | React 19 + TypeScript 5.7+ + Vite static app executing the compiled Rust VM directly in WebAssembly. |

## `TrammelIR v1` Binary Format

```text
+--------+---------+-------+-------------+-------------+--- ... ---+----------+
| "TRML" | version | flags | payload_len | start_state |  payload  |  CRC32C  |
| 4 B    | u16 BE  | u16 BE| u32 BE      | u32 BE      |  N bytes  |  u32 BE  |
+--------+---------+-------+-------------+-------------+--- ... ---+----------+
```

Payload sections (all integers big-endian):
1. `strings`: interned UTF-8 string table.
2. `types`: polyglot `Primitive | Struct | Module | Handle | Array | Nullable | Any` definitions and field/method signatures.
3. `tables`: SQL / Arrow table and typed column catalogs.
4. `tools`: MCP/SDK tool definitions with return handles, handle preconditions, required parameters, and closed enum domains.
5. `patch_files`: embedded `(path, content)` buffers for `PatchEnv`.
6. `states`: attribute-automaton states with `ByteRange`, `Literal`, `Call`, `Return`, `Epsilon`, `Effect`, and `EnvGuard` transitions.
7. `metadata_json_str`: optional string-table index for compiler metadata.

The trailing 4-byte Castagnoli CRC32C covers every byte of header + payload (`crc32c("123456789") = 0xe3069283`).

## Cross-Repo Integration (`trammel.step_trace.v1`)

```mermaid
sequenceDiagram
    participant Engine as vLLM V1 / SGLang Engine
    participant Proc as TrammelLogitsProcessor
    participant VM as Rust TrammelVm (PyO3)
    participant GPU as Triton / CUDA Kernel
    participant Arrow as panegrid (Arrow IPC)

    Engine->>Proc: update_state(BatchUpdate)
    Note over Proc: Strictly removed -> added -> moved
    Engine->>Proc: apply(logits_gpu [B, V])
    loop each active slot i
        Proc->>VM: accept_token(prev_tok[i])
        Proc->>VM: fill_next_token_bitmask(bitmask[i])
        VM-->>Proc: packed int32 mask + allowed_count + latency_ns
    end
    Proc->>GPU: apply_token_bitmask_inplace(logits_gpu, bitmask, active_idx)
    GPU-->>Engine: disallowed logits masked to -inf in-place
    Proc->>Arrow: export_step_trace_arrow() (trammel.step_trace.v1)
```

Both `crates/trammel-vm` (`arrow` feature), `crates/trammel-py` (`export_step_trace_arrow` via `pyo3-arrow` PyCapsule), and `python/trammel/step_trace.py` (`records_to_arrow_table`) produce identical Apache Arrow schemas matching `CROSS_REPO_CONTRACTS.md` verbatim:

| Column | Arrow Type | Nullable |
| :--- | :--- | :--- |
| `step_idx` | `UInt32` | `false` |
| `token_id` | `UInt32` | `false` |
| `token_bytes` | `Binary` | `false` |
| `allowed_vocab_count` | `UInt32` | `false` |
| `pruned_prob_mass` | `Float32` | `false` |
| `jump_forward_bytes` | `UInt32` | `false` |
| `mask_latency_ns` | `UInt64` | `false` |
