# Engineering & Formal Language Contract — `trammel`

License: Apache-2.0

## Hard Invariants
1. **INV-01 (Sub-40us Single-Core Step Budget):** `fill_next_token_bitmask` on a 152k+ BPE vocabulary executes in under 40 microseconds p99 on a single CPU core so mask computation hides behind GPU forward decode passes.
2. **INV-02 (BPE Multi-Terminal Prefix Soundness):** Token `t` is unmasked iff `bytes(t)` is a valid byte prefix of at least one context-sensitively legal continuation from the active pushdown + attribute-environment configuration (verified by exhaustive differential fuzzing against a full-vocabulary oracle).
3. **INV-03 (Suffix-Automaton Unique-Span Jump-Forward):** In `PatchEnv` mode, workspace file buffers are indexed by a linear-time Suffix Automaton; `SEARCH` hunks match target file bytes on pass 1 and emit deterministic multi-token `find_jump_forward_string()` continuations once active `endpos` cardinality reaches 1.
4. **INV-04 (O(1) Undo-Trail Speculative Rollback & Fork):** All symbol-table, SQL-alias, and automaton mutations record onto a zero-allocation undo trail supporting `rollback(k)` and `fork()` for tree speculative decoding.
5. **INV-05 (Exact `vLLM` V1 & `SGLang` Bitmask ABI):** Pure Rust VM crates enforce `#![forbid(unsafe_code)]`; Python bindings implement `vLLM` V1 `LogitsProcessor` (`BatchUpdate` applied strictly in `removed -> added -> moved` order) and `XGrammar 0.2.9` / `SGLang` packed `int32` bitmask + in-place GPU masking semantics.
