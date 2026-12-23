# Changelog

All notable changes to `trammel` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-22

### Fixed
- **`ToolVm` exact prefix & rollback soundness:** Replaced the approximate identifier-character check in `ToolPhase::ArgKey` with an exact `ParamTrie` rebuilt from un-emitted parameter keys, added closed `enum_values` trie enforcement, fixed the outer closing brace transition (`OuterClose`) for `{"tool": "...", "arguments": {}}`, and stored full undo snapshots so `ToolVm::rollback(steps)` reverts tool selection, emitted parameters, parameter tries, and bound capability handles.
- **`SymbolVm` pure trie soundness:** Replaced mutable-buffer reads inside `SymMatcher` with compact `SymTrie` symbol/member prefix tries and added `SymbolVm::fill_bitset_oracle`.
- **Fresh-clone `pytest` import shadowing:** Removed `pythonpath = ["python"]` from `pyproject.toml` so `uv run pytest` tests the installed wheel including `trammel._native` with zero skipped tests.
- **`deny.toml` & `opam lint` hygiene:** Removed 5 unused license allowances for zero-warning `cargo deny` output and added `maintainers`, `authors`, `homepage`, `bug_reports`, and `source` to `ocaml/dune-project` for zero-warning `opam lint`.

### Added
- Extended `INV-02` differential fuzzing to **6,000 random splits across all 4 VMs** (`PatchVm`, `SqlVm`, `ToolVm`, `SymbolVm`), plus enum-value and `ToolVm::rollback` tests.
- Added `CITATION.cff`, crates.io README/keywords/categories metadata, `publish = false` on non-crate targets (`trammel-wasm`, `trammel-py`), and runnable examples (`crates/trammel-vm/examples/patch_jump_forward.rs`, `examples/vllm_v1_offline.py`).
- Upgraded React 19 WASM debugger with live Suffix-Automaton matched-span highlighting, `Copy Stream` button, topbar links, OpenGraph meta tags, and a `1280x640` `docs/social-preview.png` card.
- Modernized GitHub Actions workflows (`checkout@v7`, `setup-node@v7`, `download-artifact@v8`, `pnpm/action-setup@v6`, `action-gh-release@v3`), added `opam lint` and example execution to CI, and grouped Dependabot updates.

## [0.1.0] - 2026-12-22

### Added
- **OCaml 5.2+ Compiler (`ocaml/`):** `trammelc` CLI and library compiling bidirectional attribute grammars, SQL DDL / Arrow JSON schema catalogs, polyglot receiver-type scopes, 1,000+ dependent MCP/SDK tool catalogs, and `PatchEnv` specs into big-endian CRC32C-verified `TrammelIR v1` bytecode, tested with `alcotest` and `qcheck-core`.
- **Safe Rust Core VM (`crates/`):** `#![forbid(unsafe_code)]` workspace crates `trammel-ir`, `trammel-bpe`, `trammel-env`, and `trammel-vm` (`edition = "2024"`, Apache-2.0):
  - Compressed byte-level BPE radix trie with two-level hierarchical `u64` bitsets and packed `int32` export.
  - Persistent version-tree undo-trail arena (`TrailArena`) supporting zero-allocation `O(1)` `fork()` and `rollback(k)`.
  - Linear-time Blumer et al. (1985) `SuffixAutomaton` and `SuffixAutomatonFileEnv` with unique-`endpos` multi-token `find_jump_forward_string()`.
  - `RelationalSchemaEnv` (`FROM`/`JOIN`/`AS`/`WITH` dynamic aliases and typed columns), `TypedToolCatalogEnv` (1,024+ dependent tools with handle gating), and `SymbolScopeEnv` (lexical shadowing and receiver-type completion).
  - Exact quotient probability distortion audit (`trammel.step_trace.v1`) with optional Apache Arrow IPC / PyCapsule export.
- **Python Bindings & Integrations (`crates/trammel-py`, `python/trammel/`):**
  - Native `PyO3 0.30.1` + `pyo3-arrow 0.21.0` + `arrow 60.2` extension (`trammel._native`).
  - `vLLM` V1 `LogitsProcessor` applying `BatchUpdate` strictly in `removed -> added -> moved` order.
  - `XGrammar 0.2.9` and `SGLang` `BaseGrammarObject` API parity.
  - In-place Triton CUDA packed-`int32` bitmask kernel and reference CUDA C++ source (pending Databricks GPU validation), with vectorized PyTorch CPU and NumPy fallbacks.
- **WebAssembly Step Debugger (`crates/trammel-wasm`, `web/`):** React 19 + TypeScript 5.7+ + Vite debugger executing the compiled Rust VM live in the browser across Patch, SQL, MCP Tools, and Symbol Scope scenarios.
- **Documentation & Verification:** `docs/THEORY.md`, `docs/ARCHITECTURE.md`, `docs/INVARIANTS.md`, `docs/REPRODUCIBILITY.md`, `docs/DEVIATIONS.md`, cross-language golden fixture `fixtures/golden.trml.bin`, GitHub Actions CI (`ubuntu-latest` & `macos-latest`), GitHub Pages deployment, and tag-triggered release workflow.
