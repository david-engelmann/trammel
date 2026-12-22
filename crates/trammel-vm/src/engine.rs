//! Unified `TrammelVm` facade over Patch, SQL, Tool Catalog, Symbol Scope, and generic IR modes.

use std::fmt;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use trammel_bpe::{VocabBitset, VocabTrie};
use trammel_env::{BranchId, PatchBoundaryMode, TableSchema, ToolSpec, TypeSpec};
use trammel_ir::{IrError, IrModule, decode};

use crate::ir_runner::IrVm;
use crate::patch_vm::PatchVm;
use crate::sql_vm::SqlVm;
use crate::step_trace::{StepTraceLog, StepTraceRecord, compute_pruned_prob_mass};
use crate::symbol_vm::SymbolVm;
use crate::tool_vm::ToolVm;

/// Active attribute-automaton execution mode.
#[derive(Debug, Clone)]
pub enum TrammelMode {
    /// Suffix-automaton `SEARCH`/`REPLACE` patch enforcement.
    Patch(PatchVm),
    /// Dynamic SQL `FROM`/`JOIN`/`WHERE`/`SELECT` scope & typing enforcement.
    Sql(SqlVm),
    /// Dependent MCP/SDK tool-call catalog enforcement (1,000+ tools).
    Tool(ToolVm),
    /// Polyglot receiver-type member access enforcement.
    Symbol(SymbolVm),
    /// Generic compiled `TrammelIR v1` bytecode module.
    Ir(IrVm),
}

/// Statistics returned by `fill_next_token_bitmask`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskStats {
    /// Number of allowed vocabulary tokens (`popcount`).
    pub allowed_vocab_count: u32,
    /// Number of packed `i32` words written (`ceil(vocab_size / 32)`).
    pub words_written: usize,
    /// Wall-clock nanoseconds spent computing the bitmask.
    pub latency_ns: u64,
}

/// Errors produced by `TrammelVm`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VmError {
    /// Invalid or tampered `TrammelIR v1` bytecode.
    Ir(IrError),
    /// Token ID exceeded vocabulary size.
    InvalidTokenId(u32),
    /// Token or byte sequence violated the active grammar/environment constraint.
    RejectedToken {
        /// Token ID that was rejected (`u32::MAX` for raw string input).
        token_id: u32,
    },
    /// Packed output bitmask buffer was shorter than `ceil(vocab_size / 32)`.
    BufferTooSmall {
        /// Minimum required `i32` elements.
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },
}

impl fmt::Display for VmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ir(e) => write!(f, "{e}"),
            Self::InvalidTokenId(tid) => write!(f, "invalid token id {tid}"),
            Self::RejectedToken { token_id } => write!(f, "rejected token {token_id}"),
            Self::BufferTooSmall { expected, actual } => {
                write!(
                    f,
                    "bitmask buffer too small: need {expected} i32 words, got {actual}"
                )
            }
        }
    }
}

impl std::error::Error for VmError {}

impl From<IrError> for VmError {
    fn from(value: IrError) -> Self {
        Self::Ir(value)
    }
}

/// Primary safe-Rust logit-masking virtual machine backing Python, WASM, and benchmark targets.
#[derive(Debug, Clone)]
pub struct TrammelVm {
    vocab: Arc<VocabTrie>,
    mode: TrammelMode,
    scratch: VocabBitset,
    step_idx: u32,
    trace: StepTraceLog,
    last_allowed: u32,
    last_latency_ns: u64,
}

impl TrammelVm {
    /// Constructs a `TrammelVm` in `PatchEnv` mode.
    #[must_use]
    pub fn patch(
        vocab: Arc<VocabTrie>,
        files: &[(String, String)],
        file_idx: usize,
        boundary_mode: PatchBoundaryMode,
    ) -> Self {
        let scratch = VocabBitset::new(vocab.vocab_size());
        Self {
            vocab,
            mode: TrammelMode::Patch(PatchVm::new(files, file_idx, boundary_mode)),
            scratch,
            step_idx: 0,
            trace: StepTraceLog::new(),
            last_allowed: 0,
            last_latency_ns: 0,
        }
    }

    /// Constructs a `TrammelVm` in `RelationalSchemaEnv` SQL mode.
    #[must_use]
    pub fn sql(vocab: Arc<VocabTrie>, tables: Vec<TableSchema>) -> Self {
        let scratch = VocabBitset::new(vocab.vocab_size());
        Self {
            vocab,
            mode: TrammelMode::Sql(SqlVm::new(tables)),
            scratch,
            step_idx: 0,
            trace: StepTraceLog::new(),
            last_allowed: 0,
            last_latency_ns: 0,
        }
    }

    /// Constructs a `TrammelVm` in `TypedToolCatalogEnv` mode.
    #[must_use]
    pub fn tools(vocab: Arc<VocabTrie>, tools: Vec<ToolSpec>, num_types: usize) -> Self {
        let scratch = VocabBitset::new(vocab.vocab_size());
        Self {
            vocab,
            mode: TrammelMode::Tool(ToolVm::new(tools, num_types)),
            scratch,
            step_idx: 0,
            trace: StepTraceLog::new(),
            last_allowed: 0,
            last_latency_ns: 0,
        }
    }

    /// Constructs a `TrammelVm` in `SymbolScopeEnv` mode.
    #[must_use]
    pub fn symbols(vocab: Arc<VocabTrie>, types: Vec<TypeSpec>) -> Self {
        let scratch = VocabBitset::new(vocab.vocab_size());
        Self {
            vocab,
            mode: TrammelMode::Symbol(SymbolVm::new(types)),
            scratch,
            step_idx: 0,
            trace: StepTraceLog::new(),
            last_allowed: 0,
            last_latency_ns: 0,
        }
    }

    /// Decodes CRC32C-verified `TrammelIR v1` bytes and instantiates a `TrammelVm`.
    pub fn from_ir_bytes(vocab: Arc<VocabTrie>, ir_bytes: &[u8]) -> Result<Self, VmError> {
        let module = decode(ir_bytes)?;
        Ok(Self::from_ir(vocab, module))
    }

    /// Instantiates a `TrammelVm` from an already decoded `IrModule`.
    #[must_use]
    pub fn from_ir(vocab: Arc<VocabTrie>, module: IrModule) -> Self {
        let scratch = VocabBitset::new(vocab.vocab_size());
        Self {
            vocab,
            mode: TrammelMode::Ir(IrVm::new(module)),
            scratch,
            step_idx: 0,
            trace: StepTraceLog::new(),
            last_allowed: 0,
            last_latency_ns: 0,
        }
    }

    /// Returns the vocabulary size.
    #[inline]
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.vocab_size()
    }

    /// Returns the shared vocabulary radix trie.
    #[inline]
    #[must_use]
    pub fn vocab(&self) -> &Arc<VocabTrie> {
        &self.vocab
    }

    /// Returns the required packed `i32` buffer length (`ceil(vocab_size / 32)`).
    #[inline]
    #[must_use]
    pub fn bitmask_i32_len(&self) -> usize {
        self.vocab.vocab_size().div_ceil(32)
    }

    /// Returns a reference to the active execution mode.
    #[inline]
    #[must_use]
    pub fn mode(&self) -> &TrammelMode {
        &self.mode
    }

    /// Returns a mutable reference to the active execution mode.
    #[inline]
    pub fn mode_mut(&mut self) -> &mut TrammelMode {
        &mut self.mode
    }

    /// Returns true when the active automaton has reached an accepting terminal configuration.
    #[must_use]
    pub fn is_terminated(&self) -> bool {
        match &self.mode {
            TrammelMode::Patch(vm) => vm.is_terminated(),
            TrammelMode::Sql(vm) => vm.is_terminated(),
            TrammelMode::Tool(vm) => vm.is_terminated(),
            TrammelMode::Symbol(vm) => vm.is_terminated(),
            TrammelMode::Ir(vm) => vm.is_terminated(),
        }
    }

    /// Returns the active `endpos` cardinality in `PatchEnv` mode (`0` in other modes).
    #[must_use]
    pub fn endpos_count(&self) -> u32 {
        match &self.mode {
            TrammelMode::Patch(vm) => vm.endpos_count(),
            _ => 0,
        }
    }

    /// Returns the unique 0-based byte offset in `PatchEnv` mode once `endpos` cardinality is 1.
    #[must_use]
    pub fn unique_endpos_offset(&self) -> Option<usize> {
        match &self.mode {
            TrammelMode::Patch(vm) => vm.unique_endpos_offset(),
            _ => None,
        }
    }

    /// Populates `out_i32` with the packed `int32` legal-token bitmask (XGrammar/vLLM/SGLang ABI).
    pub fn fill_next_token_bitmask(&mut self, out_i32: &mut [i32]) -> Result<MaskStats, VmError> {
        let needed = self.bitmask_i32_len();
        if out_i32.len() < needed {
            return Err(VmError::BufferTooSmall {
                expected: needed,
                actual: out_i32.len(),
            });
        }
        #[cfg(not(target_arch = "wasm32"))]
        let start = Instant::now();
        match &self.mode {
            TrammelMode::Patch(vm) => vm.fill_bitset(&self.vocab, &mut self.scratch),
            TrammelMode::Sql(vm) => vm.fill_bitset(&self.vocab, &mut self.scratch),
            TrammelMode::Tool(vm) => vm.fill_bitset(&self.vocab, &mut self.scratch),
            TrammelMode::Symbol(vm) => vm.fill_bitset(&self.vocab, &mut self.scratch),
            TrammelMode::Ir(vm) => vm.fill_bitset(&self.vocab, &mut self.scratch),
        }
        let words_written = self.scratch.write_packed_i32(out_i32);
        let allowed = self.scratch.count_ones();
        #[cfg(not(target_arch = "wasm32"))]
        let latency_ns = start.elapsed().as_nanos() as u64;
        #[cfg(target_arch = "wasm32")]
        let latency_ns = 0u64;
        self.last_allowed = allowed;
        self.last_latency_ns = latency_ns;
        Ok(MaskStats {
            allowed_vocab_count: allowed,
            words_written,
            latency_ns,
        })
    }

    /// Returns the last computed `VocabBitset` reference without reallocating.
    #[inline]
    #[must_use]
    pub fn last_bitset(&self) -> &VocabBitset {
        &self.scratch
    }

    /// Returns the deterministic jump-forward byte sequence if currently forced.
    #[must_use]
    pub fn find_jump_forward_bytes(&self) -> Option<Vec<u8>> {
        match &self.mode {
            TrammelMode::Patch(vm) => vm.find_jump_forward_bytes(),
            TrammelMode::Sql(vm) => vm.find_jump_forward_bytes(),
            TrammelMode::Tool(vm) => vm.find_jump_forward_bytes(),
            _ => None,
        }
    }

    /// Returns the deterministic jump-forward UTF-8 string if currently forced.
    #[must_use]
    pub fn find_jump_forward_string(&self) -> Option<String> {
        self.find_jump_forward_bytes()
            .and_then(|b| String::from_utf8(b).ok())
    }

    /// Advances the VM by `token_id`.
    pub fn accept_token(&mut self, token_id: u32) -> Result<(), VmError> {
        if (token_id as usize) >= self.vocab.vocab_size() {
            return Err(VmError::InvalidTokenId(token_id));
        }
        let bytes = self.vocab.token_bytes(token_id).to_vec();
        let ok = self.accept_bytes_inner(&bytes);
        if !ok {
            return Err(VmError::RejectedToken { token_id });
        }
        self.step_idx += 1;
        Ok(())
    }

    /// Advances the VM by `token_id` while recording exact pruned probability mass in `step_trace`.
    pub fn accept_token_with_logits(
        &mut self,
        token_id: u32,
        logits: &[f32],
    ) -> Result<StepTraceRecord, VmError> {
        let mut mask = vec![0i32; self.bitmask_i32_len()];
        let stats = self.fill_next_token_bitmask(&mut mask)?;
        let (_z_valid, pruned) = compute_pruned_prob_mass(logits, &mask);
        let jump_len = self.find_jump_forward_bytes().map_or(0, |b| b.len() as u32);
        let token_bytes = self.vocab.token_bytes(token_id).to_vec();
        let rec = StepTraceRecord {
            step_idx: self.step_idx,
            token_id,
            token_bytes,
            allowed_vocab_count: stats.allowed_vocab_count,
            pruned_prob_mass: pruned as f32,
            jump_forward_bytes: jump_len,
            mask_latency_ns: stats.latency_ns,
        };
        self.accept_token(token_id)?;
        self.trace.push(rec.clone());
        Ok(rec)
    }

    /// Advances the VM by raw UTF-8 string bytes.
    pub fn accept_string(&mut self, s: &str) -> Result<(), VmError> {
        if !self.accept_bytes_inner(s.as_bytes()) {
            return Err(VmError::RejectedToken { token_id: u32::MAX });
        }
        self.step_idx += 1;
        Ok(())
    }

    fn accept_bytes_inner(&mut self, bytes: &[u8]) -> bool {
        match &mut self.mode {
            TrammelMode::Patch(vm) => vm.accept_bytes(bytes),
            TrammelMode::Sql(vm) => vm.accept_bytes(bytes),
            TrammelMode::Tool(vm) => vm.accept_bytes(bytes),
            TrammelMode::Symbol(vm) => vm.accept_bytes(bytes),
            TrammelMode::Ir(vm) => vm.accept_bytes(bytes),
        }
    }

    /// Forks the active VM branch in `O(1)`.
    pub fn fork(&mut self) -> BranchId {
        match &mut self.mode {
            TrammelMode::Patch(vm) => vm.fork(),
            TrammelMode::Sql(vm) => vm.fork(),
            TrammelMode::Tool(vm) => vm.fork(),
            TrammelMode::Symbol(vm) => vm.fork(),
            TrammelMode::Ir(_) => BranchId(0),
        }
    }

    /// Rolls back `steps` committed tokens/strings.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let undone = match &mut self.mode {
            TrammelMode::Patch(vm) => vm.rollback(steps),
            TrammelMode::Sql(vm) => vm.rollback(steps),
            TrammelMode::Tool(vm) => vm.rollback(steps),
            TrammelMode::Symbol(vm) => vm.rollback(steps),
            TrammelMode::Ir(vm) => vm.rollback(steps),
        };
        self.step_idx = self.step_idx.saturating_sub(undone as u32);
        undone
    }

    /// Returns the accumulated `StepTraceLog`.
    #[inline]
    #[must_use]
    pub fn trace(&self) -> &StepTraceLog {
        &self.trace
    }

    /// Resets the VM back to step 0 (preserving vocabulary and catalog).
    pub fn reset(&mut self) {
        match &mut self.mode {
            TrammelMode::Patch(vm) => vm.reset(),
            TrammelMode::Sql(vm) => vm.reset(),
            TrammelMode::Tool(vm) => vm.reset_call(),
            TrammelMode::Symbol(vm) => {
                vm.rollback(usize::MAX);
            }
            TrammelMode::Ir(vm) => {
                vm.rollback(usize::MAX);
            }
        };
        self.step_idx = 0;
        self.trace.clear();
        self.last_allowed = 0;
        self.last_latency_ns = 0;
    }
}
