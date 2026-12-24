//! WebAssembly debugger bridge exposing live `trammel-vm` state to React 19.

use std::sync::Arc;

use serde::Serialize;
use trammel_bpe::VocabTrie;
use trammel_bpe::bitset::packed_i32_get;
use trammel_env::{
    ColumnSchema, MemberSpec, PatchBoundaryMode, TableSchema, ToolParamSpec, ToolSpec, TypeSpec,
};
use trammel_ir::{DataType, MemberKind, NO_ID, TypeKind};
use trammel_vm::{TrammelMode, TrammelVm, compute_pruned_prob_mass};
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = "export function trammel_perf_now_ms() { return performance.now(); }")]
unsafe extern "C" {
    fn trammel_perf_now_ms() -> f64;
}

#[cfg(not(target_arch = "wasm32"))]
fn trammel_perf_now_ms() -> f64 {
    0.0
}

#[derive(Serialize)]
struct TokenOption {
    token_id: u32,
    text: String,
    prob_before: f64,
    prob_after: f64,
}

#[derive(Serialize)]
struct StepSnapshot {
    scenario: String,
    phase: String,
    generated: String,
    allowed_count: u32,
    vocab_size: usize,
    endpos_count: u32,
    unique_endpos_offset: Option<usize>,
    jump_forward: Option<String>,
    terminated: bool,
    pruned_prob_mass: f64,
    kl_nats: f64,
    latency_us: f64,
    step_count: usize,
    active_branch: u32,
    branches: Vec<u32>,
    allowed_tokens: Vec<TokenOption>,
    trace: Vec<TraceEntry>,
    target_text: String,
}

#[derive(Clone, Serialize)]
struct TraceEntry {
    step_idx: u32,
    token_id: u32,
    token_text: String,
    allowed_vocab_count: u32,
    pruned_prob_mass: f64,
    jump_forward_bytes: u32,
    mask_latency_ns: u64,
}

const DEMO_PATCH_FILE: &str = "\
fn process_order(order_id: u64) -> u64 {
    let fee = 10;
    order_id + fee
}

fn settle_order_unique(order_id: u64, amount: u64) -> u64 {
    let fee = 10;
    let net = amount.saturating_sub(fee);
    order_id ^ net
}
";

fn build_demo_vocab() -> VocabTrie {
    let mut tokens: Vec<Vec<u8>> = Vec::new();
    tokens.push(Vec::new());
    for b in 0x20u8..=0x7e {
        tokens.push(vec![b]);
    }
    tokens.push(vec![b'\n']);
    for chunk in [
        "<<<<<<< SEARCH\n",
        "=======\n",
        ">>>>>>> REPLACE\n",
        "fn ",
        "process_order",
        "settle_order_unique",
        "settle_",
        "    let fee = 10;\n",
        "    let fee = 5;\n",
        "    let net = amount.saturating_sub(fee);\n",
        "    order_id ^ net\n",
        "FROM ",
        "orders",
        "users",
        " AS ",
        " JOIN ",
        " WHERE ",
        " SELECT ",
        "o.",
        "u.",
        "amount",
        "user_id",
        "email",
        "status",
        "settled",
        "id",
        " > ",
        " = ",
        "true",
        "false",
        "'paid'",
        "100",
        "{\"tool\": \"",
        "\", \"arguments\": {",
        "open_session",
        "fetch_orders",
        "run_query",
        "\"id\": ",
        "\"note\": ",
        "\"ok\"",
        "42",
        "client.",
        "connect",
        "execute",
        "close",
        "();",
    ] {
        tokens.push(chunk.as_bytes().to_vec());
    }
    VocabTrie::from_tokens(&tokens)
}

fn demo_tables() -> Vec<TableSchema> {
    vec![
        TableSchema {
            name: "orders".to_owned(),
            columns: vec![
                ColumnSchema {
                    name: "id".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                ColumnSchema {
                    name: "user_id".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                ColumnSchema {
                    name: "amount".to_owned(),
                    data_type: DataType::Float64,
                    nullable: false,
                },
                ColumnSchema {
                    name: "status".to_owned(),
                    data_type: DataType::Text,
                    nullable: false,
                },
                ColumnSchema {
                    name: "settled".to_owned(),
                    data_type: DataType::Bool,
                    nullable: false,
                },
            ],
        },
        TableSchema {
            name: "users".to_owned(),
            columns: vec![
                ColumnSchema {
                    name: "id".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                ColumnSchema {
                    name: "email".to_owned(),
                    data_type: DataType::Text,
                    nullable: false,
                },
            ],
        },
    ]
}

fn demo_tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            tool_id: 0,
            name: "open_session".to_owned(),
            return_type_id: 1,
            required_handle_type_id: NO_ID,
            params: vec![ToolParamSpec {
                name: "id".to_owned(),
                data_type: DataType::Int64,
                required: true,
                ref_type_id: NO_ID,
                enum_values: Vec::new(),
            }],
        },
        ToolSpec {
            tool_id: 1,
            name: "fetch_orders".to_owned(),
            return_type_id: NO_ID,
            required_handle_type_id: 1,
            params: vec![ToolParamSpec {
                name: "note".to_owned(),
                data_type: DataType::Text,
                required: false,
                ref_type_id: NO_ID,
                enum_values: Vec::new(),
            }],
        },
        ToolSpec {
            tool_id: 2,
            name: "run_query".to_owned(),
            return_type_id: NO_ID,
            required_handle_type_id: NO_ID,
            params: vec![ToolParamSpec {
                name: "id".to_owned(),
                data_type: DataType::Int64,
                required: true,
                ref_type_id: NO_ID,
                enum_values: Vec::new(),
            }],
        },
    ]
}

fn demo_types() -> Vec<TypeSpec> {
    vec![TypeSpec {
        type_id: 0,
        name: "DbClient".to_owned(),
        kind: TypeKind::Struct,
        members: vec![
            MemberSpec {
                name: "connect".to_owned(),
                type_id: 0,
                kind: MemberKind::Method,
                param_type_ids: Vec::new(),
            },
            MemberSpec {
                name: "execute".to_owned(),
                type_id: 0,
                kind: MemberKind::Method,
                param_type_ids: Vec::new(),
            },
            MemberSpec {
                name: "close".to_owned(),
                type_id: 0,
                kind: MemberKind::Method,
                param_type_ids: Vec::new(),
            },
        ],
    }]
}

const DEMO_SQL_DDL: &str = "\
CREATE TABLE orders (
    id      INT64   NOT NULL,
    user_id INT64   NOT NULL,
    amount  FLOAT64 NOT NULL,
    status  TEXT    NOT NULL,
    settled BOOL    NOT NULL
);

CREATE TABLE users (
    id    INT64 NOT NULL,
    email TEXT  NOT NULL
);
";

const DEMO_TOOL_IDL: &str = "\
// Dependent MCP/SDK tool catalog (capability handle gating)
tool open_session(id: Int64) -> SessionHandle(1)

tool fetch_orders(note?: Text)
    requires SessionHandle(1)

tool run_query(id: Int64)
";

const DEMO_SYMBOL_SRC: &str = "\
struct DbClient {
    fn connect(&self);
    fn execute(&self);
    fn close(&self);
}

let client: DbClient;
";

/// Interactive step debugger wrapping `TrammelVm` for browser WASM execution.
#[wasm_bindgen]
pub struct TrammelDebugger {
    vocab: Arc<VocabTrie>,
    vm: TrammelVm,
    scenario: String,
    generated: String,
    mask_buf: Vec<i32>,
    trace: Vec<TraceEntry>,
    branches: Vec<(u32, String, Vec<TraceEntry>, TrammelVm)>,
    next_branch_id: u32,
    active_branch: u32,
}

#[wasm_bindgen]
impl TrammelDebugger {
    /// Initializes the debugger in the requested scenario (`patch`, `sql`, `tool`, `symbol`).
    #[wasm_bindgen(constructor)]
    pub fn new(scenario: &str) -> Self {
        let vocab = Arc::new(build_demo_vocab());
        let vm = Self::make_vm(&vocab, scenario);
        let mask_buf = vec![0i32; vm.bitmask_i32_len()];
        let initial_branch = (0u32, String::new(), Vec::new(), vm.clone());
        Self {
            vocab,
            vm,
            scenario: scenario.to_owned(),
            generated: String::new(),
            mask_buf,
            trace: Vec::new(),
            branches: vec![initial_branch],
            next_branch_id: 1,
            active_branch: 0,
        }
    }

    fn save_active_branch(&mut self) {
        if let Some(entry) = self
            .branches
            .iter_mut()
            .find(|(id, _, _, _)| *id == self.active_branch)
        {
            entry.1 = self.generated.clone();
            entry.2 = self.trace.clone();
            entry.3 = self.vm.clone();
        }
    }

    fn measure_fill_bitmask(&mut self) -> Result<trammel_vm::MaskStats, ()> {
        let t0 = trammel_perf_now_ms();
        let mut stats = self
            .vm
            .fill_next_token_bitmask(&mut self.mask_buf)
            .map_err(|_| ())?;
        if stats.latency_ns == 0 {
            let elapsed_ns = ((trammel_perf_now_ms() - t0).max(0.0) * 1_000_000.0) as u64;
            stats.latency_ns = elapsed_ns;
        }
        Ok(stats)
    }

    fn make_vm(vocab: &Arc<VocabTrie>, scenario: &str) -> TrammelVm {
        match scenario {
            "sql" => TrammelVm::sql(Arc::clone(vocab), demo_tables()),
            "tool" => TrammelVm::tools(Arc::clone(vocab), demo_tools(), 4),
            "symbol" => {
                let mut vm = TrammelVm::symbols(Arc::clone(vocab), demo_types());
                if let TrammelMode::Symbol(s) = vm.mode_mut() {
                    s.bind_symbol("client", 0);
                }
                vm
            }
            _ => {
                let files = vec![("src/orders.rs".to_owned(), DEMO_PATCH_FILE.to_owned())];
                TrammelVm::patch(
                    Arc::clone(vocab),
                    &files,
                    0,
                    PatchBoundaryMode::WholeLineSearch,
                )
            }
        }
    }

    /// Switches active debugger scenario and resets history.
    pub fn set_scenario(&mut self, scenario: &str) {
        self.scenario = scenario.to_owned();
        self.vm = Self::make_vm(&self.vocab, scenario);
        self.generated.clear();
        self.trace.clear();
        self.active_branch = 0;
        self.next_branch_id = 1;
        self.branches = vec![(0u32, String::new(), Vec::new(), self.vm.clone())];
    }

    /// Accepts a single allowed token ID and appends a `step_trace` entry.
    pub fn accept_token(&mut self, token_id: u32) -> bool {
        let stats = match self.measure_fill_bitmask() {
            Ok(s) => s,
            Err(_) => return false,
        };
        let logits = self.synthetic_logits();
        let (_z, pruned) = compute_pruned_prob_mass(&logits, &self.mask_buf);
        let jump_len = self
            .vm
            .find_jump_forward_bytes()
            .map_or(0, |b| b.len() as u32);
        let tok_text = String::from_utf8_lossy(self.vocab.token_bytes(token_id)).into_owned();
        if self.vm.accept_token(token_id).is_err() {
            return false;
        }
        self.generated.push_str(&tok_text);
        self.trace.push(TraceEntry {
            step_idx: self.trace.len() as u32,
            token_id,
            token_text: tok_text,
            allowed_vocab_count: stats.allowed_vocab_count,
            pruned_prob_mass: pruned,
            jump_forward_bytes: jump_len,
            mask_latency_ns: stats.latency_ns,
        });
        self.save_active_branch();
        true
    }

    /// Accepts the deterministic jump-forward continuation if currently available.
    pub fn apply_jump_forward(&mut self) -> bool {
        let Some(jf) = self.vm.find_jump_forward_string() else {
            return false;
        };
        let stats = match self.measure_fill_bitmask() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if self.vm.accept_string(&jf).is_err() {
            return false;
        }
        self.generated.push_str(&jf);
        self.trace.push(TraceEntry {
            step_idx: self.trace.len() as u32,
            token_id: u32::MAX,
            token_text: jf.clone(),
            allowed_vocab_count: stats.allowed_vocab_count,
            pruned_prob_mass: 0.0,
            jump_forward_bytes: jf.len() as u32,
            mask_latency_ns: stats.latency_ns,
        });
        self.save_active_branch();
        true
    }

    /// Accepts a raw string chunk if legal.
    pub fn accept_string(&mut self, text: &str) -> bool {
        let stats = match self.measure_fill_bitmask() {
            Ok(s) => s,
            Err(_) => return false,
        };
        let logits = self.synthetic_logits();
        let (_z, pruned) = compute_pruned_prob_mass(&logits, &self.mask_buf);
        if self.vm.accept_string(text).is_err() {
            return false;
        }
        self.generated.push_str(text);
        self.trace.push(TraceEntry {
            step_idx: self.trace.len() as u32,
            token_id: u32::MAX,
            token_text: text.to_owned(),
            allowed_vocab_count: stats.allowed_vocab_count,
            pruned_prob_mass: pruned,
            jump_forward_bytes: 0,
            mask_latency_ns: stats.latency_ns,
        });
        self.save_active_branch();
        true
    }

    /// Rolls back `steps` committed entries via the VM undo trail.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let undone = self.vm.rollback(steps);
        for _ in 0..undone {
            if let Some(last) = self.trace.pop() {
                let trim = self.generated.len().saturating_sub(last.token_text.len());
                self.generated.truncate(trim);
            }
        }
        self.save_active_branch();
        undone
    }

    /// Forks the current state into a saved speculative branch and returns its ID.
    pub fn fork_branch(&mut self) -> u32 {
        self.save_active_branch();
        let id = self.next_branch_id;
        self.next_branch_id += 1;
        self.branches.push((
            id,
            self.generated.clone(),
            self.trace.clone(),
            self.vm.clone(),
        ));
        id
    }

    /// Switches cleanly between branch `#0` and any forked branch, saving the active branch first.
    pub fn switch_branch(&mut self, branch_id: u32) -> bool {
        if branch_id == self.active_branch {
            return true;
        }
        self.save_active_branch();
        if let Some((_, generated, tr, vm)) =
            self.branches.iter().find(|(id, _, _, _)| *id == branch_id)
        {
            self.generated = generated.clone();
            self.trace = tr.clone();
            self.vm = vm.clone();
            self.active_branch = branch_id;
            return true;
        }
        false
    }

    /// Resets the current scenario back to step 0 (clearing forked branches).
    pub fn reset(&mut self) {
        self.vm = Self::make_vm(&self.vocab, &self.scenario);
        self.generated.clear();
        self.trace.clear();
        self.active_branch = 0;
        self.next_branch_id = 1;
        self.branches = vec![(0u32, String::new(), Vec::new(), self.vm.clone())];
    }

    /// Returns a JSON-serialized snapshot of the current VM state, bitmask, and distortion trace.
    pub fn snapshot_json(&mut self) -> String {
        let stats = self
            .measure_fill_bitmask()
            .unwrap_or(trammel_vm::MaskStats {
                allowed_vocab_count: 0,
                words_written: 0,
                latency_ns: 0,
            });
        let measured_ns = stats.latency_ns;
        let logits = self.synthetic_logits();
        let (z, pruned) = compute_pruned_prob_mass(&logits, &self.mask_buf);
        let kl_nats = if z > 1e-12 { -z.ln() } else { 27.63 };
        let max_l = logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
        let denom: f64 = logits.iter().map(|&x| (f64::from(x) - max_l).exp()).sum();

        let mut allowed_tokens = Vec::new();
        for (tid, &logit) in logits.iter().enumerate().take(self.vocab.vocab_size()) {
            if packed_i32_get(&self.mask_buf, tid as u32) {
                let text = String::from_utf8_lossy(self.vocab.token_bytes(tid as u32)).into_owned();
                let prob_before = ((f64::from(logit) - max_l).exp() / denom).clamp(0.0, 1.0);
                let prob_after = if z > 0.0 {
                    (prob_before / z).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                allowed_tokens.push(TokenOption {
                    token_id: tid as u32,
                    text,
                    prob_before,
                    prob_after,
                });
            }
        }
        allowed_tokens.sort_by(|a, b| {
            b.prob_after
                .partial_cmp(&a.prob_after)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.text.len().cmp(&a.text.len()))
                .then_with(|| a.text.cmp(&b.text))
        });
        allowed_tokens.truncate(48);

        let phase = match self.vm.mode() {
            TrammelMode::Patch(p) => p.phase_label().to_owned(),
            TrammelMode::Sql(s) => s.phase_label().to_owned(),
            TrammelMode::Tool(_) => "TOOL_JSON".to_owned(),
            TrammelMode::Symbol(_) => "SYMBOL_SCOPE".to_owned(),
            TrammelMode::Ir(_) => "TRAMMEL_IR".to_owned(),
        };
        let target_text = match self.scenario.as_str() {
            "sql" => DEMO_SQL_DDL.to_owned(),
            "tool" => DEMO_TOOL_IDL.to_owned(),
            "symbol" => DEMO_SYMBOL_SRC.to_owned(),
            _ => DEMO_PATCH_FILE.to_owned(),
        };
        let branch_ids: Vec<u32> = self.branches.iter().map(|(id, _, _, _)| *id).collect();

        let snap = StepSnapshot {
            scenario: self.scenario.clone(),
            phase,
            generated: self.generated.clone(),
            allowed_count: stats.allowed_vocab_count,
            vocab_size: self.vocab.vocab_size(),
            endpos_count: self.vm.endpos_count(),
            unique_endpos_offset: self.vm.unique_endpos_offset(),
            jump_forward: self.vm.find_jump_forward_string(),
            terminated: self.vm.is_terminated(),
            pruned_prob_mass: pruned,
            kl_nats,
            latency_us: measured_ns as f64 / 1000.0,
            step_count: self.trace.len(),
            active_branch: self.active_branch,
            branches: branch_ids,
            allowed_tokens,
            trace: self.trace.clone(),
            target_text,
        };
        serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_owned())
    }

    fn synthetic_logits(&self) -> Vec<f32> {
        let mut logits = Vec::with_capacity(self.vocab.vocab_size());
        for tid in 0..self.vocab.vocab_size() {
            let b = self.vocab.token_bytes(tid as u32);
            let score = if b.len() > 2 {
                1.4
            } else if b.iter().all(|ch| ch.is_ascii_alphanumeric() || *ch == b'_') {
                0.7
            } else {
                0.0
            };
            logits.push(score + ((tid % 7) as f32) * 0.12);
        }
        logits
    }
}
