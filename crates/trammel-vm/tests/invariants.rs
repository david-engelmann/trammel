//! Named invariant test suite mapping directly to `CONTRACT.md` (`INV-01`..`INV-05`).

use std::sync::Arc;
use std::time::Instant;

use trammel_bpe::bitset::packed_i32_get;
use trammel_bpe::synthetic::{DEFAULT_LARGE_VOCAB_SIZE, generate_synthetic_vocab};
use trammel_bpe::{VocabBitset, VocabTrie};
use trammel_env::{
    ColumnSchema, MemberSpec, PatchBoundaryMode, RelationalSchemaEnv, SuffixAutomaton,
    SuffixAutomatonFileEnv, SymbolScopeEnv, TableSchema, ToolParamSpec, ToolSpec, TypeSpec,
    TypedToolCatalogEnv,
};
use trammel_ir::{DataType, MemberKind, NO_ID, TypeKind};
use trammel_vm::{PatchVm, SqlVm, SymbolVm, ToolVm, TrammelVm, compute_pruned_prob_mass};

fn demo_file() -> String {
    "\
fn alpha() -> i32 {
    let x = 1;
    x + 1
}

fn beta_unique_anchor(val: i32) -> i32 {
    let x = 1;
    let adjusted = val.saturating_add(x);
    adjusted * 2
}
"
    .to_owned()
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

fn demo_tools(n: usize) -> Vec<ToolSpec> {
    let mut tools = Vec::with_capacity(n);
    for i in 0..n {
        tools.push(ToolSpec {
            tool_id: i as u32,
            name: format!("tool_{i:04}"),
            return_type_id: if i == 0 { 1 } else { NO_ID },
            required_handle_type_id: if i == 1 { 1 } else { NO_ID },
            params: vec![
                ToolParamSpec {
                    name: "id".to_owned(),
                    data_type: DataType::Int64,
                    required: true,
                    ref_type_id: NO_ID,
                    enum_values: Vec::new(),
                },
                ToolParamSpec {
                    name: "note".to_owned(),
                    data_type: DataType::Text,
                    required: false,
                    ref_type_id: NO_ID,
                    enum_values: Vec::new(),
                },
            ],
        });
    }
    tools
}

/// INV-01: Sub-40us single-core p99 step budget check (enforced strictly in release mode;
/// debug mode verifies functional correctness and packed buffer bounds).
#[test]
fn inv01_fill_bitmask_152k_latency_budget() {
    let tokens = generate_synthetic_vocab(DEFAULT_LARGE_VOCAB_SIZE);
    let trie = Arc::new(VocabTrie::from_tokens(&tokens));
    let files = vec![("src/demo.rs".to_owned(), demo_file())];
    let mut vm = TrammelVm::patch(
        Arc::clone(&trie),
        &files,
        0,
        PatchBoundaryMode::WholeLineSearch,
    );
    vm.accept_string("<<<<<<< SEARCH\nfn beta_")
        .expect("valid prefix");

    let mut mask = vec![0i32; vm.bitmask_i32_len()];
    // Warm up caches and branch predictors.
    for _ in 0..16 {
        vm.fill_next_token_bitmask(&mut mask).expect("warmup");
    }

    let mut samples_ns = Vec::with_capacity(200);
    for _ in 0..200 {
        let t0 = Instant::now();
        let stats = vm.fill_next_token_bitmask(&mut mask).expect("mask");
        samples_ns.push(t0.elapsed().as_nanos() as u64);
        assert!(stats.allowed_vocab_count > 0);
        assert_eq!(stats.words_written, DEFAULT_LARGE_VOCAB_SIZE.div_ceil(32));
    }
    samples_ns.sort_unstable();
    let p50_ns = samples_ns[samples_ns.len() / 2];
    let p99_ns = samples_ns[(samples_ns.len() * 99) / 100];
    let min_ns = samples_ns[0];
    eprintln!(
        "INV-01 measured 152,064-token PatchVm (unique endpos): min={min_ns}ns p50={p50_ns}ns p99={p99_ns}ns"
    );
    if !cfg!(debug_assertions) {
        assert!(
            p99_ns < 40_000,
            "INV-01 violated: p99 latency {p99_ns} ns exceeded 40,000 ns budget"
        );
    }
}

/// INV-02: Exhaustive differential fuzzing comparing the fast compressed radix-trie walker
/// against a brute-force full-vocabulary oracle across 5,000+ random token splits.
#[test]
fn inv02_bpe_multi_terminal_prefix_soundness_5000_splits() {
    let mut tokens: Vec<Vec<u8>> = generate_synthetic_vocab(2048);
    // Inject tricky multi-byte tokens straddling patch delimiters, SQL clauses, and JSON boundaries.
    for extra in [
        b"<<<<<<< SEARCH\nfn beta_".as_slice(),
        b"unique_anchor(val: i32) -> i32 {\n",
        b"=======\n",
        b">>>>>>> REPLACE\n",
        b"FROM orders AS o ",
        b"WHERE o.amount > 100",
        b"o.settled = true",
        b"{\"tool\": \"tool_0000\"",
        b"\", \"arguments\": {",
        b"\"id\": 42}",
        b"let x = 1;\n",
        b"    x + 1\n",
        b">>>",
        b"===",
    ] {
        tokens.push(extra.to_vec());
    }
    let trie = VocabTrie::from_tokens(&tokens);
    let mut fast = VocabBitset::new(trie.vocab_size());
    let mut oracle = VocabBitset::new(trie.vocab_size());

    // PatchEnv soundness across 2,500 random valid prefixes and splits.
    let files = vec![("src/demo.rs".to_owned(), demo_file())];
    let sample_patch = "<<<<<<< SEARCH\nfn beta_unique_anchor(val: i32) -> i32 {\n    let x = 1;\n=======\nfn beta_unique_anchor(val: i32) -> i32 {\n    let x = 2;\n>>>>>>> REPLACE\n";
    let mut rng: u64 = 0x1234_5678_9abc_def0;
    let next_u64 = |s: &mut u64| -> u64 {
        *s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *s
    };

    for iter in 0..2500usize {
        let mut pvm = PatchVm::new(&files, 0, PatchBoundaryMode::WholeLineSearch);
        let split = (next_u64(&mut rng) as usize) % (sample_patch.len() + 1);
        let chunk_max = 1 + ((next_u64(&mut rng) as usize) % 7);
        let mut pos = 0usize;
        while pos < split {
            let end = (pos + chunk_max).min(split);
            if !pvm.accept_bytes(&sample_patch.as_bytes()[pos..end]) {
                break;
            }
            pos = end;
        }
        pvm.fill_bitset(&trie, &mut fast);
        pvm.fill_bitset_oracle(&trie, &mut oracle);
        assert_eq!(
            fast.words(),
            oracle.words(),
            "INV-02 PatchVm mismatch at iter={iter}, pos={pos}, phase={}",
            pvm.phase_label()
        );
    }

    // SqlVm soundness across 2,500 random splits (including AS alias binding & JOIN).
    let sample_sql = "FROM orders AS o JOIN users AS u WHERE o.amount > 42 SELECT u.email;";
    let mut full_sql_vm = SqlVm::new(demo_tables());
    assert!(full_sql_vm.accept_bytes(sample_sql.as_bytes()));
    assert!(full_sql_vm.is_terminated());
    for iter in 0..2500usize {
        let mut svm = SqlVm::new(demo_tables());
        let split = (next_u64(&mut rng) as usize) % (sample_sql.len() + 1);
        let mut pos = 0usize;
        while pos < split {
            let step = 1 + ((next_u64(&mut rng) as usize) % 5);
            let end = (pos + step).min(split);
            if !svm.accept_bytes(&sample_sql.as_bytes()[pos..end]) {
                break;
            }
            pos = end;
        }
        svm.fill_bitset(&trie, &mut fast);
        svm.fill_bitset_oracle(&trie, &mut oracle);
        assert_eq!(
            fast.words(),
            oracle.words(),
            "INV-02 SqlVm mismatch at iter={iter}, pos={pos}, phase={}",
            svm.phase_label()
        );
    }

    // ToolVm soundness across 500 random splits (including handle gating, param trie, and closing braces).
    let sample_tool = r#"{"tool": "tool_0000", "arguments": {"id": 42}}"#;
    let mut full_tool_vm = ToolVm::new(demo_tools(16), 4);
    assert!(full_tool_vm.accept_bytes(sample_tool.as_bytes()));
    assert!(full_tool_vm.is_terminated());
    assert!(
        full_tool_vm.env().is_tool_eligible(1),
        "completed tool_0000 must bind handle 1 and unlock tool_0001"
    );
    assert_eq!(full_tool_vm.rollback(1), 1);
    assert!(
        !full_tool_vm.env().is_tool_eligible(1),
        "ToolVm::rollback must revoke handle 1 bound by finished tool call"
    );
    assert!(!full_tool_vm.is_terminated());

    // Enum-value enforcement on ToolVm.
    let enum_tools = vec![ToolSpec {
        tool_id: 0,
        name: "deploy".to_owned(),
        return_type_id: NO_ID,
        required_handle_type_id: NO_ID,
        params: vec![ToolParamSpec {
            name: "env".to_owned(),
            data_type: DataType::Text,
            required: true,
            ref_type_id: NO_ID,
            enum_values: vec!["dev".to_owned(), "prod".to_owned()],
        }],
    }];
    let mut evm = ToolVm::new(enum_tools, 2);
    assert!(evm.accept_bytes(br#"{"tool": "deploy", "arguments": {"env": "prod"}}"#));
    assert!(evm.is_terminated());
    let mut evm_bad = ToolVm::new(
        vec![ToolSpec {
            tool_id: 0,
            name: "deploy".to_owned(),
            return_type_id: NO_ID,
            required_handle_type_id: NO_ID,
            params: vec![ToolParamSpec {
                name: "env".to_owned(),
                data_type: DataType::Text,
                required: true,
                ref_type_id: NO_ID,
                enum_values: vec!["dev".to_owned(), "prod".to_owned()],
            }],
        }],
        2,
    );
    assert!(!evm_bad.accept_bytes(br#"{"tool": "deploy", "arguments": {"env": "staging"}}"#));

    for iter in 0..500usize {
        let mut tvm = ToolVm::new(demo_tools(16), 4);
        let split = (next_u64(&mut rng) as usize) % (sample_tool.len() + 1);
        let mut pos = 0usize;
        while pos < split {
            let step = 1 + ((next_u64(&mut rng) as usize) % 4);
            let end = (pos + step).min(split);
            if !tvm.accept_bytes(&sample_tool.as_bytes()[pos..end]) {
                break;
            }
            pos = end;
        }
        tvm.fill_bitset(&trie, &mut fast);
        tvm.fill_bitset_oracle(&trie, &mut oracle);
        assert_eq!(
            fast.words(),
            oracle.words(),
            "INV-02 ToolVm mismatch at iter={iter}, pos={pos}"
        );
    }

    // SymbolVm soundness across 500 random splits (receiver.member(); via SymTrie).
    let sym_types = vec![TypeSpec {
        type_id: 0,
        name: "Client".to_owned(),
        kind: TypeKind::Struct,
        members: vec![
            MemberSpec {
                name: "send".to_owned(),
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
    }];
    let sample_sym = "client.send();";
    let mut full_sym_vm = SymbolVm::new(sym_types.clone());
    assert!(full_sym_vm.bind_symbol("client", 0));
    assert!(full_sym_vm.accept_bytes(sample_sym.as_bytes()));
    assert!(full_sym_vm.is_terminated());

    for iter in 0..500usize {
        let mut symvm = SymbolVm::new(sym_types.clone());
        assert!(symvm.bind_symbol("client", 0));
        let split = (next_u64(&mut rng) as usize) % (sample_sym.len() + 1);
        let mut pos = 0usize;
        while pos < split {
            let step = 1 + ((next_u64(&mut rng) as usize) % 4);
            let end = (pos + step).min(split);
            if !symvm.accept_bytes(&sample_sym.as_bytes()[pos..end]) {
                break;
            }
            pos = end;
        }
        symvm.fill_bitset(&trie, &mut fast);
        symvm.fill_bitset_oracle(&trie, &mut oracle);
        assert_eq!(
            fast.words(),
            oracle.words(),
            "INV-02 SymbolVm mismatch at iter={iter}, pos={pos}"
        );
    }
}

/// INV-03: Blumer et al. (1985) linear size bounds and unique-`endpos` jump-forward optimality.
#[test]
fn inv03_suffix_automaton_bounds_and_unique_endpos_jump_forward() {
    let text = demo_file();
    let sam = SuffixAutomaton::build(text.as_bytes(), false);
    let n = text.len();
    assert!(sam.state_count() < 2 * n, "Blumer state bound violated");
    assert!(
        sam.transition_count() <= 3 * n - 4,
        "Blumer transition bound violated"
    );

    let files = vec![("src/demo.rs".to_owned(), text.clone())];
    let mut pvm = PatchVm::new(&files, 0, PatchBoundaryMode::WholeLineSearch);
    assert_eq!(
        pvm.find_jump_forward_bytes().as_deref(),
        Some(b"<<<<<<< SEARCH\n".as_slice())
    );
    assert!(pvm.accept_bytes(b"<<<<<<< SEARCH\n"), "open");

    // "    let x = 1;" appears twice (in alpha and beta_unique_anchor), so endpos_count == 2.
    assert!(pvm.accept_bytes(b"    let x = 1;"), "ambiguous line");
    assert_eq!(pvm.endpos_count(), 2);
    assert_eq!(pvm.find_jump_forward_bytes(), None);

    // Reset and match the unique anchor line.
    pvm.reset();
    assert!(
        pvm.accept_bytes(b"<<<<<<< SEARCH\nfn beta_"),
        "unique prefix"
    );
    assert_eq!(pvm.endpos_count(), 1);
    assert!(pvm.unique_endpos_offset().is_some());
    let jf = pvm
        .find_jump_forward_bytes()
        .expect("must emit deterministic jump-forward");
    assert_eq!(jf, b"unique_anchor(val: i32) -> i32 {\n");

    // Apply jump-forward and finish a valid patch hunk end-to-end.
    assert!(pvm.accept_bytes(&jf));
    // At line boundary, caller may legally close the SEARCH hunk.
    assert!(
        pvm.accept_bytes(b"=======\nfn beta_unique_anchor(val: i32) -> i32 {\n>>>>>>> REPLACE\n")
    );
    assert!(pvm.is_terminated());

    // ExactAnchoredToEnd mode emits the full remaining file suffix once endpos_count == 1.
    let mut anchored = PatchVm::new(&files, 0, PatchBoundaryMode::ExactAnchoredToEnd);
    assert!(
        anchored.accept_bytes(b"<<<<<<< SEARCH\nfn beta_"),
        "anchored unique"
    );
    let jf_end = anchored
        .find_jump_forward_bytes()
        .expect("full suffix jump");
    let expected_suffix = &text[text.find("unique_anchor").expect("present")..];
    assert_eq!(jf_end, expected_suffix.as_bytes());
}

/// INV-04: Zero-allocation O(1) undo-trail rollback(k) and speculative fork across all envs.
#[test]
fn inv04_undo_trail_rollback_and_fork_across_envs() {
    // 1. SuffixAutomatonFileEnv fork + switch_branch + rollback.
    let files = vec![("src/demo.rs".to_owned(), demo_file())];
    let mut penv = SuffixAutomatonFileEnv::new(&files, PatchBoundaryMode::WholeLineSearch);
    penv.enter_search(0, PatchBoundaryMode::WholeLineSearch);
    penv.advance_search_byte(b'f', true);
    penv.advance_search_byte(b'n', true);
    penv.advance_search_byte(b' ', true);
    let b_root = penv.fork();
    assert!(penv.advance_search_byte(b'a', true));
    let b_alpha = penv.fork();
    assert!(penv.switch_branch(b_root));
    assert_eq!(penv.matched_len(), 3);
    assert!(penv.advance_search_byte(b'b', true));
    assert_eq!(penv.endpos_count(), 1);
    assert!(penv.switch_branch(b_alpha));
    assert_eq!(penv.matched_len(), 4);
    assert_eq!(penv.rollback(1), 1);
    assert_eq!(penv.matched_len(), 3);

    // 2. RelationalSchemaEnv dynamic alias + CTE + rollback.
    let mut senv = RelationalSchemaEnv::new(demo_tables());
    assert!(senv.bind_table("orders", Some("o")));
    assert!(senv.is_valid_column(Some("o"), "amount", Some(DataType::Float64)));
    assert!(!senv.is_valid_column(Some("o"), "amount", Some(DataType::Text)));
    assert!(!senv.is_valid_column(Some("o"), "nonexistent", None));
    senv.push_scope();
    senv.define_cte(
        "hot_orders",
        vec![ColumnSchema {
            name: "hot_id".to_owned(),
            data_type: DataType::Int64,
            nullable: false,
        }],
    );
    assert!(senv.bind_table("hot_orders", Some("h")));
    assert!(senv.is_valid_column(Some("h"), "hot_id", Some(DataType::Int64)));
    senv.rollback(2);
    assert!(senv.resolve_alias("h").is_none());
    assert!(senv.find_table_index("hot_orders").is_none());
    assert!(senv.is_valid_column(Some("o"), "id", Some(DataType::Int64)));

    // 3. TypedToolCatalogEnv with 1,024 tools + dependent handle gating + rollback.
    let mut tenv = TypedToolCatalogEnv::new(demo_tools(1024), 4);
    assert_eq!(tenv.tool_count(), 1024);
    assert!(tenv.is_tool_eligible(0));
    assert!(
        !tenv.is_tool_eligible(1),
        "tool_0001 requires handle type 1"
    );
    assert!(tenv.select_tool_by_name("tool_0000"));
    assert!(
        !tenv.can_close_tool_call(),
        "required param `id` not emitted yet"
    );
    assert!(tenv.emit_param("id").is_some());
    assert!(tenv.can_close_tool_call());
    assert!(tenv.finish_tool_call());
    assert!(
        tenv.is_tool_eligible(1),
        "return handle 1 must unlock tool_0001"
    );
    tenv.rollback(1);
    assert!(
        !tenv.is_tool_eligible(1),
        "rollback must revoke bound handle 1"
    );

    // 4. SymbolScopeEnv lexical shadowing + receiver member resolution + rollback.
    let types = vec![
        TypeSpec {
            type_id: 0,
            name: "Client".to_owned(),
            kind: TypeKind::Struct,
            members: vec![MemberSpec {
                name: "send".to_owned(),
                type_id: 0,
                kind: MemberKind::Method,
                param_type_ids: Vec::new(),
            }],
        },
        TypeSpec {
            type_id: 1,
            name: "Logger".to_owned(),
            kind: TypeKind::Struct,
            members: vec![MemberSpec {
                name: "info".to_owned(),
                type_id: 1,
                kind: MemberKind::Method,
                param_type_ids: Vec::new(),
            }],
        },
    ];
    let mut sym = SymbolScopeEnv::new(types);
    sym.bind_symbol("ctx", 0);
    assert_eq!(sym.legal_members("ctx", None), vec!["send"]);
    sym.push_scope();
    sym.bind_symbol("ctx", 1);
    assert_eq!(sym.legal_members("ctx", None), vec!["info"]);
    sym.rollback(2);
    assert_eq!(sym.legal_members("ctx", None), vec!["send"]);
}

/// INV-05 / Cross-repo schema: exact packed `i32` bitmask layout, pruned probability mass,
/// and `trammel.step_trace.v1` Arrow IPC schema compliance.
#[test]
fn inv05_packed_bitmask_and_step_trace_schema() {
    let tokens: Vec<Vec<u8>> = (0..100u8).map(|b| vec![b]).collect();
    let trie = Arc::new(VocabTrie::from_tokens(&tokens));
    let mut vm = TrammelVm::sql(Arc::clone(&trie), demo_tables());
    let mut mask = vec![0i32; vm.bitmask_i32_len()];
    let stats = vm.fill_next_token_bitmask(&mut mask).expect("mask");
    assert_eq!(stats.allowed_vocab_count, 1);
    assert!(packed_i32_get(&mask, b'F' as u32));
    assert!(!packed_i32_get(&mask, b'S' as u32));

    // Uniform logits over 100 tokens: exactly 99/100 probability mass is pruned.
    let logits = vec![0.0f32; 100];
    let (z_valid, pruned) = compute_pruned_prob_mass(&logits, &mask);
    assert!((z_valid - 0.01).abs() < 1e-9);
    assert!((pruned - 0.99).abs() < 1e-9);

    let rec = vm
        .accept_token_with_logits(b'F' as u32, &logits)
        .expect("accept F");
    assert_eq!(rec.step_idx, 0);
    assert_eq!(rec.allowed_vocab_count, 1);
    assert!((rec.pruned_prob_mass - 0.99).abs() < 1e-5);
}

#[cfg(feature = "arrow")]
#[test]
fn inv05_step_trace_v1_arrow_ipc_schema_exact() {
    use trammel_vm::StepTraceLog;

    let schema = StepTraceLog::arrow_schema();
    let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(
        names,
        vec![
            "step_idx",
            "token_id",
            "token_bytes",
            "allowed_vocab_count",
            "pruned_prob_mass",
            "jump_forward_bytes",
            "mask_latency_ns",
        ]
    );

    let tokens: Vec<Vec<u8>> = (0..128u8).map(|b| vec![b]).collect();
    let trie = Arc::new(VocabTrie::from_tokens(&tokens));
    let mut vm = TrammelVm::sql(Arc::clone(&trie), demo_tables());
    vm.accept_token_with_logits(b'F' as u32, &vec![0.0f32; 128])
        .expect("step");
    let ipc = vm.trace().to_arrow_ipc().expect("ipc bytes");
    assert!(!ipc.is_empty());
}
