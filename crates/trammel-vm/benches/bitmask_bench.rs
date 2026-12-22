//! Criterion benchmarks for sub-40us single-core `fill_next_token_bitmask` on 152k+ BPE vocab.

use std::sync::Arc;

use criterion::{Criterion, criterion_group, criterion_main};
use trammel_bpe::VocabTrie;
use trammel_bpe::synthetic::{DEFAULT_LARGE_VOCAB_SIZE, generate_synthetic_vocab};
use trammel_env::{ColumnSchema, PatchBoundaryMode, TableSchema, ToolParamSpec, ToolSpec};
use trammel_ir::{DataType, NO_ID};
use trammel_vm::TrammelVm;

fn sample_patch_files() -> Vec<(String, String)> {
    let body = "\
pub struct OrderEngine {
    seq: u64,
    active: bool,
}

impl OrderEngine {
    pub fn process_batch(&mut self, items: &[u64]) -> u64 {
        let mut total = 0u64;
        for &id in items {
            self.seq += 1;
            total += id.wrapping_mul(31);
        }
        total
    }

    pub fn unique_reconcile_checkpoint(&mut self, expected: u64) -> bool {
        let matched = self.seq == expected;
        self.active = matched;
        matched
    }
}
";
    vec![("src/engine.rs".to_owned(), body.to_owned())]
}

fn sample_tables() -> Vec<TableSchema> {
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

fn sample_tools(count: usize) -> Vec<ToolSpec> {
    (0..count)
        .map(|i| ToolSpec {
            tool_id: i as u32,
            name: format!("mcp_service_{:02}_op_{:03}", i / 32, i),
            return_type_id: NO_ID,
            required_handle_type_id: NO_ID,
            params: vec![
                ToolParamSpec {
                    name: "id".to_owned(),
                    data_type: DataType::Int64,
                    required: true,
                    ref_type_id: NO_ID,
                    enum_values: Vec::new(),
                },
                ToolParamSpec {
                    name: "filter".to_owned(),
                    data_type: DataType::Text,
                    required: false,
                    ref_type_id: NO_ID,
                    enum_values: Vec::new(),
                },
            ],
        })
        .collect()
}

fn bench_bitmask_152k(c: &mut Criterion) {
    let vocab_tokens = generate_synthetic_vocab(DEFAULT_LARGE_VOCAB_SIZE);
    let trie = Arc::new(VocabTrie::from_tokens(&vocab_tokens));
    let mask_words = DEFAULT_LARGE_VOCAB_SIZE.div_ceil(32);
    let mut mask = vec![0i32; mask_words];

    let mut patch_vm = TrammelVm::patch(
        Arc::clone(&trie),
        &sample_patch_files(),
        0,
        PatchBoundaryMode::WholeLineSearch,
    );
    patch_vm
        .accept_string("<<<<<<< SEARCH\n    pub fn unique_")
        .expect("prefix");

    let mut sql_vm = TrammelVm::sql(Arc::clone(&trie), sample_tables());
    sql_vm
        .accept_string("FROM orders AS o WHERE ")
        .expect("sql prefix");

    let mut tool_vm = TrammelVm::tools(Arc::clone(&trie), sample_tools(1024), 4);
    tool_vm.accept_string("{\"tool\": \"").expect("tool prefix");

    let mut group = c.benchmark_group("fill_next_token_bitmask_152k");
    group.bench_function("patch_unique_endpos", |b| {
        b.iter(|| {
            let stats = patch_vm.fill_next_token_bitmask(&mut mask).expect("mask");
            std::hint::black_box(stats.allowed_vocab_count)
        });
    });
    group.bench_function("sql_where_alias_column", |b| {
        b.iter(|| {
            let stats = sql_vm.fill_next_token_bitmask(&mut mask).expect("mask");
            std::hint::black_box(stats.allowed_vocab_count)
        });
    });
    group.bench_function("tool_catalog_1024_name", |b| {
        b.iter(|| {
            let stats = tool_vm.fill_next_token_bitmask(&mut mask).expect("mask");
            std::hint::black_box(stats.allowed_vocab_count)
        });
    });
    group.finish();
}

criterion_group!(benches, bench_bitmask_152k);
criterion_main!(benches);
