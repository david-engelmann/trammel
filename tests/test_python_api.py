"""Comprehensive Python test suite covering native PyO3 bindings, vLLM V1, SGLang, XGrammar,
Triton CPU fallback, Arrow `trammel.step_trace.v1`, and OCaml golden IR cross-language load."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from trammel import (
    STEP_TRACE_SCHEMA_NAME,
    BatchUpdate,
    CompiledGrammar,
    GrammarCompiler,
    GrammarMatcher,
    MoveDirectionality,
    StepTraceEntry,
    TokenizerInfo,
    TrammelGrammarBackend,
    TrammelLogitsProcessor,
    allocate_token_bitmask,
    apply_token_bitmask_inplace,
    compute_distortion_summary,
    compute_pruned_prob_mass,
    native,
    records_to_arrow_table,
    reset_token_bitmask,
)
from trammel.benchmarks.run_local import run_jump_forward_study

PATCH_FILE = (
    "fn alpha() -> i32 {\n"
    "    let x = 1;\n"
    "    x\n"
    "}\n\n"
    "fn beta_unique(n: i32) -> i32 {\n"
    "    let x = 1;\n"
    "    n + x\n"
    "}\n"
)


def _byte_vocab() -> list[bytes]:
    return [b""] + [bytes([b]) for b in range(256)]


def test_bitmask_numpy_and_non_multiple_of_32() -> None:
    vocab_size = 75  # Deliberately not a multiple of 32.
    bm = allocate_token_bitmask(2, vocab_size, use_torch=False)
    assert bm.shape == (2, 3)
    assert bm.dtype == np.int32
    reset_token_bitmask(bm)
    assert int(bm[0, 0]) == -1

    # Allow only tokens 0, 5, 33, 74 in row 0.
    bm[0, :] = 0
    for tid in (0, 5, 33, 74):
        bm[0, tid >> 5] |= np.int32(1 << (tid & 31))

    logits = np.arange(2 * vocab_size, dtype=np.float32).reshape(2, vocab_size)
    apply_token_bitmask_inplace(logits, bm, vocab_size=vocab_size, indices=[0])
    for tid in range(vocab_size):
        if tid in (0, 5, 33, 74):
            assert np.isfinite(logits[0, tid])
        else:
            assert logits[0, tid] == -np.inf
    # Row 1 was excluded via `indices=[0]` and must remain untouched.
    assert np.all(np.isfinite(logits[1]))


def test_pruned_prob_mass_and_arrow_schema() -> None:
    logits = np.zeros(64, dtype=np.float32)
    mask = np.zeros(2, dtype=np.int32)
    mask[0] = np.int32(0b1111)  # 4 valid tokens out of 64.
    z_valid, pruned = compute_pruned_prob_mass(logits, mask)
    assert abs(z_valid - (4.0 / 64.0)) < 1e-6
    assert abs(pruned - (60.0 / 64.0)) < 1e-6

    entry = StepTraceEntry(
        step_idx=0,
        token_id=1,
        token_bytes=b"F",
        allowed_vocab_count=4,
        pruned_prob_mass=float(pruned),
        jump_forward_bytes=12,
        mask_latency_ns=8500,
    )
    summary = compute_distortion_summary([entry])
    assert summary["steps"] == 1.0
    assert summary["total_jump_forward_bytes"] == 12.0

    pa = pytest.importorskip("pyarrow")
    assert STEP_TRACE_SCHEMA_NAME == "trammel.step_trace.v1"
    table = records_to_arrow_table([entry])
    assert table.schema.names == [
        "step_idx",
        "token_id",
        "token_bytes",
        "allowed_vocab_count",
        "pruned_prob_mass",
        "jump_forward_bytes",
        "mask_latency_ns",
    ]
    assert table.schema.field("step_idx").type == pa.uint32()
    assert table.schema.field("token_id").type == pa.uint32()
    assert table.schema.field("token_bytes").type == pa.binary()
    assert table.schema.field("allowed_vocab_count").type == pa.uint32()
    assert table.schema.field("pruned_prob_mass").type == pa.float32()
    assert table.schema.field("jump_forward_bytes").type == pa.uint32()
    assert table.schema.field("mask_latency_ns").type == pa.uint64()


def test_native_patch_sql_tools_and_ocaml_golden() -> None:
    if native is None:
        pytest.skip("trammel._native extension not built yet")

    tok = TokenizerInfo(_byte_vocab())
    comp = GrammarCompiler(tok)

    # PatchEnv unique-endpos jump-forward + rollback + fork.
    gp = comp.compile_patch([("src/a.rs", PATCH_FILE)], file_idx=0, mode="whole_line")
    m = GrammarMatcher(gp)
    assert m.find_jump_forward_string() == "<<<<<<< SEARCH\n"
    assert m.accept_string("<<<<<<< SEARCH\nfn beta_")
    assert m.endpos_count == 1
    jf = m.find_jump_forward_string()
    assert jf == "unique(n: i32) -> i32 {\n"
    branch = m.fork()
    assert m.accept_string(jf)
    assert branch.endpos_count == 1
    m.rollback(1)
    assert m.endpos_count == 1

    # SqlEnv + Arrow PyCapsule export.
    gs = comp.compile_sql_schema(
        [
            (
                "orders",
                [
                    ("id", "int64", False),
                    ("amount", "float64", False),
                    ("status", "text", False),
                ],
            )
        ]
    )
    ms = GrammarMatcher(gs)
    logits = np.zeros(tok.vocab_size, dtype=np.float32)
    pruned = ms.accept_token_with_logits(ord("F") + 1, logits)
    assert 0.99 < pruned <= 1.0
    assert ms.accept_string("ROM orders AS o WHERE o.amount > 10 SELECT o.id;")
    assert ms.is_terminated()
    ipc = ms.export_step_trace_ipc()
    assert len(ipc) > 0

    pa = pytest.importorskip("pyarrow")
    batch = pa.record_batch(ms.export_step_trace_arrow())
    assert batch.num_rows == 1
    assert batch.schema.names == [
        "step_idx",
        "token_id",
        "token_bytes",
        "allowed_vocab_count",
        "pruned_prob_mass",
        "jump_forward_bytes",
        "mask_latency_ns",
    ]

    # OCaml golden TrammelIR v1 binary verified through Python -> PyO3 -> Rust VM.
    golden_path = Path(__file__).resolve().parent.parent / "fixtures" / "golden.trml.bin"
    gir = comp.compile_ir(golden_path.read_bytes())
    assert isinstance(gir, CompiledGrammar)
    mi = GrammarMatcher(gir)
    assert mi.accept_string("FROM ")
    assert mi.is_terminated()


def test_vllm_v1_batch_update_strict_order_and_sglang_parity() -> None:
    if native is None:
        pytest.skip("trammel._native extension not built yet")

    tok = TokenizerInfo(_byte_vocab())
    comp = GrammarCompiler(tok)
    gs = comp.compile_sql_schema([("orders", [("id", "int64", False)])])
    m0 = GrammarMatcher(gs)
    m1 = GrammarMatcher(gs)

    proc = TrammelLogitsProcessor({"vocab_size": tok.vocab_size}, device="cpu", is_pin_memory=False)
    assert proc.is_argmax_invariant() is False

    p0 = SimpleNamespace(extra_args={"trammel_matcher": m0})
    p1 = SimpleNamespace(extra_args={"trammel_matcher": m1})
    TrammelLogitsProcessor.validate_params(p0)

    out0: list[int] = []
    out1: list[int] = []
    proc.update_state(
        BatchUpdate(
            batch_size=2,
            removed=[0],
            added=[(0, p0, [], out0), (1, p1, [], out1)],
            moved=[(0, 1, MoveDirectionality.SWAP)],
        )
    )
    assert proc.update_order_log == ["removed", "added", "moved"]
    assert proc.matchers[0] is m1
    assert proc.matchers[1] is m0

    # Apply masking on numpy logits: only token 'F' (id = ord('F') + 1) allowed initially.
    logits = np.zeros((2, tok.vocab_size), dtype=np.float32)
    proc.apply(logits)
    expected_tid = ord("F") + 1
    assert np.isfinite(logits[0, expected_tid])
    assert logits[0, ord("S") + 1] == -np.inf

    # Reject invalid matcher param in validate_params.
    with pytest.raises(ValueError):
        TrammelLogitsProcessor.validate_params(SimpleNamespace(extra_args={"trammel_matcher": object()}))

    # SGLang backend parity check.
    backend = TrammelGrammarBackend(comp)
    obj = backend.dispatch_compiled(gs)
    vmask = obj.allocate_vocab_mask(tok.vocab_size, 1, device="numpy")
    obj.fill_vocab_mask(vmask, 0)
    sg_logits = np.zeros((1, tok.vocab_size), dtype=np.float32)
    obj.apply_vocab_mask(sg_logits, vmask)
    assert np.isfinite(sg_logits[0, expected_tid])
    assert sg_logits[0, 0] == -np.inf
    obj.accept_token(expected_tid)
    dup = obj.copy()
    obj.rollback(1)
    assert not dup.is_terminated()

    # Local offline jump-forward study runs cleanly.
    study = run_jump_forward_study()
    assert study["bytes_jumped"] > 40
    assert study["steps_with_jump_forward"] < study["steps_without_jump_forward_byte_oracle"]
