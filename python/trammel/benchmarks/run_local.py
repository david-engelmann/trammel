"""Deterministic local offline benchmark for jump-forward savings and quotient distortion."""

from __future__ import annotations

import json
import time

import numpy as np
from trammel.step_trace import compute_pruned_prob_mass
from trammel.triton_kernel import allocate_token_bitmask
from trammel.xgrammar_compat import GrammarCompiler, GrammarMatcher, TokenizerInfo

PATCH_FIXTURE = (
    "fn normalize_price(px: i64) -> i64 {\n"
    "    let base = 100;\n"
    "    px + base\n"
    "}\n\n"
    "fn reconcile_order_unique_anchor(order_id: i64, qty: i64, limit_px: i64) -> i64 {\n"
    "    let base = 100;\n"
    "    let adjusted_notional = qty * limit_px + base;\n"
    "    order_id ^ adjusted_notional\n"
    "}\n"
)


def run_jump_forward_study() -> dict[str, object]:
    vocab = [b""] + [bytes([b]) for b in range(256)]
    vocab += [
        b"<<<<<<< SEARCH\n",
        b"=======\n",
        b">>>>>>> REPLACE\n",
        b"fn reconcile_",
        b"order_unique_anchor",
    ]
    tok = TokenizerInfo(vocab)
    comp = GrammarCompiler(tok)
    g = comp.compile_patch([("src/orders.rs", PATCH_FIXTURE)], file_idx=0, mode="whole_line")

    # Measure byte-level decode steps without jump-forward vs. with unique-endpos jump-forward.
    target_search = "fn reconcile_order_unique_anchor(order_id: i64, qty: i64, limit_px: i64) -> i64 {\n"
    full_hunk = "<<<<<<< SEARCH\n" + target_search + "=======\n" + target_search + ">>>>>>> REPLACE\n"

    m = GrammarMatcher(g)
    steps_with_jf = 0
    bytes_jumped = 0

    # Jump over opening marker.
    jf0 = m.find_jump_forward_string()
    assert jf0 == "<<<<<<< SEARCH\n"
    m.accept_string(jf0)
    steps_with_jf += 1
    bytes_jumped += len(jf0)

    # Consume prefix until unique endpos is reached.
    consumed = 0
    while consumed < len(target_search):
        if m.endpos_count == 1:
            jf = m.find_jump_forward_string()
            if jf:
                m.accept_string(jf)
                bytes_jumped += len(jf)
                consumed += len(jf)
                steps_with_jf += 1
                break
        m.accept_string(target_search[consumed])
        consumed += 1
        steps_with_jf += 1

    # Complete closing + replace marker accounting.
    assert consumed == len(target_search)
    mask = allocate_token_bitmask(1, tok.vocab_size, use_torch=False)
    m.fill_next_token_bitmask(mask, 0)
    rng = np.random.default_rng(0)
    aligned_logits = rng.normal(0.0, 1.0, size=tok.vocab_size).astype(np.float32)
    mismatched_logits = aligned_logits.copy()
    mismatched_logits[ord("z") + 1] += 12.0  # Strongly favor an illegal token.
    t0 = time.perf_counter_ns()
    _, pruned_aligned = compute_pruned_prob_mass(aligned_logits, mask[0])
    _, pruned_mismatched = compute_pruned_prob_mass(mismatched_logits, mask[0])
    audit_ns = time.perf_counter_ns() - t0

    return {
        "search_block_bytes": len(target_search),
        "full_hunk_bytes": len(full_hunk),
        "steps_without_jump_forward_byte_oracle": len("<<<<<<< SEARCH\n") + len(target_search),
        "steps_with_jump_forward": steps_with_jf,
        "bytes_jumped": bytes_jumped,
        "pruned_mass_aligned_logits": round(pruned_aligned, 6),
        "pruned_mass_mismatched_logits": round(pruned_mismatched, 6),
        "audit_pair_ns": audit_ns,
        "gpu_status": "pending Databricks validation (Apple Silicon host, CPU fallback)",
    }


if __name__ == "__main__":
    print(json.dumps(run_jump_forward_study(), indent=2))
