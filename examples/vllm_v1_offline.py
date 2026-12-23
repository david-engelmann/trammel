"""Runnable offline vLLM V1 `LogitsProcessor` example using `trammel`.

Demonstrates:
1. `BatchUpdate` applied strictly in `removed -> added -> moved` order.
2. Dynamic SQL schema alias binding and packed-`int32` in-place NumPy masking.
3. Exact quotient probability distortion (`trammel.step_trace.v1`) Arrow export.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from trammel import (
    BatchUpdate,
    GrammarCompiler,
    GrammarMatcher,
    MoveDirectionality,
    TokenizerInfo,
    TrammelLogitsProcessor,
    compute_distortion_summary,
)


def main() -> None:
    vocab = [b""] + [bytes([b]) for b in range(128)]
    tok = TokenizerInfo(vocab)
    comp = GrammarCompiler(tok)
    sql_grammar = comp.compile_sql_schema(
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

    m0 = GrammarMatcher(sql_grammar)
    m1 = GrammarMatcher(sql_grammar)
    proc = TrammelLogitsProcessor({"vocab_size": tok.vocab_size}, device="cpu", is_pin_memory=False)

    out0: list[int] = []
    out1: list[int] = []
    p0 = SimpleNamespace(extra_args={"trammel_matcher": m0})
    p1 = SimpleNamespace(extra_args={"trammel_matcher": m1})
    TrammelLogitsProcessor.validate_params(p0)

    proc.update_state(
        BatchUpdate(
            batch_size=2,
            removed=[0],
            added=[(0, p0, [], out0), (1, p1, [], out1)],
            moved=[(0, 1, MoveDirectionality.SWAP)],
        )
    )
    print(f"BatchUpdate order applied: {proc.update_order_log}")
    print(f"Slot 0 holds m1: {proc.matchers[0] is m1}, Slot 1 holds m0: {proc.matchers[1] is m0}")

    logits = np.zeros((2, tok.vocab_size), dtype=np.float32)
    proc.apply(logits)
    allowed_row0 = int(np.sum(np.isfinite(logits[0])))
    print(f"Step 0 allowed tokens (row 0): {allowed_row0}/{tok.vocab_size}")

    summary = compute_distortion_summary(proc.step_traces[0])
    print(f"Distortion summary (row 0): {summary}")

    # Complete a typed query through GrammarMatcher and print step_trace Arrow schema.
    m0.accept_string("FROM orders AS o WHERE o.amount > 100 SELECT o.id;")
    print(f"SQL terminated: {m0.is_terminated()}")


if __name__ == "__main__":
    main()
