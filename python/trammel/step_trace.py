"""Canonical `trammel.step_trace.v1` Arrow schema and quotient probability distortion helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

STEP_TRACE_SCHEMA_NAME = "trammel.step_trace.v1"


@dataclass
class StepTraceEntry:
    """Single row matching `trammel.step_trace.v1` from `CROSS_REPO_CONTRACTS.md`."""

    step_idx: int
    token_id: int
    token_bytes: bytes
    allowed_vocab_count: int
    pruned_prob_mass: float
    jump_forward_bytes: int
    mask_latency_ns: int


def compute_pruned_prob_mass(logits: np.ndarray, packed_mask: np.ndarray) -> tuple[float, float]:
    """Computes exact `(Z_valid, 1 - Z_valid)` using numerically stable float64 log-sum-exp."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 1.0)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return (0.0, 1.0)
    max_val = float(np.max(arr[finite]))
    exps = np.zeros_like(arr)
    exps[finite] = np.exp(arr[finite] - max_val)
    total = float(np.sum(exps))
    if total <= 0.0:
        return (0.0, 1.0)

    idx = np.arange(arr.size, dtype=np.int64)
    words = np.asarray(packed_mask, dtype=np.int32).view(np.uint32)
    allowed = ((words[idx >> 5] >> (idx & 31).astype(np.uint32)) & np.uint32(1)) != 0
    valid = float(np.sum(exps[allowed]))
    z_valid = min(1.0, max(0.0, valid / total))
    pruned = min(1.0, max(0.0, 1.0 - z_valid))
    return (z_valid, pruned)


def compute_distortion_summary(entries: Sequence[StepTraceEntry]) -> dict[str, float]:
    """Computes quotient-distortion diagnostics over a decode trace.

    Since `KL(P_valid || P) = -log(Z_valid) = -log(1 - pruned_prob_mass)`, high pruned mass
    directly quantifies semantic tension between the base LM logits and active binding rules.
    """
    if not entries:
        return {
            "steps": 0.0,
            "mean_pruned_mass": 0.0,
            "max_pruned_mass": 0.0,
            "mean_kl_nats": 0.0,
            "total_jump_forward_bytes": 0.0,
        }
    masses = [min(1.0 - 1e-12, max(0.0, e.pruned_prob_mass)) for e in entries]
    kls = [-math.log(1.0 - m) for m in masses]
    return {
        "steps": float(len(entries)),
        "mean_pruned_mass": float(sum(masses) / len(masses)),
        "max_pruned_mass": float(max(masses)),
        "mean_kl_nats": float(sum(kls) / len(kls)),
        "total_jump_forward_bytes": float(sum(e.jump_forward_bytes for e in entries)),
    }


def records_to_arrow_table(entries: Sequence[StepTraceEntry]) -> Any:
    """Constructs a `pyarrow.Table` adhering strictly to `trammel.step_trace.v1`."""
    import pyarrow as pa

    schema = pa.schema(
        [
            pa.field("step_idx", pa.uint32(), nullable=False),
            pa.field("token_id", pa.uint32(), nullable=False),
            pa.field("token_bytes", pa.binary(), nullable=False),
            pa.field("allowed_vocab_count", pa.uint32(), nullable=False),
            pa.field("pruned_prob_mass", pa.float32(), nullable=False),
            pa.field("jump_forward_bytes", pa.uint32(), nullable=False),
            pa.field("mask_latency_ns", pa.uint64(), nullable=False),
        ]
    )
    return pa.table(
        {
            "step_idx": pa.array([e.step_idx for e in entries], type=pa.uint32()),
            "token_id": pa.array([e.token_id for e in entries], type=pa.uint32()),
            "token_bytes": pa.array([e.token_bytes for e in entries], type=pa.binary()),
            "allowed_vocab_count": pa.array(
                [e.allowed_vocab_count for e in entries], type=pa.uint32()
            ),
            "pruned_prob_mass": pa.array(
                [e.pruned_prob_mass for e in entries], type=pa.float32()
            ),
            "jump_forward_bytes": pa.array(
                [e.jump_forward_bytes for e in entries], type=pa.uint32()
            ),
            "mask_latency_ns": pa.array(
                [e.mask_latency_ns for e in entries], type=pa.uint64()
            ),
        },
        schema=schema,
    )
