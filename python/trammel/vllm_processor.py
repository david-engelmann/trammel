"""Exact vLLM V1 `LogitsProcessor` integration for `trammel`.

Processes `BatchUpdate` strictly in the canonical vLLM V1 order:
`removed -> added -> moved` (supporting both `UNIDIRECTIONAL` and `SWAP` moves).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from trammel.step_trace import StepTraceEntry, compute_pruned_prob_mass
from trammel.triton_kernel import allocate_token_bitmask, apply_token_bitmask_inplace
from trammel.xgrammar_compat import GrammarMatcher


class MoveDirectionality(Enum):
    """Mirrors `vllm.v1.sample.logits_processor.interface.MoveDirectionality`."""

    UNIDIRECTIONAL = 0
    SWAP = 1


@dataclass
class BatchUpdate:
    """Mirrors `vllm.v1.sample.logits_processor.interface.BatchUpdate`."""

    batch_size: int
    removed: Sequence[int] = field(default_factory=list)
    added: Sequence[tuple[int, Any, list[int], list[int]]] = field(default_factory=list)
    moved: Sequence[tuple[int, int, MoveDirectionality]] = field(default_factory=list)


class TrammelLogitsProcessor:
    """vLLM V1-compatible persistent-batch `LogitsProcessor` backed by `trammel`.

    Works directly inside vLLM V1 (passing `vllm_config`, `device`, `is_pin_memory`)
    and offline against lightweight mock configs for unit and CI testing.
    """

    def __init__(self, vllm_config: Any, device: Any, is_pin_memory: bool = False) -> None:
        self.vllm_config = vllm_config
        self.device = device
        self.is_pin_memory = bool(is_pin_memory)
        self.matchers: dict[int, GrammarMatcher] = {}
        self.output_token_cursors: dict[int, int] = {}
        self.output_token_refs: dict[int, list[int]] = {}
        self.step_traces: dict[int, list[StepTraceEntry]] = {}
        self.update_order_log: list[str] = []
        self._vocab_size = self._infer_vocab_size(vllm_config)
        self._bitmask = None

    @staticmethod
    def _infer_vocab_size(vllm_config: Any) -> int:
        model_cfg = getattr(vllm_config, "model_config", None)
        if model_cfg is not None:
            v = getattr(model_cfg, "get_vocab_size", None)
            if callable(v):
                return int(v())
            if hasattr(model_cfg, "vocab_size"):
                return int(model_cfg.vocab_size)
        if isinstance(vllm_config, dict) and "vocab_size" in vllm_config:
            return int(vllm_config["vocab_size"])
        return 0

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        """Validates per-request `extra_args['trammel_matcher']` before admission."""
        extra_args = getattr(sampling_params, "extra_args", None)
        if extra_args is None and isinstance(sampling_params, dict):
            extra_args = sampling_params.get("extra_args")
        if not extra_args:
            return
        if "trammel_matcher" not in extra_args:
            return
        matcher = extra_args["trammel_matcher"]
        if matcher is None:
            return
        if not hasattr(matcher, "fill_next_token_bitmask") or not hasattr(matcher, "accept_token"):
            raise ValueError(
                "extra_args['trammel_matcher'] must expose fill_next_token_bitmask and accept_token"
            )

    def is_argmax_invariant(self) -> bool:
        """Always returns `False`: masking disallowed tokens can change greedy argmax."""
        return False

    def _get_extra_matcher(self, params: Any) -> GrammarMatcher | None:
        extra_args = getattr(params, "extra_args", None)
        if extra_args is None and isinstance(params, dict):
            extra_args = params.get("extra_args")
        if not extra_args:
            return None
        return extra_args.get("trammel_matcher")

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        """Applies persistent-batch mutations strictly in `removed -> added -> moved` order."""
        if batch_update is None:
            return

        # Step 1: REMOVED (must execute before added/moved per vLLM V1 ABI).
        if batch_update.removed:
            self.update_order_log.append("removed")
            for idx in batch_update.removed:
                self.matchers.pop(idx, None)
                self.output_token_cursors.pop(idx, None)
                self.output_token_refs.pop(idx, None)

        # Step 2: ADDED (indices reflect slot positions prior to `moved`).
        if batch_update.added:
            self.update_order_log.append("added")
            for entry in batch_update.added:
                idx, params, _prompt_tokens, output_tokens = entry
                matcher = self._get_extra_matcher(params)
                if matcher is not None:
                    self.matchers[idx] = matcher
                    self.output_token_refs[idx] = output_tokens
                    self.output_token_cursors[idx] = len(output_tokens)
                    self.step_traces.setdefault(idx, [])
                    if self._vocab_size == 0 and hasattr(matcher, "vocab_size"):
                        self._vocab_size = int(matcher.vocab_size)
                else:
                    self.matchers.pop(idx, None)
                    self.output_token_refs.pop(idx, None)
                    self.output_token_cursors.pop(idx, None)

        # Step 3: MOVED (UNIDIRECTIONAL overwrites dst from src; SWAP exchanges src and dst).
        if batch_update.moved:
            self.update_order_log.append("moved")
            for src, dst, direction in batch_update.moved:
                if direction == MoveDirectionality.SWAP:
                    self._swap_slot(src, dst)
                else:
                    self._move_slot(src, dst)

    def _move_slot(self, src: int, dst: int) -> None:
        if src == dst:
            return
        for store in (self.matchers, self.output_token_cursors, self.output_token_refs, self.step_traces):
            if src in store:
                store[dst] = store.pop(src)
            else:
                store.pop(dst, None)

    def _swap_slot(self, a: int, b: int) -> None:
        if a == b:
            return
        for store in (self.matchers, self.output_token_cursors, self.output_token_refs, self.step_traces):
            va = store.pop(a, None)
            vb = store.pop(b, None)
            if vb is not None:
                store[a] = vb
            if va is not None:
                store[b] = va

    def apply(self, logits: Any) -> Any:
        """Advances active matchers with newly sampled tokens and masks `logits` in-place."""
        if not self.matchers:
            return logits

        batch_size = int(logits.shape[0])
        vocab_size = int(logits.shape[-1])
        use_torch = not isinstance(logits, np.ndarray)
        if self._bitmask is None or self._bitmask.shape[0] < batch_size or self._vocab_size != vocab_size:
            self._vocab_size = vocab_size
            self._bitmask = allocate_token_bitmask(batch_size, vocab_size, use_torch=use_torch)

        active_indices: list[int] = []
        for idx, matcher in sorted(self.matchers.items()):
            if idx >= batch_size:
                continue
            ref = self.output_token_refs.get(idx)
            if ref is not None:
                cursor = self.output_token_cursors.get(idx, 0)
                while cursor < len(ref):
                    matcher.accept_token(int(ref[cursor]))
                    cursor += 1
                self.output_token_cursors[idx] = cursor

            if not matcher.is_terminated():
                matcher.fill_next_token_bitmask(self._bitmask, idx)
                row_logits = (
                    logits[idx].detach().cpu().numpy().astype(np.float32, copy=False)
                    if use_torch
                    else np.asarray(logits[idx], dtype=np.float32)
                )
                row_mask = (
                    self._bitmask[idx].detach().cpu().numpy()
                    if use_torch
                    else self._bitmask[idx]
                )
                _, pruned = compute_pruned_prob_mass(row_logits, row_mask)
                allowed = int(np.sum(np.bitwise_count(row_mask.view(np.uint32))))
                jf = matcher.find_jump_forward_string()
                self.step_traces.setdefault(idx, []).append(
                    StepTraceEntry(
                        step_idx=len(self.step_traces.get(idx, [])),
                        token_id=int(ref[-1]) if ref else 0,
                        token_bytes=b"",
                        allowed_vocab_count=allowed,
                        pruned_prob_mass=float(pruned),
                        jump_forward_bytes=len(jf.encode("utf-8")) if jf else 0,
                        mask_latency_ns=0,
                    )
                )
                active_indices.append(idx)

        if active_indices:
            apply_token_bitmask_inplace(
                logits,
                self._bitmask,
                vocab_size=vocab_size,
                indices=active_indices,
            )
        return logits
