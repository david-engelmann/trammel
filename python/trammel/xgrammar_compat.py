"""XGrammar 0.2.9 compatible API surface backed by `trammel._native` (with pure-Python fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from trammel.triton_kernel import (
    allocate_token_bitmask,
    apply_token_bitmask_inplace,
    bitmask_num_words,
    reset_token_bitmask,
)

try:
    from trammel import _native
except ImportError:  # pragma: no cover
    _native = None  # type: ignore[assignment]


class TokenizerInfo:
    """Mirrors `xgrammar.TokenizerInfo`."""

    def __init__(self, encoded_vocab: list[bytes | str], vocab_size: int | None = None) -> None:
        self.encoded_vocab: list[bytes] = [
            tok if isinstance(tok, bytes) else tok.encode("utf-8") for tok in encoded_vocab
        ]
        self.vocab_size = len(self.encoded_vocab) if vocab_size is None else int(vocab_size)
        if _native is not None:
            self._trie = _native.VocabTrie(self.encoded_vocab)
        else:  # pragma: no cover
            self._trie = None


@dataclass
class CompiledGrammar:
    """Mirrors `xgrammar.CompiledGrammar`."""

    tokenizer_info: TokenizerInfo
    kind: str
    payload: Any


class GrammarCompiler:
    """Mirrors `xgrammar.GrammarCompiler` for Patch, SQL, Tool Catalog, and TrammelIR v1 specs."""

    def __init__(self, tokenizer_info: TokenizerInfo) -> None:
        self.tokenizer_info = tokenizer_info

    def compile_patch(
        self,
        files: list[tuple[str, str]],
        file_idx: int = 0,
        mode: str = "whole_line",
    ) -> CompiledGrammar:
        return CompiledGrammar(
            tokenizer_info=self.tokenizer_info,
            kind="patch",
            payload={"files": files, "file_idx": file_idx, "mode": mode},
        )

    def compile_sql_schema(
        self,
        tables: list[tuple[str, list[tuple[str, str, bool]]]],
    ) -> CompiledGrammar:
        return CompiledGrammar(
            tokenizer_info=self.tokenizer_info,
            kind="sql",
            payload={"tables": tables},
        )

    def compile_tool_catalog(
        self,
        specs: list[tuple[str, int | None, int | None, list[tuple[str, str, bool]]]],
        num_types: int = 8,
    ) -> CompiledGrammar:
        return CompiledGrammar(
            tokenizer_info=self.tokenizer_info,
            kind="tools",
            payload={"specs": specs, "num_types": num_types},
        )

    def compile_ir(self, ir_bytes: bytes) -> CompiledGrammar:
        if _native is None:  # pragma: no cover
            raise RuntimeError("trammel._native extension is required to decode TrammelIR v1 bytes")
        compiled_ir = _native.CompiledIr.from_bytes(ir_bytes)
        return CompiledGrammar(
            tokenizer_info=self.tokenizer_info,
            kind="ir",
            payload=compiled_ir,
        )


class GrammarMatcher:
    """Mirrors `xgrammar.GrammarMatcher` with undo-trail rollback, fork, and jump-forward."""

    def __init__(self, compiled_grammar: CompiledGrammar, max_rollback_tokens: int = 128) -> None:
        self.compiled_grammar = compiled_grammar
        self.vocab_size = compiled_grammar.tokenizer_info.vocab_size
        self.max_rollback_tokens = int(max_rollback_tokens)
        self._byte_buf = bytearray(bitmask_num_words(self.vocab_size) * 4)
        self._native = self._build_native(compiled_grammar)

    @staticmethod
    def _build_native(compiled: CompiledGrammar) -> Any:
        if _native is None:  # pragma: no cover
            raise RuntimeError("trammel._native extension must be built with `maturin develop`")
        trie = compiled.tokenizer_info._trie
        if compiled.kind == "patch":
            p = compiled.payload
            return _native.TrammelMatcher.patch(trie, p["files"], p["file_idx"], p["mode"])
        if compiled.kind == "sql":
            return _native.TrammelMatcher.sql(trie, compiled.payload["tables"])
        if compiled.kind == "tools":
            p = compiled.payload
            return _native.TrammelMatcher.tools(trie, p["specs"], p["num_types"])
        if compiled.kind == "ir":
            return _native.TrammelMatcher.from_ir(trie, compiled.payload)
        raise ValueError(f"unsupported compiled grammar kind: {compiled.kind}")

    @property
    def endpos_count(self) -> int:
        return int(self._native.endpos_count)

    @property
    def unique_endpos_offset(self) -> int | None:
        return self._native.unique_endpos_offset

    def fill_next_token_bitmask(self, bitmask: Any, index: int = 0) -> bool:
        """Writes packed little-endian `int32` bits into row `index` of `bitmask`."""
        self._native.fill_next_token_bitmask_into(self._byte_buf)
        row_arr = np.frombuffer(self._byte_buf, dtype=np.int32)
        if isinstance(bitmask, np.ndarray):
            bitmask[index, : len(row_arr)] = row_arr
        else:
            import torch

            src = torch.from_numpy(row_arr.copy())
            if bitmask.device.type != "cpu":
                src = src.to(bitmask.device)
            bitmask[index, : len(row_arr)].copy_(src)
        return True

    def accept_token(self, token_id: int) -> bool:
        return bool(self._native.accept_token(int(token_id)))

    def accept_token_with_logits(self, token_id: int, logits: list[float] | np.ndarray) -> float:
        vals = logits.tolist() if isinstance(logits, np.ndarray) else list(logits)
        return float(self._native.accept_token_with_logits(int(token_id), vals))

    def accept_string(self, input_str: str) -> bool:
        return bool(self._native.accept_string(input_str))

    def find_jump_forward_string(self) -> str:
        res = self._native.find_jump_forward_string()
        return "" if res is None else str(res)

    def get_jump_forward_string(self) -> str:
        return self.find_jump_forward_string()

    def rollback(self, num_tokens: int = 1) -> None:
        self._native.rollback(int(num_tokens))

    def fork(self) -> GrammarMatcher:
        clone = object.__new__(GrammarMatcher)
        clone.compiled_grammar = self.compiled_grammar
        clone.vocab_size = self.vocab_size
        clone.max_rollback_tokens = self.max_rollback_tokens
        clone._byte_buf = bytearray(len(self._byte_buf))
        clone._native = self._native.fork()
        return clone

    def is_terminated(self) -> bool:
        return bool(self._native.is_terminated())

    def reset(self) -> None:
        self._native.reset()

    def export_step_trace_ipc(self) -> bytes:
        return bytes(self._native.export_step_trace_ipc())

    def export_step_trace_arrow(self) -> Any:
        return self._native.export_step_trace_arrow()


__all__ = [
    "CompiledGrammar",
    "GrammarCompiler",
    "GrammarMatcher",
    "TokenizerInfo",
    "allocate_token_bitmask",
    "apply_token_bitmask_inplace",
    "reset_token_bitmask",
]
