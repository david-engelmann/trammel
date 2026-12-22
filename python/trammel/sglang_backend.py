"""SGLang `BaseGrammarObject` and backend parity wrapper for `trammel`."""

from __future__ import annotations

from typing import Any

from trammel.triton_kernel import allocate_token_bitmask, apply_token_bitmask_inplace
from trammel.xgrammar_compat import CompiledGrammar, GrammarCompiler, GrammarMatcher


class TrammelGrammarObject:
    """Implements SGLang's `BaseGrammarObject` contract over a `trammel` matcher."""

    def __init__(self, matcher: GrammarMatcher) -> None:
        self.matcher = matcher
        self.finished = False

    def accept_token(self, token: int) -> None:
        ok = self.matcher.accept_token(token)
        if not ok:
            raise ValueError(f"token {token} rejected by trammel grammar state")
        self.finished = self.matcher.is_terminated()

    def allocate_vocab_mask(self, vocab_size: int, batch_size: int, device: str = "cpu") -> Any:
        use_torch = device != "numpy"
        if not use_torch:
            return allocate_token_bitmask(batch_size, vocab_size, use_torch=False)
        mask = allocate_token_bitmask(batch_size, vocab_size, use_torch=True)
        if device != "cpu":  # pragma: no cover - CUDA only
            mask = mask.to(device)
        return mask

    def fill_vocab_mask(self, vocab_mask: Any, idx: int) -> None:
        self.matcher.fill_next_token_bitmask(vocab_mask, idx)

    def move_vocab_mask(self, vocab_mask: Any, device: str) -> Any:
        if device in ("cpu", "numpy"):
            return vocab_mask
        return vocab_mask.to(device, non_blocking=True)  # pragma: no cover

    def apply_vocab_mask(self, logits: Any, vocab_mask: Any) -> Any:
        return apply_token_bitmask_inplace(logits, vocab_mask)

    def copy(self) -> TrammelGrammarObject:
        clone = TrammelGrammarObject(self.matcher.fork())
        clone.finished = self.finished
        return clone

    def is_terminated(self) -> bool:
        return self.matcher.is_terminated()

    def try_jump_forward(self, tokenizer: Any = None) -> tuple[list[int], str] | None:
        jf = self.matcher.find_jump_forward_string()
        if not jf:
            return None
        token_ids: list[int] = []
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            token_ids = list(tokenizer.encode(jf, add_special_tokens=False))
        return (token_ids, jf)

    def jump_forward_str_state(self, helper: tuple[list[int], str]) -> tuple[str, int]:
        _, jf = helper
        return (jf, -1)

    def jump_and_retokenize(
        self,
        old_output_ids: list[int],
        new_output_ids: list[int],
        next_state: int,
    ) -> None:
        del old_output_ids, new_output_ids, next_state

    def rollback(self, k: int) -> None:
        self.matcher.rollback(k)
        self.finished = self.matcher.is_terminated()


class TrammelGrammarBackend:
    """Minimal SGLang-compatible grammar backend factory for `trammel`."""

    def __init__(self, compiler: GrammarCompiler) -> None:
        self.compiler = compiler

    def dispatch_compiled(self, compiled: CompiledGrammar) -> TrammelGrammarObject:
        return TrammelGrammarObject(GrammarMatcher(compiled))
