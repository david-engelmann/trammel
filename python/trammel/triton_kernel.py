"""In-place packed-int32 token bitmask kernel (Triton CUDA + PyTorch/NumPy CPU fallback).

Bit layout matches XGrammar 0.2.9, vLLM V1, and SGLang:
- Bitmask tensor shape: `(batch_size, ceil(vocab_size / 32))`, dtype `int32`.
- Bit `t & 31` of word `t >> 5` is `1` iff token `t` is permitted.
- Disallowed logits are overwritten in-place with `-inf`.

NOTE: No NVIDIA GPU is available on the development host (Apple Silicon macOS).
The Triton kernel and reference CUDA C++ kernel are staged for Databricks H100/A10
validation; CPU PyTorch and NumPy paths are exercised by the local test suite.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


CUDA_KERNEL_SOURCE = r"""
// Reference CUDA C++ in-place packed-int32 bitmask kernel (pending Databricks GPU validation).
extern "C" __global__ void trammel_apply_token_bitmask_inplace_f32(
    float* __restrict__ logits,
    const int* __restrict__ bitmask,
    const int* __restrict__ row_indices,
    int vocab_size,
    int bitmask_stride,
    int logits_stride,
    int num_rows
) {
    int row_pos = blockIdx.y;
    if (row_pos >= num_rows) return;
    int row = row_indices ? row_indices[row_pos] : row_pos;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= vocab_size) return;
    int word = bitmask[row * bitmask_stride + (col >> 5)];
    bool allowed = ((word >> (col & 31)) & 1) != 0;
    if (!allowed) {
        logits[row * logits_stride + col] = -INFINITY;
    }
}
"""


if triton is not None and tl is not None:  # pragma: no cover - requires CUDA/Triton runtime

    @triton.jit
    def _trammel_apply_bitmask_kernel(
        logits_ptr,
        bitmask_ptr,
        indices_ptr,
        has_indices: tl.constexpr,
        vocab_size,
        logits_stride,
        bitmask_stride,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_pos = tl.program_id(0)
        col_block = tl.program_id(1)
        row = tl.load(indices_ptr + row_pos) if has_indices else row_pos
        offs = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        in_bounds = offs < vocab_size
        word_idx = offs >> 5
        bit_idx = offs & 31
        words = tl.load(
            bitmask_ptr + row * bitmask_stride + word_idx,
            mask=in_bounds,
            other=0,
        )
        allowed = ((words >> bit_idx) & 1) != 0
        logit_ptrs = logits_ptr + row * logits_stride + offs
        vals = tl.load(logit_ptrs, mask=in_bounds, other=0.0)
        masked = tl.where(allowed, vals, float("-inf"))
        tl.store(logit_ptrs, masked, mask=in_bounds)
else:
    _trammel_apply_bitmask_kernel = None


def bitmask_num_words(vocab_size: int) -> int:
    """Returns `ceil(vocab_size / 32)` packed int32 words per row."""
    if vocab_size < 0:
        raise ValueError(f"vocab_size must be non-negative, got {vocab_size}")
    return math.ceil(vocab_size / 32)


def allocate_token_bitmask(batch_size: int, vocab_size: int, *, use_torch: bool | None = None) -> Any:
    """Allocates a CPU packed `int32` bitmask initialized to all-ones (all tokens allowed)."""
    words = bitmask_num_words(vocab_size)
    if use_torch is None:
        use_torch = torch is not None
    if use_torch:
        if torch is None:
            raise RuntimeError("PyTorch is not installed")
        return torch.full((batch_size, words), -1, dtype=torch.int32, device="cpu")
    return np.full((batch_size, words), -1, dtype=np.int32)


def reset_token_bitmask(bitmask: Any) -> None:
    """Resets every packed bitmask word to `-1` (all 32 bits set / allowed)."""
    bitmask.fill(-1) if isinstance(bitmask, np.ndarray) else bitmask.fill_(-1)


def _apply_numpy_inplace(
    logits: np.ndarray,
    bitmask: np.ndarray,
    vocab_size: int,
    indices: Sequence[int] | None,
) -> None:
    if logits.ndim == 1:
        logits_2d = logits[np.newaxis, :]
        bm_2d = bitmask[np.newaxis, :] if bitmask.ndim == 1 else bitmask
    else:
        logits_2d = logits
        bm_2d = bitmask

    target_rows = range(logits_2d.shape[0]) if indices is None else indices
    col_idx = np.arange(vocab_size, dtype=np.int64)
    word_idx = col_idx >> 5
    bit_shift = (col_idx & 31).astype(np.uint32)

    for row in target_rows:
        words = bm_2d[row, word_idx].view(np.uint32)
        disallowed = ((words >> bit_shift) & np.uint32(1)) == 0
        logits_2d[row, :vocab_size][disallowed] = -np.inf


def _apply_torch_cpu_inplace(
    logits: Any,
    bitmask: Any,
    vocab_size: int,
    indices: Sequence[int] | None,
) -> None:
    single = logits.ndim == 1
    logits_2d = logits.unsqueeze(0) if single else logits
    bm_2d = bitmask.unsqueeze(0) if bitmask.ndim == 1 else bitmask
    if bm_2d.device != logits_2d.device:
        bm_2d = bm_2d.to(logits_2d.device, non_blocking=False)

    col_idx = torch.arange(vocab_size, device=logits_2d.device, dtype=torch.long)
    word_idx = col_idx >> 5
    bit_mask = (1 << (col_idx & 31)).to(torch.int32)

    target_rows = range(logits_2d.shape[0]) if indices is None else indices
    for row in target_rows:
        words = bm_2d[row, word_idx]
        disallowed = (words & bit_mask) == 0
        logits_2d[row, :vocab_size].masked_fill_(disallowed, float("-inf"))


def apply_token_bitmask_inplace(
    logits: Any,
    bitmask: Any,
    vocab_size: int | None = None,
    indices: Sequence[int] | None = None,
) -> Any:
    """Applies a packed `int32` token bitmask in-place to `logits`, setting disallowed entries to `-inf`.

    Uses the Triton CUDA kernel when running on CUDA with Triton installed; otherwise
    falls back transparently to the vectorized PyTorch CPU or NumPy path.
    """
    if isinstance(logits, np.ndarray):
        bm_np = np.asarray(bitmask, dtype=np.int32)
        vsize = logits.shape[-1] if vocab_size is None else vocab_size
        _apply_numpy_inplace(logits, bm_np, vsize, indices)
        return logits

    if torch is not None and isinstance(logits, torch.Tensor):
        vsize = logits.shape[-1] if vocab_size is None else vocab_size
        if (
            logits.is_cuda
            and _trammel_apply_bitmask_kernel is not None
            and logits.ndim == 2
        ):  # pragma: no cover - requires CUDA/Triton runtime
            bm = bitmask.to(logits.device, dtype=torch.int32)
            idx_tensor = (
                torch.tensor(list(indices), device=logits.device, dtype=torch.int32)
                if indices is not None
                else logits.new_empty(0, dtype=torch.int32)
            )
            num_rows = len(indices) if indices is not None else logits.shape[0]
            block = 1024
            grid = (num_rows, triton.cdiv(vsize, block))
            _trammel_apply_bitmask_kernel[grid](
                logits,
                bm,
                idx_tensor,
                has_indices=indices is not None,
                vocab_size=vsize,
                logits_stride=logits.stride(0),
                bitmask_stride=bm.stride(0),
                BLOCK_SIZE=block,
            )
            return logits

        _apply_torch_cpu_inplace(logits, bitmask, vsize, indices)
        return logits

    raise TypeError(f"unsupported logits type: {type(logits)!r}")
