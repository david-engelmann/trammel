"""trammel: Compiled binding-aware attribute-grammar logit VM."""

from __future__ import annotations

from trammel.sglang_backend import TrammelGrammarBackend, TrammelGrammarObject
from trammel.step_trace import (
    STEP_TRACE_SCHEMA_NAME,
    StepTraceEntry,
    compute_distortion_summary,
    compute_pruned_prob_mass,
    records_to_arrow_table,
)
from trammel.triton_kernel import (
    CUDA_KERNEL_SOURCE,
    allocate_token_bitmask,
    apply_token_bitmask_inplace,
    reset_token_bitmask,
)
from trammel.vllm_processor import (
    BatchUpdate,
    MoveDirectionality,
    TrammelLogitsProcessor,
)
from trammel.xgrammar_compat import (
    CompiledGrammar,
    GrammarCompiler,
    GrammarMatcher,
    TokenizerInfo,
)

__version__ = "0.1.0"

try:
    from trammel import _native as native
except ImportError:  # pragma: no cover - pure-Python fallback before maturin build
    native = None  # type: ignore[assignment]

__all__ = [
    "CUDA_KERNEL_SOURCE",
    "STEP_TRACE_SCHEMA_NAME",
    "BatchUpdate",
    "CompiledGrammar",
    "GrammarCompiler",
    "GrammarMatcher",
    "MoveDirectionality",
    "StepTraceEntry",
    "TokenizerInfo",
    "TrammelGrammarBackend",
    "TrammelGrammarObject",
    "TrammelLogitsProcessor",
    "__version__",
    "allocate_token_bitmask",
    "apply_token_bitmask_inplace",
    "compute_distortion_summary",
    "compute_pruned_prob_mass",
    "native",
    "records_to_arrow_table",
    "reset_token_bitmask",
]
