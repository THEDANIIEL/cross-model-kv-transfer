"""Cross-model KV cache transfer mini-lab.

Implements the three core ideas from Heo et al. (2026),
"Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping
for Prefill Reuse" (arXiv:2608.03893):

1. Orthogonal RoPE factoring (strip source RoPE -> map in content space -> apply target RoPE).
2. Cross-layer top-k source selection ranked by head-averaged R^2.
3. Independent per-head closed-form ridge regression (plus optional PyTorch MLP fallback).
"""

from .mapper import LayerMapping, RidgeKVMapper, select_top_k_sources
from .metrics import (
    attention_output_cosine,
    compute_r2,
    normalized_mse,
)
from .rope import apply_rope, compute_rope_freqs, strip_rope

__all__ = [
    "LayerMapping",
    "RidgeKVMapper",
    "apply_rope",
    "attention_output_cosine",
    "compute_r2",
    "compute_rope_freqs",
    "normalized_mse",
    "select_top_k_sources",
    "strip_rope",
]
