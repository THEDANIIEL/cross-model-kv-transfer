"""Deterministic synthetic KV-cache generator for CPU tests and dry runs.

Creates realistic cross-model KV pairs where each target layer is a sparse
linear combination of RoPE-stripped source layers plus controllable Gaussian
noise (and optional nonlinear distortion to simulate harder model pairs).
"""

from __future__ import annotations

import numpy as np

from .rope import apply_rope


def generate_synthetic_pair(
    n_src_layers: int = 8,
    n_tgt_layers: int = 6,
    n_tokens: int = 512,
    n_kv_heads: int = 4,
    head_dim: int = 16,
    src_rope_base: float = 10000.0,
    tgt_rope_base: float = 10000.0,
    noise_std: float = 0.05,
    nonlinear_strength: float = 0.0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Return dict with ``src_k, src_v, tgt_k, tgt_v, positions, tgt_q``."""
    rng = np.random.default_rng(seed)
    positions = np.arange(n_tokens, dtype=np.int64)

    # Content-space source K and V
    src_k_content = rng.normal(0.0, 1.0, size=(n_src_layers, n_tokens, n_kv_heads, head_dim))
    src_v = rng.normal(0.0, 1.0, size=(n_src_layers, n_tokens, n_kv_heads, head_dim))

    tgt_k_content = np.zeros((n_tgt_layers, n_tokens, n_kv_heads, head_dim), dtype=np.float64)
    tgt_v = np.zeros((n_tgt_layers, n_tokens, n_kv_heads, head_dim), dtype=np.float64)

    # Each target layer depends linearly on 3 true source layers (+ optional nonlinearity)
    for lt in range(n_tgt_layers):
        center = int(round(lt * (n_src_layers - 1) / max(1, n_tgt_layers - 1)))
        true_sources = sorted({max(0, center - 1), center, min(n_src_layers - 1, center + 1)})
        d_in = len(true_sources) * n_kv_heads * head_dim

        xk = np.transpose(src_k_content[true_sources], (1, 0, 2, 3)).reshape(n_tokens, d_in)
        xv = np.transpose(src_v[true_sources], (1, 0, 2, 3)).reshape(n_tokens, d_in)

        wk = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(n_kv_heads, d_in, head_dim))
        wv = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(n_kv_heads, d_in, head_dim))
        bk = rng.normal(0.0, 0.1, size=(n_kv_heads, head_dim))
        bv = rng.normal(0.0, 0.1, size=(n_kv_heads, head_dim))

        yk = np.einsum("td,hdo->tho", xk, wk) + bk[None, :, :]
        yv = np.einsum("td,hdo->tho", xv, wv) + bv[None, :, :]

        if nonlinear_strength > 0.0:
            yk = yk + nonlinear_strength * np.tanh(yk)
            yv = yv + nonlinear_strength * np.tanh(yv)

        tgt_k_content[lt] = yk + rng.normal(0.0, noise_std, size=yk.shape)
        tgt_v[lt] = yv + rng.normal(0.0, noise_std, size=yv.shape)

    # Apply model-specific RoPE rotations to keys
    src_k = np.transpose(
        apply_rope(np.transpose(src_k_content, (0, 2, 1, 3)), positions, base=src_rope_base),
        (0, 2, 1, 3),
    )
    tgt_k = np.transpose(
        apply_rope(np.transpose(tgt_k_content, (0, 2, 1, 3)), positions, base=tgt_rope_base),
        (0, 2, 1, 3),
    )
    tgt_q = rng.normal(0.0, 1.0, size=(n_tgt_layers, n_kv_heads, n_tokens, head_dim))

    return {
        "src_k": src_k,
        "src_v": src_v,
        "tgt_k": tgt_k,
        "tgt_v": tgt_v,
        "tgt_q": tgt_q,
        "positions": positions,
    }
