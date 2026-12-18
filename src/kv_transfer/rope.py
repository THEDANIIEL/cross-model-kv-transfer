"""Exact orthogonal Rotary Position Embedding (RoPE) helpers.

Because RoPE applies a 2D orthogonal rotation per frequency pair, stripping
source RoPE with ``R_Theta_s^{-1}(t)`` is exact and lets the KV mapper fit
entirely in position-free content space before reapplying target RoPE.
"""

from __future__ import annotations

import numpy as np


def compute_rope_freqs(
    positions: np.ndarray,
    head_dim: int,
    base: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(cos, sin)`` tables for half-rotated RoPE.

    Args:
        positions: 1D integer/float array of token positions, shape ``(seq_len,)``.
        head_dim: Per-head dimensionality (must be even).
        base: RoPE frequency base (e.g., ``10000.0`` or ``1_000_000.0`` for Qwen3).

    Returns:
        Tuple ``(cos, sin)`` each of shape ``(seq_len, head_dim // 2)`` in ``float64``.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 1:
        raise ValueError(f"positions must be 1D, got shape {positions.shape}")

    half = head_dim // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / half))
    angles = np.outer(positions, inv_freq)  # (seq_len, half)
    return np.cos(angles), np.sin(angles)


def _rotate_half_split(
    x: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    inverse: bool = False,
) -> np.ndarray:
    """Apply (or invert) standard split-half RoPE rotation.

    Expects ``x`` of shape ``(..., seq_len, head_dim)`` and ``cos, sin`` of
    shape ``(seq_len, head_dim // 2)``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim < 2:
        raise ValueError(f"Expected x.ndim >= 2, got shape {x_arr.shape}")
    seq_len, head_dim = x_arr.shape[-2], x_arr.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    if cos.shape != (seq_len, head_dim // 2) or sin.shape != (seq_len, head_dim // 2):
        raise ValueError(
            f"cos/sin shape mismatch: expected {(seq_len, head_dim // 2)}, "
            f"got {cos.shape} and {sin.shape}"
        )

    half = head_dim // 2
    x1 = x_arr[..., :half]
    x2 = x_arr[..., half:]

    if inverse:
        # Transpose of 2D rotation matrix [[cos, -sin], [sin, cos]]
        y1 = x1 * cos + x2 * sin
        y2 = -x1 * sin + x2 * cos
    else:
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos

    return np.concatenate([y1, y2], axis=-1)


def apply_rope(
    keys: np.ndarray,
    positions: np.ndarray,
    base: float = 10000.0,
) -> np.ndarray:
    """Apply forward RoPE rotation to keys of shape ``(..., seq_len, head_dim)``."""
    head_dim = keys.shape[-1]
    cos, sin = compute_rope_freqs(positions, head_dim=head_dim, base=base)
    return _rotate_half_split(keys, cos, sin, inverse=False)


def strip_rope(
    keys: np.ndarray,
    positions: np.ndarray,
    base: float = 10000.0,
) -> np.ndarray:
    """Invert RoPE rotation to recover position-free content-space keys."""
    head_dim = keys.shape[-1]
    cos, sin = compute_rope_freqs(positions, head_dim=head_dim, base=base)
    return _rotate_half_split(keys, cos, sin, inverse=True)
