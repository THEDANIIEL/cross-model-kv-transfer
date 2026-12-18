"""Diagnostic metrics for cross-model KV cache transfer quality."""

from __future__ import annotations

import numpy as np


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    """Compute global coefficient of determination ``R^2`` across all entries."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")
    ss_res = float(np.sum((yt - yp) ** 2))
    mean = np.mean(yt, axis=0, keepdims=True)
    ss_tot = float(np.sum((yt - mean) ** 2))
    if ss_tot <= eps:
        return 1.0 if ss_res <= eps else 0.0
    return 1.0 - (ss_res / ss_tot)


def normalized_mse(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    """Compute MSE normalized by target variance (``1 - R^2`` for centered targets)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")
    mse = float(np.mean((yt - yp) ** 2))
    var = float(np.var(yt))
    return mse / max(var, eps)


def cosine_similarity_mean(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Mean cosine similarity computed along the last axis."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        raise ValueError(f"Shape mismatch: {aa.shape} vs {bb.shape}")
    dot = np.sum(aa * bb, axis=-1)
    denom = np.linalg.norm(aa, axis=-1) * np.linalg.norm(bb, axis=-1)
    return float(np.mean(dot / np.maximum(denom, eps)))


def attention_output_cosine(
    queries: np.ndarray,
    k_true: np.ndarray,
    v_true: np.ndarray,
    k_pred: np.ndarray,
    v_pred: np.ndarray,
    causal: bool = True,
) -> float:
    """Compute mean cosine similarity between true and transferred attention outputs.

    Heo et al. (2026) show that attention-output similarity correlates much more
    strongly with downstream accuracy retention than raw KV reconstruction error.

    Args:
        queries: Shape ``(n_heads, seq_len, head_dim)`` (or broadcastable KV heads).
        k_true, v_true: Ground-truth target K/V, shape ``(n_kv_heads, seq_len, head_dim)``.
        k_pred, v_pred: Transferred K/V, same shape as ``k_true`` / ``v_true``.
        causal: Apply lower-triangular causal attention mask.
    """
    q = np.asarray(queries, dtype=np.float64)
    kt = np.asarray(k_true, dtype=np.float64)
    vt = np.asarray(v_true, dtype=np.float64)
    kp = np.asarray(k_pred, dtype=np.float64)
    vp = np.asarray(v_pred, dtype=np.float64)

    n_q_heads, seq_len, head_dim = q.shape
    n_kv_heads = kt.shape[0]
    if n_q_heads % n_kv_heads != 0:
        raise ValueError(f"n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
    repeat = n_q_heads // n_kv_heads

    kt_rep = np.repeat(kt, repeat, axis=0)
    vt_rep = np.repeat(vt, repeat, axis=0)
    kp_rep = np.repeat(kp, repeat, axis=0)
    vp_rep = np.repeat(vp, repeat, axis=0)

    scale = 1.0 / np.sqrt(float(head_dim))
    mask = None
    if causal:
        mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)

    def _attn(k: np.ndarray, v: np.ndarray) -> np.ndarray:
        scores = np.einsum("hqd,hkd->hqk", q, k) * scale
        if mask is not None:
            scores = scores + mask[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        return np.einsum("hqk,hkd->hqd", probs, v)

    out_true = _attn(kt_rep, vt_rep)
    out_pred = _attn(kp_rep, vp_rep)
    return cosine_similarity_mean(out_true, out_pred)
