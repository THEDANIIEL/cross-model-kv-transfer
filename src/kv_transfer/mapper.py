"""Closed-form per-head ridge mapper and cross-layer top-k source selection.

Reference:
    Heo et al. (2026), "Cross-Model KV Cache Transfer in LLM Families:
    A Closed-Form Linear Mapping for Prefill Reuse", arXiv:2608.03893.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .metrics import compute_r2
from .rope import apply_rope, strip_rope


def _fit_ridge(
    x: np.ndarray,
    y: np.ndarray,
    lam: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve closed-form ridge regression ``Y ≈ X @ W + b``.

    Centers ``X`` and ``Y`` first so the intercept ``b`` is not shrunk by L2.
    Uses ``(X_c^T X_c + λ I)^{-1} X_c^T Y_c`` in float64 for numerical stability.
    """
    x_f = np.asarray(x, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    if x_f.ndim != 2 or y_f.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {x_f.shape} and {y_f.shape}")
    if x_f.shape[0] != y_f.shape[0]:
        raise ValueError(f"Token count mismatch: {x_f.shape[0]} vs {y_f.shape[0]}")

    x_mean = np.mean(x_f, axis=0)
    y_mean = np.mean(y_f, axis=0)
    xc = x_f - x_mean
    yc = y_f - y_mean

    d_in = xc.shape[1]
    gram = xc.T @ xc
    gram[np.diag_indices(d_in)] += lam
    rhs = xc.T @ yc
    w = np.linalg.solve(gram, rhs)
    b = y_mean - x_mean @ w
    return w, b


def _flatten_kv_tokens(
    kv_by_layer: np.ndarray,
    layer_indices: list[int] | np.ndarray,
) -> np.ndarray:
    """Concatenate selected source layers across heads into ``(n_tokens, k * n_kv * d)``."""
    # kv_by_layer shape: (n_layers, n_tokens, n_kv_heads, head_dim)
    selected = kv_by_layer[layer_indices]  # (k, n_tokens, n_kv, d)
    k, n_tokens, n_kv, d = selected.shape
    # (n_tokens, k, n_kv, d) -> (n_tokens, k * n_kv * d)
    return np.transpose(selected, (1, 0, 2, 3)).reshape(n_tokens, k * n_kv * d)


def compute_layer_r2_matrix(
    src_k_stripped: np.ndarray,
    src_v: np.ndarray,
    tgt_k_stripped: np.ndarray,
    tgt_v: np.ndarray,
    lam: float = 1e-2,
) -> dict[str, np.ndarray]:
    """Compute single-source head-averaged ``R^2`` heatmaps ``(n_src_layers, n_tgt_layers)``.

    All arrays must have shape ``(n_layers, n_tokens, n_kv_heads, head_dim)``.
    """
    n_src, _, n_kv_src, d_src = src_k_stripped.shape
    n_tgt, _, n_kv_tgt, _ = tgt_k_stripped.shape

    r2_k = np.zeros((n_src, n_tgt), dtype=np.float64)
    r2_v = np.zeros((n_src, n_tgt), dtype=np.float64)

    for ls in range(n_src):
        xk = src_k_stripped[ls].reshape(-1, n_kv_src * d_src)
        xv = src_v[ls].reshape(-1, n_kv_src * d_src)
        for lt in range(n_tgt):
            k_scores = []
            v_scores = []
            for h in range(n_kv_tgt):
                yk = tgt_k_stripped[lt, :, h, :]
                wk, bk = _fit_ridge(xk, yk, lam=lam)
                k_scores.append(compute_r2(yk, xk @ wk + bk))

                yv = tgt_v[lt, :, h, :]
                wv, bv = _fit_ridge(xv, yv, lam=lam)
                v_scores.append(compute_r2(yv, xv @ wv + bv))
            r2_k[ls, lt] = float(np.mean(k_scores))
            r2_v[ls, lt] = float(np.mean(v_scores))

    return {"k": r2_k, "v": r2_v, "avg": 0.5 * (r2_k + r2_v)}


def select_top_k_sources(r2_avg: np.ndarray, top_k: int) -> list[list[int]]:
    """Select top-``k`` most predictive source layers for each target layer."""
    n_src, n_tgt = r2_avg.shape
    k = max(1, min(top_k, n_src))
    selected: list[list[int]] = []
    for lt in range(n_tgt):
        order = np.argsort(r2_avg[:, lt])[::-1][:k]
        selected.append([int(i) for i in order])
    return selected


@dataclass
class LayerMapping:
    """Learned linear projection parameters for a single target layer."""

    target_layer: int
    source_layers: list[int]
    w_k: np.ndarray  # (n_kv_tgt, d_in, head_dim)
    b_k: np.ndarray  # (n_kv_tgt, head_dim)
    w_v: np.ndarray  # (n_kv_tgt, d_in, head_dim)
    b_v: np.ndarray  # (n_kv_tgt, head_dim)


class RidgeKVMapper:
    """Closed-form per-head ridge mapper for cross-model KV cache transfer.

    Input calibration arrays use shape ``(n_layers, n_tokens, n_kv_heads, head_dim)``
    with accompanying 1D ``positions`` array of shape ``(n_tokens,)`` (or per-sequence
    concatenated position IDs).
    """

    def __init__(
        self,
        top_k: int = 4,
        lam: float = 1e-2,
        src_rope_base: float = 10000.0,
        tgt_rope_base: float = 10000.0,
    ) -> None:
        self.top_k = top_k
        self.lam = lam
        self.src_rope_base = src_rope_base
        self.tgt_rope_base = tgt_rope_base
        self.mappings: list[LayerMapping] = []
        self.r2_matrix: dict[str, np.ndarray] | None = None

    def _strip_batch(self, keys: np.ndarray, positions: np.ndarray, base: float) -> np.ndarray:
        """Strip RoPE across all layers and KV heads."""
        # keys: (n_layers, n_tokens, n_kv_heads, head_dim)
        # transpose to (n_layers, n_kv_heads, n_tokens, head_dim)
        kt = np.transpose(keys, (0, 2, 1, 3))
        stripped = strip_rope(kt, positions, base=base)
        return np.transpose(stripped, (0, 2, 1, 3))

    def _apply_batch(self, keys: np.ndarray, positions: np.ndarray, base: float) -> np.ndarray:
        kt = np.transpose(keys, (0, 2, 1, 3))
        rotated = apply_rope(kt, positions, base=base)
        return np.transpose(rotated, (0, 2, 1, 3))

    def fit(
        self,
        src_keys: np.ndarray,
        src_values: np.ndarray,
        tgt_keys: np.ndarray,
        tgt_values: np.ndarray,
        positions: np.ndarray,
    ) -> RidgeKVMapper:
        """Fit cross-layer top-k selection and per-head ridge regressions."""
        src_k_s = self._strip_batch(src_keys, positions, self.src_rope_base)
        tgt_k_s = self._strip_batch(tgt_keys, positions, self.tgt_rope_base)

        self.r2_matrix = compute_layer_r2_matrix(
            src_k_s, src_values, tgt_k_s, tgt_values, lam=self.lam
        )
        top_sources = select_top_k_sources(self.r2_matrix["avg"], top_k=self.top_k)

        n_tgt, _, n_kv_tgt, d_tgt = tgt_keys.shape
        self.mappings = []

        for lt in range(n_tgt):
            src_idx = top_sources[lt]
            xk = _flatten_kv_tokens(src_k_s, src_idx)
            xv = _flatten_kv_tokens(src_values, src_idx)
            d_in = xk.shape[1]

            w_k = np.zeros((n_kv_tgt, d_in, d_tgt), dtype=np.float64)
            b_k = np.zeros((n_kv_tgt, d_tgt), dtype=np.float64)
            w_v = np.zeros((n_kv_tgt, d_in, d_tgt), dtype=np.float64)
            b_v = np.zeros((n_kv_tgt, d_tgt), dtype=np.float64)

            for h in range(n_kv_tgt):
                w_k[h], b_k[h] = _fit_ridge(xk, tgt_k_s[lt, :, h, :], lam=self.lam)
                w_v[h], b_v[h] = _fit_ridge(xv, tgt_values[lt, :, h, :], lam=self.lam)

            self.mappings.append(
                LayerMapping(
                    target_layer=lt,
                    source_layers=src_idx,
                    w_k=w_k,
                    b_k=b_k,
                    w_v=w_v,
                    b_v=b_v,
                )
            )
        return self

    def transform(
        self,
        src_keys: np.ndarray,
        src_values: np.ndarray,
        positions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project a source KV cache into the target model's KV space."""
        if not self.mappings:
            raise RuntimeError("RidgeKVMapper must be fitted before calling transform().")

        src_k_s = self._strip_batch(src_keys, positions, self.src_rope_base)
        n_tokens = src_keys.shape[1]
        n_tgt = len(self.mappings)
        n_kv_tgt, _, d_tgt = self.mappings[0].w_k.shape

        pred_k_s = np.zeros((n_tgt, n_tokens, n_kv_tgt, d_tgt), dtype=np.float64)
        pred_v = np.zeros((n_tgt, n_tokens, n_kv_tgt, d_tgt), dtype=np.float64)

        for lm in self.mappings:
            xk = _flatten_kv_tokens(src_k_s, lm.source_layers)
            xv = _flatten_kv_tokens(src_values, lm.source_layers)
            # Vectorized per-head projection via einsum: (n_tokens, d_in) x (h, d_in, d_tgt)
            pred_k_s[lm.target_layer] = (
                np.einsum("td,hdo->tho", xk, lm.w_k) + lm.b_k[None, :, :]
            )
            pred_v[lm.target_layer] = (
                np.einsum("td,hdo->tho", xv, lm.w_v) + lm.b_v[None, :, :]
            )

        pred_k = self._apply_batch(pred_k_s, positions, self.tgt_rope_base)
        return pred_k, pred_v

    def save(self, path: str | Path) -> None:
        """Persist fitted weights and metadata to a compressed ``.npz`` archive."""
        if not self.mappings:
            raise RuntimeError("Nothing to save; mapper is not fitted.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "meta": np.array(
                [self.top_k, self.lam, self.src_rope_base, self.tgt_rope_base, len(self.mappings)],
                dtype=np.float64,
            )
        }
        for lm in self.mappings:
            lt = lm.target_layer
            payload[f"l{lt}_src"] = np.array(lm.source_layers, dtype=np.int64)
            payload[f"l{lt}_wk"] = lm.w_k.astype(np.float32)
            payload[f"l{lt}_bk"] = lm.b_k.astype(np.float32)
            payload[f"l{lt}_wv"] = lm.w_v.astype(np.float32)
            payload[f"l{lt}_bv"] = lm.b_v.astype(np.float32)
        if self.r2_matrix is not None:
            payload["r2_k"] = self.r2_matrix["k"]
            payload["r2_v"] = self.r2_matrix["v"]
            payload["r2_avg"] = self.r2_matrix["avg"]
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> RidgeKVMapper:
        """Load a fitted mapper from a ``.npz`` archive."""
        data = np.load(path)
        top_k, lam, src_base, tgt_base, n_tgt = data["meta"].tolist()
        mapper = cls(
            top_k=int(top_k),
            lam=float(lam),
            src_rope_base=float(src_base),
            tgt_rope_base=float(tgt_base),
        )
        mapper.mappings = []
        for lt in range(int(n_tgt)):
            mapper.mappings.append(
                LayerMapping(
                    target_layer=lt,
                    source_layers=[int(i) for i in data[f"l{lt}_src"].tolist()],
                    w_k=data[f"l{lt}_wk"].astype(np.float64),
                    b_k=data[f"l{lt}_bk"].astype(np.float64),
                    w_v=data[f"l{lt}_wv"].astype(np.float64),
                    b_v=data[f"l{lt}_bv"].astype(np.float64),
                )
            )
        if "r2_avg" in data:
            mapper.r2_matrix = {"k": data["r2_k"], "v": data["r2_v"], "avg": data["r2_avg"]}
        return mapper
