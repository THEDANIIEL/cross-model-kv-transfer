"""Unit tests for RidgeKVMapper calibration, transform, and persistence."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from kv_transfer.mapper import RidgeKVMapper
from kv_transfer.metrics import compute_r2
from kv_transfer.synthetic import generate_synthetic_pair


class TestRidgeKVMapper(unittest.TestCase):
    def test_high_r2_recovery_on_linear_synthetic_pair(self) -> None:
        full = generate_synthetic_pair(
            n_src_layers=6,
            n_tgt_layers=4,
            n_tokens=640,
            n_kv_heads=2,
            head_dim=8,
            noise_std=0.02,
            seed=7,
        )
        split = 480
        mapper = RidgeKVMapper(top_k=3, lam=1e-3).fit(
            full["src_k"][:, :split],
            full["src_v"][:, :split],
            full["tgt_k"][:, :split],
            full["tgt_v"][:, :split],
            full["positions"][:split],
        )
        pred_k, pred_v = mapper.transform(
            full["src_k"][:, split:],
            full["src_v"][:, split:],
            full["positions"][split:],
        )
        k_r2 = compute_r2(full["tgt_k"][:, split:], pred_k)
        v_r2 = compute_r2(full["tgt_v"][:, split:], pred_v)
        self.assertGreater(k_r2, 0.99)
        self.assertGreater(v_r2, 0.99)

    def test_save_and_load_roundtrip(self) -> None:
        full = generate_synthetic_pair(
            n_src_layers=4, n_tgt_layers=3, n_tokens=200, n_kv_heads=2, head_dim=8, seed=3
        )
        mapper = RidgeKVMapper(top_k=2, lam=1e-2).fit(
            full["src_k"][:, :150],
            full["src_v"][:, :150],
            full["tgt_k"][:, :150],
            full["tgt_v"][:, :150],
            full["positions"][:150],
        )
        pk1, pv1 = mapper.transform(full["src_k"][:, 150:], full["src_v"][:, 150:], full["positions"][150:])
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "mapper.npz"
            mapper.save(ckpt)
            reloaded = RidgeKVMapper.load(ckpt)
            pk2, pv2 = reloaded.transform(
                full["src_k"][:, 150:], full["src_v"][:, 150:], full["positions"][150:]
            )
        # Saved weights are float32 for compactness
        np.testing.assert_allclose(pk1, pk2, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(pv1, pv2, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
