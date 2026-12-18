"""Unit tests for KV transfer diagnostic metrics."""

import unittest

import numpy as np

from kv_transfer.metrics import attention_output_cosine, compute_r2, normalized_mse


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self) -> None:
        rng = np.random.default_rng(10)
        y = rng.normal(size=(50, 8))
        self.assertAlmostEqual(compute_r2(y, y), 1.0, places=12)
        self.assertAlmostEqual(normalized_mse(y, y), 0.0, places=12)

    def test_attention_output_cosine_identity_and_gqa(self) -> None:
        rng = np.random.default_rng(11)
        q = rng.normal(size=(4, 12, 8))  # 4 Q heads, 2 KV heads (GQA 2:1)
        k = rng.normal(size=(2, 12, 8))
        v = rng.normal(size=(2, 12, 8))
        score = attention_output_cosine(q, k, v, k, v, causal=True)
        self.assertAlmostEqual(score, 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
