"""Unit tests for orthogonal RoPE application and exact inversion."""

import unittest

import numpy as np

from kv_transfer.rope import apply_rope, strip_rope


class TestRoPE(unittest.TestCase):
    def test_exact_roundtrip(self) -> None:
        rng = np.random.default_rng(0)
        keys = rng.normal(size=(4, 32, 16))
        positions = np.arange(32)
        rotated = apply_rope(keys, positions, base=1_000_000.0)
        recovered = strip_rope(rotated, positions, base=1_000_000.0)
        np.testing.assert_allclose(recovered, keys, atol=1e-12, rtol=1e-12)

    def test_norm_preservation(self) -> None:
        rng = np.random.default_rng(1)
        keys = rng.normal(size=(2, 16, 8))
        positions = np.arange(16)
        rotated = apply_rope(keys, positions)
        np.testing.assert_allclose(
            np.linalg.norm(rotated, axis=-1),
            np.linalg.norm(keys, axis=-1),
            atol=1e-12,
        )

    def test_odd_head_dim_raises(self) -> None:
        keys = np.zeros((1, 8, 7))
        with self.assertRaises(ValueError):
            apply_rope(keys, np.arange(8))


if __name__ == "__main__":
    unittest.main()
