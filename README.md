# Cross-Model KV Cache Transfer Mini-Lab

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Independent, lightweight implementation of **Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse** ([Heo et al., arXiv:2608.03893](https://arxiv.org/abs/2608.03893)).

When routing a live conversation from a small model to a larger model (or vice versa), standard serving stacks throw away the source KV cache and re-prefill the entire prompt from scratch. This repo implements the paper's three core gradient-free components in clean NumPy (plus an optional Hugging Face GPU extractor):

1. **Orthogonal RoPE Factoring (`rope.py`)**: Strip source RoPE ($R_{\Theta_s}^{-1}(t)$), project keys in position-free content space, then reapply target RoPE ($R_{\Theta_t}(t)$).
2. **Cross-Layer Top-$k$ Source Selection (`mapper.py`)**: Rank every `(source_layer, target_layer)` pair by head-averaged $R^2$ and concatenate the top-$k$ predictive source layers.
3. **Closed-Form Per-Head Ridge Regression (`mapper.py`)**: Solve `W = (X^T X + λI)^{-1} X^T Y` independently per target layer, KV head, and cache type (`K`/`V`)—no backpropagation required.

## Repository Layout

```text
cross-model-kv-transfer/
├── src/kv_transfer/
│   ├── rope.py          # Exact orthogonal RoPE apply / inverse-strip
│   ├── mapper.py        # RidgeKVMapper, top-k layer selection, .npz save/load
│   ├── metrics.py       # R², normalized MSE, attention-output cosine similarity
│   ├── synthetic.py     # Deterministic synthetic KV generator for CPU dry runs
│   ├── hf_utils.py      # Optional Hugging Face KV extractor (Qwen3-1.7B ↔ 4B)
│   └── cli.py           # `kv-transfer demo` CLI entrypoint
├── tests/               # unittest/pytest suite (RoPE, mapper, metrics)
├── scripts/
│   └── plot_benchmarks.py
├── notebooks/
│   └── demo_kv_transfer.ipynb
└── pyproject.toml
```

## Quickstart (CPU — Zero GPU Required)

```bash
pip install -e ".[dev]"

# Run unit tests
pytest

# Run end-to-end synthetic calibration, eval, and export artifacts to results/
kv-transfer demo --src-layers 8 --tgt-layers 6 --top-k 3 --lam 0.01

# Generate cross-layer R² heatmap & attention-output cosine chart
python scripts/plot_benchmarks.py --results-dir results --out results/kv_transfer_diagnostics.png
```

## Running on Real Open Models (1x RTX 4090 / Colab L4)

Install optional Hugging Face dependencies:

```bash
pip install -e ".[hf]"
```

Use `kv_transfer.hf_utils.extract_kv_cache` on a matched-KV family pair (same `num_key_value_heads` and `head_dim`, e.g., `Qwen/Qwen3-1.7B` -> `Qwen/Qwen3-4B`) over ~500 FineWeb-Edu calibration sequences of 1,024 tokens, fit `RidgeKVMapper(top_k=4, lam=1e-2)`, and record your real GPU results in the table below.

## Benchmarks (Fill In Your Measured Runs)

| Experiment | Model Pair | Calibration | Held-Out K R² | Held-Out V R² | Mean Attn-Output Cosine | Speedup vs. Re-Prefill |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Synthetic CPU Baseline | 8L → 6L (demo) | 512 tok | *run `kv-transfer demo`* | *run* | *run* | N/A |
| Real GPU Run *(TODO)* | Qwen3-1.7B → 4B | 500 × 1024 tok | — | — | — | — |

## What Failed / Design Trade-offs

- **Linearity isn't universal**: As reported in [arXiv:2608.03893](https://arxiv.org/abs/2608.03893), linear ridge transfer retains 73–98% of standalone accuracy on 4/6 tested pairs, while harder pairs degrade sharply and need a nonlinear MLP mapper.
- **RoPE mismatches**: Stripping RoPE cleanly is mandatory whenever `rope_theta` or context scaling differs across tiers; skipping it destroys generalization beyond the calibration sequence length.
- **Attention-output cosine > raw R²**: A cache can score decent global $R^2$ while perturbing high-attention directions—always evaluate attention-output cosine and downstream accuracy alongside MSE.

## Push to Your GitHub

```bash
git init
git add .
git commit -m "Initial cross-model KV cache transfer mini-lab"
git branch -M main
git remote add origin https://github.com/<your-username>/cross-model-kv-transfer.git
git push -u origin main
```

## References

- Heo, T., et al. (2026). *Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse*. [arXiv:2608.03893](https://arxiv.org/abs/2608.03893).
