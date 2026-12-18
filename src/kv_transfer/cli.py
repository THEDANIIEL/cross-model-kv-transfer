"""Command-line interface for calibration, evaluation, and latency benchmarking."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .mapper import RidgeKVMapper
from .metrics import attention_output_cosine, compute_r2, normalized_mse
from .synthetic import generate_synthetic_pair


def cmd_synthetic_demo(args: argparse.Namespace) -> None:
    """Run an end-to-end CPU calibration + eval + timing benchmark on synthetic KV caches."""
    full = generate_synthetic_pair(
        n_src_layers=args.src_layers,
        n_tgt_layers=args.tgt_layers,
        n_tokens=args.train_tokens + args.eval_tokens,
        n_kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        noise_std=args.noise_std,
        nonlinear_strength=args.nonlinear,
        seed=args.seed,
    )
    split = args.train_tokens
    tr_pos = full["positions"][:split]
    ev_pos = full["positions"][split:]

    t0 = time.perf_counter()
    mapper = RidgeKVMapper(top_k=args.top_k, lam=args.lam)
    mapper.fit(
        full["src_k"][:, :split],
        full["src_v"][:, :split],
        full["tgt_k"][:, :split],
        full["tgt_v"][:, :split],
        tr_pos,
    )
    fit_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    pred_k, pred_v = mapper.transform(
        full["src_k"][:, split:],
        full["src_v"][:, split:],
        ev_pos,
    )
    transform_ms = (time.perf_counter() - t1) * 1000.0

    true_k = full["tgt_k"][:, split:]
    true_v = full["tgt_v"][:, split:]
    tgt_q = full["tgt_q"][:, :, split:, :]

    k_r2 = compute_r2(true_k, pred_k)
    v_r2 = compute_r2(true_v, pred_v)
    k_nmse = normalized_mse(true_k, pred_k)
    v_nmse = normalized_mse(true_v, pred_v)

    attn_cos_scores = [
        attention_output_cosine(
            tgt_q[lt],
            np.transpose(true_k[lt], (1, 0, 2)),
            np.transpose(true_v[lt], (1, 0, 2)),
            np.transpose(pred_k[lt], (1, 0, 2)),
            np.transpose(pred_v[lt], (1, 0, 2)),
        )
        for lt in range(args.tgt_layers)
    ]

    summary = {
        "mode": "synthetic_cpu",
        "src_layers": args.src_layers,
        "tgt_layers": args.tgt_layers,
        "top_k": args.top_k,
        "lam": args.lam,
        "train_tokens": args.train_tokens,
        "eval_tokens": args.eval_tokens,
        "fit_ms": round(fit_ms, 2),
        "transform_ms": round(transform_ms, 2),
        "k_r2": round(k_r2, 4),
        "v_r2": round(v_r2, 4),
        "k_nmse": round(k_nmse, 4),
        "v_nmse": round(v_nmse, 4),
        "mean_attn_output_cosine": round(float(np.mean(attn_cos_scores)), 4),
        "per_layer_attn_cosine": [round(float(x), 4) for x in attn_cos_scores],
        "selected_sources": [lm.source_layers for lm in mapper.mappings],
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapper.save(out_dir / "mapper_synthetic.npz")
    (out_dir / "metrics_synthetic.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kv-transfer",
        description="Closed-form cross-model KV cache transfer mini-lab (arXiv:2608.03893).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run CPU synthetic calibration, eval, and artifact export.")
    demo.add_argument("--src-layers", type=int, default=8)
    demo.add_argument("--tgt-layers", type=int, default=6)
    demo.add_argument("--kv-heads", type=int, default=4)
    demo.add_argument("--head-dim", type=int, default=16)
    demo.add_argument("--train-tokens", type=int, default=512)
    demo.add_argument("--eval-tokens", type=int, default=256)
    demo.add_argument("--top-k", type=int, default=3)
    demo.add_argument("--lam", type=float, default=1e-2)
    demo.add_argument("--noise-std", type=float, default=0.05)
    demo.add_argument("--nonlinear", type=float, default=0.0)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--out-dir", type=str, default="results")
    demo.set_defaults(func=cmd_synthetic_demo)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
