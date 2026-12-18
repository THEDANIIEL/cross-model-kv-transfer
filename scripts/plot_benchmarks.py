"""Generate clean README-ready layer R^2 heatmap and per-layer attention cosine chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--out", type=str, default="results/kv_transfer_diagnostics.png")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    ckpt = np.load(res_dir / "mapper_synthetic.npz")
    metrics = json.loads((res_dir / "metrics_synthetic.json").read_text())

    r2_avg = ckpt["r2_avg"]
    attn_cos = metrics["per_layer_attn_cosine"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Left: Cross-layer head-averaged R^2 heatmap
    im = axes[0].imshow(r2_avg, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
    axes[0].set_title("Cross-Layer Head-Averaged R²", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xlabel("Target Layer", fontsize=9.5)
    axes[0].set_ylabel("Source Layer", fontsize=9.5)
    axes[0].set_xticks(range(r2_avg.shape[1]))
    axes[0].set_yticks(range(r2_avg.shape[0]))
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    # Right: Per-layer attention-output cosine similarity
    layers = list(range(len(attn_cos)))
    bars = axes[1].bar(layers, attn_cos, color="#1d4ed8", edgecolor="#1e3a8a", width=0.62)
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_title("Attention-Output Cosine Similarity (Held-Out)", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_xlabel("Target Layer", fontsize=9.5)
    axes[1].set_ylabel("Mean Cosine Similarity", fontsize=9.5)
    axes[1].set_xticks(layers)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for bar, val in zip(bars, attn_cos):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.015,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#0f172a",
        )

    fig.suptitle(
        f"Cross-Model KV Transfer Diagnostics (top-k={metrics['top_k']}, "
        f"K R²={metrics['k_r2']:.3f}, V R²={metrics['v_r2']:.3f})",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved diagnostic plot to {out_path.resolve()}")


if __name__ == "__main__":
    main()
