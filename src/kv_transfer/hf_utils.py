"""Optional Hugging Face Transformers integration (requires ``pip install -e '.[hf]'``).

Extracts raw KV caches from matched-KV pairs (e.g., ``Qwen/Qwen3-1.7B`` ->
``Qwen/Qwen3-4B``) on a single 16-24 GB GPU and injects mapped caches back into
``DynamicCache`` for decoding without target re-prefill.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _require_hf() -> tuple[Any, Any]:
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "Hugging Face utilities require optional dependencies. "
            "Install with: pip install -e '.[hf]'"
        ) from exc
    return torch, transformers


def extract_kv_cache(
    model_name: str,
    input_ids_list: list[list[int]],
    device: str = "cuda",
    dtype: str = "bfloat16",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run prefill on a list of tokenized sequences and collect KV tensors.

    Returns:
        ``(keys, values, positions, rope_base)`` where ``keys`` and ``values``
        have shape ``(n_layers, total_tokens, n_kv_heads, head_dim)``.
    """
    torch, transformers = _require_hf()
    torch_dtype = getattr(torch, dtype)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device,
    )
    model.eval()
    rope_base = float(getattr(model.config, "rope_theta", 10000.0))

    all_k_layers: list[list[np.ndarray]] | None = None
    all_v_layers: list[list[np.ndarray]] | None = None
    all_pos: list[np.ndarray] = []

    with torch.no_grad():
        for seq in input_ids_list:
            ids = torch.tensor([seq], dtype=torch.long, device=device)
            out = model(input_ids=ids, use_cache=True)
            past = out.past_key_values
            n_layers = len(past)
            if all_k_layers is None:
                all_k_layers = [[] for _ in range(n_layers)]
                all_v_layers = [[] for _ in range(n_layers)]
            assert all_v_layers is not None
            for layer_idx in range(n_layers):
                # HF shape: (batch=1, n_kv_heads, seq_len, head_dim) -> (seq_len, n_kv_heads, head_dim)
                k = past[layer_idx][0][0].permute(1, 0, 2).float().cpu().numpy()
                v = past[layer_idx][1][0].permute(1, 0, 2).float().cpu().numpy()
                all_k_layers[layer_idx].append(k)
                all_v_layers[layer_idx].append(v)
            all_pos.append(np.arange(len(seq), dtype=np.int64))

    assert all_k_layers is not None and all_v_layers is not None
    keys = np.stack([np.concatenate(chunks, axis=0) for chunks in all_k_layers], axis=0)
    values = np.stack([np.concatenate(chunks, axis=0) for chunks in all_v_layers], axis=0)
    positions = np.concatenate(all_pos, axis=0)
    return keys, values, positions, rope_base
