"""Theoretical attention-pair / KV-cache savings of hybrid sliding-window attention.

Compares full causal attention with a MiMo-style hybrid pattern (layer 0 and
every (global_every+1)-th layer global attention, the rest sliding-window attention
with window W) for a sequence length L. This is an analytical design tool (no
GPU / kernels); actual speedups require SWA-aware attention kernels and training.

    python training/swa_bench.py --lengths 1024,4096,16384,65536 --window 128 --global-every 6
"""

from __future__ import annotations

import argparse
import json
from typing import Any


def sliding_pairs(length: int, window: int) -> int:
    """Causal attention pairs for a sliding window of `window` tokens per query."""
    if length <= 0:
        return 0
    w = max(1, min(int(window), length))
    # Queries 0..w-1 attend to 1..w tokens (triangular prefix); the rest attend w.
    return w * (w + 1) // 2 + (length - w) * w


def full_pairs(length: int) -> int:
    return length * (length + 1) // 2


def hybrid_pairs(length: int, window: int, global_every: int = 6) -> tuple[int, dict[str, int]]:
    step = max(1, int(global_every) + 1)
    total = 0
    counts = {"sliding_layers": 0, "global_layers": 0}
    # Without an explicit layer count, report per-layer average weighted by pattern period.
    for i in range(step):
        is_global = i % step == 0
        if is_global:
            total += full_pairs(length)
            counts["global_layers"] += 1
        else:
            total += sliding_pairs(length, window)
            counts["sliding_layers"] += 1
    return total / float(step), counts


def analyze(lengths: list[int], window: int = 128, global_every: int = 6, layers: int = 0) -> list[dict[str, Any]]:
    step = max(1, int(global_every) + 1)
    out: list[dict[str, Any]] = []
    for length in lengths:
        full = full_pairs(length)
        sliding = sliding_pairs(length, window)
        full_layers = sum(1 for i in range(step) if i % step == 0)
        sliding_layers = step - full_layers
        if layers:
            n = int(layers)
            g = sum(1 for i in range(n) if i % step == 0)
            s = n - g
            hybrid_total = g * full + s * sliding
            baseline_total = n * full
            ratio = hybrid_total / baseline_total if baseline_total else 0.0
            layer_info = {"layers": n, "global_layers": g, "sliding_layers": s}
        else:
            hybrid_total = full_layers * full + sliding_layers * sliding
            baseline_total = step * full
            ratio = hybrid_total / baseline_total if baseline_total else 0.0
            layer_info = {}
        out.append(
            {
                "length": length,
                "window": window,
                "global_every": global_every,
                "full_pairs": full,
                "sliding_pairs": sliding,
                "hybrid_pairs_per_layer_block": round(hybrid_total, 1) if not layers else hybrid_total,
                "attention_pair_ratio_vs_full": round(ratio, 4),
                "theoretical_reduction_x": round(1.0 / ratio, 2) if ratio > 0 else 0.0,
                "kv_cache_ratio_sliding_vs_full": round(min(length, window) / max(1, length), 4),
                **layer_info,
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lengths", default="1024,4096,16384,65536", help="Comma-separated sequence lengths")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--global-every", type=int, default=6, help="One global layer every N+1 layers (layer 0 global)")
    parser.add_argument("--layers", type=int, default=0, help="Optional total layer count (e.g. 36 for 3B, 28 for 7B, 70 for MiMo-V2.5-Pro)")
    args = parser.parse_args(argv)
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    print(json.dumps(analyze(lengths, window=args.window, global_every=args.global_every, layers=args.layers), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
