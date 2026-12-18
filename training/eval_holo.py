"""Benchmark the local Holo locator on saved GroundCUA or ScreenSpot records.

Input is an OpenSkydive JSONL with screenshot paths, screen_size, task and
bbox. No planner, screen capture, desktop actions or network access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openskydive.holo_grounding import HoloLocator, location_pixels
from training.omni_common import canonical_grounding_record


def _target(record: dict[str, Any]) -> str:
    # The reference label, action and bbox must never reach the model.
    task = str(record.get("task") or record.get("instruction") or "").strip()
    if record.get("source") == "groundcua":
        task = re.sub(r"^Click\s+", "", task).removesuffix(".").strip()
    if not task or len(task) > 1024:
        raise ValueError(f"missing or overlong target for {record.get('id')!r}")
    return task


def _sample(
    locator: HoloLocator, root: Path, record: dict[str, Any], warmup: bool
) -> tuple[dict[str, Any], float | None]:
    rec = canonical_grounding_record(record)
    target = _target(rec)
    path = (root / rec["image"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("image path must stay inside the data directory")
    with Image.open(path) as im:
        w, h = im.size
        if [w, h] != list(rec["screen_size"]):
            raise ValueError(f"screen_size does not match image {rec['image']}")
        box = rec.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"expected a bounding box for {rec.get('id')!r}")
        x1, y1, x2, y2 = map(float, box)
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"invalid bounding box for {rec.get('id')!r}")
        image = im.convert("RGB")

    def run() -> tuple[tuple[int, int] | None, float]:
        start = time.perf_counter()
        norm = locator.locate(image, target)
        point = location_pixels(norm, image.size) if norm is not None else None
        return point, (time.perf_counter() - start) * 1000

    cold_ms = run()[1] if warmup else None
    point, latency = run()

    def hit(margin: int) -> bool:
        if point is None:
            return False
        x, y = point
        return x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin

    return {
        "id": rec["id"], "image": rec["image"], "target": target,
        "platform": rec.get("platform"), "element_type": rec.get("element_type"),
        "screen_size": [w, h], "box_px": box, "pred_point_px": point,
        "prefill_graph": locator.last_prefill_graph,
        "decoder": locator.last_decoder or "none", "latency_ms": latency,
        "strict_bbox_hit": hit(0), "bbox_hit": hit(4),
    }, cold_ms


def evaluate(
    locator: HoloLocator, data: Path, records: list[dict[str, Any]], budget_ms: float
) -> dict[str, Any]:
    if not records or not math.isfinite(budget_ms) or budget_ms <= 0:
        raise ValueError("expected a non-empty evaluation and a positive finite time budget")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate evaluation id")
    samples = []
    root = data.resolve()
    cold_ms = None
    for i, rec in enumerate(records):
        row, cold = _sample(locator, root, rec, i == 0)
        if cold is not None:
            cold_ms = cold
        samples.append(row)
        if (i + 1) % 50 == 0:
            print(f"processed {i + 1}/{len(records)}", file=sys.stderr, flush=True)
    n = len(samples)
    times = sorted(s["latency_ms"] for s in samples)
    hits = sum(s["strict_bbox_hit"] for s in samples)
    timely = sum(s["strict_bbox_hit"] and s["latency_ms"] <= budget_ms for s in samples)
    return {
        "records": n, "images": len({s["image"] for s in samples}),
        "prefill_graph_records": sum(s["prefill_graph"] for s in samples),
        "decoder_counts": dict(Counter(s["decoder"] for s in samples)),
        "valid_points": sum(s["pred_point_px"] is not None for s in samples),
        "strict_bbox_hit": hits, "strict_bbox_hit_rate": hits / n,
        "bbox_margin_px": 4, "bbox_hit": sum(s["bbox_hit"] for s in samples),
        "budget_ms": budget_ms, "strict_within_budget": timely,
        "strict_within_budget_rate": timely / n, "cold_ms": cold_ms,
        "p50_ms": statistics.median(times), "p95_ms": times[math.ceil(.95 * n) - 1],
        "samples": samples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Holo checkpoint directory")
    parser.add_argument("--data", type=Path, required=True, help="Root for screenshot paths")
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Save per-example predictions to a new JSON file")
    decoding = parser.add_mutually_exclusive_group()
    decoding.add_argument("--no-graph", action="store_true", help="Use Transformers generate")
    decoding.add_argument("--offload-embeddings", action="store_true", help="Keep the tied Holo vocabulary on CPU")
    parser.add_argument("--prefill-graph", action="store_true", help="Capture language prefill for Holo 0.8B")
    parser.add_argument("--max-records", type=int, default=0, help="0 means all")
    parser.add_argument("--budget-ms", type=float, default=500)
    args = parser.parse_args(argv)
    if args.no_graph and args.prefill_graph:
        parser.error("--prefill-graph requires graph decoding")
    if args.max_records < 0:
        parser.error("--max-records must be non-negative")
    if args.out and args.out.exists():
        parser.error("--out must be a new file")
    payload = args.eval_file.read_bytes()
    records = [json.loads(line) for line in payload.splitlines() if line.strip()]
    locator = HoloLocator(
        str(args.model), use_graph=not args.no_graph, offload_embeddings=args.offload_embeddings,
        prefill_graph=args.prefill_graph,
    )
    summary = evaluate(locator, args.data, records[:args.max_records or None], args.budget_ms)
    import torch
    import transformers

    summary.update(
        model=args.model.name, eval_sha256=hashlib.sha256(payload).hexdigest(),
        graph_requested=not args.no_graph, gpu=torch.cuda.get_device_name(),
        prefill_graph_requested=args.prefill_graph,
        offload_embeddings_requested=args.offload_embeddings,
        embeddings_offloaded=locator.embeddings_offloaded,
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
        torch_version=torch.__version__, transformers_version=transformers.__version__,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
