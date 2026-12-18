"""Evaluate a local OpenAI-compatible L2 model on real / grounding datasets.

Unlike ``eval_l2_server.py`` (exact action matching designed for virtual_v2),
this evaluator also reports real-UI metrics needed by the v3 plan:

* click **hit rate** within a pixel tolerance (default 24 px) on real
  screenshots (VideoCUA / desktop trajectories);
* **bbox hit rate** for GroundCUA grounding records (click inside the annotated
  box, plus small margin);
* type accuracy, exact action match, parse rate, latency/TTFT and per-category
  breakdowns.

Example::

    python training/eval_real_l2.py --base-url http://127.0.0.1:8000/v1 \
      --model local-omni --data /path/to/groundcua_v3 --max-records 60 \
      --out training/results/eval_groundcua_v3.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from contextlib import aclosing
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.providers.base import PlanContext, model_frame_size_for_context  # noqa: E402
from openskydive.providers.openai_compat import OpenAICompatProvider  # noqa: E402
from training.action_eval import first_action, norm  # noqa: E402
from training.omni_common import canonical_grounding_record  # noqa: E402


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return round(s[i], 1)


def click_metrics(
    pred: dict[str, Any] | None,
    target: dict[str, Any],
    *,
    bbox: list[float] | None = None,
    tolerance_px: float = 24.0,
    bbox_margin: float = 4.0,
) -> dict[str, bool]:
    """Compute click hit metrics for one prediction."""
    if not isinstance(pred, dict) or pred.get("type") not in {"click", "double_click", "right_click"}:
        return {"click_parsed": False, "hit_tol": False, "bbox_hit": False}
    try:
        px, py = float(pred.get("x")), float(pred.get("y"))
    except (TypeError, ValueError):
        return {"click_parsed": False, "hit_tol": False, "bbox_hit": False}
    if not (math.isfinite(px) and math.isfinite(py)):
        return {"click_parsed": False, "hit_tol": False, "bbox_hit": False}
    try:
        tx, ty = float(target.get("x")), float(target.get("y"))
    except (TypeError, ValueError):
        tx = ty = None
    hit_tol = False
    if tx is not None and ty is not None:
        hit_tol = math.hypot(px - tx, py - ty) <= float(tolerance_px)
    bbox_hit = False
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
            bbox_hit = (x1 - bbox_margin) <= px <= (x2 + bbox_margin) and (y1 - bbox_margin) <= py <= (y2 + bbox_margin)
        except (TypeError, ValueError):
            bbox_hit = False
    return {"click_parsed": True, "hit_tol": hit_tol, "bbox_hit": bbox_hit}


async def main_async(args: argparse.Namespace) -> int:
    data_dir = Path(args.data)
    eval_path = Path(args.eval_file) if args.eval_file else (data_dir / "eval.jsonl")
    records = [canonical_grounding_record(json.loads(l))
               for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    records = [r for r in records if r.get("target_kind", "single") == "single" and (r.get("target") or {}).get("action")]
    if args.max_records:
        records = records[: args.max_records]
    if not records:
        raise ValueError(f"no single-action evaluation records in {eval_path}")
    provider = OpenAICompatProvider(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key or "local",
        timeout=args.timeout,
        compact=(args.format == "compact"),
        training_prompt=(args.format == "json"),
        reuse_connections=True,
    )
    async with aclosing(provider):
        return await _evaluate(args, provider, data_dir, records)


async def _evaluate(args: argparse.Namespace, provider: OpenAICompatProvider, data_dir: Path, records: list[dict[str, Any]]) -> int:
    parsed_ok = 0
    type_ok = 0
    exact = 0
    click_records = 0
    click_parsed = 0
    click_hit = 0
    grounding_records = 0
    grounding_hits = 0
    grounding_clicks = 0
    click_errors: list[float] = []
    nonclick_records = 0
    nonclick_exact = 0
    latencies: list[float] = []
    ttfts: list[float] = []
    by_category: dict[str, dict[str, int]] = {}
    samples: list[dict[str, Any]] = []

    for i, rec in enumerate(records):
        with Image.open(data_dir / rec["image"]) as image:
            screen = image.convert("RGB")
        size = rec.get("screen_size") or screen.size
        sw, sh = int(size[0]), int(size[1])
        prev = None
        if rec.get("prev_image") and not args.drop_prev_image:
            with Image.open(data_dir / rec["prev_image"]) as image:
                prev = image.convert("RGB")
        ctx = PlanContext(
            task=rec.get("task", ""),
            step=int(rec.get("step") or 1),
            screen=screen,
            screen_size=(sw, sh),
            history=list(rec.get("history") or []),
            prev_screen=prev,
        )
        t0 = time.perf_counter()
        chunks: list[str] = []
        ttft = None
        async for chunk in provider.stream_raw(ctx):
            if chunk and ttft is None:
                ttft = (time.perf_counter() - t0) * 1000.0
            chunks.append(chunk)
        raw = "".join(chunks).strip()
        pred = None
        err = ""
        frame = model_frame_size_for_context(ctx)
        try:
            pred = first_action(raw, frame, compact=args.format == "compact", screen=(sw, sh)).to_dict()
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            err = str(exc)
        total = (time.perf_counter() - t0) * 1000.0
        latencies.append(total)
        if ttft is not None:
            ttfts.append(ttft)
        target = (rec.get("target") or {}).get("action") or {}
        cat = str(rec.get("category") or rec.get("source_dataset") or "?")
        stats = by_category.setdefault(cat, {"records": 0, "parsed": 0, "type_ok": 0, "exact": 0, "click_hit": 0, "grounding_hit": 0})
        stats["records"] += 1
        # Unparseable outputs are misses and stay in the appropriate denominator.
        parsed_ok += int(pred is not None)
        stats["parsed"] += int(pred is not None)
        tmatch = pred is not None and pred.get("type") == target.get("type")
        type_ok += int(tmatch)
        stats["type_ok"] += int(tmatch)
        exact_match = pred is not None and norm(pred) == norm(target)
        exact += int(exact_match)
        stats["exact"] += int(exact_match)
        cm = click_metrics(
            pred,
            target,
            bbox=rec.get("bbox"),
            tolerance_px=float(args.tolerance_px),
            bbox_margin=float(args.bbox_margin),
        )
        distance = None
        if target.get("type") in {"click", "double_click", "right_click"}:
            click_records += 1
            click_parsed += int(cm["click_parsed"])
            if cm["click_parsed"]:
                distance = math.hypot(pred["x"] - float(target["x"]), pred["y"] - float(target["y"]))
                click_errors.append(distance)
            click_hit += int(cm["hit_tol"])
            stats["click_hit"] += int(cm["hit_tol"])
            if rec.get("bbox") is not None:
                grounding_records += 1
                grounding_clicks += int(cm["click_parsed"])
                grounding_hits += int(cm["bbox_hit"])
                stats["grounding_hit"] += int(cm["bbox_hit"])
        else:
            nonclick_records += 1
            nonclick_exact += int(exact_match)
        if len(samples) < int(args.max_samples):
            samples.append({
                "id": rec.get("id"),
                "task_id": rec.get("task_id"),
                "platform": rec.get("platform"),
                "image_size": list(screen.size),
                "screen_size": [sw, sh],
                "model_frame_size": list(frame),
                "click_error_px": round(distance, 2) if distance is not None else None,
                "task": rec.get("task"),
                "category": cat,
                "target_action": target,
                "pred_action": pred,
                "error": err[:160] or None,
                "bbox": rec.get("bbox"),
                "exact": exact_match,
                "click_metrics": cm,
                "raw": raw[:300],
                "latency_ms": round(total, 1),
                "ttft_ms": round(ttft, 1) if ttft is not None else None,
            })
        if (i + 1) % 10 == 0 or i + 1 == len(records):
            print(f"record {i+1}/{len(records)} parsed={parsed_ok} type={type_ok} exact={exact} click_hit={click_hit}/{click_records} grounding={grounding_hits}/{grounding_records}", flush=True)

    n = len(records)
    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "format": args.format,
        "data": str(data_dir),
        "records": n,
        "parsed": parsed_ok,
        "parse_failures": n - parsed_ok,
        "parsed_rate": round(parsed_ok / n, 4) if n else 0.0,
        "type_accuracy": round(type_ok / n, 4) if n else 0.0,
        "exact": exact,
        "exact_rate": round(exact / n, 4) if n else 0.0,
        "click_records": click_records,
        "click_parsed": click_parsed,
        "click_error_p50_px": round(statistics.median(click_errors), 2) if click_errors else None,
        "click_error_p95_px": pct(click_errors, 0.95) if click_errors else None,
        "click_hit": click_hit,
        "click_tolerance_px": float(args.tolerance_px),
        "click_hit_rate": round(click_hit / click_records, 4) if click_records else 0.0,
        "grounding_records": grounding_records,
        "grounding_no_valid_click": grounding_records - grounding_clicks,
        "grounding_click_outside_bbox": grounding_clicks - grounding_hits,
        "bbox_margin_px": float(args.bbox_margin),
        "grounding_bbox_hit": grounding_hits,
        "grounding_bbox_hit_rate": round(grounding_hits / grounding_records, 4) if grounding_records else 0.0,
        "nonclick_records": nonclick_records,
        "nonclick_exact_rate": round(nonclick_exact / nonclick_records, 4) if nonclick_records else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p50_latency_ms": pct(latencies, 0.5),
        "p95_latency_ms": pct(latencies, 0.95),
        "avg_ttft_ms": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
        "p50_ttft_ms": pct(ttfts, 0.5),
        "p95_ttft_ms": pct(ttfts, 0.95),
        "by_category": by_category,
        "samples_truncated": len(samples) < n,
        "samples": samples,
        "timestamp": time.time(),
    }
    print("SUMMARY", {k: summary[k] for k in (
        "records", "parsed_rate", "type_accuracy", "exact_rate", "click_records",
        "click_hit_rate", "grounding_bbox_hit_rate", "avg_latency_ms", "p50_latency_ms", "p95_latency_ms",
    )})
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("written", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="local-omni")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--data", required=True)
    parser.add_argument("--eval-file", default="", help="Optional JSONL eval file (image paths still relative to --data)")
    parser.add_argument("--max-records", type=int, default=60)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--drop-prev-image", action="store_true")
    parser.add_argument("--format", choices=["compact", "json"], default="compact")
    parser.add_argument("--tolerance-px", type=float, default=24.0)
    parser.add_argument("--bbox-margin", type=float, default=4.0)
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    if args.max_records < 0 or args.max_samples < 0:
        parser.error("record and sample limits must be non-negative")
    if not all(math.isfinite(v) and v >= 0 for v in (args.bbox_margin, args.tolerance_px)):
        parser.error("pixel margins and tolerances must be finite and non-negative")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
