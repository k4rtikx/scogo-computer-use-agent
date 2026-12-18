"""Live accuracy + latency benchmark for the SGLang + Qwen3-VL baseline.

Evaluates real single-action records (ScreenSpot / GroundCUA / VideoCUA schema
with ``eval.jsonl`` + images) through the *same* ``SGLangRealtimeAdapter`` used
by the gateway (JSON/compact prompt, norm1000 coordinate contract, early abort,
constrained decoding). Reports click hit rate (<=24 px), bbox hit rate,
exact-action rate, parse rate, first-action latency and total latency.

Example (inside WSL/Linux or Windows where SGLang is reachable):

    python training/bench_sglang_live.py \
      --base-url http://127.0.0.1:30000/v1 --model local-omni \
      --format json --coord-space norm1000 \
      --data training/data/screenspot_sample --max-records 50 \
      --out training/results/sglang_qwen3vl_baseline.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.gateway.adapters import SessionConfig, TurnRequest  # noqa: E402
from openskydive.gateway.sglang_realtime import SGLangRealtimeAdapter  # noqa: E402
from openskydive.protocol import (  # noqa: E402
    action_norm1000_to_pixel,
    encode_frame_message,
    validate_frame_message,
)
from training.action_eval import norm  # noqa: E402


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return round(s[i], 2)


def click_scores(
    pred: dict[str, Any] | None,
    target: dict[str, Any],
    *,
    bbox: list[float] | None = None,
    tolerance_px: float = 24.0,
    bbox_margin: float = 4.0,
) -> dict[str, bool]:
    if not isinstance(pred, dict) or pred.get("type") not in {"click", "double_click", "right_click"}:
        return {"click_parsed": False, "hit_tol": False, "bbox_hit": False}
    try:
        px, py = float(pred.get("x")), float(pred.get("y"))
    except (TypeError, ValueError):
        return {"click_parsed": False, "hit_tol": False, "bbox_hit": False}
    if not (math.isfinite(px) and math.isfinite(py)):
        return {"click_parsed": False, "hit_tol": False, "bbox_hit": False}
    hit_tol = False
    try:
        tx, ty = float(target.get("x")), float(target.get("y"))
        hit_tol = math.hypot(px - tx, py - ty) <= float(tolerance_px)
    except (TypeError, ValueError):
        pass
    bbox_hit = False
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
            bbox_hit = (x1 - bbox_margin) <= px <= (x2 + bbox_margin) and (y1 - bbox_margin) <= py <= (y2 + bbox_margin)
        except (TypeError, ValueError):
            bbox_hit = False
    return {"click_parsed": True, "hit_tol": hit_tol, "bbox_hit": bbox_hit}


def load_records(data_dir: Path, eval_file: str, max_records: int) -> list[dict[str, Any]]:
    eval_path = Path(eval_file) if eval_file else (data_dir / "eval.jsonl")
    records = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [
        r
        for r in records
        if r.get("target_kind", "single") == "single" and (r.get("target") or {}).get("action")
    ]
    if max_records:
        records = records[:max_records]
    return records


async def run_live_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(args.data)
    records = load_records(data_dir, args.eval_file, args.max_records)
    if not records:
        raise ValueError(f"no single-action evaluation records in {args.eval_file or data_dir / 'eval.jsonl'}")
    adapter = SGLangRealtimeAdapter(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key or "local",
        format=args.format,
        kv_mode=args.kv_mode,
        coord_space=args.coord_space,
        constrained=args.constrained,
        json_max_tokens=args.max_tokens,
        early_abort_json=not args.no_early_abort,
        timeout=float(args.timeout),
    )
    model_info: dict[str, Any] = {}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=min(float(args.timeout), 5.0))) as http:
            parsed = args.base_url.rstrip("/")
            root = parsed[:-3] if parsed.endswith("/v1") else parsed
            async with http.get(root + "/get_model_info") as resp:
                if resp.status == 200:
                    raw = await resp.json(content_type=None)
                    if isinstance(raw, dict):
                        model_info = raw
    except Exception:  # noqa: BLE001
        pass

    def _build_frame(rec: dict[str, Any], session_id: str):
        with Image.open(data_dir / rec["image"]) as image:
            screen = image.convert("RGB")
        size = rec.get("screen_size") or screen.size
        sw, sh = int(size[0]), int(size[1])
        msg, _ = encode_frame_message(
            screen,
            session_id=session_id,
            frame_seq=1,
            screen_size=(sw, sh),
            max_width=min(1280, int(adapter.capabilities().max_frame_width)),
            quality=int(args.jpeg_quality),
        )
        return screen, (sw, sh), validate_frame_message(msg, expected_session_id=session_id)

    warmup_latencies: list[float] = []
    for w in range(max(0, int(getattr(args, "warmup", 0) or 0))):
        if not records:
            break
        rec0 = records[0]
        sid0 = f"warmup_{w}"
        _, _, wframe = _build_frame(rec0, sid0)
        wsess = await adapter.open(SessionConfig(session_id=sid0, mode="step", task=str(rec0.get("task") or "")))
        try:
            wt0 = time.perf_counter()
            _ = [
                ev
                async for ev in wsess.infer(
                    TurnRequest(session_id=sid0, turn_id=f"warm_{w}", obs_seq=1, step=1, frame=wframe, include_prev=False)
                )
            ]
            warmup_latencies.append((time.perf_counter() - wt0) * 1000.0)
        finally:
            await wsess.close()
    if warmup_latencies:
        print(f"warmup requests: {len(warmup_latencies)}, p50={pct(warmup_latencies, 0.5)} ms", flush=True)

    latencies: list[float] = []
    first_action_latencies: list[float] = []
    parsed_ok = type_ok = exact = 0
    click_records = click_parsed = click_hit = 0
    grounding_records = grounding_hits = 0
    click_errors: list[float] = []
    samples: list[dict[str, Any]] = []
    resolved_coord: str | None = None
    resolved_fmt: str | None = None

    for idx, rec in enumerate(records):
        screen, (sw, sh), frame = _build_frame(rec, f"live_{idx}")
        session_id = f"live_{idx}"
        cfg = SessionConfig(session_id=session_id, mode="step", task=str(rec.get("task") or ""), instructions="")
        sess = await adapter.open(cfg)
        t0 = time.perf_counter()
        first_action_ms: float | None = None
        actions: list[dict[str, Any]] = []
        error_text = ""
        try:
            async for ev in sess.infer(
                TurnRequest(
                    session_id=session_id,
                    turn_id=f"t_{idx}",
                    obs_seq=1,
                    step=1,
                    frame=frame,
                    include_prev=False,
                    history=list(rec.get("history") or []),
                )
            ):
                if ev.kind == "action":
                    if first_action_ms is None:
                        first_action_ms = (time.perf_counter() - t0) * 1000.0
                    actions.append(ev.data.get("action") or {})
                elif ev.kind == "error":
                    error_text = str(ev.data.get("message") or ev.data.get("error") or "")
        finally:
            resolved_coord = getattr(sess, "_resolved_coord_space", None) or resolved_coord
            resolved_fmt = getattr(sess, "fmt", None) or resolved_fmt
            await sess.close()
        total_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(total_ms)
        if first_action_ms is not None:
            first_action_latencies.append(first_action_ms)

        pred: dict[str, Any] | None = None
        if actions:
            try:
                pixel_action = action_norm1000_to_pixel(actions[0], sw, sh)
                pred = pixel_action.to_dict()
            except Exception as exc:  # noqa: BLE001
                error_text = error_text or str(exc)
        target = (rec.get("target") or {}).get("action") or {}
        cat = str(rec.get("category") or rec.get("source_dataset") or "?")
        parsed_ok += int(pred is not None)
        tmatch = pred is not None and pred.get("type") == target.get("type")
        type_ok += int(tmatch)
        exact_match = pred is not None and norm(pred) == norm(target)
        exact += int(exact_match)
        cm = click_scores(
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
            if cm["click_parsed"] and pred is not None:
                distance = math.hypot(pred["x"] - float(target["x"]), pred["y"] - float(target["y"]))
                click_errors.append(distance)
            click_hit += int(cm["hit_tol"])
            if rec.get("bbox") is not None:
                grounding_records += 1
                grounding_hits += int(cm["bbox_hit"])
        if len(samples) < int(args.max_samples):
            samples.append(
                {
                    "id": rec.get("id"),
                    "category": cat,
                    "task": rec.get("task"),
                    "screen_size": [sw, sh],
                    "frame_size": [frame.width, frame.height],
                    "target_action": target,
                    "pred_action": pred,
                    "raw_action_norm1000": actions[0] if actions else None,
                    "exact": exact_match,
                    "click_metrics": cm,
                    "click_error_px": round(distance, 2) if distance is not None else None,
                    "latency_ms": round(total_ms, 1),
                    "first_action_ms": round(first_action_ms, 1) if first_action_ms is not None else None,
                    "error": error_text[:200] or None,
                }
            )
        if (idx + 1) % 10 == 0 or idx + 1 == len(records):
            print(
                f"record {idx+1}/{len(records)} parsed={parsed_ok} exact={exact} "
                f"click_hit={click_hit}/{click_records} grounding={grounding_hits}/{grounding_records}",
                flush=True,
            )

    n = len(records)
    summary: dict[str, Any] = {
        "base_url": args.base_url,
        "model": args.model,
        "format": args.format,
        "resolved_format": resolved_fmt,
        "coord_space_arg": args.coord_space,
        "resolved_coord_space": resolved_coord,
        "model_info": {k: model_info.get(k) for k in ("model_path", "model_type", "architectures", "has_audio_understanding") if k in model_info},
        "data": str(data_dir),
        "records": n,
        "parsed": parsed_ok,
        "parsed_rate": round(parsed_ok / n, 4) if n else 0.0,
        "type_accuracy": round(type_ok / n, 4) if n else 0.0,
        "exact": exact,
        "exact_rate": round(exact / n, 4) if n else 0.0,
        "click_records": click_records,
        "click_parsed": click_parsed,
        "click_hit": click_hit,
        "click_hit_rate": round(click_hit / click_records, 4) if click_records else 0.0,
        "click_error_p50_px": round(statistics.median(click_errors), 2) if click_errors else None,
        "click_error_p95_px": pct(click_errors, 0.95) if click_errors else None,
        "grounding_records": grounding_records,
        "grounding_bbox_hit": grounding_hits,
        "grounding_bbox_hit_rate": round(grounding_hits / grounding_records, 4) if grounding_records else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else None,
        "p50_latency_ms": pct(latencies, 0.5),
        "p95_latency_ms": pct(latencies, 0.95),
        "avg_first_action_ms": round(statistics.mean(first_action_latencies), 1) if first_action_latencies else None,
        "p50_first_action_ms": pct(first_action_latencies, 0.5),
        "p95_first_action_ms": pct(first_action_latencies, 0.95),
        "max_tokens": args.max_tokens,
        "constrained": args.constrained,
        "early_abort_json": not args.no_early_abort,
        "warmup": {"requests": len(warmup_latencies), "latency_ms": round(statistics.mean(warmup_latencies), 1) if warmup_latencies else None},
        "samples": samples,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="local-omni")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--data", required=True)
    parser.add_argument("--eval-file", default="")
    parser.add_argument("--max-records", type=int, default=50)
    parser.add_argument("--format", choices=["json", "compact"], default="json")
    parser.add_argument("--coord-space", choices=["auto", "norm1000", "pixels"], default="auto")
    parser.add_argument("--kv-mode", choices=["auto", "stateful", "single"], default="auto")
    parser.add_argument("--constrained", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--jpeg-quality", type=int, default=72)
    parser.add_argument("--tolerance-px", type=float, default=24.0)
    parser.add_argument("--bbox-margin", type=float, default=4.0)
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1, help="Warmup inference requests before measuring (default 1)")
    parser.add_argument("--no-early-abort", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    constrained = {"auto": None, "on": True, "off": False}[args.constrained]
    setattr(args, "constrained", constrained)
    summary = asyncio.run(run_live_benchmark(args))
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
