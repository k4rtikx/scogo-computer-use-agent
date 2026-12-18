"""Benchmark a local OpenAI-compatible L2 server (e.g. vLLM) on held-out records.

Measures true HTTP end-to-end latency for the compact L2 path: request build
(image/prev-image/task/history) -> local server streaming -> compact parse ->
action comparison. Also measures time-to-first-chunk (TTFT) and total time.

    python training/eval_l2_server.py --base-url http://127.0.0.1:8000/v1 --model local-omni \
        --data training/data/virtual_v2 --max-records 24 --out training/results/3b_vllm_eval.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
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


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return round(s[i], 1)


async def main_async(args: argparse.Namespace) -> int:
    data_dir = Path(args.data)
    records = [json.loads(l) for l in (data_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    records = [r for r in records if r.get("target_kind", "single") == "single" and (r.get("target") or {}).get("action")]
    if args.max_records:
        records = records[: args.max_records]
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


async def _evaluate(
    args: argparse.Namespace, provider: OpenAICompatProvider, data_dir: Path, records: list[dict[str, Any]]
) -> int:
    exact = 0
    parsed_ok = 0
    latencies: list[float] = []
    ttfts: list[float] = []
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
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000.0
            chunks.append(chunk)
        t_req = (time.perf_counter() - t0) * 1000.0
        raw = "".join(chunks).strip()
        t_parse0 = time.perf_counter()
        pred = None
        err = ""
        try:
            frame = model_frame_size_for_context(ctx)
            pred = first_action(raw, frame, compact=args.format == "compact", screen=(sw, sh)).to_dict()
            t_parse = (time.perf_counter() - t_parse0) * 1000.0
            total = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:  # noqa: BLE001
            t_parse = 0.0
            total = (time.perf_counter() - t0) * 1000.0
            err = str(exc)
        latencies.append(total)
        if ttft is not None:
            ttfts.append(ttft)
        if pred is None:
            ok = False
        else:
            parsed_ok += 1
            ok = norm(pred) == norm((rec.get("target") or {}).get("action") or {})
        exact += int(ok)
        if len(samples) < 12:
            samples.append(
                {
                    "id": rec.get("id"),
                    "target_action": (rec.get("target") or {}).get("action"),
                    "pred_action": pred,
                    "raw": raw[:300],
                    "exact": ok,
                    "error": err[:160],
                    "latency_ms": round(total, 1),
                    "request_ms": round(t_req, 1),
                    "ttft_ms": round(ttft, 1) if ttft is not None else None,
                    "parse_ms": round(t_parse, 2),
                }
            )
        if (i + 1) % 5 == 0 or i + 1 == len(records):
            print(f"record {i+1}/{len(records)} exact={exact} parsed={parsed_ok} avg={sum(latencies)/len(latencies):.0f}ms", flush=True)
    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "format": args.format,
        "data": str(data_dir),
        "records": len(records),
        "exact": exact,
        "exact_rate": round(exact / len(records), 4) if records else 0.0,
        "parsed_rate": round(parsed_ok / len(records), 4) if records else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p50_latency_ms": pct(latencies, 0.5),
        "p95_latency_ms": pct(latencies, 0.95),
        "avg_ttft_ms": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
        "p50_ttft_ms": pct(ttfts, 0.5),
        "p95_ttft_ms": pct(ttfts, 0.95),
        "samples": samples,
        "timestamp": time.time(),
    }
    print("SUMMARY", {k: summary[k] for k in ("records", "exact_rate", "parsed_rate", "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "avg_ttft_ms", "p50_ttft_ms", "p95_ttft_ms")})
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
    parser.add_argument("--data", default=str(REPO_ROOT / "training" / "data" / "virtual_v2"))
    parser.add_argument("--max-records", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--drop-prev-image", action="store_true")
    parser.add_argument("--out", default="")
    parser.add_argument("--format", choices=["compact", "json"], default="compact")
    args = parser.parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
