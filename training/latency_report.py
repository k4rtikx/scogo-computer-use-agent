"""Summarize accuracy + latency from evaluate_omni JSON results, with an L1 microbenchmark.

    python training/latency_report.py \
        training/results/3b_compact_eval.json training/results/3b_compact_videocua.json \
        --out training/results/latency_summary.json

Reports per-file next-action accuracy, p50/p95/prep/gen latency, output tokens,
decode tokens/s, rollout success, and (with --l1-bench, default on) measured
millisecond cost of the L1 streaming diff/watcher and compact parser on a
synthetic 1280x800 frame. Pure CPU / no torch required.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.compact import parse_compact_commands  # noqa: E402
from openskydive.streaming import ScreenDiffDetector, watcher_decision  # noqa: E402
from openskydive.tiers import TierPolicy  # noqa: E402


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
    return round(vals[idx], 2)


def load_summary(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "next_action" not in data and "avg_latency_ms" in data:
        # vLLM HTTP L2 benchmark (eval_l2_server.py) schema.
        return {
            "file": str(path),
            "model": data.get("model"),
            "adapter": None,
            "data": data.get("data"),
            "output_format": data.get("format", "compact") + "+vllm",
            "swa": {},
            "records": data.get("records"),
            "exact": data.get("exact"),
            "exact_rate": data.get("exact_rate"),
            "parsed_rate": data.get("parsed_rate"),
            "avg_latency_ms": data.get("avg_latency_ms"),
            "p50_latency_ms": data.get("p50_latency_ms"),
            "p95_latency_ms": data.get("p95_latency_ms"),
            "avg_prep_ms": data.get("avg_ttft_ms"),
            "avg_gen_ms": None,
            "avg_out_tokens": None,
            "decode_tokens_per_s": None,
            "rollout_tasks": 0,
            "rollout_success_rate": None,
        }
    na = data.get("next_action") or {}
    ro = data.get("rollout") or {}
    out = {
        "file": str(path),
        "model": data.get("model"),
        "adapter": data.get("adapter"),
        "data": data.get("data"),
        "output_format": data.get("output_format", "json"),
        "swa": data.get("swa") or {},
        "records": na.get("records"),
        "exact": na.get("exact"),
        "exact_rate": na.get("exact_rate"),
        "parsed_rate": na.get("parsed_rate"),
        "avg_latency_ms": na.get("avg_latency_ms"),
        "p50_latency_ms": na.get("p50_latency_ms"),
        "p95_latency_ms": na.get("p95_latency_ms"),
        "avg_prep_ms": na.get("avg_prep_ms"),
        "avg_gen_ms": na.get("avg_gen_ms"),
        "avg_out_tokens": na.get("avg_out_tokens"),
        "decode_tokens_per_s": na.get("decode_tokens_per_s"),
        "rollout_tasks": ro.get("tasks", 0),
        "rollout_success_rate": ro.get("task_success_rate"),
    }
    return out


def l1_benchmark(iters: int = 40) -> dict[str, Any]:
    img1 = Image.new("RGB", (1280, 800), (24, 28, 34))
    img2 = img1.copy()
    ImageDraw.Draw(img2).rectangle((500, 300, 620, 360), fill=(230, 230, 230))
    det = ScreenDiffDetector(1280, 800)
    diff_ms: list[float] = []
    for i in range(iters):
        img = img1 if i % 2 == 0 else img2
        t0 = time.perf_counter()
        det.analyze(img)
        diff_ms.append((time.perf_counter() - t0) * 1000.0)

    probs = {"settled": [0.05, 0.95], "dialog": [0.98, 0.02], "loading": [0.97, 0.03]}
    t0 = time.perf_counter()
    for _ in range(500):
        watcher_decision(probs)
    watcher_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

    t0 = time.perf_counter()
    for _ in range(500):
        parse_compact_commands("click 76 124 Notes app icon\ntype hello world\nkey ctrl+s\n", 1280, 800)
    compact_parse_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

    pol = TierPolicy(mode="auto", latency_budget_ms=500)
    t0 = time.perf_counter()
    for _ in range(500):
        pol.choose_action_tier("Open Notes and click OK", step=1, l2_available=True)
    tier_route_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

    return {
        "frame_diff_p50_ms": _pct(diff_ms, 0.5),
        "frame_diff_p95_ms": _pct(diff_ms, 0.95),
        "watcher_policy_ms": round(watcher_ms, 4),
        "compact_parse_ms": round(compact_parse_ms, 4),
        "tier_route_ms": round(tier_route_ms, 4),
        "iters": iters,
        "resolution": [1280, 800],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", help="evaluate_omni JSON result files")
    parser.add_argument("--out", default="", help="Optional JSON summary output path")
    parser.add_argument("--no-l1-bench", action="store_true")
    parser.add_argument("--iters", type=int, default=40)
    args = parser.parse_args(argv)
    rows = [load_summary(Path(p)) for p in args.results if Path(p).exists()]
    l1 = {} if args.no_l1_bench else l1_benchmark(args.iters)
    report = {"evals": rows, "l1": l1}
    for r in rows:
        print(
            f"{Path(r['file']).name:<28} fmt={r['output_format']:<12} exact={r['exact_rate']} parsed={r['parsed_rate']} "
            f"p50={r['p50_latency_ms']}ms p95={r['p95_latency_ms']}ms out_tok={r['avg_out_tokens']} "
            f"tok/s={r['decode_tokens_per_s']} rollout={r['rollout_success_rate']}"
        )
    if l1:
        print("L1 microbenchmark:", json.dumps(l1))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
