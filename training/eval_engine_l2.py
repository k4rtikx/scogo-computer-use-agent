"""End-to-end OpenSkydive AgentEngine benchmark against a local L2 vLLM server.

Runs representative virtual-desktop tasks through the full engine loop:
VirtualRuntime.capture() -> L1 stream metadata -> TieredProvider (L2 local
OpenAI-compatible endpoint with compact prompt + temperature 0) ->
CompactAdapterProvider -> safety tier-1 -> action execution. Reports task
success, per-call latency (observation -> action) and wall time.

    python training/eval_engine_l2.py --base-url http://127.0.0.1:8000/v1 --model local-omni \
        --out training/results/3b_vllm_engine_e2e.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.agent import AgentEngine  # noqa: E402
from openskydive.backends.virtual import VirtualRuntime  # noqa: E402
from openskydive.config import Settings  # noqa: E402
from openskydive.store import Store  # noqa: E402

TASKS = [
    ("Write a note: OpenSkydive runs real-time computer-use tasks locally.", "notes", "OpenSkydive runs real-time computer-use tasks locally."),
    ("Take a note: Meet the team at nine thirty in the morning.", "notes", "Meet the team at nine thirty in the morning."),
    ("Send a message: The new onboarding video is uploaded.", "message", "The new onboarding video is uploaded."),
    ("在笔记里写下：实时响应和随时打断是最重要的体验。", "notes", "实时响应和随时打断是最重要的体验。"),
]


async def run_task(task: str, kind: str, expected: str, base_url: str, model: str, max_steps: int, fmt: str = "compact") -> dict:
    settings = Settings(
        provider="openai",
        tier_mode="L1",  # force local L2 (no L3 escalation/external key needed)
        l2_base_url=base_url,
        l2_model=model,
        l2_format=fmt,
        tier_latency_budget_ms=500,
        monitor="off",
        stream_actions=True,
        temporal_context=True,
        step_delay_ms=0,
        cursor_speed=0,
        max_steps=max_steps,
    )
    runtime = VirtualRuntime()
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    store = Store(tmp.name)
    events: list[dict] = []

    async def broadcaster(ev: dict) -> None:
        events.append(ev)

    engine = AgentEngine(settings, runtime, store, broadcaster=broadcaster)
    captures: list[float] = []
    orig_capture = runtime.capture

    async def timed_capture():
        t = time.perf_counter()
        frame = await orig_capture()
        captures.append((time.perf_counter() - t) * 1000.0)
        return frame

    runtime.capture = timed_capture
    t0 = time.perf_counter()
    out = await engine.run_task(task)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    steps: list[float] = []
    last_obs: float | None = None
    for ev in events:
        if ev["type"] == "observation":
            last_obs = ev["ts"] * 1000.0
        elif ev["type"] == "action" and last_obs is not None:
            steps.append((ev["ts"] * 1000.0) - last_obs)
            last_obs = None
    if kind == "notes":
        ok = runtime.desktop.notes_text == expected
    elif kind == "message":
        ok = bool(runtime.desktop.messages) and runtime.desktop.messages[-1] == expected
    else:
        ok = False
    dec = getattr(engine._provider, "last_decision", None)
    tiers = [e["data"] for e in events if e["type"] == "tier"]
    try:
        store.close()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    return {
        "task": task,
        "status": out.get("status"),
        "steps": out.get("steps"),
        "success": ok,
        "wall_ms": round(wall_ms, 1),
        "per_call_ms": [round(x, 1) for x in steps],
        "avg_call_ms": round(sum(steps) / len(steps), 1) if steps else None,
        "max_call_ms": round(max(steps), 1) if steps else None,
        "avg_capture_ms": round(sum(captures) / len(captures), 1) if captures else None,
        "tier_plan": tiers[0].get("tier") if tiers else None,
        "last_used_tier": (dec or {}).get("used_tier"),
        "last_total_ms": (dec or {}).get("total_ms"),
        "notes": runtime.desktop.notes_text[:80] if kind == "notes" else None,
        "message": runtime.desktop.messages[-1][:80] if runtime.desktop.messages else None,
    }


async def main_async(args: argparse.Namespace) -> int:
    results = []
    for task, kind, expected in TASKS:
        res = await run_task(task, kind, expected, args.base_url, args.model, args.max_steps, args.format)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print("written", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="local-omni")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--format", choices=["compact", "json"], default="compact")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
