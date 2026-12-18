"""Offline microbenchmarks for the SGLang + Qwen3-VL + SenseVoice baseline optimizations.

Runs entirely on CPU without a GPU/SGLang server, using local aiohttp fake
servers for the SGLang SSE endpoint and the gateway WebSocket endpoint:

    python training/bench_baseline_optimizations.py --out benchmarks/baseline_optimizations.json

Measured items:
1. Grounding crop encoding: PNG (old) vs JPEG q85 (new), time + payload bytes.
2. Fuzzy UIA/OCR anchor lookup latency vs exact anchor.
3. SGLang JSON early-abort: fake SSE stream with trailing tokens, old vs new.
4. GatewayClient persistent connection reuse: per-task connect/session overhead.
5. Gateway outbound event queue: slow-socket enqueue latency vs direct-await.
6. Real-desktop UI settle gate: simulated 12ms capture + settle vs fixed delay.
7. SenseVoice endpointing defaults: old 720/500ms vs new 450/330ms + partial/semantic.
8. Existing L1 diff/watcher/compact-parse microbenchmark (via latency_report).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from openskydive.agent import AgentEngine  # noqa: E402
from openskydive.backends.base import ActionResult, Runtime  # noqa: E402
from openskydive.config import Settings  # noqa: E402
from openskydive.gateway import AdapterRegistry, SGLangRealtimeAdapter, build_default_registry, create_gateway_app  # noqa: E402
from openskydive.gateway.adapters import SessionConfig, StepProviderAdapter, TurnRequest  # noqa: E402
from openskydive.gateway.server import GatewaySessionState  # noqa: E402
from openskydive.grounding import (  # noqa: E402
    GroundingRefiner,
    _encode_grounder_image_b64,
    _encode_png_b64,
    compute_zoom_crop,
    find_fuzzy_anchor,
    find_local_anchor,
)
from openskydive.local_commands import LocalCommandRouter  # noqa: E402
from openskydive.gateway.streaming_asr import SenseVoiceVadSession  # noqa: E402
from openskydive.protocol import encode_frame_message, validate_frame_message  # noqa: E402
from openskydive.providers.mock import MockProvider  # noqa: E402
from openskydive.store import Store  # noqa: E402
from training.latency_report import l1_benchmark  # noqa: E402


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
    return round(vals[idx], 3)


def _ms(values: list[float]) -> dict[str, float]:
    return {
        "p50_ms": _pct(values, 0.5),
        "p95_ms": _pct(values, 0.95),
        "mean_ms": round(statistics.mean(values), 3) if values else 0.0,
        "min_ms": round(min(values), 3) if values else 0.0,
        "max_ms": round(max(values), 3) if values else 0.0,
    }


def _make_frame(session_id: str, seq: int) -> Any:
    img = Image.new("RGB", (1280, 800), color=(20, 30, 40))
    msg, _ = encode_frame_message(img, session_id=session_id, frame_seq=seq, screen_size=(1280, 800))
    return validate_frame_message(msg, expected_session_id=session_id)


def _sse_line(content: str | None = None, usage: dict[str, int] | None = None) -> bytes:
    payload: dict[str, Any] = {"id": "chatcmpl-bench", "object": "chat.completion.chunk"}
    if content is not None:
        payload["choices"] = [{"index": 0, "delta": {"content": content}, "finish_reason": None}]
    else:
        payload["choices"] = []
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


# 1. Grounding crop encoding --------------------------------------------------
def bench_grounding_encoding(iters: int = 12) -> dict[str, Any]:
    # Realistic UI-like crop: smooth background + texture/noise + buttons/text.
    from PIL import ImageChops

    base = Image.linear_gradient("L").resize((1920, 1080)).convert("RGB")
    noise = Image.effect_noise((1920, 1080), 24).convert("RGB")
    screen = ImageChops.add(base, ImageChops.multiply(noise, Image.new("RGB", (1920, 1080), (60, 70, 90))))
    draw = ImageDraw.Draw(screen)
    for i in range(12):
        x = 60 + i * 140
        draw.rectangle((x, 120, x + 110, 170), fill=(220, 224, 230))
        draw.text((x + 8, 136), f"Button {i}", fill=(10, 10, 10))
    for i in range(40):
        draw.line((40, 220 + i * 18, 1860, 220 + i * 18), fill=(50 + i * 3, 80, 120), width=1)
    crop_box = compute_zoom_crop((1920, 1080), (960, 540))
    crop = screen.crop(crop_box)
    png_ms: list[float] = []
    jpg_ms: list[float] = []
    png_bytes = jpg_bytes = 0
    for _ in range(iters):
        t0 = time.perf_counter()
        png_b64 = _encode_png_b64(crop)
        png_ms.append((time.perf_counter() - t0) * 1000.0)
        png_bytes = len(png_b64)
        t0 = time.perf_counter()
        _mime, jpg_b64 = _encode_grounder_image_b64(crop)
        jpg_ms.append((time.perf_counter() - t0) * 1000.0)
        jpg_bytes = len(jpg_b64)
    png = _ms(png_ms)
    jpg = _ms(jpg_ms)
    return {
        "crop_box": crop_box,
        "crop_size": list(crop.size),
        "png": {**png, "b64_bytes": png_bytes},
        "jpeg_q85": {**jpg, "b64_bytes": jpg_bytes},
        "faster_x": round(png["p50_ms"] / max(0.001, jpg["p50_ms"]), 2),
        "payload_ratio": round(jpg_bytes / max(1, png_bytes), 3),
    }


# 2. Fuzzy UIA/OCR anchor -----------------------------------------------------
def bench_fuzzy_anchor(iters: int = 500) -> dict[str, Any]:
    elements = []
    for i in range(80):
        elements.append({"label": f"Toolbar action {i}", "box": [20 + i * 15, 20, 60 + i * 15, 50]})
    elements.append({"label": "Send message", "box": [1100, 700, 1180, 740]})
    meta = {"elements": elements}
    exact_ms: list[float] = []
    fuzzy_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        exact = find_local_anchor("Send message", meta)
        exact_ms.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        fuzzy = find_fuzzy_anchor("the Send message button", meta, near_xy=(1120, 710))
        fuzzy_ms.append((time.perf_counter() - t0) * 1000.0)
        assert exact == (1140, 720) and fuzzy == (1140, 720)
    return {
        "elements": len(elements),
        "exact_anchor": _ms(exact_ms),
        "fuzzy_anchor": _ms(fuzzy_ms),
    }


# 3. SGLang JSON early abort --------------------------------------------------
def bench_sglang_early_abort(trailing_delay_s: float = 0.6, runs: int = 3) -> dict[str, Any]:
    async def scenario() -> dict[str, Any]:
        async def handle_chat(request: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(
                _sse_line(
                    json.dumps(
                        {
                            "thought": "Click the button",
                            "message": "",
                            "action": {"type": "click", "x": 500, "y": 500, "label": "Center button"},
                        }
                    )
                )
            )
            try:
                await asyncio.sleep(trailing_delay_s)
                await resp.write(_sse_line("trailing tokens after closing brace"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
            except Exception:  # noqa: BLE001
                pass
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        results: dict[str, list[float]] = {}
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base_url = f"http://127.0.0.1:{port}/v1"
        try:
            for early in (False, True):
                lat: list[float] = []
                adapter = SGLangRealtimeAdapter(
                    model="qwen3-vl",
                    base_url=base_url,
                    format="json",
                    coord_space="norm1000",
                    early_abort_json=early,
                )
                for idx in range(runs):
                    sess = await adapter.open(SessionConfig(session_id=f"s_{early}_{idx}", task="Click center"))
                    frame = _make_frame(f"s_{early}_{idx}", 1)
                    t0 = time.perf_counter()
                    evs = [
                        e
                        async for e in sess.infer(
                            TurnRequest(session_id=sess.cfg.session_id, turn_id=f"t{idx}", obs_seq=1, step=1, frame=frame)
                        )
                    ]
                    lat.append((time.perf_counter() - t0) * 1000.0)
                    assert any(e.kind == "action" and e.data["action"]["type"] == "click" for e in evs)
                    await sess.close()
                results["early_abort" if early else "wait_full_stream"] = lat
        finally:
            await runner.cleanup()
        return {
            "trailing_delay_ms": round(trailing_delay_s * 1000.0, 1),
            "wait_full_stream": _ms(results["wait_full_stream"]),
            "early_abort": _ms(results["early_abort"]),
            "saved_ms_mean": round(
                statistics.mean(results["wait_full_stream"]) - statistics.mean(results["early_abort"]), 1
            ),
        }

    return asyncio.run(scenario())


# 4. GatewayClient reuse ------------------------------------------------------
def bench_gateway_client_reuse(tasks: int = 8) -> dict[str, Any]:
    from openskydive.client.gateway_client import GatewayClient
    from openskydive.gateway.adapters import AdapterRegistry

    async def scenario() -> dict[str, Any]:
        reg = AdapterRegistry()
        reg.register(StepProviderAdapter(route="mock-step", provider_factory=MockProvider, profiles=("auto",)))
        gw_app = create_gateway_app(Settings(), registry=reg)
        runner = web.AppRunner(gw_app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        url = f"ws://127.0.0.1:{port}/gateway/v1/ws"
        try:
            # Baseline: a fresh GatewayClient (TCP/WS handshake + hello + session.create) per task.
            fresh_times: list[float] = []
            for i in range(tasks):
                c = GatewayClient(url)
                t0 = time.perf_counter()
                await c.connect()
                await c.create_session(task=f"task {i}")
                fresh_times.append((time.perf_counter() - t0) * 1000.0)
                await c.close()

            # New: connect once, reuse the WebSocket/HTTP pool across sessions.
            reused_times: list[float] = []
            c = GatewayClient(url)
            await c.connect()
            try:
                for i in range(tasks):
                    t0 = time.perf_counter()
                    await c.create_session(task=f"task {i}")
                    reused_times.append((time.perf_counter() - t0) * 1000.0)
                    await c.close_session()
            finally:
                await c.close()
        finally:
            await runner.cleanup()
        fresh = _ms(fresh_times)
        reused = _ms(reused_times)
        return {
            "tasks": tasks,
            "fresh_client_per_task": fresh,
            "reused_client_across_tasks": reused,
            "saved_ms_within_session": round(fresh["p50_ms"] - reused["p50_ms"], 2),
        }

    return asyncio.run(scenario())


# 5. Gateway outbound queue ---------------------------------------------------
def bench_gateway_event_queue(events: int = 20, send_delay_s: float = 0.05) -> dict[str, Any]:
    async def scenario() -> dict[str, Any]:
        class SlowWS:
            closed = False

            async def send_str(self, _text: str) -> None:
                await asyncio.sleep(send_delay_s)

        state = GatewaySessionState(
            session_id="s_bench",
            mode="step",
            task="t",
            instructions="",
            profile="auto",
            requirements={},
            metadata={},
            route="r",
            candidates=[],
            owner_principal="p",
        )
        state.ws = SlowWS()  # type: ignore[assignment]
        t0 = time.perf_counter()
        for i in range(events):
            await state.emit_event({"type": "thought", "text": f"e{i}"}, window_s=60.0)
        enqueue_ms = (time.perf_counter() - t0) * 1000.0
        if state.out_queue is not None:
            await state.out_queue.put(None)
            if state.writer_task is not None:
                await asyncio.wait_for(state.writer_task, timeout=10.0)
        direct_await_ms = events * send_delay_s * 1000.0
        return {
            "events": events,
            "per_event_send_delay_ms": round(send_delay_s * 1000.0, 1),
            "direct_await_processing_ms": round(direct_await_ms, 1),
            "queued_enqueue_total_ms": round(enqueue_ms, 2),
            "adapter_blocking_reduction": round(direct_await_ms / max(0.01, enqueue_ms), 1),
        }

    return asyncio.run(scenario())


# 6. Real-desktop UI settle ---------------------------------------------------
class _BenchRuntime(Runtime):
    mode = "real"

    def __init__(self, capture_delay_s: float = 0.012) -> None:
        self._size = (1280, 800)
        self.capture_delay_s = capture_delay_s
        self._frame = Image.new("RGB", self._size, (240, 240, 245))

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    async def capture(self) -> Image.Image:
        await asyncio.sleep(self.capture_delay_s)
        return self._frame.copy()

    async def execute(self, action: Any, **kwargs: Any) -> ActionResult:
        return ActionResult(True, "ok")

    def metadata(self) -> dict[str, Any]:
        return {"mode": "real", "active_window": "Demo"}


def bench_ui_settle(runs: int = 5, capture_delay_s: float = 0.012) -> dict[str, Any]:
    async def scenario() -> dict[str, Any]:
        store = Store(":memory:")
        rt = _BenchRuntime(capture_delay_s=capture_delay_s)
        settings = Settings(
            monitor="off",
            ui_settle=True,
            ui_settle_timeout_ms=400,
            ui_settle_interval_ms=10,
            step_delay_ms=40,
        )
        engine = AgentEngine(settings, rt, store)
        settle_ms: list[float] = []
        old_ms_list: list[float] = []
        for _ in range(runs):
            # Old path: fixed step_delay_ms (40) + next observation capture.
            t0 = time.perf_counter()
            await rt.sleep_interruptible(settings.step_delay_ms, lambda: False)
            await rt.capture()
            old_ms_list.append((time.perf_counter() - t0) * 1000.0)
            engine._pre_action_frame = await rt.capture()
            session = type("S", (), {"id": "bench"})()
            t0 = time.perf_counter()
            await engine._settle_observation(session)  # type: ignore[arg-type]
            settle_ms.append((time.perf_counter() - t0) * 1000.0)
        await engine.close()
        store.close()
        return {
            "capture_delay_ms": capture_delay_s * 1000.0,
            "settle_stable_frame": _ms(settle_ms),
            "old_fixed_step_delay_plus_recapture": _ms(old_ms_list),
            "saved_ms_p50": round(_pct(old_ms_list, 0.5) - _pct(settle_ms, 0.5), 1),
            "reuses_settled_frame": True,
            "note": "Old path paid fixed step_delay_ms + next capture; new path waits for stable frames (2 captures, UI-ready) and reuses the final frame as the next observation.",
        }

    return asyncio.run(scenario())


# 7. SenseVoice endpoint defaults --------------------------------------------
def bench_sensevoice_endpoint_defaults() -> dict[str, Any]:
    default_idle = 0.45
    default_active = 0.33

    class Dummy:
        def is_speech_detected(self) -> bool:
            return False

        def empty(self) -> bool:
            return True

        def pop(self) -> None:
            return None

        def reset(self) -> None:
            return None

    sess = SenseVoiceVadSession(object(), Dummy())  # type: ignore[arg-type]
    return {
        "idle_silence_s": sess._idle_silence_s,
        "active_silence_s": sess._active_silence_s,
        "old_idle_silence_s": 0.72,
        "old_active_silence_s": 0.50,
        "idle_saved_ms": round((0.72 - sess._idle_silence_s) * 1000.0, 1),
        "active_saved_ms": round((0.50 - sess._active_silence_s) * 1000.0, 1),
        "partial_interval_ms": round(sess._partial_interval_s * 1000.0, 1),
        "semantic_endpoint": sess._semantic_endpoint,
        "defaults_match_expected": abs(sess._idle_silence_s - default_idle) < 1e-6
        and abs(sess._active_silence_s - default_active) < 1e-6,
    }


# 8. L0 deterministic macros --------------------------------------------------
def bench_l0_macros(iters: int = 1000) -> dict[str, Any]:
    router = LocalCommandRouter()
    samples = [
        "open notepad and type hello world",
        "打开记事本然后输入你好",
        "maximize window",
        "scroll down",
    ]
    lat: list[float] = []
    for i in range(iters):
        text = samples[i % len(samples)]
        t0 = time.perf_counter()
        plans = router.match(text, screen_size=(1280, 800), runtime_mode="real")
        lat.append((time.perf_counter() - t0) * 1000.0)
        assert plans
    return {"iters": iters, "lookup": _ms(lat)}


# 9. Config summary -----------------------------------------------------------
def sglang_config_summary() -> dict[str, Any]:
    import os

    for key, val in {
        "OPENSKYDIVE_SGLANG_FORMAT": "json",
        "OPENSKYDIVE_SGLANG_COORD_SPACE": "norm1000",
    }.items():
        os.environ.setdefault(key, val)
    settings = Settings(provider="sglang", model="local-omni", base_url="http://127.0.0.1:30000/v1")
    registry = build_default_registry(settings)
    adapter = next((a for a in registry.adapters if a.route == "sglang-realtime"), None)
    return {
        "format": getattr(adapter, "format", None),
        "coord_space": getattr(adapter, "coord_space", None),
        "json_max_tokens": getattr(adapter, "json_max_tokens", None),
        "old_json_max_tokens": 320,
        "early_abort_json": getattr(adapter, "early_abort_json", None),
        "constrained_json": getattr(adapter, "constrained", None),
        "preload_hook": callable(getattr(adapter, "preload", None)),
        "max_tokens_reduction_pct": round(
            (1.0 - float(getattr(adapter, "json_max_tokens", 320)) / 320.0) * 100.0, 1
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="")
    parser.add_argument("--iters", type=int, default=12)
    args = parser.parse_args(argv)

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sglang_config": sglang_config_summary(),
        "grounding_crop_encoding": bench_grounding_encoding(args.iters),
        "fuzzy_anchor": bench_fuzzy_anchor(max(100, args.iters * 30)),
        "sglang_json_early_abort": bench_sglang_early_abort(),
        "gateway_client_reuse": bench_gateway_client_reuse(),
        "gateway_event_queue": bench_gateway_event_queue(),
        "ui_settle_gate": bench_ui_settle(),
        "sensevoice_endpointing": bench_sensevoice_endpoint_defaults(),
        "l0_macros": bench_l0_macros(),
        "l1_microbenchmark": l1_benchmark(40),
    }

    print("== Baseline optimization microbenchmarks ==")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
