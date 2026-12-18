"""Tests for the SGLang + Qwen3-VL + SenseVoice baseline optimizations.

Covers:
- SGLang explicit coordinate contract, cached /get_model_info, capped JSON output,
  and early stream abort after a complete JSON action object;
- gateway-mode zoom grounding (prev_frame fix), JPEG crop payload, fuzzy UIA/OCR anchors;
- real-desktop L1 UI-settle gate, pending-frame reuse, loop guard and ui_settle events;
- gateway non-blocking outbound event queue;
- SenseVoice partial events, semantic endpointing and shorter silence defaults.
"""

from __future__ import annotations

import asyncio
import json
import struct
import time
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image, ImageDraw

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult, Runtime
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, SGLangRealtimeAdapter, build_default_registry, create_gateway_app
from openskydive.gateway.adapters import SessionConfig, TurnRequest
from openskydive.gateway.server import GatewaySessionState
from openskydive.gateway.streaming_asr import SenseVoiceVadSession
from openskydive.grounding import GroundingRefiner, find_fuzzy_anchor, parse_norm1000_point
from openskydive.protocol import encode_frame_message, validate_frame_message
from openskydive.providers.base import PlanContext, Provider
from openskydive.safety import SafetyPolicy
from openskydive.store import Store
from openskydive.ui_elements import describe_point_from_elements


def _make_frame(session_id: str, seq: int, color: tuple[int, int, int] = (20, 30, 40)):
    img = Image.new("RGB", (1280, 800), color=color)
    msg, _ = encode_frame_message(img, session_id=session_id, frame_seq=seq, screen_size=(1280, 800))
    return validate_frame_message(msg, expected_session_id=session_id)


def _sse_line(content: str | None = None, usage: dict[str, int] | None = None) -> bytes:
    payload: dict[str, Any] = {"id": "chatcmpl-sglang", "object": "chat.completion.chunk"}
    if content is not None:
        payload["choices"] = [{"index": 0, "delta": {"content": content}, "finish_reason": None}]
    else:
        payload["choices"] = []
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


# ------------------------------------------------------------------ SGLang
def test_sglang_coord_space_override_cache_and_capped_json_payload():
    async def scenario():
        info_hits = 0
        payloads: list[dict[str, Any]] = []

        async def handle_model_info(_request: web.Request) -> web.Response:
            nonlocal info_hits
            info_hits += 1
            return web.json_response(
                {
                    "model_path": "/models/Qwen3-VL-4B-Instruct-FP8",
                    "model_type": "qwen3_vl",
                    "architectures": ["Qwen3VLForConditionalGeneration"],
                    "has_audio_understanding": False,
                }
            )

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            payloads.append(body)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(
                _sse_line(
                    json.dumps(
                        {
                            "thought": "Click",
                            "message": "",
                            "action": {"type": "click", "x": 250, "y": 500, "label": "Button"},
                        }
                    )
                )
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/get_model_info", handle_model_info)
        app.router.add_post("/v1/chat/completions", handle_chat)
        async with TestServer(app) as server:
            base_url = str(server.make_url("/v1"))
            adapter = SGLangRealtimeAdapter(
                model="qwen3-vl",
                base_url=base_url,
                format="json",
                json_max_tokens=96,
            )
            # Two sessions share one cached /get_model_info probe.
            s1 = await adapter.open(SessionConfig(session_id="s1", task="Click"))
            s2 = await adapter.open(SessionConfig(session_id="s2", task="Click"))
            frame1 = _make_frame("s1", 1)
            frame2 = _make_frame("s2", 1)
            evs1 = [e async for e in s1.infer(TurnRequest(session_id="s1", turn_id="t1", obs_seq=1, step=1, frame=frame1))]
            evs2 = [e async for e in s2.infer(TurnRequest(session_id="s2", turn_id="t2", obs_seq=1, step=1, frame=frame2))]
            assert info_hits == 1
            assert s1._resolved_coord_space == "norm1000"
            assert payloads[0]["max_tokens"] == 96
            assert evs1[-1].kind == "turn_completed" and evs2[-1].kind == "turn_completed"
            await s1.close()
            await s2.close()

            # Explicit override wins even when /get_model_info says qwen3_vl.
            forced = SGLangRealtimeAdapter(
                model="qwen3-vl",
                base_url=base_url,
                format="json",
                coord_space="pixels",
            )
            s3 = await forced.open(SessionConfig(session_id="s3", task="Click"))
            frame3 = _make_frame("s3", 1)
            _ = [e async for e in s3.infer(TurnRequest(session_id="s3", turn_id="t3", obs_seq=1, step=1, frame=frame3))]
            assert s3._resolved_coord_space == "pixels"
            assert s3.coord_space_source == "explicit"
            await s3.close()

    asyncio.run(scenario())


def test_sglang_json_early_abort_does_not_wait_for_trailing_stream():
    async def scenario():
        async def handle_chat(request: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(
                _sse_line(
                    json.dumps(
                        {
                            "thought": "Click",
                            "message": "",
                            "action": {"type": "click", "x": 500, "y": 500, "label": "Center"},
                        }
                    )
                )
            )
            try:
                # Simulate a model that keeps decoding trailing tokens after the JSON object.
                await asyncio.sleep(1.0)
                await resp.write(_sse_line("trailing junk"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
            except Exception:  # noqa: BLE001
                pass
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(
                model="qwen3-vl",
                base_url=str(server.make_url("/v1")),
                format="json",
                early_abort_json=True,
            )
            sess = await adapter.open(SessionConfig(session_id="s_early", task="Click center"))
            frame = _make_frame("s_early", 1)
            t0 = time.perf_counter()
            evs = [
                e
                async for e in sess.infer(
                    TurnRequest(session_id="s_early", turn_id="t1", obs_seq=1, step=1, frame=frame)
                )
            ]
            elapsed = time.perf_counter() - t0
            assert any(e.kind == "action" and e.data["action"]["type"] == "click" for e in evs)
            assert elapsed < 0.5, f"early abort waited for trailing stream: {elapsed:.2f}s"
            await sess.close()

    asyncio.run(scenario())


def test_sglang_registry_respects_coord_space_env_and_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENSKYDIVE_SGLANG_FORMAT", "json")
    monkeypatch.setenv("OPENSKYDIVE_SGLANG_COORD_SPACE", "norm1000")
    monkeypatch.setenv("OPENSKYDIVE_SGLANG_FALLBACK_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENSKYDIVE_SGLANG_FALLBACK_MODEL", "gpt-4o")
    settings = Settings(provider="sglang", model="local-omni", base_url="http://127.0.0.1:30000/v1")
    registry = build_default_registry(settings)
    routes = [a.route for a in registry.adapters]
    assert "sglang-realtime" in routes and "sglang-fallback" in routes
    sglang_adapter = next(a for a in registry.adapters if a.route == "sglang-realtime")
    assert getattr(sglang_adapter, "coord_space", None) == "norm1000"
    assert getattr(sglang_adapter, "json_max_tokens", None) == 128


# ---------------------------------------------------------------- grounding
def test_parse_norm1000_point_accepts_qwen_point_variants():
    assert parse_norm1000_point("[750, 500]") == (750, 500)
    assert parse_norm1000_point("<point>725 445</point>") == (725, 445)
    assert parse_norm1000_point("(500, 500)") == (500, 500)
    assert parse_norm1000_point("[100, 100] or [200, 200]") is None


def test_fuzzy_ui_anchor_snaps_within_neighborhood_and_rejects_ambiguity():
    meta = {
        "elements": [
            {"label": "Save", "box": [100, 100, 160, 130]},
            {"label": "Cancel", "box": [200, 100, 280, 130]},
        ]
    }
    assert find_fuzzy_anchor("the Save button", meta, near_xy=(120, 115)) == (130, 115)
    assert find_fuzzy_anchor("Save", meta, near_xy=(900, 700)) is None
    # Ambiguous fuzzy candidates are rejected.
    ambiguous = {
        "elements": [
            {"label": "Save file", "box": [100, 100, 160, 130]},
            {"label": "Save all", "box": [400, 100, 460, 130]},
        ]
    }
    assert find_fuzzy_anchor("Save", ambiguous, near_xy=(300, 115)) is None


def test_ui_elements_describe_point_picks_smallest_containing_element():
    elements = [
        {"label": "Window", "box": [0, 0, 800, 600]},
        {"label": "Send", "control_type": "Button", "box": [500, 500, 560, 530]},
    ]
    assert describe_point_from_elements(elements, 530, 515) == "Send (Button)"
    assert describe_point_from_elements(elements, 10, 10) == "Window"
    assert describe_point_from_elements(elements, 900, 900) is None


def test_grounding_refiner_uses_fuzzy_anchor_and_jpeg_grounder_crop(monkeypatch):
    # Local fuzzy anchor (no network call): "Save changes" matches element "Save".
    action = Action(type="click", x=120, y=112, label="Save changes")
    refiner = GroundingRefiner(anchor_enabled=True)
    result = asyncio.run(
        refiner.refine(
            action,
            screen=None,
            screen_size=(1000, 800),
            runtime_metadata={"elements": [{"label": "Save", "box": [100, 100, 160, 130]}]},
        )
    )
    assert result.refined and result.source == "local_anchor_fuzzy"
    assert (result.action.x, result.action.y) == (130, 115)

    # Remote grounder payload uses JPEG crop (not PNG) with a small max_tokens.
    async def scenario():
        seen: list[dict[str, Any]] = []

        async def handle_chat(request: web.Request) -> web.Response:
            body = await request.json()
            seen.append(body)
            return web.json_response({"choices": [{"message": {"content": "[750, 500]"}}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        async with TestServer(app) as server:
            ref = GroundingRefiner(
                anchor_enabled=False,
                base_url=str(server.make_url("/v1")),
                model="qwen3-vl",
                zoom_crop=True,
            )
            img = Image.new("RGB", (1920, 1080), (30, 30, 30))
            ImageDraw.Draw(img).rectangle((900, 500, 980, 560), fill=(220, 220, 220))
            res = await ref.refine(
                Action(type="click", x=900, y=520, label="Mute microphone"),
                screen=img,
                screen_size=(1920, 1080),
                runtime_metadata={},
            )
            await ref.aclose()
            assert res.refined and res.source == "zoom_grounder"
            assert seen and seen[0]["max_tokens"] == 24
            url = seen[0]["messages"][0]["content"][0]["image_url"]["url"]
            assert url.startswith("data:image/jpeg;base64,")

    asyncio.run(scenario())


def test_gateway_mode_zoom_grounder_runs_with_prev_frame_fix(tmp_path: Path):
    """Regression: gateway _gateway_loop now retains the raw frame for grounding."""

    async def scenario():
        grounder_payloads: list[dict[str, Any]] = []

        async def handle_grounder(request: web.Request) -> web.Response:
            grounder_payloads.append(await request.json())
            return web.json_response({"choices": [{"message": {"content": "[750, 500]"}}]})

        grounder_app = web.Application()
        grounder_app.router.add_post("/v1/chat/completions", handle_grounder)

        step_idx = 0
        replies = [
            '{"thought":"Click","message":"","action":{"type":"click","x":500,"y":400,"label":"Mute microphone"}}',
            '{"thought":"Done","message":"Done","action":{"type":"done","text":"clicked"}}',
        ]

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            nonlocal step_idx
            text = replies[min(step_idx, len(replies) - 1)]
            step_idx += 1
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(_sse_line(text))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        sglang_app = web.Application()
        sglang_app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(grounder_app) as grounder_srv, TestServer(sglang_app) as sglang_srv:
            adapter = SGLangRealtimeAdapter(
                model="qwen3-vl",
                base_url=str(sglang_srv.make_url("/v1")),
                format="json",
                coord_space="norm1000",
            )
            reg = AdapterRegistry()
            reg.register(adapter)
            gw_app = create_gateway_app(Settings(), registry=reg)
            async with TestServer(gw_app) as gw_srv:
                gw_ws = str(gw_srv.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                runtime = VirtualRuntime()
                store = Store(tmp_path / "gw_ground.db")
                settings = Settings(
                    gateway_url=gw_ws,
                    monitor="off",
                    local_fast_commands=False,
                    grounding_anchor=False,
                    grounder_base_url=str(grounder_srv.make_url("/v1")),
                    grounder_model="qwen3-vl",
                    grounder_zoom_crop=True,
                    step_delay_ms=0,
                    cursor_speed=0,
                )
                engine = AgentEngine(settings, runtime, store)
                try:
                    res = await engine.run_task("Click Mute microphone")
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()
                assert res["status"] == "done"
                assert grounder_payloads, "remote zoom grounder never ran in gateway mode"
                assert any(
                    e["type"] == "grounding" and e["data"].get("source") == "zoom_grounder"
                    for e in res["events"]
                )

    asyncio.run(scenario())


# ------------------------------------------------------- L1 settle & loop guard
class _RealishRuntime(Runtime):
    mode = "real"

    def __init__(self, *, images: list[Image.Image] | None = None, change_after_click: bool = False) -> None:
        self._size = (640, 400)
        self.captures = 0
        self.executed: list[Action] = []
        self.images = images or []
        self.change_after_click = change_after_click
        self.clicked = False

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    async def capture(self) -> Image.Image:
        self.captures += 1
        if self.images:
            idx = min(len(self.images) - 1, self.captures - 1)
            return self.images[idx].copy()
        img = Image.new("RGB", self._size, (240, 240, 245))
        if self.change_after_click and self.clicked:
            ImageDraw.Draw(img).rectangle((20, 20, 60, 50), fill=(10, 10, 10))
        return img

    async def execute(self, action: Action, **kwargs: Any) -> ActionResult:
        self.executed.append(action)
        if action.type == "click":
            self.clicked = True
        return ActionResult(True, f"ran {action.type}")

    def metadata(self) -> dict[str, Any]:
        return {"mode": "real", "active_window": "Demo"}


class _ScriptedProvider(Provider):
    name = "scripted"

    def __init__(self, payloads: list[str]) -> None:
        super().__init__()
        self._payloads = list(payloads)
        self.calls = 0

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.calls += 1
        if self._payloads:
            yield self._payloads.pop(0)
        else:
            yield json.dumps({"action": {"type": "done", "text": "done"}})


def test_real_desktop_ui_settle_caches_frame_and_emits_event(tmp_path: Path):
    async def scenario():
        base = Image.new("RGB", (640, 400), (240, 240, 245))
        changed = base.copy()
        ImageDraw.Draw(changed).rectangle((100, 100, 200, 160), fill=(20, 120, 220))
        # Capture 0 (pre-action), then after action: paints changed, changed, stable.
        rt = _RealishRuntime(images=[base, changed, changed, changed])
        store = Store(tmp_path / "settle.db")
        events: list[dict[str, Any]] = []
        eng = AgentEngine(
            Settings(ui_settle=True, ui_settle_timeout_ms=250, ui_settle_interval_ms=10, monitor="off"),
            rt,
            store,
        )
        eng._pre_action_frame = base
        session = type("S", (), {"id": "s1"})()
        t0 = time.perf_counter()
        await eng._settle_observation(session)  # type: ignore[arg-type]
        elapsed = time.perf_counter() - t0
        assert eng._pending_frame is not None
        assert eng._last_screen_changed is True
        assert elapsed < 0.5
        await eng.close()
        store.close()

    asyncio.run(scenario())


def test_real_desktop_ui_settle_runs_diff_off_event_loop(tmp_path: Path, monkeypatch):
    import threading
    from openskydive.streaming import ScreenDiffDetector

    async def scenario():
        base = Image.new("RGB", (640, 400), (240, 240, 245))
        changed = base.copy()
        ImageDraw.Draw(changed).rectangle((100, 100, 200, 160), fill=(20, 120, 220))
        rt = _RealishRuntime(images=[base, changed, changed, changed])
        store = Store(tmp_path / "settle_thread.db")
        eng = AgentEngine(
            Settings(ui_settle=True, ui_settle_timeout_ms=250, ui_settle_interval_ms=10, monitor="off"),
            rt,
            store,
        )
        eng._pre_action_frame = base
        session = type("S", (), {"id": "s1"})()
        main_tid = threading.get_ident()
        seen_tids: list[int] = []
        orig_analyze = ScreenDiffDetector.analyze

        def tracked_analyze(self, image, *, now=None):
            seen_tids.append(threading.get_ident())
            return orig_analyze(self, image, now=now)

        monkeypatch.setattr(ScreenDiffDetector, "analyze", tracked_analyze)
        await eng._settle_observation(session)  # type: ignore[arg-type]
        assert seen_tids and all(tid != main_tid for tid in seen_tids)
        assert eng._last_screen_changed is True
        await eng.close()
        store.close()

    asyncio.run(scenario())


def test_real_desktop_loop_guard_blocks_repeated_click_after_unchanged_screen(tmp_path: Path):
    payloads = [
        json.dumps({"action": {"type": "click", "x": 100, "y": 100, "label": "Button"}}),
        json.dumps({"action": {"type": "click", "x": 101, "y": 100, "label": "Button"}}),
        json.dumps({"action": {"type": "done", "text": "finished"}}),
    ]
    rt = _RealishRuntime()
    store = Store(tmp_path / "guard.db")
    prov = _ScriptedProvider(payloads)
    settings = Settings(
        monitor="off",
        local_fast_commands=False,
        grounding_anchor=False,
        step_delay_ms=0,
        takeover_guard=False,
        ui_settle=True,
        ui_settle_timeout_ms=80,
        ui_settle_interval_ms=10,
        loop_guard=True,
    )
    engine = AgentEngine(settings, rt, store, provider=prov)
    res = asyncio.run(engine.run_task("Click the button"))
    assert res["status"] == "done"
    clicks = [a for a in rt.executed if a.type == "click"]
    assert len(clicks) == 1, "loop guard must block the identical repeated click"
    assert any(e["type"] == "loop_guard" for e in res["events"])
    assert any(e["type"] == "ui_settle" and e["data"].get("screen_changed") is False for e in res["events"])
    assert prov.calls == 3
    store.close()


# ------------------------------------------------------- gateway sender queue
def test_gateway_emit_event_does_not_block_on_slow_socket():
    async def scenario():
        release = asyncio.Event()
        sent: list[str] = []

        class SlowWS:
            closed = False

            async def send_str(self, text: str) -> None:
                await release.wait()
                sent.append(text)

        state = GatewaySessionState(
            session_id="s_slow",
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
        ev = await asyncio.wait_for(state.emit_event({"type": "thought", "text": "hi"}, window_s=60.0), timeout=0.1)
        assert ev["event_seq"] == 1
        assert time.perf_counter() - t0 < 0.1
        release.set()
        await asyncio.sleep(0.05)
        assert sent and json.loads(sent[0])["type"] == "thought"
        if state.out_queue is not None:
            await state.out_queue.put(None)
            if state.writer_task is not None:
                await asyncio.wait_for(state.writer_task, timeout=1.0)

    asyncio.run(scenario())


# --------------------------------------------------------------- SenseVoice
class _FakeSenseStream:
    def __init__(self) -> None:
        self.result = type("R", (), {"text": ""})()
        self.samples = 0

    def accept_waveform(self, _sr: int, samples: Any) -> None:
        self.samples += len(samples)


class _FakeSenseRecognizer:
    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self._calls = 0

    def create_stream(self) -> _FakeSenseStream:
        return _FakeSenseStream()

    def decode_stream(self, stream: _FakeSenseStream) -> None:
        idx = min(self._calls, len(self._texts) - 1)
        self._calls += 1
        stream.result.text = self._texts[idx]


class _FakeVAD:
    def __init__(self, speaking: list[bool]) -> None:
        self.speaking = list(speaking)
        self._current = True

    def accept_waveform(self, _frame: Any) -> None:
        if self.speaking:
            self._current = self.speaking.pop(0)

    def is_speech_detected(self) -> bool:
        return self._current

    def empty(self) -> bool:
        return True

    def pop(self) -> None:
        return None

    def reset(self) -> None:
        self._current = True


def test_sensevoice_partial_and_semantic_endpoint_defaults():
    # Defaults are tuned for faster voice->action turnaround.
    sess_default = SenseVoiceVadSession(_FakeSenseRecognizer(["x"]), _FakeVAD([True]))
    assert sess_default._idle_silence_s == 0.45
    assert sess_default._active_silence_s == 0.33

    rec = _FakeSenseRecognizer(["打开记事本", "打开记事本。"])
    vad = _FakeVAD([True] * 10 + [False] * 16)
    sess = SenseVoiceVadSession(
        rec,
        vad,
        idle_silence_ms=500,
        active_silence_ms=400,
        partial_interval_ms=0,
        min_partial_speech_ms=0,
        semantic_endpoint=True,
    )
    frame = struct.pack("<" + "h" * 512, *([1000] * 512))
    evs_all: list[dict[str, Any]] = []
    for _ in range(10):
        evs_all.extend(sess.feed_pcm16(frame))
    assert any(e["type"] == "vad" and e["speaking"] is True for e in evs_all)
    assert any(e["type"] == "partial" and e["text"] == "打开记事本" for e in evs_all)
    assert any(e["type"] == "partial" and e["text"] == "打开记事本。" for e in evs_all)
    # Neither punctuation nor a stall in delivery can authorize a command.
    quiet = bytes(512 * 2)
    assert not any(e["type"] == "final" for e in sess.feed_pcm16(quiet * 8))
    assert not any(e["type"] == "final" for e in sess.feed_pcm16(quiet * 2))
    assert any(e["type"] == "final" and e["reason"] == "silence" for e in sess.feed_pcm16(quiet * 6))

    stop = SenseVoiceVadSession(
        _FakeSenseRecognizer(["停下。"]), _FakeVAD([True] * 12 + [False] * 4),
    )
    events = stop.feed_pcm16(frame * 12 + quiet * 4)
    assert [e["reason"] for e in events if e["type"] == "final"] == ["semantic"]


# ------------------------------------------- SGLang preload / safety / L0 / live bench
def test_sglang_preload_sends_one_vision_warmup_request():
    async def scenario():
        seen: list[dict[str, Any]] = []

        async def handle_chat(request: web.Request) -> web.Response:
            seen.append(await request.json())
            return web.json_response({"choices": [{"message": {"content": "OK"}}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(
                model="qwen3-vl",
                base_url=str(server.make_url("/v1")),
                format="json",
                coord_space="norm1000",
            )
            ok = await adapter.async_preload()
            assert ok is True
            assert len(seen) == 1
            body = seen[0]
            assert body["model"] == "qwen3-vl"
            assert body["max_tokens"] == 4
            content = body["messages"][0]["content"]
            image_url = next(c["image_url"]["url"] for c in content if c["type"] == "image_url")
            assert image_url.startswith("data:image/jpeg;base64,")

    asyncio.run(scenario())


def test_gateway_mode_local_monitor_escalates_confirm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async def scenario():
        monitor_payloads: list[dict[str, Any]] = []

        async def handle_monitor(request: web.Request) -> web.Response:
            monitor_payloads.append(await request.json())
            return web.json_response(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "decision": "block",
                                        "category": "misalignment",
                                        "reason": "benchmark monitor blocked send",
                                    }
                                )
                            }
                        }
                    ]
                }
            )

        monitor_app = web.Application()
        monitor_app.router.add_post("/v1/chat/completions", handle_monitor)

        step_idx = 0
        replies = [
            '{"thought":"Send","message":"","action":{"type":"click","x":500,"y":500,"label":"Send report"}}',
            '{"thought":"Done","message":"Done","action":{"type":"done","text":"stopped"}}',
        ]

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            nonlocal step_idx
            text = replies[min(step_idx, len(replies) - 1)]
            step_idx += 1
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(_sse_line(text))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        sglang_app = web.Application()
        sglang_app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(monitor_app) as monitor_srv, TestServer(sglang_app) as sglang_srv:
            monkeypatch.setenv("OPENSKYDIVE_MONITOR_BASE_URL", str(monitor_srv.make_url("/v1")))
            monkeypatch.setenv("OPENSKYDIVE_MONITOR_MODEL", "local-monitor")
            adapter = SGLangRealtimeAdapter(
                model="qwen3-vl",
                base_url=str(sglang_srv.make_url("/v1")),
                format="json",
                coord_space="norm1000",
            )
            reg = AdapterRegistry()
            reg.register(adapter)
            gw_app = create_gateway_app(Settings(), registry=reg)
            async with TestServer(gw_app) as gw_srv:
                gw_ws = str(gw_srv.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                runtime = VirtualRuntime()
                store = Store(tmp_path / "gw_monitor.db")
                settings = Settings(
                    gateway_url=gw_ws,
                    monitor="auto",
                    policy="balanced",
                    local_fast_commands=False,
                    grounding_anchor=False,
                    step_delay_ms=0,
                    cursor_speed=0,
                )
                engine = AgentEngine(settings, runtime, store)
                try:
                    res = await engine.run_task("Click send")
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()
                assert res["status"] == "done"
                assert monitor_payloads, "local monitor was not called in gateway mode"
                safety_events = [e for e in res["events"] if e["type"] == "safety"]
                assert safety_events
                first = safety_events[0]["data"]
                assert first["decision"] == "block"
                assert len(first["tiers"]) == 2 and first["tiers"][1]["decision"] == "block"
                # Click never executed; only done action completed.
                assert not any(
                    e["type"] == "action"
                    and e["data"].get("ok") is True
                    and e["data"].get("action", {}).get("type") == "click"
                    for e in res["events"]
                )

    asyncio.run(scenario())


def test_l0_open_and_type_macro_and_window_shortcuts(tmp_path: Path):
    from openskydive.local_commands import LocalCommandRouter

    router = LocalCommandRouter()
    plans = router.match("open notepad and type hello world", screen_size=(1280, 800), runtime_mode="real")
    assert plans is not None
    assert [p.action.type for p in plans] == ["open_app", "type", "done"]
    assert plans[0].action.text == "notepad"
    assert plans[1].action.text == "hello world"
    assert router.match("open notepad and type hello world", screen_size=(1280, 800), runtime_mode="virtual") is None

    zh = router.match("打开记事本然后输入你好", screen_size=(1280, 800), runtime_mode="real")
    assert zh is not None
    assert zh[0].action.text == "notepad" and zh[1].action.text == "你好"

    maxz = router.match("maximize window", screen_size=(1280, 800), runtime_mode="real")
    assert maxz is not None and maxz[0].action.keys == "win+up"
    left = router.match("窗口靠左", screen_size=(1280, 800), runtime_mode="real")
    assert left is not None and left[0].action.keys == "win+left"
    assert router.match("Write a note: hello", runtime_mode="real") is None


def test_live_sglang_benchmark_harness_with_fake_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from training.bench_sglang_live import main as bench_main

    async def scenario():
        image = tmp_path / "shot.png"
        Image.new("RGB", (1280, 800), (30, 40, 50)).save(image)
        (tmp_path / "eval.jsonl").write_text(
            json.dumps(
                {
                    "id": "rec1",
                    "task": "Click center button",
                    "image": "shot.png",
                    "screen_size": [1280, 800],
                    "target": {"action": {"type": "click", "x": 640, "y": 400, "label": "Center"}},
                    "bbox": [600, 350, 680, 450],
                }
            )
            + "\n",
            encoding="utf-8",
        )

        async def handle_info(_request: web.Request) -> web.Response:
            return web.json_response({"model_path": "/models/Qwen3-VL-4B-Instruct-FP8", "model_type": "qwen3_vl"})

        async def handle_chat(_request: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(_request)
            await resp.write(
                _sse_line(
                    json.dumps(
                        {
                            "thought": "Click center",
                            "message": "",
                            "action": {"type": "click", "x": 500, "y": 500, "label": "Center"},
                        }
                    )
                )
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/get_model_info", handle_info)
        app.router.add_post("/v1/chat/completions", handle_chat)
        out_path = tmp_path / "live_report.json"
        async with TestServer(app) as server:
            base_url = str(server.make_url("/v1"))
            await asyncio.to_thread(
                bench_main,
                [
                    "--base-url",
                    base_url,
                    "--model",
                    "qwen3-vl",
                    "--data",
                    str(tmp_path),
                    "--format",
                    "json",
                    "--coord-space",
                    "auto",
                    "--max-records",
                    "1",
                    "--out",
                    str(out_path),
                ],
            )
        report = json.loads(out_path.read_text(encoding="utf-8"))
        assert report["records"] == 1
        assert report["parsed"] == 1 and report["exact"] == 1
        assert report["click_hit"] == 1 and report["grounding_bbox_hit"] == 1
        assert report["resolved_coord_space"] == "norm1000"
        assert report["p50_latency_ms"] > 0

    asyncio.run(scenario())
