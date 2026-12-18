"""Deterministic Phase 2 regression tests for observation identity, stale-frame detection, and action validation."""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image, ImageDraw

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult, encode_jpeg
from openskydive.backends.browser import BrowserRuntime
from openskydive.backends.real import RealRuntime
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client import GatewayClient
from openskydive.client.turns import Turn
from openskydive.config import Settings
from openskydive.gateway import (
    AdapterRegistry,
    LocalVllmRealtimeAdapter,
    SGLangRealtimeAdapter,
    create_gateway_app,
)
from openskydive.gateway.adapters import SessionConfig, StepProviderAdapter, TurnRequest
from openskydive.gateway.qwen_policy import Decision
from openskydive.gateway.stt import GatewaySTT
from openskydive.gateway.visual_session import (
    VisualSession,
    _scene_changed,
    frame_identity_stale,
    scene_changed_packets,
)
from openskydive.protocol import STALE_OBSERVATION, encode_frame_message, validate_frame_message
from openskydive.providers.base import PlanContext, Provider
from openskydive.store import Store
from openskydive.backends.windows_uia import WindowsControls
from openskydive.ui_elements import ControlSnapshot


def _make_img(size: tuple[int, int] = (1280, 800), color: tuple[int, int, int] = (24, 32, 48)) -> Image.Image:
    return Image.new("RGB", size, color=color)


def _packet(
    session_id: str,
    seq: int,
    img: Image.Image,
    *,
    telemetry: dict[str, Any] | None = None,
):
    msg, _ = encode_frame_message(
        img,
        session_id=session_id,
        frame_seq=seq,
        screen_size=img.size,
        telemetry=telemetry or {},
    )
    return validate_frame_message(msg, expected_session_id=session_id)


def _sse_chunk(content: str) -> bytes:
    payload = {
        "id": "chatcmpl-p2",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


class _ScriptProvider(Provider):
    def __init__(self, *replies: list[dict[str, Any]], delay_s: float = 0.0) -> None:
        super().__init__()
        self.replies = replies
        self.delay_s = delay_s
        self.requests: list[PlanContext] = []

    async def stream_raw(self, ctx: PlanContext):
        self.requests.append(ctx)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        idx = min(len(self.requests) - 1, len(self.replies) - 1)
        yield json.dumps({"actions": self.replies[idx]})


def _turn_from(
    img: Image.Image,
    *,
    obs_seq: int = 1,
    obs_revision: int = 1,
    window: str = "Editor",
) -> Turn:
    ctx = PlanContext(
        task="test",
        step=1,
        screen=img,
        screen_size=img.size,
        action_frame_size=img.size,
        history=[],
        corrections=[],
        instructions="",
        memories=[],
        metadata={},
    )
    return Turn(ctx, revision=1, capture_ms=1.0, window=window, obs_seq=obs_seq, obs_revision=obs_revision)


@dataclass
class _ThumbObs:
    thumbnail: bytes


# 1. Observation N requested while N+1 arrives before inference resolves
@pytest.mark.parametrize("target_changed", [True, False])
def test_sglang_observation_n_vs_n_plus_1_before_emit(target_changed: bool):
    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            started.set()
            await asyncio.wait_for(release.wait(), timeout=2.0)
            await resp.write(_sse_chunk("click 640 400 Target\n"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(base_url=str(server.make_url("/v1")), format="compact")
            sess = await adapter.open(SessionConfig(session_id="s_race", mode="realtime", task="Click center"))

            base_img = _make_img((1280, 800), (20, 30, 40))
            next_img = base_img.copy()
            if target_changed:
                ImageDraw.Draw(next_img).rectangle((610, 370, 670, 430), fill=(250, 220, 40))
            else:
                # Tiny unrelated 4x4 noise far away from target (640, 400).
                ImageDraw.Draw(next_img).rectangle((4, 4, 8, 8), fill=(255, 255, 255))

            f1 = _packet("s_race", 1, base_img)
            f2 = _packet("s_race", 2, next_img)
            await sess.push_frame(f1)

            task = asyncio.create_task(
                _collect(sess.infer(TurnRequest(session_id="s_race", turn_id="t1", obs_seq=1, step=1, frame=f1)))
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)
            await sess.push_frame(f2)
            release.set()
            evs = await asyncio.wait_for(task, timeout=2.0)

            actions = [e for e in evs if e.kind == "action"]
            errors = [e for e in evs if e.kind == "error"]
            if target_changed:
                assert not actions
                assert len(errors) == 1 and errors[0].data["code"] == STALE_OBSERVATION
                assert len(sess._messages) == 1
            else:
                assert len(actions) == 1 and not errors
                assert len(sess._messages) == 3
            await sess.close()

    asyncio.run(scenario())


async def _collect(agen):
    return [ev async for ev in agen]


# 2. No silent frame substitution while keeping old obs_seq
def test_no_silent_frame_substitution_in_realtime_adapters_and_gateway():
    async def scenario():
        seen_data_urls: list[str] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            for part in body["messages"][-1]["content"]:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    seen_data_urls.append(part["image_url"]["url"])
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(_sse_chunk("key right\n"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        blue = _make_img((64, 48), (10, 40, 220))
        orange = _make_img((64, 48), (240, 120, 10))
        f1 = _packet("s_sub", 1, blue, telemetry={"obs_revision": 7})
        f2 = _packet("s_sub", 2, orange, telemetry={"obs_revision": 8})

        async with TestServer(app) as server:
            # A) SGLangRealtimeSession._resolve_frame never swaps in f2
            sgl = SGLangRealtimeAdapter(base_url=str(server.make_url("/v1")), format="compact")
            sgl_sess = await sgl.open(SessionConfig(session_id="s_sub", mode="realtime", task="Press right"))
            await sgl_sess.push_frame(f1)
            await sgl_sess.push_frame(f2)
            req = TurnRequest(session_id="s_sub", turn_id="t_keep", obs_seq=1, step=1, frame=f1)
            resolved, _ = sgl_sess._resolve_frame(req)
            assert resolved is f1 and resolved.frame_seq == 1
            evs = await _collect(sgl_sess.infer(req))
            assert any(e.kind == "action" and e.data["action"]["keys"] == "right" for e in evs)
            assert len(seen_data_urls) == 1
            f1_url = "data:image/jpeg;base64," + base64.b64encode(f1.data).decode("ascii")
            f2_url = "data:image/jpeg;base64," + base64.b64encode(f2.data).decode("ascii")
            assert seen_data_urls[0] == f1_url
            assert seen_data_urls[0] != f2_url

            # Mismatched obs_seq vs frame.frame_seq is rejected explicitly
            bad_req = TurnRequest(session_id="s_sub", turn_id="t_bad", obs_seq=99, step=1, frame=f1)
            bad_evs = await _collect(sgl_sess.infer(bad_req))
            assert len(bad_evs) == 1 and bad_evs[0].kind == "error"
            assert bad_evs[0].data["code"] == STALE_OBSERVATION
            await sgl_sess.close()

            # B) LocalVllmRealtimeSession._resolve_frame never swaps in f2
            captured_screens: list[Image.Image] = []

            class FakeLocalProvider(Provider):
                async def stream_raw(self, ctx: PlanContext):
                    captured_screens.append(ctx.screen.copy())
                    yield json.dumps({"action": {"type": "key", "keys": "right"}})

            lv = LocalVllmRealtimeAdapter(format="json")
            lv_sess = await lv.open(SessionConfig(session_id="s_sub", mode="realtime", task="Press right"))
            lv_sess.provider = FakeLocalProvider()
            await lv_sess.push_frame(f1)
            await lv_sess.push_frame(f2)
            lv_resolved, _ = lv_sess._resolve_frame(req)
            assert lv_resolved is f1 and lv_resolved.frame_seq == 1
            lv_evs = await _collect(lv_sess.infer(req))
            assert any(e.kind == "action" and e.data["action"]["keys"] == "right" for e in lv_evs)
            assert captured_screens[0].tobytes() == f1.to_pil().tobytes()
            assert captured_screens[0].tobytes() != f2.to_pil().tobytes()
            bad_lv = await _collect(lv_sess.infer(bad_req))
            assert len(bad_lv) == 1 and bad_lv[0].kind == "error" and bad_lv[0].data["code"] == STALE_OBSERVATION
            await lv_sess.close()

        # C) GatewayServer emits matching obs_seq & obs_revision on action events
        class StepCheckProvider(Provider):
            async def stream_raw(self, ctx: PlanContext):
                captured_screens.append(ctx.screen.copy())
                yield json.dumps({"action": {"type": "key", "keys": "right"}})

        registry = AdapterRegistry()
        registry.register(StepProviderAdapter(route="step-check", provider_factory=StepCheckProvider))
        gw = create_gateway_app(registry=registry, stt=GatewaySTT(backend="off"))
        async with TestServer(gw) as server:
            client = GatewayClient(str(server.make_url("/")))
            try:
                await client.connect()
                await client.create_session(mode="step", profile="step", task="Press right")
                seq1, _, _ = await client.send_frame(blue, screen_size=blue.size, telemetry={"obs_revision": 42})
                _seq2, _, _ = await client.send_frame(orange, screen_size=orange.size, telemetry={"obs_revision": 43})
                tid = await client.request_turn(obs_seq=seq1, step=1)
                seen_events = []
                while True:
                    ev = await client.next_event(timeout=2)
                    assert ev is not None
                    seen_events.append(ev)
                    if ev["type"] == "turn.completed":
                        break
                action_evs = [e for e in seen_events if e["type"] == "action"]
                assert len(action_evs) == 1
                assert action_evs[0]["turn_id"] == tid
                assert action_evs[0]["obs_seq"] == seq1
                assert action_evs[0]["obs_revision"] == 42
                assert captured_screens[-1].size == f1.to_pil().size
                assert captured_screens[-1].tobytes() == f1.to_pil().tobytes()
                assert captured_screens[-1].getpixel((0, 0))[2] > 180
            finally:
                await client.close()

    asyncio.run(scenario())


# 3 & 4. Foreground window & screen dimension changes while inference is running
@pytest.mark.parametrize("drift", ["foreground", "dimensions"])
def test_gateway_and_agent_reject_foreground_or_dimension_drift(drift: str):
    # Gateway packet-level identity drift
    f1 = _packet("s_id", 1, _make_img((1280, 800), (20, 20, 20)), telemetry={"fg_id": "winA"})
    if drift == "foreground":
        f2 = _packet("s_id", 2, _make_img((1280, 800), (20, 20, 20)), telemetry={"fg_id": "winB"})
    else:
        f2 = _packet("s_id", 2, _make_img((1920, 1080), (20, 20, 20)), telemetry={"fg_id": "winA"})
    assert frame_identity_stale(f1, f2) is True

    # End-to-end AgentEngine rejects before executing
    async def scenario():
        started = asyncio.Event()

        class DelayedClickProvider(Provider):
            async def stream_raw(self, ctx: PlanContext):
                self.calls = getattr(self, "calls", 0) + 1
                if self.calls == 1:
                    started.set()
                    await asyncio.sleep(0.08)
                    yield json.dumps({"actions": [{"type": "click", "x": 100, "y": 100}]})
                else:
                    yield json.dumps({"actions": [{"type": "done", "text": "reobserved"}]})

        class MutableVirtualRuntime(VirtualRuntime):
            def __init__(self) -> None:
                super().__init__()
                self._size = (1280, 800)

            @property
            def size(self) -> tuple[int, int]:
                return self._size

            @size.setter
            def size(self, value: tuple[int, int]) -> None:
                self._size = value

        cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0, monitor="off", ui_settle=False)
        rt = MutableVirtualRuntime()
        rt.mode = "real"
        rt.execute = AsyncMock(return_value=ActionResult())
        title = "Original App"
        rt.foreground_window_title = lambda: title
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=DelayedClickProvider())

        async def mutate():
            nonlocal title
            await started.wait()
            if drift == "foreground":
                title = "Interrupted Modal"
            else:
                rt.size = (1920, 1080)
                rt.desktop.render = lambda: _make_img((1920, 1080), (24, 32, 48))

        try:
            mut = asyncio.create_task(mutate())
            task = asyncio.create_task(engine.run_task("Click the button"))
            await asyncio.wait_for(asyncio.gather(mut, task), timeout=3.0)
            result = task.result()
            assert result["status"] == "done"
            rt.execute.assert_not_awaited()
            assert any(e["type"] == "reobserve" for e in result["events"])
        finally:
            await engine.close()
            store.close()

    asyncio.run(scenario())


# 5 & 6. Click target change & small localized button change detection
@pytest.mark.parametrize("action_type", ["click", "double_click", "right_click"])
def test_pointer_target_and_small_button_changes_detected(action_type: str):
    base = _make_img((1280, 800), (15, 25, 35))
    small_btn = base.copy()
    # Small 20x20 button (~0.039% of screen — far under old 12% global threshold!) at center (640, 400).
    ImageDraw.Draw(small_btn).rectangle((630, 390, 650, 410), fill=(255, 80, 80))

    f_base = _packet("s_btn", 1, base)
    f_btn = _packet("s_btn", 2, small_btn)
    act = {"type": action_type, "x": 500, "y": 500}
    assert scene_changed_packets(f_base, f_btn, act) is True

    # Backward-compatible 3-arg _scene_changed thumbnail fallback also catches small localized contrast change (>=32x32).
    thumb_src = base.resize((96, 60)).tobytes()
    obs = _ThumbObs(thumbnail=thumb_src)
    thumb_btn = base.copy()
    ImageDraw.Draw(thumb_btn).rectangle((620, 380, 660, 420), fill=(255, 80, 80))
    assert _scene_changed(obs, _packet("s_btn", 3, thumb_btn), act) is True
    assert _scene_changed(obs, f_btn, act, old_frame=f_base) is True

    # Client Turn.same_pointer_target catches a 14x14 target change at (640, 400) while ignoring unrelated changes.
    turn = _turn_from(base)
    tiny_btn = base.copy()
    ImageDraw.Draw(tiny_btn).rectangle((633, 393, 647, 407), fill=(255, 255, 255))
    distant = base.copy()
    ImageDraw.Draw(distant).rectangle((20, 20, 120, 120), fill=(255, 255, 255))
    action = Action(type=action_type, x=640, y=400)
    assert turn.same_pointer_target(action, tiny_btn) is False
    assert turn.same_pointer_target(action, distant) is True

    # Unchanged screen allows AgentEngine execution; target change rejects.
    async def scenario():
        for changed in (False, True):
            current = small_btn if changed else base
            plan = _ScriptProvider([{"type": action_type, "x": 640, "y": 400}], [{"type": "done", "text": "ok"}])
            cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0, monitor="off", ui_settle=False)
            rt = VirtualRuntime()
            rt.mode = "real"
            calls = 0

            async def cap():
                nonlocal calls
                calls += 1
                return base.copy() if calls == 1 else current.copy()

            rt.capture = cap
            rt.execute = AsyncMock(return_value=ActionResult())
            store = Store(":memory:")
            engine = AgentEngine(cfg, rt, store, provider=plan)
            try:
                res = await asyncio.wait_for(engine.run_task(f"{action_type} center"), timeout=3.0)
                if changed:
                    rt.execute.assert_not_awaited()
                    assert any(e["type"] == "reobserve" for e in res["events"])
                else:
                    assert res["status"] == "done" and rt.execute.await_count == 1
            finally:
                await engine.close()
                store.close()

    asyncio.run(scenario())


# 7 & 8. Drag, scroll, VisualSession, and RealRuntime target_guard checks
def test_drag_scroll_and_visual_session_validation():
    base = _make_img((1280, 800), (20, 30, 40))
    f1 = _packet("s_ds", 1, base)

    # Drag end point changed -> stale even though start is unchanged
    drag_end_changed = base.copy()
    ImageDraw.Draw(drag_end_changed).rectangle((980, 620, 1020, 660), fill=(250, 200, 50))
    drag_act = {"type": "drag", "x": 200, "y": 200, "to_x": 780, "to_y": 800}
    assert scene_changed_packets(f1, _packet("s_ds", 2, drag_end_changed), drag_act) is True
    assert _turn_from(base).same_pointer_target(
        Action(type="drag", x=256, y=160, to_x=1000, to_y=640), drag_end_changed
    ) is False

    # Scroll with coordinates changed -> stale
    scroll_pt_changed = base.copy()
    ImageDraw.Draw(scroll_pt_changed).rectangle((625, 385, 655, 415), fill=(255, 255, 255))
    assert scene_changed_packets(f1, _packet("s_ds", 3, scroll_pt_changed), {"type": "scroll", "x": 500, "y": 500, "amount": 3}) is True

    # Scroll without coordinates & major structural change -> stale; unchanged -> valid
    structural_change = base.copy()
    ImageDraw.Draw(structural_change).rectangle((200, 100, 900, 600), fill=(240, 240, 240))
    assert scene_changed_packets(f1, _packet("s_ds", 4, structural_change), {"type": "scroll", "amount": 3}) is True
    assert scene_changed_packets(f1, f1, {"type": "scroll", "amount": 3}) is False
    assert _turn_from(base).same_pointer_target(Action(type="scroll", amount=3), structural_change) is False
    assert _turn_from(base).same_pointer_target(Action(type="scroll", amount=3), base) is True

    # VisualSession checks drag/scroll and passes full obs_seq validation
    class DummyVisual(VisualSession[_ThumbObs]):
        async def prepare(self, frame, *, speculative: bool = False):
            return _ThumbObs(thumbnail=frame.to_pil().resize((96, 60)).tobytes())

        async def decide(self, block, req):
            return Decision(
                action={"type": "drag", "x": 200, "y": 200, "to_x": 780, "to_y": 800},
                input_tokens=5,
                output_tokens=4,
                blocked=frozenset(),
            )

    async def visual_check():
        vs = DummyVisual(SessionConfig(session_id="s_ds", mode="realtime", task="Drag"))
        await vs.push_frame(f1)
        await vs.push_frame(_packet("s_ds", 2, drag_end_changed))
        evs = await _collect(vs.infer(TurnRequest(session_id="s_ds", turn_id="t_v", obs_seq=1, step=1, frame=f1)))
        assert evs and evs[0].kind == "error" and evs[0].data["code"] == STALE_OBSERVATION
        await vs.close()

    asyncio.run(visual_check())

    # RealRuntime enforces target_guard on drag and scroll
    rt_real = RealRuntime()
    res_drag = rt_real._execute_windows(
        Action(type="drag", x=100, y=100, to_x=200, to_y=200),
        0,
        takeover_guard=False,
        target_guard=lambda: False,
    )
    res_scroll = rt_real._execute_windows(
        Action(type="scroll", amount=3),
        0,
        takeover_guard=False,
        target_guard=lambda: False,
    )
    assert not res_drag.ok and res_drag.cancelled
    assert not res_scroll.ok and res_scroll.cancelled

    # AgentEngine passes target_guard on drag/scroll with controls and rejects pixel drift at drag end / scroll target
    async def engine_drag_scroll():
        for act_dict, mutated_img in (
            ({"type": "drag", "x": 256, "y": 160, "to_x": 1000, "to_y": 640}, drag_end_changed),
            ({"type": "scroll", "x": 640, "y": 400, "amount": 3}, scroll_pt_changed),
        ):
            for do_change in (False, True):
                plan = _ScriptProvider([act_dict], [{"type": "done", "text": "ok"}])
                cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0, monitor="off", ui_settle=False)
                rt = VirtualRuntime()
                rt.mode = "real"
                seen = 0

                async def cap():
                    nonlocal seen
                    seen += 1
                    return base.copy() if (seen == 1 or not do_change) else mutated_img.copy()

                rt.capture = cap
                rt.execute = AsyncMock(return_value=ActionResult())
                store = Store(":memory:")
                eng = AgentEngine(cfg, rt, store, provider=plan)
                try:
                    res = await asyncio.wait_for(eng.run_task(f"Run {act_dict['type']}"), timeout=3.0)
                    if do_change:
                        rt.execute.assert_not_awaited()
                        assert any(e["type"] == "reobserve" for e in res["events"])
                    else:
                        assert res["status"] == "done" and rt.execute.await_count == 1
                finally:
                    await eng.close()
                    store.close()

    asyncio.run(engine_drag_scroll())


def test_agent_rejects_gateway_action_with_mismatched_obs_seq():
    async def scenario():
        ev_list = [
            {
                "type": "action",
                "turn_id": "t_1",
                "obs_seq": 999,
                "action_id": "a_1",
                "action": {"type": "click", "x": 100, "y": 100},
            }
        ]
        idx = 0

        async def _next_event(timeout=None):
            nonlocal idx
            if idx < len(ev_list):
                item = ev_list[idx]
                idx += 1
                return item
            return {"type": "turn.completed", "turn_id": "t_1"}

        cancelled: list[tuple[str, str]] = []

        async def _cancel_turn(tid: str, reason: str = ""):
            cancelled.append((tid, reason))

        fake_gw = SimpleNamespace(
            session_id="s_gw",
            session_capabilities={},
            next_event=_next_event,
            cancel_turn=_cancel_turn,
        )
        cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0, monitor="off", ui_settle=False)
        rt = VirtualRuntime()
        rt.execute = AsyncMock(return_value=ActionResult())
        store = Store(":memory:")
        eng = AgentEngine(cfg, rt, store, provider=_ScriptProvider([{"type": "done", "text": "ok"}]))
        from openskydive.agent import SessionInfo
        sess = SessionInfo(id="s_gw", task="test", started_at=0.0)
        sess.revision = 1
        eng.session = sess
        eng._turn = _turn_from(_make_img(), obs_seq=1, obs_revision=1)
        try:
            outcome = await asyncio.wait_for(eng._consume_gateway_turn(sess, fake_gw, "t_1", set()), timeout=3.0)
            assert outcome == "stale_observation"
            assert cancelled == [("t_1", "stale_observation")]
            rt.execute.assert_not_awaited()
        finally:
            await eng.close()
            store.close()

    asyncio.run(scenario())


# 9. Typing rejected or revalidated when focus or visual typing surface changes
def test_typing_rejected_when_focus_or_surface_changes():
    base = _make_img((1280, 800), (20, 30, 40))
    dialog = base.copy()
    ImageDraw.Draw(dialog).rectangle((320, 200, 960, 560), fill=(240, 240, 240))
    caret = base.copy()
    ImageDraw.Draw(caret).rectangle((400, 300, 402, 314), fill=(255, 255, 255))

    turn = _turn_from(base)
    assert turn.same_typing_surface(dialog) is False
    assert turn.same_typing_surface(caret) is True

    async def scenario():
        # A) Non-editor task with WindowsControls.keyboard_focus shifting mid-turn
        plan = _ScriptProvider([{"type": "type", "text": "secret"}], [{"type": "done", "text": "done"}])
        cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0, monitor="off", ui_settle=False)
        rt = VirtualRuntime()
        rt.mode = "real"
        focus_hwnd = 71
        controls = rt.controls = WindowsControls(Mock(return_value=(123, 12)), Mock(return_value=123))
        controls.observe = AsyncMock(return_value=ControlSnapshot((123, 12), rt.size, ()))
        controls.keyboard_focus = Mock(side_effect=lambda _win: focus_hwnd)
        rt.execute = AsyncMock(return_value=ActionResult())
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=plan)

        async def shift_focus_on_obs(ev):
            nonlocal focus_hwnd
            if ev["type"] == "observation":
                focus_hwnd = 88

        engine.broadcaster = shift_focus_on_obs
        try:
            res = await asyncio.wait_for(engine.run_task("Type secret into search"), timeout=3.0)
            rt.execute.assert_not_awaited()
            assert res["status"] == "error"
            assert any(e["data"].get("code") == "entry_focus_changed" for e in res["events"])
        finally:
            await engine.close()
            store.close()

        # B) VirtualDesktop.focus changing externally before typing
        v_plan = _ScriptProvider([{"type": "type", "text": "hello"}], [{"type": "done", "text": "ok"}])
        rt2 = VirtualRuntime()
        rt2.desktop.open_app("notes")
        orig_execute = rt2.execute
        rt2.execute = AsyncMock(side_effect=orig_execute)
        store2 = Store(":memory:")
        engine2 = AgentEngine(cfg, rt2, store2, provider=v_plan)

        async def drop_virtual_focus(ev):
            if ev["type"] == "observation" and rt2.desktop.focus == "notes:editor":
                rt2.desktop.focus = None

        engine2.broadcaster = drop_virtual_focus
        try:
            res2 = await asyncio.wait_for(engine2.run_task("Type hello"), timeout=3.0)
            rt2.execute.assert_not_awaited()
            assert any(e["type"] == "reobserve" for e in res2["events"])
        finally:
            await engine2.close()
            store2.close()

    asyncio.run(scenario())


# 10. VirtualRuntime & BrowserRuntime compatibility (including multi-action virtual batch)
def test_virtual_and_browser_runtimes_remain_compatible():
    async def scenario():
        cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0, monitor="off", ui_settle=False)

        # A) VirtualRuntime multi-step turn where turn 1 clicks Notes (focuses editor), turn 2 types, turn 3 finishes
        rt = VirtualRuntime()
        nx, ny = rt.desktop.icon_rect(0)[:2]
        plan = _ScriptProvider(
            [{"type": "click", "x": nx + 20, "y": ny + 20}],
            [{"type": "type", "text": "phase2 ok"}],
            [{"type": "done", "text": "all set"}],
        )
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=plan)
        try:
            res = await asyncio.wait_for(engine.run_task("Open Notes and write phase2 ok"), timeout=4.0)
            assert res["status"] == "done"
            assert "phase2 ok" in rt.desktop.notes_text
            obs_evs = [e["data"] for e in res["events"] if e["type"] == "observation"]
            assert [o["obs_revision"] for o in obs_evs] == [1, 2, 3]
        finally:
            await engine.close()
            store.close()

        # B) BrowserRuntime via AgentEngine without triggering unsupported target_guard kwargs
        brt = BrowserRuntime("https://example.org/", (800, 600))
        frame_bytes = encode_jpeg(_make_img((800, 600), (10, 20, 30)))

        async def press(key):
            asyncio.get_running_loop().call_soon(brt.frames.put, frame_bytes)

        brt._page = SimpleNamespace(
            is_closed=lambda: False,
            url="https://example.org/app",
            keyboard=SimpleNamespace(press=press),
        )
        brt.frames.put(frame_bytes)
        b_plan = _ScriptProvider([{"type": "key", "keys": "Enter"}], [{"type": "done", "text": "pressed"}])
        b_store = Store(":memory:")
        b_engine = AgentEngine(cfg, brt, b_store, provider=b_plan)
        try:
            b_res = await asyncio.wait_for(b_engine.run_task("Press enter in page"), timeout=4.0)
            assert b_res["status"] == "done"
        finally:
            await b_engine.close()
            b_store.close()
            await brt.aclose()

    asyncio.run(scenario())


# 11. Protected window and confirmation safety remain intact alongside stale guards
def test_confirmation_and_protected_window_safety_intact():
    async def scenario():
        # A) Confirmation denial blocks click
        plan = _ScriptProvider([{"type": "click", "x": 100, "y": 100}], [{"type": "done", "text": "done"}])
        cfg = Settings(
            local_fast_commands=False, cursor_speed=0, step_delay_ms=0,
            monitor="off", ui_settle=False, policy="strict",
        )
        rt = VirtualRuntime()
        rt.mode = "real"
        rt.foreground_window_title = lambda: "Safe App"
        rt.execute = AsyncMock(return_value=ActionResult())
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=plan)

        async def deny(ev):
            if ev["type"] == "confirm_request":
                engine.resolve_confirmation(False, ev["data"]["request_id"])

        engine.broadcaster = deny
        try:
            res = await asyncio.wait_for(engine.run_task("Click button"), timeout=3.0)
            rt.execute.assert_not_awaited()
            assert res["status"] in {"done", "stopped", "error"}
        finally:
            await engine.close()
            store.close()

        # B) Settings / protected window never leaks observation or executes
        rt2 = VirtualRuntime()
        rt2.mode = "real"
        rt2.foreground_window_title = lambda: r"C:\secret\.openskydive\config.json - Editor"
        rt2.execute = AsyncMock(return_value=ActionResult())
        plan2 = _ScriptProvider([{"type": "done", "text": "should not run"}])
        store2 = Store(":memory:")
        engine2 = AgentEngine(cfg, rt2, store2, provider=plan2)
        try:
            res2 = await asyncio.wait_for(engine2.run_task("Click settings"), timeout=3.0)
            assert not plan2.requests
            rt2.execute.assert_not_awaited()
            assert res2["status"] == "error"
        finally:
            await engine2.close()
            store2.close()

        # C) OpenSkydive Settings window via capture_foreground also blocks typing via focus_guard
        cfg_bal = Settings(
            local_fast_commands=False, cursor_speed=0, step_delay_ms=0,
            monitor="off", ui_settle=False, policy="balanced",
        )
        rt3 = VirtualRuntime()
        rt3.mode = "real"
        rt3.foreground_window_title = lambda: "Notepad"
        rt3.capture_foreground = lambda: ("OpenSkydive Settings", True)
        rt3.execute = AsyncMock(return_value=ActionResult())
        plan3 = _ScriptProvider([{"type": "type", "text": "secret"}], [{"type": "done", "text": "blocked"}])
        store3 = Store(":memory:")
        engine3 = AgentEngine(cfg_bal, rt3, store3, provider=plan3)
        try:
            res3 = await asyncio.wait_for(engine3.run_task("Type secret"), timeout=3.0)
            rt3.execute.assert_not_awaited()
            assert any("Focus guard blocked" in str(e["data"].get("detail", "")) for e in res3["events"] if e["type"] == "action")
        finally:
            await engine3.close()
            store3.close()

    asyncio.run(scenario())


def test_window_bounds_move_detected_without_flash_and_vision_only_never_queries_bounds():
    async def scenario():
        started = asyncio.Event()

        class DelayedProvider(Provider):
            async def stream_raw(self, ctx: PlanContext):
                self.calls = getattr(self, "calls", 0) + 1
                if self.calls == 1:
                    started.set()
                    await asyncio.sleep(0.06)
                    yield json.dumps({"actions": [{"type": "click", "x": 150, "y": 150}]})
                else:
                    yield json.dumps({"actions": [{"type": "done", "text": "reobserved"}]})

        rt = VirtualRuntime()
        rt.mode = "real"
        bounds = (100, 100, 700, 500)
        rt.foreground_bounds = Mock(side_effect=lambda: bounds)
        rt.foreground_window_id = lambda: (123, 45)
        rt.foreground_window_title = lambda: "Notepad"
        rt.execute = AsyncMock(return_value=ActionResult())
        cfg = Settings(
            local_fast_commands=False,
            cursor_speed=0,
            step_delay_ms=0,
            monitor="off",
            ui_settle=False,
        )
        assert cfg.flash_desktop is False
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=DelayedProvider())

        async def move_win():
            nonlocal bounds
            await started.wait()
            bounds = (260, 220, 860, 620)

        try:
            res, _ = await asyncio.wait_for(
                asyncio.gather(engine.run_task("Click inside window"), move_win()),
                timeout=3.0,
            )
            rt.execute.assert_not_awaited()
            assert res["status"] == "error"
            assert any(e["data"].get("cause") == "window_moved" or e["data"].get("reason") == "window_geometry_changed"
                       for e in res["events"] if e["type"] in {"error", "reobserve"})
        finally:
            await engine.close()
            store.close()

        # In vision_only=True, foreground_bounds() must never be queried
        rt_v = VirtualRuntime()
        rt_v.mode = "real"
        rt_v.foreground_bounds = Mock(return_value=(100, 100, 700, 500))
        rt_v.execute = AsyncMock(return_value=ActionResult())
        store_v = Store(":memory:")
        cfg_v = Settings(
            local_fast_commands=False,
            cursor_speed=0,
            step_delay_ms=0,
            monitor="off",
            ui_settle=False,
            vision_only=True,
        )
        eng_v = AgentEngine(cfg_v, rt_v, store_v, provider=_ScriptProvider([{"type": "done", "text": "ok"}]))
        try:
            res_v = await asyncio.wait_for(eng_v.run_task("Inspect"), timeout=3.0)
            assert res_v["status"] == "done"
            rt_v.foreground_bounds.assert_not_called()
        finally:
            await eng_v.close()
            store_v.close()

    asyncio.run(scenario())


def test_windows_multi_action_click_then_type_allows_intra_turn_focus_change():
    async def scenario():
        # A) Two separate turns: Turn 1 clicks -> focuses hwnd 20, Turn 2 re-observes focus 20 -> types cleanly
        plan_turns = _ScriptProvider(
            [{"type": "click", "x": 100, "y": 100}],
            [{"type": "type", "text": "hello"}],
            [{"type": "done", "text": "ok"}],
        )
        cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0, monitor="off", ui_settle=False)
        rt = VirtualRuntime()
        rt.mode = "real"
        rt.foreground_window_title = lambda: "Notepad"
        controls = rt.controls = WindowsControls(Mock(return_value=(123, 12)), Mock(return_value=123))
        controls.observe = AsyncMock(return_value=ControlSnapshot((123, 12), rt.size, ()))
        focus_hwnd = 10
        controls.keyboard_focus = Mock(side_effect=lambda _w: focus_hwnd)

        async def execute(action, **kwargs):
            nonlocal focus_hwnd
            if action.type == "click":
                focus_hwnd = 20
            elif action.type == "type":
                assert kwargs["target_guard"]()
            return ActionResult()

        rt.execute = AsyncMock(side_effect=execute)
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=plan_turns)
        try:
            res = await asyncio.wait_for(engine.run_task("Click field and type hello"), timeout=3.0)
            assert res["status"] == "done"
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["click", "type"]
        finally:
            await engine.close()
            store.close()

        # B) Legacy realtime multi-action batch [click, type] in a single turn with focus shift after click
        focus_hwnd_rt = 10
        batch_provider = _ScriptProvider(
            [{"type": "click", "x": 100, "y": 100}, {"type": "type", "text": "batch ok"}],
            [{"type": "done", "text": "ok"}],
        )

        class _RealtimeBatchAdapter(LocalVllmRealtimeAdapter):
            async def open(self, cfg: SessionConfig):
                sess = await super().open(cfg)
                sess.provider = batch_provider
                return sess

        registry = AdapterRegistry()
        registry.register(
            _RealtimeBatchAdapter(
                format="json",
                audio=False,
                route="local-realtime",
                profiles=("auto", "realtime", "local-realtime"),
            )
        )
        gw = create_gateway_app(registry=registry, stt=GatewaySTT(backend="off"))
        rt2 = VirtualRuntime()
        rt2.mode = "real"
        rt2.foreground_window_title = lambda: "Notepad"
        controls2 = rt2.controls = WindowsControls(Mock(return_value=(123, 12)), Mock(return_value=123))
        controls2.observe = AsyncMock(return_value=ControlSnapshot((123, 12), rt2.size, ()))
        controls2.keyboard_focus = Mock(side_effect=lambda _w: focus_hwnd_rt)

        async def execute_rt(action, **kwargs):
            nonlocal focus_hwnd_rt
            if action.type == "click":
                focus_hwnd_rt = 20
            elif action.type == "type":
                assert kwargs["target_guard"]()
            return ActionResult()

        rt2.execute = AsyncMock(side_effect=execute_rt)
        store2 = Store(":memory:")
        async with TestServer(gw) as server:
            cfg2 = Settings(
                local_fast_commands=False,
                cursor_speed=0,
                step_delay_ms=0,
                monitor="off",
                ui_settle=False,
                gateway_url=str(server.make_url("/")),
                gateway_profile="realtime",
                realtime=True,
            )
            eng2 = AgentEngine(cfg2, rt2, store2)
            try:
                res2 = await asyncio.wait_for(eng2.run_task("Click field and type batch ok"), timeout=4.0)
                assert res2["status"] == "done"
                assert [c.args[0].type for c in rt2.execute.await_args_list] == ["click", "type"]
            finally:
                await eng2.close()
                store2.close()

    asyncio.run(scenario())
