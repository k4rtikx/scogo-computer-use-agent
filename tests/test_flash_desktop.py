"""Exercise the direct Flash transport with synthetic images and a loopback HTTP fixture."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from dataclasses import replace
from io import BytesIO
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualRuntime
from openskydive.backends.windows_uia import WindowsControls
from openskydive.config import Settings, load_settings, save_settings
from openskydive.control_hints import foreground_hints
from openskydive.providers.base import PlanContext, ProviderError
from openskydive.providers.factory import create_provider
from openskydive.providers.flash import FlashTurn, View, choose_view, payload
from openskydive.providers.openai_compat import _decode_inclusive
from openskydive.server import create_app
from openskydive.store import Store
from openskydive.ui_elements import Control, ControlSnapshot


URL = "https://api.deepseek.com/v1"
MODEL = "deepseek-flash"
DONE = {"type": "done", "text": "Reported by model"}
PICK = {"type": "click", "target": 101}
POINT = {"type": "click", "x": 500, "y": 500}
BOX = (24, 36, 624, 436)
WINDOW = (87654, 81234)
BUTTON = Control((87654, 92345), "Button", "Notes", (80, 90, 152, 124), True, "Invoke")


def config(**options):
    return Settings(**{
        "provider": "deepseek", "model": MODEL, "base_url": URL, "api_key": "test-fixture-only",
        "openai_json_format": "flash", "openai_tool_calling": False, "tier_mode": "L3",
        "monitor": "off", "local_fast_commands": False, "cursor_speed": 0, "ui_settle": False,
        "step_delay_ms": 0, "share_controls": True, "grounding_anchor": True,
        **options,
    })


def context(task="Click Notes", size=(800, 500), **meta):
    return PlanContext(task, 1, Image.new("RGB", size), size, metadata=meta)


def events(result, kind):
    return [event["data"] for event in result["events"] if event["type"] == kind]


def image_for(body):
    url = body["messages"][-1]["content"][-1]["image_url"]["url"]
    return Image.open(BytesIO(base64.b64decode(url.split(",")[1])))


def decode(ctx, action):
    return json.loads(_decode_inclusive(json.dumps({"action": action}), ctx))["action"]


@pytest.mark.parametrize("options", [
    {"base_url": "http://api.deepseek.com"}, {"base_url": "https://api.deepseek.com@proxy.invalid"},
    {"base_url": "https://api.deepseek.com/v1/other"}, {"model": "deepseek-chat"},
    {"tier_mode": "auto", "l2_base_url": "http://localhost:1234"}, {"tier_mode": "L1"},
])
def test_flash_refuses_an_incompatible_action_destination(options):
    with pytest.raises(ProviderError):
        create_provider(config(**options))
    assert not config(**options, gateway_url="http://localhost:9000").flash_desktop


def test_region_retains_detail_and_projects_both_drag_endpoints_once():
    ctx = context("Click the top-right button", (3840, 2160))
    window = (0, -8, 3852, 2160)
    ctx.flash = FlashTurn(choose_view(ctx, window))
    assert ctx.flash.view == View((1920, 0, 3840, 720), "region")
    body = payload(ctx, "auto")
    assert image_for(body).size == ctx.request_frame_size == (1920, 720)
    assert body["thinking"] == {"type": "disabled"}
    assert body["temperature"] == 0 and body["max_tokens"] == 512
    assert "tools" not in body and "reasoning_effort" not in body
    action = decode(ctx, {"type": "drag", "x": 0, "y": 0, "to_x": 1000, "to_y": 1000})
    assert action == {"type": "drag", "x": 1920, "y": 0, "to_x": 3839, "to_y": 719}
    assert ctx.response_frame_size == ctx.screen_size
    assert decode(ctx, POINT) == {"type": "click", "x": 2880, "y": 360}
    assert choose_view(ctx, None).encode(ctx.screen)[1] == (1728, 972)


def test_window_fallbacks_and_thinking_budget():
    ctx = context("Click Notes")
    assert choose_view(ctx, BOX) == View(BOX, "window")
    assert choose_view(ctx, (-8, -4, 784, 610)).box == (0, 0, 784, 500)
    for alternate in [replace(ctx, task="点击任务栏"), replace(ctx, corrections=["Try again"]),
                      replace(ctx, history=[{"action": {"type": "right_click"}}]),
                      replace(ctx, metadata={"mode": "virtual"}), replace(ctx, metadata={"vision_only": True})]:
        assert choose_view(alternate, BOX).kind == "screen"
    ctx.history = [{"action": {"type": "click", "label": "Last label"}, "ok": True, "effect": "unchanged"}]
    body = payload(ctx, "auto")
    assert body["reasoning_effort"] == "low" and body["thinking"]["type"] == "enabled"
    assert "temperature" not in body and body["max_tokens"] == 2560
    assert payload(context("输入" + "界" * 1000), "off")["max_tokens"] > 3000
    assert "click=sent/unchanged" in str(body) and "Last label" not in str(body)
    assert payload(ctx, "off")["thinking"]["type"] == "disabled"
    ctx.metadata["next_arrow"] = "left"
    assert payload(ctx, "auto")["thinking"]["type"] == "disabled"
    assert payload(ctx, "low")["thinking"]["type"] == "enabled"
    with pytest.raises(ProviderError):
        decode(ctx, POINT)


def test_navigation_history_is_bounded_and_latest_guidance_survives_the_thinking_boost():
    ctx = context("在浏览器里搜索")
    ctx.corrections = ["Try the other search engine"]
    ctx.history = [
        {"action": {"type": "key", "keys": "CTRL+L"}, "ok": True, "effect": "changed"},
        {"action": {"type": "type", "text": "PRIVATE STRING"}, "ok": True},
        {"action": {"type": "key", "keys": "enter"}, "ok": True},
        {"action": {"type": "key", "keys": "PRIVATE CHORD"}, "kind": "denied", "detail": "PRIVATE REASON"},
        {"action": {"type": "click", "label": "PRIVATE LABEL", "x": 734, "y": 251}, "ok": True},
    ]
    assert payload(ctx, "auto")["thinking"]["type"] == "enabled"
    ctx.flash.fresh_guidance = False
    body = payload(ctx, "auto")
    assert body["thinking"]["type"] == "disabled"
    assert "Ctrl+L" in body["messages"][0]["content"]
    summary = body["messages"][1]["content"][0]["text"]
    assert "key(ctrl+l)=sent/changed, type=sent, key(enter)=sent, key=blocked, click=sent" in summary
    assert "PRIVATE" not in summary and "734" not in summary and "251" not in summary
    assert ctx.corrections[0] in summary
    ctx.metadata["retry_truncated"] = True
    assert payload(ctx, "low")["thinking"]["type"] == "enabled"


def test_numbers_require_visible_centers_matching_both_the_screen_and_the_crop():
    outside = replace(BUTTON, name="Outside", box=(650, 112, 784, 142))
    sensitive = replace(BUTTON, name="token", box=(220, 120, 300, 150))
    ctx = context()
    snap = ControlSnapshot(WINDOW, ctx.screen_size, (BUTTON, outside, sensitive))
    ctx.metadata["control_hints"] = foreground_hints(snap, lambda _: True)
    turn = ctx.flash = FlashTurn(View(BOX, "window"))
    turn.bind(ctx, snap, 6)
    assert list(turn.targets) == [601]
    assert json.loads(turn.controls.splitlines()[-1]) == [[601, "Button", "Notes", *turn.view.normalize(*BUTTON.center)]]
    assert "Outside" not in turn.controls and "token" not in turn.controls
    assert not any(str(value) in turn.controls for value in (*WINDOW, *BUTTON.runtime_id))
    assert decode(ctx, {"type": "click", "target": 601}) == {"type": "click", "x": BUTTON.center[0], "y": BUTTON.center[1]}
    turn.bind(ctx, snap, 7)
    with pytest.raises(ProviderError):
        decode(ctx, {"type": "click", "target": 601})
    turn.bind(ctx, replace(snap, items=(*snap.items, replace(BUTTON, name="Overlap"))), 8)
    assert not turn.controls and not turn.targets
    turn.bind(ctx, None, 9)
    assert "Notes" in turn.controls and not turn.targets and "number" not in turn.controls
    ctx.metadata["vision_only"] = True
    with pytest.raises(ProviderError):
        payload(ctx, "auto")


@pytest.mark.parametrize("action", [
    {**POINT, "x": -1}, {**POINT, "x": 1001}, {**POINT, "y": False}, {**POINT, "y": 0.5},
    {**PICK, "target": True}, {**PICK, "x": 0}, PICK, {**POINT, "refine": True}, {"type": "open_app", "text": "App"},
    {**POINT, "refine": "true"}, {"type": "click"}, {"type": "key", "keys": "up", "target": 101},
])
def test_invalid_or_expired_flash_target_stops(action):
    ctx = context()
    ctx.flash = FlashTurn(View(BOX, "window"))
    with pytest.raises(ProviderError):
        decode(ctx, action)


@asynccontextmanager
async def desktop(monkeypatch, *replies, **settings):
    """Pin every action request to a local socket. The runtime cannot touch a desktop."""
    fixture = SimpleNamespace(requests=[], on_request=None, reported_model=MODEL, finish="stop")

    async def handle(request):
        body = await request.json()
        fixture.requests.append(body)
        if fixture.on_request:
            fixture.on_request()
        if len(fixture.requests) > len(replies):
            raise web.HTTPBadRequest()
        reply = replies[len(fixture.requests) - 1]
        text = reply if isinstance(reply, str) else json.dumps({"action": reply})
        events = [
            {"model": fixture.reported_model, "choices": [{"delta": {"reasoning_content": "PRIVATE THOUGHT"}}]},
            {"choices": [{"delta": {"content": text[:15]}}]},
            {"choices": [{"delta": {"content": text[15:]}, "finish_reason": fixture.finish}]},
            {"choices": [], "usage": {"prompt_cache_hit_tokens": 128, "prompt_tokens": 400, "completion_tokens": 15}},
        ]
        return web.Response(text="".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n",
                            content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle)
    async with TestServer(app) as server:
        monkeypatch.setattr("openskydive.providers.openai_compat._chat_url",
                            lambda _: str(server.make_url("/v1/chat/completions")))
        cfg, store = config(**settings), Store(":memory:")
        rt = fixture.rt = VirtualRuntime()
        rt.mode = "real"
        rt.capture = AsyncMock(return_value=Image.new("RGB", rt.size))
        rt.metadata = lambda: {"mode": "real", "active_window": "Fixture", "controls": ["HIDDEN"]}
        rt.foreground_bounds = Mock(return_value=BOX)
        rt.execute = AsyncMock(return_value=ActionResult())
        controls = rt.controls = WindowsControls(Mock(return_value=WINDOW), Mock(return_value=WINDOW[0]))
        controls.observe = AsyncMock(return_value=ControlSnapshot(WINDOW, rt.size, (BUTTON,)))
        controls.model_hints = AsyncMock(side_effect=lambda snap: foreground_hints(snap, lambda _: True))
        controls.verify = AsyncMock(return_value=True)
        controls.activate = AsyncMock(return_value=ActionResult())
        fixture.engine = engine = AgentEngine(cfg, rt, store)
        fixture.run = lambda task="Open the selected panel": asyncio.wait_for(engine.run_task(task), 6)
        try:
            yield fixture
        finally:
            await engine.close()
            store.close()
            rt.close()


@pytest.mark.parametrize("source", ["text", "voice"])
@pytest.mark.parametrize("task,label", [
    ("点击搜索结果的第一条链接。", "Visible result • Title"), ("打开第一条链接。", "Visible result • Title"),
    ("点击B站。", "哔哩哔哩"), ("打开B站。", ""), ("点击第一个标签的关闭按钮", "×"), ("点击新建标签页。", "+"),
    ("点击+。", ""), ("点击×", ""),
])
def test_flash_preserves_visual_goals_and_never_requires_a_private_name(monkeypatch, task, label, source):
    async def scenario():
        point = {**POINT, **({"label": label} if label else {})}
        async with desktop(monkeypatch, point, DONE, share_controls=False) as fx:
            fx.engine._local_router.match = Mock(side_effect=AssertionError("Unexpected local shortcut"))
            hit = replace(BUTTON, name="Accessible title not shared", box=(300, 205, 355, 250))
            controls = fx.rt.controls
            controls.observe.return_value = replace(controls.observe.return_value, items=(hit,))
            result = await asyncio.wait_for(fx.engine.run_task(task, source=source), 6)
            assert result["status"] == "done", result["events"][-4:]
            assert fx.requests[0]["messages"][-1]["content"][0]["text"].splitlines()[0] == "Task: " + task
            assert hit.name not in str(fx.requests)
            assert len(fx.requests) == (1 if task.startswith("点击") else 2)
            assert not events(result, "reobserve") and not events(result, "confirm_request")
            assert events(result, "observation")[0]["planner"] == "flash"
            assert [p["kind"] for p in events(result, "model_proposal")] == ["click"]
            assert events(result, "flash_turn")[0].get("visible_controls", 0) == 0
            fx.engine._local_router.match.assert_not_called()
            fx.rt.execute.assert_awaited_once()
            action = fx.rt.execute.await_args.args[0]
            assert (action.x, action.y) == hit.center and (action.label or "") == label
            controls.verify.assert_awaited_once()
            controls.activate.assert_not_awaited()

    asyncio.run(scenario())


def test_flash_relative_description_uses_coordinates_even_with_consented_hints(monkeypatch):
    async def scenario():
        async with desktop(monkeypatch, POINT) as fx:
            controls = fx.rt.controls
            hit = replace(BUTTON, box=(300, 205, 355, 250))
            controls.observe.return_value = replace(controls.observe.return_value, items=(hit,))
            result = await fx.run("Click the first search result")
            assert result["status"] == "done", result["events"][-4:]
            prompt, user = fx.requests[0]["messages"]
            assert '"target":number' not in prompt["content"]
            assert '[role,name,x,y]' in user["content"][0]["text"] and '"Notes"' in user["content"][0]["text"]
            fx.rt.execute.assert_awaited_once()
            controls.verify.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize("bound", [False, True])
def test_flash_refresh_distinguishes_pixel_change_from_losing_a_bound_target(monkeypatch, bound):
    async def scenario():
        async with desktop(monkeypatch, POINT, POINT, DONE, share_controls=False) as fx:
            controls = fx.rt.controls
            hit = replace(BUTTON, box=(300, 205, 355, 250))
            ready = replace(controls.observe.return_value, items=(hit,))
            empty = replace(ready, status="empty", items=())
            controls.observe.side_effect = [ready if bound else empty, empty, empty]
            old = Image.new("RGB", fx.rt.size)
            fresh = Image.new("RGB", fx.rt.size, "white")
            frames = iter([old])
            fx.rt.capture.side_effect = lambda: next(frames, fresh)
            result = await fx.run()
            assert [ev["reason"] for ev in events(result, "reobserve")] == ["control_retry"]
            assert "No input was sent" in str(fx.requests[1])
            assert image_for(fx.requests[1]).size == fx.rt.size
            if bound:
                assert result["status"] == "error" and events(result, "error")[-1]["code"] == "control_changed"
                fx.rt.execute.assert_not_awaited()
            else:
                assert result["status"] == "done", result["events"][-4:]
                fx.rt.execute.assert_awaited_once()
                sent = fx.rt.execute.await_args.args[0]
                assert (sent.x, sent.y) == tuple(n // 2 for n in fx.rt.size)

    asyncio.run(scenario())


@pytest.mark.parametrize("native", [True, False])
def test_streamed_number_is_resolved_locally_and_verified_before_dispatch(monkeypatch, native):
    async def scenario():
        async with desktop(monkeypatch, PICK, DONE, windows_uia_actions=native) as fx:
            result = await fx.run()
            assert result["status"] == "done", result["events"][-4:]
            assert len(fx.requests) == 2
            first, second = fx.requests
            assert first["model"] == MODEL and image_for(first).size == (600, 400)
            assert '[101,"Button","Notes"' in str(first) and '[201,"Button","Notes"' in str(second)
            assert '[101,"Button","Notes"' not in str(second)
            assert "PRIVATE THOUGHT" not in str(fx.requests) + str(result["events"])
            assert "HIDDEN" not in str(fx.requests)
            assert fx.rt.controls.verify.await_args.args[1] == BUTTON
            if native:
                fx.rt.controls.activate.assert_awaited_once()
                fx.rt.execute.assert_not_awaited()
            else:
                fx.rt.execute.assert_awaited_once()
                action = fx.rt.execute.await_args.args[0]
                assert (action.x, action.y) == BUTTON.center
            metrics = events(result, "flash_turn")
            assert fx.engine.status()["flash_turns"] == metrics
            assert metrics[0]["targeting"] == metrics[0]["binding"] == "number"
            assert metrics[0]["receipt_ok"] and metrics[0]["requests"] == 1
            assert metrics[0]["prompt_cache_hit_tokens"] == 128
            assert metrics[0]["first_token_ms"] <= metrics[0]["first_content_ms"] <= metrics[0]["model_ms"]
            assert "Notes" not in str(metrics)

    asyncio.run(scenario())


@pytest.mark.parametrize("vision,anchor,sharing", [(True, True, True), (False, False, True), (False, True, False)])
def test_assistance_and_disclosure_are_independent(monkeypatch, vision, anchor, sharing):
    async def scenario():
        async with desktop(monkeypatch, POINT, DONE, vision_only=vision, grounding_anchor=anchor,
                           share_controls=sharing) as fx:
            result = await fx.run()
            assert result["status"] == "done", result["events"][-4:]
            first = fx.requests[0]
            assert ("Notes" in str(first)) == (sharing and not vision)
            assert "number,role" not in str(first)
            assert image_for(first).size == (fx.rt.size if vision else (600, 400))
            if vision:
                fx.rt.foreground_bounds.assert_not_called()
                fx.rt.controls.observe.assert_not_awaited()
            action = fx.rt.execute.await_args.args[0]
            x, y = ((round((n - 1) / 2) for n in fx.rt.size) if vision else (324, 236))
            assert (action.x, action.y) == (x, y)

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["incomplete", "wrong_model", "stale_number", "window_moved", "bad_label"])
def test_no_dispatch_on_invalid_stream_or_unverified_target(monkeypatch, case):
    async def scenario():
        async with desktop(monkeypatch, PICK, PICK) as fx:
            if case == "incomplete":
                fx.finish = None
            if case == "wrong_model":
                fx.reported_model = "deepseek-chat"
            if case == "stale_number":
                fx.rt.controls.verify.return_value = False
            if case == "window_moved":
                fx.on_request = lambda: setattr(fx.rt.foreground_bounds, "return_value", (64, 36, 664, 436))
            result = await fx.run("Click Cancel" if case == "bad_label" else "Open the selected panel")
            assert result["status"] == "error", result["events"][-4:]
            fx.rt.execute.assert_not_awaited()
            fx.rt.controls.activate.assert_not_awaited()
            if case == "stale_number":
                assert len(fx.requests) == 2
                assert "No input was sent" in str(fx.requests[-1])
                assert fx.requests[-1]["thinking"]["type"] == "enabled"
                assert image_for(fx.requests[-1]).size == fx.rt.size

    asyncio.run(scenario())


@pytest.mark.parametrize("anchor", [False, True])
def test_encoder_overlaps_observation_but_only_optional_reads_expire_early(monkeypatch, anchor):
    async def scenario():
        async with desktop(monkeypatch, DONE, grounding_anchor=anchor) as fx:
            encoded = threading.Event()
            pack = FlashTurn.pack

            def signal(turn, image):
                encoded.set()
                pack(turn, image)

            async def read(*_):
                assert await asyncio.to_thread(encoded.wait, 1)
                await asyncio.sleep(0.24)
                return fx.rt.controls.observe.return_value

            monkeypatch.setattr(FlashTurn, "pack", signal)
            fx.rt.controls.observe.side_effect = read
            result = await fx.run()
            assert result["status"] == "done", result["events"][-4:]
            assert ("Notes" in str(fx.requests[0])) is anchor
            assert bool(events(result, "flash_turn")[0].get("hints_timeout")) is not anchor

    asyncio.run(scenario())


def test_optional_hint_timeout_and_pre_input_format_retry(monkeypatch):
    async def scenario():
        async with desktop(monkeypatch, '{"action":{}, "action":{}}', DONE) as fx:
            async def slow(snap):
                await asyncio.sleep(2)

            fx.rt.controls.model_hints.side_effect = slow
            result = await fx.run()
            assert result["status"] == "done", result["events"][-4:]
            assert len(fx.requests) == 2
            assert "Notes" not in str(fx.requests)
            assert fx.requests[1]["thinking"]["type"] == "enabled"
            assert events(result, "flash_turn")[0]["hints_timeout"]
            fx.rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("vision", [True, False])
def test_browser_search_remembers_distinct_keys_without_repeating_typed_text(monkeypatch, vision):
    async def scenario():
        responses = [{"type": "key", "keys": "ctrl+l"}, {"type": "type", "text": "test-query-456"},
                     {"type": "key", "keys": "enter"}, DONE]
        async with desktop(monkeypatch, *responses, vision_only=vision, share_controls=False,
                           grounding_anchor=False, local_fast_commands=True) as fx:
            result = await fx.run("在浏览器里搜索示例")
            assert result["status"] == "done", events(result, "error")
            assert len(fx.requests) == 4
            text = fx.requests[-1]["messages"][1]["content"][0]["text"]
            assert "key(ctrl+l)=sent" in text and "type=sent" in text and "key(enter)=sent" in text
            assert "test-query-456" not in text
            assert [call.args[0].type for call in fx.rt.execute.await_args_list] == ["key", "type", "key"]

    asyncio.run(scenario())


@pytest.mark.parametrize("changed", [True, False])
def test_screen_only_flash_receives_pixel_feedback_without_copying_control_state(monkeypatch, changed):
    async def scenario():
        async with desktop(monkeypatch, {"type": "key", "keys": "ctrl+l"}, DONE,
                           vision_only=True, share_controls=False, ui_settle=True, ui_settle_interval_ms=5) as fx:
            def key(*args, **kwargs):
                if changed:
                    fx.rt.capture.return_value = Image.new("RGB", fx.rt.size, "white")
                return ActionResult(True, "PRIVATE RECEIPT")

            fx.rt.execute.side_effect = key
            result = await fx.run("Focus the browser address bar")
            assert result["status"] == "done", events(result, "error")
            summary = fx.requests[-1]["messages"][1]["content"][0]["text"]
            assert ("key(ctrl+l)=sent/" + ("changed" if changed else "unchanged")) in summary
            assert "PRIVATE" not in summary and "Fixture" not in summary and "HIDDEN" not in summary
            assert fx.requests[-1]["thinking"]["type"] == "disabled"
            fx.rt.controls.observe.assert_not_awaited()
            row = {"ok": True, "effect": "selected", "detail": "PRIVATE", "window": "Fixture"}
            assert fx.engine._planner_history([row], flash_pixels=True) == [{"ok": True}]
            assert fx.engine._planner_history([{**row, "screen_changed": True}]) == [{"ok": True}]

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["extra_fields", "truncated", "repeated", "content_filter", "missing"])
def test_rejected_proposals_never_dispatch_even_if_the_prefix_is_complete(monkeypatch, case):
    async def scenario():
        invalid = {"type": "key", "keys": "enter"}
        if case == "extra_fields":
            invalid["x"] = 500
        async with desktop(monkeypatch, invalid, DONE, share_controls=False, vision_only=True) as fx:
            def response_reason():
                if case == "truncated" and len(fx.requests) == 1 or case == "repeated":
                    fx.finish = "length"
                else:
                    fx.finish = {"content_filter": "content_filter", "missing": None}.get(case, "stop")

            fx.on_request = response_reason
            result = await fx.run("Compare the visible windows")
            assert result["status"] == ("done" if case in ("extra_fields", "truncated") else "error")
            fx.rt.execute.assert_not_awaited()
            if case in ("content_filter", "missing"):
                assert len(fx.requests) == 1 and not events(result, "model_format")
                return
            assert len(fx.requests) == 2 and len(events(result, "reobserve")) == 1
            assert events(result, "model_format")[0]["reason"] == ("truncated" if case == "repeated" else case)
            assert fx.requests[0]["thinking"]["type"] == "enabled"
            assert fx.requests[1]["thinking"]["type"] == ("enabled" if case == "extra_fields" else "disabled")
            assert "rejected before input" in str(fx.requests[1])
            assert fx.rt.capture.await_count >= 2

    asyncio.run(scenario())


@pytest.mark.parametrize("approve", [True, False])
def test_distant_in_crop_refinement_requires_review_of_the_original_point(monkeypatch, approve):
    async def scenario():
        action = {**POINT, "label": "Canvas target", "refine": True}
        async with desktop(monkeypatch, action, DONE, grounding_anchor=False, share_controls=False,
                           grounder_base_url="local://holo", grounder_model="synthetic") as fx:
            async def respond(event):
                if event["type"] == "confirm_request":
                    fx.engine.resolve_confirmation(approve, event["data"]["request_id"])

            fx.engine.broadcaster = respond
            grounder = fx.engine._get_grounder()
            grounder.refine = AsyncMock(side_effect=lambda action, **_: SimpleNamespace(
                action=replace(action, x=571), refined=True, source="zoom_grounder",
                original_xy=None, refined_xy=None, crop_box=None,
            ))
            result = await fx.run()
            assert events(result, "grounding_rejected")[0]["reason"] == "distance"
            prompt, = events(result, "confirm_request")
            assert prompt["category"] == "visual_disagreement" and prompt["action"]["x"] == 324
            assert fx.rt.execute.await_count == int(approve)
            if approve:
                assert fx.rt.execute.await_args.args[0].x == 324

    asyncio.run(scenario())


@pytest.mark.parametrize("refine,outside", [(False, False), (True, False), (True, True)])
def test_local_holo_is_selective_and_cannot_leave_the_crop(monkeypatch, refine, outside):
    async def scenario():
        action = {**POINT, "label": "Canvas target", "refine": refine}
        async with desktop(monkeypatch, action, DONE, grounding_anchor=False, share_controls=False,
                           grounder_base_url="local://holo", grounder_model="synthetic") as fx:
            grounder = fx.engine._get_grounder()
            grounder.refine = AsyncMock(side_effect=lambda action, **_: SimpleNamespace(
                action=replace(action, x=8 if outside else 304), refined=True, source="zoom_grounder",
                original_xy=None, refined_xy=None, crop_box=None,
            ))
            result = await fx.run()
            assert grounder.refine.await_count == int(refine)
            if outside:
                assert result["status"] == "error"
                fx.rt.execute.assert_not_awaited()
            else:
                assert result["status"] == "done", result["events"][-4:]
                assert fx.rt.execute.await_args.args[0].x == (304 if refine else 324)

    asyncio.run(scenario())


@pytest.mark.parametrize("action", [POINT, {"type": "key", "keys": "down"}])
def test_uncertain_input_is_never_replayed_without_controls(monkeypatch, action):
    async def scenario():
        async with desktop(monkeypatch, action, action, DONE, grounding_anchor=False, share_controls=False) as fx:
            fx.rt.execute.side_effect = OSError("synthetic failure after dispatch")
            result = await fx.run()
            assert result["status"] == "error"
            assert len(fx.requests) == 1
            assert events(result, "error")[-1]["code"] in {"input_uncertain", "click_uncertain"}
            fx.rt.execute.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize("signal", ["changed", "unchanged", "toggled", "selected"])
def test_named_click_returns_distinct_evidence_without_replay(monkeypatch, signal):
    async def scenario():
        async with desktop(monkeypatch, PICK, ui_settle=True, ui_settle_interval_ms=5) as fx:
            controls = fx.rt.controls
            if signal in ("toggled", "selected"):
                item = replace(BUTTON, pattern="Toggle" if signal == "toggled" else "SelectionItem", state=0)
                controls.observe.return_value = replace(controls.observe.return_value, items=(item,))
                controls.read_effect = AsyncMock(return_value=signal)
            elif signal == "changed":
                after = fx.rt.capture.return_value.copy()
                after.paste("white", (104, 95, 128, 119))
                fx.rt.execute.side_effect = lambda *args, **kwargs: setattr(fx.rt.capture, "return_value", after) or ActionResult()
            result = await fx.run("Click Notes")
            assert result["status"] == "done", result["events"][-4:]
            assert events(result, "done")[-1]["effect"] == signal
            assert events(result, "flash_turn")[-1]["effect"] == signal
            assert len(fx.requests) == 1
            fx.rt.execute.assert_awaited_once()

    asyncio.run(scenario())


def test_animation_elsewhere_cannot_mask_an_unchanged_checkbox_or_trigger_replay(monkeypatch):
    async def scenario():
        async with desktop(monkeypatch, PICK, {**PICK, "target": 201}, ui_settle=True) as fx:
            controls = fx.rt.controls
            item = replace(BUTTON, pattern="Toggle", role="CheckBox", state=0)
            controls.observe.return_value = replace(controls.observe.return_value, items=(item,))
            controls.read_effect = AsyncMock(return_value="unchanged")

            def animate(*_, **kwargs):
                after = fx.rt.capture.return_value.copy()
                after.paste("white", (380, 0, *after.size))
                fx.rt.capture.return_value = after
                return ActionResult()

            fx.rt.execute.side_effect = animate
            result = await fx.run()
            assert result["status"] == "error"
            first, second = events(result, "flash_turn")
            assert (first["visual"], first["effect"]) == ("changed", "control_unchanged")
            assert "click=sent/unchanged" in str(fx.requests[-1])
            assert second["rejection"] == "repeated_click"
            fx.rt.execute.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize("pattern,after,expected", [
    ("Toggle", 1, "toggled"), ("SelectionItem", 1, "selected"), ("Toggle", 0, "unchanged"), ("Toggle", 2, "unknown"),
])
def test_state_readback_pins_original_identity(pattern, after, expected):
    async def scenario():
        target = replace(BUTTON, role="CheckBox", pattern=pattern, state=0)
        snapshot = ControlSnapshot(WINDOW, (800, 500), (target,))
        controls = WindowsControls(lambda: WINDOW, lambda *_: WINDOW[0])
        current = replace(target, state=after)
        client = SimpleNamespace(resolve=lambda candidate, _: candidate == current)
        controls._call = AsyncMock(side_effect=lambda check, _: check(client, lambda: True))
        assert await controls.read_effect(snapshot, target) == expected
        current = replace(current, runtime_id=(99999,))
        assert await controls.read_effect(snapshot, target) == "unknown"
        controls.close()

    asyncio.run(scenario())


def test_settings_round_trip_and_inactive_flash_during_gateway_connection(tmp_path):
    async def scenario():
        cfg = config(openai_json_format="normalized", voice_input="off")
        rt, store = VirtualRuntime(), Store(":memory:")
        app = create_app(cfg, runtime=rt, store=store, persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            async def save(**patch):
                return await client.put("/api/settings", json=patch)

            for invalid in ({"flash_thinking": "turbo"}, {"model": "deepseek-chat"}, {"base_url": "https://elsewhere.invalid"},
                            {"tier_mode": "L1"}, {"tier_mode": "auto", "l2_base_url": "http://127.0.0.1:8081"}):
                assert (await save(openai_json_format="flash", **invalid)).status == 400
            assert not cfg.flash_desktop
            result = await save(openai_json_format="flash", flash_thinking="low", connection_revision=0)
            assert result.status == 200
            data = await result.json()
            assert data["openai_json_format"] == "flash" and data["flash_thinking"] == "low"
            assert cfg.flash_desktop and data["voice_input"] == "off" and not data["api_key"]
            assert (await save(openai_json_format="normalized", connection_revision=0)).status == 409
            path = tmp_path / "flash.json"
            save_settings(cfg, path)
            reloaded = load_settings(path)
            assert reloaded.flash_desktop and reloaded.flash_thinking == "low"
            result = await save(gateway_url="ws://127.0.0.1:9000", gateway_profile="step")
            assert result.status == 200 and not cfg.flash_desktop
            assert (await result.json())["provider"] == "gateway"
            assert (await save(gateway_url="", openai_json_format="normalized")).status == 200
            assert not cfg.flash_desktop and cfg.flash_thinking == "low"

    asyncio.run(scenario())
