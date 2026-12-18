"""Tests for L0 local command bypass, Guide read-only mode, grounding refiner,
vLLM APC/silence-gating/light-CoT upgrades, and Windows input hardening.
"""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from aiohttp import web
from PIL import Image

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult, Runtime
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway.adapters import SessionConfig, TurnRequest
from openskydive.gateway.local_realtime import LocalVllmRealtimeSession
from openskydive.grounding import (
    GroundingRefiner,
    compute_zoom_crop,
    find_local_anchor,
    map_crop_norm1000_to_screen,
    parse_norm1000_point,
)
from openskydive.local_commands import LocalCommandRouter
from openskydive.protocol import FramePacket
from openskydive.providers.base import PlanContext, Provider
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.safety import SafetyPolicy, downgrade_for_guide
from openskydive.store import Store


class _CountingFailProvider(Provider):
    name = "fail-if-called"

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.calls += 1
        raise AssertionError("Provider should not have been called for an L0 local command")
        yield ""


class _ScriptedProvider(Provider):
    name = "scripted"

    def __init__(self, payloads: list[str]) -> None:
        super().__init__()
        self._payloads = list(payloads)

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        if self._payloads:
            yield self._payloads.pop(0)
        else:
            yield json.dumps({"action": {"type": "done", "text": "finished"}})


class _SpyRuntime(Runtime):
    mode = "virtual"

    def __init__(self, *, elements: list[dict[str, Any]] | None = None) -> None:
        self._size = (1000, 800)
        self.captures = 0
        self.executed: list[Action] = []
        self._elements = elements or []

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    async def capture(self) -> Image.Image:
        self.captures += 1
        return Image.new("RGB", self._size, (240, 240, 245))

    async def execute(self, action: Action, **kwargs: Any) -> ActionResult:
        self.executed.append(action)
        return ActionResult(True, f"ran {action.type}")

    def metadata(self) -> dict[str, Any]:
        return {"mode": "virtual", "elements": list(self._elements)}


# ----------------------------------------------------------------- L0 commands
def test_explicit_web_addresses_and_spoken_directions() -> None:
    router = LocalCommandRouter()
    for command, url in [
        ("打开 example.com。", "https://example.com"),
        ("visit https://Example.org/A/Site?ID=1#Area", "https://Example.org/A/Site?ID=1#Area"),
        ("open http://localhost:8080/a", "http://localhost:8080/a"),
        ("打开 play2048.co", "https://play2048.co"),
    ]:
        result = router.match(command, runtime_mode="real")
        assert result and result[0].action.type == "open_app" and result[0].action.text == url
        assert router.match(command, runtime_mode="virtual") is None
    for command in [
        "open 2048", "open cmd.exe", "open example.txt", "open file:///private", "open https://",
        "open https://user:pass@example.org", "open https://example.org and press enter",
        "visit https://example.org:70000", "visit https://example.org\\path", "openexample.com",
        "不要按上", "保持向上", "大概十个左右",
        "点开任务栏里的浏览器。", "打开任务栏里的浏览器。", "打开桌面上的微信。", "切换到浏览器",
        "点击新游戏，按方向键上下", "不要按上下左右", "好，打开浏览器？", "type abc and press enter",
        "open the browser on the taskbar", "open chrome and find a game",
        "open chrome and type hello", "打开浏览器并输入测试然后回车", "打开微信然后输入你好",
        "type a query in the address bar", "type test in the search box",
    ]:
        assert router.match(command, runtime_mode="real") is None, command
    result = router.match("听我指挥，按方向键下。", runtime_mode="real")
    assert result and [plan.action.keys for plan in result[:-1]] == ["down"]
    launch = router.match("打开浏览器。", runtime_mode="real")
    assert launch and launch[0].action.type == "open_app" and launch[0].action.text == "browser"


def test_local_command_router_english_chinese_and_followup() -> None:
    now = [100.0]
    router = LocalCommandRouter(clock=lambda: now[0])

    plans = router.match("Hey Opensky, scroll down a little please", screen_size=(1280, 800))
    assert plans is not None
    assert plans[0].action.type == "scroll" and plans[0].action.amount == 3
    router.record_completed(plans[0].action)

    # Follow-up within 15 s reuses scroll direction.
    now[0] = 105.0
    follow = router.match("再多滚一点", screen_size=(1280, 800))
    assert follow is not None
    assert follow[0].action.type == "scroll" and follow[0].action.amount == 3

    # Expired follow-up falls back to VLM.
    now[0] = 130.0
    assert router.match("a little more") is None

    # Chinese shortcut + literal label + compound rejection.
    zh_tab = router.match("新建标签页")
    assert zh_tab is not None and zh_tab[0].action.type == "key"

    lbl = router.match("label Look here")
    assert lbl is not None and lbl[0].action.type == "annotate" and lbl[0].action.text == "Look here"

    # Multi-step tasks must NOT bypass the planner.
    assert router.match("scroll down and then click Save") is None
    assert router.match("Write a note: hello") is None


def test_l0_bypass_zero_screenshot_and_safety_enforced(tmp_path: Path) -> None:
    rt = _SpyRuntime()
    store = Store(tmp_path / "l0.db")
    prov = _CountingFailProvider()
    engine = AgentEngine(Settings(local_fast_commands=True, monitor="off"), rt, store, provider=prov)

    # Benign L0 scroll: zero captures, zero model calls.
    res = asyncio.run(engine.run_task("Scroll down"))
    assert res["status"] == "done"
    assert rt.captures == 0
    assert prov.calls == 0
    assert len(rt.executed) == 1 and rt.executed[0].type == "scroll"
    assert any(ev["type"] == "tier" and ev["data"].get("tier") == "L0" for ev in res["events"])

    # Catastrophic L0 type command MUST still be blocked by TwoTierSafety!
    res_block = asyncio.run(engine.run_task("type rm -rf /"))
    assert res_block["status"] == "done"
    assert prov.calls == 0
    assert len(rt.executed) == 1  # still only the previous scroll; rm -rf / never executed
    assert any(ev["type"] == "safety" and ev["data"].get("decision") == "block" for ev in res_block["events"])


# ------------------------------------------------------------- Guide mode
def test_guide_mode_downgrades_inputs_in_code(tmp_path: Path) -> None:
    click_act = Action(type="click", x=200, y=300, label="Send button")
    drag_act = Action(type="drag", x=10, y=20, to_x=300, to_y=400, label="Move card")
    type_act = Action(type="type", text="hello")

    d_click = downgrade_for_guide(click_act)
    assert d_click.type == "annotate" and d_click.shape == "circle" and d_click.x == 200 and d_click.y == 300
    d_drag = downgrade_for_guide(drag_act)
    assert d_drag.type == "annotate" and d_drag.shape == "arrow" and d_drag.to_x == 300
    d_type = downgrade_for_guide(type_act)
    assert d_type.type == "annotate" and d_type.shape == "text"

    # Direct SafetyPolicy check in guide mode also blocks any raw input.
    pol = SafetyPolicy("guide")
    assert pol.assess(click_act).decision == "block"
    assert pol.assess(d_click).decision == "allow"

    # End-to-end engine check: model tries to click + type, Guide turns both into annotate.
    rt = _SpyRuntime()
    store = Store(tmp_path / "guide.db")
    prov = _ScriptedProvider(
        [
            json.dumps({"action": {"type": "click", "x": 150, "y": 250, "label": "Save"}}),
            json.dumps({"action": {"type": "type", "text": "secret"}}),
            json.dumps({"action": {"type": "done", "text": "shown"}}),
        ]
    )
    settings = Settings(policy="guide", monitor="off", local_fast_commands=False)
    engine = AgentEngine(settings, rt, store, provider=prov)
    res = asyncio.run(engine.run_task("Show me Save"))
    assert res["status"] == "done"
    assert len(rt.executed) == 2
    assert all(a.type == "annotate" for a in rt.executed)


# ----------------------------------------------------------- Grounding refiner
def test_grounding_local_anchor_and_crop_math() -> None:
    meta = {
        "elements": [
            {"label": "Start listening button", "box": [600, 400, 800, 460]},
            {"label": "Duplicate", "box": [10, 10, 50, 30]},
            {"label": "Duplicate", "box": [100, 10, 150, 30]},
        ]
    }
    # Unique normalized match ("Start listening" matches "Start listening button").
    assert find_local_anchor("the Start listening button", meta) == (700, 430)
    # Ambiguous duplicate must return None.
    assert find_local_anchor("Duplicate", meta) is None

    crop = compute_zoom_crop((1920, 1080), (960, 540))
    assert crop[2] - crop[0] >= 480 and crop[3] - crop[1] >= 360
    mapped = map_crop_norm1000_to_screen((500, 500), crop, (1920, 1080))
    assert abs(mapped[0] - 960) <= 2 and abs(mapped[1] - 540) <= 2
    assert parse_norm1000_point("[(724, 900)]") == (724, 900)
    assert parse_norm1000_point("[1200, 500]") is None
    assert parse_norm1000_point("[500, 500] or [600, 450]") is None


def test_grounding_rejects_unavailable_click_anchors_but_can_highlight_disabled_controls() -> None:
    valid = {"label": "Save", "rect": [40, 40, 60, 80], "enabled": True, "visible": True}
    assert find_local_anchor("Save", {"elements": [valid]}) == (50, 60)
    for flags in ({"hidden": True}, {"visible": False}, {"offscreen": True}, {"disabled": True}, {"enabled": False}):
        item = {**valid, **flags}
        assert find_local_anchor("Save", {"targets": [item]}) is None
        for pair in ([valid, item], [item, valid]):
            assert find_local_anchor("Save", {"ui_elements": pair}) is None
        expected = (50, 60) if "enabled" in flags or "disabled" in flags else None
        assert find_local_anchor("Save", {"elements": [item]}, allow_disabled=True) == expected

    async def check():
        refiner = GroundingRefiner()
        meta = {"elements": [{**valid, "enabled": False}]}
        for action_type in ("click", "double_click", "right_click", "annotate"):
            action = Action(type=action_type, label="Save", x=5, y=10)
            result = await refiner.refine(action, screen=None, screen_size=(100, 100), runtime_metadata=meta)
            if action_type == "annotate":
                assert result.refined_xy == (50, 60)
            else:
                assert not result.refined and result.action == action

    asyncio.run(check())


def test_grounding_rejects_bad_geometry_and_keeps_confirmed_click(monkeypatch) -> None:
    action = Action(type="click", x=50, y=60, label="Export")
    valid = {"name": "Export", "box": [40, 40, 60, 80]}
    for bad in ({"box": [0, None, 80, 40]}, {"x": float("inf"), "y": 1}, {"x": 0, "y": 0, "w": 4}):
        item = {"name": "Export", **bad}
        assert find_local_anchor("Export", {"elements": [item]}) is None
        assert find_local_anchor("Export", {"elements": [item, valid]}) is None

    async def fail(*_args):
        raise AssertionError("already verified locally")

    refiner = GroundingRefiner(base_url="http://127.0.0.1:11434", model="fake")
    monkeypatch.setattr(refiner, "_query_grounder", fail)
    result = asyncio.run(refiner.refine(
        action, screen=Image.new("RGB", (100, 100)), screen_size=(100, 100), runtime_metadata={"elements": [valid]}
    ))
    assert not result.refined and result.action == action
    for x in (-1, 100):
        result = asyncio.run(GroundingRefiner().refine(
            action, screen=None, screen_size=(100, 100),
            runtime_metadata={"elements": [{"name": "Export", "x": x, "y": 60}]},
        ))
        assert not result.refined and result.action == action


def test_grounding_zoom_remote_grounder_and_engine_integration(tmp_path: Path) -> None:
    async def run() -> None:
        received: list[dict[str, Any]] = []

        async def handle_chat(request: web.Request) -> web.Response:
            body = await request.json()
            received.append(body)
            # Point at the exact center [500, 500] of the zoom crop (or [750, 500]).
            return web.json_response({"choices": [{"message": {"content": "[750, 500]"}}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        try:
            rt = _SpyRuntime()
            store = Store(tmp_path / "ground.db")
            prov = _ScriptedProvider(
                [
                    json.dumps({"action": {"type": "click", "x": 500, "y": 400, "label": "Mute microphone"}}),
                    json.dumps({"action": {"type": "done", "text": "clicked"}}),
                ]
            )
            settings = Settings(
                monitor="off",
                local_fast_commands=False,
                grounding_anchor=False,
                grounder_base_url=f"http://127.0.0.1:{port}/v1",
                grounder_model="qwen3-vl:2b-instruct",
                grounder_zoom_crop=True,
            )
            engine = AgentEngine(settings, rt, store, provider=prov)
            try:
                res = await engine.run_task("Click Mute microphone")
            finally:
                await engine.close()
            assert res["status"] == "done"
            assert len(received) == 1
            assert len(rt.executed) == 1
            # Original was x=500; zoom crop centered at 500 with [750, 500] shifts x rightward > 500.
            assert rt.executed[0].x is not None and rt.executed[0].x > 580
            assert any(
                ev["type"] == "grounding" and ev["data"].get("source") == "zoom_grounder"
                for ev in res["events"]
            )
        finally:
            await runner.cleanup()

    asyncio.run(run())


# ------------------------------------------- vLLM APC, Light CoT, audio gating
def test_openai_compat_light_cot_and_stateful_apc() -> None:
    img = Image.new("RGB", (640, 400), (20, 30, 40))
    prov = OpenAICompatProvider(
        model="local-omni",
        base_url="http://127.0.0.1:8000/v1",
        api_key="local",
        compact=True,
        compact_thought=True,
        kv_mode="stateful",
        max_prefix_turns=3,
    )
    ctx1 = PlanContext(task="Open settings", step=1, screen=img, screen_size=(640, 400))
    p1 = prov._payload(ctx1)
    assert len(p1["messages"]) == 2
    text1 = p1["messages"][1]["content"][-1]["text"]
    assert "think:" in text1

    # Simulate committed turn 1 into APC prefix state.
    prov._apc_messages = [*p1["messages"], {"role": "assistant", "content": "think: click gear\nclick 500 40 Settings"}]
    prov._apc_turns = 1

    ctx2 = PlanContext(task="Open settings", step=2, screen=img, screen_size=(640, 400))
    p2 = prov._payload(ctx2)
    # Turn 2 preserves byte-identical prefix [system, user_1, asst_1] + new user_2 for vLLM APC hit.
    assert len(p2["messages"]) == 4
    assert p2["messages"][:2] == p1["messages"]
    assert p2["messages"][2]["role"] == "assistant"


def test_vllm_realtime_silence_gating_and_frame_dedup() -> None:
    async def run() -> None:
        seen_audio: list[bool] = []

        async def handle_chat(request: web.Request) -> web.Response:
            body = await request.json()
            user_content = body["messages"][-1]["content"]
            has_audio = any(isinstance(p, dict) and p.get("type") == "input_audio" for p in user_content)
            seen_audio.append(has_audio)
            return web.json_response({"choices": [{"message": {"content": "done ok"}}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        try:
            cfg = SessionConfig(session_id="s1", task="Check screen", mode="realtime")
            sess = LocalVllmRealtimeSession(
                cfg,
                base_url=f"http://127.0.0.1:{port}/v1",
                fmt="compact",
                kv_mode="single",
            )
            # Frame deduplication: two identical JPEGs count as 1 received + 1 deduped.
            from io import BytesIO

            buf = BytesIO()
            Image.new("RGB", (320, 200), (10, 20, 30)).save(buf, format="JPEG")
            jpeg = buf.getvalue()
            f1 = FramePacket(
                session_id="s1",
                frame_seq=1,
                capture_ts_ms=1,
                mime="image/jpeg",
                width=320,
                height=200,
                screen_width=320,
                screen_height=200,
                data=jpeg,
            )
            f2 = FramePacket(
                session_id="s1",
                frame_seq=2,
                capture_ts_ms=2,
                mime="image/jpeg",
                width=320,
                height=200,
                screen_width=320,
                screen_height=200,
                data=jpeg,
            )
            await sess.push_frame(f1)
            await sess.push_frame(f2)
            assert sess._frames_received == 1
            assert sess._frames_deduped == 1

            try:
                # Turn 1: pure silence PCM16 should be dropped by silence gating.
                await sess.push_audio(b"\x00\x00" * 1600)
                evs1 = [ev async for ev in sess.infer(TurnRequest(turn_id="t1", session_id="s1", step=1, obs_seq=2, frame=f2))]
                assert any(ev.kind == "turn_completed" for ev in evs1)
                assert seen_audio[-1] is False
                assert sess._audio_silence_dropped == 1

                # Turn 2: audible tone PCM16 must pass through as WAV input_audio.
                loud = struct.pack("<" + "h" * 800, *([6000, -6000] * 400))
                await sess.push_audio(loud)
                evs2 = [ev async for ev in sess.infer(TurnRequest(turn_id="t2", session_id="s1", step=2, obs_seq=2, frame=f2))]
                assert any(ev.kind == "turn_completed" for ev in evs2)
                assert seen_audio[-1] is True
            finally:
                await sess.close()
        finally:
            await runner.cleanup()

    asyncio.run(run())


# ---------------------------------------------- Windows gamepad VK filter
def test_windows_typing_ignores_gamepad_vks(monkeypatch: pytest.MonkeyPatch) -> None:
    from openskydive.backends import real as real_mod

    if not real_mod.IS_WIN:
        pytest.skip("Windows-only helper test")
    rt = object.__new__(real_mod.RealRuntime)

    class _FakeUser32:
        def __init__(self, active_vks: set[int]) -> None:
            self.active = active_vks

        def GetAsyncKeyState(self, vk: int) -> int:
            return 0x8000 if vk in self.active else 0

    # Gamepad VK (0xC3 = VK_GAMEPAD_A) must be ignored.
    monkeypatch.setattr(real_mod, "_user32", _FakeUser32({0xC3, 0xD5}))
    assert rt.user_typing_win() is False

    # Normal keyboard VK (0x41 = 'A') must be detected.
    monkeypatch.setattr(real_mod, "_user32", _FakeUser32({0x41}))
    assert rt.user_typing_win() is True


# ----------------------------------------- Client gateway URL-only integration
def test_normalize_gateway_url_variants() -> None:
    from openskydive.config import gateway_health_url, normalize_gateway_url

    assert normalize_gateway_url("") == ""
    assert normalize_gateway_url("127.0.0.1:8780") == "ws://127.0.0.1:8780/gateway/v1/ws"
    assert normalize_gateway_url("http://127.0.0.1:8780/") == "ws://127.0.0.1:8780/gateway/v1/ws"
    assert normalize_gateway_url("https://gw.example.com") == "wss://gw.example.com/gateway/v1/ws"
    assert normalize_gateway_url("ws://127.0.0.1:8780/gateway/v1/health") == "ws://127.0.0.1:8780/gateway/v1/ws"
    assert gateway_health_url("127.0.0.1:8780") == "http://127.0.0.1:8780/gateway/v1/health"
    assert gateway_health_url("https://gw.example.com") == "https://gw.example.com/gateway/v1/health"


def test_client_set_only_gateway_url_and_probe(tmp_path: Path) -> None:
    from aiohttp.test_utils import TestClient, TestServer

    from openskydive.gateway.adapters import AdapterRegistry, StepProviderAdapter
    from openskydive.gateway.server import create_gateway_app
    from openskydive.providers.mock import MockProvider
    from openskydive.server import create_app

    async def run() -> None:
        reg = AdapterRegistry()
        reg.register(StepProviderAdapter(provider_factory=MockProvider, route="mock-step"))
        gw_app = create_gateway_app(registry=reg, auth_tokens=set())

        async with TestServer(gw_app) as gw_server:
            shorthand = f"127.0.0.1:{gw_server.port}"
            settings = Settings(provider="openai", api_key="", local_fast_commands=False)
            app = create_app(
                settings=settings,
                runtime=VirtualRuntime(),
                store=Store(tmp_path / "gw_client.db"),
                persist_settings=False,
            )
            async with TestClient(TestServer(app)) as cli:
                # 1) Probe with shorthand host:port (no ws://, no path, no token).
                resp = await cli.post("/api/gateway/test", json={"gateway_url": shorthand})
                assert resp.status == 200
                probe = await resp.json()
                assert probe["ok"] is True
                assert probe["gateway_url"] == f"ws://{shorthand}/gateway/v1/ws"
                assert "step" in probe["modes"]

                # 2) Save ONLY gateway_url in client settings -> immediately switches to gateway mode.
                put = await cli.put("/api/settings", json={"gateway_url": shorthand})
                assert put.status == 200
                saved = await put.json()
                assert saved["gateway_url"] == f"ws://{shorthand}/gateway/v1/ws"
                assert saved["provider"] == "gateway"

                # 3) Run a real task via gateway with zero client API keys.
                st = await cli.get("/api/status")
                status_data = await st.json()
                assert status_data["status"]["gateway_mode"] is True

                start = await cli.post("/api/session/start", json={"text": "Write a note: gateway ok"})
                assert start.status == 200
                sid = (await start.json())["session_id"]

                for _ in range(80):
                    await asyncio.sleep(0.05)
                    detail = await (await cli.get(f"/api/sessions/{sid}")).json()
                    if detail["session"]["status"] != "running":
                        break
                assert detail["session"]["status"] == "done"

    asyncio.run(run())


def test_pre_session_native_audio_flushes_to_vllm_gateway(tmp_path: Path) -> None:
    from aiohttp.test_utils import TestClient, TestServer

    from openskydive.gateway.adapters import AdapterRegistry
    from openskydive.gateway.local_realtime import LocalVllmRealtimeAdapter
    from openskydive.gateway.server import create_gateway_app
    from openskydive.server import create_app

    async def run() -> None:
        received_audio_wav: list[bool] = []

        async def fake_vllm(request: web.Request) -> web.Response:
            body = await request.json()
            user_content = body["messages"][-1]["content"]
            has_audio = any(isinstance(p, dict) and p.get("type") == "input_audio" for p in user_content)
            received_audio_wav.append(has_audio)
            return web.json_response({"choices": [{"message": {"content": "done audio received"}}]})

        vllm_app = web.Application()
        vllm_app.router.add_post("/v1/chat/completions", fake_vllm)

        async with TestServer(vllm_app) as vllm_srv:
            reg = AdapterRegistry()
            reg.register(LocalVllmRealtimeAdapter(base_url=str(vllm_srv.make_url("/v1")), format="compact"))
            gw_app = create_gateway_app(registry=reg, auth_tokens=set())

            async with TestServer(gw_app) as gw_srv:
                settings = Settings(
                    gateway_url=f"127.0.0.1:{gw_srv.port}",
                    gateway_profile="local-realtime",
                    local_fast_commands=False,
                )
                app = create_app(
                    settings=settings,
                    runtime=VirtualRuntime(),
                    store=Store(tmp_path / "native_voice.db"),
                    persist_settings=False,
                )
                async with TestClient(TestServer(app)) as cli:
                    # 1) Stream raw PCM16 voice over WS BEFORE starting a task (exact HUD flow).
                    async with cli.ws_connect("/ws") as ws:
                        _snap = await ws.receive_json()
                        loud = struct.pack("<" + "h" * 800, *([5000, -5000] * 400))
                        await ws.send_bytes(loud)
                        await asyncio.sleep(0.05)

                    # 2) Start voice task without calling /api/audio/transcribe.
                    start = await cli.post(
                        "/api/session/start",
                        json={"text": "Listen to the spoken instruction in the audio clip and act on the screenshot.", "source": "voice"},
                    )
                    assert start.status == 200
                    sid = (await start.json())["session_id"]

                    for _ in range(80):
                        await asyncio.sleep(0.05)
                        detail = await (await cli.get(f"/api/sessions/{sid}")).json()
                        if detail["session"]["status"] != "running":
                            break
                    assert detail["session"]["status"] == "done"
                    assert received_audio_wav and received_audio_wav[0] is True

    asyncio.run(run())


def test_client_audio_transcribe_proxies_to_gateway_stt(tmp_path: Path) -> None:
    import io
    import wave
    from aiohttp.test_utils import TestClient, TestServer

    from openskydive.gateway.adapters import AdapterRegistry, StepProviderAdapter
    from openskydive.gateway.server import create_gateway_app
    from openskydive.gateway.stt import GatewaySTT
    from openskydive.providers.mock import MockProvider
    from openskydive.server import create_app

    class _FakeSTT(GatewaySTT):
        def __init__(self) -> None:
            super().__init__(backend="off")
            self.mode = "local"

        async def transcribe(self, audio_bytes: bytes, **kwargs: Any) -> dict[str, Any]:
            assert len(audio_bytes) > 44
            return {"ok": True, "status": 200, "latency_ms": 42, "text": "打开计算器", "backend": "fake-whisper"}

    async def run() -> None:
        reg = AdapterRegistry()
        reg.register(StepProviderAdapter(provider_factory=MockProvider, route="mock-step"))
        gw_app = create_gateway_app(registry=reg, auth_tokens={"tok-1"}, stt=_FakeSTT())

        async with TestServer(gw_app) as gw_srv:
            # Client has ONLY gateway_url + gateway_token, ZERO api_key / stt_api_key.
            settings = Settings(
                provider="openai",
                api_key="",
                stt_base_url="",
                stt_api_key="",
                gateway_url=f"127.0.0.1:{gw_srv.port}",
                gateway_token="tok-1",
            )
            app = create_app(
                settings=settings,
                runtime=VirtualRuntime(),
                store=Store(tmp_path / "gw_stt.db"),
                persist_settings=False,
            )
            async with TestClient(TestServer(app)) as cli:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(b"\x10\x00" * 400)
                resp = await cli.post(
                    "/api/audio/transcribe",
                    data=buf.getvalue(),
                    headers={"Content-Type": "audio/wav"},
                )
                assert resp.status == 200
                payload = await resp.json()
                assert payload["ok"] is True
                assert payload["text"] == "打开计算器"
                assert payload["backend"] == "fake-whisper"

    asyncio.run(run())
