"""Comprehensive tests for openskydive.vision.v1, actions.v2, gateway.v1, GatewayClient, and TrajectoryRecorder."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client import GatewayClient, list_recordings
from openskydive.config import Settings
from openskydive.gateway import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterRegistry,
    AdapterSession,
    GatewayServer,
    InferenceAdapter,
    SessionConfig,
    StepProviderAdapter,
    TurnRequest,
    create_gateway_app,
)
from openskydive.protocol import (
    FRAME_TOO_LARGE,
    INVALID_ACTION,
    INVALID_FRAME,
    STALE_OBSERVATION,
    UNSUPPORTED_ACTION,
    UNSUPPORTED_MEDIA_TYPE,
    ProtocolError,
    action_norm1000_to_pixel,
    action_pixel_to_norm1000,
    canonicalize_key_chord,
    encode_frame_message,
    norm1000_to_pixel,
    pixel_to_norm1000,
    validate_canonical_key_chord,
    validate_frame_message,
    validate_norm1000_action,
)
from openskydive.providers.mock import MockProvider
from openskydive.store import Store


# ------------------------------------------------------------------ actions.v2
def test_norm1000_coordinate_math_and_strict_validation():
    assert pixel_to_norm1000(640, 1280) == 500
    assert pixel_to_norm1000(400, 800) == 500
    assert norm1000_to_pixel(0, 1280) == 0
    assert norm1000_to_pixel(999, 1280) == 1279
    assert abs(norm1000_to_pixel(500, 1280) - 640) <= 1

    valid = validate_norm1000_action({"type": "click", "x": 500, "y": 155, "label": "Notes"})
    assert valid == {"type": "click", "x": 500, "y": 155, "label": "Notes"}

    # Out-of-range coordinate must NOT be clamped.
    with pytest.raises(ProtocolError) as exc:
        validate_norm1000_action({"type": "click", "x": 1000, "y": 500})
    assert exc.value.code == INVALID_ACTION

    # Float / bool / string coordinates rejected.
    for bad_x in (500.0, "500", True):
        with pytest.raises(ProtocolError) as exc:
            validate_norm1000_action({"type": "click", "x": bad_x, "y": 500})
        assert exc.value.code == INVALID_ACTION

    # Unknown action type rejected with unsupported_action.
    with pytest.raises(ProtocolError) as exc:
        validate_norm1000_action({"type": "left_click", "x": 100, "y": 100})
    assert exc.value.code == UNSUPPORTED_ACTION

    # Drag optional multi-point path supported and strictly checked.
    drag = validate_norm1000_action(
        {"type": "drag", "x": 100, "y": 100, "to_x": 800, "to_y": 500, "path": [[100, 100], [450, 300], [800, 500]]}
    )
    assert len(drag["path"]) == 3


def test_canonical_key_chords_and_pixel_roundtrip():
    assert canonicalize_key_chord("Shift+Command+Return") == "shift+meta+enter"
    assert canonicalize_key_chord("Option+Control+T") == "ctrl+alt+t"
    assert validate_canonical_key_chord("ctrl+shift+s") == "ctrl+shift+s"

    with pytest.raises(ProtocolError):
        validate_canonical_key_chord("shift+ctrl+s")  # wrong modifier order
    with pytest.raises(ProtocolError):
        validate_canonical_key_chord("cmd+c")  # alias not allowed on wire

    px = Action(type="click", x=640, y=400, label="Center")
    norm = action_pixel_to_norm1000(px, 1280, 800)
    assert norm["x"] == 500 and norm["y"] == 500
    back = action_norm1000_to_pixel(norm, 1920, 1080)
    assert abs((back.x or 0) - 960) <= 2
    assert abs((back.y or 0) - 540) <= 2


# ------------------------------------------------------------------- vision.v1
def test_vision_frame_geometric_and_size_validation():
    img = Image.new("RGB", (1920, 1080), color=(20, 30, 40))
    msg, raw = encode_frame_message(img, session_id="s_1", frame_seq=1, screen_size=(1920, 1080))
    assert msg["width"] == 1280
    assert msg["height"] == 720
    assert len(raw) > 0

    pkt = validate_frame_message(msg, expected_session_id="s_1")
    assert pkt.frame_seq == 1
    assert pkt.screen_width == 1920 and pkt.screen_height == 1080

    # An explicit HD transport keeps native geometry on a 4K screen.
    img_4k = Image.new("RGB", (3840, 2160), color=(20, 30, 40))
    msg_4k, _ = encode_frame_message(
        img_4k, session_id="s_4k", frame_seq=1, max_width=1920, screen_size=(3840, 2160)
    )
    assert (msg_4k["width"], msg_4k["height"]) == (1920, 1080)
    pkt_4k = validate_frame_message(msg_4k, expected_session_id="s_4k")
    assert (pkt_4k.screen_width, pkt_4k.screen_height) == (3840, 2160)

    # Aspect ratio mismatch (> 1%) must raise invalid_frame.
    bad = dict(msg, height=900)
    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(bad, expected_session_id="s_1")
    assert exc.value.code == INVALID_FRAME

    # Non-increasing frame_seq must fail.
    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(msg, expected_session_id="s_1", last_frame_seq=1)
    assert exc.value.code == INVALID_FRAME

    # Unsupported mime rejected.
    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(dict(msg, mime="image/bmp"), expected_session_id="s_1")
    assert exc.value.code == UNSUPPORTED_MEDIA_TYPE

    # Frame size limit enforced.
    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(msg, expected_session_id="s_1", max_frame_bytes=10)
    assert exc.value.code == FRAME_TOO_LARGE


# ------------------------------------------------------------------ gateway.v1
class _FailingFirstAdapter(InferenceAdapter):
    route = "flaky-primary"
    profiles = ("auto",)
    priority = 1

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(vision=True, streaming_actions=True, temporal_frames=2, audio=False)

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        class _Sess(AdapterSession):
            async def push_frame(self, frame):
                return None

            async def push_audio(self, pcm16):
                return None

            async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
                yield AdapterEvent("error", {"code": "model_unavailable", "message": "primary down", "retryable": True})

            async def cancel(self, turn_id):
                return None

            async def close(self):
                return None

        return _Sess()


def test_gateway_end_to_end_with_agent_engine_and_recorder(tmp_path: Path):
    async def scenario():
        registry = AdapterRegistry()
        registry.register(_FailingFirstAdapter())
        registry.register(
            StepProviderAdapter(
                route="demo-mock",
                provider_factory=MockProvider,
                profiles=("auto", "demo"),
                priority=10,
            )
        )
        gw_app = create_gateway_app(registry=registry, auth_tokens={"secret-gw-token"})

        async with TestServer(gw_app) as server:
            gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")

            # Verify invalid token is rejected.
            bad_client = GatewayClient(gw_url, token="wrong")
            with pytest.raises(Exception):
                await bad_client.connect()

            settings = Settings(
                provider="openai",  # deliberately NOT mock; client must use gateway, zero local API key!
                api_key="",
                gateway_url=gw_url,
                gateway_token="secret-gw-token",
                gateway_profile="auto",
                cursor_speed=0,
                step_delay_ms=0,
                auto_overlay=True,
                record_trajectory=True,
            )
            runtime = VirtualRuntime()
            store = Store(tmp_path / "client.db")
            seen: list[dict[str, Any]] = []

            async def on_ev(ev: dict[str, Any]) -> None:
                seen.append(ev)

            engine = AgentEngine(
                settings,
                runtime,
                store,
                broadcaster=on_ev,
                recordings_dir=tmp_path / "recordings",
            )
            try:
                result = await engine.run_task("Write a note: hello gateway")
            finally:
                await engine.close()
                runtime.close()
                store.close()

            assert result["status"] == "done"
            assert "hello gateway" in runtime.desktop.notes_text
            event_types = [e["type"] for e in seen]
            assert "gateway_session" in event_types
            assert "auto_overlay" in event_types
            assert "recording_saved" in event_types

            recs = list_recordings(tmp_path / "recordings")
            assert len(recs) == 1
            assert recs[0]["coordinate_space"] == "norm1000"
            assert recs[0]["steps"] >= 2
            jsonl = Path(recs[0]["path"]) / "trajectory.jsonl"
            lines = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(lines) >= 2
            assert lines[0]["coordinate_space"] == "norm1000"
            assert Path(recs[0]["path"], lines[0]["image"]).exists()

    asyncio.run(scenario())


def test_gateway_stale_observation_and_resume_replay():
    async def scenario():
        registry = AdapterRegistry()
        registry.register(
            StepProviderAdapter(
                route="demo-mock",
                provider_factory=MockProvider,
                profiles=("auto",),
                priority=1,
            )
        )
        gw_app = create_gateway_app(registry=registry)

        async with TestServer(gw_app) as server:
            gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            client = GatewayClient(gw_url)
            welcome = await client.connect()
            assert welcome["type"] == "welcome"
            assert welcome["capabilities"]["coordinate_space"] == "norm1000"

            created = await client.create_session(task="Write a note: resume check", mode="step")
            sid = created["session_id"]
            assert sid
            assert "provider" not in created
            assert "api_key" not in created

            # Requesting a non-existent obs_seq triggers stale_observation.
            await client.request_turn(obs_seq=999, step=1)
            err_ev = await client.next_event(timeout=5.0)
            assert err_ev is not None and err_ev["type"] == "error"
            assert err_ev["error"]["code"] == STALE_OBSERVATION

            # Send a valid frame and run a turn so events enter the replay buffer.
            vr = VirtualRuntime()
            img = await vr.capture()
            obs_seq, _, _ = await client.send_frame(img, screen_size=vr.size)
            meta = dict(vr.metadata())
            meta["mode"] = "virtual"
            await client.request_turn(obs_seq=obs_seq, step=1, metadata=meta)
            vr.close()

            collected = []
            while True:
                ev = await client.next_event(timeout=5.0)
                assert ev is not None
                collected.append(ev)
                if ev["type"] in {"turn.completed", "turn.failed"}:
                    break
            assert any(e["type"] == "action" for e in collected)
            last_seq = client.last_event_seq
            assert last_seq >= 3

            # Simulate disconnect and reconnect with resume from seq 1.
            await client._close_transport()
            resumed = await client.connect(resume_session_id=sid, last_event_seq=1)
            assert resumed["type"] == "welcome.resume"
            assert resumed["replayed_events"] == last_seq - 1

            replayed = []
            for _ in range(resumed["replayed_events"]):
                ev = await client.next_event(timeout=5.0)
                assert ev is not None
                replayed.append(ev)
            assert len(replayed) == last_seq - 1
            assert all(e["event_seq"] > 1 for e in replayed)

            await client.close()

    asyncio.run(scenario())


def test_gateway_safety_denial_sends_cancel_and_stops_batch(tmp_path: Path):
    """When Tier-1 safety blocks/denies an action, client must report ok:false + turn.cancel."""

    class _DangerousBatchAdapter(InferenceAdapter):
        route = "danger-test"
        profiles = ("auto",)
        priority = 1

        def __init__(self) -> None:
            self.cancelled_turns: list[str] = []

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities()

        async def open(self, cfg: SessionConfig) -> AdapterSession:
            parent = self

            class _Sess(AdapterSession):
                async def push_frame(self, frame):
                    return None

                async def push_audio(self, pcm16):
                    return None

                async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
                    if req.step == 1:
                        yield AdapterEvent(
                            "action",
                            {"action": {"type": "type", "text": "rm -rf /"}, "thought": "bad", "message": ""},
                        )
                        yield AdapterEvent(
                            "action",
                            {"action": {"type": "click", "x": 500, "y": 500, "label": "should not run"}, "thought": "", "message": ""},
                        )
                        yield AdapterEvent("turn_completed", {"finish_reason": "actions", "action_count": 2})
                    else:
                        yield AdapterEvent(
                            "action",
                            {"action": {"type": "done", "text": "aborted safely"}, "thought": "", "message": ""},
                        )
                        yield AdapterEvent("turn_completed", {"finish_reason": "done", "action_count": 1})

                async def cancel(self, turn_id):
                    parent.cancelled_turns.append(turn_id)

                async def close(self):
                    return None

            return _Sess()

    async def scenario():
        adapter = _DangerousBatchAdapter()
        registry = AdapterRegistry()
        registry.register(adapter)
        gw_app = create_gateway_app(registry=registry)

        async with TestServer(gw_app) as server:
            gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            settings = Settings(
                gateway_url=gw_url,
                policy="balanced",
                cursor_speed=0,
                step_delay_ms=0,
            )
            runtime = VirtualRuntime()
            store = Store(tmp_path / "safety.db")
            engine = AgentEngine(settings, runtime, store)
            try:
                result = await engine.run_task("test safety cancel")
            finally:
                await engine.close()
                runtime.close()
                store.close()

            assert result["status"] == "done"
            assert len(adapter.cancelled_turns) >= 1
            actions = [e["data"] for e in result["events"] if e["type"] == "action"]
            assert any(a.get("blocked") for a in actions)
            assert not any(a.get("action", {}).get("label") == "should not run" for a in actions)

    asyncio.run(scenario())


def test_daemon_with_embedded_gateway_and_loopback_origin(tmp_path: Path):
    """Verify the exact Electron-shell -> Local Client Daemon -> Embedded Gateway path."""
    from openskydive.server import create_app

    async def scenario():
        settings = Settings(
            provider="mock",
            cursor_speed=0,
            step_delay_ms=0,
            auto_overlay=True,
        )
        runtime = VirtualRuntime()
        store = Store(tmp_path / "daemon.db")
        app = create_app(
            settings,
            runtime=runtime,
            store=store,
            persist_settings=False,
            embed_gateway=True,
        )

        async with TestServer(app) as server:
            # Point client daemon at its own embedded /gateway/v1/ws (same as `openskydive daemon --demo --embedded-gateway`).
            settings.gateway_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")

            async with TestClient(server) as http:
                # Loopback dev shell origin (different port) must be allowed.
                r = await http.get("/api/health", headers={"Origin": "http://127.0.0.1:5173"})
                assert r.status == 200
                body = await r.json()
                assert body["gateway_mode"] is True

                r_gw = await http.get("/gateway/v1/health")
                assert r_gw.status == 200
                gw_body = await r_gw.json()
                assert gw_body["protocol"] == "openskydive.gateway.v1"

                async with http.ws_connect("/ws", headers={"Origin": "http://127.0.0.1:5173"}) as ws:
                    snap = await ws.receive_json(timeout=5)
                    assert snap["type"] == "snapshot"
                    assert snap["data"]["status"]["gateway_mode"] is True
                    await ws.send_json({"type": "frames", "enabled": False})
                    await ws.send_json({"type": "task", "text": "Write a note: embedded e2e ok"})

                    seen_types: list[str] = []
                    while True:
                        msg = await ws.receive_json(timeout=10)
                        if msg.get("type") == "event":
                            et = msg["event"]["type"]
                            seen_types.append(et)
                            if et == "session_end":
                                assert msg["event"]["data"]["status"] == "done"
                                break

                    assert "gateway_session" in seen_types
                    assert "auto_overlay" in seen_types
                    assert "done" in seen_types
                    assert "embedded e2e ok" in runtime.desktop.notes_text

    asyncio.run(scenario())


def test_deepseek_simulated_realtime_streaming_audio_and_interrupt(tmp_path: Path):
    """End-to-end test of DeepSeek simulated realtime backend (text-only SSE + continuous frames + PCM16 + interrupt)."""
    from aiohttp import web
    from openskydive.gateway import build_default_registry

    async def scenario():
        seen_requests: list[dict[str, Any]] = []
        call_no = 0
        slow_started = asyncio.Event()

        async def fake_deepseek_chat(request: web.Request) -> web.StreamResponse:
            nonlocal call_no
            body = await request.json()
            seen_requests.append(body)
            user_content = body["messages"][-1]["content"]
            # Simulate a multimodal deepseek-flash endpoint that accepts image_url blocks!
            assert isinstance(user_content, list)
            assert any(b.get("type") == "image_url" for b in user_content)
            user_msg = "".join(b.get("text", "") for b in user_content if b.get("type") == "text")

            call_no += 1
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)

            async def send_sse(content: str, *, include_usage: bool = False, no_blank_line: bool = True, as_list: bool = False) -> None:
                chunk: dict[str, Any] = {
                    "choices": [
                        {
                            "delta": {
                                "content": [{"type": "text", "text": content}] if as_list else content,
                            },
                            "index": 0,
                        }
                    ],
                }
                if include_usage:
                    chunk["usage"] = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
                sep = "\n" if no_blank_line else "\n\n"
                await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}{sep}".encode("utf-8"))

            if call_no == 1:
                # Emit a slow turn so the client can push continuous frames, PCM16 audio, and interrupt mid-turn!
                slow_started.set()
                await send_sse('{"thought":"starting slowly",', as_list=True)
                await asyncio.sleep(1.5)
                await send_sse('"message":"waiting","action":{"type":"noop","text":"late"}}', as_list=True)
            elif "interrupt now" in user_msg:
                await send_sse(
                    json.dumps(
                        {
                            "thought": "User interrupted, click Notes icon and finish",
                            "message": "Got it, switching immediately!",
                            "actions": [
                                {"type": "click", "x": 60, "y": 95, "label": "Notes icon"},
                                {"type": "done", "text": "Adapted to interruption via DeepSeek realtime"},
                            ],
                        }
                    ),
                    include_usage=True,
                    as_list=True,
                )
            else:
                await send_sse(
                    json.dumps({"thought": "done", "message": "Finished", "action": {"type": "done", "text": "ok"}}),
                    include_usage=True,
                )
            await resp.write(b"data: [DONE]\n")
            await resp.write_eof()
            return resp

        ds_app = web.Application()
        ds_app.router.add_post("/v1/chat/completions", fake_deepseek_chat)

        async with TestServer(ds_app) as ds_server:
            ds_base_url = str(ds_server.make_url("/v1"))
            gw_settings = Settings(
                provider="deepseek",
                model="deepseek-chat",
                base_url=ds_base_url,
                api_key="sk-deepseek-test",
                fps=5,
            )
            gw_app = create_gateway_app(registry=build_default_registry(gw_settings))

            async with TestServer(gw_app) as gw_server:
                gw_url = str(gw_server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                client_settings = Settings(
                    gateway_url=gw_url,
                    gateway_profile="realtime",
                    realtime=True,
                    fps=5,
                    cursor_speed=0,
                    step_delay_ms=0,
                    auto_overlay=True,
                )
                runtime = VirtualRuntime()
                store = Store(tmp_path / "ds_rt.db")
                events: list[dict[str, Any]] = []

                async def on_ev(ev: dict[str, Any]) -> None:
                    events.append(ev)

                engine = AgentEngine(client_settings, runtime, store, broadcaster=on_ev)
                try:
                    engine.start_task("Open Notes")
                    await asyncio.wait_for(slow_started.wait(), timeout=5.0)
                    # Let the background realtime frame pump push frames + send raw PCM16 mic audio.
                    await asyncio.sleep(0.45)
                    await engine.send_audio(b"\x10\x00" * 320)
                    # Send mid-turn interruption!
                    ok = await engine.send_message("interrupt now and click Notes")
                    assert ok is True
                    assert engine._runner is not None
                    await asyncio.wait_for(engine._runner, timeout=8.0)
                    assert engine.session is not None
                    assert engine.session.status == "done"
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()

        etypes = [e["type"] for e in events]
        assert "interrupted" in etypes
        assert "auto_overlay" in etypes
        assert "done" in etypes
        # Second DeepSeek prompt should reflect streamed frames, audio bytes, and the interruption text (deduplicated).
        assert len(seen_requests) >= 2
        second_blocks = seen_requests[-1]["messages"][-1]["content"]
        second_prompt = "".join(b.get("text", "") for b in second_blocks if b.get("type") == "text")
        assert second_prompt.count("interrupt now and click Notes") == 1
        assert "mic_audio_bytes=640" in second_prompt
        assert "total_frames=" in second_prompt

    asyncio.run(scenario())


def test_review_fixes_protocol_strictness_and_drag_path():
    # Corrupt image bytes & spoofed dimensions & invalid prev_frame_seq rejected.
    img = Image.new("RGB", (1280, 800), color=(10, 20, 30))
    msg, _ = encode_frame_message(img, session_id="s_1", frame_seq=2, screen_size=(1280, 800))

    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(dict(msg, data="bm90LWFuLWltYWdl"), expected_session_id="s_1")
    assert exc.value.code == INVALID_FRAME

    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(dict(msg, width=640, height=400), expected_session_id="s_1")
    assert exc.value.code == INVALID_FRAME

    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(dict(msg, prev_frame_seq=2), expected_session_id="s_1")
    assert exc.value.code == INVALID_FRAME

    # Whitespace in canonical key rejected.
    with pytest.raises(ProtocolError) as exc:
        validate_canonical_key_chord("ctrl+ s")
    assert exc.value.code == INVALID_ACTION

    # drag.path is preserved and denormalized to pixel space.
    act = action_norm1000_to_pixel(
        {"type": "drag", "x": 0, "y": 0, "to_x": 999, "to_y": 999, "path": [[0, 0], [500, 500], [999, 999]]},
        1280,
        800,
    )
    assert act.path is not None and len(act.path) == 3
    assert act.path[0] == [0, 0]
    assert act.path[-1] == [1279, 799]

    # DeepSeek coercion must NOT clamp out-of-range coordinates or accept bools / zero scroll.
    from openskydive.gateway.deepseek_realtime import _coerce_norm1000_dict

    with pytest.raises(ProtocolError):
        _coerce_norm1000_dict({"type": "click", "x": 1500, "y": 500})
    with pytest.raises(ProtocolError):
        _coerce_norm1000_dict({"type": "click", "x": True, "y": 500})
    with pytest.raises(ProtocolError):
        _coerce_norm1000_dict({"type": "scroll", "amount": 0})


def test_review_fixes_no_mock_fallback_and_post_action_no_fallback():
    from openskydive.gateway import build_default_registry

    # Real provider registry must NEVER include demo-mock under auto profile.
    reg = build_default_registry(Settings(provider="openai", api_key=""), include_mock_fallback=True)
    auto_candidates = reg.resolve(mode="step", profile="auto")
    assert all(a.route != "demo-mock" for a in auto_candidates)
    # Unknown profile must return [] rather than all adapters.
    assert reg.resolve(mode="step", profile="nonexistent-profile") == []

    # Post-action error must NOT fall back to candidate[1]; must emit turn.failed directly.
    fallback_opened = []

    class _MidStreamFailAdapter(InferenceAdapter):
        route = "mid-fail"
        profiles = ("auto",)
        priority = 1

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities()

        async def open(self, cfg: SessionConfig) -> AdapterSession:
            class _S(AdapterSession):
                async def push_frame(self, frame):
                    return None

                async def push_audio(self, pcm16):
                    return None

                async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
                    yield AdapterEvent("action", {"action": {"type": "noop", "text": "step1"}, "thought": "", "message": ""})
                    yield AdapterEvent("error", {"code": "model_unavailable", "message": "boom", "retryable": True})

                async def cancel(self, turn_id):
                    return None

                async def close(self):
                    return None

            return _S()

    class _BackupAdapter(InferenceAdapter):
        route = "backup"
        profiles = ("auto",)
        priority = 2

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities()

        async def open(self, cfg: SessionConfig) -> AdapterSession:
            fallback_opened.append(cfg.session_id)
            raise AssertionError("Fallback must not be opened after an action was already emitted!")

    async def scenario():
        r = AdapterRegistry()
        r.register(_MidStreamFailAdapter())
        r.register(_BackupAdapter())
        app = create_gateway_app(registry=r)
        async with TestServer(app) as srv:
            url = str(srv.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            c = GatewayClient(url)
            await c.connect()
            await c.create_session(task="test post-action failure")
            img = Image.new("RGB", (1280, 800), color=(0, 0, 0))
            seq, _, _ = await c.send_frame(img, screen_size=(1280, 800))
            await c.request_turn(obs_seq=seq, step=1)
            seen = []
            while True:
                ev = await c.next_event(timeout=5.0)
                assert ev is not None
                seen.append(ev["type"])
                if ev["type"] in {"turn.failed", "turn.completed"}:
                    break
            assert "action" in seen
            assert "turn.failed" in seen
            assert not fallback_opened
            await c.close()

    asyncio.run(scenario())


def test_review_fixes_session_isolation_expired_cleanup_and_audio_validation():
    closed_sessions: list[str] = []

    class _TrackingAdapter(InferenceAdapter):
        route = "track"
        profiles = ("auto",)
        priority = 1

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities(audio=True, modes=("step", "realtime"))

        async def open(self, cfg: SessionConfig) -> AdapterSession:
            class _S(AdapterSession):
                async def push_frame(self, frame):
                    return None

                async def push_audio(self, pcm16):
                    return None

                async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
                    yield AdapterEvent("action", {"action": {"type": "done", "text": "ok"}, "thought": "", "message": ""})
                    yield AdapterEvent("turn_completed", {"finish_reason": "done", "action_count": 1})

                async def cancel(self, turn_id):
                    return None

                async def close(self):
                    closed_sessions.append(cfg.session_id)

            return _S()

    async def scenario():
        reg = AdapterRegistry()
        reg.register(_TrackingAdapter())
        app = create_gateway_app(registry=reg, auth_tokens={"tok-a", "tok-b"}, resume_window_s=0.15)
        async with TestServer(app) as srv:
            url = str(srv.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            c1 = GatewayClient(url, token="tok-a")
            await c1.connect()
            created = await c1.create_session(task="private session", mode="realtime", audio=True)
            sid = created["session_id"]

            # Another client with token-b must NOT hijack sid via direct commands or resume.
            c2 = GatewayClient(url, token="tok-b")
            await c2.connect()
            await c2._send_json({"type": "session.close", "session_id": sid})
            hijack_err = await c2.next_event(timeout=3.0)
            assert hijack_err is not None and hijack_err["type"] == "error"
            assert hijack_err["error"]["code"] == "session_expired"
            await c2.close()

            c3 = GatewayClient(url, token="tok-b")
            with pytest.raises(Exception):
                await c3.connect(resume_session_id=sid, last_event_seq=0)

            # Invalid audio.start sample rate rejected.
            await c1._send_json({"type": "audio.start", "session_id": sid, "codec": "pcm_s16le", "sample_rate": 48000, "channels": 1})
            aud_err = await c1.next_event(timeout=3.0)
            assert aud_err is not None and aud_err["type"] == "error"
            assert aud_err["error"]["code"] == "unsupported_capability"

            # Disconnect c1 without session.close and wait past resume_window_s -> cleanup must invoke adapter.close().
            await c1._close_transport()
            await asyncio.sleep(0.25)
            c4 = GatewayClient(url, token="tok-a")
            await c4.connect()
            await c4.close()
            assert sid in closed_sessions

    asyncio.run(scenario())


def test_review_fixes_deepseek_cached_400_fallback_and_trailing_usage():
    from aiohttp import web
    from openskydive.gateway import DeepSeekRealtimeSimAdapter

    async def scenario():
        request_log: list[bool] = []  # True if image_url present

        async def text_only_deepseek(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            has_img = isinstance(body["messages"][-1]["content"], list)
            request_log.append(has_img)
            if has_img:
                return web.json_response({"error": "text-only model"}, status=400)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(
                (
                    "data: "
                    + json.dumps(
                        {"choices": [{"delta": {"content": '{"thought":"ok","message":"hi","action":{"type":"done","text":"finished"}}'}}]}
                    )
                    + "\n\n"
                ).encode()
            )
            # Trailing usage chunk emitted AFTER done action must still be captured!
            await resp.write(
                ("data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}}) + "\n\n").encode()
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        ds_app = web.Application()
        ds_app.router.add_post("/v1/chat/completions", text_only_deepseek)
        async with TestServer(ds_app) as ds_srv:
            adapter = DeepSeekRealtimeSimAdapter(
                model="deepseek-chat",
                base_url=str(ds_srv.make_url("/v1")),
                api_key="sk-test",
            )
            sess = await adapter.open(SessionConfig(session_id="s_cache", mode="realtime", task="test"))
            img = Image.new("RGB", (1280, 800), color=(1, 2, 3))
            msg, _ = encode_frame_message(img, session_id="s_cache", frame_seq=1, screen_size=(1280, 800))
            pkt = validate_frame_message(msg, expected_session_id="s_cache")
            req1 = TurnRequest(session_id="s_cache", turn_id="t1", obs_seq=1, step=1, frame=pkt)
            evs1 = [ev async for ev in sess.infer(req1)]
            assert any(e.kind == "usage" and e.data["total_tokens"] == 100 for e in evs1)

            # Turn 2 must reuse cached text-only mode immediately (zero image_url 400 probes!).
            before = len(request_log)
            req2 = TurnRequest(session_id="s_cache", turn_id="t2", obs_seq=1, step=2, frame=pkt)
            evs2 = [ev async for ev in sess.infer(req2)]
            assert any(e.kind == "turn_completed" for e in evs2)
            assert request_log[before:] == [False]
            await sess.close()

    asyncio.run(scenario())


def test_review_fixes_gateway_settings_redaction_and_token_masking(tmp_path: Path):
    from openskydive.server import create_app

    async def scenario():
        settings = Settings(
            provider="openai",
            model="gpt-4.1",
            api_key="sk-secret",
            gateway_url="ws://127.0.0.1:8780/gateway/v1/ws",
            gateway_token="gw-secret-token",
        )
        runtime = VirtualRuntime()
        store = Store(tmp_path / "mask.db")
        app = create_app(settings, runtime=runtime, store=store, persist_settings=False)
        async with TestServer(app) as srv:
            async with TestClient(srv) as http:
                r = await http.get("/api/settings")
                data = await r.json()
                assert data["provider"] == "gateway"
                assert data["effective_model"] == ""
                assert data["gateway_token"] == ""
                assert data["has_gateway_token"] is True

                # Echoing masked/empty gateway_token must NOT wipe the stored token.
                r2 = await http.put("/api/settings", json={"gateway_token": "", "policy": "strict"})
                assert r2.status == 200
                assert settings.gateway_token == "gw-secret-token"

                r3 = await http.put("/api/settings", json={"clear_gateway_token": True})
                assert r3.status == 200
                assert settings.gateway_token == ""

    asyncio.run(scenario())


def test_local_omni_adapter_json_and_compact_modes():
    from openskydive.gateway import LocalOmniAdapter

    async def scenario():
        for is_compact, fake_out in [
            (False, '{"thought":"open notes","message":"Opening Notes.","action":{"type":"click","x":640,"y":400,"label":"Notes"}}'),
            (True, "think: open notes\nclick 640 400 Notes\ndone Opened."),
        ]:
            adapter = LocalOmniAdapter(
                model_id="Qwen/Qwen2.5-Omni-3B",
                adapter_id="rui232/openskydive-omni-3b-compact-lora" if is_compact else "rui232/openskydive-omni-3b-lora-v2",
                compact=is_compact,
            )
            # Stub GPU runtime so CI verifies gateway integration without downloading weights.
            adapter._runtime.generate = lambda **kwargs: (fake_out, 100, 12, 180.0)  # type: ignore[method-assign]
            sess = await adapter.open(SessionConfig(session_id="s_local", mode="realtime", task="Open Notes"))
            img = Image.new("RGB", (1280, 800), color=(20, 30, 40))
            msg, _ = encode_frame_message(img, session_id="s_local", frame_seq=1, screen_size=(1280, 800))
            pkt = validate_frame_message(msg, expected_session_id="s_local")
            await sess.push_frame(pkt)
            await sess.push_audio(b"\x01\x00" * 160)
            req = TurnRequest(session_id="s_local", turn_id="t_loc", obs_seq=1, step=1, frame=pkt)
            evs = [e async for e in sess.infer(req)]
            actions = [e.data["action"] for e in evs if e.kind == "action"]
            assert actions and actions[0]["type"] == "click"
            assert actions[0]["x"] == 500 and actions[0]["y"] == 500
            assert any(e.kind == "usage" and e.data["output_tokens"] == 12 for e in evs)
            assert any(e.kind == "turn_completed" for e in evs)
            await sess.close()

    asyncio.run(scenario())


def test_local_omni_lora_key_remap_bidirectional():
    from openskydive.gateway.local_omni import _remap_omni_lora_state_dict

    wrapped_sd = {
        "base_model.model.model.audio_tower.layers.0.self_attn.q_proj.lora_A.weight": 1,
        "base_model.model.model.visual.blocks.0.mlp.gate_proj.lora_B.weight": 2,
        "base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_A.weight": 3,
    }
    flat_expected = {
        "base_model.model.audio_tower.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.visual.blocks.0.mlp.gate_proj.lora_B.weight",
        "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight",
    }

    remapped, count = _remap_omni_lora_state_dict(wrapped_sd, flat_expected)
    assert count == 3
    assert set(remapped.keys()) == flat_expected

    rev, rev_count = _remap_omni_lora_state_dict(remapped, set(wrapped_sd.keys()))
    assert rev_count == 3
    assert set(rev.keys()) == set(wrapped_sd.keys())

    same, same_count = _remap_omni_lora_state_dict(wrapped_sd, set(wrapped_sd.keys()))
    assert same_count == 0
    assert same is wrapped_sd


def test_local_omni_stateful_streaming_and_mid_gen_cancel():
    """Verify incremental compact line streaming, mid-turn cancel event, and balanced JSON detection."""
    import threading
    from openskydive.gateway import LocalOmniAdapter
    from openskydive.gateway.local_omni import (
        TurnCancelledError,
        _is_balanced_json_object,
        _rollback_dynamic_cache,
    )

    assert _is_balanced_json_object('{"a": 1, "b": "{not closed}"}') is True
    assert _is_balanced_json_object('{"a": 1, "b": "unclosed') is False

    # Verify rollback supports both transformers 5.x (negative delta) and 4.x (absolute target).
    class _FakeCache5x:
        def __init__(self, n: int):
            self.layers = [object()]
            self.n = n
            self.cropped: list[int] = []

        def get_seq_length(self) -> int:
            return self.n

        def crop(self, delta: int) -> None:
            self.cropped.append(delta)
            self.n += delta

    c5 = _FakeCache5x(500)
    _rollback_dynamic_cache(c5, 200)
    assert c5.cropped == [-300] and c5.n == 200

    async def scenario():
        # 1) Incremental line streaming in Compact mode emits actions as lines arrive.
        adapter = LocalOmniAdapter(compact=True, kv_mode="stateful")

        def fake_gen_stream(**kwargs):
            cb = kwargs.get("on_line")
            assert cb is not None
            cb("think: open notes and type")
            cb("click 640 400 Notes")
            cb("type hello")
            return ("think: open notes and type\nclick 640 400 Notes\ntype hello", 350, 14, 420.0)

        adapter._runtime.generate = fake_gen_stream  # type: ignore[method-assign]
        sess = await adapter.open(SessionConfig(session_id="s_stream", mode="realtime", task="Type hello"))
        img = Image.new("RGB", (1280, 800), color=(20, 30, 40))
        msg, _ = encode_frame_message(img, session_id="s_stream", frame_seq=1, screen_size=(1280, 800))
        pkt = validate_frame_message(msg, expected_session_id="s_stream")
        req = TurnRequest(session_id="s_stream", turn_id="t_stream", obs_seq=1, step=1, frame=pkt)
        evs = [e async for e in sess.infer(req)]
        actions = [e.data["action"] for e in evs if e.kind == "action"]
        assert len(actions) == 2
        assert actions[0]["type"] == "click" and actions[0]["x"] == 500
        assert actions[1]["type"] == "type" and actions[1]["text"] == "hello"
        await sess.close()

        # 2) Mid-generation cancellation flips cancel_event immediately and raises CancelledError.
        started = threading.Event()
        saw_cancel = threading.Event()
        adapter2 = LocalOmniAdapter(compact=False, kv_mode="stateful")

        def fake_gen_cancel(**kwargs):
            ev = kwargs["cancel_event"]
            started.set()
            if ev.wait(timeout=2.0):
                saw_cancel.set()
                raise TurnCancelledError()
            return ('{"action":{"type":"done","text":"late"}}', 300, 10, 50.0)

        adapter2._runtime.generate = fake_gen_cancel  # type: ignore[method-assign]
        sess2 = await adapter2.open(SessionConfig(session_id="s_can", mode="realtime", task="Cancel me"))
        req2 = TurnRequest(session_id="s_can", turn_id="t_can", obs_seq=1, step=1, frame=pkt)

        async def consume():
            return [e async for e in sess2.infer(req2)]

        task = asyncio.create_task(consume())
        assert await asyncio.to_thread(started.wait, 2.0)
        await sess2.cancel("t_can")
        with pytest.raises(asyncio.CancelledError):
            await task
        assert saw_cancel.is_set()
        await sess2.close()

    asyncio.run(scenario())


def test_gateway_client_prioritizes_control_and_critical_events_over_speculative_frames():
    from types import SimpleNamespace

    async def scenario():
        c = GatewayClient("ws://127.0.0.1:8780/gateway/v1/ws")
        c.session_id = "s_prio"
        c.connected = True
        sent_order = []
        hold_first = asyncio.Event()
        first_started = asyncio.Event()

        class FakeWs:
            closed = False

            async def send_str(self, raw):
                msg = json.loads(raw)
                sent_order.append((msg["type"], msg.get("frame_seq"), msg.get("prev_frame_seq")))
                if len(sent_order) == 1:
                    first_started.set()
                    await hold_first.wait()

            async def send_bytes(self, data):
                sent_order.append(("audio_bytes", len(data), None))

        c._ws = FakeWs()
        img = Image.new("RGB", (64, 40), "white")

        # Hold the socket inside a first send, then queue a speculative frame AND a cancel_turn.
        first_task = asyncio.create_task(c.send_frame(img, screen_size=img.size, telemetry={"stream": True}))
        await first_started.wait()
        spec_task = asyncio.create_task(
            c.send_frame(img, screen_size=img.size, prev_frame_seq=1, telemetry={"stream": True}),
        )
        await asyncio.sleep(0)
        cancel_task = asyncio.create_task(c.cancel_turn("t1", reason="speech_onset"))
        await asyncio.sleep(0)
        hold_first.set()
        await asyncio.gather(first_task, spec_task, cancel_task)

        # turn.cancel must preempt the waiting speculative frame; frame_seq stays monotonic.
        assert [row[0] for row in sent_order] == ["frame", "turn.cancel", "frame"]
        assert sent_order[0][1] == 1 and sent_order[2][1] == 2 and sent_order[2][2] == 1

        # _push_event evicts non-critical events before critical ones when full.
        c._events = asyncio.Queue(maxsize=3)
        await c._push_event({"type": "action", "id": 1})
        await c._push_event({"type": "thought", "id": 2})
        await c._push_event({"type": "thought", "id": 3})
        await c._push_event({"type": "turn.cancelled", "id": 4})
        kept = []
        while not c._events.empty():
            kept.append(c._events.get_nowait()["type"])
        assert kept == ["action", "thought", "turn.cancelled"]

    asyncio.run(scenario())


def test_gateway_server_pins_active_turn_frames_and_bounds_speculative_buffer():
    from openskydive.gateway.server import GATEWAY_APP_KEY

    async def scenario():
        turn_started = asyncio.Event()
        release_turn = asyncio.Event()
        observed_prev: list[int | None] = []

        class _HoldingAdapter(InferenceAdapter):
            route = "holding-test"
            profiles = ("auto",)
            priority = 1

            def capabilities(self) -> AdapterCapabilities:
                return AdapterCapabilities(vision=True, streaming_actions=True, temporal_frames=2, audio=True, modes=("realtime", "step"))

            async def open(self, cfg: SessionConfig) -> AdapterSession:
                class _Sess(AdapterSession):
                    async def push_frame(self, frame):
                        return None

                    async def push_audio(self, pcm16):
                        return None

                    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
                        observed_prev.append(req.prev_frame.frame_seq if req.prev_frame is not None else None)
                        turn_started.set()
                        await release_turn.wait()
                        yield AdapterEvent("action", {"action": {"type": "done", "text": "ok"}})
                        yield AdapterEvent("turn_completed", {"finish_reason": "done"})

                    async def cancel(self, turn_id):
                        return None

                    async def close(self):
                        return None

                return _Sess()

        registry = AdapterRegistry()
        registry.register(_HoldingAdapter())
        gw_app = create_gateway_app(registry=registry)
        gateway = gw_app[GATEWAY_APP_KEY]

        async with TestServer(gw_app) as server:
            gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            client = GatewayClient(gw_url)
            try:
                await client.connect()
                created = await client.create_session(task="pin check", mode="realtime")
                sid = created["session_id"]
                sess = gateway.sessions[sid]

                img = Image.new("RGB", (64, 40), "white")
                seq1, _, _ = await client.send_frame(img, screen_size=img.size)
                seq2, _, _ = await client.send_frame(img, screen_size=img.size, prev_frame_seq=seq1)

                # Burst of speculative background frames must not evict explicit frames 1 & 2
                # while remaining strictly bounded.
                for idx in range(6):
                    prev = seq2 if idx == 0 else None
                    await client.send_frame(img, screen_size=img.size, prev_frame_seq=prev, telemetry={"stream": True})

                await client.request_turn(obs_seq=seq2, step=1)
                await asyncio.wait_for(turn_started.wait(), timeout=3.0)
                assert observed_prev == [seq1]
                assert {seq1, seq2}.issubset(sess.frames.keys())
                assert len(sess.frames) <= 6

                # Even more explicit + speculative frames during the active turn must not evict pinned frames.
                await client.send_frame(img, screen_size=img.size)
                await client.send_frame(img, screen_size=img.size)
                for _ in range(4):
                    await client.send_frame(img, screen_size=img.size, telemetry={"stream": True})
                await sess.drain_frames()
                assert {seq1, seq2}.issubset(sess.frames.keys())

                release_turn.set()
                while True:
                    ev = await client.next_event(timeout=3.0)
                    assert ev is not None
                    if ev["type"] == "turn.completed":
                        break

                assert not sess.pinned_frame_seqs
                assert len(sess.frames) <= 4
                assert seq1 not in sess.frames and seq2 not in sess.frames

                # Evicted obs_seq now fails cleanly with STALE_OBSERVATION.
                await client.request_turn(obs_seq=seq1, step=2)
                err_ev = await client.next_event(timeout=3.0)
                assert err_ev is not None and err_ev["type"] == "error"
                assert err_ev["error"]["code"] == STALE_OBSERVATION
            finally:
                await client.close()

    asyncio.run(scenario())


def test_gateway_server_offloads_frame_validation_without_blocking_cancel_or_audio(monkeypatch):
    import openskydive.gateway.server as srv_mod

    async def scenario():
        loop_thread = threading.current_thread()
        validation_threads: list[threading.Thread] = []
        validated_seqs: list[int] = []
        slow_seq2_entered = threading.Event()
        release_slow_seq2 = threading.Event()
        audio_chunks: list[bytes] = []
        got_audio = asyncio.Event()
        turn1_started = asyncio.Event()
        completed_obs: list[int] = []

        orig_validate = srv_mod.validate_frame_message

        def wrapped_validate(msg, **kwargs):
            validation_threads.append(threading.current_thread())
            seq = msg.get("frame_seq")
            if isinstance(seq, int):
                validated_seqs.append(seq)
            if seq == 2:
                slow_seq2_entered.set()
                release_slow_seq2.wait(timeout=3.0)
            return orig_validate(msg, **kwargs)

        monkeypatch.setattr(srv_mod, "validate_frame_message", wrapped_validate)

        class _InterruptibleAdapter(InferenceAdapter):
            route = "interrupt-test"
            profiles = ("auto",)
            priority = 1

            def capabilities(self) -> AdapterCapabilities:
                return AdapterCapabilities(vision=True, streaming_actions=True, temporal_frames=2, audio=True, modes=("realtime", "step"))

            async def open(self, cfg: SessionConfig) -> AdapterSession:
                class _Sess(AdapterSession):
                    def __init__(self) -> None:
                        self.cancelled = asyncio.Event()

                    async def push_frame(self, frame):
                        return None

                    async def push_audio(self, pcm16):
                        audio_chunks.append(pcm16)
                        got_audio.set()

                    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
                        if req.obs_seq == 1:
                            turn1_started.set()
                            await self.cancelled.wait()
                            raise asyncio.CancelledError()
                        completed_obs.append(req.obs_seq)
                        yield AdapterEvent("action", {"action": {"type": "done", "text": "ok"}})
                        yield AdapterEvent("turn_completed", {"finish_reason": "done"})

                    async def cancel(self, turn_id):
                        self.cancelled.set()

                    async def close(self):
                        return None

                return _Sess()

        registry = AdapterRegistry()
        registry.register(_InterruptibleAdapter())
        gw_app = create_gateway_app(registry=registry)

        async with TestServer(gw_app) as server:
            gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            client = GatewayClient(gw_url)
            try:
                await client.connect()
                await client.create_session(task="nonblocking test", mode="realtime", audio=True)

                img = Image.new("RGB", (64, 40), "white")
                seq1, _, _ = await client.send_frame(img, screen_size=img.size)
                assert seq1 == 1
                tid1 = await client.request_turn(obs_seq=1, step=1)
                await asyncio.wait_for(turn1_started.wait(), timeout=3.0)
                while True:
                    ev = await client.next_event(timeout=3.0)
                    if ev and ev["type"] == "turn.started":
                        break

                # Send slow speculative frame 2; ws_handler must offload to a worker thread and stay responsive.
                await client.send_frame(img, screen_size=img.size, telemetry={"stream": True})
                assert await asyncio.to_thread(slow_seq2_entered.wait, 3.0)

                # Queue superseded speculative frames 3 & 4, PLUS explicit frame 5 + request_turn(5).
                await client.send_frame(img, screen_size=img.size, telemetry={"stream": True})
                await client.send_frame(img, screen_size=img.size, telemetry={"stream": True})
                seq5, _, _ = await client.send_frame(img, screen_size=img.size)
                assert seq5 == 5

                # Meanwhile, BINARY audio and turn.cancel must still succeed BEFORE seq 2 unblocks.
                await client.send_audio(b"\x01\x02" * 160)
                await asyncio.wait_for(got_audio.wait(), timeout=2.0)
                await client.cancel_turn(tid1, reason="voice_barge_in")
                ev = await client.next_event(timeout=2.0)
                assert ev is not None and ev["type"] == "turn.cancelled"

                # Now request_turn(obs_seq=5) and release seq 2: seq 3 is coalesced, seq 5 drains & runs cleanly.
                await client.request_turn(obs_seq=5, step=2)
                release_slow_seq2.set()
                while True:
                    ev = await client.next_event(timeout=3.0)
                    assert ev is not None
                    if ev["type"] == "turn.completed":
                        break

                assert completed_obs == [5]
                assert validated_seqs == [1, 2, 4, 5]
                assert all(t is not loop_thread for t in validation_threads)
                assert audio_chunks == [b"\x01\x02" * 160]
            finally:
                release_slow_seq2.set()
                await client.close()

    asyncio.run(scenario())


def test_gateway_session_emit_event_drops_telemetry_before_critical_events():
    from openskydive.gateway.server import GatewaySessionState

    async def scenario():
        class _DummyWs:
            closed = False

        sess = GatewaySessionState(
            session_id="s_evict",
            mode="step",
            task="evict",
            instructions="",
            profile="auto",
            requirements={},
            metadata={},
            route="demo",
            candidates=[],
            owner_principal="anon",
            ws=_DummyWs(),  # type: ignore[arg-type]
        )
        sess.out_queue = asyncio.Queue(maxsize=3)
        # Keep _ensure_writer from starting a background consumer so we can inspect the bounded queue.
        sess.writer_task = asyncio.get_running_loop().create_future()  # type: ignore[assignment]

        await sess.emit_event({"type": "turn.started", "turn_id": "t1"}, window_s=60.0)
        await sess.emit_event({"type": "thought", "text": "t1"}, window_s=60.0)
        await sess.emit_event({"type": "media.progress", "text": "p1"}, window_s=60.0)
        await sess.emit_event({"type": "action", "action": {"type": "done"}}, window_s=60.0)

        items = []
        while not sess.out_queue.empty():
            items.append(sess.out_queue.get_nowait()["type"])
            sess.out_queue.task_done()
        assert items == ["turn.started", "media.progress", "action"]

        # When queue holds only critical events, non-critical telemetry does not evict them.
        await sess.emit_event({"type": "turn.started", "turn_id": "t2"}, window_s=60.0)
        await sess.emit_event({"type": "action", "action": {"type": "done"}}, window_s=60.0)
        await sess.emit_event({"type": "turn.completed", "turn_id": "t2"}, window_s=60.0)
        await sess.emit_event({"type": "thought", "text": "noise"}, window_s=60.0)

        items2 = []
        while not sess.out_queue.empty():
            items2.append(sess.out_queue.get_nowait()["type"])
            sess.out_queue.task_done()
        assert items2 == ["turn.started", "action", "turn.completed"]

    asyncio.run(scenario())






