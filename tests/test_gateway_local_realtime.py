"""Full-duplex gateway tests for the local vLLM compact L2 realtime adapter."""

import asyncio
import base64
import io
import json
import wave

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import (
    AdapterRegistry,
    LocalVllmRealtimeAdapter,
    SessionConfig,
    TurnRequest,
    build_default_registry,
    create_gateway_app,
)
from openskydive.gateway.adapters import RealtimeProviderAdapter
from openskydive.protocol import encode_frame_message, validate_frame_message
from openskydive.store import Store


def test_gateway_registry_wires_local_and_native_realtime_adapters():
    reg = build_default_registry(
        Settings(provider="openai", l2_base_url="http://127.0.0.1:8000/v1", l2_model="local-omni")
    )
    routes = [a.route for a in reg.adapters]
    assert "local-vllm-realtime" in routes
    local = next(a for a in reg.adapters if isinstance(a, LocalVllmRealtimeAdapter))
    caps = local.capabilities()
    assert caps.audio is True and set(caps.modes) == {"step", "realtime"}
    cands = reg.resolve(mode="realtime", profile="realtime", requirements={"audio": True})
    assert cands and cands[0].route == "local-vllm-realtime"

    native_reg = build_default_registry(Settings(provider="gemini", api_key="test-key", model="gemini-2.5-flash"))
    native = native_reg.resolve(mode="realtime", profile="realtime", requirements={"audio": True})
    assert native and isinstance(native[0], RealtimeProviderAdapter)
    assert native[0].route == "native-gemini-realtime"
    # Step/auto must not silently route to the native realtime adapter.
    auto = native_reg.resolve(mode="step", profile="auto")
    assert auto and auto[0].route == "primary-gemini"


def test_local_realtime_gateway_full_duplex_audio_and_interruption():
    async def scenario():
        seen_requests: list[dict] = []
        call_no = 0
        slow_started = asyncio.Event()

        async def fake_vllm(request: web.Request) -> web.StreamResponse:
            nonlocal call_no
            body = await request.json()
            seen_requests.append(body)
            call_no += 1
            my_call = call_no
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)

            async def send(content: str, *, usage: dict | None = None) -> None:
                chunk: dict = {"choices": [{"delta": {"content": content}, "index": 0}]}
                if usage:
                    chunk["usage"] = usage
                await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())

            try:
                if my_call == 1:
                    slow_started.set()
                    await asyncio.sleep(1.5)
                    await send('{"action":{"type":"noop","text":"late"}}\n')
                else:
                    # Compact DSL stream: click Notes icon, type the note, done.
                    for piece in (
                        "click 76 124 Notes app icon\n",
                        "type duplex ok\n",
                        "done Saved the note.\n",
                    ):
                        await send(piece)
                        await asyncio.sleep(0.01)
                    await send("", usage={"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132})
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
            except (ConnectionResetError, asyncio.CancelledError, RuntimeError):
                # Expected when the gateway pre-empts an in-flight turn.
                pass
            return resp

        ds_app = web.Application()
        ds_app.router.add_post("/v1/chat/completions", fake_vllm)

        async with TestServer(ds_app) as ds_server:
            base_url = str(ds_server.make_url("/v1"))
            registry = AdapterRegistry()
            registry.register(
                LocalVllmRealtimeAdapter(
                    model="local-omni",
                    base_url=base_url,
                    api_key="local",
                    route="local-vllm-realtime",
                    profiles=("auto", "realtime", "low-latency", "local-realtime"),
                )
            )
            gw_app = create_gateway_app(registry=registry)
            async with TestServer(gw_app) as gw_server:
                gw_url = str(gw_server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                settings = Settings(
                    gateway_url=gw_url,
                    gateway_profile="realtime",
                    realtime=True,
                    fps=5,
                    cursor_speed=0,
                    step_delay_ms=0,
                )
                runtime = VirtualRuntime()
                store = Store(":memory:")
                events: list[dict] = []

                async def on_event(ev: dict) -> None:
                    events.append(ev)

                engine = AgentEngine(settings, runtime, store, broadcaster=on_event)
                try:
                    engine.start_task("Write a note: duplex ok")
                    await asyncio.wait_for(slow_started.wait(), timeout=5.0)
                    # Continuous input while the first turn is still generating.
                    await asyncio.sleep(0.45)
                    await engine.send_audio(b"\x10\x00" * 320)
                    ok = await engine.send_message("interrupt now and type duplex ok")
                    assert ok is True
                    assert engine._runner is not None
                    await asyncio.wait_for(engine._runner, timeout=10.0)
                    assert engine.session is not None
                    assert engine.session.status == "done"
                    assert runtime.desktop.notes_text == "duplex ok"
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()

        etypes = [e["type"] for e in events]
        assert "gateway_session" in etypes
        assert "interrupted" in etypes
        assert "done" in etypes
        assert [e["data"]["total_tokens"] for e in events if e["type"] == "usage"] == [132]
        assert len(seen_requests) >= 2
        first_blocks = seen_requests[0]["messages"][1]["content"]
        assert any(b.get("type") == "image_url" for b in first_blocks)
        second_blocks = seen_requests[-1]["messages"][1]["content"]
        types = [b.get("type") for b in second_blocks]
        assert "input_audio" in types
        assert "image_url" in types
        audio = next(b["input_audio"] for b in second_blocks if b.get("type") == "input_audio")
        assert audio["format"] == "wav"
        raw = base64.b64decode(audio["data"])
        assert raw[:4] == b"RIFF"  # wrapped as a real WAV clip for Qwen2.5-Omni
        text = "".join(b.get("text", "") for b in second_blocks if b.get("type") == "text")
        assert "interrupt now and type duplex ok" in text
        assert "Listen to the spoken instruction" in text

    asyncio.run(scenario())


def test_local_realtime_sends_each_clip_once_and_reuses_the_session():
    async def scenario():
        clips = []
        transports = []

        async def fake_vllm(request):
            transports.append(request.transport)
            blocks = (await request.json())["messages"][1]["content"]
            audio = next((b["input_audio"] for b in blocks if b["type"] == "input_audio"), None)
            if audio:
                with wave.open(io.BytesIO(base64.b64decode(audio["data"])), "rb") as wav:
                    clips.append(wav.readframes(wav.getnframes()))
            else:
                clips.append(None)
            return web.json_response({"choices": [{"message": {"content": "done OK\n"}}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", fake_vllm)
        async with TestServer(app) as server:
            adapter = LocalVllmRealtimeAdapter(base_url=str(server.make_url("/v1")))
            session = await adapter.open(SessionConfig(session_id="s_audio", mode="realtime", task="notes"))
            msg, _ = encode_frame_message(Image.new("RGB", (64, 48)), session_id="s_audio", frame_seq=1, screen_size=(64, 48))
            frame = validate_frame_message(msg, expected_session_id="s_audio")
            first, second = b"\x10\x00" * 320, b"\x20\x00" * 160
            try:
                await session.push_frame(frame)
                for i, clip in enumerate([first, second, b""], 1):
                    await session.push_audio(clip)
                    req = TurnRequest("s_audio", f"t_{i}", 1, i, frame)
                    events = [ev async for ev in session.infer(req)]
                    assert [ev.kind for ev in events] == ["action", "turn_completed"]
                assert clips == [first, second, None]
                assert len(set(transports)) == 1
                await session.push_audio(first)
            finally:
                await session.close()
            assert not session._audio_buf
            assert session._latest_frame is None

    asyncio.run(scenario())


def test_local_vllm_http_uses_the_next_turn_for_audio_received_during_generation(monkeypatch):
    """Negative control for native streaming. The legacy HTTP adapter snapshots a clip per request."""
    async def scenario():
        session = await LocalVllmRealtimeAdapter().open(
            SessionConfig(session_id="s_clip", mode="realtime", task="notes")
        )
        msg, _ = encode_frame_message(
            Image.new("RGB", (64, 48)), session_id="s_clip", frame_seq=1, screen_size=(64, 48)
        )
        frame = validate_frame_message(msg, expected_session_id="s_clip")
        before, during = b"\x10\x00" * 320, b"\x20\x00" * 320  # 20 ms each at 16 kHz
        clips = []

        async def fake_stream(ctx):
            payload = ctx.metadata["audio_wav_b64"]
            with wave.open(io.BytesIO(base64.b64decode(payload)), "rb") as wav:
                clips.append(wav.readframes(wav.getnframes()))
            if len(clips) == 1:
                # Deliver more PCM while the provider is handling the first request.
                for _ in range(3):
                    await session.push_audio(during)
                assert ctx.metadata["audio_wav_b64"] == payload
            yield "done OK\n"

        monkeypatch.setattr(session._inner, "stream_raw", fake_stream)
        try:
            await session.push_frame(frame)
            for _ in range(5):
                await session.push_audio(before)
            assert clips == []
            for step, expected in enumerate(([before * 5], [before * 5, during * 3]), 1):
                req = TurnRequest("s_clip", f"t_{step}", 1, step, frame)
                assert [ev.kind async for ev in session.infer(req)] == ["action", "turn_completed"]
                assert clips == expected
        finally:
            await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("terminal", ["done", "ask"])
def test_realtime_terminal_drain_ignores_actions_and_closes_stalled_stream(terminal, monkeypatch):
    from openskydive.gateway import local_realtime

    async def scenario():
        monkeypatch.setattr(local_realtime, "USAGE_DRAIN_TIMEOUT_S", 0.05)
        session = await LocalVllmRealtimeAdapter().open(SessionConfig(session_id="s_tail"))
        msg, _ = encode_frame_message(Image.new("RGB", (64, 48)), session_id="s_tail", frame_seq=1, screen_size=(64, 48))
        frame = validate_frame_message(msg, expected_session_id="s_tail")
        req = TurnRequest("s_tail", "t_1", 1, 1, frame)
        closed = asyncio.Event()
        draining = asyncio.Event()

        async def stalled(ctx):
            try:
                yield f"{terminal} OK\n"
                draining.set()
                yield "click 10 20 stale\n"
                await asyncio.Event().wait()
            finally:
                closed.set()

        monkeypatch.setattr(session._inner, "stream_raw", stalled)
        stream = session.infer(req)
        try:
            event = await stream.__anext__()
            assert event.kind == "action" and event.data["action"]["type"] == terminal
            assert not draining.is_set()
            completed = await asyncio.wait_for(stream.__anext__(), timeout=2)
            assert completed.kind == "turn_completed" and completed.data["action_count"] == 1
            assert draining.is_set() and closed.is_set()
        finally:
            await stream.aclose()
            await session.close()

    asyncio.run(scenario())

def test_native_gemini_live_gateway_full_duplex_actions():
    """Native Gemini Live duplex session through the gateway (fake Live server)."""

    async def scenario():
        state = {"video": 0, "audio": 0, "texts": [], "setup": None}
        video_seen = asyncio.Event()
        audio_seen = asyncio.Event()
        pending: set[asyncio.Task] = set()

        async def gemini_ws(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            turn_no = 0

            async def respond(turn: int) -> None:
                try:
                    if turn == 1:
                        try:
                            await asyncio.wait_for(audio_seen.wait(), timeout=5.0)
                        except asyncio.TimeoutError:
                            pass
                        payload = {
                            "thought": "native duplex plan",
                            "actions": [
                                {"type": "click", "x": 76, "y": 124, "label": "Notes app icon"},
                                {"type": "type", "text": "gemini ok"},
                                {"type": "done", "text": "Saved the note."},
                            ],
                        }
                    else:
                        payload = {"thought": "already done", "action": {"type": "done", "text": "Saved the note."}}
                    raw = json.dumps(payload, ensure_ascii=False)
                    mid = len(raw) // 2
                    if not ws.closed:
                        await ws.send_json({"serverContent": {"modelTurn": {"parts": [{"text": raw[:mid]}]}}})
                        await asyncio.sleep(0.01)
                        await ws.send_json(
                            {
                                "serverContent": {
                                    "modelTurn": {"parts": [{"text": raw[mid:]}]},
                                    "turnComplete": True,
                                }
                            }
                        )
                except Exception:  # noqa: BLE001
                    pass

            try:
                async for msg in ws:
                    if msg.type != web.WSMsgType.TEXT:
                        continue
                    data = json.loads(msg.data)
                    if "setup" in data:
                        state["setup"] = data["setup"]
                        await ws.send_json({"setupComplete": {}})
                    elif "realtimeInput" in data:
                        ri = data["realtimeInput"]
                        if "video" in ri:
                            state["video"] += 1
                            video_seen.set()
                        elif "audio" in ri:
                            state["audio"] += 1
                            audio_seen.set()
                    elif "clientContent" in data:
                        turns = data["clientContent"]["turns"]
                        text = turns[0]["parts"][0]["text"]
                        state["texts"].append(text)
                        turn_no += 1
                        task = asyncio.create_task(respond(turn_no))
                        pending.add(task)
                        task.add_done_callback(pending.discard)
            finally:
                for task in list(pending):
                    task.cancel()
            return ws

        gemini_app = web.Application()
        gemini_app.router.add_get("/ws", gemini_ws)
        async with TestServer(gemini_app) as gemini_server:
            ws_url = str(gemini_server.make_url("/ws")).replace("http://", "ws://")
            gw_settings = Settings(
                provider="gemini",
                api_key="test-key",
                model="gemini-2.5-flash",
                base_url=ws_url,
            )
            registry = build_default_registry(gw_settings)
            gw_app = create_gateway_app(registry=registry)
            async with TestServer(gw_app) as gw_server:
                gw_url = str(gw_server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                settings = Settings(
                    provider="mock",
                    gateway_url=gw_url,
                    gateway_profile="realtime",
                    realtime=True,
                    fps=5,
                    cursor_speed=0,
                    step_delay_ms=0,
                    max_steps=8,
                )
                runtime = VirtualRuntime()
                store = Store(":memory:")
                events: list[dict] = []

                async def on_event(ev: dict) -> None:
                    events.append(ev)

                engine = AgentEngine(settings, runtime, store, broadcaster=on_event)
                try:
                    engine.start_task("Write a note: gemini ok")
                    runner = engine._runner
                    assert runner is not None
                    await asyncio.wait_for(video_seen.wait(), timeout=5.0)
                    await engine.send_audio(bytes([16, 0]) * 320)
                    await asyncio.wait_for(runner, timeout=10.0)
                    assert engine.session is not None
                    assert engine.session.status == "done"
                    assert runtime.desktop.notes_text == "gemini ok"
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()

        assert state["setup"]["model"] == "models/gemini-2.5-flash"
        assert "Reply with ONE JSON action object" in state["setup"]["systemInstruction"]["parts"][0]["text"]
        assert state["video"] >= 1
        assert state["audio"] >= 1
        assert any("Write a note: gemini ok" in t for t in state["texts"])
        etypes = [e["type"] for e in events]
        assert "gateway_session" in etypes and "done" in etypes
        gs = next(e["data"] for e in events if e["type"] == "gateway_session")
        assert gs["route"] == "native-gemini-realtime"
        assert gs["mode"] == "realtime"

    asyncio.run(scenario())
