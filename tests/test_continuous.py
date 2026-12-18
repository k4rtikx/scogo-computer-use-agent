"""Real client and WebSocket transports. Model and desktop are isolated doubles."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.backends.windows_uia import WindowsControls
from openskydive.client.gateway_client import GatewayClient, GatewayConnectionError
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, create_gateway_app
from openskydive.gateway.continuous import ContinuousInput
from openskydive.gateway.local_omni import LocalOmniAdapter, TurnCancelledError
from openskydive.gateway.omni_live import MediaPrefix
from openskydive.gateway.server import GATEWAY_APP_KEY
from openskydive.gateway.stt import GatewaySTT
from openskydive.protocol import ProtocolError
from openskydive.protocol.gateway_v1 import MAX_SPEECH_SAMPLES
from openskydive.server import create_app
from openskydive.store import Store
from openskydive.ui_elements import Control, ControlSnapshot


class ProbeRuntime:
    """Exercise the real prefill mailbox and decoder scheduling without torch."""

    compact = False
    kv_mode = "prefix"

    def __init__(self):
        self._lock = threading.Lock()
        self.frames = []
        self.goals = []
        self.observations = []
        self.guidance = []
        self.decoding = threading.Event()
        self.hold = threading.Event()
        self.hold_prefill = threading.Event()
        self.prefilling = threading.Event()
        self.fail = False
        self.reply = {"action": {"type": "click", "x": 34, "y": 42}}

    def ensure_loaded(self):
        pass

    def prefetch_vision(self, state, jpeg):
        self.frames.append((jpeg, b""))
        return True

    def prefill_media(self, state, jpeg, pcm, previous, *, visual=None, speech=None, prior=None):
        self.prefilling.set()
        if self.fail:
            raise RuntimeError("unavailable")
        deadline = time.monotonic() + 3
        while self.hold_prefill.is_set() and time.monotonic() < deadline:
            time.sleep(0.005)
        self.frames.append((jpeg, pcm))
        if visual is not None:
            assert visual.cache == (jpeg, b"", previous)
        else:
            visual = MediaPrefix((jpeg, b"", previous), 8, 8)
        if speech is not None:
            assert pcm and speech == {"pcm": pcm}
        return MediaPrefix((jpeg, pcm, previous), 10, 10, visual, {"pcm": pcm}) if pcm else visual

    def generate(self, *, session_state, task, curr_jpeg, audio_pcm16, cancel_event, **kwargs):
        with self._lock:
            live = session_state.live
            pcm = audio_pcm16 or b""
            prev = kwargs["prev_jpeg"] or b""
            assert live.bind(curr_jpeg, pcm, prev).cache == (curr_jpeg, pcm, prev)
            self.goals.append((task, pcm, curr_jpeg))
            self.observations.append(kwargs.get("observation", ""))
            self.guidance.append(kwargs.get("user_messages", []))
            self.decoding.set()
            deadline = time.monotonic() + 4
            while self.hold.is_set() and time.monotonic() < deadline:
                if cancel_event.wait(0.005):
                    raise TurnCancelledError
                live.between_tokens()
            return json.dumps(self.reply), 10, 5, 0


@asynccontextmanager
async def deployment(*, native=True, vision=True, tokens=None):
    registry = AdapterRegistry()
    adapter = LocalOmniAdapter(kv_mode="prefix", route="probe")
    adapter._runtime = probe = ProbeRuntime()
    adapter._caps = replace(adapter.capabilities(), live_vision=vision, incremental_audio=native)
    registry.register(adapter)
    app = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"), auth_tokens=tokens)
    async with TestServer(app) as server:
        yield str(server.make_url("/")).rstrip("/"), probe, app[GATEWAY_APP_KEY]


@asynccontextmanager
async def session(url, audio=True):
    client = GatewayClient(url)
    try:
        await client.connect()
        await client.create_session(mode="realtime", profile="continuous", task="", audio=audio)
        yield client
    finally:
        await client.close()


async def frame(client, color="white"):
    image = Image.new("RGB", (320, 192), color)
    seq, _, jpeg = await client.send_frame(image, screen_size=image.size)
    return seq, jpeg


async def wait_until(condition, seconds=3):
    async def wait():
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), seconds)


async def progress(client, stage="prefill", **fields):
    async def wait():
        while True:
            e = await client.media_events.get()
            if e["stage"] == stage and all(e.get(k) == v for k, v in fields.items()):
                return e

    return await asyncio.wait_for(wait(), 3)


async def drain(client, until="turn.completed"):
    events = []
    while True:
        e = await client.next_event(timeout=3)
        assert e, events
        events.append(e)
        if e["type"] == until:
            return events
        assert e["type"] not in {"turn.failed", "error", "turn.cancelled"}, e


@pytest.mark.parametrize("profile", ["step", "continuous"])
def test_idle_session_closes_cleanly_without_cancelling_a_pending_receive(profile):
    async def run():
        async with deployment() as (url, _, gateway):
            client = GatewayClient(url)
            await client.connect()
            await client.create_session(
                task="Check connection" if profile == "step" else "", profile=profile,
                mode="step" if profile == "step" else "realtime", audio=False,
            )
            socket = client._ws
            await asyncio.wait_for(client.close(), 3)
            assert socket.closed and socket.close_code == 1000
            assert client._reader_task is None and not client.session_id
            await wait_until(lambda: not gateway.sessions)
            await client.close()

    asyncio.run(run())


def test_no_implicit_route_or_placeholder_task():
    async def run():
        async with deployment(native=False) as (url, probe, _):
            async with session(url, audio=False) as client:
                assert client.session_capabilities["live_vision"]
                assert not client.session_capabilities["incremental_audio"]
                with pytest.raises(GatewayConnectionError):
                    await client.begin_speech(0)
            async with deployment(vision=False) as (other, _, _):
                with pytest.raises(ProtocolError):
                    async with session(other, audio=False):
                        pytest.fail("clip-only adapter accepted a continuous session")
            with pytest.raises(ProtocolError):
                async with session(url):
                    pytest.fail("visual adapter accepted speech")
            client = GatewayClient(url)
            try:
                await client.connect()
                with pytest.raises(ProtocolError):
                    await client.create_session(mode="realtime", profile="continuous", task="placeholder")
            finally:
                await client.close()
            assert not probe.goals

    asyncio.run(run())


def test_media_sequence_and_revision_validation():
    media = ContinuousInput(True, AsyncMock())
    start = dict(type="media.begin", utterance=1, capture_ms=1)
    pcm = b"\x02\x01" * 1600
    chunk = dict(type="media.append", utterance=1, offset=0, pcm=base64.b64encode(pcm).decode())
    end = dict(type="media.end", utterance=1, offset=1600)
    with pytest.raises(ProtocolError):
        media.audio(chunk)
    media.audio(start)
    assert media.audio(chunk)
    assert not media.audio(chunk)
    for invalid in [
        start, dict(chunk, offset=1601), dict(chunk, pcm="!"), dict(chunk, pcm="AA=="),
        dict(chunk, pcm="AAAAAA=="), dict(chunk, utterance=2), dict(chunk, offset=True),
        dict(end, offset=1601), dict(end, offset=0), dict(chunk, pcm="A" * 45_000),
    ]:
        with pytest.raises(ProtocolError):
            media.audio(invalid)
    assert bytes(media.pcm) == pcm
    with pytest.raises(ProtocolError):
        media.activate({"revision": 1, "text": "early"}, 0)
    assert media.audio(end)
    with pytest.raises(ProtocolError):
        media.activate({"revision": 1, "text": "substitution"}, 0)
    assert media.activate({"revision": 1, "utterance": 1}, 5) == ""
    for request, seq in [({"revision": 1}, 5), ({"revision": 0}, 6), ({}, 8)]:
        with pytest.raises(ProtocolError):
            media.require_goal(request, seq)
    media.require_goal({"revision": 1}, 6)
    with pytest.raises(ProtocolError):
        media.require_goal({"revision": 1}, 6)
    media.clear()
    assert not media.pcm
    with pytest.raises(ProtocolError):
        media.activate({"revision": 1, "text": "stale"}, 6)
    with pytest.raises(ProtocolError):
        media.audio(start)
    media.audio(dict(start, utterance=2))
    media.pcm.extend(bytes(MAX_SPEECH_SAMPLES * 2))
    with pytest.raises(ProtocolError):
        media.audio(dict(chunk, utterance=2, offset=MAX_SPEECH_SAMPLES))


def test_incremental_media_before_goal_and_while_decoding():
    async def run():
        async with deployment() as (url, probe, gw), session(url) as client:
            sid = client.session_id
            _, pinned = await frame(client)
            await progress(client, samples=0)
            await client.begin_speech(100)
            pcm = b"\x01\x02" * 8000
            await client.send_audio(pcm)
            await progress(client, samples=8000, utterance=1, visual_reused=True)
            assert probe.frames[-1] == (pinned, pcm)
            assert not probe.goals and not gw.sessions[sid].live.media.complete
            await client.send_audio(pcm[:1600])
            await client.end_audio()
            await progress(client, samples=8800, visual_reused=True)
            assert not probe.goals
            await client.set_goal("", spoken=True)
            seq, _ = await frame(client)
            probe.hold.set()
            await client.request_turn(obs_seq=seq, step=1, include_prev=False)
            await progress(client, "bind", reused=True)
            await wait_until(probe.decoding.is_set)
            changed, new_frame = await frame(client, "red")
            await progress(client, "vision", frame_seq=changed, samples=0)
            probe.hold.clear()
            events = await drain(client)
            assert all(e["revision"] == 1 for e in events)
            assert [e["type"] for e in events].count("action") == 1
            assert probe.goals == [("", pcm + pcm[:1600], pinned)]
            assert probe.frames[-1][0] == new_frame
            await client.media_control("goal.clear")
            assert not gw.sessions[sid].live.media.pcm
            await client.set_goal("new goal")
            seq, new_frame = await frame(client, "blue")
            await client.request_turn(obs_seq=seq, step=1, include_prev=False)
            assert all(e["revision"] == 2 for e in await drain(client))
            assert probe.goals[-1] == ("new goal", b"", new_frame)
        assert not gw.sessions

    asyncio.run(run())


def test_reject_early_or_stale_turn_and_late_pcm():
    async def run():
        async with deployment() as (url, probe, gw):
            for state in ("before", "stale", "gap"):
                async with session(url) as client:
                    sid = client.session_id
                    seq, _ = await frame(client)
                    if state == "gap":
                        await client.begin_speech(0)
                        await client._send_json({"type": "media.append", "session_id": sid,
                                                 "utterance": 1, "offset": 10, "pcm": "AAAAAA=="})
                    else:
                        if state == "stale":
                            await client.set_goal("click")
                        await client.request_turn(obs_seq=seq, step=1, include_prev=False)
                    await wait_until(lambda: client.media_error)
                    await wait_until(lambda: sid not in gw.sessions)
                    with pytest.raises(GatewayConnectionError):
                        await client.set_goal("retired")
            assert not probe.goals

    asyncio.run(run())


def test_bounded_prefill_cancellation_and_isolation():
    async def run():
        async with deployment() as (url, probe, gw), session(url) as a, session(url, False) as b:
            probe.hold_prefill.set()
            await frame(a)
            await wait_until(probe.prefilling.is_set)
            await a.begin_speech(1)
            await a.send_audio(b"\x01\x00" * 8000)
            for i in range(16):
                seq, latest = await frame(a, (i * 10, 0, 0))
            await wait_until(lambda: gw.sessions[a.session_id].last_frame_seq == seq)
            probe.hold_prefill.clear()
            e = await progress(a, frame_seq=seq)
            assert e["coalesced"] >= 15 and not e["visual_reused"]
            assert len(probe.frames) == 2 and probe.frames[-1][0] == latest
            await b.set_goal("first")
            seq, _ = await frame(b)
            probe.hold.set()
            turn = await b.request_turn(obs_seq=seq, step=1, include_prev=False)
            await wait_until(probe.decoding.is_set)
            await b.cancel_turn(turn)
            events = await drain(b, "turn.cancelled")
            assert not any(e["type"] == "action" for e in events)
            await b.media_control("goal.clear")
            assert probe.goals[-1][1] == b""
            assert gw.sessions[a.session_id].live.media.samples == 8000
            probe.hold.clear()
            await b.set_goal("replacement")
            seq, _ = await frame(b)
            await b.request_turn(obs_seq=seq, step=1, include_prev=False)
            assert any(e["type"] == "action" for e in await drain(b))
            assert probe.goals[-1][:2] == ("replacement", b"")

    asyncio.run(run())


@asynccontextmanager
async def daemon(url, voice="native", **options):
    settings = Settings(**{
        "gateway_url": url, "gateway_profile": "continuous", "voice_input": voice, "vision_only": True,
        "realtime": True, "policy": "guide", "monitor": "off", "fps": 4, "step_delay_ms": 0,
        "cursor_speed": 0, "max_steps": 1, **options,
    })
    settings.normalize()
    runtime = VirtualRuntime()
    runtime.execute = AsyncMock(wraps=runtime.execute)
    store = Store(":memory:")
    engine = AgentEngine(settings, runtime, store)
    app = create_app(settings, runtime=runtime, engine=engine, store=store, persist_settings=False)
    async with TestClient(TestServer(app)) as http:
        async with http.ws_connect("/ws") as ws:
            yield engine, ws, http


async def state(ws, value, **fields):
    await ws.send_json(dict(type="voice_state", state=value, revision=0, **fields))


async def receive_type(ws, kind):
    async def get():
        while True:
            msg = await ws.receive_json()
            if msg["type"] == kind:
                return msg

    return await asyncio.wait_for(get(), 3)


@pytest.mark.parametrize("url,advertised,expected", [
    ("localhost:17880", 1920, 1920),
    ("ws://[::1]:17880", 2560, 1920),
    ("127.0.0.1:17880", 960, 960),
    ("127.0.0.1:17880", None, 1280),
    ("wss://localhost.example.org", 1920, 1280),
])
@pytest.mark.parametrize("profile", ["continuous", "step", "auto", "realtime"])
def test_high_resolution_stream_requires_loopback_and_a_matching_budget(url, advertised, expected, profile):
    async def run():
        client = (GatewayClient.continuous(url) if profile == "continuous"
                  else GatewayClient.desktop(url, profile=profile))
        client._ws = SimpleNamespace(closed=False, send_str=AsyncMock())
        client.session_id = "test"
        if advertised is not None:
            client.session_capabilities["max_frame_width"] = advertised
        for source in (3840, 640):
            img = Image.new("RGB", (source, source * 9 // 16))
            _, _, jpeg = await client.send_frame(img, screen_size=img.size)
            with Image.open(io.BytesIO(jpeg)) as wire:
                limit = expected if profile in {"step", "continuous"} else min(1280, expected)
                assert wire.width == min(source, limit)
                assert wire.height == wire.width * 9 // 16
        assert GatewayClient(url).max_width == 1280

    asyncio.run(run())
    assert LocalOmniAdapter(image_max_pixels=2359296).capabilities().max_frame_width == 1920
    assert LocalOmniAdapter().capabilities().max_frame_width == 1280


def test_moving_previews_are_isolated_from_pinned_pixels_and_settle_on_full_resolution(monkeypatch):
    from openskydive.gateway import omni_live

    def sample(seq, color):
        buf = io.BytesIO()
        Image.new("RGB", (1920, 1080), color).save(buf, format="JPEG")
        return SimpleNamespace(data=buf.getvalue(), frame_seq=seq, width=1920, height=1080,
                               screen_width=1920, screen_height=1080)

    async def run():
        clock = [1.0]
        monkeypatch.setattr(omni_live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
        probe = ProbeRuntime()
        probe.wide_decoder, probe.image_max_pixels = True, 2359296
        media = ContinuousInput(True, AsyncMock(), temporal=True)
        live = omni_live.LiveOmniInput(media, probe, None)
        first, moved = sample(1, "red"), sample(2, "blue")
        try:
            live.offer(first)
            live._prepare()
            assert probe.frames[-1][0] == first.data
            media.previous = first
            media.pcm.extend(b"\x01\x02" * 8000)
            clock[0] += 0.25
            live.offer(moved)
            live._prepare()
            preview = live._prefix[1]
            for jpeg in (preview.cache[0], preview.cache[2]):
                with Image.open(io.BytesIO(jpeg)) as image:
                    assert image.size == (640, 360)
            pinned = live.bind(moved.data, bytes(media.pcm), first.data)
            assert pinned is not preview and pinned.visual is not preview.visual
            assert pinned.cache == (moved.data, bytes(media.pcm), first.data)
            assert live.bind(moved.data, bytes(media.pcm), first.data) is pinned
            clock[0] += 1
            live.offer(moved)
            live._prepare()
            assert live._prefix[1] is pinned
            live.clear_goal()
            live.offer(first)
            live._prepare()
            assert probe.frames[-1][0] == first.data
        finally:
            await live.close()

    asyncio.run(run())


def test_short_decode_prefetches_new_pixels_without_replacing_requested_observation(monkeypatch):
    from openskydive.gateway import omni_live

    async def run():
        clock = [3.0]
        monkeypatch.setattr(omni_live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
        probe = ProbeRuntime()
        live = omni_live.LiveOmniInput(ContinuousInput(False, AsyncMock()), probe, None)
        try:
            live.begin_turn("first", 1)
            pinned = live.bind(b"requested", b"")
            for seq, pixels in enumerate((b"requested", b"new", b"old", b"latest"), 2):
                live.offer(SimpleNamespace(frame_seq=seq, data=pixels))
                live.between_tokens()
            assert probe.frames == [(b"requested", b""), (b"new", b"")]
            clock[0] += 0.5
            live.between_tokens()
            assert probe.frames[-1] == (b"latest", b"") and len(probe.frames) == 3
            assert live.bind(b"requested", b"") is pinned
            live.end_turn("first")
            live.begin_turn("second", 6)
            live.offer(SimpleNamespace(frame_seq=7, data=b"next"))
            live.between_tokens()
            assert probe.frames[-1] == (b"next", b"")
        finally:
            await live.close()

    asyncio.run(run())


@pytest.mark.parametrize("title,owned,reason", [
    ("openskydive", False, ""),
    ("OpenSkydive source code - Example Browser", False, ""),
    ("OpenSkydive", None, ""),
    ("OpenSkydive HUD", True, ""),
    ("OpenSkydive 设置", True, "client_caption"),
    ("OpenSkydive 设置", False, "client_caption"),
    ("OpenSkydive — real-time computer-use console - Browser", False, "client_caption"),
    (r"C:\Test\.openskydive\config.json - Editor", False, "settings"),
    ("config.json - openskydive - Editor", False, "settings"),
    ("Confidential - openskydive", False, "protected_title"),
])
def test_keyboard_location_query_checks_client_ownership_before_capture(title, owned, reason):
    async def run():
        async with deployment(native=False) as (url, probe, _), daemon(
            url, "off", focus_guard_windows="Confidential", takeover_guard=False,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.mode = "real"
            runtime.capture_foreground = lambda: (title, owned)
            runtime.foreground_window_title = lambda: title
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "white"))
            probe.reply = {"action": {"type": "annotate", "shape": "circle", "x": 310, "y": 976}}
            task = "找一下任务栏的 sublime text 在哪"
            result = await asyncio.wait_for(engine.run_task(task), 4)
            if reason:
                assert result["status"] == "error"
                error, = [e["data"] for e in result["events"] if e["type"] == "error"]
                assert error["reason"] == reason
                assert error["code"] == ("protected_document" if reason == "settings" else "protected_screen")
                assert not probe.frames and not probe.goals
                runtime.capture.assert_not_awaited()
                runtime.execute.assert_not_awaited()
            else:
                assert result["status"] == "done"
                assert len(probe.goals) == 1 and probe.goals[0][:2] == (task, b"")
                assert [call.args[0].type for call in runtime.execute.await_args_list] == ["annotate"]
                assert any(e["data"].get("reason") == "preview_only" for e in result["events"])

    asyncio.run(run())


@pytest.mark.parametrize("policy", ["guide", "balanced"])
def test_loopback_read_only_command_works_with_focused_hud_but_never_clicks(policy):
    async def run():
        async with deployment(native=False) as (url, probe, _), daemon(
            url, "stream", stt_base_url=url, policy=policy, takeover_guard=False,
        ) as (engine, _, http):
            runtime = engine.runtime
            runtime.mode = "real"
            runtime.capture_foreground = lambda: ("OpenSkydive HUD", True)
            runtime.foreground_window_title = lambda: "OpenSkydive HUD"
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "white"))
            probe.hold.set()
            task = asyncio.create_task(engine.run_task("找一下任务栏的 chrome 在哪"))
            await wait_until(probe.decoding.is_set)
            assert not engine._suspend_capture()
            assert (await http.get("/api/frame.jpg")).status == 403
            probe.hold.clear()
            result = await asyncio.wait_for(task, 4)
            assert result["status"] == "done" and len(probe.goals) == 1
            # The model proposed a click. The client must downgrade it to a marker.
            assert [call.args[0].type for call in runtime.execute.await_args_list] == ["annotate"]

    asyncio.run(run())


@pytest.mark.parametrize("case", ["control", "external", "voice"])
def test_read_only_hud_exception_does_not_grant_other_access(case):
    async def run():
        async with deployment(native=False) as (url, probe, _), daemon(
            url, "off", policy="balanced", takeover_guard=False,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.mode = "real"
            runtime.capture_foreground = lambda: ("OpenSkydive HUD", True)
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "white"))
            if case == "external":
                engine.settings.gateway_url = "wss://example.invalid/gateway/v1/ws"
            command = "Click Chrome" if case == "control" else "Where is Chrome?"
            result = await asyncio.wait_for(engine.run_task(command, source="voice" if case == "voice" else "text"), 3)
            assert any(e["data"].get("reason") == "client_window" for e in result["events"])
            assert not probe.goals and not probe.frames
            runtime.capture.assert_not_awaited()
            runtime.execute.assert_not_awaited()

    asyncio.run(run())


def test_continuous_capture_discards_frame_when_settings_take_focus():
    async def run():
        async with deployment(native=False) as (url, probe, _), daemon(
            url, "off", takeover_guard=False,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.mode = "real"
            runtime.capture_foreground = lambda: ("openskydive", False)

            async def changed():
                runtime.capture_foreground = lambda: ("OpenSkydive 设置", True)
                return Image.new("RGB", runtime.size, "white")

            runtime.capture = changed
            result = await asyncio.wait_for(engine.run_task("Show me where the clock is"), 4)
            assert result["status"] == "error" and not probe.frames and not probe.goals
            runtime.execute.assert_not_awaited()

    asyncio.run(run())


def test_daemon_native_audio_barge_in_and_disconnect():
    async def run():
        async with deployment() as (url, probe, gw), daemon(url) as (engine, ws, http):
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            assert not engine.active and not probe.goals
            link = engine._continuous
            assert not engine.settings.temporal_context
            assert link.client.session_capabilities["temporal_frames"] == 1
            sid = link.client.session_id
            async with http.ws_connect("/ws") as other:
                await state(other, "listening")
                assert "owns" in (await receive_type(other, "error"))["message"]
                await other.send_bytes(b"\x78\x01" * 1600)
            probe.hold.set()
            await ws.send_json({"type": "task", "text": "click a button", "revision": 0})
            await wait_until(probe.decoding.is_set)
            pcm = b"\x35\x00" * 8000
            await state(ws, "speaking")
            await ws.send_bytes(pcm)
            await wait_until(lambda: not engine.active and probe.frames[-1][1] == pcm)
            assert engine._continuous is link and link.speaking
            assert len(probe.goals) == 1 and not engine.runtime.execute.called
            probe.hold.clear()
            await ws.send_json({"type": "audio_end", "revision": 0})
            await wait_until(lambda: len(probe.goals) == 2 and not engine.active)
            assert probe.goals[-1][:2] == ("", pcm)
            assert engine._continuous is link and not gw.sessions[sid].live.media.pcm
            assert [c.args[0].type for c in engine.runtime.execute.await_args_list] == ["annotate"]
            await state(ws, "speaking")
            await ws.send_bytes(pcm)
            await wait_until(lambda: gw.sessions[sid].live.media.samples == 8000)
            await ws.close()
            await wait_until(lambda: not gw.sessions and not engine.status()["continuous"])
            assert len(probe.goals) == 2

    asyncio.run(run())


def test_stream_asr_credentials_isolation_and_late_results():
    async def run():
        received = []
        headers = []

        async def speech(request):
            headers.append(request.headers.get("Authorization"))
            stream = web.WebSocketResponse()
            await stream.prepare(request)
            await stream.send_json({"type": "ready", "backend": "test-only"})
            async for packet in stream:
                received.append(packet.data)
                for msg in [{"type": "vad", "speaking": True}, {"type": "partial", "text": "not yet"},
                            {"type": "vad", "speaking": False}, {"type": "final", "text": "click a button"}]:
                    await stream.send_json(msg)
            return stream

        service = web.Application()
        service.router.add_get("/gateway/v1/audio/stream", speech)
        async with (TestServer(service) as stt, deployment(native=False, tokens={"model-only"}) as (url, probe, gw),
                    daemon(url, "stream", gateway_token="model-only", stt_base_url=str(stt.make_url("/")),
                           stt_api_key="asr-only") as (engine, ws, http)):
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            await state(ws, "listening")
            async with http.ws_connect("/ws/audio?revision=0") as audio:
                assert (await audio.receive_json())["type"] == "ready"
                pcm = b"\x05\x01" * 1024
                await audio.send_bytes(pcm)
                await ws.send_json({"type": "speech_interrupt", "revision": 0})
                assert (await receive_type(audio, "vad"))["speaking"] is True
                await state(ws, "speaking", utterance="first")
                await receive_type(audio, "partial")
                assert not engine.active
                assert (await receive_type(audio, "vad"))["speaking"] is False
                await state(ws, "listening")
                final = await receive_type(audio, "final")
                assert not probe.goals
                command = dict(type="task", source="voice", revision=0, utterance="first", text=final["text"])
                await ws.send_json(command)
                await wait_until(lambda: probe.goals and not engine.active)
                assert probe.goals[0][:2] == (final["text"], b"")
                assert not any(frame[1] for frame in probe.frames)
                assert headers == ["Bearer asr-only"] and received == [pcm]
                await ws.send_json(command)
                assert "Expired" in (await receive_type(ws, "error"))["message"]
                await state(ws, "speaking", utterance="second")
                await state(ws, "listening")
                await ws.send_json({"type": "stop"})
                await audio.receive(timeout=3)
                await ws.send_json(dict(command, utterance="second"))
                assert "Expired" in (await receive_type(ws, "error"))["message"]
                await wait_until(lambda: not gw.sessions)
                assert len(probe.goals) == 1

    asyncio.run(run())


def test_continuous_final_transcript_replaces_withdrawn_target_before_planning():
    async def run():
        async with (deployment(native=False) as (url, probe, _),
                    daemon(url, "stream", stt_base_url=url, policy="permissive") as (engine, ws, _)):
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            await state(ws, "speaking", utterance="repair")
            await state(ws, "listening")
            text = "点击红色按钮等等，改成只标注右边的蓝色按钮。"
            await ws.send_json(dict(type="task", source="voice", revision=0, utterance="repair", text=text))
            await wait_until(lambda: probe.goals and not engine.active)
            assert engine.session.scope.read_only and engine.session.task == text
            assert probe.goals[0][:2] == ("只标注右边的蓝色按钮。", b"")
            assert [c.args[0].type for c in engine.runtime.execute.await_args_list] == ["annotate"]

    asyncio.run(run())


def test_fail_closed_on_model_prefill_error():
    async def run():
        async with deployment() as (url, probe, gw), daemon(url) as (engine, ws, _):
            probe.fail = True
            await state(ws, "listening")
            await wait_until(probe.prefilling.is_set)
            await wait_until(lambda: not gw.sessions and not engine.status()["continuous"])
            assert not probe.goals and not engine.active

    asyncio.run(run())


def test_multiple_proposals_need_a_fresh_frame():
    async def run():
        async with deployment() as (url, probe, _), session(url, False) as client:
            probe.reply = {"actions": [{"type": "click", "x": 34, "y": 42}, {"type": "key", "key": "enter"}]}
            await client.set_goal("click")
            seq, _ = await frame(client)
            await client.request_turn(obs_seq=seq, step=1, include_prev=False)
            events = await drain(client)
            assert [e["action"]["type"] for e in events if e["type"] == "action"] == ["click"]
            assert events[-1]["action_count"] == 1

    asyncio.run(run())


def test_temporal_reference_uses_only_acknowledged_goals_and_survives_streaming():
    async def run():
        async with deployment() as (url, probe, gw), session(url, False) as client:
            media = gw.sessions[client.session_id].live.media
            await client.set_goal("click")
            seq, first = await frame(client)
            turn = await client.request_turn(obs_seq=seq, step=1, include_prev=True)
            event = next(e for e in await drain(client) if e["type"] == "action")
            assert (await progress(client, "bind"))["images"] == 1
            await client.send_action_result(turn_id=turn, action_id="old", ok=True, detail="")
            for color in ("red", "green", "blue"):
                await frame(client, color)
            assert media.previous is None
            await client.send_action_result(turn_id=turn, action_id=event["action_id"], ok=True, detail="")
            await wait_until(lambda: media.previous is not None)
            assert media.previous.data == first
            seq, _ = await frame(client, "yellow")
            await progress(client, frame_seq=seq, images=2)
            await client.request_turn(obs_seq=seq, step=2, include_prev=True)
            assert (await progress(client, "bind", images=2))["reused"]
            await drain(client)
            await client.media_control("goal.clear")
            assert media.previous is media.pending is None
            await client.set_goal("replacement")
            seq, _ = await frame(client, "yellow")
            await client.request_turn(obs_seq=seq, step=1, include_prev=True)
            assert (await progress(client, "bind"))["images"] == 1
            await drain(client)

    asyncio.run(run())


def test_negotiation_probes_do_not_transmit_audio_or_screen_pixels():
    async def run():
        async with deployment(native=False) as (url, probe, gw), daemon(url) as (_, ws, http):
            live = {"gateway_url": url, "gateway_profile": "continuous"}
            for voice, ok in (("off", True), ("native", False)):
                async with http.post("/api/gateway/test", json=dict(live, voice_input=voice)) as response:
                    result = await response.json()
                    assert result["ok"] is ok
                    if ok:
                        assert result["capabilities"]["continuous"] == "continuous.v1"
            async with http.post("/api/audio/stream/test", json=dict(live, voice_input="gateway")) as response:
                assert not (await response.json())["ok"]
            await wait_until(lambda: not gw.sessions)
            assert not probe.frames and not probe.goals
            await state(ws, "listening")
            assert "stopped" in (await receive_type(ws, "error"))["message"]

    asyncio.run(run())


@pytest.mark.parametrize("changed", [False, True])
def test_live_repeat_guard_uses_the_clicked_region_with_temporal_context_off(changed):
    async def run():
        async with deployment() as (url, probe, _), daemon(
            url, "off", policy="balanced", max_steps=2, temporal_context=False,
        ) as (engine, ws, _):
            runtime = engine.runtime

            async def capture():
                img = Image.new("RGB", runtime.size, "white")
                if runtime.execute.await_count:
                    # Only change the half containing the proposed target in the positive case.
                    w, h = img.size
                    img.paste("black", (0 if changed else w // 2, 0, w, h))
                return img

            runtime.capture = capture
            sid = engine.start_task("click a button")
            await wait_until(lambda: not engine.active)
            assert len(probe.goals) == 2
            assert runtime.execute.await_count == (2 if changed else 1)
            if not changed:
                errors = [e["data"]["code"] for e in engine.store.get_events(sid) if e["type"] == "error"]
                assert errors == ["repeated_click"]

    asyncio.run(run())


def _foreground_controls(engine):
    rt = engine.runtime
    rt.mode = "real"
    rt.capture_foreground = lambda: ("Test application", False)
    rt.foreground_window_title = lambda: "Test application"
    rt.metadata = lambda: {"mode": "real"}
    rt.capture = AsyncMock(return_value=Image.new("RGB", rt.size, "white"))
    item = Control((90, 120), "Button", "Notes", (6, 16, 96, 86), True, "Invoke")
    ready = ControlSnapshot((91, 18), rt.size, (item,))
    controls = rt.controls = WindowsControls(lambda: ready.window, lambda x, y: 91)
    controls.model_hints = AsyncMock(side_effect=[
        [["Button", "Previous label", 40, 60]], [["Button", "Current label", 40, 60]],
    ])
    controls.verify = AsyncMock(return_value=True)
    controls.activate = AsyncMock(side_effect=AssertionError("Continuous must use the pointer"))
    rt.execute = AsyncMock(return_value=SimpleNamespace(ok=True, detail="Sent", cancelled=False))
    return rt, controls, ready, item


@pytest.mark.parametrize("case", ["refresh", "off", "vision", "cancel", "repeat"])
def test_continuous_hints_belong_to_requested_frames_and_retries_only(case):
    async def run():
        async with deployment() as (url, probe, gateway), daemon(
            url, "off", policy="balanced", max_steps=3, vision_only=case == "vision",
            share_controls=case != "off", windows_uia_actions=True, takeover_guard=False, ui_settle=False,
        ) as (engine, _, _):
            rt, controls, ready, item = _foreground_controls(engine)
            dup = replace(ready, items=(item, replace(item, runtime_id=(90, 121))))
            controls.observe = AsyncMock(side_effect=[dup, dup if case == "repeat" else ready])
            link = await engine.open_media(listening=False)
            await wait_until(lambda: len(probe.frames) > 0)
            controls.observe.assert_not_awaited()
            assert not probe.observations
            probe.hold.set()
            if case == "vision":
                probe.reply = {"action": {"type": "done"}}
            task = asyncio.create_task(engine.run_task("Click Notes"))
            await wait_until(probe.decoding.is_set)
            server_session = gateway.sessions[link.client.session_id]
            assert "control_hints" not in server_session.metadata
            assert "control_hints" not in server_session.live.metadata
            assert controls.observe.await_count == int(case != "vision")
            if case == "cancel":
                await engine.stop()
            probe.hold.clear()
            result = await asyncio.wait_for(task, 6)
            controls.activate.assert_not_awaited()
            trace = [e["data"] for e in result["events"] if e["type"] == "model_proposal"]
            assert [d["planner"] for d in trace] == ([] if case == "cancel" else ["continuous"])
            if case == "cancel":
                assert result["status"] == "stopped" and len(probe.goals) == 1
                rt.execute.assert_not_awaited()
            elif case == "vision":
                assert probe.observations == [""]
                assert result["status"] == "done"
                controls.observe.assert_not_awaited()
            else:
                assert len(probe.observations) == 2, result["events"][-4:]
                first, second = probe.observations
                assert "Previous label" not in second
                assert ("Previous label" in first) == (case != "off")
                assert ("Current label" in second) == (case != "off")
                assert "No input was sent" in second
                if case == "repeat":
                    assert result["status"] == "error"
                    rt.execute.assert_not_awaited()
                else:
                    assert result["status"] == "done", result["events"][-3:]
                    rt.execute.assert_awaited_once()
                    assert rt.execute.await_args.args[0].x == item.center[0]
            assert "Previous label" not in str(result["events"])

    asyncio.run(run())


@pytest.mark.parametrize("choice", ["reobserve", "clarify", "point", "deny"])
def test_continuous_target_confirmation_across_daemon_and_gateway(choice):
    async def run():
        async with deployment() as (url, probe, _), daemon(
            url, "off", policy="balanced", max_steps=3, vision_only=False,
            share_controls=True, windows_uia_actions=True, takeover_guard=False, ui_settle=False,
        ) as (engine, ws, http):
            rt, controls, ready, item = _foreground_controls(engine)
            if choice == "clarify":
                ready = replace(ready, items=(replace(item, name="Notebook"),))
            controls.observe = AsyncMock(side_effect=[replace(ready, items=(), status="empty"), ready])
            task = asyncio.create_task(engine.run_task('Click "Notes"'))
            await wait_until(lambda: engine.status()["confirmation"])
            payload = engine.status()["confirmation"]
            rid = payload["request_id"]
            assert payload["alternatives"] == ["reobserve", "point", "clarify"]
            assert (await http.put("/api/settings", json={"share_controls": False})).status == 409
            for invalid in ({"request_id": "old"}, {"approved": True}, {"alternative": ["point"]}):
                resp = await http.post("/api/session/confirm", json={
                    "request_id": rid, "approved": False, "alternative": "reobserve", **invalid,
                })
                assert not (await resp.json())["ok"]
            assert engine.status()["confirmation"] == payload
            request = {"type": "confirm", "request_id": rid, "approved": False}
            if choice != "deny":
                request["alternative"] = choice
            if choice in {"reobserve", "point"}:
                await ws.send_json(request)
            else:
                assert (await (await http.post("/api/session/confirm", json=request)).json())["ok"]
            if choice == "clarify":
                await wait_until(lambda: engine.state == "waiting_user")
                await ws.send_json({"type": "message", "text": "Notebook", "revision": 0})
            result = await asyncio.wait_for(task, 5)
            controls.activate.assert_not_awaited()
            assert not engine.resolve_confirmation(True, rid)
            if choice == "deny":
                assert result["status"] == "stopped" and len(probe.goals) == 1
                rt.execute.assert_not_awaited()
                return
            assert result["status"] == "done", result["events"][-5:]
            rt.execute.assert_awaited_once()
            assert rt.execute.await_args.args[0].type == ("annotate" if choice == "point" else "click")
            assert len(probe.goals) == 2
            assert ("No input was sent" in probe.observations[1]) == (choice == "reobserve")
            if choice in {"clarify", "point"}:
                assert ("Notebook" if choice == "clarify" else "Do not click") in str(probe.guidance[1])

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["approve", "interrupt", "changed"])
def test_native_speech_requires_confirmation_and_rechecks_pixels_on_dispatch(outcome):
    async def run():
        async with deployment() as (url, probe, _), daemon(
            url, policy="balanced", takeover_guard=False,
        ) as (engine, ws, _):
            runtime = engine.runtime
            # Exercise real-mode policy on a memory-only runtime without OS APIs.
            runtime.mode = "real"
            runtime.foreground_window_title = lambda: "Example"
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "white"))
            await state(ws, "listening")
            await state(ws, "speaking")
            await ws.send_bytes(b"\x35\x00" * 8000)
            await ws.send_json({"type": "audio_end", "revision": 0})
            await wait_until(lambda: engine.status()["confirmation"])
            confirmation = engine.status()["confirmation"]
            assert not runtime.execute.called
            assert len(probe.goals) == 1
            if outcome == "interrupt":
                await state(ws, "speaking")
                await wait_until(lambda: not engine.active)
                assert not engine.resolve_confirmation(True, confirmation["request_id"])
            else:
                if outcome == "changed":
                    runtime.capture.return_value = Image.new("RGB", runtime.size, "black")
                assert engine.resolve_confirmation(True, confirmation["request_id"])
                await wait_until(lambda: not engine.active)
            assert runtime.execute.await_count == int(outcome == "approve")

    asyncio.run(run())


def test_lost_asr_connection_stops_capture_and_invalidates_unsubmitted_transcript():
    async def run():
        disconnect = asyncio.Event()

        async def upstream(request):
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            await socket.send_json({"type": "ready", "backend": "test-only"})
            await disconnect.wait()
            await socket.close()
            return socket

        app = web.Application()
        app.router.add_get("/gateway/v1/audio/stream", upstream)
        async with (TestServer(app) as stt, deployment(native=False) as (url, probe, gw),
                    daemon(url, "stream", stt_base_url=str(stt.make_url("/"))) as (engine, ws, http),
                    http.ws_connect("/ws/audio?revision=0") as audio):
            await receive_type(audio, "ready")
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            await state(ws, "speaking", utterance="lost")
            await state(ws, "listening")
            await ws.send_json({"type": "ping"})
            await receive_type(ws, "pong")
            disconnect.set()
            await wait_until(lambda: not gw.sessions and engine._continuous is None)
            await ws.send_json({"type": "task", "source": "voice", "revision": 0,
                                "utterance": "lost", "text": "click"})
            assert "Expired" in (await receive_type(ws, "error"))["message"]
            assert not probe.goals and not engine.runtime.execute.called

    asyncio.run(run())


def test_image_and_speech_reuse_match_only_their_own_bytes_and_goal():
    async def run():
        async with deployment() as (url, _, _), session(url) as client:
            await frame(client)
            await progress(client, samples=0)
            await client.begin_speech(10)
            pcm = b"\x01\x02" * 8000
            await client.send_audio(pcm)
            await progress(client, samples=8000, visual_reused=True, speech_reused=False)
            await client.send_audio(pcm)
            await progress(client, samples=16000, visual_reused=True, speech_reused=False)
            await client.end_audio()
            red, _ = await frame(client, "red")
            await progress(client, frame_seq=red, samples=16000, visual_reused=False, speech_reused=True)
            await client.set_goal("", spoken=True)
            await client.media_control("goal.clear")
            await client.begin_speech(20)
            await client.send_audio(pcm + pcm)
            await progress(client, utterance=2, samples=16000, visual_reused=False, speech_reused=False)
        assert client._media_closed.is_set()

    asyncio.run(run())


def test_cancelled_microphone_stop_still_drains_the_detached_transport():
    async def run():
        async with deployment() as (url, _, gw), daemon(url) as (engine, _, _):
            live = await engine.open_media()
            client = live.client
            http = client._http
            closing, release = asyncio.Event(), asyncio.Event()
            original = client.close_session

            async def delayed_close():
                closing.set()
                await release.wait()
                await original()

            client.close_session = delayed_close
            handler = asyncio.create_task(engine.stop("microphone_closed"))
            try:
                await asyncio.wait_for(closing.wait(), 3)
                assert engine._continuous is None
                # The HUD can go away before its last idle message returns.
                handler.cancel()
                await asyncio.sleep(0)
                shutdown = asyncio.create_task(engine.close())
                await asyncio.sleep(0)
                assert not shutdown.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await handler
                await asyncio.wait_for(shutdown, 3)
                assert http.closed and client._http is None and client._reader_task is None
                assert not gw.sessions
            finally:
                release.set()
                await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("direct_gateway", [False, True])
def test_silent_continuous_utterance_cannot_bind_a_goal_or_reuse_previous_voice(direct_gateway):
    async def run():
        async with deployment() as (url, probe, gw), session(url) as client:
            sid = client.session_id
            await frame(client)
            padding = bytes(6400)
            await client.begin_speech(0)
            for samples in (padding, b"\x20\x00\x41\x01" * 1600, padding):
                await client.send_audio(samples)
            await client.end_audio()
            await client.set_goal("", spoken=True)
            await client.media_control("goal.clear")

            await client.begin_speech(1000)
            await client.send_audio(padding)
            await client.send_audio(padding)
            if direct_gateway:
                # Emulate a client without the local check.
                with pytest.raises(GatewayConnectionError):
                    await client.media_control("media.end", utterance=2, offset=6400)
                await wait_until(lambda: sid not in gw.sessions)
            else:
                with pytest.raises(GatewayConnectionError, match="silent"):
                    await client.end_audio()
            with pytest.raises(GatewayConnectionError):
                await client.set_goal("", spoken=True)
            assert not probe.goals
        assert not gw.sessions

    asyncio.run(run())


def test_continuous_turns_skips_noise_coalesces_backpressure_and_preserves_transients():
    from PIL import ImageDraw
    from openskydive.client.continuous import ContinuousTurns
    from openskydive.routing import resolve_connection

    async def run():
        async with deployment(native=False) as (url, probe, _):
            settings = Settings(gateway_url=url, gateway_profile="continuous", voice_input="off", fps=20)
            plan = resolve_connection(settings, gateway=True)
            client = GatewayClient.continuous(url)
            turns = ContinuousTurns(client, settings, plan)

            size = (1280, 800)
            base = Image.new("RGB", size, (235, 240, 248))
            noise = base.copy()
            ImageDraw.Draw(noise).rectangle((500, 100, 502, 116), fill=(30, 30, 30))
            btn = base.copy()
            ImageDraw.Draw(btn).rectangle((600, 300, 624, 324), fill=(220, 60, 70))
            dialog = base.copy()
            ImageDraw.Draw(dialog).rectangle((300, 200, 900, 600), fill=(220, 60, 70))

            # 1) Static + 2px caret noise skipped, 24x24 button sent immediately (within 1s heartbeat).
            seq_imgs = [base, noise, base, btn]
            idx = 0
            rt = SimpleNamespace(size=size)

            async def cap():
                nonlocal idx
                img = seq_imgs[min(idx, len(seq_imgs) - 1)]
                idx += 1
                return img

            rt.capture = cap
            failures = []
            try:
                await turns.start(rt, lambda: False, failures.append, listening=False)
                await wait_until(lambda: idx >= len(seq_imgs) and turns.sent_frames >= 2)
                assert not failures
                assert turns.skipped_unchanged >= 2
                assert turns.sent_frames == 2  # initial + 24x24 button

                # 2) Backpressured send: hold first frame in-flight, queue dialog (meaningful) then
                # revert to btn (same as committed baseline) -> transient transition must still send.
                gate = asyncio.Event()
                orig_send = client.send_frame
                telemetry_log = []

                async def slow_send(img, **kwargs):
                    telemetry_log.append(dict(kwargs.get("telemetry") or {}))
                    if not gate.is_set():
                        await gate.wait()
                    return await orig_send(img, **kwargs)

                client.send_frame = slow_send
                seq_imgs.extend([dialog, dialog, btn, btn])
                # Force a quick transient: let dialog enqueue while gate holds a heartbeat or changed frame.
                # Trigger an in-flight send first with a second dialog change:
                await wait_until(lambda: len(telemetry_log) >= 1 and turns.coalesced_frames >= 1 and idx >= len(seq_imgs))
                gate.set()
                await wait_until(lambda: turns.sent_frames >= 4 and not turns._mailbox.has_pending)
                assert not failures
                assert turns.coalesced_frames >= 1
                assert turns.transient_changes >= 1 or any(t.get("transient_evicted") for t in telemetry_log)
            finally:
                await turns.close()

    asyncio.run(run())


def test_continuous_turns_protected_window_and_pinned_request_do_not_corrupt_baseline():
    from PIL import ImageDraw
    from openskydive.client.continuous import ContinuousTurns
    from openskydive.client.turns import Turn
    from openskydive.providers.base import PlanContext
    from openskydive.routing import resolve_connection

    async def run():
        async with deployment(native=False) as (url, probe, _):
            settings = Settings(gateway_url=url, gateway_profile="continuous", voice_input="off", fps=20)
            plan = resolve_connection(settings, gateway=True)
            client = GatewayClient.continuous(url)
            turns = ContinuousTurns(client, settings, plan)

            size = (640, 400)
            base = Image.new("RGB", size, "white")
            changed = base.copy()
            ImageDraw.Draw(changed).rectangle((100, 100, 300, 300), fill="blue")
            blocked = [False]
            phase = [0]

            async def cap():
                if phase[0] == 0:
                    return base
                if phase[0] == 1:
                    # Protected foreground switches mid-capture: frame must be discarded without updating baseline.
                    blocked[0] = True
                    return changed
                return changed

            rt = SimpleNamespace(size=size, capture=cap)
            failures = []
            try:
                await turns.start(rt, lambda: blocked[0], failures.append, listening=False)
                await wait_until(lambda: turns.sent_frames == 1)
                phase[0] = 1
                await asyncio.sleep(0.08)
                sent_while_blocked = turns.sent_frames
                assert sent_while_blocked == 1
                # Unblock: changed frame must still differ from committed base and send immediately.
                phase[0] = 2
                blocked[0] = False
                await wait_until(lambda: turns.sent_frames >= 2)

                # Pinned GatewayTurns.request() must send exact pinned frame cleanly.
                await turns.bind_goal("click", spoken=False, instructions="", metadata={})
                ctx = PlanContext(task="click", step=1, screen=changed, screen_size=size, action_frame_size=size)
                turn = Turn(ctx, revision=0, capture_ms=1.0, window="test")
                jpeg = await turns.request(turn, lambda: False)
                assert jpeg is not None and turn.obs_seq > 0 and turn.turn_id
                assert not failures
            finally:
                await turns.close()

    asyncio.run(run())
