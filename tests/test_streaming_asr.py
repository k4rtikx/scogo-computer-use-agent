"""Unit and WebSocket integration tests for sherpa-onnx true-streaming ASR + Silero VAD."""

from __future__ import annotations

import asyncio
import subprocess
import struct
import sys
from typing import Any

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from openskydive.config import Settings, gateway_stt_ws_url
from openskydive.gateway import AdapterRegistry, create_gateway_app
from openskydive.gateway.streaming_asr import (
    SenseVoiceVadSession,
    SherpaStreamingASR,
    StreamingASRSession,
    sherpa_onnx_installed,
)
from openskydive.gateway.stt import GatewaySTT


def test_base_gateway_without_numpy():
    # Simulate the base installation in a fresh interpreter even on ML workstations.
    code = """
import sys
sys.modules['numpy'] = None
from openskydive.gateway import create_gateway_app
from openskydive.gateway import streaming_asr as asr
assert not asr.sherpa_onnx_installed()
assert asr.wav_bytes_to_float32_16k(b'RIFF' + bytes(64)) is None
try:
    asr.StreamingASRSession(None, None)
except RuntimeError as exc:
    assert 'openskydive[asr]' in str(exc)
else:
    raise AssertionError('expected missing optional speech dependency')
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


class _FakeStream:
    def __init__(self) -> None:
        self.samples_fed = 0

    def accept_waveform(self, _sr: int, samples: Any) -> None:
        self.samples_fed += len(samples)


class _FakeRecognizer:
    def __init__(self, texts: list[str], endpoint_at: int = 2) -> None:
        self._texts = texts
        self._endpoint_at = endpoint_at
        self._calls = 0

    def create_stream(self) -> _FakeStream:
        return _FakeStream()

    def is_ready(self, _stream: _FakeStream) -> bool:
        return False

    def decode_stream(self, _stream: _FakeStream) -> None:
        pass

    def get_result(self, _stream: _FakeStream) -> str:
        idx = min(self._calls, len(self._texts) - 1)
        self._calls += 1
        return self._texts[idx]

    def is_endpoint(self, _stream: _FakeStream) -> bool:
        return self._calls >= self._endpoint_at

    def reset(self, stream: _FakeStream) -> None:
        stream.samples_fed = 0


def test_gateway_stt_ws_url_derivation():
    assert gateway_stt_ws_url("http://127.0.0.1:9999") == "ws://127.0.0.1:9999/gateway/v1/audio/stream"
    assert gateway_stt_ws_url("ws://127.0.0.1:9999/gateway/v1/ws") == "ws://127.0.0.1:9999/gateway/v1/audio/stream"
    assert gateway_stt_ws_url("https://gw.example.com") == "wss://gw.example.com/gateway/v1/audio/stream"


def test_streaming_asr_session_emits_partial_and_final():
    rec = _FakeRecognizer(["打开", "打开浏览器", "打开浏览器"], endpoint_at=2)
    sess = StreamingASRSession(rec, vad=None)
    chunk = struct.pack("<" + "h" * 512, *([1000] * 512))

    evs1 = sess.feed_pcm16(chunk)
    assert any(e["type"] == "vad" and e["speaking"] is True for e in evs1)
    assert any(e["type"] == "partial" and e["text"] == "打开" for e in evs1)

    evs2 = sess.feed_pcm16(chunk)
    assert any(e["type"] == "partial" and e["text"] == "打开浏览器" for e in evs2)
    assert any(e["type"] == "final" and e["text"] == "打开浏览器" for e in evs2)


def test_gateway_audio_stream_websocket_and_health():
    async def scenario():
        stt = GatewaySTT(backend="off")
        reg = AdapterRegistry()
        app = create_gateway_app(Settings(), registry=reg, stt=stt)

        async with TestServer(app) as server:
            async with aiohttp.ClientSession() as http:
                async with http.get(server.make_url("/gateway/v1/health")) as resp:
                    data = await resp.json()
                    assert data["ok"] is True
                    assert data["stt_streaming"] is False

                async with http.ws_connect(server.make_url("/gateway/v1/audio/stream")) as ws:
                    msg = await ws.receive_json()
                    assert msg["type"] == "unavailable"
                    assert msg["streaming_unavailable"] is True

    asyncio.run(scenario())


def test_gateway_audio_stream_live_sherpa_websocket():
    """End-to-end real sherpa-onnx Streaming Paraformer + Silero VAD WebSocket handshake & feed."""
    if not sherpa_onnx_installed():
        pytest.skip("Install the optional ASR extra for local model tests")

    async def scenario():
        stt = GatewaySTT(backend="sherpa")
        assert stt.supports_streaming is True
        reg = AdapterRegistry()
        app = create_gateway_app(Settings(), registry=reg, stt=stt)

        async with TestServer(app) as server:
            async with aiohttp.ClientSession() as http:
                async with http.get(server.make_url("/gateway/v1/health")) as resp:
                    data = await resp.json()
                    assert data["stt_streaming"] is True
                    assert "sensevoice" in data["stt_backend"]

                async with http.ws_connect(server.make_url("/gateway/v1/audio/stream")) as ws:
                    ready = await ws.receive_json()
                    assert ready["type"] == "ready"
                    assert ready["sample_rate"] == 16000
                    # Send adaptive mode toggle + 64ms of silence + ping/flush.
                    await ws.send_json({"type": "mode", "active": True})
                    await ws.send_bytes(b"\x00\x00" * 1024)
                    await ws.send_json({"type": "ping"})
                    pong = await ws.receive_json()
                    assert pong["type"] == "pong"
                    await ws.send_json({"type": "flush"})
                    await ws.close()

    asyncio.run(scenario())


def test_sensevoice_clean_transcript_strips_tags_and_fillers():
    from openskydive.gateway.streaming_asr import _clean_transcript
    from openskydive.local_commands import LocalCommandRouter

    assert _clean_transcript("<|zh|><|NEUTRAL|><|Speech|>打开2048游戏") == "打开2048游戏"
    assert _clean_transcript("呃。") == ""
    assert _clean_transcript("嗯") == ""
    assert _clean_transcript("H.") == ""
    assert _clean_transcript("The.") == ""
    assert _clean_transcript("你你你你你。") == ""
    assert _clean_transcript("上上上。") == "上上上。"
    assert _clean_transcript("停停停！") == "停停停！"
    assert _clean_transcript("  打开   Chrome  ") == "打开 Chrome"

    router = LocalCommandRouter()
    m1 = router.match("打开Firefox。", screen_size=(3840, 2160), runtime_mode="real")
    assert m1 and m1[0].action.type == "open_app" and m1[0].action.text == "firefox"
    m2 = router.match("点开微信。", screen_size=(3840, 2160), runtime_mode="real")
    assert m2 and m2[0].action.type == "open_app" and m2[0].action.text == "wechat"
    for phrase in ("打开fif。", "打开filef。", "打开 fire force。", "打开 file source.", "open fire fox"):
        assert _clean_transcript(phrase) == phrase
        local = router.match(phrase, runtime_mode="real", spoken=True)
        assert local and local[0].action.type == "open_app" and local[0].action.text == "firefox"
        assert router.match(phrase, runtime_mode="real") is None
    for phrase in ("在fire force上玩2048游戏。", "firerefox.", "搜索 fire force", "输入“请下来  we chat”",
                   'type "we chat  and sub lime"', "输入打开fif。", "点击任务栏里的filef。"):
        assert _clean_transcript(phrase) == phrase
        assert not (plans := router.match(phrase, spoken=True)) or plans[0].action.type != "open_app"
    m3 = router.match("好，打开Firefox。", screen_size=(3840, 2160), runtime_mode="real")
    assert m3 and m3[0].action.type == "open_app" and m3[0].action.text == "firefox"
    m4 = router.match("点开任务栏里的微信。", screen_size=(3840, 2160), runtime_mode="real")
    assert m4 is None  # The requested taskbar icon is not a generic launch.
    m5 = router.match("上。", screen_size=(3840, 2160), runtime_mode="real")
    assert m5 and [p.action.keys for p in m5[:-1]] == ["up"] and m5[-1].action.type == "done"
    m6 = router.match("按方向键上下上下。", screen_size=(3840, 2160), runtime_mode="real")
    assert m6 and [p.action.keys for p in m6[:-1]] == ["up", "down", "up", "down"]
    m7 = router.match("好，开始玩这个游戏呃，我说方向键上下上下。", screen_size=(3840, 2160), runtime_mode="real")
    assert m7 is None  # Starting the game needs an observation before the first key.
    m8 = router.match("up down left right", screen_size=(3840, 2160), runtime_mode="real")
    assert m8 and [p.action.keys for p in m8[:-1]] == ["up", "down", "left", "right"]
    m9 = router.match("啊，我指挥你玩吧，左右左右。", screen_size=(3840, 2160), runtime_mode="real")
    assert m9 and [p.action.keys for p in m9[:-1]] == ["left", "right", "left", "right"]
    m10 = router.match("上下上下。", screen_size=(3840, 2160), runtime_mode="real")
    assert m10 and [p.action.keys for p in m10[:-1]] == ["up", "down", "up", "down"]
    # A Chinese expression meaning "approximately" must not trigger arrow keys.
    assert router.match("超过100分左右。", screen_size=(3840, 2160), runtime_mode="real") is None

    # Correct Mandarin stop-command homophones without altering requests to download or keep listening.
    assert _clean_transcript("超过100分的时候听下来。") == "超过100分的时候停下来。"
    assert _clean_transcript("请下来就行了。") == "停下来就行了。"
    assert _clean_transcript("超过400分再再请下来。") == "超过400分再再停下来。"
    assert _clean_transcript("先听下。") == "先停下。"
    assert _clean_transcript("请下载这个文件。") == "请下载这个文件。"
    assert _clean_transcript("继续听下去。") == "继续听下去。"
    assert _clean_transcript("听一下音乐。") == "听一下音乐。"


class _EnergyVad:
    speaking = False

    def accept_waveform(self, samples):
        assert len(samples) == 512
        self.speaking = bool(samples[0])

    def is_speech_detected(self):
        return self.speaking

    def empty(self):
        return True

    def reset(self):
        self.speaking = False


def _session(model):
    if model == "sensevoice":
        session = SenseVoiceVadSession(None, _EnergyVad())
        session._transcribe_partial = lambda samples: "Open Notes."
        session._transcribe_samples = lambda samples: "Open Notes and wait."
        return session
    return StreamingASRSession(_FakeRecognizer(["Open Notes and wait."], endpoint_at=1), _EnergyVad())


@pytest.mark.parametrize("model", ["sensevoice", "paraformer"])
def test_asr_uses_sample_boundaries_and_clears_the_idle_tail(model):
    speech = b"\x00\x10" * 512
    quiet = bytes(1024)
    pcm = speech * 18 + quiet * 6 + speech * 15 + quiet * 18
    for n in (1280, 190, 8192, len(pcm)):
        session = _session(model)
        events = []
        for i in range(0, len(pcm), n):
            events += session.feed_pcm16(pcm[i:i+n])
        assert [e["speaking"] for e in events if e["type"] == "vad"] == [True, False]
        assert [e["text"] for e in events if e["type"] == "final"] == ["Open Notes and wait."]
        assert session.feed_pcm16(speech[:900]) == []
        assert session.flush() == []
        assert session.feed_pcm16(quiet) == []
        assert session.flush() == []
        with pytest.raises(ValueError):
            session.feed_pcm16(b"\x01")


@pytest.mark.parametrize("model", ["sensevoice", "paraformer"])
def test_overflow_is_not_an_actionable_utterance(model):
    speech = b"\x00\x10" * 512
    session = _session(model)
    events = session.feed_pcm16(speech * 471)
    assert events[-1]["type"] == "error"
    assert not [e for e in events if e["type"] == "final"]
    assert session.flush() == []
    with pytest.raises(ValueError):
        session.feed_pcm16(speech)
    session.reset()
    assert session.feed_pcm16(speech * 15)[0] == {"type": "vad", "speaking": True}
    assert session.flush()[-1]["reason"] == "flush"
    assert session.flush() == []


def test_stt_only_gateway_flush_ack_and_incomplete_pcm(monkeypatch):
    async def run():
        stt = GatewaySTT(backend="off")
        stt.mode = "sensevoice"
        monkeypatch.setattr(stt, "create_stream_session", lambda: _session("sensevoice"))
        app = create_gateway_app(Settings(), registry=AdapterRegistry(), stt=stt, auth_tokens={"local"})
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            async with http.get(server.make_url("/gateway/v1/health")) as resp:
                capabilities = await resp.json()
                assert capabilities["modes"] == []
                assert capabilities["active_audio_requests"] == 0
                assert capabilities["stt_streaming"]
            async with http.get(server.make_url("/gateway/v1/ws")) as resp:
                assert resp.status == 404
            url = server.make_url("/gateway/v1/audio/stream")
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await http.ws_connect(url)
            async with http.ws_connect(url, headers={"Authorization": "Bearer local"}) as ws:
                assert (await ws.receive_json())["type"] == "ready"
                async with http.get(server.make_url("/gateway/v1/health")) as resp:
                    assert (await resp.json())["active_audio_requests"] == 1
                await ws.send_bytes(b"\x00\x10" * 8000)
                await ws.send_json({"type": "flush"})
                events = []
                while not events or events[-1]["type"] != "flushed":
                    events.append(await ws.receive_json(timeout=2))
                assert [e["type"] for e in events] == ["vad", "partial", "vad", "final", "flushed"]
                await ws.send_bytes(b"\x01")
                assert (await ws.receive_json(timeout=2))["type"] == "error"

    asyncio.run(run())


@pytest.mark.parametrize("args", [
    ["--no-stt"], ["--stt-backend", "remote"], ["--stt-base-url", "https://example.invalid"],
    ["--provider", "mock"], ["--demo"],
])
def test_standalone_recognition_rejects_remote_and_planner_options(args, capsys):
    from openskydive.cli import main

    assert main(["gateway", "--stt-only", *args]) == 2
    assert "local STT backend" in capsys.readouterr().err
