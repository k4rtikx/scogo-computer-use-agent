"""Local transport tests for transcribed speech and raw microphone input. No real models."""

import asyncio
import base64
import io
import json
import wave

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from openskydive import cli
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.stt import GatewaySTT
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.server import create_app
from openskydive.store import Store


@pytest.mark.parametrize("route", ["direct", "dedicated-stt", "gateway-stt"])
def test_transcribed_voice_uses_one_image_request_without_model_audio(route):
    async def scenario():
        via_gateway = route == "gateway-stt"
        uploads = []
        requests = []
        transcript = "Describe the current window"
        clip = io.BytesIO()
        with wave.open(clip, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(b"\x10\x00" * 1600)

        async def transcribe(request):
            form = await request.post()
            uploads.append((request.headers.get("Authorization"), form["model"], form["file"].file.read()))
            return web.json_response({"text": transcript})

        async def chat(request):
            requests.append((request.headers.get("Authorization"), await request.json()))
            content = json.dumps({"action": {"type": "done", "text": "transport test"}})
            return web.json_response({"choices": [{"message": {"content": content}}]})

        api = web.Application()
        api.router.add_post("/v1/audio/transcriptions", transcribe)
        api.router.add_post("/v1/chat/completions", chat)
        async with TestServer(api) as service:
            base = str(service.make_url("/v1"))
            registry = AdapterRegistry()
            registry.register(StepProviderAdapter(
                route="vision-http",
                provider_factory=lambda: OpenAICompatProvider(model="test-vision", base_url=base, api_key="vision-only"),
            ))
            stt = GatewaySTT(backend="remote", base_url=base, model="test-stt", api_key="speech-only")
            gateway = create_gateway_app(Settings(), registry=registry, stt=stt if via_gateway else GatewaySTT(backend="off"))
            async with TestServer(gateway) as gw:
                settings = Settings(
                    gateway_url="" if route == "direct" else str(gw.make_url("/")),
                    gateway_profile="step", local_fast_commands=False,
                    provider="openai", model="test-vision", base_url=base, api_key="vision-only",
                    stt_base_url="" if via_gateway else base, stt_model="test-stt",
                    stt_api_key="" if via_gateway else "speech-only",
                )
                runtime, store = VirtualRuntime(), Store(":memory:")
                engine = AgentEngine(settings, runtime, store)
                app = create_app(settings, runtime=runtime, store=store, engine=engine, persist_settings=False)
                async with TestClient(TestServer(app)) as client:
                    response = await client.post("/api/audio/transcribe", data=clip.getvalue(),
                                                 headers={"Content-Type": "audio/wav"})
                    assert response.status == 200
                    text = (await response.json())["text"]
                    assert text == transcript
                    result = await asyncio.wait_for(engine.run_task(text, source="voice"), timeout=5)
                    assert result["status"] == "done", result["events"]
                    events = result["events"]
                    assert next(e["data"] for e in events if e["type"] == "task")["source"] == "voice"
                    sessions = [e["data"] for e in events if e["type"] == "gateway_session"]
                    if route == "direct":
                        assert not sessions
                    else:
                        session, = sessions
                        assert session["mode"] == "step" and session["capabilities"]["audio"] is False
        assert uploads == [("Bearer speech-only", "test-stt", clip.getvalue())]
        (auth, body), = requests
        assert auth == "Bearer vision-only"
        parts = body["messages"][-1]["content"]
        assert {p["type"] for p in parts} == {"text", "image_url"}
        assert any(transcript in p.get("text", "") for p in parts)

    asyncio.run(scenario())


def test_changing_presets_discards_unbound_audio_and_keeps_safety_settings():
    async def scenario():
        settings = Settings(gateway_url="127.0.0.1:8780", gateway_profile="native-realtime",
                            policy="strict", vision_only=True, stt_base_url="http://localhost:8178/v1")
        runtime, store = VirtualRuntime(), Store(":memory:")
        engine = AgentEngine(settings, runtime, store)
        app = create_app(settings, runtime=runtime, store=store, engine=engine, persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            await engine.send_audio(b"\x10\x00" * 320)
            response = await client.put("/api/settings", json={"gateway_profile": "step", "realtime": False})
            assert response.status == 200
            saved = await response.json()
            assert saved["gateway_profile"] == "step"
            assert saved["policy"] == "strict" and saved["vision_only"] is True
            assert saved["stt_base_url"] == "http://localhost:8178/v1"
            assert not engine._pending_audio

    asyncio.run(scenario())


@pytest.mark.parametrize(("flags", "expected"), [
    ([], ("native-realtime", True, True)), (["--profile", "step"], ("step", False, False))
])
def test_daemon_respects_saved_profile_until_explicit_override(monkeypatch, flags, expected):
    # Stop before opening devices or starting the server.
    selected = []

    async def capture_settings(args, settings, mode):
        selected.append((settings.gateway_profile, settings.realtime, settings.temporal_context))
        raise ValueError("end of settings probe")

    monkeypatch.setattr(cli, "load_settings", lambda: Settings(
        gateway_profile="native-realtime", realtime=True, temporal_context=True,
    ))
    monkeypatch.setattr(cli, "_runtime_for", capture_settings)
    args = cli.build_parser().parse_args(["daemon", "--virtual", *flags])
    assert asyncio.run(cli._run_daemon(args)) == 2
    assert selected == [expected]


def test_native_voice_uses_realtime_websocket_without_file_transcription():
    async def scenario():
        received = []

        async def live(request):
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            async for msg in socket:
                event = msg.json()
                received.append(event)
                if event["type"] == "session.update":
                    await socket.send_json({"type": "session.updated"})
                elif event["type"] == "response.create":
                    await socket.send_json({
                        "type": "response.output_text.delta",
                        "delta": json.dumps({"action": {"type": "done", "text": "transport test"}}),
                    })
                    await socket.send_json({"type": "response.done", "response": {"status": "completed"}})
            return socket

        api = web.Application()
        api.router.add_get("/live", live)
        async with TestServer(api) as service:
            endpoint = str(service.make_url("/live").with_scheme("ws"))
            config = Settings(provider="openai", api_key="test-only", base_url=endpoint)
            gateway = create_gateway_app(config, stt=GatewaySTT(backend="off"))
            async with TestServer(gateway) as gw:
                settings = Settings(gateway_url=str(gw.make_url("/")), gateway_profile="native-realtime",
                                    local_fast_commands=False)
                engine = AgentEngine(settings, VirtualRuntime(), Store(":memory:"))
                try:
                    await engine.send_audio(b"\x10\x00" * 1600)
                    result = await asyncio.wait_for(engine.run_task(
                        "Listen to the spoken instruction in the audio clip and act on the screenshot.", source="voice"
                    ), timeout=5)
                    assert result["status"] == "done", result["events"]
                    session = next(e["data"] for e in result["events"] if e["type"] == "gateway_session")
                    assert session["route"] == "native-openai-realtime"
                    assert session["capabilities"]["audio"] is True
                finally:
                    await engine.close()
                    engine.runtime.close()
                    engine.store.close()

        (pcm,) = [base64.b64decode(e["audio"]) for e in received if e["type"] == "input_audio_buffer.append"]
        assert len(pcm) == 2400 * 2  # 100 ms, resampled from 16 kHz to 24 kHz
        assert any(e.get("item", {}).get("content", [{}])[0].get("type") == "input_image" for e in received)
        assert sum(e["type"] == "response.create" for e in received) == 1

    asyncio.run(scenario())


def test_rejected_pcm_cannot_be_retried_as_text_or_leak_into_the_next_task():
    async def scenario():
        gateway = create_gateway_app(Settings(provider="mock"), stt=GatewaySTT(backend="off"))
        async with TestServer(gateway) as gw:
            settings = Settings(gateway_url=str(gw.make_url("/")), local_fast_commands=False)
            engine = AgentEngine(settings, VirtualRuntime(), Store(":memory:"))
            try:
                with pytest.raises(ValueError, match="No microphone audio"):
                    engine.start_task(
                        "Listen to the spoken instruction in the audio clip and act on the screenshot.", source="voice"
                    )
                await engine.send_audio(b"\x10\x00" * 320)
                result = await engine.run_task("Inspect screen", source="voice")
                assert result["status"] == "error"
                assert not any(e["type"] in {"action", "gateway_session"} for e in result["events"])
                result = await engine.run_task("Open Notes", source="text")
                assert result["status"] == "done"
                session = next(e["data"] for e in result["events"] if e["type"] == "gateway_session")
                assert session["capabilities"]["audio"] is False
            finally:
                await engine.close()
                engine.runtime.close()
                engine.store.close()

    asyncio.run(scenario())
