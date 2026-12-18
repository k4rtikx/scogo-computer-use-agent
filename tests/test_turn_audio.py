"""A full recording is one task input. No actual microphone, GPU or cloud API."""

import asyncio
import base64
import io
import json
import wave

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, create_gateway_app
from openskydive.gateway.local_realtime import LocalVllmRealtimeAdapter
from openskydive.gateway.sglang_realtime import SGLangRealtimeAdapter
from openskydive.gateway.stt import GatewaySTT
from openskydive.server import create_app
from openskydive.store import Store


HEADERS = {"Content-Type": "audio/wav"}
PCM = b"\x00\x10\x00\xf0" * 1600  # synthetic signal above both adapters' silence thresholds


def recording(pcm=PCM, *, hz=16000, channels=1):
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((channels, 2, hz, 0, "NONE", "NONE"))
        wav.writeframes(pcm)
    return out.getvalue()


def desktop(url):
    cfg = Settings(gateway_url=url, gateway_profile="step", voice_input="clip", policy="strict",
                   local_fast_commands=False, vision_only=True, max_steps=4, realtime=True)
    runtime, store = VirtualRuntime(), Store(":memory:")
    engine = AgentEngine(cfg, runtime, store)
    daemon = create_app(cfg, runtime=runtime, store=store, engine=engine, persist_settings=False)
    return TestClient(TestServer(daemon)), engine


def test_rejected_recordings_leave_no_pending_audio():
    async def scenario():
        client, engine = desktop("localhost:8780")
        async with client:
            for payload in [b"bad", recording(hz=8000), recording(channels=2), recording(bytes(3200)),
                            recording(PCM[:300]), recording(PCM * 31), recording()[:-10]]:
                r = await client.post("/api/session/start", headers=HEADERS, data=payload)
                assert r.status == 400, await r.text()
            r = await client.post("/api/session/start?revision=1", headers=HEADERS, data=recording())
            assert r.status == 409
            await engine.send_audio(PCM)
            assert not engine._pending_audio and not engine.active
            r = await client.post("/api/audio/transcribe", headers=HEADERS, data=recording())
            assert r.status == 409

    asyncio.run(scenario())


def test_stop_during_voice_upload_does_not_start_a_task(monkeypatch):
    async def scenario():
        client, engine = desktop("localhost:8780")
        received, release = asyncio.Event(), asyncio.Event()
        read = web.Request.read

        async def delayed_read(request):
            if request.path == "/api/session/start":
                received.set()
                await release.wait()
            return await read(request)

        monkeypatch.setattr(web.Request, "read", delayed_read)
        async with client:
            task = asyncio.create_task(client.post("/api/session/start", headers=HEADERS, data=recording()))
            await asyncio.wait_for(received.wait(), 2)
            response = await client.post("/api/session/stop")
            assert response.status == 200
            release.set()
            assert (await asyncio.wait_for(task, 2)).status == 409
            assert not engine.active and not engine._pending_audio and engine.session is None

    asyncio.run(scenario())


@pytest.mark.parametrize("adapter", [LocalVllmRealtimeAdapter, SGLangRealtimeAdapter])
@pytest.mark.parametrize("reject", [False, True], ids=["keep-across-steps", "no-text-fallback"])
def test_step_gateway_preserves_required_audio_for_one_task_only(adapter, reject):
    async def scenario():
        calls = []

        async def chat(request):
            data = await request.json()
            calls.append(data)
            if reject:
                return web.json_response({"error": "input_audio unsupported"}, status=400)
            line = "wait 50\n" if len(calls) == 1 else "done Finished inspection\n"
            chunk = {"choices": [{"delta": {"content": line}, "index": 0}]}
            return web.Response(text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")

        service = web.Application()
        service.router.add_post("/v1/chat/completions", chat)
        async with TestServer(service) as backend:
            registry = AdapterRegistry()
            registry.register(adapter(model="synthetic", base_url=str(backend.make_url("/v1")),
                                      kv_mode="single", format="compact"))
            gateway = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"))
            async with TestServer(gateway) as gw:
                client, engine = desktop(str(gw.make_url("/")))
                async with client:
                    r = await client.post("/api/session/start?revision=0", headers=HEADERS, data=recording())
                    assert r.status == 200, await r.text()
                    session_id = (await r.json())["session_id"]
                    await asyncio.wait_for(engine._runner, 6)
                    events = engine.store.get_events(session_id)
                    session, = [e["data"] for e in events if e["type"] == "gateway_session"]
                    assert session["mode"] == "step" and session["capabilities"]["audio"]
                    assert not engine._pending_audio
                    if reject:
                        assert engine.session.status == "error", events
                        assert not any(e["type"] in {"action", "done"} for e in events)
                        assert len(calls) == 1
                    else:
                        assert engine.session.status == "done", [(e["type"], e["data"].get("message")) for e in events]
                        assert len(calls) == 2
                    for call in calls:
                        parts = call["messages"][-1]["content"]
                        assert any(part["type"] == "image_url" for part in parts)
                        audio, = [p["input_audio"] for p in parts if p["type"] == "input_audio"]
                        with wave.open(io.BytesIO(base64.b64decode(audio["data"])), "rb") as wav:
                            assert wav.readframes(wav.getnframes()) == PCM
                    if not reject:
                        result = await asyncio.wait_for(engine.run_task("Describe the visible window"), 5)
                        assert result["status"] == "done"
                        assert len(calls) == 3
                        assert "input_audio" not in json.dumps(calls[-1])
                        assert result["verification"] == "unknown"

    asyncio.run(scenario())
