"""Local streaming ASR lifecycle, using an in-memory desktop and loopback-only test servers."""

import asyncio
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, unused_port

from openskydive import server
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client import asr
from openskydive.config import Settings, load_settings
from openskydive.gateway import streaming_asr
from openskydive.local_worker import worker_environment
from openskydive.store import Store

LOCAL = "/api/audio/stream/local"
TEST = "/api/audio/stream/test"
STREAM = "/gateway/v1/audio/stream"


def client(settings, *, persist=False):
    app = server.create_app(settings, runtime=VirtualRuntime(), store=Store(":memory:"), persist_settings=persist)
    return TestClient(TestServer(app))


async def wait_for(predicate):
    async def until():
        while not predicate():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(until(), 3)


class SpeechChild:
    """Use the real supervisor, WebSockets and authorization with no native ASR dependency."""

    def __init__(self):
        self.stdout = asyncio.StreamReader()
        self.stdin = self
        self.stop = asyncio.Event()
        self.closed = False
        self.received = []
        self.connections = 0
        self.options = {}
        app = web.Application()
        app.router.add_get(STREAM, self.speech)
        self.http = TestServer(app, port=asr.LOCAL_PORT)

    def write(self, data):
        self.options = json.loads(data)
        assert set(self.options) == {"token", "port", "download"}
        assert self.options["port"] == asr.LOCAL_PORT
        self.stdout.feed_data(b"loading\n")

    async def speech(self, request):
        assert request.headers.get("Authorization") == "Bearer " + self.options["token"]
        self.connections += 1
        stream = web.WebSocketResponse()
        await stream.prepare(request)
        await stream.send_json({"type": "ready", "sample_rate": 16000, "backend": "test-local"})
        async for msg in stream:
            self.received.append(msg.data)
            await stream.send_json({"type": "final", "text": "test only"})
        return stream

    def report(self, stage="listening"):
        self.stdout.feed_data(stage.encode() + b"\n")

    def close(self):
        self.stop.set()

    async def wait(self):
        await self.stop.wait()
        if not self.closed:
            await self.http.close()
            self.closed = True
        return 0


@pytest.fixture
def workers(monkeypatch, tmp_path):
    children = []
    monkeypatch.setenv("OPENSKYDIVE_HOME", str(tmp_path))
    monkeypatch.setattr(asr, "LOCAL_PORT", unused_port())

    async def spawn(download):
        child = SpeechChild()
        await child.http.start_server()
        children.append(child)
        return child

    monkeypatch.setattr(asr, "_spawn", spawn)
    return children


def route():
    return {"voice_input": "stream", "stt_base_url": asr.local_address()}


@pytest.mark.parametrize("profile", ["direct", "step", "continuous"])
def test_save_reload_and_proxy_on_first_input(workers, tmp_path, profile):
    async def run():
        config = Settings(voice_input="off", api_key="policy-key", gateway_token="vision-token")
        if profile != "direct":
            config.update({"gateway_url": "http://127.0.0.1:17880", "gateway_profile": profile})
        async with client(config, persist=True) as http:
            assert (await (await http.get(LOCAL)).json())["state"] == "disabled" and not workers
            response = await http.put("/api/settings", json=route())
            assert response.status == 200
            assert (await response.json())["local_asr"]["enabled"]
            await wait_for(lambda: workers and workers[0].options)
            child = workers[0]
            assert not child.options["download"] and (await http.get("/api/health")).status == 200
            probes = [asyncio.create_task(http.post(TEST, json=route())) for _ in range(3)]
            async with http.ws_connect("/ws/audio?revision=1") as audio:
                child.report()
                assert (await audio.receive_json(timeout=3))["type"] == "ready"
                for response in await asyncio.gather(*probes):
                    assert await response.json() == {"ok": True, "backend": "test-local"}
                assert len(workers) == 1 and not child.received
                await audio.send_bytes(b"\x01\x00" * 100)
                assert (await audio.receive_json(timeout=3))["type"] == "final"
                assert child.received == [b"\x01\x00" * 100]
            public = await (await http.get("/api/settings")).text()
            assert child.options["token"] not in public and "vision-token" not in public and "policy-key" not in public
            assert child.options["token"] not in (tmp_path / "config.json").read_text(encoding="utf-8")
            assert (await http.put("/api/settings", json=route())).status == 200
            assert len(workers) == 1 and not child.closed
        assert child.closed
        async with client(load_settings()) as http:
            await wait_for(lambda: len(workers) == 2 and workers[-1].options)
            assert workers[-1].options["token"] != child.options["token"]
            workers[-1].report()
            assert (await (await http.post(TEST, json=route())).json())["ok"]
            assert (await http.put("/api/settings", json={"voice_input": "off"})).status == 200
            assert workers[-1].closed and (await (await http.get(LOCAL)).json())["state"] == "disabled"
    asyncio.run(run())


def test_explicit_draft_probe_releases_or_hands_off_to_saved_selection(workers):
    async def run():
        async with client(Settings(voice_input="off")) as http:
            first = asyncio.create_task(http.post(TEST, json=route()))
            await wait_for(lambda: workers and workers[0].options)
            workers[0].report()
            assert (await (await first).json())["ok"]
            assert workers[0].closed
            saved = await (await http.get("/api/settings")).json()
            assert saved["voice_input"] == "off" and not saved["local_asr"]["enabled"]
            second = asyncio.create_task(http.post(TEST, json=route()))
            await wait_for(lambda: len(workers) == 2 and workers[-1].options)
            assert (await http.put("/api/settings", json=route())).status == 200
            workers[-1].report()
            assert (await (await second).json())["ok"]
            assert len(workers) == 2 and not workers[-1].closed
        assert workers[-1].closed
    asyncio.run(run())


def test_missing_models_require_explicit_current_request_and_failure_is_recoverable(workers):
    async def run():
        async with client(Settings(**route())) as http:
            await wait_for(lambda: workers and workers[0].options)
            workers[0].report("models")
            await wait_for(lambda: workers[0].closed)
            status = await (await http.get(LOCAL)).json()
            assert status["state"] == "failed" and status["reason"] == "models"
            body = {"action": "download", "connection_revision": 0}
            assert (await http.post(LOCAL, json={**body, "connection_revision": 1})).status == 409
            assert (await http.post(LOCAL, json={**body, "url": "other"})).status == 400
            assert not workers[0].options["download"] and len(workers) == 1
            assert (await http.post(LOCAL, json=body)).status == 200
            await wait_for(lambda: len(workers) == 2 and workers[1].options)
            assert workers[1].options["download"]
            workers[1].report("downloading")
            assert (await http.post(LOCAL, json=body)).status == 409
            workers[1].report()
            assert (await (await http.post(TEST, json=route())).json())["ok"]
            workers[1].close()
            await wait_for(lambda: workers[1].closed)
            assert (await (await http.get(LOCAL)).json())["reason"] == "process"
            async with http.ws_connect("/ws/audio") as audio:
                await wait_for(lambda: len(workers) == 3 and workers[-1].options)
                assert not workers[-1].options["download"]
                workers[-1].report()
                assert (await audio.receive_json(timeout=3))["type"] == "ready"
        assert all(worker.closed for worker in workers)
    asyncio.run(run())


@pytest.mark.parametrize("case", ["compatible", "keyed", "wrong_rate", "redirect", "other"])
def test_existing_listener_is_never_replaced_redirected_or_stopped(monkeypatch, case):
    async def run():
        seen = []
        forwarded = []
        key = "external-key" if case == "keyed" else ""
        spawn = AsyncMock(side_effect=AssertionError("never replace an existing listener"))
        monkeypatch.setattr(asr, "_spawn", spawn)

        async def speech(request):
            seen.append(request.headers.get("Authorization"))
            if case == "redirect":
                raise web.HTTPFound("/forbidden")
            if case == "other":
                return web.Response(text="not a speech server")
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_json({"type": "ready", "sample_rate": 8000 if case == "wrong_rate" else 16000})
            async for msg in ws:
                forwarded.append(msg.data)
            return ws

        async def forbidden(request):
            forwarded.append("redirected")
            return web.Response(status=400)

        app = web.Application()
        app.router.add_get(STREAM, speech)
        app.router.add_get("/forbidden", forbidden)
        async with TestServer(app) as external:
            monkeypatch.setattr(asr, "LOCAL_PORT", external.port)
            async with client(Settings(**route(), stt_api_key=key)) as http:
                result = await (await http.post(TEST, json=route())).json()
                assert result["ok"] == (case in {"compatible", "keyed"})
                status = await (await http.get(LOCAL)).json()
                if case == "compatible":
                    assert status["state"] == "external"
                elif case == "keyed":
                    assert not status["enabled"]
                else:
                    assert status["reason"] == "port"
                assert (await http.put("/api/settings", json={"voice_input": "off"})).status == 200
            assert not asr._port_free() and not forwarded
            assert seen and set(seen) == ({"Bearer external-key"} if key else {None})
            spawn.assert_not_awaited()
    asyncio.run(run())


def test_inactive_or_changed_route_and_explicit_key_reset(workers):
    async def run():
        cfg = Settings(**route(), stt_api_key="manual", gateway_url="http://127.0.0.1:17880",
                       gateway_profile="native-realtime")
        async with client(cfg) as http:
            for value in ({"gateway_profile": "step"}, {"voice_input": "off", "clear_stt_api_key": True},
                          {"voice_input": "gateway"}, {"voice_input": "whisper"}, {"voice_input": "auto"},
                          {"voice_input": "stream", "stt_base_url": asr.local_address() + "/custom"},
                          {**route(), "stt_api_key": "manual"}):
                r = await http.put("/api/settings", json=value)
                assert r.status == 200
                assert not (await r.json())["local_asr"]["enabled"]
            assert not workers
            assert (await http.put("/api/settings", json={**route(), "clear_stt_api_key": True})).status == 200
            await wait_for(lambda: workers and workers[-1].options)
            assert not cfg.stt_api_key
            assert (await http.put("/api/settings", json={"voice_input": "off"})).status == 200
            assert workers[-1].closed and len(workers) == 1
            assert (await http.post(LOCAL, json={"action": "download", "connection_revision": 0})).status == 409
    asyncio.run(run())


def test_stop_while_spawning_cannot_orphan_the_child(workers, monkeypatch):
    async def run():
        spawn = asr._spawn
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed(download):
            started.set()
            await release.wait()
            return await spawn(download)

        monkeypatch.setattr(asr, "_spawn", delayed)
        service = asr.LocalASR()
        await service.configure(True)
        await asyncio.wait_for(started.wait(), 2)
        waiting = asyncio.create_task(service.connect())
        stop = asyncio.create_task(service.configure(False))
        await wait_for(lambda: service.state == "stopping")
        release.set()
        await asyncio.wait_for(stop, 2)
        with pytest.raises(asr.LocalASRError):
            await waiting
        assert workers[0].closed and not workers[0].options and service.state == "disabled"
    asyncio.run(run())


def test_cache_resolution_and_offline_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("OPENSKYDIVE_HOME", str(tmp_path / "profile"))
    monkeypatch.delenv("OPENSKYDIVE_SHERPA_DIR", raising=False)
    shared = tmp_path / ".openskydive" / "models" / "sherpa-onnx"
    profile = streaming_asr.default_sherpa_models_dir()

    def populate(root):
        root.mkdir(parents=True)
        for name in ("tokens.txt", "model.int8.onnx", "silero_vad.onnx"):
            (root / name).write_bytes(b"fixture")

    assert streaming_asr.cached_sensevoice_dir() is None
    populate(shared)
    assert streaming_asr.cached_sensevoice_dir() == shared
    populate(profile)
    assert streaming_asr.cached_sensevoice_dir() == profile
    override = tmp_path / "explicit"
    monkeypatch.setenv("OPENSKYDIVE_SHERPA_DIR", str(override))
    assert streaming_asr.cached_sensevoice_dir() is None
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(FileNotFoundError):
        streaming_asr.ensure_sensevoice_models(override)
    assert not override.exists()
    populate(override)
    assert streaming_asr.cached_sensevoice_dir() == override
    (override / "tokens.txt").write_bytes(b"")
    assert streaming_asr.cached_sensevoice_dir() is None


def test_real_worker_with_empty_explicit_cache_makes_no_download_or_listener(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENSKYDIVE_GATEWAY_STT_KEY", "HF_TOKEN"):
        monkeypatch.setenv(name, "hidden-key")
    env = worker_environment()
    assert "hidden-key" not in str(env) and env["HF_HUB_OFFLINE"] == "1"
    env["OPENSKYDIVE_SHERPA_DIR"] = str(tmp_path)
    data = {"port": unused_port(), "token": "x" * 32, "download": False}
    with subprocess.Popen([sys.executable, "-B", "-u", "-m", "openskydive.asr_worker"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(data).encode("ascii") + b"\n")
        proc.stdin.flush()
        try:
            assert proc.wait(timeout=25) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
        assert proc.stdout.read().strip() in {b"dependencies", b"models"}
    assert not list(tmp_path.iterdir())


def test_interrupted_vad_download_does_not_poison_the_next_start(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    models = tmp_path / streaming_asr.DEFAULT_SENSEVOICE_SUBDIR
    models.mkdir()
    for name in ("tokens.txt", "model.int8.onnx"):
        (models / name).write_bytes(b"cached")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=None))

    def interrupted(url, path):
        Path(path).write_bytes(b"partial")
        raise OSError("offline")

    monkeypatch.setattr(streaming_asr.urllib.request, "urlretrieve", interrupted)
    with pytest.raises(OSError):
        streaming_asr.ensure_sensevoice_models(tmp_path)
    assert not (tmp_path / "silero_vad.onnx").exists() and not list(tmp_path.glob("*.part"))
    monkeypatch.setattr(streaming_asr.urllib.request, "urlretrieve", lambda url, path: Path(path).write_bytes(b"full"))
    assert streaming_asr.ensure_sensevoice_models(tmp_path)[2].read_bytes() == b"full"
