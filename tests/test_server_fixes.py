import asyncio
import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.server import Hub, WsClient, create_app
from openskydive.store import Store


def make_app(tmp_path, **kwargs):
    settings = kwargs.pop("settings", Settings(provider="mock", step_delay_ms=0, cursor_speed=0, fps=10))
    runtime = kwargs.pop("runtime", VirtualRuntime())
    store = kwargs.pop("store", Store(tmp_path / "server.db"))
    app = create_app(settings, runtime=runtime, store=store, persist_settings=False, **kwargs)
    return app, settings, runtime


def test_hud_can_skip_cached_preview_and_subscribe_later(tmp_path):
    async def main():
        app, _, _ = make_app(tmp_path)
        async with TestClient(TestServer(app)) as client:
            # Prime the first preview before any websocket subscribes.
            preview = await client.get("/api/frame.jpg")
            assert preview.status == 200 and await preview.read()
            async with client.ws_connect("/ws?frames=0") as hud:
                assert (await hud.receive_json(timeout=5))["type"] == "snapshot"
                await hud.send_json({"type": "ping"})
                assert (await hud.receive_json(timeout=5))["type"] == "pong"
                await hud.send_json({"type": "frames", "enabled": True})
                frame = await hud.receive_json(timeout=5)
                assert frame["type"] == "frame" and frame["data"]["jpeg"]
            # Existing preview clients still get a frame on connect.
            async with client.ws_connect("/ws") as viewer:
                assert (await viewer.receive_json(timeout=5))["type"] == "snapshot"
                assert (await viewer.receive_json(timeout=5))["type"] == "frame"

    asyncio.run(main())


def test_settings_preview_suppresses_cached_and_in_flight_frames(tmp_path):
    async def main():
        from PIL import Image

        private = r"Z:\profile\.openskydive\config.json - Sublime Text"
        title = "Safe"
        captures = 0
        rt = VirtualRuntime()
        rt.mode = "real"
        rt.foreground_window_title = lambda: title

        async def capture():
            nonlocal captures, title
            captures += 1
            if captures == 2:
                title = private
            return Image.new("RGB", rt.size)

        rt.capture = capture
        app, _, _ = make_app(tmp_path, runtime=rt)
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/api/frame.jpg")).status == 200
            title = private
            assert (await client.get("/api/frame.jpg")).status == 403
            assert captures == 1
            title = "Safe"
            assert (await client.get("/api/frame.jpg")).status == 403
            async with client.ws_connect("/ws") as viewer:
                assert (await viewer.receive_json(timeout=3))["type"] == "snapshot"
                await asyncio.sleep(0.15)
                await viewer.send_json({"type": "ping"})
                assert (await viewer.receive_json(timeout=3))["type"] == "pong"
                assert captures == 2
                title = "Safe"
                assert (await viewer.receive_json(timeout=3))["type"] == "frame"
    asyncio.run(main())


def test_rest_rejects_bad_json_shapes_and_invalid_ints(tmp_path):
    app, settings, runtime = make_app(tmp_path)

    async def main():
        async with TestClient(TestServer(app)) as client:
            routes = [
                ("POST", "/api/session/start"),
                ("POST", "/api/session/message"),
                ("POST", "/api/session/confirm"),
                ("POST", "/api/annotate"),
                ("POST", "/api/memories"),
                ("PUT", "/api/settings"),
            ]
            for method, path in routes:
                r = await client.request(method, path, data="{not-json", headers={"Content-Type": "application/json"})
                assert r.status == 400, (method, path)
                r = await client.request(method, path, json=["not", "an", "object"])
                assert r.status == 400, (method, path)

            r = await client.get("/api/sessions?limit=abc")
            assert r.status == 400
            r = await client.get("/api/sessions/does-not-exist")
            assert r.status == 404
            r = await client.delete("/api/memories/not-an-int")
            assert r.status == 400

    asyncio.run(main())


def test_confirm_string_false_does_not_approve(tmp_path):
    async def main():
        app, settings, runtime = make_app(tmp_path)
        async with TestClient(TestServer(app)) as client:
            r = await client.post("/api/session/start", json={"text": "Send a message: should not send"})
            assert r.status == 200

            async def wait_status(predicate, timeout=4.0):
                loop = asyncio.get_running_loop()
                deadline = loop.time() + timeout
                while loop.time() < deadline:
                    r = await client.get("/api/status")
                    status = (await r.json())["status"]
                    if predicate(status):
                        return status
                    await asyncio.sleep(0.02)
                raise AssertionError("timed out waiting for session status")

            status = await wait_status(lambda s: s.get("confirmation") is not None)
            rid = status["confirmation"]["request_id"]
            r = await client.post("/api/session/confirm", json={"approved": "false", "request_id": rid})
            assert (await r.json())["ok"] is True
            await wait_status(lambda s: not s.get("active") and s.get("state") == "idle")
            assert runtime.desktop.messages == []
            assert runtime.desktop.draft == "should not send"

    asyncio.run(main())


def test_settings_persistence_isolation_and_api_key_mask(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENSKYDIVE_HOME", str(tmp_path / "home"))
    config_file = tmp_path / "home" / "config.json"

    async def first_app():
        settings = Settings(provider="mock", api_key="secret-key", step_delay_ms=0, cursor_speed=0)
        runtime = VirtualRuntime()
        store = Store(tmp_path / "s1.db")
        app = create_app(settings, runtime=runtime, store=store, persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            r = await client.put("/api/settings", json={"policy": "strict", "api_key": "••••"})
            data = await r.json()
            assert data["policy"] == "strict"
            assert data["api_key"] == ""
            assert data["has_api_key"] is True
            assert settings.api_key == "secret-key"

            bad = await client.put("/api/settings", json={"windows_uia_actions": ["false"]})
            assert bad.status == 400 and not settings.windows_uia_actions
            saved = await client.put("/api/settings", json={"openai_json_format": "normalized"})
            assert (await saved.json())["openai_json_format"] == "normalized"

            r = await client.put("/api/settings", json={"clear_api_key": "false"})
            data = await r.json()
            assert data["has_api_key"] is True
            assert not config_file.exists()

            r = await client.put("/api/settings", json={"clear_api_key": True})
            data = await r.json()
            assert data["has_api_key"] is False

    async def second_app():
        settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0)
        runtime = VirtualRuntime()
        store = Store(tmp_path / "s2.db")
        app = create_app(settings, runtime=runtime, store=store, persist_settings=True)
        async with TestClient(TestServer(app)) as client:
            r = await client.put("/api/settings", json={"fps": 7})
            assert r.status == 200
        saved = json.loads(config_file.read_text(encoding="utf-8"))
        assert saved["fps"] == 7

    asyncio.run(first_app())
    assert not config_file.exists()
    asyncio.run(second_app())
    assert config_file.exists()


def test_cross_origin_requests_and_websockets_rejected(tmp_path):
    app, settings, runtime = make_app(tmp_path)

    async def main():
        async with TestClient(TestServer(app)) as client:
            r = await client.post(
                "/api/memories",
                json={"text": "blocked"},
                headers={"Origin": "http://evil.example"},
            )
            assert r.status == 403
            r = await client.get("/api/health", headers={"Sec-Fetch-Site": "cross-site"})
            assert r.status == 403
            r = await client.get("/api/health", headers={"Origin": "null"})
            assert r.status == 403

            origin = f"http://{client.host}:{client.port}"
            r = await client.post(
                "/api/memories",
                json={"text": "allowed"},
                headers={"Origin": origin},
            )
            assert r.status == 200
            r = await client.get("/api/memories")
            assert [m["text"] for m in (await r.json())["memories"]] == ["allowed"]

            with pytest.raises(Exception):
                await client.ws_connect("/ws", headers={"Origin": "http://evil.example"})

    asyncio.run(main())


def test_ws_client_enqueue_shutdown_when_full_and_drops_frames(tmp_path):
    class FakeWs:
        closed = False

    client = WsClient(FakeWs())
    for i in range(client.queue.maxsize):
        client.enqueue({"type": "event", "n": i})
    assert client.queue.qsize() == client.queue.maxsize
    client.enqueue({"type": "frame", "data": {}})
    assert client.queue.qsize() == client.queue.maxsize
    client.enqueue(None)
    items = []
    while not client.queue.empty():
        items.append(client.queue.get_nowait())
    assert items[-1] is None
    assert not any(isinstance(item, dict) and item.get("type") == "frame" for item in items)
    assert items[0] == {"type": "event", "n": 1}


def test_slow_writer_keeps_only_latest_pending_frame_after_earlier_controls():
    async def main():
        started = asyncio.Event()
        release = asyncio.Event()
        sent = []

        class SlowWs:
            closed = False

            async def send_json(self, message):
                sent.append(message)
                started.set()
                await release.wait()

        client = WsClient(SlowWs())
        first = {"type": "frame", "data": {"seq": 0}}
        client.enqueue(first)
        writer = asyncio.create_task(client.writer())
        await asyncio.wait_for(started.wait(), timeout=2)
        # seq 0 is already in flight. Controls must not be overtaken when
        # newer frames replace a frame that was ahead of them in the queue.
        for seq in range(1, 120):
            client.enqueue({"type": "frame", "data": {"seq": seq}})
            if seq in (1, 80):
                client.enqueue({"type": "event", "n": seq})
        assert client.queue.qsize() == 3
        client.enqueue(None)
        release.set()
        await asyncio.wait_for(writer, timeout=2)
        assert sent == [
            first, {"type": "event", "n": 1}, {"type": "event", "n": 80},
            {"type": "frame", "data": {"seq": 119}},
        ]

    asyncio.run(main())


def test_frame_opt_out_discards_pending_frame_only_for_that_client():
    class FakeWs:
        closed = False

    async def main():
        hub = Hub()
        live, paused = WsClient(FakeWs()), WsClient(FakeWs())
        hub.add(live)
        hub.add(paused)
        event = {"type": "event", "n": 1}
        latest = {"type": "frame", "data": {"seq": 2}}
        await hub.publish({"type": "frame", "data": {"seq": 1}})
        await hub.publish(event)
        paused.frames = False
        assert hub.frame_subscribers == 1
        await hub.publish(latest)
        assert paused.queue.get_nowait() == event
        assert paused.queue.empty()
        assert live.queue.get_nowait() == event
        assert live.queue.get_nowait() == latest
        paused.frames = True
        await hub.publish({"type": "frame", "data": {"seq": 3}})
        assert paused.queue.get_nowait()["data"]["seq"] == 3

    asyncio.run(main())


def test_full_queue_evicts_pending_frame_before_controls_and_preserves_shutdown():
    class FakeWs:
        closed = False

    client = WsClient(FakeWs())
    controls = [{"type": "event", "n": i} for i in range(client.queue.maxsize - 1)]
    client.enqueue(controls[0])
    client.enqueue({"type": "frame", "data": {"seq": 1}})
    for event in controls[1:]:
        client.enqueue(event)
    assert client.queue.full()
    client.enqueue(None)
    client.enqueue({"type": "event", "n": 100})
    client.enqueue({"type": "frame", "data": {"seq": 2}})
    assert [client.queue.get_nowait() for _ in range(client.queue.qsize())] == controls + [None]
