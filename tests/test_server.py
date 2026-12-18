import asyncio
import json

from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer

from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.server import create_app
from openskydive.store import Store


def test_http_and_websocket_flow(tmp_path):
    async def main():
        settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, fps=10)
        runtime = VirtualRuntime()
        store = Store(tmp_path / "server.db")
        app = create_app(settings, runtime=runtime, store=store, persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            r = await client.get("/api/health")
            assert r.status == 200 and (await r.json())["ok"] is True
            r = await client.get("/api/status")
            data = await r.json()
            assert data["runtime"]["mode"] == "virtual"
            assert data["settings"]["provider"] == "mock"
            assert data["streaming"]["last"] is None and data["streaming"]["keyframes_buffered"] == 0

            r = await client.get("/")
            assert r.status == 200 and "OpenSkydive" in await r.text()
            r = await client.get("/static/app.js")
            assert r.status == 200

            r = await client.put("/api/settings", json={"policy": "strict", "fps": 6, "api_key": "********"})
            data = await r.json()
            assert data["policy"] == "strict" and data["fps"] == 6
            await client.put("/api/settings", json={"policy": "balanced"})

            r = await client.post("/api/memories", json={"text": "prefers dark mode"})
            assert r.status == 200
            r = await client.get("/api/memories")
            mems = (await r.json())["memories"]
            assert mems[0]["text"] == "prefers dark mode"
            r = await client.delete(f"/api/memories/{mems[0]['id']}")
            assert (await r.json())["ok"] is True

            r = await client.get("/api/frame.jpg")
            assert r.status == 200 and r.content_type == "image/jpeg"
            assert len(await r.read()) > 1000

            ws = await client.ws_connect("/ws")
            snapshot = await ws.receive_json(timeout=3)
            assert snapshot["type"] == "snapshot"
            assert snapshot["data"]["settings"]["provider"] == "mock"

            frame_left = False
            for _ in range(30):
                msg = await ws.receive(timeout=3)
                if msg.type == WSMsgType.TEXT:
                    payload = json.loads(msg.data)
                    if payload["type"] == "frame":
                        streaming = payload["data"]["streaming"]
                        if streaming is None:
                            continue  # initial replayed frame before the frame loop ran
                        frame_left = True
                        assert streaming["seq"] >= 1 and streaming["keyframe"] is True
                        break
            assert frame_left, "expected at least one streamed frame"

            await ws.send_json({"type": "task", "text": "Write a note: server ws test"})
            done = False
            for _ in range(120):
                msg = await ws.receive(timeout=5)
                if msg.type != WSMsgType.TEXT:
                    continue
                payload = json.loads(msg.data)
                if payload["type"] == "event":
                    ev = payload["event"]
                    if ev["type"] == "done":
                        done = True
                        break
                    if ev["type"] == "error":
                        raise AssertionError(ev["data"])
            assert done
            assert runtime.desktop.notes_text == "server ws test"

            # Confirmation flow over WebSocket.
            await ws.send_json({"type": "task", "text": "Send a message: ws confirm"})
            approved = False
            finished = False
            for _ in range(200):
                msg = await ws.receive(timeout=5)
                if msg.type != WSMsgType.TEXT:
                    continue
                payload = json.loads(msg.data)
                if payload["type"] == "event":
                    ev = payload["event"]
                    if ev["type"] == "confirm_request":
                        await ws.send_json({"type": "confirm", "approved": True, "request_id": ev["data"]["request_id"]})
                        approved = True
                    elif ev["type"] == "done":
                        finished = True
                        break
            assert approved and finished
            assert runtime.desktop.messages == ["ws confirm"]
            await ws.close()

            r = await client.get("/api/sessions")
            sessions = (await r.json())["sessions"]
            assert any(s["task"] == "Write a note: server ws test" and s["status"] == "done" for s in sessions)
            sid = sessions[0]["id"]
            r = await client.get(f"/api/sessions/{sid}")
            detail = await r.json()
            assert detail["session"]["id"] == sid and len(detail["events"]) > 0

            r = await client.post("/api/session/stop")
            assert (await r.json())["ok"] is True

    asyncio.run(main())
