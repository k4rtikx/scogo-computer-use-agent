import asyncio
import json

from aiohttp import web

from openskydive.providers.realtime import (
    GeminiLiveSession,
    OpenAIRealtimeSession,
    pcm16_resample,
)


def test_pcm16_resample():
    pcm = b"".join(int(i * 100).to_bytes(2, "little", signed=True) for i in range(16))
    out = pcm16_resample(pcm, 16000, 24000)
    assert len(out) == int(round(16 * 24000 / 16000)) * 2
    same = pcm16_resample(pcm, 16000, 16000)
    assert same is pcm


def test_gemini_message_parsing():
    events = GeminiLiveSession.parse_server_message({"setupComplete": {}})
    assert events == [{"type": "setup_complete"}]
    events = GeminiLiveSession.parse_server_message(
        {
            "serverContent": {
                "modelTurn": {"parts": [{"text": '{"action":'}, {"text": '{"type":"done"}'}]},
                "turnComplete": True,
            }
        }
    )
    assert [e["type"] for e in events] == ["text_delta", "text_delta", "turn_complete"]
    assert events[0]["text"] == '{"action":'
    interrupted = GeminiLiveSession.parse_server_message({"serverContent": {"interrupted": True}})
    assert interrupted == [{"type": "interrupted"}]


def test_openai_message_parsing_and_setup():
    s = OpenAIRealtimeSession(model="gpt-realtime", api_key="k", instructions="sys")
    setup = s.session_update_message()
    assert setup["type"] == "session.update"
    assert setup["session"]["output_modalities"] == ["text"]
    assert s._url().endswith("?model=gpt-realtime")
    events = OpenAIRealtimeSession.parse_server_message({"type": "response.output_text.delta", "delta": "hi"})
    assert events == [{"type": "text_delta", "text": "hi"}]
    done = OpenAIRealtimeSession.parse_server_message({"type": "response.done", "response": {"usage": {"total_tokens": 3}}})
    assert done[0]["type"] == "turn_complete" and done[1]["type"] == "usage"


def test_gemini_live_loop_against_local_ws():
    received = []

    async def handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                data = json.loads(msg.data)
                received.append(data)
                if "setup" in data:
                    await ws.send_json({"setupComplete": {}})
                elif "realtimeInput" in data:
                    ri = data["realtimeInput"]
                    kind = "audio" if "audio" in ri else ("video" if "video" in ri else "chunks")
                    await ws.send_json({"serverContent": {"modelTurn": {"parts": [{"text": f"saw-{kind}"}]}}})
                elif "clientContent" in data:
                    text = data["clientContent"]["turns"][0]["parts"][0]["text"]
                    await ws.send_json({"serverContent": {"modelTurn": {"parts": [{"text": "echo:" + text}]}, "turnComplete": True}})
        return ws

    async def main():
        app = web.Application()
        app.router.add_get("/ws", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        session = GeminiLiveSession(model="gemini-live-test", api_key="k", instructions="sys", url=f"ws://127.0.0.1:{port}/ws")
        try:
            await session.connect()
            got = []

            async def collect_until(n):
                async for ev in session.events():
                    got.append(ev)
                    if len(got) >= n:
                        break

            await session.send_audio(b"\x00\x00" * 10)
            await session.send_frame(b"\xff\xd8\xff")
            await session.send_text("hello")
            await asyncio.wait_for(collect_until(5), timeout=3)
            types = [e["type"] for e in got]
            assert types[0] == "setup_complete"
            assert any(e.get("text") == "saw-audio" for e in got)
            assert any(e.get("text") == "saw-video" for e in got)
            assert any(e.get("text") == "echo:hello" for e in got)
            assert any(e["type"] == "turn_complete" for e in got)
            assert received[0]["setup"]["model"] == "models/gemini-live-test"
            assert received[0]["setup"]["systemInstruction"]["parts"][0]["text"] == "sys"
        finally:
            await session.close()
            await runner.cleanup()

    asyncio.run(main())
