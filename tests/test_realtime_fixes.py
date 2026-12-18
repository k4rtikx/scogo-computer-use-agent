import asyncio
from unittest.mock import AsyncMock, call

import pytest
from aiohttp import web
from PIL import Image

from openskydive.gateway import RealtimeProviderAdapter, SessionConfig, TurnRequest
from openskydive.protocol import encode_frame_message, validate_frame_message
from openskydive.providers.realtime import GeminiLiveSession, OpenAIRealtimeSession


def _observation(seq):
    img = Image.new("RGB", (64, 64), "black" if seq == 1 else "white")
    msg, _ = encode_frame_message(img, session_id="s", frame_seq=seq, screen_size=img.size)
    return validate_frame_message(msg, expected_session_id="s")


async def _realtime_adapter(transport):
    async def events():
        yield {"type": "turn_complete"}

    transport.events = events
    adapter = RealtimeProviderAdapter(route="test", session_factory=lambda cfg: transport)
    return await adapter.open(SessionConfig(session_id="s", mode="realtime", task="read"))


async def _infer(session, frame, turn="t"):
    req = TurnRequest(session_id="s", turn_id=turn, obs_seq=frame.frame_seq, step=1, frame=frame)
    assert [e.kind async for e in session.infer(req)] == ["turn_completed"]


def test_realtime_consumes_only_the_matching_push_once():
    async def run():
        rt = AsyncMock()
        session = await _realtime_adapter(rt)
        first, second = _observation(1), _observation(2)
        await session.push_frame(first)
        await _infer(session, first)
        rt.send_frame.assert_awaited_once_with(first.data)
        # An intervening frame means the requested observation must be sent again.
        await session.push_frame(second)
        await _infer(session, first, "t2")
        assert rt.send_frame.await_args_list == [call(first.data), call(second.data), call(first.data)]
        assert rt.send_text.await_count == 2
        await session.close()

    asyncio.run(run())


def test_realtime_failed_push_and_new_session_still_send_observation():
    async def run():
        frame = _observation(1)
        rt = AsyncMock()
        session = await _realtime_adapter(rt)
        rt.send_frame.side_effect = [OSError("offline"), None]
        with pytest.raises(OSError):
            await session.push_frame(frame)
        await _infer(session, frame)
        assert rt.send_frame.await_count == 2
        await session.close()

        fallback = AsyncMock()
        session = await _realtime_adapter(fallback)
        await _infer(session, frame)
        fallback.send_frame.assert_awaited_once_with(frame.data)
        await session.close()

    asyncio.run(run())


def test_realtime_does_not_reuse_cancelled_or_different_observations():
    async def run():
        rt = AsyncMock()
        session = await _realtime_adapter(rt)
        first, changed = _observation(1), _observation(2)
        changed.frame_seq = first.frame_seq
        await session.push_frame(first)
        await _infer(session, changed)
        await session.push_frame(first)
        rt.send_frame.side_effect = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await session.push_frame(first)
        rt.send_frame.side_effect = None
        await _infer(session, first, "next")
        assert rt.send_frame.await_args_list == [
            call(first.data), call(changed.data), call(first.data), call(first.data), call(first.data),
        ]
        await session.close()

    asyncio.run(run())


def test_realtime_waits_for_an_inflight_push_before_sending_prompt():
    async def run():
        rt = AsyncMock()
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed_send(data):
            started.set()
            await release.wait()

        rt.send_frame.side_effect = delayed_send
        session = await _realtime_adapter(rt)
        frame = _observation(1)
        push = asyncio.create_task(session.push_frame(frame))
        await asyncio.wait_for(started.wait(), 2)
        infer = asyncio.create_task(_infer(session, frame))
        await asyncio.sleep(0)
        rt.send_text.assert_not_awaited()
        release.set()
        await asyncio.wait_for(asyncio.gather(push, infer), 2)
        rt.send_frame.assert_awaited_once_with(frame.data)
        rt.send_text.assert_awaited_once_with("read")
        await session.close()

    asyncio.run(run())


def test_close_with_full_event_queue_unblocks_events():
    async def main():
        session = OpenAIRealtimeSession(model="m", api_key="k")
        while True:
            try:
                session._events.put_nowait({"type": "text_delta", "text": "x"})
            except asyncio.QueueFull:
                break
        await session.close()
        received = []

        async def drain():
            async for event in session.events():
                received.append(event)

        await asyncio.wait_for(drain(), timeout=1)
        assert len(received) == session._events.maxsize - 1

    asyncio.run(main())


def test_realtime_parsers_handle_malformed_shapes():
    assert GeminiLiveSession.parse_server_message({"error": "boom"}) == [{"type": "error", "message": "boom"}]
    assert GeminiLiveSession.parse_server_message(["not", "a", "dict"]) == []
    gemini_events = GeminiLiveSession.parse_server_message(
        {
            "serverContent": {
                "modelTurn": {"parts": [None, {"text": "ok"}]},
                "inputTranscription": None,
                "outputTranscription": "bad-shape",
                "turnComplete": True,
            }
        }
    )
    assert [e["type"] for e in gemini_events] == ["text_delta", "turn_complete"]
    assert gemini_events[0]["text"] == "ok"
    assert GeminiLiveSession.parse_server_message({"toolCall": {"functionCalls": "bad"}}) == []

    assert OpenAIRealtimeSession.parse_server_message({"type": "error", "error": "boom"}) == [
        {"type": "error", "message": "boom"}
    ]
    assert OpenAIRealtimeSession.parse_server_message("bad") == []
    done = OpenAIRealtimeSession.parse_server_message({"type": "response.done", "response": "bad"})
    assert done == [{"type": "turn_complete", "response": "bad"}]
    assert OpenAIRealtimeSession.parse_server_message(
        {"type": "response.output_text.delta", "delta": "hi"}
    ) == [{"type": "text_delta", "text": "hi"}]


def test_gemini_live_url_quotes_key():
    session = GeminiLiveSession(model="m", api_key="a b&c")
    url = session._url()
    assert "key=a%20b%26c" in url
    assert "a b&c" not in url


def test_connect_failure_cleans_up_client_session():
    async def handler(request: web.Request) -> web.Response:
        return web.Response(text="not a websocket", status=400)

    async def main():
        app = web.Application()
        app.router.add_get("/ws", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}/ws"
        try:
            for cls in (GeminiLiveSession, OpenAIRealtimeSession):
                session = cls(model="m", api_key="k", url=url)
                with pytest.raises(Exception):
                    await session.connect()
                assert session._session is None
                assert session._ws is None
                assert session.connected is False
        finally:
            await runner.cleanup()

    asyncio.run(main())
