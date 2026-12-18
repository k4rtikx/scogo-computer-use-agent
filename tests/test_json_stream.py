import asyncio
import json
from unittest.mock import AsyncMock, patch

from PIL import Image

from openskydive.actions import parse_plans
from openskydive.agent import AgentEngine, scan_json_objects
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import RealtimeProviderAdapter, SessionConfig, TurnRequest
from openskydive.json_stream import JsonObjectStream
from openskydive.protocol import encode_frame_message, validate_frame_message
from openskydive.providers.base import Provider, summarize_json_objects
from openskydive.store import Store


def test_every_split_preserves_object_boundaries_and_offsets():
    first = json.dumps(
        {"actions": [{"type": "type", "text": '中文 {x} \\"} \\'}, {"type": "noop"}]},
        ensure_ascii=False,
    )
    second = '{"action":{"type":"done",},}'
    tail = '{"unfinished":'
    prefix = 'noise " \n```json\n'
    raw = prefix + first + second + "\n```\n" + tail
    assert summarize_json_objects(raw) == [first, second]
    assert scan_json_objects(raw, len(prefix) + len(first)) == ([second], len(raw) - len(tail))
    for cut in range(len(raw) + 1):
        stream = JsonObjectStream()
        emitted = stream.feed(raw[:cut])
        assert emitted == [obj for obj in (first, second) if obj in raw[:cut]]
        assert stream.feed("") == []
        assert emitted + stream.feed(raw[cut:]) == [first, second]
        assert stream.pending_length == len(tail)


def test_complete_single_action_decodes_once_and_preserves_markdown_argument():
    text = "```json{}```"
    raw = json.dumps({"action": {"type": "type", "text": text}})
    with patch("openskydive.actions.json.loads", wraps=json.loads) as loads:
        assert parse_plans(raw)[0].action.text == text
        loads.assert_called_once_with(raw)


def test_engine_handles_character_stream_and_skips_invalid_objects():
    class FragmentedProvider(Provider):
        async def stream_raw(self, ctx):
            response = "{bad}" + json.dumps({"action": {"type": "noop", "text": '"} 📝'}}, ensure_ascii=False)
            for char in response:
                yield char
            yield '{"type":"done",}'

    engine = AgentEngine(
        Settings(provider="mock", step_delay_ms=0),
        VirtualRuntime(),
        Store(":memory:"),
        provider=FragmentedProvider(),
    )
    result = asyncio.run(engine.run_task("test"))
    assert result["status"] == "done"
    actions = [e["data"]["action"] for e in result["events"] if e["type"] == "action"]
    assert actions == [{"type": "noop", "text": '"} 📝'}, {"type": "done"}]


def test_realtime_gateway_emits_each_split_action_once():
    async def scenario():
        text = '写入 {"key": "value"} \\'

        async def events():
            reply = json.dumps({"action": {"type": "type", "text": text}}, ensure_ascii=False)
            for char in "{bad}" + reply + '{"type":"done","text":"OK"}':
                yield {"type": "text_delta", "text": char}
            yield {"type": "turn_complete"}

        transport = AsyncMock()
        transport.events = events
        adapter = RealtimeProviderAdapter(route="test", session_factory=lambda cfg: transport)
        session = await adapter.open(SessionConfig(session_id="s", mode="realtime", task="write"))
        msg, _ = encode_frame_message(
            Image.new("RGB", (64, 64)), session_id="s", frame_seq=1, screen_size=(64, 64)
        )
        frame = validate_frame_message(msg, expected_session_id="s")
        request = TurnRequest(session_id="s", turn_id="t", obs_seq=1, step=1, frame=frame)
        try:
            emitted = [event async for event in session.infer(request)]
        finally:
            await session.close()
        assert [e.kind for e in emitted] == ["action", "action", "turn_completed"]
        assert emitted[0].data["action"] == {"type": "type", "text": text}
        assert emitted[-1].data == {"finish_reason": "done", "action_count": 2}

    asyncio.run(scenario())
