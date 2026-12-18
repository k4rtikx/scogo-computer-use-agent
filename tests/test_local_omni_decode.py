"""Test command boundaries with a deterministic tokenizer and no model or device."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from openskydive.actions import ActionError
from openskydive.gateway import SessionConfig, TurnRequest
from openskydive.gateway.local_omni import LocalOmniAdapter, _LocalOmniRuntime
from openskydive.protocol import INVALID_ACTION, MODEL_UNAVAILABLE, encode_frame_message, validate_frame_message


def decode(pieces, budget, seen):
    rt = _LocalOmniRuntime(compact=True)
    rt._stop_ids = {len(pieces)}

    def text(ids, **kwargs):
        return "".join(pieces[i] for i in ids)

    def token(i):
        return SimpleNamespace(item=lambda: i)

    logits = MagicMock()
    logits.__getitem__.return_value.argmax.return_value = token(0)
    rt._processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=text))
    graph = SimpleNamespace(step=lambda previous: token(previous.item() + 1))
    return rt._decode_incremental(
        logits=logits, kv=None, start_pos=0, max_new=budget, graph=graph, cancel_event=None,
        on_line=seen.append if seen is not None else None,
    )


@pytest.mark.parametrize("pieces", [
    ["type ", "first", " second"],
    ["click 21 ", "3", "4"],
    ["key ", "ctrl", "+s"],
])
def test_budget_does_not_turn_incomplete_text_or_coordinates_into_input(pieces):
    seen = []
    with pytest.raises(ActionError, match="truncated"):
        decode(pieces, 2, seen)
    assert seen == []
    with pytest.raises(ActionError, match="truncated"):
        decode(pieces, 2, None)


def test_previous_complete_line_is_not_replayed_or_joined_to_a_truncated_command():
    seen = []
    with pytest.raises(ActionError, match="truncated"):
        decode(["click 21 30\n", "type part", "ial"], 2, seen)
    assert seen == ["click 21 30"]


@pytest.mark.parametrize(("pieces", "limit"), [
    (["type ", "hello"], 2),  # EOS is the next token, exactly at the limit.
    (["type ", "hello"], 4),
    (["type hello\n", "key enter"], 1),
    (["type hello\n", "\n"], 2),
    (["\n", "type hello"], 3),
])
def test_final_complete_line_is_emitted_once(pieces, limit):
    seen = []
    assert decode(pieces, limit, seen)[0] == "type hello"
    assert seen == ["type hello"]


@pytest.mark.parametrize(("reply", "expected"), [
    ("click 25, 97 private-label", INVALID_ACTION),
    (ActionError("truncated private-label"), INVALID_ACTION),
    (RuntimeError("worker failure"), MODEL_UNAVAILABLE),
])
def test_bad_model_reply_is_distinct_from_an_offline_worker(reply, expected):
    async def run():
        adapter = LocalOmniAdapter(compact=True, kv_mode="prefix")

        def generate(**kwargs):
            if isinstance(reply, Exception):
                raise reply
            kwargs["on_line"](reply)
            return reply, 5, 3, 25

        adapter._runtime.generate = generate
        session = await adapter.open(SessionConfig(session_id="local", mode="realtime", task="Mark a control"))
        try:
            frame, _ = encode_frame_message(Image.new("RGB", (320, 200)), session_id="local",
                                            frame_seq=1, screen_size=(320, 200))
            packet = validate_frame_message(frame, expected_session_id="local")
            req = TurnRequest(session_id="local", turn_id="turn1", obs_seq=1, step=1, frame=packet)
            event, = [e async for e in session.infer(req)]
            assert event.kind == "error" and event.data["code"] == expected
            assert event.data["retryable"] is False and "private-label" not in str(event.data)
        finally:
            await session.close()

    asyncio.run(run())
