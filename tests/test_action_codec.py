import pytest

from openskydive.action_codec import (
    SPECIAL_TOKENS,
    bin_x,
    decode_action,
    decode_chunk,
    encode_action,
    encode_chunk,
    parse_coord_token,
    special_tokens,
    unbinary,
)
from openskydive.actions import Action, ActionError


def test_coordinate_binning_roundtrip():
    assert bin_x(0, 1280) == 0
    assert bin_x(1279, 1280) == 999
    assert parse_coord_token("<|x_076|>") == ("x", 76)
    assert parse_coord_token("not-a-token") is None
    assert parse_coord_token("<|x_1000|>") is None
    for x in [0, 1, 76, 123, 639, 1000, 1279]:
        b = bin_x(x, 1280)
        x2 = unbinary(b, 1280)
        assert abs(x2 - x) <= 1
    assert bin_x(-10, 1280) == 0 and bin_x(5000, 1280) == 999


@pytest.mark.parametrize(
    "action",
    [
        Action(type="click", x=76, y=124, label="Notes app icon"),
        Action(type="double_click", x=10, y=20, label="Open"),
        Action(type="right_click", x=1250, y=790, label="Menu"),
        Action(type="move", x=512, y=384),
        Action(type="drag", x=10, y=20, to_x=300, to_y=400),
        Action(type="scroll", amount=-4),
        Action(type="type", text="hello world\nline two"),
        Action(type="key", keys="ctrl+shift+s"),
        Action(type="wait", duration_ms=750),
        Action(type="annotate", shape="circle", x=790, y=320, to_x=860, to_y=320, text="The sun"),
        Action(type="annotate", shape="arrow", x=10, y=10, to_x=90, to_y=90, text=None),
        Action(type="ask", text="Which file?"),
        Action(type="done", text="All set."),
        Action(type="noop", text="nothing"),
    ],
)
def test_every_action_roundtrips(action):
    tokens = encode_action(action, 1280, 800)
    assert tokens[0] == SPECIAL_TOKENS[action.type]
    decoded = decode_action(tokens, 1280, 800)
    assert decoded.type == action.type
    if action.type in {"click", "double_click", "right_click"}:
        assert abs(decoded.x - action.x) <= 1 and abs(decoded.y - action.y) <= 1
        assert decoded.label == action.label
    elif action.type == "drag":
        for a, b in [(decoded.x, action.x), (decoded.y, action.y), (decoded.to_x, action.to_x), (decoded.to_y, action.to_y)]:
            assert abs(a - b) <= 1
    elif action.type == "annotate":
        assert decoded.shape == action.shape and decoded.text == action.text
        assert abs(decoded.x - action.x) <= 1 and abs(decoded.y - action.y) <= 1
        if action.to_x is not None:
            assert abs(decoded.to_x - action.to_x) <= 1 and abs(decoded.to_y - action.to_y) <= 1
    elif action.type in {"type", "key", "ask", "done", "noop"}:
        assert decoded.text == action.text if action.type != "key" else decoded.keys == action.keys
    elif action.type == "scroll":
        assert decoded.amount == action.amount
    elif action.type == "wait":
        assert decoded.duration_ms == action.duration_ms
    elif action.type == "move":
        assert abs(decoded.x - action.x) <= 1 and abs(decoded.y - action.y) <= 1


def test_chunk_roundtrip():
    actions = [Action(type="click", x=76, y=124, label="Notes"), Action(type="type", text="hi"), Action(type="done", text="ok")]
    tokens = encode_chunk(actions, 1280, 800)
    assert tokens[0] == "<|chunk_bos|>" and tokens[-1] == "<|chunk_eos|>"
    decoded = decode_chunk(tokens, 1280, 800)
    assert [a.type for a in decoded] == ["click", "type", "done"]
    assert decoded[1].text == "hi"


def test_codec_validation_errors():
    with pytest.raises(ActionError):
        encode_action(Action(type="teleport"), 1280, 800)
    with pytest.raises(ActionError):
        decode_action([])
    with pytest.raises(ActionError):
        decode_action(["<|act_click|>", "<|x_001|>"], 1280, 800)
    with pytest.raises(ActionError):
        decode_action(["<|act_click|>", "bad", "<|y_001|>", "x"], 1280, 800)
    with pytest.raises(ActionError):
        decode_chunk(["<|act_done|>", "x"], 1280, 800)
    assert decode_chunk(["<|chunk_bos|>", "<|chunk_eos|>"], 1280, 800) == []


def test_special_token_vocab_unique():
    toks = special_tokens()
    assert len(toks) == len(set(toks))
    assert "<|act_click|>" in toks and "<|chunk_bos|>" in toks
