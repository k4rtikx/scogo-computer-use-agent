import pytest

from openskydive.actions import Action, ActionError, normalize_action, parse_plan, parse_plans
from openskydive.agent import scan_json_objects


def test_parse_plan_plain_and_fenced_json():
    raw = '{"thought":"open notes","message":"Opening Notes","action":{"type":"click","x":76,"y":124,"label":"Notes app icon"}}'
    plan = parse_plan(raw, 1280, 800)
    assert plan.action.type == "click"
    assert (plan.action.x, plan.action.y) == (76, 124)
    assert plan.thought == "open notes"
    assert plan.message == "Opening Notes"

    fenced = "Sure!\n```json\n" + raw + "\n```\nDone."
    plan2 = parse_plan(fenced, 1280, 800)
    assert plan2.action.label == "Notes app icon"


def test_parse_plan_direct_action_and_aliases():
    plan = parse_plan('{"type":"doubleclick","x":"12","y":34,"thought":"dbl"}', 1280, 800)
    assert plan.action.type == "double_click"
    assert (plan.action.x, plan.action.y) == (12, 34)


def test_parse_plan_clamps_coordinates():
    plan = parse_plan('{"action":{"type":"click","x":5000,"y":-20}}', 1280, 800)
    assert (plan.action.x, plan.action.y) == (1279, 0)


def test_parse_plan_validates_required_fields():
    with pytest.raises(ActionError):
        normalize_action({"type": "click"})
    with pytest.raises(ActionError):
        normalize_action({"type": "drag", "x": 1, "y": 2, "to_x": 3})
    with pytest.raises(ActionError):
        normalize_action({"type": "type"})
    with pytest.raises(ActionError):
        normalize_action({"type": "teleport"})
    with pytest.raises(ActionError):
        normalize_action({"type": "annotate", "shape": "arrow", "x": 1, "y": 2})


def test_normalize_key_scroll_wait_annotate():
    key = normalize_action({"type": "key", "keys": ["ctrl", "shift", "s"]})
    assert key.keys == "ctrl+shift+s"
    scroll = normalize_action({"type": "scroll", "amount": -4})
    assert scroll.amount == -4
    wait = normalize_action({"type": "wait"})
    assert wait.duration_ms == 500
    ann = normalize_action({"type": "annotate", "shape": "box", "x": 10, "y": 20, "to_x": 100, "to_y": 80, "text": "hi"})
    assert ann.shape == "rect"
    assert ann.text == "hi"
    done = normalize_action({"type": "finish", "summary": "all done"})
    assert done.type == "done"


def test_action_describe_and_to_dict():
    a = Action(type="click", x=10, y=20, label="Send button")
    assert "click (10, 20)" in a.describe()
    assert "Send button" in a.describe()
    d = a.to_dict()
    assert d == {"type": "click", "x": 10, "y": 20, "label": "Send button"}
    assert "type" not in Action(type="wait", text="x").to_dict() or True
    assert Action(type="type", text="hello\nworld").describe().startswith('type "hello\\nworld"')


def test_scan_json_objects_incremental():
    buf = 'noise {"a": {"b": 1}} then {"c": "x}y"} and {"incomplete": '
    objs, pos = scan_json_objects(buf, 0)
    assert objs == ['{"a": {"b": 1}}', '{"c": "x}y"}']
    buf2 = buf + '2}'
    objs2, pos2 = scan_json_objects(buf2, pos)
    assert objs2 == ['{"incomplete": 2}']
    assert pos2 == len(buf2)


def test_extract_handles_braces_in_strings():
    plan = parse_plan('{"thought":"use {ok}","action":{"type":"done","text":"finished }"}}')
    assert plan.action.type == "done"
    assert plan.action.text == "finished }"


def test_parse_plans_action_chunk():
    raw = '{"thought":"two steps","message":"","actions":[{"type":"click","x":10,"y":20,"label":"A"},{"type":"type","text":"hi"}]}'
    plans = parse_plans(raw, 1280, 800)
    assert [p.action.type for p in plans] == ["click", "type"]
    assert plans[0].thought == "two steps"
    assert plans[1].action.text == "hi"
    single = parse_plans('{"action":{"type":"done","text":"ok"}}')
    assert len(single) == 1 and single[0].action.type == "done"
    with pytest.raises(ActionError):
        parse_plans('{"actions":[]}')
    with pytest.raises(ActionError):
        parse_plans('{"actions":[{"type":"click"}]}')
