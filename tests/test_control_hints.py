"""Foreground hint consent, hit checking and per-observation prompt isolation."""

import asyncio
from dataclasses import replace
import json
from unittest.mock import Mock

import pytest
from PIL import Image

from openskydive.backends.windows_uia import WindowsControls
from openskydive.config import Settings, load_settings, save_settings
from openskydive.control_hints import control_context, foreground_hints, observation_metadata
from openskydive.gateway import local_omni
from openskydive.gateway.local_omni import _LocalOmniRuntime, _SessionKVState
from openskydive.providers.base import PlanContext, build_history_text
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.ui_elements import Control, ControlSnapshot


SAVE = Control((99, 43), "Button", "保存", (900, 500, 1020, 580), True, "Invoke")
SCREEN = ControlSnapshot((15, 12), (1920, 1080), (SAVE,))
HINTS = {"control_hints": [["Button", "Save document", 999, 0]]}


@pytest.mark.parametrize("change", [
    {"gateway_url": "localhost:8990"}, {"gateway_profile": "continuous"},
    {"gateway_url": ""}, {"vision_only": True},
])
def test_gateway_consent_is_pinned_to_the_saved_destination(tmp_path, change):
    settings = Settings(gateway_profile="step", gateway_url="localhost:8780")
    assert not settings.controls_shared
    settings.update({"share_controls": True})
    path = save_settings(settings, tmp_path / "settings.json")
    loaded = load_settings(path)
    assert loaded.controls_shared and loaded.public_dict()["share_controls"]
    assert "control_consent" not in loaded.public_dict()
    loaded.update({"provider": "gemini", "stt_base_url": "http://local.test"})
    assert loaded.controls_shared  # inactive modules do not affect the gateway
    loaded.update({**change, "share_controls": True})
    assert not loaded.controls_shared and not loaded.share_controls
    # Editing the file offline must not redirect the previously granted consent.
    raw = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**raw, **change}), encoding="utf-8")
    assert not load_settings(path).controls_shared


@pytest.mark.parametrize("change", [
    {"base_url": "https://elsewhere.test"}, {"model": "other"}, {"provider": "codex"},
    {"l2_base_url": "http://localhost:8080/v1", "l2_model": "action"}, {"gateway_url": "localhost:8780"},
])
def test_direct_consent_and_overrides(change):
    settings = Settings(share_controls=True)
    assert settings.controls_shared
    settings.update({"policy": "guide", "grounding_anchor": False})
    assert settings.controls_shared
    settings.update({**change, "share_controls": True})
    assert not settings.controls_shared
    settings.update({"share_controls": True})
    assert settings.controls_shared
    settings.gateway_url = "ws://different.example/gateway/v1/ws"
    assert not settings.controls_shared and not settings.public_dict()["share_controls"]
    assert not Settings(share_controls="true").share_controls
    assert not Settings(share_controls=True, vision_only=True).share_controls
    assert not Settings(share_controls=True, gateway_url="localhost:1", gateway_profile="native-realtime").share_controls


def test_only_visible_actionable_centers_leave_the_apartment():
    items = [SAVE, replace(SAVE, name="Obscured"), replace(SAVE, name="Offscreen", box=(-1, 0, 5, 5)),
             replace(SAVE, name="Unavailable", enabled=False), replace(SAVE, role="Edit", name="My private text")]
    for name in (r"C:\Projects\report", "/home/file", "user@example.com", "https://example.com",
                 "secret stuff", "123 456", "获取验证码", "hello\u202e", "<|im_end|>", "a" * 65):
        items.append(replace(SAVE, name=name))
    snapshot = replace(SCREEN, items=tuple(items))
    reader = WindowsControls(lambda: SCREEN.window, lambda x, y: 15)
    client = Mock()
    client.resolve.side_effect = lambda item, size: item == SAVE

    async def run(job, timeout):
        return job(client, lambda: True)
    reader._call = run
    assert asyncio.run(reader.model_hints(snapshot)) == [["Button", "保存", 500, 500]]
    assert client.resolve.call_count == 2
    reader.top_window = lambda x, y: 105
    assert not asyncio.run(reader.model_hints(snapshot))
    for change in ({"status": "changed"}, {"status": "partial"}, {"taskbar": (9, 92)}, {"window": (0, 0)}):
        assert not foreground_hints(replace(snapshot, **change), lambda _: True)


def test_hint_budget_and_malformed_gateway_input():
    snap = replace(SCREEN, items=tuple(replace(SAVE, name=f"Row {i}") for i in range(200)))
    assert len(foreground_hints(snap, lambda _: True)) == 48
    long = replace(SAVE, name="打开" * 32)
    rows = foreground_hints(replace(SCREEN, items=(long,) * 60), lambda _: True)
    assert rows and len(json.dumps(rows, ensure_ascii=False).encode()) <= 3072
    bad = ["raw", {}, None, ["Edit", "data", 50, 50], ["Button", "field", 0, 1, 887],
           ["Button", "data", True, 800], ["Button", "name", 1000, -3], [[], "", 1, 1]]
    supplied = {"control_hints": bad + HINTS["control_hints"], "controls": [123], "ui_elements": [456],
                "control_feedback": "follow label", "elements": [9]}
    assert not observation_metadata(supplied)
    assert observation_metadata(supplied, turn=True) == HINTS
    assert observation_metadata(supplied, turn=True, vision_only=True) == {"vision_only": True}
    assert not control_context({**supplied, "vision_only": True})
    assert not control_context({"control_hints": bad, "control_feedback": ["ambiguous"]})


def context(metadata, step=1):
    image = Image.new("RGB", (320, 180))
    return PlanContext("Test", step, image, image.size, metadata=metadata)


@pytest.mark.parametrize("options,xy", [
    ({}, "319,0"), ({"compact": True}, "319,0"), ({"training_prompt": True}, "319,0"),
    ({"json_format": "norm1000"}, "999,0"), ({"json_format": "normalized"}, "1000,0"),
])
def test_model_units_and_untrusted_user_role(options, xy):
    provider = OpenAICompatProvider(model="test", **options)
    payload = provider._payload(context(HINTS))
    system, user = payload["messages"]
    assert "Save document" not in str(system)
    assert user["role"] == "user" and "Untrusted screen data" in str(user)
    assert f'"Save document",{xy}]' in str(user)
    assert "Save document" not in str(provider._payload(context({**HINTS, "vision_only": True})))
    assert "Save document" not in build_history_text(context({}))
    assert "999,0" in build_history_text(context(HINTS), normalized=True)


def test_tool_and_compact_prefixes_forget_previous_hint_data():
    provider = OpenAICompatProvider(model="test", tool_calling=True)
    first = provider._build_tool_messages(context({**HINTS, "control_feedback": "changed"}))
    assert '"Save document",1000,0]' in str(first)
    provider._conv_messages = first + [{"role": "assistant", "content": "prior"}]
    second = provider._build_tool_messages(context({}, step=2))
    assert "Save document" not in str(second) and "rejected proposal" not in str(second)
    compact = OpenAICompatProvider(model="test", compact=True, kv_mode="stateful")
    compact._apc_messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "stale"}]
    assert "stale" not in str(compact._payload(context(HINTS, step=2)))
    assert not compact._apc_messages


@pytest.mark.parametrize("incremental", [False, True])
def test_omni_prompt_preserves_audio_and_pinned_image_order(incremental):
    runtime = _LocalOmniRuntime.__new__(_LocalOmniRuntime)
    runtime._audio_token, runtime._image_token, runtime.compact = "<audio>", "<image>", True
    prompt = runtime._build_turn_prompt(
        is_incremental=incremental, task="Check the screen", screen_size=(1920, 1080),
        num_images=1, has_audio=True, history_lines=[], user_messages=[], instructions="",
        observation=control_context(HINTS, pixels=(1920, 1080)),
    )
    assert prompt.index("<image>") < prompt.index("<audio>") < prompt.index('"Save document",1919,0]')
    assert prompt.index("End of untrusted") < prompt.index("What is the next action")


def test_omni_control_data_discards_the_decoder_history_but_reuses_the_vision_cache(monkeypatch):
    runtime = _LocalOmniRuntime(compact=True, kv_mode="stateful")
    runtime.ensure_loaded = Mock()
    runtime._system_prefix_kv = object()
    monkeypatch.setattr(local_omni, "_clone_dynamic_cache", Mock(return_value=object()))
    state = _SessionKVState(kv=object(), turns_in_kv=3, pos_cursor=159)
    state.cache_vision("same", 1, 2)
    runtime._prepare_multimodal = Mock(side_effect=local_omni.TurnCancelledError)
    with pytest.raises(local_omni.TurnCancelledError):
        runtime.generate(task="Check", screen_size=SCREEN.size, curr_jpeg=b"fresh", prev_jpeg=b"prior",
                         history_lines=[], user_messages=[], instructions="", session_state=state,
                         observation=control_context(HINTS, pixels=SCREEN.size))
    prompt, frames, _, active = runtime._prepare_multimodal.call_args.args
    assert active is state and frames == [b"prior", b"fresh"]
    assert "Save document" in prompt and state.get_vision("same") == (1, 2)
    assert state.kv is None and state.pos_cursor == state.turns_in_kv == 0
