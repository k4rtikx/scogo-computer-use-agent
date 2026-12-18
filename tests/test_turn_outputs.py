"""Pixel JSON, normalized schema, and tools must converge at the same desktop point."""

import asyncio
import base64
import json
import re
from io import BytesIO
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from benchmarks.turn_smoke import on_icon, verdict
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualDesktop, VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.stt import GatewaySTT
from openskydive.gateway.sglang_realtime import _ANNOTATION_REGEX
from openskydive.providers.base import PlanContext, ProviderError, build_system_prompt
from openskydive.providers.codex import _output_schema
from openskydive.providers.openai_compat import OpenAICompatProvider, _decode_normalized, _desktop_tool, _normalized_schema
from openskydive.store import Store


class ScaledRuntime(VirtualRuntime):
    @property
    def size(self):
        return (3840, 2160)

    async def capture(self):
        return Image.new("RGB", self.size, "#121314")


@pytest.mark.parametrize("gateway", [False, True])
@pytest.mark.parametrize("format", ["pixel", "norm1000", "tools", "normalized", "tool_content"])
def test_scaled_observation_converts_a_model_point_once(gateway, format):
    async def scenario():
        calls = []

        async def handle(request):
            payload = await request.json()
            calls.append(payload)
            x, y = (640, 360) if format == "pixel" else (500, 500)
            action = {"type": "click", "x": x, "y": y, "label": "Center"}
            if len(calls) != 1:
                action = {"type": "done", "text": "end"}
            if format == "tools":
                message = {"tool_calls": [{"type": "function", "id": f"call_{len(calls)}", "index": 0,
                                           "function": {"name": "desktop", "arguments": json.dumps({"steps": [action]})}}]}
            else:
                message = {"content": json.dumps({"action": action})}
            return web.json_response({"choices": [{"index": 0, "message": message}]})

        model = web.Application()
        model.router.add_post("/v1/chat/completions", handle)
        async with TestServer(model) as http:
            settings = Settings(
                provider="openai", base_url=str(http.make_url("/v1")), model="synthetic", api_key="local",
                monitor="off", vision_only=True, gateway_profile="step", step_delay_ms=0,
                openai_tool_calling=format in {"tools", "tool_content"},
                openai_json_format=format if format in {"norm1000", "normalized"} else "pixel",
            )
            registry = AdapterRegistry()
            registry.register(StepProviderAdapter(
                route="local", provider_factory=lambda: OpenAICompatProvider(
                    model="synthetic", base_url=settings.base_url, api_key="local",
                    tool_calling=settings.openai_tool_calling, json_format=settings.openai_json_format,
                ),
            ))
            async with TestServer(create_gateway_app(registry=registry, stt=GatewaySTT(backend="off"))) as gw:
                if gateway:
                    settings.update({"gateway_url": str(gw.make_url("/"))})
                runtime, store = ScaledRuntime(), Store(":memory:")
                runtime.execute = AsyncMock(return_value=ActionResult())
                engine = AgentEngine(settings, runtime, store)
                try:
                    result = await asyncio.wait_for(engine.run_task("Click the center"), 8)
                    assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
                    runtime.execute.assert_awaited_once()
                    action = runtime.execute.await_args.args[0]
                    assert abs(action.x - 1920) <= 5 and abs(action.y - 1080) <= 5
                    assert len(calls) == 2
                    assert ("tools" in calls[0]) == (format in {"tools", "tool_content"})
                    assert ("response_format" in calls[0]) == (format in {"norm1000", "normalized"})
                    if format == "normalized":
                        assert calls[0]["response_format"] == {"type": "json_object"}
                        assert "[0, 1000]" in calls[0]["messages"][0]["content"]
                        assert "screen pixel coordinates" not in calls[0]["messages"][0]["content"]
                    if format == "tool_content":
                        assert any(msg["role"] == "assistant" and "Center" in msg["content"]
                                   for msg in calls[1]["messages"])
                    if format == "norm1000":
                        assert calls[0]["response_format"]["type"] == "json_schema"
                        assert "open_app" not in json.dumps(calls[0]["response_format"])
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()

    asyncio.run(scenario())


def test_inclusive_coordinates_are_mapped_to_native_edges_without_intermediate_rounding():
    from openskydive.providers.openai_compat import _decode_inclusive

    ctx = PlanContext("Drag", 1, Image.new("RGB", (1280, 720)), (3840, 2160), action_frame_size=(1280, 720))
    proposal = {"type": "drag", "x": 0, "y": 1000, "to_x": 1000, "to_y": 239}
    result = _decode_inclusive(json.dumps({"action": proposal}), ctx)
    assert json.loads(result)["action"] == {"type": "drag", "x": 0, "y": 2159, "to_x": 3839, "to_y": 516}
    assert ctx.response_frame_size == (3840, 2160)
    for wrong in (-1, 1001, 0.2, "500", True):
        with pytest.raises(ProviderError):
            _decode_inclusive(json.dumps({"action": {**proposal, "x": wrong}}), ctx)
    for other in (result + result, '{"actions":[]}', '{"action":{"type":"drag","end_x":25}}',
                  '{"action":{"type":"done"},"action":{"type":"key","keys":"left"}}',
                  '{"action":{"type":"key","keys":"left","keys":"right"}}',
                  '{"action":{"type":"click","x":2,"y":3,"mouse_button":"right"}}'):
        with pytest.raises(ProviderError):
            _decode_inclusive(other, ctx)


@pytest.mark.parametrize("mode,output,enabled,single,width", [
    ("real", "normalized", True, True, 1920),
    ("real", "normalized", False, True, 1280),
    ("real", "normalized", True, False, 1280),
    ("real", "norm1000", True, True, 1920),
    ("real", "tools", True, True, 1920),
    ("real", "tools", True, False, 1440),
    ("real", "pixel", True, True, 1280),
    ("virtual", "normalized", True, True, 1280),
])
def test_hd_only_changes_a_requested_real_normalized_marker(mode, output, enabled, single, width):
    from openskydive.providers.factory import create_provider
    from openskydive.providers.openai_compat import _decode_inclusive

    size = (3840, 2160)
    ctx = PlanContext("Mark the editor", 1, Image.new("RGB", size), size, action_frame_size=(1280, 720),
                      metadata={"mode": mode, "vision_only": True, "requires_annotation": single})
    client = create_provider(Settings(
        provider="openai", model="synthetic", openai_hd_points=enabled,
        openai_tool_calling=output == "tools", openai_json_format="pixel" if output == "tools" else output,
    )).l3
    messages = client._build_tool_messages(ctx) if output == "tools" else client._payload(ctx)["messages"]
    urls = [block["image_url"]["url"] for block in messages[-1]["content"] if block["type"] == "image_url"]
    assert len(urls) == 1
    with Image.open(BytesIO(base64.b64decode(urls[0].split(",")[1]))) as jpeg:
        assert jpeg.size == ctx.request_frame_size == (width, width * 9 // 16)
    if output == "normalized" and single:
        prompt = messages[0]["content"]
        assert f"{width}x{width * 9 // 16}" in prompt
        assert '"type":"annotate"' in prompt and '"type":"click"' not in prompt
        response = _decode_inclusive('{"action":{"type":"annotate","shape":"circle","x":500,"y":500}}', ctx)
        marker = json.loads(response)["action"]
        assert (marker["x"], marker["y"]) == (1920, 1080)
        assert ctx.response_frame_size == size and ctx.action_frame_size == (1280, 720)


def test_normalized_history_does_not_mix_native_and_model_coordinates():
    ctx = PlanContext("Choose", 2, Image.new("RGB", (1280, 720)), (3840, 2160), history=[{
        "action": {"type": "click", "label": "Center", "x": 1920, "y": 1080},
        "describe": "click (1920, 1080) — Center", "detail": "click at (1920, 1080).", "ok": True,
    }])
    client = OpenAICompatProvider(model="fake", base_url="http://localhost/v1", json_format="normalized")
    history = client._payload(ctx)["messages"][-1]["content"][0]["text"]
    assert "Center" in history and "1920" not in history and "1080" not in history


def test_thinking_flag_is_specific_to_official_flash_actions():
    ctx = PlanContext("Locate", 1, Image.new("RGB", (80, 50)), (80, 50))
    for host, model, expected in [
        ("api.deepseek.com", "deepseek-flash", {"type": "disabled"}),
        ("api.deepseek.com", "another", None),
        ("api.deepseek.com.example.org", "deepseek-flash", None),
    ]:
        client = OpenAICompatProvider(model=model, base_url=f"https://{host}/v1", json_format="normalized")
        assert client._tool_payload([]).get("thinking") == client._payload(ctx).get("thinking") == expected


@pytest.mark.parametrize("bad", [
    '{"action":{"type":"click","x":1000,"y":0,"label":"A"}}',
    '{"action":{"type":"click","x":-1,"y":250,"label":"A"}}',
    '{"action":{"type":"click","x":true,"y":50,"label":"A"}}',
    '{"action":{"type":"open_app","text":"test"}}',
    '{"action":{"type":"annotate","shape":"circle","text":"missing coordinates"}}',
    '{"action":{"type":"done","text":"ok"}}{"action":{"type":"click"}}',
    '{"actions":[{"type":"click","x":5,"y":5}]}',
    '{"action":',
])
def test_structured_json_requires_one_complete_permitted_action(bad):
    ctx = PlanContext("Select the icon", 1, Image.new("RGB", (1280, 800)), (1280, 800), metadata={"vision_only": True})
    with pytest.raises(ProviderError):
        _decode_normalized(bad, ctx)


@pytest.mark.parametrize("kind", ["click", "double_click", "right_click"])
def test_structured_pointer_actions_can_omit_an_unknown_label(kind):
    ctx = PlanContext("Open the result", 1, Image.new("RGB", (800, 600)), (800, 600))
    action = {"type": kind, "x": 480, "y": 220}
    for value in (action, {**action, "label": "Visible title"}):
        decoded = json.loads(_decode_normalized(json.dumps({"action": value}), ctx))["action"]
        assert decoded["type"] == kind and decoded.get("label") == value.get("label")
        options = _output_schema(ctx)["properties"]["steps"]["items"]["anyOf"]
        assert any(kind in v["properties"]["type"]["enum"] and set(v["required"]) == set(value) for v in options)
    ctx.metadata["entry_stage"] = "taskbar"
    with pytest.raises(ProviderError):
        _decode_normalized(json.dumps({"action": action}), ctx)
    options = _output_schema(ctx)["properties"]["steps"]["items"]["anyOf"]
    assert all("label" in v["required"] for v in options if "click" in v["properties"]["type"]["enum"])


def test_structured_json_read_only_schema_and_edges():
    ctx = PlanContext("Locate", 1, Image.new("RGB", (1280, 800)), (1280, 800), metadata={"read_only": True})
    options = _normalized_schema(ctx)["properties"]["action"]["anyOf"]
    assert {t for v in options for t in v["properties"]["type"]["enum"]} == {"annotate", "ask", "done"}
    annotation = {"type": "annotate", "shape": "circle", "text": "edge", "x": 0, "y": 999}
    decoded = json.loads(_decode_normalized(json.dumps({"action": annotation}), ctx))
    assert decoded["action"]["x"] == 0 and decoded["action"]["y"] == 799


@pytest.mark.parametrize("stage,kind", [("taskbar", "click"), ("literal", "type")])
def test_editor_stage_constrains_the_model_without_granting_permission(stage, kind):
    ctx = PlanContext("Click the editor and type hello", 1, Image.new("RGB", (640, 480)), (640, 480),
                      metadata={"entry_stage": stage})
    prompt = build_system_prompt(ctx, normalized=True)
    assert ctx.entry_instruction in prompt and f'"type":"{kind}"' in prompt and '"type":"ask"' in prompt
    assert '"type":"key"' not in prompt and '"type":"done"' not in prompt
    variants = _normalized_schema(ctx)["properties"]["action"]["anyOf"]
    assert {k for v in variants for k in v["properties"]["type"]["enum"]} == {kind, "ask"}
    tool = _desktop_tool(vision_only=False, response_types=ctx.response_types)["function"]
    assert "read-only" not in tool["description"]
    assert set(tool["parameters"]["properties"]["steps"]["items"]["properties"]["type"]["enum"]) == {kind, "ask"}
    with pytest.raises(ProviderError):
        _decode_normalized('{"action":{"type":"key","keys":"ctrl+n"}}', ctx)
    ctx.metadata["read_only"] = True
    assert kind not in ctx.response_types


def test_editor_tools_refresh_the_step_and_reject_a_stale_click():
    async def scenario():
        payloads = []

        async def handle(request):
            payloads.append(await request.json())
            click = {"type": "click", "x": 210, "y": 963, "label": "Sublime Text"}
            call = {"type": "function", "id": "call", "index": 0,
                    "function": {"name": "desktop", "arguments": json.dumps({"steps": [click]})}}
            return web.json_response({"choices": [{"index": 0, "message": {"tool_calls": [call]}}]})

        model = web.Application()
        model.router.add_post("/v1/chat/completions", handle)
        async with TestServer(model) as http:
            client = OpenAICompatProvider(model="fake", base_url=str(http.make_url("/v1")), tool_calling=True)
            ctx = PlanContext("Click the editor and type hello", 1, Image.new("RGB", (640, 480)), (640, 480),
                              metadata={"entry_stage": "taskbar"})
            try:
                assert [chunk async for chunk in client.stream_raw(ctx)]
                launch = ctx.entry_instruction
                ctx.step = 2
                ctx.history = [{"step": 1, "ok": True, "detail": "Activated the editor."}]
                ctx.metadata["entry_stage"] = "literal"
                with pytest.raises(ProviderError, match="single allowed action"):
                    _ = [chunk async for chunk in client.stream_raw(ctx)]
                assert launch in payloads[0]["messages"][0]["content"]
                assert launch not in payloads[1]["messages"][0]["content"]
                assert ctx.entry_instruction in payloads[1]["messages"][0]["content"]
                structured = OpenAICompatProvider(model="fake", base_url=str(http.make_url("/v1")), json_format="norm1000")
                assert "stop with done" not in str(structured._payload(ctx)["messages"])
            finally:
                await client.aclose()

    asyncio.run(scenario())


def test_normalized_review_prompt_and_schema_exclude_more_input():
    ctx = PlanContext("Check the result", 2, Image.new("RGB", (640, 480)), (640, 480),
                      metadata={"read_only": True, "review_only": True, "text_submitted": True})
    prompt = build_system_prompt(ctx, normalized=True)
    assert '"type":"done"' in prompt and '"type":"ask"' in prompt and "ask for verification" in prompt
    assert "click" not in prompt and "annotate" not in prompt
    options = _normalized_schema(ctx)["properties"]["action"]["anyOf"]
    assert {k for v in options for k in v["properties"]["type"]["enum"]} == {"ask", "done"}
    ctx.metadata["text_submitted"] = False
    assert "entered text" not in build_system_prompt(ctx, normalized=True)


def test_single_location_output_constraints_require_a_marker_or_question():
    ctx = PlanContext("Point out the icon", 1, Image.new("RGB", (640, 480)), (640, 480),
                      metadata={"read_only": True, "requires_annotation": True})
    options = _normalized_schema(ctx)["properties"]["action"]["anyOf"]
    assert {k for v in options for k in v["properties"]["type"]["enum"]} == {"annotate", "ask"}
    with pytest.raises(ProviderError):
        _decode_normalized('{"action":{"type":"done","text":"done"}}', ctx)
    tool = _desktop_tool(vision_only=False, response_types=ctx.response_types)
    steps = tool["function"]["parameters"]["properties"]["steps"]
    assert set(steps["items"]["properties"]["type"]["enum"]) == {"annotate", "ask"}
    for text in ("ask Which icon?", "annotate circle 1 2 3 4 Test", "annotate rect 32 45 64 90"):
        assert re.fullmatch(_ANNOTATION_REGEX, text)
    for text in ("done", "annotate rect 1 2", "annotate circle 1 2 3 4\nclick 1 2", "click 1 2",
                 "annotate   circle 1 2 3 4", "ask    "):
        assert not re.fullmatch(_ANNOTATION_REGEX, text)


def test_structured_output_refusal_never_falls_back_to_pixel_json():
    async def scenario():
        calls = []

        async def refuse(request):
            calls.append(await request.json())
            return web.json_response({"error": "response_format is unsupported"}, status=400)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", refuse)
        async with TestServer(app) as http:
            p = OpenAICompatProvider(model="fake", base_url=str(http.make_url("/v1")), json_format="norm1000")
            ctx = PlanContext("Locate", 1, Image.new("RGB", (640, 480)), (640, 480))
            with pytest.raises(ProviderError):
                _ = [chunk async for chunk in p.stream_raw(ctx)]
        assert len(calls) == 1 and "response_format" in calls[0]

    asyncio.run(scenario())


def test_offline_verifier_checks_effect_geometry_and_extra_input():
    desktop = VirtualDesktop()
    box = desktop.icon_rect(0)
    rect = {"type": "annotate", "shape": "rect", "x": 45, "y": 88, "to_x": 109, "to_y": 160}
    assert on_icon(rect, box)
    assert not on_icon({**rect, "to_x": 900}, box)
    assert not on_icon({"shape": "circle", "x": 45, "y": 88}, box)
    assert verdict(desktop, "notes", "locate", "done", [rect])
    assert not verdict(desktop, "notes", "locate", "done", [rect, rect])
    sequence = [{"type": "click"}, {"type": "done"}]
    assert not verdict(desktop, "notes", "open", "done", sequence)
    desktop.active_app = "notes"
    assert verdict(desktop, "notes", "open", "done", sequence)
    assert not verdict(desktop, "notes", "open", "done", [*sequence[:1], *sequence])
    typed = [sequence[0], {"type": "type"}, sequence[-1]]
    desktop.notes_text = "双语"
    assert verdict(desktop, "双语", "type", "done", typed)
    assert not verdict(desktop, "双语", "type", "done", [typed[0], typed[1], *typed[1:]])
    desktop.notes_text += "双语"
    assert not verdict(desktop, "双语", "type", "done", typed)
    selected = [sequence[0], *sequence]
    desktop.active_app, desktop.selected_file = "files", desktop.files[0]
    assert verdict(desktop, desktop.selected_file, "select", "done", selected)
    desktop.files.pop()
    assert not verdict(desktop, desktop.selected_file, "select", "done", selected)
