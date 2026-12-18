"""Regression tests for 4K / high-DPI canonical model frame + coordinate rescaling."""

from __future__ import annotations

import asyncio
import base64
import io
import json

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.actions import (
    Action,
    model_screen_size,
    parse_plan,
    rescale_action_to_screen,
)
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import (
    LocalOmniAdapter,
    LocalVllmRealtimeAdapter,
    SessionConfig,
    TurnRequest,
)
from openskydive.gateway.adapters import RealtimeProviderAdapter, StepProviderAdapter
from openskydive.protocol import action_norm1000_to_pixel, encode_frame_message, validate_frame_message
from openskydive.providers.base import (
    PlanContext,
    Provider,
    build_history_text,
    build_system_prompt,
)
from openskydive.providers.compact_adapter import CompactAdapterProvider
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.store import Store


def _ctx_4k() -> PlanContext:
    img = Image.new("RGB", (3840, 2160), (18, 24, 32))
    return PlanContext(
        task="Click the Save button",
        step=1,
        screen=img,
        screen_size=(3840, 2160),
        metadata={"mode": "real"},
    )


def _frame_4k(session_id: str = "s_4k"):
    # Gateway clients encode a uniformly downscaled frame (width <= 1280) but
    # keep the logical 4K screen dimensions.
    img = Image.new("RGB", (1280, 720), (18, 24, 32))
    msg, _ = encode_frame_message(img, session_id=session_id, frame_seq=1, screen_size=(3840, 2160))
    return validate_frame_message(msg, expected_session_id=session_id)


def test_model_screen_size_and_action_rescale_geometry():
    assert model_screen_size((3840, 2160)) == (1280, 720)
    assert model_screen_size((2560, 1440)) == (1280, 720)
    assert model_screen_size((1920, 1080)) == (1280, 720)
    assert model_screen_size((1280, 800)) == (1280, 800)
    assert model_screen_size((1024, 768)) == (1024, 768)

    a = Action(type="click", x=640, y=360, label="Save")
    scaled = rescale_action_to_screen(a, (1280, 720), (3840, 2160))
    assert (scaled.x, scaled.y) == (1920, 1080) and scaled.label == "Save"
    assert (a.x, a.y) == (640, 360)  # original action is not mutated

    drag = Action(type="drag", x=100, y=50, to_x=1100, to_y=650, path=[[100, 50], [1100, 650]])
    sd = rescale_action_to_screen(drag, (1280, 720), (1920, 1080))
    assert (sd.x, sd.y, sd.to_x, sd.to_y) == (150, 75, 1650, 975)
    assert sd.path == [[150, 75], [1650, 975]]


def test_prompts_and_openai_payload_use_model_frame_for_4k():
    ctx = _ctx_4k()
    assert "Screen size: 1280x720 pixels." in build_history_text(ctx, compact=True)
    assert "Screen size: 3840x2160 pixels." not in build_history_text(ctx, compact=True)
    assert "resolution 1280x720" in build_system_prompt(ctx)

    provider = OpenAICompatProvider(
        model="local-omni",
        base_url="http://127.0.0.1:8000/v1",
        api_key="local",
        compact=True,
    )
    payload = provider._payload(ctx, stream=False)
    user_blocks = payload["messages"][1]["content"]
    text = "".join(b.get("text", "") for b in user_blocks if b.get("type") == "text")
    assert "Screen size: 1280x720 pixels." in text
    image_block = next(b for b in user_blocks if b.get("type") == "image_url")
    raw = base64.b64decode(image_block["image_url"]["url"].split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as im:
        assert im.size == (1280, 720)


def test_square_desktop_and_drag_path_use_independent_axis_scales():
    # The encoded aspect ratio may differ slightly due to rounding.
    raw = '{"type":"drag","x":500,"y":499,"to_x":750,"to_y":998,"path":[[500,499],[750,998]]}'
    action = parse_plan(raw, 1000, 998).action
    assert action.path == [[500, 499], [750, 997]]
    scaled = rescale_action_to_screen(action, (1000, 998), (2000, 2000))
    assert (scaled.x, scaled.y, scaled.to_x, scaled.to_y) == (1000, 1000, 1500, 1998)
    assert scaled.path == [[1000, 1000], [1500, 1998]]
    assert action.path == [[500, 499], [750, 997]]


class FakeInner(Provider):
    name = "fake"

    async def stream_raw(self, ctx):
        yield "click 640 360 Save button\n"


class FakeRawProvider(Provider):
    name = "fake-raw"

    async def stream_raw(self, ctx):
        yield '{"thought":"click","action":{"type":"click","x":640,"y":360,"label":"Save"}}'


def test_compact_adapter_and_agent_rescale_model_coordinates_to_native_4k():
    ctx = _ctx_4k()
    compact = CompactAdapterProvider(FakeInner())
    chunks = []

    async def collect():
        async for ch in compact.stream_raw(ctx):
            chunks.append(ch)

    asyncio.run(collect())
    obj = "".join(chunks)
    data = json.loads(obj.strip())
    assert data["action"]["x"] == 640 and data["action"]["y"] == 360

    runtime = VirtualRuntime()
    store = Store(":memory:")
    try:
        engine = AgentEngine(Settings(provider="mock"), runtime, store)
        plans = engine._parse_objects(obj, ctx)
        assert len(plans) == 1
        assert (plans[0].action.x, plans[0].action.y) == (1920, 1080)
        assert plans[0].action.label == "Save button"
    finally:
        runtime.close()
        store.close()

    plan = asyncio.run(FakeRawProvider().plan(ctx))
    assert (plan.action.x, plan.action.y) == (1920, 1080)


def test_gateway_step_adapter_parses_4k_frame_in_encoded_model_frame():
    async def scenario():
        adapter = StepProviderAdapter(route="res-test", provider_factory=lambda: FakeRawProvider())
        sess = await adapter.open(SessionConfig(session_id="s_step4k", mode="step", task="Click Save"))
        frame = _frame_4k("s_step4k")
        await sess.push_frame(frame)
        req = TurnRequest(session_id="s_step4k", turn_id="t_4k", obs_seq=1, step=1, frame=frame)
        events = [ev async for ev in sess.infer(req)]
        actions = [ev.data["action"] for ev in events if ev.kind == "action"]
        assert actions and actions[0]["type"] == "click"
        assert actions[0]["x"] == 500 and actions[0]["y"] == 500
        await sess.close()

    asyncio.run(scenario())


def test_native_realtime_adapter_parses_4k_frame_in_encoded_frame():
    class FakeRt:
        def __init__(self):
            self.frames = []
            self.texts = []

        async def connect(self):
            pass

        async def send_frame(self, jpeg):
            self.frames.append(jpeg)

        async def send_audio(self, pcm16):
            pass

        async def send_text(self, text):
            self.texts.append(text)

        async def close(self):
            pass

        async def events(self):
            yield {"type": "text_delta", "text": '{"action":{"type":"click","x":640,"y":360,"label":"Save"}}'}
            yield {"type": "turn_complete"}

    async def scenario():
        rt = FakeRt()
        adapter = RealtimeProviderAdapter(route="native-test", session_factory=lambda cfg: rt)
        sess = await adapter.open(SessionConfig(session_id="s_rt4k", mode="realtime", task="Click Save"))
        frame = _frame_4k("s_rt4k")
        req = TurnRequest(session_id="s_rt4k", turn_id="t_rt", obs_seq=1, step=1, frame=frame)
        events = [ev async for ev in sess.infer(req)]
        actions = [ev.data["action"] for ev in events if ev.kind == "action"]
        assert actions and actions[0]["x"] == 500 and actions[0]["y"] == 500
        await sess.close()

    asyncio.run(scenario())


def test_local_realtime_adapter_4k_frame_prompt_and_norm1000():
    async def scenario():
        seen = []

        async def fake_vllm(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            seen.append(body)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            ev = {"choices": [{"delta": {"content": "click 640 360 Save button\n"}}]}
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", fake_vllm)
        async with TestServer(app) as server:
            adapter = LocalVllmRealtimeAdapter(base_url=str(server.make_url("/v1")))
            sess = await adapter.open(SessionConfig(session_id="s_lrt4k", mode="realtime", task="Click Save"))
            frame = _frame_4k("s_lrt4k")
            await sess.push_frame(frame)
            req = TurnRequest(session_id="s_lrt4k", turn_id="t_lrt", obs_seq=1, step=1, frame=frame)
            events = [ev async for ev in sess.infer(req)]
            actions = [ev.data["action"] for ev in events if ev.kind == "action"]
            assert actions and actions[0]["x"] == 500 and actions[0]["y"] == 500
            await sess.close()
        text = "".join(
            b.get("text", "")
            for b in seen[0]["messages"][1]["content"]
            if b.get("type") == "text"
        )
        assert "Screen size: 1280x720 pixels." in text

    asyncio.run(scenario())


def test_local_omni_adapter_4k_frame_uses_encoded_frame_coordinates():
    async def scenario():
        adapter = LocalOmniAdapter(compact=True, kv_mode="stateful")
        captured = {}

        def fake_generate(**kwargs):
            captured.update(kwargs)
            return ("click 640 360 Save button", 100, 8, 120.0)

        adapter._runtime.generate = fake_generate  # type: ignore[method-assign]
        sess = await adapter.open(SessionConfig(session_id="s_omni4k", mode="realtime", task="Click Save"))
        frame = _frame_4k("s_omni4k")
        await sess.push_frame(frame)
        req = TurnRequest(session_id="s_omni4k", turn_id="t_omni", obs_seq=1, step=1, frame=frame)
        events = [ev async for ev in sess.infer(req)]
        actions = [ev.data["action"] for ev in events if ev.kind == "action"]
        assert actions and actions[0]["x"] == 500 and actions[0]["y"] == 500
        assert captured["screen_size"] == (1280, 720)
        await sess.close()

    asyncio.run(scenario())


def test_local_omni_1080p_working_frame_preserves_4k_geometry():
    """1080P working frames + norm1000 stay resolution-independent on a 4K screen."""
    adapter = LocalOmniAdapter(
        compact=True, kv_mode="stateful", image_max_pixels=2_359_296, max_kv_tokens=8192,
    )
    width = adapter.capabilities().max_frame_width
    assert width == 1920
    assert adapter._runtime.image_max_pixels == 2359296
    assert adapter._runtime.max_kv_tokens >= 8192

    # 1080P and 16:10 desktop frames pass through without upscaling.
    img_1080 = Image.new("RGB", (1920, 1080), (18, 24, 32))
    msg_1080, _ = encode_frame_message(
        img_1080, session_id="s_1080", frame_seq=1, max_width=width, screen_size=(1920, 1080)
    )
    assert (msg_1080["width"], msg_1080["height"]) == (1920, 1080)
    img_1610 = Image.new("RGB", (1920, 1200), (18, 24, 32))
    msg_1610, _ = encode_frame_message(
        img_1610, session_id="s_1610", frame_seq=1, max_width=width, screen_size=(1920, 1200)
    )
    assert (msg_1610["width"], msg_1610["height"]) == (1920, 1200)

    async def scenario():
        img = Image.new("RGB", (3840, 2160), (18, 24, 32))
        msg, _ = encode_frame_message(
            img, session_id="s_omni1080", frame_seq=1, max_width=width, screen_size=(3840, 2160)
        )
        assert (msg["width"], msg["height"]) == (1920, 1080)
        assert (msg["screen_width"], msg["screen_height"]) == (3840, 2160)
        frame = validate_frame_message(msg, expected_session_id="s_omni1080")
        captured = {}

        def fake_generate(**kwargs):
            captured.update(kwargs)
            return ("click 960 540 Save button", 100, 8, 120.0)

        adapter._runtime.generate = fake_generate  # type: ignore[method-assign]
        sess = await adapter.open(SessionConfig(session_id="s_omni1080", mode="realtime", task="Click Save"))
        await sess.push_frame(frame)
        req = TurnRequest(session_id="s_omni1080", turn_id="t_1080", obs_seq=1, step=1, frame=frame)
        events = [ev async for ev in sess.infer(req)]
        actions = [ev.data["action"] for ev in events if ev.kind == "action"]
        assert actions and actions[0]["x"] == 500 and actions[0]["y"] == 500
        assert captured["screen_size"] == (1920, 1080)
        native = action_norm1000_to_pixel(actions[0], 3840, 2160)
        assert abs(native.x - 1920) <= 2 and abs(native.y - 1080) <= 2
        await sess.close()

    asyncio.run(scenario())
