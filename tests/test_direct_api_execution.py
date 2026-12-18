"""Exercise provider, parser and dispatcher together using only a local stub and synthetic pixels."""

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult, Runtime
from openskydive.config import Settings
from openskydive.store import Store


class RecordingRuntime(Runtime):
    def __init__(self, size, *, fail=False):
        self._size = size
        self.fail = fail
        self.inputs = []

    @property
    def size(self):
        return self._size

    async def capture(self):
        return Image.new("RGB", self.size, "white" if self.inputs else "black")

    async def execute(self, action, **kwargs):
        self.inputs.append(action)
        return ActionResult(False, "Target unavailable") if self.fail else ActionResult(True, "Delivered")


async def _run(runtime, steps, *, stream=True, batch=False, expected_status="done", on_request=None):
    requests = []

    async def chat(request):
        body = await request.json()
        requests.append(body["messages"])
        if on_request:
            on_request(len(requests))
        proposal = steps if batch else steps[len(requests) - 1:len(requests)]
        proposal = proposal or [{"type": "done", "text": "Checked new frame"}]
        call = {
            "index": 0, "id": f"call_{len(requests)}", "type": "function",
            "function": {"name": "desktop", "arguments": json.dumps({"steps": proposal})},
        }
        event = {"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}
        return web.Response(content_type="text/event-stream", text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    async with TestServer(app) as server:
        settings = Settings(
            provider="openai", base_url=str(server.make_url("/v1")), model="stub", api_key="stub",
            local_fast_commands=False, monitor="off", step_delay_ms=0, stream_actions=stream,
        )
        store = Store(":memory:")
        engine = AgentEngine(settings, runtime, store)
        try:
            result = await asyncio.wait_for(engine.run_task("Interact with the canvas"), timeout=8)
            assert result["status"] == expected_status, result["events"]
            runtime.events = result["events"]
            return requests
        finally:
            await engine.close()
            store.close()


@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)])
@pytest.mark.parametrize("kind", ["click", "drag"])
def test_tool_coordinates_reach_runtime_once_in_native_pixels(size, kind):
    runtime = RecordingRuntime(size)
    step = {"type": kind, "label": "Canvas", "x": 500, "y": 500}
    if kind == "drag":
        step.update(to_x=750, to_y=250)
    asyncio.run(_run(runtime, [step]))
    (action,) = runtime.inputs
    w, h = size
    assert action.type == kind
    assert (action.x, action.y) == pytest.approx((w // 2, h // 2), abs=2)
    if kind == "drag":
        target = (round((w - 1) * 0.75), round((h - 1) * 0.25))
        assert (action.to_x, action.to_y) == pytest.approx(target, abs=2)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("fail", [True, False])
def test_dispatch_checks_new_screen_and_receipt_before_done(stream, fail):
    runtime = RecordingRuntime((960, 540), fail=fail)
    steps = [{"type": "click", "x": 500, "y": 500, "label": "Canvas"}]
    requests = asyncio.run(_run(runtime, steps, stream=stream))
    assert [a.type for a in runtime.inputs] == ["click"]
    assert len(requests) == 2, "The model must see the updated screen before declaring success"
    first, second = requests
    images = [
        [part["image_url"]["url"] for part in messages[-1]["content"] if part["type"] == "image_url"]
        for messages in (first, second)
    ]
    assert images[0] and images[1] and images[0][-1] != images[1][-1]
    if fail:
        assert any("Target unavailable" in str(msg["content"]) for msg in second)


@pytest.mark.parametrize("stream", [True, False])
def test_shortcut_and_type_require_a_new_frame(stream):
    text = {"type": "type", "text": "2048"}
    focus = {"type": "key", "keys": "ctrl+l"}
    launch = {"type": "open_app", "text": "browser"}
    runtime = RecordingRuntime((960, 540))
    requests = asyncio.run(_run(runtime, [launch, focus, text], stream=stream))
    assert len(requests) == 4
    assert [a.type for a in runtime.inputs] == ["open_app", "key", "type"]

    for steps in ([focus, text], [launch, focus, text], [focus, {"type": "done", "text": "Premature"}]):
        runtime = RecordingRuntime((960, 540))
        requests = asyncio.run(_run(runtime, steps, stream=stream, batch=True, expected_status="error"))
        assert not runtime.inputs and len(requests) == 1


def test_focus_change_discards_pending_typing():
    class ChangingWindow(RecordingRuntime):
        window = 1

        def foreground_window_id(self):
            return self.window

    runtime = ChangingWindow((960, 540))

    def change_during_inference(turn):
        if turn == 2:
            runtime.window = 2

    requests = asyncio.run(_run(runtime, [
        {"type": "key", "keys": "ctrl+l"}, {"type": "type", "text": "2048"},
    ], on_request=change_during_inference, expected_status="error"))
    assert [a.type for a in runtime.inputs] == ["key"]
    assert len(requests) == 2
    assert any(e["data"].get("cause") == "foreground_changed" for e in runtime.events if e["type"] == "error")
