"""Local HTTP contract for the Holo visual worker. No weights or devices required."""

from __future__ import annotations

import asyncio
import io
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.cli import _run_gateway, build_parser
from openskydive.config import DIRECT_PROVIDERS, Settings
from openskydive.gateway import build_default_registry
from openskydive.gateway.adapters import SessionConfig, TurnRequest
from openskydive.gateway.continuous import ContinuousInput
from openskydive.gateway.vllm_visual import HoloVllmAdapter
from openskydive.holo_grounding import location_prompt
from openskydive.protocol import FramePacket, ProtocolError

MODEL = "holo-3.1-4b"


def frame(seq=1, color="white"):
    buf = io.BytesIO()
    Image.new("RGB", (96, 60), color).save(buf, "PNG")
    return FramePacket("s", seq, seq, "image/png", 96, 60, 96, 60, buf.getvalue())


async def turn(session, image, **kwargs):
    req = TurnRequest("s", "t", image.frame_seq, 1, image, **kwargs)
    return [event async for event in session.infer(req)]


def completion(text, *, reason="stop", model=MODEL, cached=576, images=1000):
    counts = {"multimodal_tokens": {"image": images}}
    if cached is not None:
        counts["cached_tokens"] = cached
    return web.json_response({
        "model": model, "choices": [{"message": {"content": text}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 3, "prompt_tokens_details": counts},
    })


@asynccontextmanager
async def engine(*answers, model=MODEL, provider="vllm"):
    calls = []
    replies = iter(answers)

    async def models(request):
        assert "Authorization" not in request.headers
        return web.json_response({"data": [{"id": model}]})

    async def generate(request):
        assert "Authorization" not in request.headers
        calls.append(await request.json())
        item = next(replies)
        if callable(item):
            return await item()
        return completion(item) if isinstance(item, str) else item

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", generate)
    async with TestServer(app) as server:
        settings = Settings(provider=provider, base_url=str(server.make_url("/v1")),
                            api_key="unused", l2_base_url="https://unused.invalid/v1")
        adapter, = build_default_registry(settings, sglang_format="holo" if provider == "sglang" else None).adapters
        yield adapter, calls


@pytest.mark.parametrize("provider", ["sglang", "vllm"])
@pytest.mark.parametrize("marker", [True, False])
def test_holo_hints_only_appear_in_the_pinned_policy_and_location_requests(provider, marker):
    async def scenario():
        responses = ['{"x":999,"y":0}'] if marker else ["Click: Print", '{"x":999,"y":0}']
        async with engine(*responses, *responses, provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="Mark Print" if marker else "Click Print"))
            try:
                hints = {"control_hints": [["Button", "Print page", 999, 0]], "control_feedback": "distance"}
                for i, meta in enumerate([hints, {}], 1):
                    events = await turn(session, frame(i), metadata=meta)
                    assert events[0].data["action"]["type"] == ("annotate" if marker else "click")
                    assert len(calls) == i * len(responses)
                    for call in calls[-len(responses):]:
                        message, = call["messages"]
                        prompt = message["content"][1]["text"]
                        assert message["role"] == "user"
                        assert ('"Print page",999,0]' in prompt) == (i == 1)
                        assert ("No input was sent" in prompt) == (i == 1)
            finally:
                await session.close()

    asyncio.run(scenario())


def test_explicit_visual_route_and_native_rejection():
    assert "vllm" not in DIRECT_PROVIDERS
    registry = build_default_registry(Settings(provider="vllm", l2_base_url="http://127.0.0.1:1111/v1"))
    visual, = registry.resolve(mode="realtime", profile="continuous")
    assert registry.resolve(mode="step", profile="step") == [visual]
    assert visual.model == MODEL and visual.url == "http://127.0.0.1:8000/v1"
    caps = visual.capabilities()
    assert caps.live_vision and not caps.incremental_audio and caps.max_frame_width == 1920
    for mode, profile in [("step", "step"), ("realtime", "continuous")]:
        assert not registry.resolve(mode=mode, profile=profile, requirements={"audio": True})
    for url in ("https://example.com/v1", "http://127.0.0.1:8@remote/v1", "http://127.0.0.1:8000/v1?key=1",
                "http://127.0.0.1:70000/v1", "http://localhost:8000/v1"):
        with pytest.raises(ValueError):
            HoloVllmAdapter(url, MODEL)


def test_holo_sglang_is_explicit_visual_only_and_never_uses_a_fallback(monkeypatch):
    settings = Settings(provider="sglang")
    monkeypatch.setenv("OPENSKYDIVE_SGLANG_FORMAT", "compact")
    assert not build_default_registry(settings).resolve(mode="realtime", profile="continuous")
    monkeypatch.setenv("OPENSKYDIVE_SGLANG_FALLBACK_BASE_URL", "https://unused.invalid/v1")
    registry = build_default_registry(settings, sglang_format="holo", include_mock_fallback=True)
    adapter, = registry.adapters
    assert adapter.route == "sglang-holo" and adapter.model == MODEL
    assert adapter.url == "http://127.0.0.1:30000/v1"
    assert registry.resolve(mode="realtime", profile="continuous") == [adapter]
    assert not registry.resolve(mode="realtime", profile="continuous", requirements={"audio": True})
    assert not registry.resolve(mode="step", profile="step", requirements={"audio": True})
    settings.base_url = "https://unused.invalid/v1"
    with pytest.raises(ValueError, match="127.0.0.1"):
        build_default_registry(settings, sglang_format="holo")


@pytest.mark.parametrize("backend", [["vllm"], ["sglang", "--sglang-format", "holo"]])
@pytest.mark.parametrize("options", [
    ["--compact"], ["--adapter", "lora"], ["--kv-mode", "stateful"], ["--stt-backend", "remote"],
    ["--api-key", "private"], ["--l2-base-url", "http://127.0.0.1:9000/v1"],
])
def test_mixed_options_fail_before_opening_a_listener(backend, options, monkeypatch):
    monkeypatch.setattr("openskydive.cli.load_settings", lambda: pytest.fail("loaded dormant credentials"))
    args = build_parser().parse_args(["gateway", "--provider", *backend, *options])
    assert asyncio.run(_run_gateway(args)) == 2


def test_missing_served_model_fails_before_media():
    async def scenario():
        async with engine(model="another-model") as (adapter, calls):
            with pytest.raises(ProtocolError) as exc:
                await adapter.open(SessionConfig("s"))
            assert exc.value.code == "model_unavailable" and not calls
            with pytest.raises(ValueError, match="Start the local vLLM"):
                await asyncio.to_thread(adapter.preload)

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["vllm", "sglang"])
def test_same_image_warmup_is_discarded_and_salt_is_private_to_each_session(provider):
    async def scenario():
        progress = asyncio.Queue()
        cfg = SessionConfig("s", mode="realtime", media=ContinuousInput(False, progress.put))
        async with engine(completion("Click", reason="length"), completion('{"x":4,"y":7}', reason="length"), "Click: Print",
                          '{"x":0,"y":999}', completion("Done", cached=None), "Ask", provider=provider) as (adapter, calls):
            await asyncio.to_thread(adapter.preload)
            probe = calls.pop()
            constraint = "regex" if provider == "sglang" else "structured_outputs"
            assert probe["max_tokens"] == 1 and constraint in probe
            assert ({"regex", "structured_outputs"} & probe.keys()) == {constraint}
            session = await adapter.open(cfg)
            try:
                await session.push_frame(frame())
                event = await asyncio.wait_for(progress.get(), 2)
                assert event["stage"] == "vision" and event["samples"] == 0
                await session.push_frame(frame(2))
                assert len(calls) == 1 and calls[0]["max_tokens"] == 1
                cfg.task = "Click Print"
                events = await turn(session, frame(2))
                assert [event.kind for event in events] == ["action", "usage", "turn_completed"]
                assert events[0].data["action"] == {"type": "click", "label": "Print", "x": 0, "y": 999}
                assert events[1].data["total_tokens"] == 2406
                bind = progress.get_nowait()
                assert bind["frame_seq"] == 2 and bind["cached_tokens"] == 576 and bind["reused"]
                prompts = [call["messages"][0]["content"] for call in calls]
                assert all(p[0]["image_url"]["url"] == "data:image/png;base64," + frame().to_base64()
                           for p in prompts)
                assert prompts[1][1]["text"].startswith(prompts[0][1]["text"])
                assert "Print" not in prompts[0][1]["text"]
                assert prompts[2][1]["text"] == location_prompt("Print")
                assert constraint in calls[1] and all(call["model"] == MODEL for call in calls)
                assert constraint not in calls[2]
                await session.clear_goal()
                cfg.task = "Check status"
                await turn(session, frame(3))
                assert "Print" not in str(calls[-1])
                assert "reused" not in progress.get_nowait()
                assert len({call["cache_salt"] for call in calls}) == 1
                assert calls[0]["cache_salt"] != probe["cache_salt"]
            finally:
                await session.close()
            assert session.http.closed and not session.frames
            step = await adapter.open(SessionConfig("s", task="Check status"))
            try:
                await step.push_frame(frame())
                await turn(step, frame())
                assert len(calls) == 5 and calls[-1]["cache_salt"] != calls[0]["cache_salt"]
            finally:
                await step.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(("answer", "expected"), [
    (lambda: completion('{"x":1,"y":2}', reason="length"), "invalid_action"),
    (lambda: completion('{"x":1000,"y":0}'), "invalid_action"),
    (lambda: completion('{"x":0.5,"y":1}'), "invalid_action"),
    (lambda: completion('{"x":2,"x":1,"y":1}'), "invalid_action"),
    (lambda: completion("PRIVATE MODEL OUTPUT"), "invalid_action"),
    (lambda: completion('{"x":1,"y":2}', model="wrong"), "model_unavailable"),
    (lambda: completion('{"x":1,"y":2}', images=0), "model_unavailable"),
    (lambda: web.Response(status=503, text="PRIVATE SERVER ERROR"), "model_unavailable"),
    (lambda: web.Response(status=307, headers={"Location": "/v1/chat/completions"}), "model_unavailable"),
])
def test_broken_grounding_cannot_dispatch_or_replay(answer, expected):
    async def scenario():
        async with engine(answer()) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="Point out the Print icon"))
            try:
                event, = await turn(session, frame())
                assert event.kind == "error" and event.data["code"] == expected
                assert not event.data["retryable"] and "PRIVATE" not in str(event.data)
                assert len(calls) == 1
            finally:
                await session.close()

    asyncio.run(scenario())


def test_foreground_supersedes_a_blocked_prefetch_without_replacing_pixels():
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def blocked():
            started.set()
            await release.wait()
            return completion("Click", reason="length")

        async with engine(blocked, '{"x":12,"y":36}') as (adapter, calls):
            session = await adapter.open(SessionConfig("s", mode="realtime", task="Point out the Print icon"))
            try:
                await session.push_frame(frame())
                await asyncio.wait_for(started.wait(), 2)
                pinned = frame(2, "black")
                await session.push_frame(pinned)
                events = await asyncio.wait_for(turn(session, pinned), 2)
                assert events[0].data["action"]["type"] == "annotate"
                assert len(calls) == 2 and calls[0]["max_tokens"] == 1
                content = calls[1]["messages"][0]["content"]
                assert content[0]["image_url"]["url"].endswith(pinned.to_base64())
                assert session._worker is None and len(session.frames) == 1
            finally:
                release.set()
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["sglang", "vllm"])
@pytest.mark.parametrize("task", [
    "点击搜索结果的第一条链接。", "打开搜索结果的第一条链接。", "打开右侧的链接", "打开浏览器搜索天气",
    "Click the first search result", "Open the first search result", "Open the selected tab",
    "Open Chrome to search for the weather",
])
def test_descriptions_are_not_exact_launch_names(provider, task):
    async def scenario():
        async with engine("Click: Visible title", '{"x":500,"y":400}', provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task=task))
            try:
                events = await turn(session, frame())
                assert events[0].data["action"]["type"] == "click" and len(calls) == 2
                assert task in calls[0]["messages"][0]["content"][1]["text"]
                assert "Visible title" in calls[1]["messages"][0]["content"][1]["text"]
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("task", ["Open Cal.", 'Open "First Result".', "打开“第一条链接”。"])
def test_ambiguous_launch_does_not_ground_an_unrelated_item(task):
    async def scenario():
        async with engine("Click: Settings") as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task=task))
            try:
                events = await turn(session, frame())
                assert events[0].data["action"]["type"] == "ask" and len(calls) == 1
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["sglang", "vllm"])
@pytest.mark.parametrize("task,expected", [
    ("找一下任务栏的 sublime text 在哪", "annotate"),
    ("搜索框在哪里呢？", "annotate"),
    ("Where is the clock?", "annotate"),
    ("收件箱和发件箱在哪", "ask"),
    ("只用文字告诉我保存按钮在哪", "ask"),
    ("取消标注，保存按钮在哪", "ask"),
])
def test_holo_location_questions_are_read_only(provider, task, expected):
    async def scenario():
        async with engine('{"x":100,"y":966}', provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task=task))
            try:
                events = await turn(session, frame())
                assert events[0].data["action"]["type"] == expected
                assert len(calls) == int(expected == "annotate")
            finally:
                await session.close()

    asyncio.run(scenario())


def test_only_the_user_can_supply_text_and_read_only_is_sticky():
    async def scenario():
        async with engine("Type", "Type", "Type", '{"x":9,"y":33}') as (adapter, calls):
            cfg = SessionConfig("s", task="Open editor and type Hello")
            session = await adapter.open(cfg)
            try:
                first = await turn(session, frame())
                action = first[0].data["action"]
                assert action == {"type": "type", "text": "Hello"}
                assert (await turn(session, frame(2), history=[{"action": action}]))[0].data["action"]["type"] == "ask"
                events = await turn(session, frame(3), user_messages=["Wait for a correction"])
                assert events[0].data["action"]["type"] == "ask"
                await session.clear_goal()
                cfg.metadata = {"read_only": True}
                events = await turn(session, frame(4), metadata={"read_only": False})
                assert events[0].data["action"]["type"] == "ask" and len(calls) == 3
                cfg.metadata["requires_annotation"] = True
                events = await turn(session, frame(5))
                assert events[0].data["action"] == {"type": "annotate", "shape": "circle", "x": 9, "y": 33}
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["vllm", "sglang"])
@pytest.mark.parametrize("operation", ["cancel", "replace", "changed", "shutdown"])
def test_no_stale_or_late_proposal(operation, provider):
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def slow():
            started.set()
            await release.wait()
            return completion('{"x":10,"y":20}')

        async with engine(slow, provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", mode="realtime", task="Point out the Print icon"))
            try:
                if operation == "shutdown":
                    await session.push_frame(frame())
                else:
                    pending = asyncio.create_task(turn(session, frame()))
                await asyncio.wait_for(started.wait(), 2)
                if operation == "shutdown":
                    await asyncio.wait_for(session.close(), 2)
                    assert session.http.closed and not session.frames
                    return
                if operation == "cancel":
                    await session.cancel("t")
                elif operation == "replace":
                    await session.clear_goal()
                else:
                    await session.push_frame(frame(2, "black"))
                release.set()
                results = await pending
                if operation == "changed":
                    assert results[0].data["code"] == "stale_observation"
                else:
                    assert not results
            finally:
                release.set()
                await session.close()

    asyncio.run(scenario())
