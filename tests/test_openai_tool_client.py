"""Tests for Opensky-grade OpenAI-compatible tool calling, open_app launcher, and /api/provider/test."""

from __future__ import annotations

import asyncio
import base64
import json
from io import BytesIO
from typing import Any
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.actions import Action, parse_plans
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.protocol import validate_norm1000_action
from openskydive.providers import openai_compat
from openskydive.providers.base import NormalizedEnvelopeError, PlanContext, Provider, ProviderError
from openskydive.providers.desktop_stream import MAX_ARGUMENT_CHARS, DesktopCall
from openskydive.providers.openai_compat import OpenAICompatProvider, probe_openai_compat
from openskydive.server import create_app
from openskydive.store import Store


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _delta(fragment, *, name="desktop", **kwargs):
    return {"index": 0, "function": {"name": name, "arguments": fragment}, **kwargs}


def _tool_event(delta):
    return _sse({"choices": [{"delta": {"tool_calls": [delta]}}]})


@pytest.mark.parametrize("interrupt", [True, False])
def test_native_tool_commits_only_a_complete_call_and_actual_receipts(interrupt):
    async def scenario():
        requests = []
        release = asyncio.Event()
        prefix_sent = asyncio.Event()

        async def handle_chat(request):
            body = await request.json()
            requests.append(body)
            if len(requests) > 1:
                # Non-streaming JSON from a compatible endpoint still works.
                call = _delta(json.dumps({"steps": [{"type": "done", "text": "Checked"}]}))
                return web.json_response({"choices": [{"message": {"tool_calls": [call]}}]})

            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(_tool_event(_delta('{"ste', name="desk", id="call_first")))
            await resp.write(_tool_event(_delta('ps":[{"type":"key","keys":"ctrl+l"}', name="top")))
            prefix_sent.set()
            await release.wait()
            if not interrupt:
                await resp.write(_tool_event(_delta(']}', name="")))
                await resp.write(_sse({"choices": [], "usage": {"total_tokens": 17}}))
                await resp.write(b"data: [DONE]\n\n")
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        async with TestServer(app) as srv:
            provider = OpenAICompatProvider(
                model="stub", base_url=str(srv.make_url("/v1")), tool_calling=True, reuse_connections=True,
            )
            ctx = PlanContext("在地址栏输入2048", 1, Image.new("RGB", (400, 320)), (400, 320))
            stream = provider.stream_raw(ctx)
            try:
                first = asyncio.create_task(anext(stream))
                await asyncio.wait_for(prefix_sent.wait(), 5)
                assert not first.done()
                if interrupt:
                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await first
                release.set()
                if not interrupt:
                    result = json.loads(await asyncio.wait_for(first, 5))
                    assert result["actions"] == [{"type": "key", "keys": "ctrl+l"}]
                    assert not [chunk async for chunk in stream]
                    assert provider.last_usage.total_tokens == 17
                    ctx.history.append({"describe": "press ctrl+l", "ok": False, "detail": "Wrong focus"})
                ctx.step = 2
                ctx.corrections = ["现在检查当前页面"]
                result = [json.loads(chunk) async for chunk in provider.stream_raw(ctx)]
                assert result[0]["actions"][0]["type"] == "done"
                user = requests[1]["messages"][-1]
                if interrupt:
                    assert all(message["role"] not in ("assistant", "tool") for message in requests[1]["messages"])
                else:
                    assistant, feedback = requests[1]["messages"][-3:-1]
                    call = assistant["tool_calls"][0]
                    assert feedback["tool_call_id"] == call["id"] == "call_first"
                    assert len(json.loads(call["function"]["arguments"])["steps"]) == 1
                    assert "FAILED" in feedback["content"] and "Wrong focus" in feedback["content"]
                assert ctx.task in user["content"][0]["text"]
                assert ctx.corrections[0] in user["content"][0]["text"]
            finally:
                release.set()
                await stream.aclose()
                await provider.aclose()

    asyncio.run(scenario())


def test_single_plan_rejects_a_batch_instead_of_using_the_first_action():
    class Batch(Provider):
        async def stream_raw(self, ctx):
            yield '{"actions":[{"type":"key","keys":"tab"},{"type":"key","keys":"enter"}]}'

    ctx = PlanContext("move focus", 1, Image.new("RGB", (64, 64)), (64, 64))
    with pytest.raises(ProviderError, match="one action"):
        asyncio.run(Batch().plan(ctx))


def test_tool_history_keeps_complete_turns_and_resets_for_vision_only():
    async def scenario():
        requests = []

        async def handle_chat(request):
            messages = (await request.json())["messages"]
            requests.append(messages)
            if len(requests) == 4:
                # A content response consumes two messages instead of a three-message tool turn.
                message = {"content": '{"action":{"type":"key","keys":"Arrow_Up"}}'}
            else:
                call = _delta('{"steps":[{"type":"key","keys":"Arrow_Up"}]}', id=f"call_{len(requests)}")
                message = {"tool_calls": [call]}
            return web.json_response({"choices": [{"message": message}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        async with TestServer(app) as srv:
            provider = OpenAICompatProvider(model="stub", base_url=str(srv.make_url("/v1")), tool_calling=True)
            ctx = PlanContext("move up", 1, Image.new("RGB", (64, 64)), (64, 64),
                              metadata={"active_window": "Private title"})
            try:
                for step in range(1, 12):
                    ctx.step = step
                    ctx.metadata["vision_only"] = step == 11
                    assert (await provider.plan(ctx)).action.keys == "up"
                    messages = requests[-1]
                    assert len(messages) <= 20 and messages[0]["role"] == "system"
                    assert messages[1]["role"] == messages[-1]["role"] == "user"
                    for i, msg in enumerate(messages):
                        if msg.get("tool_calls"):
                            assert messages[i + 1]["tool_call_id"] == msg["tool_calls"][0]["id"]
                        elif msg["role"] == "tool":
                            assert messages[i - 1]["tool_calls"][0]["id"] == msg["tool_call_id"]
                assert "Private title" in json.dumps(requests[-2])
                assert len(requests[-1]) == 2 and "Private title" not in json.dumps(requests[-1])
            finally:
                await provider.aclose()

    asyncio.run(scenario())


def test_desktop_call_handles_every_boundary_in_escaped_json_once():
    literal = 'A }"}\\], "steps":[{"type":"key","keys":"enter"}] 你好'
    steps = [{"type": "type", "text": literal}]
    args = json.dumps({"message": literal, "steps": steps})
    call = DesktopCall(vision_only=False)
    call.feed([_delta(None, type="function")])
    for ch in args:
        assert call.feed([_delta(ch, name=None, type=None)]) is None
    assert call.finish() == {"steps": steps, "message": literal}


@pytest.mark.parametrize("arguments", [
    '{"x":{"steps":[{"type":"done"}]}}',
    '{"message":"steps","nested":[{"type":"done"}]}',
    '{"steps":[{"type":"key","keys":"enter","type":"done"}]}',
    '{"steps":[{"type":"done"}],"steps":[{"type":"done"}]}',
    '{"steps":[{"type":"type","text":{"type":"done"}}]}',
    '{"steps":[{"type":"click","x":true,"y":1}]}',
    '{"steps":[{"type":"click","x":-1,"y":1}]}',
    '{"steps":[{"type":"click","x":0,"y":1001}]}',
    '{"steps":[{"type":"bogus"}]}',
    '{"steps":[{"type":"key"}]}',
    json.dumps({"steps": [{"type": "open_app", "text": "x" * 501}]}),
    '{"steps":[{"type":"done"}',
    '{"steps":[{"type":"done"}]}junk',
    '{"steps":[]}',
    json.dumps({"steps": [{"type": "key", "keys": "tab"}] * 2}),
])
def test_desktop_call_rejects_invalid_arguments(arguments):
    with pytest.raises(ProviderError):
        call = DesktopCall(vision_only=False)
        call.feed([_delta(arguments)])
        call.finish()


def test_desktop_call_rejects_ambiguous_calls_or_out_of_scope_actions():
    valid = '{"steps":[{"type":"done"}]}'
    for calls in (
        [_delta(valid, name="send")],
        [_delta(valid, index=1)],
        [_delta(valid), _delta(valid)],
        [_delta('{"steps":[{"type":"open_app","text":"Notes"}]}')],
        [_delta('{"steps":[{"type":"done"},{"type":"done"}]}')],
        [_delta(" " * (MAX_ARGUMENT_CHARS + 1))],
    ):
        with pytest.raises(ProviderError):
            call = DesktopCall(vision_only=True)
            call.feed(calls)
            call.finish()
    call = DesktopCall(vision_only=False)
    call.feed([_delta(valid, name="desk")])
    with pytest.raises(ProviderError):
        call.feed([_delta("", name="other")])


def test_native_tool_malformed_later_event_never_releases_prefix():
    async def scenario():
        requests = []

        async def handle_chat(request):
            requests.append(await request.json())
            if "stream_options" in requests[-1]:
                return web.json_response({"error": "stream_options unsupported"}, status=422)
            prefix = _tool_event(_delta('{"steps":[{"type":"key","keys":"ctrl+l"},'))
            damaged = b'data: {"choices":\n\n'
            suffix = _tool_event(_delta('{"type":"key","keys":"enter"}]}', name=""))
            return web.Response(content_type="text/event-stream", body=prefix + damaged + suffix)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        async with TestServer(app) as srv:
            provider = OpenAICompatProvider(model="stub", base_url=str(srv.make_url("/v1")), tool_calling=True)
            ctx = PlanContext("Focus", 1, Image.new("RGB", (400, 320)), (400, 320))
            try:
                stream = provider.stream_raw(ctx)
                with pytest.raises(ProviderError, match="Invalid JSON"):
                    await anext(stream)
                assert len(requests) == 2
                assert all("tools" in body for body in requests)
            finally:
                await provider.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("json_format", ["normalized", "norm1000"])
@pytest.mark.parametrize("suffix", [
    b"",
    b'data: {"choices":\n\ndata: [DONE]\n\n',
    _sse({"choices": [{"delta": {}, "finish_reason": "length"}]}),
    _sse({"choices": [{"delta": {"tool_calls": [_delta("{}")]}}]}) + b"data: [DONE]\n\n",
])
def test_normalized_response_rejects_a_valid_action_in_an_incomplete_stream(json_format, suffix):
    async def scenario():
        async def handle(request):
            result = '{"action":{"type":"key","keys":"tab"}}'
            prefix = _sse({"choices": [{"delta": {"content": result}}]})
            return web.Response(content_type="text/event-stream", body=prefix + suffix)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle)
        async with TestServer(app) as srv:
            provider = OpenAICompatProvider(model="stub", base_url=str(srv.make_url("/v1")), json_format=json_format)
            ctx = PlanContext("Focus", 1, Image.new("RGB", (64, 64)), (64, 64))
            try:
                with pytest.raises(ProviderError):
                    await anext(provider.stream_raw(ctx))
            finally:
                await provider.aclose()

    asyncio.run(scenario())


def test_openai_tool_calling_multiturn_norm1000_and_image_pruning(tmp_path):
    """Verify native desktop tool calling, [0,1000]->4K scaling, multi-turn history, and old-image pruning."""

    async def scenario():
        recorded: list[dict[str, Any]] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            recorded.append(body)
            turn = len(recorded)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            if turn == 1:
                args = json.dumps(
                    {
                        "thought": "Legacy optional field.",
                        "message": "Checking center",
                        "steps": [
                            {"type": "click", "x": 500, "y": 500, "label": "Center"},
                        ],
                    }
                )
                # Stream tool_calls in two chunks just like OpenAI/OpenRouter SSE.
                await resp.write(
                    _sse(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_step1",
                                                "type": "function",
                                                "function": {"name": "desktop", "arguments": args[:30]},
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    )
                )
                await resp.write(
                    _sse(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {"arguments": args[30:]},
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    )
                )
                await resp.write(_sse({"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 35, "total_tokens": 535}}))
            else:
                # Turn 2: plain text completion (no tool_calls) -> wrapped as done action.
                await resp.write(_sse({"choices": [{"index": 0, "delta": {"content": "All set! Notes is open."}}]}))
                await resp.write(_sse({"choices": [], "usage": {"prompt_tokens": 420, "completion_tokens": 12, "total_tokens": 432}}))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as srv:
            provider = OpenAICompatProvider(
                model="gpt-4.1",
                base_url=str(srv.make_url("/v1")),
                api_key="test-key",
                reuse_connections=True,
                tool_calling=True,
            )
            img = Image.new("RGB", (3840, 2160), (20, 24, 30))

            # Turn 1
            ctx1 = PlanContext(
                task="Click center of the open notes window",
                step=1,
                screen=img,
                screen_size=(3840, 2160),
                metadata={"mode": "real", "active_window": "Desktop"},
            )
            raw1 = "".join([c async for c in provider.stream_raw(ctx1)])
            image_url = recorded[0]["messages"][-1]["content"][-1]["image_url"]["url"]
            assert Image.open(BytesIO(base64.b64decode(image_url.split(",")[1]))).size == (1440, 810)
            assert ctx1.response_frame_size == ctx1.screen_size
            plan, = parse_plans(raw1, *ctx1.response_frame_size)
            assert plan.action.type == "click"
            assert (plan.action.x, plan.action.y) == (1920, 1080)
            assert recorded[0]["tools"][0]["function"]["name"] == "desktop"
            assert "thought" not in recorded[0]["tools"][0]["function"]["parameters"]["properties"]
            assert provider.last_usage.total_tokens == 535

            # Turn 2: verify tool result is sent and Turn 1's base64 image was pruned!
            ctx2 = PlanContext(
                task="Click center of the open notes window",
                step=2,
                screen=img,
                screen_size=(3840, 2160),
                history=[
                    {"describe": "click (1920, 1080)", "ok": True, "detail": "Clicked"},
                ],
                metadata={"mode": "real", "active_window": "Notes"},
            )
            raw2 = "".join([c async for c in provider.stream_raw(ctx2)])
            plans2 = parse_plans(raw2, 3840, 2160)
            assert len(plans2) == 1
            assert plans2[0].action.type == "done"
            assert "All set!" in (plans2[0].action.text or "")

            msgs2 = recorded[1]["messages"]
            # [system, user1(pruned), assistant1(tool_call), tool1(result), user2(with image)]
            assert [m["role"] for m in msgs2] == ["system", "user", "assistant", "tool", "user"]
            assert not any(p.get("type") == "image_url" for p in msgs2[1]["content"])
            assert any(p.get("type") == "image_url" for p in msgs2[4]["content"])
            assert "Active window: Notes" in msgs2[4]["content"][0]["text"]
            assert "Task: Click center of the open notes window" in msgs2[4]["content"][0]["text"]
            assert "Clicked" in msgs2[3]["content"]
            assert provider.last_usage.total_tokens == 432
            await provider.aclose()

    asyncio.run(scenario())


def test_openai_tool_calling_400_falls_back_to_json_prompt():
    """If a custom OpenAI-compatible proxy rejects tools with HTTP 400, auto-fallback to JSON text."""

    async def scenario():
        calls = 0

        async def handle_chat(request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            body = await request.json()
            if "tools" in body:
                return web.json_response({"error": {"message": "tools parameter is not supported"}}, status=400)
            return web.json_response(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({"thought": "fallback", "action": {"type": "done", "text": "fallback ok"}})
                            }
                        }
                    ]
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as srv:
            provider = OpenAICompatProvider(
                model="custom-vlm",
                base_url=str(srv.make_url("/v1")),
                api_key="k",
                tool_calling=True,
            )
            ctx = PlanContext(task="test", step=1, screen=Image.new("RGB", (640, 400)), screen_size=(640, 400))
            raw = "".join([c async for c in provider.stream_raw(ctx)])
            plans = parse_plans(raw, 640, 400)
            assert calls == 2
            assert plans[0].action.type == "done"
            assert plans[0].action.text == "fallback ok"
            await provider.aclose()

    asyncio.run(scenario())


def test_open_app_canonical_validation_and_virtual_execution(tmp_path):
    norm = validate_norm1000_action({"type": "open_app", "text": "sublime text"})
    assert norm == {"type": "open_app", "text": "sublime text"}

    async def scenario():
        rt = VirtualRuntime()
        from openskydive.backends.virtual import APP_TITLES

        for app, title in [*APP_TITLES.items(), ("notes", "Notepad")]:
            res = await rt.execute(Action(type="open_app", text=title))
            assert res.ok
            assert rt.desktop.active_app == app
        rt.close()

    asyncio.run(scenario())


def test_probe_openai_compat_and_server_endpoint(tmp_path):
    async def scenario():
        async def handle_models(request: web.Request) -> web.Response:
            if request.headers.get("Authorization") != "Bearer good-key":
                return web.json_response({"error": "bad key"}, status=401)
            return web.json_response({"data": [{"id": "gpt-4.1"}, {"id": "claude-sonnet-4"}]})

        mock_api = web.Application()
        mock_api.router.add_get("/v1/models", handle_models)

        async with TestServer(mock_api) as api_srv:
            base = str(api_srv.make_url("/v1"))
            bad = await probe_openai_compat(base_url=base, api_key="wrong")
            assert bad["ok"] is False and bad["status"] == 401

            good = await probe_openai_compat(base_url=base, api_key="good-key")
            assert good["ok"] is True
            assert good["models"] == ["claude-sonnet-4", "gpt-4.1"]

            # Test daemon /api/provider/test endpoint end-to-end.
            rt = VirtualRuntime()
            store = Store(tmp_path / "srv.db")
            daemon_app = create_app(Settings(provider="openai"), runtime=rt, store=store, persist_settings=False)
            async with TestServer(daemon_app) as d_srv:
                import aiohttp

                async with aiohttp.ClientSession() as http:
                    async with http.post(
                        str(d_srv.make_url("/api/provider/test")),
                        json={"base_url": base, "api_key": "good-key"},
                    ) as resp:
                        assert resp.status == 200
                        data = await resp.json()
                        assert data["ok"] is True
                        assert "gpt-4.1" in data["models"]
            rt.close()
            store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [True, False])
def test_official_flash_uses_only_one_valid_call_and_discards_narration(monkeypatch, stream):
    async def run():
        requests = []
        prose = "我会检查当前按钮。"
        action = {"type": "click", "x": 500, "y": 1000, "label": "Save"}
        args = json.dumps({"steps": [action]})

        async def handle(request):
            requests.append(await request.json())
            if len(requests) > 1:
                return web.json_response({"choices": [{"message": {"content": "Done"}, "finish_reason": "stop"}]})
            if stream:
                events = [
                    _sse({"choices": [{"delta": {"content": piece}}]}) for piece in [prose[:2], prose[2:]]
                ] + [
                    _tool_event(_delta(args[:20], id="call_1")),
                    _tool_event(_delta(args[20:], name="")),
                    _sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
                    _sse({"choices": [], "usage": {"total_tokens": 18}}), b"data: [DONE]\n\n",
                ]
                return web.Response(content_type="text/event-stream", body=b"".join(events))
            message = {"content": [{"type": "text", "text": prose}], "tool_calls": [_delta(args, id="call_1")]}
            return web.json_response({"choices": [{"message": message, "finish_reason": "tool_calls"}],
                                      "usage": {"total_tokens": 18}})

        app = web.Application()
        app.router.add_post("/fixture", handle)
        async with TestServer(app) as http:
            monkeypatch.setattr(openai_compat, "_chat_url", lambda _: str(http.make_url("/fixture")))
            p = OpenAICompatProvider(model="deepseek-flash", base_url="https://api.deepseek.com/v1",
                                     tool_calling=True, api_key="test", reuse_connections=True)
            ctx = PlanContext("Click Save", 1, Image.new("RGB", (400, 320)), (400, 320))
            try:
                result = [json.loads(chunk) async for chunk in p.stream_raw(ctx)]
                assert len(requests) == 1 and p.last_usage.total_tokens == 18
                assert len(result) == 1 and result[0]["actions"] == [{**action, "x": 200, "y": 319}]
                assert result[0]["message"] == "" and prose not in repr(result)
                assert requests[0]["thinking"] == {"type": "disabled"}
                ctx.step += 1
                ctx.history.append({"action": action, "ok": True, "detail": "dispatched"})
                assert len([chunk async for chunk in p.stream_raw(ctx)]) == 1
                assert len(requests) == 2 and prose not in repr(requests[1])
                assistant = next(item for item in requests[1]["messages"] if item["role"] == "assistant")
                assert assistant["content"] is None and assistant["tool_calls"][0]["id"] == "call_1"
            finally:
                await p.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("case", [
    "other_model", "custom_url", "http", "batch", "malformed", "two_calls", "bad_coord",
    "refusal", "incomplete", "restricted", "structured", "finish_stop", "large", "code_fence",
])
def test_narrated_tool_never_relaxes_call_or_destination_validation(monkeypatch, case):
    async def run():
        action = {"type": "click", "x": 1001 if case == "bad_coord" else 200, "y": 1}
        args = json.dumps({"steps": [action] * (2 if case == "batch" else 1)})
        call = _delta(args[:-1] if case == "malformed" else args, id="call_a")
        content = {"structured": 'Other {"action":{"type":"done","text":"ok"}}',
                   "large": "x" * 1025, "code_fence": "```desktop\nkey(enter)\n```"}.get(case, "Opening")
        message = {"content": content, "tool_calls": [call] * (2 if case == "two_calls" else 1)}
        if case == "refusal":
            message["refusal"] = "rejected"
        reason = {"incomplete": "length", "finish_stop": "stop"}.get(case, "tool_calls")

        async def handle(request):
            return web.json_response({"choices": [{"message": message, "finish_reason": reason}]})

        app = web.Application()
        app.router.add_post("/fixture", handle)
        async with TestServer(app) as http:
            monkeypatch.setattr(openai_compat, "_chat_url", lambda _: str(http.make_url("/fixture")))
            base = {"http": "http://api.deepseek.com", "custom_url": "https://api.deepseek.com/other"}.get(
                case, "https://api.deepseek.com")
            p = OpenAICompatProvider(model="stub" if case == "other_model" else "deepseek-flash",
                                     base_url=base, tool_calling=True, api_key="test")
            ctx = PlanContext("Click", 1, Image.new("RGB", (64, 64)), (64, 64))
            if case == "restricted":
                ctx.metadata["read_only"] = True
            try:
                with pytest.raises(ProviderError) as error:
                    async for _ in p.stream_raw(ctx):
                        pytest.fail("Released an invalid call")
                assert isinstance(error.value, NormalizedEnvelopeError) == (
                    case in {"structured", "finish_stop", "large", "code_fence"})
                assert not p._last_tool_call_id and all(m["role"] == "system" for m in p._conv_messages)
            finally:
                await p.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("recover", [True, False])
@pytest.mark.parametrize("failure", ["mixed", "extra_fields"])
def test_ambiguous_flash_response_gets_one_fresh_turn_and_never_replays_input(monkeypatch, recover, failure):
    async def run():
        requests = []
        step = {"type": "key", "keys": "enter"}
        if failure == "extra_fields":
            step["x"] = 500
        wrong = json.dumps({"steps": [step]})
        right = json.dumps({"steps": [{"type": "key", "keys": "ctrl+l"}]})

        async def handle(request):
            requests.append(await request.json())
            if recover and len(requests) == 3:
                return web.json_response({"choices": [{"message": {"content": "Done"}, "finish_reason": "stop"}]})
            retry = recover and len(requests) == 2
            extra = '{"action":{"type":"key","keys":"tab"}}' if failure == "mixed" else None
            message = {"content": "Focusing" if retry else extra,
                       "tool_calls": [_delta(right if retry else wrong, id=f"call_{len(requests)}")]}
            return web.json_response({"choices": [{"message": message, "finish_reason": "tool_calls"}]})

        app = web.Application()
        app.router.add_post("/fixture", handle)
        async with TestServer(app) as http:
            monkeypatch.setattr(openai_compat, "_chat_url", lambda _: str(http.make_url("/fixture")))
            cfg = Settings(provider="deepseek", model="deepseek-flash", base_url="https://api.deepseek.com/v1",
                           api_key="test", openai_tool_calling=True, monitor="off", tier_mode="L3",
                           vision_only=True, max_steps=5, step_delay_ms=0)
            rt, store = VirtualRuntime(), Store(":memory:")
            rt.execute = AsyncMock(return_value=ActionResult())
            engine = AgentEngine(cfg, rt, store)
            try:
                result = await asyncio.wait_for(engine.run_task("Focus the address bar"), 8)
                assert result["status"] == ("done" if recover else "error"), [
                    e["data"] for e in result["events"] if e["type"] == "error"]
                assert len(requests) == (3 if recover else 2)
                assert "rejected before execution" in repr(requests[1]) and "call_1" not in repr(requests[1])
                assert len([event for event in result["events"] if event["type"] == "reobserve"]) == 1
                assert rt.execute.await_count == int(recover)
                if recover:
                    assert rt.execute.await_args.args[0].keys.lower() == "ctrl+l"
            finally:
                await engine.close()
                rt.close()
                store.close()

    asyncio.run(run())
