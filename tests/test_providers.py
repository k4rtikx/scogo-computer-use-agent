import asyncio
import json

from aiohttp import web
from PIL import Image

from openskydive.providers.anthropic import AnthropicProvider
from openskydive.providers.base import PlanContext, ProviderError
from openskydive.providers.gemini import GeminiProvider
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.providers.sse import iter_sse_data


def make_ctx():
    img = Image.new("RGB", (64, 48), (10, 20, 30))
    return PlanContext(task="test task", step=1, screen=img, screen_size=(64, 48))


async def collect(provider, ctx):
    chunks = []
    async for chunk in provider.stream_raw(ctx):
        chunks.append(chunk)
    return "".join(chunks)


def test_openai_compatible_streaming_and_retry(tmp_path=None):
    calls = {"n": 0}

    async def handler(request: web.Request) -> web.StreamResponse:
        calls["n"] += 1
        body = await request.json()
        assert request.headers["Authorization"] == "Bearer test-key"
        assert body["model"] == "vision-test"
        assert body["messages"][0]["role"] == "system"
        image_url = body["messages"][1]["content"][1]["image_url"]["url"]
        assert image_url.startswith("data:image/jpeg;base64,")
        if calls["n"] == 1:
            return web.json_response({"error": {"message": "stream_options not supported"}}, status=400)
        if calls["n"] == 2:
            assert "stream_options" not in body  # retried after the 400
        else:
            assert body["stream_options"]["include_usage"] is True
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {"choices": [{"delta": {"content": '{"thought":"t","action":'}}]},
            {"choices": [{"delta": {"content": '{"type":"done","text":"ok"}}'}}]},
            {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}},
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def main():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            provider = OpenAICompatProvider(model="vision-test", base_url=f"http://127.0.0.1:{port}/v1", api_key="test-key")
            text = await collect(provider, make_ctx())
            assert text == '{"thought":"t","action":{"type":"done","text":"ok"}}'
            assert calls["n"] == 2
            assert provider.last_usage.input_tokens == 11
            assert provider.last_usage.output_tokens == 7
            assert provider.last_usage.total_tokens == 18
            plan = await provider.plan(make_ctx())
            assert plan.action.type == "done"
        finally:
            await runner.cleanup()

    asyncio.run(main())


def test_openai_compatible_missing_key_and_complete_text():
    provider = OpenAICompatProvider(model="m", base_url="https://example.invalid/v1", api_key="")
    try:
        asyncio.run(collect(provider, make_ctx()))
        raise AssertionError("expected ProviderError")
    except ProviderError as exc:
        assert "API key" in str(exc)

    async def handler(request: web.Request) -> web.Response:
        body = await request.json()
        assert "stream" not in body
        return web.json_response({"choices": [{"message": {"content": '{"decision":"confirm"}'}}]})

    async def main():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            provider = OpenAICompatProvider(model="m", base_url=f"http://127.0.0.1:{port}/v1", api_key="k")
            out = await provider.complete_text("sys", "user")
            assert json.loads(out)["decision"] == "confirm"
        finally:
            await runner.cleanup()

    asyncio.run(main())


def test_anthropic_streaming():
    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        assert request.headers["x-api-key"] == "ak"
        assert body["model"] == "claude-test"
        assert body["messages"][0]["content"][0]["type"] == "image"
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {"type": "message_start", "message": {"usage": {"input_tokens": 20}}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hel"}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "lo"}},
            {"type": "message_delta", "usage": {"output_tokens": 5}},
        ]
        for ev in events:
            await resp.write(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode())
        await resp.write_eof()
        return resp

    async def main():
        app = web.Application()
        app.router.add_post("/v1/messages", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            provider = AnthropicProvider(model="claude-test", base_url=f"http://127.0.0.1:{port}", api_key="ak")
            text = await collect(provider, make_ctx())
            assert text == "hello"
            assert provider.last_usage.input_tokens == 20
            assert provider.last_usage.output_tokens == 5
        finally:
            await runner.cleanup()

    asyncio.run(main())


def test_gemini_streaming():
    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        assert request.query["key"] == "gk"
        assert body["contents"][0]["parts"][0]["inlineData"]["mimeType"] == "image/jpeg"
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {"candidates": [{"content": {"parts": [{"text": "par"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "ts"}]}}], "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4, "totalTokenCount": 13}},
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        await resp.write_eof()
        return resp

    async def main():
        app = web.Application()
        app.router.add_post("/v1beta/models/gemini-test:streamGenerateContent", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            provider = GeminiProvider(model="gemini-test", base_url=f"http://127.0.0.1:{port}", api_key="gk")
            text = await collect(provider, make_ctx())
            assert text == "parts"
            assert provider.last_usage.total_tokens == 13
        finally:
            await runner.cleanup()

    asyncio.run(main())


def test_iter_sse_data_handles_split_lines():
    async def main():
        class FakeContent:
            def __init__(self):
                self.parts = [b"data: one\n", b"\ndata: tw", b"o\n\ndata: [DONE]\n\n"]

            async def iter_any(self):
                for p in self.parts:
                    yield p

        class FakeResp:
            content = FakeContent()

        out = [d async for d in iter_sse_data(FakeResp())]
        assert out == ["one", "two", "[DONE]"]

    asyncio.run(main())

def test_native_realtime_factory_uses_ws_base_url():
    from openskydive.config import Settings
    from openskydive.gateway.adapters import build_default_registry

    reg = build_default_registry(
        Settings(
            provider="gemini",
            api_key="test-key",
            model="gemini-2.5-flash",
            base_url="ws://127.0.0.1:9999/ws",
        )
    )
    adapter = reg.resolve(mode="realtime", profile="realtime")[0]
    s = adapter._factory(type("Cfg", (), {"task": "t", "instructions": ""})())
    assert s.url == "ws://127.0.0.1:9999/ws"

    oa = build_default_registry(
        Settings(
            provider="openai",
            api_key="test-key",
            model="gpt-realtime",
            base_url="ws://127.0.0.1:9998/realtime",
        )
    ).resolve(mode="realtime", profile="realtime")[0]
    osess = oa._factory(type("Cfg", (), {"task": "t", "instructions": ""})())
    assert osess.url == "ws://127.0.0.1:9998/realtime"
