import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest
from aiohttp import web
from PIL import Image

from openskydive.config import Settings
from openskydive.providers.anthropic import AnthropicProvider
from openskydive.providers.base import PlanContext, ProviderError, image_data_url
from openskydive.providers.factory import create_provider
from openskydive.providers.gemini import GeminiProvider, _stream_url
from openskydive.providers.openai_compat import OpenAICompatProvider, _is_local
from openskydive.providers.sse import iter_sse_data


def make_ctx():
    img = Image.new("RGB", (64, 48), (10, 20, 30))
    return PlanContext(task="test task", step=1, screen=img, screen_size=(64, 48))


async def collect(provider, ctx):
    chunks = []
    async for chunk in provider.stream_raw(ctx):
        chunks.append(chunk)
    return "".join(chunks)


@asynccontextmanager
async def local_app(routes):
    app = web.Application()
    for method, path, handler in routes:
        app.router.add_route(method, path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield port
    finally:
        await runner.cleanup()


def test_iter_sse_data_decodes_split_utf8_and_multiline_events():
    async def main():
        payload = 'data: {"text":"你好"}\n\n'.encode("utf-8")
        split_at = payload.index("你".encode("utf-8")) + 1
        parts = [
            payload[:split_at],
            payload[split_at:] + b"data: line1\ndata: line2\n\n",
        ]

        class FakeContent:
            async def iter_any(self):
                for part in parts:
                    yield part

        class FakeResp:
            content = FakeContent()

        out = [item async for item in iter_sse_data(FakeResp())]
        assert out == ['{"text":"你好"}', "line1\nline2"]

    asyncio.run(main())


def test_openai_complete_text_passes_max_tokens():
    async def handler(request: web.Request) -> web.Response:
        body = await request.json()
        assert body["max_tokens"] == 32
        assert "stream" not in body
        return web.json_response({"choices": [{"message": {"content": "ok"}}]})

    async def main():
        async with local_app([("POST", "/v1/chat/completions", handler)]) as port:
            provider = OpenAICompatProvider(model="m", base_url=f"http://127.0.0.1:{port}/v1", api_key="k")
            assert await provider.complete_text("sys", "user", max_tokens=32) == "ok"

    asyncio.run(main())


@pytest.mark.parametrize("local", [True, False])
def test_managed_openai_reuses_http_and_negotiates_stream_options_per_session(local):
    requests = []
    transports = []

    async def handler(request):
        body = await request.json()
        requests.append(body)
        transports.append(request.transport)
        if "stream_options" in body:
            return web.json_response({"error": "unsupported include_usage"}, status=422)
        return web.json_response({"choices": [{"message": {"content": '{"type":"done"}'}}]})

    async def main():
        async with local_app([("POST", "/v1/chat/completions", handler)]) as port:
            url = f"http://127.0.0.1:{port}/v1"
            settings = (
                Settings(provider="mock", tier_mode="L1", l2_format="json", l2_base_url=url, l2_api_key="test")
                if local else Settings(provider="openai", tier_mode="L3", base_url=url, api_key="test")
            )
            provider = create_provider(settings)
            ctx = make_ctx()
            ctx.prev_screen = Image.new("RGB", ctx.screen.size, "green")
            ctx.metadata["audio_wav_b64"] = "YWJj"
            try:
                with patch("openskydive.providers.openai_compat.image_data_url", wraps=image_data_url) as encode:
                    assert await collect(provider, ctx) == '{"type":"done"}'
                    assert encode.call_count == 2  # No second JPEG pass for a 422.
                    assert requests[0]["messages"] == requests[1]["messages"]
                    ctx.metadata.clear()
                    ctx.prev_screen = None
                    assert await collect(provider, ctx) == '{"type":"done"}'
                    assert encode.call_count == 3
                assert ["stream_options" in body for body in requests] == [True, False, False]
                assert len(set(transports)) == 1
                blocks = requests[1]["messages"][1]["content"]
                if local:
                    assert [b["type"] for b in blocks] == ["image_url", "image_url", "input_audio", "text"]
                else:
                    assert all(b["type"] != "input_audio" for b in blocks)
                assert len(requests[2]["messages"][1]["content"]) == 2
                await provider.aclose()
                await provider.aclose()
                assert await collect(provider, ctx) == '{"type":"done"}'
                assert ["stream_options" in body for body in requests[3:]] == [True, False]
                assert len(set(transports)) == 2
            finally:
                await provider.aclose()

    asyncio.run(main())


@pytest.mark.parametrize("partial", [False, True])
def test_failed_stream_options_retry_does_not_disable_usage(partial):
    attempts = []

    async def handler(request):
        attempts.append("stream_options" in await request.json())
        if len(attempts) == 1:
            return web.json_response({"error": "stream_options not supported"}, status=400)
        if len(attempts) == 2:
            if partial:
                return web.Response(
                    text='data: {"choices":[{"delta":{"content":"part"}}]}\n\ndata: {"error":"interrupted"}\n\n',
                    content_type="text/event-stream",
                )
            return web.json_response({"error": "unavailable"}, status=503)
        return web.json_response({"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 5}})

    async def main():
        async with local_app([("POST", "/v1/chat/completions", handler)]) as port:
            settings = Settings(
                provider="openai",
                tier_mode="L3",
                base_url=f"http://127.0.0.1:{port}",
                api_key="test",
                openai_tool_calling=False,
            )
            provider = create_provider(settings)
            try:
                with pytest.raises(ProviderError) as error:
                    await collect(provider, make_ctx())
                if partial:
                    assert "interrupted" in str(error.value)
                else:
                    assert error.value.status == 503
                assert await collect(provider, make_ctx()) == "ok"
                assert provider.last_usage.total_tokens == 5
                assert attempts == [True, False, True]
            finally:
                await provider.aclose()

    asyncio.run(main())


def test_openai_stream_rejects_garbage_only_and_tolerates_bad_usage():
    async def garbage_handler(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b"data: not-json-at-all\n\n")
        await resp.write_eof()
        return resp

    async def usage_handler(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {"choices": [{"delta": {"content": '{"type":"done"}'}}]},
            {"choices": [], "usage": {"prompt_tokens": "bad", "completion_tokens": 2, "total_tokens": 3}},
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        await resp.write_eof()
        return resp

    async def main():
        async with local_app([("POST", "/v1/chat/completions", garbage_handler)]) as port:
            provider = OpenAICompatProvider(model="m", base_url=f"http://127.0.0.1:{port}/v1", api_key="k")
            with pytest.raises(ProviderError, match="empty stream"):
                await collect(provider, make_ctx())
        async with local_app([("POST", "/v1/chat/completions", usage_handler)]) as port:
            provider = OpenAICompatProvider(model="m", base_url=f"http://127.0.0.1:{port}/v1", api_key="k")
            assert await collect(provider, make_ctx()) == '{"type":"done"}'
            assert provider.last_usage.input_tokens == 0
            assert provider.last_usage.output_tokens == 2

    asyncio.run(main())


def test_openai_local_detection_uses_hostname():
    assert _is_local("http://localhost:1234/v1")
    assert _is_local("http://127.0.0.1:1234/v1")
    assert not _is_local("https://localhost.evil.example/v1")
    assert not _is_local("https://api.example.com/localhost/v1")


def test_openai_consume_ignores_malformed_choices():
    async def main():
        provider = OpenAICompatProvider(model="m", base_url="http://127.0.0.1:1/v1", api_key="k")
        out = []
        async for chunk in provider._consume_json_response({"choices": ["bad"]}, stream=True):
            out.append(chunk)
        async for chunk in provider._consume_json_response({"choices": [{"delta": "bad"}]}, stream=True):
            out.append(chunk)
        async for chunk in provider._consume_json_response({"choices": [{"message": "bad"}]}, stream=False):
            out.append(chunk)
        assert out == []

    asyncio.run(main())


def test_gemini_json_array_response_and_error_shape_and_url_quoting():
    async def handler(request: web.Request) -> web.Response:
        return web.json_response(
            [
                {"candidates": [{"content": {"parts": [{"text": "a"}]}}]},
                {
                    "candidates": [{"content": {"parts": [{"text": "b"}]}}],
                    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
                },
            ]
        )

    async def main():
        async with local_app([("POST", "/v1beta/models/gemini-test:streamGenerateContent", handler)]) as port:
            provider = GeminiProvider(model="models/gemini-test", base_url=f"http://127.0.0.1:{port}", api_key="a b&c")
            text = await collect(provider, make_ctx())
            assert text == "ab"
            assert provider.last_usage.input_tokens == 3
            assert provider.last_usage.output_tokens == 2
            assert provider.last_usage.total_tokens == 5

        provider = GeminiProvider(model="m", api_key="k")
        with pytest.raises(ProviderError, match="Gemini error: bad"):
            async for _ in provider._consume({"error": "bad"}):
                pass

    asyncio.run(main())
    url = _stream_url("https://example.invalid", "models/gemini-x", "a b&c")
    assert "/models/gemini-x:streamGenerateContent" in url
    assert "key=a%20b%26c" in url


def test_anthropic_complete_text():
    async def handler(request: web.Request) -> web.Response:
        body = await request.json()
        assert body["max_tokens"] == 64
        assert request.headers["x-api-key"] == "ak"
        return web.json_response({"content": [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]})

    async def main():
        async with local_app([("POST", "/v1/messages", handler)]) as port:
            provider = AnthropicProvider(model="claude-test", base_url=f"http://127.0.0.1:{port}", api_key="ak")
            assert await provider.complete_text("sys", "user", max_tokens=64) == "hello"

    asyncio.run(main())


def test_openai_transcribe_and_server_stt_api(tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    from openskydive.backends.virtual import VirtualRuntime
    from openskydive.providers.openai_compat import transcribe_openai_compat
    from openskydive.server import create_app
    from openskydive.store import Store

    captured: list[dict[str, object]] = []

    async def stt_handler(request: web.Request) -> web.Response:
        reader = await request.multipart()
        fields: dict[str, object] = {"auth": request.headers.get("Authorization", "")}
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "file":
                fields["filename"] = part.filename
                fields["bytes"] = await part.read()
            else:
                fields[part.name] = (await part.text()).strip()
        captured.append(fields)
        return web.json_response({"text": "打开记事本写一段测试"})

    async def main():
        async with local_app([("POST", "/v1/audio/transcriptions", stt_handler)]) as port:
            base = f"http://127.0.0.1:{port}/v1"
            res = await transcribe_openai_compat(
                audio_bytes=b"RIFF....WAVEfmt ",
                base_url=base,
                api_key="stt-secret",
                model="whisper-1",
                language="zh-CN",
            )
            assert res["ok"] is True
            assert res["text"] == "打开记事本写一段测试"
            assert captured[-1]["auth"] == "Bearer stt-secret"
            assert captured[-1]["model"] == "whisper-1"
            assert captured[-1]["language"] == "zh"
            assert captured[-1]["bytes"] == b"RIFF....WAVEfmt "

            settings = Settings(
                provider="openai",
                base_url="https://api.example.invalid/v1",
                api_key="llm-key",
                stt_base_url=base,
                stt_api_key="dedicated-stt-key",
                stt_model="gpt-4o-mini-transcribe",
                voice_lang="zh",
            )
            pub = settings.public_dict()
            assert pub["stt_api_key"] == ""
            assert pub["has_stt_api_key"] is True
            assert pub["effective_stt_model"] == "gpt-4o-mini-transcribe"

            app = create_app(
                runtime=VirtualRuntime(),
                settings=settings,
                store=Store(tmp_path / "stt.db"),
                persist_settings=False,
            )
            async with TestServer(app) as server, TestClient(server) as client:
                resp = await client.post(
                    "/api/audio/transcribe",
                    data=b"RIFFtestWAVE",
                    headers={"Content-Type": "audio/wav"},
                )
                assert resp.status == 200
                payload = await resp.json()
                assert payload["ok"] is True
                assert payload["text"] == "打开记事本写一段测试"
                assert captured[-1]["auth"] == "Bearer dedicated-stt-key"
                assert captured[-1]["model"] == "gpt-4o-mini-transcribe"

    asyncio.run(main())
