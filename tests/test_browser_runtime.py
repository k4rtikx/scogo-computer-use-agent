"""Run without a browser, network, OS input or Playwright installed."""

import asyncio
from types import SimpleNamespace

import pytest
from PIL import Image

from openskydive import cli
from openskydive.actions import Action
from openskydive.backends.base import close_runtime, encode_jpeg
from openskydive.backends.browser import BrowserRuntime, LatestFrame, browser_key, origin, viewport
from openskydive.config import Settings


def test_url_and_viewport():
    assert origin("HTTPS://Example.com/a?q=search#top") == ("https", "example.com", 443)
    assert origin("http://[::1]:8080/") == ("http", "::1", 8080)
    assert viewport("1024X768") == (1024, 768)
    for bad in ["", "1024", "x900", "100x100", "99999x888", "900x800x100"]:
        with pytest.raises(ValueError):
            viewport(bad)


@pytest.mark.parametrize("url", [
    "file:///a", "http:///a", "data:text/plain,hi", "ftp://example.org/",
    "http://a@b", "https://localhost:99999", "http://a\\b", "https://a b",
])
def test_browser_rejects_non_web_or_ambiguous_urls(url):
    with pytest.raises(ValueError):
        BrowserRuntime(url)


def test_keys_are_confined_to_the_page():
    assert browser_key("left") == browser_key("ArrowLeft") == "ArrowLeft"
    assert browser_key("CTRL+Shift+end") == "Control+Shift+End"
    assert browser_key("tab") == "Tab"
    for keys in ("Shift", "ctrl+v", "Alt+F4", "Meta+X", "a+b", "ctrl+ctrl+a", ""):
        with pytest.raises(ValueError):
            browser_key(keys)


def test_browser_is_explicit_and_cannot_fall_back_to_real_desktop():
    parser = cli.build_parser()
    settings = Settings()
    args = parser.parse_args(["run", "scroll", "--browser", "https://example.org/",
                              "--viewport", "800x600", "--gateway-url", "127.0.0.1:9999",
                              "--realtime", "--max-steps", "13"])
    cli._client_overrides(args, settings)
    assert settings.gateway_url == "ws://127.0.0.1:9999/gateway/v1/ws"
    assert settings.max_steps == 13 and settings.realtime and settings.temporal_context
    args.demo = True
    cli._client_overrides(args, settings)
    assert not settings.gateway_url
    with pytest.raises(ValueError, match="virtual"):
        asyncio.run(cli._runtime_for(args, settings, "real"))


def test_stream_readers_get_the_latest_frame_only():
    async def exercise():
        bus = LatestFrame()
        readers = [asyncio.create_task(bus.next(0, 1)) for _ in range(2)]
        await asyncio.sleep(0)
        for i in range(10):
            bus.put(bytes([i]))
        results = await asyncio.gather(*readers)
        assert all(f.seq == 10 and f.jpeg == bytes([9]) for f in results)
        with pytest.raises(asyncio.TimeoutError):
            await bus.next(10, .002)
    asyncio.run(exercise())


def test_actions_wait_for_fresh_pixels_and_never_control_the_host():
    async def exercise():
        rt = BrowserRuntime("https://example.org/", (400, 500))
        sent = []
        first = encode_jpeg(Image.new("RGB", rt.size, "black"))
        second = encode_jpeg(Image.new("RGB", rt.size, "white"))

        async def press(key):
            sent.append(key)
            asyncio.get_running_loop().call_soon(rt.frames.put, second)

        rt._page = SimpleNamespace(
            is_closed=lambda: False, url="https://example.org/app", keyboard=SimpleNamespace(press=press),
        )
        rt.frames.put(first)
        a = await rt.capture()
        a.putpixel((0, 0), (255, 0, 0))
        assert (await rt.capture()).getpixel((0, 0)) == (0, 0, 0)
        assert not (await rt.execute(Action(type="open_app", text="Calculator"))).ok
        assert not (await rt.execute(Action(type="click", x=400, y=2))).ok
        assert (await rt.execute(Action(type="key", keys="Enter"))).ok
        assert rt.metadata()["frame_seq"] == 2
        assert (await rt.capture()).getpixel((0, 0)) == (255, 255, 255)
        rt._page.url = "https://other.example.org"
        with pytest.raises(RuntimeError, match="origin"):
            await rt.capture()
        with pytest.raises(RuntimeError, match="origin"):
            await rt.execute(Action(type="key", keys="Down"))
        assert sent == ["Enter"]
        await close_runtime(rt)
        assert rt._page is None and rt.frames.current is None
    asyncio.run(exercise())
