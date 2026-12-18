"""Device-independent contract tests for the Qwen3.5 visual stream."""

from __future__ import annotations

import asyncio
import io
import threading

import pytest
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.cli import build_parser
from openskydive.config import Settings
from openskydive.gateway import build_default_registry, create_gateway_app
from openskydive.gateway.adapters import AdapterRegistry, SessionConfig, TurnRequest
from openskydive.gateway.lora import local_lora, validate_weights
from openskydive.gateway.qwen_policy import action_words, choose_action
from openskydive.gateway.qwen_stream import QwenStreamAdapter
from openskydive.gateway.qwen_stream_model import PromptCache, VisualBlock
from openskydive.gateway.stt import GatewaySTT
from openskydive.protocol import FramePacket, validate_norm1000_action
from openskydive.store import Store


class FakeModel:
    def __init__(self):
        self.encoded = []
        self.tokens = []
        self.prompts = []
        self.point_prompts = []
        self.intent = None
        self.started = threading.Event()
        self.resume = threading.Event()
        self.pause = ""

    def wait(self, where):
        if self.pause == where:
            self.started.set()
            assert self.resume.wait(5)

    def encode(self, image, cache):
        color = image.getpixel((0, 0))[0]
        self.encoded.append(color)
        self.wait("encode")
        return VisualBlock(None, [color], image.resize((96, 60)).tobytes())

    def scores(self, block, cache, prompt):
        self.tokens.append(block.features[0])
        self.prompts.append(prompt)
        self.wait("scores")
        intent = self.intent or ("Left" if block.features[0] < 128 else "Right")
        return {"Left": 1, "Right": 2, "Ask": -1, "Done": -1, intent: 8}, 10

    def point(self, block, target, *, observation=""):
        assert block.features == [self.tokens[-1]]
        self.point_prompts.append((target, observation))
        return (450, 200), 24, 9


def adapter(model):
    return QwenStreamAdapter("test", model_factory=lambda *args, **kwargs: model)


def frame(i, value=10, sid="s"):
    buffer = io.BytesIO()
    Image.new("RGB", (96, 60), (value, 20, 40)).save(buffer, "PNG")
    return FramePacket(sid, i, i, "image/png", 96, 60, 96, 60, buffer.getvalue())


def turn(f, **kwargs):
    return TurnRequest(f.session_id, f"t{f.frame_seq}", f.frame_seq, f.frame_seq, f, **kwargs)


async def collect(session, req):
    return [e async for e in session.infer(req)]


def test_stream_registration_requires_no_gpu(monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_QWEN_ACTIONS", "left,Down,Left")
    args = build_parser().parse_args(["gateway", "--provider", "qwen-stream", "--model", "local"])
    registry = build_default_registry(Settings(provider=args.provider, model=args.model))
    a, = registry.resolve(mode="realtime", profile="local-realtime")
    assert a.words == ("Left", "Down", "Wait", "Done", "Ask")
    assert not registry.resolve(mode="realtime", requirements={"audio": True})
    assert a._model is None
    with pytest.raises(ValueError):
        action_words("left,ctrl+v")
    with pytest.raises(ValueError):
        QwenStreamAdapter("local", pixels=999999999)
    with pytest.raises(ValueError):
        QwenStreamAdapter("local", kv_mode="invalid")


def test_visual_lora_budget_and_explicit_adapter_reach_the_worker(monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_QWEN_ADAPTER", "local-weights")
    monkeypatch.setenv("OPENSKYDIVE_QWEN_PIXELS", "2097152")
    registry = build_default_registry(Settings(provider="qwen-stream", model="local"))
    worker, = registry.resolve(mode="realtime", profile="continuous")
    received = {}

    def factory(path, words, **kwargs):
        received.update(kwargs)
        return FakeModel()

    worker.factory = factory
    worker.preload()
    assert received["adapter"] == "local-weights" and received["pixels"] == 2097152
    caps = worker.capabilities()
    assert caps.max_frame_width == 1920 and caps.live_vision and not caps.audio and caps.temporal_frames == 1
    assert QwenStreamAdapter("local").capabilities().max_frame_width == 1280


def test_visual_adapter_must_be_local_complete_and_shape_compatible(tmp_path):
    from types import SimpleNamespace

    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "adapter_model.bin").touch()
    with pytest.raises(ValueError, match="safetensors"):
        local_lora(str(tmp_path))
    weights = tmp_path / "adapter_model.safetensors"
    weights.touch()
    assert local_lora(str(tmp_path)) == weights
    tensor = SimpleNamespace(shape=(4, 8))
    expected = {"a": tensor, "b": tensor}
    validate_weights(expected, dict(expected))
    for bad in [
        {"a": tensor}, {**expected, "c": tensor}, {"a": tensor, "c": tensor},
        {**expected, "b": SimpleNamespace(shape=(8, 4))},
    ]:
        with pytest.raises(ValueError, match="Incompatible adapter tensors"):
            validate_weights(expected, bad)
    with pytest.raises(ValueError, match="expected=0"):
        validate_weights({}, {})


def test_exact_frame_reuse_and_session_boundaries():
    async def scenario():
        m = FakeModel()
        gpu = adapter(m)
        a = await gpu.open(SessionConfig("s", mode="realtime", task="Follow the screen"))
        b = await gpu.open(SessionConfig("b", task="Other"))
        f = frame(1)
        await a.push_frame(f)
        events = await collect(a, turn(f))
        assert [e.kind for e in events] == ["action", "usage", "turn_completed"]
        assert events[0].data["action"] == {"type": "key", "keys": "left"}
        assert events[1].data["total_tokens"] == 11
        await collect(a, turn(frame(2)))
        # A visually similar but nonidentical image must get a fresh encoder pass.
        await collect(a, turn(frame(3, 11)))
        assert m.encoded == [10, 11]
        await collect(b, turn(frame(1, 10, "b")))
        assert m.encoded == [10, 11, 10]
        assert a.cache is not b.cache
        with pytest.raises(ValueError):
            await collect(b, turn(f))
        req = turn(f)
        req.obs_seq = 7
        with pytest.raises(ValueError):
            await collect(a, req)
        await a.close()
        await b.close()
        assert not a.frames and a._latest is None
        await a.push_frame(f)
        assert a._worker is None

    asyncio.run(scenario())


def test_overload_coalesces_pending_frames_and_keeps_requested_pixels():
    async def scenario():
        m = FakeModel()
        m.pause = "encode"
        session = await adapter(m).open(SessionConfig("s", mode="realtime"))
        await session.push_frame(frame(1, 1))
        assert await asyncio.to_thread(m.started.wait, 3)
        try:
            for i in range(2, 15):
                await session.push_frame(frame(i, i))
            await session.push_frame(frame(3, 200))  # late frame
            assert session.stats["coalesced"] == 12
        finally:
            m.resume.set()
        while session._worker:
            await session._worker
        assert m.encoded == [1, 14]
        # Even an observation evicted before its request should be recoverable.
        events = await collect(session, turn(frame(6, 210)))
        assert events[0].data["action"]["keys"] == "right"
        assert m.tokens == [210] and len(session.frames) == 2
        await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("operation", ["cancel", "close", "changed"])
def test_stale_click_or_cancelled_inference_never_executes(operation):
    async def scenario():
        m = FakeModel()
        m.intent, m.pause = "Click", "scores"
        session = await adapter(m).open(SessionConfig("s", mode="realtime", task="Select the item"))
        f = frame(1)
        req = turn(f)
        prompt = asyncio.create_task(collect(session, req))
        try:
            assert await asyncio.to_thread(m.started.wait, 3)
            if operation == "cancel":
                await session.cancel(req.turn_id)
            elif operation == "close":
                await session.close()
            else:
                await session.push_frame(frame(2, 240))
        finally:
            m.resume.set()
        events = await asyncio.wait_for(prompt, 4)
        assert not any(e.kind == "action" for e in events)
        if operation == "changed":
            assert events[0].data["code"] == "stale_observation"
        else:
            assert not events
        await session.close()

    asyncio.run(scenario())


def test_only_the_current_qwen_action_and_locator_see_hints():
    model = FakeModel()
    model.intent = "Click"
    cache = PromptCache()
    block = model.encode(Image.new("RGB", (96, 60), "white"), cache)
    cfg = SessionConfig("s", task="Click save")
    hints = {"control_hints": [["Button", "Save document", 999, 0]], "control_feedback": "partial"}
    for i, metadata in enumerate([hints, {}, {**hints, "vision_only": True}], 1):
        req = turn(frame(i), metadata=metadata)
        assert choose_action(model, block, cache, cfg, req, (), b"", frozenset()).action["type"] == "click"
        task, observation = model.point_prompts[-1]
        assert task == cfg.task
        for prompt in (model.prompts[-1], observation):
            assert ('"Save document",999,0]' in prompt) == (i == 1)
            assert ("No input was sent" in prompt) == (i == 1)


def test_policy_obeys_user_literal_and_navigation_limits():
    m = FakeModel()
    state = PromptCache()
    block = m.encode(Image.new("RGB", (96, 60), "white"), state)
    cfg = SessionConfig("s", task='Type "hello"')

    def decide(intent, history=None, previous=b"", guidance=()):
        m.intent = intent
        req = turn(frame(1), history=history or [], user_messages=list(guidance))
        result = choose_action(m, block, state, cfg, req, guidance, previous, frozenset())
        return validate_norm1000_action(result.action)

    assert decide("Type") == {"type": "type", "text": "hello"}
    assert decide("Type", guidance=("请键入“你好”",)) == {"type": "type", "text": "你好"}
    assert decide("Type", guidance=("copy the screen",))["type"] == "ask"
    assert decide("Type", guidance=('type "a" or "b"',))["type"] == "ask"
    assert decide("Escape")["keys"] == "esc"
    assert decide("Click") == {"type": "click", "x": 450, "y": 200}
    history = [{"action": {"type": "key", "keys": "right"}, "ok": True}]
    assert decide("Right", history, block.thumbnail)["keys"] == "right"
    assert decide("Right", history * 2, block.thumbnail)["keys"] == "left"
    assert decide("Right", history * 2, block.thumbnail, ("Right",))["keys"] == "right"
    assert decide("Wait", [{"action": {"type": "wait"}}] * 3)["type"] == "ask"


@pytest.mark.parametrize("source", ["text", "voice"])
def test_full_gateway_works_without_native_audio_or_a_model_download(tmp_path, source):
    async def scenario():
        model = FakeModel()
        model.intent = "Done"
        registry = AdapterRegistry()
        registry.register(adapter(model))
        app = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"))
        async with TestServer(app) as server:
            settings = Settings(gateway_url=str(server.make_url("/")), realtime=True, temporal_context=True,
                                local_fast_commands=False, step_delay_ms=0)
            store = Store(tmp_path / "session.db")
            engine = AgentEngine(settings, VirtualRuntime(), store)
            try:
                result = await asyncio.wait_for(engine.run_task("Inspect the current screen", source=source), 8)
                assert result["status"] == "done"
                assert len(model.tokens) == 1 and "Inspect the current screen" in model.prompts[0]
                session = next(e["data"] for e in result["events"] if e["type"] == "gateway_session")
                assert session["mode"] == "realtime" and session["capabilities"]["audio"] is False
            finally:
                await engine.close()
                engine.runtime.close()
                store.close()

    asyncio.run(scenario())
