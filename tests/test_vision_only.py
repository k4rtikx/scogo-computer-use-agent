"""The screen-only boundary applies to all providers and all capture targets."""

import asyncio
import json

import pytest
from PIL import Image

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.cli import _client_overrides, _runtime_for, build_parser
from openskydive.config import Settings
from openskydive.providers.base import PlanContext, Provider, build_system_prompt
from openskydive.providers.openai_compat import _build_tool_system_prompt, _desktop_tool
from openskydive.safety import SafetyPolicy
from openskydive.store import Store


def test_strict_also_reviews_launch_and_vision_never_launches():
    for target in ("notes", "downloads", "https://example.org"):
        action = Action(type="open_app", text=target)
        assert SafetyPolicy("strict").assess(action).decision == "confirm"
        for policy in ("guide", "balanced", "strict", "permissive"):
            assert SafetyPolicy(policy, vision_only=True).assess(action).decision == "block"


def test_dedicated_tool_schema_does_not_modify_hybrid_mode():
    ctx = PlanContext("Open a document", 1, Image.new("RGB", (20, 10)), (20, 10),
                      metadata={"mode": "virtual", "vision_only": True, "virtual_state": {"target": "private-test-title"}})
    assert "private-test-title" not in build_system_prompt(ctx)
    assert "batched action" not in build_system_prompt(ctx)
    assert "open_app" not in _build_tool_system_prompt(ctx)
    tool = _desktop_tool(vision_only=True)
    assert "open_app" not in json.dumps(tool)
    assert tool["function"]["parameters"]["properties"]["steps"]["maxItems"] == 1
    assert "open_app" in json.dumps(_desktop_tool(vision_only=False))


@pytest.mark.parametrize("stream", [True, False])
def test_direct_uses_fresh_pixels_and_ignores_shortcuts_and_hidden_state(stream):
    class TestProvider(Provider):
        def __init__(self):
            super().__init__()
            self.seen = []

        async def stream_raw(self, ctx):
            self.seen.append(ctx)
            if len(self.seen) == 1:
                yield json.dumps({"actions": [{"type": "click", "x": 75, "y": 120},
                                              {"type": "type", "text": "must not type from old frame"}]})
            elif len(self.seen) == 2:
                yield json.dumps({"action": {"type": "open_app", "text": "files"}})
            else:
                yield json.dumps({"action": {"type": "done"}})

    async def scenario():
        rt = VirtualRuntime()
        store = Store(":memory:")
        predictor = TestProvider()
        engine = AgentEngine(Settings(vision_only=True, step_delay_ms=0, stream_actions=stream),
                             rt, store, provider=predictor)
        try:
            result = await asyncio.wait_for(engine.run_task("Open Notes"), 5)
            assert result["status"] == "done"
            assert rt.desktop.active_app == "notes" and not rt.desktop.notes_text
            assert len(predictor.seen) == 3
            assert all(c.metadata == {"mode": "virtual", "vision_only": True} for c in predictor.seen)
            assert predictor.seen[0].screen.tobytes() != predictor.seen[1].screen.tobytes()
            assert all("detail" not in item for item in predictor.seen[-1].history)
            assert any(e["type"] == "safety" and e["data"]["category"] == "vision_only" for e in result["events"])
            assert not engine._get_grounder().anchor_enabled
        finally:
            await engine.close()
            store.close()

    asyncio.run(scenario())


def test_cli_separates_real_model_virtual_target_and_scripted_demo():
    args = build_parser().parse_args(["run", "Open notes", "--virtual", "--vision-only"])
    cfg = Settings()
    _client_overrides(args, cfg)
    assert cfg.vision_only and cfg.local_fast_commands
    rt = asyncio.run(_runtime_for(args, cfg, "real"))
    assert rt.mode == "virtual"
    rt.close()
    args.browser = "https://example.org"
    with pytest.raises(ValueError):
        asyncio.run(_runtime_for(args, cfg, "real"))
    args.demo = True
    with pytest.raises(ValueError):
        _client_overrides(args, cfg)


def test_gateway_only_receives_images_and_delivered_inputs():
    from aiohttp.test_utils import TestServer

    from openskydive.gateway import create_gateway_app
    from openskydive.gateway.adapters import AdapterRegistry, StepProviderAdapter
    from openskydive.gateway.stt import GatewaySTT

    seen = []

    class TestProvider(Provider):
        async def stream_raw(self, ctx):
            seen.append(ctx)
            if len(seen) == 1:
                yield json.dumps({"actions": [{"type": "click", "x": 75, "y": 120},
                                              {"type": "type", "text": "second action must be dropped"}]})
            else:
                yield json.dumps({"action": {"type": "done"}})

    async def scenario():
        registry = AdapterRegistry()
        registry.register(StepProviderAdapter(route="test", provider_factory=TestProvider))
        app = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"))
        async with TestServer(app) as server:
            store = Store(":memory:")
            cfg = Settings(vision_only=True, gateway_url=str(server.make_url("/")), step_delay_ms=0)
            rt = VirtualRuntime()
            engine = AgentEngine(cfg, rt, store)
            try:
                result = await asyncio.wait_for(engine.run_task("Open Notes"), 8)
                assert result["status"] == "done" and len(seen) == 2
                assert rt.desktop.active_app == "notes" and not rt.desktop.notes_text
                for ctx in seen:
                    assert ctx.metadata == {"mode": "virtual", "vision_only": True}
                assert len(seen[-1].history) == 1
                assert "detail" not in seen[-1].history[0]
            finally:
                await engine.close()
                store.close()

    asyncio.run(scenario())


def test_hud_can_use_a_real_provider_without_controlling_the_host():
    args = build_parser().parse_args(["daemon", "--virtual", "--vision-only"])
    assert args.vision_only and args.virtual and not args.demo
    rt = asyncio.run(_runtime_for(args, Settings(), "real"))
    assert rt.mode == "virtual"
    rt.close()
