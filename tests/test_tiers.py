import asyncio
from pathlib import Path

import pytest
from PIL import Image

from openskydive.config import Settings
from openskydive.providers.base import PlanContext, Provider, ProviderError, Usage
from openskydive.providers.factory import create_provider
from openskydive.tiers import TierPolicy, TieredProvider, tier_status


def ctx(task="click ok", step=1, stream=None):
    meta = {"stream": stream} if stream else {}
    return PlanContext(task=task, step=step, screen=Image.new("RGB", (32, 24)), screen_size=(32, 24), metadata=meta)


class FakeProvider(Provider):
    def __init__(self, name="fake", chunks=None, *, delay=0.0, fail=False, usage=None):
        super().__init__()
        self.name = name
        self.chunks = chunks if chunks is not None else ["ok"]
        self.delay = delay
        self.fail = fail
        self.usage = usage or Usage(input_tokens=3, output_tokens=2, total_tokens=5)
        self.closed = False
        self.calls = 0

    async def stream_raw(self, plan_ctx):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise ProviderError("boom")
        for chunk in self.chunks:
            yield chunk
        self.last_usage = Usage(self.usage.input_tokens, self.usage.output_tokens, self.usage.total_tokens)

    async def complete_text(self, system, user, max_tokens=256):
        return f"{self.name}-complete"

    async def aclose(self):
        self.closed = True


async def collect(provider, plan_ctx):
    out = []
    async for chunk in provider.stream_raw(plan_ctx):
        out.append(chunk)
    return "".join(out)


def test_policy_auto_routes_simple_to_l2_and_complex_or_long_to_l3():
    pol = TierPolicy(mode="auto", latency_budget_ms=500, l2_max_steps=12)
    simple = pol.choose_action_tier("Click OK", step=1, l2_available=True)
    assert simple["tier"] == "L2" and simple["budget_ms"] == 500
    complex_ = pol.choose_action_tier("Download the file and then install it", step=1, l2_available=True)
    assert complex_["tier"] == "L3" and "complexity" in complex_["reason"]
    long_task = "x" * 170
    assert pol.choose_action_tier(long_task, l2_available=True)["tier"] == "L3"
    later = pol.choose_action_tier("Click OK", step=15, l2_available=True)
    assert later["tier"] == "L3" and "l2_max_steps" in later["reason"]
    assert pol.choose_action_tier("Click OK", l2_available=False)["tier"] == "L3"
    assert pol.choose_action_tier("Click OK", l2_available=True, failures=2)["tier"] == "L3"


def test_policy_explicit_modes_and_l1_metadata():
    pol_l1 = TierPolicy(mode="L1")
    assert pol_l1.choose_action_tier("Download and then install everything", l2_available=True)["tier"] == "L2"
    pol_l2 = TierPolicy(mode="L2")
    assert pol_l2.choose_action_tier("Download and then install", l2_available=True, failures=0)["tier"] == "L2"
    assert pol_l2.choose_action_tier("Download and then install", l2_available=True, failures=2)["tier"] == "L3"
    pol_l3 = TierPolicy(mode="L3")
    assert pol_l3.choose_action_tier("Click OK", l2_available=True)["tier"] == "L3"
    assert TierPolicy(mode="garbage").normalized_mode() == "auto"

    stream = {
        "ui_ready": True,
        "ui_state": "ready",
        "reason": "stable",
        "decision": {"decision": "continue", "intervention": "wake"},
    }
    routed = TierPolicy(mode="auto").route(ctx("Click OK", stream=stream), l2_available=True)
    assert routed["l1"]["decision"] == "continue" and routed["l1"]["intervention"] == "wake"


def test_tiered_provider_routes_to_l2_and_l3_with_usage():
    async def main():
        l2 = FakeProvider("local-omni", ["click 10 20 OK"])
        l3 = FakeProvider("frontier", ["json-from-l3"])
        tp = TieredProvider(l2=l2, l3=l3, policy=TierPolicy(mode="auto", latency_budget_ms=500))
        assert tp.name == "frontier"

        out = await collect(tp, ctx("Click OK"))
        assert out == "click 10 20 OK"
        assert l2.calls == 1 and l3.calls == 0
        assert tp.last_decision["used_tier"] == "L2" and tp.last_decision["fallback"] is False
        assert "first_token_ms" in tp.last_decision and tp.last_usage.total_tokens == 5
        assert tp.name == "local-omni"

        out3 = await collect(tp, ctx("Download and then install it"))
        assert out3 == "json-from-l3"
        assert l2.calls == 1 and l3.calls == 1
        assert tp.last_decision["used_tier"] == "L3"

        # complete_text goes to the strongest (L3) provider.
        assert await tp.complete_text("s", "u") == "frontier-complete"
        await tp.aclose()
        assert l2.closed and l3.closed

    asyncio.run(main())


def test_tiered_provider_falls_back_on_l2_timeout_and_error():
    async def main():
        slow_l2 = FakeProvider("slow-l2", ["late"], delay=0.25)
        l3 = FakeProvider("frontier", ["fast-l3"])
        tp = TieredProvider(l2=slow_l2, l3=l3, policy=TierPolicy(mode="auto", latency_budget_ms=50))
        out = await collect(tp, ctx("Click OK"))
        assert out == "fast-l3"
        assert tp.last_decision["fallback"] is True
        assert tp.last_decision["requested_tier"] == "L2" and tp.last_decision["used_tier"] == "L3"
        assert "budget" in tp.last_decision["reason"] and tp.failures == 1
        assert tp.last_usage.total_tokens == 5

        bad_l2 = FakeProvider("bad-l2", fail=True)
        l3b = FakeProvider("frontier", ["l3-after-error"])
        tp2 = TieredProvider(l2=bad_l2, l3=l3b, policy=TierPolicy(mode="L2", latency_budget_ms=200))
        out2 = await collect(tp2, ctx("Click OK"))
        assert out2 == "l3-after-error"
        assert tp2.last_decision["fallback"] is True and "error" in tp2.last_decision["reason"]

        # L2 first token within budget: the rest is allowed to stream without tripping the deadline.
        async def chunks_gen():
            yield "first"
            await asyncio.sleep(0.15)
            yield "-rest"

        class SlowAfterFirst(FakeProvider):
            async def stream_raw(self, plan_ctx):
                async for chunk in chunks_gen():
                    yield chunk

        l2_ok = SlowAfterFirst("ok-l2")
        tp3 = TieredProvider(l2=l2_ok, l3=FakeProvider("frontier"), policy=TierPolicy(mode="auto", latency_budget_ms=50))
        out3 = await collect(tp3, ctx("Click OK"))
        assert out3 == "first-rest"
        assert tp3.last_decision["used_tier"] == "L2"

    asyncio.run(main())


@pytest.mark.parametrize("failure", ["unconfigured", "empty", "blank", "timeout", "error"])
def test_l1_does_not_forward_screenshots_to_l3(failure):
    async def main():
        l3 = FakeProvider("external")
        local = {
            "unconfigured": None,
            "empty": FakeProvider(chunks=[]),
            "blank": FakeProvider(chunks=["", "  "]),
            "timeout": FakeProvider(delay=0.25),
            "error": FakeProvider(fail=True),
        }[failure]
        tp = TieredProvider(l2=local, l3=l3, policy=TierPolicy(mode="L1", latency_budget_ms=50))
        with pytest.raises(ProviderError, match="L1"):
            await collect(tp, ctx())
        assert l3.calls == 0
        assert tp.last_decision["tier"] == "L2"
        assert tp.last_decision["fallback"] is False

    asyncio.run(main())


def test_auto_skips_empty_chunks_and_falls_back_only_before_content():
    async def main():
        l3 = FakeProvider("external", ["fallback"])
        tp = TieredProvider(l2=FakeProvider(chunks=["", " ", "ok"]), l3=l3)
        assert await collect(tp, ctx()) == "ok"
        assert l3.calls == 0
        tp.l2 = FakeProvider(chunks=["", "  "])
        assert await collect(tp, ctx()) == "fallback"
        assert l3.calls == 1
        assert tp.last_decision["fallback"] is True

    asyncio.run(main())


def test_l1_keeps_the_offline_demo_local():
    async def main():
        provider = create_provider(Settings(provider="mock", tier_mode="L1"))
        assert provider.l2_available
        assert await collect(provider, ctx())
        assert provider.last_decision["used_tier"] == "L2"
        assert provider.last_decision["fallback"] is False
        await provider.aclose()

    asyncio.run(main())


@pytest.mark.parametrize("route", ["local", "compact", "fallback", "external"])
def test_stream_closed_if_consumer_stops_after_first_action(route):
    from openskydive.providers.compact_adapter import CompactAdapterProvider

    async def main():
        closed = asyncio.Event()

        class Observed(FakeProvider):
            async def stream_raw(self, plan_ctx):
                try:
                    yield "done first\n"
                    yield "second"
                finally:
                    closed.set()

        if route in {"local", "compact"}:
            local = Observed() if route == "local" else CompactAdapterProvider(Observed())
            tp = TieredProvider(l2=local, l3=FakeProvider("external"))
        else:
            tp = TieredProvider(l2=FakeProvider(fail=True) if route == "fallback" else None, l3=Observed())
        stream = tp.stream_raw(ctx())
        assert "first" in await stream.__anext__()
        await stream.aclose()
        assert closed.is_set()
        if route in {"local", "compact"}:
            assert tp.l3.calls == 0

    asyncio.run(main())


def test_tier_settings_and_factory():
    s = Settings(provider="mock", tier_mode="bad", tier_latency_budget_ms=10)
    assert s.tier_mode == "auto" and s.tier_latency_budget_ms == 50
    s2 = Settings(provider="mock", tier_mode="L2", l2_base_url="http://127.0.0.1:8000/v1", l2_model="local-omni", l2_api_key="secret")
    pub = s2.public_dict()
    assert pub["l2_api_key"] == "" and pub["has_l2_api_key"] is True
    assert pub["l2_base_url"].endswith("/v1") and pub["tier_mode"] == "L2"
    s2.update({"l2_api_key": "********", "tier_mode": "L1"})
    assert s2.l2_api_key == "secret" and s2.tier_mode == "L1"

    p = create_provider(Settings(provider="mock", tier_mode="auto"))
    assert isinstance(p, TieredProvider) and p.l2 is None and p.name == "mock"
    p2 = create_provider(Settings(provider="mock", l2_base_url="http://127.0.0.1:8000/v1", l2_model="local-omni", tier_mode="auto", tier_latency_budget_ms=350))
    assert isinstance(p2, TieredProvider) and p2.l2 is not None and p2.l2.name == "openai"
    assert p2.policy.latency_budget_ms == 350
    status = tier_status(Settings(provider="mock", l2_base_url="http://127.0.0.1:8000/v1", l2_model="local-omni"))
    assert status["L1"]["enabled"] is True and status["L2"]["available"] is True
    assert status["L2"]["model"] == "local-omni" and status["L3"]["provider"] == "mock"
    assert status["L2"]["format"] == "compact"


def test_auto_skips_an_uncredentialed_duplicate_without_sharing_keys():
    base = dict(provider="openai", base_url="https://vision.example/v1", model="vision", api_key="test",
                l2_model="vision", l2_base_url="https://vision.example/v1/", l2_api_key_env="")
    s = Settings(**base)
    provider = create_provider(s)
    assert s.public_dict()["skip_duplicate_l2"] and not tier_status(s)["L2"]["available"]
    assert provider.l2 is None and not s.effective_l2_api_key
    decision = provider.choose_tier(ctx("Click OK"))
    assert decision["tier"] == "L3" and "duplicate" in decision["reason"]
    for patch in ({"tier_mode": "L1"}, {"tier_mode": "L2"}, {"l2_api_key": "separate"},
                  {"l2_model": "other"}, {"l2_base_url": "http://localhost:9999/v1"}, {"api_key": ""}):
        independent = Settings(**{**base, **patch})
        assert not independent.skip_duplicate_l2
        assert create_provider(independent).l2 is not None


def test_tiers_module_imports_first_without_circular_import():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-c", "import openskydive.tiers; print(openskydive.tiers.TIER_MODES)"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "auto" in r.stdout


def test_compact_adapter_streams_json_actions_and_falls_back_on_bad_output():
    from openskydive.actions import parse_plan
    from openskydive.providers.compact_adapter import CompactAdapterProvider
    from openskydive.providers.openai_compat import OpenAICompatProvider
    from openskydive.providers.base import build_history_text, build_system_prompt

    class CompactFake(FakeProvider):
        def __init__(self, chunks):
            super().__init__("local-omni", chunks)

    async def main():
        c1280 = PlanContext(
            task="Write a note",
            step=1,
            screen=Image.new("RGB", (1280, 800)),
            screen_size=(1280, 800),
        )
        inner = CompactFake(["think: open notes\n", "click 76 124 Notes app icon\n", "key ctrl+s\n", "done Saved."])
        adapter = CompactAdapterProvider(inner)
        assert adapter.name == "local-omni"
        raw = await collect(adapter, c1280)
        objects = [line for line in raw.splitlines() if line.strip()]
        plans = [parse_plan(obj, 1280, 800) for obj in objects]
        assert [p.action.type for p in plans] == ["click", "key", "done"]
        assert (plans[0].action.x, plans[0].action.y) == (76, 124)
        assert plans[2].action.text == "Saved."
        assert adapter.last_usage.total_tokens == 5

        # Unparseable compact output raises before any action; TieredProvider escalates to L3.
        bad_l2 = CompactAdapterProvider(CompactFake(["not_a_command 1 2"]))
        l3 = FakeProvider("frontier", ['{"thought":"","action":{"type":"done","text":"ok"}}'])
        tp = TieredProvider(l2=bad_l2, l3=l3, policy=TierPolicy(mode="auto", latency_budget_ms=200))
        out = await collect(tp, c1280)
        assert "done" in out
        assert tp.last_decision["fallback"] is True and tp.last_decision["used_tier"] == "L3"

        # Compact payload/system prompt for the local OpenAI-compatible endpoint.
        provider = OpenAICompatProvider(model="local-omni", base_url="http://127.0.0.1:1/v1", compact=True)
        payload = provider._payload(ctx("Click OK"))
        system_text = payload["messages"][0]["content"]
        text_items = [c for c in payload["messages"][1]["content"] if c.get("type") == "text"]
        assert payload["messages"][1]["content"][0]["type"] == "image_url"  # images first for compact
        user_text = text_items[0]["text"]
        assert "compact command" in system_text.lower()
        assert "Reply with ONLY one compact command" in system_text
        assert "Reply with ONE JSON object" not in system_text
        assert "compact command line" in user_text
        assert "stop" in payload and len(payload["stop"]) >= 1
        assert payload.get("temperature") == 0.0
        assert "compact command" in build_system_prompt(ctx("Click OK"), compact=True).lower()
        assert build_history_text(ctx("Click OK"), compact=True).endswith("Reply with one compact command line only.")
        plain = OpenAICompatProvider(model="gpt", base_url="http://127.0.0.1:1/v1")
        assert "JSON object" in plain._payload(ctx("Click OK"))["messages"][0]["content"]

    asyncio.run(main())


def test_compact_adapter_streams_early_virtual_click_without_duplicate():
    from openskydive.actions import parse_plan
    from openskydive.providers.compact_adapter import CompactAdapterProvider

    class ChunkedCompact(FakeProvider):
        def __init__(self, chunks):
            super().__init__("local-omni", chunks)

    async def main():
        c = PlanContext(task="Click Notes", step=1, screen=Image.new("RGB", (1280, 800)), screen_size=(1280, 800))
        c.metadata["mode"] = "virtual"
        # Coordinate digits are split across chunks; early action must fire once when label starts.
        inner = ChunkedCompact(["click 76", " 1", "24 Notes", " app", " icon"])
        adapter = CompactAdapterProvider(inner)
        raw = await collect(adapter, c)
        objs = [line for line in raw.splitlines() if line.strip()]
        plans = [parse_plan(o, 1280, 800) for o in objs]
        assert len(plans) == 1
        a = plans[0].action
        assert a.type == "click" and (a.x, a.y) == (76, 124)
        assert a.label == "Notes"

        # A non-click command still completes at end of stream.
        inner2 = ChunkedCompact(["type hello", " world"])
        adapter2 = CompactAdapterProvider(inner2)
        raw2 = await collect(adapter2, c)
        plans2 = [parse_plan(o, 1280, 800) for o in raw2.splitlines() if o.strip()]
        assert len(plans2) == 1 and plans2[0].action.type == "type" and plans2[0].action.text == "hello world"

    asyncio.run(main())


def test_compact_real_click_review_sees_full_label_at_every_split():
    from openskydive.actions import parse_plan
    from openskydive.providers.compact_adapter import CompactAdapterProvider
    from openskydive.safety import SafetyPolicy

    async def main():
        policy = SafetyPolicy("balanced")
        c = ctx()
        for verb in ("click", "double_click", "right_click"):
            for label in ("Send message", "Confirm payment", "确认付款"):
                line = f"{verb} 10 20 {label}"
                for cut in range(len(line) + 1):
                    inner = FakeProvider(chunks=[line[:cut], line[cut:]])
                    raw = await collect(CompactAdapterProvider(inner), c)
                    assert len(raw.splitlines()) == 1
                    action = parse_plan(raw).action
                    assert action.label == label
                    assert policy.assess(action).decision == "confirm"

    asyncio.run(main())


def test_compact_early_dispatch_preserves_following_commands():
    from openskydive.actions import parse_plan
    from openskydive.providers.compact_adapter import CompactAdapterProvider

    async def main():
        c = ctx()
        c.metadata["mode"] = "virtual"
        for chunks in (
            ["click 10 20 Notes", " icon", "; key ctrl", "+s\ndone OK"],
            ["click 10 20 Notes; key ctrl", "+s\ndone OK"],
        ):
            raw = await collect(CompactAdapterProvider(FakeProvider(chunks=chunks)), c)
            plans = [parse_plan(s).action for s in raw.splitlines()]
            assert [a.type for a in plans] == ["click", "key", "done"]
            assert plans[1].keys == "ctrl+s"

    asyncio.run(main())


def test_json_training_prompt_matches_training_module():
    import sys
    from pathlib import Path as _Path

    training_dir = _Path(__file__).resolve().parent.parent / "training"
    if str(training_dir) not in sys.path:
        sys.path.insert(0, str(training_dir))
    from omni_common import SYSTEM_PROMPT
    from openskydive.providers.base import JSON_TRAINING_SYSTEM_PROMPT, build_history_text, build_system_prompt
    from openskydive.providers.openai_compat import OpenAICompatProvider

    c = PlanContext(task="Click OK", step=1, screen=Image.new("RGB", (1280, 800)), screen_size=(1280, 800))
    assert JSON_TRAINING_SYSTEM_PROMPT == SYSTEM_PROMPT
    assert build_system_prompt(c, training=True) == SYSTEM_PROMPT
    hist = build_history_text(c, training=True)
    assert "Screen size: 1280x800 pixels." in hist and hist.endswith("Reply with the JSON object only.")
    p = OpenAICompatProvider(model="local-omni", base_url="http://127.0.0.1:1/v1", training_prompt=True)
    payload = p._payload(c)
    assert payload["messages"][0]["content"] == SYSTEM_PROMPT
    assert payload["messages"][1]["content"][0]["type"] == "image_url"
    assert payload["temperature"] == 0.0


def test_l2_format_selects_compact_or_json_provider():
    from openskydive.providers.compact_adapter import CompactAdapterProvider
    from openskydive.providers.openai_compat import OpenAICompatProvider

    assert Settings(provider="mock", l2_format="bad").l2_format == "compact"
    p_compact = create_provider(Settings(provider="mock", l2_base_url="http://127.0.0.1:1/v1", l2_format="compact"))
    assert isinstance(p_compact, TieredProvider) and isinstance(p_compact.l2, CompactAdapterProvider)
    p_json = create_provider(Settings(provider="mock", l2_base_url="http://127.0.0.1:1/v1", l2_format="json"))
    assert isinstance(p_json, TieredProvider) and isinstance(p_json.l2, OpenAICompatProvider)
    assert p_json.l2.compact is False and p_json.l2.training_prompt is True
    assert "JSON" in p_json.l2._payload(ctx("Click OK"))["messages"][0]["content"]

def test_build_messages_drop_click_labels_for_coordinate_focus(tmp_path):
    import sys
    training_dir = Path(__file__).resolve().parents[1] / "training"
    if str(training_dir) not in sys.path:
        sys.path.insert(0, str(training_dir))
    from omni_common import build_messages, strip_click_labels

    img = tmp_path / "shot.jpg"
    Image.new("RGB", (64, 48), (10, 20, 30)).save(img)
    record = {
        "id": "t",
        "task": "Click Save",
        "image": "shot.jpg",
        "screen_size": [64, 48],
        "target": {"action": {"type": "click", "x": 10, "y": 20, "label": "Save button"}},
    }
    normal = build_messages(record, tmp_path, include_target=True, compact=True)
    focused = build_messages(record, tmp_path, include_target=True, compact=True, drop_click_labels=True)
    normal_target = normal[-1]["content"][0]["text"]
    focused_target = focused[-1]["content"][0]["text"]
    assert "Save button" in normal_target
    assert focused_target == "click 10 20"
    chunk = {
        "actions": [
            {"type": "click", "x": 1, "y": 2, "label": "A"},
            {"type": "type", "text": "hi"},
        ]
    }
    stripped = strip_click_labels(chunk)
    assert "label" not in stripped["actions"][0]
    assert chunk["actions"][0]["label"] == "A"  # original untouched
    assert strip_click_labels({"action": {"type": "type", "text": "hi", "label": "x"}})["action"]["label"] == "x"

