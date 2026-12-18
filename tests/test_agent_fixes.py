import asyncio
import json

import pytest

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.providers.base import PlanContext, Provider, Usage
from openskydive.providers.mock import MockProvider
from openskydive.store import Store


def make_engine(tmp_path=None, *, provider=None, settings=None, runtime=None):
    settings = settings or Settings(provider="mock", step_delay_ms=0, cursor_speed=0)
    runtime = runtime or VirtualRuntime()
    store = Store(tmp_path / "agent.db" if tmp_path is not None else ":memory:")
    events = []
    control = {"approve": True, "on_event": None}
    holder = {}

    async def broadcaster(ev):
        events.append(ev)
        cb = control.get("on_event")
        if cb is not None:
            await cb(ev)
        if ev["type"] == "confirm_request":
            asyncio.get_running_loop().call_soon(holder["engine"].resolve_confirmation, control["approve"])

    engine = AgentEngine(settings, runtime, store, broadcaster=broadcaster, provider=provider)
    holder["engine"] = engine
    return engine, runtime, store, events, control


class UsageDoneProvider(Provider):
    name = "usage-done"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        self.last_usage = Usage(input_tokens=8, output_tokens=5, total_tokens=13)
        yield json.dumps({"action": {"type": "done", "text": "ok"}})


def test_non_streaming_usage_is_counted_once(tmp_path):
    settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, stream_actions=False)
    engine, rt, store, events, control = make_engine(tmp_path, provider=UsageDoneProvider(), settings=settings)
    result = asyncio.run(engine.run_task("usage"))
    assert result["status"] == "done"
    assert result["input_tokens"] == 8
    assert result["output_tokens"] == 5
    usage_events = [e for e in events if e["type"] == "usage"]
    assert len(usage_events) == 1
    assert usage_events[0]["data"]["total_tokens"] == 13


@pytest.mark.parametrize("budget", [0, 10])
def test_streaming_done_counts_trailing_usage_before_budget_check(budget):
    async def scenario():
        reported = asyncio.Event()

        class LateUsageProvider(Provider):
            async def stream_raw(self, ctx):
                yield '{"message":"finished","action":{"type":"done","text":"ok"}}'
                # The usage delta only arrives after the consumer saw the action.
                await reported.wait()
                yield '{"type":"click","x":76,"y":124,"label":"stale"}'
                self.last_usage = Usage(input_tokens=8, output_tokens=5, total_tokens=13)

        settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, budget_tokens=budget)
        engine, rt, store, events, control = make_engine(provider=LateUsageProvider(), settings=settings)

        async def on_event(ev):
            if ev["type"] == "message":
                reported.set()

        control["on_event"] = on_event
        result = await asyncio.wait_for(engine.run_task("finish"), timeout=3)
        assert (result["input_tokens"], result["output_tokens"]) == (8, 5)
        assert result["status"] == ("stopped" if budget else "done")
        assert result["stop_reason"] == ("budget" if budget else None)
        assert [ev["data"]["total_tokens"] for ev in events if ev["type"] == "usage"] == [13]
        assert not any(ev["type"] == "action" and ev["data"]["action"]["type"] == "click" for ev in events)
        assert sum(ev["type"] == "done" for ev in events) == int(not budget)
        assert engine._stream_task is None

    asyncio.run(scenario())


@pytest.mark.parametrize("stop", [False, True])
def test_streaming_done_does_not_block_on_stalled_usage(monkeypatch, stop):
    from openskydive import agent

    async def scenario():
        monkeypatch.setattr(agent, "USAGE_DRAIN_TIMEOUT_S", 10 if stop else 0.05)
        closed = asyncio.Event()
        waiting = asyncio.Event()

        class StalledProvider(Provider):
            async def stream_raw(self, ctx):
                try:
                    yield '{"message":"finished","action":{"type":"done"}}'
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        engine, _, _, events, control = make_engine(provider=StalledProvider())

        async def on_event(ev):
            if ev["type"] == "message":
                waiting.set()

        control["on_event"] = on_event
        task = asyncio.create_task(engine.run_task("finish"))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        if stop:
            await asyncio.wait_for(engine.stop("user"), timeout=2)
        result = await asyncio.wait_for(task, timeout=2)
        assert result["status"] == ("stopped" if stop else "done")
        assert result["stop_reason"] == ("user" if stop else None)
        assert sum(ev["type"] == "done" for ev in events) == int(not stop)
        assert closed.is_set() and engine._stream_task is None

    asyncio.run(scenario())


def test_subscribers_see_committed_progress_alongside_each_action(tmp_path):
    async def scenario():
        engine, rt, store, events, control = make_engine(tmp_path, provider=UsageDoneProvider())
        observer = Store(tmp_path / "agent.db")
        seen = []

        async def on_event(ev):
            if ev["type"] == "action":
                sid = ev["session_id"]
                row = observer.get_session(sid)
                seen.append((row["step_count"], row["input_tokens"], row["output_tokens"], observer.get_events(sid)[-1]["id"]))

        control["on_event"] = on_event
        try:
            result = await engine.run_task("finish")
            assert result["status"] == "done"
            action = next(e for e in events if e["type"] == "action")
            assert seen == [(1, 8, 5, action["id"])]
        finally:
            await engine.close()
            rt.close()
            observer.close()
            store.close()

    asyncio.run(scenario())


class NoopThenDoneProvider(Provider):
    name = "noop-then-done"
    streaming = True

    def __init__(self):
        super().__init__()
        self.calls = 0

    async def stream_raw(self, ctx: PlanContext):
        self.calls += 1
        self.last_usage = Usage(input_tokens=8, output_tokens=5, total_tokens=13)
        if self.calls == 1:
            yield json.dumps({"action": {"type": "noop", "text": "first"}})
        else:
            yield json.dumps({"action": {"type": "done", "text": "second"}})


def test_budget_enforced_between_non_streaming_turns(tmp_path):
    provider = NoopThenDoneProvider()
    settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, stream_actions=False, budget_tokens=10)
    engine, rt, store, events, control = make_engine(tmp_path, provider=provider, settings=settings)
    result = asyncio.run(engine.run_task("budget"))
    assert result["status"] == "stopped"
    assert result["stop_reason"] == "budget"
    assert provider.calls == 1
    assert any(e["type"] == "usage_limit" for e in events)
    assert not any(e["type"] == "action" for e in events)


class AskProvider(Provider):
    name = "ask"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        yield json.dumps({"action": {"type": "ask", "text": "Need input"}})


def test_stop_while_waiting_for_user_input():
    async def scenario():
        engine, rt, store, events, control = make_engine(provider=AskProvider())
        asked = asyncio.Event()

        async def on_event(ev):
            if ev["type"] == "ask":
                asked.set()

        control["on_event"] = on_event
        engine.start_task("ask me")
        await asyncio.wait_for(asked.wait(), timeout=2)
        await asyncio.wait_for(engine.stop("user"), timeout=2)
        assert engine.session.status == "stopped"
        assert engine.state == "idle"
        assert any(e["type"] == "stopped" for e in events)

    asyncio.run(scenario())


def test_confirmation_request_id_validation_and_pending_snapshot():
    async def scenario():
        engine, rt, store, events, control = make_engine()
        checked = asyncio.Event()
        seen = {}

        async def on_event(ev):
            if ev["type"] == "confirm_request":
                rid = ev["data"]["request_id"]
                seen["rid"] = rid
                snapshot = engine.status()["confirmation"]
                assert snapshot is not None and snapshot["request_id"] == rid
                seen["wrong"] = engine.resolve_confirmation(True, "not-the-id")
                seen["right"] = engine.resolve_confirmation(True, rid)
                checked.set()

        control["on_event"] = on_event
        result = await asyncio.wait_for(engine.run_task("Send a message: confirm me"), timeout=4)
        assert checked.is_set()
        assert seen["wrong"] is False
        assert seen["right"] is True
        assert result["status"] == "done"
        assert rt.desktop.messages == ["confirm me"]
        assert engine.status()["confirmation"] is None

    asyncio.run(scenario())


class BlockedChunkProvider(Provider):
    name = "blocked-chunk"
    streaming = True

    def __init__(self):
        super().__init__()
        self.calls = 0

    async def stream_raw(self, ctx: PlanContext):
        self.calls += 1
        if self.calls == 1:
            yield json.dumps(
                {
                    "thought": "batch",
                    "message": "",
                    "actions": [
                        {"type": "type", "text": "rm -rf /"},
                        {"type": "done", "text": "must not run in the same chunk"},
                    ],
                }
            )
            return
        yield json.dumps({"action": {"type": "done", "text": "safe finish"}})


def test_action_chunk_cannot_bypass_safety(tmp_path):
    provider = BlockedChunkProvider()
    engine, rt, store, events, control = make_engine(tmp_path, provider=provider)
    result = asyncio.run(engine.run_task("chunk safety"))
    assert result["status"] == "done"
    assert provider.calls == 2
    blocked = [e for e in events if e["type"] == "action" and e["data"].get("blocked")]
    assert len(blocked) == 1
    assert blocked[0]["data"]["action"]["type"] == "type"
    assert not any(e["type"] == "confirm_request" for e in events)
    assert any(e["type"] == "done" and e["data"]["text"] == "safe finish" for e in events)


class MalformedActionProvider(Provider):
    name = "malformed"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        yield json.dumps({"action": {"type": "click"}})


def test_streaming_malformed_action_reports_error(tmp_path):
    engine, rt, store, events, control = make_engine(tmp_path, provider=MalformedActionProvider())
    result = asyncio.run(engine.run_task("bad action"))
    assert result["status"] == "error"
    errors = [e for e in events if e["type"] == "error"]
    assert errors and "invalid JSON action" in errors[0]["data"]["message"]


class SlowProvider(Provider):
    name = "slow"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        await asyncio.sleep(10)
        yield json.dumps({"action": {"type": "done", "text": "never"}})


class TakeoverRuntime(VirtualRuntime):
    mode = "real"

    def __init__(self):
        super().__init__()
        self._i = 0

    def cursor_pos(self):
        pos = (0, 0) if self._i == 0 else (100, 0)
        self._i += 1
        return pos


def test_mouse_takeover_pauses_and_stop_cleans_up():
    async def scenario():
        runtime = TakeoverRuntime()
        engine, rt, store, events, control = make_engine(provider=SlowProvider(), runtime=runtime)
        paused = asyncio.Event()

        async def on_event(ev):
            if ev["type"] == "state" and ev["data"].get("state") == "paused":
                paused.set()

        control["on_event"] = on_event
        engine.start_task("wait for tokens")
        await asyncio.wait_for(paused.wait(), timeout=3)
        assert engine.state == "paused"
        await asyncio.wait_for(engine.stop("user"), timeout=2)
        assert engine.session.status == "stopped"
        assert engine.state == "idle"

    asyncio.run(scenario())


@pytest.mark.parametrize("movement", ["stalled", "stalled_buffer", "same_chunk", "safety", "buffered", "agent_only"])
def test_mouse_takeover_between_steps_discards_stale_key(movement):
    class Desktop(VirtualRuntime):
        mode = "real"
        pos = (0, 0)

        def cursor_pos(self):
            return self.pos

        async def execute(self, action, **kwargs):
            if action.type == "move":
                self.pos = (action.x, action.y)
            return await super().execute(action, **kwargs)

    async def scenario():
        runtime = Desktop()
        resumed = asyncio.Event()
        cleaned = asyncio.Event()

        class TwoSteps(Provider):
            async def stream_raw(self, ctx):
                if not ctx.history:
                    # A stale second action in the same chunk is never dispatched.
                    yield '{"actions":[{"type":"move","x":120,"y":120},{"type":"key","keys":"left"}]}'
                    return
                if resumed.is_set() or len(ctx.history) > 1:
                    if movement.startswith("stalled"):
                        assert cleaned.is_set()
                    yield '{"type":"done","text":"Fresh screen"}'
                    return
                if movement.startswith("stalled"):
                    yield '{"type":"key",'
                    await asyncio.sleep(0)
                    runtime.pos = (400, 400)
                    try:
                        await asyncio.Event().wait()
                    finally:
                        # The next request must wait even if Resume arrives during cleanup.
                        await asyncio.wait_for(resumed.wait(), 2)
                        cleaned.set()
                yield '{"type":"key","keys":"left"}'

        settings = Settings(provider="mock", stream_actions=movement not in {"buffered", "stalled_buffer"},
                            step_delay_ms=0, ui_settle=False, takeover_guard=True)
        engine, _, store, events, control = make_engine(settings=settings, runtime=runtime, provider=TwoSteps())

        async def on_event(event):
            data = event["data"]
            if event["type"] == "action" and data["action"]["type"] == "move":
                if movement in {"same_chunk", "buffered"}:
                    runtime.pos = (400, 400)
            if event["type"] == "safety" and data["step"] == 2 and movement == "safety":
                runtime.pos = (400, 400)
            if event["type"] == "state" and data.get("reason") == "mouse_takeover":
                await engine.resume()
            if event["type"] == "state" and data.get("reason") == "user_resumed":
                resumed.set()

        control["on_event"] = on_event
        try:
            result = await asyncio.wait_for(engine.run_task("Follow the pointer"), 4)
            assert result["status"] == "done"
            paused = [e for e in events if e["type"] == "state" and e["data"].get("reason") == "mouse_takeover"]
            assert len(paused) == (0 if movement == "agent_only" else 1)
            observations = [e for e in events if e["type"] == "observation"]
            assert len(observations) == (2 if movement in {"same_chunk", "buffered"} else 3)
            keys = [e for e in events if e["type"] == "action" and e["data"]["action"]["type"] == "key"]
            assert len(keys) == (1 if movement == "agent_only" else 0)
        finally:
            await engine.close()
            store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("move_after_approval", [False, True])
def test_approval_click_is_not_takeover_but_subsequent_motion_is(move_after_approval):
    class Keys(Provider):
        async def stream_raw(self, ctx):
            if len(ctx.history) < 2:
                yield json.dumps({"type": "key", "keys": ("down", "left")[len(ctx.history)]})
            else:
                yield '{"type":"done"}'

    class Desktop(VirtualRuntime):
        mode = "real"
        sequence = 1

        def cursor_pos(self):
            return (100, 100)

        def physical_mouse_seq(self):
            return self.sequence

        def pointer_press_count(self):
            return self.sequence

        def approval_click_seq(self, before):
            return self.sequence if self.sequence == before + 1 else None

    async def scenario():
        settings = Settings(provider="mock", policy="strict", step_delay_ms=0, ui_settle=False)
        engine, runtime, store, events, control = make_engine(
            settings=settings, runtime=Desktop(), provider=Keys(),
        )

        async def on_event(event):
            if event["type"] == "confirm_request":
                runtime.sequence += 1  # physical click on the approval button
                assert engine.resolve_confirmation(True, event["data"]["request_id"], hud_click=True)
                if runtime.sequence == 3 and move_after_approval:
                    runtime.sequence += 1
            if event["type"] == "state" and event["data"]["state"] == "paused":
                await engine.stop()

        control["on_event"] = on_event
        try:
            result = await asyncio.wait_for(engine.run_task("Use the arrow keys"), 4)
            assert [e["data"]["category"] for e in events if e["type"] == "confirm_request"] == ["strict", "strict"]
            assert [e["data"]["action"]["keys"] for e in events
                    if e["type"] == "action" and e["data"]["action"]["type"] == "key"] == (
                        ["down"] if move_after_approval else ["down", "left"]
                    )
            assert result["status"] == ("stopped" if move_after_approval else "done")
        finally:
            await engine.close()
            store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("interrupt_at", ["safety", "confirm_result"])
def test_stop_before_dispatch_prevents_input(streaming, interrupt_at):
    async def scenario():
        settings = Settings(provider="mock", stream_actions=streaming, step_delay_ms=0, cursor_speed=0)
        # The deadline guards against deadlock, not the CI runner's disk latency.
        engine, rt, _, events, control = make_engine(settings=settings)

        async def interrupt(ev):
            if ev["type"] == interrupt_at:
                await engine.stop("user")

        control["on_event"] = interrupt
        result = await asyncio.wait_for(engine.run_task("Send a message: interrupt"), timeout=4)
        assert result["status"] == "stopped"
        assert result["stop_reason"] == "user"
        assert not rt.desktop.messages
        types = [ev["type"] for ev in events]
        assert types.count("stop_requested") == 1
        stop = types.index("stop_requested")
        assert types[stop - 1] == interrupt_at
        if interrupt_at == "confirm_result":
            assert events[stop - 1]["data"]["approved"] is True
            assert rt.desktop.draft == "interrupt"
        assert not any(ev["type"] in {"action", "confirm_request", "done"} for ev in events[stop:])

    asyncio.run(scenario())


class BatchedProvider(Provider):
    async def stream_raw(self, ctx):
        if ctx.corrections:
            yield json.dumps({"type": "done", "text": ctx.corrections[-1]})
        else:
            yield json.dumps({"actions": [
                {"type": "noop"},
                {"type": "annotate", "shape": "circle", "x": 10, "y": 10},
                {"type": "done", "text": "stale"},
            ]})


@pytest.mark.parametrize("streaming", [True, False])
def test_guidance_invalidates_rest_of_batch(streaming):
    async def scenario():
        settings = Settings(provider="mock", stream_actions=streaming, step_delay_ms=0)
        engine, rt, _, events, control = make_engine(provider=BatchedProvider(), settings=settings)

        async def correct(ev):
            if ev["type"] == "action" and ev["data"]["action"]["type"] == "noop":
                await engine.send_message("skip annotation")

        control["on_event"] = correct
        result = await asyncio.wait_for(engine.run_task("annotate"), timeout=4)
        assert result["status"] == "done"
        assert not rt.desktop.annotations
        assert [e["data"]["text"] for e in events if e["type"] == "done"] == ["skip annotation"]

    asyncio.run(scenario())


def test_step_limit_applies_inside_a_batch(tmp_path):
    settings = Settings(provider="mock", max_steps=1, step_delay_ms=0)
    engine, rt, _, events, _ = make_engine(tmp_path, provider=BatchedProvider(), settings=settings)
    result = asyncio.run(engine.run_task("annotate"))
    assert result["status"] == "error"
    assert result["steps"] == 1
    assert not rt.desktop.annotations
    assert any(e["type"] == "error" and "maximum" in e["data"]["message"] for e in events)


def test_guidance_during_mouse_takeover_waits_for_idle_and_recaptures():
    async def scenario():
        engine, rt, _, events, control = make_engine(provider=BatchedProvider(), runtime=TakeoverRuntime())

        async def correct(ev):
            if ev["type"] == "state" and ev["data"]["state"] == "paused":
                await engine.send_message("skip annotation")

        control["on_event"] = correct
        result = await asyncio.wait_for(engine.run_task("annotate"), timeout=4)
        assert result["status"] == "done"
        assert not rt.desktop.annotations
        assert [e["type"] for e in events if e["type"] in {"observation", "action", "state"}] == [
            "state", "observation", "state", "state", "observation", "action", "state",
        ]
        assert any(e["type"] == "state" and e["data"].get("reason") == "user_idle" for e in events)

    asyncio.run(scenario())


@pytest.mark.parametrize("streaming", [True, False])
def test_guidance_wakes_stalled_turn_and_preserves_usage(streaming):
    async def scenario():
        started = asyncio.Event()
        snapshots = []

        class StalledProvider(Provider):
            async def stream_raw(self, ctx):
                snapshots.append(ctx.corrections)
                if not ctx.corrections:
                    self.last_usage = Usage(input_tokens=7)
                    started.set()
                    await asyncio.Event().wait()
                elif not ctx.history:
                    yield '{"type":"noop"}'
                else:
                    yield '{"type":"done"}'

        settings = Settings(provider="mock", stream_actions=streaming, step_delay_ms=0)
        engine, _, _, _, _ = make_engine(provider=StalledProvider(), settings=settings)
        task = asyncio.create_task(engine.run_task("wait"))
        await asyncio.wait_for(started.wait(), timeout=2)
        assert await engine.send_message("new target")
        result = await asyncio.wait_for(task, timeout=4)
        assert result["status"] == "done"
        assert result["input_tokens"] == 7
        assert snapshots == [[], ["new target"], ["new target"]]
        assert engine._stream_task is None

    asyncio.run(scenario())


def test_guidance_retires_pending_confirmation():
    class DraftProvider(MockProvider):
        def _plan(self, ctx):
            if ctx.corrections:
                return {"type": "done", "text": "draft"}
            return super()._plan(ctx)

    async def scenario():
        engine, rt, _, events, control = make_engine(provider=DraftProvider())
        stale_approvals = []

        async def correct(ev):
            if ev["type"] == "confirm_request":
                await engine.send_message("keep this as a draft")
                stale_approvals.append(engine.resolve_confirmation(True, ev["data"]["request_id"]))

        control["on_event"] = correct
        result = await asyncio.wait_for(engine.run_task("Send a message: keep"), timeout=4)
        assert result["status"] == "done"
        assert rt.desktop.draft == "keep" and not rt.desktop.messages
        assert stale_approvals == [False]
        assert engine.status()["confirmation"] is None
        assert any(e["type"] == "confirm_result" and e["data"]["superseded"] for e in events)

    asyncio.run(scenario())
