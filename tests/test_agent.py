import asyncio
import json

import pytest

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.providers.base import PlanContext, Provider, ProviderError, Usage
from openskydive.store import Store


def make_engine(tmp_path=None, *, provider=None, settings=None):
    settings = settings or Settings(provider="mock", step_delay_ms=0, cursor_speed=0)
    runtime = VirtualRuntime()
    # Tests of deadlines and callback ordering should not depend on disk latency.
    store = Store(tmp_path / "test.db" if tmp_path is not None else ":memory:")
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


def run(tmp_path, task, **kwargs):
    engine, runtime, store, events, control = make_engine(tmp_path, **kwargs)
    result = asyncio.run(engine.run_task(task))
    return engine, runtime, store, events, control, result


def test_notes_task_end_to_end(tmp_path):
    engine, rt, store, events, control, result = run(tmp_path, "Write a note: hello world")
    assert result["status"] == "done"
    assert rt.desktop.notes_text == "hello world"
    types = [e["type"] for e in events]
    assert "task" in types and "action" in types and "done" in types and "session_end" in types
    sess = store.get_session(result["session_id"])
    assert sess["status"] == "done" and sess["step_count"] == 3
    stored = store.get_events(result["session_id"])
    assert any(e["type"] == "done" for e in stored)


def test_streaming_disabled_path(tmp_path):
    settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, stream_actions=False)
    engine, rt, store, events, control, result = run(tmp_path, "Write a note: offline stream", settings=settings)
    assert result["status"] == "done"
    assert rt.desktop.notes_text == "offline stream"


def test_send_message_requires_confirmation_and_approve(tmp_path):
    engine, rt, store, events, control, result = run(tmp_path, "Send a message: launch is go")
    assert result["status"] == "done"
    assert rt.desktop.messages == ["launch is go"]
    confirm = [e for e in events if e["type"] == "confirm_request"]
    assert len(confirm) == 1
    assert confirm[0]["data"]["category"] == "external"
    assert any(e["type"] == "confirm_result" and e["data"]["approved"] for e in events)


def test_denied_send_message_does_not_send(tmp_path):
    engine, rt, store, events, control = make_engine(tmp_path)
    control["approve"] = False
    result = asyncio.run(engine.run_task("Send a message: do not send this"))
    assert result["status"] == "done"
    assert rt.desktop.messages == []
    assert rt.desktop.draft == "do not send this"
    assert any(e["type"] == "confirm_result" and e["data"]["approved"] is False for e in events)
    assert any(e["type"] == "action" and e["data"].get("denied") for e in events)


def test_delete_file_confirmation_and_deny(tmp_path):
    engine, rt, store, events, control = make_engine(tmp_path)
    control["approve"] = False
    result = asyncio.run(engine.run_task("Delete roadmap.md"))
    assert result["status"] == "done"
    assert "roadmap.md" in rt.desktop.files
    confirm = [e for e in events if e["type"] == "confirm_request"]
    assert len(confirm) == 1 and confirm[0]["data"]["category"] == "destructive"

    engine2, rt2, _, events2, control2 = make_engine(tmp_path / "second")
    result2 = asyncio.run(engine2.run_task("Delete roadmap.md"))
    assert result2["status"] == "done"
    assert "roadmap.md" not in rt2.desktop.files
    assert rt2.desktop.files == ["expenses.csv", "photo.png", "notes.txt"]


def test_annotate_task(tmp_path):
    engine, rt, store, events, control, result = run(tmp_path, "Annotate the photo")
    assert result["status"] == "done"
    assert len(rt.desktop.annotations) == 1
    assert any(e["type"] == "annotation" for e in events)


def test_star_repo_task_requires_confirmation_and_stars(tmp_path):
    engine, rt, store, events, control, result = run(tmp_path, "⭐ Star wr-web/openskydive on GitHub")
    assert result["status"] == "done"
    assert rt.desktop.active_app == "browser"
    assert rt.desktop.starred and rt.desktop.stars == 1285
    confirm = [e for e in events if e["type"] == "confirm_request"]
    assert len(confirm) == 1 and confirm[0]["data"]["category"] == "external"
    assert any(e["type"] == "confirm_result" and e["data"]["approved"] for e in events)


def test_denied_star_repo_does_not_star(tmp_path):
    engine, rt, store, events, control = make_engine(tmp_path)
    control["approve"] = False
    result = asyncio.run(engine.run_task("Star the OpenSkydive repo on GitHub"))
    assert result["status"] == "done"
    assert rt.desktop.active_app == "browser"
    assert not rt.desktop.starred and rt.desktop.stars == 1284
    assert any(e["type"] == "confirm_result" and e["data"]["approved"] is False for e in events)


def test_stop_while_waiting_for_confirmation():
    async def scenario():
        engine, rt, store, events, control = make_engine()

        async def on_event(ev):
            if ev["type"] == "confirm_request":
                await engine.stop("esc_twice")

        control["on_event"] = on_event
        result = await asyncio.wait_for(engine.run_task("Send a message: stop me"), timeout=4)
        assert result["status"] == "stopped"
        assert result["stop_reason"] == "esc_twice"
        assert rt.desktop.messages == []
        assert rt.desktop.draft == "stop me"
        assert [e["type"] for e in events if e["type"] in {"confirm_request", "stop_requested", "stopped"}] == [
            "confirm_request", "stop_requested", "stopped",
        ]
        assert any(e["type"] == "stopped" and e["data"]["reason"] == "esc_twice" for e in events)
        assert engine.state == "idle"

    asyncio.run(scenario())


class AskProvider(Provider):
    name = "ask-test"
    streaming = True

    def __init__(self):
        super().__init__()
        self.calls = 0
        self.second_corrections = None
        self.second_memories = None

    async def stream_raw(self, ctx: PlanContext):
        self.calls += 1
        if self.calls == 1:
            yield json.dumps({"thought": "need input", "action": {"type": "ask", "text": "Which file?"}})
            return
        self.second_corrections = list(ctx.corrections)
        self.second_memories = list(ctx.memories)
        yield json.dumps({"action": {"type": "done", "text": "got it"}})


def test_ask_action_waits_for_user_reply_and_captures_memory():
    async def scenario():
        provider = AskProvider()
        engine, rt, store, events, control = make_engine(provider=provider)

        async def on_event(ev):
            if ev["type"] == "ask":
                await engine.send_message("Remember that I prefer roadmap.md")

        control["on_event"] = on_event
        result = await asyncio.wait_for(engine.run_task("Pick a file"), timeout=4)
        assert result["status"] == "done"
        assert provider.calls == 2
        assert provider.second_corrections == ["Remember that I prefer roadmap.md"]
        assert "I prefer roadmap.md" in provider.second_memories
        assert store.list_memories_text() == ["I prefer roadmap.md"]
        assert any(e["type"] == "ask" for e in events)
        assert any(e["type"] == "memory" for e in events)

    asyncio.run(scenario())


class PipelinedProvider(Provider):
    name = "pipeline-test"
    streaming = True

    def __init__(self):
        super().__init__()
        self.release = asyncio.Event()
        self.finished = False

    async def stream_raw(self, ctx: PlanContext):
        yield json.dumps({"thought": "annotate first", "action": {"type": "annotate", "shape": "circle", "x": 100, "y": 100, "text": "first"}})
        yield "\n"
        await self.release.wait()
        self.finished = True
        yield json.dumps({"action": {"type": "done", "text": "streamed finish"}})


def test_streaming_executes_action_before_stream_ends():
    async def scenario():
        provider = PipelinedProvider()
        engine, rt, store, events, control = make_engine(provider=provider)

        async def on_event(ev):
            if ev["type"] == "action" and (ev["data"].get("action") or {}).get("type") == "annotate" and ev["data"].get("ok"):
                provider.release.set()

        control["on_event"] = on_event
        result = await asyncio.wait_for(engine.run_task("annotate then finish"), timeout=4)
        assert result["status"] == "done"
        assert provider.finished is True
        assert len(rt.desktop.annotations) == 1
        action_types = [e["data"]["action"]["type"] for e in events if e["type"] == "action"]
        assert action_types == ["annotate", "done"]

    asyncio.run(scenario())


class BadJSONProvider(Provider):
    name = "bad-json"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        yield "I cannot produce JSON right now."


def test_invalid_model_output_reports_error(tmp_path):
    engine, rt, store, events, control, result = run(tmp_path, "do something", provider=BadJSONProvider())
    assert result["status"] == "error"
    err = [e for e in events if e["type"] == "error"]
    assert err and "JSON" in err[0]["data"]["message"]


class BudgetProvider(Provider):
    name = "budget"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        self.last_usage = Usage(input_tokens=8, output_tokens=5, total_tokens=13)
        yield json.dumps({"action": {"type": "done", "text": "would finish"}})


def test_token_budget_stops_session(tmp_path):
    settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, budget_tokens=10)
    engine, rt, store, events, control, result = run(tmp_path, "use tokens", provider=BudgetProvider(), settings=settings)
    assert result["status"] == "stopped"
    assert result["stop_reason"] == "budget"
    assert result["input_tokens"] == 8 and result["output_tokens"] == 5
    assert any(e["type"] == "usage_limit" for e in events)


class SlowProvider(Provider):
    name = "slow"
    streaming = True

    def __init__(self):
        super().__init__()
        self.started = asyncio.Event()
        self.cancelled = False

    async def stream_raw(self, ctx: PlanContext):
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        yield json.dumps({"action": {"type": "done", "text": "never"}})


@pytest.mark.parametrize("streaming", [True, False])
def test_stop_cancels_inflight_model_stream(streaming):
    async def scenario():
        settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, stream_actions=streaming)
        provider = SlowProvider()
        engine, rt, store, events, control = make_engine(provider=provider, settings=settings)
        engine.start_task("wait forever")
        await asyncio.wait_for(provider.started.wait(), timeout=2)
        await asyncio.wait_for(engine.stop("user"), timeout=2)
        assert provider.cancelled
        assert engine.stop_reason == "user"
        assert engine.session.status == "stopped"
        assert engine.state == "idle"
        assert engine._stream_task is None
        assert any(e["type"] == "stopped" for e in events)

    asyncio.run(scenario())


class ChunkProvider(Provider):
    name = "chunk-test"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        yield json.dumps(
            {
                "thought": "batched two-step plan",
                "message": "",
                "actions": [
                    {"type": "click", "x": 76, "y": 124, "label": "Notes app icon"},
                    {"type": "done", "text": "chunk done"},
                ],
            }
        )


def test_action_chunk_executes_sequentially(tmp_path):
    engine, rt, store, events, control, result = run(tmp_path, "chunk test", provider=ChunkProvider())
    assert result["status"] == "done"
    assert rt.desktop.active_app == "notes"
    kinds = [e["data"]["action"]["type"] for e in events if e["type"] == "action"]
    assert kinds == ["click", "done"]
    assert any(e["type"] == "done" and e["data"]["text"] == "chunk done" for e in events)


class PrevFrameProvider(Provider):
    name = "prev-frame-test"
    streaming = True

    def __init__(self):
        super().__init__()
        self.inner = __import__("openskydive.providers.mock", fromlist=["MockProvider"]).MockProvider()
        self.prev_sizes = []

    async def stream_raw(self, ctx: PlanContext):
        self.prev_sizes.append(None if ctx.prev_screen is None else ctx.prev_screen.size)
        async for chunk in self.inner.stream_raw(ctx):
            yield chunk


def test_temporal_context_passes_previous_frame(tmp_path):
    provider = PrevFrameProvider()
    settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, temporal_context=True)
    engine, rt, store, events, control, result = run(tmp_path, "Write a note: temporal", provider=provider, settings=settings)
    assert result["status"] == "done"
    assert len(provider.prev_sizes) == 3
    assert provider.prev_sizes[0] is None
    assert provider.prev_sizes[1] == (1280, 800)
    assert provider.prev_sizes[2] == (1280, 800)


def test_busy_and_empty_task_errors(tmp_path):
    async def scenario():
        engine, rt, store, events, control = make_engine(tmp_path, provider=AskProvider())

        async def on_ask(ev):
            if ev["type"] == "ask":
                with pytest.raises(Exception):
                    engine.start_task("another")
                await engine.send_message("go on")

        control["on_event"] = on_ask
        result = await engine.run_task("first")
        assert result["status"] == "done"
        with pytest.raises(ValueError):
            engine.start_task("   ")

    asyncio.run(scenario())
