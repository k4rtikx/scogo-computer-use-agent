"""Direct Codex lifecycle and dispatch, without a CLI, network, or real desktop."""

import asyncio
from contextlib import asynccontextmanager

from PIL import Image

from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult, Runtime
from openskydive.config import Settings
from openskydive.store import Store


class FakeServer:
    def __init__(self, *, split=False):
        self.events = asyncio.Queue()
        self.split = split
        self.release = None
        self.waiting = asyncio.Event()
        self.started = self.closed = False
        self.threads = []
        self.turns = []
        self.screens = []
        self.unsubscribed = []

    async def start(self):
        assert not self.closed
        self.started = True

    async def aclose(self):
        self.closed = True

    async def request(self, method, params):
        assert self.started and not self.closed
        if method == "thread/start":
            assert params["ephemeral"] is True
            thread = f"t{len(self.threads) + 1}"
            self.threads.append(thread)
            return {"thread": {"id": thread}, "serviceTier": "default",
                    "sandbox": {"type": "readOnly", "networkAccess": False}, "approvalPolicy": "never"}
        thread = params["threadId"]
        if method == "thread/unsubscribe":
            self.unsubscribed.append(thread)
            return {"status": "unsubscribed"}
        assert method == "turn/start"
        self.turns.append(thread)
        screen, = [part["url"] for part in params["input"] if part["type"] == "image"]
        self.screens.append(screen)
        nth = self.turns.count(thread)
        turn = f"r{len(self.turns)}"
        ids = {"threadId": thread, "turnId": turn}
        item = {"type": "agentMessage", "id": f"i{turn}", "phase": "final_answer"}

        def notify(name, **fields):
            self.events.put_nowait({"method": name, "params": {**ids, **fields}})

        prefix = '{"steps":[{"type":"key","keys":"ctrl+l"}'
        partial = self.split and nth == 1
        suffix = (
            ',{"type":"type","text":"2048"},{"type":"done","text":"Too early"}]}' if partial else "]}"
        )
        answer = prefix + suffix if nth == 1 else '{"steps":[{"type":"done","text":"Verified"}]}'
        notify("item/started", item={**item, "text": ""})
        notify("item/agentMessage/delta", itemId=item["id"], delta=prefix if partial else answer)

        def finish():
            if partial:
                notify("item/agentMessage/delta", itemId=item["id"], delta=suffix)
            notify("item/completed", item={**item, "text": answer})
            last = {"inputTokens": 10, "outputTokens": 3, "totalTokens": 13}
            total = {k: n * nth for k, n in last.items()}
            notify("thread/tokenUsage/updated", tokenUsage={"last": last, "total": total})
            notify("turn/completed", turn={"id": turn, "status": "completed", "items": []})

        if partial:
            self.release = finish
            self.waiting.set()
        else:
            finish()
        return {"turn": {"id": turn}}


class Desktop(Runtime):
    mode = "virtual"
    size = (640, 400)

    def __init__(self, server):
        self.server = server
        self.inputs = []
        self.observations = []

    async def capture(self):
        self.observations.append(len(self.inputs))
        return Image.new("RGB", self.size, "white" if self.inputs else "black")

    async def execute(self, action, **kwargs):
        self.inputs.append(action.keys or action.text)
        return ActionResult(True, "Delivered")


@asynccontextmanager
async def _engine(monkeypatch, *, split=False):
    async def no_cli(*args, **kwargs):
        raise AssertionError("Unexpected process launch")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_cli)
    server = FakeServer(split=split)
    desktop = Desktop(server)
    store = Store(":memory:")
    settings = Settings(provider="codex", step_delay_ms=0, local_fast_commands=False, max_steps=5)
    engine = AgentEngine(settings, desktop, store)
    engine._codex_server = server
    try:
        yield engine, server, desktop
    finally:
        await engine.close()
        store.close()


def test_codex_reuses_process_and_isolates_identical_tasks(monkeypatch):
    async def scenario():
        async with _engine(monkeypatch) as (engine, server, desktop):
            for _ in range(2):
                result = await asyncio.wait_for(engine.run_task("Focus the address bar"), 5)
                assert result["status"] == "done", result["events"]
                assert (result["input_tokens"], result["output_tokens"]) == (20, 6)
                assert not server.closed
            assert server.turns == ["t1", "t1", "t2", "t2"]
            assert server.unsubscribed == ["t1", "t2"]
            assert desktop.inputs == ["ctrl+l", "ctrl+l"]
            assert server.screens[0] != server.screens[1]
        assert server.closed

    asyncio.run(scenario())


def test_codex_does_not_dispatch_a_split_batch(monkeypatch):
    async def scenario():
        async with _engine(monkeypatch, split=True) as (engine, server, desktop):
            task = asyncio.create_task(engine.run_task("Put 2048 in the address bar"))
            await asyncio.wait_for(server.waiting.wait(), 5)
            assert not desktop.inputs and not task.done()
            server.release()
            result = await asyncio.wait_for(task, 5)
            assert result["status"] == "error", result["events"]
            assert desktop.inputs == []
            assert server.turns == ["t1"]
            assert not any(e["type"] == "done" for e in result["events"])

    asyncio.run(scenario())
