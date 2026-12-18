"""Exercise private Codex stdio without an account, network, CLI or real desktop."""

import asyncio
import base64
import json
from io import BytesIO
from pathlib import Path

from PIL import Image
import pytest

from openskydive.config import Settings
from openskydive.providers import codex, codex_server
from openskydive.providers.base import PlanContext, ProviderError
from openskydive.providers.factory import create_provider


def _ctx(*, vision=False):
    return PlanContext(
        "在地址栏输入 2048，不要回车", 2, Image.new("RGB", (1920, 1080)), (1920, 1080),
        metadata={"vision_only": vision, "active_window": "Private title"},
        history=[{"step": 1, "action": {"type": "key"}, "describe": "ctrl+l", "ok": True}],
        corrections=["Only type once."],
    )


class Stdio:
    """Respond via the actual JSONL reader, including notifications before RPC replies."""

    def __init__(self):
        self.writes = []
        self.returncode = None
        self.answer = '{"steps":[{"type":"click","x":500,"y":500,"label":"Search"}]}'
        self.accepted = True
        self.stall = None
        self.waited = False
        self.available = True
        self.sandbox = {"type": "readOnly", "networkAccess": False}
        self.started = asyncio.Event()
        self.stdin = self

    async def spawn(self, *args, cwd, env, **kw):
        self.args, self.cwd, self.env = args, Path(cwd), env
        self.stdout = asyncio.StreamReader(limit=kw["limit"])
        return self

    def receive(self, **message):
        self.stdout.feed_data(json.dumps(message).encode() + b"\n")

    def event(self, method, **params):
        self.receive(method=method, params={"threadId": "t", "turnId": "a", **params})

    def write(self, data):
        msg = json.loads(data)
        self.writes.append(msg)
        name = msg.get("method")
        if not name or "id" not in msg:
            return
        result = {}
        if name == "model/list":
            result = {"data": [{"model": "gpt-6.3-astra", "serviceTiers": [{"id": "priority"}]}]
                      if self.available else []}
        elif name == "thread/start":
            tier = msg["params"]["serviceTier"] if self.accepted else "default"
            result = {"thread": {"id": "t"}, "serviceTier": tier,
                      "sandbox": self.sandbox, "approvalPolicy": "never"}
        elif name == "turn/start":
            self.started.set()
            if self.stall == "start":
                return
            result = {"turn": {"id": "a"}}
            if self.stall != "output":
                self.event("item/completed", threadId="old", item={"type": "agentMessage", "text": "bad"})
                self.event("item/completed", turnId="old", item={"type": "agentMessage", "text": "bad"})
                self.event("item/completed", item={"type": "agentMessage", "phase": "commentary", "text": "bad"})
                self.receive(method="item/commandExecution/requestApproval", id=99, params={})
                self.event("item/completed", item={"type": "agentMessage", "id": "f", "text": self.answer})
                self.event("thread/tokenUsage/updated", tokenUsage={"last": {"inputTokens": 13, "outputTokens": 8}})
                self.event("turn/completed", turn={"status": "completed", "id": "a"})
        self.receive(id=msg["id"], result=result)

    def params(self, method):
        return [m.get("params") for m in self.writes if m.get("method") == method]

    async def drain(self):
        pass

    def close(self):
        self.returncode = 0
        self.stdout.feed_eof()

    async def wait(self):
        self.waited = True
        return 0


@pytest.fixture
def cli(monkeypatch):
    fake = Stdio()
    monkeypatch.setattr(codex_server.shutil, "which", lambda _: "/bin/codex")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake.spawn)
    return fake


async def _collect(provider, ctx):
    try:
        return [json.loads(chunk) async for chunk in provider.stream_raw(ctx)]
    finally:
        await provider.aclose()


def test_codex_private_stdio_uses_images_in_memory_and_sends_only_final_answer(monkeypatch, cli):
    monkeypatch.setenv("OPENAI_API_KEY", "other-provider-secret")
    provider = create_provider(Settings(provider="codex", model="vision-model", l2_base_url="http://unused.invalid"))
    assert isinstance(provider, codex.CodexProvider)

    async def run():
        action = (await provider.plan(_ctx(vision=True))).action
        assert (action.x, action.y) == (960, 540)
        assert list(cli.cwd.iterdir()) == []
        await provider.aclose()

    asyncio.run(run())
    assert cli.waited and not cli.cwd.exists()
    assert cli.args[1:4] == ("app-server", "--listen", "stdio://")
    assert "OPENAI_API_KEY" not in cli.env and not any("2048" in s for s in cli.args)
    assert "features.computer_use=false" in cli.args and "features.shell_tool=false" in cli.args
    thread, = cli.params("thread/start")
    assert thread["ephemeral"] and thread["sandbox"] == "read-only"
    assert thread["environments"] == [] and thread["approvalPolicy"] == "never"
    assert thread["model"] == "vision-model" and thread["serviceTier"] == "default"
    turn, = cli.params("turn/start")
    frame, prompt = turn["input"]
    assert "在地址栏输入 2048" in prompt["text"] and "Only type once." in prompt["text"]
    assert "ctrl+l" in prompt["text"] and "Private title" not in prompt["text"]
    assert frame["type"] == "image" and frame["url"].startswith("data:image/jpeg;base64,")
    with Image.open(BytesIO(base64.b64decode(frame["url"].split(",")[1]))) as im:
        assert im.size == (1280, 720)
    assert any(m.get("id") == 99 and "error" in m for m in cli.writes)
    assert provider.last_usage.total_tokens == 21


@pytest.mark.parametrize("answer", [
    "", "Sure, I will do that.", '{"steps":[{"type":"click","x":3',
    '{"steps":[{"type":"open_app","text":"notes"}]}',
    '{"steps":[{"type":"type","text":"x"},{"type":"key","keys":"enter"}]}',
    '{"steps":[{"type":"click","x":9000,"y":4}]}',
])
def test_incomplete_unsafe_or_invalid_codex_turn_never_acts(cli, answer):
    cli.answer = answer
    with pytest.raises(ProviderError):
        asyncio.run(_collect(codex.CodexProvider(), _ctx(vision=True)))
    assert cli.waited


@pytest.mark.parametrize("stall", ["start", "output"])
@pytest.mark.parametrize("cancel", [True, False])
def test_codex_interruption_reaps_child_and_ignores_old_turn(cli, stall, cancel):
    if not cancel and stall == "start":
        # Simulate a broken connection during startup, before a turn ID exists.
        original = cli.write

        def disconnect(data):
            original(data)
            if cli.started.is_set():
                cli.stdout.feed_eof()

        cli.write = disconnect
    cli.stall = stall

    async def run():
        provider = codex.CodexProvider(timeout=10 if cancel else 0.02)
        task = asyncio.create_task(_collect(provider, _ctx()))
        await asyncio.wait_for(cli.started.wait(), 3)
        if cancel:
            if stall == "output":
                await asyncio.sleep(0.01)  # let the reader deliver the turn ID
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else ProviderError):
            await asyncio.wait_for(task, 4)
        assert cli.waited and not cli.cwd.exists()
        if stall == "output":
            assert cli.params("turn/interrupt") == [{"threadId": "t", "turnId": "a"}]

    asyncio.run(run())


@pytest.mark.parametrize("available,accepted", [(False, True), (True, False), (True, True)])
def test_fast_requires_catalog_support_and_acknowledgement(cli, available, accepted):
    cli.available, cli.accepted = available, accepted
    provider = create_provider(Settings(provider="codex", codex_fast=True))
    if available and accepted:
        asyncio.run(_collect(provider, _ctx()))
        assert cli.params("thread/start")[0]["serviceTier"] == "priority"
        assert cli.params("turn/start")
    else:
        with pytest.raises(ProviderError):
            asyncio.run(_collect(provider, _ctx()))
        assert not cli.params("turn/start")


@pytest.mark.parametrize("sandbox", [{}, {"type": "workspaceWrite"}, {"type": "readOnly", "networkAccess": True}])
def test_codex_checks_sandbox_before_sending_screen(cli, sandbox):
    cli.sandbox = sandbox
    with pytest.raises(ProviderError, match="sandbox"):
        asyncio.run(_collect(codex.CodexProvider(), _ctx()))
    assert not cli.params("turn/start")


def test_unphased_answer_cannot_act_before_turn_success(cli):
    cli.stall = "output"

    async def run():
        provider = codex.CodexProvider(timeout=3)
        first = asyncio.create_task(anext(provider.stream_raw(_ctx())))
        await asyncio.wait_for(cli.started.wait(), 3)
        cli.event("item/completed", item={"type": "agentMessage", "text": cli.answer})
        cli.event("turn/completed", turn={"id": "a", "status": "failed"})
        with pytest.raises(ProviderError, match="did not complete"):
            await first
        await provider.aclose()

    asyncio.run(run())


def test_codex_restarts_on_correction_and_enforces_review_only(cli):
    async def run():
        provider = codex.CodexProvider()
        ctx = _ctx()
        ctx.metadata["review_only"] = True
        click = cli.answer
        cli.answer = '{"steps":[{"type":"done","text":"Checked"}]}'
        try:
            assert (await provider.plan(ctx)).action.type == "done"
            ctx.corrections.append("Check the new screen.")
            cli.answer = click
            with pytest.raises(ProviderError, match="single allowed action"):
                await provider.plan(ctx)
        finally:
            await provider.aclose()

    asyncio.run(run())
    assert len(cli.params("thread/start")) == len(cli.params("thread/unsubscribe")) == 2
    second = cli.params("turn/start")[1]
    assert "Check the new screen." in second["input"][-1]["text"]
    steps = second["outputSchema"]["properties"]["steps"]
    assert steps["minItems"] == steps["maxItems"] == 1
    variant, = steps["items"]["anyOf"]
    assert variant["properties"]["type"]["enum"] == ["ask", "done"]


def test_codex_drops_the_ephemeral_thread_after_hints_or_control_feedback(cli):
    async def run():
        provider = codex.CodexProvider()
        ctx = _ctx()
        try:
            for meta in ({"control_hints": [["Button", "Save document", 999, 500]]},
                         {"control_feedback": "partial"}, {}):
                ctx.metadata = meta
                await provider.plan(ctx)
        finally:
            await provider.aclose()

    asyncio.run(run())
    assert len(cli.params("initialize")) == 1
    assert len(cli.params("thread/start")) == len(cli.params("thread/unsubscribe")) == 3
    hints, feedback, plain = [turn["input"][-1]["text"] for turn in cli.params("turn/start")]
    assert '"Save document",1000,' in hints and "Save document" not in feedback
    assert "No input was sent" in feedback
    assert "Save document" not in plain and "No input was sent" not in plain


def test_codex_bounds_thread_history_and_refreshes_on_instruction_change(cli):
    async def run():
        provider = codex.CodexProvider()
        ctx = _ctx()
        ctx.screen = Image.new("RGB", (64, 36))
        ctx.prev_screen = ctx.screen
        try:
            for _ in range(13):
                await provider.plan(ctx)
            ctx.instructions = "Use the keyboard only."
            await provider.plan(ctx)
        finally:
            await provider.aclose()

    asyncio.run(run())
    assert len(cli.params("initialize")) == 1
    assert len(cli.params("thread/start")) == len(cli.params("thread/unsubscribe")) == 3
    assert [len(t["input"]) for t in cli.params("turn/start")] == [3] + [2] * 11 + [3, 3]


@pytest.mark.parametrize("failure", ["conflict", "retry", "interrupted", "duplicate", "disconnect"])
def test_partial_plan_is_never_replayed_or_marked_done_on_failure(cli, failure):
    cli.stall = "output"

    async def run():
        provider = codex.CodexProvider(timeout=3)
        stream = provider.stream_raw(_ctx())
        first = asyncio.create_task(anext(stream))
        await asyncio.wait_for(cli.started.wait(), 3)
        item = {"type": "agentMessage", "phase": "final_answer", "id": "f"}
        prefix = '{"steps":[{"type":"key","keys":"ctrl+l"}'
        cli.event("item/started", item=item)
        cli.event("item/agentMessage/delta", itemId="f", delta=prefix)
        await asyncio.sleep(0)
        assert not first.done()
        if failure == "conflict":
            cli.event("item/completed", item={**item, "text": cli.answer})
        elif failure == "retry":
            cli.event("error", willRetry=True)
        elif failure == "interrupted":
            text = prefix + "]}"
            cli.event("item/completed", item={**item, "text": text})
            cli.event("turn/completed", turn={"status": "interrupted", "id": "a"})
        elif failure == "duplicate":
            cli.event("item/completed", item={**item, "text": prefix + "]}"})
            cli.stdout.feed_data(b'{"method":"turn/completed","params":{"threadId":"old","threadId":"t",'
                                 b'"turnId":"a","turn":{"status":"completed","id":"a"}}}\n')
        else:
            cli.stdout.feed_eof()
        with pytest.raises(ProviderError):
            await first
        await provider.aclose()

    asyncio.run(run())
    assert len(cli.params("turn/start")) == 1
    assert cli.waited
