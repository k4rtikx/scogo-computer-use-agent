"""The daemon can start, act and shut down independently of optional CUDA work."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

from openskydive import server
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client import holo
from openskydive.config import Settings, load_settings, save_settings
from openskydive.grounding import GroundingRefiner
from openskydive.store import Store


class PipeProcess:
    """Exercise the real supervisor, including asynchronous exit and correlation checks."""

    def __init__(self):
        self.stdin = self
        self.stdout = asyncio.StreamReader()
        self.written = []
        self.closed = False

    def write(self, data):
        assert not self.closed
        self.written.append(data)

    async def drain(self):
        pass

    def reply(self, **fields):
        self.stdout.feed_data(holo._line(**fields))

    def close(self):
        self.closed = True
        self.stdout.feed_eof()

    async def wait(self):
        assert self.closed


@pytest.fixture
def processes(monkeypatch):
    workers = []

    async def spawn():
        workers.append(PipeProcess())
        return workers[-1]

    monkeypatch.setattr(holo, "_spawn", spawn)
    return workers


def config(**fields):
    return Settings(grounder_base_url="local://holo", grounder_model="synthetic", holo_precision="nf4", **fields)


async def until(predicate):
    async def check():
        while not predicate():
            await asyncio.sleep(0.001)
    await asyncio.wait_for(check(), 3)


async def ready(worker, processes):
    await until(lambda: processes and not processes[-1].closed)
    child = processes[-1]
    child.reply(stage="weights")
    await until(lambda: worker.stage == "weights")
    child.reply(ready=True, allocated_mib=3000, total_mib=12000, secret="ignored")
    await until(lambda: worker.state == "ready")
    return child


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process lifetime")
def test_daemon_tracks_its_electron_owner_without_affecting_manual_start(monkeypatch):
    from openskydive.cli import _wait_for_desktop_exit

    async def run():
        monkeypatch.delenv("OPENSKYDIVE_SHELL_PID", raising=False)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(_wait_for_desktop_exit(), 0.02)
        with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE) as owner:
            monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", str(owner.pid))
            watcher = asyncio.create_task(_wait_for_desktop_exit())
            await asyncio.sleep(0.05)
            assert not watcher.done()
            owner.stdin.close()
            await asyncio.wait_for(watcher, 3)

    asyncio.run(run())


def test_preserve_old_config_and_keep_credentials_out_of_child(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENSKYDIVE_HOLO_4BIT", "1")
    for key in ("HF_TOKEN", "OPENSKYDIVE_GATEWAY_TOKEN", "DEEPSEEK_API_KEY", "PRIVATE_HEADER"):
        monkeypatch.setenv(key, "hidden-secret")
    assert "hidden-secret" not in str(holo._environment())
    settings = Settings(grounder_base_url="local://holo/", grounder_model="a")
    assert holo.HoloOptions.selected(settings).load_in_4bit
    settings.update({"holo_precision": "bf16", "holo_idle_minutes": 12, "holo_load": "manual"})
    restored = load_settings(save_settings(settings, tmp_path / "config.json"))
    assert not restored.holo_nf4 and restored.holo_idle_minutes == 12 and restored.holo_load == "manual"
    assert holo.HoloOptions.selected(replace(settings, provider="codex")) is None
    assert holo.HoloOptions.selected(replace(settings, grounder_base_url="https://example.com")) is None


def test_explicit_precision_overrides_the_cli_cold_budget_but_not_the_daemon_deadline(monkeypatch):
    for key in ("OPENSKYDIVE_HOLO_TIMEOUT_S", "OPENSKYDIVE_HOLO_4BIT", "OPENSKYDIVE_HOLO_ADAPTER"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENSKYDIVE_HOLO_MAX_PIXELS", "bad")
    selected = holo.HoloOptions.selected(config())
    standalone = GroundingRefiner(base_url="local://holo", holo_nf4=True)
    assert standalone.timeout_s == 90 and standalone.holo_max_pixels == selected.image_max_pixels == 2_097_152
    daemon = GroundingRefiner(base_url="local://holo", holo_nf4=True, holo_worker=holo.HoloWorker())
    assert daemon.timeout_s == holo._inference_timeout() == 8
    monkeypatch.setenv("OPENSKYDIVE_HOLO_4BIT", "1")
    assert GroundingRefiner(base_url="local://holo", holo_nf4=False).timeout_s == 8


def test_unavailable_real_worker_reports_only_a_diagnostic(tmp_path):
    # This also runs the module from disk and catches startup/import regressions without CUDA.
    with subprocess.Popen([sys.executable, "-B", "-u", "-m", "openskydive.holo_worker"],
                          env=holo._environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as proc:
        proc.stdin.write(holo._line(op="load", options={"model_dir": str(tmp_path / "private")}))
        proc.stdin.flush()
        try:
            assert proc.wait(timeout=10) != 0
        finally:
            if proc.poll() is None:
                proc.kill()
        assert json.loads(proc.stdout.read()) == {"error": "checkpoint"}
        assert not proc.stderr.read()


@pytest.mark.parametrize("stage,dependency,reason", [
    ("torch", "torch", "missing_dependency"),
    ("transformers", "transformers", "missing_dependency"),
    ("qwen", "transformers", "dependencies"),
])
def test_real_worker_identifies_the_failing_import_without_cuda(tmp_path, stage, dependency, reason):
    (tmp_path / "config.json").write_text("{}")
    # Exercise the real reply pipe with missing packages or an older Transformers.
    program = """
import sys, types
from openskydive.holo_worker import main
stage = sys.argv[1]
sys.modules['torch'] = None if stage == 'torch' else types.ModuleType('torch')
sys.modules['transformers'] = None
if stage == 'qwen':
    module = sys.modules['transformers'] = types.ModuleType('transformers')
    module.AutoProcessor = object()
    module.__file__ = 'private-path'
raise SystemExit(main())
"""
    with subprocess.Popen([sys.executable, "-B", "-u", "-c", program, stage], env=holo._environment(),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        proc.stdin.write(holo._line(op="load", options={"model_dir": str(tmp_path), "load_in_4bit": True}))
        proc.stdin.flush()
        try:
            assert proc.wait(timeout=10) == 1
        finally:
            if proc.poll() is None:
                proc.kill()
        replies = [json.loads(line) for line in proc.stdout]
        assert replies[-2] == {"stage": stage}
        assert replies[-1] == {"error": reason, "dependency": dependency, "os_error": None}
        assert "private" not in str(replies) and not proc.stderr.read()


def test_transformers_lazy_import_reports_only_known_dependencies():
    from openskydive.holo_worker import failure_reason, import_dependency

    wrapped = ModuleNotFoundError("private message", name="transformers")
    wrapped.__cause__ = ModuleNotFoundError("private path", name="torchvision")
    assert failure_reason(wrapped) == "missing_dependency"
    assert import_dependency(wrapped) == "torchvision"
    wrapped.__cause__ = ImportError("DLL load failed while importing _C: private path", name="torch._C")
    assert failure_reason(wrapped) == "dll"
    assert import_dependency(wrapped) == "torch"
    wrapped.__cause__ = ImportError("incompatible native component", name="torchvision.ops")
    assert failure_reason(wrapped) == "dependencies"
    assert import_dependency(wrapped) == "torchvision"
    assert import_dependency(ImportError("private message", name="private.module")) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native extension diagnostics")
@pytest.mark.parametrize("code,reason", [(1455, "system_memory"), (126, "dll"), (5, "permission")])
def test_windows_native_import_without_winerror_preserves_the_localized_cause(code, reason):
    from ctypes import FormatError
    from openskydive.holo_worker import failure_reason, os_error_code

    outer = ModuleNotFoundError("could not import a lazy module")
    outer.__cause__ = ImportError(f"DLL load failed while importing _C: {FormatError(code)}", name="torch._C")
    assert os_error_code(outer) == code
    assert failure_reason(outer) == reason


@pytest.mark.parametrize("name", ["torchvision", "private", ["private"]])
def test_import_diagnostic_is_validated_again_by_supervisor(processes, name, caplog):
    async def run():
        w = holo.HoloWorker()
        await w.configure(config())
        await until(lambda: processes and processes[0].written)
        child = processes[0]
        child.returncode = 1
        child.reply(stage="qwen")
        child.reply(error="missing_dependency", dependency=name, python="private", trace="private")
        await until(lambda: w.state == "failed")
        assert w.last_failure["stage"] == "qwen" and w.last_failure["exit_code"] == 1
        assert w.last_failure["python"] == f"{sys.version_info.major}.{sys.version_info.minor}"
        assert w.last_failure.get("dependency") == ("torchvision" if name == "torchvision" else None)
        assert "private" not in str(w.status()) and "private" not in caplog.text
        assert len(processes) == 1 and w._restart is None
        await w.close()

    asyncio.run(run())


def test_background_load_and_manual_unload_never_queue_images(processes):
    async def run():
        w = holo.HoloWorker()
        settings = config()
        await w.configure(settings)
        ref = GroundingRefiner(base_url="local://holo", model="synthetic", holo_worker=w)
        image = Image.new("RGB", (2, 3), "white")
        assert await ref._query_grounder(image, "Save") is None
        child = await ready(w, processes)
        assert json.loads(child.written[0])["options"]["load_in_4bit"]
        assert len(child.written) == 1 and ref._holo is None
        assert w.status()["allocated_mib"] == 3000 and "secret" not in w.status()
        await w.command("load")
        task = asyncio.create_task(ref._query_grounder(image, "Save"))
        await until(lambda: len(child.written) == 3)
        assert w.state == "busy" and await w.locate(image, "other") is None
        header = json.loads(child.written[1])
        assert header["label"] == "Save" and child.written[2] == image.tobytes()
        child.reply(id=header["id"], point=[495, 511])
        assert await task == (495, 511)
        assert w.state == "ready" and w.last_ms is not None
        await w.command("unload")
        assert child.closed and "allocated_mib" not in w.status()
        await w.configure(replace(settings, policy="guide"))
        assert await w.locate(image, "Save") is None
        assert len(processes) == 1 and w.reason == "manual"
        await w.command("restart")
        await until(lambda: len(processes) == 2)
        await w.close()
        assert processes[-1].closed and w.state == "disabled"
    asyncio.run(run())


def test_idle_release_requires_fresh_request_and_no_automatic_retry_on_failure(processes):
    async def run():
        w = holo.HoloWorker()
        await w.configure(config(holo_load="on_demand"))
        assert not processes and not w.available()
        child = await ready(w, processes)
        # Arm the short idle timer only after observing "ready", matching configure().
        w._idle_s = .015
        w._schedule_idle()
        await until(lambda: w.state == "unloaded")
        assert child.closed and w.reason == "idle" and not w.available()
        await until(lambda: len(processes) == 2)
        processes[-1].reply(error="out_of_memory", trace="private")
        await until(lambda: w.state == "failed")
        assert w.reason == "out_of_memory" and "private" not in str(w.status())
        assert not w.available() and len(processes) == 2
        await w.close()
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["id", "bounds", "exit", "timeout", "cancel", "change"])
def test_interrupted_or_invalid_inference_never_reuses_a_response(processes, failure, monkeypatch):
    async def run():
        w = holo.HoloWorker()
        await w.configure(config())
        child = await ready(w, processes)
        monkeypatch.setattr(holo, "_inference_timeout", lambda: .1 if failure == "timeout" else 5)
        work = asyncio.create_task(w.locate(Image.new("RGB", (10, 10)), "测试"))
        await until(lambda: len(child.written) == 3)
        request = json.loads(child.written[1])
        if failure == "exit":
            child.close()
        elif failure == "cancel":
            work.cancel()
            with pytest.raises(asyncio.CancelledError):
                await work
        elif failure == "change":
            await w.configure(replace(config(), grounder_model="other", holo_load="manual"))
        elif failure != "timeout":
            child.reply(id=request["id"] + int(failure == "id"), point=[1, 1000 if failure == "bounds" else 2])
        if failure != "cancel":
            assert await asyncio.wait_for(work, 2) is None
        await until(lambda: child.closed)
        await w.close()
    asyncio.run(run())


def test_holo_controls_are_bound_to_the_saved_real_route(processes, tmp_path):
    async def run():
        runtime = VirtualRuntime()
        runtime.mode = "real"  # Use an in-memory desktop for the real daemon lifecycle.
        settings = config()
        store = Store(tmp_path / "events.db")
        engine = AgentEngine(settings, runtime, store)
        app = server.create_app(settings, runtime=runtime, store=store, engine=engine, persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/api/health")).status == 200
            assert (await (await client.get("/api/holo")).json())["state"] == "loading"
            assert (await (await client.get("/api/settings")).json())["holo_supported"] is True
            body = {"action": "unload", "connection_revision": 0}
            assert (await client.post("/api/holo", json={**body, "model": "other"})).status == 400
            assert (await client.post("/api/holo", json={**body, "connection_revision": 1})).status == 409
            engine._runner = asyncio.current_task()
            assert (await client.post("/api/holo", json=body)).status == 409
            engine._runner = None
            first = await ready(engine.holo_worker, processes)
            assert (await client.post("/api/holo", json=body)).status == 200
            assert first.closed
            assert (await client.post("/api/holo", json={**body, "action": "load"})).status == 200
            await until(lambda: len(processes) == 2)
            for invalid in ({"holo_idle_minutes": True}, {"holo_load": "other"}, {"holo_precision": "other"},
                            {"grounder_model": "https://example.org"}, {"grounder_model": ""}):
                assert (await client.put("/api/settings", json=invalid)).status == 400
            response = await client.put("/api/settings", json={"grounder_base_url": ""})
            assert response.status == 200
            assert processes[-1].closed and engine.holo_worker.state == "disabled"
            assert (await client.post("/api/holo", json={**body, "connection_revision": 1})).status == 409
        assert all(child.closed for child in processes)
    asyncio.run(run())


@pytest.mark.parametrize("phase", ["loading", "ready", "inference"])
def test_unexpected_exit_restarts_once_without_replaying_an_image(processes, monkeypatch, phase):
    monkeypatch.setattr(holo, "_RESTART_DELAY", .01)

    async def run():
        w = holo.HoloWorker()
        await w.configure(config())
        await until(lambda: processes and processes[0].written)
        first = processes[0]
        if phase == "loading":
            first.reply(stage="processor")
            await until(lambda: w.stage == "processor")
        else:
            await ready(w, processes)
        if phase == "inference":
            waiting = asyncio.create_task(w.locate(Image.new("RGB", (32, 20)), "Save"))
            await until(lambda: len(first.written) == 3)
        first.returncode = 73
        first.close()
        if phase == "inference":
            assert await asyncio.wait_for(waiting, 2) is None
        await until(lambda: len(processes) == 2 and processes[1].written)
        second = await ready(w, processes)
        assert len(second.written) == 1
        assert w.status()["completed"] == 0 and w.status()["recovery_attempted"]
        assert w.status()["precision"] == "nf4"
        assert w.status()["last_failure"] == {
            "reason": "process", "stage": "processor" if phase == "loading" else phase,
            "exit_code": 73, "os_error": None,
        }
        for point in ([800, 230], None):
            count = len(second.written)
            lookup = asyncio.create_task(w.locate(Image.new("RGB", (3, 3)), "Other"))
            await until(lambda: len(second.written) == count + 2)
            request = json.loads(second.written[count])
            assert request["label"] == "Other"
            second.reply(id=request["id"], point=point)
            assert await lookup == (tuple(point) if point else None)
        assert w.status()["completed"] == 2 and w.status()["points"] == 1
        second.close()
        await until(lambda: w.state == "failed")
        assert w._restart is None and len(processes) == 2
        assert not w.available()
        await w.command("load")
        await until(lambda: len(processes) == 3)
        await ready(w, processes)
        assert not w.status()["recovery_attempted"] and w.status()["completed"] == 0
        await w.close()
    asyncio.run(run())


@pytest.mark.parametrize("action", ["close", "unload", "change"])
def test_pending_restart_is_cancelled_by_the_owner(processes, monkeypatch, action):
    monkeypatch.setattr(holo, "_RESTART_DELAY", .3)

    async def run():
        w = holo.HoloWorker()
        await w.configure(config())
        first = await ready(w, processes)
        first.close()
        await until(lambda: w.stage == "restarting")
        timer = w._restart
        assert not w.available()
        if action == "change":
            await w.configure(config(holo_load="manual"))
        elif action == "close":
            await w.close()
        else:
            await w.command("unload")
        assert timer.cancelled() and w._restart is None
        assert w.state == ("disabled" if action == "close" else "unloaded")
        assert not w.available() and not w.stage and len(processes) == 1
        await w.close()
    asyncio.run(run())


@pytest.mark.parametrize("cause", ["dependencies", "system_memory", "dll", "permission", "model", "out_of_memory",
                                   "cuda", "checkpoint", "nf4_options", "malformed", "manual"])
def test_holo_failures_have_safe_diagnostics_and_do_not_loop(processes, cause):
    async def run():
        w = holo.HoloWorker()
        await w.configure(config(holo_load="manual" if cause == "manual" else "auto"))
        if cause == "manual":
            await w.command("load")
        await until(lambda: processes and processes[-1].written)
        child = processes[-1]
        child.reply(stage="weights")
        await until(lambda: w.stage == "weights")
        if cause == "manual":
            child.close()
        elif cause == "malformed":
            child.reply(error="private path", trace="private", os_error="private")
        else:
            child.reply(error=cause, os_error=1455, trace="private", filename="private")
        await until(lambda: w.state == "failed")
        public = w.status()
        assert "private" not in str(public)
        assert not public["recovery_attempted"] and w._restart is None
        assert public["last_failure"]["stage"] == "weights"
        if cause == "malformed":
            assert w.reason == "protocol" and public["last_failure"]["os_error"] is None
        elif cause != "manual":
            assert w.reason == cause and public["last_failure"]["os_error"] == 1455
        assert not w.available() and len(processes) == 1 and child.closed
        await w.close()
    asyncio.run(run())


def test_holo_launch_permission_failure_is_not_a_checkpoint_error(monkeypatch, caplog):
    async def fail():
        raise PermissionError(13, "private path")

    async def run():
        monkeypatch.setattr(holo, "_spawn", fail)
        w = holo.HoloWorker()
        await w.configure(config())
        await until(lambda: w.state == "failed")
        assert w.reason == "permission"
        assert w.last_failure == {"reason": "permission", "stage": "starting", "os_error": 13, "exit_code": None}
        assert "private path" not in caplog.text and w._restart is None
        await w.close()
    asyncio.run(run())


def test_holo_distinguishes_system_and_device_memory():
    from openskydive.holo_worker import failure_reason
    assert failure_reason(MemoryError()) == "system_memory"
    assert failure_reason(RuntimeError("CUDA out of memory")) == "out_of_memory"
    assert failure_reason(ImportError("torch")) == "dependencies"
    assert failure_reason(ValueError("Holo NF4 requires a standalone checkpoint")) == "nf4_options"
    if sys.platform == "win32":
        from ctypes import WinError
        assert failure_reason(WinError(1455)) == "system_memory"
        assert failure_reason(WinError(126)) == "dll"
