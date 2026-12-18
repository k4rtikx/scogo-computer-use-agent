"""Own the optional GPU locator on the real desktop. Never import the model runtime here."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
import json
import logging
import math
import os
import sys
import time
from typing import Any

from PIL import Image

from ..config import Settings, holo_pixel_limit
from ..holo_worker import DEPENDENCIES, LOAD_STAGES, WORKER_FAILURES, failure_reason, os_error_code, valid_size
from ..local_worker import reap_worker, spawn_worker, worker_environment as _environment

logger = logging.getLogger(__name__)
_RESTART_DELAY = 1.5


@dataclass(frozen=True)
class HoloOptions:
    model_dir: str
    load_in_4bit: bool
    offload_embeddings: bool
    prefill_graph: bool
    image_max_pixels: int
    adapter_dir: str

    @classmethod
    def selected(cls, settings: Settings) -> HoloOptions | None:
        if (settings.direct_codex or settings.grounder_base_url.rstrip("/") != "local://holo"
                or not settings.grounder_model):
            return None
        nf4 = settings.holo_nf4
        return cls(settings.grounder_model, nf4, settings.grounder_offload_embeddings,
                   settings.grounder_prefill_graph, holo_pixel_limit(nf4),
                   os.getenv("OPENSKYDIVE_HOLO_ADAPTER", "").strip())


async def _spawn() -> asyncio.subprocess.Process:
    return await spawn_worker("openskydive.holo_worker", _environment())


def _line(**message: Any) -> bytes:
    return json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"


def _inference_timeout() -> float:
    try:
        seconds = float(os.environ.get("OPENSKYDIVE_HOLO_TIMEOUT_S", "8"))
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    except ValueError:
        pass
    return 8.0


class HoloWorker:
    """One process and one in-flight image. Lifecycle changes are serialized on the daemon loop."""

    def __init__(self) -> None:
        self.options: HoloOptions | None = None
        self.state = "disabled"
        self.reason = ""
        self.stage = ""
        self.memory: dict[str, int] = {}
        self.load_ms: int | None = None
        self.last_ms: int | None = None
        self.completed = 0
        self.points = 0
        self.last_failure: dict[str, Any] | None = None
        self._restart: asyncio.TimerHandle | None = None
        self._recovered = False
        self._load = "auto"
        self._idle_s = 0.0
        self._idle: asyncio.TimerHandle | None = None
        self._deadline: asyncio.TimerHandle | None = None
        self._lock = asyncio.Lock()
        self._job: asyncio.Task | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._request = 0
        self._pending: asyncio.Future | None = None
        self._started = 0.0

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state, "reason": self.reason, "stage": self.stage,
            "load_ms": self.load_ms, "last_ms": self.last_ms, **self.memory,
            "completed": self.completed, "points": self.points,
            "precision": ("nf4" if self.options.load_in_4bit else "bf16") if self.options else None,
            "last_failure": self.last_failure, "recovery_attempted": self._recovered,
        }

    async def configure(self, settings: Settings) -> None:
        options = HoloOptions.selected(settings)
        async with self._lock:
            if options != self.options or settings.holo_load != self._load:
                await self._stop()
                self.options, self._load = options, settings.holo_load
                self.load_ms = self.last_ms = None
                self.completed = self.points = 0
                self.last_failure, self._recovered = None, False
                if options is None:
                    self.state, self.reason = "disabled", ""
                elif self._load == "startup" or (self._load == "auto" and options.load_in_4bit):
                    self._start()
                else:
                    self.state, self.reason = "unloaded", "manual" if self._load == "manual" else "on_demand"
            idle_s = settings.holo_idle_minutes * 60
            if idle_s != self._idle_s:
                self._idle_s = idle_s
                self._schedule_idle()

    async def command(self, action: str) -> None:
        async with self._lock:
            if not self.options or action not in ("load", "unload", "restart"):
                raise ValueError("Select and save a local Holo checkpoint first.")
            if action in ("unload", "restart"):
                await self._stop()
                self.state, self.reason = "unloaded", "manual"
            if action != "unload" and self.state in ("unloaded", "failed"):
                self._start()

    async def close(self) -> None:
        async with self._lock:
            await self._stop()
            self.options = None
            self.state, self.reason = "disabled", ""

    def _start(self, recovering: bool = False) -> None:
        assert self.options is not None
        self._restart = None
        self._recovered = recovering
        if not recovering:
            self.last_failure = None
        self.state, self.stage, self.reason = "loading", "starting", ""
        self.load_ms = self.last_ms = None
        self.completed = self.points = 0
        self._job = asyncio.create_task(self._run(self.options), name="holo-worker")

    def _schedule_idle(self) -> None:
        if self._idle:
            self._idle.cancel()
            self._idle = None
        if self._idle_s and self.state == "ready":
            self._idle = asyncio.get_running_loop().call_later(self._idle_s, self._retire, "idle")

    def _retire(self, reason: str) -> None:
        self.state, self.reason = "unloading", reason
        self._schedule_idle()
        # Do not interrupt create_subprocess_exec. The owner checks for retirement after spawning.
        if self._proc and self._job:
            self._job.cancel()

    async def _stop(self) -> None:
        if self._restart is not None:
            self._restart.cancel()
            self._restart = None
            self.stage = ""
        if self._job is not None:
            if not self._job.done():
                self._retire("manual")
            await asyncio.shield(self._job)
            self._job = None

    def available(self) -> bool:
        """Wake evicted workers without stalling an input on a cold load."""
        if self.state == "unloaded" and self.reason in ("on_demand", "idle") and self._load != "manual":
            self._start()
        return self.state == "ready"

    async def _run(self, options: HoloOptions) -> None:
        start = time.monotonic()
        failure = "process"
        code = None
        dependency = None
        proc = None
        try:
            if self.state == "unloading":
                return
            proc = self._proc = await _spawn()
            if self.state == "unloading":
                return
            assert proc.stdin and proc.stdout
            proc.stdin.write(_line(op="load", options=asdict(options)))
            self._deadline = asyncio.get_running_loop().call_later(180, self._retire, "timeout")
            while line := await proc.stdout.readline():
                reply = json.loads(line)
                if not isinstance(reply, dict):
                    failure = "protocol"
                    break
                if "error" in reply:
                    error = reply["error"]
                    failure = error if isinstance(error, str) and error in WORKER_FAILURES else "protocol"
                    number = reply.get("os_error")
                    if type(number) is int and 0 < number <= 65535:
                        code = number
                    name = reply.get("dependency")
                    if isinstance(name, str) and name in DEPENDENCIES:
                        dependency = name
                    break
                if self.state == "loading" and reply.get("stage") in LOAD_STAGES:
                    self.stage = reply["stage"]
                    continue
                self.memory = {
                    key: reply[key] for key in ("allocated_mib", "reserved_mib", "total_mib")
                    if type(reply.get(key)) is int and reply[key] >= 0
                }
                if self.state == "loading" and reply.get("ready") is True:
                    self.load_ms = round(1000 * (time.monotonic() - start))
                elif (self.state == "busy" and self._pending is not None and type(reply.get("id")) is int
                      and reply["id"] == self._request and "point" in reply):
                    point = reply["point"]
                    if point is not None and not (isinstance(point, list) and len(point) == 2
                                                  and all(type(x) is int and 0 <= x < 1000 for x in point)):
                        failure = "protocol"
                        break
                    self.last_ms = round(1000 * (time.monotonic() - self._started))
                    self.completed += 1
                    self.points += int(point is not None)
                    if not self._pending.done():
                        self._pending.set_result(tuple(point) if point is not None else None)
                    self._pending = None
                else:
                    failure = "protocol"
                    break
                if self._deadline:
                    self._deadline.cancel()
                    self._deadline = None
                self.state, self.stage = "ready", ""
                self._schedule_idle()
        except asyncio.CancelledError:
            if self.state != "unloading":
                raise
        except (BrokenPipeError, ConnectionResetError):
            failure = "process"
        except OSError as exc:
            code = os_error_code(exc)
            failure = failure_reason(exc)
            if failure == "checkpoint":
                failure = "spawn" if proc is None else "process"
        except (ValueError, AttributeError, RuntimeError, TypeError):
            failure = "spawn" if proc is None else "protocol"
        finally:
            self._proc = None
            stage = self.stage or ("inference" if self._pending is not None else "ready")
            if self._deadline:
                self._deadline.cancel()
                self._deadline = None
            if self._pending and not self._pending.done():
                self._pending.set_result(None)
            self._pending = None
            if self.state != "unloading":
                self.state, self.reason = "unloading", failure
            self._schedule_idle()
            self.stage = ""
            if proc is not None:
                await reap_worker(proc)
            self.memory.clear()
            self.state = "unloaded" if self.reason in ("manual", "idle") else "failed"
            if self.state == "failed":
                exit_code = getattr(proc, "returncode", None)
                if self.reason == "process" and os.name == "nt" and type(exit_code) is int:
                    status = exit_code & 0xFFFFFFFF
                    if status in {0xC0000017, 0xC000012D}:
                        self.reason = "system_memory"
                    elif status in {0xC0000135, 0xC0000142}:
                        self.reason = "dll"
                self.last_failure = {
                    "stage": stage, "reason": self.reason, "exit_code": exit_code, "os_error": code,
                }
                if dependency:
                    self.last_failure["dependency"] = dependency
                if self.reason in {"dependencies", "missing_dependency", "dll"}:
                    self.last_failure["python"] = f"{sys.version_info.major}.{sys.version_info.minor}"
                restart = self.reason == "process" and self._load != "manual" and not self._recovered
                logger.warning("Holo failed at %s (%s, dependency=%s, exit=%s, os_error=%s, restart=%s)",
                               stage, self.reason, dependency, exit_code, code, restart)
                if restart:
                    # The original request already resolved without a point. A
                    # replacement process receives only later observations.
                    self.state, self.stage = "loading", "restarting"
                    self._restart = asyncio.get_running_loop().call_later(_RESTART_DELAY, self._start, True)

    async def locate(self, image: Image.Image, target: str) -> tuple[int, int] | None:
        if not valid_size(*image.size) or not target.strip() or len(target) > 1024 or not self.available():
            return None
        proc = self._proc
        if not proc or not proc.stdin:
            return None
        self._started = time.monotonic()
        self.state = "busy"
        self._schedule_idle()
        loop = asyncio.get_running_loop()
        self._request += 1
        reply = self._pending = loop.create_future()
        self._deadline = loop.call_later(_inference_timeout(), self._retire, "timeout")
        try:
            pixels = await asyncio.to_thread(lambda: image.convert("RGB").tobytes())
            if self._pending is not reply or self.state != "busy":
                return None
            proc.stdin.write(_line(op="locate", id=self._request, size=image.size, label=target))
            proc.stdin.write(pixels)
            del pixels
            await proc.stdin.drain()
            return await reply
        except asyncio.CancelledError:
            # Retire the interrupted generation, even when no bytes have reached the child.
            if self._pending is reply:
                self._retire("idle")
            raise
        except (OSError, ValueError, RuntimeError):
            if self._pending is reply:
                self._retire("process")
            return None
