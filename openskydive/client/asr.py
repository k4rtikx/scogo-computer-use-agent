"""Own at most one keyless loopback speech service for the selected desktop route."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket

import aiohttp

from ..config import gateway_stt_ws_url
from ..local_worker import reap_worker, spawn_worker, worker_environment

LOCAL_PORT = 17881


def local_address() -> str:
    return f"http://127.0.0.1:{LOCAL_PORT}"


def selects_local_asr(voice: str, address: str, key: str) -> bool:
    return voice == "stream" and address.strip().rstrip("/") == local_address() and not key.strip()


def _port_free() -> bool:
    # A refused TCP connection on Windows can take two seconds. The child still
    # binds exclusively and reports a conflict if a listener wins the race.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", LOCAL_PORT))
        except OSError:
            return False
    return True


def speech_session() -> aiohttp.ClientSession:
    # Never let an unrelated listener redirect the local handshake, credential or audio.
    async def check_redirect(session, context, params):
        if params.url.host == "127.0.0.1" and params.url.port == LOCAL_PORT:
            raise ValueError("Local ASR redirects are disabled.")

    trace = aiohttp.TraceConfig()
    trace.on_request_redirect.append(check_redirect)
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=6), trace_configs=[trace])


async def probe_stream(address: str, token: str = "") -> str:
    """Open the same streaming endpoint as the HUD, without sending any audio."""
    async def check() -> str:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        async with speech_session() as session:
            async with session.ws_connect(gateway_stt_ws_url(address), headers=headers) as stream:
                event = await stream.receive_json()
                if (not isinstance(event, dict) or event.get("type") != "ready"
                        or event.get("sample_rate", 16000) != 16000):
                    raise ValueError("Streaming recognition unavailable")
                return str(event.get("backend") or "ASR")[:100]

    return await asyncio.wait_for(check(), timeout=8)


async def _spawn(download: bool) -> asyncio.subprocess.Process:
    env = worker_environment()
    for key in ("OPENSKYDIVE_HOME", "OPENSKYDIVE_SHERPA_DIR"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    if download:
        env.pop("HF_HUB_OFFLINE")
        env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    return await spawn_worker("openskydive.asr_worker", env)


class LocalASRError(Exception):
    """A short, public diagnostic code. Child output and paths stay private."""


class LocalASR:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._enabled = False
        self._tests = 0
        self._owner: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._spawning = False
        self._reaping = False
        self._token = ""
        self._backend = ""
        self.state = "disabled"
        self.reason = ""

    def status(self) -> dict:
        return {"enabled": self._enabled, "state": self.state, "reason": self.reason}

    async def configure(self, enabled: bool) -> None:
        async with self._lock:
            self._enabled = enabled
            if enabled:
                self._start()
            else:
                await self._stop()

    async def download(self) -> bool:
        async with self._lock:
            if not self._enabled or self.state != "failed" or self.reason not in {"models", "download"}:
                return False
            self._start(download=True)
            return True

    async def connect(self, *, test: bool = False) -> tuple[str, str]:
        """Return the verified backend and the daemon-only credential for this generation."""
        async with self._lock:
            if not self._enabled and not test:
                raise LocalASRError("disabled")
            if test:
                self._tests += 1
            verify = test and self.state == "ready"
            self._start(refresh=self.state == "external")
            ready = self._ready
        try:
            try:
                await asyncio.wait_for(ready.wait(), timeout=40 if test else 7)
            except asyncio.TimeoutError:
                raise LocalASRError("starting") from None
            if ready is not self._ready or self.state not in {"ready", "external"}:
                raise LocalASRError(self.reason or "disabled")
            backend = await probe_stream(local_address(), self._token) if verify else self._backend
            if ready is not self._ready or self.state not in {"ready", "external"}:
                raise LocalASRError("disabled")
            return backend, self._token
        finally:
            if test:
                async with self._lock:
                    self._tests -= 1
                    if not self._tests and not self._enabled:
                        await self._stop()

    def _start(self, *, refresh: bool = False, download: bool = False) -> None:
        if self.state not in {"disabled", "failed"} and not refresh:
            return
        self.state, self.reason = "starting", ""
        self._ready = asyncio.Event()
        self._owner = asyncio.create_task(self._run(download), name="openskydive-local-asr")

    async def _stop(self) -> None:
        if self._owner is not None:
            self.state = "stopping"
            # A spawn in progress must return its handle before the owner can reap it.
            if not self._spawning and not self._reaping:
                self._owner.cancel()
            await asyncio.gather(self._owner, return_exceptions=True)
            self._owner = None
        self._ready.set()
        self.state, self.reason = "disabled", ""

    async def _run(self, download: bool) -> None:
        proc = None
        failure = "port"
        try:
            if not _port_free():
                try:
                    self._backend = await probe_stream(local_address())
                except aiohttp.ClientConnectorError as exc:
                    if not isinstance(exc.os_error, ConnectionRefusedError):
                        return
                else:
                    self.state = "external"
                    return

            failure = "process"
            self._spawning = True
            try:
                proc = await _spawn(download)
            finally:
                self._spawning = False
            if self.state == "stopping":
                return
            assert proc.stdin and proc.stdout
            self._token = secrets.token_urlsafe(32)
            options = {"port": LOCAL_PORT, "token": self._token, "download": download}
            proc.stdin.write(json.dumps(options).encode("ascii") + b"\n")
            while True:
                timeout = 900 if self.state == "downloading" else 35
                line = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
                stage = line.strip().decode("ascii")
                if stage in {"loading", "downloading"}:
                    self.state = stage
                elif stage == "listening":
                    break
                else:
                    if stage in {"dependencies", "models", "model", "download", "port"}:
                        failure = stage
                    return
            failure = "model"
            self._backend = await probe_stream(local_address(), self._token)
            failure = "process"
            self.state = "ready"
            self._ready.set()
            await proc.wait()
        except asyncio.TimeoutError:
            failure = "download" if self.state == "downloading" else "timeout"
        except (aiohttp.ClientError, OSError, ValueError, TypeError, RuntimeError):
            pass
        finally:
            self._token = ""
            if proc is not None:
                self._reaping = True
                if self.state == "ready":
                    self.state = "stopping"
                    self._ready.clear()
                try:
                    await reap_worker(proc)
                finally:
                    self._reaping = False
            if self.state != "external":
                self.state, self.reason = "failed", failure
            self._ready.set()
