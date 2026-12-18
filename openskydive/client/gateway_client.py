"""openskydive.gateway.v1 — Client-side WebSocket transport.

The client never holds model provider API keys, base URLs, or model names.
It connects exclusively to a single gateway URL (``/gateway/v1/ws``) using the
``openskydive.gateway.v1`` subprotocol and Bearer authentication.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

import aiohttp
from PIL import Image

from ..config import gateway_health_url, normalize_gateway_url
from ..protocol.gateway_v1 import CONTINUOUS_EXTENSION, MAX_SPEECH_SAMPLES
from ..protocol import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_MESSAGE_BYTES,
    DEFAULT_MAX_WIDTH,
    GATEWAY_SUBPROTOCOL,
    ProtocolError,
    audio_end_message,
    audio_start_message,
    build_action_result,
    build_hello,
    build_session_create,
    build_turn_request,
    encode_frame_message,
    now_ms,
)

logger = logging.getLogger("openskydive.client.gateway")

_CRITICAL_EVENT_TYPES = {
    "action",
    "turn.started",
    "turn.completed",
    "turn.failed",
    "turn.cancelled",
    "interrupted",
    "session.created",
    "session.expired",
    "error",
}


def _drop_oldest_non_critical(queue: asyncio.Queue[dict[str, Any] | None]) -> bool:
    """Evict the oldest non-critical item without reordering critical events."""
    dropped = False
    kept: list[dict[str, Any] | None] = []
    while True:
        try:
            entry = queue.get_nowait()
            queue.task_done()
        except asyncio.QueueEmpty:
            break
        if not dropped and isinstance(entry, dict) and entry.get("type") not in _CRITICAL_EVENT_TYPES:
            dropped = True
            continue
        kept.append(entry)
    for entry in kept:
        queue.put_nowait(entry)
    return dropped


def _encode_frame_json(
    image: Image.Image,
    *,
    session_id: str,
    screen_size: tuple[int, int],
    capture_ts_ms: int,
    max_width: int,
    quality: int,
    telemetry: dict[str, Any] | None,
) -> tuple[str, bytes]:
    msg, raw_jpeg = encode_frame_message(
        image,
        session_id=session_id,
        frame_seq=0,
        screen_size=screen_size,
        capture_ts_ms=capture_ts_ms,
        max_width=max_width,
        quality=quality,
        prev_frame_seq=None,
        telemetry=telemetry,
    )
    msg.pop("frame_seq", None)
    return json.dumps(msg, ensure_ascii=False), raw_jpeg


class GatewayConnectionError(RuntimeError):
    """Raised when the gateway connection or handshake fails."""

    def __init__(self, message: str, *, code: str = "connection_failed") -> None:
        super().__init__(message)
        self.code = code


class GatewayClient:
    """Async client for ``openskydive.gateway.v1``."""

    @classmethod
    def continuous(cls, gateway_url: str, *, token: str = "") -> GatewayClient:
        return cls.desktop(gateway_url, profile="continuous", token=token)

    @classmethod
    def desktop(cls, gateway_url: str, *, profile: str, token: str = "") -> GatewayClient:
        """The gateway must advertise the larger budget before any wide image is sent."""
        client = cls(gateway_url, token=token)
        if profile in {"step", "continuous"} and client.loopback:
            client.max_width = 1920
        return client

    @property
    def loopback(self) -> bool:
        """Identify the immediate destination of this client's frames."""
        return urlsplit(self.gateway_url).hostname in {"localhost", "127.0.0.1", "::1"}

    def __init__(
        self,
        gateway_url: str,
        *,
        token: str = "",
        client_name: str = "openskydive-desktop",
        max_width: int = DEFAULT_MAX_WIDTH,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ) -> None:
        self.gateway_url = normalize_gateway_url(gateway_url)
        self.token = token.strip()
        self.client_name = client_name
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality

        self._http: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._reader_task: asyncio.Task | None = None
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=1024)
        self._send_lock = asyncio.Lock()
        self._priority_waiters = 0
        self._priority_idle = asyncio.Event()
        self._priority_idle.set()

        self.connection_id: str | None = None
        self.welcome_capabilities: dict[str, Any] = {}
        self.limits: dict[str, Any] = {}
        self.session_id: str | None = None
        self.session_capabilities: dict[str, Any] = {}
        self.route: str | None = None
        self.frame_seq: int = 0
        self.last_event_seq: int = 0
        self.connected: bool = False
        self._audio_started: bool = False
        self.media_events: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=8)
        self.media_error = ""
        self.goal_revision = 0
        self._media_waiters: dict[str, asyncio.Future] = {}
        self._media_closed = asyncio.Event()
        self._utterance = self._samples = 0
        self._has_signal = False

    async def connect(self, *, resume_session_id: str | None = None, last_event_seq: int = 0) -> dict[str, Any]:
        if not self.gateway_url:
            raise GatewayConnectionError("gateway_url is empty")
        await self._close_transport()
        self._events = asyncio.Queue(maxsize=1024)

        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        timeout = aiohttp.ClientTimeout(total=None, sock_connect=15)
        self._http = aiohttp.ClientSession(timeout=timeout)
        try:
            self._ws = await self._http.ws_connect(
                self.gateway_url,
                headers=headers,
                protocols=(GATEWAY_SUBPROTOCOL,),
                max_msg_size=DEFAULT_MAX_MESSAGE_BYTES,
                heartbeat=15.0,
            )

            resume = (
                {"session_id": resume_session_id, "last_event_seq": int(last_event_seq)}
                if resume_session_id
                else None
            )
            hello = build_hello(client_name=self.client_name, max_width=self.max_width, resume=resume)
            await self._send_json(hello)

            welcome: dict[str, Any] | None = None
            expired = False
            for _ in range(4):
                raw = await self._ws.receive(timeout=15.0)
                if raw.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.ERROR):
                    raise GatewayConnectionError("Gateway closed connection during handshake")
                if raw.type != aiohttp.WSMsgType.TEXT:
                    continue
                msg = json.loads(raw.data)
                mtype = msg.get("type")
                if mtype == "error":
                    err = msg.get("error") or {}
                    raise GatewayConnectionError(
                        str(err.get("message") or "Handshake rejected"),
                        code=str(err.get("code") or "auth_failed"),
                    )
                if mtype == "session.expired":
                    expired = True
                    continue
                if mtype in {"welcome", "welcome.resume"}:
                    welcome = msg
                    break

            if welcome is None:
                raise GatewayConnectionError("Did not receive welcome from gateway")

            self.connection_id = welcome.get("connection_id")
            self.welcome_capabilities = dict(welcome.get("capabilities") or {})
            self.limits = dict(welcome.get("limits") or {})
            self.connected = True
            self._audio_started = False
            if expired:
                welcome["session_expired"] = True
            self._reader_task = asyncio.create_task(self._read_loop(), name="openskydive-gateway-client-reader")
            return welcome
        except GatewayConnectionError:
            await self._close_transport()
            raise
        except Exception as exc:  # noqa: BLE001
            await self._close_transport()
            raise GatewayConnectionError(f"Failed to connect to gateway {self.gateway_url}: {exc}") from exc

    async def reconnect_and_resume(self) -> dict[str, Any]:
        """Reconnect using the 60-second event_seq replay window."""
        return await self.connect(resume_session_id=self.session_id, last_event_seq=self.last_event_seq)

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        seq = data.get("event_seq")
                        if isinstance(seq, int) and seq > self.last_event_seq:
                            self.last_event_seq = seq
                        if self._receive_media(data):
                            continue
                        await self._push_event(data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await self._push_event({"type": "audio.chunk", "data": msg.data})
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._push_event({"type": "transport.closed", "error": str(exc)})
        finally:
            self.connected = False
            self._media_closed.set()
            self._fail_media("Gateway disconnected")
            await self._push_event(None)

    def _fail_media(self, message: str) -> None:
        if self.session_capabilities.get("continuous") and self.session_id:
            self.media_error = message
        for waiter in self._media_waiters.values():
            if not waiter.done():
                waiter.set_exception(GatewayConnectionError(message))

    def _receive_media(self, event: dict[str, Any]) -> bool:
        kind = event.get("type")
        if not self.session_capabilities.get("continuous") or not self.session_id:
            return False
        if kind == "error" and event.get("session_id") in (None, self.session_id):
            self._fail_media((event.get("error") or {}).get("message") or "Media session error")
        if event.get("session_id") != self.session_id:
            return False
        if kind == "session.closed":
            self._media_closed.set()
            self._fail_media("Media session closed")
        if kind == "route.changed":
            self._fail_media("Continuous sessions cannot switch routes")
        if kind == "media.ack":
            waiter = self._media_waiters.get(event.get("request_id"))
            if waiter is not None and not waiter.done():
                waiter.set_result(event)
            return True
        if kind == "media.progress":
            if event.get("failed"):
                self._fail_media("Continuous model input failed")
            if self.media_events.full():
                self.media_events.get_nowait()
            self.media_events.put_nowait(event)
            return True
        return False

    async def _push_event(self, item: dict[str, Any] | None) -> None:
        if item is None or (isinstance(item, dict) and item.get("type") in _CRITICAL_EVENT_TYPES):
            while True:
                try:
                    self._events.put_nowait(item)
                    return
                except asyncio.QueueFull:
                    if not _drop_oldest_non_critical(self._events):
                        try:
                            self._events.get_nowait()
                            self._events.task_done()
                        except asyncio.QueueEmpty:
                            continue
        try:
            self._events.put_nowait(item)
        except asyncio.QueueFull:
            # Drop non-critical event when backpressured.
            pass

    @asynccontextmanager
    async def _priority_send(self) -> AsyncIterator[None]:
        self._priority_waiters += 1
        self._priority_idle.clear()
        try:
            async with self._send_lock:
                yield
        finally:
            self._priority_waiters -= 1
            if self._priority_waiters == 0:
                self._priority_idle.set()

    async def _send_json(self, payload: dict[str, Any]) -> None:
        async with self._priority_send():
            ws = self._ws
            if ws is None or ws.closed:
                raise GatewayConnectionError("Gateway WebSocket is not connected")
            await ws.send_str(json.dumps(payload, ensure_ascii=False))

    async def next_event(self, timeout: float | None = None) -> dict[str, Any] | None:
        if timeout is None:
            return await self._events.get()
        return await asyncio.wait_for(self._events.get(), timeout=timeout)

    async def iter_events(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            ev = await self._events.get()
            if ev is None:
                break
            yield ev

    async def create_session(
        self,
        *,
        task: str,
        mode: str = "step",
        instructions: str = "",
        profile: str = "auto",
        temporal_frames: int = 2,
        streaming_actions: bool = True,
        audio: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req_id = f"r_{uuid.uuid4().hex[:8]}"
        msg = build_session_create(
            request_id=req_id,
            task=task,
            mode=mode,
            instructions=instructions,
            profile=profile,
            temporal_frames=temporal_frames,
            streaming_actions=streaming_actions,
            audio=audio,
            metadata=metadata,
        )
        await self._send_json(msg)

        deadline = time.monotonic() + 15.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError("Timed out waiting for session.created")
            ev = await self.next_event(timeout=remaining)
            if ev is None:
                raise GatewayConnectionError("Gateway disconnected while creating session")
            etype = ev.get("type")
            if etype == "session.created" and ev.get("request_id") == req_id:
                self.session_id = str(ev["session_id"])
                self.session_capabilities = dict(ev.get("capabilities") or {})
                self.route = ev.get("route")
                self.frame_seq = 0
                self.media_error = ""
                self._media_closed.clear()
                self.goal_revision = self._utterance = self._samples = 0
                self.media_events = asyncio.Queue(maxsize=8)
                if profile == "continuous" and (
                    self.session_capabilities.get("continuous") != CONTINUOUS_EXTENSION
                    or self.session_capabilities.get("live_vision") is not True
                    or self.session_capabilities.get("audio") is not audio
                    or (audio and self.session_capabilities.get("incremental_audio") is not True)
                ):
                    await self.close_session()
                    raise GatewayConnectionError("Gateway did not negotiate continuous media")
                return ev
            if etype == "error":
                err = ev.get("error") or {}
                raise ProtocolError(
                    str(err.get("code") or "internal"),
                    str(err.get("message") or "session.create failed"),
                    retryable=bool(err.get("retryable", False)),
                    request_id=req_id,
                )

    async def media_control(self, kind: str, **fields: Any) -> None:
        if (not self.session_id or self.session_capabilities.get("continuous") != CONTINUOUS_EXTENSION
                or self.media_error):
            raise GatewayConnectionError(self.media_error or "Continuous input was not negotiated")
        if kind == "goal.clear":
            fields["revision"] = self.goal_revision
        request = uuid.uuid4().hex
        waiter = self._media_waiters[request] = asyncio.get_running_loop().create_future()
        try:
            await self._send_json({"type": kind, "session_id": self.session_id, "request_id": request, **fields})
            ack = await asyncio.wait_for(waiter, timeout=5)
            if ack.get("operation") != kind:
                raise GatewayConnectionError("Unexpected media acknowledgement")
            if kind in {"goal.set", "goal.clear"} and ack.get("revision") != fields["revision"]:
                raise GatewayConnectionError("Goal acknowledgement mismatch")
            if kind == "goal.clear":
                self._samples = 0
                self._audio_started = False
            if kind == "media.end" and ack.get("samples") != self._samples:
                raise GatewayConnectionError("Audio acknowledgement mismatch")
        except (asyncio.TimeoutError, GatewayConnectionError):
            self.media_error = self.media_error or "Media synchronization failed"
            raise GatewayConnectionError(self.media_error) from None
        finally:
            self._media_waiters.pop(request, None)

    async def set_goal(self, text: str, *, instructions: str = "", metadata: dict[str, Any] | None = None,
                       spoken: bool = False) -> None:
        self.goal_revision += 1
        await self.media_control("goal.set", text=text, instructions=instructions, metadata=metadata or {},
                                 revision=self.goal_revision, **({"utterance": self._utterance} if spoken else {}))

    async def begin_speech(self, capture_ms: int) -> None:
        if not self.session_capabilities.get("incremental_audio"):
            raise GatewayConnectionError("Streaming PCM is disabled on this session")
        self._utterance += 1
        self._samples = 0
        self._has_signal = False
        await self.media_control("media.begin", utterance=self._utterance, capture_ms=capture_ms)
        self._audio_started = True

    async def send_frame(
        self,
        image: Image.Image,
        *,
        screen_size: tuple[int, int],
        capture_ts_ms: int | None = None,
        prev_frame_seq: int | None = None,
        telemetry: dict[str, Any] | None = None,
        speculative: bool | None = None,
    ) -> tuple[int, int, bytes]:
        if not self.session_id:
            raise GatewayConnectionError("No active gateway session")
        ts_ms = int(capture_ts_ms if capture_ts_ms is not None else now_ms())
        advertised = int(self.session_capabilities.get("max_frame_width") or DEFAULT_MAX_WIDTH)
        if advertised <= 0:
            raise GatewayConnectionError("Invalid negotiated frame width")
        max_w = min(self.max_width, advertised) if self.max_width > 0 else advertised
        is_speculative = bool(telemetry and telemetry.get("stream")) if speculative is None else bool(speculative)
        # Encode and JSON-serialize off-loop first; assign monotonic frame_seq under _send_lock.
        body, raw_jpeg = await asyncio.to_thread(
            _encode_frame_json,
            image,
            session_id=self.session_id,
            screen_size=screen_size,
            capture_ts_ms=ts_ms,
            max_width=max_w,
            quality=self.jpeg_quality,
            telemetry=telemetry,
        )
        if is_speculative:
            while True:
                while self._priority_waiters > 0:
                    await self._priority_idle.wait()
                    await asyncio.sleep(0)
                async with self._send_lock:
                    if self._priority_waiters > 0:
                        continue
                    ws = self._ws
                    if ws is None or ws.closed:
                        raise GatewayConnectionError("Gateway WebSocket is not connected")
                    self.frame_seq += 1
                    seq = self.frame_seq
                    prefix = f'{{"frame_seq":{seq},'
                    if prev_frame_seq is not None and prev_frame_seq < seq:
                        prefix += f'"prev_frame_seq":{int(prev_frame_seq)},'
                    await ws.send_str(prefix + body[1:])
                    return seq, ts_ms, raw_jpeg
        async with self._priority_send():
            ws = self._ws
            if ws is None or ws.closed:
                raise GatewayConnectionError("Gateway WebSocket is not connected")
            self.frame_seq += 1
            seq = self.frame_seq
            prefix = f'{{"frame_seq":{seq},'
            if prev_frame_seq is not None and prev_frame_seq < seq:
                prefix += f'"prev_frame_seq":{int(prev_frame_seq)},'
            await ws.send_str(prefix + body[1:])
        return seq, ts_ms, raw_jpeg

    async def request_turn(
        self,
        *,
        obs_seq: int,
        step: int,
        turn_id: str | None = None,
        include_prev: bool = True,
        history: list[dict[str, Any]] | None = None,
        user_messages: list[str] | None = None,
        memories: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if not self.session_id:
            raise GatewayConnectionError("No active gateway session")
        tid = turn_id or f"t_{step}_{uuid.uuid4().hex[:6]}"
        msg = build_turn_request(
            session_id=self.session_id,
            turn_id=tid,
            obs_seq=obs_seq,
            step=step,
            include_prev=include_prev,
            history=history,
            user_messages=user_messages,
            memories=memories,
            metadata=metadata,
        )
        if self.session_capabilities.get("continuous"):
            msg["revision"] = self.goal_revision
        await self._send_json(msg)
        return tid

    async def send_action_result(
        self,
        *,
        turn_id: str,
        action_id: str,
        ok: bool,
        detail: str,
        latency_ms: float = 0.0,
        denied: bool = False,
        blocked: bool = False,
    ) -> None:
        if not self.session_id:
            return
        payload = build_action_result(
            session_id=self.session_id,
            turn_id=turn_id,
            action_id=action_id,
            ok=ok,
            detail=detail,
            latency_ms=latency_ms,
            denied=denied,
            blocked=blocked,
        )
        if self.session_capabilities.get("continuous"):
            payload["revision"] = self.goal_revision
        await self._send_json(payload)

    async def cancel_turn(self, turn_id: str, reason: str = "user") -> None:
        if not self.session_id or not self.connected:
            return
        await self._send_json(
            {
                "type": "turn.cancel",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "reason": reason,
            }
        )

    async def send_user_message(self, text: str) -> None:
        if not self.session_id or not self.connected:
            return
        msg = {"type": "user.message", "session_id": self.session_id, "text": text}
        if self.session_capabilities.get("continuous"):
            msg["revision"] = self.goal_revision
        await self._send_json(msg)

    async def send_audio(self, pcm16: bytes) -> None:
        if self.session_capabilities.get("continuous"):
            if (not self._audio_started or not pcm16 or len(pcm16) % 2 or len(pcm16) > 32000
                    or self._samples + len(pcm16) // 2 > MAX_SPEECH_SAMPLES or self.media_error):
                self.media_error = self.media_error or "Incomplete, out-of-order or excessive speech"
                raise GatewayConnectionError(self.media_error)
            await self._send_json({"type": "media.append", "session_id": self.session_id,
                                   "utterance": self._utterance, "offset": self._samples,
                                   "pcm": base64.b64encode(pcm16).decode("ascii")})
            self._samples += len(pcm16) // 2
            self._has_signal = self._has_signal or any(pcm16)
            return
        if not self.session_id or not pcm16 or len(pcm16) % 2 != 0:
            return
        if not self.session_capabilities.get("audio"):
            return
        async with self._priority_send():
            ws = self._ws
            if ws is None or ws.closed or not self.connected:
                return
            if not self._audio_started:
                await ws.send_str(json.dumps(audio_start_message(self.session_id), ensure_ascii=False))
                self._audio_started = True
            await ws.send_bytes(pcm16)

    async def end_audio(self) -> None:
        if self.session_capabilities.get("continuous"):
            if not self._audio_started:
                raise GatewayConnectionError("No active speech")
            self._audio_started = False
            if not self._has_signal:
                self.media_error = "The microphone input was silent. Check the microphone and try again."
                raise GatewayConnectionError(self.media_error)
            await self.media_control("media.end", utterance=self._utterance, offset=self._samples)
            return
        async with self._priority_send():
            if not self.session_id or not self._audio_started:
                return
            self._audio_started = False
            ws = self._ws
            if ws is not None and not ws.closed and self.connected:
                await ws.send_str(json.dumps(audio_end_message(self.session_id), ensure_ascii=False))

    async def ping(self) -> None:
        if self.connected:
            await self._send_json({"type": "ping", "ts_ms": now_ms()})

    async def close_session(self) -> None:
        if self.session_id and self.connected:
            try:
                await self._send_json({"type": "session.close", "session_id": self.session_id})
                if self.session_capabilities.get("continuous"):
                    # Acknowledge media eviction before dropping the transport.
                    await asyncio.wait_for(self._media_closed.wait(), timeout=1)
            except Exception:  # noqa: BLE001
                pass
        self.session_id = None
        self._audio_started = False

    async def _close_transport(self) -> None:
        self.connected = False
        self._audio_started = False
        # Let aiohttp release its pending receive and exchange close frames.
        # Cancelling receive first marks a healthy socket as an abnormal close.
        if self._ws is not None and not self._ws.closed:
            try:
                await asyncio.wait_for(self._ws.close(), timeout=1)
            except Exception:  # A dead peer must not hold media shutdown open.
                pass
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._reader_task = None
        self._ws = None
        if self._http is not None and not self._http.closed:
            try:
                await self._http.close()
            except Exception:  # noqa: BLE001
                pass
        self._http = None

    async def close(self) -> None:
        await self.close_session()
        await self._close_transport()


async def probe_gateway(
    gateway_url: str,
    *,
    token: str = "",
    timeout_s: float = 8.0,
    continuous_audio: bool | None = None,
) -> dict[str, Any]:
    """Check the handshake. Optionally negotiate an empty live session without sending media."""
    ws_url = normalize_gateway_url(gateway_url)
    if not ws_url:
        return {
            "ok": False,
            "latency_ms": 0,
            "gateway_url": "",
            "modes": [],
            "error": "Gateway URL is empty.",
        }
    health_url = gateway_health_url(ws_url)
    t0 = time.monotonic()
    version = ""
    modes: list[str] = []
    active_sessions = 0
    health_ok = False

    timeout = aiohttp.ClientTimeout(total=timeout_s, sock_connect=min(5.0, timeout_s))
    try:
        async with aiohttp.ClientSession(timeout=timeout) as http:
            if health_url:
                try:
                    async with http.get(health_url) as resp:
                        if resp.status == 200:
                            data = await resp.json(content_type=None)
                            if isinstance(data, dict) and data.get("ok"):
                                health_ok = True
                                version = str(data.get("version") or "")
                                raw_modes = data.get("modes")
                                if isinstance(raw_modes, list):
                                    modes = [str(m) for m in raw_modes]
                                active_sessions = int(data.get("active_sessions") or 0)
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass

    client = GatewayClient(ws_url, token=token, client_name="openskydive-probe")
    try:
        welcome = await asyncio.wait_for(client.connect(), timeout=timeout_s)
        caps = welcome.get("capabilities") if isinstance(welcome, dict) else {}
        if continuous_audio is not None:
            created = await asyncio.wait_for(client.create_session(
                task="", profile="continuous", mode="realtime", audio=continuous_audio,
            ), timeout=timeout_s)
            caps = {**caps, **created["capabilities"]}
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        if isinstance(caps, dict) and isinstance(caps.get("modes"), list) and not modes:
            modes = [str(m) for m in caps["modes"]]
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "gateway_url": ws_url,
            "health_url": health_url,
            "health_ok": health_ok,
            "version": version,
            "modes": modes,
            "active_sessions": active_sessions,
            "capabilities": caps if isinstance(caps, dict) else {},
        }
    except (GatewayConnectionError, ProtocolError) as exc:
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "gateway_url": ws_url,
            "health_url": health_url,
            "health_ok": health_ok,
            "version": version,
            "modes": modes,
            "code": exc.code,
            "error": str(exc),
        }
    except asyncio.TimeoutError:
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "gateway_url": ws_url,
            "health_url": health_url,
            "health_ok": health_ok,
            "modes": modes,
            "code": "timeout",
            "error": f"Gateway connection timed out after {int(timeout_s)}s.",
        }
    finally:
        await client.close()
