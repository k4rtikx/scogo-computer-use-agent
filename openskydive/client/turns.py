"""Transport boundary for snapshot inference.

The desktop owns the task loop. A gateway holds connection state and the
wire-level turn IDs. It cannot authorize or execute an input. Native Realtime
still uses this request/response bridge until it has an independent event loop.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from PIL import Image, ImageChops

from ..actions import Action
from ..backends.base import Runtime
from ..config import Settings
from ..protocol import UNSUPPORTED_CAPABILITY, ProtocolError, now_ms
from ..providers.base import PlanContext
from ..routing import ConnectionPlan
from ..ui_elements import ControlSnapshot, EditorFocus, WindowId
from .gateway_client import GatewayClient

logger = logging.getLogger(__name__)


def changed_tiles(before: Image.Image, after: Image.Image) -> int | None:
    """Count small high-contrast changes. This is not a text or task verifier."""
    if before.size != after.size:
        return None
    # Average 2x2 pixels to suppress compression noise. Count 48px tiles with
    # at least about 5% changed samples, without retaining content or locations.
    delta = ImageChops.difference(before.convert("L").reduce(2), after.convert("L").reduce(2))
    mask = delta.point([0] * 36 + [255] * 220)
    return sum(mask.reduce(24).histogram()[13:])


async def wait_for_editor(
    foreground: Callable[[], WindowId], matches: Callable[[WindowId], bool],
    interrupted: Callable[[], bool], *, timeout: float = 4.0, stable_for: float = 0.10,
) -> WindowId | None:
    """Wait for a stable, matching destination without capturing or generating input."""
    deadline = time.monotonic() + timeout
    candidate = None
    since = 0.0
    while not interrupted():
        now = time.monotonic()
        if now >= deadline:
            break
        current = foreground()
        if not all(current) or not matches(current):
            candidate = None
        elif current != candidate:
            candidate, since = current, now
        elif now - since >= stable_for:
            return current
        await asyncio.sleep(min(0.04, deadline - now))
    return None


@dataclass
class Turn:
    """One observation shared by direct HTTP and gateway requests.

    Only context goes to a model. Window identity and submission state stay
    on the client, including when vision_only is enabled.
    """

    context: PlanContext
    revision: int
    capture_ms: float
    window: str
    obs_seq: int = 0
    obs_revision: int = 0
    turn_id: str = ""
    sent_input: bool = False
    window_id: WindowId | int | None = None
    window_bounds: tuple[int, int, int, int] | None = None
    controls: ControlSnapshot | None = None
    editor_focus: EditorFocus | None = None
    focus_id: Any = None
    app_state: tuple[Any, Any] | None = None

    def same_pointer_target(self, action: Action, current: Image.Image) -> bool:
        """Conservative local check after human approval, including both drag endpoints.

        Compare a small neighborhood, ignoring isolated cursor/antialiasing
        noise. This only detects change. It cannot prove that a click is safe.
        """
        before = self.context.screen
        if current.size != before.size:
            return False
        if action.type == "scroll" and (action.x is None or action.y is None):
            small_a = before.convert("RGB").resize((160, 100), Image.Resampling.BILINEAR)
            small_b = current.convert("RGB").resize((160, 100), Image.Resampling.BILINEAR)
            diff = ImageChops.difference(small_a, small_b)
            r, g, b = diff.split()
            peak = ImageChops.lighter(ImageChops.lighter(r, g), b)
            return sum(peak.histogram()[24:]) <= small_a.width * small_a.height * 0.08
        points = [(action.x, action.y)]
        if action.type == "drag" or (action.type == "annotate" and action.to_x is not None):
            points.append((action.to_x, action.to_y))
        width, height = self.context.screen_size
        limit = 0.06 if action.type == "scroll" else 0.045
        for x, y in points:
            if x is None or y is None or not (0 <= x < width and 0 <= y < height):
                return False
            px, py = round(x * before.width / width), round(y * before.height / height)
            box = max(0, px - 24), max(0, py - 24), min(before.width, px + 24), min(before.height, py + 24)
            delta = ImageChops.difference(before.crop(box).convert("RGB"), current.crop(box).convert("RGB"))
            area = max(1, delta.width * delta.height)
            for channel in delta.split():
                if sum(channel.histogram()[24:]) > area * limit:
                    return False
        return True

    def same_typing_surface(self, current: Image.Image) -> bool:
        """Detect structural/focus visual shifts before typing while ignoring caret blinks."""
        before = self.context.screen
        if current.size != before.size:
            return False
        small_a = before.convert("RGB").resize((160, 100), Image.Resampling.BILINEAR)
        small_b = current.convert("RGB").resize((160, 100), Image.Resampling.BILINEAR)
        diff = ImageChops.difference(small_a, small_b)
        r, g, b = diff.split()
        peak = ImageChops.lighter(ImageChops.lighter(r, g), b)
        gw, gh = small_a.size
        if sum(peak.histogram()[22:]) > gw * gh * 0.05:
            return False
        cols, rows = 16, 10
        cw, ch = max(1, gw // cols), max(1, gh // rows)
        dirty_tiles = 0
        for row in range(rows):
            y0 = row * ch
            y1 = gh if row == rows - 1 else (row + 1) * ch
            for col in range(cols):
                x0 = col * cw
                x1 = gw if col == cols - 1 else (col + 1) * cw
                tile = peak.crop((x0, y0, x1, y1))
                if sum(tile.histogram()[22:]) > max(1, tile.width * tile.height) * 0.20:
                    dirty_tiles += 1
                    if dirty_tiles >= 2:
                        return False
        return True


class GatewayTurns:
    def __init__(self, client: GatewayClient, settings: Settings, plan: ConnectionPlan) -> None:
        self.client = client
        self.settings = settings
        self.plan = plan
        self.mode = plan.mode
        self.executed: set[str] = set()
        self.last_action_ms = 0
        self.frame_lock = asyncio.Lock()
        self.stream_enabled = asyncio.Event()
        self._pump: asyncio.Task | None = None

    async def open(
        self, task: str, *, instructions: str, transcript: bool, has_audio: bool, metadata: dict[str, Any],
    ) -> dict:
        if not self.client.connected:
            await self.client.connect()
        # Voice provenance alone does not imply raw PCM. Never request native
        # audio from an A/step model when the input is text.
        want_audio = has_audio or self.plan.voice == "native" or (self.plan.legacy_pcm and not transcript)
        options = dict(
            task=task,
            mode=self.plan.mode,
            instructions=instructions,
            profile=self.plan.profile,
            temporal_frames=2 if self.settings.temporal_context else 1,
            streaming_actions=self.settings.stream_actions,
            audio=want_audio,
            metadata=metadata,
        )
        try:
            created = await self.client.create_session(**options)
        except ProtocolError as exc:
            # Only legacy screen-streaming clients requested an *optional*
            # microphone on a keyboard turn. Submitted audio is mandatory.
            if exc.code != UNSUPPORTED_CAPABILITY or has_audio or not (want_audio and self.plan.legacy_pcm):
                raise
            options["audio"] = False
            created = await self.client.create_session(**options)
        caps = dict(created.get("capabilities") or {})
        self.mode = created.get("mode") or self.plan.mode
        if self.mode != self.plan.mode or (options["audio"] and not caps.get("audio")):
            raise ProtocolError(UNSUPPORTED_CAPABILITY, "Gateway did not accept the requested mode or audio.")
        return {
            "gateway_session_id": created.get("session_id"),
            "mode": self.mode,
            "route": created.get("route"),
            "capabilities": caps,
        }

    async def request(self, turn: Turn, interrupted: Callable[[], bool]) -> bytes | None:
        """Freeze the frame ring until the gateway acknowledges this observation."""
        ctx = turn.context
        self.stream_enabled.clear()
        include_prev = self.settings.temporal_context and (
            ctx.prev_screen is not None or (self.mode != "step" and not self.plan.continuous)
        )
        async with self.frame_lock:
            if interrupted():
                return None
            telemetry = {"capture_ms": turn.capture_ms}
            if turn.obs_revision:
                telemetry["obs_revision"] = int(turn.obs_revision)
            if self.plan.continuous:
                telemetry["capture_mono_ms"] = int(time.monotonic() * 1000 - turn.capture_ms)
            if not self.settings.vision_only:
                if turn.window_id is not None:
                    telemetry["fg_id"] = hashlib.blake2b(repr(turn.window_id).encode("utf-8"), digest_size=8).hexdigest()
                elif turn.window:
                    telemetry["fg_id"] = hashlib.blake2b(turn.window.encode("utf-8"), digest_size=8).hexdigest()
                if turn.focus_id is not None:
                    telemetry["focus_id"] = hashlib.blake2b(repr(turn.focus_id).encode("utf-8"), digest_size=8).hexdigest()
            seq, _, jpeg = await self.client.send_frame(
                ctx.screen,
                screen_size=ctx.screen_size,
                capture_ts_ms=max(now_ms(), self.last_action_ms + 1),
                prev_frame_seq=(self.client.frame_seq or None) if include_prev and not self.plan.continuous else None,
                telemetry=telemetry,
            )
            turn.obs_seq = seq
            if interrupted():
                return None
            turn.turn_id = await self.client.request_turn(
                obs_seq=seq,
                step=ctx.step,
                include_prev=include_prev,
                history=ctx.history[-18:],
                user_messages=ctx.corrections,
                memories=ctx.memories,
                metadata=ctx.metadata,
            )
            return jpeg

    async def send_guidance(self, turn_id: str, pending: list[str], cancelled: asyncio.Event) -> None:
        # Successfully sent corrections must not be duplicated in the next
        # turn.request. Keep unsent corrections in their original order.
        while self.client.connected and pending and not cancelled.is_set():
            try:
                await self.client.send_user_message(pending[0])
            except Exception:
                break
            pending.pop(0)
        if self.mode != "realtime" or pending:
            await self.client.cancel_turn(turn_id, reason="user_message")

    def start_pump(self, runtime: Runtime, max_fps: int) -> None:
        if self.mode == "realtime" and self.settings.temporal_context:
            self._pump = asyncio.create_task(self._stream_frames(runtime, max_fps), name="openskydive-rt-frames")

    async def _stream_frames(self, runtime: Runtime, max_fps: int) -> None:
        """Compatibility only. A step gateway never starts a background sender."""
        interval = 1.0 / max(1, min(max_fps, self.settings.fps))
        while True:
            await self.stream_enabled.wait()
            await asyncio.sleep(interval)
            if self.frame_lock.locked() or not self.client.connected:
                continue
            async with self.frame_lock:
                if not self.stream_enabled.is_set():
                    continue
                try:
                    start = time.perf_counter()
                    frame = await runtime.capture()
                    if not self.stream_enabled.is_set():
                        continue
                    await self.client.send_frame(
                        frame,
                        screen_size=runtime.size,
                        capture_ts_ms=max(now_ms(), self.last_action_ms + 1),
                        telemetry={"capture_ms": round((time.perf_counter() - start) * 1000, 2), "stream": True},
                    )
                except Exception:
                    logger.debug("Realtime frame upload failed", exc_info=True)

    async def close(self) -> None:
        self.stream_enabled.clear()
        if self._pump is not None:
            self._pump.cancel()
            await asyncio.gather(self._pump, return_exceptions=True)
            self._pump = None
