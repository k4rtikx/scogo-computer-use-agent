"""Independent perception for an authorized, non-resumable gateway session."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time
from typing import Any, Callable

from ..backends.base import Runtime
from ..config import Settings
from ..protocol import now_ms
from ..routing import ConnectionPlan
from ..streaming import FrameAnalysis, LatestFrameMailbox, ScreenDiffDetector
from .gateway_client import GatewayClient, GatewayConnectionError
from .turns import GatewayTurns


@dataclass
class _CapturedFrame:
    image: Any
    size: tuple[int, int]
    mono: float
    detector: ScreenDiffDetector
    analysis: FrameAnalysis
    sig: bytes


class ContinuousTurns(GatewayTurns):
    """Keep capture and model progress alive without owning a second action loop."""

    def __init__(self, client: GatewayClient, settings: Settings, plan: ConnectionPlan) -> None:
        super().__init__(client, settings, plan)
        self.listening = self.speaking = self.bound = self.closing = False
        self.failure = ""
        self.created: dict[str, Any] = {}
        self._mailbox = LatestFrameMailbox()
        self._wake = asyncio.Event()
        self._sender_task: asyncio.Task | None = None
        self._detector: ScreenDiffDetector | None = None
        self._heartbeat = 0.0
        self._capture_done = False
        self._in_flight = False
        self.sent_frames = 0
        self.skipped_unchanged = 0
        self.transient_changes = 0

    @property
    def coalesced_frames(self) -> int:
        return self._mailbox.coalesced

    async def start(
        self, runtime: Runtime, suspended: Callable[[], bool], failed: Callable[[str], None],
        *, listening: bool,
    ) -> None:
        self.listening = listening
        self.created = await super().open("", instructions="", transcript=False, has_audio=False, metadata={})
        if self.closing:
            # Stop may have won while connect() was still awaiting hello.
            await self.client.close()
            raise GatewayConnectionError("Media activation was cancelled")
        self._capture_done = False
        self._sender_task = asyncio.create_task(
            self._sender(runtime, suspended, failed), name="continuous-frame-sender",
        )
        self._pump = asyncio.create_task(self._capture(runtime, suspended, failed), name="continuous-frames")

    def check(self) -> None:
        problem = self.failure or self.client.media_error
        if problem or self.closing or not self.client.connected or not self.client.session_id:
            raise GatewayConnectionError(problem or "Continuous media session is closed")

    async def bind_goal(
        self, task: str, *, spoken: bool, instructions: str, metadata: dict[str, Any],
    ) -> dict:
        self.check()
        if self.bound or self.speaking:
            raise GatewayConnectionError("Finish or interrupt the current instruction first")
        await self.client.set_goal(task, instructions=instructions, metadata=metadata, spoken=spoken)
        self.bound = True
        self.executed.clear()
        return self.created

    async def finish_goal(self) -> None:
        if self.bound and not self.closing and self.client.connected:
            await self.client.media_control("goal.clear")
        self.bound = False
        self.executed.clear()

    def _detector_for(self, size: tuple[int, int]) -> ScreenDiffDetector:
        if self._detector is None or (self._detector.width, self._detector.height) != size:
            # Tune for continuous capture: filter 2px caret/noise while catching ~24px UI controls.
            self._detector = ScreenDiffDetector(
                size[0], size[1],
                pixel_threshold=20,
                tile_threshold=5.0,
                change_threshold=0.00035,
                keyframe_interval_s=1.0,
            )
            self._heartbeat = 0.0
        return self._detector

    def _report_failure(self, exc: Exception, failed: Callable[[str], None]) -> None:
        if not self.closing and not self.failure:
            self.failure = f"Continuous perception stopped ({type(exc).__name__}). Reopen the session."
            failed(self.failure)

    async def _capture(
        self, runtime: Runtime, suspended: Callable[[], bool], failed: Callable[[str], None],
    ) -> None:
        interval = 1 / max(1, min(self.settings.fps, self.created["capabilities"].get("max_fps") or 4))
        next_tick = time.monotonic()
        try:
            while not self.closing:
                self.check()
                start = time.monotonic()
                if not suspended():
                    epoch = self._mailbox.epoch
                    size = runtime.size
                    image = await runtime.capture()
                    if self.closing:
                        return
                    if not suspended() and size == runtime.size:
                        detector = self._detector_for(size)
                        analysis, sig = await asyncio.to_thread(detector.compare, image, now=start)
                        if self.closing:
                            return
                        if not suspended() and size == runtime.size and detector is self._detector:
                            meaningful = analysis.ui_state == "initial" or analysis.changed
                            heartbeat_due = start >= self._heartbeat
                            if meaningful or heartbeat_due or self._mailbox.has_pending or self._in_flight:
                                self._mailbox.put(
                                    _CapturedFrame(image, size, start, detector, analysis, sig),
                                    meaningful=meaningful,
                                    epoch=epoch,
                                )
                                self._wake.set()
                            else:
                                self.skipped_unchanged += 1
                next_tick = max(next_tick + interval, time.monotonic())
                await asyncio.sleep(max(0.0, next_tick - time.monotonic()))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._report_failure(exc, failed)
        finally:
            self._capture_done = True
            self._wake.set()

    async def _sender(
        self, runtime: Runtime, suspended: Callable[[], bool], failed: Callable[[str], None],
    ) -> None:
        try:
            while not self.closing:
                taken = self._mailbox.take()
                if taken is None:
                    if self._capture_done:
                        return
                    self._wake.clear()
                    if self._mailbox.has_pending or self._capture_done or self.closing:
                        continue
                    await self._wake.wait()
                    continue

                item, meaningful, transient_evicted = taken
                if self.frame_lock.locked():
                    # Yield to pinned turn observations without dropping transient signals.
                    async with self.frame_lock:
                        pass
                    if self.closing:
                        return
                    if self._mailbox.has_pending:
                        if meaningful or transient_evicted:
                            self._mailbox.mark_transient()
                        continue

                self.check()
                if self.closing or suspended() or item.size != runtime.size or item.detector is not self._detector:
                    continue

                analysis, sig = item.analysis, item.sig
                if item.detector._seq >= analysis.seq or item.detector._prev is not None and analysis.ui_state == "initial":
                    analysis, sig = await asyncio.to_thread(item.detector.compare, item.image, now=item.mono)
                    if self.closing or suspended() or item.size != runtime.size or item.detector is not self._detector:
                        continue

                first = analysis.ui_state == "initial"
                heartbeat_due = item.mono >= self._heartbeat
                if not (first or analysis.changed or transient_evicted or heartbeat_due):
                    self.skipped_unchanged += 1
                    continue

                telemetry: dict[str, Any] = {"stream": True, "capture_mono_ms": int(item.mono * 1000)}
                if transient_evicted:
                    telemetry["transient_evicted"] = True
                self._in_flight = True
                try:
                    await asyncio.wait_for(
                        self.client.send_frame(
                            item.image,
                            screen_size=item.size,
                            capture_ts_ms=max(now_ms(), self.last_action_ms + 1),
                            telemetry=telemetry,
                        ),
                        timeout=3,
                    )
                finally:
                    self._in_flight = False
                if self.closing:
                    return
                if not suspended() and item.size == runtime.size and item.detector is self._detector:
                    item.detector.commit(sig, analysis)
                self._heartbeat = item.mono + 1.0
                self.sent_frames += 1
                if transient_evicted:
                    self.transient_changes += 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._report_failure(exc, failed)

    def revoke(self) -> None:
        """Stop accepting media synchronously, before any transport cleanup."""
        self.closing = True
        self.listening = self.speaking = False
        self._mailbox.clear()
        self._wake.set()

    async def close(self) -> None:
        self.revoke()
        sender, self._sender_task = self._sender_task, None
        if sender is not None:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
        await super().close()
        await self.client.close()
