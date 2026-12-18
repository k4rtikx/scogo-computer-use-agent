"""Bounded, speculative multimodal prefill for a single local Omni session.

The Thinker audio tower uses noncausal attention within each window. The
runtime verifies processed windows before reuse. GPU work is serialized with
generation. A decoder can service a newer input between its own tokens.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image

from ..protocol import AUDIO_SAMPLE_RATE, FramePacket
from .continuous import ContinuousInput
from .omni_speech import SpeechFeatures

logger = logging.getLogger(__name__)


@dataclass
class MediaPrefix:
    cache: Any
    position: int
    tokens: int
    # The visual boundary is immutable and shared only within this goal.
    visual: MediaPrefix | None = None
    speech: SpeechFeatures | None = None
    encoder_tokens_reused: int = 0
    decoder_tokens_reused: int = 0


_MediaKey = tuple[bytes, bytes, bytes]


@dataclass(frozen=True)
class _Batch:
    frame: FramePacket
    previous: bytes
    pcm: bytes
    utterance: int
    generation: int
    reduced: bool


def _preview(jpeg: bytes) -> bytes:
    """Reduce only speculative work. The frame ring retains the original bytes."""
    with Image.open(io.BytesIO(jpeg)) as image:
        if max(image.size) <= 640:
            return jpeg
        image.thumbnail((640, 640), Image.Resampling.BILINEAR)
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=80)
        return buffer.getvalue()


def _key(jpeg: bytes, pcm: bytes, previous: bytes) -> _MediaKey:
    return (hashlib.sha256(previous).digest(), hashlib.sha256(jpeg).digest(),
            hashlib.sha256(pcm).digest() if pcm else b"")


def _reuse(
    current: tuple[_MediaKey, MediaPrefix] | None, key: _MediaKey,
) -> tuple[MediaPrefix | None, SpeechFeatures | None]:
    """Match visual KV and speech embeddings independently, within one goal."""
    if current is None:
        return None, None
    prior, prefix = current
    visual = prefix.visual if prior[2] else prefix
    return (visual if prior[:2] == key[:2] else None,
            prefix.speech if key[2] and prior[2] == key[2] else None)


class LiveOmniInput:
    """Only the newest unprocessed pixels and complete audio prefix are pending."""

    def __init__(self, media: ContinuousInput, runtime: Any, state: Any) -> None:
        self.media = media
        self.runtime = runtime
        self.state = state
        self._loop = asyncio.get_running_loop()
        self._lock = threading.Lock()
        self._wake = asyncio.Event()
        self._closed = False
        self._failed = False
        self._generation = 0
        self._turn: str | None = None
        self._pending: _Batch | None = None
        self._latest: FramePacket | None = None
        self._adaptive = (getattr(runtime, "wide_decoder", False) and runtime.kv_mode == "prefix"
                          and runtime.image_max_pixels >= 1920 * 1080)
        self._last_change: float | None = None
        self._rapid_until = 0.0
        self._last_samples = 0
        self._prefix: tuple[_MediaKey, MediaPrefix] | None = None
        self._last_update = 0.0
        self._first_refresh = False
        self._coalesced = 0
        self._worker = asyncio.create_task(self._run(), name="omni-live-prefill")

    def offer(self, frame: FramePacket | None = None) -> None:
        if self._closed or self._failed:
            return
        now = time.perf_counter()
        if frame is not None:
            if self._adaptive and (self._latest is None or frame.data != self._latest.data):
                if self._last_change is not None and now - self._last_change < 0.7:
                    self._rapid_until = now + 0.7
                self._last_change = now
            self._latest = frame
        if self._latest is None:
            return
        samples = self.media.samples
        if not self.media.complete and samples - self._last_samples < AUDIO_SAMPLE_RATE // 2:
            if frame is None:
                return
            samples = self._last_samples
        self._last_samples = samples
        pcm = bytes(self.media.pcm[:samples * 2])
        reference = self.media.reference(self._latest)
        reduced = now < self._rapid_until and max(self._latest.width, self._latest.height) > 640
        item = _Batch(self._latest, reference.data if reference else b"", pcm,
                      self.media.utterance if samples else 0, self._generation, reduced)
        with self._lock:
            if self._pending:
                self._coalesced += 1
            self._pending = item
        self._wake.set()

    def begin_turn(self, turn_id: str, frame_seq: int) -> None:
        """Reserve GPU scheduling for an observation the client actually requested."""
        with self._lock:
            self._turn = turn_id
            self._first_refresh = True
            if self._pending and self._pending.frame.frame_seq <= frame_seq:
                self._pending = None

    def end_turn(self, turn_id: str) -> None:
        with self._lock:
            if self._turn != turn_id:
                return
            self._turn = None
            if self._pending:
                self._wake.set()

    async def _run(self) -> None:
        while not self._closed:
            await self._wake.wait()
            self._wake.clear()
            if self._closed:
                break
            if self._turn:
                continue
            if self.media.complete or self.media.active:
                # A final PCM packet and a pinned observation usually arrive
                # together. Coalesce this burst before reserving the GPU.
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=0.03)
                except asyncio.TimeoutError:
                    pass
                self._wake.clear()
            if not self._closed and not self._turn and self._pending:
                await asyncio.to_thread(self._background)

    def _background(self) -> None:
        try:
            self.runtime.ensure_loaded()
            with self.runtime._lock:
                self._prepare()
        except Exception as exc:
            self._error(exc)

    def _error(self, exc: Exception) -> None:
        if self._closed or self._failed:
            return
        self._failed = True
        logger.warning("Live Omni prefill failed (%s)", type(exc).__name__, exc_info=True)
        self._notify(self._generation, {"stage": "prefill", "failed": True})

    def _notify(self, generation: int, values: dict[str, Any]) -> None:
        def notify() -> None:
            if not self._closed and generation == self._generation:
                self._loop.create_task(self.media.report(values))

        self._loop.call_soon_threadsafe(notify)

    def _prepare(self, *, during_decode: bool = False) -> None:
        # Called with the GPU lock. Never hold the mailbox lock across model work.
        with self._lock:
            if self._turn and not during_decode:
                return
            batch, self._pending = self._pending, None
            current = self._prefix
        if batch is None or self._closed or self._failed or batch.generation != self._generation:
            return
        jpeg = _preview(batch.frame.data) if batch.reduced else batch.frame.data
        previous = _preview(batch.previous) if batch.reduced and batch.previous else batch.previous
        # A later full-resolution bind must never see a preview as an exact hit.
        key = _key(jpeg, batch.pcm, previous)
        if current and key == current[0]:
            return
        if during_decode:
            self._first_refresh = False
        started = time.perf_counter()
        if during_decode and self.runtime.prefetch_vision(self.state, jpeg):
            self._last_update = time.perf_counter()
            self._notify(batch.generation, {
                "stage": "vision", "frame_seq": batch.frame.frame_seq, "samples": 0,
                "reduced": batch.reduced,
                "coalesced": self._coalesced, "elapsed_ms": round(1000 * (self._last_update - started), 1),
            })
            return
        visual, speech = _reuse(current, key)
        result = self.runtime.prefill_media(
            self.state, jpeg, batch.pcm, previous, visual=visual, speech=speech,
            prior=current[1] if current else None,
        )
        self._last_update = time.perf_counter()
        with self._lock:
            if self._closed or self._generation != batch.generation:
                return
            self._prefix = key, result
        self._notify(batch.generation, {
            "stage": "prefill", "frame_seq": batch.frame.frame_seq, "visual_reused": visual is not None,
            "reduced": batch.reduced,
            "speech_reused": speech is not None,
            "encoder_tokens_reused": result.encoder_tokens_reused,
            "decoder_tokens_reused": result.decoder_tokens_reused,
            "utterance": batch.utterance, "samples": len(batch.pcm) // 2,
            "tokens": result.tokens, "images": 2 if batch.previous else 1, "coalesced": self._coalesced,
            "elapsed_ms": round(1000 * (self._last_update - started), 1),
        })

    def between_tokens(self) -> None:
        # Compact commands can finish inside one refresh interval. Process the
        # first changed frame immediately, then limit competition with decode.
        if self._pending and (self._first_refresh or time.perf_counter() - self._last_update >= 0.45):
            try:
                self._prepare(during_decode=True)
            except Exception as exc:
                self._error(exc)
                raise

    def bind(self, jpeg: bytes, pcm: bytes, previous: bytes = b"") -> MediaPrefix:
        """Never substitute newer pixels or shorter audio for the pinned observation."""
        if self._closed or self._failed:
            raise RuntimeError("Continuous input is unavailable")
        key = _key(jpeg, pcm, previous)
        with self._lock:
            current = self._prefix
            generation = self._generation
        hit = current is not None and current[0] == key
        visual, speech = _reuse(current, key)
        result = current[1] if hit else self.runtime.prefill_media(
            self.state, jpeg, pcm, previous, visual=visual, speech=speech,
            prior=current[1] if current else None,
        )
        with self._lock:
            if generation != self._generation or self._closed:
                raise RuntimeError("Media was retired during prefill")
            self._prefix = key, result
            self._last_update = time.perf_counter()
        self._notify(generation, {
            "stage": "bind", "reused": hit, "visual_reused": visual is not None,
            "speech_reused": speech is not None,
            "encoder_tokens_reused": 0 if hit else result.encoder_tokens_reused,
            "decoder_tokens_reused": 0 if hit else result.decoder_tokens_reused,
            "tokens": result.tokens, "samples": len(pcm) // 2,
            "utterance": self.media.utterance if pcm else 0, "images": 2 if previous else 1,
        })
        return result

    def clear_goal(self) -> None:
        with self._lock:
            self._generation += 1
            self._turn = None
            self._pending = None
            self._prefix = None
            self._last_change = None
            self._rapid_until = 0.0
            self._last_samples = 0

    async def close(self) -> None:
        self._closed = True
        self.clear_goal()
        self._latest = None
        self._wake.set()
        await self._worker
