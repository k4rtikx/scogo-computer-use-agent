"""Session-local state for the opt-in continuous.v1 extension."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from ..protocol import AUDIO_SAMPLE_RATE, BAD_MESSAGE, UNSUPPORTED_CAPABILITY, FramePacket, ProtocolError
from ..protocol.gateway_v1 import MAX_SPEECH_SAMPLES


def _number(data: dict[str, Any], name: str) -> int:
    n = data.get(name)
    if type(n) is not int or n < 0:
        raise ProtocolError(BAD_MESSAGE, f"Expected a nonnegative integer {name}")
    return n


@dataclass
class ContinuousInput:
    native: bool
    report: Callable[[dict[str, Any]], Awaitable[None]]
    pcm: bytearray = field(default_factory=bytearray)
    utterance: int = 0
    capture_ms: int = -1
    recording: bool = False
    complete: bool = False
    revision: int = 0
    active: bool = False
    frame_floor: int = 0
    temporal: bool = False
    previous: FramePacket | None = None
    pending: tuple[str, str, FramePacket] | None = None

    @property
    def samples(self) -> int:
        return len(self.pcm) // 2

    def clear(self) -> None:
        self.active = self.recording = self.complete = False
        self.pcm.clear()
        self.forget_frames()

    def forget_frames(self) -> None:
        self.previous = self.pending = None

    def reference(self, frame: FramePacket) -> FramePacket | None:
        """An accepted action's input frame survives newer idle heartbeats."""
        prev = self.previous
        if (not self.temporal or prev is None or prev.frame_seq >= frame.frame_seq
                or (prev.screen_width, prev.screen_height) != (frame.screen_width, frame.screen_height)
                or prev.data == frame.data):
            return None
        return prev

    def receipt(self, data: dict[str, Any]) -> bool:
        if (not self.active or data.get("revision") != self.revision or not self.pending
                or (data.get("turn_id"), data.get("action_id")) != self.pending[:2]):
            return False
        accepted = data.get("ok") is True and not (data.get("denied") or data.get("blocked"))
        self.previous = self.pending[2] if accepted and self.temporal else None
        self.pending = None
        return True

    def audio(self, data: dict[str, Any]) -> bool:
        """Return whether the adapter has new media. Never repair missing samples."""
        if not self.native:
            raise ProtocolError(UNSUPPORTED_CAPABILITY, "Native audio was not negotiated")
        if self.active:
            raise ProtocolError(BAD_MESSAGE, "Interrupt the current goal before new speech")
        utterance = _number(data, "utterance")
        kind = data["type"]
        if kind == "media.begin":
            ts = _number(data, "capture_ms")
            if self.recording or self.complete or utterance <= self.utterance or ts < self.capture_ms:
                raise ProtocolError(BAD_MESSAGE, "Out-of-order speech start")
            self.recording = True
            self.utterance, self.capture_ms = utterance, ts
            return False
        if not self.recording or utterance != self.utterance:
            raise ProtocolError(BAD_MESSAGE, "Missing speech start or stale utterance")
        offset = _number(data, "offset")
        if kind == "media.end":
            if offset != self.samples or offset < AUDIO_SAMPLE_RATE // 10:
                raise ProtocolError(BAD_MESSAGE, "Missing or truncated speech. Repeat the instruction.")
            # Raw API clients may never have performed voice activity detection.
            if not any(self.pcm):
                raise ProtocolError(BAD_MESSAGE, "Cannot use silent audio as a spoken instruction")
            self.recording, self.complete = False, True
            return True
        raw = data.get("pcm")
        if not isinstance(raw, str) or len(raw) > 44_000:
            raise ProtocolError(BAD_MESSAGE, "Invalid PCM payload")
        try:
            pcm = base64.b64decode(raw, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ProtocolError(BAD_MESSAGE, "Invalid PCM encoding") from exc
        if not pcm or len(pcm) % 2 or len(pcm) > 2 * AUDIO_SAMPLE_RATE:
            raise ProtocolError(BAD_MESSAGE, "Expected up to one second of PCM16")
        if offset < self.samples and self.pcm[offset * 2:offset * 2 + len(pcm)] == pcm:
            return False
        if offset != self.samples or offset + len(pcm) // 2 > MAX_SPEECH_SAMPLES:
            raise ProtocolError(BAD_MESSAGE, "Speech gap or overflow. Repeat the instruction.")
        self.pcm.extend(pcm)
        return True

    def activate(self, data: dict[str, Any], last_frame: int) -> str:
        revision = _number(data, "revision")
        text = data.get("text", "")
        if self.active or self.recording or revision <= self.revision or not isinstance(text, str):
            raise ProtocolError(BAD_MESSAGE, "Invalid or premature goal")
        if self.complete:
            if _number(data, "utterance") != self.utterance or text.strip():
                raise ProtocolError(BAD_MESSAGE, "Bind the completed utterance exactly once")
        elif "utterance" in data or not text.strip():
            raise ProtocolError(BAD_MESSAGE, "A complete instruction is required")
        self.active = True
        self.revision = revision
        self.frame_floor = last_frame
        return text.strip()

    def require_goal(self, data: dict[str, Any], obs_seq: int) -> None:
        if not self.active or _number(data, "revision") != self.revision or obs_seq <= self.frame_floor:
            raise ProtocolError(BAD_MESSAGE, "Expected a fresh observation for the current goal")
        self.frame_floor = obs_seq
