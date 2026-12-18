"""Bounded, frame-pinned visual sessions for local and HTTP inference workers."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from abc import abstractmethod
from collections import OrderedDict
from contextlib import suppress
from typing import Any, AsyncIterator, Generic, Protocol, TypeVar

from ..protocol import MODEL_UNAVAILABLE, STALE_OBSERVATION, FramePacket, ProtocolError, validate_norm1000_action
from .adapters import AdapterEvent, AdapterSession, SessionConfig, TurnRequest
from .qwen_policy import Decision

logger = logging.getLogger(__name__)


class Observation(Protocol):
    thumbnail: bytes


Block = TypeVar("Block", bound=Observation)


def _key(frame: FramePacket) -> bytes:
    return hashlib.blake2b(frame.data, digest_size=20).digest()


def frame_fg_token(frame: FramePacket) -> Any:
    """Extract opaque foreground/focus identity without exposing raw window titles."""
    telemetry = getattr(frame, "telemetry", None)
    if isinstance(telemetry, dict):
        for key in ("fg_id", "window_id", "foreground_id", "fg_hash", "foreground_hash", "focus_id"):
            val = telemetry.get(key)
            if val is not None:
                return val
    return getattr(frame, "window_id", None)


def observation_identity_valid(
    session_id: str,
    req: TurnRequest,
    latest_frame: FramePacket | None = None,
    *,
    strict_seq: bool = True,
    require_frame_session: bool = True,
) -> bool:
    """Verify request session, frame identity, sequence, and non-empty image dims."""
    frame = getattr(req, "frame", None)
    if req.session_id != session_id or frame is None:
        return False
    if (require_frame_session or latest_frame is not None) and getattr(frame, "session_id", None) != req.session_id:
        return False
    frame_seq = getattr(frame, "frame_seq", None)
    if frame_seq is None:
        return False
    if frame_seq != req.obs_seq:
        if strict_seq or latest_frame is not None or frame_seq > req.obs_seq:
            return False
    if getattr(frame, "screen_width", 0) <= 0 or getattr(frame, "screen_height", 0) <= 0:
        return False
    return bool(getattr(frame, "data", b""))


def frame_identity_stale(req_frame: FramePacket, latest_frame: FramePacket | None) -> bool:
    """Check whether a newer observation invalidated dimensions or foreground identity."""
    if latest_frame is None or getattr(latest_frame, "frame_seq", 0) <= getattr(req_frame, "frame_seq", 0):
        return False
    if (latest_frame.screen_width, latest_frame.screen_height) != (
        req_frame.screen_width,
        req_frame.screen_height,
    ):
        return True
    old_fg = frame_fg_token(req_frame)
    new_fg = frame_fg_token(latest_frame)
    if old_fg is not None and new_fg is not None and old_fg != new_fg:
        return True
    old_tel = getattr(req_frame, "telemetry", None)
    new_tel = getattr(latest_frame, "telemetry", None)
    if isinstance(old_tel, dict) and isinstance(new_tel, dict):
        old_focus = old_tel.get("focus_id")
        new_focus = new_tel.get("focus_id")
        if old_focus is not None and new_focus is not None and old_focus != new_focus:
            return True
    return False


def _max_channel_changed(diff_rgb: Any, *, delta_min: int = 22) -> int:
    """Count pixels where at least one RGB channel changed by >= delta_min."""
    from PIL import ImageChops

    r, g, b = diff_rgb.split()
    peak = ImageChops.lighter(ImageChops.lighter(r, g), b)
    return sum(peak.histogram()[delta_min:])


def _compare_action_scene(
    old_pil: Any,
    new_pil: Any,
    grid_a: Any,
    grid_b: Any,
    action: dict[str, Any],
) -> bool:
    from PIL import ImageChops

    action_type = str(action.get("type", ""))
    if action_type in {"key", "wait", "done", "ask", "noop"}:
        return False
    if action_type not in {"click", "double_click", "right_click", "drag", "move", "scroll", "type", "annotate"}:
        return False

    grid_diff = ImageChops.difference(grid_a, grid_b)
    gw, gh = grid_a.size
    global_changed = _max_channel_changed(grid_diff, delta_min=22) / max(1, gw * gh)
    global_limit = 0.05 if action_type == "type" else (0.07 if action_type in {"scroll", "drag"} else 0.09)
    if global_changed > global_limit:
        return True

    if action_type == "type" or (action_type == "scroll" and (action.get("x") is None or action.get("y") is None)):
        # Localized tile scan (16x10 cells) catches popup/dialog/focus shifts below global average
        # while tolerating a single-tile 1-2px cursor blink or minor distant animation.
        cols, rows = 16, 10
        cw, ch = max(1, gw // cols), max(1, gh // rows)
        dirty_tiles = 0
        r, g, b = grid_diff.split()
        peak_grid = ImageChops.lighter(ImageChops.lighter(r, g), b)
        tile_limit = 2 if action_type == "type" else 3
        for row in range(rows):
            y0 = row * ch
            y1 = gh if row == rows - 1 else (row + 1) * ch
            for col in range(cols):
                x0 = col * cw
                x1 = gw if col == cols - 1 else (col + 1) * cw
                tile = peak_grid.crop((x0, y0, x1, y1))
                area = max(1, tile.width * tile.height)
                if sum(tile.histogram()[22:]) > area * 0.20:
                    dirty_tiles += 1
                    if dirty_tiles >= tile_limit:
                        return True

    points: list[tuple[int, int]] = []
    if action.get("x") is not None and action.get("y") is not None:
        points.append((int(action["x"]), int(action["y"])))
    if action_type in {"drag", "annotate"} and action.get("to_x") is not None and action.get("to_y") is not None:
        points.append((int(action["to_x"]), int(action["to_y"])))

    if points and action_type in {"click", "double_click", "right_click", "drag", "move", "scroll", "annotate"}:
        fw, fh = old_pil.size
        # Use finer resolution when full frames are available vs 96x60 thumbnail fallback.
        fine = fw >= 160 and fh >= 120
        rx = max(3, round(fw * 0.018)) if fine else 2
        ry = max(3, round(fh * 0.022)) if fine else 2
        local_limit = 0.035 if action_type != "scroll" else 0.055
        for nx, ny in points:
            cx = max(0, min(fw - 1, nx * fw // 1000))
            cy = max(0, min(fh - 1, ny * fh // 1000))
            box = (max(0, cx - rx), max(0, cy - ry), min(fw, cx + rx + 1), min(fh, cy + ry + 1))
            local = ImageChops.difference(old_pil.crop(box), new_pil.crop(box))
            changed = _max_channel_changed(local, delta_min=22)
            area = max(1, local.width * local.height)
            if changed > area * local_limit:
                return True
    return False


def scene_changed_packets(old_frame: FramePacket, new_frame: FramePacket, action: dict[str, Any]) -> bool:
    """Action-aware stale-observation detector operating directly on full FramePackets."""
    if frame_identity_stale(old_frame, new_frame):
        return True
    if getattr(old_frame, "data", None) == getattr(new_frame, "data", None):
        return False
    action_type = str(action.get("type", ""))
    if action_type in {"key", "wait", "done", "ask", "noop"}:
        return False

    from PIL import Image

    old_pil = old_frame.to_pil().convert("RGB")
    new_pil = new_frame.to_pil().convert("RGB")
    if old_pil.size != new_pil.size:
        return True
    if old_pil.width > 960 or old_pil.height > 600:
        scale = min(960 / old_pil.width, 600 / old_pil.height)
        work_size = (max(1, round(old_pil.width * scale)), max(1, round(old_pil.height * scale)))
        old_pil = old_pil.resize(work_size, Image.Resampling.BILINEAR)
        new_pil = new_pil.resize(work_size, Image.Resampling.BILINEAR)
    grid_a = old_pil.resize((160, 100), Image.Resampling.BILINEAR)
    grid_b = new_pil.resize((160, 100), Image.Resampling.BILINEAR)
    return _compare_action_scene(old_pil, new_pil, grid_a, grid_b, action)


def _scene_changed(
    old: Observation,
    new: FramePacket,
    action: dict[str, Any],
    old_frame: FramePacket | None = None,
) -> bool:
    """Discard stale pointer, drag, scroll, or typing decisions. Never substitute newer pixels."""
    if old_frame is not None:
        return scene_changed_packets(old_frame, new, action)

    from PIL import Image

    grid_a = Image.frombytes("RGB", (96, 60), old.thumbnail)
    grid_b = new.to_pil().convert("RGB").resize(grid_a.size, Image.Resampling.BILINEAR)
    return _compare_action_scene(grid_a, grid_b, grid_a, grid_b, action)


class VisualSession(AdapterSession, Generic[Block]):
    # A cancelled Python thread cannot interrupt a CUDA forward. An HTTP
    # worker can disconnect a speculative request in favor of a pinned turn.
    interruptible_prefetch = False

    def __init__(self, cfg: SessionConfig):
        self.cfg = cfg
        self.frames: OrderedDict[bytes, Block] = OrderedDict()
        self._pending: tuple[bytes, FramePacket] | None = None
        self._latest: tuple[bytes, FramePacket] | None = None
        self._worker: asyncio.Task | None = None
        self._encoding: bytes | None = None
        self._turn: str | None = None
        self._closed = False
        self._corrections: tuple[str, ...] = ()
        self._previous = b""
        self._blocked: frozenset[str] = frozenset()
        self.stats = dict(encoded=0, hits=0, coalesced=0, turns=0)

    async def push_audio(self, pcm16: bytes) -> None:
        # No native audio capability is advertised. Speech is transcribed separately.
        return None

    async def push_frame(self, frame: FramePacket) -> None:
        if self._closed or self.cfg.mode != "realtime":
            return
        if frame.session_id != self.cfg.session_id or (self._latest and frame.frame_seq <= self._latest[1].frame_seq):
            return
        key = _key(frame)
        self._latest = (key, frame)
        if self._pending is not None and self._pending[0] != key:
            self.stats["coalesced"] += 1
        self._pending = None if key in self.frames or key == self._encoding else (key, frame)
        self._schedule()

    def _schedule(self) -> None:
        if not self._closed and self._pending and self._worker is None and self._turn is None:
            self._worker = asyncio.create_task(self._prepare(), name="visual-prefetch")

    @abstractmethod
    async def prepare(self, frame: FramePacket, *, speculative: bool) -> Block:
        """Prepare one observation. Speculative requests must never return actions."""

    @abstractmethod
    async def decide(self, block: Block, req: TurnRequest) -> Decision:
        """Propose one action for the exact requested observation."""

    async def report_vision(self, frame: FramePacket, **details: int) -> None:
        if not self._closed and self.cfg.media:
            await self.cfg.media.report({"stage": "vision", "frame_seq": frame.frame_seq, "samples": 0,
                                         "coalesced": self.stats["coalesced"], **details})

    async def _encode(self, key: bytes, frame: FramePacket, *, speculative: bool = False) -> Block:
        block = await self.prepare(frame, speculative=speculative)
        if not self._closed:
            self.stats["encoded"] += 1
            self.frames[key] = block
            while len(self.frames) > 2:
                self.frames.popitem(last=False)
        return block

    async def _prepare(self) -> None:
        try:
            if not self._closed and self._pending and self._turn is None:
                key, frame = self._pending
                self._pending = None
                self._encoding = key
                if key not in self.frames:
                    await self._encode(key, frame, speculative=True)
        except Exception as exc:  # The foreground request can retry a speculative failure.
            logger.debug("Vision prefetch unavailable (%s)", type(exc).__name__)
        finally:
            self._worker = None
            self._encoding = None
            self._schedule()

    async def _observation(self, frame: FramePacket) -> Block:
        key = _key(frame)
        if self._pending and self._pending[0] == key:
            self._pending = None
        if self._encoding == key and self._worker is not None:
            await asyncio.shield(self._worker)
        elif self.interruptible_prefetch and self._encoding is not None and self._worker is not None:
            worker = self._worker
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        if key in self.frames:
            self.stats["hits"] += 1
            self.frames.move_to_end(key)
            return self.frames[key]
        return await self._encode(key, frame)

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if self._closed or self._turn is not None:
            raise RuntimeError("The visual session is closed or already inferring")
        if req.session_id != self.cfg.session_id or req.frame.session_id != req.session_id or req.frame.frame_seq != req.obs_seq:
            raise ValueError("Requested observation does not match the session and frame")
        if self._latest and frame_identity_stale(req.frame, self._latest[1]):
            error = ProtocolError(STALE_OBSERVATION, "Observation changed before inference", retryable=False)
            yield AdapterEvent("error", error.to_error_dict())
            return
        self._turn = req.turn_id
        self._corrections = (self._corrections + tuple(req.user_messages))[-3:]
        start = time.perf_counter()
        try:
            block = await self._observation(req.frame)
            ready = time.perf_counter()
            if self._turn != req.turn_id or self._closed:
                return
            result = await self.decide(block, req)
            if self._turn != req.turn_id or self._closed:
                return
            action = validate_norm1000_action(result.action)
            if self._latest and self._latest[1].frame_seq > req.obs_seq:
                key, recent = self._latest
                stale = frame_identity_stale(req.frame, recent) or (
                    action["type"] in {
                        "click", "double_click", "right_click", "drag", "move", "scroll", "type", "annotate",
                    }
                    and key != _key(req.frame)
                    and await asyncio.to_thread(_scene_changed, block, recent, action, req.frame)
                )
                if self._turn != req.turn_id or self._closed:
                    return
                if stale:
                    error = ProtocolError(STALE_OBSERVATION, "Screen changed before dispatch", retryable=False)
                    yield AdapterEvent("error", error.to_error_dict())
                    return
            self._previous = block.thumbnail
            self._blocked = result.blocked
            self.stats["turns"] += 1
            logger.debug(
                "Visual turn encode_wait=%.1fms decision=%.1fms tokens=%d",
                (ready - start) * 1000, (time.perf_counter() - ready) * 1000, result.input_tokens,
            )
            yield AdapterEvent("action", {"action": action})
            yield AdapterEvent("usage", {
                "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                "total_tokens": result.input_tokens + result.output_tokens,
            })
            finish = action["type"] if action["type"] in {"done", "ask"} else "actions"
            yield AdapterEvent("turn_completed", {"finish_reason": finish, "action_count": 1})
        except ProtocolError as exc:
            if not self._closed and self._turn == req.turn_id:
                yield AdapterEvent("error", exc.to_error_dict())
        except Exception as exc:
            if self._closed or self._turn != req.turn_id:
                return
            logger.warning("Visual inference failed (%s)", type(exc).__name__)
            error = ProtocolError(
                MODEL_UNAVAILABLE,
                f"Local visual inference failed ({type(exc).__name__}). Check gateway model, dependencies and memory.",
                retryable=False,
            )
            yield AdapterEvent("error", error.to_error_dict())
        finally:
            if self._turn == req.turn_id:
                self._turn = None
            self._schedule()

    async def cancel(self, turn_id: str) -> None:
        if self._turn == turn_id:
            self._turn = None

    async def clear_goal(self) -> None:
        self._turn = None
        self._previous = b""
        self._corrections = ()
        self._blocked = frozenset()

    async def close(self) -> None:
        self._closed = True
        self._latest = None
        self._turn = None
        self._pending = None
        if self._worker and not self._worker.done():
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
        self.frames.clear()
        self._previous = b""
        self._corrections = ()
