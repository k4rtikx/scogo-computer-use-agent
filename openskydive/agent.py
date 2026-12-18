"""Agent engine: observe -> stream-plan -> safety-review -> act, continuously.

Design highlights
-----------------
* Token streaming with incremental JSON action parsing: complete action objects
  are executed while the model is still generating.
* Two-tier synchronous safety review (fast classifier -> optional reasoning
  monitor) with human confirmation for sensitive actions.
* Mid-task user corrections, ask/user-input pauses, stop + Esc×2, and
  mouse-takeover pause detection for real desktops.
* Everything is persisted as a structured event audit trail; frames/audio are
  never written to disk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, Callable

from .actions import Action, ActionError, ParsedPlan, model_screen_size, parse_plans, rescale_action_to_screen
from .backends.base import ActionResult, Runtime, encode_jpeg
from .client import GatewayClient, GatewayConnectionError, TrajectoryRecorder
from .client.directions import Directions
from .client.documents import capture_block_reason, client_settings_visible, extra_protected, untitled_document
from .client.continuous import ContinuousTurns
from .client.holo import HoloWorker
from .client.scope import TaskScope
from .client.turns import GatewayTurns, Turn, changed_tiles, wait_for_editor
from .config import Settings
from .control_hints import FEEDBACK, observation_metadata
from .grounding import GroundingRefiner, single_click_target
from .json_stream import JsonObjectStream
from .local_commands import LocalCommandRouter, new_document_entry
from .monitor import TwoTierSafety
from .protocol import (
    INVALID_ACTION,
    UNSUPPORTED_CAPABILITY,
    ProtocolError,
    action_norm1000_to_pixel,
    action_pixel_to_norm1000,
    now_ms,
)
from .providers.base import (
    USAGE_DRAIN_TIMEOUT_S, NormalizedEnvelopeError, PlanContext, Provider, ProviderError, Usage, open_provider_stream,
)
from .providers.codex_server import CodexAppServer
from .providers.factory import create_provider
from .providers.flash import FlashTurn, choose_view, elapsed
from .routing import resolve_connection
from .safety import GUIDE_BLOCKED_INPUTS, SafetyPolicy, Verdict
from .store import Store
from .streaming import ScreenDiffDetector
from .ui_elements import AmbiguousTarget, ControlSnapshot, TargetConflict, WindowId, taskbar_target

logger = logging.getLogger("openskydive.agent")

Broadcaster = Callable[[dict[str, Any]], Awaitable[None]]

ACTION_SPEED_PRESETS = {"deliberate": 600, "balanced": 1800, "fast": 5000}

_MEMORY_RE = re.compile(r"^(?:remember(?:\s+that)?|请?记住|记一下)\s*[:：,，]?\s*(.+)$", re.I)
# Legacy HUD command for a clip already sent on the same connection.
_LEGACY_AUDIO_TASK = "Listen to the spoken instruction in the audio clip and act on the screenshot."


@dataclass(frozen=True, repr=False)
class ControlRetry:
    """Only the reason goes into the next request. Identity stays local."""

    step: int
    revision: int
    window: WindowId
    title: str
    size: tuple[int, int]
    kind: str
    reason: str
    cause: str = ""
    expected: tuple[str, str] | None = None
    reconfirm: bool = False


@dataclass
class SessionInfo:
    id: str
    task: str
    started_at: float
    source: str = "text"
    spoken: bool = False
    status: str = "running"
    step: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    latest_guidance: str = field(default="", repr=False)
    correction_step: int | None = None
    revision: int = 0
    planner: str = ""
    first_proposal: str = ""
    scope: TaskScope = field(default_factory=TaskScope)
    directions: Directions = field(default_factory=Directions)
    editor_window: WindowId | None = None
    new_document_title: str = field(default="", repr=False)
    search_retry_window: WindowId | None = None
    search_query_sent: bool = False
    search_refresh_until: float = 0.0
    control_retry: ControlRetry | None = None
    clarifying_target: bool = False
    text_verification: str = "unknown"
    flash_turns: list[dict[str, Any]] = field(default_factory=list, repr=False)
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def pending_control_retry(self) -> ControlRetry | None:
        retry = self.control_retry
        if retry and (retry.step, retry.revision) == (self.step, self.revision):
            return retry
        return None


def scan_json_objects(buffer: str, start: int = 0) -> tuple[list[str], int]:
    """Incrementally extract complete balanced ``{...}`` objects from *buffer*.

    Returns (objects, next_scan_offset). If an object is still incomplete, scanning
    resumes from its opening brace on the next call.
    """
    scanner = JsonObjectStream()
    objects = scanner.feed(buffer[start:])
    return objects, len(buffer) - scanner.pending_length


def _compare_settled(
    pre_frame: Any,
    last_frame: Any,
    w: int,
    h: int,
    kind: str | None,
    last_action: dict[str, Any] | None,
    flash_turn: Turn | None,
) -> tuple[bool, int | None]:
    diff = ScreenDiffDetector(w, h)
    diff.analyze(pre_frame)
    changed_analysis = diff.analyze(last_frame)
    changed = bool(changed_analysis.changed)
    if (
        flash_turn
        and not changed
        and kind in {"click", "double_click", "right_click"}
        and last_frame.size == flash_turn.context.screen.size
        and isinstance(last_action, dict)
    ):
        # A small button may change without affecting enough of the full display.
        point = Action(type=kind, x=last_action.get("x"), y=last_action.get("y"))
        changed = not flash_turn.same_pointer_target(point, last_frame)
    tile_count = changed_tiles(pre_frame, last_frame) if kind == "type" else None
    return changed, tile_count


class BusyError(RuntimeError):
    pass


class AgentEngine:
    def __init__(
        self,
        settings: Settings,
        runtime: Runtime,
        store: Store,
        *,
        broadcaster: Broadcaster | None = None,
        provider: Provider | None = None,
        monitor_provider: Provider | None = None,
        gateway_client: GatewayClient | None = None,
        recordings_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.runtime = runtime
        self.store = store
        self.broadcaster = broadcaster
        self._provider_override = provider
        self._codex_server: CodexAppServer | None = None
        self._monitor_override = monitor_provider
        self._gateway_override = gateway_client
        self._recordings_dir = recordings_dir

        self.session: SessionInfo | None = None
        self.state: str = "idle"
        self.stop_reason: str | None = None
        self._runner: asyncio.Task | None = None
        self._cancel = asyncio.Event()
        self._confirm_future: asyncio.Future | None = None
        self._confirm_id: str | None = None
        self._confirmation_presses: int | None = None
        self._ask_event = asyncio.Event()
        self._stream_task: asyncio.Task | None = None
        self._provider: Provider | None = None
        self._gateway: GatewayClient | None = None
        self._turn: Turn | None = None
        self._gateway_turns: GatewayTurns | None = None
        self._continuous: ContinuousTurns | None = None
        self._opening_media = asyncio.Lock()
        self._media_closures: set[asyncio.Task[None]] = set()
        self._active_turn_id: str | None = None
        self._recorder: TrajectoryRecorder | None = None
        self._last_frame_seq: int | None = None
        self._obs_revision: int = 0
        self._last_recorded_frame_seq: int | None = None
        self._last_frame_rel: str | None = None
        self._prev_frame_rel: str | None = None
        self._safety: TwoTierSafety | None = None
        self._current_source = "text"
        self._prev_frame: Any = None
        self._pending_confirm_payload: dict[str, Any] | None = None
        self._last_confirm_id: str | None = None
        self._cursor_baseline: tuple[int, int] | None = None
        self._phys_mouse_seq: int = 0
        self._ownership: str = "agent"
        self._resume_event = asyncio.Event()
        # Optional duplex realtime session (see providers/realtime.py); when set,
        # binary microphone frames from the console are forwarded via send_audio().
        self.realtime: Any = None
        # Optional callable returning the latest L1 FrameAnalysis (set by server.py).
        self.stream_provider: Any = None
        self.last_tier: dict[str, Any] | None = None
        self._local_router = LocalCommandRouter()
        self._grounder: GroundingRefiner | None = None
        self.holo_worker: HoloWorker | None = None
        self._flash_serial = 0
        # Pre-session PCM16 16kHz mono ring (max 6s, memory only) so users can speak
        # before a gateway session opens and have the full clip flushed to native-audio models.
        self._pending_audio = bytearray()
        self._unexpected_pcm = False
        self._max_pending_audio_bytes = 16000 * 2 * 6
        # L1 post-action settle cache & loop-guard state (real desktop).
        self._pending_frame: Any = None
        self._pre_action_frame: Any = None
        self._last_screen_changed: bool | None = None
        self._last_live_click: tuple[Turn, Action] | None = None
        self._last_settle_analysis: Any = None
        # Reuse one GatewayClient/WebSocket across tasks on this engine.
        self._gateway_client: GatewayClient | None = None
        self._gateway_client_key: tuple[str, str, str] | None = None
        self._monitor_provider: Provider | None = None

    # ------------------------------------------------------------------ status
    @property
    def active(self) -> bool:
        return bool(self._runner and not self._runner.done())

    @property
    def using_gateway(self) -> bool:
        if self._provider_override is not None:
            return False
        return bool(self._gateway_override is not None or self.settings.gateway_url.strip())

    def status(self) -> dict[str, Any]:
        s = self.session
        gateway_mode = self.using_gateway
        return {
            "state": self.state,
            "active": self.active,
            "session_id": s.id if s else None,
            "task": s.task if s else None,
            "step": s.step if s else 0,
            "stop_reason": self.stop_reason,
            "runtime": self.runtime.mode,
            "vision_only": self.settings.vision_only,
            "screen": list(self.runtime.size),
            "provider": "gateway" if gateway_mode else (self._provider.name if self.active and self._provider else self.settings.provider),
            "model": (self._gateway.route if self._gateway else self.settings.gateway_profile) if gateway_mode else self.settings.effective_model,
            "gateway_mode": gateway_mode,
            **({"flash_turns": s.flash_turns} if s and not gateway_mode and self.settings.flash_desktop else {}),
            "connection": resolve_connection(self.settings, gateway=gateway_mode).public(),
            "continuous": bool(self._continuous and not self._continuous.closing),
            "revision": s.revision if s else 0,
            "read_only": (s.scope.read_only or s.scope.review_only) if s and self.active else self.settings.policy == "guide",
            "gateway_url": self.settings.gateway_url if gateway_mode else "",
            "route": self._gateway.route if self._gateway else None,
            "recording": bool(self.settings.record_trajectory),
            "auto_overlay": bool(self.settings.auto_overlay),
            "input_tokens": s.input_tokens if s else 0,
            "output_tokens": s.output_tokens if s else 0,
            "budget_tokens": self.settings.budget_tokens,
            "confirmation": self._pending_confirm_payload,
            "tier": self.last_tier,
            "planner": s.planner if s else "",
            "first_proposal": s.first_proposal if s else "",
            "ownership": self._ownership,
        }

    # ---------------------------------------------------------------- emitting
    async def resume(self) -> bool:
        """Hand control back from USER_OWNED pause to AGENT_OWNED execution."""
        if not self.active or self.state != "paused" or self._ownership != "user":
            return False
        self._phys_mouse_seq = self._safe_physical_mouse_seq()
        self._cursor_baseline = self._safe_cursor_pos()
        self._resume_event.set()
        return True

    async def _emit(self, type_: str, data: dict[str, Any]) -> dict[str, Any]:
        session = self.session
        if session is not None and type_ in {"observation", "model_proposal", "safety", "action", "confirm_request", "done"}:
            turn = self._turn
            data = {
                **data,
                "revision": turn.revision if turn else session.revision,
                "obs_seq": turn.obs_seq if turn else None,
            }
            if type_ == "done":
                data["verification"] = "unknown"
                if session.scope.editor and session.scope.review_only:
                    data["text_verification"] = session.text_verification
        sid = session.id if session else ""
        ts = time.time()
        event: dict[str, Any] = {"session_id": sid, "ts": ts, "type": type_, "data": data}
        if session is not None:
            progress = None
            if type_ in {"action", "usage"}:
                progress = (session.step, session.input_tokens, session.output_tokens)
            stored = self.store.add_event(sid, type_, data, ts, progress=progress)
            event["id"] = stored["id"]
        if self.broadcaster is not None:
            try:
                await self.broadcaster(event)
            except Exception:  # noqa: BLE001
                logger.exception("broadcaster failed")
        return event

    # ------------------------------------------------------------------ control
    def start_voice_clip(self, pcm: bytes) -> str:
        """Start one A task with a complete recording, never a live stream."""
        return self.start_task(_LEGACY_AUDIO_TASK, source="voice", clip=pcm)

    def start_task(self, task: str, *, source: str = "text", clip: bytes | None = None,
                   spoken: bool = False) -> str:
        if self.active:
            raise BusyError("A task is already running. Send guidance or stop it first.")
        task = (task or "").strip()
        route = resolve_connection(self.settings, gateway=self.using_gateway)
        if route.continuous and route.problem:
            raise ValueError(route.problem)
        if self._continuous and self._continuous.speaking:
            raise BusyError("Finish the current utterance before starting a task.")
        if spoken:
            if (not route.continuous or not self._continuous or route.voice != "native"
                    or source != "voice" or task or clip):
                raise ValueError("Expected a complete native spoken goal.")
        elif not task:
            raise ValueError("Task text is empty.")
        if clip is not None:
            if route.voice != "clip" or source != "voice":
                raise ValueError("Recorded audio is not enabled for this connection.")
            if not clip or len(clip) % 2 or len(clip) > self._max_pending_audio_bytes:
                raise ValueError("Expected up to six seconds of PCM16 voice input.")
            self._pending_audio[:] = clip
        elif source != "voice":
            # A keyboard task must never consume a clip from a previous recording.
            self.discard_pending_audio()
        if source == "voice" and task == _LEGACY_AUDIO_TASK and not self._pending_audio:
            raise ValueError("No microphone audio received. Repeat the command or type it.")
        session = SessionInfo(id=uuid.uuid4().hex[:12], task=task, started_at=time.time(),
                              source=source, spoken=spoken)
        session.scope = TaskScope(read_only=self.settings.policy == "guide").restrict(task)
        if route.mode == "step" and not session.scope.read_only:
            session.directions = Directions.from_text(task)
        self.session = session
        self.last_tier = None
        self._current_source = source
        self.state = "running"
        self.stop_reason = None
        self._cancel = asyncio.Event()
        self._confirm_future = None
        self._confirm_id = None
        self._pending_confirm_payload = None
        self._last_confirm_id = None
        self._cursor_baseline = None
        self._phys_mouse_seq = self._safe_physical_mouse_seq()
        self._ownership = "agent"
        self._resume_event = asyncio.Event()
        self._ask_event = asyncio.Event()
        self._stream_task = None
        self._turn = None
        self._gateway_turns = None
        self._prev_frame = None
        self._active_turn_id = None
        self._last_frame_seq = None
        self._last_recorded_frame_seq = None
        self._last_frame_rel = None
        self._prev_frame_rel = None
        self._pending_frame = None
        self._pre_action_frame = None
        self._last_screen_changed = None
        self._last_settle_analysis = None
        self._recorder = None
        if self.settings.record_trajectory:
            self._recorder = TrajectoryRecorder(
                session.id,
                task=task,
                mode=self.runtime.mode,
                screen_size=self.runtime.size,
                root=self._recordings_dir,
            )
        if self.using_gateway:
            self._provider = None
            if route.continuous:
                self._gateway = self._continuous.client if self._continuous else self._new_live_client()
            elif self._gateway_override is not None:
                self._gateway = self._gateway_override
            else:
                key = (self.settings.gateway_url, self.settings.gateway_token, route.profile)
                if self._gateway_client is None or self._gateway_client_key != key:
                    old = self._gateway_client
                    if old is not None:
                        try:
                            asyncio.get_running_loop().create_task(old.close())
                        except RuntimeError:
                            pass
                    self._gateway_client = GatewayClient.desktop(
                        self.settings.gateway_url,
                        profile=route.profile,
                        token=self.settings.gateway_token,
                    )
                    self._gateway_client_key = key
                self._gateway = self._gateway_client
            store_provider = "gateway"
            store_model = self.settings.gateway_profile
        else:
            self._gateway = None
            self._provider = self._make_provider()
            store_provider = self._provider.name
            store_model = self.settings.effective_model
        self._monitor_provider = self._make_monitor_provider()
        self._safety = TwoTierSafety(
            SafetyPolicy(self.settings.policy, vision_only=self.settings.vision_only),
            monitor_provider=self._monitor_provider,
            mode=self.settings.monitor if self._monitor_provider is not None and store_provider != "mock" else "off",
        )
        self.store.create_session(
            session.id,
            task,
            mode=self.runtime.mode,
            provider=store_provider,
            model=store_model,
            started_at=session.started_at,
        )
        self._runner = asyncio.create_task(self._run_session(session), name=f"openskydive-{session.id}")
        return session.id

    async def run_task(self, task: str, *, source: str = "text") -> dict[str, Any]:
        """Start a task and wait for it to finish (used by the CLI/test-suite)."""
        self.start_task(task, source=source)
        assert self._runner is not None
        await self._runner
        assert self.session is not None
        return {
            "session_id": self.session.id,
            "status": self.session.status,
            "verification": "unknown",
            "text_verification": self.session.text_verification,
            "stop_reason": self.stop_reason,
            "steps": self.session.step,
            "input_tokens": self.session.input_tokens,
            "output_tokens": self.session.output_tokens,
            "events": self.store.get_events(self.session.id),
        }

    def _codex_process(self) -> CodexAppServer:
        if self._codex_server is None:
            self._codex_server = CodexAppServer()
        return self._codex_server

    async def _close_codex(self) -> None:
        if self._codex_server is not None:
            server, self._codex_server = self._codex_server, None
            await server.aclose()

    async def prepare_codex(self) -> None:
        """Warm only a committed direct connection. A missing CLI must not lock the settings page."""
        if not self.settings.direct_codex or self._provider_override is not None:
            await self._close_codex()
            return
        try:
            await self._codex_process().start()
        except ProviderError as exc:
            logger.warning("Codex CLI unavailable: %s", exc)

    def _make_provider(self) -> Provider:
        if self._provider_override is not None:
            return self._provider_override
        if self.settings.direct_codex:
            return create_provider(self.settings, codex_server=self._codex_process())
        return create_provider(self.settings)

    def _make_monitor_provider(self) -> Provider | None:
        if self.settings.direct_codex or self.settings.monitor != "auto":
            return None
        if self._monitor_override is not None:
            return self._monitor_override
        if self.using_gateway:
            # Optional local safety-monitor model (OpenAI-compatible endpoint) so
            # gateway mode can still run tier-2 review without sending data to the cloud.
            base_url = (os.environ.get("OPENSKYDIVE_MONITOR_BASE_URL") or "").strip()
            model = (os.environ.get("OPENSKYDIVE_MONITOR_MODEL") or "").strip()
            if not base_url or not model:
                return None
            from .providers.openai_compat import OpenAICompatProvider

            return OpenAICompatProvider(
                model=model,
                base_url=base_url,
                api_key=(os.environ.get("OPENSKYDIVE_MONITOR_API_KEY") or "local").strip(),
                timeout=8.0,
                reuse_connections=True,
            )
        if self._provider_override is not None:
            return None
        try:
            provider = create_provider(self.settings)
        except Exception:  # noqa: BLE001
            return None
        return provider

    def _interrupt_turn(self) -> None:
        """Wake a blocked turn without cancelling an input already sent to the OS."""
        self._pending_frame = self._prev_frame = None
        if self._gateway_turns:
            self._gateway_turns.stream_enabled.clear()
        if self._confirm_future is not None and not self._confirm_future.done():
            self._confirm_future.set_result(False)
        self._ask_event.set()
        self._cancel_stream()

    def _cancel_stream(self) -> None:
        # Claim cancellation before yielding. A second cancel can interrupt
        # turn/interrupt, thread release or the provider's response cleanup.
        stream, self._stream_task = self._stream_task, None
        if stream is not None and not stream.done():
            stream.cancel()

    def _advance_revision(self, session: SessionInfo) -> None:
        session.revision += 1
        session.planner = session.first_proposal = ""
        self.last_tier = None

    def _interrupted(self, session: SessionInfo) -> bool:
        if self._turn is not None:
            return self._cancel.is_set() or self._turn.revision != session.revision
        # L0 can be interrupted before there is a model observation.
        return self._cancel.is_set() or bool(session.corrections)

    async def _stop_gateway_turn(self) -> None:
        # The stop callback and the event consumer can wake concurrently.
        # Claim the turn before yielding so only one cancellation goes out.
        turn_id, self._active_turn_id = self._active_turn_id, None
        if self._gateway is not None and turn_id:
            try:
                await self._gateway.cancel_turn(turn_id, reason=self.stop_reason or "user")
            except Exception:  # noqa: BLE001
                pass

    async def stop(self, reason: str = "user", *, keep_listening: bool = False) -> bool:
        self.discard_pending_audio()
        link = self._continuous
        if link and not keep_listening:
            link.listening = False
        if not self.active:
            if link and not keep_listening:
                await self.close_media()
            return False
        self.stop_reason = reason
        self._cancel.set()
        self._interrupt_turn()
        await self._stop_gateway_turn()
        await self._emit("stop_requested", {"reason": reason})
        assert self._runner is not None
        if asyncio.current_task() is self._runner:
            # stop() called from inside an engine event listener: the runner will
            # notice the cancel flag at its next check; awaiting itself would deadlock.
            return True
        try:
            await self._runner
        except Exception:  # noqa: BLE001
            logger.exception("runner crashed while stopping")
        if not keep_listening:
            await self.close_media()
        return True

    async def send_message(self, text: str) -> bool:
        """Mid-task guidance / reply to an ``ask`` action, or voice confirmation approval/denial."""
        text = (text or "").strip()
        if not text or not self.active or self.session is None or self._cancel.is_set():
            return False
        # Short spoken or typed replies resolve the pending safety confirmation
        # without canceling the current turn or requesting another plan.
        if (
            self.state == "waiting_confirmation"
            and self._confirm_future is not None
            and not self._confirm_future.done()
        ):
            cleaned_confirm = text.lower().strip("，,。.！!？?、~… \t\n")
            approve_set = {
                "确认", "确定", "好的", "好", "可以", "行", "是", "是的", "对",
                "发送", "发", "继续", "允许", "同意", "点吧", "执行",
                "ok", "okay", "yes", "yeah", "yep", "confirm", "approve", "send", "continue", "go", "go ahead",
            }
            deny_set = {
                "取消", "不要", "别发", "别点", "拒绝", "算了", "不", "不行", "不是", "不同意",
                "no", "nope", "cancel", "deny", "reject", "abort", "dont", "don't",
            }
            if cleaned_confirm in approve_set:
                await self._emit("user_message", {"text": text, "source": "text", "confirm": "approve"})
                return self.resolve_confirmation(True)
            if cleaned_confirm in deny_set:
                await self._emit("user_message", {"text": text, "source": "text", "confirm": "deny"})
                return self.resolve_confirmation(False)
        # The pointer used to submit an answer belongs to the question. Take
        # this sample before waking the runner so later movement still pauses.
        if (self.state == "waiting_user" and self._ownership == "agent"
                and self.settings.takeover_guard and self.runtime.mode == "real"
                and not self._safe_mouse_button_down()):
            self._phys_mouse_seq = self._safe_physical_mouse_seq()
            self._cursor_baseline = self._safe_cursor_pos() or self._cursor_baseline
        # Preserve the user's actual reply in the transcript. A name narrows
        # the single click, while a withdrawal keeps its read-only meaning.
        naming = self.state == "waiting_user" and self.session.clarifying_target
        guidance = text
        scope = self.session.scope.restrict(text)
        if naming:
            if text.casefold().strip("，,。.！!？?、~… ") in {
                "取消", "不点了", "别点", "不要", "拒绝", "算了", "停止", "stop", "cancel", "abort", "no",
            }:
                return await self.stop()
            if not text.isprintable() or len(text) > 120:
                return False
            if not scope.read_only:
                name = single_click_target(text) or text
                if self.session.scope.taskbar_click and not taskbar_target(name):
                    name = "taskbar " + name
                scope = replace(self.session.scope, click_target=name, exact_click=True)
                guidance = f"Click the single control named {json.dumps(name, ensure_ascii=False)} once. Ask if unclear."
            self.session.clarifying_target = False
        # Invalidate the old plan before yielding to any event listener.
        self._advance_revision(self.session)
        self.session.control_retry = None
        if scope.editor != self.session.scope.editor:
            self.session.editor_window = None
            self.session.search_query_sent = False
        self.session.search_retry_window = None
        self.session.search_refresh_until = 0.0
        self.session.scope = scope
        self.session.directions = (
            Directions.from_text(text)
            if not naming and not scope.read_only and not scope.review_only
            and resolve_connection(self.settings, gateway=self.using_gateway).mode == "step"
            else Directions()
        )
        self.session.latest_guidance = scope.planning_text(guidance)
        self.session.corrections.append(self.session.latest_guidance)
        self.session.correction_step = self.session.step
        self._interrupt_turn()
        await self._emit("user_message", {"text": text, "source": "text"})
        if self.settings.memory_enabled and not naming:
            m = _MEMORY_RE.match(text)
            if m:
                content = m.group(1).strip()
                if content:
                    self.store.add_memory(content)
                    await self._emit("memory", {"text": content, "action": "added"})
        return True

    def _new_live_client(self) -> GatewayClient:
        return self._gateway_override or GatewayClient.continuous(
            self.settings.gateway_url, token=self.settings.gateway_token,
        )

    def _capture_block(self, *, preview: bool = False) -> str:
        if self.state in {"paused", "waiting_confirmation", "waiting_user"}:
            return "paused"
        if self.runtime.mode != "real":
            return ""
        title, owned = self.runtime.capture_foreground()
        task = self.session
        local_read_only = (
            not preview and self.active and task is not None and task.source == "text" and task.scope.read_only
            and self._gateway is not None and self._gateway.loopback
            and not (self._continuous and self._continuous.listening)
            and self._recorder is None and not self.settings.record_trajectory
        )
        return capture_block_reason(title, owned, self.settings.focus_guard_windows, local_read_only=local_read_only)

    def _suspend_capture(self) -> bool:
        return bool(self._capture_block())

    def _can_share_controls(self) -> bool:
        """An injected gateway client must also match the saved destination."""
        if self.runtime.mode != "real" or not self.settings.controls_shared:
            return False
        if self.using_gateway:
            return bool(self.settings.gateway_url
                        and getattr(self._gateway, "gateway_url", "") == self.settings.gateway_url)
        return not self.settings.gateway_url

    async def open_media(self, *, listening: bool = True) -> ContinuousTurns:
        """Called on explicit microphone activation or when starting a keyboard task."""
        async with self._opening_media:
            route = resolve_connection(self.settings, gateway=self.using_gateway)
            if (not route.continuous or route.problem or (listening and route.voice == "off")):
                raise ValueError(route.problem or "Continuous input is disabled")
            if self._continuous:
                self._continuous.check()
                if listening:
                    self._continuous.listening = True
                return self._continuous
            client = self._gateway or self._new_live_client()
            live = ContinuousTurns(client, self.settings, route)
            self._continuous = live

            def failed(reason: str) -> None:
                if self._continuous is live:
                    self._cancel.set()
                    self._interrupt_turn()
                    asyncio.create_task(self._failed_media(live, reason))

            try:
                await live.start(self.runtime, self._suspend_capture, failed, listening=listening)
                if self._continuous is not live:
                    raise GatewayConnectionError("Media activation was cancelled")
                return live
            except BaseException:
                if self._continuous is live:
                    await self.close_media()
                else:
                    await live.close()
                raise

    async def _failed_media(self, link: ContinuousTurns, reason: str) -> None:
        if self._continuous is not link:
            return
        await self.stop("media_failed")
        if self._continuous is None and self.broadcaster:
            await self.broadcaster({"type": "media_failed", "data": {"message": reason}, "ts": time.time()})

    async def close_media(self) -> None:
        live, self._continuous = self._continuous, None
        if live:
            # Revoke capture synchronously. A closing HUD may cancel its request
            # while the gateway is still acknowledging media eviction.
            live.revoke()
            cleanup = asyncio.create_task(live.close(), name="continuous-close")
            self._media_closures.add(cleanup)
            cleanup.add_done_callback(self._media_closures.discard)
        # Engine shutdown also drains transports detached by an earlier stop.
        for pending in tuple(self._media_closures):
            await asyncio.shield(pending)

    async def speech_started(self, *, pcm: bool) -> None:
        """Invalidate every pre-speech proposal before waiting for a transcript or network."""
        live = self._continuous
        if live is None or not live.listening or (pcm and live.plan.voice != "native"):
            raise GatewayConnectionError("No authorized microphone session")
        live.check()
        if live.speaking:
            return
        live.speaking = True
        capture_ms = int(time.monotonic() * 1000)
        if self.active:
            await self.stop("speech_onset", keep_listening=True)
        if pcm:
            await live.client.begin_speech(capture_ms)

    async def speech_ended(self, *, pcm: bool) -> None:
        live = self._continuous
        if live is None or not live.speaking or pcm != (live.plan.voice == "native"):
            raise GatewayConnectionError("Speech endpoint does not match an active utterance")
        live.check()
        if pcm:
            await live.client.end_audio()
        if live is not self._continuous or not live.listening:
            raise GatewayConnectionError("Microphone was closed")
        live.speaking = False
        if pcm:
            self.start_task("", source="voice", spoken=True)

    def discard_pending_audio(self) -> None:
        """Drop unbound microphone input on stop or a destination change."""
        self._pending_audio.clear()
        self._unexpected_pcm = False

    async def send_audio(self, pcm16: bytes) -> None:
        """Forward raw PCM16 16kHz mono microphone audio to gateway or realtime hook."""
        if not pcm16:
            return
        route = resolve_connection(self.settings, gateway=self.using_gateway)
        if route.continuous:
            live = self._continuous
            if live is None or not live.speaking or route.voice != "native":
                raise GatewayConnectionError("Start native speech before sending audio")
            live.check()
            await live.client.send_audio(pcm16)
            return
        if not route.accepts_live_pcm:
            # Ignore stray microphone packets on A. The legacy auto client
            # still needs an explicit rejection instead of a transcript retry.
            if self.using_gateway and route.profile == "auto" and self.settings.voice_input == "auto" and not self.active:
                self._unexpected_pcm = True
            return
        if self._gateway is not None and self._gateway.connected and self._gateway.session_id:
            try:
                await self._gateway.send_audio(pcm16)
            except Exception:  # noqa: BLE001
                logger.debug("gateway audio forwarding failed", exc_info=True)
            return
        if self.using_gateway and route.accepts_live_pcm:
            self._pending_audio.extend(pcm16)
            if len(self._pending_audio) > self._max_pending_audio_bytes:
                overflow = len(self._pending_audio) - self._max_pending_audio_bytes
                overflow += overflow % 2
                del self._pending_audio[:overflow]
            return
        if self.realtime is not None:
            try:
                await self.realtime.send_audio(pcm16)
            except Exception:  # noqa: BLE001
                logger.debug("realtime audio forwarding failed", exc_info=True)

    async def end_audio(self) -> None:
        if self._gateway is not None and self._gateway.connected and self._gateway.session_id:
            try:
                await self._gateway.end_audio()
            except Exception:  # noqa: BLE001
                pass

    def resolve_confirmation(self, approved: bool, request_id: str | None = None, *, hud_click: bool = False,
                             alternative: str = "") -> bool:
        if self._confirm_future is None or self._confirm_future.done():
            return False
        if request_id and self._confirm_id and request_id != self._confirm_id:
            return False
        if alternative != "" and (approved or not request_id or not isinstance(alternative, str)
                                  or alternative not in (self._pending_confirm_payload or {}).get("alternatives", ())):
            return False
        if (approved or alternative) and hud_click and request_id and self._confirmation_presses is not None:
            # Consume just the verified press. Never sample a newer motion as part of approval.
            seq = self.runtime.approval_click_seq(self._confirmation_presses)
            if seq is not None and seq > self._phys_mouse_seq:
                self._phys_mouse_seq = seq
                self._cursor_baseline = self._safe_cursor_pos() or self._cursor_baseline
        self._confirm_future.set_result(alternative or bool(approved))
        return True

    async def close(self) -> None:
        self._pending_audio.clear()
        if self.active:
            await self.stop("shutdown")
        await self.close_media()
        if self._provider is not None:
            try:
                await self._provider.aclose()
            except Exception:  # noqa: BLE001
                pass
        await self._close_codex()
        if self.holo_worker is not None:
            await self.holo_worker.close()
        if self._grounder is not None:
            try:
                await self._grounder.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._grounder = None
        if self._gateway_client is not None:
            try:
                await self._gateway_client.close()
            except Exception:  # noqa: BLE001
                pass
            self._gateway_client = None
            self._gateway_client_key = None

    def _planner_metadata(self, *, initial: bool = False) -> dict[str, Any]:
        """Use one observation boundary for both direct and gateway planners."""
        restrictions = self.session.scope.metadata() if self.session else {}
        if self.settings.vision_only:
            return {"mode": self.runtime.mode, "vision_only": True, **restrictions}
        # Only a pinned observation may supply verified control hints. Do not
        # inherit a backend's raw element lists or its own retry directions.
        meta = observation_metadata(self.runtime.metadata())
        if client_settings_visible(str(meta.get("active_window") or "")):
            meta.pop("active_window")
        meta.update(restrictions)
        meta.setdefault("mode", self.runtime.mode)
        if "targets" in meta:
            meta["virtual_state"] = {k: v for k, v in meta.items() if k not in {"targets", "mode"}}
        return meta

    def _planner_history(self, events: list[dict[str, Any]], *, flash_pixels: bool = False) -> list[dict[str, Any]]:
        if not self.settings.vision_only:
            return list(events)
        # Receipts can reveal file names, window titles or even a simulator's
        # exact state. A delivered input is not proof of completing the task.
        history = []
        for item in events:
            row = {k: item[k] for k in ("step", "action", "describe", "ok", "kind") if k in item}
            # Only the local comparison of real frames can supply this bit.
            # The separate effect field can also come from the control tree.
            if flash_pixels and type(item.get("screen_changed")) is bool:
                row["effect"] = "changed" if item["screen_changed"] else "unchanged"
            history.append(row)
        return history

    @property
    def _use_shortcuts(self) -> bool:
        scope = self.session.scope if self.session else TaskScope()
        return (self.settings.local_fast_commands and not self.settings.vision_only
                and not (self.session and self.session.directions.setup)
                and not (scope.read_only or scope.review_only))

    async def prepare_local_grounder(self) -> None:
        """Apply the saved real daemon configuration without waiting for a cold GPU load."""
        if self.holo_worker is None:
            self.holo_worker = HoloWorker()
        await self.holo_worker.configure(self.settings)
        if self._grounder:
            await self._grounder.aclose()
            self._grounder = None

    def _get_grounder(self) -> GroundingRefiner:
        if self.settings.direct_codex:
            # A previously configured visual refiner is a separate screenshot destination.
            return GroundingRefiner(anchor_enabled=self.settings.grounding_anchor and not self.settings.vision_only)
        if (
            self._grounder is None
            or self._grounder.anchor_enabled != (self.settings.grounding_anchor and not self.settings.vision_only)
            or self._grounder.base_url != self.settings.grounder_base_url.rstrip("/")
            or self._grounder.model != self.settings.grounder_model
            or (self._grounder.base_url == "local://holo" and self._grounder.holo_4bit != self.settings.holo_nf4)
            or self._grounder.zoom_crop != bool(self.settings.grounder_zoom_crop)
            or self._grounder.offload_embeddings != bool(self.settings.grounder_offload_embeddings)
            or self._grounder.prefill_graph != bool(self.settings.grounder_prefill_graph)
        ):
            self._grounder = GroundingRefiner(
                anchor_enabled=(self.settings.grounding_anchor and not self.settings.vision_only),
                base_url=self.settings.grounder_base_url,
                model=self.settings.grounder_model,
                api_key=self.settings.effective_grounder_api_key,
                zoom_crop=bool(self.settings.grounder_zoom_crop),
                offload_embeddings=bool(self.settings.grounder_offload_embeddings),
                prefill_graph=bool(self.settings.grounder_prefill_graph),
                holo_worker=getattr(self, "holo_worker", None),
                holo_nf4=self.settings.holo_nf4,
            )
        return self._grounder

    async def _try_l0_local_commands(
        self,
        session: SessionInfo,
        *,
        override_text: str | None = None,
    ) -> str | None:
        """L0 zero-screenshot deterministic fast path (still runs full safety & audit)."""
        if not self._use_shortcuts:
            return None
        target_text = override_text if override_text is not None else session.task
        plans = self._local_router.match(
            target_text,
            screen_size=self.runtime.size,
            runtime_mode=self.runtime.mode,
            allow_macros=bool(getattr(self.settings, "local_macros", False)),
            spoken=session.source == "voice" and override_text is None,
        )
        if not plans:
            return None
        if self.settings.takeover_guard and self.runtime.mode == "real" and self._cursor_baseline is None:
            self._cursor_baseline = self._safe_cursor_pos()
        is_mid_session = override_text is not None
        tier_info = {
            "tier": "L0",
            "action_tier": "L0",
            "reason": (
                "L0 mid-session local command bypass"
                if is_mid_session
                else "L0 zero-screenshot local command bypass"
            ),
            "complexity": 0,
            "budget_ms": 0,
            "mode": self.settings.tier_mode,
        }
        session.planner = "l0"
        self.last_tier = tier_info
        await self._emit("tier", tier_info)
        wrote_input = False
        for plan in plans:
            if self._cancel.is_set():
                return "stopped"
            outcome = await self._handle_plan(session, None, plan)
            if outcome == "continue":
                if session.history and not session.history[-1].get("ok", True):
                    if not wrote_input and plan.action.type == "open_app":
                        return None  # No matching launcher. Try the selected visual path once.
                    await self._emit("error", {
                        "message": "Local command failed after possible input. Check the desktop before retrying.",
                        "code": "local_command_incomplete",
                    })
                    return "error"
                wrote_input |= plan.action.type in GUIDE_BLOCKED_INPUTS and self.settings.policy != "guide"
                self._local_router.record_completed(plan.action)
                continue
            if outcome == "takeover":
                await self._wait_for_mouse_idle(session, self._safe_cursor_pos() or (0, 0))
                # The local batch may already have typed or clicked. Never replay it.
                if not session.corrections:
                    return "stopped"
                return None
            if outcome == "safety_denied":
                await self._emit("done", {"step": session.step, "session_id": session.id, "text": "Action was blocked or denied."})
                return "done"
            if outcome in {"done", "stopped", "error"}:
                return outcome
            # User sent mid-task guidance -> hand over to full model loop.
            return None
        return "done"

    def _local_guidance(self, session: SessionInfo) -> str | None:
        """Only explicit direction guidance may replace the current task locally."""
        if not session.corrections or not self._use_shortcuts or session.scope.click_target or session.scope.single_location:
            return None
        latest = session.corrections[-1]
        plans = self._local_router.match(
            latest,
            screen_size=self.runtime.size,
            runtime_mode=self.runtime.mode,
            allow_macros=False,
        )
        if not plans or len(plans) < 2 or plans[-1].action.type != "done":
            return None
        if any(p.action.type != "key" or p.action.keys not in {"up", "down", "left", "right"} for p in plans[:-1]):
            return None
        return latest

    async def _try_l0_corrections(self, session: SessionInfo) -> str | None:
        latest = self._local_guidance(session)
        if latest is None:
            return None
        saved = list(session.corrections)
        session.corrections.clear()
        outcome = await self._try_l0_local_commands(session, override_text=latest)
        if outcome is None and not session.corrections:
            # L0 failed (e.g., open_app shortcut missing) -> restore corrections for VLM fallback.
            session.corrections.extend(saved)
        return outcome

    # ------------------------------------------------------------- session loop
    async def _run_session(self, session: SessionInfo) -> None:
        try:
            await self._emit(
                "state",
                {
                    "state": "running",
                    "session_id": session.id,
                    "task": session.task,
                    "runtime": self.runtime.mode,
                    "provider": "gateway" if self._gateway is not None else (self._provider.name if self._provider else self.settings.provider),
                    "model": self.settings.gateway_profile if self._gateway is not None else self.settings.effective_model,
                    "gateway_mode": self._gateway is not None,
                    "policy": self.settings.policy,
                    "recording": self._recorder is not None,
                },
            )
            await self._emit("task", {
                "text": session.task, "source": session.source, "read_only": session.scope.read_only,
            })
            if self._cancel.is_set():
                session.status = "stopped"
                return
            if (resolve_connection(self.settings, gateway=self.using_gateway).continuous
                    and (reason := self._capture_block())):
                session.status = await self._protected_stop(reason)
                return
            if self.settings_in_front():
                session.status = await self._start_on_settings(session)
                if session.status == "replan":
                    session.status = "running"
                    session.status = await self._run_turns(session)
                return
            if self._unexpected_pcm and session.source == "voice":
                raise ProtocolError(UNSUPPORTED_CAPABILITY, "Choose an explicit audio input before sending PCM.")
            l0_status = None
            if not self._pending_audio and not session.revision and not session.spoken:
                l0_status = await self._try_l0_local_commands(session)
            session.status = l0_status or await self._run_turns(session)
        except asyncio.CancelledError:
            session.status = "stopped"
            self.stop_reason = self.stop_reason or "cancelled"
        except (ProviderError, GatewayConnectionError, ProtocolError) as exc:
            session.status = "error"
            hint = getattr(exc, "hint", "")
            await self._emit("error", {"message": str(exc), "hint": hint})
        except Exception as exc:  # noqa: BLE001
            session.status = "error"
            logger.exception("agent session crashed")
            await self._emit("error", {"message": f"Internal error: {type(exc).__name__}: {exc}"})
        finally:
            # Pre-session PCM belongs to this attempt, including rejected sessions
            # and local commands that never entered the gateway loop.
            self.discard_pending_audio()
            self._turn = None
            self._last_live_click = None
            if isinstance(self._gateway_turns, ContinuousTurns):
                link = self._gateway_turns
                try:
                    await link.finish_goal()
                except Exception:
                    link.listening = False
                    logger.warning("Discarding continuous session after a failed goal reset")
                if not link.listening and self._continuous is link:
                    await self.close_media()
                self._gateway_turns = None
            elif self._gateway_turns is not None:
                await self._gateway_turns.close()
                self._gateway_turns = None
            ended = time.time()
            self.store.update_session(
                session.id,
                status=session.status,
                ended_at=ended,
                step_count=session.step,
                input_tokens=session.input_tokens,
                output_tokens=session.output_tokens,
            )
            if session.status == "stopped":
                await self._emit("stopped", {"reason": self.stop_reason or "user", "session_id": session.id})
            self.state = "idle"
            await self._emit(
                "state",
                {"state": "idle", "session_id": session.id, "status": session.status},
            )
            await self._emit(
                "session_end",
                {
                    "session_id": session.id,
                    "status": session.status,
                    "verification": "unknown",
                    "text_verification": session.text_verification,
                    "stop_reason": self.stop_reason,
                    "steps": session.step,
                    "input_tokens": session.input_tokens,
                    "output_tokens": session.output_tokens,
                },
            )
            if self._recorder is not None:
                try:
                    rec_path = await asyncio.to_thread(self._recorder.finish, session.status)
                    await self._emit(
                        "recording_saved",
                        {
                            "session_id": session.id,
                            "path": str(rec_path),
                            "steps": self._recorder.step_count,
                        },
                    )
                except Exception:  # noqa: BLE001
                    logger.debug("failed to finalize trajectory recording", exc_info=True)
                self._recorder = None
            if self._provider is not None and self._provider_override is None:
                try:
                    await self._provider.aclose()
                except Exception:  # noqa: BLE001
                    pass
            if self._monitor_provider is not None and self._monitor_override is None:
                try:
                    await self._monitor_provider.aclose()
                except Exception:  # noqa: BLE001
                    pass
                self._monitor_provider = None
            if self._continuous and self._continuous.client is self._gateway:
                self._gateway = None
            if self._gateway is not None and self._gateway_override is None:
                try:
                    # Keep the persistent WebSocket/HTTP pool for the next task and only
                    # retire this gateway session; close() releases the transport.
                    await self._gateway.close_session()
                except Exception:  # noqa: BLE001
                    pass
                self._gateway = None

    async def _open_gateway(self, session: SessionInfo) -> GatewayTurns:
        assert self._gateway is not None
        if resolve_connection(self.settings, gateway=True).continuous:
            live = self._continuous or await self.open_media(listening=False)
            self._gateway_turns = live
            created = await live.bind_goal(
                session.scope.planning_text(session.task), spoken=session.spoken,
                instructions=session.scope.instructions(self.settings.custom_instructions),
                metadata=self._planner_metadata(initial=True),
            )
            await self._emit("gateway_session", created)
            return live
        link = GatewayTurns(self._gateway, self.settings, resolve_connection(self.settings, gateway=True))
        self._gateway_turns = link
        created = await link.open(
            session.scope.planning_text(session.task),
            instructions=session.scope.instructions(self.settings.custom_instructions),
            transcript=session.source == "voice" and not self._pending_audio,
            has_audio=bool(self._pending_audio),
            metadata=self._planner_metadata(initial=True),
        )
        await self._emit("gateway_session", created)
        if self._pending_audio and not self._cancel.is_set():
            if not created["capabilities"].get("audio"):
                raise ProtocolError(UNSUPPORTED_CAPABILITY, "Gateway cannot accept the pending microphone audio.")
            clip = bytes(self._pending_audio)
            self.discard_pending_audio()
            await link.client.send_audio(clip)
            await link.client.end_audio()
        link.start_pump(self.runtime, int(created["capabilities"].get("max_fps") or 4))
        return link

    async def _run_turns(self, session: SessionInfo) -> str:
        """Both drivers use the same observation, revision, proposal and dispatch checks."""
        link = await self._open_gateway(session) if self._gateway is not None else None
        seen_revision = -1
        stale_retries = 0
        format_retry: tuple[int, int] | None = None
        truncated_retry = False
        while not self._cancel.is_set():
            if session.step >= self.settings.max_steps:
                await self._emit("error", {
                    "message": f"Reached the maximum of {self.settings.max_steps} steps.",
                    "hint": "Raise 'Max steps' in Settings if this task legitimately needs more actions.",
                })
                return "error"
            if session.step and self.settings.takeover_guard and self.runtime.mode == "real":
                pos = self._detect_mouse_takeover(self._cursor_baseline)
                if pos is not None:
                    await self._wait_for_mouse_idle(session, pos)
                    continue
            if session.corrections and seen_revision != session.revision:
                seen_revision = session.revision
                status = await self._try_l0_corrections(session)
                if status is not None:
                    return status
                if seen_revision != session.revision:
                    continue

            revision = session.revision
            step_before = session.step
            turn = await self._observe_turn(session)
            if revision != session.revision or self._cancel.is_set():
                # Never bind a correction to a frame captured before it arrived.
                continue
            if session.new_document_title and not session.scope.review_only:
                if (turn is None or turn.window_id != session.editor_window
                        or turn.window != session.new_document_title
                        or self._safe_foreground_window_title() != session.new_document_title
                        or not turn.editor_focus or turn.editor_focus.extent not in (None, (0, 0))):
                    await self._emit("error", {
                        "code": "new_document_unconfirmed",
                        "message": "The untitled document changed or may contain text. Check the editor.",
                    })
                    return "error"
            if turn is None or self.settings_in_front():
                outcome = await self._protected_document(session)
                if outcome == "replan":
                    continue
                return outcome
            if session.search_refresh_until:
                remaining = session.search_refresh_until - time.monotonic()
                if (remaining > 0 and turn.controls and turn.controls.status == "ready"
                        and len(turn.controls.items) == 1 and session.scope.editor
                        and self.runtime.editor_window_role(turn.window_id, session.scope.editor) == "search"):
                    # An empty search surface may settle before its results load.
                    # Discard this frame locally without requesting a model wait.
                    await self._emit("reobserve", {"reason": "search_loading", "step": session.step})
                    await asyncio.sleep(min(0.08, remaining))
                    continue
                session.search_refresh_until = 0.0
            if format_retry == (session.step, revision):
                turn.context.metadata["retry_envelope"] = True
                if truncated_retry:
                    turn.context.metadata["retry_truncated"] = True
            if retry := session.pending_control_retry:
                if (not turn.controls or turn.window_id != retry.window or turn.context.screen_size != retry.size
                        or turn.controls.window != retry.window or turn.controls.size != retry.size
                        or turn.window != retry.title or turn.controls.taskbar
                        or not self.settings.grounding_anchor or self.settings.vision_only):
                    await self._emit("error", {
                        "code": "control_changed", "message": "The control destination changed during recovery.",
                    })
                    return "error"
                turn.context.metadata["control_feedback"] = retry.reason
            self._turn = turn
            outcome = "error"
            try:
                outcome = await self._run_turn(session, turn, link)
                if (turn.context.flash and session.revision == revision and session.step > step_before
                        and (outcome == "continue" or (outcome == "replan" and turn.sent_input))):
                    await self._settle_observation(session, flash_turn=turn)
            finally:
                self._turn = None
                if flash := turn.context.flash:
                    flash.frame = flash.controls = ""
                    flash.targets.clear()
                    turn.context.metadata.pop("control_hints", None)
                    summary = {
                        **flash.metrics, "step": turn.context.step, "outcome": outcome,
                        "revision": turn.revision, "obs_seq": turn.obs_seq,
                        "input_attempted": turn.sent_input, "turn_ms": elapsed(flash.started),
                    }
                    session.flash_turns = [*session.flash_turns[-7:], summary]
                    await self._emit("flash_turn", summary)
                if link is not None:
                    link.stream_enabled.clear()
                    link.last_action_ms = now_ms()
                    self._active_turn_id = None

            if outcome in {"done", "stopped", "error"}:
                return outcome
            if outcome in {"invalid_envelope", "premature_done"}:
                if self._cancel.is_set() or session.revision != revision:
                    continue
                early_done = outcome == "premature_done"
                can_retry = (bool(session.directions.next_key) and not session.directions.corrected
                             if early_done else format_retry is None)
                if (retry or not can_retry or turn.sent_input or session.step != step_before
                        or session.step + 1 >= self.settings.max_steps or (link and link.mode != "step")):
                    await self._emit("error", {
                        "code": outcome,
                        "message": "The requested key sequence is incomplete." if early_done else
                                   "Expected a single unambiguous desktop action. Check the model output.",
                    })
                    return "error"
                session.step += 1
                if early_done:
                    session.directions.corrected = True
                else:
                    format_retry = (session.step, revision)
                    truncated_retry = bool(turn.context.flash and turn.context.flash.metrics.get("rejection") == "truncated")
                self._pending_frame = self._prev_frame = None
                await self._emit("reobserve", {
                    "reason": "direction_conflict" if early_done else outcome, "step": session.step,
                })
                continue
            if outcome == "stale_observation":
                if link is not None:
                    session.corrections[:0] = turn.context.corrections
                stale_retries += 1
                if stale_retries > 3:
                    await self._emit("error", {"message": "Repeated stale observations.", "code": "stale_observation"})
                    return "error"
                continue
            stale_retries = 0
            if session.revision != revision:
                self._pending_frame = None
                continue
            if session.step > step_before and (outcome == "continue" or turn.sent_input):
                if not turn.context.flash:
                    await self._settle_observation(session)
                if session.revision != revision:
                    self._pending_frame = None
                elif session.directions.stalled and not self._cancel.is_set():
                    self._pending_frame = self._prev_frame = None
                    question = ("Five direction keys produced no detectable screen change. "
                                "Please check focus and tell me how to continue.")
                    if not await self._ask_user(session, question):
                        return "stopped"
        return "stopped"

    def settings_in_front(self) -> bool:
        """Share the local foreground check with the preview server."""
        return self.runtime.mode == "real" and client_settings_visible(self._safe_foreground_window_title())

    def preview_blocked(self) -> bool:
        """Apply the active route's capture guard to the preview and background monitor."""
        if resolve_connection(self.settings, gateway=self.using_gateway).continuous:
            return bool(self._capture_block(preview=True))
        return self.settings_in_front()

    async def _observe_controls(
        self, session: SessionInfo, ctx: PlanContext, window_id: WindowId | int | None, revision: int,
    ) -> ControlSnapshot | None:
        controls = getattr(self.runtime, "controls", None)
        anchor = self.settings.grounding_anchor
        share = self._can_share_controls()
        link = self._gateway_turns
        if (not controls or self.settings.vision_only or not (anchor or share)
                or (link and not isinstance(link, ContinuousTurns) and link.mode != "step")):
            return None

        flash = ctx.flash
        started = time.perf_counter()
        # Only optional disclosure has a shorter budget. When assistance is on, keep
        # the full local observation deadline and bound just the extra hit tests.
        hint_budget = 0.16
        try:
            read = controls.observe(window_id, ctx.screen_size)
            observed = await asyncio.wait_for(read, hint_budget) if flash and not anchor else await read
        except asyncio.TimeoutError:
            if not flash or anchor:
                raise
            flash.metrics.update(hints_timeout=True, uia_ms=elapsed(started))
            return None
        if flash:
            flash.metrics["uia_ms"] = elapsed(started)
        snapshot = observed if anchor else None

        def permitted() -> bool:
            return (self._can_share_controls() and session.revision == revision and not self._cancel.is_set()
                    and not self._capture_block(preview=True))

        if (not share or observed.window != window_id or observed.size != ctx.screen_size
                or observed.status != "ready" or not permitted() or (flash and ctx.next_arrow)):
            return snapshot
        check = time.perf_counter()
        try:
            if flash:
                remaining = hint_budget if anchor else hint_budget - (check - started)
                rows = await asyncio.wait_for(controls.model_hints(observed), remaining)
            else:
                rows = await controls.model_hints(observed)
            if rows and permitted():
                ctx.metadata["control_hints"] = rows
        except asyncio.TimeoutError:
            if not flash:
                raise
            flash.metrics["hints_timeout"] = True
        finally:
            if flash:
                flash.metrics["hints_ms"] = elapsed(check)
        return snapshot

    async def _observe_turn(self, session: SessionInfo) -> Turn | None:
        revision = session.revision
        live = isinstance(self._gateway_turns, ContinuousTurns)
        if live and self._suspend_capture():
            return None
        size = self.runtime.size
        window = self._safe_foreground_window_title() if self.runtime.mode == "real" else ""
        if client_settings_visible(window):
            return None
        controls = getattr(self.runtime, "controls", None)
        window_id = self._foreground_id()
        if (session.new_document_title and not session.scope.review_only
                and (window != session.new_document_title or window_id != session.editor_window)):
            return None
        if window_id is not None:
            # A settle frame predates the window identity checked above.
            self._pending_frame = None
        if self.settings.takeover_guard and self.runtime.mode == "real" and self._cursor_baseline is None:
            self._cursor_baseline = self._safe_cursor_pos()
        use_flash = not self.using_gateway and self.settings.flash_desktop
        bounds = (
            self._foreground_bounds()
            if (self.runtime.mode == "real" and not self.settings.vision_only
                and not (use_flash and session.pending_control_retry))
            else None
        )
        window_bounds = bounds
        start = time.perf_counter()
        frame = await self._capture_observation()
        if self.settings_in_front() or (live and self._suspend_capture()):
            return None
        capture_ms = round((time.perf_counter() - start) * 1000, 2)
        meta = self._planner_metadata()
        meta.update(session.directions.metadata())
        ctx = PlanContext(
            task=session.scope.planning_text(session.task),
            step=session.step + 1,
            screen=frame,
            screen_size=size,
            action_frame_size=model_screen_size(frame.size),
            history=self._planner_history(session.history, flash_pixels=use_flash and self.runtime.mode == "real"),
            corrections=list(session.corrections),
            instructions=session.scope.instructions(self.settings.custom_instructions),
            memories=self.store.list_memories_text() if self.settings.memory_enabled else [],
            metadata=meta,
            action_speed=self._speed_name(),
            prev_screen=self._prev_frame if self.settings.temporal_context else None,
        )
        if use_flash:
            if session.scope.taskbar_editor and not session.editor_window:
                bounds = None
            view = choose_view(ctx, bounds)
            flash = ctx.flash = FlashTurn(view, start, bounds if view.kind != "screen" else None)
            flash.fresh_guidance = session.correction_step == session.step
            flash.named_click = session.scope.exact_click and not session.scope.read_only
            flash.metrics.update(capture_ms=capture_ms, view=view.kind)
            flash.local_holo = bool(self.settings.grounder_base_url.rstrip("/") == "local://holo"
                                    and self.settings.grounder_model)
            self._flash_serial += 1
            # The optional table and local target checks use the same pinned observation.
            _, snapshot = await asyncio.gather(
                asyncio.to_thread(flash.pack, frame), self._observe_controls(session, ctx, window_id, revision),
            )
        else:
            snapshot = await self._observe_controls(session, ctx, window_id, revision)
        focus = None
        if (controls and controls.keyboard_focus and session.scope.editor and not session.scope.review_only
                and self.settings.policy != "guide" and (not self._gateway_turns or self._gateway_turns.mode == "step")
                and self.runtime.editor_window_role(window_id, session.scope.editor) == "editor"):
            focus = await controls.editor_focus(window_id, assisted=snapshot is not None)
        if snapshot is not None and session.scope.editor and not session.scope.review_only:
            if session.new_document_title or (
                session.scope.taskbar_editor and session.editor_window == window_id
                and focus and focus.extent in (None, (0, 0)) and untitled_document(window)
            ):
                meta["entry_stage"] = "literal"
            elif session.scope.taskbar_editor and not session.editor_window:
                meta["entry_stage"] = "taskbar"
        if self._provider is not None and not self.settings.vision_only and callable(self.stream_provider):
            try:
                analysis = self.stream_provider()
                if analysis is not None:
                    meta["stream"] = analysis.to_dict()
            except Exception:
                logger.debug("No frame analysis available", exc_info=True)
        if ctx.flash:
            ctx.flash.bind(ctx, snapshot, self._flash_serial, click_target=session.scope.click_target)
        focus_id = None
        if controls and controls.keyboard_focus and window_id is not None and not self.settings.vision_only:
            try:
                focus_id = controls.keyboard_focus(window_id)
            except Exception:  # noqa: BLE001
                focus_id = None
        app_state = None
        if self.runtime.mode != "real":
            try:
                rt_meta = self.runtime.metadata()
                if "active_app" in rt_meta or "focus" in rt_meta:
                    app_state = (rt_meta.get("active_app"), rt_meta.get("focus"))
            except Exception:  # noqa: BLE001
                app_state = None
        self._obs_revision += 1
        return Turn(
            ctx,
            revision,
            capture_ms,
            window,
            obs_revision=self._obs_revision,
            window_id=window_id,
            window_bounds=window_bounds,
            controls=snapshot,
            editor_focus=focus,
            focus_id=focus_id,
            app_state=app_state,
        )

    async def _run_turn(self, session: SessionInfo, turn: Turn, link: GatewayTurns | None) -> str:
        ctx = turn.context
        if ctx.flash and (not self._view_current(ctx) or self.settings_in_front()):
            await self._emit("reobserve", {"reason": "window_geometry_changed"})
            return "stale_observation"
        fg_now = self._foreground_id() if turn.window_id is not None else None
        app_state_changed = False
        if turn.app_state is not None and not turn.sent_input:
            try:
                rt_meta = self.runtime.metadata()
                app_state_changed = (rt_meta.get("active_app"), rt_meta.get("focus")) != turn.app_state
            except Exception:  # noqa: BLE001
                app_state_changed = False
        bounds_changed = (
            not turn.sent_input
            and turn.window_bounds is not None
            and turn.window_bounds != self._foreground_bounds()
        )
        if (
            (turn.window_id is not None and (
                not turn.window_id
                or (isinstance(turn.window_id, tuple) and not all(turn.window_id))
                or turn.window_id != fg_now
            ))
            or (turn.window and turn.window != self._safe_foreground_window_title())
            or app_state_changed
            or bounds_changed
            or ctx.screen_size != self.runtime.size
            or ctx.screen.size != ctx.screen_size
            or (turn.controls and turn.controls.status == "changed")
        ):
            reason = "window_geometry_changed" if bounds_changed else "display_or_foreground_changed"
            await self._emit("reobserve", {"reason": reason})
            return "stale_observation"
        self._prev_frame = self._pre_action_frame = ctx.screen
        self._prev_frame_rel = self._last_frame_rel
        jpeg = None
        if link is not None:
            # Remove only the corrections actually sent. A new one can arrive
            # while encoding a frame or awaiting the socket write.
            jpeg = await link.request(turn, lambda: self._interrupted(session))
            if jpeg is None:
                return "replan"
            del session.corrections[:len(ctx.corrections)]
            self._active_turn_id = turn.turn_id
        else:
            turn.obs_seq = (self._last_frame_seq or 0) + 1
        self._last_frame_seq = turn.obs_seq
        if self._recorder is not None:
            if jpeg is None:
                jpeg = await asyncio.to_thread(encode_jpeg, ctx.screen, 72)
            self._last_recorded_frame_seq = turn.obs_seq
            self._last_frame_rel = await asyncio.to_thread(self._recorder.save_frame, turn.obs_seq, jpeg)
        # Identify the selected adapter separately from a returned proposal.
        # A connection, a screenshot or even an HTTP request can fail before one arrives.
        if isinstance(link, ContinuousTurns):
            planner = "continuous"
        elif link is not None:
            planner = "step" if link.mode == "step" else "realtime"
        elif self._provider and self._provider.name == "mock":
            planner = "mock"
        else:
            planner = "flash" if ctx.flash else "direct"
        first = turn.revision == session.revision and session.planner != planner
        if first:
            session.planner = planner
            session.first_proposal = ""
            self.last_tier = None
        await self._emit("observation", {
            "planner": planner, "path_start": first,
            "step": ctx.step,
            "obs_seq": turn.obs_seq,
            "obs_revision": turn.obs_revision,
            "screen": list(ctx.screen_size),
            "mode": self.runtime.mode,
            "realtime": bool(link and link.mode == "realtime"),
            "active_app": ctx.metadata.get("active_window") or ctx.metadata.get("active_app"),
            "controls": turn.controls.status if turn.controls else "off",
            "control_count": len(turn.controls.items) if turn.controls else 0,
            **({"control_hint_count": ctx.flash.metrics.get("visible_controls", 0) if ctx.flash
                else len(ctx.metadata.get("control_hints", []))} if self._can_share_controls() else {}),
        })
        if link is None:
            return await self._direct_turn(session, ctx)

        outcome = await self._consume_gateway_turn(
            session, link.client, turn.turn_id, link.executed, pump_allowed=link.stream_enabled,
        )
        link.stream_enabled.clear()
        if outcome == "guidance":
            # Local guidance must be matched before forwarding it to a model.
            if self._local_guidance(session):
                await link.client.cancel_turn(turn.turn_id, reason="local_command")
                await self._emit("interrupted", {"turn_id": turn.turn_id, "reason": "local_command"})
            else:
                await link.send_guidance(turn.turn_id, session.corrections, self._cancel)
                await self._emit("interrupted", {"turn_id": turn.turn_id, "reason": "user_message"})
        return outcome

    async def _direct_turn(self, session: SessionInfo, ctx: PlanContext) -> str:
        assert self._provider is not None
        if self._interrupted(session):
            return "replan"
        provider = self._provider
        policy = getattr(provider, "policy", None)
        tier_info = None
        if policy is not None and hasattr(provider, "choose_tier"):
            try:
                tier_info = dict(provider.choose_tier(ctx))
                self.last_tier = tier_info
                await self._emit("tier", tier_info)
            except Exception:  # noqa: BLE001
                tier_info = None
        if self._interrupted(session):
            return "replan"
        try:
            outcome = await self._consume_model_turn(session, ctx, provider)
        except NormalizedEnvelopeError as exc:
            if ctx.flash:
                ctx.flash.metrics["rejection"] = exc.reason
            await self._emit("model_format", {"reason": exc.reason, "step": ctx.step})
            outcome = exc.outcome
        except ProviderError:
            if ctx.flash:
                ctx.flash.metrics["rejection"] = "provider"
            raise
        except ActionError as exc:
            # A single malformed object shouldn't kill the run if the stream is otherwise valid.
            await self._emit("error", {"message": f"Could not parse the model action: {exc}", "hint": "Retry or use a stronger vision model."})
            return "error"
        if outcome in {"replan", "invalid_envelope", "premature_done"} or (outcome == "error" and session.scope.editor):
            # Early exit can skip the stream's end marker. Account for any
            # usage the provider already reported before starting a new turn.
            await self._apply_usage(session, provider.last_usage)
            provider.last_usage = Usage()
            if await self._budget_reached(session):
                return "stopped"
        actual = getattr(provider, "last_decision", None)
        if tier_info is not None and isinstance(actual, dict) and not self._interrupted(session):
            if actual.get("fallback") or actual.get("used_tier") != tier_info.get("tier"):
                self.last_tier = actual
                await self._emit("tier_result", actual)
        return outcome

    async def _consume_gateway_turn(
        self,
        session: SessionInfo,
        gateway: GatewayClient,
        turn_id: str,
        executed_action_ids: set[str],
        *,
        pump_allowed: asyncio.Event | None = None,
        idle_timeout_s: float = 90.0,
    ) -> str:
        baseline = self._cursor_baseline
        outcome = "continue"
        first_step = session.step
        pending_stop_turn = False
        last_event_at = time.monotonic()
        reconnect_attempts = 0

        while True:
            if self._cancel.is_set():
                await self._stop_gateway_turn()
                return "stopped"
            if session.corrections:
                return "guidance"

            watch_mouse = self._watch_mouse()
            if watch_mouse:
                pos = self._detect_mouse_takeover(baseline)
                if pos is not None:
                    if pump_allowed is not None:
                        pump_allowed.clear()
                    await gateway.cancel_turn(turn_id, reason="mouse_takeover")
                    await self._wait_for_mouse_idle(session, pos)
                    return "replan"

            # Stop and guidance cancel just the pending read, never the
            # WebSocket reader or an action that's already being dispatched.
            read = asyncio.create_task(gateway.next_event(), name="openskydive-gateway-event")
            self._stream_task = read
            try:
                ev = await asyncio.wait_for(read, timeout=0.05 if watch_mouse else idle_timeout_s)
            except asyncio.CancelledError:
                if self._interrupted(session):
                    continue
                raise
            except asyncio.TimeoutError:
                if not watch_mouse or time.monotonic() - last_event_at >= idle_timeout_s:
                    await gateway.cancel_turn(turn_id, reason="timeout")
                    await self._emit(
                        "error",
                        {"message": f"Gateway turn '{turn_id}' timed out after {int(idle_timeout_s)}s.", "code": "timeout"},
                    )
                    return "error"
                continue
            finally:
                self._stream_task = None

            if ev is None:
                # Attempt bounded reconnect & event_seq resume before failing the session.
                if not gateway.session_capabilities.get("continuous") and not self._cancel.is_set() and reconnect_attempts < 2:
                    reconnect_attempts += 1
                    try:
                        resumed = await gateway.reconnect_and_resume()
                        if resumed.get("type") == "welcome.resume":
                            last_event_at = time.monotonic()
                            continue
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("gateway reconnect attempt %d failed: %s", reconnect_attempts, exc)
                raise GatewayConnectionError("Gateway connection closed mid-turn")

            last_event_at = time.monotonic()
            etype = ev.get("type")
            if etype == "transport.closed":
                continue
            if etype == "route.changed":
                if isinstance(self._gateway_turns, ContinuousTurns):
                    raise GatewayConnectionError("Continuous sessions cannot switch routes")
                gateway.route = ev.get("route") or gateway.route
                if isinstance(ev.get("capabilities"), dict):
                    gateway.session_capabilities = dict(ev["capabilities"])
                await self._emit("gateway_session", {"route": gateway.route, "capabilities": gateway.session_capabilities})
                continue

            ev_turn = ev.get("turn_id")
            if gateway.session_capabilities.get("continuous") and ev_turn:
                if ev.get("revision") != gateway.goal_revision or ev.get("session_id") != gateway.session_id:
                    continue
            if ev_turn and ev_turn != turn_id:
                # A correction can retire actions before the previous turn's
                # trailing usage reaches us. Charge it only to its own session.
                if etype != "usage" or ev.get("session_id") != gateway.session_id:
                    continue
            if ev.get("session_id") and ev["session_id"] != gateway.session_id:
                continue
            if etype != "usage" and self._interrupted(session):
                continue

            if etype == "turn.started":
                ev_obs = ev.get("obs_seq")
                if (
                    ev_obs is not None
                    and self._turn is not None
                    and ev_obs != self._turn.obs_seq
                ):
                    await gateway.cancel_turn(turn_id, reason="stale_observation")
                    return "stale_observation"
                if pump_allowed is not None:
                    pump_allowed.set()
                continue

            if etype == "thought":
                text = str(ev.get("text") or "")
                if text:
                    await self._emit("thought", {"step": session.step + 1, "text": text})
                continue

            if etype == "message":
                text = str(ev.get("text") or "")
                if text:
                    await self._emit("message", {"step": session.step + 1, "text": text})
                continue

            if etype == "usage":
                usage = Usage(
                    input_tokens=int(ev.get("input_tokens") or 0),
                    output_tokens=int(ev.get("output_tokens") or 0),
                    total_tokens=int(ev.get("total_tokens") or 0),
                )
                await self._apply_usage(session, usage)
                if await self._budget_reached(session):
                    await gateway.cancel_turn(turn_id, reason="budget")
                    return "stopped"
                continue

            if etype == "interrupted":
                await self._emit("interrupted", {"turn_id": turn_id, "reason": ev.get("reason", "interrupted")})
                return "replan"

            if etype == "turn.cancelled":
                return "stopped" if self._cancel.is_set() else "replan"

            if etype == "turn.failed":
                err = ev.get("error") or {}
                if err.get("code") == INVALID_ACTION and session.step == first_step:
                    rejected = NormalizedEnvelopeError.from_message(err.get("message", ""))
                    if rejected:
                        await self._emit("model_format", {"reason": rejected.reason, "step": first_step + 1})
                        return rejected.outcome
                if err.get("code") == "stale_observation":
                    return "stale_observation"
                await self._emit(
                    "error",
                    {
                        "message": str(err.get("message") or "Gateway turn failed"),
                        "code": err.get("code", "internal"),
                    },
                )
                return "error"

            if etype == "error":
                err = ev.get("error") or {}
                if err.get("code") == "stale_observation":
                    return "stale_observation"
                await self._emit(
                    "error",
                    {
                        "message": str(err.get("message") or "Gateway protocol error"),
                        "code": err.get("code", "internal"),
                    },
                )
                return "error"

            if etype == "turn.completed":
                return outcome

            if etype == "action":
                if pending_stop_turn:
                    continue
                action_id = str(ev.get("action_id") or "")
                if not action_id or ev_turn != turn_id:
                    await gateway.cancel_turn(turn_id, reason="invalid_action")
                    await self._emit("error", {"message": "Gateway action has no matching turn or action ID."})
                    return "error"
                ev_obs = ev.get("obs_seq")
                if (
                    ev_obs is not None
                    and self._turn is not None
                    and ev_obs != self._turn.obs_seq
                ):
                    await gateway.cancel_turn(turn_id, reason="stale_observation")
                    await self._emit(
                        "reobserve",
                        {
                            "reason": "stale_observation",
                            "obs_seq": ev_obs,
                            "expected_obs_seq": self._turn.obs_seq,
                        },
                    )
                    return "stale_observation"
                if action_id and action_id in executed_action_ids:
                    # Idempotency on reconnect/replay (openskydive.actions.v2 §2.3).
                    continue
                if (self.settings.vision_only or isinstance(self._gateway_turns, ContinuousTurns)) and session.step > first_step:
                    # A second proposal must use an observation after the input.
                    await gateway.cancel_turn(turn_id, reason="fresh_observation")
                    return "continue"
                norm_action = ev.get("action")
                assert self._turn is not None
                pixel_action = action_norm1000_to_pixel(norm_action, *self._turn.context.screen_size)
                if self._watch_mouse():
                    takeover_pos = self._detect_mouse_takeover(baseline)
                    if takeover_pos is not None:
                        if pump_allowed is not None:
                            pump_allowed.clear()
                        await gateway.cancel_turn(turn_id, reason="mouse_takeover")
                        await self._wait_for_mouse_idle(session, takeover_pos)
                        return "replan"
                plan = ParsedPlan(
                    action=pixel_action,
                    thought=str(ev.get("thought") or ""),
                    message=str(ev.get("message") or ""),
                )
                res_outcome = await self._handle_plan(
                    session,
                    None,
                    plan,
                    norm_action=norm_action,
                    gateway_action_id=action_id,
                    gateway_turn_id=turn_id,
                    emit_thought_message=False,
                )
                if action_id:
                    executed_action_ids.add(action_id)
                if res_outcome == "takeover":
                    if pump_allowed is not None:
                        pump_allowed.clear()
                    await gateway.cancel_turn(turn_id, reason="mouse_takeover")
                    pos_now = self._safe_cursor_pos() or baseline or (0, 0)
                    await self._wait_for_mouse_idle(session, pos_now)
                    return "replan"
                if self._cursor_baseline is not None:
                    baseline = self._cursor_baseline
                if self._interrupted(session):
                    continue
                if res_outcome == "error":
                    await gateway.cancel_turn(turn_id, reason="client_error")
                    return "error"
                if res_outcome in {"done", "stopped"}:
                    outcome = res_outcome
                    pending_stop_turn = True
                    if res_outcome == "stopped":
                        await gateway.cancel_turn(turn_id, reason=self.stop_reason or "user")
                        return "stopped"
                elif res_outcome in {"safety_denied", "replan"}:
                    outcome = "replan"
                    pending_stop_turn = True
                    cancel_reason = "safety_denied" if res_outcome == "safety_denied" else "ask_replan"
                    await gateway.cancel_turn(turn_id, reason=cancel_reason)
                    return "replan"

    async def _capture_observation(self) -> Any:
        """Use the stable frame captured after the previous action when available."""
        frame = self._pending_frame
        if frame is not None:
            self._pending_frame = None
            return frame
        return await self.runtime.capture()

    async def _settle_observation(self, session: SessionInfo, *, flash_turn: Turn | None = None) -> None:
        """L1 UI-ready settle gate for the real desktop.

        After an action, capture until the screen is stable (2 frames) or the timeout
        expires, reuse the last frame as the next observation, and record whether the
        screen actually changed relative to the pre-action observation.
        """
        if not self.settings.ui_settle or self.runtime.mode != "real":
            return
        history = getattr(session, "history", None) or []
        last_action = history[-1].get("action") if history else None
        kind = last_action.get("type") if isinstance(last_action, dict) else None
        if kind in {"move", "annotate", "noop"}:
            return
        started = time.perf_counter()
        deadline = time.monotonic() + max(0.05, self.settings.ui_settle_timeout_ms / 1000.0)
        interval = max(0.005, self.settings.ui_settle_interval_ms / 1000.0)
        w, h = self.runtime.size
        detector = ScreenDiffDetector(w, h, stable_frames_required=1)
        last_frame = None
        last_analysis = None
        timed_out = False
        while True:
            if self._cancel.is_set():
                break
            if self.settings_in_front():
                return
            try:
                frame = await self.runtime.capture()
            except Exception:  # noqa: BLE001
                break
            if self.settings_in_front():
                return
            analysis = await asyncio.to_thread(detector.analyze, frame)
            if self.settings_in_front():
                return
            last_frame = frame
            last_analysis = analysis
            if analysis.ui_ready:
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
        if last_frame is None:
            return
        self._pending_frame = last_frame
        self._last_settle_analysis = last_analysis
        changed: bool | None = None
        tile_count = None
        pre_frame = self._pre_action_frame
        if pre_frame is not None:
            try:
                changed, tile_count = await asyncio.to_thread(
                    _compare_settled, pre_frame, last_frame, w, h, kind, last_action, flash_turn,
                )
            except Exception:  # noqa: BLE001
                changed = None
        if self.settings_in_front():
            self._pending_frame = None
            return
        self._last_screen_changed = changed
        if (flash_turn and flash_turn.context.flash and last_action and history[-1].get("ok")
                and not self._interrupted(session)):
            visual = "unknown" if changed is None else "changed" if changed else "unchanged"
            history[-1].setdefault("effect", visual)
            if self.settings.vision_only and changed is not None:
                history[-1]["screen_changed"] = changed
            metrics = flash_turn.context.flash.metrics
            metrics.update(visual=visual, settle_ms=elapsed(started), settle_timeout=timed_out)
            if metrics.get("effect", "unknown") == "unknown":
                metrics["effect"] = visual
        if (last_action and history[-1].get("ok") and self.settings.loop_guard
                and not session.scope.read_only and not session.scope.editor
                and (not self._gateway_turns or self._gateway_turns.mode == "step")):
            session.directions.settled(last_action, changed)
        self._pre_action_frame = None
        await self._emit(
            "ui_settle",
            {
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
                "timed_out": timed_out,
                "ui_state": last_analysis.ui_state if last_analysis is not None else "unknown",
                "stable_frames": last_analysis.stable_frames if last_analysis is not None else 0,
                "changed_fraction": round(last_analysis.changed_fraction, 5) if last_analysis is not None else 0.0,
                "screen_changed": changed,
                **({"changed_tiles": tile_count, "text_verification": session.text_verification}
                   if kind == "type" else {}),
            },
        )

    def _speed_name(self) -> str:
        for name, px in ACTION_SPEED_PRESETS.items():
            if abs(self.settings.cursor_speed - px) <= 150:
                return name
        return "balanced"

    # -------------------------------------------------------------- model turn
    async def _consume_model_turn(self, session: SessionInfo, ctx: PlanContext, provider: Provider) -> str:
        if not self.settings.stream_actions or not getattr(provider, "streaming", True):
            chunks: list[str] = []

            async def collect() -> None:
                async with open_provider_stream(provider, ctx) as stream:
                    async for chunk in stream:
                        if self._cancel.is_set():
                            return
                        chunks.append(chunk)

            collector = asyncio.create_task(collect(), name="openskydive-stream")
            self._stream_task = collector
            try:
                while not collector.done() and self._watch_mouse():
                    if self._interrupted(session):
                        break
                    pos = self._detect_mouse_takeover(self._cursor_baseline)
                    if pos is not None:
                        self._cancel_stream()
                        try:
                            await self._wait_for_mouse_idle(session, pos)
                        finally:
                            await asyncio.gather(collector, return_exceptions=True)
                        return "replan"
                    await asyncio.wait({collector}, timeout=0.05)
                await collector
            except asyncio.CancelledError:
                if self._interrupted(session):
                    return "replan"
                raise
            except ProviderError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(f"Model stream failed: {type(exc).__name__}: {exc}") from exc
            finally:
                if self._stream_task is collector:
                    self._stream_task = None
            if self._interrupted(session):
                return "replan"
            raw = "".join(chunks)
            objects, _ = scan_json_objects(raw, 0)
            await self._apply_usage(session, provider.last_usage)
            provider.last_usage = Usage()
            if await self._budget_reached(session):
                return "stopped"
            if not objects:
                raise ProviderError(
                    f"The model did not return a JSON action (got {raw[:160]!r}).",
                    hint="Ask the model to answer with JSON only, or try a stronger model.",
                )
            for obj_text in objects:
                for p in self._parse_objects(obj_text, ctx):
                    outcome = await self._handle_plan(session, ctx, p)
                    if outcome == "takeover":
                        await self._wait_for_mouse_idle(session, self._safe_cursor_pos() or (0, 0))
                        return "replan"
                    if outcome != "continue":
                        return "replan" if outcome == "safety_denied" else outcome
            return "continue"

        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        async def produce() -> None:
            try:
                async with open_provider_stream(provider, ctx) as stream:
                    async for chunk in stream:
                        if self._cancel.is_set():
                            break
                        await queue.put(("chunk", chunk))
                await queue.put(("end", None))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await queue.put(("error", exc))

        def wake_on_cancel(task: asyncio.Task) -> None:
            # Also runs when cancelled before produce() starts.
            if task.cancelled():
                queue.put_nowait(("cancelled", None))

        producer = asyncio.create_task(produce(), name="openskydive-stream")
        producer.add_done_callback(wake_on_cancel)
        self._stream_task = producer
        scanner = JsonObjectStream()
        preview = ""
        parse_errors: list[str] = []
        had_valid = False
        try:
            while True:
                if self._interrupted(session):
                    return "replan"
                # A partial response can stall just as long as the first token.
                if self._watch_mouse():
                    pos = self._detect_mouse_takeover(self._cursor_baseline)
                    if pos is not None:
                        # A response to the pre-takeover screenshot is stale,
                        # even if tokens arrive while the user is moving.
                        self._cancel_stream()
                        await self._wait_for_mouse_idle(session, pos)
                        return "replan"
                    try:
                        kind, payload = await asyncio.wait_for(queue.get(), timeout=0.05)
                    except asyncio.TimeoutError:
                        continue
                else:
                    kind, payload = await queue.get()
                if self._interrupted(session):
                    return "replan"
                if kind == "cancelled":
                    return "stopped"
                if kind == "error":
                    if isinstance(payload, ProviderError):
                        raise payload
                    raise ProviderError(f"Model stream failed: {type(payload).__name__}: {payload}")
                if kind == "end":
                    await self._apply_usage(session, provider.last_usage)
                    provider.last_usage = Usage()
                    if await self._budget_reached(session):
                        return "stopped"
                    if not had_valid:
                        if parse_errors:
                            raise ProviderError(
                                f"Model returned invalid JSON action(s): {'; '.join(parse_errors[-2:])}",
                                hint="Retry or use a stronger vision model.",
                            )
                        raise ProviderError(
                            f"The model did not return a JSON action (got {preview!r}).",
                            hint="Retry or use a stronger vision model.",
                        )
                    return "continue"
                # kind == "chunk"
                chunk = str(payload)
                if len(preview) < 160:
                    preview += chunk[: 160 - len(preview)]
                for obj_text in scanner.feed(chunk):
                    for p in self._parse_objects(obj_text, ctx, parse_errors):
                        had_valid = True
                        outcome = await self._handle_plan(session, ctx, p)
                        if outcome == "takeover":
                            self._cancel_stream()
                            pos_now = self._safe_cursor_pos() or self._cursor_baseline or (0, 0)
                            await self._wait_for_mouse_idle(session, pos_now)
                            return "replan"
                        if outcome != "continue":
                            return "replan" if outcome == "safety_denied" else outcome
        finally:
            if self._stream_task is producer:
                self._cancel_stream()
            try:
                await producer
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    def _parse_objects(self, obj_text: str, ctx: PlanContext, errors: list[str] | None = None) -> list[ParsedPlan]:
        try:
            model_size = (ctx.response_frame_size or ctx.action_frame_size
                          or model_screen_size(getattr(ctx.screen, "size", ctx.screen_size)))
            native_size = (int(ctx.screen_size[0]), int(ctx.screen_size[1]))
            plans = parse_plans(obj_text, *model_size)
            if model_size != native_size:
                plans = [
                    ParsedPlan(
                        action=rescale_action_to_screen(plan.action, model_size, native_size),
                        thought=plan.thought,
                        message=plan.message,
                    )
                    for plan in plans
                ]
            return plans
        except ActionError as exc:
            if errors is not None:
                errors.append(str(exc))
                return []
            raise

    async def _finish_usage(self, session: SessionInfo, ctx: PlanContext | None) -> str | None:
        """Drain late usage on ordinary and locally verified completion without executing queued actions."""
        producer = self._stream_task
        if ctx is not None and producer is not None and not producer.done():
            await asyncio.wait({producer}, timeout=USAGE_DRAIN_TIMEOUT_S)
            if self._interrupted(session):
                return "replan"
        if self._provider is not None and self._provider.last_usage:
            await self._apply_usage(session, self._provider.last_usage)
            self._provider.last_usage = Usage()
        if await self._budget_reached(session):
            return "stopped"
        return "replan" if self._interrupted(session) else None

    async def _apply_usage(self, session: SessionInfo, usage: Usage | None) -> None:
        if usage is None or (
            usage.input_tokens == 0 and usage.output_tokens == 0 and usage.total_tokens == 0
        ):
            return
        session.input_tokens += usage.input_tokens
        session.output_tokens += usage.output_tokens
        total = session.input_tokens + session.output_tokens
        percent = round(100.0 * total / self.settings.budget_tokens, 1) if self.settings.budget_tokens else 0
        await self._emit(
            "usage",
            {
                "input_tokens": session.input_tokens,
                "output_tokens": session.output_tokens,
                "total_tokens": total,
                "budget_tokens": self.settings.budget_tokens,
                "percent": percent,
            },
        )

    async def _budget_reached(self, session: SessionInfo) -> bool:
        if not self.settings.budget_tokens:
            return False
        total = session.input_tokens + session.output_tokens
        if total < self.settings.budget_tokens:
            return False
        self.stop_reason = "budget"
        await self._emit(
            "usage_limit",
            {
                "message": "Local token budget reached — task stopped.",
                "input_tokens": session.input_tokens,
                "output_tokens": session.output_tokens,
                "budget_tokens": self.settings.budget_tokens,
            },
        )
        return True

    # ------------------------------------------------------------- action loop
    async def _emit_auto_overlay(
        self,
        step_no: int,
        action: Action,
        norm_action: dict[str, Any],
    ) -> None:
        if not self.settings.auto_overlay:
            return
        if action.type not in {"click", "double_click", "right_click", "drag", "scroll"}:
            return
        if action.x is None or action.y is None:
            return
        ttl = min(1800, max(600, int(self.settings.annotate_ttl_ms // 2)))
        shape = "arrow" if action.type == "drag" else "circle"
        payload: dict[str, Any] = {
            "step": step_no,
            "action_type": action.type,
            "shape": shape,
            "x": action.x,
            "y": action.y,
            "to_x": action.to_x,
            "to_y": action.to_y,
            "norm": {
                k: norm_action[k]
                for k in ("x", "y", "to_x", "to_y", "path", "amount")
                if k in norm_action
            },
            "label": action.label or action.describe(),
            "ttl_ms": ttl,
            "expires_at": time.time() + ttl / 1000.0,
        }
        await self._emit("auto_overlay", payload)

    async def _report_gateway_result(
        self,
        *,
        gateway_turn_id: str | None,
        gateway_action_id: str | None,
        ok: bool,
        detail: str,
        latency_ms: float = 0.0,
        denied: bool = False,
        blocked: bool = False,
    ) -> None:
        if self._gateway is None or not gateway_turn_id or not gateway_action_id:
            return
        try:
            await self._gateway.send_action_result(
                turn_id=gateway_turn_id,
                action_id=gateway_action_id,
                ok=ok,
                detail="" if self.settings.vision_only else detail,
                latency_ms=latency_ms,
                denied=denied,
                blocked=blocked,
            )
        except Exception:  # noqa: BLE001
            logger.debug("failed to report action.result to gateway", exc_info=True)

    @staticmethod
    def _action_guard_key(action: Action) -> tuple[Any, ...]:
        t = action.type
        if t == "type":
            return (t, action.text or "")
        if t == "key":
            return (t, (action.keys or "").replace(" ", "").lower())
        if t in {"click", "double_click", "right_click", "move"}:
            return (t, action.x, action.y)
        if t == "drag":
            return (t, action.x, action.y, action.to_x, action.to_y)
        if t == "scroll":
            return (t, action.x, action.y, action.amount)
        return (t, action.describe())

    def _repeated_live_click(self, turn: Turn | None, action: Action) -> bool:
        """A changing video or cursor elsewhere is not evidence of a changed target."""
        if (not self.settings.loop_guard or turn is None or self._last_live_click is None
                or action.type not in {"click", "double_click", "right_click"}):
            return False
        previous, click = self._last_live_click
        return (previous.revision == turn.revision and previous.window_id == turn.window_id
                and previous.window == turn.window and previous.context.screen_size == turn.context.screen_size
                and click.type == action.type and click.x is not None and click.y is not None
                and action.x is not None and action.y is not None
                and abs(click.x - action.x) <= 3 and abs(click.y - action.y) <= 3
                and previous.same_pointer_target(action, turn.context.screen))

    def _blocked_repeat_after_unchanged(self, session: SessionInfo, action: Action) -> bool:
        if not self.settings.loop_guard or self.runtime.mode != "real":
            return False
        if self._last_screen_changed is not False:
            return False
        if action.type not in {"click", "double_click", "right_click", "drag", "type", "key", "move", "scroll"}:
            return False
        previous: dict[str, Any] | None = None
        for item in reversed(session.history):
            if item.get("kind") == "denied" or item.get("ok") is False:
                continue
            if isinstance(item.get("action"), dict):
                previous = item
                break
        if previous is None:
            return False
        try:
            prev_action = Action(**{k: v for k, v in previous["action"].items() if k in Action.__dataclass_fields__})
        except Exception:  # noqa: BLE001
            return False
        cur_key = self._action_guard_key(action)
        prev_key = self._action_guard_key(prev_action)
        if cur_key[0] != prev_key[0]:
            return False
        if cur_key[0] in {"click", "double_click", "right_click", "move"}:
            try:
                return abs(int(cur_key[1]) - int(prev_key[1])) <= 3 and abs(int(cur_key[2]) - int(prev_key[2])) <= 3
            except (TypeError, ValueError):
                return False
        return cur_key == prev_key

    async def _handle_plan(
        self,
        session: SessionInfo,
        ctx: PlanContext | None,
        plan: ParsedPlan,
        *,
        norm_action: dict[str, Any] | None = None,
        gateway_action_id: str | None = None,
        gateway_turn_id: str | None = None,
        emit_thought_message: bool = True,
        new_document_guard: Callable[[], bool] | None = None,
    ) -> str:
        # A single model response or gateway turn can contain multiple plans.
        if self._interrupted(session) or session.step >= self.settings.max_steps:
            return "replan"
        if self.settings.vision_only and ctx is not None and session.step >= ctx.step:
            return "replan"
        action = session.scope.propose(plan.action, self.runtime.size)
        flash = ctx.flash if ctx else None
        preview_only = action is not plan.action
        if preview_only:
            # A provider's original wire coordinates and action type no longer apply.
            norm_action = None
        # Only the pre-preset realtime protocols retain their documented batch
        # contract. The two A presets and native B require re-observation.
        legacy_batch = self._gateway_turns is not None and self._gateway_turns.plan.profile in {
            "realtime", "local-realtime",
        }
        if (self._turn is not None and self._turn.sent_input and not legacy_batch
                and (session.scope.review_only or action.type in GUIDE_BLOCKED_INPUTS)
                and self.settings.policy != "guide"):
            # A second real input based on the same frame may target the wrong
            # app. Discard the rest of the batch and ask with fresh evidence.
            await self._emit("reobserve", {"reason": "input_already_sent", "obs_seq": self._turn.obs_seq})
            return "replan"
        canonical_action = norm_action
        if canonical_action is None:
            try:
                canonical_action = action_pixel_to_norm1000(action, *self.runtime.size)
            except Exception:  # noqa: BLE001
                canonical_action = action.to_dict()

        turn = self._turn
        if turn is not None and not session.first_proposal:
            session.first_proposal = plan.action.type
            await self._emit("model_proposal", {
                "planner": session.planner, "kind": session.first_proposal, "step": session.step + 1,
            })
            if self._interrupted(session):
                return "replan"
        pending_control = session.pending_control_retry
        session.step += 1
        step_no = session.step
        async def refuse(code: str, detail: str, *, cause: str = "") -> str:
            if flash:
                flash.metrics["rejection"] = code
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                ok=False, blocked=True, denied=True, detail=detail,
            )
            await self._emit("safety", {
                "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                "describe": action.describe(), "decision": "block", "category": "task_scope", "reason": detail,
            })
            await self._emit("error", {"code": code, "message": detail, **({"cause": cause} if cause else {})})
            return "error"

        if pending_control and action.type not in {pending_control.kind, "ask"}:
            return await refuse("control_changed" if pending_control.cause else "control_conflict",
                                "The new proposal did not resolve the rejected target. No input sent.",
                                cause=pending_control.cause or pending_control.reason)
        if session.scope.review_only and action.type not in {"ask", "done"}:
            if not session.scope.literal:
                return await refuse("annotation_cancelled", "The user withdrew the annotation request.")
            return await refuse("input_already_sent", "The requested text was already sent. Check the result before retrying.")
        if session.source == "voice" and session.scope.conflicts_with_spoken_launch(
            session.latest_guidance or session.task, action
        ):
            return await refuse("spoken_launch_mismatch",
                                "The proposed text differs from the spoken launch target. Check the transcript.")
        directions = session.directions
        if conflict := directions.conflict(action, arrows_only=session.scope.arrows_only):
            if self._turn is None or directions.corrected:
                return await refuse("direction_conflict", conflict)
            directions.corrected = True
            session.history.append({"step": step_no, "kind": "denied", "ok": False, "detail": conflict})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                ok=False, blocked=True, denied=True, detail=conflict,
            )
            await self._emit("reobserve", {"reason": "direction_conflict", "step": step_no, "detail": conflict})
            return "replan"
        if action.type == "done" and session.scope.single_location:
            # A delivered preview already terminates the turn. A bare 'done'
            # here necessarily means we never received the requested marker.
            return await refuse("missing_annotation", "The model finished without indicating the requested target.")
        controls = getattr(self.runtime, "controls", None)
        editor = session.scope.editor if controls and self.settings.policy != "guide" else ""
        if editor and action.type == "done" and not session.scope.review_only and not session.scope.activation_only:
            return await refuse("entry_not_sent", "The requested text was never sent. Check the editor before retrying.")

        if emit_thought_message:
            if plan.thought:
                await self._emit("thought", {"step": step_no, "text": plan.thought})
            if plan.message:
                await self._emit("message", {"step": step_no, "text": plan.message})
        if self._interrupted(session):
            return "replan"

        snapshot = turn.controls if turn else None
        if self.runtime.input_obscured(action, ctx.screen if ctx else None):
            return await refuse("client_obscured", "Move the floating controller away from the requested target.")
        # A second click can minimize the window that the first click just
        # activated. A surface-specific user request needs only one dispatch,
        # even when only pixels are available to the planner.
        one_icon = self.runtime.mode == "real" and session.scope.taskbar_click
        click_target = session.scope.click_target if snapshot is not None or one_icon else ""
        if click_target and action.type == "done":
            return await refuse("click_not_sent", "The model ended the task without sending the requested click.")
        if click_target and action.type in GUIDE_BLOCKED_INPUTS and action.type != "click":
            return await refuse("click_scope", "The request was for a single click.")
        if editor and snapshot and session.scope.activation_only and action.type == "done":
            return await refuse("editor_not_activated", "The requested taskbar button was never activated.")
        window = turn.window_id if turn else (controls.foreground() if controls else None)
        if directions.window and window != directions.window and action.type in GUIDE_BLOCKED_INPUTS:
            return await refuse("direction_target_changed", "The destination changed during the key sequence.")
        if session.editor_window and window != session.editor_window and action.type in GUIDE_BLOCKED_INPUTS:
            return await refuse("entry_target_mismatch", "The editor window changed. Check the destination.")
        entering = action.type == "type"
        launching = session.scope.expects_editor(action)
        taskbar_editor = (
            editor if session.scope.taskbar_editor and snapshot is not None
            and not session.editor_window and action.type in GUIDE_BLOCKED_INPUTS else ""
        )
        if taskbar_editor and action.type != "click":
            return await refuse("taskbar_target", "Expected a click on the requested editor's taskbar button.")
        if (turn and turn.context.metadata.get("entry_stage") == "literal"
                and action.type in GUIDE_BLOCKED_INPUTS and not entering):
            return await refuse("entry_target_mismatch", "Expected text in the active document.")
        key = (action.keys or "").casefold().replace(" ", "") if action.type == "key" else ""
        if new_document_guard is not None:
            if turn is not None or key != "ctrl+n" or not new_document_guard():
                return await self._protected_stop()
        elif action.type in GUIDE_BLOCKED_INPUTS:
            if self.settings_in_front():
                return await self._protected_stop()
            if session.new_document_title and (
                not entering or self._safe_foreground_window_title() != session.new_document_title
            ):
                return await refuse("entry_target_mismatch", "Expected text in the new untitled document.")
        role = ""
        wait_for_launch = False
        if editor and (entering or launching or key):
            role = self.runtime.editor_window_role(window, editor)
            if entering and not session.scope.matches_entry(
                action.text or "", role, pinned=session.editor_window is not None,
            ):
                return await refuse("entry_target_mismatch", "Cannot verify the intended text destination. "
                                    "Focus the requested editor and check the text before retrying.")
            wait_for_launch = (launching and role != "editor") or (key in {"enter", "return"} and role == "search")
        search_query = entering and role == "search"
        if search_query and session.search_query_sent:
            return await refuse("search_query_sent", "The search query was already sent. Check the results.")
        if session.search_retry_window and action.type in GUIDE_BLOCKED_INPUTS and (
            not search_query or window != session.search_retry_window
        ):
            return await refuse("search_conflict", "Search needs a matching application name in the original window.")

        async def retry_search() -> str:
            # One fresh model proposal, never a client-generated replacement input.
            if (not turn or not snapshot or role != "search" or session.search_query_sent
                    or session.search_retry_window or window != controls.foreground()):
                return await refuse("search_conflict", "Cannot identify a unique application in Windows Search.")
            session.search_retry_window = window
            detail = ("No input sent. If the Windows search box is visible and empty, type only the "
                      "requested application name. Otherwise ask the user. Do not click a suggestion.")
            session.history.append({"step": step_no, "kind": "denied", "action": action.to_dict(),
                                    "ok": False, "detail": detail})
            await self._report_gateway_result(gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                                              ok=False, denied=True, blocked=True, detail=detail)
            await self._emit("reobserve", {"reason": "search_conflict", "obs_seq": turn.obs_seq})
            return "replan"

        if role == "search" and key and key not in {"enter", "return", "esc", "escape", "tab", "up", "down"}:
            return await retry_search()
        if editor and key in {"ctrl+n", "ctrl+shift+n", "ctrl+v", "ctrl+o", "ctrl+s"} and role != "editor":
            return await refuse("entry_target_mismatch", "The requested editor is not in front.")
        entry_focus = None
        if (entering and role == "editor" and controls.keyboard_focus
                and (not self._gateway_turns or self._gateway_turns.mode == "step")):
            assisted = self.settings.grounding_anchor and not self.settings.vision_only
            entry_focus = turn.editor_focus if turn else await controls.editor_focus(window, assisted=assisted)
            if self._interrupted(session):
                return "replan"
            if not entry_focus:
                return await refuse("entry_focus", "Cannot confirm an editable destination. "
                                    "Focus the document at an empty insertion point and retry.")
        target = None
        requested_click = click_target if action.type == "click" else ""
        # A request for one click is a dispatch limit. It need not be the
        # literal accessible name of a control ("the first result").
        named_click = bool(requested_click and session.scope.exact_click)

        async def retry_control(reason: str, *, cause: str = "", manual: bool = False,
                                reconfirm: bool = False) -> str | None:
            # Only retry a rejected proposal. Never recover by executing a stored action.
            if (reason not in FEEDBACK or not turn or turn.sent_input or not snapshot or snapshot.taskbar
                    or action.type not in {"click", "annotate"} or editor or directions.next_key
                    or session.scope.review_only or session.scope.arrows_only or self.settings.vision_only
                    or (session.control_retry is not None and not manual) or step_no >= self.settings.max_steps
                    or self._interrupted(session) or self.settings_in_front()
                    or snapshot.window != turn.window_id or snapshot.window != self._foreground_id()
                    or snapshot.size != self.runtime.size or snapshot.size != turn.context.screen_size
                    or (turn.window and turn.window != self._safe_foreground_window_title())):
                return None
            if self._watch_mouse() and self._detect_mouse_takeover(self._cursor_baseline) is not None:
                return "takeover"
            detail = "No input sent. " + FEEDBACK[reason]
            if flash:
                flash.metrics["rejection"] = cause or reason
            session.history.append({"step": step_no, "kind": "denied", "ok": False, "detail": detail})
            session.control_retry = ControlRetry(
                step_no, session.revision, snapshot.window, turn.window, snapshot.size, action.type, reason, cause,
                (target.role, target.name) if target is not None else None, reconfirm,
            )
            self._pending_frame = self._prev_frame = None
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                ok=False, denied=True, blocked=True, detail=detail,
            )
            await self._emit("reobserve", {
                "reason": "control_retry", "feedback": reason, "step": step_no, "obs_seq": turn.obs_seq,
            })
            return "replan"

        numbered = flash is not None and flash.selected is not None
        if numbered and requested_click:
            # A number selects a specific control, with no independent visual
            # coordinates. Do not use it to substitute a different named target.
            named_click = True
        if numbered and (not turn or turn.context is not ctx or not snapshot or not controls
                         or self.settings.vision_only or not self._can_share_controls()
                         or not self.settings.grounding_anchor or not self.settings.flash_desktop
                         or turn.revision != session.revision or snapshot.status != "ready"
                         or snapshot.window != turn.window_id or snapshot.size != self.runtime.size):
            return await refuse("control_changed", "The numbered target no longer has a matching observation.")
        if snapshot is not None:
            original = action
            try:
                if (action.type == "click" and not one_icon and snapshot.status == "partial"
                        and (named_click or snapshot.at(action.x, action.y))):
                    raise TargetConflict("The control observation was incomplete.", feedback="partial")
                if requested_click and not named_click and snapshot.status == "ready":
                    # A real match for the user's words can contradict the
                    # proposed point. Never invent a match from a description.
                    candidates = snapshot.named(requested_click)
                    if candidates:
                        hit = snapshot.at(action.x, action.y)
                        if hit and hit not in candidates:
                            raise TargetConflict("The requested control is elsewhere.", feedback="mismatch")
                        named_click = not hit
                snapshot, action, target = await controls.bind(
                    snapshot, replace(action, label=requested_click) if named_click else action,
                    single_location=session.scope.single_location,
                    taskbar_editor=taskbar_editor,
                    allow_hit=not (named_click or editor),
                )
                if numbered:
                    # A number selects only the original hit. Named-click and editor restrictions
                    # still apply. Never turn an unverified ID into a pixel-only action.
                    role_name, x, y = flash.targets[flash.selected]
                    hit = snapshot.at(x, y)
                    if (snapshot is not turn.controls or not hit or not hit.enabled or hit.role != role_name
                            or hit.center != (x, y) or (action.x, action.y) != (x, y)
                            or (action.type == "click" and target != hit)
                            or action.type not in ("click", "annotate")):
                        raise TargetConflict("The numbered target could not be verified.", feedback="mismatch")
                    target = hit
                if named_click and target is None:
                    # Never treat an unmatched user label as evidence from the screen.
                    action = original
            except TargetConflict as exc:
                if isinstance(exc, AmbiguousTarget) and launching and role == "search":
                    return await retry_search()
                if (exc.feedback == "choose_browser" and one_icon and requested_click
                        and step_no < self.settings.max_steps and not self._interrupted(session)):
                    detail = "No click sent. The user must identify the taskbar button."
                    session.history.append({"step": step_no, "kind": "denied", "ok": False, "detail": detail})
                    await self._report_gateway_result(
                        gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                        ok=False, denied=True, blocked=True, detail=detail,
                    )
                    if self._interrupted(session):
                        return "replan"
                    session.clarifying_target = True
                    try:
                        if not await self._ask_user(session, "任务栏里有多个浏览器。要点开哪一个？请说浏览器名称。"):
                            return "stopped"
                    finally:
                        session.clarifying_target = False
                    return "replan"
                if outcome := await retry_control(exc.feedback):
                    return outcome
                return await refuse("control_conflict", str(exc), cause=exc.feedback or "unavailable")
            if pending_control and action.type != "ask":
                if (snapshot.taskbar and not (one_icon and target)) or (pending_control.expected and (
                        not target or (target.role, target.name) != pending_control.expected)):
                    return await refuse("control_changed", "The previous target could not be reacquired.",
                                        cause=pending_control.cause)
                pixel_refresh = (pending_control.cause == "pixels_changed" and not pending_control.expected
                                 and snapshot.status in {"ready", "empty"} and not snapshot.taskbar)
                if action.type == "click" and not target and not named_click and not pixel_refresh:
                    return await refuse("control_conflict", "The fresh observation did not verify a unique control.",
                                        cause="unresolved")
            if taskbar_editor:
                if not target or not snapshot.taskbar:
                    return await refuse("taskbar_target", "The requested editor could not be verified.")
                wait_for_launch = True
            elif session.scope.taskbar_editor and session.editor_window and snapshot.taskbar and action.type == "click":
                return await refuse("taskbar_target", "The requested editor is already active.")
            if self._interrupted(session):
                return "replan"
            if target is not None:
                canonical_action = action_pixel_to_norm1000(action, *snapshot.size)
                if flash:
                    flash.metrics["binding"] = "number" if numbered else "control"
                await self._emit("grounding", {
                    "step": step_no, "source": "windows_uia", "role": target.role,
                    "surface": "taskbar" if snapshot.taskbar else "foreground",
                    "original": [original.x, original.y], "refined": [action.x, action.y],
                })
                if self._interrupted(session):
                    return "replan"

        if self._repeated_live_click(turn, action):
            detail = "Stopped a repeated click on an unchanged target. Check the screen before retrying."
            await self._emit("loop_guard", {"step": step_no, "action": action.to_dict(), "reason": detail})
            return await refuse("repeated_click", detail)

        intentional_repeat = (action.type == "key" and directions.index > 0
                              and key == directions.next_key == directions.keys[directions.index - 1])
        if not intentional_repeat and self._blocked_repeat_after_unchanged(session, action):
            detail = "Blocked repeated identical action: the previous action left the screen unchanged (loop guard)."
            session.history.append(
                {
                    "step": step_no,
                    "kind": "denied",
                    "action": action.to_dict(),
                    "describe": action.describe(),
                    "ok": False,
                    "detail": detail,
                }
            )
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=False,
                detail=detail,
                denied=True,
            )
            await self._emit("loop_guard", {"step": step_no, "action": action.to_dict(), "reason": detail})
            await self._emit(
                "action",
                {
                    "step": step_no,
                    "action": action.to_dict(),
                    "norm_action": canonical_action,
                    "describe": action.describe(),
                    "ok": False,
                    "blocked": True,
                    "loop_guard": True,
                    "detail": detail,
                    "thought": plan.thought,
                    "message": plan.message,
                },
            )
            return "replan"

        if action.type == "done":
            summary = action.text or plan.message or "Task complete."
            if outcome := await self._finish_usage(session, ctx):
                return outcome
            session.history.append(
                {"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": summary}
            )
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail=summary,
            )
            if self._recorder is not None:
                await asyncio.to_thread(
                    self._recorder.record_step,
                    step=step_no,
                    frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                    frame_rel=self._last_frame_rel,
                    prev_frame_rel=self._prev_frame_rel,
                    action_norm1000=canonical_action,
                    thought=plan.thought,
                    message=plan.message,
                    ok=True,
                    detail=summary,
                )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": True, "detail": summary, "thought": plan.thought, "message": plan.message})
            if self._interrupted(session):
                return "replan"
            await self._emit("done", {"step": step_no, "session_id": session.id, "text": summary})
            return "done"

        if action.type == "ask":
            if self._gateway_turns:
                self._gateway_turns.stream_enabled.clear()
            question = action.text or "The agent needs more information to continue."
            session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": "Waiting for user reply."})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail="Waiting for user reply.",
            )
            if self._interrupted(session):
                return "replan"
            if not await self._ask_user(session, question):
                return "stopped"
            return "replan"

        if action.type == "noop":
            detail = action.text or "No-op"
            session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": detail})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail=detail,
            )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": True, "detail": detail, "thought": plan.thought, "message": plan.message})
            return "continue"

        # ---- Precision grounding refinement (anchor + optional zoom grounder)
        grounder = self._get_grounder()
        local_holo = grounder.base_url == "local://holo"
        skip_locator = local_holo and (one_icon or (flash and not flash.refine))
        disputed_point = False
        if target is None and not skip_locator and ((grounder.anchor_enabled and not controls) or grounder.has_visual_grounder):
            try:
                rt_meta = None if self.settings.vision_only or controls else self.runtime.metadata()
            except Exception:  # noqa: BLE001
                rt_meta = None
            if isinstance(rt_meta, dict) and grounder.anchor_enabled:
                try:
                    elements = self.runtime.ui_elements() if hasattr(self.runtime, "ui_elements") else []
                except Exception:  # noqa: BLE001
                    elements = []
                if elements and not rt_meta.get("elements"):
                    rt_meta = {**rt_meta, "elements": elements}
            ref_screen = ctx.screen if (ctx is not None and ctx.screen is not None) else self._prev_frame
            refinement_start = time.perf_counter()
            ref = await grounder.refine(
                action,
                screen=ref_screen,
                screen_size=self.runtime.size,
                runtime_metadata=rt_meta,
                first_click_task=session.task if step_no == 1 and not session.revision and not session.history else "",
            )
            if flash and action.type in {"click", "annotate", "right_click", "double_click"}:
                flash.metrics["refinement_ms"] = elapsed(refinement_start)
                flash.metrics["refinement"] = ref.source if ref.refined else "unchanged"
                if local_holo and self.holo_worker:
                    flash.metrics["holo_state"] = self.holo_worker.state
                if ref.refined and not flash.view.contains(ref.action.x, ref.action.y):
                    return await refuse("control_conflict", "The refined point left the observed image.", cause="outside_view")
                if ref.refined and self._repeated_live_click(turn, ref.action):
                    return await refuse("repeated_click", "The refined point repeats an unchanged target.")
            if (ref.refined and local_holo and self.runtime.mode == "real"
                    and action.type in {"click", "right_click", "double_click"}
                    and action.x is not None and action.y is not None):
                # A locator can improve the center of a nearby target. A jump
                # across the desktop requires review of the original proposal.
                width, height = flash.view.size if flash else self.runtime.size
                disputed_point = (abs(ref.action.x - action.x) > width * .10
                                  or abs(ref.action.y - action.y) > height * .10)
            if disputed_point:
                if flash:
                    flash.metrics["refinement"] = "distance_rejected"
                await self._emit("grounding_rejected", {
                    "step": step_no, "source": ref.source, "reason": "distance",
                })
            elif ref.refined:
                action = ref.action
                try:
                    canonical_action = action_pixel_to_norm1000(action, *self.runtime.size)
                except Exception:  # noqa: BLE001
                    canonical_action = action.to_dict()
                await self._emit(
                    "grounding",
                    {
                        "step": step_no,
                        "source": ref.source,
                        "original": list(ref.original_xy) if ref.original_xy else None,
                        "refined": list(ref.refined_xy) if ref.refined_xy else None,
                        "crop_box": list(ref.crop_box) if ref.crop_box else None,
                    },
                )

        # ---- Safety review ------------------------------------------------
        if self.runtime.input_obscured(action, ctx.screen if ctx else None):
            return await refuse("client_obscured", "The refined point is covered by the floating controller.")
        if (flash and action.x is not None and action.y is not None
                and not flash.view.contains(action.x, action.y)):
            return await refuse("control_conflict", "The bound point left the observed image.", cause="outside_view")
        point_ctx = None
        if snapshot is not None and action.x is not None and action.y is not None:
            hit = target or snapshot.at(action.x, action.y)
            if hit:
                if not hit.enabled and action.type in {"click", "double_click", "right_click"}:
                    return await refuse("control_conflict", "The final point lies on a disabled control.", cause="disabled")
                point_ctx = f"{hit.name} ({hit.role})"
            # User wording can raise the risk even on a canvas with no UIA
            # hit. Never convert that wording into evidence of a control.
            if requested_click:
                point_ctx = " ".join(filter(None, (point_ctx, requested_click)))
        elif not controls and action.x is not None and action.y is not None:
            try:
                point_ctx = self.runtime.describe_point(action.x, action.y)
            except Exception:  # noqa: BLE001
                point_ctx = None
        if self._interrupted(session):
            return "replan"
        if session.scope.conflicts_with_selection(action, point_ctx):
            return await refuse("selection_scope", "This action exceeds a selection request. Check the current selection.")
        assert self._safety is not None
        active_window = None
        try:
            active_window = self.runtime.metadata().get("active_window")
        except Exception:  # noqa: BLE001
            active_window = None
        if new_document_guard is not None or client_settings_visible(str(active_window or "")):
            active_window = None
        safety_started = time.perf_counter()
        verdict, trace = await self._safety.assess(
            action,
            task=session.task,
            point_context=point_ctx,
            screen_size=self.runtime.size,
            recent_history=self._planner_history(session.history[-6:]),
            active_window=active_window,
            local_point=snapshot is not None,
        )
        if (session.spoken and self.runtime.mode == "real" and action.type in GUIDE_BLOCKED_INPUTS
                and verdict.decision == "allow"):
            verdict = Verdict("confirm", "native_speech",
                              "Check the proposed input. Native audio has no independent transcript.")
        if named_click and snapshot is not None and self.runtime.mode == "real" and target is None and verdict.decision == "allow":
            verdict = Verdict("confirm", "unverified_target",
                              "The named control could not be verified. Check the proposed point before clicking.")
        if disputed_point and verdict.decision == "allow":
            verdict = Verdict("confirm", "visual_disagreement",
                              "The locator suggested a distant point. Check the original target before clicking.")
        if pending_control and pending_control.reconfirm and verdict.decision == "allow":
            verdict = Verdict("confirm", "replaced_target", "The target changed. Check the new proposal separately.")
        if new_document_guard is not None and verdict.decision != "block":
            verdict = Verdict("confirm", "protected_document",
                              "OpenSkydive settings are visible. Press Ctrl+N in the selected editor to "
                              "request a new blank document before continuing? No text will be sent to settings.")
        if flash:
            flash.metrics.update(safety=verdict.decision, safety_ms=elapsed(safety_started))
        safety_summary = {
            "decision": verdict.decision,
            "category": verdict.category,
            "reason": verdict.reason,
        }
        await self._emit(
            "safety",
            {
                "step": step_no,
                "action": action.to_dict(),
                "norm_action": canonical_action,
                "describe": action.describe(),
                "decision": verdict.decision,
                "category": verdict.category,
                "reason": verdict.reason,
                "tiers": trace,
            },
        )
        if self._interrupted(session):
            return "replan"
        if verdict.decision == "block":
            detail = f"Blocked by the safety layer: {verdict.reason}"
            session.history.append({"step": step_no, "kind": "denied", "action": action.to_dict(), "describe": action.describe(), "ok": False, "detail": detail})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=False,
                detail=detail,
                blocked=True,
                denied=True,
            )
            if self._recorder is not None:
                await asyncio.to_thread(
                    self._recorder.record_step,
                    step=step_no,
                    frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                    frame_rel=self._last_frame_rel,
                    prev_frame_rel=self._prev_frame_rel,
                    action_norm1000=canonical_action,
                    thought=plan.thought,
                    message=plan.message,
                    ok=False,
                    detail=detail,
                    safety=safety_summary,
                )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": False, "blocked": True, "detail": detail, "thought": plan.thought, "message": plan.message})
            return "stopped" if directions.next_key or pending_control else "safety_denied"

        if verdict.decision == "confirm":
            if self._gateway_turns:
                self._gateway_turns.stream_enabled.clear()
            confirmation_started = time.perf_counter()
            answer = await self._ask_confirmation(session, step_no, action, verdict, plan, trace)
            if flash:
                flash.metrics["confirmation_ms"] = elapsed(confirmation_started)
            if answer is None:
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id,
                    gateway_action_id=gateway_action_id,
                    ok=False,
                    detail="Session stopped while awaiting confirmation.",
                    denied=True,
                )
                return "stopped"
            approved = answer is True
            alternative = answer if isinstance(answer, str) else ""
            await self._emit(
                "confirm_result",
                {"step": step_no, "request_id": self._last_confirm_id, "approved": approved,
                 **({"alternative": alternative} if alternative else {}),
                 "superseded": self._interrupted(session), "action": action.to_dict(), "describe": action.describe()},
            )
            if self._interrupted(session):
                return "replan"
            if alternative == "reobserve":
                if outcome := await retry_control("unverified", manual=True):
                    return outcome
                return await refuse("control_changed", "Cannot refresh the target in the original window.")
            if alternative in {"point", "clarify"}:
                detail = "No input sent. The user requested a marker." if alternative == "point" else (
                    "No input sent. The user will clarify the target."
                )
                session.history.append({"step": step_no, "kind": "denied", "ok": False, "detail": detail})
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                    ok=False, denied=True, detail=detail,
                )
                if self._interrupted(session):
                    return "replan"
                if alternative == "point":
                    session.scope = TaskScope(read_only=True, single_location=True)
                    self._advance_revision(session)
                    session.corrections.append(f"Mark the location of “{requested_click}” only. Do not click.")
                    self._interrupt_turn()
                else:
                    session.clarifying_target = True
                    try:
                        if not await self._ask_user(session, "请输入要单击的控件完整名称。仅核对这一个目标。"):
                            return "stopped"
                    finally:
                        session.clarifying_target = False
                return "replan"
            if not approved:
                detail = "User denied this action."
                session.history.append({"step": step_no, "kind": "denied", "action": action.to_dict(), "describe": action.describe(), "ok": False, "detail": detail})
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id,
                    gateway_action_id=gateway_action_id,
                    ok=False,
                    detail=detail,
                    denied=True,
                )
                if self._recorder is not None:
                    await asyncio.to_thread(
                        self._recorder.record_step,
                        step=step_no,
                        frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                        frame_rel=self._last_frame_rel,
                        prev_frame_rel=self._prev_frame_rel,
                        action_norm1000=canonical_action,
                        thought=plan.thought,
                        message=plan.message,
                        ok=False,
                        detail=detail,
                        safety=safety_summary,
                    )
                await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": False, "denied": True, "detail": detail, "thought": plan.thought, "message": plan.message})
                if directions.next_key or requested_click or target is not None or pending_control:
                    return "stopped"
                return "safety_denied"

        # Live video can change under a pinned proposal. Validate the target
        # again before drawing an overlay or dispatching input.
        change_reason = ""
        live = isinstance(self._gateway_turns, ContinuousTurns)
        rt_gateway = self._gateway_turns is not None and self._gateway_turns.mode == "realtime"
        if live and self._suspend_capture():
            return await refuse("protected_screen", "The active screen is protected.")
        located_preview = (live or flash is not None) and action.type == "annotate" and action.x is not None and action.y is not None
        recheck_pixels = (
            turn is not None
            and self.runtime.mode == "real"
            and (
                verdict.decision == "confirm"
                or live
                or rt_gateway
                or flash is not None
                or (
                    not turn.sent_input
                    and target is None
                    and (self.settings.vision_only or snapshot is None or action.type in {"drag", "scroll"})
                )
            )
        )
        if recheck_pixels and (
            action.type in {"click", "double_click", "right_click", "drag", "move", "scroll"}
            or located_preview
        ):
            try:
                if not turn.same_pointer_target(action, await self.runtime.capture()):
                    change_reason = "pixels_changed"
            except Exception:
                change_reason = "capture_failed"
            if self._interrupted(session):
                return "replan"
        elif (
            turn is not None
            and self.runtime.mode == "real"
            and action.type == "type"
            and not turn.sent_input
            and entry_focus is None
            and turn.focus_id is None
            and (verdict.decision == "confirm" or live or rt_gateway or flash is not None)
        ):
            try:
                if not turn.same_typing_surface(await self.runtime.capture()):
                    change_reason = "pixels_changed"
            except Exception:
                change_reason = "capture_failed"
            if self._interrupted(session):
                return "replan"

        if target is not None and not change_reason:
            if not await controls.verify(snapshot, target):
                change_reason = "control_mismatch"
            if self._interrupted(session):
                return "replan"
        app_state_drifted = False
        if turn and turn.app_state is not None and not turn.sent_input:
            try:
                rt_meta = self.runtime.metadata()
                app_state_drifted = (rt_meta.get("active_app"), rt_meta.get("focus")) != turn.app_state
            except Exception:  # noqa: BLE001
                app_state_drifted = False
        if turn and turn.window_id is not None and (action.type in GUIDE_BLOCKED_INPUTS or action.type == "annotate"):
            fg_now = self._foreground_id()
            if not change_reason:
                if turn.window_id != fg_now:
                    change_reason = "foreground_changed"
                elif app_state_drifted:
                    change_reason = "foreground_changed"
                elif not self._view_current(ctx) or (
                    not turn.sent_input
                    and turn.window_bounds is not None
                    and turn.window_bounds != self._foreground_bounds()
                ):
                    change_reason = "window_moved"
                elif turn.context.screen_size != self.runtime.size:
                    change_reason = "display_changed"
                elif (
                    not turn.sent_input
                    and turn.focus_id is not None
                    and controls
                    and controls.keyboard_focus
                    and action.type in {"type", "key"}
                    and entry_focus is None
                    and controls.keyboard_focus(fg_now) != turn.focus_id
                ):
                    change_reason = "focus_changed"
            if change_reason:
                if change_reason in {"control_mismatch", "pixels_changed"}:
                    if outcome := await retry_control("changed", cause=change_reason,
                                                      reconfirm=verdict.decision == "confirm"):
                        return outcome
                detail = {
                    "pixels_changed": "The area under the pointer changed during confirmation.",
                    "capture_failed": "The target could not be captured again after confirmation.",
                    "control_mismatch": "Windows could not verify the same control at this point.",
                    "foreground_changed": "The foreground window changed before dispatch.",
                    "display_changed": "The display size changed before dispatch.",
                    "window_moved": "The observed window moved or resized before dispatch.",
                    "focus_changed": "The focused input target changed before dispatch.",
                }[change_reason]
                refuse_code = "entry_focus_changed" if change_reason == "focus_changed" and action.type == "type" else "control_changed"
                return await refuse(refuse_code, detail + " Check the target and retry.", cause=change_reason)
        elif (
            turn
            and turn.window_id is None
            and not change_reason
            and (action.type in GUIDE_BLOCKED_INPUTS or action.type == "annotate")
        ):
            if app_state_drifted:
                change_reason = "foreground_changed"
            elif not self._view_current(ctx) or (
                not turn.sent_input
                and turn.window_bounds is not None
                and turn.window_bounds != self._foreground_bounds()
            ):
                change_reason = "window_moved"
            elif turn.context.screen_size != self.runtime.size:
                change_reason = "display_changed"

        if located_preview and turn and (change_reason or turn.context.screen_size != self.runtime.size
                or (turn.window and turn.window != self._safe_foreground_window_title())):
            return await refuse("target_changed", "The preview target changed. Check the screen before retrying.")
        # ---- Auto-derived overlay -----------------------------------------
        if not change_reason:
            await self._emit_auto_overlay(step_no, action, canonical_action)
        if self._interrupted(session):
            return "replan"
        if entry_focus:
            current_focus = await controls.editor_focus(window, assisted=assisted)
            if self._interrupted(session):
                return "replan"
            if current_focus != entry_focus:
                return await refuse("entry_focus_changed", "The field or insertion point changed before typing.")
        if turn is not None and action.type in GUIDE_BLOCKED_INPUTS:
            if self.settings.takeover_guard and self.runtime.mode == "real" and self._detect_mouse_takeover(self._cursor_baseline) is not None:
                return "takeover"
            if (change_reason or turn.context.screen_size != self.runtime.size
                    or not self._view_current(ctx)
                    or (turn.window_id is not None and turn.window_id != self._foreground_id())
                    or (target is not None and not controls.current(snapshot, target))
                    or (turn.window and turn.window != self._safe_foreground_window_title())):
                # The overlay or event listeners can invalidate a control after
                # the first check. Keep this failure within the same retry limit.
                if snapshot is not None and (target is not None or requested_click or pending_control):
                    if outcome := await retry_control("changed", cause="control_mismatch",
                                                      reconfirm=verdict.decision == "confirm"):
                        return outcome
                    return await refuse("control_changed", "The target changed immediately before dispatch.",
                                        cause="control_mismatch")
                await self._emit("reobserve", {"reason": "target_changed", "obs_seq": turn.obs_seq})
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                    ok=False, denied=True, detail="Target changed before dispatch.",
                )
                return "replan"

        # ---- Foreground Focus Guard (Route A) -----------------------------
        # Block stray typing/editing keys into OpenSkydive's own console window (plus
        # any user-configured extra keywords in settings.focus_guard_windows), while
        # always allowing OS-level app-launch and window-switch hotkeys (Win/Meta, Alt+Tab, etc.).
        focus_blocked_detail: str | None = None
        if new_document_guard is not None:
            if not new_document_guard():
                return await self._protected_stop()
        elif (
            self.settings.focus_guard
            and self.runtime.mode == "real"
            and action.type in {"type", "key"}
        ):
            is_system_nav_key = False
            if action.type == "key":
                tokens = [
                    tok.strip().lower()
                    for tok in (action.keys or "").replace(" ", "+").split("+")
                    if tok.strip()
                ]
                sys_mods = {"win", "meta", "super", "cmd", "command"}
                if tokens and (
                    tokens[0] in sys_mods
                    or all(tok in sys_mods for tok in tokens)
                    or (set(tokens) in ({"alt", "tab"}, {"alt", "shift", "tab"}, {"ctrl", "alt", "tab"}))
                ):
                    is_system_nav_key = True
            if not is_system_nav_key:
                # A browser tab or folder can contain the project name without
                # belonging to the desktop client. Task text grants no exception.
                title, owned = self.runtime.capture_foreground()
                if capture_block_reason(title, owned, self.settings.focus_guard_windows):
                    focus_blocked_detail = (
                        f"Focus guard blocked {action.type} into a protected window. "
                        "Focus the target application before retrying."
                    )

        # ---- Execute ------------------------------------------------------
        if isinstance(self._gateway_turns, ContinuousTurns):
            # A media error or disconnect may arrive during human confirmation.
            self._gateway_turns.check()
        if self.runtime.input_obscured(action):
            return await refuse("client_obscured", "The floating controller moved over the target. No input sent.")
        native = (not live and target is not None and not snapshot.taskbar and target.pattern and action.type == "click"
                  and self.settings.windows_uia_actions and not self.settings.vision_only
                  and self.settings.policy != "guide" and not session.scope.read_only)
        started = time.perf_counter()
        if flash:
            flash.metrics["before_execute_ms"] = elapsed(flash.started)
        if focus_blocked_detail is not None:
            result = ActionResult(ok=False, detail=focus_blocked_detail)
        elif action.type == "wait":
            wait_ms = action.duration_ms if action.duration_ms is not None else 500
            cancelled = await self.runtime.sleep_interruptible(wait_ms, lambda: self._interrupted(session))
            result = ActionResult(ok=not cancelled, detail="Waited." if not cancelled else "Interrupted while waiting.", cancelled=cancelled)
        else:
            prior_sent_input = bool(turn and turn.sent_input)
            try:
                if action.type in GUIDE_BLOCKED_INPUTS:
                    if turn is not None:
                        turn.sent_input = True
                    if search_query:
                        session.search_query_sent = True
                        session.search_retry_window = None
                    else:
                        session.scope = session.scope.after_dispatch(action)
                use_takeover_abort = (
                    self.settings.takeover_guard
                    and self.runtime.mode == "real"
                    and bool(getattr(self.runtime, "supports_takeover_abort", False))
                )
                if native:
                    def allowed() -> bool:
                        return (self._turn is turn and not self._interrupted(session)
                                and self._view_current(ctx)
                                and not self.runtime.input_obscured(action)
                                and self.runtime.size == snapshot.size
                                and (not self.settings.takeover_guard
                                     or self._detect_mouse_takeover(self._cursor_baseline) is None))
                    result = await controls.activate(snapshot, target, allowed)
                elif controls and window and action.type in {"type", "key"}:
                    # A first keystroke may change an untitled tab's caption.
                    expected_title = session.new_document_title

                    def keyboard_valid() -> bool:
                        nonlocal expected_title
                        if expected_title and self._safe_foreground_window_title() != expected_title:
                            return False
                        expected_title = ""
                        return (all(window) and self._turn is turn and not self._interrupted(session)
                                and controls.foreground() == window
                                and (new_document_guard() if new_document_guard else not self.settings_in_front())
                                and (entry_focus is None or controls.same_focus(window, entry_focus))
                                and (
                                    prior_sent_input
                                    or turn is None
                                    or turn.focus_id is None
                                    or not controls.keyboard_focus
                                    or controls.keyboard_focus(window) == turn.focus_id
                                )
                                and (not self.settings.takeover_guard
                                     or self._detect_mouse_takeover(self._cursor_baseline) is None))

                    result = await self.runtime.execute(
                        action, cursor_speed=self.settings.cursor_speed, annotate_ttl_ms=self.settings.annotate_ttl_ms,
                        takeover_guard=use_takeover_abort, target_guard=keyboard_valid,
                    )
                elif controls and turn and action.type in {"click", "double_click", "right_click", "drag", "scroll"}:
                    loop = asyncio.get_running_loop()

                    def still_valid() -> bool:
                        # Executed on the pointer thread after movement. Hovering
                        # can replace the control without changing the window.
                        if target is not None:
                            check = asyncio.run_coroutine_threadsafe(controls.verify(snapshot, target), loop)
                            try:
                                if not check.result(timeout=0.65):
                                    return False
                            except Exception:
                                check.cancel()
                                return False
                        return (self._turn is turn and not self._interrupted(session)
                                and self.runtime.size == turn.context.screen_size
                                and self._view_current(ctx)
                                and (
                                    prior_sent_input
                                    or turn.window_bounds is None
                                    or turn.window_bounds == self._foreground_bounds()
                                )
                                and controls.foreground() == turn.window_id
                                and (target is None or controls.current(snapshot, target)))

                    result = await self.runtime.execute(
                        action, cursor_speed=self.settings.cursor_speed, annotate_ttl_ms=self.settings.annotate_ttl_ms,
                        takeover_guard=use_takeover_abort, target_guard=still_valid,
                    )
                elif use_takeover_abort:
                    result = await self.runtime.execute(
                        action,
                        cursor_speed=self.settings.cursor_speed,
                        annotate_ttl_ms=self.settings.annotate_ttl_ms,
                        takeover_guard=True,
                    )
                else:
                    result = await self.runtime.execute(
                        action,
                        cursor_speed=self.settings.cursor_speed,
                        annotate_ttl_ms=self.settings.annotate_ttl_ms,
                    )
            except Exception as exc:  # noqa: BLE001
                result = ActionResult(False, "UIA effect uncertain. No retry.", cancelled=True) if native else (
                    ActionResult(False, f"{type(exc).__name__}: {exc}"))
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        if flash:
            flash.metrics.update(execute_ms=latency_ms, receipt_ms=elapsed(flash.started),
                                 receipt_ok=bool(result.ok and not result.cancelled))
        if ((live or (flash and self.runtime.mode == "real")) and turn is not None
                and result.ok and action.type in GUIDE_BLOCKED_INPUTS):
            self._last_live_click = ((turn, action)
                                     if action.type in {"click", "double_click", "right_click"} else None)
        is_mouse_takeover = bool(result.cancelled and "takeover" in (result.detail or "").lower())
        if (
            not is_mouse_takeover
            and result.ok
            and self.settings.takeover_guard
            and self.runtime.mode == "real"
            and action.type in {"click", "double_click", "right_click", "move", "drag", "scroll"}
        ):
            self._cursor_baseline = self._safe_cursor_pos()
            self._phys_mouse_seq = self._safe_physical_mouse_seq()

        session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": result.ok, "detail": result.detail})
        await self._report_gateway_result(
            gateway_turn_id=gateway_turn_id,
            gateway_action_id=gateway_action_id,
            ok=result.ok and not preview_only,
            denied=preview_only or bool(focus_blocked_detail),
            blocked=bool(focus_blocked_detail),
            detail="Only a preview was displayed. No input sent." if preview_only else result.detail,
            latency_ms=latency_ms,
        )
        if self._recorder is not None:
            await asyncio.to_thread(
                self._recorder.record_step,
                step=step_no,
                frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                frame_rel=self._last_frame_rel,
                prev_frame_rel=self._prev_frame_rel,
                action_norm1000=canonical_action,
                thought=plan.thought,
                message=plan.message,
                ok=result.ok,
                detail=result.detail,
                latency_ms=latency_ms,
                safety=safety_summary,
                interrupted=result.cancelled or self._cancel.is_set(),
            )
        await self._emit(
            "action",
            {
                "step": step_no,
                "action": action.to_dict(),
                "norm_action": canonical_action,
                "describe": action.describe(),
                "ok": result.ok,
                "detail": result.detail,
                "latency_ms": latency_ms,
                **({"focus_blocked": True, "blocked": True} if focus_blocked_detail else {}),
                "coordinates": ctx.coordinate_source if ctx else ("gateway_0_999" if gateway_action_id else "local"),
                "model_frame": ctx.request_frame_size if ctx else None,
                "uia_pattern": target.pattern if native else None,
                "thought": plan.thought,
                "message": plan.message,
            },
        )
        if action.type == "annotate" and result.ok:
            ttl = action.ttl_ms or self.settings.annotate_ttl_ms
            annotation = action.to_dict()
            annotation["ttl_ms"] = ttl
            annotation["norm"] = {k: canonical_action[k] for k in ("x", "y", "to_x", "to_y") if k in canonical_action}
            await self._emit("annotation", {"step": step_no, "annotation": annotation, "expires_at": time.time() + ttl / 1000.0})
        if native and not result.ok:
            await self._emit("error", {"code": "native_input_uncertain", "message": result.detail})
            return "error"
        if (not result.ok and (snapshot is not None or flash) and turn and turn.sent_input and not is_mouse_takeover
                and action.type in {"click", "double_click", "right_click"} and not result.cancelled):
            await self._emit("error", {"code": "click_uncertain", "message": "Check the target before retrying."})
            return "error"
        if is_mouse_takeover:
            # A runtime may have dispatched a prefix before the interruption.
            return "stopped" if directions.next_key else "takeover"

        if self._cancel.is_set():
            return "stopped"
        if flash and turn and turn.sent_input and not result.ok and not result.cancelled:
            await self._emit("error", {
                "code": "input_uncertain", "message": "Input may be incomplete. Check the result before retrying.",
            })
            return "error"
        if self._interrupted(session):
            return "replan"
        if session.scope.arrows_only and action.type == "key" and result.ok:
            directions.window = window
        if directions.next_key and action.type in {"key", "click"}:
            if not result.ok or result.cancelled:
                await self._emit("error", {"code": "sequence_uncertain", "message": "Check the partial key sequence."})
                return "error"
            if directions.dispatched(action, window):
                await self._emit("key_progress", {
                    "step": step_no, "sent": directions.index, "total": len(directions.keys), "key": key,
                })
                if self._interrupted(session):
                    return "stopped" if self._cancel.is_set() else "replan"
                if not directions.next_key:
                    if outcome := await self._finish_usage(session, ctx):
                        return outcome
                    await self._emit("done", {
                        "step": step_no, "session_id": session.id, "reason": "keys_dispatched",
                        "text": f"Sent {directions.index} direction keys in order. Check the result in the application.",
                    })
                    return "done"
        if wait_for_launch and result.ok:
            outcome = await self._await_editor(session, editor, controls, turn)
            if session.scope.activation_only and session.editor_window and outcome in {"replan", "continue"}:
                if outcome := await self._finish_usage(session, ctx):
                    return outcome
                await self._emit("done", {
                    "step": step_no, "session_id": session.id, "reason": "editor_activated",
                    "text": "Clicked the requested taskbar button. The editor is in front.",
                })
                return "done"
            return outcome
        if search_query and result.ok and snapshot is not None:
            session.search_refresh_until = time.monotonic() + 0.5
        if result.cancelled and action.type == "type":
            await self._emit("error", {
                "code": "input_uncertain", "message": "Typing was interrupted. Check the document before retrying.",
            })
            return "error"
        if result.cancelled:
            return "stopped"
        effect = "unknown"
        if flash and result.ok and action.type == "click" and turn and turn.sent_input:
            check_started = time.perf_counter()
            if target and target.pattern in {"Toggle", "SelectionItem"}:
                if native:
                    effect = "toggled" if target.pattern == "Toggle" else "selected"
                elif callable(getattr(controls, "read_effect", None)):
                    effect = await controls.read_effect(snapshot, target)
                    if effect == "unchanged":
                        effect = "control_unchanged"
            if self._interrupted(session):
                return "replan"
            if effect in {"toggled", "selected", "control_unchanged"}:
                if self._can_share_controls():
                    session.history[-1]["effect"] = "unchanged" if effect == "control_unchanged" else effect
            elif requested_click:
                # The normal loop settles subsequent turns. A one-click request ends here.
                await self._settle_observation(session, flash_turn=turn)
                effect = session.history[-1].get("effect", effect)
            if self._interrupted(session):
                return "replan"
            flash.metrics.update(effect=effect, verify_ms=elapsed(check_started))
            if effect in {"toggled", "selected"}:
                flash.metrics["verified_state_ms"] = elapsed(flash.started)
            if requested_click or effect != "unknown":
                await self._emit("click_effect", {"step": step_no, "effect": effect})
        if requested_click:
            if not result.ok:
                await self._emit("error", {"code": "click_uncertain", "message": "Check the target before retrying."})
                return "error"
            if outcome := await self._finish_usage(session, ctx):
                return outcome
            await self._emit("done", {
                "step": step_no, "session_id": session.id, "reason": "click_dispatched",
                **({"effect": effect} if flash else {}),
                "text": "Sent one click. Check the result in the application.",
            })
            return "done"
        if not result.ok and session.scope.review_only:
            await self._emit("error", {
                "code": "input_uncertain", "message": "Input may be incomplete. Check the result before retrying.",
            })
            return "error"
        if entry_focus and result.ok:
            started = time.monotonic()
            status = await controls.verify_insertion(window, entry_focus, session.scope.literal, keyboard_valid)
            if self._interrupted(session):
                return "stopped" if self._cancel.is_set() else "replan"
            session.text_verification = status
            await self._emit("entry_verification", {
                "step": step_no, "status": status, "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
            })
            if self._interrupted(session):
                return "stopped" if self._cancel.is_set() else "replan"
            if status == "mismatch":
                await self._emit("error", {"code": "entry_mismatch",
                                           "message": "The text change did not match the request. Check the document."})
                return "error"
            if status == "matched":
                # The final literal is the only outstanding step. Do not send a
                # new screenshot just to ask a model to check a local result.
                if outcome := await self._finish_usage(session, ctx):
                    return outcome
                await self._emit("done", {
                    "step": step_no, "session_id": session.id, "reason": "entry_checked",
                    "text": "Verified the requested text at the insertion point. Check the document.",
                })
                return "done"
        if ((preview_only and (self.settings.policy != "guide" or live))
                or (session.spoken and session.scope.read_only and action.type == "annotate")
                or ((session.scope.single_location or session.scope.location_question) and action.type == "annotate")):
            # A requested single preview is a deliverable. Its accuracy has
            # not been verified. Do not let the model redraw it indefinitely.
            if not result.ok:
                await self._emit("error", {"code": "preview_failed", "message": "Could not display the preview."})
                return "error"
            await self._emit("done", {
                "step": step_no, "session_id": session.id, "reason": "preview_only",
                "text": "仅显示模型建议的标注，未操作桌面。请核对位置。",
            })
            return "done"
        if self.settings.step_delay_ms > 0 and not (self.settings.ui_settle and self.runtime.mode == "real"):
            if await self.runtime.sleep_interruptible(self.settings.step_delay_ms, lambda: self._interrupted(session)):
                return "replan"
        return "continue"

    async def _protected_stop(self, reason: str = "settings") -> str:
        await self._emit("error", {
            "code": "protected_document" if reason == "settings" else "protected_screen",
            "reason": reason,
            "message": "OpenSkydive settings are protected. Focus another window before retrying."
                       if reason == "settings" else "Capture is paused. Focus the target window before retrying.",
        })
        return "error"

    async def _start_on_settings(self, session: SessionInfo) -> str:
        """A named request for a new document can start without reading the visible file."""
        editor, literal = new_document_entry(session.task)
        controls = getattr(self.runtime, "controls", None)
        if (not editor or not controls or session.scope.read_only or session.revision
                or self._pending_audio or self._unexpected_pcm or self.settings.vision_only
                or not self.settings.grounding_anchor
                or resolve_connection(self.settings, gateway=self.using_gateway).mode != "step"):
            return await self._protected_stop()
        window = controls.foreground()
        if not all(window) or self.runtime.editor_window_role(window, editor) != "editor":
            return await self._protected_stop()
        session.scope = TaskScope(editor=editor, literal=literal)
        session.editor_window = window
        self._cursor_baseline = self._safe_cursor_pos()
        outcome = await self._protected_document(session)
        if outcome != "replan" or literal:
            return outcome
        if self._interrupted(session):
            return "stopped"
        await self._emit("done", {
            "step": session.step, "session_id": session.id, "reason": "new_document_ready",
            "text": "An untitled document appeared in the requested editor. Check the document.",
        })
        return "done"

    async def _protected_document(self, session: SessionInfo) -> str:
        """Withhold the entire observation. Only an approved new-document command can resume it."""
        self._prev_frame = self._pending_frame = self._pre_action_frame = None
        if isinstance(self._gateway_turns, ContinuousTurns):
            return await self._protected_stop(self._capture_block() or "foreground_changed")
        controls = getattr(self.runtime, "controls", None)
        window, editor = session.editor_window, session.scope.editor
        title = self._safe_foreground_window_title()
        if (not controls or not window or not client_settings_visible(title)
                or editor not in {"sublime text", "vscode"} or session.new_document_title
                or session.scope.review_only or session.scope.read_only or session.corrections
                or self.settings.policy == "guide" or self.settings.vision_only or not self.settings.grounding_anchor
                or (self._gateway_turns and self._gateway_turns.mode != "step")
                or extra_protected(title, self.settings.focus_guard_windows)):
            return await self._protected_stop()
        revision = session.revision
        size = self.runtime.size
        focus = controls.keyboard_focus(window) if controls.keyboard_focus else 0
        if not focus:
            return await self._protected_stop()

        def interrupted() -> bool:
            return (self._cancel.is_set() or revision != session.revision or self.runtime.size != size
                    or controls.foreground() != window
                    or (self.settings.takeover_guard and self._detect_mouse_takeover(self._cursor_baseline) is not None))

        def same_target() -> bool:
            return (not interrupted() and self._safe_foreground_window_title() == title
                    and controls.keyboard_focus(window) == focus
                    and self.runtime.editor_window_role(window, editor) == "editor")

        outcome = await self._handle_plan(
            session, None, ParsedPlan(Action(type="key", keys="ctrl+n")), new_document_guard=same_target,
        )
        if outcome in {"error", "stopped"}:
            return outcome
        if (outcome != "continue" or interrupted() or not session.history
                or not session.history[-1].get("ok")):
            return "stopped"
        candidate = ""

        def same_untitled(current: WindowId) -> bool:
            nonlocal candidate
            caption = self._safe_foreground_window_title()
            if caption != candidate:
                candidate = caption
                return False
            return (current == window and self.runtime.editor_window_role(current, editor) == "editor"
                    and untitled_document(caption))

        ready = await wait_for_editor(controls.foreground, same_untitled, interrupted, timeout=2.0, stable_for=0.2)
        if interrupted():
            return "stopped"
        if not ready:
            await self._emit("error", {
                "code": "new_document_unconfirmed",
                "message": "An untitled document did not appear in the same window. Check the editor.",
            })
            return "error"
        session.new_document_title = candidate
        await self._emit("reobserve", {"reason": "new_document_ready", "step": session.step})
        return "replan"

    async def _await_editor(self, session: SessionInfo, editor: str, controls: Any, turn: Turn | None) -> str:
        """A launch receipt does not establish that the editor is ready for input."""
        started = time.monotonic()
        takeover = False

        def interrupted() -> bool:
            nonlocal takeover
            takeover = self.settings.takeover_guard and self._detect_mouse_takeover(self._cursor_baseline) is not None
            return self._interrupted(session) or takeover

        destination = await wait_for_editor(
            controls.foreground, lambda w: self.runtime.editor_window_role(w, editor) == "editor", interrupted,
        )
        if self._interrupted(session):
            return "stopped" if self._cancel.is_set() else "replan"
        if takeover:
            return "takeover"
        self._prev_frame = self._pending_frame = None
        session.editor_window = destination
        await self._emit("editor_wait", {
            "ready": bool(destination), "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
        })
        if destination is None:
            await self._emit("error", {
                "code": "editor_timeout",
                "message": "The requested editor did not stay in front. Check the window before retrying.",
            })
            return "error"
        # Snapshot turns must discard any remaining actions from the old frame.
        return "replan" if turn else "continue"

    async def _ask_confirmation(
        self,
        session: SessionInfo,
        step_no: int,
        action: Action,
        verdict: Verdict,
        plan: ParsedPlan,
        trace: list[dict[str, Any]],
    ) -> bool | str | None:
        request_id = uuid.uuid4().hex[:8]
        self._confirm_id = request_id
        self._last_confirm_id = request_id
        self._confirm_future = asyncio.get_running_loop().create_future()
        self.state = "waiting_confirmation"
        await self._emit(
            "state",
            {"state": "waiting_confirmation", "session_id": session.id, "reason": verdict.reason},
        )
        confirm_payload = {
            "request_id": request_id,
            "step": step_no,
            "action": action.to_dict(),
            "describe": action.describe(),
            "decision": verdict.decision,
            "category": verdict.category,
            "reason": verdict.reason,
            "thought": plan.thought,
            "message": plan.message,
            "tiers": trace,
        }
        if verdict.category == "unverified_target" and step_no < self.settings.max_steps:
            confirm_payload["alternatives"] = ["reobserve", "point", "clarify"]
        try:
            if not self._confirm_future.done():
                if (self.settings.takeover_guard and self.runtime.mode == "real"
                        and self._detect_mouse_takeover(self._cursor_baseline) is None):
                    self._confirmation_presses = self.runtime.pointer_press_count()
                self._pending_confirm_payload = confirm_payload
                await self._emit("confirm_request", confirm_payload)
            approved = await self._confirm_future
        finally:
            self._confirmation_presses = None
            self._confirm_future = None
            self._confirm_id = None
            self._pending_confirm_payload = None
        if self._cancel.is_set():
            return None
        self.state = "running"
        await self._emit("state", {"state": "running", "session_id": session.id, "reason": "confirmation_resolved"})
        return approved

    def _safe_cursor_pos(self) -> tuple[int, int] | None:
        try:
            return self.runtime.cursor_pos()
        except Exception:  # noqa: BLE001
            return None

    def _safe_mouse_button_down(self) -> bool:
        try:
            return bool(self.runtime.mouse_button_down())
        except Exception:  # noqa: BLE001
            return False

    def _safe_physical_mouse_seq(self) -> int:
        try:
            return int(self.runtime.physical_mouse_seq())
        except Exception:  # noqa: BLE001
            return 0

    def _foreground_id(self) -> WindowId | int | None:
        """Prefer the HWND and process pair. A backend can also supply an opaque handle."""
        controls = getattr(self.runtime, "controls", None)
        if controls:
            return controls.foreground()
        return self.runtime.foreground_window_id()

    def _foreground_bounds(self) -> tuple[int, int, int, int] | None:
        if self.runtime.mode != "real" or self.settings.vision_only:
            return None
        read = getattr(self.runtime, "foreground_bounds", None)
        if read:
            try:
                return read()
            except OSError:
                pass
        return None

    def _view_current(self, ctx: PlanContext | None) -> bool:
        return not ctx or not ctx.flash or ctx.flash.window is None or ctx.flash.window == self._foreground_bounds()

    def _safe_foreground_window_title(self) -> str:
        try:
            return str(self.runtime.foreground_window_title() or "")
        except Exception:  # noqa: BLE001
            return ""

    def _watch_mouse(self) -> bool:
        return self.settings.takeover_guard and self.runtime.mode == "real" and self._cursor_baseline is not None

    def _detect_mouse_takeover(
        self,
        baseline: tuple[int, int] | None,
        *,
        threshold: int = 16,
    ) -> tuple[int, int] | None:
        if baseline is None:
            return None
        pos = self._safe_cursor_pos()
        phys_seq = self._safe_physical_mouse_seq()
        if phys_seq > 0:
            if phys_seq > self._phys_mouse_seq or self._safe_mouse_button_down():
                return pos or baseline
            return None
        if self._safe_mouse_button_down():
            return pos or baseline
        if pos is not None and (abs(pos[0] - baseline[0]) > threshold or abs(pos[1] - baseline[1]) > threshold):
            return pos
        return None

    async def _wait_for_mouse_idle(self, session: SessionInfo, pos: tuple[int, int]) -> None:
        """One-shot ownership yield: hand control to USER and NEVER auto-reclaim.

        Resumes only when the user explicitly clicks Resume (``engine.resume()``)
        or submits new guidance (``session.corrections``), or stops on cancel.
        """
        self._pending_frame = self._prev_frame = None
        if self._gateway_turns:
            self._gateway_turns.stream_enabled.clear()
        paused_revision = session.revision
        session.search_refresh_until = 0.0
        self._ownership = "user"
        self._resume_event.clear()
        self.state = "paused"
        await self._emit(
            "state",
            {
                "state": "paused",
                "reason": "mouse_takeover",
                "ownership": "user",
                "session_id": session.id,
            },
        )
        settled_since = time.monotonic()
        last_phys = self._safe_physical_mouse_seq()
        while not self._cancel.is_set():
            await asyncio.sleep(0.05)
            current = self._safe_cursor_pos()
            button_down = self._safe_mouse_button_down()
            phys_now = self._safe_physical_mouse_seq()
            moved = (
                (phys_now > last_phys)
                or button_down
                or (current is not None and (abs(current[0] - pos[0]) > 3 or abs(current[1] - pos[1]) > 3))
            )
            if moved:
                if current is not None:
                    pos = current
                last_phys = phys_now
                settled_since = time.monotonic()

            if self._resume_event.is_set() and not button_down and not self._cancel.is_set():
                self._resume_event.clear()
                self._cursor_baseline = current or pos
                self._phys_mouse_seq = self._safe_physical_mouse_seq()
                self._ownership = "agent"
                self.state = "running"
                await self._emit(
                    "state",
                    {
                        "state": "running",
                        "reason": "user_resumed",
                        "ownership": "agent",
                        "session_id": session.id,
                    },
                )
                return

            # When the user sends explicit new guidance while paused, wait briefly
            # for their hand to settle so we don't yank the mouse on Enter, then resume.
            if (session.revision > paused_revision and time.monotonic() - settled_since >= 0.35
                    and not self._cancel.is_set()):
                self._cursor_baseline = current or pos
                self._phys_mouse_seq = self._safe_physical_mouse_seq()
                self._ownership = "agent"
                self.state = "running"
                await self._emit(
                    "state",
                    {
                        "state": "running",
                        "reason": "user_idle",
                        "ownership": "agent",
                        "session_id": session.id,
                    },
                )
                return

    async def _ask_user(self, session: SessionInfo, question: str) -> bool:
        self.state = "waiting_user"
        self._ask_event.clear()
        await self._emit("state", {"state": "waiting_user", "session_id": session.id})
        await self._emit("ask", {"step": session.step, "text": question})
        return await self._wait_for_user_input(session)

    async def _wait_for_user_input(self, session: SessionInfo) -> bool:
        await self._ask_event.wait()
        if self._cancel.is_set():
            return False
        self._ask_event.clear()
        self.state = "running"
        await self._emit("state", {"state": "running", "session_id": session.id, "reason": "user_replied"})
        return True
