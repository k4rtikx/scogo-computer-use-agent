"""A bounded visual stream for a local Qwen3.5 gateway.

Speculation is limited to encoding. Proposals always use the requested frame.
Only the newest pending frame survives while a shared GPU is busy.
"""

from __future__ import annotations

import asyncio
from threading import Lock
from typing import Any, Callable

from ..protocol import FramePacket
from .adapters import AdapterCapabilities, AdapterSession, InferenceAdapter, SessionConfig, TurnRequest
from .qwen_policy import Decision, action_words, choose_action
from .qwen_stream_model import PromptCache, QwenStreamModel, VisualBlock
from .visual_session import VisualSession


class QwenStreamAdapter(InferenceAdapter):
    route = "qwen-stream"
    profiles = ("auto", "realtime", "local-realtime", "low-latency", "balanced")
    priority = 10

    def __init__(
        self, directory: str, *, pixels: int = 262144, allowed_actions: str = "", adapter: str = "",
        kv_mode: str = "auto", model_factory: Callable[..., Any] = QwenStreamModel,
    ):
        if kv_mode not in {"auto", "stateless", "prefix", "stateful"}:
            raise ValueError("qwen-stream supports auto, stateless, prefix and stateful KV modes")
        if not 65536 <= pixels <= 2097152:
            raise ValueError("qwen-stream image budget must be 65536–2097152 pixels")
        self.directory = directory
        self.adapter = adapter
        self.words = action_words(allowed_actions)
        self.pixels = pixels
        self.kv_mode = kv_mode
        self.factory = model_factory
        self._model: Any = None
        self._device = Lock()
        self._queue = asyncio.Lock()

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(modes=("step", "realtime"), audio=False, live_vision=True,
                                   temporal_frames=1, max_fps=30,
                                   max_frame_width=1920 if self.pixels >= 1920 * 1080 else 1280)

    def _call(self, fn: Callable, *args: Any) -> Any:
        # Cancelling an asyncio task cannot stop a running CUDA call. Keep this
        # lock until the worker actually returns, including after cancellation.
        with self._device:
            if self._model is None:
                options = {"adapter": self.adapter} if self.adapter else {}
                self._model = self.factory(
                    self.directory, self.words, pixels=self.pixels, kv_mode=self.kv_mode, **options,
                )
            return fn(self._model, *args)

    def preload(self) -> None:
        self._call(lambda model: None)

    async def run(self, fn: Callable, *args: Any) -> Any:
        async with self._queue:
            return await asyncio.to_thread(self._call, fn, *args)

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return QwenSession(self, cfg)


class QwenSession(VisualSession[VisualBlock]):
    def __init__(self, owner: QwenStreamAdapter, cfg: SessionConfig):
        super().__init__(cfg)
        self.owner = owner
        self.cache = PromptCache()

    async def prepare(self, frame: FramePacket, *, speculative: bool) -> VisualBlock:
        cache = self.cache
        block = await self.owner.run(lambda model: model.encode(frame.to_pil(), cache))
        await self.report_vision(frame)
        return block

    async def decide(self, block: VisualBlock, req: TurnRequest) -> Decision:
        return await self.owner.run(
            choose_action, block, self.cache, self.cfg, req, self._corrections, self._previous, self._blocked,
        )

    async def close(self) -> None:
        await super().close()
        self.cache = PromptCache()
