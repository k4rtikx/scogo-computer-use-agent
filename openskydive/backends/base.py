"""Runtime interface shared by the real desktop and the virtual demo desktop."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image

from ..actions import Action


@dataclass
class ActionResult:
    ok: bool = True
    detail: str = ""
    cancelled: bool = False


def encode_jpeg(image: Image.Image, quality: int = 74) -> bytes:
    """Encode a frame as JPEG for streaming to the browser / model."""
    from io import BytesIO

    buf = BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


class Runtime(ABC):
    """A controllable desktop: capture an image, perform actions, describe hits."""

    mode: str = "real"

    @property
    @abstractmethod
    def size(self) -> tuple[int, int]:
        """Logical size of the captured screen in pixels."""

    @abstractmethod
    async def capture(self) -> Image.Image:
        ...

    @abstractmethod
    async def execute(self, action: Action, *, cursor_speed: int = 1800, annotate_ttl_ms: int = 4000) -> ActionResult:
        ...

    def input_obscured(self, action: Action, frame: Image.Image | None = None) -> bool:
        """Is the destination hidden by the client's own controls?"""
        return False

    def describe_point(self, x: int, y: int) -> str | None:
        """Return a human description of a sensitive target at (x, y), if known."""
        return None

    def ui_elements(self) -> list[dict]:
        """Optional list of visible UI elements ({label/name, box/rect}) for anchoring."""
        meta = self.metadata()
        if not isinstance(meta, dict):
            return []
        out: list[dict] = []
        for key in ("elements", "targets", "ui_elements"):
            value = meta.get(key)
            if isinstance(value, list):
                out.extend(item for item in value if isinstance(item, dict))
        return out

    def cursor_pos(self) -> tuple[int, int] | None:
        """Current physical cursor position, if observable (used for takeover)."""
        return None

    def mouse_button_down(self) -> bool:
        """Whether a physical mouse button is currently held down."""
        return False

    def physical_mouse_seq(self) -> int:
        """Monotonic counter bumped only by physical (non-injected) mouse events."""
        return 0

    def pointer_press_count(self) -> int | None:
        """Count physical button presses and wheel events independently of motion."""
        return None

    def approval_click_seq(self, previous_presses: int) -> int | None:
        """Return the exact sequence of one verified shell click, if available."""
        return None

    def foreground_window_id(self) -> int | None:
        """Opaque local input target for detecting focus changes during inference."""
        return None

    def foreground_window_title(self) -> str:
        """Title of the currently focused OS window, if observable."""
        return str(self.metadata().get("active_window") or "")

    def capture_foreground(self) -> tuple[str, bool | None]:
        """Return the local title and whether the launching desktop client owns the window."""
        return self.foreground_window_title(), None

    def metadata(self) -> dict:
        """Extra state handed to the planner (virtual desktop state, targets...)."""
        return {}

    def clear_annotations(self) -> None:
        pass

    def close(self) -> None:
        pass

    async def sleep_interruptible(self, ms: int, is_cancelled) -> bool:
        """Sleep in small slices; returns True if cancelled while waiting."""
        remaining = max(0, ms) / 1000.0
        while remaining > 0:
            if is_cancelled():
                return True
            step = min(0.05, remaining)
            await asyncio.sleep(step)
            remaining -= step
        return is_cancelled()


async def close_runtime(runtime: Runtime) -> None:
    """Async runtimes must release their transport before the event loop exits."""
    close = getattr(runtime, "aclose", None)
    if close is None:
        runtime.close()
    else:
        await close()
