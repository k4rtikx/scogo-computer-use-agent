"""Client-owned progress for arrow-key requests across A transports."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..actions import Action
from ..local_commands import ordered_arrows
from ..ui_elements import WindowId


ARROWS = frozenset({"up", "down", "left", "right"})
_CONTINUE = re.compile(r"继续|\b(?:continue|resume|keep going|keep playing)\b", re.I)
_RESET = re.compile(r"新游戏|重新开始|重开|重置|从头开始|\b(?:new game|restart|reset|start over)\b", re.I)


@dataclass
class Directions:
    keys: tuple[str, ...] = ()
    setup: bool = False
    preserve: bool = False
    index: int = 0
    setup_sent: bool = False
    corrected: bool = False
    window: WindowId | None = None
    unchanged: int = 0

    @classmethod
    def from_text(cls, text: str) -> Directions:
        keys, setup = ordered_arrows(text)
        return cls(keys, setup, bool(_CONTINUE.search(text) and not _RESET.search(text)))

    @property
    def next_key(self) -> str:
        return self.keys[self.index] if self.index < len(self.keys) else ""

    @property
    def stalled(self) -> bool:
        return self.unchanged >= 5

    def metadata(self) -> dict:
        if self.next_key:
            return {
                "next_arrow": self.next_key, "arrow_index": self.index, "arrow_count": len(self.keys),
                "arrow_setup": self.setup and not self.index, "setup_sent": self.setup_sent,
            }
        return {"unchanged_arrows": self.unchanged} if self.unchanged >= 3 else {}

    def conflict(self, action: Action, *, arrows_only: bool = False) -> str:
        if action.type == "ask":
            return ""
        if arrows_only and action.type not in {"done", "wait", "noop"} and not (
            action.type == "key" and (action.keys or "").casefold() in ARROWS
        ):
            return "Only a single arrow key is allowed. Check the current board or ask for help."
        if self.preserve and action.type in {"click", "double_click"} and _RESET.search(action.label or ""):
            return "Continuing a task does not authorize restarting it. Check focus or ask for help."
        if not self.next_key:
            return ""
        if self.setup and not self.index:
            if action.type in {"click", "wait"}:
                return ""
            if not self.setup_sent:
                return "Check the requested restart before sending the direction keys."
        if action.type != "key" or (action.keys or "").casefold() != self.next_key:
            return f"Expected direction {self.index + 1} of {len(self.keys)} ({self.next_key})."
        return ""

    def settled(self, action: dict, changed: bool | None) -> None:
        if (not self.keys and changed is False and action.get("type") == "key"
                and (action.get("keys") or "").casefold() in ARROWS):
            self.unchanged += 1
        else:
            self.unchanged = 0
            self.corrected = False

    def dispatched(self, action: Action, window: WindowId | None) -> bool:
        """Advance only after a successful receipt. A key may have no visual effect."""
        if not self.next_key:
            return False
        if action.type == "click" and self.setup:
            self.setup_sent = True
        if action.type != "key" or (action.keys or "").casefold() != self.next_key:
            return False
        self.corrected = False
        self.window = window
        self.index += 1
        return True
