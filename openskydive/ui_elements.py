"""Window-scoped controls. Runtime IDs are local to a single observation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Any

from .actions import Action
from .local_commands import editor_name

WindowId = tuple[int, int]  # HWND and process ID
Box = tuple[int, int, int, int]
ACTIONABLE_ROLES = frozenset({"Button", "CheckBox", "RadioButton", "TabItem", "Hyperlink", "MenuItem", "SplitButton"})
GENERIC_LABELS = frozenset({
    "", "ui element", "button", "element", "target", "icon", "link", "input", "field", "area", "screen",
    "按钮", "控件", "元素", "目标", "图标", "链接", "输入框",
})


@dataclass(frozen=True, repr=False)
class EditorFocus:
    """Ephemeral local evidence. Never serialize handles, IDs or positions."""

    handle: int
    runtime_id: tuple[int, ...] = ()
    # Number of character units before and after a collapsed selection.
    extent: tuple[int, int] | None = None


@dataclass(frozen=True)
class Control:
    runtime_id: tuple[int, ...]
    role: str
    name: str
    box: Box
    enabled: bool
    pattern: str = ""
    state: int | None = None

    @property
    def center(self) -> tuple[int, int]:
        l, t, r, b = self.box
        return (l + r) // 2, (t + b) // 2

    def contains(self, x: int, y: int) -> bool:
        l, t, r, b = self.box
        return l <= x < r and t <= y < b


class TargetConflict(ValueError):
    """A control contradicts the proposed target. Never try a blind click."""

    def __init__(self, message: str, *, feedback: str = "") -> None:
        super().__init__(message)
        self.feedback = feedback


class AmbiguousTarget(TargetConflict):
    """The surface exposes multiple controls with the requested name."""

    def __init__(self, message: str) -> None:
        super().__init__(message, feedback="ambiguous")


def _name(text: str) -> str:
    # Retain punctuation in file names, menu entries, and operators.
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


# Windows decorates task buttons with localized window counts. Do not strip
# arbitrary suffixes such as profile names or titles of additional windows.
_WINDOW_COUNT = re.compile(
    r"\s*[-–—,]\s*(?:\d+\s+(?:running |open )?windows?|"
    r"\d+\s*个(?:正在运行的|打开的|运行中的|已打开的)?窗口|pinned|已固定)$"
)
_PRODUCT_NAMES = {
    "google chrome": "chrome", "谷歌浏览器": "chrome",
    "microsoft edge": "edge", "mozilla firefox": "firefox",
    "visual studio code": "vscode", "vs code": "vscode", "火狐浏览器": "firefox",
}
_SHELL_NAMES = {"搜索": "search", "开始": "start", "浏览器": "browser"}
_BROWSERS = frozenset({"browser", "chrome", "edge", "firefox", "brave", "opera", "vivaldi"})
_TASKBAR_LABEL = re.compile(
    r"(?:(?:the\s+)?taskbar\s+|任务栏(?:里(?:面)?|上(?:面)?|中)?的?\s*)(.+)"
    r"|(?:the\s+)?(.+?)\s+on\s+(?:the\s+)?taskbar", re.I,
)


def taskbar_target(text: str) -> str:
    """Extract an explicitly named surface from text, without reading any controls."""
    match = _TASKBAR_LABEL.fullmatch(text.strip())
    return (match[1] or match[2]).strip() if match else ""


def _task_button_name(text: str, *, proposal: bool = False) -> str:
    name = _name(text)
    if proposal:
        name = taskbar_target(name) or name
        name = re.sub(r"(?: (?:taskbar )?(?:icon|button)|(?:的)?(?:图标|按钮|位置))$", "", name).strip()
        name = name.strip('"“”「」『』')
        product = re.sub(r"(?: browser|浏览器)$", "", name).strip()
        if _PRODUCT_NAMES.get(product, product) in _BROWSERS:
            name = product
    name = _WINDOW_COUNT.sub("", name)
    return _SHELL_NAMES.get(name, _PRODUCT_NAMES.get(name, name))


@dataclass(frozen=True)
class ControlSnapshot:
    window: WindowId
    size: tuple[int, int]
    items: tuple[Control, ...] = ()
    status: str = "ready"
    taskbar: WindowId | None = None

    def at(self, x: int, y: int) -> Control | None:
        return min(
            (c for c in self.items if c.contains(x, y)),
            key=lambda c: (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]),
            default=None,
        )

    def named(self, text: str) -> list[Control]:
        """Look for positive foreground evidence. No fuzzy matches or substring redirects."""
        label = _name(text)
        if not label:
            return []
        exact = [c for c in self.items if _name(c.name) == label]
        if exact:
            return exact
        short = re.sub(r"(?: (?:button|tab|link|checkbox|menu item)|按钮|选项卡|复选框)$", "", label).strip()
        return [c for c in self.items if _name(c.name) == short] if short and short != label else []

    def _coordinate_click(self, action: Action, hit: Control | None) -> tuple[Action, Control | None]:
        """A generated label can describe the pixels without naming a UIA object."""
        if hit is None:
            return action, None
        if not hit.enabled:
            raise TargetConflict("The control at the proposed point is disabled.", feedback="disabled")
        if self.status != "ready" or hit.role not in ACTIONABLE_ROLES:
            return action, None
        # Tabs often contain a separate close button. A larger enclosing
        # container is harmless only when the inner target can be reverified.
        left, top, right, bottom = hit.box
        overlaps = [c for c in self.items if c.contains(action.x, action.y) or c.contains(*hit.center)]
        if sum(c.runtime_id == hit.runtime_id for c in overlaps) != 1:
            raise AmbiguousTarget("The proposed point has duplicate control identities.")
        if any(not c.enabled for c in overlaps):
            raise TargetConflict("The proposed point or center overlaps a disabled control.", feedback="disabled")
        for c in overlaps:
            if c is hit:
                continue
            if (c.role in {"TabItem", "ListItem", "TreeItem", "DataItem"} and c.box != hit.box
                    and c.box[0] <= left and c.box[1] <= top and c.box[2] >= right and c.box[3] >= bottom):
                continue
            raise AmbiguousTarget("Multiple controls overlap the proposed point or center.")
        label = _name(action.label or "")
        matches = self.named(label) if label and label not in GENERIC_LABELS else []
        if matches and hit not in matches:
            raise TargetConflict("The proposed name identifies a different control.", feedback="mismatch")
        if action.type != "click":
            # Context menus and double clicks can depend on the exact point.
            return action, hit if matches else None
        return replace(action, x=hit.center[0], y=hit.center[1]), hit

    def bind(self, action: Action, *, taskbar_editor: str = "", allow_hit: bool = True) -> tuple[Action, Control | None]:
        """An ordinary coordinate action must never jump to a neighboring control."""
        if taskbar_editor and (not self.taskbar or self.status != "ready" or action.type != "click"
                               or action.x is None or action.y is None):
            raise TargetConflict("A named taskbar click requires a complete shell observation.")
        if action.x is None or action.y is None or action.type not in {
            "click", "right_click", "double_click", "annotate",
        }:
            return action, None
        if action.type == "annotate" and (action.shape not in {"circle", "text"} or action.to_x is not None):
            return action, None
        hit = self.at(action.x, action.y)
        if allow_hit and not self.taskbar and action.type != "annotate":
            return self._coordinate_click(action, hit)
        label = _name(action.label or action.text or "")
        if self.taskbar:
            label = _task_button_name(label, proposal=True)
            buttons = [c for c in self.items if c.role in {"Button", "ListItem"}]
            if taskbar_editor:
                if not action.label or editor_name(label) != taskbar_editor:
                    raise TargetConflict("The proposed taskbar button differs from the requested editor.")
                matches = [c for c in buttons if editor_name(_task_button_name(c.name)) == taskbar_editor]
                if not matches:
                    raise TargetConflict("The requested editor is missing from the taskbar.")
            elif not allow_hit and label == "browser" and taskbar_target(action.label or ""):
                matches = [c for c in buttons if _task_button_name(c.name) in _BROWSERS]
                if len(matches) > 1:
                    raise TargetConflict("Several browser buttons are visible. Specify the browser.",
                                         feedback="choose_browser")
            else:
                matches = [c for c in buttons if label and _task_button_name(c.name) == label]
        else:
            matches = self.named(label)
        if len(matches) > 1:
            if self.taskbar:
                raise TargetConflict("Multiple taskbar buttons match the requested name.")
            raise AmbiguousTarget("Multiple controls have that name. Specify the intended target.")
        if not matches or self.status != "ready":
            if hit and not hit.enabled and action.type != "annotate":
                raise TargetConflict("The control at the proposed point is disabled.", feedback="disabled")
            return action, None
        target = matches[0]
        if not target.enabled and action.type != "annotate":
            raise TargetConflict("The requested control is disabled.", feedback="disabled")
        x, y = target.center
        if not taskbar_editor and action.type != "annotate" and not target.contains(action.x, action.y):
            # Bound corrections in screen-relative units, including high-DPI screens.
            if abs(action.x - x) > self.size[0] * .10 or abs(action.y - y) > self.size[1] * .10:
                raise TargetConflict("The proposed point is too far from the named control.",
                                     feedback="" if self.taskbar else "distance")
        return replace(action, x=x, y=y), target


def describe_point_from_elements(
    elements: list[dict[str, Any]] | None,
    x: int,
    y: int,
) -> str | None:
    """Return the smallest element containing (x, y), e.g. 'Send (Button)'."""
    best: tuple[int, str] | None = None
    for item in elements or []:
        if not isinstance(item, dict):
            continue
        box = item.get("box") or item.get("rect") or item.get("bounds")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (int(v) for v in box)
        except (TypeError, ValueError):
            continue
        if not (x1 <= x < x2 and y1 <= y < y2):
            continue
        label = str(item.get("label") or item.get("name") or item.get("text") or "").strip()
        if not label:
            continue
        area = max(1, (x2 - x1) * (y2 - y1))
        ctype = str(item.get("control_type") or "").strip()
        desc = f"{label} ({ctype})" if ctype else label
        if best is None or area < best[0]:
            best = (area, desc)
    return best[1] if best is not None else None
