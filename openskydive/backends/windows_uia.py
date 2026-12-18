"""Windows UI Automation operations confined to a single background COM apartment."""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.util
import queue
import threading
import time
from dataclasses import replace
from typing import Any, Callable

from ..actions import Action
from ..control_hints import foreground_hints
from ..ui_elements import Control, ControlSnapshot, EditorFocus, TargetConflict, WindowId, taskbar_target
from .base import ActionResult
from .windows_text import inspect_focus


# Deliberately omit document content, static text, values, and custom containers.
_ROLES = ("Button", "CheckBox", "ComboBox", "Edit", "Hyperlink", "ListItem",
          "MenuItem", "RadioButton", "TabItem", "TreeItem", "DataItem", "SplitButton")
_PATTERNS = {"Button": "Invoke", "CheckBox": "Toggle", "ListItem": "SelectionItem",
             "RadioButton": "SelectionItem", "TabItem": "SelectionItem"}
_LIMIT = 256


class _Client:
    """Only the worker owns UIA interfaces. Never return a COM proxy to asyncio."""

    def __init__(self) -> None:
        from comtypes.client import CreateObject, GetModule

        u = self.u = GetModule("UIAutomationCore.dll")
        api = self.api = CreateObject(u.CUIAutomation8, interface=u.IUIAutomation2)
        api.ConnectionTimeout = 400
        api.TransactionTimeout = 400
        self.roles = {getattr(u, f"UIA_{role}ControlTypeId"): role for role in _ROLES}
        condition = None
        for code in self.roles:
            role = api.CreatePropertyCondition(u.UIA_ControlTypePropertyId, code)
            condition = role if condition is None else api.CreateOrCondition(condition, role)
        for prop in (u.UIA_IsOffscreenPropertyId, u.UIA_IsPasswordPropertyId):
            condition = api.CreateAndCondition(condition, api.CreatePropertyCondition(prop, False))
        self.condition = condition
        self.cache = api.CreateCacheRequest()
        for prop in ("RuntimeId", "Name", "ControlType", "BoundingRectangle", "IsEnabled",
                     "IsOffscreen", "IsPassword", "IsInvokePatternAvailable",
                     "IsTogglePatternAvailable", "IsSelectionItemPatternAvailable",
                     "ToggleToggleState", "SelectionItemIsSelected"):
            self.cache.AddProperty(getattr(u, f"UIA_{prop}PropertyId"))

    def item(self, node: Any, size: tuple[int, int]) -> Control | None:
        role = self.roles.get(node.CachedControlType)
        if not role or node.CachedIsOffscreen or node.CachedIsPassword:
            return None
        rect = node.CachedBoundingRectangle
        box = rect.left, rect.top, rect.right, rect.bottom
        if not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
            return None
        name = " ".join((node.CachedName or "").split())
        if not name or len(name) > 120:
            return None
        rid = tuple(node.GetCachedPropertyValue(self.u.UIA_RuntimeIdPropertyId) or ())
        if not rid:
            return None
        pattern = _PATTERNS.get(role, "")
        if pattern and not node.GetCachedPropertyValue(getattr(self.u, f"UIA_Is{pattern}PatternAvailablePropertyId")):
            pattern = ""
        state = None
        if pattern == "Toggle":
            state = int(node.GetCachedPropertyValue(self.u.UIA_ToggleToggleStatePropertyId))
        elif pattern == "SelectionItem":
            state = int(node.GetCachedPropertyValue(self.u.UIA_SelectionItemIsSelectedPropertyId))
        return Control(rid, role, name, box, bool(node.CachedIsEnabled), pattern, state)

    def read(self, window: WindowId, size: tuple[int, int]) -> ControlSnapshot:
        root = self.api.ElementFromHandle(window[0])
        if not root or root.CurrentProcessId != window[1]:
            return ControlSnapshot(window, size, status="changed")
        nodes = root.FindAllBuildCache(self.u.TreeScope_Descendants, self.condition, self.cache)
        count = nodes.Length
        items = []
        truncated = count > _LIMIT
        for i in range(min(count, _LIMIT)):
            try:
                item = self.item(nodes.GetElement(i), size)
            except (OSError, ValueError, TypeError):
                truncated = True
                continue
            if item:
                items.append(item)
        return ControlSnapshot(window, size, tuple(items), "partial" if truncated else "ready" if items else "empty")

    def resolve(self, target: Control, size: tuple[int, int]) -> Any:
        hit = self.api.ElementFromPointBuildCache(self.u.tagPOINT(*target.center), self.cache)
        for _ in range(4):
            if not hit:
                break
            if self.item(hit, size) == target:
                return hit
            # Never look through an unrelated actionable child or password field.
            if hit.CachedControlType in self.roles or hit.CachedIsPassword:
                break
            hit = self.api.ControlViewWalker.GetParentElementBuildCache(hit, self.cache)
        return None

    def activate(self, node: Any, target: Control, valid: Callable[[], bool]) -> ActionResult:
        kind = target.pattern
        pattern = node.GetCurrentPattern(getattr(self.u, f"UIA_{kind}PatternId"))
        handle = pattern.QueryInterface(getattr(self.u, f"IUIAutomation{kind}Pattern"))
        if not valid():
            return ActionResult(False, "The target changed before activation.", cancelled=True)
        # A timeout or a failed readback must never turn into a second input.
        if kind == "Invoke":
            handle.Invoke()
            return ActionResult(True, "UIA Invoke dispatched. Effect unverified.")
        if kind == "Toggle":
            handle.Toggle()
            if handle.CurrentToggleState != target.state:
                return ActionResult(True, "UIA Toggle state changed.")
        elif kind == "SelectionItem":
            handle.Select()
            if handle.CurrentIsSelected:
                return ActionResult(True, "UIA SelectionItem selected.")
        return ActionResult(False, "UIA effect uncertain. Verify the control before retrying.", cancelled=True)


class WindowsControls:
    """Limit outstanding calls to one. Timeouts invalidate work before dispatch."""

    def __init__(self, foreground: Callable[[], WindowId], top_window: Callable[[int, int], int],
                 taskbar: Callable[[], WindowId | None] | None = None, *,
                 keyboard_focus: Callable[[WindowId], int] | None = None) -> None:
        self.foreground = foreground
        self.top_window = top_window
        self.taskbar = taskbar
        self.keyboard_focus = keyboard_focus
        self.status = "idle" if importlib.util.find_spec("comtypes") else "unavailable"
        self.count = 0
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._busy = threading.Lock()
        self._closed = threading.Event()

    def _work(self, com: Any) -> None:
        com.CoInitializeEx(com.COINIT_MULTITHREADED)
        client = None
        try:
            while (job := self._jobs.get()) is not None:
                func, future, valid = job
                result = None
                try:
                    if client is None:
                        client = _Client()
                    if valid():
                        result = func(client, valid)
                except Exception:
                    # Avoid retaining native objects, window text or COM error payloads.
                    result = None
                finally:
                    # Allow the next read as soon as the waiting coroutine resumes.
                    self._busy.release()
                try:
                    future.set_result(result)
                except concurrent.futures.InvalidStateError:
                    pass  # The caller timed out or was cancelled.
                finally:
                    # Drop the previous window and action while the worker is idle.
                    del job, func, future, valid, result
        finally:
            client = None
            com.CoUninitialize()

    async def _call(self, func: Callable, timeout: float) -> Any:
        if self._closed.is_set() or not self._busy.acquire(blocking=False):
            return None
        if self._thread is None:
            try:
                # First import initializes the importing thread. Initialize the
                # dedicated worker separately as a multi-threaded apartment.
                import comtypes
                self._thread = threading.Thread(target=self._work, args=(comtypes,), daemon=True, name="WindowsUIA")
                self._thread.start()
            except (ImportError, OSError):
                self.status = "unavailable"
                self._busy.release()
                return None
        future: concurrent.futures.Future = concurrent.futures.Future()
        deadline = time.monotonic() + timeout
        valid = lambda: not (self._closed.is_set() or future.cancelled()) and time.monotonic() < deadline
        self._jobs.put((func, future, valid))
        try:
            return await asyncio.wait_for(asyncio.wrap_future(future), timeout)
        except asyncio.TimeoutError:
            self.status = "timeout"
            return None
        finally:
            future.cancel()

    def same_focus(self, window: WindowId, focus: EditorFocus) -> bool:
        return (self.keyboard_focus is not None and self.foreground() == window
                and self.keyboard_focus(window) == focus.handle)

    async def editor_focus(self, window: WindowId, *, assisted: bool) -> EditorFocus | None:
        if not self.keyboard_focus or self.foreground() != window:
            return None
        handle = self.keyboard_focus(window)
        if not handle:
            return None
        native = EditorFocus(handle)
        if not assisted or self.status == "unavailable":
            return native

        def read(client, valid):
            current = lambda: valid() and self.same_focus(window, native)
            return inspect_focus(client, window, handle, current) if current() else None

        sample = await self._call(read, 0.45)
        return sample[0] if sample and self.same_focus(window, native) else None

    async def verify_insertion(self, window: WindowId, before: EditorFocus, expected: str,
                               permitted: Callable[[], bool]) -> str:
        if before.extent is None or not before.runtime_id:
            return "unknown"

        def current():
            return permitted() and self.same_focus(window, before)

        def read(client, valid):
            active = lambda: valid() and current()
            return inspect_focus(client, window, before.handle, active, before, expected) if active() else None

        # Some editors update their accessibility ranges on the next UI tick.
        # Retry the observation once, never the input.
        for delay in (0, 0.08):
            if delay:
                await asyncio.sleep(delay)
            if not current():
                return "unknown"
            sample = await self._call(read, 0.35)
            if not sample or not current():
                return "unknown"
            if sample[1] != "mismatch":
                return sample[1]
        return "mismatch"

    async def observe(self, window: WindowId, size: tuple[int, int]) -> ControlSnapshot:
        def read(client, valid):
            if window != self.foreground():
                return ControlSnapshot(window, size, status="changed")
            snapshot = client.read(window, size)
            return snapshot if window == self.foreground() else ControlSnapshot(window, size, status="changed")

        self.count = 0
        if not all(window):
            self.status = "no_window"
        elif self.status != "unavailable":
            self.status = "error"
            snapshot = await self._call(read, 0.75)
            if snapshot:
                self.count = len(snapshot.items)
                self.status = snapshot.status
                return snapshot
        return ControlSnapshot(window, size, status=self.status)

    async def model_hints(self, snapshot: ControlSnapshot) -> list[list[Any]]:
        """Resolve visible centers on the existing apartment within one deadline."""
        if (snapshot.status != "ready" or snapshot.taskbar or not snapshot.items
                or self.foreground() != snapshot.window or (self.taskbar and self.taskbar() == snapshot.window)):
            return []

        def read(client, valid):
            def visible(item):
                return (valid() and self.current(snapshot, item)
                        and bool(client.resolve(item, snapshot.size)) and self.current(snapshot, item))

            rows = foreground_hints(snapshot, visible)
            return rows if valid() and self.foreground() == snapshot.window else []

        result = await self._call(read, 0.55)
        return result if result and self.foreground() == snapshot.window else []

    async def bind(self, snapshot: ControlSnapshot, action: Action, *,
                   single_location: bool, taskbar_editor: str = "",
                   allow_hit: bool = True) -> tuple[ControlSnapshot, Action, Control | None]:
        """Check the primary shell only for a named point, never as a desktop root."""
        named_point = (
            (action.label or action.text) and action.x is not None and action.y is not None
            and (action.type == "click" or (action.type == "annotate" and action.shape in {"circle", "text"}
                                            and action.to_x is None and action.to_y is None))
        )
        shell = self.taskbar() if self.taskbar and (named_point or action.type == "click") else None
        over_bar = bool(shell and action.x is not None and action.y is not None
                        and self.top_window(action.x, action.y) == shell[0])
        explicit_bar = bool(not allow_hit and action.type == "click" and taskbar_target(action.label or ""))
        if explicit_bar and not over_bar:
            raise TargetConflict("The requested icon must be on the visible taskbar.", feedback="taskbar")
        if taskbar_editor and (not over_bar or action.type != "click"):
            raise TargetConflict("Expected a named click on the visible primary taskbar.")
        if over_bar and not named_point:
            return snapshot, action, None
        if not over_bar:
            refined, target = snapshot.bind(action, allow_hit=allow_hit and shell != snapshot.window)
            if target or not shell or not single_location or action.type != "annotate":
                return snapshot, refined, target

        # A click must start on the taskbar. The snapshot owns the distance
        # check and the narrow exception for a user-named editor.
        def unchanged():
            return self.foreground() == snapshot.window and self.taskbar() == shell

        def read(client, valid):
            if not unchanged():
                return None
            result = client.read(shell, snapshot.size)
            return result if valid() and unchanged() else None

        bar = snapshot if shell == snapshot.window else await self._call(read, 0.5)
        if not unchanged() or (bar and bar.status == "changed"):
            raise TargetConflict("The foreground or taskbar changed during lookup.")
        if bar is None or bar.status != "ready":
            if over_bar and action.type == "click":
                raise TargetConflict("Cannot verify the taskbar button. Check the target before retrying.",
                                     feedback="taskbar" if explicit_bar else "")
            return snapshot, action, None
        bar = replace(bar, window=snapshot.window, taskbar=shell)
        refined, target = bar.bind(action, taskbar_editor=taskbar_editor, allow_hit=allow_hit)
        if target:
            return bar, refined, target
        if explicit_bar:
            raise TargetConflict("The requested taskbar icon was not verified.", feedback="taskbar")
        if over_bar and action.type == "click" and bar.at(action.x, action.y):
            raise TargetConflict("The named taskbar button does not match the proposed point.")
        return snapshot, action, None

    def current(self, snapshot: ControlSnapshot, target: Control) -> bool:
        if self.foreground() != snapshot.window:
            return False
        if snapshot.taskbar and (not self.taskbar or self.taskbar() != snapshot.taskbar):
            return False
        owner = snapshot.taskbar or snapshot.window
        return self.top_window(*target.center) == owner[0]

    async def verify(self, snapshot: ControlSnapshot, target: Control) -> bool:
        def check(client, valid):
            return (self.current(snapshot, target) and bool(client.resolve(target, snapshot.size))
                    and valid() and self.current(snapshot, target))
        return bool(await self._call(check, 0.5))

    async def read_effect(self, snapshot: ControlSnapshot, target: Control) -> str:
        """Read a specific post-click state without relaxing the identity check for dispatch."""
        if target.state not in (0, 1) or target.pattern not in ("Toggle", "SelectionItem"):
            return "unknown"
        expected = replace(target, state=1 - target.state if target.pattern == "Toggle" else 1)

        def read(client, valid):
            if not valid() or not self.current(snapshot, target):
                return "unknown"
            if client.resolve(expected, snapshot.size) and valid() and self.current(snapshot, target):
                return "toggled" if target.pattern == "Toggle" else "selected"
            if client.resolve(target, snapshot.size) and valid() and self.current(snapshot, target):
                return "unchanged"
            return "unknown"

        return await self._call(read, 0.15) or "unknown"

    async def activate(self, snapshot: ControlSnapshot, target: Control, allowed: Callable[[], bool]) -> ActionResult:
        def send(client, valid):
            def permitted():
                return valid() and allowed() and self.current(snapshot, target)
            if (snapshot.taskbar or snapshot.status != "ready" or target not in snapshot.items or not target.enabled
                    or not target.pattern or not permitted()):
                return None
            node = client.resolve(target, snapshot.size)
            return client.activate(node, target, permitted) if node else None

        return await self._call(send, 1.0) or ActionResult(
            False, "UIA target unavailable or activation uncertain. No retry.", cancelled=True,
        )

    def close(self) -> None:
        self._closed.set()
        self._jobs.put(None)
