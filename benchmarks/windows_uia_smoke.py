"""Verify UI Automation on a disposable, non-activating Win32 window.

Run with python -m benchmarks.windows_uia_smoke on an interactive Windows desktop.
No screen capture, external model, pointer injection or keyboard input is involved.
"""

import asyncio
import ctypes
import os
import sys
import threading
from concurrent.futures import Future
from ctypes import wintypes as w

from openskydive.backends.real import RealRuntime, _enable_dpi_awareness
from openskydive.backends.windows_uia import WindowsControls
from openskydive.backends.windows_text import caret_extent, compare_insertion
from openskydive.ui_elements import EditorFocus


def fixture(ready: Future, stop: threading.Event) -> None:
    ui = ctypes.windll.user32
    ui.CreateWindowExW.argtypes = [
        w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, *([ctypes.c_int] * 4),
        w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID,
    ]
    ui.CreateWindowExW.restype = w.HWND
    ui.DestroyWindow.argtypes = [w.HWND]
    ui.SetLayeredWindowAttributes.argtypes = [w.HWND, w.DWORD, w.BYTE, w.DWORD]
    ui.ShowWindow.argtypes = [w.HWND, ctypes.c_int]
    parent = None
    try:
        # WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TOPMOST
        parent = ui.CreateWindowExW(0x08080088, "STATIC", "UIA fixture", 0x80000000,
                                    120, 120, 420, 300, None, None, None, None)
        if not parent or not ui.SetLayeredWindowAttributes(parent, 0, 1, 2):
            raise ctypes.WinError()
        handles = {}
        for index, (name, kind, style) in enumerate([
            ("Sample", "BUTTON", 0), ("Choice", "BUTTON", 3), ("Mode", "BUTTON", 9),
            ("Disabled", "BUTTON", 0x08000000), ("Password", "EDIT", 0x20),
            ("", "EDIT", 0x04),
        ]):
            child = ui.CreateWindowExW(0, kind, name, 0x50000000 | style,
                                       20, 10 + index * 46, 240, 36, parent, index + 1, None, None)
            if not child:
                raise ctypes.WinError()
            handles[name] = child
        ui.ShowWindow(parent, 4)  # SW_SHOWNOACTIVATE
        ready.set_result((parent, handles))
        msg = w.MSG()
        while not stop.is_set():
            ui.MsgWaitForMultipleObjects(0, None, False, 50, 0x04FF)
            while ui.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                ui.TranslateMessage(ctypes.byref(msg))
                ui.DispatchMessageW(ctypes.byref(msg))
    except Exception as exc:
        if not ready.done():
            ready.set_exception(exc)
        else:
            raise
    finally:
        if parent:
            ui.DestroyWindow(parent)


async def check() -> None:
    _enable_dpi_awareness()
    ui = ctypes.windll.user32
    ui.GetWindowRect.argtypes = [w.HWND, ctypes.POINTER(w.RECT)]
    ui.SendMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    stop = threading.Event()
    ready = Future()
    thread = threading.Thread(target=fixture, args=(ready, stop), daemon=True)
    thread.start()
    try:
        parent, handles = ready.result(timeout=3)
        identity = (parent, os.getpid())
        size = (ui.GetSystemMetrics(0), ui.GetSystemMetrics(1))
        # Pin observation to our own HWND. Never inspect the user's foreground app.
        reader = WindowsControls(lambda: identity, RealRuntime._top_window)
        try:
            snapshot = await reader.observe(identity, size)
            assert snapshot.status == "ready", snapshot.status
            controls = {c.name: c for c in snapshot.items}
            assert len(snapshot.items) == 4
            assert set(controls) == {"Sample", "Choice", "Mode", "Disabled"}
            assert not controls["Disabled"].enabled
            assert controls["Sample"].pattern == "Invoke"
            assert controls["Mode"].pattern == "SelectionItem"
            for item in snapshot.items:
                rect = w.RECT()
                assert ui.GetWindowRect(handles[item.name], ctypes.byref(rect))
                assert item.center == ((rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2)
                assert reader.current(snapshot, item), f"Fixture is covered at {item.role}"
                assert await reader.verify(snapshot, item), (item.role, item.enabled, reader.status)
            choice = controls["Choice"]
            assert choice.pattern == "Toggle" and choice.state == 0
            # Change only our own synthetic checkbox via BM_SETCHECK.
            ui.SendMessageW(handles["Choice"], 0x00F1, 1, 0)
            assert not await reader.verify(snapshot, choice)
            fresh = await reader.observe(identity, size)
            updated = next(c for c in fresh.items if c.name == "Choice")
            assert updated.state == 1 and await reader.verify(fresh, updated)
            # Use only our own unfocused multiline edit. Construct a synthetic
            # caret inside a real UIA range without acquiring keyboard focus.
            edit = handles[""]

            def sample(offset, before=None, expected=""):
                def read(client, valid):
                    u = client.u
                    node = client.api.ElementFromHandle(edit)
                    pattern = node.GetCurrentPattern(u.UIA_TextPatternId).QueryInterface(u.IUIAutomationTextPattern)
                    caret = pattern.DocumentRange.Clone()
                    caret.MoveEndpointByRange(u.TextPatternRangeEndpoint_End, caret, u.TextPatternRangeEndpoint_Start)
                    if offset:
                        assert caret.Move(u.TextUnit_Character, offset) == offset
                    focus = EditorFocus(edit, tuple(node.GetRuntimeId()), caret_extent(u, caret))
                    status = compare_insertion(u, caret, before, focus, expected) if before else "unknown"
                    return focus, status
                return read

            def set_text(text):
                buf = ctypes.create_unicode_buffer(text)
                assert ui.SendMessageW(edit, 0x000C, 0, ctypes.addressof(buf))  # WM_SETTEXT

            set_text("left right")
            baseline = await reader._call(sample(5), 1.0)
            assert baseline and baseline[0].extent == (5, 5), baseline
            set_text("left abcdright")
            actual = await reader._call(sample(9, baseline[0], "abcd"), 1.0)
            assert actual and actual[1] == "matched", actual
            wrong = await reader._call(sample(9, baseline[0], "abce"), 1.0)
            assert wrong and wrong[1] == "mismatch", wrong
            set_text("left 你好right")
            unicode_check = await reader._call(sample(7, baseline[0], "你好"), 1.0)
            assert unicode_check and unicode_check[1] == "matched", unicode_check
            print("Passed: 4 physical centers, disabled state, password exclusion, stale state rejection, "
                  "matching English and Chinese insertions and mismatching editor ranges.")
        finally:
            reader.close()
    finally:
        stop.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("This check requires an interactive Windows desktop.")
    asyncio.run(check())
