import ctypes
import types
from types import SimpleNamespace

import pytest

from openskydive.actions import Action
from openskydive.backends import real


pytestmark = pytest.mark.skipif(not real.IS_WIN, reason="Windows input path tests")


class FakeTime:
    def sleep(self, seconds):
        return None


class FakeUser32:
    def __init__(self, scan_map=None, cursor_result=1):
        self.scan_map = scan_map or {}
        self.cursor_result = cursor_result
        self.cursor_calls = []

    def VkKeyScanW(self, ch):
        return self.scan_map.get(ch, -1)

    def SetCursorPos(self, x, y):
        self.cursor_calls.append((x, y))
        return self.cursor_result


def make_runtime():
    return real.RealRuntime.__new__(real.RealRuntime)


def test_shared_hud_masks_the_observed_and_moved_window_without_rescaling(monkeypatch):
    from PIL import Image
    rt = make_runtime()
    rt._capture_windows = lambda: Image.new("RGB", (3840, 2160), "white")
    positions = iter([(3200, 1650, 3800, 2030), (3400, 1750, 3800, 2050)])
    rt._shared_hud_bounds = lambda: next(positions, None)
    frame = rt._capture_sync()
    assert frame.size == (3840, 2160)
    for x, y in [(3200, 1650), (3705, 1781), (3705, 1910), (3799, 2049)]:
        assert frame.getpixel((x, y)) == (40, 40, 40)
        assert rt.input_obscured(Action("click", x=x, y=y), frame)
    assert frame.getpixel((3100, 1850)) == (255, 255, 255)
    assert not rt.input_obscured(Action("click", x=3705, y=2112), frame)
    assert rt.input_obscured(Action("drag", x=100, y=100, to_x=3705, to_y=1800), frame)
    assert not rt.input_obscured(Action("click", x=3705, y=1800))
    rt._shared_hud_bounds = lambda: (50, 80, 150, 180)
    rt._move_to_win = lambda *args, **kwargs: pytest.fail("must stop before a real pointer move")
    for kind in ("click", "right_click", "double_click", "drag", "scroll", "move"):
        assert rt._execute_windows(Action(kind, x=100, y=100), speed=0).cancelled


def test_hud_lookup_requires_the_visible_launching_shell_and_clips_bounds(monkeypatch):
    rt = make_runtime()
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    monkeypatch.setenv("OPENSKYDIVE_HUD_ALLOW_CAPTURE", "1")
    rt._window_identity = lambda hwnd: (hwnd, 91 if hwnd != 1 else 123)
    rt._detect_size = lambda: (3840, 2160)

    def bounds(hwnd, ptr):
        assert hwnd == 3
        rect = ptr._obj
        rect.left, rect.top, rect.right, rect.bottom = 3333, 2000, 4150, 2400
        return True

    user32 = SimpleNamespace(
        FindWindowExW=lambda parent, prev, cls, title: {None: 1, 1: 2, 2: 3}.get(prev),
        IsWindowVisible=lambda hwnd: hwnd != 2, GetWindowRect=bounds,
    )
    monkeypatch.setattr(real, "_user32", user32)
    assert rt._shared_hud_bounds() == (3333, 2000, 3840, 2160)
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "37")
    assert rt._shared_hud_bounds() is None
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    monkeypatch.setenv("OPENSKYDIVE_HUD_ALLOW_CAPTURE", "0")
    assert rt._shared_hud_bounds() is None


@pytest.mark.parametrize("pid,owned", [(91, True), (17, False), (0, None)])
def test_capture_uses_the_owner_and_title_of_one_window(monkeypatch, pid, owned):
    rt = make_runtime()
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    rt._foreground_identity = lambda: (37, pid)
    rt._window_title_win = lambda hwnd: f"openskydive {hwnd}"
    rt.foreground_window_title = lambda: "fallback"
    assert rt.capture_foreground() == ("openskydive 37", owned)
    monkeypatch.delenv("OPENSKYDIVE_SHELL_PID")
    assert rt.capture_foreground() == ("fallback", None)


@pytest.mark.parametrize("case", ["ok", "later_motion", "held", "additional_press", "other_app", "no_shell", "inactive"])
def test_only_one_physical_shell_click_can_belong_to_the_approval(monkeypatch, case):
    rt = make_runtime()
    hook = rt._mouse_hook = real._PhysicalMouseHook()
    hook.active = case != "inactive"
    hook.last_pos = (400, 800)
    hook.seq = 25
    hook.press_count = 7 if case == "additional_press" else 6
    hook.left_press_seq = 24 if case == "later_motion" else 25
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    if case == "no_shell":
        monkeypatch.delenv("OPENSKYDIVE_SHELL_PID")
    rt._top_window = lambda x, y: 37
    rt._window_identity = lambda hwnd: (hwnd, 99 if case == "other_app" else 91)
    rt.mouse_button_down = lambda: case == "held"
    assert rt.approval_click_seq(5) == (25 if case == "ok" else None)


def capture_inputs(monkeypatch, *, fail_at=None):
    calls = []

    def fake_send(inputs):
        snapshot = []
        for inp in inputs:
            if inp.type == 0:
                snapshot.append(("mouse", int(inp.mi.dwFlags), int(inp.mi.mouseData)))
            else:
                snapshot.append(("key", int(inp.ki.wVk), int(inp.ki.wScan), int(inp.ki.dwFlags)))
        calls.append(snapshot)
        if fail_at is not None and len(calls) == fail_at:
            raise OSError("injection blocked")

    monkeypatch.setattr(real, "_send_inputs", fake_send)
    return calls


def test_windows_input_struct_layout_matches_pointer_size():
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(real.MOUSEINPUT) == 32
        assert ctypes.sizeof(real.KEYBDINPUT) == 24
        assert ctypes.sizeof(real.HARDWAREINPUT) == 8
        assert ctypes.sizeof(real.INPUT) == 40
        assert real.MOUSEINPUT.dwExtraInfo.offset == 24
        assert real.KEYBDINPUT.dwExtraInfo.offset == 16
        assert real.INPUT.u.offset == 8
    else:
        assert ctypes.sizeof(real.INPUT) == 28


def test_send_inputs_checks_injected_count(monkeypatch):
    monkeypatch.setattr(real, "_user32", SimpleNamespace(SendInput=lambda n, arr, size: 0))
    with pytest.raises(OSError, match="SendInput"):
        real._send_inputs([real._key_input(vk=0x41, flags=0)])

    monkeypatch.setattr(real, "_user32", SimpleNamespace(SendInput=lambda n, arr, size: n))
    real._send_inputs([real._key_input(vk=0x41, flags=0)])


def test_resolve_vk_handles_named_letters_punctuation_and_unknown(monkeypatch):
    fake = FakeUser32(scan_map={":": 0x01BA})
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    assert rt._resolve_vk("ctrl") == (0x11, False)
    assert rt._resolve_vk("f12") == (0x7B, False)
    assert rt._resolve_vk("A") == (ord("A"), False)
    assert rt._resolve_vk("7") == (ord("7"), False)
    assert rt._resolve_vk(":") == (0xBA, True)
    with pytest.raises(ValueError):
        rt._resolve_vk("@")
    with pytest.raises(ValueError):
        rt._resolve_vk("not-a-key")


def test_press_chord_presses_and_releases_in_order(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    rt._press_chord_win("ctrl+shift+s")
    flat = [item for call in calls for item in call]
    scan = lambda vk: int(real._user32.MapVirtualKeyW(vk, 0))
    assert flat == [
        ("key", 0x11, scan(0x11), 0),
        ("key", 0x10, scan(0x10), 0),
        ("key", 0x53, scan(0x53), 0),
        ("key", 0x53, scan(0x53), real.KEYEVENTF_KEYUP),
        ("key", 0x10, scan(0x10), real.KEYEVENTF_KEYUP),
        ("key", 0x11, scan(0x11), real.KEYEVENTF_KEYUP),
    ]


def test_press_chord_releases_remaining_keys_if_one_release_fails(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch, fail_at=4)
    rt = make_runtime()
    with pytest.raises(OSError):
        rt._press_chord_win("ctrl+shift+s")
    flat = [item for call in calls for item in call]
    key_ups = [item[1] for item in flat if item[0] == "key" and item[3] & real.KEYEVENTF_KEYUP]
    assert key_ups == [0x53, 0x10, 0x11]


def test_type_win_unicode_bmp_and_surrogate_pairs(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    rt._type_win("A中😀\n")
    flat = [item for call in calls for item in call]
    scans = [item[2] for item in flat if item[0] == "key" and item[1] == 0]
    assert scans == [65, 65, 0x4E2D, 0x4E2D, 0xD83D, 0xD83D, 0xDE00, 0xDE00]
    enter_scan = int(real._user32.MapVirtualKeyW(0x0D, 0))
    assert flat[-2:] == [
        ("key", 0x0D, enter_scan, 0),
        ("key", 0x0D, enter_scan, real.KEYEVENTF_KEYUP),
    ]


@pytest.mark.parametrize("text,accepted", [("test", 0), ("test", 2), ("中😀", 1)])
def test_typing_stops_on_a_stale_destination_even_for_short_text(monkeypatch, text, accepted):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    checks = iter([True] * accepted + [False])
    result = rt._execute_windows(Action(type="type", text=text), speed=0, target_guard=lambda: next(checks))
    assert not result.ok and result.cancelled
    assert len(calls) == accepted
    assert not rt._execute_windows(Action(type="key", keys="enter"), speed=0, target_guard=lambda: False).ok
    assert len(calls) == accepted


@pytest.mark.parametrize("root,pid,menu,expected", [(10, 100, 0, 11), (12, 100, 0, 0),
                                                   (10, 101, 0, 0), (10, 100, 12, 0)])
def test_editor_child_must_belong_to_the_pinned_window(monkeypatch, root, pid, menu, expected):
    def thread_info(thread, pointer):
        info = pointer._obj
        assert thread == 0 and info.cbSize == ctypes.sizeof(real._GUITHREADINFO)
        info.hwndActive, info.hwndFocus, info.hwndMenuOwner = 10, 11, menu
        return True

    def window_thread(hwnd, pointer):
        assert hwnd == 11
        pointer._obj.value = pid
        return 123

    fake = SimpleNamespace(GetGUIThreadInfo=thread_info, GetAncestor=lambda hwnd, flag: root,
                           GetWindowThreadProcessId=window_thread)
    monkeypatch.setattr(real, "_user32", fake)
    assert real.RealRuntime._keyboard_focus((10, 100)) == expected
    assert not real.RealRuntime._keyboard_focus((12, 100))


def test_windows_editor_guard_uses_process_and_releases_query_handle(monkeypatch):
    window = (50, 90)
    closed = []
    path = r"C:\Apps\Sublime_Text.exe"
    rt = make_runtime()
    monkeypatch.setattr(rt, "_foreground_identity", lambda: window)

    def query(handle, flags, buffer, size):
        if path is None:
            return False
        buffer.value = path
        return True

    kernel = SimpleNamespace(OpenProcess=lambda access, inherit, pid: 25 if pid == 90 else 0,
                             QueryFullProcessImageNameW=query, CloseHandle=closed.append)
    monkeypatch.setattr(real, "_kernel32", kernel)
    assert rt.editor_window_role((50, 12), "sublime text") == "unknown"
    assert rt.editor_window_role(window, "sublime text") == "editor"
    path = r"C:\Apps\Other_Sublime_Text.exe"
    assert rt.editor_window_role(window, "sublime text") == "other"
    path = r"C:\Windows\SearchHost.exe"
    assert rt.editor_window_role(window, "sublime text") == "search"
    path = None
    assert rt.editor_window_role(window, "sublime text") == "unknown"
    assert closed == [25] * 4


def test_windows_scroll_sign_and_zero_amount(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()

    result = rt._execute_windows(Action(type="scroll", amount=2), speed=0)
    assert result.ok
    deltas = [ctypes.c_int32(item[2]).value for call in calls for item in call if item[0] == "mouse"]
    assert deltas == [-120, -120]
    assert all(item[1] == real.MOUSEEVENTF_WHEEL for call in calls for item in call)

    calls.clear()
    result = rt._execute_windows(Action(type="scroll", amount=-1), speed=0)
    assert result.ok
    deltas = [ctypes.c_int32(item[2]).value for call in calls for item in call if item[0] == "mouse"]
    assert deltas == [120]

    calls.clear()
    result = rt._execute_windows(Action(type="scroll", amount=0), speed=0)
    assert result.ok
    assert calls == []


def test_click_releases_button_if_up_fails(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch, fail_at=2)
    rt = make_runtime()
    rt._move_to_win = lambda x, y, speed: None
    result = rt._execute_windows(Action(type="click", x=10, y=20), speed=0)
    assert not result.ok
    flags = [item[1] for call in calls for item in call if item[0] == "mouse"]
    assert flags == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


def test_drag_releases_button_when_cursor_move_fails(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    monkeypatch.setattr(real, "_user32", FakeUser32(cursor_result=0))
    rt = make_runtime()
    rt._move_to_win = lambda x, y, speed: None
    rt._cursor_pos_win = lambda: (10, 10)
    result = rt._execute_windows(Action(type="drag", x=10, y=10, to_x=80, to_y=80), speed=0)
    assert not result.ok
    flags = [item[1] for call in calls for item in call if item[0] == "mouse"]
    assert flags == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


def test_move_interpolation_and_instant_mode(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    rt._cursor_pos_win = lambda: (0, 0)

    rt._move_to_win(100, 50, 1000)
    assert len(fake.cursor_calls) > 2
    assert fake.cursor_calls[-1] == (100, 50)
    assert all(isinstance(x, int) and isinstance(y, int) for x, y in fake.cursor_calls)

    fake.cursor_calls.clear()
    rt._move_to_win(5, 6, 0)
    assert fake.cursor_calls == [(5, 6)]


def test_click_aborts_on_mid_move_mouse_takeover(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    # Start at (0, 0), follow first SetCursorPos, then user yanks cursor far away to (500, 500).
    cursor_state = [(0, 0)]

    def fake_set(x, y):
        fake.cursor_calls.append((x, y))
        cursor_state[0] = (500, 500) if len(fake.cursor_calls) >= 2 else (x, y)
        return 1

    fake.SetCursorPos = fake_set
    rt._cursor_pos_win = lambda: cursor_state[0]

    result = rt._execute_windows(Action(type="click", x=200, y=200), speed=1000, takeover_guard=True)
    assert not result.ok
    assert result.cancelled
    assert "takeover" in result.detail.lower()
    # Must NEVER click after user yanked the cursor away.
    assert calls == []
    assert len(fake.cursor_calls) == 2


def test_drag_releases_button_on_mid_drag_mouse_takeover(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    rt._move_to_win = lambda x, y, speed, **kwargs: None
    cursor_state = [(10, 10)]

    def fake_set(x, y):
        fake.cursor_calls.append((x, y))
        cursor_state[0] = (800, 800) if len(fake.cursor_calls) >= 2 else (x, y)
        return 1

    fake.SetCursorPos = fake_set
    rt._cursor_pos_win = lambda: cursor_state[0]

    result = rt._execute_windows(
        Action(type="drag", x=10, y=10, to_x=200, to_y=200),
        speed=1000,
        takeover_guard=True,
    )
    assert not result.ok
    assert result.cancelled
    flags = [item[1] for call in calls for item in call if item[0] == "mouse"]
    assert flags == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


@pytest.mark.parametrize("guard_ok", [True, False])
def test_target_change_or_clipped_cursor_cancels_before_button_down(monkeypatch, guard_ok):
    calls = capture_inputs(monkeypatch)
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    rt._cursor_pos_win = lambda: (900, 500)
    rt.physical_mouse_seq = lambda: 0
    result = rt._execute_windows(Action(type="click", x=120, y=240), speed=0,
                                 takeover_guard=True, target_guard=lambda: guard_ok)
    assert not result.ok and result.cancelled
    assert ("did not reach" if guard_ok else "target changed") in result.detail
    assert fake.cursor_calls == [(120, 240), (900, 500)]
    assert not calls


def test_instant_click_teleports_and_restores_cursor(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    rt._cursor_pos_win = lambda: (900, 500)
    rt.physical_mouse_seq = lambda: 0

    result = rt._execute_windows(Action(type="click", x=120, y=240), speed=0, takeover_guard=True)
    assert result.ok
    # Teleported to (120, 240), clicked, and restored back to user's (900, 500).
    assert fake.cursor_calls == [(120, 240), (900, 500)]
    flags = [item[1] for call in calls for item in call if item[0] == "mouse"]
    assert flags == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


def test_route_a_one_shot_ownership_never_auto_reclaims_and_resumes_explicitly(tmp_path):
    import asyncio
    from openskydive.agent import AgentEngine
    from openskydive.backends.virtual import VirtualRuntime
    from openskydive.config import Settings
    from openskydive.providers.base import Provider
    from openskydive.store import Store

    class OneStepProvider(Provider):
        name = "one-step"
        streaming = True

        async def stream_raw(self, ctx):
            await asyncio.sleep(0.08)
            yield '{"action": {"type": "done", "text": "resumed ok"}}'

    class PhysTakeoverRuntime(VirtualRuntime):
        mode = "real"

        def __init__(self):
            super().__init__()
            self._seq = 1
            self._calls = 0

        def cursor_pos(self):
            return (100, 100)

        def physical_mouse_seq(self):
            self._calls += 1
            # Bump physical sequence on second check to simulate real hardware mouse event.
            return 2 if self._calls >= 2 else 1

    async def scenario():
        rt = PhysTakeoverRuntime()
        store = Store(tmp_path / "route_a.db")
        events = []
        paused_ev = asyncio.Event()

        async def on_ev(ev):
            events.append(ev)
            if ev["type"] == "state" and ev["data"].get("state") == "paused":
                paused_ev.set()

        engine = AgentEngine(
            Settings(provider="mock", step_delay_ms=0, cursor_speed=0, takeover_guard=True),
            rt,
            store,
            broadcaster=on_ev,
            provider=OneStepProvider(),
        )
        engine.start_task("finish after resume")
        await asyncio.wait_for(paused_ev.wait(), timeout=2.0)
        # Must remain paused (USER_OWNED) even after waiting 0.9s — NEVER auto-reclaim!
        await asyncio.sleep(0.9)
        assert engine.state == "paused"
        assert engine.status()["ownership"] == "user"
        assert await engine.resume() is True
        await asyncio.wait_for(engine._runner, timeout=3.0)
        assert engine.session is not None and engine.session.status == "done"
        assert any(e["type"] == "state" and e["data"].get("reason") == "user_resumed" for e in events)
        store.close()

    asyncio.run(scenario())


def test_route_a_focus_guard_blocks_typing_into_protected_window(tmp_path):
    import asyncio
    from openskydive.agent import AgentEngine
    from openskydive.backends.virtual import VirtualRuntime
    from openskydive.config import Settings
    from openskydive.providers.base import Provider
    from openskydive.store import Store

    class TypeThenDoneProvider(Provider):
        name = "type-then-done"
        streaming = True

        def __init__(self):
            super().__init__()
            self.turn = 0

        async def stream_raw(self, ctx):
            self.turn += 1
            if self.turn == 1:
                yield '{"action": {"type": "key", "keys": "meta"}}'
            elif self.turn == 2:
                yield '{"action": {"type": "type", "text": "stray text"}}'
            else:
                yield '{"action": {"type": "done", "text": "stopped cleanly"}}'

    class ProtectedFocusRuntime(VirtualRuntime):
        mode = "real"

        def foreground_window_title(self):
            return "OpenSkydive — Desktop Control"

    async def scenario():
        rt = ProtectedFocusRuntime()
        store = Store(tmp_path / "focus_guard.db")
        events = []

        async def on_ev(ev):
            events.append(ev)

        engine = AgentEngine(
            Settings(provider="mock", step_delay_ms=0, cursor_speed=0, takeover_guard=False, focus_guard=True),
            rt,
            store,
            broadcaster=on_ev,
            provider=TypeThenDoneProvider(),
        )
        res = await asyncio.wait_for(engine.run_task("open notepad and write hello"), timeout=3.0)
        assert res["status"] == "done"
        key_evs = [e for e in events if e["type"] == "action" and e["data"]["action"]["type"] == "key"]
        assert len(key_evs) == 1
        assert key_evs[0]["data"]["ok"] is True
        type_evs = [e for e in events if e["type"] == "action" and e["data"]["action"]["type"] == "type"]
        assert len(type_evs) == 1
        assert type_evs[0]["data"]["ok"] is False
        assert "focus guard" in type_evs[0]["data"]["detail"].lower()
        store.close()

    asyncio.run(scenario())


def test_applescript_escape_quotes_and_newlines():
    assert real.RealRuntime._applescript_escape('a"b\\c\nd\re') == 'a\\"b\\\\c\\nd\\ne'


@pytest.mark.parametrize("sharing", [None, "0", "1"])
def test_overlay_click_through_sets_pointer_safe_ctypes_signatures(monkeypatch, sharing):
    from openskydive.backends import overlay

    if sharing is None:
        monkeypatch.delenv("OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE", raising=False)
    else:
        monkeypatch.setenv("OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE", sharing)
    calls = {}

    class Callable:
        def __init__(self, impl):
            self.impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self.impl(*args)

    def get_ancestor(hwnd, flag):
        calls["get_ancestor"] = (hwnd, flag)
        return 0x123456789

    def get_long(hwnd, index):
        calls["get_long"] = (hwnd, index)
        return 0x100

    def set_long(hwnd, index, style):
        calls["set_long"] = (hwnd, index, style)
        return 0x100

    get_ancestor_fn = Callable(get_ancestor)
    get_long_fn = Callable(get_long)
    set_long_fn = Callable(set_long)
    fake_user32 = SimpleNamespace(
        GetAncestor=get_ancestor_fn,
        GetWindowLongW=get_long_fn,
        SetWindowLongW=set_long_fn,
        SetWindowDisplayAffinity=Callable(lambda hwnd, flag: calls.update(affinity=(hwnd, flag))),
    )
    fake_ctypes = types.SimpleNamespace(
        windll=SimpleNamespace(user32=fake_user32),
        c_int=ctypes.c_int,
    )
    monkeypatch.setattr(overlay, "ctypes", fake_ctypes)

    class FakeRoot:
        def winfo_id(self):
            return 0x1111

    overlay.ScreenOverlay._make_click_through(FakeRoot())
    from ctypes import wintypes

    assert get_ancestor_fn.argtypes == [wintypes.HWND, wintypes.UINT]
    assert get_ancestor_fn.restype is wintypes.HWND
    assert get_long_fn.argtypes == [wintypes.HWND, ctypes.c_int]
    assert get_long_fn.restype is wintypes.LONG
    assert set_long_fn.argtypes == [wintypes.HWND, ctypes.c_int, wintypes.LONG]
    assert set_long_fn.restype is wintypes.LONG
    assert calls["get_ancestor"][1] == 2
    assert calls["set_long"][0] == 0x123456789
    expected = 0x00080000 | 0x00000020 | 0x08000000 | 0x00000080
    assert (calls["set_long"][2] & expected) == expected
    assert calls.get("affinity") == (None if sharing == "1" else (0x123456789, 0x11))
