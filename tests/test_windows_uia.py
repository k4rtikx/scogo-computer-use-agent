"""Windows control targeting tests. No input or capture on the user's desktop."""

import asyncio
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from openskydive.actions import Action
from openskydive.backends import real, windows_uia
from openskydive.ui_elements import Control, ControlSnapshot, TargetConflict


SAVE = Control((42, 78), "Button", "Save", (180, 120, 240, 180), True, "Invoke")
SCREEN = ControlSnapshot((12, 15), (3840, 2160), (SAVE,))
CLICK = Action("click", x=100, y=130, label="Save button")


def test_only_a_user_specified_name_can_redirect_a_click():
    assert SCREEN.bind(CLICK) == (CLICK, None)
    action, target = SCREEN.bind(CLICK, allow_hit=False)
    assert (action.x, action.y) == SAVE.center and target == SAVE
    assert SCREEN.bind(replace(CLICK, label="Save as"), allow_hit=False)[1] is None
    assert SCREEN.bind(replace(CLICK, label="Save!"), allow_hit=False)[1] is None
    assert SCREEN.bind(replace(CLICK, type="drag"))[1] is None
    assert not SAVE.contains(240, 150)
    assert not SAVE.contains(200, 180)
    assert replace(SCREEN, status="partial").bind(CLICK, allow_hit=False)[1] is None
    with pytest.raises(TargetConflict):
        replace(SCREEN, items=(SAVE, replace(SAVE, runtime_id=(42, 79)))).bind(CLICK, allow_hit=False)
    with pytest.raises(TargetConflict):
        replace(SCREEN, items=(replace(SAVE, enabled=False),)).bind(CLICK, allow_hit=False)
    with pytest.raises(TargetConflict):
        SCREEN.bind(replace(CLICK, x=3300), allow_hit=False)


@pytest.mark.parametrize("kind", ["right_click", "double_click"])
def test_secondary_pointer_actions_never_jump_to_a_generated_name(kind):
    outside = replace(CLICK, type=kind)
    assert SCREEN.bind(outside) == (outside, None)
    inside = replace(outside, x=185)
    assert SCREEN.bind(inside) == (inside, SAVE)
    with pytest.raises(TargetConflict) as exc:
        replace(SCREEN, items=(replace(SAVE, enabled=False),)).bind(inside)
    assert exc.value.feedback == "disabled"


def test_generic_hit_uses_one_foreground_control_and_never_promotes_its_name():
    click = Action("click", x=185, y=130)
    action, target = SCREEN.bind(click)
    assert target == SAVE and (action.x, action.y) == SAVE.center and not action.label
    assert SCREEN.bind(click, allow_hit=False) == (click, None)
    for kind in ("right_click", "double_click", "annotate"):
        assert SCREEN.bind(replace(click, type=kind))[1] is None
    assert replace(SCREEN, status="partial").bind(click)[1] is None
    assert replace(SCREEN, taskbar=(23, 17)).bind(click)[1] is None
    assert replace(SCREEN, items=(replace(SAVE, role="Edit"),)).bind(click)[1] is None
    separate = replace(SAVE, name="Discard", runtime_id=(42, 79), box=(250, 120, 310, 180))
    with pytest.raises(TargetConflict) as exc:
        replace(SCREEN, items=(SAVE, separate)).bind(replace(click, label="Discard"))
    assert exc.value.feedback == "mismatch"
    for box in ((182, 126, 199, 132), (206, 146, 218, 162)):
        other = replace(SAVE, name="Other", runtime_id=(42, 111), box=box)
        with pytest.raises(TargetConflict) as exc:
            replace(SCREEN, items=(SAVE, other)).bind(click)
        assert exc.value.feedback == "ambiguous"


@pytest.mark.parametrize("role,accessible,label", [
    ("Hyperlink", "2048 游戏 - 在线玩", "2048 游戏- 在线玩"),
    ("TabItem", "Document – Example", "Document –Example"),
    ("Button", "新建标签页 （Ctrl+T）", "新建标签页"),
    ("MenuItem", "Save as (Ctrl+Shift+S)", "Save as"),
])
def test_display_formatting_can_only_bind_a_unique_ordinary_hit(role, accessible, label):
    item = replace(SAVE, name=accessible, role=role)
    screen = replace(SCREEN, items=(item,))
    click = replace(CLICK, x=190, label=label)
    bound, target = screen.bind(click)
    assert target is item and (bound.x, bound.y) == item.center and bound.label == label
    assert screen.bind(click, allow_hit=False) == (click, None)
    assert screen.bind(replace(click, x=179))[1] is None
    assert screen.bind(replace(click, type="right_click"))[1] is None
    assert replace(screen, taskbar=(23, 17)).bind(click)[1] is None
    assert replace(screen, status="partial").bind(click)[1] is None
    with pytest.raises(TargetConflict):
        replace(screen, items=(replace(item, enabled=False),)).bind(click)
    other = replace(item, runtime_id=(78, 20), box=(450, 330, 510, 390))
    assert replace(screen, items=(item, other)).bind(click)[1] == item
    with pytest.raises(TargetConflict) as exc:
        replace(screen, items=(item, replace(other, name="Other", box=(200, 140, 220, 160)))).bind(click)
    assert exc.value.feedback == "ambiguous"


@pytest.mark.parametrize("role,accessible,label", [
    ("Button", "Save (Ctrl+S)", "Save (Ctrl+T)"),
    ("Button", "Save (cloud)", "Save"),
    ("Button", "New tab (Ctrl+T)", "+"),
    ("Hyperlink", "A-B", "A - B"),
    ("Hyperlink", "Guide - reference", "Guide"),
    ("TabItem", "Title - Home", "Title – Home"),
    ("Hyperlink", "Open (Ctrl+L)", "Open"),
])
def test_generated_descriptions_cannot_veto_a_unique_hit_or_supply_authority(role, accessible, label):
    item = replace(SAVE, name=accessible, role=role)
    screen = replace(SCREEN, items=(item,))
    click = replace(CLICK, x=190, label=label)
    action, target = screen.bind(click)
    assert target == item and (action.x, action.y) == item.center and action.label == label
    assert screen.bind(click, allow_hit=False) == (click, None)


def test_close_button_within_a_tab_binds_only_the_recheckable_child():
    tab = replace(SAVE, name="Page", role="TabItem", runtime_id=(99, 1), box=(20, 100, 251, 185))
    close = replace(SAVE, name="Close tab (Ctrl+W)")
    click = replace(CLICK, x=199, label="×")
    assert replace(SCREEN, items=(tab, close)).bind(click)[1] == close
    for unsafe in (replace(tab, enabled=False), replace(tab, box=close.box),
                   replace(tab, role="Button"), replace(tab, box=(20, 100, 202, 150))):
        with pytest.raises(TargetConflict):
            replace(SCREEN, items=(unsafe, close)).bind(click)


def test_reacquisition_requires_the_same_control_at_the_same_position():
    client = windows_uia._Client.__new__(windows_uia._Client)
    client.u = SimpleNamespace(tagPOINT=lambda x, y: (x, y))
    client.api = Mock()
    client.cache = object()
    client.roles = {1: "Button"}
    node = client.api.ElementFromPointBuildCache.return_value
    node.CachedControlType = 1
    for change in ({"name": "Delete"}, {"box": (181, 120, 241, 180)}, {"runtime_id": (1, 2)},
                   {"enabled": False}, {"pattern": ""}, {"role": "MenuItem"}):
        client.item = Mock(return_value=replace(SAVE, **change))
        assert client.resolve(SAVE, SCREEN.size) is None
    client.item = Mock(return_value=SAVE)
    assert client.resolve(SAVE, SCREEN.size) is node


@pytest.mark.parametrize("name,proposal", [
    ("Google Chrome - 1 running window", "Chrome"),
    ("Google Chrome - 2 running windows", "任务栏 Chrome 图标"),
    ("Microsoft Edge - 2 个正在运行的窗口", "Edge"),
    ("Editor - 3 open windows", "Editor icon"),
    ("Search", "搜索"),
    ("开始", "Start button"),
])
def test_taskbar_uses_whole_names_and_rechecks_the_shell_owner(name, proposal):
    async def scenario():
        shell = (210, 88)
        item = replace(SAVE, name=name, box=(2150, 2080, 2234, 2158))
        bar = ControlSnapshot(shell, SCREEN.size, (item,))
        controls = windows_uia.WindowsControls(lambda: SCREEN.window, Mock(return_value=shell[0]), lambda: shell)
        controls._call = AsyncMock(return_value=bar)
        snap, action, target = await controls.bind(
            SCREEN, Action("click", x=2125, y=2112, label=proposal), single_location=False)
        assert target == item and (action.x, action.y) == item.center
        assert snap.window == SCREEN.window and snap.taskbar == shell and controls.current(snap, item)
        controls.top_window.return_value = 55
        assert not controls.current(snap, item)
        controls.top_window.return_value = shell[0]
        controls.taskbar = lambda: (shell[0], shell[1] + 1)
        assert not controls.current(snap, item)
        controls.taskbar = lambda: shell
        controls.foreground = lambda: (33, 20)
        assert not controls.current(snap, item)
    asyncio.run(scenario())


def test_only_a_user_specified_taskbar_request_can_resolve_a_browser_category():
    async def scenario():
        shell = (210, 88)
        item = replace(SAVE, name="Google Chrome", box=(2150, 2080, 2234, 2158))
        controls = windows_uia.WindowsControls(lambda: SCREEN.window, Mock(return_value=shell[0]), lambda: shell)
        controls._call = AsyncMock(return_value=ControlSnapshot(shell, SCREEN.size, (item,)))
        click = Action("click", x=2190, y=2100, label="任务栏里的浏览器")
        with pytest.raises(TargetConflict):
            await controls.bind(SCREEN, click, single_location=False)
        assert (await controls.bind(SCREEN, click, single_location=False, allow_hit=False))[2] == item

    asyncio.run(scenario())


def test_localized_shell_labels_are_scoped_and_keep_the_distance_limit():
    search = replace(SAVE, name="Search", box=(134, 2070, 534, 2154))
    click = Action("click", x=718, y=2090, label="搜索")
    window = replace(SCREEN, items=(search,))
    assert window.bind(click)[1] is None
    bar = replace(window, taskbar=(5, 6))
    assert bar.bind(click)[1] == search
    with pytest.raises(TargetConflict):
        bar.bind(replace(click, x=719))
    with pytest.raises(TargetConflict):
        replace(bar, items=(search, replace(search, name="搜索", runtime_id=(1, 2)))).bind(click)


def test_taskbar_does_not_authorize_ambiguous_distant_or_unrelated_clicks():
    async def scenario():
        shell = (240, 100)
        item = replace(SAVE, name="Editor - 1 running window", box=(800, 2080, 884, 2158))
        bar = ControlSnapshot(shell, SCREEN.size, (item,))
        controls = windows_uia.WindowsControls(lambda: SCREEN.window, Mock(return_value=240), lambda: shell)
        click = Action("click", x=810, y=2120, label="Editor")
        for snapshot, proposal in (
            (replace(bar, items=(item, replace(item, runtime_id=(1, 2)))), click),
            (replace(bar, status="partial"), click),
            (bar, replace(click, x=3200)),
            (bar, replace(click, label="Edit")),
            (replace(bar, items=(replace(item, name="Editor - Work"),)), click),
        ):
            controls._call = AsyncMock(return_value=snapshot)
            with pytest.raises(TargetConflict) as exc:
                await controls.bind(SCREEN, proposal, single_location=False)
            assert not exc.value.feedback
        controls.top_window.return_value = SCREEN.window[0]
        controls._call = AsyncMock(side_effect=AssertionError("Unexpected taskbar access"))
        assert (await controls.bind(SCREEN, click, single_location=False))[2] is None
        assert (await controls.bind(SCREEN, CLICK, single_location=False, allow_hit=False))[2] == SAVE
    asyncio.run(scenario())


def test_explicit_taskbar_editor_needs_user_model_and_unique_shell_agreement():
    async def scenario():
        shell = (210, 88)
        item = replace(SAVE, name="Sublime Text - 1 running window", box=(1792, 2070, 1876, 2154))
        unrelated = replace(SAVE, name="Other", runtime_id=(3, 4), box=(2220, 2070, 2310, 2154))
        bar = ControlSnapshot(shell, SCREEN.size, (item, unrelated))
        controls = windows_uia.WindowsControls(lambda: SCREEN.window, Mock(return_value=shell[0]), lambda: shell)
        controls._call = AsyncMock(return_value=bar)
        point = Action("click", x=2269, y=2129, label="Sublime Text")
        with pytest.raises(TargetConflict):
            await controls.bind(SCREEN, point, single_location=False)
        for x, y in [(2269, 2129), (1881, 2122)]:
            snap, refined, target = await controls.bind(
                SCREEN, replace(point, x=x, y=y), single_location=False, taskbar_editor="sublime text")
            assert snap.taskbar == shell and target == item and (refined.x, refined.y) == (1834, 2112)
        for view, proposal in [
            (bar, replace(point, label="Other")),
            (bar, replace(point, type="double_click")),
            (replace(bar, status="partial"), point),
            (replace(bar, items=(unrelated,)), point),
            (replace(bar, items=(replace(item, enabled=False),)), point),
            (replace(bar, items=(item, replace(item, name="Sublime", runtime_id=(40, 41)))), point),
        ]:
            controls._call = AsyncMock(return_value=view)
            with pytest.raises(TargetConflict):
                await controls.bind(SCREEN, proposal, single_location=False, taskbar_editor="sublime text")
        controls.top_window.return_value = SCREEN.window[0]
        with pytest.raises(TargetConflict):
            await controls.bind(SCREEN, point, single_location=False, taskbar_editor="sublime text")
    asyncio.run(scenario())


def test_taskbar_candidates_never_use_native_activation():
    async def scenario():
        shell = (210, 88)
        controls = windows_uia.WindowsControls(lambda: SCREEN.window, lambda *_: shell[0], lambda: shell)
        client = Mock()

        async def dispatch(fn, timeout):
            return fn(client, lambda: True)

        controls._call = dispatch
        result = await controls.activate(replace(SCREEN, taskbar=shell), SAVE, lambda: True)
        assert result.cancelled and not result.ok
        client.activate.assert_not_called()
    asyncio.run(scenario())


@pytest.mark.parametrize("pattern,method,readback", [
    ("Invoke", "Invoke", None), ("SelectionItem", "Select", "CurrentIsSelected"),
    ("Toggle", "Toggle", "CurrentToggleState"),
])
def test_native_activation_checks_permission_and_reads_state(pattern, method, readback):
    client = windows_uia._Client.__new__(windows_uia._Client)
    client.u = Mock()
    node = Mock()
    handle = node.GetCurrentPattern.return_value.QueryInterface.return_value
    call = getattr(handle, method)
    target = replace(SAVE, pattern=pattern, state=0)
    assert client.activate(node, target, lambda: False).cancelled
    call.assert_not_called()
    if readback:
        setattr(handle, readback, 1)
    assert client.activate(node, target, lambda: True).ok
    call.assert_called_once()
    if readback:
        setattr(handle, readback, 0)
        result = client.activate(node, target, lambda: True)
        assert not result.ok and result.cancelled


def test_worker_timeout_invalidates_a_late_native_proposal(monkeypatch):
    async def scenario():
        release = threading.Event()
        finished = threading.Event()
        sent = Mock()

        def delayed(client, valid):
            release.wait(2)
            if valid():
                sent()
            finished.set()

        monkeypatch.setitem(sys.modules, "comtypes", SimpleNamespace(
            CoInitializeEx=lambda mode: None, COINIT_MULTITHREADED=0, CoUninitialize=lambda: None,
            __spec__=object(),
        ))
        monkeypatch.setattr(windows_uia, "_Client", Mock())
        controls = windows_uia.WindowsControls(lambda: SCREEN.window, lambda x, y: 12)
        try:
            assert await controls._call(delayed, 0.03) is None
            assert controls.status == "timeout"
            assert await controls._call(lambda *_: sent(), .1) is None
            release.set()
            assert await asyncio.to_thread(finished.wait, 1)
            sent.assert_not_called()
        finally:
            release.set()
            controls.close()
    asyncio.run(scenario())


def test_secondary_monitor_order_cannot_redirect_windows_capture(monkeypatch):
    runtime = real.RealRuntime.__new__(real.RealRuntime)
    monkeypatch.setattr(real, "IS_WIN", True)
    monkeypatch.setattr(real, "_user32", SimpleNamespace(GetSystemMetrics=lambda n: {0: 2, 1: 1, 80: 2}[n]),
                        raising=False)
    runtime._size = (1, 1)
    runtime._capture_windows_dxgi = Mock(side_effect=AssertionError("Wrong monitor"))
    shot = SimpleNamespace(size=(2, 1), rgb=bytes(6))
    grab = Mock(return_value=shot)
    runtime._thread_local = SimpleNamespace(mss=SimpleNamespace(monitors=[{}, {"left": -2000}], grab=grab))
    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace())
    assert runtime._capture_windows().size == (2, 1)
    grab.assert_called_once_with({"left": 0, "top": 0, "width": 2, "height": 1})
