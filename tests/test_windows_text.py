"""No operating-system focus, desktop contents or external models are used."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from openskydive.backends.windows_text import compare_insertion, inspect_focus
from openskydive.backends.windows_uia import WindowsControls
from openskydive.ui_elements import EditorFocus


WINDOW = (72, 80)
FOCUS = EditorFocus(91, (301, 302), (4, 3))
U = SimpleNamespace(
    TextPatternRangeEndpoint_Start=0, TextPatternRangeEndpoint_End=1, TextUnit_Character=0,
    UIA_DocumentControlTypeId=1, UIA_EditControlTypeId=2, UIA_CustomControlTypeId=3,
    UIA_PaneControlTypeId=4, UIA_WindowControlTypeId=5, UIA_TextPatternId=6,
    UIA_IsTextPatternAvailablePropertyId=7, UIA_IsValuePatternAvailablePropertyId=8,
    UIA_ValueIsReadOnlyPropertyId=9, UIA_IsReadOnlyAttributeId=10, IUIAutomationTextPattern=object(),
)


def document():
    node = Mock(CurrentProcessId=80, CurrentHasKeyboardFocus=True, CurrentIsPassword=False,
                CurrentIsEnabled=True, CurrentIsOffscreen=False, CurrentControlType=1,
                CurrentName="Document", CurrentAutomationId="editor")
    node.GetRuntimeId.return_value = FOCUS.runtime_id
    node.GetCurrentPropertyValue.side_effect = {7: True, 8: True, 9: False}.__getitem__
    pattern = node.GetCurrentPattern.return_value.QueryInterface.return_value
    selection = pattern.GetSelection.return_value
    selection.Length = 1
    caret = selection.GetElement.return_value
    caret.CompareEndpoints.return_value = 0
    caret.GetAttributeValue.return_value = False
    api = Mock()
    api.GetFocusedElement.return_value = node
    return SimpleNamespace(api=api, u=U), node, caret


@pytest.mark.parametrize("text", ["sample", "你好", "A  B!", "✈"])
def test_only_read_the_inserted_span_after_a_measured_caret_change(text):
    client, node, caret = document()
    span = caret.Clone.return_value
    span.MoveEndpointByUnit.side_effect = [-4, 3, -4 - len(text), 3, -len(text)]
    before, result = inspect_focus(client, WINDOW, 91, lambda: True)
    assert before == FOCUS and result == "unknown"
    span.GetText.assert_not_called()
    span.GetText.return_value = text
    after, result = inspect_focus(client, WINDOW, 91, lambda: True, before, text)
    assert result == "matched" and after.extent == (4 + len(text), 3)
    span.GetText.assert_called_once_with(len(text) + 1)
    node.GetCurrentPattern.return_value.QueryInterface.return_value.DocumentRange.GetText.assert_not_called()


@pytest.mark.parametrize("attr,value", [
    ("CurrentIsPassword", True), ("CurrentHasKeyboardFocus", False), ("CurrentIsEnabled", False),
    ("CurrentIsOffscreen", True), ("CurrentProcessId", 321), ("CurrentName", "Find"),
    ("CurrentName", "搜索文档"), ("CurrentAutomationId", "terminal"), ("CurrentControlType", 42),
])
def test_unsafe_fields_never_request_a_text_range(attr, value):
    client, node, _ = document()
    setattr(node, attr, value)
    assert inspect_focus(client, WINDOW, 91, lambda: True) is None
    node.GetCurrentPattern.assert_not_called()


@pytest.mark.parametrize("case", ["selection", "multiple", "readonly", "field_changed", "expired"])
def test_replacing_text_or_using_a_stale_field_is_not_supported(case):
    client, node, caret = document()
    if case == "selection":
        caret.CompareEndpoints.return_value = -1
    elif case == "multiple":
        node.GetCurrentPattern.return_value.QueryInterface.return_value.GetSelection.return_value.Length = 2
    elif case == "readonly":
        caret.GetAttributeValue.return_value = True
    elif case == "field_changed":
        node.GetRuntimeId.return_value = (10, 11)
    result = inspect_focus(client, WINDOW, 91, lambda: case != "expired", FOCUS, "sample")
    assert result is None or result[1] == "unknown"
    caret.Clone.return_value.GetText.assert_not_called()


def test_unsupported_or_large_editors_keep_focus_but_have_no_text_verdict():
    client, node, caret = document()
    caret.Clone.return_value.MoveEndpointByUnit.side_effect = [-4097, 8]
    focus, result = inspect_focus(client, WINDOW, 91, lambda: True)
    assert focus.extent is None and result == "unknown"
    node.CurrentControlType = U.UIA_CustomControlTypeId
    node.GetCurrentPattern.reset_mock()
    assert inspect_focus(client, WINDOW, 91, lambda: True) == (EditorFocus(91, FOCUS.runtime_id), "unknown")
    node.GetCurrentPattern.assert_not_called()


@pytest.mark.parametrize("extent", [(4, 3), (10, 3), (7, 2)])
def test_existing_duplicate_or_overwritten_text_cannot_pass(extent):
    caret = Mock()
    after = EditorFocus(91, FOCUS.runtime_id, extent)
    assert compare_insertion(U, caret, FOCUS, after, "abc") == "mismatch"
    caret.Clone.assert_not_called()


@pytest.mark.parametrize("case", ["late_match", "changed", "timeout", "mismatch"])
def test_post_dispatch_only_retries_a_read_and_pins_focus(case):
    async def scenario():
        keyboard = Mock(return_value=91)
        controls = WindowsControls(lambda: WINDOW, Mock(), keyboard_focus=keyboard)
        controls.status = "ready"
        values = [(FOCUS, "mismatch"), (FOCUS, "mismatch" if case == "mismatch" else "matched")]

        async def read(fn, timeout):
            if case == "changed":
                keyboard.return_value = 92
            return None if case == "timeout" else values.pop(0)

        controls._call = AsyncMock(side_effect=read)
        assert await controls.editor_focus(WINDOW, assisted=False) == EditorFocus(91)
        controls._call.assert_not_awaited()
        verdict = await controls.verify_insertion(WINDOW, FOCUS, "abc", lambda: True)
        assert verdict == {"late_match": "matched", "mismatch": "mismatch"}.get(case, "unknown")
        assert controls._call.await_count == (2 if case in {"late_match", "mismatch"} else 1)
    asyncio.run(scenario())
