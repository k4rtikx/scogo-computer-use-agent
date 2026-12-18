"""Read-only editor checks that run inside the Windows UI Automation worker."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable

from ..ui_elements import EditorFocus, WindowId


_MAX_UNITS = 4096
_MAX_INSERTION = 256
_AUXILIARY = re.compile(
    r"\b(search|find|replace|terminal|command|filter|go to|file name|address|password)"
    r"(?:box|input|edit|field|bar|what)?\b"
    r"|搜索|查找|替换|终端|命令|筛选|转到|文件名|地址|密码", re.I,
)


def caret_extent(u: Any, caret: Any) -> tuple[int, int] | None:
    """Measure both sides without fetching document text or moving the actual caret."""
    span = caret.Clone()
    left = -span.MoveEndpointByUnit(u.TextPatternRangeEndpoint_Start, u.TextUnit_Character, -(_MAX_UNITS + 1))
    right = span.MoveEndpointByUnit(u.TextPatternRangeEndpoint_End, u.TextUnit_Character, _MAX_UNITS + 1)
    if 0 <= left <= _MAX_UNITS and 0 <= right <= _MAX_UNITS:
        return left, right
    return None


def compare_insertion(u: Any, caret: Any, before: EditorFocus, after: EditorFocus,
                      expected: str) -> str:
    """Read only a newly inserted range. A pre-existing suffix cannot count as a write."""
    if (not expected or len(expected) > _MAX_INSERTION or not expected.isprintable()
            or before.extent is None or after.extent is None
            or not before.runtime_id or before.runtime_id != after.runtime_id or before.handle != after.handle):
        return "unknown"
    # UIA character units can differ from code points for surrogate pairs and
    # combining sequences. Do not infer a mismatch from such a length alone.
    left, right = before.extent
    length = len(expected)
    if after.extent != (left + length, right):
        variable_units = any(ord(c) > 0xFFFF or unicodedata.category(c).startswith("M") for c in expected)
        return "unknown" if variable_units else "mismatch"
    span = caret.Clone()
    moved = span.MoveEndpointByUnit(u.TextPatternRangeEndpoint_Start, u.TextUnit_Character, -length)
    if moved != -length:
        return "unknown"
    limit = len(expected.encode("utf-16-le")) // 2
    text = span.GetText(limit + 1)
    if text is None:
        return "unknown"
    return "matched" if text == expected else "mismatch"


def inspect_focus(client: Any, window: WindowId, handle: int, valid: Callable[[], bool],
                  before: EditorFocus | None = None, expected: str = "") -> tuple[EditorFocus, str] | None:
    """Return no evidence on a contradiction. Never return a node, label or text."""
    api, u = client.api, client.u
    node = api.GetFocusedElement()
    if (not node or node.CurrentProcessId != window[1] or not node.CurrentHasKeyboardFocus
            or node.CurrentIsPassword or not node.CurrentIsEnabled or node.CurrentIsOffscreen):
        return None
    identity = tuple(node.GetRuntimeId() or ())
    if not identity or (before and (before.runtime_id != identity or before.handle != handle)):
        return None
    focus = EditorFocus(handle, identity)
    kind = node.CurrentControlType
    if _AUXILIARY.search(node.CurrentName or "") or _AUXILIARY.search(node.CurrentAutomationId or ""):
        return None
    if kind in {u.UIA_CustomControlTypeId, u.UIA_PaneControlTypeId, u.UIA_WindowControlTypeId}:
        # Custom-rendered editors may expose only the host. Keep the pin but
        # never read the host's text or assume that the write succeeded.
        return focus, "unknown"
    if kind not in {u.UIA_EditControlTypeId, u.UIA_DocumentControlTypeId}:
        return None
    prop = node.GetCurrentPropertyValue
    if not valid():
        return None
    if prop(u.UIA_IsValuePatternAvailablePropertyId) and prop(u.UIA_ValueIsReadOnlyPropertyId):
        return None
    if not prop(u.UIA_IsTextPatternAvailablePropertyId):
        return focus, "unknown"
    pattern = node.GetCurrentPattern(u.UIA_TextPatternId).QueryInterface(u.IUIAutomationTextPattern)
    selection = pattern.GetSelection()
    if not selection or selection.Length == 0:
        return focus, "unknown"
    if selection.Length != 1:
        return None
    caret = selection.GetElement(0)
    if caret.CompareEndpoints(u.TextPatternRangeEndpoint_Start, caret, u.TextPatternRangeEndpoint_End) != 0:
        return None  # A plain entry must not overwrite selected text.
    if caret.GetAttributeValue(u.UIA_IsReadOnlyAttributeId) is True:
        return None
    focus = EditorFocus(handle, identity, caret_extent(u, caret))
    if not valid() or not node.CurrentHasKeyboardFocus or node.CurrentIsPassword:
        return None
    verdict = compare_insertion(u, caret, before, focus, expected) if before else "unknown"
    return (focus, verdict) if valid() and node.CurrentHasKeyboardFocus else None
