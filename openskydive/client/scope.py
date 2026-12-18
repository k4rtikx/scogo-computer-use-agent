"""Client-owned restrictions. Only user input can narrow the current task."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from ..actions import Action
from ..grounding import single_click_request
from ..local_commands import editor_entry, editor_name, single_argument
from ..ui_elements import taskbar_target
from ..safety import CATEGORY_PATTERNS, KEY_RISK, POINTER_ACTIONS, downgrade_for_guide


# A conservative convenience for explicit location and no-control requests.
# This does not replace the user's Guide policy or approval of sensitive input.
_MARK = (
    r"定位(?:一下)?(?:$|(?=[\s，。！？]|.+(?:图标|按钮|位置)))|"
    r"\blocate\b|"
    r"标记(?![^。！？\n]{0,40}(?:为|成|已读|未读|星标|完成))|标一下|"
    r"\bmark\b(?![^\n]{0,60}\b(?:as|read|unread|complete|done|spam)\b)"
)
_WHERE_ZH = r"(?:在哪(?:里|儿|个位置)?|在什么位置)(?:呢|呀|啊)?[？?。！!\s]*$"
_WHERE_EN = r"where (?:is|are)|where's"
_LOCATION_QUESTION = re.compile(rf"{_WHERE_ZH}|\b(?:{_WHERE_EN})\b", re.I)
_TEXT_ONLY = re.compile(r"只(?:用|要|需)?(?:文字|口头|描述|告诉我)|\b(?:text only|verbally|in words)\b", re.I)
_READ_ONLY = re.compile(
    r"^(?:(?:请|麻烦|帮我|只需|只要|只|你能|能不能|给我|在屏幕上)\s*)*"
    rf"(?:(?:把|将).{{1,100}}?)?(?:{_MARK}|标注|标出|圈出|圈一下|指出|指给我看|指一下|告诉我.{{0,100}}在哪|高亮|只读)"
    rf"|{_WHERE_ZH}"
    r"|(?:不要|不许|不必|别|禁止)(?:直接|实际|帮我)?(?:点击|点按|操作|动鼠标|输入|修改|执行)"
    r"|^(?:(?:please|just|only|can you|could you)\s+)*"
    rf"(?:{_MARK}|annotate|highlight|point (?:out|to)|circle|show me where|{_WHERE_EN}|read[ -]only)\b"
    r"|\b(?:do not|don't|never|without)\s+(?:actually\s+)?(?:click|type|move|interact|operate|edit)\w*\b",
    re.IGNORECASE,
)

_REPAIR = re.compile(
    r"(?:等等|等一下|等一等|不对|说错了|改成|改为|换成|更正为|算了|还是"
    r"|\b(?:wait|no|actually|instead|on second thought|i mean|make that|change (?:it|that) to)\b)"
    r"[\s，。！？、；：,.!?:;…—-]*",
    re.I,
)


def _read_only_correction(text: str) -> str:
    """A final transcript can contain a complete request and its withdrawal."""
    clause = ""
    for cue in _REPAIR.finditer(text):
        if _READ_ONLY.match(text[cue.end():cue.end() + 256]):
            clause = text[cue.end():].strip()
    return clause


_GUIDE_INSTRUCTION = (
    "Read-only task. Locate the requested item using an annotation or answer the user. "
    "Do not click, move the pointer, type, launch apps or change the desktop. Ask if unclear."
)

_LOCATE = re.compile(
    rf"{_MARK}|指出|指给我看|指一下|圈出|圈一下|标出|标注|高亮|\b(point out|point to|annotate|highlight|circle|show me where)\b",
    re.I,
)
_MULTIPLE = re.compile(r"和|两个|多个|所有|各个|分别|然后|再|并且|都|、|\b(and|then|both|each|all|every|icons|buttons|items)\b", re.I)
_CANCEL_MARK = re.compile(
    r"(?:跳过|取消|不用|无需|别|不要|停止)(?:再)?(?:定位|标记|标一下|标注|高亮|圈出|标出)"
    r"|\b(?:skip|cancel|stop|no|don't|do not)\s+(?:(?:the|that|any)\s+)?"
    r"(?:annotations?|annotating|annotate|mark|marking|highlights?|highlighting)\b",
    re.I,
)
# A verb in a menu name or a noun phrase ("the file type field") does
# not request selection or authorize the Holo policy to type the suffix.
_DIRECTIVE = (
    r"(?:^(?:(?:please|only|just|now|can you|could you)\s+|(?:请|麻烦|帮我|只要|只需|只)\s*)*"
    r"(?:在[^，。！？；\n]{1,60}?(?:里面|里|中|内)\s*)?|[,，;；。]\s*|"
    r"\b(?:and(?:\s+then)?|then)\s+|(?:然后|接着|并且|再|并|(?:打开|切换|启动|进入|点击|加载)(?:之)?后)\s*)"
)
_LITERAL = re.compile(
    _DIRECTIVE +
    r"(?:\btype(?:\s+exactly)?(?:\s*:\s*|\s+)|(?:输入|键入|写下|写入)(?:\s*[:：]\s*|\s+))(.+)$",
    re.I,
)
_JOINED_ENTRY = re.compile(
    r"^(?:(?:请|麻烦|帮我)\s*)*(?:在[^，。！？；\n]{1,60}?(?:里面|里|中|内)\s*)?"
    r"(?:输入(?!法|框|栏|区|设备|模式|设置|源)|键入|写下|写入)([^\s:：，。！？；].*)$"
)
_OPEN_NAME = re.compile(
    r"^(?:(?:please\s+)?(?:open|launch)\s+|(?:(?:请|麻烦|帮我)\s*)*(?:打开|启动)\s*)(.{1,100})$",
    re.I,
)
_SELECT = re.compile(_DIRECTIVE + r"(?:\bselect\s+|选中\s*)(.+)$", re.I)
_LAUNCH_FOLLOW_UP = re.compile(
    r"\s+to\s+(?:search|find|look up|type|visit|go to|check|play|edit|open)\b|"
    r"(?:浏览器|网页|网站|应用|客户端|文档|页面|窗口|chrome|edge|firefox)\s*(?:搜索|查找|查询|访问|输入|播放|查看|编辑).+",
    re.I,
)
_RELATIVE_LOCATION = re.compile(
    r"第[一二三四五六七八九十百零两\d]+(?:个|条|项|行|列|页|张)|首(?:条|个|项)|"
    r"搜索结果|(?:最[上下左右]|[上下左右][方侧边]|旁边|当前|选中|上一个|下一个)(?:的|面|那个)?|"
    r"\b(?:the\s+)?(?:first|second|third|fourth|fifth|last|next|previous|selected|current|highlighted|"
    r"top|bottom|leftmost|rightmost|\d+(?:st|nd|rd|th))\s+(?:\w+\s+){0,3}"
    r"(?:entry|result|link|tab|file|folder|image|icon|window|item|page|row|button|menu)\b|"
    r"\b(?:next to|to the (?:left|right) of|on the (?:left|right)|search results?)\b", re.I,
)

# Limit input modality only. The planner still needs a fresh image to choose a move.
_ARROW_PLAY = re.compile(
    r"(?:(?:(?:请|帮我|你|自己|继续)\s*)*玩(?:一会儿?|一下|几步)?\s*2048(?:游戏)?"
    r"|(?:please\s+)?(?:play|continue playing|keep playing)\s+2048(?:\s+for a (?:bit|while))?"
    r"|(?:请)?只(?:用|使用)方向键(?:玩|操作|移动)?"
    r"|(?:please\s+)?(?:use only (?:the )?arrow keys|use (?:the )?arrow keys only))"
    r"[。！.!\s]*", re.I,
)


def _single_argument(pattern: re.Pattern[str], text: str) -> str:
    """Recognize only a final, unambiguous instruction. Do not infer an action."""
    if "\n" in text:
        return ""
    match = pattern.search(text.strip())
    if match and pattern in (_LITERAL, _SELECT):
        prefix = match.string[:match.start()]
        if (prefix.count('"') % 2 or prefix.count("“") > prefix.count("”")
                or prefix.count("「") > prefix.count("」") or prefix.count("『") > prefix.count("』")):
            return ""
    return single_argument(match[1]) if match else ""


def _launch_name(text: str, *, for_point: bool = False) -> str:
    """Only a simple named launch can contradict a visual target's label."""
    match = _OPEN_NAME.fullmatch(text.strip())
    if not match:
        return ""
    value = match[1].strip()
    if value.startswith(('"', "'", "“")):
        return single_argument(value.rstrip("。.!！"))
    name = single_argument(value)
    if not name or _LAUNCH_FOLLOW_UP.search(name):
        return ""
    # A relative location does not grant unrelated keyboard input.
    return "" if for_point and _RELATIVE_LOCATION.search(name) else name


def _same_phrase(first: str, second: str) -> bool:
    """Only for restricting input. Never rewrite a command or verify an edit."""
    def compare(value: str) -> str:
        value = value.strip().casefold()
        return value[:-1].rstrip() if value and value[-1] in ".!?。！？" else value

    name = compare(first)
    return bool(name) and name == compare(second)


@dataclass(frozen=True)
class TaskScope:
    read_only: bool = False
    single_location: bool = False
    selection_only: bool = False
    literal: str = ""
    review_only: bool = False
    editor: str = ""
    taskbar_editor: bool = False
    location_question: bool = False
    arrows_only: bool = False
    click_target: str = ""
    exact_click: bool = False

    def restrict(self, user_text: str) -> TaskScope:
        if self.review_only:
            return self
        if self.read_only and _CANCEL_MARK.search(user_text):
            # The user can withdraw a requested marker without granting control.
            return TaskScope(read_only=True, review_only=True)
        request = _read_only_correction(user_text) or user_text.strip()
        if _READ_ONLY.search(request):
            if _CANCEL_MARK.search(request) or _TEXT_ONLY.search(request):
                return TaskScope(read_only=True, review_only=True)
            single = not _MULTIPLE.search(request)
            marker = single and bool(_LOCATE.search(request))
            # A verbal answer is valid for a question. Point-only models can
            # instead return one marker without permission to click.
            question = single and not marker and bool(_LOCATION_QUESTION.search(request))
            return TaskScope(read_only=True, single_location=marker, location_question=question)
        if (self.single_location or self.location_question) and _MULTIPLE.search(user_text):
            return TaskScope(read_only=True)
        if self.read_only:
            return self
        editor, literal = editor_entry(user_text, taskbar=True)
        taskbar = bool(editor)
        if not editor:
            editor, literal = editor_entry(user_text)
        if not literal:
            literal = _single_argument(_LITERAL, user_text) or _single_argument(_JOINED_ENTRY, user_text)
        select = not literal and bool(_single_argument(_SELECT, user_text))
        click_target, exact_click = ("", False) if editor or self.editor or literal or self.literal else single_click_request(request)
        return replace(self, selection_only=self.selection_only or select, literal=literal or self.literal,
                       editor=editor or self.editor, taskbar_editor=taskbar if editor else self.taskbar_editor,
                       arrows_only=self.arrows_only or bool(_ARROW_PLAY.fullmatch(request)),
                       click_target=click_target, exact_click=exact_click)

    def planning_text(self, text: str) -> str:
        """Keep withdrawn actions out of the plan without changing the user-facing task."""
        if self.read_only:
            correction = _read_only_correction(text)
            if correction and _LOCATE.search(correction):
                return correction
        return text

    @property
    def activation_only(self) -> bool:
        return self.taskbar_editor and not self.literal

    @property
    def taskbar_click(self) -> bool:
        return bool(taskbar_target(self.click_target))

    def expects_editor(self, action: Action) -> bool:
        """An activation hint can delay observation. It never grants input permission."""
        if not self.editor or self.read_only or self.review_only:
            return False
        if action.type == "open_app":
            return editor_name(action.text or "") == self.editor
        if action.type in {"click", "double_click"}:
            return editor_name(action.label or "") == self.editor
        return False

    def matches_entry(self, text: str, role: str, *, pinned: bool) -> bool:
        """Keep the requested literal out of search and search queries out of the document."""
        if text == self.literal:
            return role == "editor"
        return not pinned and role == "search" and text.isprintable() and editor_name(text) == self.editor

    def after_dispatch(self, action: Action) -> TaskScope:
        # A matching input may already have taken effect even when the OS
        # reports a timeout. Only a fresh task can authorize a second write.
        if self.literal and action.type == "type" and (
            action.text == self.literal or _same_phrase(self.literal, action.text or "")
        ):
            return replace(self, review_only=True)
        return self

    def conflicts_with_spoken_launch(self, text: str, action: Action) -> bool:
        """A short request to open a name does not authorize unrelated typing."""
        if action.type != "type" or self.literal or self.selection_only:
            return False
        target = _launch_name(text)
        query = action.text or ""
        return bool(target and (not query.isprintable() or not _same_phrase(target, query)))

    def conflicts_with_launch_label(self, text: str, label: str) -> bool:
        """Reject a conflicting proposed label. Agreement cannot verify a control."""
        if self.literal or self.selection_only:
            return False
        target = _launch_name(text, for_point=True)
        if not target or _same_phrase(target, label):
            return False
        return not (editor_name(target) and editor_name(target) == editor_name(label))

    def conflicts_with_selection(self, action: Action, point: str | None = None) -> bool:
        if not self.selection_only:
            return False
        if action.type == "key":
            keys = (action.keys or "").replace(" ", "").lower()
            return bool(KEY_RISK.match(keys) or set(keys.split("+")) & {"backspace", "delete", "del"}
                        or keys in {"ctrl+x", "cmd+x", "ctrl+v", "cmd+v"})
        if action.type in POINTER_ACTIONS:
            labels = f"{point or ''} {action.label or ''}"
            return any(pattern.search(labels) for pattern in CATEGORY_PATTERNS.values())
        return False

    def metadata(self) -> dict[str, bool]:
        if self.review_only:
            return {"read_only": True, "review_only": True, "requires_annotation": False,
                    "text_submitted": bool(self.literal)}
        if self.read_only:
            return {"read_only": True, "requires_annotation": self.single_location}
        return {"selection_only": True} if self.selection_only else {}

    def instructions(self, custom: str) -> str:
        if self.arrows_only:
            return (custom.rstrip() + "\nUse only arrow keys to play. Respond with key and one of up, down, "
                    "left, right. Ask if you cannot see the board.").strip()
        if self.review_only and not self.literal:
            return (custom.rstrip() + "\nThe user withdrew the marker request. Reply without marking or operating the desktop.").strip()
        if self.review_only:
            return (custom.rstrip() + "\nThe requested text has already been sent once. Inspect the new screenshot. "
                    "Return done if visible, or ask if uncertain. Do not send any more input.").strip()
        if self.selection_only:
            return (custom.rstrip() + "\nStop as soon as the requested item is selected or highlighted. "
                    "Selection is the only requested result. Do not open, delete, edit or share the selected item.").strip()
        if self.activation_only:
            return (custom.rstrip() + "\nClick the requested editor's taskbar button once, or ask if unclear. "
                    "Do not interact with the contents of the editor.").strip()
        if self.taskbar_click:
            return (custom.rstrip() + "\nClick the requested existing taskbar icon once. Use the actual app name "
                    "as the label. Do not launch another copy or click inside the app. If unclear, ask.").strip()
        if self.editor and self.literal:
            if self.taskbar_editor:
                return (custom.rstrip() + "\nOnly before activation, propose one click on the requested editor's "
                        "primary taskbar button with the exact app name as its label. Do not use Search or a launcher. "
                        "After activation inspect the editor. Never click the taskbar button again. "
                        "Type the requested text once in an empty document. Ask if the destination is unclear.").strip()
            return (custom.rstrip() + "\nIf Windows Start or Search is open, type the editor name once in "
                    "the empty search box. Wait for the matching app result. Avoid recent files and pinned "
                    "suggestions. Do not use document shortcuts in Search. "
                    "Check that the requested editor and its editing area are visible before "
                    "typing the requested text once. Searching for the app does not complete the task. "
                    "After a launch, inspect the new screen before acting. Ask if the destination is unclear.").strip()
        if not self.read_only:
            return custom
        if self.single_location:
            return (custom.rstrip() + "\nRead-only task. Annotate the single requested target on screen. "
                    "If it is not identifiable, ask the user. Do not operate the desktop or report done.").strip()
        return (custom.rstrip() + "\n" + _GUIDE_INSTRUCTION).strip()

    def propose(self, action: Action, size: tuple[int, int]) -> Action:
        if self.read_only:
            return downgrade_for_guide(action, screen_size=size)
        return action
