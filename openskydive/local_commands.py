"""L0 zero-screenshot deterministic local command bypass.

Inspired by Opensky's local command fast-path: high-frequency, unambiguous
desktop commands (scrolling, tab navigation, common shortcuts, launching
well-known apps/folders, quick screen labels) resolve in <1 ms with **zero
screenshot capture and zero model calls**.

Safety guarantee
----------------
Every action produced here is still routed through :class:`AgentEngine`'s
normal ``_handle_plan`` pipeline (including ``TwoTierSafety``, Guide-mode
downgrade, human approval modals, and SQLite audit logging). This layer only
skips unnecessary screen capture + VLM inference for deterministic requests.
"""

from __future__ import annotations

import re
import sys
import time
from typing import Any
from urllib.parse import urlsplit

from .actions import Action, ParsedPlan

_FOLLOWUP_WINDOW_S = 15.0

# Well-known apps/folders safe to launch directly by normalized name.
_APP_ALIASES: dict[str, str] = {
    # English
    "calculator": "calculator",
    "calc": "calculator",
    "notepad": "notepad",
    "browser": "browser",
    "chrome": "chrome",
    "edge": "edge",
    "firefox": "firefox",
    "wechat": "wechat",
    "sublime": "sublime text",
    "sublime text": "sublime text",
    "terminal": "terminal",
    "cmd": "cmd",
    "word": "word",
    "excel": "excel",
    "files": "files",
    "explorer": "files",
    "finder": "files",
    "settings": "settings",
    "calendar": "calendar",
    "mail": "mail",
    "music": "music",
    "spotify": "spotify",
    "slack": "slack",
    "vscode": "vscode",
    "code": "vscode",
    "downloads": "downloads",
    "documents": "documents",
    "desktop": "desktop",
    "pictures": "pictures",
    "videos": "videos",
    # Chinese
    "计算器": "calculator",
    "记事本": "notepad",
    "浏览器": "browser",
    "文件管理器": "files",
    "资源管理器": "files",
    "下载": "downloads",
    "下载文件夹": "downloads",
    "文档": "documents",
    "桌面": "desktop",
    "图片": "pictures",
    "视频": "videos",
    "设置": "settings",
    "系统设置": "settings",
    "日历": "calendar",
    "邮件": "mail",
    "微信": "wechat",
    "火狐": "firefox",
    "火狐浏览器": "firefox",
    "终端": "terminal",
    "命令行": "cmd",
    "画图": "paint",
}


# Only the enabled local launcher can interpret a recognition variant.
# Never change the transcript sent to a model, a search field or a document.
_SPOKEN_LAUNCH_ALIASES = {
    "fire force": "firefox", "file source": "firefox", "fire fox": "firefox",
    "firerefox": "firefox", "firef": "firefox", "file f": "firefox", "filef": "firefox", "fif": "firefox",
    "we chat": "wechat", "vs code": "vscode", "sub lime": "sublime text", "sub lime text": "sublime text",
}


def editor_name(label: str) -> str:
    """Canonical editor labels for local input checks. Never dispatch a command here."""
    name = " ".join(label.casefold().split())
    if name in {"visual studio code", "vs code"}:
        return "vscode"
    if name == "microsoft word":
        return "word"
    app = _APP_ALIASES.get(name)
    return app if app in {"sublime text", "notepad", "vscode", "word"} else ""


_PRIMARY = "cmd" if sys.platform == "darwin" else "ctrl"

# Direct deterministic key chords (normalized English / Chinese phrases).
_SHORTCUT_MAP: dict[str, tuple[str, str]] = {
    # English
    "copy": (f"{_PRIMARY}+c", "Copy selection"),
    "copy that": (f"{_PRIMARY}+c", "Copy selection"),
    "paste": (f"{_PRIMARY}+v", "Paste clipboard"),
    "cut": (f"{_PRIMARY}+x", "Cut selection"),
    "undo": (f"{_PRIMARY}+z", "Undo"),
    "redo": (f"{_PRIMARY}+y" if sys.platform != "darwin" else "cmd+shift+z", "Redo"),
    "select all": (f"{_PRIMARY}+a", "Select all"),
    "save": (f"{_PRIMARY}+s", "Save"),
    "find": (f"{_PRIMARY}+f", "Open find"),
    "new tab": (f"{_PRIMARY}+t", "Open new tab"),
    "close tab": (f"{_PRIMARY}+w", "Close current tab"),
    "reopen tab": (f"{_PRIMARY}+shift+t", "Reopen closed tab"),
    "next tab": ("ctrl+tab", "Switch to next tab"),
    "previous tab": ("ctrl+shift+tab", "Switch to previous tab"),
    "refresh": (f"{_PRIMARY}+r", "Refresh"),
    "reload": (f"{_PRIMARY}+r", "Reload"),
    "zoom in": (f"{_PRIMARY}+equal", "Zoom in"),
    "zoom out": (f"{_PRIMARY}+minus", "Zoom out"),
    "reset zoom": (f"{_PRIMARY}+0", "Reset zoom"),
    "go back": ("cmd+[" if sys.platform == "darwin" else "alt+left", "Go back"),
    "go forward": ("cmd+]" if sys.platform == "darwin" else "alt+right", "Go forward"),
    "switch window": ("cmd+tab" if sys.platform == "darwin" else "alt+tab", "Switch window"),
    "press space": ("space", "Press Space"),
    "press enter": ("enter", "Press Enter"),
    "press escape": ("escape", "Press Escape"),
    "press tab": ("tab", "Press Tab"),
    "page down": ("pagedown", "Page down"),
    "page up": ("pageup", "Page up"),
    "bold": (f"{_PRIMARY}+b", "Toggle bold"),
    "bold the selection": (f"{_PRIMARY}+b", "Toggle bold"),
    "italic": (f"{_PRIMARY}+i", "Toggle italic"),
    "maximize window": ("win+up", "Maximize window"),
    "maximize": ("win+up", "Maximize window"),
    "minimize window": ("win+down", "Minimize window"),
    "restore window": ("win+down", "Restore/minimize window"),
    "snap window left": ("win+left", "Snap window left"),
    "snap window right": ("win+right", "Snap window right"),
    "snap left": ("win+left", "Snap window left"),
    "snap right": ("win+right", "Snap window right"),
    "show desktop": ("win+d", "Show desktop"),
    # Chinese
    "复制": (f"{_PRIMARY}+c", "复制"),
    "粘贴": (f"{_PRIMARY}+v", "粘贴"),
    "剪切": (f"{_PRIMARY}+x", "剪切"),
    "撤销": (f"{_PRIMARY}+z", "撤销"),
    "重做": (f"{_PRIMARY}+y" if sys.platform != "darwin" else "cmd+shift+z", "重做"),
    "全选": (f"{_PRIMARY}+a", "全选"),
    "保存": (f"{_PRIMARY}+s", "保存"),
    "查找": (f"{_PRIMARY}+f", "查找"),
    "新建标签页": (f"{_PRIMARY}+t", "新建标签页"),
    "新标签页": (f"{_PRIMARY}+t", "新建标签页"),
    "关闭标签页": (f"{_PRIMARY}+w", "关闭标签页"),
    "关闭窗口": ("cmd+q" if sys.platform == "darwin" else "alt+f4", "关闭当前窗口"),
    "关闭当前窗口": ("cmd+q" if sys.platform == "darwin" else "alt+f4", "关闭当前窗口"),
    "下一个标签页": ("ctrl+tab", "下一个标签页"),
    "上一个标签页": ("ctrl+shift+tab", "上一个标签页"),
    "刷新": (f"{_PRIMARY}+r", "刷新"),
    "放大": (f"{_PRIMARY}+equal", "放大"),
    "缩小": (f"{_PRIMARY}+minus", "缩小"),
    "重置缩放": (f"{_PRIMARY}+0", "重置缩放"),
    "后退": ("cmd+[" if sys.platform == "darwin" else "alt+left", "后退"),
    "前进": ("cmd+]" if sys.platform == "darwin" else "alt+right", "前进"),
    "切换窗口": ("cmd+tab" if sys.platform == "darwin" else "alt+tab", "切换窗口"),
    "按空格": ("space", "按空格"),
    "按回车": ("enter", "按回车"),
    "下一页": ("pagedown", "下一页"),
    "上一页": ("pageup", "上一页"),
    "最大化窗口": ("win+up", "最大化窗口"),
    "最大化": ("win+up", "最大化窗口"),
    "最小化窗口": ("win+down", "最小化窗口"),
    "最小化": ("win+down", "最小化窗口"),
    "窗口靠左": ("win+left", "窗口靠左"),
    "窗口靠右": ("win+right", "窗口靠右"),
    "显示桌面": ("win+d", "显示桌面"),
}

_PREFIX_STRIP_RE = re.compile(
    r"^(?:(?:hey\s+)?(?:openskydive|opensky|canopy)[,，\s]+|(?:please|can you|could you|ok|okay|alright|好[的]?|行|嗯|啊|呃|哦|唉|那个|那|现在|帮我|请帮我|麻烦|请|给我|去)[,，\s]*)+",
    re.I,
)
_SUFFIX_STRIP_RE = re.compile(r"(?:[,，\s]*(?:please|一下|吧|呀))?\s*[.!?。！？]*$", re.I)

_SCROLL_EN_RE = re.compile(
    r"^scroll\s+(down|up)(?:\s+(?:a\s+bit|a\s+little|slightly|more|a\s+lot|\d{1,4}))?$",
    re.I,
)
_SCROLL_ZH_RE = re.compile(
    r"^(?:向|往)?(下|上)滚(?:动)?(?:\s*(?:一点|一点点|多一点|\d{1,4}))?$"
)
_FOLLOWUP_RE = re.compile(
    r"^(?:a\s+little\s+more|a\s+bit\s+more|scroll\s+a\s+little\s+more|more|再滚一点|再多滚一点|再来一点|继续滚)$",
    re.I,
)
_OPEN_EN_RE = re.compile(r"^(?:open|launch)\s+(?:my\s+|the\s+)?([a-z0-9_.-]+)(?:\s+(?:app|folder))?$", re.I)
# A launcher cannot select a particular running window or icon on a named surface.
_OPEN_ZH_RE = re.compile(r"^(?:打开|启动|点开)\s*([\u4e00-\u9fffA-Za-z0-9_.\s-]{1,40})$")
_OPEN_SITE_RE = re.compile(
    r"^(?:(?:open|launch|visit|go\s+to)\s+|(?:打开|访问|进入|去)\s*(?:一下\s*)?)(\S+)$", re.I,
)
_HOST_RE = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", re.I)


def _website_target(command: str) -> str | None:
    """Accept a single explicit web target without rewriting paths, queries or fragments."""
    match = _OPEN_SITE_RE.fullmatch(_PREFIX_STRIP_RE.sub("", command).strip())
    if not match:
        return None
    raw = match[1].rstrip("。！？")
    if len(raw) > 490 or re.search(r"""[\x00-\x20\x7f\\<>"'，；]""", raw):
        return None
    explicit = raw.lower().startswith(("https://", "http://"))
    if not explicit:
        raw = raw.removesuffix("网站").removesuffix("网页").rstrip(".")
    url = raw if explicit else "https://" + raw
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if not host or "@" in parts.netloc or parts.netloc.endswith(":") or parts.port == 0:
            return None
    except ValueError:
        return None
    if not _HOST_RE.fullmatch(host):
        return url if explicit and host in {"localhost", "127.0.0.1", "::1"} else None
    # An unqualified filename or application should not trigger web navigation.
    if not explicit and host.rsplit(".", 1)[1] not in {
        "com", "org", "net", "io", "dev", "ai", "co", "edu", "gov", "cn", "uk", "me", "app",
    }:
        return None
    return url


_PRESS_KEY_RE = re.compile(
    r"^press\s+((?:(?:primary|cmd|ctrl|control|alt|option|shift|win|meta)\s*\+\s*){0,4}"
    r"(?:[a-z0-9,./=-]|space|enter|return|tab|esc|escape|backspace|delete|home|end|left|right|up|down|pageup|pagedown|f[1-9]|f1[0-2]))$",
    re.I,
)
_LITERAL_LABEL_RE = re.compile(r"^(?:label|标注)\s+(.{1,120})$", re.I)
_LITERAL_TYPE_RE = re.compile(r"^type\s+(.{1,500})$", re.I)
_TYPE_DESTINATION = re.compile(
    r"\b(?:in|on|at)\s+(?:(?:the|this|that|my|a)\s+)?(?:[a-z0-9_-]+\s+){0,4}"
    r"(?:field|box|bar|input|window|tab|page|document|editor|browser|notepad)\b", re.I,
)
# Match Chinese and English arrow key sequences for games and navigation.
_ARROW_ZH_DIRECT_RE = re.compile(
    r"^(?:(?:按|敲|点)?(?:一下)?(?:方向键)?|(?:向|往))([上下左右]{1,12})(?:键)?$"
)
_ARROW_ZH_GUIDANCE_RE = re.compile(
    r"^(?:(?:听我指挥|我(?:来)?指挥(?:你)?(?:玩)?吧?|我说|按照?我说的|依次|继续|再来|来个)\s*[,，:：、]?\s*)+"
    r"(?:按|敲)?(?:方向键)?\s*([上下左右]{1,12})键?$"
)
_ARROW_EN_SEQ_RE = re.compile(
    r"^(?:(?:press|go|move|swipe)\s+)?((?:(?:up|down|left|right)(?:\s+|$)){1,12})$",
    re.I,
)
_ARROW_ZH_MAP = {"上": "up", "下": "down", "左": "left", "右": "right"}
_ARROW_SETUP = re.compile(
    r"^(?:(?:请|先|帮我)\s*)*(?:重新开始|重来|重开|重置)(?:游戏|关卡|本局|当前关卡)?\s*[,，]?\s*(?:然后|再|接着)?\s*"
    r"|^(?:please\s+)?(?:restart|start over|reset)(?:\s+(?:the\s+)?(?:game|level))?\s*,?\s+(?:and\s+)?then\s+", re.I,
)


def ordered_arrows(text: str) -> tuple[tuple[str, ...], bool]:
    """Recognize a bounded literal list and distinguish a preceding setup instruction."""
    text = text.strip().rstrip("。.!！").strip()
    setup = _ARROW_SETUP.match(text)
    if setup:
        text = text[setup.end():]
    text = re.sub(r"^(?:请)?(?:按照?我说的|按顺序|依次|按下)\s*[,，:：]?\s*", "", text)
    match = _ARROW_ZH_DIRECT_RE.fullmatch(re.sub(r"(?<=[上下左右])[\s,，、]+(?=[上下左右])", "", text))
    if match and len(match[1]) > 1:
        return tuple(_ARROW_ZH_MAP[ch] for ch in match[1]), bool(setup)
    match = _ARROW_EN_SEQ_RE.fullmatch(text.replace(",", " "))
    if match and len(match[1].split()) > 1:
        return tuple(match[1].lower().split()), bool(setup)
    return (), False


_OPEN_AND_TYPE_EN_RE = re.compile(
    r"^(?:open|launch)\s+(?:my\s+|the\s+)?([a-z0-9_.\s-]{1,40}?)\s+(?:and|then)\s+(?:type|write|enter)\s+(.{1,500})$",
    re.I,
)
_OPEN_AND_TYPE_ZH_RE = re.compile(
    r"^(?:打开|启动|点开)\s*([\u4e00-\u9fffA-Za-z0-9_.\s-]{1,40}?)\s*(?:[,，]\s*|\s*并\s*|\s*然后\s*)(?:输入|写下|键入)\s*(.{1,500})$"
)
_FOLLOW_UP = re.compile(
    r"[,，;；\n]|然后|再|之后|接着|并|按下|回车|分别|多次|两次|每个|重复|"
    r"\b(and|then|before|after|into|twice|times|repeat|each|every|press|click)\b", re.I,
)
_EDITOR_ENTRY = re.compile(
    r"^(?:(?:请|帮我|麻烦)\s*)?(?:"
    r"(?:(?:打开|启动|点开)\s*(\S.{0,59}?)\s*(?:[,，]\s*)?(?:(?:并且|并|然后|接着)\s*)?"
    r"(?:在(?:里面|其中|里|此处)\s*)?|在\s*(\S.{0,59}?)\s*(?:(?:里面|中|里)\s*)?)"
    r"(?:输入|键入|写下|写入)\s*(?:[:：]\s*)?"
    r"|(?:please\s+)?(?:open|launch)\s+(?:the\s+|my\s+)?(.{1,60}?)\s+(?:and(?:\s+then)?|then)"
    r"\s+(?:type|enter|write)(?:\s+exactly)?(?:\s*:\s*|\s+)"
    r")(.+)$", re.I,
)
_TASKBAR_ENTRY = re.compile(
    r"^(?:(?:请|帮我|麻烦)\s*)?(?:"
    r"(?:点击|点开|单击|点一下|打开|切换到)\s*任务栏(?:上|里|中)?的?\s*(\S.{0,59}?)"
    r"\s*(?:的?(?:图标|按钮))?\s*(?:(?:[,，]\s*)?(?:(?:然后|并且|并|接着)\s*)?"
    r"(?:打开(?:之)?后\s*)?(?:在(?:里面|其中|里|此处)\s*)?(?:输入|键入|写下|写入)\s*(?:[:：]\s*)?(.+)|[。！]?)"
    r"|(?:please\s+)?(?:click|open)\s+(?:the\s+)?(?:taskbar\s+(.{1,60}?)"
    r"|(.{1,60}?)\s+on\s+(?:the\s+)?taskbar)(?:\s*,?\s+(?:and(?:\s+then)?|then)"
    r"\s+(?:type|enter|write)(?:\s+exactly)?(?:\s*:\s*|\s+)(.+)|[.!]?)"
    r")$", re.I,
)
_NEW_DOCUMENT = re.compile(
    r"(?:(?:请|帮我|麻烦)\s*)?在\s*(.{1,60}?)\s*(?:里面|中|里)?\s*新建(?:一个|一份)?(?:空白)?(?:文档|文件)"
    r"(?:\s*[,，]?\s*(?:然后|并且|并|接着)?\s*(?:输入|键入|写入)\s*[:：]?\s*(.+)|[。！]?)"
    r"|(?:please\s+)?(?:create|open)\s+a\s+new\s+(?:blank\s+)?(?:document|file)\s+in\s+(.{1,60}?)"
    r"(?:\s*,?\s+(?:and(?:\s+then)?|then)\s+(?:type|enter)\s+(.+)|[.!]?)", re.I,
)


def single_argument(text: str) -> str:
    """Keep a single quoted argument intact. Reject unquoted follow-up instructions."""
    value = text.strip()
    if "\n" in value:
        return ""
    if value.startswith(('"', "'", "“")):
        close = "”" if value[0] == "“" else value[0]
        return value[1:-1] if value.find(close, 1) == len(value) - 1 else ""
    return "" if _FOLLOW_UP.search(value) else value


def new_document_entry(text: str) -> tuple[str, str]:
    """Only an explicit named new document, optionally followed by one literal."""
    match = _NEW_DOCUMENT.fullmatch(text.strip())
    if not match:
        return "", ""
    editor = editor_name(match[1] or match[3])
    raw = match[2] or match[4]
    literal = single_argument(raw) if raw else ""
    return (editor, literal) if editor and (not raw or literal) else ("", "")


def editor_entry(text: str, *, taskbar: bool = False) -> tuple[str, str]:
    """Recognize a named destination without granting access or selecting L0."""
    match = (_TASKBAR_ENTRY if taskbar else _EDITOR_ENTRY).fullmatch(text.strip())
    if match:
        if taskbar:
            label = re.sub(r"\s+(?:icon|button)$", "", match[1] or match[3] or match[4], flags=re.I)
            raw = match[2] or match[5]
            if raw is None:
                return editor_name(label), ""
        else:
            label, raw = match[1] or match[2] or match[3], match[4]
        editor = editor_name(label)
        if editor:
            literal = single_argument(raw)
            if literal:
                return editor, literal
    return "", ""


def _normalize_phrase(raw: str) -> str:
    text = " ".join((raw or "").strip().split())
    text = _PREFIX_STRIP_RE.sub("", text).strip()
    text = _SUFFIX_STRIP_RE.sub("", text).strip()
    return text


def _normalize_chord(chord: str) -> str:
    parts = [p.strip().lower() for p in chord.split("+") if p.strip()]
    out = [_PRIMARY if p == "primary" else p for p in parts]
    return "+".join(out)


class LocalCommandRouter:
    """Deterministic L0 matcher for zero-screenshot desktop commands."""

    def __init__(self, *, clock: Any = time.monotonic) -> None:
        self._clock = clock
        self._last_scroll_dir: int | None = None
        self._last_scroll_at: float = 0.0

    def reset(self) -> None:
        self._last_scroll_dir = None
        self._last_scroll_at = 0.0

    def record_completed(self, action: Action) -> None:
        if action.type == "scroll" and action.amount:
            self._last_scroll_dir = 1 if action.amount > 0 else -1
            self._last_scroll_at = float(self._clock())

    def match(
        self,
        raw_text: str,
        *,
        screen_size: tuple[int, int] = (1280, 800),
        runtime_mode: str = "real",
        allow_macros: bool = True,
        spoken: bool = False,
    ) -> list[ParsedPlan] | None:
        """Return a deterministic plan list (action + done) or ``None`` if a VLM is needed."""
        stripped = (raw_text or "").strip()
        if not stripped or stripped.endswith(("?", "？")):
            return None

        low_full = stripped.lower()
        # Only an editor has a destination guard for the second half of this macro.
        if runtime_mode == "real" and allow_macros:
            macro_text = _normalize_phrase(stripped)
            m_en = _OPEN_AND_TYPE_EN_RE.match(macro_text)
            m_zh = _OPEN_AND_TYPE_ZH_RE.match(macro_text) if m_en is None else None
            if m_en is not None or m_zh is not None:
                raw_app = (m_en.group(1) if m_en is not None else m_zh.group(1)).strip()  # type: ignore[union-attr]
                app_key = _APP_ALIASES.get(raw_app.lower()) or _APP_ALIASES.get(raw_app)
                if app_key and editor_name(app_key):
                    # Preserve quoted content, punctuation and spacing from the
                    # original command, even when routing used a normalized phrase.
                    editor, text = editor_entry(stripped)
                    if editor != app_key or not text or len(text) > 500:
                        return None
                    return [
                        ParsedPlan(
                            thought=f"L0 local open+type macro: {raw_app}",
                            message="",
                            action=Action(type="open_app", text=app_key),
                        ),
                        ParsedPlan(action=Action(type="type", text=text)),
                        ParsedPlan(action=Action(type="done", text=f"Opened {app_key} and typed the text.")),
                    ]
        # Multi-clause compound tasks always need a planner.
        if any(sep in low_full for sep in (" and then ", " then ", " after that ", "然后", "接着", "并且", ";", "；", "\n")):
            return None

        w, h = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
        cx, cy = w // 2, h // 2

        # 1) Explicit literal label / type commands (preserve exact casing).
        m_label = _LITERAL_LABEL_RE.match(stripped)
        if m_label:
            label_text = m_label.group(1).strip()
            return [
                ParsedPlan(
                    thought="L0 local command: draw label",
                    message=f"Label: {label_text}",
                    action=Action(type="annotate", shape="text", x=cx, y=int(h * 0.4), text=label_text),
                ),
                ParsedPlan(action=Action(type="done", text=f"Displayed label: {label_text}")),
            ]

        m_type = _LITERAL_TYPE_RE.match(stripped)
        if m_type:
            literal = m_type.group(1)
            if not single_argument(literal) or (not literal.startswith(('"', "'", "“")) and _TYPE_DESTINATION.search(literal)):
                return None
            return [
                ParsedPlan(
                    thought="L0 local command: literal type",
                    message="",
                    action=Action(type="type", text=literal),
                ),
                ParsedPlan(action=Action(type="done", text="Typed requested text.")),
            ]

        phrase = _normalize_phrase(stripped)
        low = phrase.lower()
        if not low:
            return None

        # 2) Short follow-up after a recent local scroll, such as "a little more".
        if (
            self._last_scroll_dir is not None
            and (float(self._clock()) - self._last_scroll_at) <= _FOLLOWUP_WINDOW_S
            and _FOLLOWUP_RE.match(low)
        ):
            amount = self._last_scroll_dir * 3
            return [
                ParsedPlan(
                    thought="L0 local follow-up scroll",
                    message="",
                    action=Action(type="scroll", x=cx, y=cy, amount=amount),
                ),
                ParsedPlan(action=Action(type="done", text="Scrolled a little more.")),
            ]

        # 3) Scroll commands (English & Chinese).
        m_en = _SCROLL_EN_RE.match(low)
        if m_en:
            direction = 1 if m_en.group(1).lower() == "down" else -1
            tail = low[len("scroll ") + len(m_en.group(1)) :].strip()
            magnitude = 5
            if tail in {"a bit", "a little", "slightly"}:
                magnitude = 3
            elif tail in {"a lot", "more"}:
                magnitude = 8
            elif tail.isdigit():
                raw_n = int(tail)
                magnitude = max(1, min(20, raw_n if raw_n <= 20 else round(raw_n / 100)))
            amount = direction * magnitude
            return [
                ParsedPlan(
                    thought=f"L0 local scroll {m_en.group(1).lower()}",
                    message="",
                    action=Action(type="scroll", x=cx, y=cy, amount=amount),
                ),
                ParsedPlan(action=Action(type="done", text=f"Scrolled {m_en.group(1).lower()}.")),
            ]

        m_zh = _SCROLL_ZH_RE.match(phrase)
        if m_zh:
            direction = 1 if m_zh.group(1) == "下" else -1
            magnitude = 5
            if "一点" in phrase:
                magnitude = 3
            elif "多" in phrase:
                magnitude = 8
            else:
                digits = re.search(r"\d{1,4}", phrase)
                if digits:
                    raw_n = int(digits.group(0))
                    magnitude = max(1, min(20, raw_n if raw_n <= 20 else round(raw_n / 100)))
            amount = direction * magnitude
            label = "向下滚动" if direction > 0 else "向上滚动"
            return [
                ParsedPlan(
                    thought=f"L0 local scroll ({label})",
                    message="",
                    action=Action(type="scroll", x=cx, y=cy, amount=amount),
                ),
                ParsedPlan(action=Action(type="done", text=f"已{label}。")),
            ]

        # 4) Explicit key chord ("press ctrl+l" / "press primary+t").
        m_key = _PRESS_KEY_RE.match(low)
        if m_key:
            chord = _normalize_chord(m_key.group(1))
            return [
                ParsedPlan(
                    thought=f"L0 local key chord {chord}",
                    message="",
                    action=Action(type="key", keys=chord),
                ),
                ParsedPlan(action=Action(type="done", text=f"Pressed {chord}.")),
            ]

        # 4b) Directional arrow key sequences, such as "up down left right".
        ordered, setup = ordered_arrows(phrase)
        if setup:
            return None
        arrow_keys: list[str] = []
        m_arr_zh = _ARROW_ZH_DIRECT_RE.match(phrase)
        if ordered:
            arrow_keys = list(ordered)
        elif m_arr_zh:
            arrow_keys = [_ARROW_ZH_MAP[ch] for ch in m_arr_zh.group(1)]
        elif guidance := _ARROW_ZH_GUIDANCE_RE.fullmatch(phrase):
            arrow_keys = [_ARROW_ZH_MAP[ch] for ch in guidance[1]]
        elif m_arr_en := _ARROW_EN_SEQ_RE.fullmatch(low):
            arrow_keys = [tok.lower() for tok in m_arr_en.group(1).split() if tok]
        if arrow_keys:
            plans: list[ParsedPlan] = [
                ParsedPlan(
                    thought=f"L0 local arrow key: {k}",
                    message="",
                    action=Action(type="key", keys=k),
                )
                for k in arrow_keys
            ]
            plans.append(ParsedPlan(action=Action(type="done", text=f"Pressed {' -> '.join(arrow_keys)}.")))
            return plans

        # 5) Named shortcut phrases.
        shortcut = _SHORTCUT_MAP.get(low) or _SHORTCUT_MAP.get(phrase)
        if shortcut is not None:
            keys, desc = shortcut
            return [
                ParsedPlan(
                    thought=f"L0 local shortcut: {desc}",
                    message="",
                    action=Action(type="key", keys=keys),
                ),
                ParsedPlan(action=Action(type="done", text=f"{desc}.")),
            ]

        # 6) Direct app / folder launch (real desktop only — virtual demo uses its own mock apps).
        if runtime_mode == "real":
            site_url = _website_target(stripped)
            if site_url:
                return [
                    ParsedPlan(
                        thought="L0 explicit web address",
                        message="",
                        action=Action(type="open_app", text=site_url),
                    ),
                    ParsedPlan(action=Action(type="done", text="Sent the link to the default browser.")),
                ]
            target_key = None
            m_open_en = _OPEN_EN_RE.match(low)
            if m_open_en:
                target_key = _APP_ALIASES.get(m_open_en.group(1).lower())
            else:
                m_open_zh = _OPEN_ZH_RE.match(phrase)
                if m_open_zh:
                    target_key = _APP_ALIASES.get(m_open_zh.group(1)) or _APP_ALIASES.get(m_open_zh.group(1).lower())
            if spoken and not target_key:
                heard = _OPEN_ZH_RE.fullmatch(phrase) or re.fullmatch(
                    r"(?:open|launch)\s+(?:my\s+|the\s+)?([a-z ]{1,40})", low,
                )
                if heard:
                    target_key = _SPOKEN_LAUNCH_ALIASES.get(heard[1].casefold())
            if target_key:
                return [
                    ParsedPlan(
                        thought=f"L0 local app launch: {target_key}",
                        message="",
                        action=Action(type="open_app", text=target_key),
                    ),
                    ParsedPlan(action=Action(type="done", text=f"Opened {target_key}.")),
                ]

        return None
