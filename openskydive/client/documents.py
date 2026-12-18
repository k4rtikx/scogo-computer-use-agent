"""Local document checks. Window titles must never become model instructions."""

from __future__ import annotations

import re

from ..config import default_home


_CONFIG = re.compile(r"(?:^|/)\.openskydive/config\.json(?=$|[\s*•])")
_UNTITLED = re.compile(r"^(?:untitled|未命名|无标题)(?:[- ]\d+)?(?:\s+[-–—]\s+|$)", re.I)
_PRIVATE_UI = re.compile(
    r"^openskydive\s*(?:[-–—:]\s*)?(?:settings|设置|(?:real-time computer-use )?console)(?:$|\s+[-–—|])",
    re.I,
)


def client_settings_visible(title: str) -> bool:
    """Recognize a visible client configuration path, including a custom data directory."""
    name = title.replace("\\", "/").casefold()
    if "config.json" not in name:
        return False
    if _CONFIG.search(name):
        return True
    path = (default_home().absolute() / "config.json").as_posix().casefold()
    return bool(re.search(re.escape(path) + r"(?=$|[\s*•])", name))


def extra_protected(title: str, keywords: str) -> bool:
    return any(word.strip().casefold() in title.casefold() for word in keywords.split(",") if word.strip())


def capture_block_reason(title: str, owned: bool | None, keywords: str, *, local_read_only: bool = False) -> str:
    """Only the category may leave the client. A project name can be a folder or tab."""
    name = title.casefold()
    if client_settings_visible(title) or ("openskydive" in name and "config.json" in name):
        return "settings"
    if extra_protected(title, keywords):
        return "protected_title"
    if _PRIVATE_UI.search(title.strip()):
        return "client_caption"
    # A foreground orb is an input concern. It contains no destination for
    # an annotation and must not veto a local read-only observation.
    if not local_read_only and (owned or (owned is None and "openskydive" in name)
                                or name.strip() in {"openskydive hud", "openskydive overlay"}):
        return "client_window"
    return ""


def untitled_document(title: str) -> bool:
    """A caption is a transition signal, never proof of document contents."""
    return bool(_UNTITLED.match(title.strip()) and not client_settings_visible(title))
