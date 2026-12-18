"""Shared helpers for importing public computer-use datasets into OpenSkydive.

Used by ``import_groundcua.py``, ``import_agent_trajectories.py`` and
``import_nightwatch.py``. Keeps image dedup/resizing, task-level split hashing
and safe PyAutoGUI command parsing in one place (no OpenCV or torch needed).
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

KEY_ALIASES = {
    "return": "enter",
    "enter": "enter",
    "escape": "esc",
    "esc": "esc",
    "tab": "tab",
    "space": "space",
    "backspace": "backspace",
    "delete": "delete",
    "del": "delete",
    "home": "home",
    "end": "end",
    "page_up": "pageup",
    "pageup": "pageup",
    "page_down": "pagedown",
    "pagedown": "pagedown",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "insert": "insert",
    "ctrl": "ctrl",
    "control": "ctrl",
    "shift": "shift",
    "alt": "alt",
    "option": "alt",
    "cmd": "cmd",
    "command": "cmd",
    "meta": "cmd",
    "win": "win",
    "super": "win",
    "period": "period",
    "comma": "comma",
    "slash": "slash",
    "minus": "minus",
    "equal": "equal",
    "plus": "plus",
    "grave": "backquote",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_key(token: Any) -> str:
    t = str(token).strip()
    low = t.lower()
    if low in KEY_ALIASES:
        return KEY_ALIASES[low]
    if len(t) == 1:
        return low
    return low.replace(" ", "").replace("-", "")


def clean_id(value: str, max_len: int = 48) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return out[:max_len] or "task"


def split_for(key: str, eval_ratio: float) -> str:
    h = int(hashlib.sha1(str(key).encode("utf-8")).hexdigest()[:8], 16) % 100
    return "eval" if h < int(round(float(eval_ratio) * 100)) else "train"


def save_pil_jpeg(
    image: Image.Image,
    out_dir: Path,
    cache: dict[str, str],
    *,
    max_width: int = 1280,
    quality: int = 88,
) -> tuple[str, int, int]:
    """Resize (if needed) and save an image as a content-addressed JPEG.

    Returns ``(relative_path, width, height)``; identical images share one file.
    """
    img = ImageOps.exif_transpose(image)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max_width and w > max_width:
        scale = max_width / float(w)
        img = img.resize((max_width, max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    w2, h2 = img.size
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    data = buf.getvalue()
    digest = hashlib.sha1(data).hexdigest()[:16]
    rel = f"images/{digest}.jpg"
    if digest not in cache:
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / rel).write_bytes(data)
        cache[digest] = rel
    return rel, w2, h2


def load_and_save(
    path: Path,
    out_dir: Path,
    cache: dict[str, str],
    *,
    max_width: int = 1280,
    quality: int = 88,
) -> tuple[str, int, int] | None:
    try:
        with Image.open(path) as im:
            return save_pil_jpeg(im, out_dir, cache, max_width=max_width, quality=quality)
    except Exception:  # noqa: BLE001
        return None


def write_dataset(out_dir: Path, train: list[dict[str, Any]], eval_rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("eval", eval_rows)):
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for rec in rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# PyAutoGUI command parsing (AgentNet / ProCUA-SFT trajectories)
# ---------------------------------------------------------------------------

_CLICK_ATTRS = {"click", "rightClick", "doubleClick"}


def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:  # noqa: BLE001
        return None


def _get_arg(args: list[ast.AST], kwargs: dict[str, ast.AST], index: int, names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if name in kwargs:
            val = _literal(kwargs[name])
            if val is not None:
                return val
    if len(args) > index:
        val = _literal(args[index])
        if val is not None:
            return val
    return default


def parse_pyautogui_commands(
    code: str,
    orig_w: int,
    orig_h: int,
    out_w: int,
    out_h: int,
    *,
    coords: str = "auto",
) -> list[dict[str, Any]]:
    """Parse ``pyautogui.*`` calls into normalized OpenSkydive actions.

    ``coords`` is ``"auto"`` (values in [0, 1] are normalized to screen size,
    larger values are pixels in the original frame), ``"normalized"`` or
    ``"pixels"``. Coordinates are mapped to the output (resized) frame.
    Supported: click/rightClick/doubleClick, moveTo (cursor tracking only),
    dragTo, scroll (sign inverted: PyAutoGUI positive = up), write/typewrite,
    press, hotkey, sleep.
    """
    if not code or not isinstance(code, str):
        return []
    text = code.strip()
    if not text:
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        # Some logs put multiple statements on one line or append prose; try lines.
        tree = None
        statements: list[ast.stmt] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                part = ast.parse(line)
            except SyntaxError:
                continue
            statements.extend(part.body)
        if not statements:
            return []
    else:
        statements = list(tree.body)

    actions: list[dict[str, Any]] = []
    cursor = [0.0, 0.0]  # current cursor position in output pixels

    def to_out(x: Any, y: Any, ax: Any = None, ay: Any = None) -> tuple[int, int] | None:
        if x is None or y is None:
            return None
        try:
            fx, fy = float(x), float(y)
        except (TypeError, ValueError):
            return None
        if fx != fx or fy != fy:  # NaN
            return None
        mode = coords
        if mode == "auto":
            normalized = 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0 and not (fx == 1.0 and fy == 1.0 and orig_w > 2)
        elif mode == "normalized":
            normalized = True
        else:
            normalized = False
        if normalized:
            px, py = fx * out_w, fy * out_h
        else:
            px, py = fx * (out_w / float(max(1, orig_w))), fy * (out_h / float(max(1, orig_h)))
        px = max(0, min(out_w - 1, int(round(px))))
        py = max(0, min(out_h - 1, int(round(py))))
        return px, py

    for stmt in statements:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        func = call.func
        if not isinstance(func, ast.Attribute):
            continue
        owner = func.value
        if not (isinstance(owner, ast.Name) and owner.id in {"pyautogui", "pg"}):
            continue
        attr = func.attr
        args = list(call.args)
        kwargs = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        if attr in {"moveTo", "moveRel"}:
            pt = to_out(_get_arg(args, kwargs, 0, ("x",)), _get_arg(args, kwargs, 1, ("y",)))
            if pt is not None:
                cursor[0], cursor[1] = pt
            continue
        if attr in _CLICK_ATTRS:
            xv = _get_arg(args, kwargs, 0, ("x",))
            yv = _get_arg(args, kwargs, 1, ("y",))
            if xv is None or yv is None:
                pt = (int(round(cursor[0])), int(round(cursor[1])))
            else:
                pt = to_out(xv, yv)
            if pt is None:
                continue
            button = str(_get_arg(args, kwargs, 2, ("button",), "left") or "left").lower()
            clicks = _get_arg(args, kwargs, 3, ("clicks",), 1)
            try:
                clicks = int(clicks)
            except (TypeError, ValueError):
                clicks = 1
            if attr == "rightClick" or button == "right":
                kind = "right_click"
            elif attr == "doubleClick" or clicks >= 2:
                kind = "double_click"
            else:
                kind = "click"
            actions.append({"type": kind, "x": pt[0], "y": pt[1]})
            cursor[0], cursor[1] = pt
            continue
        if attr in {"dragTo", "dragRel"}:
            xv = _get_arg(args, kwargs, 0, ("x",))
            yv = _get_arg(args, kwargs, 1, ("y",))
            if xv is None or yv is None:
                continue
            if attr == "dragRel":
                try:
                    dx, dy = float(xv), float(yv)
                except (TypeError, ValueError):
                    continue
                target = (max(0, min(out_w - 1, int(round(cursor[0] + dx)))), max(0, min(out_h - 1, int(round(cursor[1] + dy)))))
            else:
                target = to_out(xv, yv)
            if target is None:
                continue
            start = (int(round(cursor[0])), int(round(cursor[1])))
            actions.append({"type": "drag", "x": start[0], "y": start[1], "to_x": target[0], "to_y": target[1]})
            cursor[0], cursor[1] = target
            continue
        if attr == "scroll":
            amount = _get_arg(args, kwargs, 0, ("clicks", "amount"))
            if amount is None:
                continue
            try:
                amount_f = float(amount)
            except (TypeError, ValueError):
                continue
            # PyAutoGUI positive = scroll up; OpenSkydive positive = scroll down.
            action: dict[str, Any] = {"type": "scroll", "amount": max(-20000, min(20000, int(round(-amount_f))))}
            xv = _get_arg(args, kwargs, 1, ("x",))
            yv = _get_arg(args, kwargs, 2, ("y",))
            if xv is not None and yv is not None:
                pt = to_out(xv, yv)
                if pt is not None:
                    action["x"], action["y"] = pt
            actions.append(action)
            continue
        if attr in {"write", "typewrite"}:
            payload = _get_arg(args, kwargs, 0, ("message", "text"))
            if isinstance(payload, str) and payload:
                actions.append({"type": "type", "text": payload})
            continue
        if attr == "press":
            keys = _get_arg(args, kwargs, 0, ("keys",))
            if keys is None:
                continue
            seq = keys if isinstance(keys, (list, tuple)) else [keys]
            for k in seq:
                if str(k).strip():
                    actions.append({"type": "key", "keys": norm_key(k)})
            continue
        if attr == "hotkey":
            keys = [k for k in (_literal(a) for a in args) if isinstance(k, str) and k.strip()]
            if keys:
                chord = "+".join(norm_key(k) for k in keys)
                actions.append({"type": "key", "keys": chord})
            continue
        if attr == "sleep":
            secs = _get_arg(args, kwargs, 0, ("seconds", "secs"))
            try:
                ms = int(round(float(secs) * 1000))
            except (TypeError, ValueError):
                continue
            if ms >= 25:
                actions.append({"type": "wait", "duration_ms": min(5000, ms)})
            continue
    return actions


def attach_click_labels(actions: list[dict[str, Any]], label: str = "ui element") -> list[dict[str, Any]]:
    out = []
    for a in actions:
        a = dict(a)
        if a.get("type") in {"click", "double_click", "right_click"} and not a.get("label"):
            a["label"] = label or "ui element"
        out.append(a)
    return out
