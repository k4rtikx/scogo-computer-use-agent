"""Generate a synthetic multi-scenario desktop UI SFT dataset.

Unlike the fixed 5-app virtual demo desktop, this generator renders a broad set
of realistic desktop scenarios (settings, dialogs, file pickers, tables, code
editor, browser, calendar, mail, photo editor, media player, terminal, setup
wizard, maps) across 4 themes, 6 resolutions and English/Chinese instructions.
Each trajectory has deterministic expert actions (click / type / key / drag /
done), matching the JSONL schema used by ``build_mix.py`` / ``train_lora.py``.

Run:
    python training/generate_synthetic_ui_dataset.py --out training/data/synthetic_ui --variants 2 --chunks
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import math
import random
import sys
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic_ui_render import Screen, THEMES, mix, truncate, ui_font, wrap_text  # noqa: E402

RESOLUTIONS = [(1280, 800), (1280, 720), (1366, 768), (1440, 900), (1600, 900), (1024, 768)]
THEME_NAMES = list(THEMES)


def pick(rng: random.Random, pool: list[str]) -> str:
    return pool[rng.randrange(len(pool))]


def star_points(cx: float, cy: float, r_out: float, r_in: float) -> list[tuple[float, float]]:
    pts = []
    for k in range(10):
        ang = -math.pi / 2 + k * math.pi / 5
        r = r_out if k % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def task_text(lang: str, en: str, zh: str) -> str:
    return zh if lang == "zh" else en


def pt(bbox: tuple[int, int, int, int], rng: random.Random, frac: float = 0.16) -> tuple[int, int]:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    x = cx + rng.uniform(-frac, frac) * (x1 - x0)
    y = cy + rng.uniform(-frac, frac) * (y1 - y0)
    x = min(max(x, x0 + 2), x1 - 2)
    y = min(max(y, y0 + 2), y1 - 2)
    return int(round(x)), int(round(y))


def click_step(screen: Screen, bbox: tuple[int, int, int, int], label: str, thought: str, detail: str, rng: random.Random, frac: float = 0.16) -> dict[str, Any]:
    x, y = pt(bbox, rng, frac)
    return {
        "img": screen.img.copy(),
        "action": {"type": "click", "x": x, "y": y, "label": label},
        "thought": thought,
        "message": "",
        "detail": detail,
    }


def type_step(screen: Screen, text: str, thought: str, detail: str | None = None) -> dict[str, Any]:
    return {
        "img": screen.img.copy(),
        "action": {"type": "type", "text": text},
        "thought": thought,
        "message": "",
        "detail": detail or f"Typed {len(text)} characters.",
    }


def key_step(screen: Screen, keys: str, thought: str, detail: str | None = None) -> dict[str, Any]:
    return {
        "img": screen.img.copy(),
        "action": {"type": "key", "keys": keys},
        "thought": thought,
        "message": "",
        "detail": detail or f"Pressed {keys}.",
    }


def drag_step(screen: Screen, start: tuple[int, int], end: tuple[int, int], label: str, thought: str, detail: str) -> dict[str, Any]:
    return {
        "img": screen.img.copy(),
        "action": {"type": "drag", "x": start[0], "y": start[1], "to_x": end[0], "to_y": end[1], "label": label},
        "thought": thought,
        "message": "",
        "detail": detail,
    }


def finish_traj(category: str, task: str, lang: str, steps: list[dict[str, Any]], done_text: str, done_img: Image.Image, message: str | None = None) -> dict[str, Any]:
    steps.append(
        {
            "img": done_img,
            "action": {"type": "done", "text": done_text},
            "thought": "Task complete.",
            "message": done_text if message is None else message,
            "detail": done_text,
        }
    )
    return {"category": category, "task": task, "lang": lang, "steps": steps}


def _header(s: Screen, content: tuple[int, int, int, int], title: str, subtitle: str | None = None) -> int:
    x0, y0, x1, y1 = content
    s.text((x0, y0), title, 19, "bold")
    if subtitle:
        s.text((x0, y0 + s.px(26)), subtitle, 12, "regular", "muted")
        return y0 + s.px(52)
    return y0 + s.px(34)


# ============================================================================
# 1. Settings
# ============================================================================
SETTINGS_TOGGLES = ["Auto-update", "Desktop notifications", "Sound effects", "Usage analytics", "Start on login"]
LANGUAGES = ["English", "Deutsch", "Français", "Español", "Italiano"]


def _draw_settings(s: Screen, *, toggle_states: dict[str, bool], dropdown_open: bool, language: str, toast: str | None = None, dirty: bool = False) -> dict[str, Any]:
    content = s.window("Settings")
    x0, y0, x1, y1 = content
    side = s.sidebar((x0, y0, x0 + s.px(190), y1), ["General", "Appearance", "Notifications", "Privacy", "Advanced"], 0, "PREFERENCES")
    mx = x0 + s.px(216)
    elements: dict[str, Any] = {}
    s.text((mx, y0), "General", 20, "bold")
    s.text((mx, y0 + s.px(28)), "Manage startup, updates and language.", 12, "regular", "muted")
    card = s.card((mx, y0 + s.px(58), x1, y0 + s.px(58) + s.px(44) * len(SETTINGS_TOGGLES) + s.px(64)))
    cy = card[1] + s.px(18)
    for label in SETTINGS_TOGGLES:
        row_h = s.px(44)
        s.text((card[0] + s.px(18), cy + row_h // 2), label, 14, "semibold", anchor="lm")
        box = s.toggle(card[2] - s.px(64), cy + row_h // 2 - s.px(11), toggle_states.get(label, False))
        elements[f"toggle:{label}"] = box
        cy += row_h
    s.d.line((card[0] + s.px(16), cy + s.px(6), card[2] - s.px(16), cy + s.px(6)), fill=s.theme["border"], width=1)
    cy += s.px(18)
    s.text((card[0] + s.px(18), cy + s.px(16)), "Language", 14, "semibold", anchor="lm")
    dd = (card[2] - s.px(190), cy, card[2] - s.px(18), cy + s.px(34))
    s.input_box(dd, value=language, focus=dropdown_open)
    ddy = (dd[1] + dd[3]) // 2
    s.d.polygon([(dd[2] - s.px(22), ddy - s.px(3)), (dd[2] - s.px(12), ddy - s.px(3)), (dd[2] - s.px(17), ddy + s.px(4))], fill=s.theme["muted"])
    elements["dropdown"] = dd
    if dropdown_open:
        opt_h = s.px(32)
        oy = dd[3] + s.px(4)
        ob = s.card((dd[0], oy, dd[2], oy + opt_h * len(LANGUAGES) + s.px(8)), fill="panel", outline="border", radius=8)
        for i, opt in enumerate(LANGUAGES):
            row = (ob[0] + s.px(4), ob[1] + s.px(4) + i * opt_h, ob[2] - s.px(4), ob[1] + s.px(4) + (i + 1) * opt_h)
            if opt == language:
                s.d.rounded_rectangle(row, radius=s.px(6), fill=s.theme["alt"])
            s.text((row[0] + s.px(10), (row[1] + row[3]) // 2), opt, 13, "regular", anchor="lm")
            elements[f"option:{opt}"] = row
    if dirty:
        s.pill(mx, y1 - s.px(46), "Unsaved changes", fill=s.theme["alt"], fg=s.theme["warn"], size=10.5)
    save = s.button((x1 - s.px(126), y1 - s.px(50), x1, y1 - s.px(14)), "Save changes", "primary")
    elements["save"] = save
    if toast:
        s.toast(toast)
    return elements


def gen_settings_toggle(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    label = pick(rng, SETTINGS_TOGGLES)
    states = {k: False for k in SETTINGS_TOGGLES}
    s = Screen(W, H, theme, rng)
    els = _draw_settings(s, toggle_states=states, dropdown_open=False, language="English", dirty=True)
    task = task_text(lang, f'Turn on the "{label}" toggle in Settings.', f'在设置中打开 "{label}" 开关。')
    steps = [click_step(s, els[f"toggle:{label}"], f"{label} toggle in Settings", f'Toggle "{label}" on.', f"Toggled {label} on.", rng, 0.1)]
    states[label] = True
    s2 = Screen(W, H, theme, rng)
    _draw_settings(s2, toggle_states=states, dropdown_open=False, language="English", toast="Settings saved")
    return finish_traj("settings", task, lang, steps, f"Enabled {label} in Settings.", s2.img)


def gen_settings_dropdown(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    options = [o for o in LANGUAGES if o != "English"]
    target = pick(rng, options)
    s = Screen(W, H, theme, rng)
    els = _draw_settings(s, toggle_states={k: False for k in SETTINGS_TOGGLES}, dropdown_open=False, language="English", dirty=True)
    task = task_text(lang, f'Change the language to "{target}" in Settings.', f'在设置中将语言改为 "{target}"。')
    steps = [click_step(s, els["dropdown"], "Language dropdown in Settings", "Open the language dropdown.", "Opened language options.", rng, 0.18)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_settings(s1, toggle_states={k: False for k in SETTINGS_TOGGLES}, dropdown_open=True, language="English", dirty=True)
    steps.append(click_step(s1, els1[f"option:{target}"], f'"{target}" language option', f'Choose {target}.', f"Selected {target}.", rng, 0.3))
    s2 = Screen(W, H, theme, rng)
    _draw_settings(s2, toggle_states={k: False for k in SETTINGS_TOGGLES}, dropdown_open=False, language=target, toast="Language changed")
    return finish_traj("settings", task, lang, steps, f"Set the language to {target}.", s2.img)


def gen_settings_save(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    s = Screen(W, H, theme, rng)
    els = _draw_settings(s, toggle_states={k: False for k in SETTINGS_TOGGLES}, dropdown_open=False, language="English", dirty=True)
    task = task_text(lang, 'Click "Save changes" in Settings.', '在设置中点击 "Save changes" 按钮。')
    steps = [click_step(s, els["save"], "Save changes button", "Save the updated settings.", "Saved settings.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_settings(s1, toggle_states={k: False for k in SETTINGS_TOGGLES}, dropdown_open=False, language="English", toast="Settings saved")
    return finish_traj("settings", task, lang, steps, "Saved the settings changes.", s1.img)


# ============================================================================
# 2. Dialog
# ============================================================================
def _draw_dialog_app(s: Screen, *, title: str, body: str, buttons: list[tuple[str, str]], checkbox: bool = False, checked: bool = False, show: bool = True, toast: str | None = None):
    s.window("Workspace")
    x0, y0, x1, y1 = s.content
    # simple background app (list + toolbar)
    s.sidebar((x0, y0, x0 + s.px(170), y1), ["Files", "Shared", "Recent", "Trash"], 0, "FILES")
    mx = x0 + s.px(196)
    s.text((mx, y0), "Documents", 18, "bold")
    for i in range(5):
        row = (mx, y0 + s.px(36) + i * s.px(46), x1, y0 + s.px(36) + (i + 1) * s.px(46) - s.px(8))
        s.card(row, fill="panel", outline="border", radius=8)
        s.app_icon(row[0] + s.px(10), row[1] + s.px(7), "F", mix(s.theme["accent"], s.theme["alt"], 0.35), 24)
        s.text((row[0] + s.px(46), (row[1] + row[3]) // 2), f"Project file {i + 1}", 13, "regular", anchor="lm")
    els: dict[str, Any] = {}
    if show:
        s.dim(0.55)
        s.refresh_draw()
        cx0, cy0, cx1, cy1 = s.win
        mw, mh = s.px(470), s.px(250)
        box = ((cx0 + cx1 - mw) // 2, (cy0 + cy1 - mh) // 2, (cx0 + cx1 + mw) // 2, (cy0 + cy1 + mh) // 2)
        s.card(box, fill="window", outline="border", radius=14)
        s.text((box[0] + s.px(24), box[1] + s.px(24)), title, 18, "bold")
        for i, line in enumerate(wrap_text(s.d, body, s.font(13), box[2] - box[0] - s.px(48))[:3]):
            s.text((box[0] + s.px(24), box[1] + s.px(62) + i * s.px(21)), line, 13, "regular", "muted")
        if checkbox:
            els["checkbox"] = s.checkbox(box[0] + s.px(24), box[3] - s.px(78), checked, "Don't ask again")
        by0 = box[3] - s.px(56)
        bw = s.px(108)
        gap = s.px(10)
        total = len(buttons) * bw + (len(buttons) - 1) * gap
        bx = box[2] - s.px(24) - total
        for text, kind in buttons:
            els[f"button:{text}"] = s.button((bx, by0, bx + bw, by0 + s.px(34)), text, kind)
            bx += bw + gap
    if toast:
        s.toast(toast)
    return els


def gen_dialog_cancel(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    title = pick(rng, ["Delete 3 items?", "Discard unsaved changes?", "Install update?"])
    action = {"Delete 3 items?": "Delete", "Discard unsaved changes?": "Discard", "Install update?": "Install"}[title]
    s = Screen(W, H, theme, rng)
    els = _draw_dialog_app(s, title=title, body="This action can't be undone. Review the details before continuing.", buttons=[("Cancel", "ghost"), (action, "danger" if action == "Delete" else "primary")])
    task = task_text(lang, f'Dismiss the "{title}" dialog by clicking Cancel.', f'点击 Cancel 关闭 "{title}" 对话框。')
    steps = [click_step(s, els["button:Cancel"], "Cancel button in dialog", "Cancel this dialog.", "Dialog closed.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_dialog_app(s1, title=title, body="This action can't be undone. Review the details before continuing.", buttons=[("Cancel", "ghost"), (action, "danger" if action == "Delete" else "primary")], show=False, toast="Cancelled")
    return finish_traj("dialog", task, lang, steps, "Cancelled the dialog.", s1.img)


def gen_dialog_confirm(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    title = pick(rng, ["Delete 3 items?", "Reset workspace settings?", "Uninstall extension?"])
    action = {"Delete 3 items?": "Delete", "Reset workspace settings?": "Reset", "Uninstall extension?": "Uninstall"}[title]
    s = Screen(W, H, theme, rng)
    els = _draw_dialog_app(s, title=title, body="Review the details before continuing.", buttons=[("Cancel", "ghost"), (action, "danger")], checkbox=True, checked=False)
    task = task_text(lang, f'Check "Don\'t ask again" and click {action} in the dialog.', f'在对话框中勾选 "Don\'t ask again" 并点击 {action}。')
    steps = [click_step(s, els["checkbox"], "Don't ask again checkbox", "Check the checkbox.", "Checked the checkbox.", rng, 0.1)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_dialog_app(s1, title=title, body="Review the details before continuing.", buttons=[("Cancel", "ghost"), (action, "danger")], checkbox=True, checked=True)
    steps.append(click_step(s1, els1[f"button:{action}"], f"{action} button in dialog", f"Click {action}.", f"Clicked {action}.", rng))
    s2 = Screen(W, H, theme, rng)
    _draw_dialog_app(s2, title=title, body="Review the details before continuing.", buttons=[("Cancel", "ghost"), (action, "danger")], show=False, toast="Confirmed")
    return finish_traj("dialog", task, lang, steps, f"Confirmed the dialog with {action}.", s2.img)


# ============================================================================
# 3. File dialog
# ============================================================================
FILE_NAMES = ["quarterly_report.pdf", "design_brief.docx", "budget_2026.xlsx", "roadmap.md", "logo_final.png", "meeting_notes.txt", "onboarding_slides.pptx", "customer_list.csv", "release_plan.md", "sales_chart.png"]


def _draw_file_dialog(s: Screen, *, mode: str, files: list[str], selected: str | None, filename: str, focus: bool, toast: str | None = None):
    content = s.window("Open File" if mode == "open" else "Save As")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    side = s.sidebar((x0, y0, x0 + s.px(160), y1 - s.px(58)), ["Home", "Desktop", "Documents", "Downloads"], 2, "PLACES")
    mx = x0 + s.px(184)
    s.pill(mx, y0, "Documents", fill=s.theme["alt"], fg=s.theme["text"], size=11)
    list_top = y0 + s.px(32)
    list_box = s.card((mx, list_top, x1, y1 - s.px(68)), fill="panel", outline="border", radius=10)
    row_h = s.px(36)
    for i, name in enumerate(files):
        row = (list_box[0] + s.px(6), list_box[1] + s.px(6) + i * row_h, list_box[2] - s.px(6), list_box[1] + s.px(6) + (i + 1) * row_h - s.px(2))
        if name == selected:
            s.d.rounded_rectangle(row, radius=s.px(6), fill=mix(s.theme["alt"], s.theme["accent"], 0.16), outline=s.theme["accent"], width=1)
        s.app_icon(row[0] + s.px(8), row[1] + s.px(5), "F", mix(s.theme["accent"], s.theme["alt"], 0.4), 22)
        s.text((row[0] + s.px(40), (row[1] + row[3]) // 2), name, 13, "semibold" if name == selected else "regular", anchor="lm")
        els[f"file:{name}"] = row
    if mode == "save":
        inp = s.input_box((mx, y1 - s.px(52), x1 - s.px(250), y1 - s.px(14)), value=filename, placeholder="File name", focus=focus)
        els["name_input"] = inp
        s.text((mx, y1 - s.px(66)), "File name", 11, "semibold", "muted")
    els["cancel"] = s.button((x1 - s.px(226), y1 - s.px(50), x1 - s.px(118), y1 - s.px(14)), "Cancel", "ghost")
    if mode == "open":
        els["open"] = s.button((x1 - s.px(108), y1 - s.px(50), x1, y1 - s.px(14)), "Open", "primary")
    else:
        els["save"] = s.button((x1 - s.px(108), y1 - s.px(50), x1, y1 - s.px(14)), "Save", "primary")
    if toast:
        s.toast(toast)
    return els


def gen_file_open(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    files = rng.sample(FILE_NAMES, 6)
    target = pick(rng, files)
    s = Screen(W, H, theme, rng)
    els = _draw_file_dialog(s, mode="open", files=files, selected=None, filename="", focus=False)
    task = task_text(lang, f'Open the file "{target}" in the file dialog.', f'在文件对话框中打开 "{target}"。')
    steps = [click_step(s, els[f"file:{target}"], f"{target} file row", f"Select {target}.", f"Selected {target}.", rng, 0.3)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_file_dialog(s1, mode="open", files=files, selected=target, filename="", focus=False)
    steps.append(click_step(s1, els1["open"], "Open button in file dialog", f"Click Open to open {target}.", f"Opened {target}.", rng))
    s2 = Screen(W, H, theme, rng)
    _draw_file_dialog(s2, mode="open", files=files, selected=target, filename="", focus=False, toast=f"Opened {target}")
    return finish_traj("file_dialog", task, lang, steps, f"Opened {target}.", s2.img)


def gen_file_save(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    files = rng.sample(FILE_NAMES, 5)
    filename = pick(rng, ["summary_v2.md", "release_notes.txt", "final_report.pdf", "updated_plan.csv"])
    s = Screen(W, H, theme, rng)
    els = _draw_file_dialog(s, mode="save", files=files, selected=None, filename="", focus=False)
    task = task_text(lang, f'Save the file as "{filename}" in Documents.', f'在 Documents 中把文件保存为 "{filename}"。')
    steps = [click_step(s, els["name_input"], "File name input", "Focus the file name field.", "Focused the file name field.", rng, 0.25)]
    s1 = Screen(W, H, theme, rng)
    _draw_file_dialog(s1, mode="save", files=files, selected=None, filename="", focus=True)
    steps.append(type_step(s1, filename, f"Type the file name {filename}.", f"Typed {filename}."))
    s2 = Screen(W, H, theme, rng)
    els2 = _draw_file_dialog(s2, mode="save", files=files, selected=None, filename=filename, focus=True)
    steps.append(click_step(s2, els2["save"], "Save button in file dialog", "Click Save.", f"Saved {filename}.", rng))
    s3 = Screen(W, H, theme, rng)
    _draw_file_dialog(s3, mode="save", files=files, selected=None, filename=filename, focus=False, toast=f"Saved {filename}")
    return finish_traj("file_dialog", task, lang, steps, f"Saved {filename} in Documents.", s3.img)


# ============================================================================
# 4. Table
# ============================================================================
TABLE_ROWS = [
    {"Name": "INV-2041", "Status": "Open", "Owner": "Maya", "Updated": "09:40"},
    {"Name": "INV-2038", "Status": "Paid", "Owner": "Leo", "Updated": "08:12"},
    {"Name": "INV-2035", "Status": "Open", "Owner": "Ava", "Updated": "Yesterday"},
    {"Name": "INV-2031", "Status": "Draft", "Owner": "Noah", "Updated": "Yesterday"},
    {"Name": "INV-2027", "Status": "Paid", "Owner": "Zoe", "Updated": "Dec 12"},
    {"Name": "INV-2022", "Status": "Open", "Owner": "Eli", "Updated": "Dec 10"},
]
TABLE_COLS = ["Name", "Status", "Owner", "Updated"]


def _draw_table(s: Screen, *, rows: list[dict[str, str]], sort_col: str, sort_desc: bool, query: str, search_focus: bool, toast: str | None = None):
    content = s.window("Invoices — Data Table")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    s.text((x0, y0), "Invoices", 19, "bold")
    s.text((x0, y0 + s.px(26)), f"{len(rows)} records", 12, "regular", "muted")
    search = s.input_box((x0 + s.px(150), y0 + s.px(2), x0 + s.px(470), y0 + s.px(34)), value=query, placeholder="Search invoices…", focus=search_focus)
    els["search"] = search
    els["add"] = s.button((x1 - s.px(106), y0 + s.px(2), x1, y0 + s.px(34)), "Add invoice", "primary")
    top = y0 + s.px(54)
    card = s.card((x0, top, x1, y1), fill="panel", outline="border", radius=10)
    header_h = s.px(38)
    col_x = [card[0] + s.px(14), card[0] + s.px(150), card[0] + s.px(270), card[0] + s.px(380), card[2] - s.px(120)]
    col_w = [s.px(136), s.px(120), s.px(110), s.px(120), s.px(110)]
    for ci, col in enumerate(TABLE_COLS):
        hb = (col_x[ci], card[1] + s.px(4), col_x[ci] + col_w[ci], card[1] + header_h)
        s.text((hb[0] + s.px(8), (hb[1] + hb[3]) // 2), col, 12, "semibold", "muted", anchor="lm")
        if col == sort_col:
            ax = hb[0] + col_w[ci] - s.px(18)
            ay = (hb[1] + hb[3]) // 2
            sz = s.px(4)
            pts = [(ax - sz, ay + sz), (ax + sz, ay + sz), (ax, ay - sz)] if sort_desc else [(ax - sz, ay - sz), (ax + sz, ay - sz), (ax, ay + sz)]
            s.d.polygon(pts, fill=s.theme["accent"])
        els[f"header:{col}"] = hb
    s.d.line((card[0] + s.px(8), card[1] + header_h, card[2] - s.px(8), card[1] + header_h), fill=s.theme["border"], width=1)
    row_h = s.px(46)
    for ri, row in enumerate(rows[:6]):
        ry0 = card[1] + header_h + s.px(4) + ri * row_h
        ry1 = ry0 + row_h - s.px(6)
        if ri % 2 == 1:
            s.d.rounded_rectangle((card[0] + s.px(6), ry0, card[2] - s.px(6), ry1), radius=s.px(6), fill=s.theme["alt"])
        cy = (ry0 + ry1) // 2
        for ci, col in enumerate(TABLE_COLS):
            val = row.get(col, "")
            f = s.font(13, "semibold" if ci == 0 else "regular")
            s.d.text((col_x[ci] + s.px(8), cy), truncate(s.d, val, f, col_w[ci] - s.px(12)), font=f, fill=s.theme["text"], anchor="lm")
        btn = s.button((col_x[4], cy - s.px(13), col_x[4] + s.px(92), cy + s.px(13)), "Open", "secondary", 12)
        els[f"open:{row['Name']}"] = btn
    if toast:
        s.toast(toast)
    return els


def gen_table_sort(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    col = pick(rng, ["Name", "Owner", "Updated"])
    rows = list(TABLE_ROWS)
    rows.sort(key=lambda r: r[col], reverse=False)
    s = Screen(W, H, theme, rng)
    els = _draw_table(s, rows=rows, sort_col=col, sort_desc=False, query="", search_focus=False)
    task = task_text(lang, f'Sort the table by the "{col}" column.', f'点击 "{col}" 列标题，按该列对表格排序。')
    steps = [click_step(s, els[f"header:{col}"], f"{col} column header", f"Sort by {col}.", f"Sorted by {col} descending.", rng, 0.3)]
    rows2 = sorted(rows, key=lambda r: r[col], reverse=True)
    s1 = Screen(W, H, theme, rng)
    _draw_table(s1, rows=rows2, sort_col=col, sort_desc=True, query="", search_focus=False, toast=f"Sorted by {col}")
    return finish_traj("table", task, lang, steps, f"Sorted the table by {col}.", s1.img)


def gen_table_action(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    row = pick(rng, TABLE_ROWS)
    s = Screen(W, H, theme, rng)
    els = _draw_table(s, rows=TABLE_ROWS, sort_col="Name", sort_desc=False, query="", search_focus=False)
    task = task_text(lang, f'Click "Open" on the row for "{row["Name"]}".', f'点击 "{row["Name"]}" 这一行的 "Open" 按钮。')
    steps = [click_step(s, els[f"open:{row['Name']}"], f"Open button for {row['Name']}", f"Open {row['Name']}.", f"Opened {row['Name']}.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_table(s1, rows=TABLE_ROWS, sort_col="Name", sort_desc=False, query="", search_focus=False, toast=f"Opened {row['Name']}")
    return finish_traj("table", task, lang, steps, f"Opened {row['Name']}.", s1.img)


def gen_table_search(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    query = pick(rng, ["Paid", "INV-20", "Maya", "Open"])
    s = Screen(W, H, theme, rng)
    els = _draw_table(s, rows=TABLE_ROWS, sort_col="Name", sort_desc=False, query="", search_focus=False)
    task = task_text(lang, f'Search the table for "{query}".', f'在表格搜索框中搜索 "{query}"。')
    steps = [click_step(s, els["search"], "Search input in table toolbar", "Focus the search box.", "Focused the search input.", rng, 0.25)]
    if query.lower() in {"paid", "open"}:
        s1 = Screen(W, H, theme, rng)
        _draw_table(s1, rows=TABLE_ROWS, sort_col="Name", sort_desc=False, query="", search_focus=True)
        steps.append(type_step(s1, query, f"Type {query} into the search box.", f"Typed {query}."))
        s2 = Screen(W, H, theme, rng)
        _draw_table(s2, rows=TABLE_ROWS, sort_col="Name", sort_desc=False, query=query, search_focus=True)
        steps.append(key_step(s2, "enter", "Press Enter to run the search.", "Submitted the search."))
        filtered = [r for r in TABLE_ROWS if query.lower() in json.dumps(r).lower()]
        s3 = Screen(W, H, theme, rng)
        _draw_table(s3, rows=filtered, sort_col="Name", sort_desc=False, query=query, search_focus=False, toast=f"{len(filtered)} results")
    else:
        s1 = Screen(W, H, theme, rng)
        _draw_table(s1, rows=TABLE_ROWS, sort_col="Name", sort_desc=False, query="", search_focus=True)
        steps.append(type_step(s1, query, f"Type {query} into the search box.", f"Typed {query}."))
        s2 = Screen(W, H, theme, rng)
        _draw_table(s2, rows=TABLE_ROWS, sort_col="Name", sort_desc=False, query=query, search_focus=True)
        steps.append(key_step(s2, "enter", "Press Enter to run the search.", "Submitted the search."))
        filtered = [r for r in TABLE_ROWS if query.lower() in json.dumps(r).lower()]
        s3 = Screen(W, H, theme, rng)
        _draw_table(s3, rows=filtered, sort_col="Name", sort_desc=False, query=query, search_focus=False, toast=f"{len(filtered)} results")
    return finish_traj("table", task, lang, steps, f"Searched the table for {query}.", s3.img)


# ============================================================================
# 5. Code editor
# ============================================================================
IDE_FILES = ["main.py", "app.py", "utils.py", "README.md", "test_app.py"]
CODE_LINES = {
    "main.py": ["from app import run", "import utils", "", "def main():", "    config = utils.load()", "    run(config)", "", "if __name__ == '__main__':", "    main()"],
    "app.py": ["import utils", "", "def run(config):", "    print('starting', config)", "    return True"],
    "utils.py": ["import json", "", "def load(path='config.json'):", "    with open(path) as f:", "        return json.load(f)"],
    "README.md": ["# Project", "", "A small demo workspace.", "", "- Run main.py to start", "- Tests live in test_app.py"],
    "test_app.py": ["from app import run", "", "def test_run():", "    assert run({}) is True"],
}


def _draw_ide(s: Screen, *, active_file: str, run_output: str | None = None, toast: str | None = None):
    content = s.window("Code Studio")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    # toolbar
    s.button((x0, y0, x0 + s.px(86), y0 + s.px(30)), "Run", "primary", 12)
    els["run"] = (x0, y0, x0 + s.px(86), y0 + s.px(30))
    s.button((x0 + s.px(94), y0, x0 + s.px(172), y0 + s.px(30)), "Save", "secondary", 12)
    s.button((x0 + s.px(180), y0, x0 + s.px(268), y0 + s.px(30)), "Terminal", "ghost", 12)
    s.pill(x1 - s.px(110), y0 + s.px(4), "Python 3.12", fill=s.theme["alt"], fg=s.theme["muted"], size=10.5)
    top = y0 + s.px(42)
    # explorer
    exp = s.sidebar((x0, top, x0 + s.px(170), y1 - s.px(170)), IDE_FILES, IDE_FILES.index(active_file), "EXPLORER")
    els.update({f"file:{k}": v for k, v in exp.items()})
    # editor
    ed = s.card((x0 + s.px(186), top, x1, y1 - s.px(170)), fill="panel", outline="border", radius=10)
    tab_x = ed[0] + s.px(8)
    for name in IDE_FILES[:3]:
        f = s.font(12, "semibold" if name == active_file else "regular")
        w = s.d.textlength(name, font=f) + s.px(26)
        tab = (tab_x, ed[1] + s.px(6), tab_x + int(w), ed[1] + s.px(34))
        if name == active_file:
            s.d.rounded_rectangle(tab, radius=s.px(6), fill=s.theme["alt"], outline=s.theme["border"], width=1)
        s.d.text((tab[0] + s.px(12), (tab[1] + tab[3]) // 2), name, font=f, fill=s.theme["text"] if name == active_file else s.theme["muted"], anchor="lm")
        els[f"tab:{name}"] = tab
        tab_x = tab[2] + s.px(6)
    s.d.line((ed[0] + 1, ed[1] + s.px(40), ed[2] - 1, ed[1] + s.px(40)), fill=s.theme["border"], width=1)
    lines = CODE_LINES.get(active_file, [])
    ly = ed[1] + s.px(52)
    lh = s.px(21)
    for i, line in enumerate(lines[:14]):
        s.text((ed[0] + s.px(14), ly), f"{i + 1:>2}", 11, "mono", "dim")
        color = "accent" if line.strip().startswith(("def ", "from ", "import ")) else ("muted" if line.strip().startswith("#") else "text")
        s.text((ed[0] + s.px(40), ly), truncate(s.d, line, s.font(12.5, "mono"), ed[2] - ed[0] - s.px(60)), 12.5, "mono", color)
        ly += lh
    # terminal panel
    term = s.card((x0 + s.px(186), y1 - s.px(156), x1, y1), fill="input", outline="border", radius=10)
    s.text((term[0] + s.px(14), term[1] + s.px(10)), "TERMINAL", 10, "semibold", "dim")
    out_lines = run_output.split("\n") if run_output else ["$ python " + active_file]
    for i, line in enumerate(out_lines[:4]):
        s.text((term[0] + s.px(14), term[1] + s.px(32) + i * s.px(20)), line, 12, "mono", "text" if i else "accent")
    if toast:
        s.toast(toast)
    return els


def gen_ide_open_run(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    target = pick(rng, ["app.py", "utils.py", "test_app.py", "README.md"])
    s = Screen(W, H, theme, rng)
    els = _draw_ide(s, active_file="main.py")
    task = task_text(lang, f'Open "{target}" in the explorer and click Run.', f'在文件浏览器中打开 "{target}"，然后点击 Run。')
    steps = [click_step(s, els[f"file:{target}"], f"{target} in file explorer", f"Open {target}.", f"Opened {target}.", rng, 0.3)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_ide(s1, active_file=target)
    steps.append(click_step(s1, els1["run"], "Run button in toolbar", "Run the current file.", f"Ran {target}.", rng))
    s2 = Screen(W, H, theme, rng)
    _draw_ide(s2, active_file=target, run_output=f"$ python {target}\nstarting workspace\nProcess finished with exit code 0", toast="Run finished")
    return finish_traj("code_editor", task, lang, steps, f"Opened {target} and ran it.", s2.img)


def gen_ide_tab(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    tabs = ["main.py", "app.py", "utils.py"]
    current, target = rng.sample(tabs, 2)
    s = Screen(W, H, theme, rng)
    els = _draw_ide(s, active_file=current)
    task = task_text(lang, f'Switch to the "{target}" editor tab.', f'切换到 "{target}" 编辑器标签页。')
    steps = [click_step(s, els[f"tab:{target}"], f"{target} editor tab", f"Switch to {target}.", f"Switched to {target}.", rng, 0.25)]
    s1 = Screen(W, H, theme, rng)
    _draw_ide(s1, active_file=target)
    return finish_traj("code_editor", task, lang, steps, f"Switched to the {target} tab.", s1.img)


def gen_ide_run(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    s = Screen(W, H, theme, rng)
    els = _draw_ide(s, active_file="main.py")
    task = task_text(lang, "Click the Run button to run the current file.", "点击 Run 按钮运行当前文件。")
    steps = [click_step(s, els["run"], "Run button in toolbar", "Run main.py.", "Ran main.py.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_ide(s1, active_file="main.py", run_output="$ python main.py\nstarting workspace\nProcess finished with exit code 0", toast="Run finished")
    return finish_traj("code_editor", task, lang, steps, "Ran the current file.", s1.img)


# ============================================================================
# 6. Browser
# ============================================================================
BROWSER_LINKS = ["Documentation", "Pricing", "Blog", "Changelog"]
BROWSER_TABS = ["Home", "Docs", "Pricing"]
SEARCH_QUERIES = ["open source browser", "desktop automation", "computer use agent"]


def _draw_browser(s: Screen, *, tab: str, heading: str, search_value: str, search_focus: bool, results: list[str] | None = None, toast: str | None = None):
    content = s.window("Web Browser")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    # tabs
    tx = x0
    for name in BROWSER_TABS:
        w = s.px(112)
        tabb = (tx, y0, tx + w, y0 + s.px(30))
        active = name == tab
        s.d.rounded_rectangle(tabb, radius=s.px(8), fill=s.theme["alt"] if active else s.theme["panel"], outline=s.theme["border"], width=1)
        s.d.text((tabb[0] + s.px(12), (tabb[1] + tabb[3]) // 2), name, font=s.font(12, "semibold" if active else "regular"), fill=s.theme["text"] if active else s.theme["muted"], anchor="lm")
        els[f"tab:{name}"] = tabb
        tx += w + s.px(6)
    bar_y = y0 + s.px(38)
    icy = bar_y + s.px(16)
    for i in range(2):
        bx = x0 + s.px(12) + i * s.px(30)
        sgn = 1 if i == 0 else -1
        s.d.line([(bx + sgn * s.px(4), icy - s.px(6)), (bx - sgn * s.px(4), icy), (bx + sgn * s.px(4), icy + s.px(6))], fill=s.theme["muted"], width=s.px(2), joint="curve")
    rcx = x0 + s.px(76)
    s.d.arc((rcx - s.px(6), icy - s.px(6), rcx + s.px(6), icy + s.px(6)), 40, 330, fill=s.theme["muted"], width=s.px(2))
    s.d.polygon([(rcx + s.px(2), icy - s.px(7)), (rcx + s.px(8), icy - s.px(4)), (rcx + s.px(3), icy - s.px(1))], fill=s.theme["muted"])
    url = s.input_box((x0 + s.px(96), bar_y, x1, bar_y + s.px(32)), value=f"https://docs.example.com/{tab.lower()}", focus=False)
    # page
    page = s.card((x0, bar_y + s.px(44), x1, y1), fill="window", outline="border", radius=10)
    px0, py0, px1, py1 = page
    s.text((px0 + s.px(28), py0 + s.px(24)), heading, 22, "bold")
    s.text((px0 + s.px(28), py0 + s.px(56)), "Build and ship reliable desktop agents.", 13, "regular", "muted")
    # search
    sb = s.input_box((px0 + s.px(28), py0 + s.px(88), px0 + s.px(440), py0 + s.px(122)), value=search_value, placeholder="Search the docs…", focus=search_focus)
    els["search"] = sb
    els["search_btn"] = s.button((sb[2] + s.px(10), sb[1], sb[2] + s.px(106), sb[3]), "Search", "primary", 12)
    if results is not None:
        for i, item in enumerate(results[:4]):
            row = (px0 + s.px(28), py0 + s.px(142) + i * s.px(44), px1 - s.px(28), py0 + s.px(142) + (i + 1) * s.px(44) - s.px(8))
            s.card(row, fill="panel", outline="border", radius=8)
            s.text((row[0] + s.px(14), (row[1] + row[3]) // 2), item, 13, "semibold", anchor="lm")
    else:
        s.text((px0 + s.px(28), py0 + s.px(150)), "Quick links", 12, "semibold", "dim")
        lx, ly = px0 + s.px(28), py0 + s.px(174)
        for i, name in enumerate(BROWSER_LINKS):
            w, h = s.px(200), s.px(54)
            card = s.card((lx + i * (w + s.px(12)), ly, lx + i * (w + s.px(12)) + w, ly + h), fill="panel", outline="border", radius=9)
            s.text((card[0] + s.px(14), card[1] + s.px(18)), name, 14, "semibold", anchor="lm")
            s.text((card[0] + s.px(14), card[1] + s.px(38)), "Read the guide →", 11, "regular", "muted", anchor="lm")
            els[f"link:{name}"] = card
        s.text((px0 + s.px(28), ly + s.px(86)), "Everything you need to build, test and deploy computer-use agents.", 13, "regular", "muted")
        for i, line in enumerate(["Streaming video-to-action runtime", "Two-tier safety and approval gates", "Reproducible evaluation and training"]):
            s.text((px0 + s.px(28), ly + s.px(116) + i * s.px(24)), f"•  {line}", 13, "regular", "text")
    if toast:
        s.toast(toast)
    return els


def gen_browser_link(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    link = pick(rng, BROWSER_LINKS)
    s = Screen(W, H, theme, rng)
    els = _draw_browser(s, tab="Home", heading="OpenSkydive Docs", search_value="", search_focus=False)
    task = task_text(lang, f'Click the "{link}" link on the page.', f'点击页面上的 "{link}" 链接。')
    steps = [click_step(s, els[f"link:{link}"], f"{link} link on the page", f"Open the {link} page.", f"Opened {link}.", rng, 0.3)]
    s1 = Screen(W, H, theme, rng)
    _draw_browser(s1, tab="Home", heading=link, search_value="", search_focus=False, toast=f"Loaded {link}")
    return finish_traj("browser", task, lang, steps, f"Opened the {link} page.", s1.img)


def gen_browser_search(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    q = pick(rng, SEARCH_QUERIES)
    s = Screen(W, H, theme, rng)
    els = _draw_browser(s, tab="Docs", heading="Search the docs", search_value="", search_focus=False)
    task = task_text(lang, f'Search the docs for "{q}".', f'在文档中搜索 "{q}"。')
    steps = [click_step(s, els["search"], "Search input on the page", "Focus the search box.", "Focused the search input.", rng, 0.25)]
    s1 = Screen(W, H, theme, rng)
    _draw_browser(s1, tab="Docs", heading="Search the docs", search_value="", search_focus=True)
    steps.append(type_step(s1, q, f"Type the query {q}.", f"Typed {q}."))
    s2 = Screen(W, H, theme, rng)
    els2 = _draw_browser(s2, tab="Docs", heading="Search the docs", search_value=q, search_focus=True)
    steps.append(click_step(s2, els2["search_btn"], "Search button", "Run the search.", "Searched the docs.", rng))
    results = [f"{q} — Getting started", f"{q} — API reference", f"{q} — Examples", f"{q} — FAQ"]
    s3 = Screen(W, H, theme, rng)
    _draw_browser(s3, tab="Docs", heading=f"Results for “{q}”", search_value=q, search_focus=False, results=results)
    return finish_traj("browser", task, lang, steps, f"Searched for {q}.", s3.img)


def gen_browser_tab(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    current, target = rng.sample(BROWSER_TABS, 2)
    s = Screen(W, H, theme, rng)
    els = _draw_browser(s, tab=current, heading="OpenSkydive Docs", search_value="", search_focus=False)
    task = task_text(lang, f'Switch to the "{target}" browser tab.', f'切换到浏览器 "{target}" 标签页。')
    steps = [click_step(s, els[f"tab:{target}"], f"{target} browser tab", f"Switch to the {target} tab.", f"Switched to {target}.", rng, 0.3)]
    s1 = Screen(W, H, theme, rng)
    _draw_browser(s1, tab=target, heading=f"{target} — OpenSkydive", search_value="", search_focus=False)
    return finish_traj("browser", task, lang, steps, f"Switched to the {target} tab.", s1.img)


# ============================================================================
# 7. Calendar
# ============================================================================
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def _draw_calendar(s: Screen, *, year: int, month: int, selected: int | None, toast: str | None = None):
    content = s.window("Calendar", "2026")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    title = f"{MONTHS[month - 1]} {year}"
    s.text((x0, y0 + s.px(4)), title, 20, "bold")
    nav = [(x0 + s.px(250), "<"), (x0 + s.px(286), ">")]
    for bx, ch in nav:
        s.button((bx, y0, bx + s.px(30), y0 + s.px(30)), ch, "secondary", 14)
    els["prev"] = (x0 + s.px(250), y0, x0 + s.px(280), y0 + s.px(30))
    els["next"] = (x0 + s.px(286), y0, x0 + s.px(316), y0 + s.px(30))
    els["today"] = s.button((x0 + s.px(326), y0, x0 + s.px(392), y0 + s.px(30)), "Today", "ghost", 12)
    els["new"] = s.button((x1 - s.px(112), y0, x1, y0 + s.px(30)), "New event", "primary", 12)
    top = y0 + s.px(48)
    grid = s.card((x0, top, x1 - s.px(210), y1), fill="panel", outline="border", radius=10)
    gx0, gy0, gx1, gy1 = grid
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    col_w = (gx1 - gx0 - s.px(16)) / 7.0
    for i, day in enumerate(days):
        s.text((gx0 + s.px(8) + i * col_w + col_w / 2, gy0 + s.px(18)), day, 11, "semibold", "dim", anchor="mm")
    weeks = calendar.monthcalendar(year, month)
    row_h = (gy1 - gy0 - s.px(40)) / max(1, len(weeks))
    for wi, week in enumerate(weeks):
        for di, day in enumerate(week):
            if day == 0:
                continue
            cell = (int(gx0 + s.px(8) + di * col_w + 2), int(gy0 + s.px(36) + wi * row_h + 2), int(gx0 + s.px(8) + (di + 1) * col_w - 2), int(gy0 + s.px(36) + (wi + 1) * row_h - 2))
            if day == selected:
                s.d.rounded_rectangle(cell, radius=s.px(8), fill=mix(s.theme["alt"], s.theme["accent"], 0.22), outline=s.theme["accent"], width=s.px(1.5))
            s.text((cell[0] + s.px(8), cell[1] + s.px(8)), str(day), 12, "semibold" if day == selected else "regular", "text" if day <= 28 or wi < 4 else "muted")
            if day % 7 == 3:
                s.pill(cell[0] + s.px(6), cell[3] - s.px(20), "Standup", fill=mix(s.theme["alt"], s.theme["accent"], 0.25), fg=s.theme["text"], size=8.5)
            els[f"day:{day}"] = cell
    agenda = s.card((x1 - s.px(196), top, x1, y1), fill="panel", outline="border", radius=10)
    s.text((agenda[0] + s.px(16), agenda[1] + s.px(18)), "Agenda", 14, "bold")
    if selected:
        s.text((agenda[0] + s.px(16), agenda[1] + s.px(46)), f"{MONTHS[month - 1]} {selected}, {year}", 12, "semibold", "muted")
        for i, item in enumerate(["09:30  Team standup", "13:00  Design review", "16:00  Focus block"]):
            row = (agenda[0] + s.px(12), agenda[1] + s.px(72) + i * s.px(40), agenda[2] - s.px(12), agenda[1] + s.px(72) + (i + 1) * s.px(40) - s.px(6))
            s.card(row, fill="alt", outline="border", radius=7)
            s.text((row[0] + s.px(10), (row[1] + row[3]) // 2), item, 11.5, "regular", anchor="lm")
    else:
        s.text((agenda[0] + s.px(16), agenda[1] + s.px(46)), "Select a date to see events.", 12, "regular", "dim")
    if toast:
        s.toast(toast)
    return els


def gen_cal_select(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    year, month = 2026, rng.choice([3, 4, 5, 6])
    day = rng.choice([6, 9, 12, 16, 19, 23, 26])
    s = Screen(W, H, theme, rng)
    els = _draw_calendar(s, year=year, month=month, selected=None)
    task = task_text(lang, f"Select {MONTHS[month - 1]} {day} in the calendar.", f"在日历中选择 {year} 年 {month} 月 {day} 日。")
    steps = [click_step(s, els[f"day:{day}"], f"{MONTHS[month - 1]} {day} date cell", f"Select {MONTHS[month - 1]} {day}.", f"Selected {MONTHS[month - 1]} {day}.", rng, 0.25)]
    s1 = Screen(W, H, theme, rng)
    _draw_calendar(s1, year=year, month=month, selected=day)
    return finish_traj("calendar", task, lang, steps, f"Selected {MONTHS[month - 1]} {day}, {year}.", s1.img)


def gen_cal_next(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    year, month = 2026, rng.choice([2, 3, 4, 5, 6, 7])
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    day = rng.choice([7, 11, 15, 20, 24])
    s = Screen(W, H, theme, rng)
    els = _draw_calendar(s, year=year, month=month, selected=None)
    task = task_text(lang, f"Go to the next month and select {MONTHS[nm - 1]} {day}.", f"切换到下个月，并选择 {nm} 月 {day} 日。")
    steps = [click_step(s, els["next"], "Next month button", "Go to the next month.", "Moved to the next month.", rng)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_calendar(s1, year=ny, month=nm, selected=None)
    steps.append(click_step(s1, els1[f"day:{day}"], f"{MONTHS[nm - 1]} {day} date cell", f"Select {MONTHS[nm - 1]} {day}.", f"Selected {MONTHS[nm - 1]} {day}.", rng, 0.25))
    s2 = Screen(W, H, theme, rng)
    _draw_calendar(s2, year=ny, month=nm, selected=day)
    return finish_traj("calendar", task, lang, steps, f"Selected {MONTHS[nm - 1]} {day}, {ny}.", s2.img)


def gen_cal_new_event(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    year, month = 2026, rng.choice([3, 4, 5, 6])
    day = rng.choice([8, 14, 18, 22, 27])
    s = Screen(W, H, theme, rng)
    els = _draw_calendar(s, year=year, month=month, selected=None)
    task = task_text(lang, f"Create a new event on {MONTHS[month - 1]} {day}.", f"在 {month} 月 {day} 日创建一个新日程。")
    steps = [click_step(s, els[f"day:{day}"], f"{MONTHS[month - 1]} {day} date cell", f"Select {MONTHS[month - 1]} {day}.", f"Selected {MONTHS[month - 1]} {day}.", rng, 0.25)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_calendar(s1, year=year, month=month, selected=day)
    steps.append(click_step(s1, els1["new"], "New event button", "Create a new event.", "Opened a new event.", rng))
    s2 = Screen(W, H, theme, rng)
    _draw_calendar(s2, year=year, month=month, selected=day, toast="Event created")
    return finish_traj("calendar", task, lang, steps, f"Created a new event on {MONTHS[month - 1]} {day}.", s2.img)


# ============================================================================
# 8. Mail
# ============================================================================
MAIL_MESSAGES = [
    {"sender": "Maya Chen", "subject": "Launch checklist", "time": "09:12", "preview": "Here is the final checklist for Friday's launch."},
    {"sender": "Leo Patel", "subject": "Design review notes", "time": "08:40", "preview": "Three small changes before we ship the new onboarding."},
    {"sender": "Ava Smith", "subject": "Invoice #2041", "time": "Yesterday", "preview": "Please find the updated invoice attached."},
    {"sender": "Noah Kim", "subject": "Weekly sync", "time": "Yesterday", "preview": "Can we move the sync to 3 pm tomorrow?"},
    {"sender": "Zoe Martin", "subject": "Benchmark results", "time": "Mon", "preview": "5/5 tasks passed — p50 latency is under 210 ms."},
]


def _draw_mail(s: Screen, *, selected: int | None, starred: set[int], reply_open: bool = False, reply_body: str = "", toast: str | None = None):
    content = s.window("Mail")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    side = s.sidebar((x0, y0, x0 + s.px(150), y1), ["Inbox", "Starred", "Sent", "Drafts", "Trash"], 0, "MAIL")
    mx = x0 + s.px(170)
    els["compose"] = s.button((mx, y0, mx + s.px(100), y0 + s.px(30)), "Compose", "primary", 12)
    # toolbar
    tx = mx + s.px(116)
    for name, kind in [("Reply", "secondary"), ("Star", "ghost"), ("Archive", "ghost"), ("Delete", "ghost")]:
        w = s.px(84) if name != "Archive" else s.px(96)
        els[f"toolbar:{name}"] = s.button((tx, y0, tx + w, y0 + s.px(30)), name, kind, 12)
        tx += w + s.px(8)
    top = y0 + s.px(42)
    list_w = s.px(300)
    lst = s.card((mx, top, mx + list_w, y1), fill="panel", outline="border", radius=10)
    row_h = s.px(62)
    for i, msg in enumerate(MAIL_MESSAGES):
        row = (lst[0] + s.px(6), lst[1] + s.px(6) + i * row_h, lst[2] - s.px(6), lst[1] + s.px(6) + (i + 1) * row_h - s.px(4))
        if selected == i:
            s.d.rounded_rectangle(row, radius=s.px(8), fill=mix(s.theme["alt"], s.theme["accent"], 0.16), outline=s.theme["accent"], width=1)
        f = s.font(12.5, "semibold")
        s.d.text((row[0] + s.px(10), row[1] + s.px(14)), truncate(s.d, msg["sender"], f, list_w - s.px(90)), font=f, fill=s.theme["text"], anchor="lm")
        s.d.text((row[2] - s.px(10), row[1] + s.px(14)), msg["time"], font=s.font(10.5), fill=s.theme["dim"], anchor="rm")
        s.d.text((row[0] + s.px(10), row[1] + s.px(34)), truncate(s.d, msg["subject"], s.font(12, "semibold" if selected == i else "regular"), list_w - s.px(24)), font=s.font(12, "semibold" if selected == i else "regular"), fill=s.theme["text"], anchor="lm")
        s.text((row[0] + s.px(10), row[1] + s.px(50)), truncate(s.d, msg["preview"], s.font(10.5), list_w - s.px(24)), 10.5, "regular", "muted", anchor="lm")
        if i in starred:
            scx, scy = row[2] - s.px(15), row[1] + s.px(34)
            s.d.polygon(star_points(scx, scy, s.px(7), s.px(3)), fill=s.theme["warn"])
        els[f"message:{i}"] = row
    pane = s.card((mx + list_w + s.px(12), top, x1, y1), fill="panel", outline="border", radius=10)
    if selected is not None:
        msg = MAIL_MESSAGES[selected]
        s.text((pane[0] + s.px(20), pane[1] + s.px(20)), msg["subject"], 18, "bold")
        s.text((pane[0] + s.px(20), pane[1] + s.px(50)), f"From {msg['sender']} · {msg['time']}", 12, "regular", "muted")
        body_y = pane[1] + s.px(88)
        for i, line in enumerate(wrap_text(s.d, msg["preview"] + " Let me know if anything else is needed before we send it out to the team.", s.font(13), pane[2] - pane[0] - s.px(40))[:5]):
            s.text((pane[0] + s.px(20), body_y + i * s.px(22)), line, 13, "regular", "text")
        if reply_open:
            ry = pane[3] - s.px(150)
            s.d.line((pane[0] + s.px(16), ry - s.px(12), pane[2] - s.px(16), ry - s.px(12)), fill=s.theme["border"], width=1)
            s.text((pane[0] + s.px(20), ry), f"Reply to {msg['sender']}", 12, "semibold", "muted")
            reply_box = s.input_box((pane[0] + s.px(20), ry + s.px(22), pane[2] - s.px(20), ry + s.px(86)), value=reply_body, placeholder="Write a reply…", focus=True)
            els["reply_box"] = reply_box
            els["send"] = s.button((pane[2] - s.px(104), ry + s.px(96), pane[2] - s.px(20), ry + s.px(126)), "Send", "primary", 12)
    else:
        s.text(((pane[0] + pane[2]) // 2, (pane[1] + pane[3]) // 2), "Select a message to read it", 13, "regular", "dim", anchor="mm")
    if toast:
        s.toast(toast)
    return els


def gen_mail_open(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    idx = rng.randrange(len(MAIL_MESSAGES))
    msg = MAIL_MESSAGES[idx]
    s = Screen(W, H, theme, rng)
    els = _draw_mail(s, selected=None, starred=set())
    task = task_text(lang, f'Open the email with subject "{msg["subject"]}".', f'打开主题为 "{msg["subject"]}" 的邮件。')
    steps = [click_step(s, els[f"message:{idx}"], f'Email from {msg["sender"]} with subject {msg["subject"]}', "Open the email.", f"Opened {msg['subject']}.", rng, 0.3)]
    s1 = Screen(W, H, theme, rng)
    _draw_mail(s1, selected=idx, starred=set())
    return finish_traj("mail", task, lang, steps, f"Opened the email {msg['subject']}.", s1.img)


def gen_mail_reply(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    idx = rng.randrange(len(MAIL_MESSAGES))
    msg = MAIL_MESSAGES[idx]
    reply_text = pick(rng, ["Thanks, looks good to me.", "Got it — I will take a look.", "Approved, let's ship it."])
    s = Screen(W, H, theme, rng)
    els = _draw_mail(s, selected=idx, starred=set())
    task = task_text(lang, f'Reply to {msg["sender"]} with "{reply_text}" and send it.', f'回复 {msg["sender"]}：" {reply_text}" 并发送。')
    # Step 1: click Reply directly on selected message
    steps = [click_step(s, els["toolbar:Reply"], "Reply button", "Start a reply.", "Opened the reply box.", rng)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_mail(s1, selected=idx, starred=set(), reply_open=True, reply_body="")
    steps.append(click_step(s1, els1["reply_box"], "Reply text field", "Focus the reply box.", "Focused the reply box.", rng, 0.2))
    s2 = Screen(W, H, theme, rng)
    _draw_mail(s2, selected=idx, starred=set(), reply_open=True, reply_body="")
    steps.append(type_step(s2, reply_text, "Type the reply.", f"Typed {len(reply_text)} characters."))
    s3 = Screen(W, H, theme, rng)
    els3 = _draw_mail(s3, selected=idx, starred=set(), reply_open=True, reply_body=reply_text)
    steps.append(click_step(s3, els3["send"], "Send button", "Send the reply.", f"Sent reply to {msg['sender']}.", rng))
    s4 = Screen(W, H, theme, rng)
    _draw_mail(s4, selected=idx, starred=set(), reply_open=False, toast=f"Reply sent to {msg['sender']}")
    return finish_traj("mail", task, lang, steps, f"Replied to {msg['sender']}.", s4.img)


def gen_mail_star(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    idx = rng.randrange(len(MAIL_MESSAGES))
    msg = MAIL_MESSAGES[idx]
    s = Screen(W, H, theme, rng)
    els = _draw_mail(s, selected=idx, starred=set())
    task = task_text(lang, f'Star the email "{msg["subject"]}".', f'给邮件 "{msg["subject"]}" 加星标。')
    steps = [click_step(s, els["toolbar:Star"], "Star button", "Star the email.", f"Starred {msg['subject']}.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_mail(s1, selected=idx, starred={idx}, toast="Message starred")
    return finish_traj("mail", task, lang, steps, f"Starred the email {msg['subject']}.", s1.img)


# ============================================================================
# 9. Photo editor
# ============================================================================
PHOTO_TOOLS = ["Crop", "Brush", "Eraser", "Blur", "Text"]


def _draw_photo_editor(s: Screen, *, active_tool: str | None, stroke: tuple[tuple[int, int], tuple[int, int]] | None = None, toast: str | None = None):
    content = s.window("Photo Editor")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    tools_left = x0
    tw = s.px(74)
    for i, tool in enumerate(PHOTO_TOOLS):
        box = (tools_left, y0 + i * s.px(40), tools_left + tw, y0 + i * s.px(40) + s.px(32))
        active = tool == active_tool
        s.d.rounded_rectangle(box, radius=s.px(8), fill=mix(s.theme["alt"], s.theme["accent"], 0.25) if active else s.theme["panel"], outline=s.theme["accent"] if active else s.theme["border"], width=1)
        s.d.text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), tool, font=s.font(12, "semibold"), fill=s.theme["text"], anchor="mm")
        els[f"tool:{tool}"] = box
    canvas = s.card((x0 + tw + s.px(12), y0, x1 - s.px(184), y1 - s.px(40)), fill=s.theme["alt"], outline=s.theme["border"], radius=10)
    cx0, cy0, cx1, cy1 = canvas
    pad = s.px(14)
    ph = (cx0 + pad, cy0 + pad, cx1 - pad, cy1 - pad)
    # stylised landscape photo
    ph_h = ph[3] - ph[1]
    img_h = ph_h // 2
    for yy in range(ph[1], ph[1] + img_h):
        k = (yy - ph[1]) / max(1, img_h)
        col = mix((251, 146, 60), (99, 102, 241), k)
        s.d.line((ph[0], yy, ph[2], yy), fill=col, width=1)
    sun_r = max(10, s.px(46))
    sx, sy = ph[2] - s.px(90), ph[1] + img_h // 2
    s.d.ellipse((sx - sun_r, sy - sun_r, sx + sun_r, sy + sun_r), fill=(253, 224, 71))
    mid_y = ph[1] + img_h
    s.d.polygon([(ph[0], mid_y), (ph[0] + int((ph[2] - ph[0]) * 0.3), mid_y - s.px(60)), (ph[0] + int((ph[2] - ph[0]) * 0.55), mid_y)], fill=mix(s.theme["window"], (0, 0, 0), 0.35))
    s.d.polygon([(ph[0] + int((ph[2] - ph[0]) * 0.42), mid_y), (ph[0] + int((ph[2] - ph[0]) * 0.72), mid_y - s.px(86)), (ph[2], mid_y)], fill=mix(s.theme["window"], (0, 0, 0), 0.25))
    s.d.rectangle((ph[0], mid_y, ph[2], ph[3]), fill=(23, 37, 84))
    for i in range(5):
        yy = mid_y + s.px(12) + i * s.px(16)
        s.d.line((sx - s.px(54) + i * s.px(6), yy, sx + s.px(54) - i * s.px(6), yy), fill=(251, 191, 36), width=max(1, s.px(2)))
    if stroke:
        s.d.line((*stroke[0], *stroke[1]), fill=s.theme["accent"], width=max(3, s.px(5)))
    els["canvas"] = ph
    # right panel
    rp = s.card((x1 - s.px(170), y0, x1, y1 - s.px(40)), fill="panel", outline="border", radius=10)
    s.text((rp[0] + s.px(14), rp[1] + s.px(16)), "Adjustments", 12, "semibold", "muted")
    for i, label in enumerate(["Exposure", "Contrast", "Saturation"]):
        ly = rp[1] + s.px(46) + i * s.px(48)
        s.text((rp[0] + s.px(14), ly), label, 11.5, "regular", "text")
        bar = (rp[0] + s.px(14), ly + s.px(16), rp[2] - s.px(14), ly + s.px(22))
        s.d.rounded_rectangle(bar, radius=s.px(3), fill=s.theme["alt"])
        frac = 0.62 - i * 0.14
        s.d.rounded_rectangle((bar[0], bar[1], bar[0] + int((bar[2] - bar[0]) * frac), bar[3]), radius=s.px(3), fill=s.theme["accent"])
        knob_x = bar[0] + int((bar[2] - bar[0]) * frac)
        s.d.ellipse((knob_x - s.px(5), bar[1] - s.px(3), knob_x + s.px(5), bar[3] + s.px(3)), fill=s.theme["text"])
    els["export"] = s.button((rp[0] + s.px(14), rp[3] - s.px(48), rp[2] - s.px(14), rp[3] - s.px(14)), "Export", "primary", 12.5)
    if toast:
        s.toast(toast)
    return els


def gen_photo_tool(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    tool = pick(rng, PHOTO_TOOLS)
    s = Screen(W, H, theme, rng)
    els = _draw_photo_editor(s, active_tool=None)
    task = task_text(lang, f'Select the "{tool}" tool in the photo editor.', f'在图片编辑器中选择 "{tool}" 工具。')
    steps = [click_step(s, els[f"tool:{tool}"], f"{tool} tool", f"Select the {tool} tool.", f"Selected {tool}.", rng, 0.2)]
    s1 = Screen(W, H, theme, rng)
    _draw_photo_editor(s1, active_tool=tool)
    return finish_traj("photo_editor", task, lang, steps, f"Selected the {tool} tool.", s1.img)


def gen_photo_export(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    s = Screen(W, H, theme, rng)
    els = _draw_photo_editor(s, active_tool="Crop")
    task = task_text(lang, "Click Export to save the edited photo.", "点击 Export 导出编辑后的照片。")
    steps = [click_step(s, els["export"], "Export button", "Export the edited photo.", "Exported photo.png.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_photo_editor(s1, active_tool="Crop", toast="Exported photo.png")
    return finish_traj("photo_editor", task, lang, steps, "Exported the edited photo.", s1.img)


def gen_photo_brush(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    s = Screen(W, H, theme, rng)
    els = _draw_photo_editor(s, active_tool=None)
    task = task_text(lang, "Select the Brush tool and draw a stroke across the photo.", "选择 Brush 工具，并在照片上画一笔。")
    steps = [click_step(s, els["tool:Brush"], "Brush tool", "Select the Brush tool.", "Selected Brush.", rng, 0.2)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_photo_editor(s1, active_tool="Brush")
    cv = els1["canvas"]
    x_a = cv[0] + int((cv[2] - cv[0]) * 0.30)
    y_a = cv[1] + int((cv[3] - cv[1]) * 0.55)
    x_b = cv[0] + int((cv[2] - cv[0]) * 0.62)
    y_b = cv[1] + int((cv[3] - cv[1]) * 0.68)
    steps.append(drag_step(s1, (x_a, y_a), (x_b, y_b), "Brush stroke on the photo canvas", "Draw a brush stroke.", "Drew a brush stroke."))
    s2 = Screen(W, H, theme, rng)
    _draw_photo_editor(s2, active_tool="Brush", stroke=((x_a, y_a), (x_b, y_b)))
    return finish_traj("photo_editor", task, lang, steps, "Drew a brush stroke on the photo.", s2.img)


# ============================================================================
# 10. Media player
# ============================================================================
TRACKS = [
    {"title": "Midnight Drive", "artist": "Neon Harbor", "dur": "3:42"},
    {"title": "Golden Hour", "artist": "Lumen", "dur": "4:08"},
    {"title": "Signal Fires", "artist": "Atlas Bloom", "dur": "3:18"},
    {"title": "Slow Tide", "artist": "Mira Vale", "dur": "3:55"},
    {"title": "City Lights", "artist": "Kova", "dur": "2:59"},
]


def _draw_player(s: Screen, *, current: int, playing: bool, active_playlist: int | None, toast: str | None = None):
    content = s.window("Music Player")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    side = s.sidebar((x0, y0, x0 + s.px(240), y1), [f"{t['title']} — {t['artist']}" for t in TRACKS], active_playlist if active_playlist is not None else current, "PLAYLIST")
    for i, t in enumerate(TRACKS):
        els[f"track:{i}"] = side[f"{t['title']} — {t['artist']}"]
    mx = x0 + s.px(264)
    art = s.card((mx, y0, mx + s.px(250), y0 + s.px(250)), fill=mix(s.theme["alt"], s.theme["accent"], 0.25), outline=s.theme["border"], radius=14)
    s.d.ellipse((art[0] + s.px(70), art[1] + s.px(60), art[2] - s.px(70), art[3] - s.px(60)), fill=mix(s.theme["accent"], (0, 0, 0), 0.25))
    s.d.ellipse((art[0] + s.px(108), art[1] + s.px(98), art[2] - s.px(108), art[3] - s.px(98)), fill=s.theme["alt"])
    tr = TRACKS[current]
    tx = mx + s.px(274)
    s.text((tx, y0 + s.px(20)), "NOW PLAYING", 11, "semibold", "dim")
    s.text((tx, y0 + s.px(48)), tr["title"], 24, "bold")
    s.text((tx, y0 + s.px(84)), tr["artist"], 14, "regular", "muted")
    # progress
    prog_y = y0 + s.px(140)
    bar = (tx, prog_y, x1, prog_y + s.px(8))
    s.d.rounded_rectangle(bar, radius=s.px(4), fill=s.theme["alt"])
    frac = 0.38 if playing else 0.32
    s.d.rounded_rectangle((bar[0], bar[1], bar[0] + int((bar[2] - bar[0]) * frac), bar[3]), radius=s.px(4), fill=s.theme["accent"])
    kx = bar[0] + int((bar[2] - bar[0]) * frac)
    s.d.ellipse((kx - s.px(7), bar[1] - s.px(3), kx + s.px(7), bar[3] + s.px(3)), fill=s.theme["text"])
    s.text((bar[0], bar[3] + s.px(12)), "1:24" if playing else "1:12", 11, "regular", "muted")
    s.text((bar[2], bar[3] + s.px(12)), tr["dur"], 11, "regular", "muted", anchor="ra")
    # transport buttons
    ty0 = y0 + s.px(196)
    labels = [("Prev", "ghost"), ("Pause" if playing else "Play", "primary"), ("Next", "ghost"), ("Shuffle", "ghost")]
    bx = tx
    for name, kind in labels:
        w = s.px(104) if name in {"Play", "Pause"} else s.px(88)
        els[f"control:{name}"] = s.button((bx, ty0, bx + w, ty0 + s.px(36)), name, kind, 12.5)
        bx += w + s.px(10)
    # volume
    vy = y0 + s.px(268)
    s.text((tx, vy - s.px(4)), "Volume", 11, "semibold", "muted")
    vbar = (tx, vy + s.px(16), x1, vy + s.px(22))
    s.d.rounded_rectangle(vbar, radius=s.px(3), fill=s.theme["alt"])
    s.d.rounded_rectangle((vbar[0], vbar[1], vbar[0] + int((vbar[2] - vbar[0]) * 0.7), vbar[3]), radius=s.px(3), fill=s.theme["accent"])
    if toast:
        s.toast(toast)
    return els


def gen_player_play(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    idx = rng.randrange(len(TRACKS))
    playing = rng.choice([True, False])
    s = Screen(W, H, theme, rng)
    els = _draw_player(s, current=idx, playing=playing, active_playlist=idx)
    action_name = "Pause" if playing else "Play"
    task = task_text(lang, f"{action_name} the current track.", f"{'暂停' if playing else '播放'}当前曲目。")
    steps = [click_step(s, els[f"control:{action_name}"], f"{action_name} button in music player", f"{action_name} the track.", f"{'Paused' if playing else 'Playing'} {TRACKS[idx]['title']}.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_player(s1, current=idx, playing=not playing, active_playlist=idx)
    return finish_traj("media_player", task, lang, steps, f"{'Paused' if playing else 'Playing'} {TRACKS[idx]['title']}.", s1.img)


def gen_player_next(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    idx = rng.randrange(len(TRACKS) - 1)
    s = Screen(W, H, theme, rng)
    els = _draw_player(s, current=idx, playing=True, active_playlist=idx)
    task = task_text(lang, "Skip to the next track.", "切换到下一首曲目。")
    steps = [click_step(s, els["control:Next"], "Next track button", "Skip to the next track.", "Skipped to the next track.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_player(s1, current=idx + 1, playing=True, active_playlist=idx + 1)
    return finish_traj("media_player", task, lang, steps, f"Skipped to {TRACKS[idx + 1]['title']}.", s1.img)


def gen_player_select(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    current = rng.randrange(len(TRACKS))
    target = rng.choice([i for i in range(len(TRACKS)) if i != current])
    s = Screen(W, H, theme, rng)
    els = _draw_player(s, current=current, playing=True, active_playlist=current)
    task = task_text(lang, f'Play "{TRACKS[target]["title"]}" from the playlist.', f'从播放列表播放 "{TRACKS[target]["title"]}"。')
    steps = [click_step(s, els[f"track:{target}"], f"{TRACKS[target]['title']} playlist item", f"Select {TRACKS[target]['title']}.", f"Playing {TRACKS[target]['title']}.", rng, 0.3)]
    s1 = Screen(W, H, theme, rng)
    _draw_player(s1, current=target, playing=True, active_playlist=target)
    return finish_traj("media_player", task, lang, steps, f"Playing {TRACKS[target]['title']}.", s1.img)


# ============================================================================
# 11. Terminal
# ============================================================================
TERMINAL_TABS = ["bash", "python", "logs"]
TERMINAL_CMDS = {
    "git status": ["On branch main", "Your branch is up to date with 'origin/main'.", "nothing to commit, working tree clean"],
    "ls -la": ["total 24", "drwxr-xr-x  4 user staff  128 Dec 15 09:41 .", "-rw-r--r--  1 user staff 2048 Dec 15 09:40 README.md"],
    "python --version": ["Python 3.12.4"],
    "echo hello": ["hello"],
    "pip list": ["aiohttp 3.9.5", "Pillow 10.4.0", "pytest 8.3.2"],
}


def _draw_terminal(s: Screen, *, tab: str, typed: str = "", history: list[str] | None = None, focused: bool = False, toast: str | None = None):
    content = s.window("Terminal")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    tx = x0
    for name in TERMINAL_TABS:
        w = s.px(104)
        box = (tx, y0, tx + w, y0 + s.px(30))
        active = name == tab
        s.d.rounded_rectangle(box, radius=s.px(8), fill=s.theme["alt"] if active else s.theme["panel"], outline=s.theme["accent"] if active else s.theme["border"], width=1)
        s.d.text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), name, font=s.font(12, "semibold" if active else "regular"), fill=s.theme["text"] if active else s.theme["muted"], anchor="mm")
        els[f"tab:{name}"] = box
        tx += w + s.px(6)
    pane = s.card((x0, y0 + s.px(40), x1, y1), fill=s.theme["input"], outline=s.theme["border"], radius=10)
    lines = history or {
        "bash": ["Welcome to OpenSkydive workspace.", "Last login: Tue Dec 15 09:12:04 on ttys001", ""],
        "python": ["Python 3.12.4 (main, Dec 10 2026)", ">>> import openskydive", ">>> openskydive.__version__", "'0.1.0'"],
        "logs": ["[09:40:02] runtime ready", "[09:40:03] frame stream 4 fps", "[09:40:05] session idle"],
    }[tab]
    ly = pane[1] + s.px(18)
    for line in lines[-12:]:
        color = "accent" if line.startswith("$") or line.startswith("user@") else ("muted" if line.startswith("Last login") else "text")
        s.text((pane[0] + s.px(16), ly), truncate(s.d, line, s.font(12.5, "mono"), pane[2] - pane[0] - s.px(32)), 12.5, "mono", color)
        ly += s.px(22)
    prompt = "user@workspace ~ % " if tab == "bash" else ">>> "
    if typed:
        s.text((pane[0] + s.px(16), ly), prompt + typed, 12.5, "mono", "text")
        if focused:
            w = s.d.textlength(prompt + typed, font=s.font(12.5, "mono"))
            s.d.rectangle((pane[0] + s.px(16) + w + 1, ly - s.px(1), pane[0] + s.px(16) + w + s.px(3), ly + s.px(16)), fill=s.theme["accent"])
        ly += s.px(22)
    elif tab == "bash":
        s.text((pane[0] + s.px(16), ly), prompt, 12.5, "mono", "accent")
        if focused:
            w = s.d.textlength(prompt, font=s.font(12.5, "mono"))
            s.d.rectangle((pane[0] + s.px(16) + w + 1, ly - s.px(1), pane[0] + s.px(16) + w + s.px(3), ly + s.px(16)), fill=s.theme["accent"])
    els["prompt"] = (pane[0], pane[1], pane[2], pane[3])
    if toast:
        s.toast(toast)
    return els


def gen_terminal_cmd(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    cmd = pick(rng, list(TERMINAL_CMDS))
    s = Screen(W, H, theme, rng)
    els = _draw_terminal(s, tab="bash", typed="", history=["Welcome to OpenSkydive workspace.", "Last login: Tue Dec 15 09:12:04 on ttys001", ""], focused=False)
    task = task_text(lang, f'Run "{cmd}" in the terminal.', f'在终端中运行 "{cmd}"。')
    steps = [click_step(s, els["prompt"], "Terminal prompt", "Focus the terminal prompt.", "Focused the terminal.", rng, 0.2)]
    s1 = Screen(W, H, theme, rng)
    _draw_terminal(s1, tab="bash", typed="", history=["Welcome to OpenSkydive workspace.", "Last login: Tue Dec 15 09:12:04 on ttys001", ""], focused=True)
    steps.append(type_step(s1, cmd, f"Type {cmd} into the terminal.", f"Typed {cmd}."))
    s2 = Screen(W, H, theme, rng)
    _draw_terminal(s2, tab="bash", typed=cmd, history=["Welcome to OpenSkydive workspace.", "Last login: Tue Dec 15 09:12:04 on ttys001", ""], focused=True)
    steps.append(key_step(s2, "enter", "Press Enter to run the command.", "Executed the command."))
    out_lines = ["Welcome to OpenSkydive workspace.", "Last login: Tue Dec 15 09:12:04 on ttys001", "", "user@workspace ~ % " + cmd, *TERMINAL_CMDS[cmd]]
    s3 = Screen(W, H, theme, rng)
    _draw_terminal(s3, tab="bash", typed="", history=out_lines, focused=True)
    return finish_traj("terminal", task, lang, steps, f"Ran {cmd} in the terminal.", s3.img)


def gen_terminal_tab(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    current, target = rng.sample(TERMINAL_TABS, 2)
    s = Screen(W, H, theme, rng)
    els = _draw_terminal(s, tab=current)
    task = task_text(lang, f'Switch to the "{target}" terminal tab.', f'切换到 "{target}" 终端标签页。')
    steps = [click_step(s, els[f"tab:{target}"], f"{target} terminal tab", f"Switch to {target}.", f"Switched to {target}.", rng, 0.25)]
    s1 = Screen(W, H, theme, rng)
    _draw_terminal(s1, tab=target)
    return finish_traj("terminal", task, lang, steps, f"Switched to the {target} terminal tab.", s1.img)


# ============================================================================
# 12. Setup wizard
# ============================================================================
WIZARD_OPTIONS = [("Personal", "For my own projects"), ("Work", "Shared team workspace"), ("Education", "Learning and research")]


def _draw_wizard(s: Screen, *, step: int, selected: str | None, accepted: bool, toast: str | None = None):
    content = s.window("Setup Wizard", f"Step {step} of 3")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    card = s.card((x0 + s.px(120), y0 + s.px(10), x1 - s.px(120), y1), fill="panel", outline="border", radius=14)
    cx0, cy0, cx1, cy1 = card
    # progress dots
    for i in range(3):
        cxx = cx0 + s.px(40) + i * s.px(28)
        r = s.px(7)
        filled = i < step
        s.d.ellipse((cxx - r, cy0 + s.px(34) - r, cxx + r, cy0 + s.px(34) + r), fill=s.theme["accent"] if filled else s.theme["alt"], outline=s.theme["border"], width=1)
    title = "How will you use OpenSkydive?" if step == 1 else "Choose your workspace"
    sub = "Pick the option that fits you best. You can change this later." if step == 1 else "Step 2 of 3 — connect a workspace."
    s.text((cx0 + s.px(40), cy0 + s.px(66)), title, 21, "bold")
    s.text((cx0 + s.px(40), cy0 + s.px(100)), sub, 12.5, "regular", "muted")
    if step == 1:
        for i, (name, desc) in enumerate(WIZARD_OPTIONS):
            oy = cy0 + s.px(140) + i * s.px(70)
            box = (cx0 + s.px(40), oy, cx1 - s.px(40), oy + s.px(56))
            active = selected == name
            s.d.rounded_rectangle(box, radius=s.px(10), fill=mix(s.theme["alt"], s.theme["accent"], 0.18) if active else s.theme["alt"], outline=s.theme["accent"] if active else s.theme["border"], width=s.px(1.6) if active else 1)
            r = s.px(8)
            cxr, cyr = box[0] + s.px(24), (box[1] + box[3]) // 2
            s.d.ellipse((cxr - r, cyr - r, cxr + r, cyr + r), fill=s.theme["accent"] if active else s.theme["input"], outline=s.theme["accent"] if active else s.theme["border"], width=1)
            if active:
                s.d.ellipse((cxr - s.px(3.5), cyr - s.px(3.5), cxr + s.px(3.5), cyr + s.px(3.5)), fill=s.theme["accent_text"])
            s.text((box[0] + s.px(46), box[1] + s.px(18)), name, 15, "semibold", anchor="lm")
            s.text((box[0] + s.px(46), box[1] + s.px(38)), desc, 11.5, "regular", "muted", anchor="lm")
            els[f"option:{name}"] = box
        els["checkbox"] = s.checkbox(cx0 + s.px(40), cy1 - s.px(94), accepted, "I accept the terms of service")
    else:
        s.text((cx0 + s.px(40), cy0 + s.px(150)), "Workspace connected.", 15, "semibold")
        s.text((cx0 + s.px(40), cy0 + s.px(178)), "You can invite teammates and sync sessions from Settings.", 12.5, "regular", "muted")
    els["back"] = s.button((cx1 - s.px(258), cy1 - s.px(54), cx1 - s.px(150), cy1 - s.px(18)), "Back", "ghost", 13)
    els["next"] = s.button((cx1 - s.px(136), cy1 - s.px(54), cx1 - s.px(24), cy1 - s.px(18)), "Next", "primary", 13)
    if toast:
        s.toast(toast)
    return els


def gen_wizard_option_next(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    opt = pick(rng, [o[0] for o in WIZARD_OPTIONS])
    s = Screen(W, H, theme, rng)
    els = _draw_wizard(s, step=1, selected=None, accepted=False)
    task = task_text(lang, f'Choose "{opt}" and click Next.', f'选择 "{opt}" 并点击 Next。')
    steps = [click_step(s, els[f"option:{opt}"], f"{opt} option card", f"Choose {opt}.", f"Selected {opt}.", rng, 0.25)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_wizard(s1, step=1, selected=opt, accepted=False)
    steps.append(click_step(s1, els1["next"], "Next button", "Click Next.", "Moved to step 2.", rng))
    s2 = Screen(W, H, theme, rng)
    _draw_wizard(s2, step=2, selected=opt, accepted=False)
    return finish_traj("wizard", task, lang, steps, f"Selected {opt} and continued to step 2.", s2.img)


def gen_wizard_terms_next(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    opt = pick(rng, [o[0] for o in WIZARD_OPTIONS])
    s = Screen(W, H, theme, rng)
    els = _draw_wizard(s, step=1, selected=opt, accepted=False)
    task = task_text(lang, "Accept the terms of service and click Next.", "勾选同意服务条款，然后点击 Next。")
    steps = [click_step(s, els["checkbox"], "I accept the terms of service checkbox", "Accept the terms.", "Accepted the terms.", rng, 0.1)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_wizard(s1, step=1, selected=opt, accepted=True)
    steps.append(click_step(s1, els1["next"], "Next button", "Click Next.", "Moved to step 2.", rng))
    s2 = Screen(W, H, theme, rng)
    _draw_wizard(s2, step=2, selected=opt, accepted=True)
    return finish_traj("wizard", task, lang, steps, "Accepted the terms and continued to step 2.", s2.img)


def gen_wizard_back(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    opt = pick(rng, [o[0] for o in WIZARD_OPTIONS])
    s = Screen(W, H, theme, rng)
    els = _draw_wizard(s, step=2, selected=opt, accepted=True)
    task = task_text(lang, "Click Back to return to the previous step.", "点击 Back 返回上一步。")
    steps = [click_step(s, els["back"], "Back button in setup wizard", "Go back to step 1.", "Returned to step 1.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_wizard(s1, step=1, selected=opt, accepted=True)
    return finish_traj("wizard", task, lang, steps, "Returned to the previous step.", s1.img)


# ============================================================================
# 13. Maps
# ============================================================================
MAP_PLACES = [
    {"name": "City Hall", "x": 0.26, "y": 0.34, "letter": "C"},
    {"name": "Central Park", "x": 0.54, "y": 0.42, "letter": "P"},
    {"name": "Harbor Market", "x": 0.74, "y": 0.68, "letter": "H"},
    {"name": "Tech Hub", "x": 0.38, "y": 0.72, "letter": "T"},
]


def _draw_maps(s: Screen, *, selected: str | None, zoom: int, route: bool = False, toast: str | None = None):
    content = s.window("Maps")
    x0, y0, x1, y1 = content
    els: dict[str, Any] = {}
    side = s.sidebar((x0, y0, x0 + s.px(220), y1), [p["name"] for p in MAP_PLACES], next((i for i, p in enumerate(MAP_PLACES) if p["name"] == selected), None), "SAVED PLACES")
    for name, box in side.items():
        els[f"place:{name}"] = box
    els["directions"] = s.button((x0 + s.px(12), y1 - s.px(48), x0 + s.px(208), y1 - s.px(12)), "Directions", "primary", 12.5)
    map_card = s.card((x0 + s.px(236), y0, x1, y1), fill=mix(s.theme["alt"], s.theme["accent"], 0.06), outline=s.theme["border"], radius=10)
    mx0, my0, mx1, my1 = map_card
    mw, mh = mx1 - mx0, my1 - my0
    # water + parks + roads
    s.d.ellipse((mx0 + mw * 0.02, my0 + mh * 0.64, mx0 + mw * 0.36, my1 - mh * 0.02), fill=mix(s.theme["accent"], s.theme["alt"], 0.55))
    s.d.rounded_rectangle((mx0 + mw * 0.44, my0 + mh * 0.24, mx0 + mw * 0.66, my0 + mh * 0.52), radius=s.px(14), fill=mix(s.theme["success"], s.theme["alt"], 0.55))
    for i in range(1, 5):
        yy = my0 + int(mh * i / 5)
        s.d.line((mx0, yy, mx1, yy + int(mh * 0.04)), fill=s.theme["border"], width=max(2, s.px(4)))
    for i in range(1, 5):
        xx = mx0 + int(mw * i / 5)
        s.d.line((xx, my0, xx - int(mw * 0.03), my1), fill=s.theme["border"], width=max(2, s.px(4)))
    if route:
        pts = [(mx0 + int(mw * p["x"]), my0 + int(mh * p["y"])) for p in MAP_PLACES]
        s.d.line(pts[:3], fill=s.theme["accent"], width=max(3, s.px(6)), joint="curve")
    # pins
    for i, p in enumerate(MAP_PLACES):
        cx, cy = mx0 + int(mw * (p["x"] + (zoom - 1) * 0.04)), my0 + int(mh * p["y"])
        r = s.px(15)
        chosen = p["name"] == selected
        col = s.theme["danger"] if chosen else s.theme["accent"]
        s.d.ellipse((cx - r, cy - r * 2, cx + r, cy), fill=col, outline=s.theme["window"], width=2)
        s.d.polygon([(cx - s.px(6), cy - s.px(6)), (cx + s.px(6), cy - s.px(6)), (cx, cy + s.px(4))], fill=col)
        s.d.text((cx, cy - r), p["letter"], font=s.font(11, "bold"), fill=s.theme["window"], anchor="mm")
        els[f"pin:{p['name']}"] = (cx - r, cy - r * 2, cx + r, cy + s.px(4))
    # zoom buttons
    zx, zy = mx1 - s.px(48), my1 - s.px(98)
    els["zoom_in"] = s.button((zx, zy, zx + s.px(36), zy + s.px(34)), "+", "secondary", 16)
    els["zoom_out"] = s.button((zx, zy + s.px(40), zx + s.px(36), zy + s.px(74)), "-", "secondary", 16)
    s.pill(mx0 + s.px(14), my0 + s.px(14), f"Zoom {zoom}×", fill=s.theme["window"], fg=s.theme["muted"], size=10.5)
    if chosen := (selected is not None):
        popup = s.card((mx0 + s.px(14), my1 - s.px(76), mx0 + s.px(220), my1 - s.px(14)), fill=s.theme["window"], outline=s.theme["border"], radius=10)
        s.text((popup[0] + s.px(14), popup[1] + s.px(16)), selected or "", 13, "semibold", anchor="lm")
        s.text((popup[0] + s.px(14), popup[1] + s.px(38)), "Open now · 0.4 km away", 11, "regular", "muted", anchor="lm")
    if toast:
        s.toast(toast)
    return els


def gen_maps_pin(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    place = pick(rng, [p["name"] for p in MAP_PLACES])
    s = Screen(W, H, theme, rng)
    els = _draw_maps(s, selected=None, zoom=1)
    task = task_text(lang, f'Click the map pin for "{place}".', f'点击地图上 "{place}" 的图钉。')
    steps = [click_step(s, els[f"pin:{place}"], f"{place} map pin", f"Open {place}.", f"Selected {place}.", rng, 0.2)]
    s1 = Screen(W, H, theme, rng)
    _draw_maps(s1, selected=place, zoom=1)
    return finish_traj("maps", task, lang, steps, f"Selected {place} on the map.", s1.img)


def gen_maps_zoom(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    s = Screen(W, H, theme, rng)
    els = _draw_maps(s, selected=None, zoom=1)
    task = task_text(lang, "Zoom in on the map.", "放大地图。")
    steps = [click_step(s, els["zoom_in"], "Zoom in button", "Zoom in.", "Zoomed in.", rng)]
    s1 = Screen(W, H, theme, rng)
    _draw_maps(s1, selected=None, zoom=2)
    return finish_traj("maps", task, lang, steps, "Zoomed in to 2×.", s1.img)


def gen_maps_route(rng: random.Random, theme: str, W: int, H: int, lang: str, variant: int) -> dict[str, Any]:
    place = pick(rng, [p["name"] for p in MAP_PLACES])
    s = Screen(W, H, theme, rng)
    els = _draw_maps(s, selected=None, zoom=1)
    task = task_text(lang, f'Get directions to "{place}".', f'获取前往 "{place}" 的路线。')
    steps = [click_step(s, els[f"place:{place}"], f"{place} saved place", f"Select {place}.", f"Selected {place}.", rng, 0.3)]
    s1 = Screen(W, H, theme, rng)
    els1 = _draw_maps(s1, selected=place, zoom=1)
    steps.append(click_step(s1, els1["directions"], "Directions button", "Open directions.", "Route ready.", rng))
    s2 = Screen(W, H, theme, rng)
    _draw_maps(s2, selected=place, zoom=1, route=True, toast="Route ready")
    return finish_traj("maps", task, lang, steps, f"Opened directions to {place}.", s2.img)


# ============================================================================
# Registry + dataset writer
# ============================================================================
SCENARIOS: list[tuple[str, str, list[Callable[..., dict[str, Any]]]]] = [
    ("settings", "Settings", [gen_settings_toggle, gen_settings_dropdown, gen_settings_save]),
    ("dialog", "Dialog", [gen_dialog_cancel, gen_dialog_confirm]),
    ("file_dialog", "File Dialog", [gen_file_open, gen_file_save]),
    ("table", "Data Table", [gen_table_sort, gen_table_action, gen_table_search]),
    ("code_editor", "Code Editor", [gen_ide_open_run, gen_ide_tab, gen_ide_run]),
    ("browser", "Browser", [gen_browser_link, gen_browser_search, gen_browser_tab]),
    ("calendar", "Calendar", [gen_cal_select, gen_cal_next, gen_cal_new_event]),
    ("mail", "Mail", [gen_mail_open, gen_mail_reply, gen_mail_star]),
    ("photo_editor", "Photo Editor", [gen_photo_tool, gen_photo_export, gen_photo_brush]),
    ("media_player", "Media Player", [gen_player_play, gen_player_next, gen_player_select]),
    ("terminal", "Terminal", [gen_terminal_cmd, gen_terminal_tab]),
    ("wizard", "Setup Wizard", [gen_wizard_option_next, gen_wizard_terms_next, gen_wizard_back]),
    ("maps", "Maps", [gen_maps_pin, gen_maps_zoom, gen_maps_route]),
]


def _save_jpeg(img: Image.Image, out_dir: Path, frames_index: dict[str, str], quality: int = 86) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    jpeg = buf.getvalue()
    digest = hashlib.sha1(jpeg).hexdigest()[:16]
    if digest not in frames_index:
        rel = f"images/{digest}.jpg"
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(jpeg)
        frames_index[digest] = rel
    return frames_index[digest]


def build_dataset(
    out_dir: str | Path,
    *,
    variants: int = 2,
    langs: tuple[str, ...] = ("en", "zh"),
    resolutions: list[tuple[int, int]] | None = None,
    themes: list[str] | None = None,
    categories: list[str] | None = None,
    with_chunks: bool = False,
    with_prev_frame: bool = False,
    seed: int = 2026,
    image_quality: int = 86,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    resolutions = resolutions or RESOLUTIONS
    themes = themes or THEME_NAMES
    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "eval": []}
    frames_index: dict[str, str] = {}
    task_counter = 0
    category_counts: dict[str, int] = {}
    resolution_counts: dict[str, int] = {}
    theme_counts: dict[str, int] = {}
    action_counts: dict[str, int] = {}

    for cat_idx, (cat_id, platform, templates) in enumerate(SCENARIOS):
        if categories and cat_id not in categories:
            continue
        traj_in_category = 0
        total_in_category = len(templates) * max(1, variants) * len(langs)
        eval_indices = {i for i in range(total_in_category) if (i % 4 == 3 or (total_in_category < 4 and i == total_in_category - 1))}
        for tmpl_idx, fn in enumerate(templates):
            for variant in range(max(1, variants)):
                for lang_idx, lang in enumerate(langs):
                    rng_seed = f"{seed}:{cat_id}:{tmpl_idx}:{variant}:{lang}"
                    rng = random.Random(rng_seed)
                    theme = themes[(cat_idx + tmpl_idx + variant + lang_idx) % len(themes)]
                    W, H = resolutions[(cat_idx * 3 + tmpl_idx + variant + lang_idx * 2) % len(resolutions)]
                    traj = fn(rng, theme, W, H, lang, variant)
                    task_id = f"syn_{task_counter:04d}"
                    task_counter += 1
                    split = "eval" if traj_in_category in eval_indices else "train"
                    traj_in_category += 1
                    history: list[str] = []
                    prev_rel: str | None = None
                    records: list[dict[str, Any]] = []
                    steps = traj["steps"]
                    for si, step in enumerate(steps):
                        rel = _save_jpeg(step["img"], out, frames_index, image_quality)
                        action = step["action"]
                        target = {"thought": step.get("thought", ""), "message": step.get("message", ""), "action": action}
                        rec: dict[str, Any] = {
                            "id": f"{task_id}-s{si + 1}",
                            "task_id": task_id,
                            "split": split,
                            "category": traj["category"],
                            "platform": platform,
                            "lang": traj["lang"],
                            "modality": "text",
                            "task": traj["task"],
                            "instruction": traj["task"],
                            "image": rel,
                            "audio": None,
                            "history": list(history[-8:]),
                            "target_kind": "single",
                            "target": target,
                            "step": si + 1,
                            "screen_size": [W, H],
                            "source": "synthetic_ui",
                            "theme": theme,
                        }
                        if with_prev_frame:
                            rec["prev_image"] = prev_rel if si > 0 else None
                        records.append(rec)
                        action_counts[action.get("type", "?")] = action_counts.get(action.get("type", "?"), 0) + 1
                        if action.get("type") == "done":
                            break
                        label_part = action.get("label") or action.get("text") or action.get("keys") or ""
                        history.append(f"{action.get('type')} {label_part} -> ok: {step.get('detail', '')}".strip())
                        prev_rel = rel
                    if with_chunks:
                        actions = [r["target"].get("action") or {} for r in records]
                        chunk_records = []
                        for ci in range(len(actions) - 1):
                            base = dict(records[ci])
                            base["id"] = f"{records[ci]['id']}-chunk2"
                            base["target_kind"] = "chunk"
                            base["chunk_len"] = 2
                            base["target"] = {
                                "thought": (records[ci]["target"] or {}).get("thought", ""),
                                "message": "",
                                "actions": [actions[ci], actions[ci + 1]],
                            }
                            chunk_records.append(base)
                            action_counts["chunk"] = action_counts.get("chunk", 0) + 1
                        records.extend(chunk_records)
                    split_rows[split].extend(records)
                    category_counts[cat_id] = category_counts.get(cat_id, 0) + 1
                    resolution_counts[f"{W}x{H}"] = resolution_counts.get(f"{W}x{H}", 0) + 1
                    theme_counts[theme] = theme_counts.get(theme, 0) + 1

    for split, rows in split_rows.items():
        path = out / f"{split}.jsonl"
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    meta = {
        "name": "openskydive-synthetic-ui-v1",
        "generator": "training/generate_synthetic_ui_dataset.py",
        "license": "Apache-2.0",
        "source": "synthetic_ui",
        "seed": seed,
        "variants": variants,
        "langs": list(langs),
        "resolutions": [f"{w}x{h}" for w, h in resolutions],
        "themes": list(themes),
        "scenarios": [cat_id for cat_id, _, _ in SCENARIOS if not categories or cat_id in categories],
        "with_chunks": with_chunks,
        "with_prev_frame": with_prev_frame,
        "trajectories": task_counter,
        "category_trajectories": category_counts,
        "resolution_trajectories": resolution_counts,
        "theme_trajectories": theme_counts,
        "train_records": len(split_rows["train"]),
        "eval_records": len(split_rows["eval"]),
        "unique_images": len(frames_index),
        "action_types": action_counts,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO_ROOT / "training" / "data" / "synthetic_ui"))
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--langs", default="en,zh")
    parser.add_argument("--themes", default="", help="Comma-separated subset of theme names (default: all)")
    parser.add_argument("--resolutions", default="", help="Comma-separated WxH list (default: built-in 6 resolutions)")
    parser.add_argument("--categories", default="", help="Comma-separated scenario ids (default: all)")
    parser.add_argument("--chunks", action="store_true", help="Also emit 2-action chunk records")
    parser.add_argument("--prev-frame", action="store_true", help="Add prev_image to steps > 1")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--image-quality", type=int, default=86)
    args = parser.parse_args(argv)

    langs = tuple(x.strip() for x in args.langs.split(",") if x.strip())
    themes = [x.strip() for x in args.themes.split(",") if x.strip()] or None
    resolutions = None
    if args.resolutions.strip():
        resolutions = []
        for item in args.resolutions.split(","):
            w, h = item.lower().split("x")
            resolutions.append((int(w), int(h)))
    categories = [x.strip() for x in args.categories.split(",") if x.strip()] or None
    meta = build_dataset(
        args.out,
        variants=args.variants,
        langs=langs,
        resolutions=resolutions,
        themes=themes,
        categories=categories,
        with_chunks=args.chunks,
        with_prev_frame=args.prev_frame,
        seed=args.seed,
        image_quality=args.image_quality,
    )
    print(
        f"synthetic_ui: {meta['train_records']} train / {meta['eval_records']} eval records, "
        f"{meta['unique_images']} images, {len(meta['category_trajectories'])} scenarios -> {args.out}"
    )
    print(json.dumps({k: meta[k] for k in ("category_trajectories", "resolution_trajectories", "theme_trajectories", "action_types")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
