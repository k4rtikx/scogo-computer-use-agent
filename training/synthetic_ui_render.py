"""Rendering primitives for the synthetic multi-scenario UI training dataset.

Pure Pillow: themes, desktop + window chrome, buttons, inputs, toggles, tables,
toasts and layout helpers. Used by ``generate_synthetic_ui_dataset.py``.
"""

from __future__ import annotations

import random
from functools import lru_cache
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

_FONT_PATHS = {
    "regular": [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ],
    "semibold": [
        "C:/Windows/Fonts/seguisb.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    "bold": [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    "mono": [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/cour.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ],
}


@lru_cache(maxsize=256)
def ui_font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    for path in _FONT_PATHS.get(weight, _FONT_PATHS["regular"]):
        try:
            return ImageFont.truetype(path, size=max(6, int(size)))
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=max(6, int(size)))
    except TypeError:
        return ImageFont.load_default()


THEMES: dict[str, dict[str, tuple[int, int, int]]] = {
    "dark": {
        "bg": (10, 15, 26),
        "wallpaper": (13, 21, 36),
        "window": (15, 22, 38),
        "panel": (20, 30, 48),
        "alt": (27, 40, 62),
        "input": (9, 14, 25),
        "border": (51, 65, 85),
        "text": (226, 232, 240),
        "muted": (148, 163, 184),
        "dim": (100, 116, 139),
        "accent": (45, 212, 191),
        "accent_text": (4, 32, 32),
        "danger": (239, 68, 68),
        "danger_text": (255, 255, 255),
        "warn": (245, 158, 11),
        "success": (34, 197, 94),
        "overlay": (2, 6, 16),
    },
    "light": {
        "bg": (203, 213, 225),
        "wallpaper": (212, 222, 236),
        "window": (255, 255, 255),
        "panel": (248, 250, 252),
        "alt": (241, 245, 249),
        "input": (248, 250, 252),
        "border": (203, 213, 225),
        "text": (15, 23, 42),
        "muted": (71, 85, 105),
        "dim": (100, 116, 139),
        "accent": (37, 99, 235),
        "accent_text": (255, 255, 255),
        "danger": (220, 38, 38),
        "danger_text": (255, 255, 255),
        "warn": (217, 119, 6),
        "success": (22, 163, 74),
        "overlay": (15, 23, 42),
    },
    "ocean": {
        "bg": (6, 26, 36),
        "wallpaper": (8, 34, 46),
        "window": (10, 36, 48),
        "panel": (13, 47, 62),
        "alt": (17, 62, 80),
        "input": (8, 28, 40),
        "border": (30, 95, 115),
        "text": (224, 242, 254),
        "muted": (125, 211, 252),
        "dim": (96, 165, 185),
        "accent": (56, 189, 248),
        "accent_text": (4, 35, 52),
        "danger": (248, 113, 113),
        "danger_text": (35, 8, 8),
        "warn": (251, 191, 36),
        "success": (52, 211, 153),
        "overlay": (2, 12, 18),
    },
    "warm": {
        "bg": (32, 22, 28),
        "wallpaper": (38, 26, 33),
        "window": (43, 30, 38),
        "panel": (52, 37, 47),
        "alt": (66, 47, 59),
        "input": (35, 24, 31),
        "border": (92, 64, 79),
        "text": (253, 242, 247),
        "muted": (216, 167, 184),
        "dim": (166, 124, 142),
        "accent": (251, 146, 60),
        "accent_text": (48, 20, 4),
        "danger": (244, 63, 94),
        "danger_text": (255, 255, 255),
        "warn": (250, 204, 21),
        "success": (74, 222, 128),
        "overlay": (14, 8, 12),
    },
}


def mix(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))  # type: ignore[return-value]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: float) -> list[str]:
    lines: list[str] = []
    for para in str(text).split("\n"):
        if not para:
            lines.append("")
            continue
        words = para.split(" ")
        cur = ""
        for word in words:
            trial = f"{cur} {word}".strip()
            if draw.textlength(trial, font=fnt) <= max_width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
    return lines


def truncate(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: float) -> str:
    if draw.textlength(text, font=fnt) <= max_width:
        return text
    while text and draw.textlength(text + "…", font=fnt) > max_width:
        text = text[:-1]
    return text + "…"


class Screen:
    """One synthetic desktop frame plus a registry of widget bounding boxes."""

    def __init__(self, width: int, height: int, theme_name: str, rng: random.Random) -> None:
        self.W, self.H = width, height
        self.theme_name = theme_name
        self.theme = THEMES[theme_name]
        self.rng = rng
        self.s = max(0.72, min(1.32, min(width / 1280.0, height / 800.0)))
        self.img = Image.new("RGB", (width, height), self.theme["wallpaper"])
        self.d = ImageDraw.Draw(self.img)
        self._draw_wallpaper()
        self._draw_taskbar()
        self.win = (self.px(34), self.px(24), width - self.px(34), height - self.px(58))
        self.title_h = self.px(40)
        self.content = (self.win[0] + self.px(16), self.win[1] + self.title_h + self.px(12), self.win[2] - self.px(16), self.win[3] - self.px(12))

    # ------------------------------------------------------------------ helpers
    def px(self, v: float) -> int:
        return max(1, int(round(v * self.s)))

    def col(self, c: Any) -> tuple[int, int, int]:
        return self.theme[c] if isinstance(c, str) else c

    def font(self, size: float, weight: str = "regular"):
        return ui_font(self.px(size), weight)

    def text(self, xy: tuple[float, float], text: str, size: float = 14, weight: str = "regular", fill: Any = "text", anchor: str = "la") -> None:
        self.d.text(xy, str(text), font=self.font(size, weight), fill=self.col(fill), anchor=anchor)

    def text_w(self, text: str, size: float = 14, weight: str = "regular") -> float:
        return float(self.d.textlength(str(text), font=self.font(size, weight)))

    # ---------------------------------------------------------------- wallpaper
    def _draw_wallpaper(self) -> None:
        W, H = self.W, self.H
        t = self.theme
        base = t["wallpaper"]
        # Large, subtle geometric shapes (deterministic per resolution/theme).
        d = self.d
        c1 = mix(base, t["accent"], 0.10)
        c2 = mix(base, (255, 255, 255), 0.07)
        rng = random.Random(f"{self.theme_name}:{W}x{H}")
        for i in range(3):
            cx = rng.randint(0, W)
            cy = rng.randint(0, int(H * 0.7))
            r = self.px(rng.randint(110, 240))
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c1 if i % 2 == 0 else c2)
        dot = mix(base, (255, 255, 255), 0.14)
        step = self.px(34)
        for x in range(step // 2, W, step):
            for y in range(step // 2, H, step):
                rr = max(1, self.px(0.8))
                d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=dot)

    def _draw_taskbar(self) -> None:
        W, H = self.W, self.H
        t = self.theme
        bar_h = self.px(42)
        y0 = H - bar_h
        self.d.rectangle((0, y0, W, H), fill=mix(t["window"], (0, 0, 0), 0.25))
        self.d.line((0, y0, W, y0), fill=t["border"], width=1)
        cy = y0 + bar_h // 2
        colors = [t["accent"], (245, 158, 11), (139, 92, 246), (16, 185, 129)]
        x = W // 2 - self.px(4 * 34) // 2
        for i, c in enumerate(colors):
            r = self.px(11)
            cx = x + i * self.px(34) + r
            self.d.rounded_rectangle((cx - r, cy - r, cx + r, cy + r), radius=self.px(6), fill=c)
        self.d.text((self.px(16), cy), "Workspace", font=self.font(11, "semibold"), fill=t["muted"], anchor="lm")
        self.d.text((W - self.px(16), cy), "09:41", font=self.font(11, "semibold"), fill=t["muted"], anchor="rm")

    # ------------------------------------------------------------------- window
    def window(self, title: str, badge: str | None = None) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self.win
        t = self.theme
        d = self.d
        r = self.px(12)
        sh = self.px(4)
        d.rounded_rectangle((x0 + self.px(3), y0 + sh, x1 + self.px(3), y1 + sh), radius=r, fill=mix(t["bg"], (0, 0, 0), 0.45))
        d.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=t["window"])
        d.rounded_rectangle((x0, y0, x1, y0 + self.title_h), radius=r, fill=t["panel"])
        d.rectangle((x0, y0 + self.title_h - r, x1, y0 + self.title_h), fill=t["panel"])
        d.line((x0, y0 + self.title_h, x1, y0 + self.title_h), fill=t["border"], width=1)
        d.rounded_rectangle((x0, y0, x1, y1), radius=r, outline=t["border"], width=1)
        cy = y0 + self.title_h // 2
        for i, c in enumerate([(244, 63, 94), (245, 158, 11), (34, 197, 94)]):
            cx = x0 + self.px(18) + i * self.px(15)
            rr = self.px(4.5)
            d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=c)
        d.text(((x0 + x1) // 2, cy), title, font=self.font(13, "semibold"), fill=t["text"], anchor="mm")
        if badge:
            bf = self.font(10, "semibold")
            bw = self.d.textlength(badge, font=bf) + self.px(14)
            bx = x0 + self.px(72)
            d.rounded_rectangle((bx, cy - self.px(10), bx + bw, cy + self.px(10)), radius=self.px(8), fill=t["alt"])
            d.text((bx + bw / 2, cy), badge, font=bf, fill=t["muted"], anchor="mm")
        self.content = (x0 + self.px(16), y0 + self.title_h + self.px(12), x1 - self.px(16), y1 - self.px(12))
        return self.content

    # --------------------------------------------------------------- primitives
    def card(self, bbox: Sequence[float], fill: Any = "panel", outline: Any = "border", radius: float = 10, width: int = 1) -> tuple[int, int, int, int]:
        box = tuple(int(round(v)) for v in bbox)
        self.d.rounded_rectangle(box, radius=self.px(radius), fill=self.col(fill), outline=self.col(outline), width=width)
        return box  # type: ignore[return-value]

    def button(self, bbox: Sequence[float], text: str, kind: str = "primary", size: float = 13) -> tuple[int, int, int, int]:
        box = tuple(int(round(v)) for v in bbox)
        t = self.theme
        if kind == "primary":
            fill, fg, outline = t["accent"], t["accent_text"], None
        elif kind == "danger":
            fill, fg, outline = t["danger"], t["danger_text"], None
        elif kind == "ghost":
            fill, fg, outline = t["panel"], t["muted"], t["border"]
        else:
            fill, fg, outline = t["alt"], t["text"], t["border"]
        self.d.rounded_rectangle(box, radius=self.px(8), fill=fill, outline=outline or fill, width=1)
        f = self.font(size, "semibold")
        label = truncate(self.d, str(text), f, max(10, box[2] - box[0] - self.px(14)))
        self.d.text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), label, font=f, fill=fg, anchor="mm")
        return box  # type: ignore[return-value]

    def pill(self, x: float, y: float, text: str, fill: Any = "alt", fg: Any = "muted", size: float = 11) -> tuple[int, int, int, int]:
        f = self.font(size, "semibold")
        w = self.d.textlength(text, font=f) + self.px(16)
        h = self.px(22)
        box = (int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h)))
        self.d.rounded_rectangle(box, radius=h // 2, fill=self.col(fill))
        self.d.text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), text, font=f, fill=self.col(fg), anchor="mm")
        return box  # type: ignore[return-value]

    def toggle(self, x: float, y: float, on: bool) -> tuple[int, int, int, int]:
        w, h = self.px(42), self.px(22)
        box = (int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h)))
        t = self.theme
        fill = t["accent"] if on else t["alt"]
        self.d.rounded_rectangle(box, radius=h // 2, fill=fill, outline=t["border"] if not on else fill, width=1)
        r = h // 2 - self.px(3)
        cx = box[2] - h // 2 if on else box[0] + h // 2
        cy = (box[1] + box[3]) // 2
        self.d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255) if on else t["muted"])
        return box  # type: ignore[return-value]

    def checkbox(self, x: float, y: float, checked: bool, label: str | None = None, size: float = 13) -> tuple[int, int, int, int]:
        side = self.px(18)
        box = (int(round(x)), int(round(y)), int(round(x + side)), int(round(y + side)))
        t = self.theme
        self.d.rounded_rectangle(box, radius=self.px(4), fill=t["accent"] if checked else t["input"], outline=t["accent"] if checked else t["border"], width=self.px(1.5) if checked else 1)
        if checked:
            self.d.line((box[0] + self.px(4), box[1] + self.px(9), box[0] + self.px(8), box[1] + self.px(13), box[0] + self.px(14), box[1] + self.px(5)), fill=t["accent_text"], width=max(2, self.px(2)), joint="curve")
        if label:
            f = self.font(size, "regular")
            self.d.text((box[2] + self.px(9), (box[1] + box[3]) // 2), truncate(self.d, label, f, self.px(340)), font=f, fill=t["text"], anchor="lm")
        return box  # type: ignore[return-value]

    def input_box(self, bbox: Sequence[float], value: str = "", placeholder: str = "", focus: bool = False, size: float = 13) -> tuple[int, int, int, int]:
        box = tuple(int(round(v)) for v in bbox)
        t = self.theme
        self.d.rounded_rectangle(box, radius=self.px(8), fill=t["input"], outline=t["accent"] if focus else t["border"], width=self.px(1.6) if focus else 1)
        f = self.font(size, "regular")
        inner = box[2] - box[0] - self.px(20)
        cy = (box[1] + box[3]) // 2
        if value:
            shown = truncate(self.d, value, f, max(10, inner - (self.px(8) if focus else 0)))
            self.d.text((box[0] + self.px(10), cy), shown, font=f, fill=t["text"], anchor="lm")
            if focus:
                w = self.d.textlength(shown, font=f)
                self.d.rectangle((box[0] + self.px(10) + w + self.px(1), cy - self.px(8), box[0] + self.px(10) + w + self.px(2), cy + self.px(8)), fill=t["accent"])
        else:
            text = placeholder or ""
            self.d.text((box[0] + self.px(10), cy), truncate(self.d, text, f, max(10, inner)), font=f, fill=t["dim"], anchor="lm")
        return box  # type: ignore[return-value]

    def sidebar(self, bbox: Sequence[float], items: Sequence[str], active: int | None = 0, title: str | None = None) -> dict[str, tuple[int, int, int, int]]:
        box = tuple(int(round(v)) for v in bbox)
        t = self.theme
        self.d.rounded_rectangle(box, radius=self.px(10), fill=t["panel"], outline=t["border"], width=1)
        out: dict[str, tuple[int, int, int, int]] = {}
        y = box[1] + self.px(12)
        if title:
            self.d.text((box[0] + self.px(14), y + self.px(8)), title, font=self.font(11, "semibold"), fill=t["dim"], anchor="lm")
            y += self.px(26)
        row_h = self.px(32)
        for i, item in enumerate(items):
            row = (box[0] + self.px(8), y, box[2] - self.px(8), y + row_h)
            if active == i:
                self.d.rounded_rectangle(row, radius=self.px(7), fill=t["alt"], outline=t["border"], width=1)
            f = self.font(13, "semibold" if active == i else "regular")
            self.d.text((row[0] + self.px(10), (row[1] + row[3]) // 2), truncate(self.d, item, f, row[2] - row[0] - self.px(18)), font=f, fill=t["text"] if active == i else t["muted"], anchor="lm")
            out[item] = row
            y += row_h + self.px(3)
        return out

    def toast(self, text: str, kind: str = "success") -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self.win
        t = self.theme
        f = self.font(13, "semibold")
        tw = self.d.textlength(text, font=f)
        w = tw + self.px(44)
        h = self.px(34)
        bx = int((x0 + x1) // 2 - w / 2)
        by = int(y1 - self.px(22) - h)
        accent = t["success"] if kind == "success" else (t["warn"] if kind == "warn" else t["danger"])
        self.d.rounded_rectangle((bx, by, bx + int(w), by + h), radius=h // 2, fill=mix(t["window"], (0, 0, 0), 0.15), outline=accent, width=1)
        self.d.ellipse((bx + self.px(12), by + h // 2 - self.px(4), bx + self.px(20), by + h // 2 + self.px(4)), fill=accent)
        self.d.text((bx + self.px(28), by + h // 2), text, font=f, fill=t["text"], anchor="lm")
        return (bx, by, bx + int(w), by + h)

    def app_icon(self, x: float, y: float, letter: str, color: tuple[int, int, int], size: float = 28) -> tuple[int, int, int, int]:
        side = self.px(size)
        box = (int(round(x)), int(round(y)), int(round(x + side)), int(round(y + side)))
        self.d.rounded_rectangle(box, radius=self.px(7), fill=color)
        self.d.text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), letter, font=self.font(size * 0.48, "bold"), fill=(15, 23, 42), anchor="mm")
        return box  # type: ignore[return-value]

    def dim(self, alpha: float = 0.55) -> None:
        overlay = Image.new("RGBA", (self.W, self.H), (*self.theme["overlay"], int(255 * alpha)))
        self.img.paste(Image.alpha_composite(self.img.convert("RGBA"), overlay).convert("RGB"))

    def refresh_draw(self) -> None:
        self.d = ImageDraw.Draw(self.img)
