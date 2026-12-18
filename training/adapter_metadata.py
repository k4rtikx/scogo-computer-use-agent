"""Keep the preprocessing budget and required merge stages with local adapters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FILENAME = "openskydive_training.json"


def save_adapter(
    model: Any, processor: Any, directory: Path, *, image_max_pixels: int, requires_init_adapter: bool = False
) -> None:
    # Record whether an SFT stage is needed, never an auto-loadable path.
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    processor.save_pretrained(directory)
    metadata = {"image_max_pixels": image_max_pixels, "requires_init_adapter": requires_init_adapter}
    (directory / FILENAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def export_pixels(
    adapter: str, override: int | None, *, has_init_adapter: bool, model_includes_init_adapter: bool
) -> int:
    path = Path(adapter) / FILENAME
    metadata = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if metadata.get("requires_init_adapter") and not (has_init_adapter or model_includes_init_adapter):
        raise ValueError(
            "This GRPO adapter requires its SFT stage. Provide --init-adapter or "
            "pass --model-includes-init-adapter with the premerged base."
        )
    pixels = metadata.get("image_max_pixels", 0) if override is None else override
    if type(pixels) is not int or pixels < 0:
        raise ValueError("image_max_pixels must be a non-negative integer")
    return pixels
